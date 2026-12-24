//! Native in-process `WebAssembly.*` backend powered directly by `shoken`.
//!
//! Backs `WebAssembly.{Module,Instance,Memory,Table,Global}` on native x86-64
//! hosts with zero IPC serialization and zero-copy `WebAssembly.Memory` views
//! pointing directly into `shoken::Store`'s 8 GiB fixed-base `LinearMemory`.

use std::cell::{Cell, RefCell};
use std::collections::HashMap;
use std::sync::Arc;

use shoken::{
    Engine, ExternVal, FuncHandle, GlobalHandle, GlobalType, HostCaller, HostError, Imports,
    InstanceConfig, InstanceId, Limits, LinkError, MemType, MemoryHandle, Module, Store,
    TableHandle, TableType, Trap, Val, ValType,
};

fn trap_to_u32(t: &Trap) -> u32 {
    match t {
        Trap::Unreachable => 1,
        Trap::MemoryOutOfBounds => 2,
        Trap::IntegerDivideByZero => 3,
        Trap::IntegerOverflow => 4,
        Trap::InvalidConversionToInteger => 5,
        Trap::UndefinedElement => 6,
        Trap::UninitializedElement => 7,
        Trap::IndirectCallTypeMismatch => 8,
        Trap::CallStackExhausted => 9,
        _ => 1,
    }
}

use crate::host::{
    HostModuleCallError, HostModuleVal, HostWasmExport, HostWasmImport, HostWasmImportKind,
};
use sho_abi::ring::{RING_EINVAL, RING_ELIMIT, RING_ENOENT};

struct NativeWasmTables {
    engine: Engine,
    next_id: u32,
    modules: HashMap<u32, Arc<Module>>,
    instances_by_mod: HashMap<u32, Vec<InstanceId>>,
    memories: HashMap<u32, MemoryHandle>,
    tables: HashMap<u32, TableHandle>,
    globals: HashMap<u32, GlobalHandle>,
    /// Resources freed while an owning instance had not yet been unloaded in the
    /// same GC sweep / `Heap::drop`; retried whenever an instance is released.
    pending_free_memories: Vec<MemoryHandle>,
    pending_free_tables: Vec<TableHandle>,
    pending_free_globals: Vec<GlobalHandle>,
    /// Slot 0 is reserved (null sentinel); slot `i >= 1` maps to `(FuncHandle, owning_mod_id)`.
    funcs: Vec<Option<(FuncHandle, u32)>>,
    funcs_free: Vec<u32>,
    func_by_handle: HashMap<FuncHandle, u32>,
}

impl NativeWasmTables {
    fn new() -> Self {
        Self {
            engine: Engine::new(),
            next_id: 1,
            modules: HashMap::new(),
            instances_by_mod: HashMap::new(),
            memories: HashMap::new(),
            tables: HashMap::new(),
            globals: HashMap::new(),
            pending_free_memories: Vec::new(),
            pending_free_tables: Vec::new(),
            pending_free_globals: Vec::new(),
            funcs: vec![None],
            funcs_free: Vec::new(),
            func_by_handle: HashMap::new(),
        }
    }

    fn alloc_id(&mut self) -> u32 {
        let id = self.next_id;
        self.next_id = self.next_id.wrapping_add(1).max(1);
        id
    }

    fn register_func(&mut self, fh: FuncHandle, mod_id: u32) -> u32 {
        if let Some(&slot) = self.func_by_handle.get(&fh) {
            return slot;
        }
        let slot = if let Some(free) = self.funcs_free.pop() {
            self.funcs[free as usize] = Some((fh, mod_id));
            free
        } else {
            let s = self.funcs.len() as u32;
            self.funcs.push(Some((fh, mod_id)));
            s
        };
        self.func_by_handle.insert(fh, slot);
        slot
    }

    fn reclaim_funcs_for_mod(&mut self, mod_id: u32) {
        if mod_id == 0 {
            return;
        }
        for (idx, slot) in self.funcs.iter_mut().enumerate().skip(1) {
            if let Some((fh, owner)) = *slot
                && owner == mod_id
            {
                *slot = None;
                self.func_by_handle.remove(&fh);
                self.funcs_free.push(idx as u32);
            }
        }
    }

    fn register_memory(&mut self, mh: MemoryHandle) -> u32 {
        for (&id, &existing) in &self.memories {
            if existing == mh {
                return id;
            }
        }
        let id = self.alloc_id();
        self.memories.insert(id, mh);
        id
    }

    fn register_table(&mut self, th: TableHandle) -> u32 {
        for (&id, &existing) in &self.tables {
            if existing == th {
                return id;
            }
        }
        let id = self.alloc_id();
        self.tables.insert(id, th);
        id
    }

    fn register_global(&mut self, gh: GlobalHandle) -> u32 {
        for (&id, &existing) in &self.globals {
            if existing == gh {
                return id;
            }
        }
        let id = self.alloc_id();
        self.globals.insert(id, gh);
        id
    }
}

thread_local! {
    static NATIVE_STORE: RefCell<Store> = RefCell::new(Store::new(InstanceConfig {
        max_memory_pages: 4096, // 256 MiB user Wasm memory ceiling
        ..InstanceConfig::default()
    }));
    static ACTIVE_HOST_STORE: Cell<*mut Store> = const { Cell::new(std::ptr::null_mut()) };
    static NATIVE_TABLES: RefCell<NativeWasmTables> = RefCell::new(NativeWasmTables::new());
}

struct ActiveHostStoreGuard {
    prev: *mut Store,
}

impl ActiveHostStoreGuard {
    fn enter(store: &mut Store) -> Self {
        let prev = ACTIVE_HOST_STORE.with(|c| c.replace(std::ptr::from_mut(store)));
        Self { prev }
    }
}

impl Drop for ActiveHostStoreGuard {
    fn drop(&mut self) {
        ACTIVE_HOST_STORE.with(|c| c.set(self.prev));
    }
}

fn with_store<R>(f: impl FnOnce(&mut Store) -> R) -> R {
    let active = ACTIVE_HOST_STORE.with(Cell::get);
    if !active.is_null() {
        // SAFETY: `ActiveHostStoreGuard` guarantees `active` points to the live
        // `Store` exclusively borrowed inside the enclosing `HostCaller` on this
        // thread, and child borrows form a strict LIFO stack.
        let store = unsafe { &mut *active };
        f(store)
    } else {
        NATIVE_STORE.with(|cell| {
            let mut guard = cell.borrow_mut();
            f(&mut guard)
        })
    }
}

fn wire_tag_to_val_type(tag: u8) -> Option<ValType> {
    match tag {
        0 => Some(ValType::I32),
        1 => Some(ValType::I64),
        2 => Some(ValType::F32),
        3 => Some(ValType::F64),
        4 => Some(ValType::EXTERNREF),
        5 => Some(ValType::FUNCREF),
        _ => None,
    }
}

fn val_type_to_wire_tag(vt: ValType) -> u8 {
    match vt {
        ValType::I32 => 0,
        ValType::I64 => 1,
        ValType::F32 => 2,
        ValType::F64 => 3,
        ValType::Ref(rt) => match rt.heap {
            shoken::HeapType::Extern | shoken::HeapType::NoExtern => 4,
            shoken::HeapType::Func | shoken::HeapType::NoFunc => 5,
            _ => 0xFF,
        },
        _ => 0xFF,
    }
}

fn host_val_to_shoken(store: &Store, v: HostModuleVal) -> Result<Val, i32> {
    match v {
        HostModuleVal::I32(x) => Ok(Val::I32(x)),
        HostModuleVal::I64(x) => Ok(Val::I64(x)),
        HostModuleVal::F32(x) => Ok(Val::F32(x)),
        HostModuleVal::F64(x) => Ok(Val::F64(x)),
        HostModuleVal::ExternRef(opt) => Ok(Val::ExternRef(opt)),
        HostModuleVal::FuncRef(None) => Ok(Val::FuncRef(None)),
        HostModuleVal::FuncRef(Some(slot)) => {
            let fh = NATIVE_TABLES.with(|t| {
                t.borrow()
                    .funcs
                    .get(slot as usize)
                    .and_then(|o| *o)
                    .map(|(fh, _)| fh)
            });
            let Some(fh) = fh else {
                return Err(RING_EINVAL);
            };
            let raw = store.func_raw_id(fh).ok_or(RING_EINVAL)?;
            Ok(Val::FuncRef(Some(raw)))
        }
    }
}

fn shoken_val_to_host(store: &Store, v: Val) -> Result<HostModuleVal, i32> {
    match v {
        Val::I32(x) => Ok(HostModuleVal::I32(x)),
        Val::I64(x) => Ok(HostModuleVal::I64(x)),
        Val::F32(x) => Ok(HostModuleVal::F32(x)),
        Val::F64(x) => Ok(HostModuleVal::F64(x)),
        Val::ExternRef(opt) => Ok(HostModuleVal::ExternRef(opt)),
        Val::FuncRef(None) => Ok(HostModuleVal::FuncRef(None)),
        Val::FuncRef(Some(raw)) => {
            let fh = store.func_handle_from_raw(raw).ok_or(RING_EINVAL)?;
            let slot = NATIVE_TABLES.with(|t| t.borrow_mut().register_func(fh, 0));
            Ok(HostModuleVal::FuncRef(Some(slot)))
        }
        _ => Err(RING_EINVAL),
    }
}

pub fn host_module_compile(wasm: &[u8]) -> Result<u32, i32> {
    let engine = NATIVE_TABLES.with(|t| t.borrow().engine.clone());
    let module = engine.compile(wasm).map_err(|_| RING_EINVAL)?;
    let id = NATIVE_TABLES.with(|t| {
        let mut tables = t.borrow_mut();
        let id = tables.alloc_id();
        tables.modules.insert(id, module);
        id
    });
    Ok(id)
}

fn drain_pending_resource_frees() {
    let (mems, tabs, globs) = NATIVE_TABLES.with(|t| {
        let mut tables = t.borrow_mut();
        (
            std::mem::take(&mut tables.pending_free_memories),
            std::mem::take(&mut tables.pending_free_tables),
            std::mem::take(&mut tables.pending_free_globals),
        )
    });
    if mems.is_empty() && tabs.is_empty() && globs.is_empty() {
        return;
    }
    let (rem_mems, rem_tabs, rem_globs) = with_store(|store| {
        let rm: Vec<MemoryHandle> = mems
            .into_iter()
            .filter(|&mh| !store.release_memory(mh))
            .collect();
        let rt: Vec<TableHandle> = tabs
            .into_iter()
            .filter(|&th| !store.release_table(th))
            .collect();
        let rg: Vec<GlobalHandle> = globs
            .into_iter()
            .filter(|&gh| !store.release_global(gh))
            .collect();
        (rm, rt, rg)
    });
    if !rem_mems.is_empty() || !rem_tabs.is_empty() || !rem_globs.is_empty() {
        NATIVE_TABLES.with(|t| {
            let mut tables = t.borrow_mut();
            tables.pending_free_memories.extend(rem_mems);
            tables.pending_free_tables.extend(rem_tabs);
            tables.pending_free_globals.extend(rem_globs);
        });
    }
}

pub fn host_module_unload(mod_id: u32) -> Result<(), i32> {
    let inst_ids = NATIVE_TABLES.with(|t| {
        let mut tables = t.borrow_mut();
        tables.modules.remove(&mod_id);
        tables.reclaim_funcs_for_mod(mod_id);
        tables.instances_by_mod.remove(&mod_id).unwrap_or_default()
    });
    if !inst_ids.is_empty() {
        with_store(|store| {
            for id in inst_ids {
                store.release_instance(id);
            }
        });
        drain_pending_resource_frees();
    }
    Ok(())
}

pub fn host_module_call(
    table_slot: u32,
    args: &[HostModuleVal],
    _expected_results: usize,
) -> Result<Vec<HostModuleVal>, HostModuleCallError> {
    let fh = NATIVE_TABLES.with(|t| {
        t.borrow()
            .funcs
            .get(table_slot as usize)
            .and_then(|o| *o)
            .map(|(fh, _)| fh)
    });
    let Some(fh) = fh else {
        return Err(HostModuleCallError::Ring(RING_ENOENT));
    };
    with_store(|store| {
        let mut s_args = Vec::with_capacity(args.len());
        for &a in args {
            s_args.push(host_val_to_shoken(store, a).map_err(HostModuleCallError::Ring)?);
        }
        let results = store.call_func(fh, &s_args).map_err(|e| match e {
            LinkError::Trap(trap) => HostModuleCallError::Trap(trap_to_u32(&trap)),
            _ => HostModuleCallError::Ring(RING_EINVAL),
        })?;
        let mut out = Vec::with_capacity(results.len());
        for v in results {
            out.push(shoken_val_to_host(store, v).map_err(HostModuleCallError::Ring)?);
        }
        Ok(out)
    })
}

pub fn host_wasm_mem_new(initial: u32, max: Option<u32>) -> Result<u32, i32> {
    let mh = with_store(|store| {
        store.new_memory(MemType {
            limits: Limits {
                min: u64::from(initial),
                max: max.map(u64::from),
                is_64: false,
            },
        })
    })
    .map_err(|_| RING_ELIMIT)?;
    Ok(NATIVE_TABLES.with(|t| t.borrow_mut().register_memory(mh)))
}

pub fn host_wasm_mem_raw_parts(mem_id: u32) -> Option<(*mut u8, usize)> {
    let mh = NATIVE_TABLES.with(|t| t.borrow().memories.get(&mem_id).copied())?;
    with_store(|store| store.memory_raw_parts(mh))
}

pub fn host_wasm_mem_grow(mem_id: u32, delta: u32) -> Result<u32, i32> {
    let mh = NATIVE_TABLES
        .with(|t| t.borrow().memories.get(&mem_id).copied())
        .ok_or(RING_ENOENT)?;
    with_store(|store| store.grow_memory(mh, delta)).map_err(|_| RING_ELIMIT)
}

pub fn host_wasm_mem_size(mem_id: u32) -> Result<u32, i32> {
    let mh = NATIVE_TABLES
        .with(|t| t.borrow().memories.get(&mem_id).copied())
        .ok_or(RING_ENOENT)?;
    with_store(|store| store.memory_pages(mh)).ok_or(RING_ENOENT)
}

pub fn host_wasm_mem_read(mem_id: u32, offset: usize, dst: &mut [u8]) -> Result<(), i32> {
    let mh = NATIVE_TABLES
        .with(|t| t.borrow().memories.get(&mem_id).copied())
        .ok_or(RING_ENOENT)?;
    with_store(|store| {
        let mem = store.memory(mh).ok_or(RING_ENOENT)?;
        let end = offset.checked_add(dst.len()).ok_or(RING_EINVAL)?;
        if end > mem.len() {
            return Err(RING_EINVAL);
        }
        dst.copy_from_slice(&mem[offset..end]);
        Ok(())
    })
}

pub fn host_wasm_mem_write(mem_id: u32, offset: usize, src: &[u8]) -> Result<(), i32> {
    let mh = NATIVE_TABLES
        .with(|t| t.borrow().memories.get(&mem_id).copied())
        .ok_or(RING_ENOENT)?;
    with_store(|store| {
        let mem = store.memory_mut(mh).ok_or(RING_ENOENT)?;
        let end = offset.checked_add(src.len()).ok_or(RING_EINVAL)?;
        if end > mem.len() {
            return Err(RING_EINVAL);
        }
        mem[offset..end].copy_from_slice(src);
        Ok(())
    })
}

pub fn host_wasm_table_new(
    elem_tag: u8,
    initial: u32,
    max: Option<u32>,
    init: HostModuleVal,
) -> Result<u32, i32> {
    let elem = match elem_tag {
        4 => shoken::RefType::EXTERNREF,
        5 => shoken::RefType::FUNCREF,
        _ => return Err(RING_EINVAL),
    };
    let th = with_store(|store| {
        let init_v = host_val_to_shoken(store, init)?;
        store
            .new_table(
                TableType {
                    elem_type: elem,
                    limits: Limits {
                        min: u64::from(initial),
                        max: max.map(u64::from),
                        is_64: false,
                    },
                },
                init_v,
            )
            .map_err(|_| RING_ELIMIT)
    })?;
    Ok(NATIVE_TABLES.with(|t| t.borrow_mut().register_table(th)))
}

pub fn host_wasm_table_get(table_id: u32, index: u32) -> Result<HostModuleVal, i32> {
    let th = NATIVE_TABLES
        .with(|t| t.borrow().tables.get(&table_id).copied())
        .ok_or(RING_ENOENT)?;
    with_store(|store| {
        let v = store.table_get(th, index).map_err(|_| RING_EINVAL)?;
        shoken_val_to_host(store, v)
    })
}

pub fn host_wasm_table_set(table_id: u32, index: u32, val: HostModuleVal) -> Result<(), i32> {
    let th = NATIVE_TABLES
        .with(|t| t.borrow().tables.get(&table_id).copied())
        .ok_or(RING_ENOENT)?;
    with_store(|store| {
        let v = host_val_to_shoken(store, val)?;
        store.table_set(th, index, v).map_err(|_| RING_EINVAL)
    })
}

pub fn host_wasm_table_grow(table_id: u32, delta: u32, init: HostModuleVal) -> Result<u32, i32> {
    let th = NATIVE_TABLES
        .with(|t| t.borrow().tables.get(&table_id).copied())
        .ok_or(RING_ENOENT)?;
    with_store(|store| {
        let v = host_val_to_shoken(store, init)?;
        store.grow_table(th, delta, v).map_err(|_| RING_ELIMIT)
    })
}

pub fn host_wasm_table_size(table_id: u32) -> Result<u32, i32> {
    let th = NATIVE_TABLES
        .with(|t| t.borrow().tables.get(&table_id).copied())
        .ok_or(RING_ENOENT)?;
    with_store(|store| store.table_len(th)).ok_or(RING_ENOENT)
}

pub fn host_wasm_global_new(val_tag: u8, mutable: bool, init: HostModuleVal) -> Result<u32, i32> {
    let val_type = wire_tag_to_val_type(val_tag).ok_or(RING_EINVAL)?;
    let gh = with_store(|store| {
        let init_v = host_val_to_shoken(store, init)?;
        store
            .new_global(GlobalType { val_type, mutable }, init_v)
            .map_err(|_| RING_EINVAL)
    })?;
    Ok(NATIVE_TABLES.with(|t| t.borrow_mut().register_global(gh)))
}

pub fn host_wasm_global_get(global_id: u32) -> Result<HostModuleVal, i32> {
    let gh = NATIVE_TABLES
        .with(|t| t.borrow().globals.get(&global_id).copied())
        .ok_or(RING_ENOENT)?;
    with_store(|store| {
        let v = store.get_global(gh).ok_or(RING_ENOENT)?;
        shoken_val_to_host(store, v)
    })
}

pub fn host_wasm_global_set(global_id: u32, val: HostModuleVal) -> Result<(), i32> {
    let gh = NATIVE_TABLES
        .with(|t| t.borrow().globals.get(&global_id).copied())
        .ok_or(RING_ENOENT)?;
    with_store(|store| {
        let v = host_val_to_shoken(store, val)?;
        store.set_global(gh, v).map_err(|_| RING_EINVAL)
    })
}

pub fn host_wasm_func_sig(table_slot: u32) -> Result<(u32, Vec<u8>, Vec<u8>), i32> {
    let (fh, owning_mod) = NATIVE_TABLES
        .with(|t| t.borrow().funcs.get(table_slot as usize).and_then(|o| *o))
        .ok_or(RING_ENOENT)?;
    with_store(|store| {
        let (params, results) = store.func_sig(fh).ok_or(RING_ENOENT)?;
        let p_tags: Vec<u8> = params.into_iter().map(val_type_to_wire_tag).collect();
        let r_tags: Vec<u8> = results.into_iter().map(val_type_to_wire_tag).collect();
        Ok((owning_mod, p_tags, r_tags))
    })
}

pub fn host_wasm_externref_live_ids() -> Result<Vec<u64>, i32> {
    Ok(with_store(|store| store.collect_live_externref_ids()))
}

pub fn host_wasm_res_free(kind: u64, res_id: u32) -> Result<(), i32> {
    match kind {
        1 => {
            if let Some(mh) = NATIVE_TABLES.with(|t| t.borrow_mut().memories.remove(&res_id))
                && !with_store(|store| store.release_memory(mh))
            {
                NATIVE_TABLES.with(|t| t.borrow_mut().pending_free_memories.push(mh));
            }
        }
        2 => {
            if let Some(th) = NATIVE_TABLES.with(|t| t.borrow_mut().tables.remove(&res_id))
                && !with_store(|store| store.release_table(th))
            {
                NATIVE_TABLES.with(|t| t.borrow_mut().pending_free_tables.push(th));
            }
        }
        3 => {
            if let Some(gh) = NATIVE_TABLES.with(|t| t.borrow_mut().globals.remove(&res_id))
                && !with_store(|store| store.release_global(gh))
            {
                NATIVE_TABLES.with(|t| t.borrow_mut().pending_free_globals.push(gh));
            }
        }
        _ => return Err(RING_EINVAL),
    }
    Ok(())
}

pub fn host_wasm_instantiate(
    mod_id: u32,
    imports: &[HostWasmImport],
    _expected_exports: usize,
) -> Result<Vec<HostWasmExport>, HostModuleCallError> {
    let module = NATIVE_TABLES
        .with(|t| t.borrow().modules.get(&mod_id).cloned())
        .ok_or(HostModuleCallError::Ring(RING_ENOENT))?;

    if imports.len() != module.import_count() {
        return Err(HostModuleCallError::Ring(RING_EINVAL));
    }

    let inst_id = with_store(|store| {
        let mut shoken_imports = Imports::new();
        for (imp_idx, imp) in imports.iter().enumerate() {
            if module.import_name(imp_idx) != Some((imp.module.as_str(), imp.name.as_str())) {
                return Err(HostModuleCallError::Ring(RING_EINVAL));
            }
            let ext = match imp.kind {
                HostWasmImportKind::Memory(mem_id) => {
                    let mh = NATIVE_TABLES
                        .with(|t| t.borrow().memories.get(&mem_id).copied())
                        .ok_or(HostModuleCallError::Ring(RING_ENOENT))?;
                    ExternVal::Memory(mh)
                }
                HostWasmImportKind::Table(table_id) => {
                    let th = NATIVE_TABLES
                        .with(|t| t.borrow().tables.get(&table_id).copied())
                        .ok_or(HostModuleCallError::Ring(RING_ENOENT))?;
                    ExternVal::Table(th)
                }
                HostWasmImportKind::Global(global_id) => {
                    let gh = NATIVE_TABLES
                        .with(|t| t.borrow().globals.get(&global_id).copied())
                        .ok_or(HostModuleCallError::Ring(RING_ENOENT))?;
                    ExternVal::Global(gh)
                }
                HostWasmImportKind::FuncSlot(slot) => {
                    let fh = NATIVE_TABLES
                        .with(|t| {
                            t.borrow()
                                .funcs
                                .get(slot as usize)
                                .and_then(|o| *o)
                                .map(|(fh, _)| fh)
                        })
                        .ok_or(HostModuleCallError::Ring(RING_ENOENT))?;
                    ExternVal::Func(fh)
                }
                HostWasmImportKind::JsCallback(cb) => {
                    let (p_tys, r_tys) = module
                        .import_func_sig(imp_idx)
                        .ok_or(HostModuleCallError::Ring(RING_EINVAL))?;
                    let fh = store
                        .new_func(
                            p_tys,
                            r_tys,
                            move |caller: &mut HostCaller<'_>,
                                  args: &[Val],
                                  out: &mut [Val]|
                                  -> Result<(), HostError> {
                                let _guard = ActiveHostStoreGuard::enter(caller.store_mut());
                                let mut host_args = Vec::with_capacity(args.len());
                                for &a in args {
                                    let hv = with_store(|s| shoken_val_to_host(s, a))
                                        .map_err(|_| HostError::new("wasm arg marshal failed"))?;
                                    host_args.push(hv);
                                }
                                let res = crate::wasm_api::invoke_js_import_native(cb, &host_args)
                                    .ok_or_else(|| HostError::new("js import threw"))?;
                                if res.len() != out.len() {
                                    return Err(HostError::new("js import result arity mismatch"));
                                }
                                with_store(|s| -> Result<(), HostError> {
                                    for (dst, hv) in out.iter_mut().zip(res) {
                                        *dst = host_val_to_shoken(s, hv).map_err(|_| {
                                            HostError::new("wasm result marshal failed")
                                        })?;
                                    }
                                    Ok(())
                                })
                            },
                        )
                        .map_err(|_| HostModuleCallError::Ring(RING_EINVAL))?;
                    ExternVal::Func(fh)
                }
            };
            shoken_imports.push_positional_extern(ext);
        }

        store
            .instantiate(module, &shoken_imports)
            .map_err(|e| match e {
                LinkError::Trap(trap) => HostModuleCallError::Trap(trap_to_u32(&trap)),
                _ => HostModuleCallError::Ring(RING_EINVAL),
            })
    })?;

    let raw_exports = with_store(|store| store.exports(inst_id));
    let mut exports = Vec::with_capacity(raw_exports.len());
    NATIVE_TABLES.with(|t| {
        let mut tables = t.borrow_mut();
        tables
            .instances_by_mod
            .entry(mod_id)
            .or_default()
            .push(inst_id);
        for (_name, ext) in raw_exports {
            let entry = match ext {
                ExternVal::Func(fh) => HostWasmExport::FuncSlot(tables.register_func(fh, mod_id)),
                ExternVal::Memory(mh) => HostWasmExport::Memory(tables.register_memory(mh)),
                ExternVal::Table(th) => HostWasmExport::Table(tables.register_table(th)),
                ExternVal::Global(gh) => HostWasmExport::Global(tables.register_global(gh)),
                ExternVal::Tag(_) => HostWasmExport::Unsupported,
            };
            exports.push(entry);
        }
    });
    Ok(exports)
}
