use super::*;

/// ABI-stable per-table element pointer/length descriptor exposed to JIT code
/// for inline `call_indirect` bounds and element checks.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub(crate) struct TableView {
    pub ptr: *const RawVal,
    pub len: usize,
}

/// ABI-stable 32-byte store function entry exposed to JIT code for inline
/// `call_indirect` canonical type verification and direct WASM dispatch.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub(crate) struct FuncTableEntry {
    pub entry_ptr: *const u8,
    pub vmctx: *mut VmCtx,
    pub mem0_base: *mut u8,
    pub store_type_id: u32,
    /// Signed byte offset from `entry_ptr` (T1-ABI thunk) to native Cranelift
    /// `CallConv::Tail` body (`0` for T1 baseline functions and host callbacks).
    pub clif_delta: i32,
}

/// Stack-frame negative byte offsets saved by every T1 baseline prologue.
pub(crate) const FRAME_OFF_VMCTX: u64 = 8;
pub(crate) const FRAME_OFF_MEM0: u64 = 16;

const _: () = {
    assert!(std::mem::size_of::<TableView>() == 16);
    assert!(std::mem::size_of::<MemoryView>() == 16);
    assert!(std::mem::size_of::<FuncTableEntry>() == 32);
    assert!(std::mem::size_of::<ResolvedFunc>() == 40);
    assert!(std::mem::size_of::<ValSlot>() == 16);
    assert!(std::mem::size_of::<RawVal>() == 8);
};

/// Runtime table storage for a single WebAssembly table.
pub struct Table {
    pub elem_type: RefType,
    pub(crate) canon_elem_type: CanonRefType,
    pub is_64: bool,
    pub max: Option<u64>,
    pub elems: Vec<RawVal>,
    /// Address-stable descriptor synced whenever `elems` is allocated or grown.
    pub(crate) view: Box<TableView>,
    /// Tombstone set once released via `release_dynamic_table`.
    pub(crate) released: bool,
}

impl Table {
    pub(super) fn new(
        elem_type: RefType,
        canon_elem_type: CanonRefType,
        is_64: bool,
        max: Option<u64>,
        elems: Vec<RawVal>,
    ) -> Self {
        let view = Box::new(TableView {
            ptr: elems.as_ptr(),
            len: elems.len(),
        });
        Self {
            elem_type,
            canon_elem_type,
            is_64,
            max,
            elems,
            view,
            released: false,
        }
    }

    #[inline]
    pub(super) fn sync_view(&mut self) {
        self.view.ptr = self.elems.as_ptr();
        self.view.len = self.elems.len();
    }
}

/// ABI-stable per-memory pointer/size descriptor exposed to JIT code.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub(crate) struct MemoryView {
    pub base: *mut u8,
    pub byte_len: usize,
}

/// Store-owned linear memory at a stable heap address so `MemoryView` pointers
/// shared across linked instances never dangle.
#[repr(C)]
pub(super) struct MemoryEntity {
    pub(super) view: MemoryView,
    pub(super) mem: LinearMemory,
    pub(super) is_64: bool,
    pub(super) declared_max: Option<u64>,
    pub(super) released: bool,
}

/// Store-owned global variable at a stable heap address so `*mut ValSlot`
/// pointers shared across linked instances never dangle.
#[repr(C)]
pub(super) struct GlobalEntity {
    pub(super) val: ValSlot,
    pub(super) ty: GlobalType,
    pub(super) canon_val_type: CanonValType,
    pub(super) released: bool,
}

/// Resolved cross-instance or host call target stored in `VmCtx::import_targets`
/// and `StoreRuntime::indirect_target`.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub(crate) struct ResolvedFunc {
    /// Executable T1-ABI entry point (`null` for host callbacks).
    pub entry_ptr: *const u8,
    /// Callee `VmCtx` (`null` for host callbacks).
    pub vmctx: *mut VmCtx,
    /// Callee memory 0 base pointer (`null` if none or host callback).
    pub mem0_base: *mut u8,
    /// Store-wide `FuncHandle` address (used to dispatch host callbacks).
    pub func_addr: u64,
    /// Native Cranelift `CallConv::Tail` entry point (`null` for T1 / host callbacks).
    pub clif_entry_ptr: *const u8,
}

impl ResolvedFunc {
    pub(crate) const fn null() -> Self {
        Self {
            entry_ptr: ptr::null(),
            vmctx: ptr::null_mut(),
            mem0_base: ptr::null_mut(),
            func_addr: 0,
            clif_entry_ptr: ptr::null(),
        }
    }
}

/// ABI-stable table of native runtime helper function pointers exposed to
/// 100% position-independent (PIC) JIT and AOT machine code via [`VmCtx::helpers`].
#[repr(C)]
pub(crate) struct RuntimeHelpers {
    pub trap: unsafe extern "C" fn(*mut VmCtx, u64) -> !,
    pub fuel_check: unsafe extern "C" fn(*mut VmCtx) -> u64,
    pub call_host: unsafe extern "C" fn(*mut VmCtx, u32, u64, u64, u32) -> u64,
    pub throw: unsafe extern "C" fn(*mut VmCtx, u32, u64, u64) -> !,
    pub throw_ref: unsafe extern "C" fn(*mut VmCtx, u64, u64, u64) -> !,
    pub resolve_indirect: unsafe extern "C" fn(*mut VmCtx, u32, u64, u32),
    pub memory_size: unsafe extern "C" fn(*mut VmCtx, u32) -> u64,
    pub memory_grow: unsafe extern "C" fn(*mut VmCtx, u32, u64) -> i64,
    pub memory_copy: unsafe extern "C" fn(*mut VmCtx, u32, u32, u64, u64, u64),
    pub memory_fill: unsafe extern "C" fn(*mut VmCtx, u32, u64, u32, u64),
    pub memory_init: unsafe extern "C" fn(*mut VmCtx, u32, u32, u64, u32, u32),
    pub data_drop: unsafe extern "C" fn(*mut VmCtx, u32),
    pub table_get: unsafe extern "C" fn(*mut VmCtx, u32, u64) -> u64,
    pub table_set: unsafe extern "C" fn(*mut VmCtx, u32, u64, u64),
    pub table_size: unsafe extern "C" fn(*mut VmCtx, u32) -> u64,
    pub table_grow: unsafe extern "C" fn(*mut VmCtx, u32, u64, u64) -> i64,
    pub table_fill: unsafe extern "C" fn(*mut VmCtx, u32, u64, u64, u64),
    pub table_copy: unsafe extern "C" fn(*mut VmCtx, u32, u32, u64, u64, u64),
    pub table_init: unsafe extern "C" fn(*mut VmCtx, u32, u32, u64, u32, u32),
    pub elem_drop: unsafe extern "C" fn(*mut VmCtx, u32),
    pub f32_min: extern "C" fn(u32, u32) -> u32,
    pub f32_max: extern "C" fn(u32, u32) -> u32,
    pub f64_min: extern "C" fn(u64, u64) -> u64,
    pub f64_max: extern "C" fn(u64, u64) -> u64,
    pub i32_trunc_f32_s: unsafe extern "C" fn(*mut VmCtx, u32) -> u32,
    pub i32_trunc_f32_u: unsafe extern "C" fn(*mut VmCtx, u32) -> u32,
    pub i32_trunc_f64_s: unsafe extern "C" fn(*mut VmCtx, u64) -> u32,
    pub i32_trunc_f64_u: unsafe extern "C" fn(*mut VmCtx, u64) -> u32,
    pub i64_trunc_f32_s: unsafe extern "C" fn(*mut VmCtx, u32) -> u64,
    pub i64_trunc_f32_u: unsafe extern "C" fn(*mut VmCtx, u32) -> u64,
    pub i64_trunc_f64_s: unsafe extern "C" fn(*mut VmCtx, u64) -> u64,
    pub i64_trunc_f64_u: unsafe extern "C" fn(*mut VmCtx, u64) -> u64,
    pub i32_trunc_sat_f32_s: extern "C" fn(u32) -> u32,
    pub i32_trunc_sat_f32_u: extern "C" fn(u32) -> u32,
    pub i32_trunc_sat_f64_s: extern "C" fn(u64) -> u32,
    pub i32_trunc_sat_f64_u: extern "C" fn(u64) -> u32,
    pub i64_trunc_sat_f32_s: extern "C" fn(u32) -> u64,
    pub i64_trunc_sat_f32_u: extern "C" fn(u32) -> u64,
    pub i64_trunc_sat_f64_s: extern "C" fn(u64) -> u64,
    pub i64_trunc_sat_f64_u: extern "C" fn(u64) -> u64,
    pub f32_convert_i64_u: extern "C" fn(u64) -> u32,
    pub f64_convert_i64_u: extern "C" fn(u64) -> u64,
    pub simd_unary: unsafe extern "C" fn(u32, *const u8, *mut u8),
    pub simd_binary: unsafe extern "C" fn(u32, *const u8, *const u8, *mut u8),
    pub simd_shift: unsafe extern "C" fn(u32, *const u8, u32, *mut u8),
    pub resolve_call_ref: unsafe extern "C" fn(*mut VmCtx, u64),
    pub gc_struct_new: unsafe extern "C" fn(*mut VmCtx, u32) -> u64,
    pub gc_struct_new_default: unsafe extern "C" fn(*mut VmCtx, u32) -> u64,
    pub gc_struct_get: unsafe extern "C" fn(*mut VmCtx, u64, u32, u32) -> u64,
    pub gc_struct_get_s: unsafe extern "C" fn(*mut VmCtx, u64, u32, u32) -> u64,
    pub gc_struct_get_u: unsafe extern "C" fn(*mut VmCtx, u64, u32, u32) -> u64,
    pub gc_struct_set: unsafe extern "C" fn(*mut VmCtx, u64, u32, u32, u64),
    pub gc_array_new: unsafe extern "C" fn(*mut VmCtx, u32, u32) -> u64,
    pub gc_array_new_default: unsafe extern "C" fn(*mut VmCtx, u32, u32) -> u64,
    pub gc_array_new_fixed: unsafe extern "C" fn(*mut VmCtx, u32, u32) -> u64,
    pub gc_array_new_data: unsafe extern "C" fn(*mut VmCtx, u32, u32, u32, u32) -> u64,
    pub gc_array_new_elem: unsafe extern "C" fn(*mut VmCtx, u32, u32, u32, u32) -> u64,
    pub gc_array_get: unsafe extern "C" fn(*mut VmCtx, u64, u32, u32) -> u64,
    pub gc_array_get_s: unsafe extern "C" fn(*mut VmCtx, u64, u32, u32) -> u64,
    pub gc_array_get_u: unsafe extern "C" fn(*mut VmCtx, u64, u32, u32) -> u64,
    pub gc_array_set: unsafe extern "C" fn(*mut VmCtx, u64, u32, u32, u64),
    pub gc_array_len: unsafe extern "C" fn(*mut VmCtx, u64) -> u64,
    pub gc_array_fill: unsafe extern "C" fn(*mut VmCtx, u64, u32, u32, u32),
    pub gc_array_copy: unsafe extern "C" fn(*mut VmCtx, u64, u32, u64, u32, u32),
    pub gc_array_init_data: unsafe extern "C" fn(*mut VmCtx, u64, u32, u32, u32, u32),
    pub gc_array_init_elem: unsafe extern "C" fn(*mut VmCtx, u64, u32, u32, u32, u32),
    pub gc_ref_test: unsafe extern "C" fn(*mut VmCtx, u64, u32, u32) -> u64,
}

/// Process-global immutable runtime helper table shared by all instances.
pub(crate) static RUNTIME_HELPERS: RuntimeHelpers = RuntimeHelpers {
    trap: rt_trap,
    fuel_check: rt_fuel_check,
    call_host: rt_call_host,
    throw: rt_throw,
    throw_ref: rt_throw_ref,
    resolve_indirect: rt_resolve_indirect,
    memory_size: rt_memory_size,
    memory_grow: rt_memory_grow,
    memory_copy: rt_memory_copy,
    memory_fill: rt_memory_fill,
    memory_init: rt_memory_init,
    data_drop: rt_data_drop,
    table_get: rt_table_get,
    table_set: rt_table_set,
    table_size: rt_table_size,
    table_grow: rt_table_grow,
    table_fill: rt_table_fill,
    table_copy: rt_table_copy,
    table_init: rt_table_init,
    elem_drop: rt_elem_drop,
    f32_min: rt_f32_min,
    f32_max: rt_f32_max,
    f64_min: rt_f64_min,
    f64_max: rt_f64_max,
    i32_trunc_f32_s: rt_i32_trunc_f32_s,
    i32_trunc_f32_u: rt_i32_trunc_f32_u,
    i32_trunc_f64_s: rt_i32_trunc_f64_s,
    i32_trunc_f64_u: rt_i32_trunc_f64_u,
    i64_trunc_f32_s: rt_i64_trunc_f32_s,
    i64_trunc_f32_u: rt_i64_trunc_f32_u,
    i64_trunc_f64_s: rt_i64_trunc_f64_s,
    i64_trunc_f64_u: rt_i64_trunc_f64_u,
    i32_trunc_sat_f32_s: rt_i32_trunc_sat_f32_s,
    i32_trunc_sat_f32_u: rt_i32_trunc_sat_f32_u,
    i32_trunc_sat_f64_s: rt_i32_trunc_sat_f64_s,
    i32_trunc_sat_f64_u: rt_i32_trunc_sat_f64_u,
    i64_trunc_sat_f32_s: rt_i64_trunc_sat_f32_s,
    i64_trunc_sat_f32_u: rt_i64_trunc_sat_f32_u,
    i64_trunc_sat_f64_s: rt_i64_trunc_sat_f64_s,
    i64_trunc_sat_f64_u: rt_i64_trunc_sat_f64_u,
    f32_convert_i64_u: rt_f32_convert_i64_u,
    f64_convert_i64_u: rt_f64_convert_i64_u,
    simd_unary: rt_simd_unary,
    simd_binary: rt_simd_binary,
    simd_shift: rt_simd_shift,
    resolve_call_ref: rt_resolve_call_ref,
    gc_struct_new: rt_gc_struct_new,
    gc_struct_new_default: rt_gc_struct_new_default,
    gc_struct_get: rt_gc_struct_get,
    gc_struct_get_s: rt_gc_struct_get_s,
    gc_struct_get_u: rt_gc_struct_get_u,
    gc_struct_set: rt_gc_struct_set,
    gc_array_new: rt_gc_array_new,
    gc_array_new_default: rt_gc_array_new_default,
    gc_array_new_fixed: rt_gc_array_new_fixed,
    gc_array_new_data: rt_gc_array_new_data,
    gc_array_new_elem: rt_gc_array_new_elem,
    gc_array_get: rt_gc_array_get,
    gc_array_get_s: rt_gc_array_get_s,
    gc_array_get_u: rt_gc_array_get_u,
    gc_array_set: rt_gc_array_set,
    gc_array_len: rt_gc_array_len,
    gc_array_fill: rt_gc_array_fill,
    gc_array_copy: rt_gc_array_copy,
    gc_array_init_data: rt_gc_array_init_data,
    gc_array_init_elem: rt_gc_array_init_elem,
    gc_ref_test: rt_gc_ref_test,
};

/// Store-wide execution state shared by every [`VmCtx`] inside a [`Store`].
///
/// Allocated in a `Box` at a stable address so all linked instances see the
/// exact same fuel budget, call staging buffers, stack limit, and trap frame.
#[repr(C)]
pub(crate) struct StoreRuntime {
    pub call_args: *mut ValSlot,
    pub call_rets: *mut ValSlot,
    pub fuel_remaining: u64,
    pub fuel_budget: u64,
    pub fuel_slice: u64,
    pub fuel_yield_hook: Option<unsafe extern "C" fn(*mut VmCtx)>,
    pub yield_user_data: *mut u8,
    pub trap_frame: *mut TrapFrame,
    pub stack_limit: u64,
    pub cancelled: *const AtomicBool,
    pub indirect_target: ResolvedFunc,
    pub store: *mut Store,
    /// Cumulative fuel units granted into `fuel_remaining` across all slices.
    pub fuel_granted: u64,
    /// Flat 32-byte `FuncTableEntry` slice synced with `Store.func_entries`.
    pub funcs_ptr: *const FuncTableEntry,
    pub funcs_len: usize,
    /// Active GC safepoint frame pointer (`rbp`) set by JIT before GC-capable helpers.
    pub gc_safepoint_rbp: u64,
    /// Active GC safepoint return PC set by JIT via PIC `lea [rip + after_call]`.
    pub gc_safepoint_pc: u64,
}

impl StoreRuntime {
    #[inline]
    pub(super) fn is_cancelled(&self) -> bool {
        !self.cancelled.is_null() && unsafe { (*self.cancelled).load(Ordering::Acquire) }
    }
}

/// Per-instance ABI-stable execution context passed to JIT code in pinned register `rbx`.
#[repr(C)]
pub(crate) struct VmCtx {
    pub store_rt: *mut StoreRuntime,
    pub helpers: *const RuntimeHelpers,
    pub memories: *const *mut MemoryView,
    pub globals: *const *mut ValSlot,
    pub func_addrs: *const u32,
    pub import_targets: *const ResolvedFunc,
    pub mem0_base: *mut u8,
    pub instance_id: u32,
    pub tables: *const *const TableView,
    pub type_ids: *const u32,
}

impl VmCtx {
    /// # Safety
    /// `ctx` must point to a live [`VmCtx`] whose owning [`Store`] has no conflicting `&mut`.
    #[inline]
    pub(super) unsafe fn store<'a>(ctx: *mut Self) -> &'a Store {
        unsafe { &*(*(*ctx).store_rt).store }
    }

    /// # Safety
    /// `ctx` must point to a live [`VmCtx`] with exclusive access to its owning [`Store`].
    #[inline]
    pub(super) unsafe fn store_mut<'a>(ctx: *mut Self) -> &'a mut Store {
        unsafe { &mut *(*(*ctx).store_rt).store }
    }
}

pub(super) enum FuncKind {
    Wasm {
        entry_ptr: *const u8,
        clif_entry_ptr: *const u8,
        vmctx: *mut VmCtx,
        mem0_base: *mut u8,
    },
    Host {
        callback: HostCallback,
    },
}

pub(super) struct FuncEntity {
    pub(super) ty: FuncType,
    pub(super) canon_type_id: CanonicalTypeId,
    pub(super) canon_ty: CanonFuncType,
    pub(super) is_standalone_host: bool,
    pub(super) kind: FuncKind,
}

pub(super) struct TagEntity {
    pub(super) canon_type_id: CanonicalTypeId,
    pub(super) is_standalone_host: bool,
    pub(super) params: Arc<[ValType]>,
    pub(super) canon_params: Box<[CanonValType]>,
}

pub(super) struct ExnEntity {
    pub(super) tag_addr: u32,
    pub(super) fields: Box<[ValSlot]>,
}

/// Bounded store exception table supporting O(1) slot reclamation for freshly
/// thrown exceptions caught without escaping their `exnref`.
#[derive(Default)]
pub(super) struct ExnTable {
    pub(super) slots: Vec<Option<ExnEntity>>,
    pub(super) free: Vec<u32>,
    pub(super) live_count: usize,
    pub(super) total_payload_slots: usize,
}

impl ExnTable {
    #[inline]
    pub(super) fn get(&self, id: u32) -> Option<&ExnEntity> {
        self.slots.get(id as usize).and_then(Option::as_ref)
    }

    #[inline]
    pub(super) fn contains(&self, id: u32) -> bool {
        self.get(id).is_some()
    }

    pub(super) fn alloc(
        &mut self,
        tag_addr: u32,
        fields: Box<[ValSlot]>,
    ) -> Result<u32, MemoryError> {
        if self.live_count >= MAX_STORE_EXCEPTIONS {
            return Err(MemoryError::LimitExceeded);
        }
        let new_payload = self
            .total_payload_slots
            .checked_add(fields.len())
            .ok_or(MemoryError::LimitExceeded)?;
        if new_payload > MAX_STORE_EXN_SLOTS {
            return Err(MemoryError::LimitExceeded);
        }
        let id = if let Some(recycled) = self.free.pop() {
            self.slots[recycled as usize] = Some(ExnEntity { tag_addr, fields });
            recycled
        } else {
            if self.slots.len() >= u32::MAX as usize {
                return Err(MemoryError::LimitExceeded);
            }
            self.slots
                .try_reserve(1)
                .map_err(|_| MemoryError::LimitExceeded)?;
            let id = self.slots.len() as u32;
            self.slots.push(Some(ExnEntity { tag_addr, fields }));
            id
        };
        self.live_count += 1;
        self.total_payload_slots = new_payload;
        Ok(id)
    }

    /// Reclaims a freshly thrown exception whose `exnref` never escaped into
    /// guest or host code (zero aliasing possible).
    pub(super) fn reclaim_unescaped(&mut self, id: u32) {
        let idx = id as usize;
        if let Some(entity) = self.slots.get_mut(idx).and_then(Option::take) {
            self.live_count -= 1;
            self.total_payload_slots -= entity.fields.len();
            if idx + 1 == self.slots.len() {
                self.slots.pop();
            } else if self.free.try_reserve(1).is_ok() {
                self.free.push(id);
            }
        }
    }
}

/// Default hard cap on allocated exception instances per store to prevent unbounded OOM.
pub(super) const MAX_STORE_EXCEPTIONS: usize = 1_048_576;

/// Default hard cap on total exception payload slots (`16 bytes` each = 16 MiB)
/// per store so a tight loop throwing wide tags cannot exhaust host RAM.
pub(super) const MAX_STORE_EXN_SLOTS: usize = 1_048_576;

/// Monotonic store identifier generator (`0` is reserved for [`ExnRef::INVALID`]).
pub(super) static NEXT_STORE_ID: AtomicU64 = AtomicU64::new(1);

pub(super) fn next_store_id() -> u64 {
    let id = NEXT_STORE_ID.fetch_add(1, Ordering::Relaxed);
    assert!(id != 0, "store id counter wrapped");
    id
}

pub(super) struct InstanceState {
    /// Declared first so `ctx` drops before the backing slices it points to.
    pub(super) ctx: Box<VmCtx>,
    pub(super) compiled: Arc<CompiledModule>,
    pub(super) memory_ids: Box<[u32]>,
    /// Backing storage pointed to by `ctx.memories` (kept alive for `ctx`).
    #[allow(dead_code)]
    pub(super) memory_ptrs: Box<[*mut MemoryView]>,
    pub(super) table_ids: Box<[u32]>,
    /// Backing storage pointed to by `ctx.tables` (kept alive for `ctx`).
    #[allow(dead_code)]
    pub(super) table_ptrs: Box<[*const TableView]>,
    pub(super) store_type_ids: Box<[u32]>,
    pub(super) global_ids: Box<[u32]>,
    /// Backing storage pointed to by `ctx.globals` (kept alive for `ctx`).
    #[allow(dead_code)]
    pub(super) global_ptrs: Box<[*mut ValSlot]>,
    pub(super) tag_ids: Box<[u32]>,
    pub(super) func_addrs: Box<[u32]>,
    /// Backing storage pointed to by `ctx.import_targets` (mutated on Tier-2 upgrades).
    pub(super) import_targets: Box<[ResolvedFunc]>,
    pub(super) data_segments: Vec<Option<Cow<'static, [u8]>>>,
    pub(super) elem_segments: Vec<Option<Cow<'static, [RawVal]>>>,
    pub(super) start_executed: bool,
}
