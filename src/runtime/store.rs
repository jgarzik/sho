use super::abi::{
    DEFAULT_MAX_OSR_CODE_BYTES, ExnTable, FuncEntity, FuncKind, GlobalEntity, InstanceState,
    MemoryEntity, OSR_CODE_PAGE_BYTES, OsrJobResult, OsrMailbox, OsrSiteState, TagEntity,
    next_store_id,
};
use super::instantiate::{validate_memory_limits, validate_table_limits};
use super::{
    ExnRef, ExternVal, FuncHandle, FuncTableEntry, GlobalHandle, HostCallback, HostCaller,
    HostError, Imports, IndirectDispatchEntry, InstanceConfig, InstanceId, LinkError,
    MIN_CALL_ARGS_SLOTS, MIN_CALL_RETS_SLOTS, MemoryHandle, MemoryView, NULL_REF, RawVal,
    ResolvedFunc, StoreRuntime, Table, TableHandle, TagHandle, Val, ValSlot, VmCtx,
};
use crate::binary::{ExportKind, FuncType, GlobalType, HeapType, MemType, TableType, ValType};
use crate::compile::{CompileConfig, CompiledBacking, CompiledModule, debug_tierup};
use crate::cranelift::{OsrEntry, compile_osr_entry, submit_bg_compile};
use crate::fiber::{FiberStack, StackBounds, fiber_switch};
use crate::gc::{GcHeap, GcObjKind, GcRef, decode_i31, storage_may_hold_gc_ref};
use crate::memory::{LinearMemory, MemoryError};
use crate::trap::{
    CodeRange, MemSlab, Trap, TrapCode, TrapFrame, TrapFrameGuard, ensure_thread_alt_stack,
    enter_jit_fn, enter_jit_ret_addr,
};
use crate::types::{
    CanonFuncType, CanonHeapType, CanonRefType, CanonStorageType, CanonValType, CanonicalTypeId,
    TypeRegistry,
};
use std::collections::HashMap;
use std::ptr;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::time::Instant;

/// Atomically reserves `bytes` from `counter` without exceeding `limit`.
#[inline]
pub(crate) fn try_reserve_code_bytes(counter: &AtomicUsize, limit: usize, bytes: usize) -> bool {
    let mut cur = counter.load(Ordering::Relaxed);
    loop {
        let Some(next) = cur.checked_add(bytes) else {
            return false;
        };
        if next > limit {
            return false;
        }
        match counter.compare_exchange_weak(cur, next, Ordering::AcqRel, Ordering::Relaxed) {
            Ok(_) => return true,
            Err(observed) => cur = observed,
        }
    }
}

/// Snapshot of fiber-local execution state saved across cooperative sub-fiber
/// switches (`WASM_CTL_FIBER_*`) so traps, guard-page stack bounds, and WasmGC
/// safepoints remain isolated per fiber while sharing the `Store` and fuel.
pub(crate) struct FiberExecSnapshot {
    pub(crate) trap_frame: TrapFrame,
    pub(crate) stack_limit: u64,
    pub(crate) gc_safepoint_rbp: u64,
    pub(crate) gc_safepoint_pc: u64,
    pub(crate) last_host_error: Option<String>,
    pub(crate) pending_trap: Option<TrapCode>,
    pub(crate) pending_exception: Option<ExnRef>,
}

/// Shared-nothing WebAssembly store owning one or more linked module instances
/// and their memories, tables, globals, tags, exceptions, functions, and WasmGC
/// managed heap as a single `Send` unit.
pub struct Store {
    pub(super) id: u64,
    pub(super) instances: Vec<InstanceState>,
    /// Sorted by `start` (`[start, end)` -> `Arc<CompiledModule>`) covering BOTH
    /// live and Tier-2-retired arenas so GC stack-map tracing and EH unwinding
    /// always resolve active T1 frames in O(log M) after in-place upgrades.
    pub(super) code_modules: Vec<(u64, u64, Arc<CompiledModule>)>,
    // `Box` provides address stability across `Vec::push` for raw pointers in `VmCtx`.
    #[allow(clippy::vec_box)]
    pub(super) memories: Vec<Box<MemoryEntity>>,
    pub(super) tables: Vec<Table>,
    // `Box` provides address stability across `Vec::push` for raw pointers in `VmCtx`.
    #[allow(clippy::vec_box)]
    pub(super) globals: Vec<Box<GlobalEntity>>,
    pub(super) tags: Vec<TagEntity>,
    pub(super) exns: ExnTable,
    pub(super) funcs: Vec<FuncEntity>,
    pub(super) func_entries: Vec<FuncTableEntry>,
    pub(super) types: TypeRegistry,
    pub(super) gc: GcHeap,
    /// Saved `(caller_rbp, caller_ret_pc)` anchors across nested WASM -> Host -> WASM calls.
    pub(super) active_jit_chains: Vec<(u64, u64)>,
    /// Saved `active_jit_chains` for paused cooperative sub-fibers (`0` = main domain fiber,
    /// `fiber_id >= 1` = sub-fiber) so WasmGC traces every suspended fiber's JIT stack frames.
    pub(super) suspended_jit_chains: HashMap<u32, Vec<(u64, u64)>>,
    /// Saved `active_temp_roots` for paused cooperative sub-fibers so sub-fiber
    /// completion never wipes parent/sibling temporary GC roots.
    pub(super) suspended_temp_roots: HashMap<u32, Vec<RawVal>>,
    /// Temporary GC roots pinned while inside host callbacks or helper allocations.
    pub(super) active_temp_roots: Vec<RawVal>,
    pub(super) code_ranges: Vec<CodeRange>,
    pub(super) mem_slabs: Vec<MemSlab>,
    pub(super) call_args: Vec<ValSlot>,
    pub(super) call_rets: Vec<ValSlot>,
    pub(super) store_rt: Box<StoreRuntime>,
    pub(super) trap_frame: Box<TrapFrame>,
    pub(super) last_host_error: Option<String>,
    pub(super) pending_trap: Option<TrapCode>,
    pub(super) pending_exception: Option<ExnRef>,
    pub(super) total_memory_pages: u32,
    pub(super) max_memory_pages: u32,
    pub(super) max_memories_per_instance: usize,
    pub(super) total_table_elements: u32,
    pub(super) max_table_elements: u32,
    pub(super) owned_stack: Option<FiberStack>,
    pub(super) on_external_fiber: bool,
    pub(super) stack_bytes: usize,
    pub(super) osr_enabled: bool,
    pub(super) osr_fuel_threshold: u64,
    pub(super) osr_mailbox: Arc<OsrMailbox>,
    pub(super) osr_state_buf: Vec<u64>,
    pub(super) osr_entries_count: u64,
    pub(super) osr_code_arenas: Vec<Arc<OsrEntry>>,
    /// Cumulative mapped W^X code bytes (shared with `DomainDynamicCodeState`
    /// when hosted inside a `Kernel` domain so OSR and dynamic compiles draw
    /// from one strict `max_code_bytes` budget).
    pub(super) shared_code_bytes: Arc<AtomicUsize>,
    pub(super) max_osr_code_bytes: usize,
}

impl Drop for Store {
    fn drop(&mut self) {
        self.osr_mailbox.cancelled.store(true, Ordering::Release);
    }
}

// SAFETY: A `Store` owns all its instances, linear memories, tables, globals,
// and execution contexts exclusively; moving a paused `Store` between threads
// transfers sole ownership of every raw pointer inside it.
unsafe impl Send for Store {}

impl Store {
    /// Creates an empty WebAssembly store bounded by `config`.
    pub fn new(config: InstanceConfig) -> Self {
        let fuel_slice = config.fuel_slice.clamp(1, i64::MAX as u64);
        let initial_slice = config.fuel_budget.min(fuel_slice);
        let remaining_budget = if config.fuel_budget == u64::MAX {
            u64::MAX
        } else {
            config.fuel_budget - initial_slice
        };
        let trap_frame = Box::new(TrapFrame::default());
        let store_rt = Box::new(StoreRuntime {
            call_args: ptr::null_mut(),
            call_rets: ptr::null_mut(),
            fuel_remaining: initial_slice,
            fuel_budget: remaining_budget,
            fuel_slice,
            fuel_yield_hook: None,
            yield_user_data: ptr::null_mut(),
            trap_frame: ptr::null_mut(),
            stack_limit: 0,
            cancelled: ptr::null(),
            indirect_target: ResolvedFunc::null(),
            store: ptr::null_mut(),
            fuel_granted: initial_slice,
            funcs_ptr: ptr::null(),
            funcs_len: 0,
            gc_safepoint_rbp: 0,
            gc_safepoint_pc: 0,
            bg_ready_flag: ptr::null(),
            bg_drain_hook: None,
        });
        Self {
            id: next_store_id(),
            instances: Vec::new(),
            code_modules: Vec::new(),
            memories: Vec::new(),
            tables: Vec::new(),
            globals: Vec::new(),
            tags: Vec::new(),
            exns: ExnTable::default(),
            funcs: Vec::new(),
            func_entries: Vec::new(),
            types: TypeRegistry::new(),
            gc: GcHeap::new(config.max_gc_objects, config.max_gc_bytes),
            active_jit_chains: Vec::new(),
            suspended_jit_chains: HashMap::new(),
            suspended_temp_roots: HashMap::new(),
            active_temp_roots: Vec::new(),
            code_ranges: Vec::new(),
            mem_slabs: Vec::new(),
            call_args: vec![ValSlot::ZERO; 6],
            call_rets: vec![ValSlot::ZERO; 4],
            store_rt,
            trap_frame,
            last_host_error: None,
            pending_trap: None,
            pending_exception: None,
            total_memory_pages: 0,
            max_memory_pages: config.max_memory_pages,
            max_memories_per_instance: config.max_memories,
            total_table_elements: 0,
            max_table_elements: config.max_table_elements,
            owned_stack: None,
            on_external_fiber: false,
            stack_bytes: config.stack_bytes,
            osr_enabled: config.background_osr,
            osr_fuel_threshold: config.osr_fuel_threshold.max(1),
            osr_mailbox: Arc::new(OsrMailbox::new()),
            osr_state_buf: Vec::new(),
            osr_entries_count: 0,
            osr_code_arenas: Vec::new(),
            shared_code_bytes: Arc::new(AtomicUsize::new(0)),
            max_osr_code_bytes: DEFAULT_MAX_OSR_CODE_BYTES,
        }
    }

    /// Allocates an internalized host reference (`anyref`, matching Core 3.0
    /// `any.convert_extern` / `(ref.host N)`) scoped to this store.
    pub fn new_host_any(&mut self, value: u64) -> Result<GcRef, LinkError> {
        if self.gc.should_collect(crate::gc::OBJECT_HEADER_BYTES) {
            self.collect_gc();
        }
        let raw = self
            .gc
            .alloc_host_extern(value)
            .map_err(|_| LinkError::GcQuotaExceeded)?;
        Ok(GcRef {
            store_id: self.id,
            raw,
            externalized: false,
        })
    }

    /// If `r` is a live internalized host reference (`HostExtern`) in this
    /// store, returns its underlying host `u64` value.
    pub fn gc_ref_host_extern(&self, r: GcRef) -> Option<u64> {
        if r.store_id != self.id {
            return None;
        }
        match self.gc.get(r.raw).map(|o| &o.kind) {
            Some(GcObjKind::HostExtern(v)) => Some(*v),
            _ => None,
        }
    }

    /// Returns `true` if `r` refers to a live WasmGC `struct` in this store.
    pub fn gc_ref_is_struct(&self, r: GcRef) -> bool {
        r.store_id == self.id
            && matches!(
                self.gc.get(r.raw).map(|o| &o.kind),
                Some(GcObjKind::Struct(_))
            )
    }

    /// Returns `true` if `r` refers to a live WasmGC `array` in this store.
    pub fn gc_ref_is_array(&self, r: GcRef) -> bool {
        r.store_id == self.id
            && matches!(
                self.gc.get(r.raw).map(|o| &o.kind),
                Some(GcObjKind::Array(_))
            )
    }

    /// Returns `true` if `r` wraps an unboxed `i31` (e.g. externalized via `extern.convert_any`).
    pub fn gc_ref_is_i31(&self, r: GcRef) -> bool {
        r.store_id == self.id && decode_i31(r.raw).is_some()
    }

    /// Returns `true` if `r` belongs to this store and is still live.
    pub fn gc_ref_is_live(&self, r: GcRef) -> bool {
        r.store_id == self.id && self.gc.is_live_ref(r.raw)
    }

    /// Pins `r` as an explicit host root so it survives garbage collection
    /// cycles until balanced by [`Self::unroot_gc_ref`].
    pub fn root_gc_ref(&mut self, r: GcRef) -> Result<(), LinkError> {
        if r.store_id != self.id || !self.gc.root_host_raw(r.raw) {
            return Err(LinkError::InvalidGcRef { index: 0 });
        }
        Ok(())
    }

    /// Releases one explicit host root pin previously added by [`Self::root_gc_ref`].
    pub fn unroot_gc_ref(&mut self, r: GcRef) -> Result<(), LinkError> {
        if r.store_id != self.id || !self.gc.unroot_host_raw(r.raw) {
            return Err(LinkError::InvalidGcRef { index: 0 });
        }
        Ok(())
    }

    /// Returns the number of currently live WasmGC objects in this store.
    #[inline]
    pub fn gc_live_objects(&self) -> usize {
        self.gc.live_objects()
    }

    /// Returns the currently accounted live WasmGC heap bytes in this store.
    #[inline]
    pub fn gc_live_bytes(&self) -> usize {
        self.gc.live_bytes()
    }

    /// Returns the number of completed WasmGC collection cycles in this store.
    #[inline]
    pub fn gc_cycles(&self) -> u64 {
        self.gc.gc_cycles()
    }

    /// Runs a stop-the-world, precise mark-sweep WasmGC collection cycle across
    /// all store roots (globals, tables, passive element segments, exception
    /// payloads, explicit host roots, temporary roots, and active native JIT
    /// stack frames via PC-indexed stack maps).
    pub fn collect_gc(&mut self) {
        self.gc.begin_mark();

        // 1. Store globals.
        for g in &self.globals {
            if storage_may_hold_gc_ref(&self.types, CanonStorageType::Val(g.canon_val_type)) {
                self.gc.mark_raw(g.val.as_raw());
            }
        }

        // 2. Store tables.
        for tab in &self.tables {
            if storage_may_hold_gc_ref(
                &self.types,
                CanonStorageType::Val(CanonValType::Ref(tab.canon_elem_type)),
            ) {
                for &raw in tab.elems() {
                    self.gc.mark_raw(raw);
                }
            }
        }

        // 3. Live passive element segments across all instances.
        for inst in &self.instances {
            for seg in inst.elem_segments.iter().flatten() {
                for &raw in seg.iter() {
                    self.gc.mark_raw(raw);
                }
            }
        }

        // 4. Live exception payloads.
        for exn in self.exns.slots.iter().flatten() {
            if let Some(tag) = self.tags.get(exn.tag_addr as usize) {
                for (&ty, &slot) in tag.canon_params.iter().zip(exn.fields.iter()) {
                    if storage_may_hold_gc_ref(&self.types, CanonStorageType::Val(ty)) {
                        self.gc.mark_raw(slot.as_raw());
                    }
                }
            }
        }

        // 5. Active temporary roots (host callback args/rets and in-flight helper allocations).
        for &raw in &self.active_temp_roots {
            self.gc.mark_raw(raw);
        }

        // 6. Active native JIT frames (current safepoint + nested WASM->Host->WASM chains).
        let sp_rbp = self.store_rt.gc_safepoint_rbp;
        let sp_pc = self.store_rt.gc_safepoint_pc;
        if sp_rbp != 0 && sp_pc != 0 {
            // SAFETY: JIT wrote its live frame pointer and return PC immediately before calling
            // into this safepoint helper, and all live GC refs are flushed to `[rbp + off]`.
            unsafe { self.trace_jit_chain(sp_rbp, sp_pc) };
        }
        let chain_count = self.active_jit_chains.len();
        for i in 0..chain_count {
            let (rbp, ret_pc) = self.active_jit_chains[i];
            if rbp != 0 && ret_pc != 0 {
                // SAFETY: `rt_call_host` recorded a valid caller `(rbp, ret_pc)` before invoking
                // the host callback and pops it on exit.
                unsafe { self.trace_jit_chain(rbp, ret_pc) };
            }
        }
        // Trace suspended cooperative sub-fiber JIT chains (cloned out first so
        // `trace_jit_chain(&mut self)` does not conflict with borrowing the map).
        if !self.suspended_jit_chains.is_empty() {
            let paused: Vec<(u64, u64)> = self
                .suspended_jit_chains
                .values()
                .flat_map(|v| v.iter().copied())
                .collect();
            for (rbp, ret_pc) in paused {
                if rbp != 0 && ret_pc != 0 {
                    // SAFETY: Suspended fibers parked inside `sho.ring_enter` hold live
                    // JIT frames on their pinned `FiberStack`s until resumed or unwound.
                    unsafe { self.trace_jit_chain(rbp, ret_pc) };
                }
            }
        }
        // Trace suspended cooperative sub-fiber temporary GC roots.
        for roots in self.suspended_temp_roots.values() {
            for &raw in roots {
                self.gc.mark_raw(raw);
            }
        }

        self.gc.finish_mark_and_sweep(&self.types);
    }

    /// Registers `compiled`'s executable code arena in `self.code_ranges` and
    /// sorted `self.code_modules` (deduplicated by `start`).
    pub(super) fn register_code_module(&mut self, compiled: &Arc<CompiledModule>) {
        let start = compiled.arena().base() as u64;
        let end = compiled.arena().end() as u64;
        let traps = compiled.traps();
        let code_range = CodeRange {
            start,
            end,
            trap_table: if traps.is_empty() {
                ptr::null()
            } else {
                traps.as_ptr()
            },
            trap_count: traps.len(),
            fuel_in_r13: u8::from(compiled.fuel_in_r13()),
            _pad: [0; 7],
        };
        if !self.code_ranges.contains(&code_range) {
            self.code_ranges.push(code_range);
        }
        let pos = self.code_modules.partition_point(|&(s, _, _)| s < start);
        if self
            .code_modules
            .get(pos)
            .is_none_or(|&(s, _, _)| s != start)
        {
            self.code_modules
                .insert(pos, (start, end, Arc::clone(compiled)));
        }
    }

    /// Registers a standalone Cranelift [`OsrEntry`] arena in `self.code_ranges`
    /// and retains it until `Store::drop` so traps (`SIGSEGV`/`SIGILL`) inside
    /// OSR code unwind identically to normal Cranelift modules.
    pub(super) fn register_osr_entry(&mut self, entry: &Arc<OsrEntry>) {
        let start = entry.arena().base() as u64;
        let end = entry.arena().end() as u64;
        let traps = entry.traps();
        let code_range = CodeRange {
            start,
            end,
            trap_table: if traps.is_empty() {
                ptr::null()
            } else {
                traps.as_ptr()
            },
            trap_count: traps.len(),
            fuel_in_r13: 0,
            _pad: [0; 7],
        };
        if !self.code_ranges.contains(&code_range) {
            self.code_ranges.push(code_range);
        }
        self.osr_code_arenas.push(Arc::clone(entry));
        self.sync_runtime_pointers();
    }

    /// Drains any completed background OSR entries and auto-upgraded multi-function
    /// modules into live instance state, enforcing `max_osr_code_bytes`.
    pub(super) fn drain_osr_mailbox(&mut self) {
        if !self.osr_mailbox.has_ready.load(Ordering::Acquire) {
            return;
        }
        let items = self.osr_mailbox.take_ready();
        for item in items {
            match item {
                OsrJobResult::Osr {
                    inst_idx,
                    func_idx,
                    loop_pc,
                    entry,
                    elapsed_ns,
                    mapped_bytes,
                    finished_job,
                } => {
                    if inst_idx >= self.instances.len() {
                        continue;
                    }
                    if finished_job {
                        self.instances[inst_idx].osr_in_flight = false;
                        if entry.is_none() && self.instances[inst_idx].compiled.fuel_in_r13() {
                            self.instances[inst_idx].osr_module_upgrade_requested = false;
                        }
                    }
                    let Some(osr_entry) = entry else {
                        self.instances[inst_idx]
                            .osr_sites_state
                            .insert((func_idx, loop_pc), OsrSiteState::Ineligible);
                        continue;
                    };
                    if !try_reserve_code_bytes(
                        &self.shared_code_bytes,
                        self.max_osr_code_bytes,
                        mapped_bytes,
                    ) {
                        self.instances[inst_idx]
                            .osr_sites_state
                            .insert((func_idx, loop_pc), OsrSiteState::Ineligible);
                        continue;
                    }
                    self.register_osr_entry(&osr_entry);
                    if debug_tierup() {
                        eprintln!(
                            "shoken[tierup]: installed OSR entry inst={inst_idx} fn={func_idx} loop_pc={loop_pc} x64={}B time={:.2}ms",
                            osr_entry.code_len(),
                            elapsed_ns as f64 / 1e6
                        );
                    }
                    self.instances[inst_idx]
                        .osr_sites_state
                        .insert((func_idx, loop_pc), OsrSiteState::Ready(osr_entry));
                }
                OsrJobResult::ModuleUpgrade {
                    inst_idx,
                    module,
                    elapsed_ns,
                    mapped_bytes,
                } => {
                    if inst_idx >= self.instances.len() {
                        continue;
                    }
                    self.instances[inst_idx].osr_in_flight = false;
                    let Some(module) = module else {
                        continue;
                    };
                    if !self.instances[inst_idx].compiled.fuel_in_r13() {
                        continue;
                    }
                    if !try_reserve_code_bytes(
                        &self.shared_code_bytes,
                        self.max_osr_code_bytes,
                        mapped_bytes,
                    ) {
                        continue;
                    }
                    let inst_id = InstanceId {
                        store_id: self.id,
                        id: inst_idx as u32,
                    };
                    if self
                        .upgrade_instance_code(inst_id, Arc::clone(&module))
                        .is_ok()
                    {
                        if debug_tierup() {
                            eprintln!(
                                "shoken[tierup]: auto-upgraded hot T1 module inst={inst_idx} x64={}B time={:.2}ms",
                                module.code_len(),
                                elapsed_ns as f64 / 1e6
                            );
                        }
                    } else {
                        self.shared_code_bytes
                            .fetch_sub(mapped_bytes, Ordering::AcqRel);
                    }
                }
            }
        }
    }

    /// Evaluates hot-loop OSR state at a T1 loop fuel refill.
    ///
    /// - If a compiled [`OsrEntry`] for `(inst_idx, func_idx, loop_pc)` is ready,
    ///   snapshots the T1 frame's locals and operand stack into `self.osr_state_buf`
    ///   and returns `Some((bridge_fn, state_ptr))` for immediate transition.
    /// - Otherwise, accumulates fuel toward `osr_fuel_threshold` and enqueues a
    ///   targeted background OSR compile once reached.
    ///
    /// # Safety
    /// `frame_rbp` must be the active T1 frame pointer for `inst_idx` at `site_id`,
    /// with `live_r14` and `live_r15` holding any pinned locals.
    pub(super) unsafe fn prepare_osr_transition(
        &mut self,
        inst_idx: usize,
        site_id: u32,
        frame_rbp: u64,
        live_r14: u64,
        live_r15: u64,
        fuel_grant: u64,
    ) -> Option<(
        unsafe extern "C" fn(*mut VmCtx, *const u64) -> u64,
        *const u64,
    )> {
        if !self.osr_enabled {
            return None;
        }
        self.drain_osr_mailbox();

        let inst = self.instances.get_mut(inst_idx)?;
        let site = *inst
            .t1_osr_module
            .as_ref()?
            .osr_sites()
            .get(site_id as usize)?;
        let key = (site.func_idx, site.loop_pc);

        if let Some(state) = inst.osr_sites_state.get(&key) {
            return match state {
                OsrSiteState::Ready(entry) => {
                    let bridge_fn = entry.bridge_fn();
                    let num_locals = site.num_locals as usize;
                    let stack_height = site.stack_height as usize;
                    let total_slots = num_locals + stack_height;
                    self.osr_state_buf.clear();
                    self.osr_state_buf.reserve(total_slots);
                    for i in 0..num_locals {
                        let val = if (i as u32) == site.pinned_r14 {
                            live_r14
                        } else if (i as u32) == site.pinned_r15 {
                            live_r15
                        } else {
                            let off = site.local_base_off - (i as i32) * 8;
                            // SAFETY: T1 prologue allocated 8-byte slot at `rbp + off`.
                            unsafe {
                                *(frame_rbp.wrapping_add_signed(i64::from(off)) as *const u64)
                            }
                        };
                        self.osr_state_buf.push(val);
                    }
                    for s in 0..stack_height {
                        let off = site.local_base_off - ((num_locals + s) as i32) * 8;
                        // SAFETY: `flush_all()` spilled stack slot `s` to `rbp + off`.
                        let val = unsafe {
                            *(frame_rbp.wrapping_add_signed(i64::from(off)) as *const u64)
                        };
                        self.osr_state_buf.push(val);
                    }
                    self.osr_entries_count = self.osr_entries_count.saturating_add(1);
                    if debug_tierup() {
                        eprintln!(
                            "shoken[tierup]: OSR enter inst={inst_idx} fn={} loop_pc={} locals={num_locals} stack={stack_height}",
                            site.func_idx, site.loop_pc
                        );
                    }
                    debug_assert_ne!(self.osr_state_buf.as_ptr() as usize, 0);
                    Some((bridge_fn, self.osr_state_buf.as_ptr()))
                }
                OsrSiteState::Compiling | OsrSiteState::Ineligible => None,
            };
        }

        inst.t1_loop_fuel = inst.t1_loop_fuel.saturating_add(fuel_grant);
        if inst.t1_loop_fuel < self.osr_fuel_threshold || inst.osr_in_flight {
            return None;
        }
        let used_bytes = self.shared_code_bytes.load(Ordering::Acquire);
        let rem_bytes = self.max_osr_code_bytes.saturating_sub(used_bytes);
        if rem_bytes < OSR_CODE_PAGE_BYTES {
            inst.osr_sites_state.insert(key, OsrSiteState::Ineligible);
            return None;
        }
        let Some(validated) = inst
            .t1_osr_module
            .as_ref()
            .and_then(|m| m.validated())
            .cloned()
        else {
            inst.osr_sites_state.insert(key, OsrSiteState::Ineligible);
            return None;
        };
        if !self.osr_mailbox.try_reserve_slot() {
            return None;
        }
        let want_module_upgrade = inst.compiled.fuel_in_r13()
            && !inst.osr_module_upgrade_requested
            && validated.module().codes.len() > 1;
        if want_module_upgrade {
            inst.osr_module_upgrade_requested = true;
        }
        inst.osr_in_flight = true;
        inst.osr_sites_state.insert(key, OsrSiteState::Compiling);

        let mailbox = Arc::clone(&self.osr_mailbox);
        let func_idx = site.func_idx;
        let loop_pc = site.loop_pc;
        let submitted = submit_bg_compile(move || {
            if mailbox.cancelled.load(Ordering::Acquire) {
                mailbox.cancel_slot();
                return;
            }
            let t0 = Instant::now();
            let osr_res = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                compile_osr_entry(&validated, func_idx, loop_pc, rem_bytes)
            }));
            let (entry, mapped_bytes) = match osr_res {
                Ok(Ok(Some(e))) => {
                    let mapped = e
                        .arena()
                        .end()
                        .saturating_sub(e.arena().base() as usize)
                        .max(OSR_CODE_PAGE_BYTES);
                    (Some(e), mapped)
                }
                _ => (None, 0),
            };
            let elapsed_ns = t0.elapsed().as_nanos().min(u64::MAX as u128) as u64;
            let do_mod_upgrade = want_module_upgrade
                && entry.is_some()
                && !mailbox.cancelled.load(Ordering::Acquire)
                && rem_bytes > mapped_bytes;
            // Publish the targeted OSR entry FIRST so the hot loop promotes immediately
            // without waiting for cold sibling functions in the module.
            mailbox.push_result(
                OsrJobResult::Osr {
                    inst_idx,
                    func_idx,
                    loop_pc,
                    entry,
                    elapsed_ns,
                    mapped_bytes,
                    finished_job: !do_mod_upgrade,
                },
                !do_mod_upgrade,
            );
            if do_mod_upgrade {
                let t1 = Instant::now();
                let mod_rem = rem_bytes.saturating_sub(mapped_bytes);
                let cfg = CompileConfig {
                    max_code_bytes: mod_rem,
                    ..CompileConfig::default()
                };
                let mod_res = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                    CompiledModule::compile_cranelift_only_with_cache(validated, cfg, None, None)
                }));
                match mod_res {
                    Ok(Ok(Some(module))) => {
                        let mod_elapsed = t1.elapsed().as_nanos().min(u64::MAX as u128) as u64;
                        let mod_mapped = module
                            .arena()
                            .end()
                            .saturating_sub(module.arena().base() as usize)
                            .max(OSR_CODE_PAGE_BYTES);
                        mailbox.push_result(
                            OsrJobResult::ModuleUpgrade {
                                inst_idx,
                                module: Some(module),
                                elapsed_ns: mod_elapsed,
                                mapped_bytes: mod_mapped,
                            },
                            true,
                        );
                    }
                    _ => {
                        mailbox.push_result(
                            OsrJobResult::ModuleUpgrade {
                                inst_idx,
                                module: None,
                                elapsed_ns: 0,
                                mapped_bytes: 0,
                            },
                            true,
                        );
                    }
                }
            }
        });
        if !submitted {
            self.osr_mailbox.cancel_slot();
            if let Some(inst) = self.instances.get_mut(inst_idx) {
                inst.osr_in_flight = false;
                inst.osr_sites_state.remove(&key);
                if want_module_upgrade {
                    inst.osr_module_upgrade_requested = false;
                }
            }
        } else if debug_tierup() {
            eprintln!(
                "shoken[tierup]: queued OSR inst={inst_idx} fn={func_idx} loop_pc={loop_pc} mod_upgrade={want_module_upgrade}"
            );
        }
        None
    }

    /// Returns `true` if `inst` is already backed by Cranelift Tier-2 code.
    #[inline]
    pub(crate) fn instance_is_optimized(&self, inst: InstanceId) -> bool {
        inst.store_id == self.id
            && self
                .instances
                .get(inst.id as usize)
                .is_some_and(|st| !st.compiled.fuel_in_r13())
    }

    /// Returns the currently active [`CompiledModule`] backing `inst`.
    #[inline]
    pub(crate) fn instance_compiled(&self, inst: InstanceId) -> Option<Arc<CompiledModule>> {
        if inst.store_id != self.id {
            return None;
        }
        self.instances
            .get(inst.id as usize)
            .map(|st| Arc::clone(&st.compiled))
    }

    /// Returns total mid-loop OSR transitions performed by this store.
    pub fn osr_entries(&self) -> u64 {
        self.osr_entries_count
    }

    /// Binds this store's OSR / auto-upgrade code accounting to the domain's
    /// shared dynamic-code byte counter and cumulative limit.
    pub(crate) fn set_shared_code_budget(&mut self, counter: Arc<AtomicUsize>, limit: usize) {
        self.shared_code_bytes = counter;
        self.max_osr_code_bytes = limit;
    }

    /// Binary-searches live and retired compiled arenas for `pc` (`[start, end]`).
    #[inline]
    pub(super) fn find_code_module(&self, pc: u64) -> Option<(u64, &Arc<CompiledModule>)> {
        let idx = self.code_modules.partition_point(|&(s, _, _)| s <= pc);
        if idx == 0 {
            return None;
        }
        let (start, end, ref compiled) = self.code_modules[idx - 1];
        if pc <= end {
            Some((start, compiled))
        } else {
            None
        }
    }

    /// Checks whether `func` matches `expected` canonical function type,
    /// including structural matching for standalone host functions.
    #[inline]
    pub(super) fn func_matches_type(&self, func: &FuncEntity, expected: CanonicalTypeId) -> bool {
        self.types.is_subtype_id(func.canon_type_id, expected)
            || (func.is_standalone_host
                && self
                    .types
                    .is_standalone_structural_match(&func.canon_ty, expected))
    }

    /// Grows table `table_addr` by `delta` slots initialized to `fill`, enforcing
    /// both per-table max and store-wide `max_table_elements`. Returns previous len.
    pub(super) fn grow_table_raw(
        &mut self,
        table_addr: u32,
        delta: u32,
        fill: RawVal,
    ) -> Result<u32, LinkError> {
        let tab = self
            .tables
            .get(table_addr as usize)
            .filter(|t| !t.released)
            .ok_or(LinkError::Memory(MemoryError::LimitExceeded))?;
        let old_len = tab.elems().len();
        let new_len = (old_len as u64)
            .checked_add(u64::from(delta))
            .ok_or(LinkError::Memory(MemoryError::LimitExceeded))?;
        if new_len > u64::from(u32::MAX) || tab.max.is_some_and(|m| new_len > m) {
            return Err(LinkError::Memory(MemoryError::LimitExceeded));
        }
        let new_total = self
            .total_table_elements
            .checked_add(delta)
            .ok_or(LinkError::Memory(MemoryError::LimitExceeded))?;
        if new_total > self.max_table_elements {
            return Err(LinkError::Memory(MemoryError::LimitExceeded));
        }
        let tab = &mut self.tables[table_addr as usize];
        tab.try_reserve_elems(delta as usize, false)
            .map_err(|_| LinkError::Memory(MemoryError::LimitExceeded))?;
        tab.resize_elems(new_len as usize, fill, &self.func_entries);
        self.total_table_elements = new_total;
        self.sync_runtime_pointers();
        Ok(old_len as u32)
    }

    #[cfg(test)]
    pub(crate) fn test_reserve_table_capacity(
        &mut self,
        th: TableHandle,
        additional: usize,
    ) -> Result<(), std::collections::TryReserveError> {
        self.tables[th.id as usize].try_reserve_elems(additional, false)
    }

    #[inline]
    pub(super) fn is_func_ref_table(&self, canon: CanonRefType) -> bool {
        match canon.heap {
            CanonHeapType::Func | CanonHeapType::NoFunc => true,
            CanonHeapType::Canonical(cid) => {
                self.types.get(cid).is_some_and(|e| e.as_func().is_some())
            }
            _ => false,
        }
    }

    /// Walks a native x86-64 JIT frame pointer chain from `(cur_rbp, cur_ret_pc)`
    /// up to `enter_jit_ret_addr()`, marking every live GC-traceable slot listed
    /// in each frame's PC-indexed [`crate::compile::StackMapEntry`].
    ///
    /// # Safety
    /// `(cur_rbp, cur_ret_pc)` must point to a live compiled WASM frame on an
    /// active or suspended stack belonging to this store.
    pub(super) unsafe fn trace_jit_chain(&mut self, mut cur_rbp: u64, mut cur_ret_pc: u64) {
        let enter_ret = enter_jit_ret_addr();
        while cur_rbp != 0 && cur_ret_pc != 0 && cur_ret_pc != enter_ret {
            // Look up `cur_ret_pc` across both live and retired arenas so active
            // T1 frames remain precisely GC-traced even after in-place Tier-2 upgrade.
            let found_offsets: Option<Vec<i32>> = self
                .find_code_module(cur_ret_pc)
                .filter(|&(_, c)| c.fuel_in_r13())
                .and_then(|(code_base, compiled)| {
                    let rel_pc = (cur_ret_pc - code_base) as u32;
                    compiled.find_stack_map(rel_pc).map(<[i32]>::to_vec)
                });
            if let Some(offsets) = found_offsets {
                for off in offsets {
                    // SAFETY: `cur_rbp` is a live JIT frame pointer and `off` is a compiler-emitted
                    // stack-map offset for a rooted `RawVal` slot inside that frame.
                    let raw_bits =
                        unsafe { *(cur_rbp.wrapping_add_signed(i64::from(off)) as *const u64) };
                    self.gc.mark_raw(RawVal(raw_bits));
                }
            }
            // SAFETY: SysV x86-64 JIT frame chain stores saved caller `rbp` at `[cur_rbp]`
            // and return PC at `[cur_rbp + 8]`.
            let prev_rbp = unsafe { *(cur_rbp as *const u64) };
            // SAFETY: Return address slot sits immediately above saved `rbp` in the live JIT frame.
            let prev_ret_pc = unsafe { *(cur_rbp.wrapping_add(8) as *const u64) };
            cur_rbp = prev_rbp;
            cur_ret_pc = prev_ret_pc;
        }
    }

    /// Converts an internal ABI [`ValSlot`] of canonical type `ty` into a
    /// public [`Val`].
    pub(crate) fn slot_to_val(&self, ty: CanonValType, slot: ValSlot) -> Val {
        let bits = slot.lo;
        let raw = RawVal(bits);
        match ty {
            CanonValType::I32 => Val::I32(bits as i32),
            CanonValType::I64 => Val::I64(bits as i64),
            CanonValType::F32 => Val::F32(f32::from_bits(bits as u32)),
            CanonValType::F64 => Val::F64(f64::from_bits(bits)),
            CanonValType::V128 => Val::V128(slot.as_u128()),
            CanonValType::Ref(rt) => match self.types.top_heap_type(rt.heap) {
                Some(CanonHeapType::Func) => {
                    if raw.is_null_ref() {
                        Val::FuncRef(None)
                    } else {
                        Val::FuncRef(Some(bits as u32))
                    }
                }
                Some(CanonHeapType::Exn) => {
                    if raw.is_null_ref() {
                        Val::ExnRef(None)
                    } else {
                        Val::ExnRef(Some(ExnRef {
                            store_id: self.id,
                            id: bits as u32,
                        }))
                    }
                }
                Some(CanonHeapType::Extern) => {
                    if raw.is_null_ref() {
                        Val::ExternRef(None)
                    } else if let Some(GcObjKind::HostExtern(v)) = self.gc.get(raw).map(|o| &o.kind)
                    {
                        Val::ExternRef(Some(*v))
                    } else {
                        Val::GcRef(Some(GcRef {
                            store_id: self.id,
                            raw,
                            externalized: true,
                        }))
                    }
                }
                Some(CanonHeapType::Any) | None => {
                    if raw.is_null_ref() {
                        Val::GcRef(None)
                    } else if let Some(i31) = decode_i31(raw) {
                        Val::I31(i31)
                    } else {
                        Val::GcRef(Some(GcRef {
                            store_id: self.id,
                            raw,
                            externalized: false,
                        }))
                    }
                }
                _ => Val::GcRef(None),
            },
        }
    }

    /// Validates a host-supplied [`Val`] against canonical expected type
    /// `expected` (and public `expected_vt` for error reporting) without
    /// mutating the store.
    pub(super) fn validate_val_canon(
        &self,
        index: usize,
        val: Val,
        expected: CanonValType,
        expected_vt: ValType,
    ) -> Result<(), LinkError> {
        match (val, expected) {
            (Val::I32(_), CanonValType::I32)
            | (Val::I64(_), CanonValType::I64)
            | (Val::F32(_), CanonValType::F32)
            | (Val::F64(_), CanonValType::F64)
            | (Val::V128(_), CanonValType::V128) => Ok(()),
            (Val::FuncRef(opt), CanonValType::Ref(rt))
                if self.types.top_heap_type(rt.heap) == Some(CanonHeapType::Func) =>
            {
                match opt {
                    None => {
                        if rt.nullable {
                            Ok(())
                        } else {
                            Err(LinkError::ArgumentTypeMismatch {
                                index,
                                expected: expected_vt,
                                found: val.val_type(),
                            })
                        }
                    }
                    Some(func_idx) => {
                        let Some(func) = self.funcs.get(func_idx as usize) else {
                            return Err(LinkError::InvalidFuncRef {
                                index,
                                func_idx,
                                total_funcs: self.funcs.len(),
                            });
                        };
                        let matched = match rt.heap {
                            CanonHeapType::Canonical(target_cid) => {
                                self.func_matches_type(func, target_cid)
                            }
                            other => self.types.is_subtype_heap(
                                CanonHeapType::Canonical(func.canon_type_id),
                                other,
                            ),
                        };
                        if matched {
                            Ok(())
                        } else {
                            Err(LinkError::ArgumentTypeMismatch {
                                index,
                                expected: expected_vt,
                                found: val.val_type(),
                            })
                        }
                    }
                }
            }
            (Val::ExnRef(opt), CanonValType::Ref(rt))
                if self.types.top_heap_type(rt.heap) == Some(CanonHeapType::Exn) =>
            {
                match opt {
                    None => {
                        if rt.nullable {
                            Ok(())
                        } else {
                            Err(LinkError::ArgumentTypeMismatch {
                                index,
                                expected: expected_vt,
                                found: val.val_type(),
                            })
                        }
                    }
                    Some(exn) => {
                        if exn.store_id != self.id || !self.exns.contains(exn.id) {
                            Err(LinkError::InvalidExnRef { index })
                        } else if rt.heap == CanonHeapType::NoExn {
                            Err(LinkError::ArgumentTypeMismatch {
                                index,
                                expected: expected_vt,
                                found: val.val_type(),
                            })
                        } else {
                            Ok(())
                        }
                    }
                }
            }
            (Val::ExternRef(opt), CanonValType::Ref(rt))
                if self.types.top_heap_type(rt.heap) == Some(CanonHeapType::Extern) =>
            {
                match opt {
                    None => {
                        if rt.nullable {
                            Ok(())
                        } else {
                            Err(LinkError::ArgumentTypeMismatch {
                                index,
                                expected: expected_vt,
                                found: val.val_type(),
                            })
                        }
                    }
                    Some(raw) => {
                        if raw == NULL_REF {
                            Err(LinkError::InvalidExternRef { index })
                        } else if rt.heap == CanonHeapType::NoExtern {
                            Err(LinkError::ArgumentTypeMismatch {
                                index,
                                expected: expected_vt,
                                found: val.val_type(),
                            })
                        } else {
                            Ok(())
                        }
                    }
                }
            }
            (Val::GcRef(Some(r)), CanonValType::Ref(rt))
                if self.types.top_heap_type(rt.heap) == Some(CanonHeapType::Extern) =>
            {
                if !r.externalized || r.store_id != self.id || !self.gc.is_live_ref(r.raw) {
                    return Err(LinkError::InvalidGcRef { index });
                }
                if rt.heap == CanonHeapType::NoExtern {
                    return Err(LinkError::ArgumentTypeMismatch {
                        index,
                        expected: expected_vt,
                        found: val.val_type(),
                    });
                }
                Ok(())
            }
            (Val::I31(_), CanonValType::Ref(rt))
                if self.types.top_heap_type(rt.heap) == Some(CanonHeapType::Any) =>
            {
                if self.types.is_subtype_heap(CanonHeapType::I31, rt.heap) {
                    Ok(())
                } else {
                    Err(LinkError::ArgumentTypeMismatch {
                        index,
                        expected: expected_vt,
                        found: val.val_type(),
                    })
                }
            }
            (Val::GcRef(opt), CanonValType::Ref(rt))
                if self.types.top_heap_type(rt.heap) == Some(CanonHeapType::Any) =>
            {
                match opt {
                    None => {
                        if rt.nullable {
                            Ok(())
                        } else {
                            Err(LinkError::ArgumentTypeMismatch {
                                index,
                                expected: expected_vt,
                                found: val.val_type(),
                            })
                        }
                    }
                    Some(r) => {
                        if r.externalized || r.store_id != self.id || !self.gc.is_live_ref(r.raw) {
                            return Err(LinkError::InvalidGcRef { index });
                        }
                        if self.gc.ref_matches_heap(r.raw, false, rt.heap, &self.types) {
                            Ok(())
                        } else {
                            Err(LinkError::ArgumentTypeMismatch {
                                index,
                                expected: expected_vt,
                                found: val.val_type(),
                            })
                        }
                    }
                }
            }
            _ => Err(LinkError::ArgumentTypeMismatch {
                index,
                expected: expected_vt,
                found: val.val_type(),
            }),
        }
    }

    /// Converts an already-validated public [`Val`] into its internal ABI
    /// [`ValSlot`], boxing host `Val::ExternRef(Some(v))` values into `GcHeap`.
    pub(super) fn val_to_slot_checked(&mut self, val: Val) -> Result<ValSlot, LinkError> {
        match val {
            Val::ExternRef(Some(v)) => {
                if self.gc.should_collect(crate::gc::OBJECT_HEADER_BYTES) {
                    self.collect_gc();
                }
                let raw = self
                    .gc
                    .alloc_host_extern(v)
                    .map_err(|_| LinkError::GcQuotaExceeded)?;
                Ok(ValSlot::from_raw(raw))
            }
            other => Ok(other.to_slot()),
        }
    }

    /// Registers a typed host function in this store and returns its [`FuncHandle`].
    ///
    /// Rejects module-local concrete heap types (`HeapType::Concrete`) with
    /// [`LinkError::ArgumentTypeMismatch`].
    pub fn new_func<F>(
        &mut self,
        params: Vec<ValType>,
        results: Vec<ValType>,
        func: F,
    ) -> Result<FuncHandle, LinkError>
    where
        F: Fn(&mut HostCaller<'_>, &[Val], &mut [Val]) -> Result<(), HostError>
            + Send
            + Sync
            + 'static,
    {
        self.register_host_func(FuncType { params, results }, Arc::new(func))
    }

    pub(super) fn intern_standalone_func_type(
        &mut self,
        ty: &FuncType,
    ) -> Result<(CanonicalTypeId, CanonFuncType), LinkError> {
        let cft = self.types.resolve_standalone_func_type(ty).map_err(|_| {
            let bad = ty
                .params
                .iter()
                .chain(ty.results.iter())
                .copied()
                .find(|t| matches!(t.as_ref_type().map(|r| r.heap), Some(HeapType::Concrete(_))))
                .unwrap_or(ValType::FUNCREF);
            LinkError::ArgumentTypeMismatch {
                index: 0,
                expected: ValType::FUNCREF,
                found: bad,
            }
        })?;
        let cid = self
            .types
            .register_func_type(ty)
            .map_err(|_| LinkError::Memory(MemoryError::LimitExceeded))?;
        Ok((cid, cft))
    }

    pub(super) fn push_func_entity_with_canon(
        &mut self,
        ty: FuncType,
        canon_type_id: CanonicalTypeId,
        canon_ty: CanonFuncType,
        is_standalone_host: bool,
        kind: FuncKind,
    ) -> u32 {
        let store_type_id = canon_type_id.as_u32();
        let entry = match &kind {
            FuncKind::Wasm {
                entry_ptr,
                clif_entry_ptr,
                vmctx,
                mem0_base,
            } => {
                let clif_delta = if clif_entry_ptr.is_null() {
                    0
                } else {
                    let delta = (*clif_entry_ptr as isize) - (*entry_ptr as isize);
                    i32::try_from(delta).unwrap_or(0)
                };
                FuncTableEntry {
                    entry_ptr: *entry_ptr,
                    vmctx: *vmctx,
                    mem0_base: *mem0_base,
                    store_type_id,
                    clif_delta,
                }
            }
            FuncKind::Host { .. } => FuncTableEntry {
                entry_ptr: ptr::null(),
                vmctx: ptr::null_mut(),
                mem0_base: ptr::null_mut(),
                store_type_id,
                clif_delta: 0,
            },
        };
        let addr = self.funcs.len() as u32;
        self.funcs.push(FuncEntity {
            ty,
            canon_type_id,
            canon_ty,
            is_standalone_host,
            kind,
        });
        self.func_entries.push(entry);
        self.store_rt.funcs_ptr = self.func_entries.as_ptr();
        self.store_rt.funcs_len = self.func_entries.len();
        addr
    }

    pub(super) fn register_host_func(
        &mut self,
        ty: FuncType,
        callback: HostCallback,
    ) -> Result<FuncHandle, LinkError> {
        let (cid, cft) = self.intern_standalone_func_type(&ty)?;
        let addr =
            self.push_func_entity_with_canon(ty, cid, cft, true, FuncKind::Host { callback });
        Ok(FuncHandle {
            store_id: self.id,
            id: addr,
        })
    }

    /// Allocates a standalone linear memory in this store within aggregate limits.
    pub fn new_memory(&mut self, ty: MemType) -> Result<MemoryHandle, LinkError> {
        validate_memory_limits(ty.limits)?;
        let min_pages = u32::try_from(ty.limits.min)
            .map_err(|_| LinkError::Memory(MemoryError::LimitExceeded))?;
        let new_total = self
            .total_memory_pages
            .checked_add(min_pages)
            .ok_or(LinkError::Memory(MemoryError::LimitExceeded))?;
        if new_total > self.max_memory_pages {
            return Err(LinkError::Memory(MemoryError::LimitExceeded));
        }
        let mem = LinearMemory::new_with_mode(
            ty.limits.is_64,
            ty.limits.min,
            ty.limits.max,
            self.max_memory_pages,
        )
        .map_err(LinkError::Memory)?;
        let view = MemoryView {
            base: mem.base_ptr(),
            byte_len: mem.byte_len(),
        };
        let slab_start = mem.base_ptr() as u64;
        let slab_end = slab_start.saturating_add(mem.slab_len() as u64);
        let addr = self.memories.len() as u32;
        self.memories.push(Box::new(MemoryEntity {
            view,
            mem,
            is_64: ty.limits.is_64,
            declared_max: ty.limits.max,
            released: false,
        }));
        self.mem_slabs.push(MemSlab {
            start: slab_start,
            end: slab_end,
        });
        self.total_memory_pages = new_total;
        self.sync_runtime_pointers();
        Ok(MemoryHandle {
            store_id: self.id,
            id: addr,
        })
    }

    /// Allocates a standalone table in this store initialized to `init`.
    pub fn new_table(&mut self, ty: TableType, init: Val) -> Result<TableHandle, LinkError> {
        validate_table_limits(ty.limits)?;
        let canon_rt = self.types.resolve_ref_type(ty.elem_type, &[]).ok_or(
            LinkError::ArgumentTypeMismatch {
                index: 0,
                expected: ValType::from_ref_type(ty.elem_type),
                found: init.val_type(),
            },
        )?;
        self.validate_val_canon(
            0,
            init,
            CanonValType::Ref(canon_rt),
            ValType::from_ref_type(ty.elem_type),
        )?;
        let min_elems = u32::try_from(ty.limits.min)
            .map_err(|_| LinkError::Memory(MemoryError::LimitExceeded))?;
        let new_total = self
            .total_table_elements
            .checked_add(min_elems)
            .ok_or(LinkError::Memory(MemoryError::LimitExceeded))?;
        if new_total > self.max_table_elements {
            return Err(LinkError::Memory(MemoryError::LimitExceeded));
        }
        let init_raw = self.val_to_slot_checked(init)?.as_raw();
        let len = min_elems as usize;
        let has_dispatch = self.is_func_ref_table(canon_rt);
        let mut elems = Vec::new();
        elems
            .try_reserve_exact(len)
            .map_err(|_| LinkError::Memory(MemoryError::LimitExceeded))?;
        let mut dispatch = Vec::new();
        if has_dispatch {
            dispatch
                .try_reserve_exact(len)
                .map_err(|_| LinkError::Memory(MemoryError::LimitExceeded))?;
            let ent = IndirectDispatchEntry::from_func_table(&self.func_entries, init_raw);
            dispatch.resize(len, ent);
        }
        elems.resize(len, init_raw);
        let addr = self.tables.len() as u32;
        self.tables.push(Table::new(
            ty.elem_type,
            canon_rt,
            ty.limits.is_64,
            ty.limits.max,
            elems,
            has_dispatch,
            dispatch,
        ));
        self.total_table_elements = new_total;
        Ok(TableHandle {
            store_id: self.id,
            id: addr,
        })
    }

    /// Allocates a standalone global in this store initialized to `init`.
    pub fn new_global(&mut self, ty: GlobalType, init: Val) -> Result<GlobalHandle, LinkError> {
        let canon_vt = self.types.resolve_val_type(ty.val_type, &[]).ok_or(
            LinkError::ArgumentTypeMismatch {
                index: 0,
                expected: ty.val_type,
                found: init.val_type(),
            },
        )?;
        self.validate_val_canon(0, init, canon_vt, ty.val_type)?;
        let slot = self.val_to_slot_checked(init)?;
        let addr = self.globals.len() as u32;
        self.globals.push(Box::new(GlobalEntity {
            val: slot,
            ty,
            canon_val_type: canon_vt,
            released: false,
        }));
        Ok(GlobalHandle {
            store_id: self.id,
            id: addr,
        })
    }

    /// Allocates a standalone WebAssembly exception tag in this store.
    ///
    /// Rejects module-local concrete heap types (`HeapType::Concrete`) with
    /// [`LinkError::ArgumentTypeMismatch`].
    pub fn new_tag(&mut self, params: Vec<ValType>) -> Result<TagHandle, LinkError> {
        let ft = FuncType {
            params: params.clone(),
            results: Vec::new(),
        };
        let (canon_type_id, cft) = self.intern_standalone_func_type(&ft)?;
        let addr = self.tags.len() as u32;
        self.tags.push(TagEntity {
            canon_type_id,
            is_standalone_host: true,
            params: Arc::from(params.into_boxed_slice()),
            canon_params: cft.params,
        });
        Ok(TagHandle {
            store_id: self.id,
            id: addr,
        })
    }

    /// Allocates a new WebAssembly exception instance in this store for `tag`
    /// carrying typed payload `fields`.
    pub fn new_exception(&mut self, tag: TagHandle, fields: &[Val]) -> Result<ExnRef, LinkError> {
        if tag.store_id != self.id {
            return Err(LinkError::ExportNotFound(format!("tag {}", tag.id)));
        }
        let Some(tag_entity) = self.tags.get(tag.id as usize) else {
            return Err(LinkError::ExportNotFound(format!("tag {}", tag.id)));
        };
        if fields.len() != tag_entity.params.len() {
            return Err(LinkError::ArgumentMismatch {
                expected: tag_entity.params.len(),
                found: fields.len(),
            });
        }
        let expected_vts: Vec<ValType> = tag_entity.params.to_vec();
        let expected_canons: Vec<CanonValType> = tag_entity.canon_params.to_vec();
        for (i, ((&val, &canon), &vt)) in fields
            .iter()
            .zip(expected_canons.iter())
            .zip(expected_vts.iter())
            .enumerate()
        {
            self.validate_val_canon(i, val, canon, vt)?;
        }
        let mut raw_fields = Vec::new();
        raw_fields
            .try_reserve_exact(fields.len())
            .map_err(|_| LinkError::Memory(MemoryError::LimitExceeded))?;
        // Root all validated `GcRef` inputs and each boxed `ExternRef` slot until
        // the exception is committed to `self.exns` so boxing field `k` cannot
        // collect earlier boxed fields or later unboxed `GcRef` fields.
        let temp_root_base = self.active_temp_roots.len();
        for &val in fields {
            if let Val::GcRef(Some(r)) = val {
                self.active_temp_roots.push(r.raw);
            }
        }
        for &val in fields {
            let slot = self.val_to_slot_checked(val).inspect_err(|_| {
                self.active_temp_roots.truncate(temp_root_base);
            })?;
            self.active_temp_roots.push(slot.as_raw());
            raw_fields.push(slot);
        }
        let alloc_res = self
            .exns
            .alloc(tag.id, raw_fields.into_boxed_slice())
            .map_err(LinkError::Memory);
        self.active_temp_roots.truncate(temp_root_base);
        let id = alloc_res?;
        Ok(ExnRef {
            store_id: self.id,
            id,
        })
    }

    /// Returns the [`TagHandle`] of an exception allocated in this store.
    pub fn exception_tag(&self, exn: ExnRef) -> Option<TagHandle> {
        if exn.store_id != self.id {
            return None;
        }
        self.exns.get(exn.id).map(|e| TagHandle {
            store_id: self.id,
            id: e.tag_addr,
        })
    }

    /// Returns the typed payload values of an exception allocated in this store.
    pub fn exception_fields(&self, exn: ExnRef) -> Option<Vec<Val>> {
        if exn.store_id != self.id {
            return None;
        }
        let e = self.exns.get(exn.id)?;
        let tag = self.tags.get(e.tag_addr as usize)?;
        Some(
            tag.canon_params
                .iter()
                .zip(e.fields.iter())
                .map(|(&ty, &slot)| self.slot_to_val(ty, slot))
                .collect(),
        )
    }

    /// Instantiates a compiled module in this store, resolving all imports and
    /// running the module's `start` function (if any).
    pub fn instantiate(
        &mut self,
        compiled: Arc<CompiledModule>,
        imports: &Imports,
    ) -> Result<InstanceId, LinkError> {
        let id = self.instantiate_unstarted(compiled, imports)?;
        self.run_start(id).map_err(LinkError::Trap)?;
        Ok(id)
    }

    /// Executes the `start` function of `inst` at most once.
    pub(crate) fn run_start(&mut self, inst: InstanceId) -> Result<(), Trap> {
        debug_assert_eq!(inst.store_id, self.id);
        let state = &mut self.instances[inst.id as usize];
        if state.start_executed {
            return Ok(());
        }
        state.start_executed = true;
        if let Some(start_idx) = state.compiled.start() {
            // Execute via `inst`'s compiled function pointer so an imported host
            // `start` function runs through `inst`'s stub with `inst`'s `VmCtx`
            // (preserving access to `inst`'s linear memories).
            self.exec_instance_func_idx_unchecked(inst, start_idx, &[], &mut [])?;
        }
        Ok(())
    }

    /// Replaces the compiled code backing a live instance in place (Tier-1 to
    /// Cranelift Tier-2 promotion), updating `funcs`, `func_entries`, and any
    /// cross-instance `import_targets` while retaining the previous
    /// [`CompiledModule`] in `retired_modules` so active frames never UAF.
    pub(crate) fn upgrade_instance_code(
        &mut self,
        inst: InstanceId,
        opt_compiled: Arc<CompiledModule>,
    ) -> Result<(), LinkError> {
        if inst.store_id != self.id {
            return Err(LinkError::ExportNotFound(format!("instance {}", inst.id)));
        }
        let inst_idx = inst.id as usize;
        let Some(state) = self.instances.get(inst_idx) else {
            return Err(LinkError::ExportNotFound(format!("instance {}", inst.id)));
        };
        let total_funcs = opt_compiled.func_ptrs().len();
        if total_funcs != state.func_addrs.len() {
            return Err(LinkError::ExportNotFound("func count mismatch".to_owned()));
        }
        let num_imported = match (opt_compiled.validated(), state.compiled.validated()) {
            (Some(new_v), Some(old_v))
                if new_v.num_imported_funcs() == old_v.num_imported_funcs() =>
            {
                new_v.num_imported_funcs()
            }
            _ => {
                return Err(LinkError::ExportNotFound(
                    "module metadata mismatch".to_owned(),
                ));
            }
        };

        // Register the new code arena's trap table & fuel ABI before exposing
        // any new entry pointers.
        self.register_code_module(&opt_compiled);
        // The old T1 `CompiledModule` stays alive in `self.code_modules` so active
        // T1 frames on the call stack continue to resolve stack maps and EH tables.
        self.instances[inst_idx].compiled = Arc::clone(&opt_compiled);

        let func_ptrs = opt_compiled.func_ptrs();
        let clif_deltas = opt_compiled.clif_deltas();
        let mut upgraded_any = false;

        for (func_idx, &entry_ptr) in func_ptrs.iter().enumerate().skip(num_imported) {
            let func_addr = self.instances[inst_idx].func_addrs[func_idx];
            let clif_delta = clif_deltas.get(func_idx).copied().unwrap_or(0);
            let clif_entry_ptr = if clif_delta == 0 {
                ptr::null()
            } else {
                entry_ptr.wrapping_offset(clif_delta as isize)
            };
            if let Some(ent) = self.funcs.get_mut(func_addr as usize)
                && let FuncKind::Wasm {
                    entry_ptr: ep,
                    clif_entry_ptr: cep,
                    ..
                } = &mut ent.kind
            {
                *ep = entry_ptr;
                *cep = clif_entry_ptr;
            }
            if let Some(ft_ent) = self.func_entries.get_mut(func_addr as usize) {
                ft_ent.entry_ptr = entry_ptr;
                ft_ent.clif_delta = clif_delta;
            }
            upgraded_any = true;
        }

        // Refresh cross-instance import caches and table direct-dispatch arrays
        // in O(1) per entry via `self.funcs` / `self.func_entries`.
        if upgraded_any {
            let funcs = &self.funcs;
            for other in &mut self.instances {
                for target in &mut other.import_targets {
                    if let Some(ent) = funcs.get(target.func_addr as usize)
                        && let FuncKind::Wasm {
                            entry_ptr,
                            clif_entry_ptr,
                            ..
                        } = ent.kind
                    {
                        target.entry_ptr = entry_ptr;
                        target.clif_entry_ptr = clif_entry_ptr;
                    }
                }
            }
            for tab in &mut self.tables {
                if !tab.released && tab.has_dispatch {
                    tab.refresh_dispatch(&self.func_entries);
                }
            }
        }

        self.sync_runtime_pointers();
        Ok(())
    }

    /// Looks up an export of `inst` by name.
    pub fn export(&self, inst: InstanceId, name: &str) -> Option<ExternVal> {
        if inst.store_id != self.id {
            return None;
        }
        let state = self.instances.get(inst.id as usize)?;
        let (kind, idx) = state.compiled.export(name)?;
        let idx = idx as usize;
        let store_id = self.id;
        Some(match kind {
            ExportKind::Func => ExternVal::Func(FuncHandle {
                store_id,
                id: state.func_addrs[idx],
            }),
            ExportKind::Table => ExternVal::Table(TableHandle {
                store_id,
                id: state.table_ids[idx],
            }),
            ExportKind::Memory => ExternVal::Memory(MemoryHandle {
                store_id,
                id: state.memory_ids[idx],
            }),
            ExportKind::Global => ExternVal::Global(GlobalHandle {
                store_id,
                id: state.global_ids[idx],
            }),
            ExportKind::Tag => ExternVal::Tag(TagHandle {
                store_id,
                id: state.tag_ids[idx],
            }),
        })
    }

    /// Returns all `(name, ExternVal)` exports of `inst`.
    pub fn exports(&self, inst: InstanceId) -> Vec<(String, ExternVal)> {
        if inst.store_id != self.id {
            return Vec::new();
        }
        let Some(state) = self.instances.get(inst.id as usize) else {
            return Vec::new();
        };
        let mut out = Vec::new();
        match state.compiled.backing() {
            CompiledBacking::Dynamic(d) => {
                for exp in &d.validated.module().exports {
                    if let Some(ev) = self.export(inst, &exp.name) {
                        out.push((exp.name.clone(), ev));
                    }
                }
            }
            CompiledBacking::Static(s) => {
                for exp in s.exports {
                    if let Some(ev) = self.export(inst, exp.name) {
                        out.push((exp.name.to_owned(), ev));
                    }
                }
            }
        }
        out
    }

    /// Reads the committed bytes of `mem`.
    pub fn memory(&self, mem: MemoryHandle) -> Option<&[u8]> {
        if mem.store_id != self.id {
            return None;
        }
        self.memories
            .get(mem.id as usize)
            .filter(|m| !m.released)
            .map(|m| m.mem.as_slice())
    }

    /// Mutably accesses the committed bytes of `mem`.
    pub fn memory_mut(&mut self, mem: MemoryHandle) -> Option<&mut [u8]> {
        if mem.store_id != self.id {
            return None;
        }
        self.memories
            .get_mut(mem.id as usize)
            .filter(|m| !m.released)
            .map(|m| m.mem.as_mut_slice())
    }

    /// Reads the current value of `global`.
    pub fn get_global(&self, global: GlobalHandle) -> Option<Val> {
        if global.store_id != self.id {
            return None;
        }
        let g = self
            .globals
            .get(global.id as usize)
            .filter(|g| !g.released)?;
        Some(self.slot_to_val(g.canon_val_type, g.val))
    }

    /// Writes a new value to a mutable `global`.
    pub fn set_global(&mut self, global: GlobalHandle, val: Val) -> Result<(), LinkError> {
        if global.store_id != self.id {
            return Err(LinkError::ExportNotFound(format!("global {}", global.id)));
        }
        let (mutable, canon_ty, val_ty) = {
            let g = self
                .globals
                .get(global.id as usize)
                .filter(|g| !g.released)
                .ok_or_else(|| LinkError::ExportNotFound(format!("global {}", global.id)))?;
            (g.ty.mutable, g.canon_val_type, g.ty.val_type)
        };
        if !mutable {
            return Err(LinkError::ImportTypeMismatch {
                module: String::new(),
                name: format!("immutable global {}", global.id),
            });
        }
        self.validate_val_canon(0, val, canon_ty, val_ty)?;
        let slot = self.val_to_slot_checked(val)?;
        self.globals[global.id as usize].val = slot;
        Ok(())
    }

    /// Reads a global exported from `inst` by name.
    pub fn get_export_global(&self, inst: InstanceId, export_name: &str) -> Result<Val, LinkError> {
        match self.export(inst, export_name) {
            Some(ExternVal::Global(h)) => Ok(self.get_global(h).expect("valid global handle")),
            _ => Err(LinkError::ExportNotFound(export_name.to_owned())),
        }
    }

    /// Invokes an exported function of `inst` by name.
    pub fn call(
        &mut self,
        inst: InstanceId,
        export_name: &str,
        args: &[Val],
    ) -> Result<Vec<Val>, LinkError> {
        if inst.store_id != self.id {
            return Err(LinkError::ExportNotFound(export_name.to_owned()));
        }
        let Some(state) = self.instances.get(inst.id as usize) else {
            return Err(LinkError::ExportNotFound(export_name.to_owned()));
        };
        let Some((ExportKind::Func, func_idx)) = state.compiled.export(export_name) else {
            return Err(LinkError::ExportNotFound(export_name.to_owned()));
        };
        let func_addr = state.func_addrs[func_idx as usize];
        let num_results = self.validate_func_call_args(func_addr, args)?;
        let mut results = vec![Val::I32(0); num_results];
        // Execute via `inst`'s compiled function table so a re-exported host
        // import runs with `inst`'s `VmCtx` and sees `inst`'s linear memories.
        self.exec_instance_func_idx_unchecked(inst, func_idx, args, &mut results)
            .map_err(LinkError::Trap)?;
        Ok(results)
    }

    /// Invokes a function handle in this store, allocating a result `Vec`.
    pub fn call_func(&mut self, func: FuncHandle, args: &[Val]) -> Result<Vec<Val>, LinkError> {
        if func.store_id != self.id {
            return Err(LinkError::InvalidFuncIndex(func.id));
        }
        let num_results = self.validate_func_call_args(func.id, args)?;
        let mut results = vec![Val::I32(0); num_results];
        self.exec_func_addr_unchecked(func.id, args, &mut results)
            .map_err(LinkError::Trap)?;
        Ok(results)
    }

    /// Invokes a function handle in this store, writing results into `results`.
    pub fn call_func_into(
        &mut self,
        func: FuncHandle,
        args: &[Val],
        results: &mut [Val],
    ) -> Result<(), LinkError> {
        if func.store_id != self.id {
            return Err(LinkError::InvalidFuncIndex(func.id));
        }
        let expected_results = self.validate_func_call_args(func.id, args)?;
        if results.len() != expected_results {
            return Err(LinkError::ResultMismatch {
                expected: expected_results,
                found: results.len(),
            });
        }
        self.exec_func_addr_unchecked(func.id, args, results)
            .map_err(LinkError::Trap)
    }

    /// Returns remaining total fuel (current slice + banked budget).
    pub fn fuel_remaining(&self) -> u64 {
        if self.store_rt.fuel_budget == u64::MAX {
            u64::MAX
        } else {
            self.store_rt
                .fuel_budget
                .saturating_add(self.store_rt.fuel_remaining)
        }
    }

    /// Returns total fuel units consumed so far (including under unlimited budgets).
    pub fn fuel_consumed(&self) -> u64 {
        self.store_rt
            .fuel_granted
            .saturating_sub(self.store_rt.fuel_remaining)
    }

    pub(super) fn sync_runtime_pointers(&mut self) {
        let self_ptr: *mut Self = &raw mut *self;
        self.store_rt.call_args = self.call_args.as_mut_ptr();
        self.store_rt.call_rets = self.call_rets.as_mut_ptr();
        self.store_rt.trap_frame = &raw mut *self.trap_frame;
        self.store_rt.store = self_ptr;
        self.store_rt.funcs_ptr = self.func_entries.as_ptr();
        self.store_rt.funcs_len = self.func_entries.len();
        self.trap_frame.code_ranges = self.code_ranges.as_ptr();
        self.trap_frame.code_range_count = self.code_ranges.len();
        self.trap_frame.mem_slabs = self.mem_slabs.as_ptr();
        self.trap_frame.mem_slab_count = self.mem_slabs.len();
    }

    #[inline]
    pub(super) fn apply_stack_bounds(&mut self, bounds: StackBounds) {
        self.trap_frame.stack_guard_start = bounds.guard_start;
        self.trap_frame.stack_guard_end = bounds.guard_end;
        self.store_rt.stack_limit = bounds.host_limit;
    }

    pub(super) fn validate_func_call_args(
        &self,
        func_addr: u32,
        args: &[Val],
    ) -> Result<usize, LinkError> {
        let entry = self
            .funcs
            .get(func_addr as usize)
            .ok_or(LinkError::InvalidFuncIndex(func_addr))?;
        if args.len() != entry.canon_ty.params.len() {
            return Err(LinkError::ArgumentMismatch {
                expected: entry.canon_ty.params.len(),
                found: args.len(),
            });
        }
        for (i, ((&arg, &canon_ty), &vt)) in args
            .iter()
            .zip(entry.canon_ty.params.iter())
            .zip(entry.ty.params.iter())
            .enumerate()
        {
            self.validate_val_canon(i, arg, canon_ty, vt)?;
        }
        Ok(entry.canon_ty.results.len())
    }

    pub(super) fn exec_func_addr_unchecked(
        &mut self,
        func_addr: u32,
        args: &[Val],
        results: &mut [Val],
    ) -> Result<(), Trap> {
        match self.funcs[func_addr as usize].kind {
            FuncKind::Wasm {
                entry_ptr,
                vmctx,
                mem0_base,
                ..
            } => self
                .exec_wasm_entry_unchecked(func_addr, entry_ptr, vmctx, mem0_base, args, results),
            FuncKind::Host { .. } => self.exec_host_func_direct(func_addr, args, results),
        }
    }

    /// Executes a function by local `(inst, func_idx)` via `inst`'s compiled `func_ptrs`
    /// (preserving `inst`'s `VmCtx` when invoking a re-exported or imported host callback).
    pub(super) fn exec_instance_func_idx_unchecked(
        &mut self,
        inst: InstanceId,
        func_idx: u32,
        args: &[Val],
        results: &mut [Val],
    ) -> Result<(), Trap> {
        debug_assert_eq!(inst.store_id, self.id);
        let state = &mut self.instances[inst.id as usize];
        let func_addr = state.func_addrs[func_idx as usize];
        let entry_ptr = state.compiled.func_ptrs()[func_idx as usize];
        let vmctx = &raw mut *state.ctx;
        let mem0_base = state.ctx.mem0_base;
        self.exec_wasm_entry_unchecked(func_addr, entry_ptr, vmctx, mem0_base, args, results)
    }

    pub(super) fn exec_host_func_direct(
        &mut self,
        func_addr: u32,
        args: &[Val],
        results: &mut [Val],
    ) -> Result<(), Trap> {
        let store_id = self.id;
        self.last_host_error = None;
        self.pending_trap = None;
        self.sync_runtime_pointers();

        let callback = {
            let entry = &self.funcs[func_addr as usize];
            let FuncKind::Host { callback } = &entry.kind else {
                unreachable!("checked Host");
            };
            for (slot, &ty) in results.iter_mut().zip(entry.ty.results.iter()) {
                *slot = Val::default_for(ty);
            }
            Arc::clone(callback)
        };
        let temp_root_base = self.active_temp_roots.len();
        for &arg in args {
            if let Val::GcRef(Some(r)) = arg {
                self.active_temp_roots.push(r.raw);
            }
        }
        let outcome = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let mut caller = HostCaller {
                store: self,
                caller_inst_id: None,
                caller_ctx: ptr::null_mut(),
            };
            callback(&mut caller, args, results)
        }));
        self.active_temp_roots.truncate(temp_root_base);
        if let Some(code) = self.pending_trap.take() {
            return Err(code.into_trap(None));
        }
        match outcome {
            Ok(Ok(())) => {
                let func = &self.funcs[func_addr as usize];
                for (i, ((&val, &canon_ty), &vt)) in results
                    .iter()
                    .zip(func.canon_ty.results.iter())
                    .zip(func.ty.results.iter())
                    .enumerate()
                {
                    if let Err(err) = self.validate_val_canon(i, val, canon_ty, vt) {
                        return Err(Trap::HostError(format!(
                            "host import invalid return: {err}"
                        )));
                    }
                }
                Ok(())
            }
            Ok(Err(err)) => match err.thrown_exception() {
                Some(exn) => {
                    if exn.store_id != store_id || !self.exns.contains(exn.id) {
                        return Err(Trap::HostError(
                            "host threw unknown exception handle".to_owned(),
                        ));
                    }
                    Err(Trap::UncaughtException(exn))
                }
                None => {
                    if self.store_rt.is_cancelled() {
                        Err(Trap::Cancelled)
                    } else {
                        Err(Trap::HostError(err.into_string()))
                    }
                }
            },
            Err(payload) => Err(Trap::HostError(format_panic_payload(payload))),
        }
    }

    pub(super) fn exec_wasm_entry_unchecked(
        &mut self,
        func_addr: u32,
        func_ptr: *const u8,
        vmctx_ptr: *mut VmCtx,
        mem0_base: *mut u8,
        args: &[Val],
        results: &mut [Val],
    ) -> Result<(), Trap> {
        ensure_thread_alt_stack().map_err(|e| Trap::HostError(e.to_string()))?;
        // Snapshot the outer `TrapFrame` recovery registers so re-entrant
        // execution (such as a dynamic module's `start` function inside
        // `OP_MODULE_INSTANTIATE`) restores the caller's live recovery context
        // instead of clobbering it or re-initializing `owned_stack`.
        let prev_tf = *self.trap_frame;
        let prev_sp_rbp = self.store_rt.gc_safepoint_rbp;
        let prev_sp_pc = self.store_rt.gc_safepoint_pc;
        let prev_host_err = if prev_tf.active != 0 {
            self.last_host_error.take()
        } else {
            None
        };
        let prev_pending_trap = if prev_tf.active != 0 {
            self.pending_trap.take()
        } else {
            None
        };
        let prev_pending_exn = if prev_tf.active != 0 {
            self.pending_exception.take()
        } else {
            None
        };
        let on_guarded_stack = self.on_external_fiber || prev_tf.active != 0;
        if !on_guarded_stack && self.owned_stack.is_none() {
            let stack = match FiberStack::new(self.stack_bytes) {
                Ok(s) => s,
                Err(e) => {
                    self.last_host_error = prev_host_err;
                    self.pending_trap = prev_pending_trap;
                    self.pending_exception = prev_pending_exn;
                    return Err(Trap::HostError(e.to_string()));
                }
            };
            self.apply_stack_bounds(stack.bounds());
            self.owned_stack = Some(stack);
        }
        self.store_rt.gc_safepoint_rbp = 0;
        self.store_rt.gc_safepoint_pc = 0;
        if self.call_args.len() < args.len().max(MIN_CALL_ARGS_SLOTS) {
            self.call_args
                .resize(args.len().max(MIN_CALL_ARGS_SLOTS), ValSlot::ZERO);
        }
        if self.call_rets.len() < results.len().max(MIN_CALL_RETS_SLOTS) {
            self.call_rets
                .resize(results.len().max(MIN_CALL_RETS_SLOTS), ValSlot::ZERO);
        }
        self.last_host_error = None;
        self.pending_trap = None;
        self.pending_exception = None;
        self.trap_frame.trapped_fuel_kind = crate::trap::TrappedFuelKind::None;
        self.trap_frame.trapped_fuel = 0;
        // Convert public args into ABI slots (boxing any `Val::ExternRef(Some)`).
        // Pre-root ALL validated `Val::GcRef` inputs before boxing any `ExternRef`
        // so boxing arg `i` cannot sweep a later unrooted `GcRef` arg `j > i`,
        // and root each converted slot until JIT enters.
        let temp_root_base = self.active_temp_roots.len();
        for &v in args {
            if let Val::GcRef(Some(r)) = v {
                self.active_temp_roots.push(r.raw);
            }
        }
        for (i, &v) in args.iter().enumerate() {
            let slot = match self.val_to_slot_checked(v) {
                Ok(s) => s,
                Err(e) => {
                    self.active_temp_roots.truncate(temp_root_base);
                    self.store_rt.gc_safepoint_rbp = prev_sp_rbp;
                    self.store_rt.gc_safepoint_pc = prev_sp_pc;
                    if prev_tf.active != 0 {
                        self.last_host_error = prev_host_err;
                        self.pending_trap = prev_pending_trap;
                        self.pending_exception = prev_pending_exn;
                    }
                    return Err(Trap::HostError(e.to_string()));
                }
            };
            self.call_args[i] = slot;
            self.active_temp_roots.push(slot.as_raw());
        }
        self.active_temp_roots.truncate(temp_root_base);
        let initial_fuel = self.store_rt.fuel_remaining;

        // Refresh all cached `StoreRuntime` / `TrapFrame` raw pointers AFTER all
        // `self` mutations so provenance is fresh under Stacked/Tree Borrows.
        self.sync_runtime_pointers();

        let code = if on_guarded_stack {
            let trap_frame_ptr = self.store_rt.trap_frame;
            let _trap_guard = TrapFrameGuard::activate(trap_frame_ptr);
            // SAFETY: Already executing on a guarded fiber stack.
            unsafe {
                (enter_jit_fn())(
                    trap_frame_ptr,
                    vmctx_ptr.cast::<u8>(),
                    func_ptr,
                    mem0_base,
                    initial_fuel,
                )
            }
        } else {
            let mut call_state = DirectCallArgs {
                caller_rsp: 0,
                trap_frame: self.store_rt.trap_frame,
                vmctx: vmctx_ptr.cast::<u8>(),
                func_ptr,
                mem0_base,
                initial_fuel,
                code: 0,
            };
            let stack = self.owned_stack.as_mut().expect("allocated above");
            let fiber_rsp =
                stack.init_frame(direct_call_fiber_entry, (&raw mut call_state).cast::<u8>());
            // Refresh `store_rt.store` after `self.owned_stack` borrow ends.
            self.store_rt.store = &raw mut *self;
            let trap_frame_ptr = self.store_rt.trap_frame;
            call_state.trap_frame = trap_frame_ptr;

            {
                let _trap_guard = TrapFrameGuard::activate(trap_frame_ptr);
                // SAFETY: Switches onto `self.owned_stack` for the duration of the guest call
                // and returns cleanly to `call_state.caller_rsp` after normal exit or trap.
                unsafe { fiber_switch(&raw mut call_state.caller_rsp, fiber_rsp) };
            }
            call_state.code
        };

        let trap_fuel_kind = self.trap_frame.trapped_fuel_kind;
        let trapped_fuel = self.trap_frame.trapped_fuel;
        self.trap_frame.trapped_fuel_kind = crate::trap::TrappedFuelKind::None;
        self.store_rt.gc_safepoint_rbp = prev_sp_rbp;
        self.store_rt.gc_safepoint_pc = prev_sp_pc;

        // Restore outer recovery context if this was a re-entrant call, preserving
        // any newly registered `code_ranges` / `mem_slabs`.
        if prev_tf.active != 0 {
            self.trap_frame.active = prev_tf.active;
            self.trap_frame.recover_rip = prev_tf.recover_rip;
            self.trap_frame.saved_rsp = prev_tf.saved_rsp;
            self.trap_frame.saved_rbp = prev_tf.saved_rbp;
            self.trap_frame.saved_rbx = prev_tf.saved_rbx;
            self.trap_frame.saved_r12 = prev_tf.saved_r12;
            self.trap_frame.saved_r13 = prev_tf.saved_r13;
            self.trap_frame.saved_r14 = prev_tf.saved_r14;
            self.trap_frame.saved_r15 = prev_tf.saved_r15;
            self.sync_runtime_pointers();
        } else {
            debug_assert!(self.active_jit_chains.is_empty());
            self.active_jit_chains.clear();
            self.active_temp_roots.clear();
        }

        if code != 0 {
            let tc = TrapCode::from_u64(code);
            match trap_fuel_kind {
                crate::trap::TrappedFuelKind::ExactR13 => {
                    self.store_rt.fuel_remaining = trapped_fuel;
                }
                crate::trap::TrappedFuelKind::ForfeitSlice
                    if self.store_rt.fuel_budget != u64::MAX =>
                {
                    // Forfeit the active uncharged slice on a Cranelift OOB SIGSEGV
                    // or trapping fcvt so leaf-loop functions cannot bypass metering.
                    self.store_rt.fuel_remaining = 0;
                }
                _ => {}
            }
            let inner_exn = self.pending_exception.take();
            let inner_err = self.last_host_error.take();
            if prev_tf.active != 0 {
                self.last_host_error = prev_host_err;
                if matches!(tc, TrapCode::OutOfFuel | TrapCode::Cancelled) {
                    self.pending_trap = Some(tc);
                } else {
                    self.pending_trap = prev_pending_trap;
                }
                self.pending_exception = prev_pending_exn;
            }
            if tc == TrapCode::UncaughtException {
                return Err(Trap::UncaughtException(
                    inner_exn.unwrap_or(ExnRef::INVALID),
                ));
            }
            return Err(tc.into_trap(inner_err));
        }
        if prev_tf.active != 0 {
            self.last_host_error = prev_host_err;
            self.pending_trap = prev_pending_trap;
            self.pending_exception = prev_pending_exn;
        }

        let func = &self.funcs[func_addr as usize];
        for (i, (slot, &ty)) in results
            .iter_mut()
            .zip(func.canon_ty.results.iter())
            .enumerate()
        {
            *slot = self.slot_to_val(ty, self.call_rets[i]);
        }
        Ok(())
    }

    /// Snapshots the currently executing fiber's trap recovery context, stack
    /// guard bounds, GC safepoint, and pending errors for cooperative switching.
    pub(crate) fn snapshot_fiber_ctx(&mut self) -> FiberExecSnapshot {
        FiberExecSnapshot {
            trap_frame: *self.trap_frame,
            stack_limit: self.store_rt.stack_limit,
            gc_safepoint_rbp: self.store_rt.gc_safepoint_rbp,
            gc_safepoint_pc: self.store_rt.gc_safepoint_pc,
            last_host_error: self.last_host_error.take(),
            pending_trap: self.pending_trap.take(),
            pending_exception: self.pending_exception.take(),
        }
    }

    /// Restores a previously snapshotted fiber context while keeping newly
    /// registered `code_ranges` and `mem_slabs` intact.
    pub(crate) fn restore_fiber_ctx(&mut self, snap: FiberExecSnapshot) {
        self.trap_frame.active = snap.trap_frame.active;
        self.trap_frame.recover_rip = snap.trap_frame.recover_rip;
        self.trap_frame.saved_rsp = snap.trap_frame.saved_rsp;
        self.trap_frame.saved_rbp = snap.trap_frame.saved_rbp;
        self.trap_frame.saved_rbx = snap.trap_frame.saved_rbx;
        self.trap_frame.saved_r12 = snap.trap_frame.saved_r12;
        self.trap_frame.saved_r13 = snap.trap_frame.saved_r13;
        self.trap_frame.saved_r14 = snap.trap_frame.saved_r14;
        self.trap_frame.saved_r15 = snap.trap_frame.saved_r15;
        self.trap_frame.stack_guard_start = snap.trap_frame.stack_guard_start;
        self.trap_frame.stack_guard_end = snap.trap_frame.stack_guard_end;
        self.store_rt.stack_limit = snap.stack_limit;
        self.store_rt.gc_safepoint_rbp = snap.gc_safepoint_rbp;
        self.store_rt.gc_safepoint_pc = snap.gc_safepoint_pc;
        self.last_host_error = snap.last_host_error;
        self.pending_trap = snap.pending_trap;
        self.pending_exception = snap.pending_exception;
        self.sync_runtime_pointers();
    }

    /// Initializes `Store` trap/stack state before entering a newly spawned
    /// cooperative sub-fiber on `bounds`.
    pub(crate) fn enter_fresh_sub_fiber_ctx(&mut self, bounds: StackBounds) {
        self.trap_frame.active = 0;
        self.apply_stack_bounds(bounds);
        self.store_rt.gc_safepoint_rbp = 0;
        self.store_rt.gc_safepoint_pc = 0;
        self.last_host_error = None;
        self.pending_trap = None;
        self.pending_exception = None;
        self.sync_runtime_pointers();
    }

    /// Moves the current fiber's `active_jit_chains` and `active_temp_roots`
    /// into suspended maps under `key` so WasmGC continues tracing them while
    /// another fiber runs and sub-fiber exits never clear sibling temp roots.
    pub(crate) fn suspend_active_jit_chain(&mut self, key: u32) {
        let chain = std::mem::take(&mut self.active_jit_chains);
        if !chain.is_empty() {
            self.suspended_jit_chains.insert(key, chain);
        }
        let temp_roots = std::mem::take(&mut self.active_temp_roots);
        if !temp_roots.is_empty() {
            self.suspended_temp_roots.insert(key, temp_roots);
        }
    }

    /// Restores `key`'s paused `active_jit_chains` and `active_temp_roots`.
    pub(crate) fn resume_active_jit_chain(&mut self, key: u32) {
        self.active_jit_chains = self.suspended_jit_chains.remove(&key).unwrap_or_default();
        self.active_temp_roots = self.suspended_temp_roots.remove(&key).unwrap_or_default();
    }

    /// Drops any suspended JIT chain and temp root metadata for a retired sub-fiber `key`.
    pub(crate) fn drop_suspended_jit_chain(&mut self, key: u32) {
        self.suspended_jit_chains.remove(&key);
        self.suspended_temp_roots.remove(&key);
    }

    /// Validates `args` against `func_addr`'s canonical signature, returning the
    /// expected result count.
    pub(crate) fn validate_func_args_for_fiber(
        &self,
        func_addr: u32,
        args: &[Val],
    ) -> Result<usize, LinkError> {
        self.validate_func_call_args(func_addr, args)
    }

    /// Resolves a mutable `i32` shadow stack-pointer global (`global 0`) for
    /// `inst_id`, returning its `Store` global address when present.
    pub(crate) fn instance_shadow_sp_global(&self, inst_id: InstanceId) -> Option<u32> {
        let gaddr = *self
            .instances
            .get(inst_id.id as usize)?
            .global_ids
            .first()?;
        let g = self.globals.get(gaddr as usize)?;
        if g.ty.mutable && g.ty.val_type == ValType::I32 {
            Some(gaddr)
        } else {
            None
        }
    }

    #[inline]
    pub(crate) fn read_i32_global_raw(&self, gaddr: u32) -> i32 {
        self.globals[gaddr as usize].val.lo as u32 as i32
    }

    #[inline]
    pub(crate) fn write_i32_global_raw(&mut self, gaddr: u32, val: i32) {
        self.globals[gaddr as usize].val = ValSlot::from_u64(u64::from(val as u32));
    }

    /// Executes a previously validated `func_addr` on the current guarded fiber
    /// stack and returns its result values.
    pub(crate) fn exec_sub_fiber_func(
        &mut self,
        func_addr: u32,
        args: &[Val],
        ret_count: usize,
    ) -> Result<Vec<Val>, Trap> {
        let mut results = vec![Val::I32(0); ret_count];
        self.exec_func_addr_unchecked(func_addr, args, &mut results)?;
        Ok(results)
    }
}

/// Live standalone WebAssembly module instance (ergonomic single-instance
/// wrapper over a [`Store`]).
pub struct Instance {
    pub(super) store: Box<Store>,
    pub(super) linked_ids: Vec<InstanceId>,
    pub(super) id: InstanceId,
}

impl Instance {
    /// Instantiates a compiled module with explicit default-deny `imports` and `config`,
    /// running the module's `start` function (if any) on a guarded fiber stack.
    pub fn instantiate(
        compiled: Arc<CompiledModule>,
        imports: &Imports,
        config: InstanceConfig,
    ) -> Result<Box<Self>, LinkError> {
        let mut instance = Self::instantiate_unstarted(compiled, imports, config)?;
        instance.run_start().map_err(LinkError::Trap)?;
        Ok(instance)
    }

    /// Links imports and allocates memories, globals, tables, and active segments
    /// without invoking the module's `start` function yet (used by [`crate::kernel::Kernel`]
    /// so `start` executes inside the scheduled domain fiber).
    pub(crate) fn instantiate_unstarted(
        compiled: Arc<CompiledModule>,
        imports: &Imports,
        config: InstanceConfig,
    ) -> Result<Box<Self>, LinkError> {
        let mut store = Box::new(Store::new(config));
        let id = store.instantiate_unstarted(compiled, imports)?;
        Ok(Box::new(Self {
            store,
            linked_ids: Vec::new(),
            id,
        }))
    }

    /// Instantiates `linked_modules` in order inside the same [`Store`],
    /// exposing each library's exports under its configured module name to
    /// subsequent libraries and the primary `compiled` module, without running
    /// any `start` functions yet.
    pub(crate) fn instantiate_unstarted_with_links(
        compiled: Arc<CompiledModule>,
        linked_modules: &[(String, Arc<CompiledModule>)],
        mut imports: Imports,
        config: InstanceConfig,
    ) -> Result<Box<Self>, LinkError> {
        let mut store = Box::new(Store::new(config));
        let mut linked_ids = Vec::with_capacity(linked_modules.len());
        for (mod_name, lib_mod) in linked_modules {
            let lib_id = store.instantiate_unstarted(Arc::clone(lib_mod), &imports)?;
            imports.add_instance(mod_name.clone(), &store, lib_id);
            linked_ids.push(lib_id);
        }
        let id = store.instantiate_unstarted(compiled, &imports)?;
        Ok(Box::new(Self {
            store,
            linked_ids,
            id,
        }))
    }

    /// Executes linked library `start` functions (in declaration order)
    /// followed by the primary module's `start` function, each at most once.
    pub(crate) fn run_start(&mut self) -> Result<(), Trap> {
        for &lib_id in &self.linked_ids {
            self.store.run_start(lib_id)?;
        }
        self.store.run_start(self.id)
    }

    /// Installs the kernel's atomic cancellation flag pointer on the store.
    pub(crate) fn set_cancelled_flag(&mut self, flag: *const AtomicBool) {
        self.store.store_rt.cancelled = flag;
    }

    /// Configures stack-guard bounds and host-headroom limit on this instance (used by fiber runner).
    pub(crate) fn set_stack_bounds(&mut self, bounds: StackBounds) {
        self.store.apply_stack_bounds(bounds);
        self.store.on_external_fiber = true;
    }

    /// Installs a fuel-slice preemption hook and opaque user data pointer (used by scheduler).
    pub(crate) fn set_fuel_yield_hook(
        &mut self,
        hook: Option<unsafe extern "C" fn(*mut VmCtx)>,
        user_data: *mut u8,
    ) {
        self.store.store_rt.fuel_yield_hook = hook;
        self.store.store_rt.yield_user_data = user_data;
    }

    /// Installs the lock-free background Tier-2 readiness flag and safepoint
    /// drain callback checked on fuel refills (used by scheduler).
    pub(crate) fn set_bg_drain_hook(
        &mut self,
        ready_flag: *const AtomicBool,
        hook: Option<unsafe extern "C" fn(*mut VmCtx)>,
    ) {
        self.store.store_rt.bg_ready_flag = ready_flag;
        self.store.store_rt.bg_drain_hook = hook;
    }

    /// Returns a raw pointer to this instance's [`TrapFrame`].
    pub(crate) fn trap_frame_ptr(&mut self) -> *mut TrapFrame {
        &raw mut *self.store.trap_frame
    }

    /// Mutable access to the underlying [`Store`] (used for cooperative sub-fiber teardown).
    pub(crate) fn store_mut(&mut self) -> &mut Store {
        &mut self.store
    }

    /// Returns remaining total fuel (current slice + banked budget).
    pub fn fuel_remaining(&self) -> u64 {
        self.store.fuel_remaining()
    }

    /// Returns total fuel units consumed so far (including under unlimited budgets).
    pub fn fuel_consumed(&self) -> u64 {
        self.store.fuel_consumed()
    }

    /// Returns total mid-loop OSR transitions performed by this instance's store.
    pub fn osr_entries(&self) -> u64 {
        self.store.osr_entries()
    }

    /// Binds OSR / auto-upgrade code accounting to a shared domain byte counter.
    pub(crate) fn set_shared_code_budget(&mut self, counter: Arc<AtomicUsize>, limit: usize) {
        self.store.set_shared_code_budget(counter, limit);
    }

    /// Reads linear memory `idx` bytes.
    pub fn memory(&self, idx: usize) -> Option<&[u8]> {
        let addr = *self.store.instances[self.id.id as usize]
            .memory_ids
            .get(idx)?;
        self.store.memory(MemoryHandle {
            store_id: self.store.id,
            id: addr,
        })
    }

    /// Mutably accesses linear memory `idx` bytes.
    pub fn memory_mut(&mut self, idx: usize) -> Option<&mut [u8]> {
        let addr = *self.store.instances[self.id.id as usize]
            .memory_ids
            .get(idx)?;
        self.store.memory_mut(MemoryHandle {
            store_id: self.store.id,
            id: addr,
        })
    }

    /// Reads a global variable by export name in O(1) time (dynamic) or binary search (static).
    pub fn get_global(&self, export_name: &str) -> Result<Val, LinkError> {
        self.store.get_export_global(self.id, export_name)
    }

    /// Invokes an exported function by name, allocating a result `Vec`.
    pub fn call(&mut self, export_name: &str, args: &[Val]) -> Result<Vec<Val>, LinkError> {
        let func_idx = self.resolve_export_func(export_name)?;
        self.call_func_idx(func_idx, args)
    }

    /// Invokes an exported function by name, writing results into caller-provided `results`
    /// with zero heap allocation.
    pub fn call_into(
        &mut self,
        export_name: &str,
        args: &[Val],
        results: &mut [Val],
    ) -> Result<(), LinkError> {
        let func_idx = self.resolve_export_func(export_name)?;
        self.call_func_idx_into(func_idx, args, results)
    }

    #[inline]
    pub(super) fn resolve_export_func(&self, export_name: &str) -> Result<u32, LinkError> {
        match self.store.instances[self.id.id as usize]
            .compiled
            .export(export_name)
        {
            Some((ExportKind::Func, idx)) => Ok(idx),
            _ => Err(LinkError::ExportNotFound(export_name.to_owned())),
        }
    }

    /// Invokes a function by index after verifying index, arity, types, and reference handles.
    pub fn call_func_idx(&mut self, func_idx: u32, args: &[Val]) -> Result<Vec<Val>, LinkError> {
        let num_results = self.validate_call_args(func_idx, args)?;
        let mut results = vec![Val::I32(0); num_results];
        self.exec_func_idx_unchecked(func_idx, args, &mut results)
            .map_err(LinkError::Trap)?;
        Ok(results)
    }

    /// Invokes a function by index and writes typed return values into `results`
    /// with zero heap allocation.
    pub fn call_func_idx_into(
        &mut self,
        func_idx: u32,
        args: &[Val],
        results: &mut [Val],
    ) -> Result<(), LinkError> {
        let expected_results = self.validate_call_args(func_idx, args)?;
        if results.len() != expected_results {
            return Err(LinkError::ResultMismatch {
                expected: expected_results,
                found: results.len(),
            });
        }
        self.exec_func_idx_unchecked(func_idx, args, results)
            .map_err(LinkError::Trap)
    }

    #[inline]
    pub(super) fn validate_call_args(
        &self,
        func_idx: u32,
        args: &[Val],
    ) -> Result<usize, LinkError> {
        let state = &self.store.instances[self.id.id as usize];
        let func_addr = *state
            .func_addrs
            .get(func_idx as usize)
            .ok_or(LinkError::InvalidFuncIndex(func_idx))?;
        self.store.validate_func_call_args(func_addr, args)
    }

    /// Internal unchecked function invocation (caller has verified `func_idx`, `args`, and `results`).
    pub(crate) fn exec_func_idx_unchecked(
        &mut self,
        func_idx: u32,
        args: &[Val],
        results: &mut [Val],
    ) -> Result<(), Trap> {
        self.store
            .exec_instance_func_idx_unchecked(self.id, func_idx, args, results)
    }
}

pub(super) fn format_panic_payload(payload: Box<dyn std::any::Any + Send>) -> String {
    if let Some(s) = payload.downcast_ref::<&str>() {
        format!("host import panicked: {s}")
    } else if let Some(s) = payload.downcast_ref::<String>() {
        format!("host import panicked: {s}")
    } else {
        "host import panicked".to_owned()
    }
}

pub(super) struct DirectCallArgs {
    pub(super) caller_rsp: usize,
    pub(super) trap_frame: *mut TrapFrame,
    pub(super) vmctx: *mut u8,
    pub(super) func_ptr: *const u8,
    pub(super) mem0_base: *mut u8,
    pub(super) initial_fuel: u64,
    pub(super) code: u64,
}

extern "C" fn direct_call_fiber_entry(arg: *mut u8) -> ! {
    // SAFETY: `arg` points to `DirectCallArgs` pinned on the caller's stack while suspended.
    let state = unsafe { &mut *arg.cast::<DirectCallArgs>() };
    // SAFETY: `enter_jit_fn()` is the validated JIT trampoline and all `state` pointers are live on the caller stack.
    state.code = unsafe {
        (enter_jit_fn())(
            state.trap_frame,
            state.vmctx,
            state.func_ptr,
            state.mem0_base,
            state.initial_fuel,
        )
    };
    let mut discard_rsp: usize = 0;
    // SAFETY: Returns directly to caller's suspended stack; zero Rust Drop locals live here.
    unsafe { fiber_switch(&raw mut discard_rsp, state.caller_rsp) };
    unreachable!("direct call fiber resumed");
}
