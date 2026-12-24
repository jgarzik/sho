use super::helpers::consume_fuel_units_rt;
use super::instantiate::default_slot_for_storage;
use super::tier::{TierAsyncOutcome, TierPrepare, TierSyncOutcome};
use super::{
    ExnRef, ExternVal, FUEL_ELEMS_PER_UNIT, FiberExecSnapshot, FuncHandle, GlobalHandle,
    GuestMemoryError, HostCallback, Imports, InstanceId, LinkError, MemoryHandle, MemoryView,
    RawVal, Store, StoreRuntime, TableHandle, TagHandle, Val, ValSlot, VmCtx,
};
use crate::binary::{FuncType, RefType, ValType};
use crate::cache::CodeCache;
use crate::compile::CompiledModule;
use crate::fiber::StackBounds;
use crate::memory::MemoryError;
use crate::trap::{Trap, TrapCode};
use crate::types::{CanonStorageType, CanonValType};
use std::collections::HashMap;
use std::ptr;
use std::sync::Arc;

/// Safe view handed to registered host functions when invoked by guest WASM.
///
/// Holds an exclusive borrow of the active [`Store`] alongside the calling
/// instance index so host callbacks can access guest linear memories, charge
/// fuel, allocate exceptions, and (for trusted kernel opcodes) dynamically
/// instantiate validated modules inside the caller's store with zero aliasing.
pub struct HostCaller<'a> {
    pub(super) store: &'a mut Store,
    pub(super) caller_inst_id: Option<usize>,
    pub(super) caller_ctx: *mut VmCtx,
}

/// Table slots registered for exported functions of a dynamically instantiated
/// module inside a domain's [`Store`].
pub(crate) struct DynamicInstResult {
    pub instance_id: InstanceId,
    pub table_addr: Option<u32>,
    pub slots: Vec<u32>,
}

impl<'a> HostCaller<'a> {
    /// Immutable slice over committed bytes of linear memory `mem_idx`.
    #[inline]
    pub fn memory(&self, mem_idx: usize) -> Option<&[u8]> {
        let inst_id = self.caller_inst_id?;
        let addr = *self.store.instances.get(inst_id)?.memory_ids.get(mem_idx)? as usize;
        Some(self.store.memories[addr].mem.as_slice())
    }

    /// Mutable slice over committed bytes of linear memory `mem_idx`.
    #[inline]
    pub fn memory_mut(&mut self, mem_idx: usize) -> Option<&mut [u8]> {
        let inst_id = self.caller_inst_id?;
        let addr = *self.store.instances.get(inst_id)?.memory_ids.get(mem_idx)? as usize;
        Some(self.store.memories[addr].mem.as_mut_slice())
    }

    /// Returns the committed byte length of linear memory `0` without forming a
    /// whole-memory `&[u8]` slice (safe alongside concurrent pinned `io_uring` DMA).
    #[inline]
    pub(crate) fn memory_byte_len(&self) -> Option<usize> {
        let inst_id = self.caller_inst_id?;
        let addr = *self.store.instances.get(inst_id)?.memory_ids.first()? as usize;
        Some(self.store.memories[addr].mem.byte_len())
    }

    /// Pins `[ptr, ptr + len)` in linear memory `0` for zero-copy `io_uring` DMA,
    /// returning the lifetime-extending `Arc<MmapRegion>` and raw guest address.
    #[inline]
    pub(crate) fn pin_guest_range(
        &self,
        ptr: u32,
        len: usize,
    ) -> Option<(std::sync::Arc<crate::memory::MmapRegion>, *mut u8)> {
        let inst_id = self.caller_inst_id?;
        let addr = *self.store.instances.get(inst_id)?.memory_ids.first()? as usize;
        self.store.memories[addr].mem.pin_range(ptr as usize, len)
    }

    /// Reads `len` raw bytes from linear memory `0` starting at `ptr` into `dst`.
    #[inline]
    pub(crate) fn read_bytes_into(&self, ptr: u32, dst: &mut [u8]) -> Result<(), GuestMemoryError> {
        let inst_id = self.caller_inst_id.ok_or(GuestMemoryError::MissingMemory)?;
        let addr = *self
            .store
            .instances
            .get(inst_id)
            .and_then(|i| i.memory_ids.first())
            .ok_or(GuestMemoryError::MissingMemory)? as usize;
        if self.store.memories[addr].mem.read_raw(ptr as usize, dst) {
            Ok(())
        } else {
            Err(GuestMemoryError::OutOfBounds)
        }
    }

    /// Reads `len` raw bytes from linear memory `0` starting at `ptr`,
    /// validating bounds BEFORE allocating so out-of-bounds lengths cannot OOM.
    pub(crate) fn read_bytes(&self, ptr: u32, len: usize) -> Result<Vec<u8>, GuestMemoryError> {
        let inst_id = self.caller_inst_id.ok_or(GuestMemoryError::MissingMemory)?;
        let addr = *self
            .store
            .instances
            .get(inst_id)
            .and_then(|i| i.memory_ids.first())
            .ok_or(GuestMemoryError::MissingMemory)? as usize;
        let mem = &self.store.memories[addr].mem;
        let start = ptr as usize;
        let end = start
            .checked_add(len)
            .ok_or(GuestMemoryError::OutOfBounds)?;
        if end > mem.byte_len() {
            return Err(GuestMemoryError::OutOfBounds);
        }
        let mut out = Vec::new();
        out.try_reserve_exact(len)
            .map_err(|_| GuestMemoryError::OutOfBounds)?;
        out.resize(len, 0);
        if mem.read_raw(start, &mut out) {
            Ok(out)
        } else {
            Err(GuestMemoryError::OutOfBounds)
        }
    }

    /// Validates `[ptr, ptr + len)` in linear memory `0` and returns a raw
    /// pointer to the start of the range without creating a `&[u8]` borrow.
    pub(crate) fn guest_ptr(&self, ptr: u32, len: usize) -> Result<*const u8, GuestMemoryError> {
        let inst_id = self.caller_inst_id.ok_or(GuestMemoryError::MissingMemory)?;
        let addr = *self
            .store
            .instances
            .get(inst_id)
            .and_then(|i| i.memory_ids.first())
            .ok_or(GuestMemoryError::MissingMemory)? as usize;
        let mem = &self.store.memories[addr].mem;
        let start = ptr as usize;
        let end = start
            .checked_add(len)
            .ok_or(GuestMemoryError::PointerOverflow)?;
        if end > mem.byte_len() {
            return Err(GuestMemoryError::OutOfBounds);
        }
        if len == 0 {
            Ok(std::ptr::NonNull::<u8>::dangling().as_ptr())
        } else {
            // SAFETY: `[start, end)` lies strictly within committed linear memory.
            Ok(unsafe { mem.base_ptr().add(start) })
        }
    }

    /// Validates `[ptr, ptr + len)` in linear memory `0` and returns a mutable
    /// raw pointer without creating a `&mut [u8]` whole-memory borrow.
    pub(crate) fn guest_ptr_mut(&self, ptr: u32, len: usize) -> Result<*mut u8, GuestMemoryError> {
        self.guest_ptr(ptr, len).map(|p| p.cast_mut())
    }

    /// Borrows a byte slice from linear memory `0` over `[ptr, ptr + len)`
    /// without allocating or forming a whole-memory slice borrow.
    pub(crate) fn read_slice(&self, ptr: u32, len: usize) -> Result<&[u8], GuestMemoryError> {
        let inst_id = self.caller_inst_id.ok_or(GuestMemoryError::MissingMemory)?;
        let addr = *self
            .store
            .instances
            .get(inst_id)
            .and_then(|i| i.memory_ids.first())
            .ok_or(GuestMemoryError::MissingMemory)? as usize;
        let mem = &self.store.memories[addr].mem;
        let start = ptr as usize;
        let end = start
            .checked_add(len)
            .ok_or(GuestMemoryError::PointerOverflow)?;
        if end > mem.byte_len() {
            return Err(GuestMemoryError::OutOfBounds);
        }
        if len == 0 {
            Ok(&[])
        } else {
            // SAFETY: `[start, end)` lies strictly inside committed readable linear
            // memory; narrowing to `[start, end)` avoids aliasing disjoint DMA pages.
            Ok(unsafe { std::slice::from_raw_parts(mem.base_ptr().add(start), len) })
        }
    }

    /// Reads a UTF-8 slice from linear memory `0` over `[ptr, ptr + len)`
    /// without forming a whole-memory slice borrow.
    pub fn read_str(&self, ptr: u32, len: u32) -> Result<&str, GuestMemoryError> {
        let bytes = self.read_slice(ptr, len as usize)?;
        std::str::from_utf8(bytes).map_err(|_| GuestMemoryError::InvalidUtf8)
    }

    /// Writes `data` into linear memory `0` at `ptr`, checking bounds.
    pub fn write_bytes(&mut self, ptr: u32, data: &[u8]) -> Result<(), GuestMemoryError> {
        let inst_id = self.caller_inst_id.ok_or(GuestMemoryError::MissingMemory)?;
        let addr = *self
            .store
            .instances
            .get(inst_id)
            .and_then(|i| i.memory_ids.first())
            .ok_or(GuestMemoryError::MissingMemory)? as usize;
        if self.store.memories[addr].mem.write_raw(ptr as usize, data) {
            Ok(())
        } else {
            Err(GuestMemoryError::OutOfBounds)
        }
    }

    /// Charges `units` of execution fuel from the running store, yielding on
    /// slice exhaustion and trapping with [`Trap::OutOfFuel`] if the budget runs dry.
    pub fn consume_fuel(&mut self, units: u64) -> Result<(), Trap> {
        // SAFETY: `store_rt` is valid for the duration of this call; passing raw
        // `*mut StoreRuntime` avoids aliasing `&mut StoreRuntime` across `fuel_yield_hook`.
        let rt_ptr: *mut StoreRuntime = &raw mut *self.store.store_rt;
        // SAFETY: `rt_ptr` points to this live `StoreRuntime` and `self.caller_ctx` is the active caller `VmCtx`.
        match unsafe { consume_fuel_units_rt(rt_ptr, self.caller_ctx, units) } {
            Ok(()) => Ok(()),
            Err(code) => {
                self.store.pending_trap = Some(code);
                Err(code.into_trap(None))
            }
        }
    }

    /// Allocates a new WebAssembly exception in this store with `tag` and `fields`
    /// that the host callback can throw via `Err(HostError::throw(exn))`.
    pub fn new_exception(&mut self, tag: TagHandle, fields: &[Val]) -> Result<ExnRef, LinkError> {
        self.store.new_exception(tag, fields)
    }

    /// Returns the [`TagHandle`] of an existing exception in this store.
    pub fn exception_tag(&self, exn: ExnRef) -> Option<TagHandle> {
        self.store.exception_tag(exn)
    }

    /// Returns the typed payload values of an existing exception in this store.
    pub fn exception_fields(&self, exn: ExnRef) -> Option<Vec<Val>> {
        self.store.exception_fields(exn)
    }

    /// Returns a shared reference to the owning [`Store`].
    #[inline]
    pub fn store(&self) -> &Store {
        self.store
    }

    /// Returns an exclusive reference to the owning [`Store`] (e.g., to trigger
    /// [`Store::collect_gc`] or perform re-entrant guest calls).
    #[inline]
    pub fn store_mut(&mut self) -> &mut Store {
        self.store
    }

    /// Returns the [`InstanceId`] of the guest instance that invoked this host callback.
    #[inline]
    pub fn caller_instance(&self) -> Option<InstanceId> {
        self.caller_inst_id.map(|id| InstanceId {
            store_id: self.store.id,
            id: id as u32,
        })
    }

    /// Returns true if the hosting kernel has requested cancellation of this domain.
    pub(crate) fn is_cancelled(&self) -> bool {
        self.store.store_rt.is_cancelled()
    }

    /// Records a clean `Trap::Cancelled` unwind once this host callback returns.
    pub(crate) fn mark_cancelled(&mut self) {
        self.store.pending_trap = Some(TrapCode::Cancelled);
    }

    /// Records a pending aborting trap code (e.g. `OutOfFuel` / `Cancelled`)
    /// so `rt_call_host` unwinds the domain immediately on return.
    pub(crate) fn set_pending_trap(&mut self, code: TrapCode) {
        self.store.pending_trap = Some(code);
    }

    /// Instantiates `compiled` inside the calling domain's [`Store`], optionally
    /// linking against the calling instance's own exports under `"env"` (when
    /// `link_caller_env` is true; empty imports when false) and registering all
    /// exported functions of the new instance into the caller's exported
    /// `funcref` table (`__indirect_function_table` or first exported `funcref`
    /// table).
    pub(crate) fn instantiate_linked_to_caller(
        &mut self,
        compiled: Arc<CompiledModule>,
        link_caller_env: bool,
        free_slots: &mut Vec<(u32, u32)>,
        funcref_slot_cache: &mut HashMap<(u32, u32), u32>,
    ) -> Result<DynamicInstResult, LinkError> {
        let Some(caller_idx) = self.caller_inst_id else {
            return Err(LinkError::ExportNotFound("caller instance".to_owned()));
        };
        let caller_inst = InstanceId {
            store_id: self.store.id,
            id: caller_idx as u32,
        };

        // Build strictly scoped imports: either caller's own exports under "env"
        // (for trusted self-hosted compiler output) or completely empty imports
        // (`MODULE_INSTANTIATE_NO_ENV`, isolating untrusted user WebAssembly).
        let mut imports = Imports::new();
        if link_caller_env {
            imports.add_instance("env", self.store, caller_inst);
        }

        let res = self.instantiate_with_explicit_imports(
            compiled,
            &imports,
            free_slots,
            funcref_slot_cache,
        )?;
        Ok(DynamicInstResult {
            instance_id: res.instance_id,
            table_addr: res.table_addr,
            slots: res.func_slots,
        })
    }

    /// Overwrites dynamically registered table slots back to `NULL_REF` on
    /// `OP_MODULE_UNLOAD` so stale indirect calls trap with `UninitializedElement`.
    pub(crate) fn clear_dynamic_table_slots(
        &mut self,
        slots: &[(u32, u32)],
        funcref_slot_cache: &mut HashMap<(u32, u32), u32>,
    ) {
        for &(table_addr, slot_idx) in slots {
            if let Some(tab) = self.store.tables.get_mut(table_addr as usize)
                && (slot_idx as usize) < tab.elems().len()
            {
                let prev = tab.elems()[slot_idx as usize];
                if prev != RawVal::NULL_REF {
                    let func_addr = prev.0 as u32;
                    if funcref_slot_cache.get(&(table_addr, func_addr)) == Some(&slot_idx) {
                        funcref_slot_cache.remove(&(table_addr, func_addr));
                    }
                }
                tab.set_elem(slot_idx as usize, RawVal::NULL_REF, &[]);
            }
        }
    }

    /// Resolves `table_slot` in the caller's exported `funcref` table to
    /// `(func_addr, result_count)` if the slot is in bounds and non-null.
    pub(crate) fn resolve_caller_table_func(&self, table_slot: u32) -> Option<(u32, usize)> {
        let caller_idx = self.caller_inst_id?;
        let caller_inst = InstanceId {
            store_id: self.store.id,
            id: caller_idx as u32,
        };
        let table_addr = find_caller_funcref_table(self.store, caller_inst)?;
        let tab = self.store.tables.get(table_addr as usize)?;
        let raw = *tab.elems().get(table_slot as usize)?;
        if raw == RawVal::NULL_REF {
            return None;
        }
        let func_addr = raw.0 as u32;
        let entry = self.store.funcs.get(func_addr as usize)?;
        Some((func_addr, entry.canon_ty.results.len()))
    }

    /// Resolves `table_slot` in the caller's exported `funcref` table to a
    /// live store function address.
    pub(crate) fn resolve_caller_funcref_slot(&self, table_slot: u32) -> Option<u32> {
        let (func_addr, _) = self.resolve_caller_table_func(table_slot)?;
        Some(func_addr)
    }

    /// Returns a slot in the caller's exported `funcref` table holding `func_addr`,
    /// using an O(1) cache lookup or registering into a recycled / newly grown
    /// slot within table limits.
    pub(crate) fn register_caller_funcref(
        &mut self,
        func_addr: u32,
        free_slots: &mut Vec<(u32, u32)>,
        funcref_slot_cache: &mut HashMap<(u32, u32), u32>,
    ) -> Result<u32, LinkError> {
        let Some(caller_idx) = self.caller_inst_id else {
            return Err(LinkError::ExportNotFound("caller instance".to_owned()));
        };
        let caller_inst = InstanceId {
            store_id: self.store.id,
            id: caller_idx as u32,
        };
        self.register_funcref_in_instance(caller_inst, func_addr, free_slots, funcref_slot_cache)
    }

    /// Invokes a function in the caller's [`Store`] by `func_addr`, clearing
    /// any caught non-fatal `pending_trap` before returning so the outer caller
    /// can observe the error cleanly while preserving fatal `OutOfFuel`/`Cancelled`.
    pub(crate) fn call_func_by_addr(
        &mut self,
        func_addr: u32,
        args: &[Val],
    ) -> Result<Vec<Val>, LinkError> {
        let handle = FuncHandle {
            store_id: self.store.id,
            id: func_addr,
        };
        let res = self.store.call_func(handle, args);
        if res.is_err()
            && !matches!(
                self.store.pending_trap,
                Some(TrapCode::OutOfFuel | TrapCode::Cancelled)
            )
        {
            self.store.pending_trap = None;
        }
        res
    }

    /// Reads bytes from a specific [`InstanceId`]'s memory 0 via raw pointer copy
    /// (avoiding whole-memory slice borrows while pinned DMA is active).
    pub(crate) fn read_instance_memory0(
        &self,
        inst: InstanceId,
        offset: u32,
        len: usize,
    ) -> Option<Vec<u8>> {
        let mem_addr = *self
            .store
            .instances
            .get(inst.id as usize)?
            .memory_ids
            .first()?;
        let ent = self.store.memories.get(mem_addr as usize)?;
        if ent.released {
            return None;
        }
        let start = offset as usize;
        let end = start.checked_add(len)?;
        if end > ent.mem.byte_len() {
            return None;
        }
        let mut out = Vec::new();
        out.try_reserve_exact(len).ok()?;
        out.resize(len, 0);
        if ent.mem.read_raw(start, &mut out) {
            Some(out)
        } else {
            None
        }
    }

    /// Writes bytes into a specific [`InstanceId`]'s memory 0 via raw pointer copy.
    pub(crate) fn write_instance_memory0(
        &mut self,
        inst: InstanceId,
        offset: u32,
        bytes: &[u8],
    ) -> bool {
        let Some(mem_addr) = self
            .store
            .instances
            .get(inst.id as usize)
            .and_then(|i| i.memory_ids.first().copied())
        else {
            return false;
        };
        let Some(mem_ent) = self.store.memories.get_mut(mem_addr as usize) else {
            return false;
        };
        if mem_ent.released {
            return false;
        }
        mem_ent.mem.write_raw(offset as usize, bytes)
    }

    /// Resolves an exported function name on `inst` to its store `func_addr`.
    pub(crate) fn resolve_instance_export_func(&self, inst: InstanceId, name: &str) -> Option<u32> {
        match self.store.export(inst, name)? {
            ExternVal::Func(h) => Some(h.id),
            _ => None,
        }
    }

    /// Registers `func_addr` into a specific `target_inst`'s exported `funcref` table.
    pub(crate) fn register_funcref_in_instance(
        &mut self,
        target_inst: InstanceId,
        func_addr: u32,
        free_slots: &mut Vec<(u32, u32)>,
        funcref_slot_cache: &mut HashMap<(u32, u32), u32>,
    ) -> Result<u32, LinkError> {
        if (func_addr as usize) >= self.store.funcs.len() {
            return Err(LinkError::InvalidFuncIndex(func_addr));
        }
        let table_addr = find_caller_funcref_table(self.store, target_inst)
            .ok_or_else(|| LinkError::ExportNotFound("__indirect_function_table".to_owned()))?;
        let target_raw = RawVal(u64::from(func_addr));
        if let Some(&existing_slot) = funcref_slot_cache.get(&(table_addr, func_addr)) {
            let tab = &self.store.tables[table_addr as usize];
            if tab.elems().get(existing_slot as usize) == Some(&target_raw) {
                return Ok(existing_slot);
            }
            funcref_slot_cache.remove(&(table_addr, func_addr));
        }
        let slot = if let Some(pos) = free_slots.iter().rposition(|&(t, _)| t == table_addr) {
            let (_, reused) = free_slots.swap_remove(pos);
            let tab = &mut self.store.tables[table_addr as usize];
            tab.set_elem(reused as usize, target_raw, &self.store.func_entries);
            tab.sync_view();
            reused
        } else {
            self.store.grow_table_raw(table_addr, 1, target_raw)?
        };
        funcref_slot_cache.insert((table_addr, func_addr), slot);
        Ok(slot)
    }

    /// Resolves `table_slot` in a specific `target_inst`'s exported `funcref` table.
    pub(crate) fn resolve_funcref_in_instance(
        &self,
        target_inst: InstanceId,
        table_slot: u32,
    ) -> Option<u32> {
        let table_addr = find_caller_funcref_table(self.store, target_inst)?;
        let tab = self.store.tables.get(table_addr as usize)?;
        let raw = *tab.elems().get(table_slot as usize)?;
        if raw == RawVal::NULL_REF {
            return None;
        }
        let func_addr = raw.0 as u32;
        if (func_addr as usize) < self.store.funcs.len() {
            Some(func_addr)
        } else {
            None
        }
    }

    /// Returns `(table_addr, params, results)` for a live function in caller's `funcref` table.
    pub(crate) fn table_func_sig(
        &self,
        table_slot: u32,
    ) -> Option<(u32, Vec<ValType>, Vec<ValType>)> {
        let caller_idx = self.caller_inst_id?;
        let caller_inst = InstanceId {
            store_id: self.store.id,
            id: caller_idx as u32,
        };
        let table_addr = find_caller_funcref_table(self.store, caller_inst)?;
        let (func_addr, _) = self.resolve_caller_table_func(table_slot)?;
        let entry = self.store.funcs.get(func_addr as usize)?;
        Some((
            table_addr,
            entry.ty.params.clone(),
            entry.ty.results.clone(),
        ))
    }

    /// Allocates a standalone dynamic linear memory in the caller's `Store`.
    pub(crate) fn create_dynamic_memory(
        &mut self,
        initial: u32,
        max: Option<u32>,
    ) -> Result<MemoryHandle, LinkError> {
        let h = self.store.new_memory(crate::binary::MemType {
            limits: crate::binary::Limits {
                min: u64::from(initial),
                max: max.map(u64::from),
                is_64: false,
            },
        })?;
        self.store.sync_runtime_pointers();
        Ok(h)
    }

    pub(crate) fn dynamic_memory_pages(&self, h: MemoryHandle) -> Option<u32> {
        self.store.memory_pages(h)
    }

    pub(crate) fn grow_dynamic_memory(
        &mut self,
        h: MemoryHandle,
        delta: u32,
    ) -> Result<u32, LinkError> {
        self.store.grow_memory(h, delta)
    }

    pub(crate) fn read_dynamic_memory(
        &self,
        h: MemoryHandle,
        offset: usize,
        len: usize,
    ) -> Option<Vec<u8>> {
        if h.store_id != self.store.id {
            return None;
        }
        let ent = self.store.memories.get(h.id as usize)?;
        if ent.released {
            return None;
        }
        let end = offset.checked_add(len)?;
        if end > ent.mem.byte_len() {
            return None;
        }
        let mut out = Vec::new();
        out.try_reserve_exact(len).ok()?;
        out.resize(len, 0);
        if ent.mem.read_raw(offset, &mut out) {
            Some(out)
        } else {
            None
        }
    }

    pub(crate) fn write_dynamic_memory(
        &mut self,
        h: MemoryHandle,
        offset: usize,
        src: &[u8],
    ) -> bool {
        if h.store_id != self.store.id {
            return false;
        }
        let Some(ent) = self.store.memories.get_mut(h.id as usize) else {
            return false;
        };
        if ent.released {
            return false;
        }
        ent.mem.write_raw(offset, src)
    }

    pub(crate) fn create_dynamic_table(
        &mut self,
        elem_type: RefType,
        initial: u32,
        max: Option<u32>,
        init: Val,
    ) -> Result<TableHandle, LinkError> {
        let h = self.store.new_table(
            crate::binary::TableType {
                elem_type,
                limits: crate::binary::Limits {
                    min: u64::from(initial),
                    max: max.map(u64::from),
                    is_64: false,
                },
            },
            init,
        )?;
        self.store.sync_runtime_pointers();
        Ok(h)
    }

    pub(crate) fn dynamic_table_len(&self, h: TableHandle) -> Option<u32> {
        self.store.table_len(h)
    }

    pub(crate) fn dynamic_table_get(&self, h: TableHandle, idx: u32) -> Result<Val, LinkError> {
        self.store.table_get(h, idx)
    }

    pub(crate) fn dynamic_table_set(
        &mut self,
        h: TableHandle,
        idx: u32,
        val: Val,
    ) -> Result<(), LinkError> {
        self.store.table_set(h, idx, val)
    }

    pub(crate) fn dynamic_table_grow(
        &mut self,
        h: TableHandle,
        delta: u32,
        init: Val,
    ) -> Result<u32, LinkError> {
        self.store.grow_table(h, delta, init)
    }

    pub(crate) fn create_dynamic_global(
        &mut self,
        ty: crate::binary::GlobalType,
        init: Val,
    ) -> Result<GlobalHandle, LinkError> {
        self.store.new_global(ty, init)
    }

    pub(crate) fn dynamic_global_get(&self, h: GlobalHandle) -> Option<Val> {
        self.store.get_global(h)
    }

    pub(crate) fn dynamic_global_set(
        &mut self,
        h: GlobalHandle,
        val: Val,
    ) -> Result<(), LinkError> {
        self.store.set_global(h, val)
    }

    pub(crate) fn register_dynamic_host_func(
        &mut self,
        ty: FuncType,
        cb: HostCallback,
    ) -> Result<FuncHandle, LinkError> {
        self.store.register_host_func(ty, cb)
    }

    /// Estimates fuel proportional to the mark-and-sweep work performed by
    /// `collect_live_externref_ids` (GC heap slots, tables, globals, passive
    /// element segments, and exception slots).
    pub(crate) fn gc_work_fuel(&self) -> u64 {
        let gc_slots = self.store.gc.slot_count() as u64;
        let table_elems = u64::from(self.store.total_table_elements);
        let globals = self.store.globals.len() as u64;
        let exns = self.store.exns.slots.len() as u64;
        let passive_elems: u64 = self
            .store
            .instances
            .iter()
            .flat_map(|inst| inst.elem_segments.iter().flatten())
            .map(|seg| seg.len() as u64)
            .sum();
        let unit = FUEL_ELEMS_PER_UNIT as u64;
        16u64
            .saturating_add(gc_slots.div_ceil(unit))
            .saturating_add(table_elems.div_ceil(unit))
            .saturating_add(globals.div_ceil(unit))
            .saturating_add(exns.div_ceil(unit))
            .saturating_add(passive_elems.div_ceil(unit))
    }

    /// Runs a WasmGC collection on the domain's `Store` and returns all live
    /// boxed host `externref` `u64` payloads (for cross-store JS reclamation).
    pub(crate) fn collect_live_externref_ids(&mut self) -> Vec<u64> {
        self.store.collect_gc();
        self.store.gc.live_host_extern_ids()
    }

    /// Releases a standalone dynamic linear memory's backing pages and slab
    /// when no `InstanceState` in the store references it.
    pub(crate) fn release_dynamic_memory(&mut self, h: MemoryHandle) {
        self.store.release_memory(h);
    }

    /// Releases a standalone dynamic table's element storage and quota when no
    /// `InstanceState` in the store references it.
    pub(crate) fn release_dynamic_table(&mut self, h: TableHandle) {
        self.store.release_table(h);
    }

    /// Clears a standalone dynamic global's value slot (releasing any GC ref or
    /// externref it holds) and tombstones the handle when no `InstanceState`
    /// in the store references it.
    pub(crate) fn release_dynamic_global(&mut self, h: GlobalHandle) {
        self.store.release_global(h);
    }

    /// Instantiates `compiled` with explicit `Imports` (for `WASM_CTL_INSTANTIATE`),
    /// registering exported functions into caller's `__indirect_function_table`
    /// and returning all exports (`Func` slot, `Memory`, `Table`, `Global`) in order.
    pub(crate) fn instantiate_with_explicit_imports(
        &mut self,
        compiled: Arc<CompiledModule>,
        imports: &Imports,
        free_slots: &mut Vec<(u32, u32)>,
        funcref_slot_cache: &mut HashMap<(u32, u32), u32>,
    ) -> Result<DynamicExplicitInstResult, LinkError> {
        let Some(caller_idx) = self.caller_inst_id else {
            return Err(LinkError::ExportNotFound("caller instance".to_owned()));
        };
        let caller_inst = InstanceId {
            store_id: self.store.id,
            id: caller_idx as u32,
        };
        let num_exported_funcs = compiled.exported_func_count();
        let target_table_addr = if num_exported_funcs > 0 {
            let addr = find_caller_funcref_table(self.store, caller_inst)
                .ok_or_else(|| LinkError::ExportNotFound("__indirect_function_table".to_owned()))?;
            // Pre-check caller table growth capacity BEFORE instantiating or running
            // `start` so table-limit failure never leaks an instance or runs `start`.
            let reusable = free_slots.iter().filter(|&&(t, _)| t == addr).count();
            let growth_needed = num_exported_funcs.saturating_sub(reusable);
            if growth_needed > 0 {
                let tab = &mut self.store.tables[addr as usize];
                let new_len = (tab.elems().len() as u64)
                    .checked_add(growth_needed as u64)
                    .ok_or(LinkError::Memory(MemoryError::LimitExceeded))?;
                if new_len > u64::from(u32::MAX) || tab.max.is_some_and(|m| new_len > m) {
                    return Err(LinkError::Memory(MemoryError::LimitExceeded));
                }
                let growth_u32 = u32::try_from(growth_needed)
                    .map_err(|_| LinkError::Memory(MemoryError::LimitExceeded))?;
                let new_total = self
                    .store
                    .total_table_elements
                    .checked_add(growth_u32)
                    .ok_or(LinkError::Memory(MemoryError::LimitExceeded))?;
                if new_total > self.store.max_table_elements {
                    return Err(LinkError::Memory(MemoryError::LimitExceeded));
                }
                tab.try_reserve_elems(growth_needed, false)
                    .map_err(|_| LinkError::Memory(MemoryError::LimitExceeded))?;
            }
            Some(addr)
        } else {
            None
        };

        let new_inst = self.store.instantiate_unstarted(compiled, imports)?;
        if let Err(trap) = self.store.run_start(new_inst) {
            return Err(LinkError::Trap(trap));
        }

        let raw_exports: Vec<ExternVal> = self
            .store
            .exports(new_inst)
            .into_iter()
            .map(|(_, ev)| ev)
            .collect();
        let mut func_slots = Vec::new();
        let mut exports = Vec::with_capacity(raw_exports.len());

        if let Some(table_addr) = target_table_addr {
            // Re-check in case `start` grew caller's table or allocated tables.
            let exported_func_count = raw_exports
                .iter()
                .filter(|ev| matches!(ev, ExternVal::Func(_)))
                .count();
            let reusable = free_slots.iter().filter(|&&(t, _)| t == table_addr).count();
            let growth_needed = exported_func_count.saturating_sub(reusable);
            if growth_needed > 0 {
                let tab = &mut self.store.tables[table_addr as usize];
                let new_len = (tab.elems().len() as u64)
                    .checked_add(growth_needed as u64)
                    .ok_or(LinkError::Memory(MemoryError::LimitExceeded))?;
                if new_len > u64::from(u32::MAX) || tab.max.is_some_and(|m| new_len > m) {
                    return Err(LinkError::Memory(MemoryError::LimitExceeded));
                }
                let growth_u32 = u32::try_from(growth_needed)
                    .map_err(|_| LinkError::Memory(MemoryError::LimitExceeded))?;
                let new_total = self
                    .store
                    .total_table_elements
                    .checked_add(growth_u32)
                    .ok_or(LinkError::Memory(MemoryError::LimitExceeded))?;
                if new_total > self.store.max_table_elements {
                    return Err(LinkError::Memory(MemoryError::LimitExceeded));
                }
                tab.try_reserve_elems(growth_needed, false)
                    .map_err(|_| LinkError::Memory(MemoryError::LimitExceeded))?;
            }
            let tab = &mut self.store.tables[table_addr as usize];
            for ev in raw_exports {
                match ev {
                    ExternVal::Func(h) => {
                        let slot_idx = if let Some(pos) =
                            free_slots.iter().rposition(|&(t, _)| t == table_addr)
                        {
                            let (_, slot_idx) = free_slots.swap_remove(pos);
                            tab.set_elem(
                                slot_idx as usize,
                                RawVal(u64::from(h.id)),
                                &self.store.func_entries,
                            );
                            slot_idx
                        } else {
                            let slot_idx = tab.elems().len() as u32;
                            tab.push_elem(RawVal(u64::from(h.id)), &self.store.func_entries);
                            self.store.total_table_elements += 1;
                            slot_idx
                        };
                        funcref_slot_cache
                            .entry((table_addr, h.id))
                            .or_insert(slot_idx);
                        func_slots.push(slot_idx);
                        exports.push(DynamicExportItem::FuncSlot(slot_idx));
                    }
                    ExternVal::Memory(h) => exports.push(DynamicExportItem::Memory(h)),
                    ExternVal::Table(h) => exports.push(DynamicExportItem::Table(h)),
                    ExternVal::Global(h) => exports.push(DynamicExportItem::Global(h)),
                    ExternVal::Tag(_) => exports.push(DynamicExportItem::Unsupported),
                }
            }
            tab.sync_view();
        } else {
            for ev in raw_exports {
                match ev {
                    ExternVal::Memory(h) => exports.push(DynamicExportItem::Memory(h)),
                    ExternVal::Table(h) => exports.push(DynamicExportItem::Table(h)),
                    ExternVal::Global(h) => exports.push(DynamicExportItem::Global(h)),
                    ExternVal::Func(_) | ExternVal::Tag(_) => {
                        exports.push(DynamicExportItem::Unsupported)
                    }
                }
            }
        }

        self.store.sync_runtime_pointers();
        Ok(DynamicExplicitInstResult {
            instance_id: new_inst,
            table_addr: target_table_addr,
            func_slots,
            exports,
        })
    }

    /// Validates `args` against `func_addr` before spawning a cooperative sub-fiber.
    #[inline]
    pub(crate) fn validate_func_args_for_fiber(
        &self,
        func_addr: u32,
        args: &[Val],
    ) -> Result<usize, LinkError> {
        self.store.validate_func_args_for_fiber(func_addr, args)
    }

    #[inline]
    pub(crate) fn snapshot_fiber_ctx(&mut self) -> FiberExecSnapshot {
        self.store.snapshot_fiber_ctx()
    }

    #[inline]
    pub(crate) fn restore_fiber_ctx(&mut self, snap: FiberExecSnapshot) {
        self.store.restore_fiber_ctx(snap);
    }

    #[inline]
    pub(crate) fn enter_fresh_sub_fiber_ctx(&mut self, bounds: StackBounds) {
        self.store.enter_fresh_sub_fiber_ctx(bounds);
    }

    #[inline]
    pub(crate) fn suspend_active_jit_chain(&mut self, key: u32) {
        self.store.suspend_active_jit_chain(key);
    }

    #[inline]
    pub(crate) fn resume_active_jit_chain(&mut self, key: u32) {
        self.store.resume_active_jit_chain(key);
    }

    #[inline]
    pub(crate) fn drop_suspended_jit_chain(&mut self, key: u32) {
        self.store.drop_suspended_jit_chain(key);
    }

    #[inline]
    pub(crate) fn caller_shadow_sp_global(&self) -> Option<u32> {
        let inst = self.caller_instance()?;
        self.store.instance_shadow_sp_global(inst)
    }

    #[inline]
    pub(crate) fn read_i32_global_raw(&self, gaddr: u32) -> i32 {
        self.store.read_i32_global_raw(gaddr)
    }

    #[inline]
    pub(crate) fn write_i32_global_raw(&mut self, gaddr: u32, val: i32) {
        self.store.write_i32_global_raw(gaddr, val);
    }

    #[inline]
    pub(crate) fn drain_tier_mailbox(&mut self) {
        self.store.drain_tier_mailbox();
    }

    #[inline]
    pub(crate) fn tier_remaining_code_bytes(&self) -> usize {
        self.store.tier_remaining_code_bytes()
    }

    #[inline]
    pub(crate) fn tier_try_reserve_code_bytes(&mut self, bytes: usize) -> bool {
        self.store.tier_try_reserve_code_bytes(bytes)
    }

    #[inline]
    pub(crate) fn tier_code_cache(&self) -> Option<Arc<dyn CodeCache>> {
        self.store.tier_code_cache()
    }

    pub(crate) fn tier_register_module(
        &mut self,
        mod_id: u32,
        compiled: Arc<CompiledModule>,
        wasm_hash: Option<[u8; 32]>,
        precompiled: bool,
    ) {
        self.store
            .tier_register_module(mod_id, compiled, wasm_hash, precompiled);
    }

    #[inline]
    pub(crate) fn tier_module_compiled(&self, mod_id: u32) -> Option<Arc<CompiledModule>> {
        self.store.tier_module_compiled(mod_id)
    }

    pub(crate) fn tier_attach_instance(&mut self, mod_id: u32, inst_id: InstanceId) {
        self.store.tier_attach_instance(mod_id, inst_id);
    }

    pub(crate) fn tier_unregister_module(&mut self, mod_id: u32) {
        self.store.tier_unregister_module(mod_id);
    }

    pub(crate) fn tier_optimize_module_sync(
        &mut self,
        mod_id: u32,
    ) -> Result<TierSyncOutcome, Trap> {
        let plan = match self.store.prepare_module_tier2(mod_id, true) {
            TierPrepare::NotFound => return Ok(TierSyncOutcome::NotFound),
            TierPrepare::Ineligible => return Ok(TierSyncOutcome::Ineligible),
            TierPrepare::AlreadyOptimized => return Ok(TierSyncOutcome::Optimized),
            TierPrepare::AlreadyOptimizing | TierPrepare::Busy => {
                unreachable!("sync prepare never returns Optimizing or Busy")
            }
            TierPrepare::QuotaExceeded => return Ok(TierSyncOutcome::QuotaExceeded),
            TierPrepare::Ready(plan) => plan,
        };
        self.consume_fuel(plan.fuel_units)?;
        Ok(self.store.tier_optimize_module_sync_with_plan(*plan))
    }

    pub(crate) fn tier_optimize_module_async(
        &mut self,
        mod_id: u32,
    ) -> Result<TierAsyncOutcome, Trap> {
        let plan = match self.store.prepare_module_tier2(mod_id, false) {
            TierPrepare::NotFound => return Ok(TierAsyncOutcome::NotFound),
            TierPrepare::Ineligible => return Ok(TierAsyncOutcome::Ineligible),
            TierPrepare::AlreadyOptimized => return Ok(TierAsyncOutcome::Optimized),
            TierPrepare::AlreadyOptimizing => return Ok(TierAsyncOutcome::QueuedOrOptimizing),
            TierPrepare::Busy => return Ok(TierAsyncOutcome::Busy),
            TierPrepare::QuotaExceeded => return Ok(TierAsyncOutcome::QuotaExceeded),
            TierPrepare::Ready(plan) => plan,
        };
        self.consume_fuel(plan.fuel_units)?;
        Ok(self.store.tier_optimize_module_async_with_plan(*plan))
    }
}

pub(crate) enum DynamicExportItem {
    FuncSlot(u32),
    Memory(MemoryHandle),
    Table(TableHandle),
    Global(GlobalHandle),
    Unsupported,
}

pub(crate) struct DynamicExplicitInstResult {
    pub(crate) instance_id: InstanceId,
    pub(crate) table_addr: Option<u32>,
    pub(crate) func_slots: Vec<u32>,
    pub(crate) exports: Vec<DynamicExportItem>,
}

/// Finds the caller instance's exported `funcref` table, preferring
/// `"__indirect_function_table"` and falling back to its first exported `FuncRef` table.
pub(super) fn find_caller_funcref_table(store: &Store, caller_inst: InstanceId) -> Option<u32> {
    if let Some(ExternVal::Table(h)) = store.export(caller_inst, "__indirect_function_table")
        && store
            .tables
            .get(h.id as usize)
            .is_some_and(|t| t.elem_type == RefType::FUNCREF)
    {
        return Some(h.id);
    }
    for (_, ev) in store.exports(caller_inst) {
        if let ExternVal::Table(h) = ev
            && store
                .tables
                .get(h.id as usize)
                .is_some_and(|t| t.elem_type == RefType::FUNCREF)
        {
            return Some(h.id);
        }
    }
    None
}

impl Store {
    /// Returns the current page count of `h`, or `None` if released or foreign.
    pub fn memory_pages(&self, h: MemoryHandle) -> Option<u32> {
        if h.store_id != self.id {
            return None;
        }
        let ent = self.memories.get(h.id as usize)?;
        if ent.released {
            return None;
        }
        Some(ent.mem.pages() as u32)
    }

    /// Grows `h` by `delta` 64 KiB pages, returning the previous page count.
    pub fn grow_memory(&mut self, h: MemoryHandle, delta: u32) -> Result<u32, LinkError> {
        if h.store_id != self.id {
            return Err(LinkError::Memory(MemoryError::LimitExceeded));
        }
        let ent = self
            .memories
            .get_mut(h.id as usize)
            .ok_or(LinkError::Memory(MemoryError::LimitExceeded))?;
        if ent.released {
            return Err(LinkError::Memory(MemoryError::LimitExceeded));
        }
        let old = ent.mem.pages() as u32;
        let new_total = self
            .total_memory_pages
            .checked_add(delta)
            .ok_or(LinkError::Memory(MemoryError::LimitExceeded))?;
        if new_total > self.max_memory_pages {
            return Err(LinkError::Memory(MemoryError::LimitExceeded));
        }
        ent.mem
            .grow(u64::from(delta))
            .ok_or(LinkError::Memory(MemoryError::LimitExceeded))?;
        ent.view.base = ent.mem.base_ptr();
        ent.view.byte_len = ent.mem.byte_len();
        self.total_memory_pages = new_total;
        self.sync_runtime_pointers();
        Ok(old)
    }

    /// Returns the current element count of `h`, or `None` if released or foreign.
    pub fn table_len(&self, h: TableHandle) -> Option<u32> {
        if h.store_id != self.id {
            return None;
        }
        let tab = self.tables.get(h.id as usize)?;
        if tab.released {
            return None;
        }
        Some(tab.elems().len() as u32)
    }

    /// Reads element `idx` from table `h`.
    pub fn table_get(&self, h: TableHandle, idx: u32) -> Result<Val, LinkError> {
        if h.store_id != self.id {
            return Err(LinkError::Memory(MemoryError::LimitExceeded));
        }
        let tab = self
            .tables
            .get(h.id as usize)
            .filter(|t| !t.released)
            .ok_or(LinkError::Memory(MemoryError::LimitExceeded))?;
        let raw = *tab
            .elems()
            .get(idx as usize)
            .ok_or(LinkError::Trap(Trap::UndefinedElement))?;
        Ok(self.slot_to_val(
            CanonValType::Ref(tab.canon_elem_type),
            ValSlot::from_raw(raw),
        ))
    }

    /// Writes `val` into element `idx` of table `h`.
    pub fn table_set(&mut self, h: TableHandle, idx: u32, val: Val) -> Result<(), LinkError> {
        if h.store_id != self.id {
            return Err(LinkError::Memory(MemoryError::LimitExceeded));
        }
        let (elem_type, canon_rt, len) = {
            let tab = self
                .tables
                .get(h.id as usize)
                .filter(|t| !t.released)
                .ok_or(LinkError::Memory(MemoryError::LimitExceeded))?;
            (tab.elem_type, tab.canon_elem_type, tab.elems().len())
        };
        if (idx as usize) >= len {
            return Err(LinkError::Trap(Trap::UndefinedElement));
        }
        self.validate_val_canon(
            0,
            val,
            CanonValType::Ref(canon_rt),
            ValType::from_ref_type(elem_type),
        )?;
        let raw = self.val_to_slot_checked(val)?.as_raw();
        let tab = &mut self.tables[h.id as usize];
        tab.set_elem(idx as usize, raw, &self.func_entries);
        Ok(())
    }

    /// Grows table `h` by `delta` elements initialized to `init`, returning the old length.
    pub fn grow_table(&mut self, h: TableHandle, delta: u32, init: Val) -> Result<u32, LinkError> {
        if h.store_id != self.id {
            return Err(LinkError::Memory(MemoryError::LimitExceeded));
        }
        let (elem_type, canon_rt) = {
            let tab = self
                .tables
                .get(h.id as usize)
                .filter(|t| !t.released)
                .ok_or(LinkError::Memory(MemoryError::LimitExceeded))?;
            (tab.elem_type, tab.canon_elem_type)
        };
        self.validate_val_canon(
            0,
            init,
            CanonValType::Ref(canon_rt),
            ValType::from_ref_type(elem_type),
        )?;
        let raw = self.val_to_slot_checked(init)?.as_raw();
        self.grow_table_raw(h.id, delta, raw)
    }

    /// Detaches an instance's resource references (memories, tables, globals,
    /// exports) so standalone [`Self::release_memory`], [`Self::release_table`],
    /// and [`Self::release_global`] calls can reclaim backing allocations once
    /// no live instance references them.
    pub fn release_instance(&mut self, id: InstanceId) {
        if id.store_id != self.id {
            return;
        }
        if let Some(inst) = self.instances.get_mut(id.id as usize) {
            inst.memory_ids = Box::new([]);
            inst.memory_ptrs = Box::new([]);
            inst.table_ids = Box::new([]);
            inst.table_ptrs = Box::new([]);
            inst.global_ids = Box::new([]);
            inst.global_ptrs = Box::new([]);
            inst.tag_ids = Box::new([]);
            inst.func_addrs = Box::new([]);
            inst.import_targets = Box::new([]);
            inst.data_segments.clear();
            inst.elem_segments.clear();
            inst.ctx.memories = ptr::null_mut();
            inst.ctx.tables = ptr::null();
            inst.ctx.globals = ptr::null();
            inst.ctx.import_targets = ptr::null();
        }
    }

    /// Releases a standalone linear memory when no live instance references it.
    /// Returns `true` if released (or already released/foreign), `false` if still
    /// referenced by a live instance.
    pub fn release_memory(&mut self, h: MemoryHandle) -> bool {
        if h.store_id != self.id {
            return true;
        }
        if self.instances.iter().any(|i| i.memory_ids.contains(&h.id)) {
            return false;
        }
        let Some(ent) = self.memories.get_mut(h.id as usize) else {
            return true;
        };
        if ent.released {
            return true;
        }
        let pages = ent.mem.pages() as u32;
        let slab_start = ent.mem.base_ptr() as u64;
        let slab_end = slab_start.saturating_add(ent.mem.slab_len() as u64);
        ent.mem.release();
        ent.released = true;
        ent.view = MemoryView {
            base: ptr::null_mut(),
            byte_len: 0,
        };
        if slab_start != 0
            && let Some(pos) = self
                .mem_slabs
                .iter()
                .position(|s| s.start == slab_start && s.end == slab_end)
        {
            self.mem_slabs.swap_remove(pos);
        }
        self.total_memory_pages = self.total_memory_pages.saturating_sub(pages);
        self.sync_runtime_pointers();
        true
    }

    /// Releases a standalone table when no live instance references it.
    /// Returns `true` if released (or already released/foreign), `false` if still
    /// referenced by a live instance.
    pub fn release_table(&mut self, h: TableHandle) -> bool {
        if h.store_id != self.id {
            return true;
        }
        if self.instances.iter().any(|i| i.table_ids.contains(&h.id)) {
            return false;
        }
        let Some(tab) = self.tables.get_mut(h.id as usize) else {
            return true;
        };
        if tab.released {
            return true;
        }
        let elems = tab.elems().len() as u32;
        tab.released = true;
        tab.clear_all();
        self.total_table_elements = self.total_table_elements.saturating_sub(elems);
        self.sync_runtime_pointers();
        true
    }

    /// Releases a standalone global when no live instance references it.
    /// Returns `true` if released (or already released/foreign), `false` if still
    /// referenced by a live instance.
    pub fn release_global(&mut self, h: GlobalHandle) -> bool {
        if h.store_id != self.id {
            return true;
        }
        if self.instances.iter().any(|i| i.global_ids.contains(&h.id)) {
            return false;
        }
        if let Some(g) = self.globals.get_mut(h.id as usize) {
            g.val = default_slot_for_storage(CanonStorageType::Val(g.canon_val_type));
            g.released = true;
        }
        true
    }

    /// Runs WasmGC collection and returns all live host-externref `u64` payloads.
    pub fn collect_live_externref_ids(&mut self) -> Vec<u64> {
        self.collect_gc();
        self.gc.live_host_extern_ids()
    }

    /// Returns the `(params, results)` signature of a function handle in this store.
    pub fn func_sig(&self, h: FuncHandle) -> Option<(Vec<ValType>, Vec<ValType>)> {
        if h.store_id != self.id {
            return None;
        }
        let entry = self.funcs.get(h.id as usize)?;
        Some((entry.ty.params.clone(), entry.ty.results.clone()))
    }

    /// Returns the fixed virtual base pointer and committed byte length of a
    /// live linear memory handle without forming a whole-memory slice borrow.
    pub fn memory_raw_parts(&self, h: MemoryHandle) -> Option<(*mut u8, usize)> {
        if h.store_id != self.id {
            return None;
        }
        let entry = self.memories.get(h.id as usize)?;
        if entry.released {
            return None;
        }
        Some((entry.mem.base_ptr(), entry.mem.byte_len()))
    }

    /// Resolves a raw `Val::FuncRef(Some(raw_id))` index into a typed [`FuncHandle`].
    pub fn func_handle_from_raw(&self, raw_id: u32) -> Option<FuncHandle> {
        if (raw_id as usize) < self.funcs.len() {
            Some(FuncHandle {
                store_id: self.id,
                id: raw_id,
            })
        } else {
            None
        }
    }

    /// Returns the raw `Val::FuncRef` index for a [`FuncHandle`] owned by this store.
    pub fn func_raw_id(&self, h: FuncHandle) -> Option<u32> {
        if h.store_id == self.id && (h.id as usize) < self.funcs.len() {
            Some(h.id)
        } else {
            None
        }
    }
}
