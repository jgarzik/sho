use super::abi::FuncKind;
use super::helpers::{consume_fuel_units, run_or_trap, take_bulk_chunk};
use super::instantiate::default_slot_for_storage;
use super::{
    FUEL_BYTES_PER_UNIT, FUEL_ELEMS_PER_UNIT, NULL_REF, RawVal, ResolvedFunc, Store, ValSlot, VmCtx,
};
use crate::binary::{HeapType, PackedType};
use crate::gc::{GcAllocError, GcArrayData, GcHeap, GcObjKind, storage_may_hold_gc_ref};
use crate::trap::TrapCode;
use crate::types::{CanonHeapType, CanonStorageType, CanonValType, CanonicalTypeId};
use std::ptr;

// ---------------------------------------------------------------------------
// Core 3.0 subtyping, typed-funcref, and WasmGC helpers
// ---------------------------------------------------------------------------

pub(super) const HT_IMM_ABSTRACT_BIT: u32 = 0x8000_0000;

/// Encodes a module-local [`HeapType`] into a 32-bit PIC immediate for `rt_gc_ref_test`.
#[inline]
pub(crate) const fn encode_heap_type_imm(ht: HeapType) -> u32 {
    match ht {
        HeapType::Func => HT_IMM_ABSTRACT_BIT,
        HeapType::Extern => HT_IMM_ABSTRACT_BIT | 1,
        HeapType::Exn => HT_IMM_ABSTRACT_BIT | 2,
        HeapType::Any => HT_IMM_ABSTRACT_BIT | 3,
        HeapType::Eq => HT_IMM_ABSTRACT_BIT | 4,
        HeapType::I31 => HT_IMM_ABSTRACT_BIT | 5,
        HeapType::Struct => HT_IMM_ABSTRACT_BIT | 6,
        HeapType::Array => HT_IMM_ABSTRACT_BIT | 7,
        HeapType::NoFunc => HT_IMM_ABSTRACT_BIT | 8,
        HeapType::NoExtern => HT_IMM_ABSTRACT_BIT | 9,
        HeapType::NoExn => HT_IMM_ABSTRACT_BIT | 10,
        HeapType::None => HT_IMM_ABSTRACT_BIT | 11,
        HeapType::Concrete(idx) => idx,
    }
}

#[inline]
pub(super) fn decode_heap_type_imm(imm: u32, store_type_ids: &[u32]) -> Option<CanonHeapType> {
    if (imm & HT_IMM_ABSTRACT_BIT) != 0 {
        match imm & !HT_IMM_ABSTRACT_BIT {
            0 => Some(CanonHeapType::Func),
            1 => Some(CanonHeapType::Extern),
            2 => Some(CanonHeapType::Exn),
            3 => Some(CanonHeapType::Any),
            4 => Some(CanonHeapType::Eq),
            5 => Some(CanonHeapType::I31),
            6 => Some(CanonHeapType::Struct),
            7 => Some(CanonHeapType::Array),
            8 => Some(CanonHeapType::NoFunc),
            9 => Some(CanonHeapType::NoExtern),
            10 => Some(CanonHeapType::NoExn),
            11 => Some(CanonHeapType::None),
            _ => None,
        }
    } else {
        store_type_ids
            .get(imm as usize)
            .map(|&id| CanonHeapType::Canonical(CanonicalTypeId(id)))
    }
}

#[inline]
pub(super) fn gc_err_to_trap(store: &mut Store, _err: GcAllocError) -> TrapCode {
    store.last_host_error = Some("WasmGC heap quota exceeded".to_owned());
    TrapCode::HostError
}

/// RAII guard that unconditionally clears `store_rt.gc_safepoint_{rbp,pc}` on
/// scope exit (including early `?` error returns before `run_or_trap` traps).
struct SafepointGuard(*mut VmCtx);

impl Drop for SafepointGuard {
    #[inline]
    fn drop(&mut self) {
        // SAFETY: `self.0` is a live `VmCtx` whose `store_rt` outlives the helper.
        unsafe {
            let rt = (*self.0).store_rt;
            (*rt).gc_safepoint_rbp = 0;
            (*rt).gc_safepoint_pc = 0;
        }
    }
}

/// Resolves a `call_ref` / `return_call_ref` target into `store_rt.indirect_target`,
/// trapping `TrapCode::NullFuncReference` if `raw_ref` is null.
pub(crate) unsafe extern "C" fn rt_resolve_call_ref(ctx: *mut VmCtx, raw_ref: u64) {
    // SAFETY: JIT caller guarantees `ctx` is a valid active `*mut VmCtx` under an active `TrapFrameGuard`.
    unsafe {
        run_or_trap(ctx, || {
            if raw_ref == NULL_REF {
                return Err(TrapCode::NullFuncReference);
            }
            let store_rt_ptr = (*ctx).store_rt;
            let resolved = {
                let store = &*(*store_rt_ptr).store;
                let func_addr = raw_ref as usize;
                let Some(callee) = store.funcs.get(func_addr) else {
                    return Err(TrapCode::NullFuncReference);
                };
                match callee.kind {
                    FuncKind::Wasm {
                        entry_ptr,
                        clif_entry_ptr,
                        vmctx,
                        mem0_base,
                    } => ResolvedFunc {
                        entry_ptr,
                        vmctx,
                        mem0_base,
                        func_addr: func_addr as u64,
                        clif_entry_ptr,
                    },
                    FuncKind::Host { .. } => ResolvedFunc {
                        entry_ptr: ptr::null(),
                        vmctx: ptr::null_mut(),
                        mem0_base: ptr::null_mut(),
                        func_addr: func_addr as u64,
                        clif_entry_ptr: ptr::null(),
                    },
                }
            };
            (*store_rt_ptr).indirect_target = resolved;
            Ok(())
        });
    }
}

/// Allocates a WasmGC struct of module-local `type_idx` from `store.call_args[..num_fields]`.
pub(crate) unsafe extern "C" fn rt_gc_struct_new(ctx: *mut VmCtx, type_idx: u32) -> u64 {
    // SAFETY: JIT caller guarantees `ctx` is a valid active `*mut VmCtx` under an active `TrapFrameGuard`.
    unsafe {
        run_or_trap(ctx, || {
            let _sp = SafepointGuard(ctx);
            let inst_id = (*ctx).instance_id as usize;
            let (cid, num_fields) = {
                let store = VmCtx::store(ctx);
                let cid =
                    CanonicalTypeId(store.instances[inst_id].store_type_ids[type_idx as usize]);
                let st = store
                    .types
                    .get(cid)
                    .and_then(|e| e.as_struct())
                    .ok_or(TrapCode::Unreachable)?;
                (cid, st.fields.len())
            };
            let fuel_cost = 1u64.saturating_add((num_fields as u64).div_ceil(8));
            consume_fuel_units(ctx, fuel_cost)?;
            let store = VmCtx::store_mut(ctx);
            let incoming = GcHeap::struct_bytes(num_fields);
            if store.gc.should_collect(incoming) {
                let base = store.active_temp_roots.len();
                let st = store
                    .types
                    .get(cid)
                    .and_then(|e| e.as_struct())
                    .ok_or(TrapCode::Unreachable)?;
                for (i, f) in st.fields.iter().enumerate() {
                    if storage_may_hold_gc_ref(&store.types, f.storage) {
                        store.active_temp_roots.push(store.call_args[i].as_raw());
                    }
                }
                store.collect_gc();
                store.active_temp_roots.truncate(base);
            }
            if let Err(e) = store.gc.check_quota(incoming) {
                return Err(gc_err_to_trap(store, e));
            }
            let mut fields = Vec::new();
            if fields.try_reserve_exact(num_fields).is_err() {
                return Err(gc_err_to_trap(store, GcAllocError::Oom));
            }
            fields.extend_from_slice(&store.call_args[..num_fields]);
            store
                .gc
                .alloc_struct(cid, fields.into_boxed_slice())
                .map_err(|e| gc_err_to_trap(store, e))
                .map(RawVal::as_u64)
        })
    }
}

/// Allocates a default-initialized WasmGC struct of module-local `type_idx`.
pub(crate) unsafe extern "C" fn rt_gc_struct_new_default(ctx: *mut VmCtx, type_idx: u32) -> u64 {
    // SAFETY: JIT caller guarantees `ctx` is a valid active `*mut VmCtx` under an active `TrapFrameGuard`.
    unsafe {
        run_or_trap(ctx, || {
            let _sp = SafepointGuard(ctx);
            let inst_id = (*ctx).instance_id as usize;
            let (cid, num_fields) = {
                let store = VmCtx::store(ctx);
                let cid =
                    CanonicalTypeId(store.instances[inst_id].store_type_ids[type_idx as usize]);
                let st = store
                    .types
                    .get(cid)
                    .and_then(|e| e.as_struct())
                    .ok_or(TrapCode::Unreachable)?;
                (cid, st.fields.len())
            };
            let fuel_cost = 1u64.saturating_add((num_fields as u64).div_ceil(8));
            consume_fuel_units(ctx, fuel_cost)?;
            let store = VmCtx::store_mut(ctx);
            let incoming = GcHeap::struct_bytes(num_fields);
            if store.gc.should_collect(incoming) {
                store.collect_gc();
            }
            if let Err(e) = store.gc.check_quota(incoming) {
                return Err(gc_err_to_trap(store, e));
            }
            let mut fields = Vec::new();
            if fields.try_reserve_exact(num_fields).is_err() {
                return Err(gc_err_to_trap(store, GcAllocError::Oom));
            }
            {
                let st = store
                    .types
                    .get(cid)
                    .and_then(|e| e.as_struct())
                    .ok_or(TrapCode::Unreachable)?;
                for f in st.fields.iter() {
                    fields.push(default_slot_for_storage(f.storage));
                }
            }
            store
                .gc
                .alloc_struct(cid, fields.into_boxed_slice())
                .map_err(|e| gc_err_to_trap(store, e))
                .map(RawVal::as_u64)
        })
    }
}

/// Reads unpacked field `field_idx` of a WasmGC struct (for `v128`, writes the
/// 16-byte `ValSlot` to `store.call_rets[0]` as well).
pub(crate) unsafe extern "C" fn rt_gc_struct_get(
    ctx: *mut VmCtx,
    raw_ref: u64,
    _type_idx: u32,
    field_idx: u32,
) -> u64 {
    // SAFETY: JIT caller guarantees `ctx` is a valid active `*mut VmCtx` under an active `TrapFrameGuard`.
    unsafe {
        run_or_trap(ctx, || {
            if raw_ref == NULL_REF {
                return Err(TrapCode::NullStructReference);
            }
            let store = VmCtx::store_mut(ctx);
            let Some(obj) = store.gc.get(RawVal(raw_ref)) else {
                return Err(TrapCode::NullStructReference);
            };
            let GcObjKind::Struct(fields) = &obj.kind else {
                return Err(TrapCode::NullStructReference);
            };
            let slot = fields[field_idx as usize];
            store.call_rets[0] = slot;
            Ok(slot.lo)
        })
    }
}

/// Reads packed field `field_idx` (`i8`/`i16`) with sign extension (`struct.get_s`).
pub(crate) unsafe extern "C" fn rt_gc_struct_get_s(
    ctx: *mut VmCtx,
    raw_ref: u64,
    type_idx: u32,
    field_idx: u32,
) -> u64 {
    // SAFETY: JIT caller guarantees `ctx` is a valid active `*mut VmCtx` under an active `TrapFrameGuard`.
    unsafe {
        run_or_trap(ctx, || {
            if raw_ref == NULL_REF {
                return Err(TrapCode::NullStructReference);
            }
            let inst_id = (*ctx).instance_id as usize;
            let store = VmCtx::store(ctx);
            let cid = CanonicalTypeId(store.instances[inst_id].store_type_ids[type_idx as usize]);
            let storage = store
                .types
                .get(cid)
                .and_then(|e| e.as_struct())
                .and_then(|st| st.fields.get(field_idx as usize))
                .ok_or(TrapCode::Unreachable)?
                .storage;
            let Some(obj) = store.gc.get(RawVal(raw_ref)) else {
                return Err(TrapCode::NullStructReference);
            };
            let GcObjKind::Struct(fields) = &obj.kind else {
                return Err(TrapCode::NullStructReference);
            };
            let raw = fields[field_idx as usize].lo;
            let val = match storage {
                CanonStorageType::Packed(PackedType::I8) => i32::from(raw as u8 as i8) as u32,
                CanonStorageType::Packed(PackedType::I16) => i32::from(raw as u16 as i16) as u32,
                _ => raw as u32,
            };
            Ok(u64::from(val))
        })
    }
}

/// Reads packed field `field_idx` (`i8`/`i16`) with zero extension (`struct.get_u`).
pub(crate) unsafe extern "C" fn rt_gc_struct_get_u(
    ctx: *mut VmCtx,
    raw_ref: u64,
    type_idx: u32,
    field_idx: u32,
) -> u64 {
    // SAFETY: JIT caller guarantees `ctx` is a valid active `*mut VmCtx` under an active `TrapFrameGuard`.
    unsafe {
        run_or_trap(ctx, || {
            if raw_ref == NULL_REF {
                return Err(TrapCode::NullStructReference);
            }
            let inst_id = (*ctx).instance_id as usize;
            let store = VmCtx::store(ctx);
            let cid = CanonicalTypeId(store.instances[inst_id].store_type_ids[type_idx as usize]);
            let storage = store
                .types
                .get(cid)
                .and_then(|e| e.as_struct())
                .and_then(|st| st.fields.get(field_idx as usize))
                .ok_or(TrapCode::Unreachable)?
                .storage;
            let Some(obj) = store.gc.get(RawVal(raw_ref)) else {
                return Err(TrapCode::NullStructReference);
            };
            let GcObjKind::Struct(fields) = &obj.kind else {
                return Err(TrapCode::NullStructReference);
            };
            let raw = fields[field_idx as usize].lo;
            let val = match storage {
                CanonStorageType::Packed(PackedType::I8) => u32::from(raw as u8),
                CanonStorageType::Packed(PackedType::I16) => u32::from(raw as u16),
                _ => raw as u32,
            };
            Ok(u64::from(val))
        })
    }
}

/// Writes mutable field `field_idx` of a WasmGC struct (`v128` reads `store.call_args[0]`).
pub(crate) unsafe extern "C" fn rt_gc_struct_set(
    ctx: *mut VmCtx,
    raw_ref: u64,
    type_idx: u32,
    field_idx: u32,
    val_lo: u64,
) {
    // SAFETY: JIT caller guarantees `ctx` is a valid active `*mut VmCtx` under an active `TrapFrameGuard`.
    unsafe {
        run_or_trap(ctx, || {
            if raw_ref == NULL_REF {
                return Err(TrapCode::NullStructReference);
            }
            let inst_id = (*ctx).instance_id as usize;
            let store = VmCtx::store_mut(ctx);
            let cid = CanonicalTypeId(store.instances[inst_id].store_type_ids[type_idx as usize]);
            let storage = store
                .types
                .get(cid)
                .and_then(|e| e.as_struct())
                .and_then(|st| st.fields.get(field_idx as usize))
                .ok_or(TrapCode::Unreachable)?
                .storage;
            let slot = if storage == CanonStorageType::Val(CanonValType::V128) {
                store.call_args[0]
            } else {
                ValSlot::new(val_lo, 0)
            };
            let Some(obj) = store.gc.get_mut(RawVal(raw_ref)) else {
                return Err(TrapCode::NullStructReference);
            };
            let GcObjKind::Struct(fields) = &mut obj.kind else {
                return Err(TrapCode::NullStructReference);
            };
            fields[field_idx as usize] = slot;
            Ok(())
        });
    }
}

/// Allocates a WasmGC array of `len` elements filled with `store.call_args[0]`.
pub(crate) unsafe extern "C" fn rt_gc_array_new(ctx: *mut VmCtx, type_idx: u32, len: u32) -> u64 {
    // SAFETY: JIT caller guarantees `ctx` is a valid active `*mut VmCtx` under an active `TrapFrameGuard`.
    unsafe {
        run_or_trap(ctx, || {
            let _sp = SafepointGuard(ctx);
            let inst_id = (*ctx).instance_id as usize;
            let len_usize = len as usize;
            let (cid, storage, trace_refs, incoming, max_bytes) = {
                let store = VmCtx::store(ctx);
                let cid =
                    CanonicalTypeId(store.instances[inst_id].store_type_ids[type_idx as usize]);
                let arr_ty = store
                    .types
                    .get(cid)
                    .and_then(|e| e.as_array())
                    .ok_or(TrapCode::Unreachable)?;
                let storage = arr_ty.element.storage;
                let trace_refs = storage_may_hold_gc_ref(&store.types, storage);
                let incoming = GcHeap::array_bytes(storage, len_usize);
                (cid, storage, trace_refs, incoming, store.gc.max_bytes())
            };
            // Reject impossible allocations exceeding the entire GC heap cap BEFORE
            // charging element-proportional fuel.
            if incoming > max_bytes {
                let store = VmCtx::store_mut(ctx);
                return Err(gc_err_to_trap(store, GcAllocError::QuotaExceeded));
            }
            let fuel_cost =
                1u64.saturating_add((len_usize as u64).div_ceil(FUEL_ELEMS_PER_UNIT as u64));
            consume_fuel_units(ctx, fuel_cost)?;
            let store = VmCtx::store_mut(ctx);
            let init = store.call_args[0];
            if store.gc.should_collect(incoming) {
                let base = store.active_temp_roots.len();
                if trace_refs {
                    store.active_temp_roots.push(init.as_raw());
                }
                store.collect_gc();
                store.active_temp_roots.truncate(base);
            }
            if let Err(e) = store.gc.check_quota(incoming) {
                return Err(gc_err_to_trap(store, e));
            }
            GcArrayData::new_filled(storage, len_usize, init, trace_refs)
                .and_then(|data| store.gc.alloc_array(cid, data))
                .map_err(|e| gc_err_to_trap(store, e))
                .map(RawVal::as_u64)
        })
    }
}

/// Allocates a default-initialized WasmGC array of `len` elements.
pub(crate) unsafe extern "C" fn rt_gc_array_new_default(
    ctx: *mut VmCtx,
    type_idx: u32,
    len: u32,
) -> u64 {
    // SAFETY: JIT caller guarantees `ctx` is a valid active `*mut VmCtx` under an active `TrapFrameGuard`.
    unsafe {
        run_or_trap(ctx, || {
            let _sp = SafepointGuard(ctx);
            let inst_id = (*ctx).instance_id as usize;
            let len_usize = len as usize;
            let (cid, storage, trace_refs, incoming, max_bytes) = {
                let store = VmCtx::store(ctx);
                let cid =
                    CanonicalTypeId(store.instances[inst_id].store_type_ids[type_idx as usize]);
                let arr_ty = store
                    .types
                    .get(cid)
                    .and_then(|e| e.as_array())
                    .ok_or(TrapCode::Unreachable)?;
                let storage = arr_ty.element.storage;
                let trace_refs = storage_may_hold_gc_ref(&store.types, storage);
                let incoming = GcHeap::array_bytes(storage, len_usize);
                (cid, storage, trace_refs, incoming, store.gc.max_bytes())
            };
            if incoming > max_bytes {
                let store = VmCtx::store_mut(ctx);
                return Err(gc_err_to_trap(store, GcAllocError::QuotaExceeded));
            }
            let fuel_cost =
                1u64.saturating_add((len_usize as u64).div_ceil(FUEL_ELEMS_PER_UNIT as u64));
            consume_fuel_units(ctx, fuel_cost)?;
            let store = VmCtx::store_mut(ctx);
            if store.gc.should_collect(incoming) {
                store.collect_gc();
            }
            if let Err(e) = store.gc.check_quota(incoming) {
                return Err(gc_err_to_trap(store, e));
            }
            let init = default_slot_for_storage(storage);
            GcArrayData::new_filled(storage, len_usize, init, trace_refs)
                .and_then(|data| store.gc.alloc_array(cid, data))
                .map_err(|e| gc_err_to_trap(store, e))
                .map(RawVal::as_u64)
        })
    }
}

/// Allocates a WasmGC array of `len` elements copied from `store.call_args[..len]`.
pub(crate) unsafe extern "C" fn rt_gc_array_new_fixed(
    ctx: *mut VmCtx,
    type_idx: u32,
    len: u32,
) -> u64 {
    // SAFETY: JIT caller guarantees `ctx` is a valid active `*mut VmCtx` under an active `TrapFrameGuard`.
    unsafe {
        run_or_trap(ctx, || {
            let _sp = SafepointGuard(ctx);
            let inst_id = (*ctx).instance_id as usize;
            let len_usize = len as usize;
            let (cid, storage, trace_refs) = {
                let store = VmCtx::store(ctx);
                let cid =
                    CanonicalTypeId(store.instances[inst_id].store_type_ids[type_idx as usize]);
                let arr_ty = store
                    .types
                    .get(cid)
                    .and_then(|e| e.as_array())
                    .ok_or(TrapCode::Unreachable)?;
                let storage = arr_ty.element.storage;
                let trace_refs = storage_may_hold_gc_ref(&store.types, storage);
                (cid, storage, trace_refs)
            };
            let fuel_cost =
                1u64.saturating_add((len_usize as u64).div_ceil(FUEL_ELEMS_PER_UNIT as u64));
            consume_fuel_units(ctx, fuel_cost)?;
            let store = VmCtx::store_mut(ctx);
            let incoming = GcHeap::array_bytes(storage, len_usize);
            if store.gc.should_collect(incoming) {
                let base = store.active_temp_roots.len();
                if trace_refs {
                    for i in 0..len_usize {
                        store.active_temp_roots.push(store.call_args[i].as_raw());
                    }
                }
                store.collect_gc();
                store.active_temp_roots.truncate(base);
            }
            if let Err(e) = store.gc.check_quota(incoming) {
                return Err(gc_err_to_trap(store, e));
            }
            GcArrayData::new_filled(storage, len_usize, ValSlot::ZERO, trace_refs)
                .and_then(|mut data| {
                    for (i, &slot) in store.call_args.iter().enumerate().take(len_usize) {
                        data.set_slot(i, slot);
                    }
                    store.gc.alloc_array(cid, data)
                })
                .map_err(|e| gc_err_to_trap(store, e))
                .map(RawVal::as_u64)
        })
    }
}

/// Allocates a WasmGC numeric/vector/packed array initialized from data segment `data_idx`.
pub(crate) unsafe extern "C" fn rt_gc_array_new_data(
    ctx: *mut VmCtx,
    type_idx: u32,
    data_idx: u32,
    data_off: u32,
    len: u32,
) -> u64 {
    // SAFETY: JIT caller guarantees `ctx` is a valid active `*mut VmCtx` under an active `TrapFrameGuard`.
    unsafe {
        run_or_trap(ctx, || {
            let _sp = SafepointGuard(ctx);
            let inst_id = (*ctx).instance_id as usize;
            let len_usize = len as usize;
            let off_usize = data_off as usize;
            let (cid, storage, elem_width) = {
                let store = VmCtx::store(ctx);
                let cid =
                    CanonicalTypeId(store.instances[inst_id].store_type_ids[type_idx as usize]);
                let arr_ty = store
                    .types
                    .get(cid)
                    .and_then(|e| e.as_array())
                    .ok_or(TrapCode::Unreachable)?;
                let storage = arr_ty.element.storage;
                let width = match storage {
                    CanonStorageType::Packed(PackedType::I8) => 1usize,
                    CanonStorageType::Packed(PackedType::I16) => 2,
                    CanonStorageType::Val(CanonValType::I32 | CanonValType::F32) => 4,
                    CanonStorageType::Val(CanonValType::I64 | CanonValType::F64) => 8,
                    CanonStorageType::Val(CanonValType::V128) => 16,
                    CanonStorageType::Val(CanonValType::Ref(_)) => {
                        return Err(TrapCode::Unreachable);
                    }
                };
                let seg_len = store.instances[inst_id].data_segments[data_idx as usize]
                    .as_deref()
                    .map_or(0, <[u8]>::len);
                let ok = len_usize
                    .checked_mul(width)
                    .and_then(|bl| off_usize.checked_add(bl))
                    .is_some_and(|end| end <= seg_len);
                if !ok {
                    return Err(TrapCode::MemoryOutOfBounds);
                }
                (cid, storage, width)
            };
            let fuel_cost = 1u64.saturating_add(
                ((len_usize * elem_width) as u64).div_ceil(FUEL_BYTES_PER_UNIT as u64),
            );
            consume_fuel_units(ctx, fuel_cost)?;
            let store = VmCtx::store_mut(ctx);
            let incoming = GcHeap::array_bytes(storage, len_usize);
            if store.gc.should_collect(incoming) {
                store.collect_gc();
            }
            if let Err(e) = store.gc.check_quota(incoming) {
                return Err(gc_err_to_trap(store, e));
            }
            let mut data = GcArrayData::new_filled(storage, len_usize, ValSlot::ZERO, false)
                .map_err(|e| gc_err_to_trap(store, e))?;
            {
                let seg: &[u8] = store.instances[inst_id].data_segments[data_idx as usize]
                    .as_deref()
                    .unwrap_or(&[]);
                let byte_len = len_usize * elem_width;
                if data
                    .init_from_bytes(0, len_usize, &seg[off_usize..off_usize + byte_len])
                    .is_none()
                {
                    return Err(TrapCode::MemoryOutOfBounds);
                }
            }
            store
                .gc
                .alloc_array(cid, data)
                .map_err(|e| gc_err_to_trap(store, e))
                .map(RawVal::as_u64)
        })
    }
}

/// Allocates a WasmGC reference array initialized from element segment `elem_idx`.
pub(crate) unsafe extern "C" fn rt_gc_array_new_elem(
    ctx: *mut VmCtx,
    type_idx: u32,
    elem_idx: u32,
    elem_off: u32,
    len: u32,
) -> u64 {
    // SAFETY: JIT caller guarantees `ctx` is a valid active `*mut VmCtx` under an active `TrapFrameGuard`.
    unsafe {
        run_or_trap(ctx, || {
            let _sp = SafepointGuard(ctx);
            let inst_id = (*ctx).instance_id as usize;
            let len_usize = len as usize;
            let off_usize = elem_off as usize;
            let (cid, storage, trace_refs) = {
                let store = VmCtx::store(ctx);
                let cid =
                    CanonicalTypeId(store.instances[inst_id].store_type_ids[type_idx as usize]);
                let arr_ty = store
                    .types
                    .get(cid)
                    .and_then(|e| e.as_array())
                    .ok_or(TrapCode::Unreachable)?;
                let storage = arr_ty.element.storage;
                let trace_refs = storage_may_hold_gc_ref(&store.types, storage);
                let seg_len = store.instances[inst_id].elem_segments[elem_idx as usize]
                    .as_deref()
                    .map_or(0, <[RawVal]>::len);
                if !off_usize
                    .checked_add(len_usize)
                    .is_some_and(|e| e <= seg_len)
                {
                    return Err(TrapCode::UndefinedElement);
                }
                (cid, storage, trace_refs)
            };
            let fuel_cost =
                1u64.saturating_add((len_usize as u64).div_ceil(FUEL_ELEMS_PER_UNIT as u64));
            consume_fuel_units(ctx, fuel_cost)?;
            let store = VmCtx::store_mut(ctx);
            let incoming = GcHeap::array_bytes(storage, len_usize);
            if store.gc.should_collect(incoming) {
                store.collect_gc();
            }
            if let Err(e) = store.gc.check_quota(incoming) {
                return Err(gc_err_to_trap(store, e));
            }
            let mut elems = Vec::new();
            if elems.try_reserve_exact(len_usize).is_err() {
                return Err(gc_err_to_trap(store, GcAllocError::Oom));
            }
            {
                let seg: &[RawVal] = store.instances[inst_id].elem_segments[elem_idx as usize]
                    .as_deref()
                    .unwrap_or(&[]);
                elems.extend_from_slice(&seg[off_usize..off_usize + len_usize]);
            }
            let data = GcArrayData::Ref {
                elems: elems.into_boxed_slice(),
                trace_refs,
            };
            store
                .gc
                .alloc_array(cid, data)
                .map_err(|e| gc_err_to_trap(store, e))
                .map(RawVal::as_u64)
        })
    }
}

/// Reads unpacked element `idx` from a WasmGC array (also writes `store.call_rets[0]` for `v128`).
pub(crate) unsafe extern "C" fn rt_gc_array_get(
    ctx: *mut VmCtx,
    raw_ref: u64,
    _type_idx: u32,
    idx: u32,
) -> u64 {
    // SAFETY: JIT caller guarantees `ctx` is a valid active `*mut VmCtx` under an active `TrapFrameGuard`.
    unsafe {
        run_or_trap(ctx, || {
            if raw_ref == NULL_REF {
                return Err(TrapCode::NullArrayReference);
            }
            let store = VmCtx::store_mut(ctx);
            let Some(obj) = store.gc.get(RawVal(raw_ref)) else {
                return Err(TrapCode::NullArrayReference);
            };
            let GcObjKind::Array(arr) = &obj.kind else {
                return Err(TrapCode::NullArrayReference);
            };
            let Some(slot) = arr.get_slot(idx as usize) else {
                return Err(TrapCode::ArrayOutOfBounds);
            };
            store.call_rets[0] = slot;
            Ok(slot.lo)
        })
    }
}

/// Reads packed element `idx` with sign extension (`array.get_s`).
pub(crate) unsafe extern "C" fn rt_gc_array_get_s(
    ctx: *mut VmCtx,
    raw_ref: u64,
    _type_idx: u32,
    idx: u32,
) -> u64 {
    // SAFETY: JIT caller guarantees `ctx` is a valid active `*mut VmCtx` under an active `TrapFrameGuard`.
    unsafe {
        run_or_trap(ctx, || {
            if raw_ref == NULL_REF {
                return Err(TrapCode::NullArrayReference);
            }
            let store = VmCtx::store(ctx);
            let Some(obj) = store.gc.get(RawVal(raw_ref)) else {
                return Err(TrapCode::NullArrayReference);
            };
            let GcObjKind::Array(arr) = &obj.kind else {
                return Err(TrapCode::NullArrayReference);
            };
            let Some(v) = arr.get_packed_s(idx as usize) else {
                return Err(TrapCode::ArrayOutOfBounds);
            };
            Ok(u64::from(v as u32))
        })
    }
}

/// Reads packed element `idx` with zero extension (`array.get_u`).
pub(crate) unsafe extern "C" fn rt_gc_array_get_u(
    ctx: *mut VmCtx,
    raw_ref: u64,
    _type_idx: u32,
    idx: u32,
) -> u64 {
    // SAFETY: JIT caller guarantees `ctx` is a valid active `*mut VmCtx` under an active `TrapFrameGuard`.
    unsafe {
        run_or_trap(ctx, || {
            if raw_ref == NULL_REF {
                return Err(TrapCode::NullArrayReference);
            }
            let store = VmCtx::store(ctx);
            let Some(obj) = store.gc.get(RawVal(raw_ref)) else {
                return Err(TrapCode::NullArrayReference);
            };
            let GcObjKind::Array(arr) = &obj.kind else {
                return Err(TrapCode::NullArrayReference);
            };
            let Some(v) = arr.get_packed_u(idx as usize) else {
                return Err(TrapCode::ArrayOutOfBounds);
            };
            Ok(u64::from(v))
        })
    }
}

/// Writes element `idx` of a mutable WasmGC array (`v128` reads `store.call_args[0]`).
pub(crate) unsafe extern "C" fn rt_gc_array_set(
    ctx: *mut VmCtx,
    raw_ref: u64,
    type_idx: u32,
    idx: u32,
    val_lo: u64,
) {
    // SAFETY: JIT caller guarantees `ctx` is a valid active `*mut VmCtx` under an active `TrapFrameGuard`.
    unsafe {
        run_or_trap(ctx, || {
            if raw_ref == NULL_REF {
                return Err(TrapCode::NullArrayReference);
            }
            let inst_id = (*ctx).instance_id as usize;
            let store = VmCtx::store_mut(ctx);
            let cid = CanonicalTypeId(store.instances[inst_id].store_type_ids[type_idx as usize]);
            let storage = store
                .types
                .get(cid)
                .and_then(|e| e.as_array())
                .ok_or(TrapCode::Unreachable)?
                .element
                .storage;
            let slot = if storage == CanonStorageType::Val(CanonValType::V128) {
                store.call_args[0]
            } else {
                ValSlot::new(val_lo, 0)
            };
            let Some(obj) = store.gc.get_mut(RawVal(raw_ref)) else {
                return Err(TrapCode::NullArrayReference);
            };
            let GcObjKind::Array(arr) = &mut obj.kind else {
                return Err(TrapCode::NullArrayReference);
            };
            arr.set_slot(idx as usize, slot)
                .ok_or(TrapCode::ArrayOutOfBounds)
        });
    }
}

/// Returns the length of a WasmGC array (`array.len`), trapping if null.
pub(crate) unsafe extern "C" fn rt_gc_array_len(ctx: *mut VmCtx, raw_ref: u64) -> u64 {
    // SAFETY: JIT caller guarantees `ctx` is a valid active `*mut VmCtx` under an active `TrapFrameGuard`.
    unsafe {
        run_or_trap(ctx, || {
            if raw_ref == NULL_REF {
                return Err(TrapCode::NullArrayReference);
            }
            let store = VmCtx::store(ctx);
            let Some(obj) = store.gc.get(RawVal(raw_ref)) else {
                return Err(TrapCode::NullArrayReference);
            };
            let GcObjKind::Array(arr) = &obj.kind else {
                return Err(TrapCode::NullArrayReference);
            };
            Ok(arr.len() as u64)
        })
    }
}

/// Fills `dst_off..dst_off+len` of a mutable WasmGC array with `store.call_args[0]`.
pub(crate) unsafe extern "C" fn rt_gc_array_fill(
    ctx: *mut VmCtx,
    raw_ref: u64,
    _type_idx: u32,
    dst_off: u32,
    len: u32,
) {
    // SAFETY: JIT caller guarantees `ctx` is a valid active `*mut VmCtx` under an active `TrapFrameGuard`.
    unsafe {
        run_or_trap(ctx, || {
            if raw_ref == NULL_REF {
                return Err(TrapCode::NullArrayReference);
            }
            let start = dst_off as usize;
            let count = len as usize;
            let val = {
                let store = VmCtx::store(ctx);
                let Some(obj) = store.gc.get(RawVal(raw_ref)) else {
                    return Err(TrapCode::NullArrayReference);
                };
                let GcObjKind::Array(arr) = &obj.kind else {
                    return Err(TrapCode::NullArrayReference);
                };
                if !start.checked_add(count).is_some_and(|e| e <= arr.len()) {
                    return Err(TrapCode::ArrayOutOfBounds);
                }
                store.call_args[0]
            };
            let mut done = 0usize;
            while done < count {
                let chunk = take_bulk_chunk(ctx, count - done, FUEL_ELEMS_PER_UNIT)?;
                let store = VmCtx::store_mut(ctx);
                let Some(GcObjKind::Array(arr)) =
                    store.gc.get_mut(RawVal(raw_ref)).map(|o| &mut o.kind)
                else {
                    return Err(TrapCode::NullArrayReference);
                };
                arr.fill_range(start + done, chunk, val)
                    .ok_or(TrapCode::ArrayOutOfBounds)?;
                done += chunk;
            }
            Ok(())
        });
    }
}

/// Copies `len` elements between two WasmGC arrays (supporting overlap when `dst_ref == src_ref`).
pub(crate) unsafe extern "C" fn rt_gc_array_copy(
    ctx: *mut VmCtx,
    dst_ref: u64,
    dst_off: u32,
    src_ref: u64,
    src_off: u32,
    len: u32,
) {
    // SAFETY: JIT caller guarantees `ctx` is a valid active `*mut VmCtx` under an active `TrapFrameGuard`.
    unsafe {
        run_or_trap(ctx, || {
            if dst_ref == NULL_REF || src_ref == NULL_REF {
                return Err(TrapCode::NullArrayReference);
            }
            let d_start = dst_off as usize;
            let s_start = src_off as usize;
            let count = len as usize;
            {
                let store = VmCtx::store(ctx);
                let Some(GcObjKind::Array(d_arr)) = store.gc.get(RawVal(dst_ref)).map(|o| &o.kind)
                else {
                    return Err(TrapCode::NullArrayReference);
                };
                let Some(GcObjKind::Array(s_arr)) = store.gc.get(RawVal(src_ref)).map(|o| &o.kind)
                else {
                    return Err(TrapCode::NullArrayReference);
                };
                let ok = d_start.checked_add(count).is_some_and(|e| e <= d_arr.len())
                    && s_start.checked_add(count).is_some_and(|e| e <= s_arr.len());
                if !ok {
                    return Err(TrapCode::ArrayOutOfBounds);
                }
            }
            if count == 0 {
                return Ok(());
            }
            let copy_backward =
                dst_ref == src_ref && d_start > s_start && d_start < s_start + count;
            let mut done = 0usize;
            while done < count {
                let remaining = count - done;
                let chunk = take_bulk_chunk(ctx, remaining, FUEL_ELEMS_PER_UNIT)?;
                let store = VmCtx::store_mut(ctx);
                if dst_ref == src_ref {
                    let off = if copy_backward {
                        remaining - chunk
                    } else {
                        done
                    };
                    let Some(GcObjKind::Array(arr)) =
                        store.gc.get_mut(RawVal(dst_ref)).map(|o| &mut o.kind)
                    else {
                        return Err(TrapCode::NullArrayReference);
                    };
                    arr.copy_within_checked(d_start + off, s_start + off, chunk)
                        .ok_or(TrapCode::ArrayOutOfBounds)?;
                } else {
                    let Some((dst_obj, src_obj)) =
                        store.gc.get_two_mut(RawVal(dst_ref), RawVal(src_ref))
                    else {
                        return Err(TrapCode::NullArrayReference);
                    };
                    let (GcObjKind::Array(d_arr), GcObjKind::Array(s_arr)) =
                        (&mut dst_obj.kind, &src_obj.kind)
                    else {
                        return Err(TrapCode::NullArrayReference);
                    };
                    d_arr
                        .copy_from_other(d_start + done, s_arr, s_start + done, chunk)
                        .ok_or(TrapCode::ArrayOutOfBounds)?;
                }
                done += chunk;
            }
            Ok(())
        });
    }
}

/// Initializes a range of a mutable numeric/vector/packed WasmGC array from data segment `data_idx`.
pub(crate) unsafe extern "C" fn rt_gc_array_init_data(
    ctx: *mut VmCtx,
    dst_ref: u64,
    data_idx: u32,
    dst_off: u32,
    src_off: u32,
    len: u32,
) {
    // SAFETY: JIT caller guarantees `ctx` is a valid active `*mut VmCtx` under an active `TrapFrameGuard`.
    unsafe {
        run_or_trap(ctx, || {
            if dst_ref == NULL_REF {
                return Err(TrapCode::NullArrayReference);
            }
            let inst_id = (*ctx).instance_id as usize;
            let d_start = dst_off as usize;
            let s_start = src_off as usize;
            let count = len as usize;
            let elem_width = {
                let store = VmCtx::store(ctx);
                let Some(GcObjKind::Array(arr)) = store.gc.get(RawVal(dst_ref)).map(|o| &o.kind)
                else {
                    return Err(TrapCode::NullArrayReference);
                };
                let width = arr.elem_byte_width().ok_or(TrapCode::ArrayOutOfBounds)?;
                if !d_start.checked_add(count).is_some_and(|e| e <= arr.len()) {
                    return Err(TrapCode::ArrayOutOfBounds);
                }
                let seg_len = store.instances[inst_id].data_segments[data_idx as usize]
                    .as_deref()
                    .map_or(0, <[u8]>::len);
                let data_ok = count
                    .checked_mul(width)
                    .and_then(|bl| s_start.checked_add(bl))
                    .is_some_and(|e| e <= seg_len);
                if !data_ok {
                    return Err(TrapCode::MemoryOutOfBounds);
                }
                width
            };
            if count == 0 {
                return Ok(());
            }
            let elems_per_unit = (FUEL_BYTES_PER_UNIT / elem_width).max(1);
            let mut done = 0usize;
            while done < count {
                let chunk = take_bulk_chunk(ctx, count - done, elems_per_unit)?;
                let store = VmCtx::store_mut(ctx);
                let seg: &[u8] = store.instances[inst_id].data_segments[data_idx as usize]
                    .as_deref()
                    .unwrap_or(&[]);
                let byte_off = s_start + done * elem_width;
                let byte_len = chunk * elem_width;
                let Some(GcObjKind::Array(arr)) =
                    store.gc.get_mut(RawVal(dst_ref)).map(|o| &mut o.kind)
                else {
                    return Err(TrapCode::NullArrayReference);
                };
                arr.init_from_bytes(d_start + done, chunk, &seg[byte_off..byte_off + byte_len])
                    .ok_or(TrapCode::ArrayOutOfBounds)?;
                done += chunk;
            }
            Ok(())
        });
    }
}

/// Initializes a range of a mutable reference WasmGC array from element segment `elem_idx`.
pub(crate) unsafe extern "C" fn rt_gc_array_init_elem(
    ctx: *mut VmCtx,
    dst_ref: u64,
    elem_idx: u32,
    dst_off: u32,
    src_off: u32,
    len: u32,
) {
    // SAFETY: JIT caller guarantees `ctx` is a valid active `*mut VmCtx` under an active `TrapFrameGuard`.
    unsafe {
        run_or_trap(ctx, || {
            if dst_ref == NULL_REF {
                return Err(TrapCode::NullArrayReference);
            }
            let inst_id = (*ctx).instance_id as usize;
            let d_start = dst_off as usize;
            let s_start = src_off as usize;
            let count = len as usize;
            {
                let store = VmCtx::store(ctx);
                let Some(GcObjKind::Array(arr)) = store.gc.get(RawVal(dst_ref)).map(|o| &o.kind)
                else {
                    return Err(TrapCode::NullArrayReference);
                };
                if !d_start.checked_add(count).is_some_and(|e| e <= arr.len()) {
                    return Err(TrapCode::ArrayOutOfBounds);
                }
                let seg_len = store.instances[inst_id].elem_segments[elem_idx as usize]
                    .as_deref()
                    .map_or(0, <[RawVal]>::len);
                if !s_start.checked_add(count).is_some_and(|e| e <= seg_len) {
                    return Err(TrapCode::UndefinedElement);
                }
            }
            if count == 0 {
                return Ok(());
            }
            let mut done = 0usize;
            while done < count {
                let chunk = take_bulk_chunk(ctx, count - done, FUEL_ELEMS_PER_UNIT)?;
                let store = VmCtx::store_mut(ctx);
                let seg: &[RawVal] = store.instances[inst_id].elem_segments[elem_idx as usize]
                    .as_deref()
                    .unwrap_or(&[]);
                let Some(GcObjKind::Array(GcArrayData::Ref { elems, .. })) =
                    store.gc.get_mut(RawVal(dst_ref)).map(|o| &mut o.kind)
                else {
                    return Err(TrapCode::NullArrayReference);
                };
                elems[d_start + done..d_start + done + chunk]
                    .copy_from_slice(&seg[s_start + done..s_start + done + chunk]);
                done += chunk;
            }
            Ok(())
        });
    }
}

/// Evaluates Core 3.0 `ref.test` / `ref.cast` / `br_on_cast` / `br_on_cast_fail`
/// across all four reference hierarchies (`any`, `func`, `extern`, `exn`),
/// returning `1` if `raw_ref` matches `(nullable != 0, encoded_ht)` and `0` otherwise.
pub(crate) unsafe extern "C" fn rt_gc_ref_test(
    ctx: *mut VmCtx,
    raw_ref: u64,
    nullable: u32,
    encoded_ht: u32,
) -> u64 {
    // SAFETY: JIT caller guarantees `ctx` is a valid active `*mut VmCtx` with exclusive `Store` access.
    let inst_id = unsafe { (*ctx).instance_id as usize };
    // SAFETY: JIT caller guarantees `ctx` is a valid active `*mut VmCtx` with exclusive `Store` access.
    let store = unsafe { VmCtx::store(ctx) };
    let is_nullable = nullable != 0;
    let raw = RawVal(raw_ref);
    let Some(target) = decode_heap_type_imm(encoded_ht, &store.instances[inst_id].store_type_ids)
    else {
        return 0;
    };
    let matched = if raw.is_null_ref() {
        is_nullable
    } else {
        match target {
            CanonHeapType::Func
            | CanonHeapType::Extern
            | CanonHeapType::Exn
            | CanonHeapType::Any => true,
            CanonHeapType::NoFunc
            | CanonHeapType::NoExtern
            | CanonHeapType::NoExn
            | CanonHeapType::None => false,
            CanonHeapType::Eq
            | CanonHeapType::I31
            | CanonHeapType::Struct
            | CanonHeapType::Array => store.gc.ref_matches_heap(raw, false, target, &store.types),
            CanonHeapType::Canonical(target_cid) => {
                let kind = store.types.get(target_cid).map(|e| e.kind());
                match kind {
                    Some(crate::types::CompositeKind::Func) => {
                        let func_addr = raw_ref as usize;
                        store
                            .funcs
                            .get(func_addr)
                            .is_some_and(|f| store.func_matches_type(f, target_cid))
                    }
                    Some(
                        crate::types::CompositeKind::Struct | crate::types::CompositeKind::Array,
                    ) => store.gc.ref_matches_heap(raw, false, target, &store.types),
                    None => false,
                }
            }
            CanonHeapType::RecGroupIdx(_) => false,
        }
    };
    u64::from(matched)
}
