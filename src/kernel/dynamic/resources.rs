//! Dynamic WebAssembly resource management (`WASM_CTL_MEM_*`, `WASM_CTL_TABLE_*`,
//! `WASM_CTL_GLOBAL_*`, `WASM_CTL_FUNC_SIG`, `WASM_CTL_EXTERNREF_LIVE_IDS`,
//! and `WASM_CTL_RES_FREE`).

use std::sync::{Arc, Mutex};

use super::DomainDynamicCodeState;
use super::call::{decode_wire_val, encode_wire_val, val_type_to_wire_tag, wire_tag_to_val_type};
use crate::binary::{GlobalType, PAGE_SIZE, RefType};
use crate::ipc::lock_unpoisoned;
use crate::kernel::io_ctx::read_guest_u32s;
use crate::kernel::ring::validate_guest_range;
use crate::kernel::{
    GuestCqe, GuestSqe, MODULE_CALL_TAG_EXTERNREF, MODULE_CALL_TAG_FUNCREF, RING_EBUFFER_TOO_SMALL,
    RING_EFAULT, RING_EINVAL, RING_ELIMIT, RING_ENOENT, RING_ETRAP, WASM_CTL_EXTERNREF_LIVE_IDS,
    WASM_CTL_FUNC_SIG, WASM_CTL_GLOBAL_GET, WASM_CTL_GLOBAL_NEW, WASM_CTL_GLOBAL_SET,
    WASM_CTL_MEM_GROW, WASM_CTL_MEM_NEW, WASM_CTL_MEM_READ, WASM_CTL_MEM_SIZE, WASM_CTL_MEM_WRITE,
    WASM_CTL_RES_FREE, WASM_CTL_TABLE_GET, WASM_CTL_TABLE_GROW, WASM_CTL_TABLE_NEW,
    WASM_CTL_TABLE_SET, WASM_CTL_TABLE_SIZE,
};
use crate::runtime::{FUEL_BYTES_PER_UNIT, FUEL_ELEMS_PER_UNIT, HostCaller, LinkError};
use crate::trap::{Trap, TrapCode};

pub(super) fn handle_wasm_ctl_memory(
    caller: &mut HostCaller<'_>,
    dynamic_code: &Arc<Mutex<DomainDynamicCodeState>>,
    sqe: &GuestSqe,
) -> Result<GuestCqe, Trap> {
    const CHUNK_BYTES: usize = 64 * 1024;
    let ok = |aux: u32| Ok(GuestCqe::ok(sqe.user_data, aux));
    let err = |status: i32, aux: u32| Ok(GuestCqe::new(sqe.user_data, status, aux));

    match sqe.flags {
        WASM_CTL_MEM_NEW => {
            if sqe.len < 12 {
                return err(RING_EINVAL, 0);
            }
            let Some([initial, has_max_u32, max_u32]) = read_guest_u32s::<3>(caller, sqe.ptr)
            else {
                return err(RING_EFAULT, 0);
            };
            let max = (has_max_u32 != 0).then_some(max_u32);
            caller.consume_fuel(16u64.saturating_add(u64::from(initial)))?;
            let id = {
                let mut dc = lock_unpoisoned(dynamic_code);
                let max_inst = dc.quotas.max_instances;
                match dc.resources.alloc_id(max_inst) {
                    Ok(id) => id,
                    Err(st) => return err(st, 0),
                }
            };
            match caller.create_dynamic_memory(initial, max) {
                Ok(h) => {
                    lock_unpoisoned(dynamic_code)
                        .resources
                        .memories
                        .insert(id, h);
                    ok(id)
                }
                Err(LinkError::Memory(_)) => err(RING_ELIMIT, 0),
                Err(_) => err(RING_EINVAL, 0),
            }
        }
        WASM_CTL_MEM_GROW => {
            if sqe.len < 4 {
                return err(RING_EINVAL, 0);
            }
            let Some([delta]) = read_guest_u32s::<1>(caller, sqe.ptr) else {
                return err(RING_EFAULT, 0);
            };
            let Some(&mh) = lock_unpoisoned(dynamic_code)
                .resources
                .memories
                .get(&sqe.handle)
            else {
                return err(RING_ENOENT, 0);
            };
            caller.consume_fuel(16u64.saturating_add(u64::from(delta)))?;
            match caller.grow_dynamic_memory(mh, delta) {
                Ok(old_pages) => ok(old_pages),
                Err(LinkError::Memory(_)) => err(RING_ELIMIT, 0),
                Err(_) => err(RING_EINVAL, 0),
            }
        }
        WASM_CTL_MEM_READ => {
            let len = sqe.len as usize;
            if len > 64 * 1024 * 1024 {
                return err(RING_ELIMIT, 0);
            }
            if len > 0 && !validate_guest_range(caller, sqe.ptr, len) {
                return err(RING_EFAULT, 0);
            }
            let Some(&mh) = lock_unpoisoned(dynamic_code)
                .resources
                .memories
                .get(&sqe.handle)
            else {
                return err(RING_ENOENT, 0);
            };
            let Some(pages) = caller.dynamic_memory_pages(mh) else {
                return err(RING_ENOENT, 0);
            };
            let target_byte_len = (pages as usize).saturating_mul(PAGE_SIZE as usize);
            let Ok(src_off) = usize::try_from(sqe.arg) else {
                return err(RING_EFAULT, 0);
            };
            if src_off.checked_add(len).is_none_or(|e| e > target_byte_len) {
                return err(RING_EFAULT, 0);
            }
            caller.consume_fuel((len.div_ceil(FUEL_BYTES_PER_UNIT).max(1)) as u64)?;
            let mut copied = 0usize;
            while copied < len {
                let n = (len - copied).min(CHUNK_BYTES);
                let Some(chunk) = caller.read_dynamic_memory(mh, src_off + copied, n) else {
                    return err(RING_EFAULT, 0);
                };
                if caller.write_bytes(sqe.ptr + copied as u32, &chunk).is_err() {
                    return err(RING_EFAULT, 0);
                }
                copied += n;
            }
            ok(len as u32)
        }
        WASM_CTL_MEM_WRITE => {
            let len = sqe.len as usize;
            if len > 64 * 1024 * 1024 {
                return err(RING_ELIMIT, 0);
            }
            if len > 0 && !validate_guest_range(caller, sqe.ptr, len) {
                return err(RING_EFAULT, 0);
            }
            let Some(&mh) = lock_unpoisoned(dynamic_code)
                .resources
                .memories
                .get(&sqe.handle)
            else {
                return err(RING_ENOENT, 0);
            };
            let Some(pages) = caller.dynamic_memory_pages(mh) else {
                return err(RING_ENOENT, 0);
            };
            let target_byte_len = (pages as usize).saturating_mul(PAGE_SIZE as usize);
            let Ok(dst_off) = usize::try_from(sqe.arg) else {
                return err(RING_EFAULT, 0);
            };
            if dst_off.checked_add(len).is_none_or(|e| e > target_byte_len) {
                return err(RING_EFAULT, 0);
            }
            caller.consume_fuel((len.div_ceil(FUEL_BYTES_PER_UNIT).max(1)) as u64)?;
            let mut buf = vec![0u8; len.min(CHUNK_BYTES)];
            let mut copied = 0usize;
            while copied < len {
                let n = (len - copied).min(CHUNK_BYTES);
                if caller
                    .read_bytes_into(sqe.ptr + copied as u32, &mut buf[..n])
                    .is_err()
                {
                    return err(RING_EFAULT, 0);
                }
                if !caller.write_dynamic_memory(mh, dst_off + copied, &buf[..n]) {
                    return err(RING_EFAULT, 0);
                }
                copied += n;
            }
            ok(len as u32)
        }
        WASM_CTL_MEM_SIZE => {
            caller.consume_fuel(1)?;
            let Some(&mh) = lock_unpoisoned(dynamic_code)
                .resources
                .memories
                .get(&sqe.handle)
            else {
                return err(RING_ENOENT, 0);
            };
            match caller.dynamic_memory_pages(mh) {
                Some(pages) => ok(pages),
                None => err(RING_ENOENT, 0),
            }
        }
        _ => err(RING_EINVAL, 0),
    }
}

pub(super) fn handle_wasm_ctl_table(
    caller: &mut HostCaller<'_>,
    dynamic_code: &Arc<Mutex<DomainDynamicCodeState>>,
    sqe: &GuestSqe,
) -> Result<GuestCqe, Trap> {
    let ok = |aux: u32| Ok(GuestCqe::ok(sqe.user_data, aux));
    let err = |status: i32, aux: u32| Ok(GuestCqe::new(sqe.user_data, status, aux));

    match sqe.flags {
        WASM_CTL_TABLE_NEW => {
            if sqe.len < 32 {
                return err(RING_EINVAL, 0);
            }
            let mut buf = [0u8; 32];
            if caller.read_bytes_into(sqe.ptr, &mut buf).is_err() {
                return err(RING_EFAULT, 0);
            }
            let elem_tag_u32 = u32::from_le_bytes(buf[0..4].try_into().unwrap());
            let Ok(elem_tag) = u8::try_from(elem_tag_u32) else {
                return err(RING_EINVAL, 0);
            };
            let initial = u32::from_le_bytes(buf[4..8].try_into().unwrap());
            let has_max = u32::from_le_bytes(buf[8..12].try_into().unwrap()) != 0;
            let max = has_max.then(|| u32::from_le_bytes(buf[12..16].try_into().unwrap()));
            let elem_type = match elem_tag {
                MODULE_CALL_TAG_EXTERNREF => RefType::EXTERNREF,
                MODULE_CALL_TAG_FUNCREF => RefType::FUNCREF,
                _ => return err(RING_EINVAL, 0),
            };
            let init_val = match decode_wire_val(caller, &buf[16..32], None) {
                Ok(v) => v,
                Err(st) => return err(st, 0),
            };
            caller.consume_fuel(
                16u64.saturating_add(u64::from(initial).div_ceil(FUEL_ELEMS_PER_UNIT as u64)),
            )?;
            let id = {
                let mut dc = lock_unpoisoned(dynamic_code);
                let max_inst = dc.quotas.max_instances;
                match dc.resources.alloc_id(max_inst) {
                    Ok(id) => id,
                    Err(st) => return err(st, 0),
                }
            };
            match caller.create_dynamic_table(elem_type, initial, max, init_val) {
                Ok(th) => {
                    lock_unpoisoned(dynamic_code)
                        .resources
                        .tables
                        .insert(id, th);
                    ok(id)
                }
                Err(LinkError::Memory(_)) => err(RING_ELIMIT, 0),
                Err(_) => err(RING_EINVAL, 0),
            }
        }
        WASM_CTL_TABLE_GET => {
            if sqe.len < 16 {
                return err(RING_EINVAL, 0);
            }
            if !validate_guest_range(caller, sqe.ptr, 16) {
                return err(RING_EFAULT, 0);
            }
            let Ok(idx) = u32::try_from(sqe.arg) else {
                return err(RING_EINVAL, 0);
            };
            caller.consume_fuel(1)?;
            let Some(&th) = lock_unpoisoned(dynamic_code)
                .resources
                .tables
                .get(&sqe.handle)
            else {
                return err(RING_ENOENT, 0);
            };
            let val = match caller.dynamic_table_get(th, idx) {
                Ok(v) => v,
                Err(LinkError::Trap(Trap::UndefinedElement)) => {
                    return err(RING_ETRAP, TrapCode::UndefinedElement as u32);
                }
                Err(_) => return err(RING_EINVAL, 0),
            };
            let raw = match encode_wire_val(caller, dynamic_code, val, None) {
                Ok(r) => r,
                Err(st) => return err(st, 0),
            };
            if caller.write_bytes(sqe.ptr, &raw).is_err() {
                return err(RING_EFAULT, 0);
            }
            ok(0)
        }
        WASM_CTL_TABLE_SET => {
            if sqe.len < 16 {
                return err(RING_EINVAL, 0);
            }
            let Ok(idx) = u32::try_from(sqe.arg) else {
                return err(RING_EINVAL, 0);
            };
            let mut buf = [0u8; 16];
            if caller.read_bytes_into(sqe.ptr, &mut buf).is_err() {
                return err(RING_EFAULT, 0);
            }
            caller.consume_fuel(1)?;
            let Some(&th) = lock_unpoisoned(dynamic_code)
                .resources
                .tables
                .get(&sqe.handle)
            else {
                return err(RING_ENOENT, 0);
            };
            let val = match decode_wire_val(caller, &buf, None) {
                Ok(v) => v,
                Err(st) => return err(st, 0),
            };
            match caller.dynamic_table_set(th, idx, val) {
                Ok(()) => ok(0),
                Err(LinkError::Trap(Trap::UndefinedElement)) => {
                    err(RING_ETRAP, TrapCode::UndefinedElement as u32)
                }
                Err(_) => err(RING_EINVAL, 0),
            }
        }
        WASM_CTL_TABLE_GROW => {
            if sqe.len < 16 {
                return err(RING_EINVAL, 0);
            }
            let Ok(delta) = u32::try_from(sqe.arg) else {
                return err(RING_EINVAL, 0);
            };
            let mut buf = [0u8; 16];
            if caller.read_bytes_into(sqe.ptr, &mut buf).is_err() {
                return err(RING_EFAULT, 0);
            }
            caller.consume_fuel(
                16u64.saturating_add(u64::from(delta).div_ceil(FUEL_ELEMS_PER_UNIT as u64)),
            )?;
            let Some(&th) = lock_unpoisoned(dynamic_code)
                .resources
                .tables
                .get(&sqe.handle)
            else {
                return err(RING_ENOENT, 0);
            };
            let init_val = match decode_wire_val(caller, &buf, None) {
                Ok(v) => v,
                Err(st) => return err(st, 0),
            };
            match caller.dynamic_table_grow(th, delta, init_val) {
                Ok(old) => ok(old),
                Err(LinkError::Memory(_)) => err(RING_ELIMIT, 0),
                Err(_) => err(RING_EINVAL, 0),
            }
        }
        WASM_CTL_TABLE_SIZE => {
            caller.consume_fuel(1)?;
            let Some(&th) = lock_unpoisoned(dynamic_code)
                .resources
                .tables
                .get(&sqe.handle)
            else {
                return err(RING_ENOENT, 0);
            };
            match caller.dynamic_table_len(th) {
                Some(n) => ok(n),
                None => err(RING_ENOENT, 0),
            }
        }
        _ => err(RING_EINVAL, 0),
    }
}

pub(super) fn handle_wasm_ctl_global(
    caller: &mut HostCaller<'_>,
    dynamic_code: &Arc<Mutex<DomainDynamicCodeState>>,
    sqe: &GuestSqe,
) -> Result<GuestCqe, Trap> {
    let ok = |aux: u32| Ok(GuestCqe::ok(sqe.user_data, aux));
    let err = |status: i32, aux: u32| Ok(GuestCqe::new(sqe.user_data, status, aux));

    match sqe.flags {
        WASM_CTL_GLOBAL_NEW => {
            if sqe.len < 24 {
                return err(RING_EINVAL, 0);
            }
            let mut buf = [0u8; 24];
            if caller.read_bytes_into(sqe.ptr, &mut buf).is_err() {
                return err(RING_EFAULT, 0);
            }
            caller.consume_fuel(4)?;
            let val_tag = u32::from_le_bytes(buf[0..4].try_into().unwrap());
            let mutable = u32::from_le_bytes(buf[4..8].try_into().unwrap()) != 0;
            let Some(val_type) = wire_tag_to_val_type(val_tag) else {
                return err(RING_EINVAL, 0);
            };
            let init_val = match decode_wire_val(caller, &buf[8..24], None) {
                Ok(v) => v,
                Err(st) => return err(st, 0),
            };
            let id = {
                let mut dc = lock_unpoisoned(dynamic_code);
                let max_inst = dc.quotas.max_instances;
                match dc.resources.alloc_id(max_inst) {
                    Ok(id) => id,
                    Err(st) => return err(st, 0),
                }
            };
            match caller.create_dynamic_global(GlobalType { val_type, mutable }, init_val) {
                Ok(gh) => {
                    lock_unpoisoned(dynamic_code)
                        .resources
                        .globals
                        .insert(id, gh);
                    ok(id)
                }
                Err(_) => err(RING_EINVAL, 0),
            }
        }
        WASM_CTL_GLOBAL_GET => {
            if sqe.len < 16 {
                return err(RING_EINVAL, 0);
            }
            if !validate_guest_range(caller, sqe.ptr, 16) {
                return err(RING_EFAULT, 0);
            }
            caller.consume_fuel(1)?;
            let Some(&gh) = lock_unpoisoned(dynamic_code)
                .resources
                .globals
                .get(&sqe.handle)
            else {
                return err(RING_ENOENT, 0);
            };
            let Some(val) = caller.dynamic_global_get(gh) else {
                return err(RING_ENOENT, 0);
            };
            let raw = match encode_wire_val(caller, dynamic_code, val, None) {
                Ok(r) => r,
                Err(st) => return err(st, 0),
            };
            if caller.write_bytes(sqe.ptr, &raw).is_err() {
                return err(RING_EFAULT, 0);
            }
            ok(0)
        }
        WASM_CTL_GLOBAL_SET => {
            if sqe.len < 16 {
                return err(RING_EINVAL, 0);
            }
            let mut buf = [0u8; 16];
            if caller.read_bytes_into(sqe.ptr, &mut buf).is_err() {
                return err(RING_EFAULT, 0);
            }
            caller.consume_fuel(1)?;
            let Some(&gh) = lock_unpoisoned(dynamic_code)
                .resources
                .globals
                .get(&sqe.handle)
            else {
                return err(RING_ENOENT, 0);
            };
            let val = match decode_wire_val(caller, &buf, None) {
                Ok(v) => v,
                Err(st) => return err(st, 0),
            };
            match caller.dynamic_global_set(gh, val) {
                Ok(()) => ok(0),
                Err(_) => err(RING_EINVAL, 0),
            }
        }
        _ => err(RING_EINVAL, 0),
    }
}

pub(super) fn handle_wasm_ctl_meta_and_free(
    caller: &mut HostCaller<'_>,
    dynamic_code: &Arc<Mutex<DomainDynamicCodeState>>,
    sqe: &GuestSqe,
) -> Result<GuestCqe, Trap> {
    let ok = |aux: u32| Ok(GuestCqe::ok(sqe.user_data, aux));
    let err = |status: i32, aux: u32| Ok(GuestCqe::new(sqe.user_data, status, aux));

    match sqe.flags {
        WASM_CTL_FUNC_SIG => {
            caller.consume_fuel(1)?;
            let Some((table_addr, params, results)) = caller.table_func_sig(sqe.handle) else {
                return err(RING_ENOENT, 0);
            };
            let owning_mod_id = lock_unpoisoned(dynamic_code)
                .slots
                .owner_of(table_addr, sqe.handle);
            let needed = 12usize
                .saturating_add(params.len())
                .saturating_add(results.len());
            if (sqe.len as usize) < needed {
                return err(RING_EBUFFER_TOO_SMALL, needed as u32);
            }
            if !validate_guest_range(caller, sqe.ptr, needed) {
                return err(RING_EFAULT, 0);
            }
            let mut out = Vec::with_capacity(needed);
            out.extend_from_slice(&(params.len() as u32).to_le_bytes());
            out.extend_from_slice(&(results.len() as u32).to_le_bytes());
            out.extend_from_slice(&owning_mod_id.to_le_bytes());
            for vt in params {
                out.push(val_type_to_wire_tag(vt));
            }
            for vt in results {
                out.push(val_type_to_wire_tag(vt));
            }
            if caller.write_bytes(sqe.ptr, &out).is_err() {
                return err(RING_EFAULT, 0);
            }
            ok(needed as u32)
        }
        WASM_CTL_EXTERNREF_LIVE_IDS => {
            let gc_fuel = caller.gc_work_fuel();
            caller.consume_fuel(gc_fuel)?;
            let ids = caller.collect_live_externref_ids();
            let needed = 8usize.saturating_add(ids.len().saturating_mul(8));
            if (sqe.len as usize) < needed {
                return err(RING_EBUFFER_TOO_SMALL, needed as u32);
            }
            if !validate_guest_range(caller, sqe.ptr, needed) {
                return err(RING_EFAULT, 0);
            }
            let mut out = Vec::with_capacity(needed);
            out.extend_from_slice(&(ids.len() as u32).to_le_bytes());
            out.extend_from_slice(&0u32.to_le_bytes());
            for id in ids {
                out.extend_from_slice(&id.to_le_bytes());
            }
            if caller.write_bytes(sqe.ptr, &out).is_err() {
                return err(RING_EFAULT, 0);
            }
            ok(needed as u32)
        }
        WASM_CTL_RES_FREE => {
            caller.consume_fuel(1)?;
            match sqe.arg {
                1 => {
                    let mh = lock_unpoisoned(dynamic_code)
                        .resources
                        .memories
                        .remove(&sqe.handle);
                    if let Some(mh) = mh {
                        caller.release_dynamic_memory(mh);
                    }
                    ok(0)
                }
                2 => {
                    let th = lock_unpoisoned(dynamic_code)
                        .resources
                        .tables
                        .remove(&sqe.handle);
                    if let Some(th) = th {
                        caller.release_dynamic_table(th);
                    }
                    ok(0)
                }
                3 => {
                    let gh = lock_unpoisoned(dynamic_code)
                        .resources
                        .globals
                        .remove(&sqe.handle);
                    if let Some(gh) = gh {
                        caller.release_dynamic_global(gh);
                    }
                    ok(0)
                }
                _ => err(RING_EINVAL, 0),
            }
        }
        _ => err(RING_EINVAL, 0),
    }
}
