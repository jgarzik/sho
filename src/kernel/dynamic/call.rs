//! Wire-format value codec and `OP_MODULE_CALL` dispatch for dynamic
//! WebAssembly function calls and re-entrant JS import callbacks.

use std::sync::Mutex;

use super::DomainDynamicCodeState;
use crate::binary::ValType;
use crate::ipc::{CapTable, lock_unpoisoned};
use crate::kernel::io_ctx::read_guest_u32s;
use crate::kernel::ring::validate_guest_range;
use crate::kernel::{
    GuestCqe, GuestSqe, MAX_MODULE_CALL_ARGS, MODULE_CALL_TAG_EXTERNREF, MODULE_CALL_TAG_F32,
    MODULE_CALL_TAG_F64, MODULE_CALL_TAG_FUNCREF, MODULE_CALL_TAG_I32, MODULE_CALL_TAG_I64,
    RING_EBUFFER_TOO_SMALL, RING_EFAULT, RING_EINVAL, RING_ELIMIT, RING_ENOENT, RING_EPERM,
    RING_ETRAP,
};
use crate::runtime::{HostCaller, InstanceId, LinkError, Val};
use crate::trap::{Trap, TrapCode};

pub(in crate::kernel) fn decode_wire_val(
    caller: &HostCaller<'_>,
    slot: &[u8],
    target_inst: Option<InstanceId>,
) -> Result<Val, i32> {
    if slot.len() < 16 {
        return Err(RING_EINVAL);
    }
    let tag = slot[0];
    let flags = slot[1];
    if slot[2..8] != [0; 6] {
        return Err(RING_EINVAL);
    }
    let payload = u64::from_le_bytes(slot[8..16].try_into().unwrap());
    match tag {
        MODULE_CALL_TAG_I32 if flags == 0 => Ok(Val::I32(payload as u32 as i32)),
        MODULE_CALL_TAG_I64 if flags == 0 => Ok(Val::I64(payload as i64)),
        MODULE_CALL_TAG_F32 if flags == 0 => Ok(Val::F32(f32::from_bits(payload as u32))),
        MODULE_CALL_TAG_F64 if flags == 0 => Ok(Val::F64(f64::from_bits(payload))),
        MODULE_CALL_TAG_EXTERNREF => match flags {
            0 if payload == 0 => Ok(Val::ExternRef(None)),
            1 => Ok(Val::ExternRef(Some(payload))),
            _ => Err(RING_EINVAL),
        },
        MODULE_CALL_TAG_FUNCREF => match flags {
            0 if payload == 0 => Ok(Val::FuncRef(None)),
            1 => {
                let slot_idx = u32::try_from(payload).map_err(|_| RING_EINVAL)?;
                let fh = match target_inst {
                    Some(inst) => caller.resolve_funcref_in_instance(inst, slot_idx),
                    None => caller.resolve_caller_funcref_slot(slot_idx),
                }
                .ok_or(RING_EINVAL)?;
                Ok(Val::FuncRef(Some(fh)))
            }
            _ => Err(RING_EINVAL),
        },
        _ => Err(RING_EINVAL),
    }
}

pub(in crate::kernel) fn encode_wire_val(
    caller: &mut HostCaller<'_>,
    dynamic_code: &Mutex<DomainDynamicCodeState>,
    val: Val,
    target_inst: Option<InstanceId>,
) -> Result<[u8; 16], i32> {
    let mut out = [0u8; 16];
    match val {
        Val::I32(v) => {
            out[0] = MODULE_CALL_TAG_I32;
            out[8..16].copy_from_slice(&u64::from(v as u32).to_le_bytes());
        }
        Val::I64(v) => {
            out[0] = MODULE_CALL_TAG_I64;
            out[8..16].copy_from_slice(&(v as u64).to_le_bytes());
        }
        Val::F32(v) => {
            out[0] = MODULE_CALL_TAG_F32;
            out[8..16].copy_from_slice(&u64::from(v.to_bits()).to_le_bytes());
        }
        Val::F64(v) => {
            out[0] = MODULE_CALL_TAG_F64;
            out[8..16].copy_from_slice(&v.to_bits().to_le_bytes());
        }
        Val::ExternRef(None) => {
            out[0] = MODULE_CALL_TAG_EXTERNREF;
        }
        Val::ExternRef(Some(v)) => {
            out[0] = MODULE_CALL_TAG_EXTERNREF;
            out[1] = 1;
            out[8..16].copy_from_slice(&v.to_le_bytes());
        }
        Val::FuncRef(None) => {
            out[0] = MODULE_CALL_TAG_FUNCREF;
        }
        Val::FuncRef(Some(func_addr)) => {
            let (mut free_slots, mut cache, start_epoch) =
                lock_unpoisoned(dynamic_code).slots.take_scratch();
            let slot_res = match target_inst {
                Some(inst) => caller.register_funcref_in_instance(
                    inst,
                    func_addr,
                    &mut free_slots,
                    &mut cache,
                ),
                None => caller.register_caller_funcref(func_addr, &mut free_slots, &mut cache),
            };
            lock_unpoisoned(dynamic_code)
                .slots
                .return_scratch(free_slots, cache, start_epoch);
            let slot_idx = match slot_res {
                Ok(idx) => idx,
                Err(LinkError::Memory(_)) => return Err(RING_ELIMIT),
                Err(_) => return Err(RING_EINVAL),
            };
            out[0] = MODULE_CALL_TAG_FUNCREF;
            out[1] = 1;
            out[8..16].copy_from_slice(&u64::from(slot_idx).to_le_bytes());
        }
        _ => return Err(RING_EINVAL),
    }
    Ok(out)
}

pub(super) fn val_type_to_wire_tag(vt: ValType) -> u8 {
    match vt {
        ValType::I32 => MODULE_CALL_TAG_I32,
        ValType::I64 => MODULE_CALL_TAG_I64,
        ValType::F32 => MODULE_CALL_TAG_F32,
        ValType::F64 => MODULE_CALL_TAG_F64,
        ValType::EXTERNREF => MODULE_CALL_TAG_EXTERNREF,
        ValType::FUNCREF => MODULE_CALL_TAG_FUNCREF,
        _ => 0xFF,
    }
}

pub(super) fn wire_tag_to_val_type(tag: u32) -> Option<ValType> {
    let tag_b = u8::try_from(tag).ok()?;
    match tag_b {
        MODULE_CALL_TAG_I32 => Some(ValType::I32),
        MODULE_CALL_TAG_I64 => Some(ValType::I64),
        MODULE_CALL_TAG_F32 => Some(ValType::F32),
        MODULE_CALL_TAG_F64 => Some(ValType::F64),
        MODULE_CALL_TAG_EXTERNREF => Some(ValType::EXTERNREF),
        MODULE_CALL_TAG_FUNCREF => Some(ValType::FUNCREF),
        _ => None,
    }
}

pub(in crate::kernel) fn handle_guest_module_call(
    caller: &mut HostCaller<'_>,
    caps: &Mutex<CapTable>,
    dynamic_code: &Mutex<DomainDynamicCodeState>,
    sqe: &GuestSqe,
) -> Result<GuestCqe, Trap> {
    if !lock_unpoisoned(caps).allows_code_load() {
        return Ok(GuestCqe::err(sqe.user_data, RING_EPERM));
    }
    let buf_len = sqe.len as usize;
    if buf_len < 8 {
        return Ok(GuestCqe::err(sqe.user_data, RING_EINVAL));
    }
    if !validate_guest_range(caller, sqe.ptr, buf_len) {
        return Ok(GuestCqe::err(sqe.user_data, RING_EFAULT));
    }
    let Some([argc_u32, reserved]) = read_guest_u32s::<2>(caller, sqe.ptr) else {
        return Ok(GuestCqe::err(sqe.user_data, RING_EFAULT));
    };
    let argc = argc_u32 as usize;
    if reserved != 0 || argc > MAX_MODULE_CALL_ARGS {
        return Ok(GuestCqe::err(sqe.user_data, RING_EINVAL));
    }
    let Some(in_bytes) = argc.checked_mul(16).and_then(|n| n.checked_add(8)) else {
        return Ok(GuestCqe::err(sqe.user_data, RING_EINVAL));
    };
    if buf_len < in_bytes {
        return Ok(GuestCqe::err(sqe.user_data, RING_EINVAL));
    }
    let raw_args = if argc == 0 {
        Vec::new()
    } else {
        let Some(args_ptr) = sqe.ptr.checked_add(8) else {
            return Ok(GuestCqe::err(sqe.user_data, RING_EFAULT));
        };
        let Ok(bytes) = caller.read_bytes(args_ptr, argc * 16) else {
            return Ok(GuestCqe::err(sqe.user_data, RING_EFAULT));
        };
        bytes
    };

    let Some((func_addr, result_count)) = caller.resolve_caller_table_func(sqe.handle) else {
        return Ok(GuestCqe::err(sqe.user_data, RING_ENOENT));
    };

    let needed_out_bytes = match result_count.checked_mul(16).and_then(|n| n.checked_add(8)) {
        Some(n) if n <= u32::MAX as usize => n,
        _ => {
            return Ok(GuestCqe::err(sqe.user_data, RING_ELIMIT));
        }
    };
    if buf_len < needed_out_bytes {
        return Ok(GuestCqe::new(
            sqe.user_data,
            RING_EBUFFER_TOO_SMALL,
            needed_out_bytes as u32,
        ));
    }
    let mut args = Vec::with_capacity(argc);
    for i in 0..argc {
        let slot = &raw_args[i * 16..(i + 1) * 16];
        match decode_wire_val(caller, slot, None) {
            Ok(val) => args.push(val),
            Err(status) => return Ok(GuestCqe::err(sqe.user_data, status)),
        }
    }

    let call_fuel = 16u64
        .saturating_add(argc as u64)
        .saturating_add(result_count as u64);
    caller.consume_fuel(call_fuel)?;

    let results = match caller.call_func_by_addr(func_addr, &args) {
        Ok(vals) => vals,
        Err(LinkError::Trap(Trap::OutOfFuel)) => {
            caller.set_pending_trap(TrapCode::OutOfFuel);
            return Err(Trap::OutOfFuel);
        }
        Err(LinkError::Trap(Trap::Cancelled)) => {
            caller.mark_cancelled();
            caller.set_pending_trap(TrapCode::Cancelled);
            return Err(Trap::Cancelled);
        }
        Err(LinkError::Trap(trap)) if caller.is_cancelled() => {
            caller.set_pending_trap(trap.code());
            return Err(trap);
        }
        Err(LinkError::Trap(trap)) => {
            return Ok(GuestCqe::new(sqe.user_data, RING_ETRAP, trap.code() as u32));
        }
        Err(LinkError::Memory(_)) => return Ok(GuestCqe::err(sqe.user_data, RING_ELIMIT)),
        Err(_) => return Ok(GuestCqe::err(sqe.user_data, RING_EINVAL)),
    };

    let mut out = Vec::with_capacity(8 + results.len() * 16);
    out.extend_from_slice(&(results.len() as u32).to_le_bytes());
    out.extend_from_slice(&0u32.to_le_bytes());
    for &val in &results {
        match encode_wire_val(caller, dynamic_code, val, None) {
            Ok(slot) => out.extend_from_slice(&slot),
            Err(status) => return Ok(GuestCqe::err(sqe.user_data, status)),
        }
    }

    if caller.write_bytes(sqe.ptr, &out).is_err() {
        return Ok(GuestCqe::err(sqe.user_data, RING_EFAULT));
    }

    Ok(GuestCqe::ok(sqe.user_data, results.len() as u32))
}
