use super::abi::{
    BgTierUpOutcome, BgTierUpResult, DYNAMIC_CODE_PAGE_BYTES, DomainDynamicCodeState,
    DynamicModuleEntry, DynamicOptState,
};
use super::io_ctx::read_guest_u32s;
use super::ring::validate_guest_range;
use super::subfiber::{
    handle_wasm_ctl_fiber_drop, handle_wasm_ctl_fiber_resume, handle_wasm_ctl_fiber_spawn,
    handle_wasm_ctl_fiber_yield,
};
use super::{
    GuestCqe, GuestSqe, MAX_MODULE_CALL_ARGS, MODULE_CALL_TAG_EXTERNREF, MODULE_CALL_TAG_F32,
    MODULE_CALL_TAG_F64, MODULE_CALL_TAG_FUNCREF, MODULE_CALL_TAG_I32, MODULE_CALL_TAG_I64,
    MODULE_COMPILE_OPTIMIZE, MODULE_INSTANTIATE_NO_ENV, RING_EBUFFER_TOO_SMALL, RING_EFAULT,
    RING_EINVAL, RING_ELIMIT, RING_ENOENT, RING_EPERM, RING_ETRAP, RING_OK,
    WASM_CTL_EXTERNREF_LIVE_IDS, WASM_CTL_FIBER_DROP, WASM_CTL_FIBER_RESUME, WASM_CTL_FIBER_SPAWN,
    WASM_CTL_FIBER_YIELD, WASM_CTL_FUNC_SIG, WASM_CTL_GLOBAL_GET, WASM_CTL_GLOBAL_NEW,
    WASM_CTL_GLOBAL_SET, WASM_CTL_INSTANTIATE, WASM_CTL_LOAD_PRECOMPILED, WASM_CTL_MEM_GROW,
    WASM_CTL_MEM_NEW, WASM_CTL_MEM_READ, WASM_CTL_MEM_SIZE, WASM_CTL_MEM_WRITE,
    WASM_CTL_OPTIMIZE_MODULE, WASM_CTL_OPTIMIZE_MODULE_ASYNC, WASM_CTL_RES_FREE,
    WASM_CTL_TABLE_GET, WASM_CTL_TABLE_GROW, WASM_CTL_TABLE_NEW, WASM_CTL_TABLE_SET,
    WASM_CTL_TABLE_SIZE,
};
use crate::binary::DecodeConfig;
use crate::compile::debug_tierup;
use crate::compile::{CompileConfig, CompileError, CompiledModule};
use crate::cranelift::{can_compile_with_cranelift, run_on_compiler_stack, submit_bg_compile};
use crate::ipc::{CapTable, lock_unpoisoned};
use crate::runtime::try_reserve_code_bytes;
use crate::runtime::{FUEL_BYTES_PER_UNIT, HostCaller, HostError, Imports, LinkError, Val};
use crate::trap::{Trap, TrapCode};
use sho_abi::session::{GUEST_EXPORT_ALLOC, GUEST_EXPORT_FREE, GUEST_EXPORT_IMPORT_CALLBACK};
use std::sync::atomic::Ordering;
use std::sync::{Arc, Mutex};
use std::time::Instant;

pub(super) fn handle_guest_module_compile(
    caller: &mut HostCaller<'_>,
    caps: &Mutex<CapTable>,
    dynamic_code: &Mutex<DomainDynamicCodeState>,
    sqe: &GuestSqe,
) -> Result<GuestCqe, Trap> {
    if !lock_unpoisoned(caps).allows_code_load() {
        return Ok(GuestCqe {
            user_data: sqe.user_data,
            status: RING_EPERM,
            aux: 0,
        });
    }
    let byte_len = sqe.len as usize;
    if byte_len == 0 {
        return Ok(GuestCqe {
            user_data: sqe.user_data,
            status: RING_EINVAL,
            aux: 0,
        });
    }
    let (max_module_bytes, remaining_code_bytes, code_cache) = {
        let dc = lock_unpoisoned(dynamic_code);
        if dc.modules.len() >= dc.max_modules {
            return Ok(GuestCqe {
                user_data: sqe.user_data,
                status: RING_ELIMIT,
                aux: 0,
            });
        }
        if byte_len > dc.max_module_bytes {
            return Ok(GuestCqe {
                user_data: sqe.user_data,
                status: RING_ELIMIT,
                aux: 0,
            });
        }
        let used = dc.total_code_bytes.load(Ordering::Acquire);
        let rem = dc.max_code_bytes.saturating_sub(used);
        if rem == 0 {
            return Ok(GuestCqe {
                user_data: sqe.user_data,
                status: RING_ELIMIT,
                aux: 0,
            });
        }
        (dc.max_module_bytes, rem, dc.code_cache.clone())
    };

    if !validate_guest_range(caller, sqe.ptr, byte_len) {
        return Ok(GuestCqe {
            user_data: sqe.user_data,
            status: RING_EFAULT,
            aux: 0,
        });
    }

    // Charge fuel proportional to WASM input size before compiling.
    let fuel_units = (byte_len.div_ceil(FUEL_BYTES_PER_UNIT).max(1) as u64).saturating_mul(4);
    caller.consume_fuel(fuel_units)?;

    let Ok(wasm_bytes) = caller.read_bytes(sqe.ptr, byte_len) else {
        return Ok(GuestCqe::err(sqe.user_data, RING_EFAULT));
    };

    let t0 = Instant::now();
    let compile_cfg = CompileConfig {
        decode: DecodeConfig {
            max_module_bytes,
            ..DecodeConfig::default()
        },
        max_code_bytes: remaining_code_bytes,
        ..CompileConfig::default()
    };
    let want_opt = (sqe.flags & MODULE_COMPILE_OPTIMIZE) != 0;
    // Hash input bytes only for baseline T1 compiles when a code cache is
    // configured (used later on `WASM_CTL_OPTIMIZE_MODULE`); `want_opt` hashes
    // once inside `from_bytes_optimized_with_cache` instead of hashing twice.
    let wasm_hash = if !want_opt {
        code_cache.as_ref().map(|c| c.hash_wasm(&wasm_bytes))
    } else {
        None
    };
    let compile_res = if want_opt {
        let cache_for_opt = code_cache.clone();
        run_on_compiler_stack(move || {
            CompiledModule::from_bytes_optimized_with_cache(
                &wasm_bytes,
                compile_cfg,
                cache_for_opt.as_deref(),
            )
        })
    } else {
        CompiledModule::from_bytes_with_config(&wasm_bytes, compile_cfg)
    };
    let compiled = match compile_res {
        Ok(m) => m,
        Err(CompileError::LimitExceeded(_)) => {
            return Ok(GuestCqe {
                user_data: sqe.user_data,
                status: RING_ELIMIT,
                aux: 0,
            });
        }
        Err(_) => {
            return Ok(GuestCqe {
                user_data: sqe.user_data,
                status: RING_EINVAL,
                aux: 0,
            });
        }
    };
    let compile_elapsed_ns = t0.elapsed().as_nanos().min(u64::MAX as u128) as u64;
    let x64_code_bytes = compiled.code_len() as u64;
    // Charge full mapped W^X page bytes (at least 1 Linux page = 4 KiB) so
    // empty/tiny modules cannot bypass cumulative code quotas or exhaust VMAs.
    let arena = compiled.arena();
    let mapped_bytes = arena
        .end()
        .saturating_sub(arena.base() as usize)
        .max(DYNAMIC_CODE_PAGE_BYTES);

    let mut dc = lock_unpoisoned(dynamic_code);
    if dc.modules.len() >= dc.max_modules {
        return Ok(GuestCqe {
            user_data: sqe.user_data,
            status: RING_ELIMIT,
            aux: 0,
        });
    }
    let id = dc.next_id;
    let Some(next) = id.checked_add(1) else {
        return Ok(GuestCqe {
            user_data: sqe.user_data,
            status: RING_ELIMIT,
            aux: 0,
        });
    };
    if !try_reserve_code_bytes(&dc.total_code_bytes, dc.max_code_bytes, mapped_bytes) {
        return Ok(GuestCqe {
            user_data: sqe.user_data,
            status: RING_ELIMIT,
            aux: 0,
        });
    }
    dc.next_id = next;
    dc.compile_count = dc.compile_count.saturating_add(1);
    dc.total_wasm_bytes = dc.total_wasm_bytes.saturating_add(byte_len as u64);
    dc.total_x64_bytes = dc.total_x64_bytes.saturating_add(x64_code_bytes);
    dc.compile_ns = dc.compile_ns.saturating_add(compile_elapsed_ns);
    let opt_state = if !compiled.fuel_in_r13() {
        DynamicOptState::Optimized
    } else {
        DynamicOptState::Unoptimized
    };
    dc.modules.insert(
        id,
        DynamicModuleEntry {
            compiled,
            allocated_slots: Vec::new(),
            instances: Vec::new(),
            opt_state,
            wasm_hash,
        },
    );
    Ok(GuestCqe {
        user_data: sqe.user_data,
        status: RING_OK,
        aux: id,
    })
}

/// Clears `pairs` from the caller's dynamic funcref table(s), scrubs any matching
/// entries from `funcref_slot_cache`, returns the slots to `free_table_slots`,
/// and bumps `unload_epoch` so in-flight re-entrant snapshots are invalidated.
pub(super) fn recycle_dynamic_table_slots(
    caller: &mut HostCaller<'_>,
    dynamic_code: &Mutex<DomainDynamicCodeState>,
    pairs: &[(u32, u32)],
) {
    if pairs.is_empty() {
        return;
    }
    let mut cache = std::mem::take(&mut lock_unpoisoned(dynamic_code).funcref_slot_cache);
    caller.clear_dynamic_table_slots(pairs, &mut cache);
    let mut dc = lock_unpoisoned(dynamic_code);
    dc.funcref_slot_cache.extend(cache);
    for &pair in pairs {
        dc.slot_owner.remove(&pair);
    }
    dc.free_table_slots.extend_from_slice(pairs);
    dc.unload_epoch = dc.unload_epoch.wrapping_add(1);
}

pub(super) fn handle_guest_module_instantiate(
    caller: &mut HostCaller<'_>,
    caps: &Mutex<CapTable>,
    dynamic_code: &Mutex<DomainDynamicCodeState>,
    sqe: &GuestSqe,
) -> Result<GuestCqe, Trap> {
    if !lock_unpoisoned(caps).allows_code_load() {
        return Ok(GuestCqe::err(sqe.user_data, RING_EPERM));
    }
    let mod_id = sqe.handle;
    let compiled = {
        let dc = lock_unpoisoned(dynamic_code);
        let Some(entry) = dc.modules.get(&mod_id) else {
            return Ok(GuestCqe::err(sqe.user_data, RING_ENOENT));
        };
        Arc::clone(&entry.compiled)
    };

    let num_exported_funcs = compiled.exported_func_count();
    let footprint_bytes = compiled.instantiation_footprint_bytes();
    let out_len = sqe.len as usize;
    if out_len > 0 {
        let needed_bytes = match num_exported_funcs.checked_mul(4) {
            Some(n) if n <= u32::MAX as usize => n,
            _ => return Ok(GuestCqe::err(sqe.user_data, RING_ELIMIT)),
        };
        if !validate_guest_range(caller, sqe.ptr, out_len) {
            return Ok(GuestCqe::err(sqe.user_data, RING_EFAULT));
        }
        if out_len < needed_bytes {
            return Ok(GuestCqe::new(
                sqe.user_data,
                RING_EBUFFER_TOO_SMALL,
                needed_bytes as u32,
            ));
        }
    }

    let inst_fuel = 16u64
        .saturating_add(num_exported_funcs as u64)
        .saturating_add(footprint_bytes.div_ceil(FUEL_BYTES_PER_UNIT) as u64);
    caller.consume_fuel(inst_fuel)?;

    let link_caller_env = (sqe.flags & MODULE_INSTANTIATE_NO_ENV) == 0;
    let t0 = Instant::now();
    // Reserve dynamic instantiation quota only after buffer sizing and fuel checks
    // succeed, and roll back if instantiation fails.
    let (mut free_slots, mut funcref_cache, start_epoch) = {
        let mut dc = lock_unpoisoned(dynamic_code);
        if dc.total_instances >= dc.max_instances
            || dc
                .total_instance_bytes
                .checked_add(footprint_bytes)
                .is_none_or(|n| n > dc.max_instance_bytes)
        {
            return Ok(GuestCqe::err(sqe.user_data, RING_ELIMIT));
        }
        dc.total_instances += 1;
        dc.total_instance_bytes += footprint_bytes;
        (
            std::mem::take(&mut dc.free_table_slots),
            std::mem::take(&mut dc.funcref_slot_cache),
            dc.unload_epoch,
        )
    };
    let inst_res = caller.instantiate_linked_to_caller(
        compiled,
        link_caller_env,
        &mut free_slots,
        &mut funcref_cache,
    );
    let inst_elapsed_ns = t0.elapsed().as_nanos().min(u64::MAX as u128) as u64;
    {
        let mut dc = lock_unpoisoned(dynamic_code);
        dc.free_table_slots.extend(free_slots);
        // Only merge back the taken cache snapshot if no re-entrant unload
        // invalidated or recycled slots during `start`.
        if dc.unload_epoch == start_epoch {
            dc.funcref_slot_cache.extend(funcref_cache);
        }
        if inst_res.is_ok() {
            dc.instantiate_count = dc.instantiate_count.saturating_add(1);
            dc.instantiate_ns = dc.instantiate_ns.saturating_add(inst_elapsed_ns);
        } else {
            dc.total_instances = dc.total_instances.saturating_sub(1);
            dc.total_instance_bytes = dc.total_instance_bytes.saturating_sub(footprint_bytes);
        }
    }

    let inst = match inst_res {
        Ok(res) => res,
        Err(LinkError::Trap(Trap::OutOfFuel)) => {
            caller.set_pending_trap(TrapCode::OutOfFuel);
            return Err(Trap::OutOfFuel);
        }
        Err(LinkError::Trap(Trap::Cancelled)) => {
            caller.mark_cancelled();
            return Err(Trap::Cancelled);
        }
        Err(LinkError::Memory(_)) => return Ok(GuestCqe::err(sqe.user_data, RING_ELIMIT)),
        Err(_) => return Ok(GuestCqe::err(sqe.user_data, RING_EINVAL)),
    };

    if out_len > 0 && !inst.slots.is_empty() {
        let mut raw = Vec::with_capacity(inst.slots.len() * 4);
        for &slot in &inst.slots {
            raw.extend_from_slice(&slot.to_le_bytes());
        }
        if caller.write_bytes(sqe.ptr, &raw).is_err() {
            if let Some(table_addr) = inst.table_addr {
                let pairs: Vec<(u32, u32)> = inst.slots.iter().map(|&s| (table_addr, s)).collect();
                recycle_dynamic_table_slots(caller, dynamic_code, &pairs);
            }
            return Ok(GuestCqe::err(sqe.user_data, RING_EFAULT));
        }
    }

    {
        let mut dc = lock_unpoisoned(dynamic_code);
        if let Some(entry) = dc.modules.get_mut(&mod_id) {
            entry.instances.push(inst.instance_id);
            if let Some(table_addr) = inst.table_addr {
                for &s in &inst.slots {
                    entry.allocated_slots.push((table_addr, s));
                }
                for &s in &inst.slots {
                    dc.slot_owner.insert((table_addr, s), mod_id);
                }
            }
        } else {
            // `start` unloaded its own `mod_id` re-entrantly: clear and recycle
            // the newly registered table slots so they never leak.
            drop(dc);
            if let Some(table_addr) = inst.table_addr {
                let pairs: Vec<(u32, u32)> = inst.slots.iter().map(|&s| (table_addr, s)).collect();
                recycle_dynamic_table_slots(caller, dynamic_code, &pairs);
            }
            return Ok(GuestCqe::err(sqe.user_data, RING_ENOENT));
        }
    }

    let aux = if out_len == 0 {
        inst.slots.first().copied().unwrap_or(0)
    } else {
        inst.slots.len() as u32
    };
    Ok(GuestCqe::ok(sqe.user_data, aux))
}

pub(super) fn handle_guest_module_unload(
    caller: &mut HostCaller<'_>,
    caps: &Mutex<CapTable>,
    dynamic_code: &Mutex<DomainDynamicCodeState>,
    sqe: &GuestSqe,
) -> Result<GuestCqe, Trap> {
    if !lock_unpoisoned(caps).allows_code_load() {
        return Ok(GuestCqe::err(sqe.user_data, RING_EPERM));
    }
    let slot_count = {
        let dc = lock_unpoisoned(dynamic_code);
        let Some(entry) = dc.modules.get(&sqe.handle) else {
            return Ok(GuestCqe::err(sqe.user_data, RING_ENOENT));
        };
        entry.allocated_slots.len()
    };
    caller.consume_fuel((slot_count.div_ceil(16).max(1)) as u64)?;
    let t0 = Instant::now();
    let Some(entry) = lock_unpoisoned(dynamic_code).modules.remove(&sqe.handle) else {
        return Ok(GuestCqe::err(sqe.user_data, RING_ENOENT));
    };
    recycle_dynamic_table_slots(caller, dynamic_code, &entry.allocated_slots);
    let unload_elapsed_ns = t0.elapsed().as_nanos().min(u64::MAX as u128) as u64;
    {
        let mut dc = lock_unpoisoned(dynamic_code);
        dc.unload_count = dc.unload_count.saturating_add(1);
        dc.unload_ns = dc.unload_ns.saturating_add(unload_elapsed_ns);
    }
    Ok(GuestCqe::ok(sqe.user_data, 0))
}

pub(super) fn decode_wire_val(
    caller: &HostCaller<'_>,
    slot: &[u8],
    target_inst: Option<crate::runtime::InstanceId>,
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

pub(super) fn encode_wire_val(
    caller: &mut HostCaller<'_>,
    dynamic_code: &Mutex<DomainDynamicCodeState>,
    val: Val,
    target_inst: Option<crate::runtime::InstanceId>,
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
            let (mut free_slots, mut cache) = {
                let mut dc = lock_unpoisoned(dynamic_code);
                (
                    std::mem::take(&mut dc.free_table_slots),
                    std::mem::take(&mut dc.funcref_slot_cache),
                )
            };
            let slot_res = match target_inst {
                Some(inst) => caller.register_funcref_in_instance(
                    inst,
                    func_addr,
                    &mut free_slots,
                    &mut cache,
                ),
                None => caller.register_caller_funcref(func_addr, &mut free_slots, &mut cache),
            };
            {
                let mut dc = lock_unpoisoned(dynamic_code);
                dc.free_table_slots.extend(free_slots);
                dc.funcref_slot_cache.extend(cache);
            }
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

pub(super) fn val_type_to_wire_tag(vt: crate::binary::ValType) -> u8 {
    match vt {
        crate::binary::ValType::I32 => MODULE_CALL_TAG_I32,
        crate::binary::ValType::I64 => MODULE_CALL_TAG_I64,
        crate::binary::ValType::F32 => MODULE_CALL_TAG_F32,
        crate::binary::ValType::F64 => MODULE_CALL_TAG_F64,
        crate::binary::ValType::EXTERNREF => MODULE_CALL_TAG_EXTERNREF,
        crate::binary::ValType::FUNCREF => MODULE_CALL_TAG_FUNCREF,
        _ => 0xFF,
    }
}

pub(super) fn wire_tag_to_val_type(tag: u32) -> Option<crate::binary::ValType> {
    let tag_b = u8::try_from(tag).ok()?;
    match tag_b {
        MODULE_CALL_TAG_I32 => Some(crate::binary::ValType::I32),
        MODULE_CALL_TAG_I64 => Some(crate::binary::ValType::I64),
        MODULE_CALL_TAG_F32 => Some(crate::binary::ValType::F32),
        MODULE_CALL_TAG_F64 => Some(crate::binary::ValType::F64),
        MODULE_CALL_TAG_EXTERNREF => Some(crate::binary::ValType::EXTERNREF),
        MODULE_CALL_TAG_FUNCREF => Some(crate::binary::ValType::FUNCREF),
        _ => None,
    }
}

pub(super) fn alloc_res_id(dc: &mut DomainDynamicCodeState) -> Result<u32, i32> {
    let total = dc.memories.len() + dc.tables.len() + dc.globals.len();
    let cap = dc.max_instances.saturating_mul(16).max(256);
    if total >= cap || dc.next_res_id == u32::MAX {
        return Err(RING_ELIMIT);
    }
    let id = dc.next_res_id;
    dc.next_res_id += 1;
    Ok(id)
}

pub(super) fn handle_guest_wasm_ctl(
    caller: &mut HostCaller<'_>,
    caps: &Mutex<CapTable>,
    dynamic_code: &Arc<Mutex<DomainDynamicCodeState>>,
    sqe: &GuestSqe,
) -> Result<GuestCqe, Trap> {
    if !lock_unpoisoned(caps).allows_code_load() {
        return Ok(GuestCqe::err(sqe.user_data, RING_EPERM));
    }

    match sqe.flags {
        WASM_CTL_MEM_NEW | WASM_CTL_MEM_GROW | WASM_CTL_MEM_READ | WASM_CTL_MEM_WRITE
        | WASM_CTL_MEM_SIZE => handle_wasm_ctl_memory(caller, dynamic_code, sqe),
        WASM_CTL_TABLE_NEW | WASM_CTL_TABLE_GET | WASM_CTL_TABLE_SET | WASM_CTL_TABLE_GROW
        | WASM_CTL_TABLE_SIZE => handle_wasm_ctl_table(caller, dynamic_code, sqe),
        WASM_CTL_GLOBAL_NEW | WASM_CTL_GLOBAL_GET | WASM_CTL_GLOBAL_SET => {
            handle_wasm_ctl_global(caller, dynamic_code, sqe)
        }
        WASM_CTL_FUNC_SIG | WASM_CTL_EXTERNREF_LIVE_IDS | WASM_CTL_RES_FREE => {
            handle_wasm_ctl_meta_and_free(caller, dynamic_code, sqe)
        }
        WASM_CTL_INSTANTIATE => handle_guest_wasm_ctl_instantiate(caller, dynamic_code, sqe),
        WASM_CTL_OPTIMIZE_MODULE => handle_guest_wasm_ctl_optimize(caller, dynamic_code, sqe),
        WASM_CTL_OPTIMIZE_MODULE_ASYNC => {
            handle_guest_wasm_ctl_optimize_async(caller, dynamic_code, sqe)
        }
        WASM_CTL_LOAD_PRECOMPILED => {
            handle_guest_wasm_ctl_load_precompiled(caller, dynamic_code, sqe)
        }
        WASM_CTL_FIBER_SPAWN => handle_wasm_ctl_fiber_spawn(caller, dynamic_code, sqe),
        WASM_CTL_FIBER_RESUME => handle_wasm_ctl_fiber_resume(caller, dynamic_code, sqe),
        WASM_CTL_FIBER_YIELD => handle_wasm_ctl_fiber_yield(caller, dynamic_code, sqe),
        WASM_CTL_FIBER_DROP => handle_wasm_ctl_fiber_drop(caller, dynamic_code, sqe),
        _ => Ok(GuestCqe::err(sqe.user_data, RING_EINVAL)),
    }
}

fn handle_wasm_ctl_memory(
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
            let id = match alloc_res_id(&mut lock_unpoisoned(dynamic_code)) {
                Ok(id) => id,
                Err(st) => return err(st, 0),
            };
            match caller.create_dynamic_memory(initial, max) {
                Ok(h) => {
                    lock_unpoisoned(dynamic_code).memories.insert(id, h);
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
            let Some(&mh) = lock_unpoisoned(dynamic_code).memories.get(&sqe.handle) else {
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
            let Some(&mh) = lock_unpoisoned(dynamic_code).memories.get(&sqe.handle) else {
                return err(RING_ENOENT, 0);
            };
            let Some(pages) = caller.dynamic_memory_pages(mh) else {
                return err(RING_ENOENT, 0);
            };
            let target_byte_len =
                (pages as usize).saturating_mul(crate::binary::PAGE_SIZE as usize);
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
            let Some(&mh) = lock_unpoisoned(dynamic_code).memories.get(&sqe.handle) else {
                return err(RING_ENOENT, 0);
            };
            let Some(pages) = caller.dynamic_memory_pages(mh) else {
                return err(RING_ENOENT, 0);
            };
            let target_byte_len =
                (pages as usize).saturating_mul(crate::binary::PAGE_SIZE as usize);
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
            let Some(&mh) = lock_unpoisoned(dynamic_code).memories.get(&sqe.handle) else {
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

fn handle_wasm_ctl_table(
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
                MODULE_CALL_TAG_EXTERNREF => crate::binary::RefType::EXTERNREF,
                MODULE_CALL_TAG_FUNCREF => crate::binary::RefType::FUNCREF,
                _ => return err(RING_EINVAL, 0),
            };
            let init_val = match decode_wire_val(caller, &buf[16..32], None) {
                Ok(v) => v,
                Err(st) => return err(st, 0),
            };
            caller.consume_fuel(16u64.saturating_add(
                u64::from(initial).div_ceil(crate::runtime::FUEL_ELEMS_PER_UNIT as u64),
            ))?;
            let id = match alloc_res_id(&mut lock_unpoisoned(dynamic_code)) {
                Ok(id) => id,
                Err(st) => return err(st, 0),
            };
            match caller.create_dynamic_table(elem_type, initial, max, init_val) {
                Ok(th) => {
                    lock_unpoisoned(dynamic_code).tables.insert(id, th);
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
            let Some(&th) = lock_unpoisoned(dynamic_code).tables.get(&sqe.handle) else {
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
            let Some(&th) = lock_unpoisoned(dynamic_code).tables.get(&sqe.handle) else {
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
            caller.consume_fuel(16u64.saturating_add(
                u64::from(delta).div_ceil(crate::runtime::FUEL_ELEMS_PER_UNIT as u64),
            ))?;
            let Some(&th) = lock_unpoisoned(dynamic_code).tables.get(&sqe.handle) else {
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
            let Some(&th) = lock_unpoisoned(dynamic_code).tables.get(&sqe.handle) else {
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

fn handle_wasm_ctl_global(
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
            let id = match alloc_res_id(&mut lock_unpoisoned(dynamic_code)) {
                Ok(id) => id,
                Err(st) => return err(st, 0),
            };
            match caller
                .create_dynamic_global(crate::binary::GlobalType { val_type, mutable }, init_val)
            {
                Ok(gh) => {
                    lock_unpoisoned(dynamic_code).globals.insert(id, gh);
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
            let Some(&gh) = lock_unpoisoned(dynamic_code).globals.get(&sqe.handle) else {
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
            let Some(&gh) = lock_unpoisoned(dynamic_code).globals.get(&sqe.handle) else {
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

fn handle_wasm_ctl_meta_and_free(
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
                .slot_owner
                .get(&(table_addr, sqe.handle))
                .copied()
                .unwrap_or(0);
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
                    let mh = lock_unpoisoned(dynamic_code).memories.remove(&sqe.handle);
                    if let Some(mh) = mh {
                        caller.release_dynamic_memory(mh);
                    }
                    ok(0)
                }
                2 => {
                    let th = lock_unpoisoned(dynamic_code).tables.remove(&sqe.handle);
                    if let Some(th) = th {
                        caller.release_dynamic_table(th);
                    }
                    ok(0)
                }
                3 => {
                    let gh = lock_unpoisoned(dynamic_code).globals.remove(&sqe.handle);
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

pub(super) fn handle_guest_wasm_ctl_instantiate(
    caller: &mut HostCaller<'_>,
    dynamic_code: &Arc<Mutex<DomainDynamicCodeState>>,
    sqe: &GuestSqe,
) -> Result<GuestCqe, Trap> {
    let err = |status: i32, aux: u32| {
        Ok(GuestCqe {
            user_data: sqe.user_data,
            status,
            aux,
        })
    };
    let mod_id = sqe.handle;
    let req_len = sqe.arg as usize;
    let buf_len = sqe.len as usize;
    if req_len < 4 || req_len > buf_len || req_len > 4 * 1024 * 1024 {
        return err(RING_EINVAL, 0);
    }
    if !validate_guest_range(caller, sqe.ptr, buf_len) {
        return err(RING_EFAULT, 0);
    }

    let (compiled, num_exports, res_exports, footprint_bytes) = {
        let dc = lock_unpoisoned(dynamic_code);
        let Some(entry) = dc.modules.get(&mod_id) else {
            return err(RING_ENOENT, 0);
        };
        let compiled = Arc::clone(&entry.compiled);
        let footprint = compiled.instantiation_footprint_bytes();
        let n_exp = compiled.export_count();
        let n_res = compiled.resource_export_count();
        (compiled, n_exp, n_res, footprint)
    };

    let out_needed = 4usize.saturating_add(num_exports.saturating_mul(8));
    if buf_len < out_needed {
        return err(RING_EBUFFER_TOO_SMALL, out_needed as u32);
    }

    let req_bytes = match caller.read_bytes(sqe.ptr, req_len) {
        Ok(b) => b,
        Err(_) => return err(RING_EFAULT, 0),
    };
    let mut pos = 0usize;
    let read_u32 = |p: &mut usize| -> Result<u32, i32> {
        let end = p.checked_add(4).ok_or(RING_EINVAL)?;
        let slice = req_bytes.get(*p..end).ok_or(RING_EINVAL)?;
        *p = end;
        Ok(u32::from_le_bytes(slice.try_into().unwrap()))
    };
    let num_imports = match read_u32(&mut pos) {
        Ok(n) if n <= 4096 => n as usize,
        _ => return err(RING_EINVAL, 0),
    };

    let Some(js_inst_id) = caller.caller_instance() else {
        return err(RING_EINVAL, 0);
    };
    let alloc_fn = caller.resolve_instance_export_func(js_inst_id, GUEST_EXPORT_ALLOC);
    let import_fn = caller.resolve_instance_export_func(js_inst_id, GUEST_EXPORT_IMPORT_CALLBACK);
    let free_fn = caller.resolve_instance_export_func(js_inst_id, GUEST_EXPORT_FREE);

    let declared_imports_len = compiled.validated().map_or(0, |v| v.module().imports.len());
    if num_imports != declared_imports_len {
        return err(RING_EINVAL, 0);
    }

    let mut imports = Imports::new();
    for imp_idx in 0..num_imports {
        let mod_len = match read_u32(&mut pos) {
            Ok(n) => n as usize,
            Err(st) => return err(st, 0),
        };
        let Some(mod_end) = pos.checked_add(mod_len) else {
            return err(RING_EINVAL, 0);
        };
        let Some(mod_str) = req_bytes
            .get(pos..mod_end)
            .and_then(|b| std::str::from_utf8(b).ok())
        else {
            return err(RING_EINVAL, 0);
        };
        pos = mod_end;

        let name_len = match read_u32(&mut pos) {
            Ok(n) => n as usize,
            Err(st) => return err(st, 0),
        };
        let Some(name_end) = pos.checked_add(name_len) else {
            return err(RING_EINVAL, 0);
        };
        let Some(name_str) = req_bytes
            .get(pos..name_end)
            .and_then(|b| std::str::from_utf8(b).ok())
        else {
            return err(RING_EINVAL, 0);
        };
        pos = name_end;

        let Some(kind) = req_bytes.get(pos).copied() else {
            return err(RING_EINVAL, 0);
        };
        pos = match pos.checked_add(4) {
            Some(p) if p <= req_bytes.len() => p,
            _ => return err(RING_EINVAL, 0),
        };
        let val_u32 = match read_u32(&mut pos) {
            Ok(v) => v,
            Err(st) => return err(st, 0),
        };

        // Verify the positional binding matches the declared import's `(module, name)`.
        let Some(declared_imp) = compiled
            .validated()
            .and_then(|v| v.module().imports.get(imp_idx))
        else {
            return err(RING_EINVAL, 0);
        };
        if declared_imp.module != mod_str || declared_imp.name != name_str {
            return err(RING_EINVAL, 0);
        }

        match kind {
            0 => {
                // Existing Wasm function slot in caller's `__indirect_function_table`
                let Some(func_addr) = caller.resolve_caller_funcref_slot(val_u32) else {
                    return err(RING_EINVAL, 0);
                };
                imports.push_positional_extern(crate::runtime::ExternVal::Func(
                    crate::runtime::FuncHandle {
                        store_id: js_inst_id.store_id,
                        id: func_addr,
                    },
                ));
            }
            1 => {
                // Re-entrant JS callback import (`cb_id = val_u32`)
                let (Some(alloc_addr), Some(tramp_addr), Some(free_addr)) =
                    (alloc_fn, import_fn, free_fn)
                else {
                    return err(RING_EINVAL, 0);
                };
                // Resolve declared `FuncType` by positional import index so duplicate
                // `(module, name)` imports with distinct signatures link cleanly.
                let Some(func_ty) = compiled.validated().and_then(|v| {
                    let m = v.module();
                    let imp = m.imports.get(imp_idx)?;
                    let crate::binary::ImportDesc::Func(tidx) = imp.desc else {
                        return None;
                    };
                    m.func_type(tidx).cloned()
                }) else {
                    return err(RING_EINVAL, 0);
                };
                let cb_id = val_u32;
                let dc_arc = Arc::clone(dynamic_code);
                let result_count = func_ty.results.len();
                let cb: crate::runtime::HostCallback = Arc::new(move |inner_caller, args, rets| {
                    let propagate_fatal = |ic: &mut HostCaller<'_>, e: &LinkError| match e {
                        LinkError::Trap(Trap::OutOfFuel) => {
                            ic.set_pending_trap(TrapCode::OutOfFuel);
                        }
                        LinkError::Trap(trap) => {
                            // Any trap inside the JS engine's own alloc/trampoline/free
                            // frames leaves linear-memory SP and runtime state unwound;
                            // terminate the domain fatally instead of surfacing a
                            // catchable RuntimeError on a corrupted engine.
                            ic.mark_cancelled();
                            ic.set_pending_trap(trap.code());
                        }
                        _ => {
                            ic.mark_cancelled();
                            ic.set_pending_trap(TrapCode::Cancelled);
                        }
                    };
                    let slot_cap = args.len().max(result_count);
                    let wire_len = 8 + slot_cap * 16;
                    let alloc_res = match inner_caller
                        .call_func_by_addr(alloc_addr, &[Val::I32(wire_len as i32)])
                    {
                        Ok(v) => v,
                        Err(e) => {
                            propagate_fatal(inner_caller, &e);
                            return Err(HostError::new("js import alloc failed"));
                        }
                    };
                    let buf_ptr = match alloc_res.first() {
                        Some(Val::I32(p)) if *p != 0 => *p as u32,
                        _ => return Err(HostError::new("js import alloc returned null")),
                    };
                    let mut wire = vec![0u8; wire_len];
                    wire[0..4].copy_from_slice(&(args.len() as u32).to_le_bytes());
                    wire[4..8].copy_from_slice(&(result_count as u32).to_le_bytes());
                    let call_result: Result<Vec<u8>, HostError> = (|| {
                        for (i, &arg) in args.iter().enumerate() {
                            let enc = encode_wire_val(inner_caller, &dc_arc, arg, Some(js_inst_id))
                                .map_err(|_| HostError::new("js import arg encode failed"))?;
                            wire[8 + i * 16..8 + (i + 1) * 16].copy_from_slice(&enc);
                        }
                        if !inner_caller.write_instance_memory0(js_inst_id, buf_ptr, &wire) {
                            return Err(HostError::new("js import memory write fault"));
                        }
                        let status = match inner_caller.call_func_by_addr(
                            tramp_addr,
                            &[
                                Val::I32(cb_id as i32),
                                Val::I32(buf_ptr as i32),
                                Val::I32(wire_len as i32),
                            ],
                        ) {
                            Ok(vals) => match vals.first() {
                                Some(Val::I32(s)) => *s,
                                _ => -1,
                            },
                            Err(e) => {
                                propagate_fatal(inner_caller, &e);
                                return Err(HostError::new("js import trampoline trapped"));
                            }
                        };
                        if status != 0 {
                            return Err(HostError::new("js exception"));
                        }
                        inner_caller
                            .read_instance_memory0(js_inst_id, buf_ptr, wire_len)
                            .ok_or_else(|| HostError::new("js import memory read fault"))
                    })();
                    if call_result.is_ok()
                        && !inner_caller.is_cancelled()
                        && let Err(fe) = inner_caller.call_func_by_addr(
                            free_addr,
                            &[Val::I32(buf_ptr as i32), Val::I32(wire_len as i32)],
                        )
                    {
                        propagate_fatal(inner_caller, &fe);
                        return Err(HostError::new("js import free trapped"));
                    }
                    let out_bytes = call_result?;
                    for (i, ret_slot) in rets.iter_mut().enumerate() {
                        *ret_slot = decode_wire_val(
                            inner_caller,
                            &out_bytes[8 + i * 16..8 + (i + 1) * 16],
                            Some(js_inst_id),
                        )
                        .map_err(|_| HostError::new("js import result decode failed"))?;
                    }
                    Ok(())
                });
                let fh = match caller.register_dynamic_host_func(func_ty, cb) {
                    Ok(fh) => fh,
                    Err(_) => return err(RING_EINVAL, 0),
                };
                imports.push_positional_extern(crate::runtime::ExternVal::Func(fh));
            }
            2 => {
                let Some(&mh) = lock_unpoisoned(dynamic_code).memories.get(&val_u32) else {
                    return err(RING_ENOENT, 0);
                };
                imports.push_positional_extern(crate::runtime::ExternVal::Memory(mh));
            }
            3 => {
                let Some(&th) = lock_unpoisoned(dynamic_code).tables.get(&val_u32) else {
                    return err(RING_ENOENT, 0);
                };
                imports.push_positional_extern(crate::runtime::ExternVal::Table(th));
            }
            4 => {
                let Some(&gh) = lock_unpoisoned(dynamic_code).globals.get(&val_u32) else {
                    return err(RING_ENOENT, 0);
                };
                imports.push_positional_extern(crate::runtime::ExternVal::Global(gh));
            }
            _ => return err(RING_EINVAL, 0),
        }
    }

    let inst_fuel = 16u64
        .saturating_add(num_exports as u64)
        .saturating_add(footprint_bytes.div_ceil(FUEL_BYTES_PER_UNIT) as u64);
    caller.consume_fuel(inst_fuel)?;

    // Reserve dynamic instantiation quota only after buffer sizing and import
    // validation succeed, and roll back if instantiation fails.
    let (mut free_slots, mut funcref_cache, start_epoch) = {
        let mut dc = lock_unpoisoned(dynamic_code);
        let res_total = dc.memories.len() + dc.tables.len() + dc.globals.len();
        let res_cap = dc.max_instances.saturating_mul(16).max(256);
        if dc.total_instances >= dc.max_instances
            || dc.total_instance_bytes.saturating_add(footprint_bytes) > dc.max_instance_bytes
            || res_total.saturating_add(res_exports) > res_cap
            || u32::MAX.saturating_sub(dc.next_res_id) < res_exports as u32
        {
            return err(RING_ELIMIT, 0);
        }
        dc.total_instances += 1;
        dc.total_instance_bytes = dc.total_instance_bytes.saturating_add(footprint_bytes);
        (
            std::mem::take(&mut dc.free_table_slots),
            std::mem::take(&mut dc.funcref_slot_cache),
            dc.unload_epoch,
        )
    };
    let inst_res = caller.instantiate_with_explicit_imports(
        compiled,
        &imports,
        &mut free_slots,
        &mut funcref_cache,
    );
    {
        let mut dc = lock_unpoisoned(dynamic_code);
        dc.free_table_slots.extend(free_slots);
        if dc.unload_epoch == start_epoch {
            dc.funcref_slot_cache.extend(funcref_cache);
        }
        if inst_res.is_ok() {
            dc.instantiate_count = dc.instantiate_count.saturating_add(1);
        } else {
            dc.total_instances = dc.total_instances.saturating_sub(1);
            dc.total_instance_bytes = dc.total_instance_bytes.saturating_sub(footprint_bytes);
        }
    }

    let inst = match inst_res {
        Ok(r) => r,
        Err(LinkError::Trap(Trap::OutOfFuel)) => {
            caller.set_pending_trap(TrapCode::OutOfFuel);
            return Err(Trap::OutOfFuel);
        }
        Err(LinkError::Trap(Trap::Cancelled)) => {
            caller.mark_cancelled();
            caller.set_pending_trap(TrapCode::Cancelled);
            return Err(Trap::Cancelled);
        }
        Err(LinkError::Trap(t)) if caller.is_cancelled() => {
            caller.set_pending_trap(t.code());
            return Err(t);
        }
        Err(LinkError::Trap(t)) => return err(RING_ETRAP, t.code() as u32),
        Err(LinkError::Memory(_)) => return err(RING_ELIMIT, 0),
        Err(_) => return err(RING_EINVAL, 0),
    };

    // If `start` re-entrantly unloaded its own `mod_id`, clear and recycle the
    // newly registered table slots so they never leak.
    let allocated_pairs: Vec<(u32, u32)> = inst
        .table_addr
        .map(|t| inst.func_slots.iter().map(|&s| (t, s)).collect())
        .unwrap_or_default();
    let mut out = Vec::with_capacity(4 + inst.exports.len() * 8);
    out.extend_from_slice(&(inst.exports.len() as u32).to_le_bytes());
    let mut added_mems: Vec<u32> = Vec::new();
    let mut added_tables: Vec<u32> = Vec::new();
    let mut added_globals: Vec<u32> = Vec::new();
    let mut register_err: Option<i32> = None;
    {
        let mut dc = lock_unpoisoned(dynamic_code);
        if !dc.modules.contains_key(&mod_id) {
            register_err = Some(RING_ENOENT);
        } else {
            for item in inst.exports {
                match item {
                    crate::runtime::DynamicExportItem::FuncSlot(slot) => {
                        out.extend_from_slice(&[0u8, 0, 0, 0]);
                        out.extend_from_slice(&slot.to_le_bytes());
                    }
                    crate::runtime::DynamicExportItem::Memory(mh) => {
                        let id = if let Some(existing) = dc
                            .memories
                            .iter()
                            .find_map(|(&k, &v)| (v == mh).then_some(k))
                        {
                            existing
                        } else {
                            match alloc_res_id(&mut dc) {
                                Ok(new_id) => {
                                    dc.memories.insert(new_id, mh);
                                    added_mems.push(new_id);
                                    new_id
                                }
                                Err(st) => {
                                    register_err = Some(st);
                                    break;
                                }
                            }
                        };
                        out.extend_from_slice(&[1u8, 0, 0, 0]);
                        out.extend_from_slice(&id.to_le_bytes());
                    }
                    crate::runtime::DynamicExportItem::Table(th) => {
                        let id = if let Some(existing) =
                            dc.tables.iter().find_map(|(&k, &v)| (v == th).then_some(k))
                        {
                            existing
                        } else {
                            match alloc_res_id(&mut dc) {
                                Ok(new_id) => {
                                    dc.tables.insert(new_id, th);
                                    added_tables.push(new_id);
                                    new_id
                                }
                                Err(st) => {
                                    register_err = Some(st);
                                    break;
                                }
                            }
                        };
                        out.extend_from_slice(&[2u8, 0, 0, 0]);
                        out.extend_from_slice(&id.to_le_bytes());
                    }
                    crate::runtime::DynamicExportItem::Global(gh) => {
                        let id = if let Some(existing) = dc
                            .globals
                            .iter()
                            .find_map(|(&k, &v)| (v == gh).then_some(k))
                        {
                            existing
                        } else {
                            match alloc_res_id(&mut dc) {
                                Ok(new_id) => {
                                    dc.globals.insert(new_id, gh);
                                    added_globals.push(new_id);
                                    new_id
                                }
                                Err(st) => {
                                    register_err = Some(st);
                                    break;
                                }
                            }
                        };
                        out.extend_from_slice(&[3u8, 0, 0, 0]);
                        out.extend_from_slice(&id.to_le_bytes());
                    }
                    crate::runtime::DynamicExportItem::Unsupported => {
                        out.extend_from_slice(&[0xFFu8, 0, 0, 0]);
                        out.extend_from_slice(&0u32.to_le_bytes());
                    }
                }
            }
            if register_err.is_none() && caller.write_bytes(sqe.ptr, &out).is_err() {
                register_err = Some(RING_EFAULT);
            }
            if register_err.is_none() {
                let entry = dc.modules.get_mut(&mod_id).expect("checked above");
                entry.instances.push(inst.instance_id);
                for &pair in &allocated_pairs {
                    entry.allocated_slots.push(pair);
                }
                for &pair in &allocated_pairs {
                    dc.slot_owner.insert(pair, mod_id);
                }
            } else {
                // Roll back newly registered export handles. Do NOT refund
                // `total_instances`/`total_instance_bytes` because `Store` has
                // already committed the `InstanceState` (preventing quota bypass
                // via repeated failing export registrations).
                for id in added_mems {
                    dc.memories.remove(&id);
                }
                for id in added_tables {
                    dc.tables.remove(&id);
                }
                for id in added_globals {
                    dc.globals.remove(&id);
                }
            }
        }
    }
    if let Some(status) = register_err {
        recycle_dynamic_table_slots(caller, dynamic_code, &allocated_pairs);
        return err(status, 0);
    }
    Ok(GuestCqe::ok(sqe.user_data, out.len() as u32))
}

pub(super) fn handle_guest_module_call(
    caller: &mut HostCaller<'_>,
    caps: &Mutex<CapTable>,
    dynamic_code: &Mutex<DomainDynamicCodeState>,
    sqe: &GuestSqe,
) -> Result<GuestCqe, Trap> {
    if !lock_unpoisoned(caps).allows_code_load() {
        return Ok(GuestCqe {
            user_data: sqe.user_data,
            status: RING_EPERM,
            aux: 0,
        });
    }
    let buf_len = sqe.len as usize;
    if buf_len < 8 {
        return Ok(GuestCqe {
            user_data: sqe.user_data,
            status: RING_EINVAL,
            aux: 0,
        });
    }
    if !validate_guest_range(caller, sqe.ptr, buf_len) {
        return Ok(GuestCqe {
            user_data: sqe.user_data,
            status: RING_EFAULT,
            aux: 0,
        });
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
        return Ok(GuestCqe {
            user_data: sqe.user_data,
            status: RING_ENOENT,
            aux: 0,
        });
    };

    let needed_out_bytes = match result_count.checked_mul(16).and_then(|n| n.checked_add(8)) {
        Some(n) if n <= u32::MAX as usize => n,
        _ => {
            return Ok(GuestCqe {
                user_data: sqe.user_data,
                status: RING_ELIMIT,
                aux: 0,
            });
        }
    };
    if buf_len < needed_out_bytes {
        return Ok(GuestCqe {
            user_data: sqe.user_data,
            status: RING_EBUFFER_TOO_SMALL,
            aux: needed_out_bytes as u32,
        });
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
        return Ok(GuestCqe {
            user_data: sqe.user_data,
            status: RING_EFAULT,
            aux: 0,
        });
    }

    Ok(GuestCqe {
        user_data: sqe.user_data,
        status: RING_OK,
        aux: results.len() as u32,
    })
}

fn install_bg_tierup_results(
    dynamic_code: &Mutex<DomainDynamicCodeState>,
    mut upgrade: impl FnMut(crate::runtime::InstanceId, Arc<CompiledModule>) -> Result<(), LinkError>,
) {
    let mailbox = Arc::clone(&lock_unpoisoned(dynamic_code).bg_mailbox);
    let results = mailbox.take_ready();
    for res in results {
        let mod_id = res.mod_id;
        match res.outcome {
            BgTierUpOutcome::Ineligible => {
                let mut dc = lock_unpoisoned(dynamic_code);
                if let Some(entry) = dc.modules.get_mut(&mod_id)
                    && entry.opt_state == DynamicOptState::Optimizing
                {
                    entry.opt_state = DynamicOptState::Ineligible;
                }
            }
            BgTierUpOutcome::Failed => {
                let mut dc = lock_unpoisoned(dynamic_code);
                if let Some(entry) = dc.modules.get_mut(&mod_id)
                    && entry.opt_state == DynamicOptState::Optimizing
                {
                    entry.opt_state = DynamicOptState::Unoptimized;
                }
            }
            BgTierUpOutcome::Compiled {
                module: opt_compiled,
                elapsed_ns,
                x64_code_bytes,
                mapped_bytes,
            } => {
                let instances = {
                    let mut dc = lock_unpoisoned(dynamic_code);
                    if dc
                        .total_code_bytes
                        .load(Ordering::Acquire)
                        .checked_add(mapped_bytes)
                        .is_none_or(|n| n > dc.max_code_bytes)
                    {
                        if let Some(entry) = dc.modules.get_mut(&mod_id)
                            && entry.opt_state == DynamicOptState::Optimizing
                        {
                            entry.opt_state = DynamicOptState::Unoptimized;
                        }
                        continue;
                    }
                    let Some(entry) = dc.modules.get(&mod_id) else {
                        continue;
                    };
                    if entry.opt_state != DynamicOptState::Optimizing {
                        continue;
                    }
                    entry.instances.clone()
                };

                let mut failed = false;
                for inst_id in instances {
                    if upgrade(inst_id, Arc::clone(&opt_compiled)).is_err() {
                        failed = true;
                        break;
                    }
                }
                if failed {
                    let mut dc = lock_unpoisoned(dynamic_code);
                    if let Some(entry) = dc.modules.get_mut(&mod_id)
                        && entry.opt_state == DynamicOptState::Optimizing
                    {
                        entry.opt_state = DynamicOptState::Unoptimized;
                    }
                    continue;
                }

                let mut dc = lock_unpoisoned(dynamic_code);
                let Some(entry_state) = dc.modules.get(&mod_id).map(|e| e.opt_state) else {
                    continue;
                };
                if entry_state != DynamicOptState::Optimizing {
                    continue;
                }
                if !try_reserve_code_bytes(&dc.total_code_bytes, dc.max_code_bytes, mapped_bytes) {
                    if let Some(entry) = dc.modules.get_mut(&mod_id) {
                        entry.opt_state = DynamicOptState::Unoptimized;
                    }
                    continue;
                }
                if let Some(entry) = dc.modules.get_mut(&mod_id) {
                    entry.compiled = opt_compiled;
                    entry.opt_state = DynamicOptState::Optimized;
                }
                dc.total_x64_bytes = dc.total_x64_bytes.saturating_add(x64_code_bytes);
                dc.compile_ns = dc.compile_ns.saturating_add(elapsed_ns);
                dc.bg_compiles = dc.bg_compiles.saturating_add(1);
                if debug_tierup() {
                    eprintln!(
                        "shoken[tierup]: installed bg Tier-2 mod_id={mod_id} x64={x64_code_bytes}B time={:.2}ms",
                        elapsed_ns as f64 / 1e6
                    );
                }
            }
        }
    }
}

pub(super) fn drain_bg_tierup_on_store(
    store: &mut crate::runtime::Store,
    dynamic_code: &Mutex<DomainDynamicCodeState>,
) {
    install_bg_tierup_results(dynamic_code, |inst_id, m| {
        store.upgrade_instance_code(inst_id, m)
    });
}

pub(super) fn drain_bg_tierup_with_caller(
    caller: &mut HostCaller<'_>,
    dynamic_code: &Mutex<DomainDynamicCodeState>,
) {
    install_bg_tierup_results(dynamic_code, |inst_id, m| {
        caller.upgrade_instance_code(inst_id, m)
    });
}

pub(super) fn handle_guest_wasm_ctl_optimize_async(
    caller: &mut HostCaller<'_>,
    dynamic_code: &Arc<Mutex<DomainDynamicCodeState>>,
    sqe: &GuestSqe,
) -> Result<GuestCqe, Trap> {
    drain_bg_tierup_with_caller(caller, dynamic_code);

    let mod_id = sqe.handle;
    let (compiled, max_module_bytes, remaining_code_bytes, code_cache, wasm_hash, mailbox) = {
        let mut dc = lock_unpoisoned(dynamic_code);
        let Some(entry) = dc.modules.get_mut(&mod_id) else {
            return Ok(GuestCqe::err(sqe.user_data, RING_ENOENT));
        };
        match entry.opt_state {
            DynamicOptState::Optimized => return Ok(GuestCqe::ok(sqe.user_data, 1)),
            DynamicOptState::Optimizing => return Ok(GuestCqe::ok(sqe.user_data, 2)),
            DynamicOptState::Ineligible => return Ok(GuestCqe::ok(sqe.user_data, 0)),
            DynamicOptState::Unoptimized => {
                // If OSR already auto-upgraded every live instance of `mod_id`
                // to Cranelift Tier-2, update `entry.compiled` too so future
                // instantiations start on Tier-2 without compiling twice.
                if !entry.instances.is_empty()
                    && entry
                        .instances
                        .iter()
                        .all(|&inst_id| caller.instance_is_optimized(inst_id))
                    && let Some(opt_mod) = caller.instance_compiled(entry.instances[0])
                {
                    entry.compiled = opt_mod;
                    entry.opt_state = DynamicOptState::Optimized;
                    return Ok(GuestCqe::ok(sqe.user_data, 1));
                }
            }
        }
        let compiled = Arc::clone(&entry.compiled);
        let wasm_hash = entry.wasm_hash;
        let used = dc.total_code_bytes.load(Ordering::Acquire);
        let rem = dc.max_code_bytes.saturating_sub(used);
        if rem == 0 {
            return Ok(GuestCqe::err(sqe.user_data, RING_ELIMIT));
        }
        (
            compiled,
            dc.max_module_bytes,
            rem,
            dc.code_cache.clone(),
            wasm_hash,
            Arc::clone(&dc.bg_mailbox),
        )
    };

    let Some(validated_ref) = compiled.validated() else {
        return Ok(GuestCqe::ok(sqe.user_data, 0));
    };
    if !can_compile_with_cranelift(validated_ref) {
        if let Some(entry) = lock_unpoisoned(dynamic_code).modules.get_mut(&mod_id)
            && entry.opt_state == DynamicOptState::Unoptimized
        {
            entry.opt_state = DynamicOptState::Ineligible;
        }
        return Ok(GuestCqe::ok(sqe.user_data, 0));
    }

    let fuel_units = (validated_ref.module().codes.len() as u64)
        .max(1)
        .saturating_mul(8);
    caller.consume_fuel(fuel_units)?;

    if !mailbox.try_reserve_slot() {
        return Ok(GuestCqe::ok(sqe.user_data, 3));
    }
    let validated = validated_ref.clone();

    {
        let mut dc = lock_unpoisoned(dynamic_code);
        let Some(entry) = dc.modules.get_mut(&mod_id) else {
            mailbox.cancel_slot();
            return Ok(GuestCqe::err(sqe.user_data, RING_ENOENT));
        };
        match entry.opt_state {
            DynamicOptState::Optimized => {
                mailbox.cancel_slot();
                return Ok(GuestCqe::ok(sqe.user_data, 1));
            }
            DynamicOptState::Optimizing => {
                mailbox.cancel_slot();
                return Ok(GuestCqe::ok(sqe.user_data, 2));
            }
            DynamicOptState::Ineligible => {
                mailbox.cancel_slot();
                return Ok(GuestCqe::ok(sqe.user_data, 0));
            }
            DynamicOptState::Unoptimized => {
                entry.opt_state = DynamicOptState::Optimizing;
            }
        }
    }

    let compile_cfg = CompileConfig {
        decode: DecodeConfig {
            max_module_bytes,
            ..DecodeConfig::default()
        },
        max_code_bytes: remaining_code_bytes,
        ..CompileConfig::default()
    };
    let mailbox_for_worker = Arc::clone(&mailbox);
    let submitted = submit_bg_compile(move || {
        if mailbox_for_worker.cancelled.load(Ordering::Acquire) {
            mailbox_for_worker.cancel_slot();
            return;
        }
        let t0 = Instant::now();
        let compile_res = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            CompiledModule::compile_cranelift_only_with_cache(
                validated,
                compile_cfg,
                code_cache.as_deref(),
                wasm_hash,
            )
        }));
        let outcome = match compile_res {
            Ok(Ok(Some(m))) => {
                let elapsed_ns = t0.elapsed().as_nanos().min(u64::MAX as u128) as u64;
                let x64_code_bytes = m.code_len() as u64;
                let arena = m.arena();
                let mapped_bytes = arena
                    .end()
                    .saturating_sub(arena.base() as usize)
                    .max(DYNAMIC_CODE_PAGE_BYTES);
                BgTierUpOutcome::Compiled {
                    module: m,
                    elapsed_ns,
                    x64_code_bytes,
                    mapped_bytes,
                }
            }
            Ok(Ok(None)) => BgTierUpOutcome::Ineligible,
            Ok(Err(_)) | Err(_) => BgTierUpOutcome::Failed,
        };
        mailbox_for_worker.push_result(BgTierUpResult { mod_id, outcome });
    });

    if !submitted {
        mailbox.cancel_slot();
        if let Some(entry) = lock_unpoisoned(dynamic_code).modules.get_mut(&mod_id)
            && entry.opt_state == DynamicOptState::Optimizing
        {
            entry.opt_state = DynamicOptState::Unoptimized;
        }
        return Ok(GuestCqe::ok(sqe.user_data, 3));
    }

    if debug_tierup() {
        eprintln!("shoken[tierup]: queued bg Tier-2 mod_id={mod_id}");
    }
    Ok(GuestCqe::ok(sqe.user_data, 2))
}

pub(super) fn handle_guest_wasm_ctl_optimize(
    caller: &mut HostCaller<'_>,
    dynamic_code: &Arc<Mutex<DomainDynamicCodeState>>,
    sqe: &GuestSqe,
) -> Result<GuestCqe, Trap> {
    // Drain any already-finished background Tier-2 results first; if `mod_id`
    // is still `Optimizing` on the low-priority background queue, compile it
    // directly on the high-priority sync compiler queue rather than stalling
    // this kernel worker behind other domains' background jobs.
    drain_bg_tierup_with_caller(caller, dynamic_code);

    let mod_id = sqe.handle;
    let (compiled, max_module_bytes, remaining_code_bytes, code_cache, wasm_hash) = {
        let mut dc = lock_unpoisoned(dynamic_code);
        let Some(entry) = dc.modules.get_mut(&mod_id) else {
            return Ok(GuestCqe::err(sqe.user_data, RING_ENOENT));
        };
        match entry.opt_state {
            DynamicOptState::Optimized => return Ok(GuestCqe::ok(sqe.user_data, 1)),
            DynamicOptState::Ineligible => return Ok(GuestCqe::ok(sqe.user_data, 0)),
            DynamicOptState::Optimizing | DynamicOptState::Unoptimized => {
                if !entry.instances.is_empty()
                    && entry
                        .instances
                        .iter()
                        .all(|&inst_id| caller.instance_is_optimized(inst_id))
                    && let Some(opt_mod) = caller.instance_compiled(entry.instances[0])
                {
                    entry.compiled = opt_mod;
                    entry.opt_state = DynamicOptState::Optimized;
                    return Ok(GuestCqe::ok(sqe.user_data, 1));
                }
                let compiled = Arc::clone(&entry.compiled);
                let wasm_hash = entry.wasm_hash;
                let used = dc.total_code_bytes.load(Ordering::Acquire);
                let rem = dc.max_code_bytes.saturating_sub(used);
                if rem == 0 {
                    return Ok(GuestCqe::err(sqe.user_data, RING_ELIMIT));
                }
                (
                    compiled,
                    dc.max_module_bytes,
                    rem,
                    dc.code_cache.clone(),
                    wasm_hash,
                )
            }
        }
    };

    let Some(validated) = compiled.validated().cloned() else {
        return Ok(GuestCqe::ok(sqe.user_data, 0));
    };

    let fuel_units = (validated.module().codes.len() as u64)
        .max(1)
        .saturating_mul(8);
    caller.consume_fuel(fuel_units)?;

    let t0 = Instant::now();
    let compile_cfg = CompileConfig {
        decode: DecodeConfig {
            max_module_bytes,
            ..DecodeConfig::default()
        },
        max_code_bytes: remaining_code_bytes,
        ..CompileConfig::default()
    };
    let opt_compiled = match run_on_compiler_stack(move || {
        CompiledModule::compile_cranelift_only_with_cache(
            validated,
            compile_cfg,
            code_cache.as_deref(),
            wasm_hash,
        )
    }) {
        Ok(Some(m)) => m,
        Ok(None) => {
            if let Some(entry) = lock_unpoisoned(dynamic_code).modules.get_mut(&mod_id) {
                entry.opt_state = DynamicOptState::Ineligible;
            }
            return Ok(GuestCqe::ok(sqe.user_data, 0));
        }
        Err(CompileError::LimitExceeded(_)) => {
            return Ok(GuestCqe::err(sqe.user_data, RING_ELIMIT));
        }
        Err(_) => {
            return Ok(GuestCqe::err(sqe.user_data, RING_EINVAL));
        }
    };

    let compile_elapsed_ns = t0.elapsed().as_nanos().min(u64::MAX as u128) as u64;
    let x64_code_bytes = opt_compiled.code_len() as u64;
    let arena = opt_compiled.arena();
    let mapped_bytes = arena
        .end()
        .saturating_sub(arena.base() as usize)
        .max(DYNAMIC_CODE_PAGE_BYTES);

    // Snapshot live instances under lock and perform `upgrade_instance_code`
    // BEFORE mutating `entry.compiled`/`opt_state`/`total_code_bytes` so a
    // failed upgrade leaves dynamic-code metadata untouched.
    let instances = {
        let dc = lock_unpoisoned(dynamic_code);
        if dc
            .total_code_bytes
            .load(Ordering::Acquire)
            .checked_add(mapped_bytes)
            .is_none_or(|n| n > dc.max_code_bytes)
        {
            return Ok(GuestCqe::err(sqe.user_data, RING_ELIMIT));
        }
        let Some(entry) = dc.modules.get(&mod_id) else {
            return Ok(GuestCqe::err(sqe.user_data, RING_ENOENT));
        };
        match entry.opt_state {
            DynamicOptState::Optimized => return Ok(GuestCqe::ok(sqe.user_data, 1)),
            DynamicOptState::Ineligible => return Ok(GuestCqe::ok(sqe.user_data, 0)),
            DynamicOptState::Optimizing | DynamicOptState::Unoptimized => {}
        }
        entry.instances.clone()
    };

    for inst_id in instances {
        if caller
            .upgrade_instance_code(inst_id, Arc::clone(&opt_compiled))
            .is_err()
        {
            return Ok(GuestCqe::err(sqe.user_data, RING_EINVAL));
        }
    }

    {
        let mut dc = lock_unpoisoned(dynamic_code);
        let Some(entry_state) = dc.modules.get(&mod_id).map(|e| e.opt_state) else {
            return Ok(GuestCqe::err(sqe.user_data, RING_ENOENT));
        };
        if entry_state == DynamicOptState::Optimized {
            return Ok(GuestCqe::ok(sqe.user_data, 1));
        }
        if !try_reserve_code_bytes(&dc.total_code_bytes, dc.max_code_bytes, mapped_bytes) {
            return Ok(GuestCqe::err(sqe.user_data, RING_ELIMIT));
        }
        if let Some(entry) = dc.modules.get_mut(&mod_id) {
            entry.compiled = opt_compiled;
            entry.opt_state = DynamicOptState::Optimized;
        }
        dc.total_x64_bytes = dc.total_x64_bytes.saturating_add(x64_code_bytes);
        dc.compile_ns = dc.compile_ns.saturating_add(compile_elapsed_ns);
    }

    Ok(GuestCqe::ok(sqe.user_data, 1))
}

pub(super) fn handle_guest_wasm_ctl_load_precompiled(
    caller: &mut HostCaller<'_>,
    dynamic_code: &Arc<Mutex<DomainDynamicCodeState>>,
    sqe: &GuestSqe,
) -> Result<GuestCqe, Trap> {
    let bundle_id = sqe.handle;
    let (precompiled, meta) = {
        let dc = lock_unpoisoned(dynamic_code);
        let Some((m, meta)) = dc.precompiled.get(&bundle_id) else {
            return Ok(GuestCqe::err(sqe.user_data, RING_ENOENT));
        };
        if dc.modules.len() >= dc.max_modules {
            return Ok(GuestCqe::err(sqe.user_data, RING_ELIMIT));
        }
        (m.clone(), *meta)
    };

    let Ok(meta_len_u32) = u32::try_from(meta.len()) else {
        return Ok(GuestCqe::err(sqe.user_data, RING_ELIMIT));
    };
    if (sqe.len as usize) < meta.len() {
        return Ok(GuestCqe::new(
            sqe.user_data,
            RING_EBUFFER_TOO_SMALL,
            meta_len_u32,
        ));
    }
    if !meta.is_empty() && !validate_guest_range(caller, sqe.ptr, meta.len()) {
        return Ok(GuestCqe::err(sqe.user_data, RING_EFAULT));
    }

    let fuel_units = 16u64.saturating_add(meta.len().div_ceil(FUEL_BYTES_PER_UNIT) as u64);
    caller.consume_fuel(fuel_units)?;

    // Resolve lazy AOT bundle outside the mutex AFTER bounds & fuel checks pass.
    let compiled = precompiled.resolve();

    if !meta.is_empty() && caller.write_bytes(sqe.ptr, meta).is_err() {
        return Ok(GuestCqe::err(sqe.user_data, RING_EFAULT));
    }

    let mut dc = lock_unpoisoned(dynamic_code);
    if dc.modules.len() >= dc.max_modules {
        return Ok(GuestCqe::err(sqe.user_data, RING_ELIMIT));
    }
    let id = dc.next_id;
    let Some(next) = id.checked_add(1) else {
        return Ok(GuestCqe::err(sqe.user_data, RING_ELIMIT));
    };
    dc.next_id = next;
    dc.modules.insert(
        id,
        DynamicModuleEntry {
            compiled,
            allocated_slots: Vec::new(),
            instances: Vec::new(),
            opt_state: DynamicOptState::Optimized,
            wasm_hash: None,
        },
    );
    Ok(GuestCqe::ok(sqe.user_data, id))
}
