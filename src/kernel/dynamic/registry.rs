//! Dynamic WebAssembly module lifecycle: compilation, caller-linked and
//! explicit-import instantiation, precompiled AOT loading, unload, and table
//! slot recycling.

use std::sync::{Arc, Mutex};
use std::time::Instant;

use sho_abi::session::{GUEST_EXPORT_ALLOC, GUEST_EXPORT_FREE, GUEST_EXPORT_IMPORT_CALLBACK};

use super::DomainDynamicCodeState;
use super::call::{decode_wire_val, encode_wire_val};
use crate::binary::{DecodeConfig, ImportDesc};
use crate::compile::{CompileConfig, CompileError, CompiledModule};
use crate::cranelift::run_on_compiler_stack;
use crate::ipc::{CapTable, lock_unpoisoned};
use crate::kernel::ring::validate_guest_range;
use crate::kernel::{
    GuestCqe, GuestSqe, MODULE_COMPILE_OPTIMIZE, MODULE_INSTANTIATE_NO_ENV, RING_EBUFFER_TOO_SMALL,
    RING_EFAULT, RING_EINVAL, RING_ELIMIT, RING_ENOENT, RING_EPERM, RING_ETRAP,
};
use crate::runtime::{
    DynamicExportItem, ExternVal, FUEL_BYTES_PER_UNIT, FuncHandle, HostCallback, HostCaller,
    HostError, Imports, InstanceId, LinkError, Val, mapped_code_bytes,
};
use crate::trap::{Trap, TrapCode};

pub(in crate::kernel) fn handle_guest_module_compile(
    caller: &mut HostCaller<'_>,
    caps: &Mutex<CapTable>,
    dynamic_code: &Mutex<DomainDynamicCodeState>,
    sqe: &GuestSqe,
) -> Result<GuestCqe, Trap> {
    if !lock_unpoisoned(caps).allows_code_load() {
        return Ok(GuestCqe::err(sqe.user_data, RING_EPERM));
    }
    let byte_len = sqe.len as usize;
    if byte_len == 0 {
        return Ok(GuestCqe::err(sqe.user_data, RING_EINVAL));
    }
    let max_module_bytes = {
        let dc = lock_unpoisoned(dynamic_code);
        if dc.registry.len() >= dc.quotas.max_modules {
            return Ok(GuestCqe::err(sqe.user_data, RING_ELIMIT));
        }
        if byte_len > dc.quotas.max_module_bytes {
            return Ok(GuestCqe::err(sqe.user_data, RING_ELIMIT));
        }
        dc.quotas.max_module_bytes
    };
    let remaining_code_bytes = caller.tier_remaining_code_bytes();
    if remaining_code_bytes == 0 {
        return Ok(GuestCqe::err(sqe.user_data, RING_ELIMIT));
    }
    let code_cache = caller.tier_code_cache();

    if !validate_guest_range(caller, sqe.ptr, byte_len) {
        return Ok(GuestCqe::err(sqe.user_data, RING_EFAULT));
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
            return Ok(GuestCqe::err(sqe.user_data, RING_ELIMIT));
        }
        Err(_) => {
            return Ok(GuestCqe::err(sqe.user_data, RING_EINVAL));
        }
    };
    let compile_elapsed_ns = t0.elapsed().as_nanos().min(u64::MAX as u128) as u64;
    let x64_code_bytes = compiled.code_len() as u64;
    // Charge full mapped W^X page bytes (at least 1 Linux page = 4 KiB) so
    // empty/tiny modules cannot bypass cumulative code quotas or exhaust VMAs.
    let mapped_bytes = mapped_code_bytes(compiled.arena());

    let id = {
        let mut dc = lock_unpoisoned(dynamic_code);
        if dc.registry.len() >= dc.quotas.max_modules {
            return Ok(GuestCqe::err(sqe.user_data, RING_ELIMIT));
        }
        if !caller.tier_try_reserve_code_bytes(mapped_bytes) {
            return Ok(GuestCqe::err(sqe.user_data, RING_ELIMIT));
        }
        let max_modules = dc.quotas.max_modules;
        let id = match dc.registry.register_new(max_modules) {
            Ok(id) => id,
            Err(st) => return Ok(GuestCqe::err(sqe.user_data, st)),
        };
        dc.stats.compile_count = dc.stats.compile_count.saturating_add(1);
        dc.stats.total_wasm_bytes = dc.stats.total_wasm_bytes.saturating_add(byte_len as u64);
        dc.stats.total_x64_bytes = dc.stats.total_x64_bytes.saturating_add(x64_code_bytes);
        dc.stats.compile_ns = dc.stats.compile_ns.saturating_add(compile_elapsed_ns);
        id
    };
    caller.tier_register_module(id, compiled, wasm_hash, false);
    Ok(GuestCqe::ok(sqe.user_data, id))
}

/// Clears `pairs` from the caller's dynamic funcref table(s), scrubs any matching
/// entries from `funcref_cache`, returns the slots to `free_slots`, and bumps
/// `unload_epoch` so in-flight re-entrant snapshots are invalidated.
pub(super) fn recycle_dynamic_table_slots(
    caller: &mut HostCaller<'_>,
    dynamic_code: &Mutex<DomainDynamicCodeState>,
    pairs: &[(u32, u32)],
) {
    if pairs.is_empty() {
        return;
    }
    let mut cache = lock_unpoisoned(dynamic_code).slots.take_cache();
    caller.clear_dynamic_table_slots(pairs, &mut cache);
    lock_unpoisoned(dynamic_code)
        .slots
        .finish_recycle(pairs, cache);
}

pub(in crate::kernel) fn handle_guest_module_instantiate(
    caller: &mut HostCaller<'_>,
    caps: &Mutex<CapTable>,
    dynamic_code: &Mutex<DomainDynamicCodeState>,
    sqe: &GuestSqe,
) -> Result<GuestCqe, Trap> {
    if !lock_unpoisoned(caps).allows_code_load() {
        return Ok(GuestCqe::err(sqe.user_data, RING_EPERM));
    }
    let mod_id = sqe.handle;
    let Some(compiled) = caller.tier_module_compiled(mod_id) else {
        return Ok(GuestCqe::err(sqe.user_data, RING_ENOENT));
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
    let (mut free_slots, mut funcref_cache, start_epoch) = {
        let mut dc = lock_unpoisoned(dynamic_code);
        if !dc.quotas.try_reserve_instance(footprint_bytes) {
            return Ok(GuestCqe::err(sqe.user_data, RING_ELIMIT));
        }
        dc.slots.take_scratch()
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
        dc.slots
            .return_scratch(free_slots, funcref_cache, start_epoch);
        if inst_res.is_ok() {
            dc.stats.instantiate_count = dc.stats.instantiate_count.saturating_add(1);
            dc.stats.instantiate_ns = dc.stats.instantiate_ns.saturating_add(inst_elapsed_ns);
        } else {
            dc.quotas.rollback_instance(footprint_bytes);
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

    let still_loaded = {
        let mut dc = lock_unpoisoned(dynamic_code);
        if let Some(entry) = dc.registry.get_mut(mod_id) {
            if let Some(table_addr) = inst.table_addr {
                let pairs: Vec<(u32, u32)> = inst.slots.iter().map(|&s| (table_addr, s)).collect();
                entry.allocated_slots.extend_from_slice(&pairs);
                dc.slots.record_owners(&pairs, mod_id);
            }
            true
        } else {
            false
        }
    };
    if !still_loaded {
        // `start` unloaded its own `mod_id` re-entrantly: clear and recycle
        // the newly registered table slots so they never leak.
        if let Some(table_addr) = inst.table_addr {
            let pairs: Vec<(u32, u32)> = inst.slots.iter().map(|&s| (table_addr, s)).collect();
            recycle_dynamic_table_slots(caller, dynamic_code, &pairs);
        }
        return Ok(GuestCqe::err(sqe.user_data, RING_ENOENT));
    }
    caller.tier_attach_instance(mod_id, inst.instance_id);

    let aux = if out_len == 0 {
        inst.slots.first().copied().unwrap_or(0)
    } else {
        inst.slots.len() as u32
    };
    Ok(GuestCqe::ok(sqe.user_data, aux))
}

pub(in crate::kernel) fn handle_guest_module_unload(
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
        let Some(entry) = dc.registry.get(sqe.handle) else {
            return Ok(GuestCqe::err(sqe.user_data, RING_ENOENT));
        };
        entry.allocated_slots.len()
    };
    caller.consume_fuel((slot_count.div_ceil(16).max(1)) as u64)?;
    let t0 = Instant::now();
    let Some(entry) = lock_unpoisoned(dynamic_code).registry.remove(sqe.handle) else {
        return Ok(GuestCqe::err(sqe.user_data, RING_ENOENT));
    };
    caller.tier_unregister_module(sqe.handle);
    recycle_dynamic_table_slots(caller, dynamic_code, &entry.allocated_slots);
    let unload_elapsed_ns = t0.elapsed().as_nanos().min(u64::MAX as u128) as u64;
    {
        let mut dc = lock_unpoisoned(dynamic_code);
        dc.stats.unload_count = dc.stats.unload_count.saturating_add(1);
        dc.stats.unload_ns = dc.stats.unload_ns.saturating_add(unload_elapsed_ns);
    }
    Ok(GuestCqe::ok(sqe.user_data, 0))
}

fn build_js_import_callback(
    dynamic_code: &Arc<Mutex<DomainDynamicCodeState>>,
    js_inst_id: InstanceId,
    alloc_addr: u32,
    tramp_addr: u32,
    free_addr: u32,
    cb_id: u32,
    result_count: usize,
) -> HostCallback {
    let dc_arc = Arc::clone(dynamic_code);
    Arc::new(move |inner_caller, args, rets| {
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
        let alloc_res =
            match inner_caller.call_func_by_addr(alloc_addr, &[Val::I32(wire_len as i32)]) {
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
    })
}

fn parse_explicit_imports(
    caller: &mut HostCaller<'_>,
    dynamic_code: &Arc<Mutex<DomainDynamicCodeState>>,
    compiled: &CompiledModule,
    req_bytes: &[u8],
) -> Result<Imports, i32> {
    let mut pos = 0usize;
    let read_u32 = |p: &mut usize| -> Result<u32, i32> {
        let end = p.checked_add(4).ok_or(RING_EINVAL)?;
        let slice = req_bytes.get(*p..end).ok_or(RING_EINVAL)?;
        *p = end;
        Ok(u32::from_le_bytes(slice.try_into().unwrap()))
    };
    let num_imports = match read_u32(&mut pos) {
        Ok(n) if n <= 4096 => n as usize,
        _ => return Err(RING_EINVAL),
    };
    let js_inst_id = caller.caller_instance().ok_or(RING_EINVAL)?;
    let alloc_fn = caller.resolve_instance_export_func(js_inst_id, GUEST_EXPORT_ALLOC);
    let import_fn = caller.resolve_instance_export_func(js_inst_id, GUEST_EXPORT_IMPORT_CALLBACK);
    let free_fn = caller.resolve_instance_export_func(js_inst_id, GUEST_EXPORT_FREE);

    let declared_imports_len = compiled.validated().map_or(0, |v| v.module().imports.len());
    if num_imports != declared_imports_len {
        return Err(RING_EINVAL);
    }

    let mut imports = Imports::new();
    for imp_idx in 0..num_imports {
        let mod_len = read_u32(&mut pos)? as usize;
        let mod_end = pos.checked_add(mod_len).ok_or(RING_EINVAL)?;
        let mod_str = req_bytes
            .get(pos..mod_end)
            .and_then(|b| std::str::from_utf8(b).ok())
            .ok_or(RING_EINVAL)?;
        pos = mod_end;

        let name_len = read_u32(&mut pos)? as usize;
        let name_end = pos.checked_add(name_len).ok_or(RING_EINVAL)?;
        let name_str = req_bytes
            .get(pos..name_end)
            .and_then(|b| std::str::from_utf8(b).ok())
            .ok_or(RING_EINVAL)?;
        pos = name_end;

        let kind = req_bytes.get(pos).copied().ok_or(RING_EINVAL)?;
        pos = pos
            .checked_add(4)
            .filter(|&p| p <= req_bytes.len())
            .ok_or(RING_EINVAL)?;
        let val_u32 = read_u32(&mut pos)?;

        // Verify the positional binding matches the declared import's `(module, name)`.
        let declared_imp = compiled
            .validated()
            .and_then(|v| v.module().imports.get(imp_idx))
            .ok_or(RING_EINVAL)?;
        if declared_imp.module != mod_str || declared_imp.name != name_str {
            return Err(RING_EINVAL);
        }

        match kind {
            0 => {
                let func_addr = caller
                    .resolve_caller_funcref_slot(val_u32)
                    .ok_or(RING_EINVAL)?;
                imports.push_positional_extern(ExternVal::Func(FuncHandle {
                    store_id: js_inst_id.store_id,
                    id: func_addr,
                }));
            }
            1 => {
                let (Some(alloc_addr), Some(tramp_addr), Some(free_addr)) =
                    (alloc_fn, import_fn, free_fn)
                else {
                    return Err(RING_EINVAL);
                };
                let func_ty = compiled
                    .validated()
                    .and_then(|v| {
                        let m = v.module();
                        let imp = m.imports.get(imp_idx)?;
                        let ImportDesc::Func(tidx) = imp.desc else {
                            return None;
                        };
                        m.func_type(tidx).cloned()
                    })
                    .ok_or(RING_EINVAL)?;
                let cb = build_js_import_callback(
                    dynamic_code,
                    js_inst_id,
                    alloc_addr,
                    tramp_addr,
                    free_addr,
                    val_u32,
                    func_ty.results.len(),
                );
                let fh = caller
                    .register_dynamic_host_func(func_ty, cb)
                    .map_err(|_| RING_EINVAL)?;
                imports.push_positional_extern(ExternVal::Func(fh));
            }
            2 => {
                let mh = *lock_unpoisoned(dynamic_code)
                    .resources
                    .memories
                    .get(&val_u32)
                    .ok_or(RING_ENOENT)?;
                imports.push_positional_extern(ExternVal::Memory(mh));
            }
            3 => {
                let th = *lock_unpoisoned(dynamic_code)
                    .resources
                    .tables
                    .get(&val_u32)
                    .ok_or(RING_ENOENT)?;
                imports.push_positional_extern(ExternVal::Table(th));
            }
            4 => {
                let gh = *lock_unpoisoned(dynamic_code)
                    .resources
                    .globals
                    .get(&val_u32)
                    .ok_or(RING_ENOENT)?;
                imports.push_positional_extern(ExternVal::Global(gh));
            }
            _ => return Err(RING_EINVAL),
        }
    }
    Ok(imports)
}

pub(super) fn handle_guest_wasm_ctl_instantiate(
    caller: &mut HostCaller<'_>,
    dynamic_code: &Arc<Mutex<DomainDynamicCodeState>>,
    sqe: &GuestSqe,
) -> Result<GuestCqe, Trap> {
    let err = |status: i32, aux: u32| Ok(GuestCqe::new(sqe.user_data, status, aux));
    let mod_id = sqe.handle;
    let req_len = sqe.arg as usize;
    let buf_len = sqe.len as usize;
    if req_len < 4 || req_len > buf_len || req_len > 4 * 1024 * 1024 {
        return err(RING_EINVAL, 0);
    }
    if !validate_guest_range(caller, sqe.ptr, buf_len) {
        return err(RING_EFAULT, 0);
    }

    let Some(compiled) = caller.tier_module_compiled(mod_id) else {
        return err(RING_ENOENT, 0);
    };
    let footprint_bytes = compiled.instantiation_footprint_bytes();
    let num_exports = compiled.export_count();
    let res_exports = compiled.resource_export_count();

    let out_needed = 4usize.saturating_add(num_exports.saturating_mul(8));
    if buf_len < out_needed {
        return err(RING_EBUFFER_TOO_SMALL, out_needed as u32);
    }

    let req_bytes = match caller.read_bytes(sqe.ptr, req_len) {
        Ok(b) => b,
        Err(_) => return err(RING_EFAULT, 0),
    };
    let imports = match parse_explicit_imports(caller, dynamic_code, &compiled, &req_bytes) {
        Ok(imps) => imps,
        Err(st) => return err(st, 0),
    };

    let inst_fuel = 16u64
        .saturating_add(num_exports as u64)
        .saturating_add(footprint_bytes.div_ceil(FUEL_BYTES_PER_UNIT) as u64);
    caller.consume_fuel(inst_fuel)?;

    let (mut free_slots, mut funcref_cache, start_epoch) = {
        let mut dc = lock_unpoisoned(dynamic_code);
        let max_inst = dc.quotas.max_instances;
        if !dc.resources.can_allocate(res_exports, max_inst)
            || !dc.quotas.try_reserve_instance(footprint_bytes)
        {
            return err(RING_ELIMIT, 0);
        }
        dc.slots.take_scratch()
    };
    let inst_res = caller.instantiate_with_explicit_imports(
        compiled,
        &imports,
        &mut free_slots,
        &mut funcref_cache,
    );
    {
        let mut dc = lock_unpoisoned(dynamic_code);
        dc.slots
            .return_scratch(free_slots, funcref_cache, start_epoch);
        if inst_res.is_ok() {
            dc.stats.instantiate_count = dc.stats.instantiate_count.saturating_add(1);
        } else {
            dc.quotas.rollback_instance(footprint_bytes);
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
        if !dc.registry.contains(mod_id) {
            register_err = Some(RING_ENOENT);
        } else {
            let max_inst = dc.quotas.max_instances;
            for item in inst.exports {
                match item {
                    DynamicExportItem::FuncSlot(slot) => {
                        out.extend_from_slice(&[0u8, 0, 0, 0]);
                        out.extend_from_slice(&slot.to_le_bytes());
                    }
                    DynamicExportItem::Memory(mh) => {
                        match dc.resources.intern_memory(mh, max_inst) {
                            Ok((id, inserted)) => {
                                if inserted {
                                    added_mems.push(id);
                                }
                                out.extend_from_slice(&[1u8, 0, 0, 0]);
                                out.extend_from_slice(&id.to_le_bytes());
                            }
                            Err(st) => {
                                register_err = Some(st);
                                break;
                            }
                        }
                    }
                    DynamicExportItem::Table(th) => match dc.resources.intern_table(th, max_inst) {
                        Ok((id, inserted)) => {
                            if inserted {
                                added_tables.push(id);
                            }
                            out.extend_from_slice(&[2u8, 0, 0, 0]);
                            out.extend_from_slice(&id.to_le_bytes());
                        }
                        Err(st) => {
                            register_err = Some(st);
                            break;
                        }
                    },
                    DynamicExportItem::Global(gh) => {
                        match dc.resources.intern_global(gh, max_inst) {
                            Ok((id, inserted)) => {
                                if inserted {
                                    added_globals.push(id);
                                }
                                out.extend_from_slice(&[3u8, 0, 0, 0]);
                                out.extend_from_slice(&id.to_le_bytes());
                            }
                            Err(st) => {
                                register_err = Some(st);
                                break;
                            }
                        }
                    }
                    DynamicExportItem::Unsupported => {
                        out.extend_from_slice(&[0xFFu8, 0, 0, 0]);
                        out.extend_from_slice(&0u32.to_le_bytes());
                    }
                }
            }
            if register_err.is_none() && caller.write_bytes(sqe.ptr, &out).is_err() {
                register_err = Some(RING_EFAULT);
            }
            if register_err.is_none() {
                let entry = dc.registry.get_mut(mod_id).expect("checked above");
                entry.allocated_slots.extend_from_slice(&allocated_pairs);
                dc.slots.record_owners(&allocated_pairs, mod_id);
            } else {
                // Roll back newly registered export handles. Do NOT refund
                // `total_instances`/`total_instance_bytes` because `Store` has
                // already committed the `InstanceState` (preventing quota bypass
                // via repeated failing export registrations).
                for id in added_mems {
                    dc.resources.memories.remove(&id);
                }
                for id in added_tables {
                    dc.resources.tables.remove(&id);
                }
                for id in added_globals {
                    dc.resources.globals.remove(&id);
                }
            }
        }
    }
    if let Some(status) = register_err {
        recycle_dynamic_table_slots(caller, dynamic_code, &allocated_pairs);
        return err(status, 0);
    }
    caller.tier_attach_instance(mod_id, inst.instance_id);
    Ok(GuestCqe::ok(sqe.user_data, out.len() as u32))
}

pub(super) fn handle_guest_wasm_ctl_load_precompiled(
    caller: &mut HostCaller<'_>,
    dynamic_code: &Arc<Mutex<DomainDynamicCodeState>>,
    sqe: &GuestSqe,
) -> Result<GuestCqe, Trap> {
    let bundle_id = sqe.handle;
    let (precompiled, meta) = {
        let dc = lock_unpoisoned(dynamic_code);
        let Some((m, meta)) = dc.registry.get_precompiled(bundle_id) else {
            return Ok(GuestCqe::err(sqe.user_data, RING_ENOENT));
        };
        if dc.registry.len() >= dc.quotas.max_modules {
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

    let id = {
        let mut dc = lock_unpoisoned(dynamic_code);
        let max_modules = dc.quotas.max_modules;
        match dc.registry.register_new(max_modules) {
            Ok(id) => id,
            Err(st) => return Ok(GuestCqe::err(sqe.user_data, st)),
        }
    };
    caller.tier_register_module(id, compiled, None, true);
    Ok(GuestCqe::ok(sqe.user_data, id))
}
