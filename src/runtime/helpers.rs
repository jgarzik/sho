use super::abi::{
    EPOCH_CANCELLED, EPOCH_TIER_READY, EPOCH_YIELD, FRAME_OFF_MEM0, FRAME_OFF_VMCTX, FuncKind,
    LoopFuelReturn,
};
use super::store::format_panic_payload;
use super::{
    ExnRef, FUEL_BYTES_PER_UNIT, FUEL_ELEMS_PER_UNIT, HostCaller, NULL_REF, RawVal, ResolvedFunc,
    Store, StoreRuntime, Val, VmCtx,
};
use crate::gc::storage_may_hold_gc_ref;
use crate::trap::{TrapCode, enter_jit_ret_addr, raise_trap, resume_catch};
use crate::types::{CanonStorageType, CanonicalTypeId};
use std::ptr;
use std::sync::Arc;
use std::sync::atomic::Ordering;

// ---------------------------------------------------------------------------
// Extern "C" runtime helpers invoked directly by JIT-compiled code.
//
// SAFETY INVARIANT: Every helper that may call `raise_trap` MUST ensure zero
// owned Rust values (`Vec`, `String`, `Box`, locks) remain live on the stack
// when `raise_trap` is invoked.
// ---------------------------------------------------------------------------

#[inline]
pub(super) unsafe fn trap_now(ctx: *mut VmCtx, code: TrapCode) -> ! {
    // SAFETY: `(*ctx).store_rt` points to the active `StoreRuntime` with a live `TrapFrame`.
    unsafe { raise_trap((*(*ctx).store_rt).trap_frame, code) }
}

/// Runs `body` in a dedicated scope so all owned locals drop before any
/// nonlocal trap unwind via [`trap_now`].
///
/// # Safety
/// `ctx` must point to the active thread's `VmCtx` with a live `TrapFrame`.
#[inline]
pub(super) unsafe fn run_or_trap<T>(
    ctx: *mut VmCtx,
    body: impl FnOnce() -> Result<T, TrapCode>,
) -> T {
    match body() {
        Ok(val) => val,
        // SAFETY: `ctx` is an active JIT call under `TrapFrameGuard`; `trap_now` unwinds to `enter_jit`.
        Err(code) => unsafe { trap_now(ctx, code) },
    }
}

pub(crate) unsafe extern "C" fn rt_trap(ctx: *mut VmCtx, code: u64) -> ! {
    // SAFETY: `ctx` is an active JIT call under `TrapFrameGuard`; `trap_now` unwinds to `enter_jit`.
    unsafe { trap_now(ctx, TrapCode::from_u64(code)) }
}

/// Refills `(*rt).fuel_remaining` from `(*rt).fuel_budget`, invoking the
/// scheduler preemption hook between slices.
///
/// Takes raw `*mut StoreRuntime` so no `&mut StoreRuntime` reference is alive
/// across `hook(hook_ctx)` (which aliases `(*hook_ctx).store_rt`).
pub(super) unsafe fn refill_fuel_slice_rt(
    rt: *mut StoreRuntime,
    hook_ctx: *mut VmCtx,
) -> Result<u64, TrapCode> {
    // SAFETY: Caller guarantees `rt` points to the live `StoreRuntime` on this
    // worker thread and `hook_ctx` (when non-null) is its active `*mut VmCtx`
    // with no overlapping `&mut StoreRuntime` references across `hook`.
    unsafe {
        (*rt).fuel_remaining = 0;
        if (*rt).is_cancelled() {
            return Err(TrapCode::Cancelled);
        }
        if (*rt).fuel_budget == 0 {
            return Err(TrapCode::OutOfFuel);
        }
        if let Some(hook) = (*rt).fuel_yield_hook
            && !hook_ctx.is_null()
        {
            // Yield back to the per-core SMP scheduler so sibling domains run fairly.
            hook(hook_ctx);
        }
        if (*rt).is_cancelled() {
            (*rt).fuel_remaining = 0;
            return Err(TrapCode::Cancelled);
        }
        if (*rt).fuel_budget == 0 {
            (*rt).fuel_remaining = 0;
            return Err(TrapCode::OutOfFuel);
        }
        let slice = (*rt).fuel_slice.clamp(1, i64::MAX as u64);
        let grant = if (*rt).fuel_budget == u64::MAX {
            slice
        } else {
            let g = (*rt).fuel_budget.min(slice);
            (*rt).fuel_budget -= g;
            g
        };
        (*rt).fuel_granted = (*rt).fuel_granted.saturating_add(grant);
        (*rt).fuel_remaining = grant;
        Ok(grant)
    }
}

pub(super) unsafe fn refill_fuel_slice(ctx: *mut VmCtx) -> Result<u64, TrapCode> {
    // SAFETY: `ctx` / `rt` are valid active JIT runtime pointers on the owning worker thread.
    unsafe { refill_fuel_slice_rt((*ctx).store_rt, ctx) }
}

/// Consumes `units` of fuel across one or more preemption slices via raw
/// `*mut StoreRuntime` (never aliasing across `fuel_yield_hook`).
pub(super) unsafe fn consume_fuel_units_rt(
    rt: *mut StoreRuntime,
    hook_ctx: *mut VmCtx,
    mut units: u64,
) -> Result<(), TrapCode> {
    // SAFETY: Caller guarantees `rt` points to the live `StoreRuntime` on this
    // worker thread and `hook_ctx` (when non-null) is its active `*mut VmCtx`.
    unsafe {
        while units > 0 {
            if (*rt).fuel_remaining == 0 {
                refill_fuel_slice_rt(rt, hook_ctx)?;
                continue;
            }
            let take = units.min((*rt).fuel_remaining);
            (*rt).fuel_remaining -= take;
            units -= take;
        }
    }
    Ok(())
}

/// Consumes `units` of fuel across one or more preemption slices.
pub(super) unsafe fn consume_fuel_units(ctx: *mut VmCtx, units: u64) -> Result<(), TrapCode> {
    // SAFETY: `ctx` / `rt` are valid active JIT runtime pointers on the owning worker thread.
    unsafe { consume_fuel_units_rt((*ctx).store_rt, ctx, units) }
}

/// Called when the register fuel counter `r13` underflows from `0` to `-1`.
///
/// Refills one slice from `fuel_budget`, yields to the scheduler if hooked,
/// charges 1 unit for the check that triggered this refill, and returns the
/// remaining slice count in `rax`.
pub(crate) unsafe extern "C" fn rt_fuel_check(ctx: *mut VmCtx) -> u64 {
    // SAFETY: JIT caller guarantees `ctx` is a valid active `*mut VmCtx` under an active `TrapFrameGuard`.
    unsafe {
        run_or_trap(ctx, || {
            let grant = refill_fuel_slice(ctx)?;
            let after = grant - 1;
            let rt = (*ctx).store_rt;
            (*rt).fuel_remaining = after;
            if !(*rt).store.is_null() {
                (*(*rt).store).drain_tier_mailbox();
            }
            Ok(after)
        })
    }
}

/// Called from cold out-of-line epoch-preemption Cranelift stubs when
/// `*store_rt.epoch_interrupt != 0`.
///
/// Handles asynchronous cancellation (`Trap::Cancelled`), background Tier-2
/// installation (`drain_tier_mailbox`), and cooperative scheduler yields without
/// touching exact `fuel_remaining` accounting.
pub(crate) unsafe extern "C" fn rt_epoch_check(ctx: *mut VmCtx) {
    // SAFETY: JIT caller guarantees `ctx` is a valid active `*mut VmCtx` under an active `TrapFrameGuard`.
    unsafe {
        run_or_trap(ctx, || {
            let rt = (*ctx).store_rt;
            let ep_ptr = (*rt).epoch_interrupt;
            let ep_bits = if ep_ptr.is_null() {
                0
            } else {
                (*ep_ptr).fetch_and(!(EPOCH_TIER_READY | EPOCH_YIELD), Ordering::AcqRel)
            };
            if (*rt).is_cancelled() || (ep_bits & EPOCH_CANCELLED) != 0 {
                return Err(TrapCode::Cancelled);
            }
            if (ep_bits & EPOCH_TIER_READY) != 0 && !(*rt).store.is_null() {
                (*(*rt).store).drain_tier_mailbox();
            }
            if (ep_bits & EPOCH_YIELD) != 0 {
                if let Some(hook) = (*rt).fuel_yield_hook {
                    hook(ctx);
                }
                if (*rt).is_cancelled() {
                    return Err(TrapCode::Cancelled);
                }
            }
            Ok(())
        });
    }
}

/// Called from cold out-of-line baseline T1 loop-header stubs when `r13`
/// underflows.
///
/// Refills one fuel slice, drains any completed background Tier-2 modules, and
/// checks whether a targeted Cranelift OSR entry for `(instance_id, site_id)`
/// is ready. If ready, returns `(bridge_fn_ptr, state_ptr)` so the T1 cold stub
/// invokes the OSR bridge directly with no Rust frame in the JIT `rbp` chain.
pub(crate) unsafe extern "C" fn rt_loop_fuel_check(
    ctx: *mut VmCtx,
    site_id: u32,
    frame_rbp: u64,
    live_r14: u64,
    live_r15: u64,
) -> LoopFuelReturn {
    // SAFETY: JIT caller guarantees `ctx` is a valid active `*mut VmCtx` under an active `TrapFrameGuard`.
    let (after, osr_call) = unsafe {
        run_or_trap(ctx, || {
            let grant = refill_fuel_slice(ctx)?;
            let after = grant - 1;
            let rt = (*ctx).store_rt;
            (*rt).fuel_remaining = after;
            let inst_idx = (*ctx).instance_id as usize;
            let store = &mut *(*rt).store;
            let call = store
                .prepare_osr_transition(inst_idx, site_id, frame_rbp, live_r14, live_r15, grant);
            Ok((after, call))
        })
    };
    if let Some((bridge_fn, state_ptr)) = osr_call {
        LoopFuelReturn {
            val: bridge_fn as usize as u64,
            state_ptr: state_ptr as usize as u64,
        }
    } else {
        LoopFuelReturn {
            val: after,
            state_ptr: 0,
        }
    }
}

/// Dispatches an imported or indirectly called host function using stack-backed
/// argument and result buffers on the common (`<= 8` args / `<= 8` results) path.
///
/// Arguments are already placed in `store_rt.call_args[0..num_params]`.
/// Writes results to `store_rt.call_rets[0..num_results]` and returns `call_rets[0]`.
/// If the host returns `Err(HostError::throw(exn))`, all Rust locals are dropped
/// before unwinding into any enclosing guest `try_table` handler.
pub(crate) unsafe extern "C" fn rt_call_host(
    ctx: *mut VmCtx,
    func_addr: u32,
    caller_rbp: u64,
    caller_pc: u64,
    is_ret_addr: u32,
) -> u64 {
    enum HostCallOutcome {
        Return(u64),
        Throw(ExnRef),
    }
    // SAFETY: JIT caller guarantees `ctx` is a valid active `*mut VmCtx` under an active `TrapFrameGuard`.
    let outcome = unsafe {
        run_or_trap(ctx, || -> Result<HostCallOutcome, TrapCode> {
            // Read raw metadata from `ctx` BEFORE forming `&mut Store` so no
            // `&mut VmCtx` / `&mut StoreRuntime` alias overlaps `&mut Store`.
            let caller_inst_id = (*ctx).instance_id as usize;
            let store_ptr = (*(*ctx).store_rt).store;
            let store = &mut *store_ptr;
            let store_id = store.id;
            store.pending_trap = None;

            let mut stack_args = [Val::I32(0); 8];
            let mut heap_args: Vec<Val> = Vec::new();
            let mut stack_rets = [Val::I32(0); 8];
            let mut heap_rets: Vec<Val> = Vec::new();
            let (callback, num_params, num_results) = {
                let entry = &store.funcs[func_addr as usize];
                let FuncKind::Host { callback } = &entry.kind else {
                    return Err(TrapCode::HostError);
                };
                let np = entry.canon_ty.params.len();
                let nr = entry.canon_ty.results.len();
                if np <= stack_args.len() {
                    for (i, &ty) in entry.canon_ty.params.iter().enumerate() {
                        stack_args[i] = store.slot_to_val(ty, store.call_args[i]);
                    }
                } else {
                    if heap_args.try_reserve_exact(np).is_err() {
                        return Err(TrapCode::HostError);
                    }
                    for (i, &ty) in entry.canon_ty.params.iter().enumerate() {
                        heap_args.push(store.slot_to_val(ty, store.call_args[i]));
                    }
                }
                if nr <= stack_rets.len() {
                    for (i, &ty) in entry.ty.results.iter().enumerate() {
                        stack_rets[i] = Val::default_for(ty);
                    }
                } else {
                    if heap_rets.try_reserve_exact(nr).is_err() {
                        return Err(TrapCode::HostError);
                    }
                    for &ty in entry.ty.results.iter() {
                        heap_rets.push(Val::default_for(ty));
                    }
                }
                (Arc::clone(callback), np, nr)
            };

            let args: &[Val] = if num_params <= stack_args.len() {
                &stack_args[..num_params]
            } else {
                &heap_args
            };
            let rets: &mut [Val] = if num_results <= stack_rets.len() {
                &mut stack_rets[..num_results]
            } else {
                &mut heap_rets
            };

            // Anchor the caller's native JIT frame chain and root any GC args
            // across re-entrant calls or GC collections triggered by the host.
            // Both `is_ret_addr != 0` (import stub / return_call) and
            // `is_ret_addr == 0` (`call_indirect` / `call_ref` host site) pass
            // a valid `(caller_rbp, caller_pc)` matching a recorded stack map.
            let chain_pushed = if caller_rbp != 0 && caller_pc != 0 {
                store.active_jit_chains.push((caller_rbp, caller_pc));
                true
            } else {
                false
            };
            let temp_root_base = store.active_temp_roots.len();
            for &arg in args {
                if let Val::GcRef(Some(r)) = arg {
                    store.active_temp_roots.push(r.raw);
                }
            }
            for i in 0..num_params {
                let param_ty = store.funcs[func_addr as usize].canon_ty.params[i];
                if storage_may_hold_gc_ref(&store.types, CanonStorageType::Val(param_ty)) {
                    store.active_temp_roots.push(store.call_args[i].as_raw());
                }
            }

            let call_outcome = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                let mut caller = HostCaller {
                    store,
                    caller_inst_id: Some(caller_inst_id),
                    caller_ctx: ctx,
                };
                callback(&mut caller, args, rets)
            }));

            // Keep `active_jit_chains` and argument `active_temp_roots` live
            // across host return validation and `val_to_slot_checked` boxing so
            // any GC cycle triggered while boxing `Val::ExternRef(Some(_))`
            // results still traces the caller's native JIT frames and all
            // host args + validated `GcRef` results.
            let outcome = if let Some(code) = store.pending_trap.take() {
                Err(code)
            } else {
                match call_outcome {
                    Ok(Ok(())) => {
                        let mut valid_err = None;
                        {
                            let func = &store.funcs[func_addr as usize];
                            for (i, ((&val, &canon_ty), &vt)) in rets
                                .iter()
                                .zip(func.canon_ty.results.iter())
                                .zip(func.ty.results.iter())
                                .enumerate()
                            {
                                if let Err(err) = store.validate_val_canon(i, val, canon_ty, vt) {
                                    valid_err = Some(err);
                                    break;
                                }
                            }
                        }
                        if let Some(err) = valid_err {
                            store.last_host_error =
                                Some(format!("host import invalid return: {err}"));
                            Err(TrapCode::HostError)
                        } else {
                            // Root every validated `GcRef` result before boxing any `ExternRef`.
                            for &v in rets.iter() {
                                if let Val::GcRef(Some(r)) = v {
                                    store.active_temp_roots.push(r.raw);
                                }
                            }
                            let mut conv_err = None;
                            for (i, &v) in rets.iter().enumerate() {
                                match store.val_to_slot_checked(v) {
                                    Ok(slot) => {
                                        store.call_rets[i] = slot;
                                        store.active_temp_roots.push(slot.as_raw());
                                    }
                                    Err(err) => {
                                        conv_err = Some(err);
                                        break;
                                    }
                                }
                            }
                            if let Some(err) = conv_err {
                                store.last_host_error = Some(err.to_string());
                                Err(TrapCode::HostError)
                            } else {
                                Ok(HostCallOutcome::Return(if num_results == 0 {
                                    0
                                } else {
                                    store.call_rets[0].lo
                                }))
                            }
                        }
                    }
                    Ok(Err(err)) => match err.thrown_exception() {
                        Some(exn) => {
                            if exn.store_id != store_id || !store.exns.contains(exn.id) {
                                store.last_host_error =
                                    Some("host threw unknown exception handle".to_owned());
                                Err(TrapCode::HostError)
                            } else {
                                Ok(HostCallOutcome::Throw(exn))
                            }
                        }
                        None => {
                            if store.store_rt.is_cancelled() {
                                Err(TrapCode::Cancelled)
                            } else {
                                store.last_host_error = Some(err.into_string());
                                Err(TrapCode::HostError)
                            }
                        }
                    },
                    Err(payload) => {
                        store.last_host_error = Some(format_panic_payload(payload));
                        Err(TrapCode::HostError)
                    }
                }
            };
            store.active_temp_roots.truncate(temp_root_base);
            if chain_pushed {
                store.active_jit_chains.pop();
            }
            // Final operation on `store`: refresh raw pointers in `store_rt` so
            // JIT code observes valid provenance after any child reborrow inside `callback`.
            store.sync_runtime_pointers();
            outcome
        })
    };
    match outcome {
        HostCallOutcome::Return(v) => v,
        // SAFETY: JIT caller guarantees `ctx` is a valid active `*mut VmCtx` under an active `TrapFrameGuard`.
        HostCallOutcome::Throw(exn) => unsafe {
            unwind_exception(ctx, exn, caller_rbp, caller_pc, is_ret_addr != 0, false)
        },
    }
}

/// Allocates a new exception for module-local `tag_idx` (payload already in
/// `store_rt.call_args[0..arity]`) and unwinds through JIT frames.
pub(crate) unsafe extern "C" fn rt_throw(
    ctx: *mut VmCtx,
    tag_idx: u32,
    caller_rbp: u64,
    throw_pc: u64,
) -> ! {
    // SAFETY: JIT caller guarantees `ctx` is a valid active `*mut VmCtx` under an active `TrapFrameGuard`.
    let exn = unsafe {
        run_or_trap(ctx, || -> Result<ExnRef, TrapCode> {
            let inst_id = (*ctx).instance_id as usize;
            let (tag_addr, arity) = {
                let store = VmCtx::store(ctx);
                let tag_addr = store.instances[inst_id].tag_ids[tag_idx as usize];
                let arity = store.tags[tag_addr as usize].params.len();
                (tag_addr, arity)
            };
            // Charge fuel proportional to payload size so wide-tag throws cannot bypass fuel limits.
            let fuel_cost =
                1u64.saturating_add((arity as u64).div_ceil(FUEL_ELEMS_PER_UNIT as u64));
            consume_fuel_units(ctx, fuel_cost)?;

            let store = VmCtx::store_mut(ctx);
            let mut fields = Vec::new();
            if fields.try_reserve_exact(arity).is_err() {
                store.last_host_error = Some("store exception allocation OOM".to_owned());
                return Err(TrapCode::HostError);
            }
            fields.extend_from_slice(&store.call_args[..arity]);
            let store_id = store.id;
            match store.exns.alloc(tag_addr, fields.into_boxed_slice()) {
                Ok(exn_id) => Ok(ExnRef {
                    store_id,
                    id: exn_id,
                }),
                Err(_) => {
                    store.last_host_error =
                        Some("store exception allocation limit exceeded".to_owned());
                    Err(TrapCode::HostError)
                }
            }
        })
    };
    // SAFETY: `ctx`, `caller_rbp`, and PC belong to the active JIT frame chain under `TrapFrameGuard`.
    unsafe { unwind_exception(ctx, exn, caller_rbp, throw_pc, false, true) }
}

/// Rethrows an existing `exnref` (trapping with `NullExnReference` if null).
pub(crate) unsafe extern "C" fn rt_throw_ref(
    ctx: *mut VmCtx,
    raw_exn: u64,
    caller_rbp: u64,
    throw_pc: u64,
) -> ! {
    // SAFETY: JIT caller guarantees `ctx` is a valid active `*mut VmCtx` under an active `TrapFrameGuard`.
    let exn = unsafe {
        run_or_trap(ctx, || -> Result<ExnRef, TrapCode> {
            if raw_exn == NULL_REF {
                return Err(TrapCode::NullExnReference);
            }
            consume_fuel_units(ctx, 1)?;
            let store = VmCtx::store(ctx);
            let Ok(id) = u32::try_from(raw_exn) else {
                return Err(TrapCode::NullExnReference);
            };
            if !store.exns.contains(id) {
                return Err(TrapCode::NullExnReference);
            }
            Ok(ExnRef {
                store_id: store.id,
                id,
            })
        })
    };
    // SAFETY: `ctx`, `caller_rbp`, and PC belong to the active JIT frame chain under `TrapFrameGuard`.
    unsafe { unwind_exception(ctx, exn, caller_rbp, throw_pc, false, false) }
}

/// Walks active JIT frames via the `rbp` chain up to the `enter_jit_fn` boundary,
/// transferring control directly to the innermost matching `try_table` catch
/// clause or returning `Trap::UncaughtException` cleanly to Rust.
///
/// Charges proportional fuel for each unwound frame and catch entry visited so
/// deep or clause-heavy unwinds yield between slices and respect fuel budgets.
/// When `reclaim_if_unref` is `true` (fresh `rt_throw`) and the catching clause
/// does not capture `exnref`, the temporary exception slot is reclaimed in O(1).
///
/// # Safety
/// Must be called with zero owned Rust `Drop` locals live on the current stack.
pub(super) unsafe fn unwind_exception(
    ctx: *mut VmCtx,
    exn: ExnRef,
    mut cur_rbp: u64,
    mut cur_pc: u64,
    mut is_ret_addr: bool,
    reclaim_if_unref: bool,
) -> ! {
    let enter_ret = enter_jit_ret_addr();
    // SAFETY: `store_ptr` is the live `Store` owning this JIT call; no aliasing `&mut Store` is live.
    let store_ptr: *mut Store = unsafe { (*(*ctx).store_rt).store };
    let (exn_tag_addr, payload_len) = {
        // SAFETY: `store_ptr` is the live `Store` owning this JIT call; no aliasing `&mut Store` is live.
        let store = unsafe { &*store_ptr };
        let Some(e) = store.exns.get(exn.id) else {
            // SAFETY: `ctx` is an active JIT call under `TrapFrameGuard`; `trap_now` unwinds to `enter_jit`.
            unsafe { trap_now(ctx, TrapCode::NullExnReference) };
        };
        (e.tag_addr, e.fields.len())
    };

    loop {
        if is_ret_addr {
            if cur_pc == enter_ret || cur_rbp == 0 {
                break;
            }
            cur_pc = cur_pc.wrapping_sub(1);
        }

        // Resolve the compiled module owning `cur_pc` via binary search over
        // BOTH live and retired arenas (so active T1 frames whose instance was
        // upgraded in-place to Tier-2 still locate their T1 `try_table` handlers).
        let pc_info = {
            // SAFETY: `store_ptr` is the live `Store` owning this JIT call; no aliasing `&mut Store` is live.
            let store = unsafe { &*store_ptr };
            store
                .find_code_module(cur_pc)
                .map(|(start, compiled)| (start, compiled.fuel_in_r13()))
        };
        // Only baseline T1 (`fuel_in_r13 == true`) frames save `VMCTX` at
        // `[rbp - FRAME_OFF_VMCTX]` and own `try_table` catch clauses. Cranelift
        // modules, OSR entries/bridges, and any unknown non-T1 PCs unwind cleanly
        // via `[rbp]` without dereferencing `[rbp - 8]`.
        if !matches!(pc_info, Some((_, true))) {
            // SAFETY: `ctx` / `rt` are valid active JIT runtime pointers on the owning worker thread.
            if let Err(code) = unsafe { consume_fuel_units(ctx, 1) } {
                if reclaim_if_unref {
                    // SAFETY: `store_ptr` is the live `Store` owning this JIT call; no aliasing `&mut Store` is live.
                    unsafe { (*store_ptr).exns.reclaim_unescaped(exn.id) };
                }
                // SAFETY: `ctx` is an active JIT call under `TrapFrameGuard`; `trap_now` unwinds to `enter_jit`.
                unsafe { trap_now(ctx, code) }
            }
            // SAFETY: `cur_rbp` is a live SysV x86-64 JIT frame pointer in the active chain above `enter_jit`.
            let prev_rbp = unsafe { *(cur_rbp as *const u64) };
            // SAFETY: `cur_rbp` is a live SysV x86-64 JIT frame pointer in the active chain above `enter_jit`.
            let prev_ret = unsafe { *(cur_rbp.wrapping_add(8) as *const u64) };
            cur_rbp = prev_rbp;
            cur_pc = prev_ret;
            is_ret_addr = true;
            continue;
        }

        // Every T1 compiled WASM frame saves `VMCTX` at `[rbp - FRAME_OFF_VMCTX]`
        // and `MEM0` at `[rbp - FRAME_OFF_MEM0]`.
        // SAFETY: `cur_rbp` is a live SysV x86-64 JIT frame pointer in the active chain above `enter_jit`.
        let frame_vmctx = unsafe { *(cur_rbp.wrapping_sub(FRAME_OFF_VMCTX) as *const *mut VmCtx) };
        // SAFETY: `cur_rbp` is a live SysV x86-64 JIT frame pointer in the active chain above `enter_jit`.
        let frame_mem0 = unsafe { *(cur_rbp.wrapping_sub(FRAME_OFF_MEM0) as *const *mut u8) };
        // Dereference `frame_vmctx` BEFORE borrowing `store` to avoid aliasing `Box<VmCtx>`.
        // SAFETY: JIT caller guarantees `ctx` is a valid active `*mut VmCtx` under an active `TrapFrameGuard`.
        let inst_id = unsafe { (*frame_vmctx).instance_id as usize };

        let (matched_catch, work_units, code_base) = {
            // SAFETY: `store_ptr` is the live `Store` owning this JIT call; no aliasing `&mut Store` is live.
            let store = unsafe { &*store_ptr };
            let inst = &store.instances[inst_id];
            if let Some((code_base, compiled)) = store.find_code_module(cur_pc) {
                let rel_pc = (cur_pc - code_base) as u32;
                let (found, work) = compiled.find_catch(rel_pc, &inst.tag_ids, exn_tag_addr);
                (found, work, code_base)
            } else {
                (None, 1, inst.compiled.arena().base() as u64)
            }
        };

        // Meter every unwound frame and catch entry visited; yields cleanly on slice exhaustion.
        // SAFETY: `ctx` / `rt` are valid active JIT runtime pointers on the owning worker thread.
        if let Err(code) = unsafe { consume_fuel_units(ctx, work_units) } {
            if reclaim_if_unref {
                // SAFETY: `store_ptr` is the live `Store` owning this JIT call; no aliasing `&mut Store` is live.
                unsafe { (*store_ptr).exns.reclaim_unescaped(exn.id) };
            }
            // SAFETY: `ctx` is an active JIT call under `TrapFrameGuard`; `trap_now` unwinds to `enter_jit`.
            unsafe { trap_now(ctx, code) }
        }

        if let Some((entry, clause)) = matched_catch {
            let stride = i64::from(clause.slot_stride);
            let mut slot_off = clause.dst_base_off as i64;
            if clause.kind.pushes_payload() {
                // SAFETY: `store_ptr` is the live `Store` owning this JIT call; no aliasing `&mut Store` is live.
                let store = unsafe { &*store_ptr };
                let Some(exn_entry) = store.exns.get(exn.id) else {
                    // SAFETY: `ctx` is an active JIT call under `TrapFrameGuard`; `trap_now` unwinds to `enter_jit`.
                    unsafe { trap_now(ctx, TrapCode::NullExnReference) };
                };
                for &slot in exn_entry.fields.iter().take(payload_len) {
                    let dst = (cur_rbp as i64 + slot_off) as *mut u64;
                    if stride == 16 {
                        // SAFETY: JIT caller guarantees `ctx` is a valid active `*mut VmCtx` under an active `TrapFrameGuard`.
                        unsafe {
                            *dst = slot.lo;
                            *dst.add(1) = slot.hi;
                        }
                    } else {
                        // SAFETY: `cur_rbp` is a live SysV x86-64 JIT frame pointer in the active chain above `enter_jit`.
                        unsafe { *dst = slot.lo };
                    }
                    slot_off -= stride;
                }
            }
            if clause.kind.pushes_exnref() {
                let dst = (cur_rbp as i64 + slot_off) as *mut RawVal;
                // SAFETY: `cur_rbp` is a live SysV x86-64 JIT frame pointer in the active chain above `enter_jit`.
                unsafe { *dst = RawVal(u64::from(exn.id)) };
            } else if reclaim_if_unref {
                // `exnref` never escaped: reclaim slot & payload immediately in O(1).
                // SAFETY: `store_ptr` is the live `Store` owning this JIT call; no aliasing `&mut Store` is live.
                unsafe { (*store_ptr).exns.reclaim_unescaped(exn.id) };
            }
            let target_rip = code_base + u64::from(clause.handler_pc);
            let target_rsp = cur_rbp - u64::from(entry.frame_bytes);
            // SAFETY: `store_ptr` is the live `Store` owning this JIT call; no aliasing `&mut Store` is live.
            let fuel = unsafe { (*store_ptr).store_rt.fuel_remaining };
            // SAFETY: JIT caller guarantees `ctx` is a valid active `*mut VmCtx` under an active `TrapFrameGuard`.
            unsafe {
                resume_catch(
                    target_rip,
                    cur_rbp,
                    target_rsp,
                    frame_vmctx as u64,
                    frame_mem0 as u64,
                    fuel,
                )
            }
        }

        // SAFETY: `cur_rbp` is a live SysV x86-64 JIT frame pointer in the active chain above `enter_jit`.
        let prev_rbp = unsafe { *(cur_rbp as *const u64) };
        // SAFETY: `cur_rbp` is a live SysV x86-64 JIT frame pointer in the active chain above `enter_jit`.
        let prev_ret = unsafe { *(cur_rbp.wrapping_add(8) as *const u64) };
        cur_rbp = prev_rbp;
        cur_pc = prev_ret;
        is_ret_addr = true;
    }

    // SAFETY: JIT caller guarantees `ctx` is a valid active `*mut VmCtx` under an active `TrapFrameGuard`.
    let trap_frame = unsafe {
        let store = &mut *store_ptr;
        store.pending_exception = Some(exn);
        store.store_rt.trap_frame
    };
    // SAFETY: `trap_frame` is the active thread-local `TrapFrame` installed by `enter_jit`.
    unsafe { raise_trap(trap_frame, TrapCode::UncaughtException) }
}

/// Resolves an indirect call target, verifies its structural signature across
/// instances, and writes the resolved target into `store_rt.indirect_target`.
pub(crate) unsafe extern "C" fn rt_resolve_indirect(
    ctx: *mut VmCtx,
    table_idx: u32,
    elem_idx: u64,
    expected_type_idx: u32,
) {
    // SAFETY: JIT caller guarantees `ctx` is a valid active `*mut VmCtx` under an active `TrapFrameGuard`.
    unsafe {
        run_or_trap(ctx, || {
            let caller_inst_id = (*ctx).instance_id;
            let store_rt_ptr = (*ctx).store_rt;
            let resolved = {
                let store = &*(*store_rt_ptr).store;
                let caller_inst = &store.instances[caller_inst_id as usize];
                let t_addr = caller_inst.table_ids[table_idx as usize] as usize;
                let tab = &store.tables[t_addr];
                let slot = usize::try_from(elem_idx)
                    .ok()
                    .and_then(|i| tab.elems().get(i).copied());
                match slot {
                    None => return Err(TrapCode::UndefinedElement),
                    Some(raw) if raw.is_null_ref() => return Err(TrapCode::UninitializedElement),
                    Some(raw_addr) => {
                        let func_addr = raw_addr.as_u64() as usize;
                        let Some(callee) = store.funcs.get(func_addr) else {
                            return Err(TrapCode::UndefinedElement);
                        };
                        let expected_cid =
                            CanonicalTypeId(caller_inst.store_type_ids[expected_type_idx as usize]);
                        if !store.func_matches_type(callee, expected_cid) {
                            return Err(TrapCode::IndirectCallTypeMismatch);
                        }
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
                    }
                }
            };
            (*store_rt_ptr).indirect_target = resolved;
            Ok(())
        });
    }
}

// ---------------------------------------------------------------------------
// Memory helpers
// ---------------------------------------------------------------------------

pub(crate) unsafe extern "C" fn rt_memory_size(ctx: *mut VmCtx, mem_idx: u32) -> u64 {
    // SAFETY: JIT caller guarantees `ctx` is a valid active `*mut VmCtx` with exclusive `Store` access.
    let inst_id = unsafe { (*ctx).instance_id as usize };
    // SAFETY: JIT caller guarantees `ctx` is a valid active `*mut VmCtx` with exclusive `Store` access.
    let store = unsafe { VmCtx::store(ctx) };
    let inst = &store.instances[inst_id];
    let m_addr = inst.memory_ids[mem_idx as usize] as usize;
    store.memories[m_addr].mem.pages()
}

pub(crate) unsafe extern "C" fn rt_memory_grow(ctx: *mut VmCtx, mem_idx: u32, delta: u64) -> i64 {
    // SAFETY: JIT caller guarantees `ctx` is a valid active `*mut VmCtx` with exclusive `Store` access.
    let inst_id = unsafe { (*ctx).instance_id as usize };
    // SAFETY: JIT caller guarantees `ctx` is a valid active `*mut VmCtx` with exclusive `Store` access.
    let store = unsafe { VmCtx::store_mut(ctx) };
    let m_addr = store.instances[inst_id].memory_ids[mem_idx as usize] as usize;
    let Ok(delta_u32) = u32::try_from(delta) else {
        return -1;
    };
    let Some(new_total) = store.total_memory_pages.checked_add(delta_u32) else {
        return -1;
    };
    if new_total > store.max_memory_pages {
        return -1;
    }
    let entity = &mut store.memories[m_addr];
    match entity.mem.grow(delta) {
        Some(old) => {
            store.total_memory_pages = new_total;
            // Update `MemoryView::byte_len` inside the stable `Box<MemoryEntity>`
            // so every linked instance sharing this memory observes the new length.
            entity.view.byte_len = entity.mem.byte_len();
            old as i64
        }
        None => -1,
    }
}

/// Reserves up to `rem_items` worth of chunked bulk work from the current fuel
/// slice, yielding and refilling between slices. Total fuel charged is exact
/// (`count.div_ceil(items_per_unit)`) and independent of `fuel_slice`.
pub(super) unsafe fn take_bulk_chunk(
    ctx: *mut VmCtx,
    rem_items: usize,
    items_per_unit: usize,
) -> Result<usize, TrapCode> {
    // SAFETY: `ctx` / `rt` are valid active JIT runtime pointers on the owning worker thread.
    let mut avail = unsafe { (*(*ctx).store_rt).fuel_remaining };
    if avail == 0 {
        // SAFETY: `ctx` / `rt` are valid active JIT runtime pointers on the owning worker thread.
        avail = unsafe { refill_fuel_slice(ctx)? };
    }
    let rem_units = rem_items.div_ceil(items_per_unit) as u64;
    let take_units = rem_units.min(avail);
    // SAFETY: `ctx` / `rt` are valid active JIT runtime pointers on the owning worker thread.
    unsafe { (*(*ctx).store_rt).fuel_remaining -= take_units };
    let chunk = (take_units as usize)
        .saturating_mul(items_per_unit)
        .min(rem_items);
    Ok(chunk)
}

pub(crate) unsafe extern "C" fn rt_memory_copy(
    ctx: *mut VmCtx,
    dst_mem: u32,
    src_mem: u32,
    dst_off: u64,
    src_off: u64,
    len: u64,
) {
    // SAFETY: JIT caller guarantees `ctx` is a valid active `*mut VmCtx` under an active `TrapFrameGuard`.
    unsafe {
        // Fast path: bounds-check directly via `VmCtx.memories` views and copy
        // in one `memmove` when the active fuel slice covers `len`.
        let d_view = *(*(*ctx).memories.add(dst_mem as usize));
        let s_view = *(*(*ctx).memories.add(src_mem as usize));
        let d_len = d_view.byte_len as u64;
        let s_len = s_view.byte_len as u64;
        let ok = matches!(
            (dst_off.checked_add(len), src_off.checked_add(len)),
            (Some(de), Some(se)) if de <= d_len && se <= s_len
        );
        if !ok {
            trap_now(ctx, TrapCode::MemoryOutOfBounds);
        }
        let count = len as usize;
        if count == 0 {
            return;
        }
        let units = count.div_ceil(FUEL_BYTES_PER_UNIT) as u64;
        let store_rt = &mut *(*ctx).store_rt;
        if units <= store_rt.fuel_remaining {
            store_rt.fuel_remaining -= units;
            std::ptr::copy(
                s_view.base.add(src_off as usize),
                d_view.base.add(dst_off as usize),
                count,
            );
            return;
        }
        run_or_trap(ctx, || {
            let (d_addr, s_addr) = {
                let inst_id = (*ctx).instance_id as usize;
                let store = VmCtx::store(ctx);
                let inst = &store.instances[inst_id];
                let d_addr = inst.memory_ids[dst_mem as usize] as usize;
                let s_addr = inst.memory_ids[src_mem as usize] as usize;
                (d_addr, s_addr)
            };
            let d_start = dst_off as usize;
            let s_start = src_off as usize;
            if d_addr == s_addr && d_start > s_start {
                let mut rem = count;
                while rem > 0 {
                    let chunk = take_bulk_chunk(ctx, rem, FUEL_BYTES_PER_UNIT)?;
                    let off = rem - chunk;
                    let store = VmCtx::store_mut(ctx);
                    if !store.memories[d_addr].mem.copy_within_bytes(
                        s_start + off,
                        d_start + off,
                        chunk,
                    ) {
                        return Err(TrapCode::MemoryOutOfBounds);
                    }
                    rem = off;
                }
            } else {
                let mut done = 0usize;
                while done < count {
                    let chunk = take_bulk_chunk(ctx, count - done, FUEL_BYTES_PER_UNIT)?;
                    let store = VmCtx::store_mut(ctx);
                    let ok = if d_addr == s_addr {
                        store.memories[d_addr].mem.copy_within_bytes(
                            s_start + done,
                            d_start + done,
                            chunk,
                        )
                    } else if d_addr < s_addr {
                        let (left, right) = store.memories.split_at_mut(s_addr);
                        left[d_addr].mem.copy_from_memory(
                            &right[0].mem,
                            s_start + done,
                            d_start + done,
                            chunk,
                        )
                    } else {
                        let (left, right) = store.memories.split_at_mut(d_addr);
                        right[0].mem.copy_from_memory(
                            &left[s_addr].mem,
                            s_start + done,
                            d_start + done,
                            chunk,
                        )
                    };
                    if !ok {
                        return Err(TrapCode::MemoryOutOfBounds);
                    }
                    done += chunk;
                }
            }
            Ok(())
        });
    }
}

pub(crate) unsafe extern "C" fn rt_memory_fill(
    ctx: *mut VmCtx,
    mem_idx: u32,
    dst_off: u64,
    val: u32,
    len: u64,
) {
    // SAFETY: JIT caller guarantees `ctx` is a valid active `*mut VmCtx` under an active `TrapFrameGuard`.
    unsafe {
        // Fast path: bounds-check directly via `VmCtx.memories` view and fill
        // in one `memset` when the active fuel slice covers `len`.
        let m_view = *(*(*ctx).memories.add(mem_idx as usize));
        let mem_len = m_view.byte_len as u64;
        if !matches!(dst_off.checked_add(len), Some(end) if end <= mem_len) {
            trap_now(ctx, TrapCode::MemoryOutOfBounds);
        }
        let count = len as usize;
        if count == 0 {
            return;
        }
        let units = count.div_ceil(FUEL_BYTES_PER_UNIT) as u64;
        let store_rt = &mut *(*ctx).store_rt;
        if units <= store_rt.fuel_remaining {
            store_rt.fuel_remaining -= units;
            std::ptr::write_bytes(m_view.base.add(dst_off as usize), val as u8, count);
            return;
        }
        run_or_trap(ctx, || {
            let m_addr = {
                let inst_id = (*ctx).instance_id as usize;
                let store = VmCtx::store(ctx);
                let inst = &store.instances[inst_id];
                inst.memory_ids[mem_idx as usize] as usize
            };
            let start = dst_off as usize;
            let mut done = 0usize;
            while done < count {
                let chunk = take_bulk_chunk(ctx, count - done, FUEL_BYTES_PER_UNIT)?;
                let store = VmCtx::store_mut(ctx);
                let mem = &mut store.memories[m_addr].mem;
                if !mem.fill_raw(start + done, val as u8, chunk) {
                    return Err(TrapCode::MemoryOutOfBounds);
                }
                done += chunk;
            }
            Ok(())
        });
    }
}

pub(crate) unsafe extern "C" fn rt_memory_init(
    ctx: *mut VmCtx,
    data_idx: u32,
    mem_idx: u32,
    dst_off: u64,
    src_off: u32,
    len: u32,
) {
    // SAFETY: JIT caller guarantees `ctx` is a valid active `*mut VmCtx` under an active `TrapFrameGuard`.
    unsafe {
        run_or_trap(ctx, || {
            let inst_id = (*ctx).instance_id as usize;
            let len_u64 = u64::from(len);
            let src_u64 = u64::from(src_off);
            let m_addr = {
                let store = VmCtx::store(ctx);
                let inst = &store.instances[inst_id];
                let seg_len = inst.data_segments[data_idx as usize]
                    .as_deref()
                    .map_or(0, <[u8]>::len) as u64;
                let m_addr = inst.memory_ids[mem_idx as usize] as usize;
                let mem_len = store.memories[m_addr].mem.byte_len() as u64;
                let ok = matches!(
                    (dst_off.checked_add(len_u64), src_u64.checked_add(len_u64)),
                    (Some(de), Some(se)) if de <= mem_len && se <= seg_len
                );
                if !ok {
                    return Err(TrapCode::MemoryOutOfBounds);
                }
                m_addr
            };
            let d_start = dst_off as usize;
            let s_start = src_off as usize;
            let count = len as usize;
            let mut done = 0usize;
            while done < count {
                let chunk = take_bulk_chunk(ctx, count - done, FUEL_BYTES_PER_UNIT)?;
                let store = VmCtx::store_mut(ctx);
                let seg: &[u8] = store.instances[inst_id].data_segments[data_idx as usize]
                    .as_deref()
                    .unwrap_or(&[]);
                let mem = &mut store.memories[m_addr].mem;
                if !mem.write_raw(d_start + done, &seg[s_start + done..s_start + done + chunk]) {
                    return Err(TrapCode::MemoryOutOfBounds);
                }
                done += chunk;
            }
            Ok(())
        });
    }
}

pub(crate) unsafe extern "C" fn rt_data_drop(ctx: *mut VmCtx, data_idx: u32) {
    // SAFETY: JIT caller guarantees `ctx` is a valid active `*mut VmCtx` with exclusive `Store` access.
    let inst_id = unsafe { (*ctx).instance_id as usize };
    // SAFETY: JIT caller guarantees `ctx` is a valid active `*mut VmCtx` with exclusive `Store` access.
    let store = unsafe { VmCtx::store_mut(ctx) };
    store.instances[inst_id].data_segments[data_idx as usize] = None;
}

// ---------------------------------------------------------------------------
// Table helpers
// ---------------------------------------------------------------------------

pub(crate) unsafe extern "C" fn rt_table_get(ctx: *mut VmCtx, table_idx: u32, idx: u64) -> u64 {
    // SAFETY: JIT caller guarantees `ctx` is a valid active `*mut VmCtx` under an active `TrapFrameGuard`.
    unsafe {
        run_or_trap(ctx, || {
            let inst_id = (*ctx).instance_id as usize;
            let store = VmCtx::store(ctx);
            let t_addr = store.instances[inst_id].table_ids[table_idx as usize] as usize;
            usize::try_from(idx)
                .ok()
                .and_then(|i| store.tables[t_addr].elems().get(i))
                .map(|v| v.as_u64())
                .ok_or(TrapCode::UndefinedElement)
        })
    }
}

pub(crate) unsafe extern "C" fn rt_table_set(ctx: *mut VmCtx, table_idx: u32, idx: u64, val: u64) {
    // SAFETY: JIT caller guarantees `ctx` is a valid active `*mut VmCtx` under an active `TrapFrameGuard`.
    unsafe {
        run_or_trap(ctx, || {
            let inst_id = (*ctx).instance_id as usize;
            let store = VmCtx::store_mut(ctx);
            let t_addr = store.instances[inst_id].table_ids[table_idx as usize] as usize;
            let Ok(i) = usize::try_from(idx) else {
                return Err(TrapCode::UndefinedElement);
            };
            if i >= store.tables[t_addr].elems().len() {
                return Err(TrapCode::UndefinedElement);
            }
            store.tables[t_addr].set_elem(i, RawVal(val), &store.func_entries);
            Ok(())
        });
    }
}

pub(crate) unsafe extern "C" fn rt_table_size(ctx: *mut VmCtx, table_idx: u32) -> u64 {
    // SAFETY: JIT caller guarantees `ctx` is a valid active `*mut VmCtx` with exclusive `Store` access.
    let inst_id = unsafe { (*ctx).instance_id as usize };
    // SAFETY: JIT caller guarantees `ctx` is a valid active `*mut VmCtx` with exclusive `Store` access.
    let store = unsafe { VmCtx::store(ctx) };
    let t_addr = store.instances[inst_id].table_ids[table_idx as usize] as usize;
    store.tables[t_addr].elems().len() as u64
}

pub(crate) unsafe extern "C" fn rt_table_grow(
    ctx: *mut VmCtx,
    table_idx: u32,
    init_val: u64,
    delta: u64,
) -> i64 {
    // SAFETY: JIT caller guarantees `ctx` is a valid active `*mut VmCtx` under an active `TrapFrameGuard`.
    unsafe {
        run_or_trap(ctx, || {
            let (t_addr, old, new_len, new_total) = {
                let inst_id = (*ctx).instance_id as usize;
                let store = VmCtx::store(ctx);
                let t_addr = store.instances[inst_id].table_ids[table_idx as usize] as usize;
                let tab = &store.tables[t_addr];
                let old = tab.elems().len() as u64;
                if delta == 0 {
                    return Ok(old as i64);
                }
                let Some(new_len) = old.checked_add(delta) else {
                    return Ok(-1);
                };
                if !tab.is_64 && new_len > u64::from(u32::MAX) {
                    return Ok(-1);
                }
                if let Some(declared_max) = tab.max
                    && new_len > declared_max
                {
                    return Ok(-1);
                }
                let Ok(delta_u32) = u32::try_from(delta) else {
                    return Ok(-1);
                };
                let Some(new_total) = store.total_table_elements.checked_add(delta_u32) else {
                    return Ok(-1);
                };
                if new_total > store.max_table_elements {
                    return Ok(-1);
                }
                (t_addr, old, new_len, new_total)
            };
            let fuel_units = (delta as usize).div_ceil(FUEL_ELEMS_PER_UNIT) as u64;
            consume_fuel_units(ctx, fuel_units)?;
            let store = VmCtx::store_mut(ctx);
            let tab = &mut store.tables[t_addr];
            if tab.try_reserve_elems(delta as usize, true).is_err() {
                return Ok(-1);
            }
            tab.resize_elems(new_len as usize, RawVal(init_val), &store.func_entries);
            store.total_table_elements = new_total;
            Ok(old as i64)
        })
    }
}

pub(crate) unsafe extern "C" fn rt_table_fill(
    ctx: *mut VmCtx,
    table_idx: u32,
    dst: u64,
    val: u64,
    len: u64,
) {
    // SAFETY: JIT caller guarantees `ctx` is a valid active `*mut VmCtx` under an active `TrapFrameGuard`.
    unsafe {
        run_or_trap(ctx, || {
            let t_addr = {
                let inst_id = (*ctx).instance_id as usize;
                let store = VmCtx::store(ctx);
                let t_addr = store.instances[inst_id].table_ids[table_idx as usize] as usize;
                let tab_len = store.tables[t_addr].elems().len() as u64;
                if !matches!(dst.checked_add(len), Some(end) if end <= tab_len) {
                    return Err(TrapCode::UndefinedElement);
                }
                t_addr
            };
            let start = dst as usize;
            let count = len as usize;
            let mut done = 0usize;
            while done < count {
                let chunk = take_bulk_chunk(ctx, count - done, FUEL_ELEMS_PER_UNIT)?;
                let store = VmCtx::store_mut(ctx);
                let tab = &mut store.tables[t_addr];
                tab.fill_elems(
                    start + done..start + done + chunk,
                    RawVal(val),
                    &store.func_entries,
                );
                done += chunk;
            }
            Ok(())
        });
    }
}

pub(crate) unsafe extern "C" fn rt_table_copy(
    ctx: *mut VmCtx,
    dst_tab: u32,
    src_tab: u32,
    dst: u64,
    src: u64,
    len: u64,
) {
    // SAFETY: JIT caller guarantees `ctx` is a valid active `*mut VmCtx` under an active `TrapFrameGuard`.
    unsafe {
        run_or_trap(ctx, || {
            let (d_addr, s_addr) = {
                let inst_id = (*ctx).instance_id as usize;
                let store = VmCtx::store(ctx);
                let inst = &store.instances[inst_id];
                let d_addr = inst.table_ids[dst_tab as usize] as usize;
                let s_addr = inst.table_ids[src_tab as usize] as usize;
                let d_len = store.tables[d_addr].elems().len() as u64;
                let s_len = store.tables[s_addr].elems().len() as u64;
                let ok = matches!(
                    (dst.checked_add(len), src.checked_add(len)),
                    (Some(de), Some(se)) if de <= d_len && se <= s_len
                );
                if !ok {
                    return Err(TrapCode::UndefinedElement);
                }
                (d_addr, s_addr)
            };
            let d_start = dst as usize;
            let s_start = src as usize;
            let count = len as usize;
            if count == 0 {
                return Ok(());
            }
            if d_addr == s_addr && d_start > s_start {
                let mut rem = count;
                while rem > 0 {
                    let chunk = take_bulk_chunk(ctx, rem, FUEL_ELEMS_PER_UNIT)?;
                    let off = rem - chunk;
                    let store = VmCtx::store_mut(ctx);
                    store.tables[d_addr]
                        .copy_elems_within(s_start + off..s_start + rem, d_start + off);
                    rem = off;
                }
            } else {
                let mut done = 0usize;
                while done < count {
                    let chunk = take_bulk_chunk(ctx, count - done, FUEL_ELEMS_PER_UNIT)?;
                    let store = VmCtx::store_mut(ctx);
                    let ds = d_start + done;
                    let de = ds + chunk;
                    let ss = s_start + done;
                    let se = ss + chunk;
                    if d_addr == s_addr {
                        store.tables[d_addr].copy_elems_within(ss..se, ds);
                    } else if d_addr < s_addr {
                        let (left, right) = store.tables.split_at_mut(s_addr);
                        left[d_addr].copy_elems_from_table(
                            ds,
                            de,
                            &right[0],
                            ss,
                            se,
                            &store.func_entries,
                        );
                    } else {
                        let (left, right) = store.tables.split_at_mut(d_addr);
                        right[0].copy_elems_from_table(
                            ds,
                            de,
                            &left[s_addr],
                            ss,
                            se,
                            &store.func_entries,
                        );
                    }
                    done += chunk;
                }
            }
            Ok(())
        });
    }
}

pub(crate) unsafe extern "C" fn rt_table_init(
    ctx: *mut VmCtx,
    elem_idx: u32,
    table_idx: u32,
    dst: u64,
    src: u32,
    len: u32,
) {
    // SAFETY: JIT caller guarantees `ctx` is a valid active `*mut VmCtx` under an active `TrapFrameGuard`.
    unsafe {
        run_or_trap(ctx, || {
            let inst_id = (*ctx).instance_id as usize;
            let len_u64 = u64::from(len);
            let src_u64 = u64::from(src);
            let t_addr = {
                let store = VmCtx::store(ctx);
                let inst = &store.instances[inst_id];
                let seg_len = inst.elem_segments[elem_idx as usize]
                    .as_deref()
                    .map_or(0, <[RawVal]>::len) as u64;
                let t_addr = inst.table_ids[table_idx as usize] as usize;
                let d_len = store.tables[t_addr].elems().len() as u64;
                let ok = matches!(
                    (dst.checked_add(len_u64), src_u64.checked_add(len_u64)),
                    (Some(de), Some(se)) if de <= d_len && se <= seg_len
                );
                if !ok {
                    return Err(TrapCode::UndefinedElement);
                }
                t_addr
            };
            let d_start = dst as usize;
            let s_start = src as usize;
            let count = len as usize;
            let mut done = 0usize;
            while done < count {
                let chunk = take_bulk_chunk(ctx, count - done, FUEL_ELEMS_PER_UNIT)?;
                let store = VmCtx::store_mut(ctx);
                let seg: &[RawVal] = store.instances[inst_id].elem_segments[elem_idx as usize]
                    .as_deref()
                    .unwrap_or(&[]);
                let tab = &mut store.tables[t_addr];
                tab.copy_elems_from(
                    d_start + done,
                    &seg[s_start + done..s_start + done + chunk],
                    &store.func_entries,
                );
                done += chunk;
            }
            Ok(())
        });
    }
}

pub(crate) unsafe extern "C" fn rt_elem_drop(ctx: *mut VmCtx, elem_idx: u32) {
    // SAFETY: JIT caller guarantees `ctx` is a valid active `*mut VmCtx` with exclusive `Store` access.
    let inst_id = unsafe { (*ctx).instance_id as usize };
    // SAFETY: JIT caller guarantees `ctx` is a valid active `*mut VmCtx` with exclusive `Store` access.
    let store = unsafe { VmCtx::store_mut(ctx) };
    store.instances[inst_id].elem_segments[elem_idx as usize] = None;
}

// ---------------------------------------------------------------------------
// Exact IEEE-754 / WebAssembly floating-point helpers
// ---------------------------------------------------------------------------

pub(crate) extern "C" fn rt_f32_min(a_bits: u32, b_bits: u32) -> u32 {
    let a = f32::from_bits(a_bits);
    let b = f32::from_bits(b_bits);
    let res = if a.is_nan() || b.is_nan() {
        f32::NAN
    } else if a == 0.0 && b == 0.0 {
        if a.is_sign_negative() || b.is_sign_negative() {
            -0.0
        } else {
            0.0
        }
    } else if a < b {
        a
    } else {
        b
    };
    res.to_bits()
}

pub(crate) extern "C" fn rt_f32_max(a_bits: u32, b_bits: u32) -> u32 {
    let a = f32::from_bits(a_bits);
    let b = f32::from_bits(b_bits);
    let res = if a.is_nan() || b.is_nan() {
        f32::NAN
    } else if a == 0.0 && b == 0.0 {
        if a.is_sign_positive() || b.is_sign_positive() {
            0.0
        } else {
            -0.0
        }
    } else if a > b {
        a
    } else {
        b
    };
    res.to_bits()
}

pub(crate) extern "C" fn rt_f64_min(a_bits: u64, b_bits: u64) -> u64 {
    let a = f64::from_bits(a_bits);
    let b = f64::from_bits(b_bits);
    let res = if a.is_nan() || b.is_nan() {
        f64::NAN
    } else if a == 0.0 && b == 0.0 {
        if a.is_sign_negative() || b.is_sign_negative() {
            -0.0
        } else {
            0.0
        }
    } else if a < b {
        a
    } else {
        b
    };
    res.to_bits()
}

pub(crate) extern "C" fn rt_f64_max(a_bits: u64, b_bits: u64) -> u64 {
    let a = f64::from_bits(a_bits);
    let b = f64::from_bits(b_bits);
    let res = if a.is_nan() || b.is_nan() {
        f64::NAN
    } else if a == 0.0 && b == 0.0 {
        if a.is_sign_positive() || b.is_sign_positive() {
            0.0
        } else {
            -0.0
        }
    } else if a > b {
        a
    } else {
        b
    };
    res.to_bits()
}

pub(crate) unsafe extern "C" fn rt_i32_trunc_f32_s(ctx: *mut VmCtx, bits: u32) -> u32 {
    // SAFETY: JIT caller guarantees `ctx` is a valid active `*mut VmCtx` under an active `TrapFrameGuard`.
    unsafe {
        run_or_trap(ctx, || {
            let x = f32::from_bits(bits);
            if x.is_nan() {
                return Err(TrapCode::InvalidConversionToInteger);
            }
            if !(-2_147_483_648.0_f32..2_147_483_648.0_f32).contains(&x) {
                return Err(TrapCode::IntegerOverflow);
            }
            Ok((x.trunc() as i32) as u32)
        })
    }
}

pub(crate) unsafe extern "C" fn rt_i32_trunc_f32_u(ctx: *mut VmCtx, bits: u32) -> u32 {
    // SAFETY: JIT caller guarantees `ctx` is a valid active `*mut VmCtx` under an active `TrapFrameGuard`.
    unsafe {
        run_or_trap(ctx, || {
            let x = f32::from_bits(bits);
            if x.is_nan() {
                return Err(TrapCode::InvalidConversionToInteger);
            }
            if x <= -1.0_f32 || x >= 4_294_967_296.0_f32 {
                return Err(TrapCode::IntegerOverflow);
            }
            Ok(x.trunc() as u32)
        })
    }
}

pub(crate) unsafe extern "C" fn rt_i32_trunc_f64_s(ctx: *mut VmCtx, bits: u64) -> u32 {
    // SAFETY: JIT caller guarantees `ctx` is a valid active `*mut VmCtx` under an active `TrapFrameGuard`.
    unsafe {
        run_or_trap(ctx, || {
            let x = f64::from_bits(bits);
            if x.is_nan() {
                return Err(TrapCode::InvalidConversionToInteger);
            }
            if x <= -2_147_483_649.0_f64 || x >= 2_147_483_648.0_f64 {
                return Err(TrapCode::IntegerOverflow);
            }
            Ok((x.trunc() as i32) as u32)
        })
    }
}

pub(crate) unsafe extern "C" fn rt_i32_trunc_f64_u(ctx: *mut VmCtx, bits: u64) -> u32 {
    // SAFETY: JIT caller guarantees `ctx` is a valid active `*mut VmCtx` under an active `TrapFrameGuard`.
    unsafe {
        run_or_trap(ctx, || {
            let x = f64::from_bits(bits);
            if x.is_nan() {
                return Err(TrapCode::InvalidConversionToInteger);
            }
            if x <= -1.0_f64 || x >= 4_294_967_296.0_f64 {
                return Err(TrapCode::IntegerOverflow);
            }
            Ok(x.trunc() as u32)
        })
    }
}

pub(crate) unsafe extern "C" fn rt_i64_trunc_f32_s(ctx: *mut VmCtx, bits: u32) -> u64 {
    // SAFETY: JIT caller guarantees `ctx` is a valid active `*mut VmCtx` under an active `TrapFrameGuard`.
    unsafe {
        run_or_trap(ctx, || {
            let x = f32::from_bits(bits);
            if x.is_nan() {
                return Err(TrapCode::InvalidConversionToInteger);
            }
            if !(-9_223_372_036_854_775_808.0_f32..9_223_372_036_854_775_808.0_f32).contains(&x) {
                return Err(TrapCode::IntegerOverflow);
            }
            Ok((x.trunc() as i64) as u64)
        })
    }
}

pub(crate) unsafe extern "C" fn rt_i64_trunc_f32_u(ctx: *mut VmCtx, bits: u32) -> u64 {
    // SAFETY: JIT caller guarantees `ctx` is a valid active `*mut VmCtx` under an active `TrapFrameGuard`.
    unsafe {
        run_or_trap(ctx, || {
            let x = f32::from_bits(bits);
            if x.is_nan() {
                return Err(TrapCode::InvalidConversionToInteger);
            }
            if x <= -1.0_f32 || x >= 18_446_744_073_709_551_616.0_f32 {
                return Err(TrapCode::IntegerOverflow);
            }
            Ok(x.trunc() as u64)
        })
    }
}

pub(crate) unsafe extern "C" fn rt_i64_trunc_f64_s(ctx: *mut VmCtx, bits: u64) -> u64 {
    // SAFETY: JIT caller guarantees `ctx` is a valid active `*mut VmCtx` under an active `TrapFrameGuard`.
    unsafe {
        run_or_trap(ctx, || {
            let x = f64::from_bits(bits);
            if x.is_nan() {
                return Err(TrapCode::InvalidConversionToInteger);
            }
            if !(-9_223_372_036_854_775_808.0_f64..9_223_372_036_854_775_808.0_f64).contains(&x) {
                return Err(TrapCode::IntegerOverflow);
            }
            Ok((x.trunc() as i64) as u64)
        })
    }
}

pub(crate) unsafe extern "C" fn rt_i64_trunc_f64_u(ctx: *mut VmCtx, bits: u64) -> u64 {
    // SAFETY: JIT caller guarantees `ctx` is a valid active `*mut VmCtx` under an active `TrapFrameGuard`.
    unsafe {
        run_or_trap(ctx, || {
            let x = f64::from_bits(bits);
            if x.is_nan() {
                return Err(TrapCode::InvalidConversionToInteger);
            }
            if x <= -1.0_f64 || x >= 18_446_744_073_709_551_616.0_f64 {
                return Err(TrapCode::IntegerOverflow);
            }
            Ok(x.trunc() as u64)
        })
    }
}

pub(crate) extern "C" fn rt_i32_trunc_sat_f32_s(bits: u32) -> u32 {
    (f32::from_bits(bits) as i32) as u32
}
pub(crate) extern "C" fn rt_i32_trunc_sat_f32_u(bits: u32) -> u32 {
    f32::from_bits(bits) as u32
}
pub(crate) extern "C" fn rt_i32_trunc_sat_f64_s(bits: u64) -> u32 {
    (f64::from_bits(bits) as i32) as u32
}
pub(crate) extern "C" fn rt_i32_trunc_sat_f64_u(bits: u64) -> u32 {
    f64::from_bits(bits) as u32
}
pub(crate) extern "C" fn rt_i64_trunc_sat_f32_s(bits: u32) -> u64 {
    (f32::from_bits(bits) as i64) as u64
}
pub(crate) extern "C" fn rt_i64_trunc_sat_f32_u(bits: u32) -> u64 {
    f32::from_bits(bits) as u64
}
pub(crate) extern "C" fn rt_i64_trunc_sat_f64_s(bits: u64) -> u64 {
    (f64::from_bits(bits) as i64) as u64
}
pub(crate) extern "C" fn rt_i64_trunc_sat_f64_u(bits: u64) -> u64 {
    f64::from_bits(bits) as u64
}

pub(crate) extern "C" fn rt_f32_convert_i64_u(v: u64) -> u32 {
    (v as f32).to_bits()
}
pub(crate) extern "C" fn rt_f64_convert_i64_u(v: u64) -> u64 {
    (v as f64).to_bits()
}
