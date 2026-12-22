//! Dynamic guest-import trampoline, WASI 0.1 Preview1 runner, and iterative
//! Component Model plan instantiator (`wasm32` only).

use crate::async_abi::{YIELD_TAG_SYNC_SUBTASK_CANCEL, YIELD_TAG_WAIT_SET};
use crate::canon::lower_lowered_call_result;
use crate::component::{
    COMPONENT_CB_BASE, ComponentRuntime, DispatchStep, PlanStep, execute_start_call,
    finish_dispatch_step,
};
use crate::core_scan::scan_core_module;
use crate::host::{
    CoreVal, fiber_yield, guest_mem_write, module_call, module_compile, module_unload,
    wasm_ctl_instantiate,
};
use crate::plan::decode_plan;
use crate::preview1::{PreopenSpec, Preview1Fn, WasiPreview1Ctx, build_preview1_instantiate_req};
use crate::rt_ctx::{
    ActiveRuntime, ActiveRuntimeGuard, component_status, preview1_exit_code,
    try_with_component_mut, try_with_component_mut_if_present, try_with_preview1_mut,
    with_component_mut,
};
use crate::scheduler::{
    drive_poll_once, drive_until_sync_wait, drive_until_waitable_set, flush_deferred_lowers,
};

/// Executes a single host-import callback invoked from guest WASM code.
pub fn dispatch_guest_import(cb_id: i32, buf: &mut [u8]) -> i32 {
    if buf.len() < 8 {
        return -1;
    }
    let argc = u32::from_le_bytes([buf[0], buf[1], buf[2], buf[3]]) as usize;
    let retc = u32::from_le_bytes([buf[4], buf[5], buf[6], buf[7]]) as usize;
    if 8 + argc.max(retc) * 16 > buf.len() {
        return -1;
    }

    let mut args = Vec::with_capacity(argc);
    for i in 0..argc {
        let off = 8 + i * 16;
        let Some(v) = CoreVal::decode_slot(&buf[off..off + 16]) else {
            return -1;
        };
        args.push(v);
    }

    let id = cb_id as u32;
    if id < COMPONENT_CB_BASE {
        let Some(func) = Preview1Fn::from_id(id) else {
            return -1;
        };
        let res = try_with_preview1_mut(|ctx| ctx.dispatch(func, &args)).flatten();
        return match res {
            Some(errno) => {
                if retc >= 1 {
                    CoreVal::I32(i32::from(errno)).encode_slot(&mut buf[8..24]);
                }
                0
            }
            None => 1, // Cleanly aborts guest `_start` on `proc_exit`.
        };
    }

    let step = try_with_component_mut(|rt| rt.begin_dispatch_lowered(id, &args));
    let finished = match step {
        Ok(DispatchStep::CrossCall(prep)) => execute_cross_call(&prep),
        Ok(DispatchStep::FiberYieldWait {
            tag,
            handle,
            mem_id,
            retptr,
        }) => {
            let res = fiber_yield([tag, handle, 0, 0])
                .map_err(|cqe| format!("sub-fiber yield failed ({})", cqe.status));
            res.and_then(|words| {
                if tag == YIELD_TAG_WAIT_SET {
                    let mem = mem_id.ok_or_else(|| "missing waitable-set memory".to_owned())?;
                    let mut pair = [0u8; 8];
                    pair[0..4].copy_from_slice(&words[1].to_le_bytes());
                    pair[4..8].copy_from_slice(&words[2].to_le_bytes());
                    if !guest_mem_write(mem, retptr, &pair) {
                        return Err("guest memory write fault in waitable-set.wait".to_owned());
                    }
                    Ok(vec![CoreVal::I32(words[0] as i32)])
                } else {
                    Ok(vec![CoreVal::I32(words[0] as i32)])
                }
            })
        }
        Ok(DispatchStep::FiberYieldSyncCall {
            handle,
            child_task_id,
            caller_lower,
            result_ty,
            caller_retptr,
        }) => {
            // Use `YIELD_TAG_SYNC_SUBTASK_CANCEL` so `pick_next_task_step`
            // leaves the subtask intact until we read `return_val` and drop it.
            let res = fiber_yield([YIELD_TAG_SYNC_SUBTASK_CANCEL, handle, 0, 0])
                .map_err(|cqe| format!("sub-fiber yield failed ({})", cqe.status));
            res.and_then(|_| {
                let val = with_component_mut(|rt| {
                    let st = &mut rt.async_state;
                    let v = st
                        .tasks
                        .get_mut(&child_task_id)
                        .and_then(|t| t.return_val.take())
                        .or_else(|| {
                            st.subtasks
                                .get_mut(&handle)
                                .and_then(|sub| sub.host_result.take())
                        });
                    let _ = st.subtask_drop(handle);
                    v
                })
                .ok()
                .flatten();
                lower_lowered_call_result(
                    caller_lower,
                    result_ty.as_ref(),
                    val.as_ref(),
                    caller_retptr,
                )
            })
        }
        Ok(DispatchStep::DriveWaitableSet {
            ws_h,
            mem_id,
            retptr,
        }) => drive_until_waitable_set(ws_h, mem_id, retptr),
        Ok(DispatchStep::DrivePollOnce {
            ws_h,
            mem_id,
            retptr,
        }) => drive_poll_once(ws_h, mem_id, retptr),
        Ok(DispatchStep::DriveSyncWait {
            tag,
            handle,
            caller_lower,
            result_ty,
            caller_retptr,
        }) => drive_until_sync_wait(tag, handle, caller_lower, result_ty, caller_retptr),
        Ok(other) => finish_dispatch_step(other),
        Err(e) => Err(e),
    };

    // Flush any deferred Canonical ABI lowers (from synchronous
    // stream/future/subtask completions) outside `ACTIVE`'s borrow
    // before returning to the guest!
    let finished = match finished {
        Ok(rets) => flush_deferred_lowers().map(|()| rets),
        Err(e) => Err(e),
    };
    match finished {
        Ok(mut rets) => {
            while rets.len() < retc {
                rets.push(CoreVal::I32(0));
            }
            for (i, v) in rets.into_iter().take(retc).enumerate() {
                v.encode_slot(&mut buf[8 + i * 16..8 + (i + 1) * 16]);
            }
            0
        }
        Err(msg) => {
            try_with_component_mut_if_present(|rt| {
                if rt.exit_code.is_none() {
                    rt.trap_error = Some(msg);
                }
            });
            1
        }
    }
}

fn execute_cross_call(prep: &crate::component::PreparedCrossCall) -> Result<Vec<CoreVal>, String> {
    let lowered_args = crate::component::lower_cross_call_params(prep);
    let raw_res = match lowered_args {
        Ok(core_args) => crate::component::invoke_cross_callee(prep, &core_args),
        Err(e) => {
            try_with_component_mut_if_present(|rt| {
                rt.release_borrows(&prep.borrowed_handles);
                rt.reclaim_moved_own_handles(&prep.moved_own_handles);
            });
            Err(e)
        }
    };
    let validated = match raw_res {
        Ok(mut val) => try_with_component_mut(|rt| {
            rt.release_borrows(&prep.borrowed_handles);
            let ret_moved = if let (Some(rty), Some(v)) = (prep.sig.result.as_ref(), val.as_mut()) {
                crate::canon::validate_return_resource(&mut rt.resources, rty, v)?
            } else {
                Vec::new()
            };
            Ok((val, ret_moved))
        }),
        Err(e) => {
            try_with_component_mut_if_present(|rt| {
                rt.release_borrows(&prep.borrowed_handles);
            });
            Err(e)
        }
    };
    match validated {
        Ok((val, ret_moved)) => {
            let lowered = crate::component::finish_cross_call_lower(prep, val.as_ref());
            if lowered.is_err() && !ret_moved.is_empty() {
                try_with_component_mut_if_present(|rt| {
                    rt.reclaim_moved_own_handles(&ret_moved);
                });
            }
            lowered
        }
        Err(e) => Err(e),
    }
}

/// Compiles, instantiates, and executes a WASI 0.1 (`wasi_snapshot_preview1`) module.
pub fn run_preview1(
    export_name: &str,
    preopens: &[PreopenSpec],
    wasm: &[u8],
) -> Result<i32, String> {
    let meta = scan_core_module(wasm)
        .ok_or_else(|| "failed to scan WASI 0.1 core module imports/exports".to_owned())?;
    let req = build_preview1_instantiate_req(&meta)?;
    let mod_id = module_compile(wasm, true)
        .map_err(|st| format!("failed to compile WASI 0.1 module (ring status {st})"))?;

    struct ModuleUnloadGuard(u32);
    impl Drop for ModuleUnloadGuard {
        fn drop(&mut self) {
            module_unload(self.0);
        }
    }
    let _mod_guard = ModuleUnloadGuard(mod_id);
    let _rt_guard =
        ActiveRuntimeGuard::install(ActiveRuntime::Preview1(WasiPreview1Ctx::new(preopens)));

    let inst_exports = match wasm_ctl_instantiate(mod_id, &req) {
        Ok(e) => e,
        Err(cqe) => {
            if let Some(code) = preview1_exit_code() {
                return Ok(code);
            }
            return Err(format!(
                "failed to instantiate WASI 0.1 module (ring status {}, aux {})",
                cqe.status, cqe.aux
            ));
        }
    };

    let mut mem_id = 0u32;
    let mut entry_slot: Option<u32> = None;
    let mut init_slot: Option<u32> = None;
    for (exp_meta, &(kind, id)) in meta.exports.iter().zip(inst_exports.iter()) {
        if exp_meta.name == "memory" && kind == 1 {
            mem_id = id;
        }
        if exp_meta.name == export_name && kind == 0 {
            entry_slot = Some(id);
        }
        if exp_meta.name == "_initialize" && kind == 0 {
            init_slot = Some(id);
        }
    }
    let Some(slot) = entry_slot else {
        return Err(format!("WASI 0.1 module missing export `{export_name}`"));
    };

    try_with_preview1_mut(|ctx| ctx.mem_id = mem_id);

    // For WASI reactor modules exporting `_initialize`, invoke `_initialize`
    // once before calling any non-`_start` export.
    if let Some(init) = init_slot
        && export_name != "_start"
        && export_name != "_initialize"
        && let Err(cqe) = module_call(init, &[])
    {
        if let Some(code) = preview1_exit_code() {
            return Ok(code);
        }
        return Err(format!(
            "WASI 0.1 `_initialize` trapped (ring status {}, aux {})",
            cqe.status, cqe.aux
        ));
    }

    let call_res = module_call(slot, &[]);
    if let Some(code) = preview1_exit_code() {
        return Ok(code);
    }
    match call_res {
        Ok(_) => Ok(0),
        Err(cqe) => Err(format!(
            "WASI 0.1 `{export_name}` trapped (ring status {}, aux {})",
            cqe.status, cqe.aux
        )),
    }
}

/// Decodes and instantiates an SHCP v3 component plan, returning the RAII
/// [`ActiveRuntimeGuard`] (plus `Some(exit_code)` if a core/component `start`
/// function exited cleanly before returning).
pub fn instantiate_component_plan(
    preopens: Vec<PreopenSpec>,
    svc_handle: u32,
    plan_bytes: &[u8],
) -> Result<(ActiveRuntimeGuard, Option<i32>), String> {
    let plan = decode_plan(plan_bytes)?;
    // Install the runtime in `ACTIVE` BEFORE instantiating core modules so
    // any Core `start` or Component `start` function finds an active,
    // unborrowed runtime.
    let guard = ActiveRuntimeGuard::install(ActiveRuntime::Component(Box::new(
        ComponentRuntime::new(plan, preopens, svc_handle),
    )));

    loop {
        let step = with_component_mut(ComponentRuntime::advance_plan)?;
        match step {
            Ok(PlanStep::Finished) => return Ok((guard, None)),
            Ok(PlanStep::InstantiateCore(prep)) => {
                let raw_exports = match wasm_ctl_instantiate(prep.mod_id, &prep.req) {
                    Ok(exps) => exps,
                    Err(cqe) => {
                        let (exit_code, trap_err) = component_status();
                        if let Some(code) = exit_code {
                            return Ok((guard, Some(code)));
                        }
                        if let Some(err) = trap_err {
                            return Err(err);
                        }
                        return Err(format!(
                            "core module {} instantiate failed ({})",
                            prep.module_idx, cqe.status
                        ));
                    }
                };
                with_component_mut(|rt| {
                    rt.finish_core_instantiate(prep.scope_idx, &prep.export_names, &raw_exports);
                })?;
            }
            Ok(PlanStep::InvokeStart(prep)) => {
                let val = match execute_start_call(&prep) {
                    Ok(v) => v,
                    Err(err) => {
                        let (exit_code, trap_err) = component_status();
                        if let Some(code) = exit_code {
                            return Ok((guard, Some(code)));
                        }
                        return Err(trap_err.unwrap_or(err));
                    }
                };
                with_component_mut(|rt| {
                    rt.finish_start_call(prep.scope_idx, val, prep.expected_results);
                })?;
            }
            Err(e) => return Err(e),
        }
    }
}
