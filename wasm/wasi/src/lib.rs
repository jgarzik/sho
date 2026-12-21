//! Sandboxed pure-Rust WASI 0.1 (`wasi_snapshot_preview1`) and Component Model
//! Canonical ABI (`wasi:cli`, `wasi:io`, `wasi:clocks`, `wasi:random`) guest
//! runtime component for `shoken` / `shomado`.

pub mod canon;
pub mod component;
pub mod core_scan;
pub mod fs;
pub mod host;
pub mod http;
pub mod plan;
pub mod preview1;
pub mod resources;
pub mod sockets;
pub mod types;
pub mod wasi_core;

/// Boot payload mode constants sent over `in_handle` to `wasi_run`.
pub const BOOT_MODE_PREVIEW1: u8 = 0;
pub const BOOT_MODE_COMPONENT_PLAN: u8 = 1;
pub const BOOT_MODE_COMPONENT_SERVE: u8 = 2;

/// Guest ABI entry points and dynamic import trampolines (`wasm32` only).
#[cfg(target_arch = "wasm32")]
mod abi {
    use core::cell::RefCell;

    use crate::component::{
        COMPONENT_CB_BASE, ComponentRuntime, DispatchStep, PlanStep, execute_start_call,
        finish_dispatch_step,
    };
    use crate::core_scan::scan_core_module;
    use crate::host::{
        CoreVal, ipc_recv_all, ipc_send, module_call, module_compile, module_unload,
        wasm_ctl_instantiate,
    };
    use crate::plan::decode_plan;
    use crate::preview1::{
        PreopenSpec, Preview1Fn, WasiPreview1Ctx, build_preview1_instantiate_req, read_boot_bytes,
        read_boot_str, read_boot_u32,
    };
    use crate::{BOOT_MODE_COMPONENT_PLAN, BOOT_MODE_COMPONENT_SERVE, BOOT_MODE_PREVIEW1};

    enum ActiveRuntime {
        None,
        Preview1(WasiPreview1Ctx),
        Component(ComponentRuntime),
    }

    thread_local! {
        static ACTIVE: RefCell<ActiveRuntime> = const { RefCell::new(ActiveRuntime::None) };
    }

    fn send_reply(out_handle: u32, status: u8, exit_code: i32, msg: &str) {
        if out_handle == 0 {
            return;
        }
        let mut out = Vec::with_capacity(5 + msg.len());
        out.push(status);
        out.extend_from_slice(&exit_code.to_le_bytes());
        out.extend_from_slice(msg.as_bytes());
        let _ = ipc_send(out_handle, &out);
    }

    #[unsafe(no_mangle)]
    pub extern "C" fn __sho_wasm_alloc(len: i32) -> i32 {
        let size = (len as usize).max(1);
        let Ok(layout) = core::alloc::Layout::from_size_align(size, 8) else {
            return 0;
        };
        // SAFETY: non-zero size with valid 8-byte alignment.
        let ptr = unsafe { std::alloc::alloc_zeroed(layout) };
        ptr as i32
    }

    #[unsafe(no_mangle)]
    pub extern "C" fn __sho_wasm_free(ptr: i32, len: i32) {
        if ptr == 0 {
            return;
        }
        let size = (len as usize).max(1);
        if let Ok(layout) = core::alloc::Layout::from_size_align(size, 8) {
            // SAFETY: matches allocation created by `__sho_wasm_alloc`.
            unsafe { std::alloc::dealloc(ptr as *mut u8, layout) };
        }
    }

    #[unsafe(no_mangle)]
    pub extern "C" fn __sho_wasm_js_import(cb_id: i32, buf_ptr: i32, buf_len: i32) -> i32 {
        let len = buf_len as usize;
        if buf_ptr == 0 || len < 8 {
            return -1;
        }
        // SAFETY: `shoken` allocated `[buf_ptr, buf_ptr + len)` via `__sho_wasm_alloc`.
        let buf = unsafe { core::slice::from_raw_parts_mut(buf_ptr as *mut u8, len) };
        let argc = u32::from_le_bytes([buf[0], buf[1], buf[2], buf[3]]) as usize;
        let retc = u32::from_le_bytes([buf[4], buf[5], buf[6], buf[7]]) as usize;
        if 8 + argc.max(retc) * 16 > len {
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
            let res = ACTIVE.with(|cell| {
                let Ok(mut guard) = cell.try_borrow_mut() else {
                    return None;
                };
                match &mut *guard {
                    ActiveRuntime::Preview1(ctx) => ctx.dispatch(func, &args),
                    _ => None,
                }
            });
            match res {
                Some(errno) => {
                    if retc >= 1 {
                        CoreVal::I32(i32::from(errno)).encode_slot(&mut buf[8..24]);
                    }
                    0
                }
                None => 1, // Cleanly aborts guest `_start` on `proc_exit`.
            }
        } else {
            let step = ACTIVE.with(|cell| {
                let Ok(mut guard) = cell.try_borrow_mut() else {
                    return Err("re-entrant component runtime borrow".to_owned());
                };
                match &mut *guard {
                    ActiveRuntime::Component(rt) => rt.begin_dispatch_lowered(id, &args),
                    _ => Err("component runtime unavailable".to_owned()),
                }
            });
            let finished = match step {
                Ok(DispatchStep::CrossCall(prep)) => {
                    let lowered_args = crate::component::lower_cross_call_params(&prep);
                    let raw_res = match lowered_args {
                        Ok(core_args) => crate::component::invoke_cross_callee(&prep, &core_args),
                        Err(e) => {
                            ACTIVE.with(|cell| {
                                if let Ok(mut guard) = cell.try_borrow_mut()
                                    && let ActiveRuntime::Component(rt) = &mut *guard
                                {
                                    rt.release_borrows(&prep.borrowed_handles);
                                    rt.reclaim_moved_own_handles(&prep.moved_own_handles);
                                }
                            });
                            Err(e)
                        }
                    };
                    let validated = match raw_res {
                        Ok(mut val) => ACTIVE.with(|cell| {
                            let Ok(mut guard) = cell.try_borrow_mut() else {
                                return Err("re-entrant component runtime borrow".to_owned());
                            };
                            if let ActiveRuntime::Component(rt) = &mut *guard {
                                rt.release_borrows(&prep.borrowed_handles);
                                let ret_moved = if let (Some(rty), Some(v)) =
                                    (prep.sig.result.as_ref(), val.as_mut())
                                {
                                    crate::canon::validate_return_resource(
                                        &mut rt.resources,
                                        rty,
                                        v,
                                    )?
                                } else {
                                    Vec::new()
                                };
                                Ok((val, ret_moved))
                            } else {
                                Ok((val, Vec::new()))
                            }
                        }),
                        Err(e) => {
                            ACTIVE.with(|cell| {
                                if let Ok(mut guard) = cell.try_borrow_mut()
                                    && let ActiveRuntime::Component(rt) = &mut *guard
                                {
                                    rt.release_borrows(&prep.borrowed_handles);
                                }
                            });
                            Err(e)
                        }
                    };
                    match validated {
                        Ok((val, ret_moved)) => {
                            let lowered =
                                crate::component::finish_cross_call_lower(&prep, val.as_ref());
                            if lowered.is_err() && !ret_moved.is_empty() {
                                ACTIVE.with(|cell| {
                                    if let Ok(mut guard) = cell.try_borrow_mut()
                                        && let ActiveRuntime::Component(rt) = &mut *guard
                                    {
                                        rt.reclaim_moved_own_handles(&ret_moved);
                                    }
                                });
                            }
                            lowered
                        }
                        Err(e) => Err(e),
                    }
                }
                Ok(other) => finish_dispatch_step(other),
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
                    ACTIVE.with(|cell| {
                        if let Ok(mut guard) = cell.try_borrow_mut()
                            && let ActiveRuntime::Component(rt) = &mut *guard
                            && rt.exit_code.is_none()
                        {
                            rt.trap_error = Some(msg);
                        }
                    });
                    1
                }
            }
        }
    }

    fn run_preview1(
        export_name: &str,
        preopens: &[PreopenSpec],
        wasm: &[u8],
    ) -> Result<i32, String> {
        let meta = scan_core_module(wasm)
            .ok_or_else(|| "failed to scan WASI 0.1 core module imports/exports".to_owned())?;
        let req = build_preview1_instantiate_req(&meta)?;
        let mod_id = module_compile(wasm, true)
            .map_err(|st| format!("failed to compile WASI 0.1 module (ring status {st})"))?;

        ACTIVE.with(|c| {
            *c.borrow_mut() = ActiveRuntime::Preview1(WasiPreview1Ctx::new(preopens));
        });

        let inst_exports = match wasm_ctl_instantiate(mod_id, &req) {
            Ok(e) => e,
            Err(cqe) => {
                let exit_code = ACTIVE.with(|c| {
                    let mut g = c.borrow_mut();
                    let code = match &*g {
                        ActiveRuntime::Preview1(ctx) => ctx.exit_code,
                        _ => None,
                    };
                    *g = ActiveRuntime::None;
                    code
                });
                module_unload(mod_id);
                if let Some(code) = exit_code {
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
            ACTIVE.with(|c| *c.borrow_mut() = ActiveRuntime::None);
            module_unload(mod_id);
            return Err(format!("WASI 0.1 module missing export `{export_name}`"));
        };

        ACTIVE.with(|c| {
            if let ActiveRuntime::Preview1(ctx) = &mut *c.borrow_mut() {
                ctx.mem_id = mem_id;
            }
        });

        // For WASI reactor modules exporting `_initialize`, invoke `_initialize`
        // once before calling any non-`_start` export.
        if let Some(init) = init_slot
            && export_name != "_start"
            && export_name != "_initialize"
            && let Err(cqe) = module_call(init, &[])
        {
            let exit_code = ACTIVE.with(|c| {
                let mut g = c.borrow_mut();
                let code = match &*g {
                    ActiveRuntime::Preview1(ctx) => ctx.exit_code,
                    _ => None,
                };
                *g = ActiveRuntime::None;
                code
            });
            module_unload(mod_id);
            if let Some(code) = exit_code {
                return Ok(code);
            }
            return Err(format!(
                "WASI 0.1 `_initialize` trapped (ring status {}, aux {})",
                cqe.status, cqe.aux
            ));
        }

        let call_res = module_call(slot, &[]);
        let exit_code = ACTIVE.with(|c| {
            let mut g = c.borrow_mut();
            let code = match &*g {
                ActiveRuntime::Preview1(ctx) => ctx.exit_code,
                _ => None,
            };
            *g = ActiveRuntime::None;
            code
        });
        module_unload(mod_id);

        if let Some(code) = exit_code {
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

    fn instantiate_component_plan(
        preopens: Vec<PreopenSpec>,
        svc_handle: u32,
        plan_bytes: &[u8],
    ) -> Result<Option<i32>, String> {
        let plan = decode_plan(plan_bytes)?;
        // Install the runtime in `ACTIVE` BEFORE instantiating core modules so
        // any Core `start` or Component `start` function finds an active,
        // unborrowed runtime.
        ACTIVE.with(|c| {
            *c.borrow_mut() =
                ActiveRuntime::Component(ComponentRuntime::new(plan, preopens, svc_handle))
        });

        loop {
            let step = ACTIVE.with(|c| {
                let mut g = c.borrow_mut();
                match &mut *g {
                    ActiveRuntime::Component(rt) => rt.advance_plan(),
                    _ => Err("component runtime unavailable".to_owned()),
                }
            });
            match step {
                Ok(PlanStep::Finished) => return Ok(None),
                Ok(PlanStep::InstantiateCore(prep)) => {
                    let raw_exports = match wasm_ctl_instantiate(prep.mod_id, &prep.req) {
                        Ok(exps) => exps,
                        Err(cqe) => {
                            let (exit_code, trap_err) = ACTIVE.with(|c| {
                                let mut g = c.borrow_mut();
                                let out = match &*g {
                                    ActiveRuntime::Component(rt) => {
                                        (rt.exit_code, rt.trap_error.clone())
                                    }
                                    _ => (None, None),
                                };
                                *g = ActiveRuntime::None;
                                out
                            });
                            if let Some(code) = exit_code {
                                return Ok(Some(code));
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
                    ACTIVE.with(|c| {
                        if let ActiveRuntime::Component(rt) = &mut *c.borrow_mut() {
                            rt.finish_core_instantiate(
                                prep.scope_idx,
                                &prep.export_names,
                                &raw_exports,
                            );
                        }
                    });
                }
                Ok(PlanStep::InvokeStart(prep)) => {
                    let val = match execute_start_call(&prep) {
                        Ok(v) => v,
                        Err(err) => {
                            let (exit_code, trap_err) = ACTIVE.with(|c| {
                                let mut g = c.borrow_mut();
                                let out = match &*g {
                                    ActiveRuntime::Component(rt) => {
                                        (rt.exit_code, rt.trap_error.clone())
                                    }
                                    _ => (None, None),
                                };
                                *g = ActiveRuntime::None;
                                out
                            });
                            if let Some(code) = exit_code {
                                return Ok(Some(code));
                            }
                            return Err(trap_err.unwrap_or(err));
                        }
                    };
                    ACTIVE.with(|c| {
                        if let ActiveRuntime::Component(rt) = &mut *c.borrow_mut() {
                            rt.finish_start_call(prep.scope_idx, val, prep.expected_results);
                        }
                    });
                }
                Err(e) => {
                    ACTIVE.with(|c| *c.borrow_mut() = ActiveRuntime::None);
                    return Err(e);
                }
            }
        }
    }

    fn run_component_plan(
        export_name: &str,
        preopens: Vec<PreopenSpec>,
        svc_handle: u32,
        plan_bytes: &[u8],
    ) -> Result<i32, String> {
        if let Some(early_exit) = instantiate_component_plan(preopens, svc_handle, plan_bytes)? {
            return Ok(early_exit);
        }

        let (run_slot, post_return_slot, returns_result) = ACTIVE.with(|c| {
            let g = c.borrow();
            match &*g {
                ActiveRuntime::Component(rt) => rt.resolve_run_slots(export_name),
                _ => Err("component runtime unavailable".to_owned()),
            }
        })?;

        let call_res = module_call(run_slot, &[]);
        if let Some(pr_slot) = post_return_slot
            && let Ok(ref vals) = call_res
        {
            let _ = module_call(pr_slot, vals);
        }

        let (exit_code, trap_err) = ACTIVE.with(|c| {
            let mut g = c.borrow_mut();
            let out = match &*g {
                ActiveRuntime::Component(rt) => (rt.exit_code, rt.trap_error.clone()),
                _ => (None, None),
            };
            *g = ActiveRuntime::None;
            out
        });

        if let Some(code) = exit_code {
            return Ok(code);
        }
        if let Some(err) = trap_err {
            return Err(err);
        }
        match call_res {
            Ok(vals) => {
                let code = if returns_result {
                    match vals.first() {
                        Some(CoreVal::I32(0)) | None => 0,
                        Some(CoreVal::I32(_)) => 1,
                        _ => 0,
                    }
                } else {
                    0
                };
                Ok(code)
            }
            Err(cqe) => Err(format!(
                "component execution trapped (ring status {}, aux {})",
                cqe.status, cqe.aux
            )),
        }
    }

    fn serve_component_http(
        bind_addr: &str,
        preopens: Vec<PreopenSpec>,
        svc_handle: u32,
        reuse_port: bool,
        max_requests: u32,
        out_handle: u32,
        plan_bytes: &[u8],
    ) -> Result<i32, String> {
        if let Some(early_exit) = instantiate_component_plan(preopens, svc_handle, plan_bytes)? {
            return Ok(early_exit);
        }
        let (handle_slot, post_return_slot) = ACTIVE.with(|c| {
            let g = c.borrow();
            match &*g {
                ActiveRuntime::Component(rt) => rt.resolve_http_incoming_handler(),
                _ => Err("component runtime unavailable".to_owned()),
            }
        })?;
        let (listener_cap, bound_port) = crate::http::bind_http_listener(bind_addr, reuse_port)?;
        // Notify host that listener is bound & ready with status=2 + bound_port.
        if out_handle != 0 {
            let mut ready = [0u8; 5];
            ready[0] = 2;
            ready[1..3].copy_from_slice(&bound_port.to_le_bytes());
            let _ = ipc_send(out_handle, &ready);
        }

        let mut handled = 0u32;
        let mut loop_err: Option<String> = None;
        loop {
            if max_requests != 0 && handled >= max_requests {
                break;
            }
            let (client_cap, parsed_req) = match crate::http::accept_http_client(listener_cap) {
                Ok(v) => v,
                Err(crate::http::AcceptError::ClientRequest) => {
                    if max_requests != 0 {
                        handled += 1;
                    }
                    continue;
                }
                Err(crate::http::AcceptError::Listener(status)) => {
                    if matches!(
                        status,
                        crate::host::RING_EPERM
                            | crate::host::RING_ECLOSED
                            | crate::host::RING_EINVAL
                            | crate::host::RING_ENOENT
                    ) {
                        loop_err = Some(format!("HTTP listener accept failed ({status})"));
                        break;
                    }
                    if max_requests != 0 {
                        handled += 1;
                    }
                    // Brief 10 ms backoff on transient accept errors (e.g. EMFILE)
                    // so --serve never busy-spins at 100% CPU.
                    let _ = crate::host::ring_submit_one(crate::host::GuestSqe {
                        opcode: crate::host::OP_TIMEOUT,
                        arg: 10_000_000,
                        ..crate::host::GuestSqe::default()
                    });
                    continue;
                }
            };
            let inserted = ACTIVE.with(|c| {
                let mut g = c.borrow_mut();
                let ActiveRuntime::Component(rt) = &mut *g else {
                    return Err("component runtime unavailable".to_owned());
                };
                let req_h =
                    rt.resources
                        .insert(crate::resources::HostResource::HttpIncomingRequest {
                            method: parsed_req.method,
                            scheme: Some(crate::resources::HttpScheme::Http),
                            authority: parsed_req.authority,
                            path_with_query: Some(parsed_req.path_with_query),
                            headers: parsed_req.headers,
                            body: Some(parsed_req.body),
                            trailers: parsed_req.trailers,
                        })?;
                let slot_id = rt.alloc_http_response_slot();
                let outparam_h = match rt
                    .resources
                    .insert(crate::resources::HostResource::HttpResponseOutparam { slot_id })
                {
                    Ok(h) => h,
                    Err(e) => {
                        let _ = rt.resources.drop_handle(req_h);
                        return Err(e);
                    }
                };
                Ok((req_h, outparam_h, slot_id))
            });
            let (req_h, outparam_h, slot_id) = match inserted {
                Ok(v) => v,
                Err(e) => {
                    let _ = crate::host::ring_submit_one(crate::host::GuestSqe {
                        opcode: crate::host::OP_IO_CLOSE,
                        handle: client_cap,
                        ..crate::host::GuestSqe::default()
                    });
                    loop_err = Some(e);
                    break;
                }
            };

            let call_res = module_call(
                handle_slot,
                &[CoreVal::I32(req_h as i32), CoreVal::I32(outparam_h as i32)],
            );
            if let Some(pr) = post_return_slot
                && let Ok(ref vals) = call_res
            {
                let _ = module_call(pr, vals);
            }

            let wire_resp = ACTIVE.with(|c| {
                let mut g = c.borrow_mut();
                let ActiveRuntime::Component(rt) = &mut *g else {
                    return crate::http::serialize_http1_response(500, &[], b"runtime error");
                };
                // Clean up unconsumed request/outparam handles if handler didn't drop them.
                let _ = rt.resources.drop_handle(req_h);
                let _ = rt.resources.drop_handle(outparam_h);
                match rt.pending_http_responses.remove(&slot_id) {
                    Some(Ok(done)) => {
                        let body = rt
                            .stream_buffers
                            .remove(&done.body_buf_id)
                            .unwrap_or_default();
                        let trailers = rt.stream_trailers.remove(&done.body_buf_id);
                        crate::http::serialize_http1_response_with_trailers(
                            done.status,
                            &done.headers,
                            &body,
                            trailers.as_deref(),
                        )
                    }
                    _ => crate::http::serialize_http1_response(
                        500,
                        &[],
                        b"incoming-handler did not set response",
                    ),
                }
            });
            crate::http::write_and_close_http_client(client_cap, &wire_resp);
            handled = handled.saturating_add(1);
        }

        let _ = crate::host::ring_submit_one(crate::host::GuestSqe {
            opcode: crate::host::OP_IO_CLOSE,
            handle: listener_cap,
            ..crate::host::GuestSqe::default()
        });
        ACTIVE.with(|c| *c.borrow_mut() = ActiveRuntime::None);
        if let Some(err) = loop_err {
            return Err(err);
        }
        Ok(0)
    }

    fn ensure_indirect_table() {
        fn noop() {}
        let f: fn() = core::hint::black_box(noop);
        f();
    }

    /// Main guest entry point executed inside a `shoken` domain.
    #[unsafe(no_mangle)]
    pub extern "C" fn wasi_run(in_handle: i32, out_handle: i32) -> i32 {
        ensure_indirect_table();
        let in_h = in_handle as u32;
        let out_h = out_handle as u32;
        let boot = match ipc_recv_all(in_h) {
            Ok(b) => b,
            Err(st) => {
                send_reply(
                    out_h,
                    1,
                    1,
                    &format!("failed to receive WASI boot payload ({st})"),
                );
                return 1;
            }
        };
        if boot.is_empty() {
            send_reply(out_h, 1, 1, "empty WASI boot payload");
            return 1;
        }
        let mode = boot[0];
        let mut pos = 1usize;
        let Some(export_name) = read_boot_str(&boot, &mut pos) else {
            send_reply(out_h, 1, 1, "malformed WASI boot export name");
            return 1;
        };
        let Some(preopen_count) = read_boot_u32(&boot, &mut pos) else {
            send_reply(out_h, 1, 1, "malformed WASI boot preopen count");
            return 1;
        };
        let mut preopens = Vec::with_capacity(preopen_count.min(256) as usize);
        for _ in 0..preopen_count {
            let Some(cap_handle) = read_boot_u32(&boot, &mut pos) else {
                send_reply(out_h, 1, 1, "malformed WASI preopen cap");
                return 1;
            };
            let Some(&ro) = boot.get(pos) else {
                send_reply(out_h, 1, 1, "malformed WASI preopen readonly flag");
                return 1;
            };
            pos += 1;
            let Some(guest_path) = read_boot_str(&boot, &mut pos) else {
                send_reply(out_h, 1, 1, "malformed WASI preopen path");
                return 1;
            };
            preopens.push(PreopenSpec {
                cap_handle,
                readonly: ro != 0,
                guest_path,
            });
        }
        let Some(payload) = read_boot_bytes(&boot, &mut pos) else {
            send_reply(out_h, 1, 1, "malformed WASI payload bytes");
            return 1;
        };
        let svc_handle = read_boot_u32(&boot, &mut pos).unwrap_or(0);
        let serve_reuse_port = boot.get(pos).copied().unwrap_or(0) != 0;
        if pos < boot.len() {
            pos += 1;
        }
        let serve_max_requests = read_boot_u32(&boot, &mut pos).unwrap_or(0);

        let result = match mode {
            BOOT_MODE_PREVIEW1 => run_preview1(&export_name, &preopens, payload),
            BOOT_MODE_COMPONENT_PLAN => {
                run_component_plan(&export_name, preopens, svc_handle, payload)
            }
            BOOT_MODE_COMPONENT_SERVE => serve_component_http(
                &export_name,
                preopens,
                svc_handle,
                serve_reuse_port,
                serve_max_requests,
                out_h,
                payload,
            ),
            other => Err(format!("unknown WASI boot mode {other}")),
        };
        match result {
            Ok(code) => {
                send_reply(out_h, 0, code, "");
                code
            }
            Err(msg) => {
                send_reply(out_h, 1, 1, &msg);
                1
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use crate::canon::{
        CanonVal, FlatType, ResolvedType, flatten_type, size_align, validate_and_borrow_resources,
    };
    use crate::component::strip_interface_version;
    use crate::core_scan::scan_core_module;
    use crate::plan::PlanPrim;
    use crate::preview1::Preview1Fn;
    use crate::resources::{HostResource, ResourceTable};
    use crate::types::{
        ERRNO_BADF, ERRNO_NOENT, ERRNO_NOTCAPABLE, FILETYPE_REGULAR_FILE, linux_errno_to_wasi,
        stat88_to_wasi_filestat,
    };

    #[test]
    fn preview1_fn_roundtrip_all_46_entries() {
        for id in 1..=46u32 {
            assert!(Preview1Fn::from_id(id).is_some(), "missing id {id}");
        }
        assert!(Preview1Fn::from_id(0).is_none());
        assert!(Preview1Fn::from_id(47).is_none());
        assert_eq!(Preview1Fn::from_name("fd_write"), Some(Preview1Fn::FdWrite));
        assert_eq!(
            Preview1Fn::from_name("poll_oneoff"),
            Some(Preview1Fn::PollOneoff)
        );
        assert_eq!(
            Preview1Fn::from_name("sock_accept"),
            Some(Preview1Fn::SockAccept)
        );
    }

    #[test]
    fn stat88_and_errno_translation() {
        assert_eq!(linux_errno_to_wasi(2), ERRNO_NOENT);
        assert_eq!(linux_errno_to_wasi(9), ERRNO_BADF);
        assert_eq!(
            crate::types::cqe_to_wasi_errno(crate::host::GuestCqe {
                user_data: 0,
                status: crate::host::RING_EPERM,
                aux: 0
            }),
            ERRNO_NOTCAPABLE
        );

        let mut raw = [0u8; 88];
        raw[0..8].copy_from_slice(&4096u64.to_le_bytes()); // size
        raw[8..16].copy_from_slice(&77u64.to_le_bytes()); // ino
        raw[16..24].copy_from_slice(&99u64.to_le_bytes()); // dev
        raw[24..28].copy_from_slice(&2u32.to_le_bytes()); // nlink
        raw[28..32].copy_from_slice(&0o100644u32.to_le_bytes()); // regular file
        raw[52..60].copy_from_slice(&10i64.to_le_bytes()); // mtime sec
        raw[60..64].copy_from_slice(&500u32.to_le_bytes()); // mtime nsec

        let st = stat88_to_wasi_filestat(&raw);
        assert_eq!(u64::from_le_bytes(st[0..8].try_into().unwrap()), 99);
        assert_eq!(u64::from_le_bytes(st[8..16].try_into().unwrap()), 77);
        assert_eq!(st[16], FILETYPE_REGULAR_FILE);
        assert_eq!(u64::from_le_bytes(st[24..32].try_into().unwrap()), 2);
        assert_eq!(u64::from_le_bytes(st[32..40].try_into().unwrap()), 4096);
        assert_eq!(
            u64::from_le_bytes(st[48..56].try_into().unwrap()),
            10_000_000_500
        );
    }

    #[test]
    fn resource_table_tracks_borrows_and_prevents_drop_while_borrowed() {
        let mut tbl = ResourceTable::default();
        let h = tbl.insert(HostResource::io_error("boom")).expect("insert");
        assert!(h >= 1);
        tbl.borrow_enter(h).unwrap();
        assert!(tbl.drop_handle(h).is_err());
        tbl.borrow_exit(h);
        assert!(tbl.drop_handle(h).is_ok());
        assert!(tbl.drop_handle(h).is_err());
    }

    #[test]
    fn canonical_abi_layout_flattening_and_own_move_semantics() {
        // Record { a: u8, b: u64, c: string } -> align 8, offsets 0, 8, 16 -> size 24.
        let rec = ResolvedType::Record(vec![
            ResolvedType::Prim(PlanPrim::U8),
            ResolvedType::Prim(PlanPrim::U64),
            ResolvedType::Prim(PlanPrim::String),
        ]);
        assert_eq!(size_align(&rec).unwrap(), (24, 8));
        assert_eq!(
            flatten_type(&rec),
            vec![FlatType::I32, FlatType::I64, FlatType::I32, FlatType::I32]
        );

        // Variant [none, f32, i64] -> disc 1, align 8, payload_off 8, size 16, flat [I32, I64].
        let var = ResolvedType::Variant(vec![
            None,
            Some(ResolvedType::Prim(PlanPrim::F32)),
            Some(ResolvedType::Prim(PlanPrim::S64)),
        ]);
        assert_eq!(size_align(&var).unwrap(), (16, 8));
        assert_eq!(flatten_type(&var), vec![FlatType::I32, FlatType::I64]);

        // Flags(40) -> 2 words (8 bytes, align 4).
        assert_eq!(size_align(&ResolvedType::Flags(40)).unwrap(), (8, 4));
        assert_eq!(
            flatten_type(&ResolvedType::Flags(40)),
            vec![FlatType::I32, FlatType::I32]
        );

        use crate::canon::{BorrowGuard, ResourceExpectation, validate_return_resource};
        // Linear move semantics for `Own` and borrow guard for `Borrow`.
        let mut tbl = ResourceTable::default();
        let h = tbl
            .insert(HostResource::Guest {
                type_id: 7,
                rep: 42,
                dtor_slot: None,
            })
            .unwrap();
        let mut vals = vec![CanonVal::Own(h)];
        let mut borrowed = Vec::new();
        let exp_rt = ResourceExpectation::Runtime {
            type_id: 7,
            defining_scope: Some(2),
        };
        let moved = validate_and_borrow_resources(
            &mut tbl,
            1,
            &[ResolvedType::Own(exp_rt)],
            &mut vals,
            &mut borrowed,
        )
        .unwrap();
        let CanonVal::Own(new_h) = vals[0] else {
            unreachable!();
        };
        assert_eq!(moved, vec![new_h]);
        assert_ne!(new_h, h);
        assert!(tbl.get(h).is_none());
        assert!(tbl.get(new_h).is_some());

        // Borrow targeting defining scope lowers `rep` directly (42) and lends `new_h`.
        let mut b_def = vec![CanonVal::Borrow(new_h)];
        let mut b_guards = Vec::new();
        validate_and_borrow_resources(
            &mut tbl,
            2,
            &[ResolvedType::Borrow(exp_rt)],
            &mut b_def,
            &mut b_guards,
        )
        .unwrap();
        assert_eq!(b_def[0], CanonVal::Borrow(42));
        assert_eq!(
            b_guards,
            vec![BorrowGuard::DirectRep {
                owner_handle: new_h
            }]
        );
        assert!(tbl.drop_handle(new_h).is_err());
        tbl.borrow_exit(new_h);

        // Borrow targeting non-defining scope creates a distinct borrow handle that
        // `drop_resource_matching` drops cleanly without dropping the owner.
        let mut b_nondef = vec![CanonVal::Borrow(new_h)];
        let mut b_guards2 = Vec::new();
        validate_and_borrow_resources(
            &mut tbl,
            3,
            &[ResolvedType::Borrow(exp_rt)],
            &mut b_nondef,
            &mut b_guards2,
        )
        .unwrap();
        let CanonVal::Borrow(bh) = b_nondef[0] else {
            unreachable!();
        };
        assert_ne!(bh, new_h);
        assert!(tbl.drop_handle(new_h).is_err());
        // Dropping the borrow handle returns Ok(None) and releases lend_count on owner.
        assert!(tbl.drop_resource_matching(bh, |_| true).unwrap().is_none());
        assert!(!tbl.is_borrowed_out(new_h));

        // Type mismatch rejected (runtime & host resources).
        let mut bad = vec![CanonVal::Borrow(new_h)];
        assert!(
            validate_and_borrow_resources(
                &mut tbl,
                1,
                &[ResolvedType::Borrow(ResourceExpectation::Runtime {
                    type_id: 9,
                    defining_scope: None,
                })],
                &mut bad,
                &mut borrowed
            )
            .is_err()
        );
        assert!(
            validate_and_borrow_resources(
                &mut tbl,
                1,
                &[ResolvedType::Borrow(ResourceExpectation::Host(
                    crate::plan::HostResourceKind::Descriptor
                ))],
                &mut bad,
                &mut borrowed
            )
            .is_err()
        );
        // Returned own<T> is moved to a fresh handle; returned borrow<T> is rejected.
        let mut ret_own = CanonVal::Own(new_h);
        validate_return_resource(&mut tbl, &ResolvedType::Own(exp_rt), &mut ret_own).unwrap();
        let CanonVal::Own(ret_h) = ret_own else {
            unreachable!();
        };
        assert_ne!(ret_h, new_h);
        assert!(tbl.get(new_h).is_none());
        let mut ret_borrow = CanonVal::Borrow(ret_h);
        assert!(
            validate_return_resource(&mut tbl, &ResolvedType::Borrow(exp_rt), &mut ret_borrow)
                .is_err()
        );
    }

    #[test]
    fn wasi_fs_errno_and_descriptor_type_mappings() {
        use crate::fs::{
            FS_ERR_EXIST, FS_ERR_NO_ENTRY, FS_ERR_NOT_DIRECTORY, FS_ERR_NOT_PERMITTED,
            linux_errno_to_fs_error, mode_to_descriptor_type,
        };
        assert_eq!(linux_errno_to_fs_error(1), FS_ERR_NOT_PERMITTED);
        assert_eq!(linux_errno_to_fs_error(2), FS_ERR_NO_ENTRY);
        assert_eq!(linux_errno_to_fs_error(17), FS_ERR_EXIST);
        assert_eq!(linux_errno_to_fs_error(20), FS_ERR_NOT_DIRECTORY);
        assert_eq!(mode_to_descriptor_type(0o040755), 3); // directory
        assert_eq!(mode_to_descriptor_type(0o100644), 6); // regular-file
        assert_eq!(mode_to_descriptor_type(0o120777), 5); // symbolic-link
    }

    #[test]
    fn wasi_sockets_wire_and_errno_mappings() {
        use crate::sockets::{
            SOCK_ERR_ACCESS_DENIED, SOCK_ERR_ADDRESS_IN_USE, SOCK_ERR_CONNECTION_REFUSED,
            SOCK_ERR_WOULD_BLOCK, linux_errno_to_sock_error, wire_to_wasi_ip,
            wire_to_wasi_sockaddr,
        };
        assert_eq!(linux_errno_to_sock_error(13), SOCK_ERR_ACCESS_DENIED);
        assert_eq!(linux_errno_to_sock_error(11), SOCK_ERR_WOULD_BLOCK);
        assert_eq!(linux_errno_to_sock_error(98), SOCK_ERR_ADDRESS_IN_USE);
        assert_eq!(linux_errno_to_sock_error(111), SOCK_ERR_CONNECTION_REFUSED);

        // IPv4 127.0.0.1:8080 wire format: [1, 0, port_lo, port_hi, 127, 0, 0, 1]
        let port = 8080u16.to_le_bytes();
        let v4_wire = [1, 0, port[0], port[1], 127, 0, 0, 1];
        let sa = wire_to_wasi_sockaddr(&v4_wire).expect("v4 sockaddr");
        assert_eq!(sa[0], 0); // ipv4
        assert_eq!(u16::from_le_bytes([sa[4], sa[5]]), 8080);
        assert_eq!(&sa[6..10], &[127, 0, 0, 1]);

        let ip = wire_to_wasi_ip(&v4_wire).expect("v4 ip");
        assert_eq!(ip[0], 0);
        assert_eq!(&ip[2..6], &[127, 0, 0, 1]);
    }

    #[test]
    fn wasi_http_parser_serializer_and_header_validation() {
        use crate::http::{
            is_valid_header_name, is_valid_header_value, parse_authority, parse_http1_request,
            parse_http1_response, serialize_http1_response,
        };

        assert!(is_valid_header_name("x-custom-header"));
        assert!(!is_valid_header_name("bad header"));
        assert!(is_valid_header_value(b"ok-value"));
        assert!(!is_valid_header_value(b"bad\r\nInjected: 1"));

        assert_eq!(
            parse_authority("example.com:8443", 443).unwrap(),
            ("example.com".to_owned(), 8443)
        );
        assert_eq!(
            parse_authority("[::1]:8080", 80).unwrap(),
            ("::1".to_owned(), 8080)
        );
        // Reject malformed authorities: empty host, signed port, non-IPv6 brackets.
        assert!(parse_authority("", 80).is_err());
        assert!(parse_authority(":8080", 80).is_err());
        assert!(parse_authority("[]:8080", 80).is_err());
        assert!(parse_authority("example.com:+80", 80).is_err());
        assert!(parse_authority("[example.com]:80", 80).is_err());

        // Chunked response with trailers
        let raw = b"HTTP/1.1 200 OK\r\nTransfer-Encoding: chunked\r\nX-Test: yes\r\n\r\n5\r\nhello\r\n6\r\n world\r\n0\r\nX-Trail: end\r\n\r\n";
        let (status, hdrs, body, trailers) = parse_http1_response(raw).expect("parse chunked");
        assert_eq!(status, 200);
        assert_eq!(body, b"hello world");
        assert!(hdrs.iter().any(|(k, v)| k == "x-test" && v == b"yes"));
        assert_eq!(
            trailers.unwrap(),
            vec![("x-trail".to_owned(), b"end".to_vec())]
        );

        // Smuggling regressions: bare LF in value, signed chunk size, duplicate TE, missing/dup Host.
        assert!(
            parse_http1_request(b"GET / HTTP/1.1\r\nHost: a\r\nX-A: v\nInjected: 1\r\n\r\n")
                .is_err()
        );
        assert!(
            parse_http1_response(
                b"HTTP/1.1 200 OK\r\nTransfer-Encoding: chunked\r\n\r\n+5\r\nhello\r\n0\r\n\r\n"
            )
            .is_err()
        );
        assert!(
            parse_http1_request(
                b"POST / HTTP/1.1\r\nHost: a\r\nTransfer-Encoding: chunked\r\nTransfer-Encoding: chunked\r\n\r\n0\r\n\r\n"
            )
            .is_err()
        );
        assert!(parse_http1_request(b"GET / HTTP/1.1\r\n\r\n").is_err());
        assert!(parse_http1_request(b"GET / HTTP/1.1\r\nHost: a\r\nHost: b\r\n\r\n").is_err());

        // RFC 9112 §6.3: HEAD / 204 / 304 responses have empty bodies regardless of Content-Length
        // and serialize_http1_response omits Content-Length & body for 204 and strips hop-by-hop.
        let head_resp = crate::http::parse_http1_response_checked(
            b"HTTP/1.1 200 OK\r\nContent-Length: 9999\r\n\r\n",
            false,
            true,
        )
        .expect("HEAD response with Content-Length > 0");
        assert_eq!(head_resp.0, 200);
        assert!(head_resp.2.is_empty());
        let resp_204 = crate::http::parse_http1_response_checked(
            b"HTTP/1.1 204 No Content\r\n\r\n",
            false,
            false,
        )
        .expect("204 without close_notify");
        assert_eq!(resp_204.0, 204);
        assert!(resp_204.2.is_empty());
        let wire_204 = serialize_http1_response(
            204,
            &[
                ("upgrade".to_owned(), b"websocket".to_vec()),
                ("x-bad".to_owned(), b"a\nb".to_vec()),
                ("x-ok".to_owned(), b"1".to_vec()),
            ],
            b"ignored",
        );
        let wire_204_s = core::str::from_utf8(&wire_204).unwrap();
        assert!(!wire_204_s.contains("Content-Length:"));
        assert!(!wire_204_s.contains("upgrade"));
        assert!(!wire_204_s.contains("x-bad"));
        assert!(wire_204_s.contains("x-ok: 1\r\n"));
        assert!(wire_204_s.ends_with("\r\n\r\n"));

        // RFC 9110 §15.2: client skips interim 1xx (103 Early Hints, 100 Continue) before 200 OK.
        let interim_raw = b"HTTP/1.1 103 Early Hints\r\nLink: </app.js>; rel=preload\r\n\r\nHTTP/1.1 100 Continue\r\n\r\nHTTP/1.1 200 OK\r\nContent-Length: 5\r\n\r\nhello";
        let (st_final, _, body_final, _) =
            parse_http1_response(interim_raw).expect("skip 1xx interim responses");
        assert_eq!(st_final, 200);
        assert_eq!(body_final, b"hello");

        // Status reason phrases and 304 Content-Length preservation (RFC 9110 §8.6).
        let wire_429 = serialize_http1_response(429, &[], b"slow down");
        assert!(wire_429.starts_with(b"HTTP/1.1 429 Too Many Requests\r\n"));
        let wire_418 = serialize_http1_response(418, &[], b"");
        assert!(wire_418.starts_with(b"HTTP/1.1 418 \r\n"));
        let wire_304 = serialize_http1_response(
            304,
            &[("content-length".to_owned(), b"10240".to_vec())],
            b"ignored",
        );
        let wire_304_s = core::str::from_utf8(&wire_304).unwrap();
        assert!(wire_304_s.contains("Content-Length: 10240\r\n"));
        assert!(wire_304_s.ends_with("\r\n\r\n"));
        let wire_304_nocl = serialize_http1_response(304, &[], b"ignored");
        assert!(
            !core::str::from_utf8(&wire_304_nocl)
                .unwrap()
                .contains("Content-Length:")
        );

        // Outgoing trailers serialize with Transfer-Encoding: chunked and round-trip cleanly.
        let wire_tr = crate::http::serialize_http1_response_with_trailers(
            200,
            &[("content-type".to_owned(), b"application/grpc".to_vec())],
            b"payload",
            Some(&[("grpc-status".to_owned(), b"0".to_vec())]),
        );
        let (st_tr, _, b_tr, tr_out) =
            parse_http1_response(&wire_tr).expect("roundtrip chunked trailers");
        assert_eq!(st_tr, 200);
        assert_eq!(b_tr, b"payload");
        assert_eq!(
            tr_out.expect("trailers"),
            vec![("grpc-status".to_owned(), b"0".to_vec())]
        );

        // Request parse + response serialize round-trip
        let req = parse_http1_request(
            b"POST /api?x=1 HTTP/1.1\r\nHost: 127.0.0.1:8080\r\nContent-Length: 4\r\n\r\nping",
        )
        .expect("parse request");
        assert_eq!(req.method.as_str(), "POST");
        assert_eq!(req.path_with_query, "/api?x=1");
        assert_eq!(req.authority.as_deref(), Some("127.0.0.1:8080"));
        assert_eq!(req.body, b"ping");

        let wire = serialize_http1_response(201, &[("x-ok".to_owned(), b"1".to_vec())], b"done");
        let (s2, h2, b2, _) = parse_http1_response(&wire).expect("roundtrip response");
        assert_eq!(s2, 201);
        assert_eq!(b2, b"done");
        assert!(h2.iter().any(|(k, v)| k == "x-ok" && v == b"1"));

        // RFC 9112 smuggling & truncation rejections:
        // 1. Conflicting duplicate Content-Length
        assert!(
            parse_http1_request(
                b"POST / HTTP/1.1\r\nHost: a\r\nContent-Length: 4\r\nContent-Length: 5\r\n\r\nhello"
            )
            .is_err()
        );
        // 2. Simultaneous Content-Length + Transfer-Encoding
        assert!(
            parse_http1_request(
                b"POST / HTTP/1.1\r\nHost: a\r\nContent-Length: 4\r\nTransfer-Encoding: chunked\r\n\r\n0\r\n\r\n"
            )
            .is_err()
        );
        // 3. Whitespace before colon
        assert!(parse_http1_request(b"GET / HTTP/1.1\r\nHost : a\r\n\r\n").is_err());
        // 4. Extra request-line tokens or invalid HTTP version
        assert!(parse_http1_request(b"GET / HTTP/1.1 extra\r\nHost: a\r\n\r\n").is_err());
        assert!(parse_http1_request(b"GET / HTTP/1.9\r\nHost: a\r\n\r\n").is_err());
        // 5. Truncated chunked body missing final CRLF
        assert!(
            parse_http1_response(
                b"HTTP/1.1 200 OK\r\nTransfer-Encoding: chunked\r\n\r\n3\r\nabc\r\n0\r\n"
            )
            .is_err()
        );
        // 6. Mismatched guest Content-Length header is overridden by exact body.len()
        let wire_cl = serialize_http1_response(
            200,
            &[("content-length".to_owned(), b"999".to_vec())],
            b"hi",
        );
        let (_, h_cl, b_cl, _) = parse_http1_response(&wire_cl).expect("parse sanitized CL");
        assert_eq!(b_cl, b"hi");
        assert!(h_cl.iter().any(|(k, v)| k == "content-length" && v == b"2"));
    }

    #[test]
    fn strip_interface_version_handles_versioned_and_unversioned() {
        assert_eq!(
            strip_interface_version("wasi:cli/stdout@0.2.3"),
            "wasi:cli/stdout"
        );
        assert_eq!(strip_interface_version("wasi:cli/run"), "wasi:cli/run");
    }

    #[test]
    fn scan_core_module_reads_imports_and_exports() {
        // Hand-assembled minimal core module:
        // import "wasi_snapshot_preview1" "proc_exit" (func (type 0))
        // export "_start" (func 1)
        let wasm: &[u8] = &[
            0x00, 0x61, 0x73, 0x6d, 0x01, 0x00, 0x00, 0x00, // magic + version
            0x01, 0x05, 0x01, 0x60, 0x01, 0x7f, 0x00, // type 0: (i32) -> ()
            0x02, 0x24, 0x01, // import section, 1 import
            22, b'w', b'a', b's', b'i', b'_', b's', b'n', b'a', b'p', b's', b'h', b'o', b't', b'_',
            b'p', b'r', b'e', b'v', b'i', b'e', b'w', b'1', // module
            9, b'p', b'r', b'o', b'c', b'_', b'e', b'x', b'i', b't', // name
            0x00, 0x00, // func type 0
            0x07, 0x0a, 0x01, 6, b'_', b's', b't', b'a', b'r', b't', 0x00, 0x01, // export
        ];
        let meta = scan_core_module(wasm).expect("scan");
        assert_eq!(meta.imports.len(), 1);
        assert_eq!(meta.imports[0].module, "wasi_snapshot_preview1");
        assert_eq!(meta.imports[0].name, "proc_exit");
        assert_eq!(meta.exports.len(), 1);
        assert_eq!(meta.exports[0].name, "_start");
    }
}
