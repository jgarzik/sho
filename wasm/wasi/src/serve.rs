//! Unified WASI 0.2 (`wasi:http/incoming-handler`) and WASI 0.3
//! (`wasi:http/handler` async multiplexed) HTTP server loop (`wasm32` only).

use crate::async_abi::{AsyncLiftedTarget, AsyncTask};
use crate::canon::CanonVal;
use crate::component::ResolvedHttpHandler;
use crate::host::{
    CoreVal, GuestSqe, IO_POLL_IN, OP_IO_CLOSE, OP_TIMEOUT, RING_ECLOSED, RING_EINVAL, RING_ENOENT,
    RING_EPERM, ipc_send, module_call, ring_submit_one,
};
use crate::http::{
    AcceptError, accept_http_client, bind_http_listener, serialize_http1_response,
    serialize_http1_response_with_trailers, write_and_close_http_client,
};
use crate::preview1::PreopenSpec;
use crate::resources::{HostResource, HttpScheme};
use crate::rt_ctx::{with_component, with_component_mut};
use crate::scheduler::{poll_async_ring, step_one_async_task};
use crate::stream_io::fd_poll_ready_now;
use crate::trampoline::instantiate_component_plan;

const MAX_CONCURRENT_HTTP_REQUESTS: usize = 64;
const MAX_HTTP03_RESPONSE_BODY_BYTES: usize = 32 * 1024 * 1024;
const TRANSIENT_ACCEPT_BACKOFF_NS: u64 = 10_000_000;

fn is_fatal_listener_error(status: i32) -> bool {
    matches!(
        status,
        RING_EPERM | RING_ECLOSED | RING_EINVAL | RING_ENOENT
    )
}

fn close_cap(handle: u32) {
    let _ = ring_submit_one(GuestSqe {
        opcode: OP_IO_CLOSE,
        handle,
        ..GuestSqe::default()
    });
}

fn sleep_backoff_ns(ns: u64) {
    let _ = ring_submit_one(GuestSqe {
        opcode: OP_TIMEOUT,
        arg: ns,
        ..GuestSqe::default()
    });
}

enum Http03Stage {
    WaitingReturn,
    Streaming {
        status: u16,
        headers: Vec<(String, Vec<u8>)>,
        body_stream: u32,
        body: Vec<u8>,
        trailers: Option<Vec<(String, Vec<u8>)>>,
    },
    Sent,
}

struct InFlightHttp03 {
    client_cap: u32,
    task_id: u32,
    req_h: u32,
    stage: Http03Stage,
}

fn serve_component_http_v03(
    listener_cap: u32,
    target: AsyncLiftedTarget,
    max_requests: u32,
) -> Option<String> {
    let mut accepted = 0u32;
    let mut in_flight: Vec<InFlightHttp03> = Vec::new();
    let mut listener_armed = false;
    let mut loop_err: Option<String> = None;

    'serve: loop {
        let mut progressed = false;

        // 1. Accept ready HTTP connections up to bounded concurrency cap.
        while in_flight.len() < MAX_CONCURRENT_HTTP_REQUESTS
            && (max_requests == 0 || accepted < max_requests)
        {
            let ready = with_component_mut(|rt| {
                if rt.async_state.http_listener_ready {
                    rt.async_state.http_listener_ready = false;
                    listener_armed = false;
                    true
                } else {
                    !listener_armed && fd_poll_ready_now(listener_cap, IO_POLL_IN)
                }
            })
            .unwrap_or(false);
            if !ready {
                if !listener_armed {
                    let arm_res = with_component_mut(|rt| {
                        rt.async_state.arm_http_listener_poll(listener_cap)?;
                        Ok::<bool, String>(rt.async_state.http_listener_ready)
                    })
                    .and_then(|r| r);
                    match arm_res {
                        Ok(true) => {
                            listener_armed = false;
                            continue;
                        }
                        Ok(false) => {
                            listener_armed = true;
                        }
                        Err(e) => {
                            loop_err = Some(e);
                            break 'serve;
                        }
                    }
                }
                break;
            }

            match accept_http_client(listener_cap) {
                Ok((client_cap, parsed_req)) => {
                    let spawned = with_component_mut(|rt| {
                        let req_h = rt.resources.insert(HostResource::HttpRequest {
                            method: parsed_req.method,
                            scheme: Some(HttpScheme::Http),
                            authority: parsed_req.authority,
                            path_with_query: Some(parsed_req.path_with_query),
                            headers: parsed_req.headers,
                            connect_timeout_ns: None,
                            first_byte_timeout_ns: None,
                            between_bytes_timeout_ns: None,
                            body_bytes: Some(parsed_req.body),
                            body_stream: None,
                            trailers: parsed_req.trailers,
                            trailers_future: None,
                        })?;
                        match rt.async_state.spawn_async_task(
                            target.clone(),
                            vec![CanonVal::Own(req_h)],
                            None,
                            false,
                        ) {
                            Ok((task_id, _, _)) => Ok((task_id, req_h)),
                            Err(e) => {
                                let _ = rt.resources.drop_handle(req_h);
                                Err(e)
                            }
                        }
                    })
                    .and_then(|r| r);
                    match spawned {
                        Ok((task_id, req_h)) => {
                            in_flight.push(InFlightHttp03 {
                                client_cap,
                                task_id,
                                req_h,
                                stage: Http03Stage::WaitingReturn,
                            });
                            accepted = accepted.saturating_add(1);
                            progressed = true;
                        }
                        Err(e) => {
                            close_cap(client_cap);
                            loop_err = Some(e);
                            break 'serve;
                        }
                    }
                }
                Err(AcceptError::ClientRequest) => {
                    if max_requests != 0 {
                        accepted = accepted.saturating_add(1);
                    }
                    progressed = true;
                }
                Err(AcceptError::Listener(status)) => {
                    if is_fatal_listener_error(status) {
                        loop_err = Some(format!("HTTP listener accept failed ({status})"));
                        break 'serve;
                    }
                    if max_requests != 0 {
                        accepted = accepted.saturating_add(1);
                    }
                    if in_flight.is_empty() {
                        sleep_backoff_ns(TRANSIENT_ACCEPT_BACKOFF_NS);
                        progressed = true;
                    } else if !listener_armed {
                        let _ = with_component_mut(|rt| {
                            let _ = rt.async_state.arm_http_listener_poll(listener_cap);
                            listener_armed = !rt.async_state.http_listener_ready;
                        });
                    }
                    break;
                }
            }
        }

        // 2. Drive all currently runnable async handler tasks.
        loop {
            match step_one_async_task() {
                Ok(true) => progressed = true,
                Ok(false) => break,
                Err(e) => {
                    loop_err = Some(e);
                    break 'serve;
                }
            }
        }

        // 3. Non-blocking poll for ready kernel timers / sockets / listener.
        match poll_async_ring(false) {
            Ok(true) => progressed = true,
            Ok(false) => {}
            Err(e) => {
                loop_err = Some(e);
                break 'serve;
            }
        }

        // 4. Harvest returned responses, drain streaming bodies, and send replies.
        for item in &mut in_flight {
            if matches!(item.stage, Http03Stage::WaitingReturn) {
                enum Harvest {
                    Pending,
                    SendNow(Vec<u8>),
                    StartStream {
                        status: u16,
                        headers: Vec<(String, Vec<u8>)>,
                        body_stream: u32,
                        trailers: Option<Vec<(String, Vec<u8>)>>,
                    },
                }
                let harvest = with_component_mut(|rt| {
                    let Some(task) = rt.async_state.tasks.get_mut(&item.task_id) else {
                        return Harvest::SendNow(serialize_http1_response(
                            500,
                            &[],
                            b"missing async handler task",
                        ));
                    };
                    if !task.has_returned() && !task.is_exited() {
                        return Harvest::Pending;
                    }
                    let ret_val = task.return_val.take();
                    let resp_h = match ret_val {
                        Some(CanonVal::Result(Ok(Some(inner)))) => match *inner {
                            CanonVal::Own(h) => Some(h),
                            _ => None,
                        },
                        Some(CanonVal::Own(h)) => Some(h),
                        _ => None,
                    };
                    let Some(rh) = resp_h else {
                        return Harvest::SendNow(serialize_http1_response(
                            500,
                            &[],
                            b"wasi:http/handler returned error or no response",
                        ));
                    };
                    match rt.resources.drop_resource_matching(rh, |r| {
                        matches!(r, HostResource::HttpResponse { .. })
                    }) {
                        Ok(Some(HostResource::HttpResponse {
                            status_code,
                            headers,
                            body_bytes,
                            body_stream,
                            trailers,
                            trailers_future,
                        })) => {
                            if let Some(fh) = trailers_future {
                                let _ = rt.async_state.future_drop_readable(fh);
                            }
                            if let Some(sh) = body_stream {
                                Harvest::StartStream {
                                    status: status_code,
                                    headers,
                                    body_stream: sh,
                                    trailers,
                                }
                            } else {
                                let wire = serialize_http1_response_with_trailers(
                                    status_code,
                                    &headers,
                                    body_bytes.as_deref().unwrap_or(&[]),
                                    trailers.as_deref(),
                                );
                                Harvest::SendNow(wire)
                            }
                        }
                        _ => Harvest::SendNow(serialize_http1_response(
                            500,
                            &[],
                            b"invalid http response handle",
                        )),
                    }
                })
                .unwrap_or_else(|_| {
                    Harvest::SendNow(serialize_http1_response(500, &[], b"runtime error"))
                });
                match harvest {
                    Harvest::Pending => {}
                    Harvest::SendNow(wire) => {
                        write_and_close_http_client(item.client_cap, &wire);
                        item.stage = Http03Stage::Sent;
                        progressed = true;
                    }
                    Harvest::StartStream {
                        status,
                        headers,
                        body_stream,
                        trailers,
                    } => {
                        item.stage = Http03Stage::Streaming {
                            status,
                            headers,
                            body_stream,
                            body: Vec::new(),
                            trailers,
                        };
                        progressed = true;
                    }
                }
            }

            if let Http03Stage::Streaming {
                status,
                headers,
                body_stream,
                body,
                trailers,
            } = &mut item.stage
            {
                let drain_res = with_component_mut(|rt| {
                    let (did_drain, mut eof) = rt.async_state.drain_host_bytes_step(
                        *body_stream,
                        body,
                        MAX_HTTP03_RESPONSE_BODY_BYTES,
                    )?;
                    let exited = rt
                        .async_state
                        .tasks
                        .get(&item.task_id)
                        .is_none_or(AsyncTask::is_exited);
                    if exited {
                        eof = true;
                    }
                    if eof {
                        let _ = rt.async_state.stream_drop_readable(*body_stream);
                    }
                    Ok::<(bool, bool), String>((did_drain, eof))
                })
                .and_then(|r| r);
                match drain_res {
                    Ok((did_drain, eof)) => {
                        if did_drain {
                            progressed = true;
                        }
                        if eof {
                            let wire = serialize_http1_response_with_trailers(
                                *status,
                                headers,
                                body,
                                trailers.as_deref(),
                            );
                            write_and_close_http_client(item.client_cap, &wire);
                            item.stage = Http03Stage::Sent;
                            progressed = true;
                        }
                    }
                    Err(e) => {
                        loop_err = Some(e);
                        break 'serve;
                    }
                }
            }
        }

        // 5. Reap completed tasks whose response has been sent and task exited.
        in_flight.retain(|item| {
            if !matches!(item.stage, Http03Stage::Sent) {
                return true;
            }
            let exited = with_component_mut(|rt| {
                let done = rt
                    .async_state
                    .tasks
                    .get(&item.task_id)
                    .is_none_or(AsyncTask::is_exited);
                if done {
                    let _ = rt.resources.drop_handle(item.req_h);
                    rt.async_state.tasks.remove(&item.task_id);
                }
                done
            })
            .unwrap_or(true);
            if exited {
                progressed = true;
                false
            } else {
                true
            }
        });

        if max_requests != 0 && accepted >= max_requests && in_flight.is_empty() {
            break;
        }

        if !progressed {
            match poll_async_ring(true) {
                Ok(true) => {}
                Ok(false) => {
                    if !in_flight.is_empty() {
                        loop_err = Some(
                            "async deadlock: in-flight HTTP 0.3 handlers blocked with no pending I/O"
                                .to_owned(),
                        );
                    }
                    break;
                }
                Err(e) => {
                    loop_err = Some(e);
                    break;
                }
            }
        }
    }

    for item in in_flight {
        if !matches!(item.stage, Http03Stage::Sent) {
            close_cap(item.client_cap);
        }
    }
    loop_err
}

fn serve_component_http_v02(
    listener_cap: u32,
    handle_slot: u32,
    post_return_slot: Option<u32>,
    max_requests: u32,
) -> Option<String> {
    let mut handled = 0u32;
    let mut err: Option<String> = None;
    loop {
        if max_requests != 0 && handled >= max_requests {
            break;
        }
        let (client_cap, parsed_req) = match accept_http_client(listener_cap) {
            Ok(v) => v,
            Err(AcceptError::ClientRequest) => {
                if max_requests != 0 {
                    handled += 1;
                }
                continue;
            }
            Err(AcceptError::Listener(status)) => {
                if is_fatal_listener_error(status) {
                    err = Some(format!("HTTP listener accept failed ({status})"));
                    break;
                }
                if max_requests != 0 {
                    handled += 1;
                }
                // Brief 10 ms backoff on transient accept errors (e.g. EMFILE)
                // so --serve never busy-spins at 100% CPU.
                sleep_backoff_ns(TRANSIENT_ACCEPT_BACKOFF_NS);
                continue;
            }
        };
        let inserted = with_component_mut(|rt| {
            let req_h = rt.resources.insert(HostResource::HttpIncomingRequest {
                method: parsed_req.method,
                scheme: Some(HttpScheme::Http),
                authority: parsed_req.authority,
                path_with_query: Some(parsed_req.path_with_query),
                headers: parsed_req.headers,
                body: Some(parsed_req.body),
                trailers: parsed_req.trailers,
            })?;
            let slot_id = rt.alloc_http_response_slot();
            let outparam_h = match rt
                .resources
                .insert(HostResource::HttpResponseOutparam { slot_id })
            {
                Ok(h) => h,
                Err(e) => {
                    let _ = rt.resources.drop_handle(req_h);
                    return Err(e);
                }
            };
            Ok((req_h, outparam_h, slot_id))
        })
        .and_then(|r| r);
        let (req_h, outparam_h, slot_id) = match inserted {
            Ok(v) => v,
            Err(e) => {
                close_cap(client_cap);
                err = Some(e);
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

        let wire_resp = with_component_mut(|rt| {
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
                    serialize_http1_response_with_trailers(
                        done.status,
                        &done.headers,
                        &body,
                        trailers.as_deref(),
                    )
                }
                _ => serialize_http1_response(500, &[], b"incoming-handler did not set response"),
            }
        })
        .unwrap_or_else(|_| serialize_http1_response(500, &[], b"runtime error"));
        write_and_close_http_client(client_cap, &wire_resp);
        handled = handled.saturating_add(1);
    }
    err
}

/// Binds an HTTP listener and serves incoming requests via either WASI 0.2 or
/// WASI 0.3 component handler exports.
pub fn serve_component_http(
    bind_addr: &str,
    preopens: Vec<PreopenSpec>,
    svc_handle: u32,
    reuse_port: bool,
    max_requests: u32,
    out_handle: u32,
    plan_bytes: &[u8],
) -> Result<i32, String> {
    let (_rt_guard, early_exit) = instantiate_component_plan(preopens, svc_handle, plan_bytes)?;
    if let Some(code) = early_exit {
        return Ok(code);
    }
    let handler = with_component(|rt| rt.resolve_http_handler())??;
    let (listener_cap, bound_port) = bind_http_listener(bind_addr, reuse_port)?;
    struct ListenerCloseGuard(u32);
    impl Drop for ListenerCloseGuard {
        fn drop(&mut self) {
            close_cap(self.0);
        }
    }
    let _listener_guard = ListenerCloseGuard(listener_cap);

    // Notify host that listener is bound & ready with status=2 + bound_port.
    if out_handle != 0 {
        let mut ready = [0u8; 5];
        ready[0] = 2;
        ready[1..3].copy_from_slice(&bound_port.to_le_bytes());
        let _ = ipc_send(out_handle, &ready);
    }

    let loop_err = match handler {
        ResolvedHttpHandler::V03 { target } => {
            serve_component_http_v03(listener_cap, target, max_requests)
        }
        ResolvedHttpHandler::V02 {
            slot,
            post_return_slot,
        } => serve_component_http_v02(listener_cap, slot, post_return_slot, max_requests),
    };
    if let Some(err) = loop_err {
        return Err(err);
    }
    Ok(0)
}
