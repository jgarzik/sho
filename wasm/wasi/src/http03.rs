//! WASI 0.3 `wasi:http/types@0.3` and `wasi:http/client@0.3` host interfaces
//! layered over `async_abi` (`stream<u8>`, `future<T>`) and `http.rs`'s
//! HTTP/1.1 + inline brokered TLS engine.

use crate::canon::{CanonVal, ResolvedType};
use crate::component::{ComponentRuntime, DispatchStep};
use crate::host::CoreVal;
use crate::host_abi::{HostCallCtx, Http03Op};
use crate::http::{
    decode_method_args, decode_scheme_args, execute_http_request, write_method_step,
    write_opt_scheme_step,
};
use crate::plan::{HostResourceKind, StringEncoding};
use crate::resources::{HostResource, HttpMethod, PendingHttpRequest};

fn http_error_code_ty() -> ResolvedType {
    // Matches WASI HTTP `error-code` variant layout (32 bytes, align 8).
    let mut cases: Vec<Option<ResolvedType>> = vec![None; 40];
    cases[24] = Some(ResolvedType::Option(Box::new(ResolvedType::Prim(
        crate::plan::PlanPrim::U64,
    ))));
    cases[39] = Some(ResolvedType::Tuple(vec![
        ResolvedType::Option(Box::new(ResolvedType::Prim(crate::plan::PlanPrim::String))),
        ResolvedType::Option(Box::new(ResolvedType::Prim(crate::plan::PlanPrim::U16))),
    ]));
    ResolvedType::Variant(cases)
}

fn http_unit_result_ty() -> ResolvedType {
    ResolvedType::Result {
        ok: None,
        err: Some(Box::new(http_error_code_ty())),
    }
}

fn http_trailers_result_ty() -> ResolvedType {
    ResolvedType::Result {
        ok: Some(Box::new(ResolvedType::Option(Box::new(ResolvedType::Own(
            crate::canon::ResourceExpectation::Host(HostResourceKind::HttpFields),
        ))))),
        err: Some(Box::new(http_error_code_ty())),
    }
}

/// Dispatches pre-resolved WASI 0.3 `wasi:http/types@0.3` and `wasi:http/client@0.3` ops.
pub fn dispatch_wasi_http_03(
    rt: &mut ComponentRuntime,
    op: Http03Op,
    mut ctx: HostCallCtx<'_>,
) -> Result<DispatchStep, String> {
    match op {
        Http03Op::ClientSend => dispatch_http_client_send(rt, ctx),
        Http03Op::RequestNew => {
            let headers_h = ctx.args.next_u32()?;
            let has_contents = ctx.args.next_bool()?;
            let contents_h = ctx.args.next_u32()?;
            let trailers_fut = ctx.args.next_u32()?;
            let has_opts = ctx.args.next_bool()?;
            let opts_h = ctx.args.next_u32()?;
            let retptr = ctx.args.next_u32()?;

            let entries = match rt.resources.drop_resource_matching(headers_h, |r| {
                matches!(r, HostResource::HttpFields { .. })
            })? {
                Some(HostResource::HttpFields { entries, .. }) => entries,
                _ => return Err(format!("invalid http fields handle {headers_h}")),
            };
            let (ct, fbt, bbt) = if has_opts {
                match rt.resources.drop_resource_matching(opts_h, |r| {
                    matches!(r, HostResource::HttpRequestOptions { .. })
                })? {
                    Some(HostResource::HttpRequestOptions {
                        connect_timeout,
                        first_byte_timeout,
                        between_bytes_timeout,
                    }) => (connect_timeout, first_byte_timeout, between_bytes_timeout),
                    _ => return Err(format!("invalid http request-options handle {opts_h}")),
                }
            } else {
                (None, None, None)
            };

            let req_h = rt.resources.insert(HostResource::HttpRequest {
                method: HttpMethod::Get,
                scheme: None,
                authority: None,
                path_with_query: None,
                headers: entries,
                connect_timeout_ns: ct,
                first_byte_timeout_ns: fbt,
                between_bytes_timeout_ns: bbt,
                body_bytes: None,
                body_stream: has_contents.then_some(contents_h),
                trailers: None,
                trailers_future: (trailers_fut != 0).then_some(trailers_fut),
            })?;
            let done_fut = rt.async_state.future_from_host(
                Some(http_unit_result_ty()),
                Some(Some(CanonVal::Result(Ok(None)))),
            )?;
            ctx.writer(retptr).u32_pair(req_h, done_fut)
        }
        Http03Op::RequestGetMethod => {
            let m = ctx.require_mem("request.get-method")?;
            let h = ctx.args.next_u32()?;
            let retptr = ctx.args.next_u32()?;
            let method = match rt.resources.get(h) {
                Some(HostResource::HttpRequest { method, .. }) => method.clone(),
                _ => return Err(format!("invalid http request handle {h}")),
            };
            write_method_step(m, ctx.realloc, retptr, ctx.encoding, &method)
        }
        Http03Op::RequestSetMethod => {
            let h = ctx.args.next_u32()?;
            let Ok(method) = decode_method_args(ctx.mem_id, ctx.encoding, ctx.args.as_slice(), 1)
            else {
                return Ok(DispatchStep::Done(vec![CoreVal::I32(1)]));
            };
            match rt.resources.get_mut(h) {
                Some(HostResource::HttpRequest { method: dst, .. }) => {
                    *dst = method;
                    Ok(DispatchStep::Done(vec![CoreVal::I32(0)]))
                }
                _ => Err(format!("invalid http request handle {h}")),
            }
        }
        Http03Op::RequestGetPathWithQuery => {
            let h = ctx.args.next_u32()?;
            let retptr = ctx.args.next_u32()?;
            let text = match rt.resources.get(h) {
                Some(HostResource::HttpRequest {
                    path_with_query, ..
                }) => path_with_query.clone(),
                _ => return Err(format!("invalid http request handle {h}")),
            };
            ctx.lower_canon(
                retptr,
                crate::canon::ty_option(crate::canon::ty_string()),
                CanonVal::Option(text.map(|s| Box::new(CanonVal::String(s)))),
                "request.get-path-with-query",
            )
        }
        Http03Op::RequestSetPathWithQuery => {
            let h = ctx.args.next_u32()?;
            let val = if !ctx.args.next_bool()? {
                None
            } else {
                let ptr = ctx.args.next_u32()?;
                let len = ctx.args.next_u32()?;
                Some(ctx.read_string(ptr, len, "set-path-with-query")?)
            };
            match rt.resources.get_mut(h) {
                Some(HostResource::HttpRequest {
                    path_with_query, ..
                }) => {
                    *path_with_query = val;
                    Ok(DispatchStep::Done(vec![CoreVal::I32(0)]))
                }
                _ => Err(format!("invalid http request handle {h}")),
            }
        }
        Http03Op::RequestGetScheme => {
            let m = ctx.require_mem("request.get-scheme")?;
            let h = ctx.args.next_u32()?;
            let retptr = ctx.args.next_u32()?;
            let scheme = match rt.resources.get(h) {
                Some(HostResource::HttpRequest { scheme, .. }) => scheme.clone(),
                _ => return Err(format!("invalid http request handle {h}")),
            };
            write_opt_scheme_step(m, ctx.realloc, retptr, ctx.encoding, scheme.as_ref())
        }
        Http03Op::RequestSetScheme => {
            let h = ctx.args.next_u32()?;
            let val = if !ctx.args.next_bool()? {
                None
            } else {
                let Ok(s) = decode_scheme_args(ctx.mem_id, ctx.encoding, ctx.args.as_slice(), 2)
                else {
                    return Ok(DispatchStep::Done(vec![CoreVal::I32(1)]));
                };
                Some(s)
            };
            match rt.resources.get_mut(h) {
                Some(HostResource::HttpRequest { scheme, .. }) => {
                    *scheme = val;
                    Ok(DispatchStep::Done(vec![CoreVal::I32(0)]))
                }
                _ => Err(format!("invalid http request handle {h}")),
            }
        }
        Http03Op::RequestGetAuthority => {
            let h = ctx.args.next_u32()?;
            let retptr = ctx.args.next_u32()?;
            let text = match rt.resources.get(h) {
                Some(HostResource::HttpRequest { authority, .. }) => authority.clone(),
                _ => return Err(format!("invalid http request handle {h}")),
            };
            ctx.lower_canon(
                retptr,
                crate::canon::ty_option(crate::canon::ty_string()),
                CanonVal::Option(text.map(|s| Box::new(CanonVal::String(s)))),
                "request.get-authority",
            )
        }
        Http03Op::RequestSetAuthority => {
            let h = ctx.args.next_u32()?;
            let val = if !ctx.args.next_bool()? {
                None
            } else {
                let ptr = ctx.args.next_u32()?;
                let len = ctx.args.next_u32()?;
                Some(ctx.read_string(ptr, len, "set-authority")?)
            };
            match rt.resources.get_mut(h) {
                Some(HostResource::HttpRequest { authority, .. }) => {
                    *authority = val;
                    Ok(DispatchStep::Done(vec![CoreVal::I32(0)]))
                }
                _ => Err(format!("invalid http request handle {h}")),
            }
        }
        Http03Op::RequestGetHeaders => {
            let h = ctx.args.next_u32()?;
            let entries = match rt.resources.get(h) {
                Some(HostResource::HttpRequest { headers, .. }) => headers.clone(),
                _ => return Err(format!("invalid http request handle {h}")),
            };
            let fh = rt.resources.insert(HostResource::HttpFields {
                entries,
                immutable: true,
            })?;
            Ok(DispatchStep::Done(vec![CoreVal::I32(fh as i32)]))
        }
        Http03Op::RequestConsumeBody => {
            let req_h = ctx.args.next_u32()?;
            let res_fut = ctx.args.next_u32()?;
            let retptr = ctx.args.next_u32()?;
            if res_fut != 0 {
                let _ = rt.async_state.future_drop_readable(res_fut);
            }
            let Some(HostResource::HttpRequest {
                body_bytes,
                body_stream,
                trailers,
                trailers_future,
                ..
            }) = rt
                .resources
                .drop_resource_matching(req_h, |r| matches!(r, HostResource::HttpRequest { .. }))?
            else {
                return Err(format!("invalid http request handle {req_h}"));
            };
            let stream_h = if let Some(sh) = body_stream {
                sh
            } else {
                rt.async_state
                    .stream_from_host_bytes(body_bytes.unwrap_or_default(), true)?
            };
            let fut_h = if let Some(fh) = trailers_future {
                fh
            } else {
                let opt_val = match trailers {
                    Some(entries) if !entries.is_empty() => {
                        let fh = rt.resources.insert(HostResource::HttpFields {
                            entries,
                            immutable: true,
                        })?;
                        CanonVal::Option(Some(Box::new(CanonVal::Own(fh))))
                    }
                    _ => CanonVal::Option(None),
                };
                rt.async_state.future_from_host(
                    Some(http_trailers_result_ty()),
                    Some(Some(CanonVal::Result(Ok(Some(Box::new(opt_val)))))),
                )?
            };
            ctx.writer(retptr).u32_pair(stream_h, fut_h)
        }
        Http03Op::DropRequest => {
            let h = ctx.args.next_u32()?;
            if let Some(HostResource::HttpRequest {
                body_stream,
                trailers_future,
                ..
            }) = rt
                .resources
                .drop_resource_matching(h, |r| matches!(r, HostResource::HttpRequest { .. }))?
            {
                if let Some(sh) = body_stream {
                    let _ = rt.async_state.stream_drop_readable(sh);
                }
                if let Some(fh) = trailers_future {
                    let _ = rt.async_state.future_drop_readable(fh);
                }
            }
            Ok(DispatchStep::Done(Vec::new()))
        }
        Http03Op::ResponseNew => {
            let headers_h = ctx.args.next_u32()?;
            let has_contents = ctx.args.next_bool()?;
            let contents_h = ctx.args.next_u32()?;
            let trailers_fut = ctx.args.next_u32()?;
            let retptr = ctx.args.next_u32()?;

            let entries = match rt.resources.drop_resource_matching(headers_h, |r| {
                matches!(r, HostResource::HttpFields { .. })
            })? {
                Some(HostResource::HttpFields { entries, .. }) => entries,
                _ => return Err(format!("invalid http fields handle {headers_h}")),
            };
            let resp_h = rt.resources.insert(HostResource::HttpResponse {
                status_code: 200,
                headers: entries,
                body_bytes: None,
                body_stream: has_contents.then_some(contents_h),
                trailers: None,
                trailers_future: (trailers_fut != 0).then_some(trailers_fut),
            })?;
            let done_fut = rt.async_state.future_from_host(
                Some(http_unit_result_ty()),
                Some(Some(CanonVal::Result(Ok(None)))),
            )?;
            ctx.writer(retptr).u32_pair(resp_h, done_fut)
        }
        Http03Op::ResponseGetStatusCode => {
            let h = ctx.args.next_u32()?;
            match rt.resources.get(h) {
                Some(HostResource::HttpResponse { status_code, .. }) => Ok(DispatchStep::Done(
                    vec![CoreVal::I32(i32::from(*status_code))],
                )),
                _ => Err(format!("invalid http response handle {h}")),
            }
        }
        Http03Op::ResponseSetStatusCode => {
            let h = ctx.args.next_u32()?;
            let code = ctx.args.next_u16()?;
            if !(100..=599).contains(&code) {
                return Ok(DispatchStep::Done(vec![CoreVal::I32(1)]));
            }
            match rt.resources.get_mut(h) {
                Some(HostResource::HttpResponse { status_code, .. }) => {
                    *status_code = code;
                    Ok(DispatchStep::Done(vec![CoreVal::I32(0)]))
                }
                _ => Err(format!("invalid http response handle {h}")),
            }
        }
        Http03Op::ResponseGetHeaders => {
            let h = ctx.args.next_u32()?;
            let entries = match rt.resources.get(h) {
                Some(HostResource::HttpResponse { headers, .. }) => headers.clone(),
                _ => return Err(format!("invalid http response handle {h}")),
            };
            let fh = rt.resources.insert(HostResource::HttpFields {
                entries,
                immutable: true,
            })?;
            Ok(DispatchStep::Done(vec![CoreVal::I32(fh as i32)]))
        }
        Http03Op::ResponseConsumeBody => {
            let resp_h = ctx.args.next_u32()?;
            let res_fut = ctx.args.next_u32()?;
            let retptr = ctx.args.next_u32()?;
            if res_fut != 0 {
                let _ = rt.async_state.future_drop_readable(res_fut);
            }
            let Some(HostResource::HttpResponse {
                body_bytes,
                body_stream,
                trailers,
                trailers_future,
                ..
            }) = rt.resources.drop_resource_matching(resp_h, |r| {
                matches!(r, HostResource::HttpResponse { .. })
            })?
            else {
                return Err(format!("invalid http response handle {resp_h}"));
            };
            let stream_h = if let Some(sh) = body_stream {
                sh
            } else {
                rt.async_state
                    .stream_from_host_bytes(body_bytes.unwrap_or_default(), true)?
            };
            let fut_h = if let Some(fh) = trailers_future {
                fh
            } else {
                let opt_val = match trailers {
                    Some(entries) if !entries.is_empty() => {
                        let fh = rt.resources.insert(HostResource::HttpFields {
                            entries,
                            immutable: true,
                        })?;
                        CanonVal::Option(Some(Box::new(CanonVal::Own(fh))))
                    }
                    _ => CanonVal::Option(None),
                };
                rt.async_state.future_from_host(
                    Some(http_trailers_result_ty()),
                    Some(Some(CanonVal::Result(Ok(Some(Box::new(opt_val)))))),
                )?
            };
            ctx.writer(retptr).u32_pair(stream_h, fut_h)
        }
        Http03Op::DropResponse => {
            let h = ctx.args.next_u32()?;
            if let Some(HostResource::HttpResponse {
                body_stream,
                trailers_future,
                ..
            }) = rt
                .resources
                .drop_resource_matching(h, |r| matches!(r, HostResource::HttpResponse { .. }))?
            {
                if let Some(sh) = body_stream {
                    let _ = rt.async_state.stream_drop_readable(sh);
                }
                if let Some(fh) = trailers_future {
                    let _ = rt.async_state.future_drop_readable(fh);
                }
            }
            Ok(DispatchStep::Done(Vec::new()))
        }
    }
}

fn dispatch_http_client_send(
    rt: &mut ComponentRuntime,
    mut ctx: HostCallCtx<'_>,
) -> Result<DispatchStep, String> {
    let req_h = ctx.args.next_u32()?;
    let retptr = ctx.args.next_u32()?;
    let Some(HostResource::HttpRequest {
        method,
        scheme,
        authority,
        path_with_query,
        headers,
        connect_timeout_ns,
        first_byte_timeout_ns,
        between_bytes_timeout_ns,
        body_bytes,
        body_stream,
        trailers,
        trailers_future,
    }) = rt
        .resources
        .drop_resource_matching(req_h, |r| matches!(r, HostResource::HttpRequest { .. }))?
    else {
        return Err(format!("invalid http request handle {req_h}"));
    };

    if let Some(fh) = trailers_future {
        let _ = rt.async_state.future_drop_readable(fh);
    }

    let pending = PendingHttpRequest {
        method,
        scheme,
        authority,
        path_with_query,
        headers,
        body_buf_id: 0,
        connect_timeout: connect_timeout_ns,
        first_byte_timeout: first_byte_timeout_ns,
        between_bytes_timeout: between_bytes_timeout_ns,
    };

    let (pending, trailers, body) = if let Some(sh) = body_stream {
        let sink = crate::async_abi::CallerResultSink {
            mem_id: ctx.mem_id,
            realloc_slot: None,
            encoding: StringEncoding::Utf8,
            retptr,
            result_ty: None,
        };
        match rt.async_state.attach_http_send_consumer(
            sh,
            rt.svc_handle,
            pending,
            trailers,
            sink,
        )? {
            Ok(sub_h) => {
                if ctx.is_async {
                    return Ok(DispatchStep::AsyncSubtaskStatus(
                        crate::async_abi::pack_subtask_start(
                            crate::async_abi::SUBTASK_STARTED,
                            sub_h,
                        ),
                    ));
                } else if rt.async_state.is_in_stackful_sub_fiber() {
                    return Ok(DispatchStep::FiberYieldWait {
                        tag: crate::async_abi::YIELD_TAG_SYNC_SUBTASK_WAIT,
                        handle: sub_h,
                        mem_id: None,
                        retptr: 0,
                    });
                } else {
                    return Ok(DispatchStep::DriveSyncWait {
                        tag: crate::async_abi::YIELD_TAG_SYNC_SUBTASK_WAIT,
                        handle: sub_h,
                        caller_lower: None,
                        result_ty: None,
                        caller_retptr: None,
                    });
                }
            }
            Err(ready) => ready,
        }
    } else {
        (pending, trailers, body_bytes.unwrap_or_default())
    };

    match execute_http_request(rt.svc_handle, &pending, &body, trailers.as_deref()) {
        Ok((status_code, resp_headers, resp_body, resp_trailers)) => {
            let resp_h = rt.resources.insert(HostResource::HttpResponse {
                status_code,
                headers: resp_headers,
                body_bytes: Some(resp_body),
                body_stream: None,
                trailers: resp_trailers,
                trailers_future: None,
            })?;
            ctx.writer(retptr).http_ok_handle(resp_h)
        }
        Err(code) => ctx.writer(retptr).http_err(code),
    }
}
