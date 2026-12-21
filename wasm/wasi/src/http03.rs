//! WASI 0.3 `wasi:http/types@0.3` and `wasi:http/client@0.3` host interfaces
//! layered over `async_abi` (`stream<u8>`, `future<T>`) and `http.rs`'s
//! HTTP/1.1 + inline brokered TLS engine.

use crate::canon::{CanonVal, ResolvedType, read_cabi_string};
use crate::component::{ComponentRuntime, DispatchStep};
use crate::host::CoreVal;
use crate::host_abi::{HostInterface, req_u32};
use crate::http::{
    decode_method_args, decode_scheme_args, dispatch_wasi_http, execute_http_request,
    write_method_step, write_opt_scheme_step,
};
use crate::plan::{HostResourceKind, StringEncoding};
use crate::resources::{HostResource, HttpMethod, PendingHttpRequest};
use crate::wasi_core::write_retptr;

fn finish_async_or_sync(_is_async: bool, step: DispatchStep) -> DispatchStep {
    step
}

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

fn write_http_err_variant(mem_id: Option<u32>, retptr: u32, code: u8) -> Result<(), String> {
    // WASI HTTP `result<own<response>, error-code>`: 40 bytes, align 8.
    let mut out = [0u8; 40];
    out[0] = 1; // Result::Err
    out[8] = code;
    write_retptr(mem_id, retptr, &out)
}

/// Dispatches WASI 0.3 `wasi:http/types@0.3` and `wasi:http/client@0.3` calls.
#[allow(clippy::too_many_arguments)]
pub fn dispatch_wasi_http_03(
    rt: &mut ComponentRuntime,
    iface: HostInterface,
    name: &str,
    mem_id: Option<u32>,
    realloc: Option<u32>,
    encoding: StringEncoding,
    is_async: bool,
    args: &[CoreVal],
) -> Result<DispatchStep, String> {
    match iface {
        HostInterface::HttpClient => dispatch_http_client_03(rt, name, mem_id, is_async, args),
        HostInterface::HttpTypes => {
            dispatch_http_types_03(rt, name, mem_id, realloc, encoding, args)
        }
        other => Err(format!(
            "unsupported WASI 0.3 HTTP interface `{other:?}::{name}`"
        )),
    }
}

fn dispatch_http_types_03(
    rt: &mut ComponentRuntime,
    name: &str,
    mem_id: Option<u32>,
    realloc: Option<u32>,
    encoding: StringEncoding,
    args: &[CoreVal],
) -> Result<DispatchStep, String> {
    match name {
        // Reuse the exact `fields` and `request-options` operations shared with WASI 0.2.
        n if crate::host_abi::is_shared_http_fields_or_options(n) => dispatch_wasi_http(
            rt,
            HostInterface::HttpTypes,
            n,
            mem_id,
            realloc,
            encoding,
            args,
        ),
        // `[static]request.new(headers, contents: option<stream<u8>>, trailers: future<...>, options: option<request-options>) -> (request, future<result<_, error-code>>)`
        "[static]request.new" => {
            let headers_h = req_u32(args, 0)?;
            let has_contents = req_u32(args, 1)? != 0;
            let contents_h = req_u32(args, 2)?;
            let trailers_fut = req_u32(args, 3)?;
            let has_opts = req_u32(args, 4)? != 0;
            let opts_h = req_u32(args, 5)?;
            let retptr = req_u32(args, 6)?;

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
            let mut out = [0u8; 8];
            out[0..4].copy_from_slice(&req_h.to_le_bytes());
            out[4..8].copy_from_slice(&done_fut.to_le_bytes());
            write_retptr(mem_id, retptr, &out)?;
            Ok(DispatchStep::Done(Vec::new()))
        }
        "[method]request.get-method" => {
            let m = mem_id.ok_or_else(|| "missing memory for request.get-method".to_owned())?;
            let h = req_u32(args, 0)?;
            let retptr = req_u32(args, 1)?;
            let method = match rt.resources.get(h) {
                Some(HostResource::HttpRequest { method, .. }) => method.clone(),
                _ => return Err(format!("invalid http request handle {h}")),
            };
            write_method_step(m, realloc, retptr, encoding, &method)
        }
        "[method]request.set-method" => {
            let h = req_u32(args, 0)?;
            let Ok(method) = decode_method_args(mem_id, encoding, args, 1) else {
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
        "[method]request.get-path-with-query" => {
            let m = mem_id
                .ok_or_else(|| "missing memory for request.get-path-with-query".to_owned())?;
            let h = req_u32(args, 0)?;
            let retptr = req_u32(args, 1)?;
            let text = match rt.resources.get(h) {
                Some(HostResource::HttpRequest {
                    path_with_query, ..
                }) => path_with_query.clone(),
                _ => return Err(format!("invalid http request handle {h}")),
            };
            Ok(DispatchStep::lower_canon(
                m,
                realloc,
                encoding,
                retptr,
                crate::canon::ty_option(crate::canon::ty_string()),
                crate::canon::CanonVal::Option(
                    text.map(|s| Box::new(crate::canon::CanonVal::String(s))),
                ),
            ))
        }
        "[method]request.set-path-with-query" => {
            let h = req_u32(args, 0)?;
            let val = if req_u32(args, 1)? == 0 {
                None
            } else {
                let m =
                    mem_id.ok_or_else(|| "missing memory for set-path-with-query".to_owned())?;
                Some(read_cabi_string(
                    m,
                    encoding,
                    req_u32(args, 2)?,
                    req_u32(args, 3)?,
                )?)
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
        "[method]request.get-scheme" => {
            let m = mem_id.ok_or_else(|| "missing memory for request.get-scheme".to_owned())?;
            let h = req_u32(args, 0)?;
            let retptr = req_u32(args, 1)?;
            let scheme = match rt.resources.get(h) {
                Some(HostResource::HttpRequest { scheme, .. }) => scheme.clone(),
                _ => return Err(format!("invalid http request handle {h}")),
            };
            write_opt_scheme_step(m, realloc, retptr, encoding, scheme.as_ref())
        }
        "[method]request.set-scheme" => {
            let h = req_u32(args, 0)?;
            let val = if req_u32(args, 1)? == 0 {
                None
            } else {
                let Ok(s) = decode_scheme_args(mem_id, encoding, args, 2) else {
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
        "[method]request.get-authority" => {
            let m = mem_id.ok_or_else(|| "missing memory for request.get-authority".to_owned())?;
            let h = req_u32(args, 0)?;
            let retptr = req_u32(args, 1)?;
            let text = match rt.resources.get(h) {
                Some(HostResource::HttpRequest { authority, .. }) => authority.clone(),
                _ => return Err(format!("invalid http request handle {h}")),
            };
            Ok(DispatchStep::lower_canon(
                m,
                realloc,
                encoding,
                retptr,
                crate::canon::ty_option(crate::canon::ty_string()),
                crate::canon::CanonVal::Option(
                    text.map(|s| Box::new(crate::canon::CanonVal::String(s))),
                ),
            ))
        }
        "[method]request.set-authority" => {
            let h = req_u32(args, 0)?;
            let val = if req_u32(args, 1)? == 0 {
                None
            } else {
                let m = mem_id.ok_or_else(|| "missing memory for set-authority".to_owned())?;
                Some(read_cabi_string(
                    m,
                    encoding,
                    req_u32(args, 2)?,
                    req_u32(args, 3)?,
                )?)
            };
            match rt.resources.get_mut(h) {
                Some(HostResource::HttpRequest { authority, .. }) => {
                    *authority = val;
                    Ok(DispatchStep::Done(vec![CoreVal::I32(0)]))
                }
                _ => Err(format!("invalid http request handle {h}")),
            }
        }
        "[method]request.get-headers" => {
            let h = req_u32(args, 0)?;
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
        "[static]request.consume-body" => {
            let req_h = req_u32(args, 0)?;
            let res_fut = req_u32(args, 1)?;
            let retptr = req_u32(args, 2)?;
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
            let mut out = [0u8; 8];
            out[0..4].copy_from_slice(&stream_h.to_le_bytes());
            out[4..8].copy_from_slice(&fut_h.to_le_bytes());
            write_retptr(mem_id, retptr, &out)?;
            Ok(DispatchStep::Done(Vec::new()))
        }
        "[resource-drop]request" => {
            let h = req_u32(args, 0)?;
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
        // `[static]response.new(headers, contents: option<stream<u8>>, trailers: future<...>) -> (response, future<result<_, error-code>>)`
        "[static]response.new" => {
            let headers_h = req_u32(args, 0)?;
            let has_contents = req_u32(args, 1)? != 0;
            let contents_h = req_u32(args, 2)?;
            let trailers_fut = req_u32(args, 3)?;
            let retptr = req_u32(args, 4)?;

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
            let mut out = [0u8; 8];
            out[0..4].copy_from_slice(&resp_h.to_le_bytes());
            out[4..8].copy_from_slice(&done_fut.to_le_bytes());
            write_retptr(mem_id, retptr, &out)?;
            Ok(DispatchStep::Done(Vec::new()))
        }
        "[method]response.get-status-code" => {
            let h = req_u32(args, 0)?;
            match rt.resources.get(h) {
                Some(HostResource::HttpResponse { status_code, .. }) => Ok(DispatchStep::Done(
                    vec![CoreVal::I32(i32::from(*status_code))],
                )),
                _ => Err(format!("invalid http response handle {h}")),
            }
        }
        "[method]response.set-status-code" => {
            let h = req_u32(args, 0)?;
            let code = req_u32(args, 1)? as u16;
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
        "[method]response.get-headers" => {
            let h = req_u32(args, 0)?;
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
        "[static]response.consume-body" => {
            let resp_h = req_u32(args, 0)?;
            let res_fut = req_u32(args, 1)?;
            let retptr = req_u32(args, 2)?;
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
            let mut out = [0u8; 8];
            out[0..4].copy_from_slice(&stream_h.to_le_bytes());
            out[4..8].copy_from_slice(&fut_h.to_le_bytes());
            write_retptr(mem_id, retptr, &out)?;
            Ok(DispatchStep::Done(Vec::new()))
        }
        "[resource-drop]response" => {
            let h = req_u32(args, 0)?;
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
        _ => Err(format!("unsupported wasi:http/types@0.3::{name}")),
    }
}

fn dispatch_http_client_03(
    rt: &mut ComponentRuntime,
    name: &str,
    mem_id: Option<u32>,
    is_async: bool,
    args: &[CoreVal],
) -> Result<DispatchStep, String> {
    if name != "send" {
        return Err(format!("unsupported wasi:http/client@0.3::{name}"));
    }
    let req_h = req_u32(args, 0)?;
    let retptr = req_u32(args, 1)?;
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
            mem_id,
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
                if is_async {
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
            let mut out = [0u8; 40];
            out[0] = 0; // Ok
            out[8..12].copy_from_slice(&resp_h.to_le_bytes());
            write_retptr(mem_id, retptr, &out)?;
        }
        Err(code) => {
            write_http_err_variant(mem_id, retptr, code)?;
        }
    }
    Ok(finish_async_or_sync(
        is_async,
        DispatchStep::Done(Vec::new()),
    ))
}
