//! WASI 0.2 `wasi:http/types`, `wasi:http/outgoing-handler`, and
//! `wasi:http/incoming-handler` HTTP/1.1 client/server engine layered over
//! `sho.ring_enter` (`OP_NET_*`, `OP_DNS_RESOLVE`, and optional inline
//! `OP_IPC_CALL` TLS via `HostServiceBroker`).

use crate::canon::read_cabi_string;
use crate::component::{ComponentRuntime, DispatchStep};
use crate::host::{CoreVal, guest_mem_read};
use crate::host_abi::{HostInterface, req_u32, req_u64};
pub use crate::ops::http::{
    AcceptError, HEADER_ERR_FORBIDDEN, HEADER_ERR_IMMUTABLE, HEADER_ERR_INVALID_SYNTAX,
    HTTP_ERR_CONNECTION_READ_TIMEOUT, HTTP_ERR_CONNECTION_REFUSED, HTTP_ERR_CONNECTION_TERMINATED,
    HTTP_ERR_CONNECTION_TIMEOUT, HTTP_ERR_DESTINATION_IP_PROHIBITED, HTTP_ERR_DNS_ERROR,
    HTTP_ERR_HTTP_PROTOCOL_ERROR, HTTP_ERR_HTTP_REQUEST_DENIED,
    HTTP_ERR_HTTP_REQUEST_METHOD_INVALID, HTTP_ERR_HTTP_REQUEST_URI_INVALID,
    HTTP_ERR_HTTP_RESPONSE_INCOMPLETE, HTTP_ERR_TLS_PROTOCOL_ERROR, ParsedHttpRequest,
    ParsedHttpResponse, accept_http_client, bind_http_listener, execute_http_request,
    is_valid_header_name, is_valid_header_value, parse_authority, parse_http1_request,
    parse_http1_response, parse_http1_response_checked, parse_ip_literal_wire,
    serialize_http1_response, serialize_http1_response_with_trailers, write_and_close_http_client,
};
use crate::ops::http::{MAX_HTTP_HEADERS, validate_header_name_mutable, validate_header_pair};
use crate::plan::StringEncoding;
use crate::resources::{
    CompletedServerResponse, HostResource, HttpMethod, HttpScheme, InputStreamKind,
    OutputStreamKind, PendingHttpRequest, PollableKind,
};
use crate::wasi_core::write_retptr;

// ---------------------------------------------------------------------------
// `wasi:http/*` Component ABI dispatcher
// ---------------------------------------------------------------------------

pub fn dispatch_wasi_http(
    rt: &mut ComponentRuntime,
    iface: HostInterface,
    name: &str,
    mem_id: Option<u32>,
    realloc: Option<u32>,
    encoding: StringEncoding,
    args: &[CoreVal],
) -> Result<DispatchStep, String> {
    match (iface, name) {
        (HostInterface::HttpOutgoingHandler, "handle") => handle_outgoing_request(rt, mem_id, args),
        (HostInterface::HttpTypes, _) => {
            dispatch_http_types(rt, name, mem_id, realloc, encoding, args)
        }
        _ => Err(format!(
            "unsupported WASI HTTP interface `{iface:?}::{name}`"
        )),
    }
}

fn dispatch_http_types(
    rt: &mut ComponentRuntime,
    name: &str,
    mem_id: Option<u32>,
    realloc: Option<u32>,
    encoding: StringEncoding,
    args: &[CoreVal],
) -> Result<DispatchStep, String> {
    match name {
        "http-error-code" => {
            let retptr = req_u32(args, 1)?;
            // Option<error-code> (40 bytes: [0, ...] = None)
            write_retptr(mem_id, retptr, &[0u8; 40])?;
            Ok(DispatchStep::Done(Vec::new()))
        }

        // -- fields --
        "[constructor]fields" => {
            let h = rt.resources.insert(HostResource::HttpFields {
                entries: Vec::new(),
                immutable: false,
            })?;
            Ok(DispatchStep::Done(vec![CoreVal::I32(h as i32)]))
        }
        "[static]fields.from-list" => {
            let m = mem_id.ok_or_else(|| "missing memory for fields.from-list".to_owned())?;
            let list_ptr = req_u32(args, 0)?;
            let list_len = req_u32(args, 1)? as usize;
            let retptr = req_u32(args, 2)?;
            if list_len > MAX_HTTP_HEADERS {
                return write_res_err_u32(mem_id, retptr, HEADER_ERR_INVALID_SYNTAX);
            }
            let mut entries = Vec::with_capacity(list_len);
            for i in 0..list_len {
                let mut rec = [0u8; 16];
                let off = list_ptr
                    .checked_add((i * 16) as u32)
                    .ok_or("fields.from-list ptr overflow")?;
                if !guest_mem_read(m, off, &mut rec) {
                    return Err("guest memory read fault in fields.from-list".to_owned());
                }
                let kp = u32::from_le_bytes(rec[0..4].try_into().unwrap());
                let kl = u32::from_le_bytes(rec[4..8].try_into().unwrap());
                let vp = u32::from_le_bytes(rec[8..12].try_into().unwrap());
                let vl = u32::from_le_bytes(rec[12..16].try_into().unwrap()) as usize;
                let key = read_cabi_string(m, encoding, kp, kl)?;
                let mut val = vec![0u8; vl.min(16_385)];
                if vl > 16_384 {
                    return write_res_err_u32(mem_id, retptr, HEADER_ERR_INVALID_SYNTAX);
                }
                if vl > 0 && !guest_mem_read(m, vp, &mut val) {
                    return Err("guest memory read fault in fields.from-list value".to_owned());
                }
                if let Err(e) = validate_header_pair(&key, &val) {
                    return write_res_err_u32(mem_id, retptr, e);
                }
                entries.push((key.to_ascii_lowercase(), val));
            }
            let h = rt.resources.insert(HostResource::HttpFields {
                entries,
                immutable: false,
            })?;
            write_res_ok_u32(mem_id, retptr, h)
        }
        "[method]fields.get" => {
            let m = mem_id.ok_or_else(|| "missing memory for fields.get".to_owned())?;
            let h = req_u32(args, 0)?;
            let kp = req_u32(args, 1)?;
            let kl = req_u32(args, 2)?;
            let retptr = req_u32(args, 3)?;
            let key = read_cabi_string(m, encoding, kp, kl)?;
            let Some(HostResource::HttpFields { entries, .. }) = rt.resources.get(h) else {
                return Err(format!("invalid fields handle {h}"));
            };
            let vals: Vec<Vec<u8>> = entries
                .iter()
                .filter(|(k, _)| k.eq_ignore_ascii_case(&key))
                .map(|(_, v)| v.clone())
                .collect();
            let vals: Vec<crate::canon::CanonVal> = vals
                .into_iter()
                .map(crate::canon::CanonVal::Bytes)
                .collect();
            Ok(DispatchStep::lower_canon(
                m,
                realloc,
                StringEncoding::Utf8,
                retptr,
                crate::canon::ty_list(crate::canon::ty_bytes()),
                crate::canon::CanonVal::List(vals),
            ))
        }
        "[method]fields.has" => {
            let m = mem_id.ok_or_else(|| "missing memory for fields.has".to_owned())?;
            let h = req_u32(args, 0)?;
            let key = read_cabi_string(m, encoding, req_u32(args, 1)?, req_u32(args, 2)?)?;
            let Some(HostResource::HttpFields { entries, .. }) = rt.resources.get(h) else {
                return Err(format!("invalid fields handle {h}"));
            };
            let found = entries.iter().any(|(k, _)| k.eq_ignore_ascii_case(&key));
            Ok(DispatchStep::Done(vec![CoreVal::I32(i32::from(found))]))
        }
        "[method]fields.set" => {
            let m = mem_id.ok_or_else(|| "missing memory for fields.set".to_owned())?;
            let h = req_u32(args, 0)?;
            let key = read_cabi_string(m, encoding, req_u32(args, 1)?, req_u32(args, 2)?)?;
            let list_ptr = req_u32(args, 3)?;
            let list_len = req_u32(args, 4)? as usize;
            let retptr = req_u32(args, 5)?;
            if let Err(e) = validate_header_name_mutable(&key) {
                return write_res_unit(mem_id, retptr, Err(e));
            }
            if list_len > MAX_HTTP_HEADERS {
                return write_res_unit(mem_id, retptr, Err(HEADER_ERR_INVALID_SYNTAX));
            }
            let mut new_vals = Vec::with_capacity(list_len);
            for i in 0..list_len {
                let mut pair = [0u8; 8];
                let off = list_ptr
                    .checked_add((i * 8) as u32)
                    .ok_or("fields.set ptr overflow")?;
                if !guest_mem_read(m, off, &mut pair) {
                    return Err("guest memory read fault in fields.set".to_owned());
                }
                let vp = u32::from_le_bytes(pair[0..4].try_into().unwrap());
                let vl = u32::from_le_bytes(pair[4..8].try_into().unwrap()) as usize;
                if vl > 16_384 {
                    return write_res_unit(mem_id, retptr, Err(HEADER_ERR_INVALID_SYNTAX));
                }
                let mut val = vec![0u8; vl];
                if vl > 0 && !guest_mem_read(m, vp, &mut val) {
                    return Err("guest memory read fault in fields.set value".to_owned());
                }
                if let Err(e) = validate_header_pair(&key, &val) {
                    return write_res_unit(mem_id, retptr, Err(e));
                }
                new_vals.push(val);
            }
            let Some(HostResource::HttpFields { entries, immutable }) = rt.resources.get_mut(h)
            else {
                return Err(format!("invalid fields handle {h}"));
            };
            if *immutable {
                return write_res_unit(mem_id, retptr, Err(HEADER_ERR_IMMUTABLE));
            }
            let retained = entries
                .iter()
                .filter(|(k, _)| !k.eq_ignore_ascii_case(&key))
                .count();
            if retained.saturating_add(new_vals.len()) > MAX_HTTP_HEADERS {
                return write_res_unit(mem_id, retptr, Err(HEADER_ERR_INVALID_SYNTAX));
            }
            entries.retain(|(k, _)| !k.eq_ignore_ascii_case(&key));
            let lower = key.to_ascii_lowercase();
            for v in new_vals {
                entries.push((lower.clone(), v));
            }
            write_res_unit(mem_id, retptr, Ok(()))
        }
        "[method]fields.delete" => {
            let m = mem_id.ok_or_else(|| "missing memory for fields.delete".to_owned())?;
            let h = req_u32(args, 0)?;
            let key = read_cabi_string(m, encoding, req_u32(args, 1)?, req_u32(args, 2)?)?;
            let retptr = req_u32(args, 3)?;
            if let Err(e) = validate_header_name_mutable(&key) {
                return write_res_unit(mem_id, retptr, Err(e));
            }
            let Some(HostResource::HttpFields { entries, immutable }) = rt.resources.get_mut(h)
            else {
                return Err(format!("invalid fields handle {h}"));
            };
            if *immutable {
                return write_res_unit(mem_id, retptr, Err(HEADER_ERR_IMMUTABLE));
            }
            entries.retain(|(k, _)| !k.eq_ignore_ascii_case(&key));
            write_res_unit(mem_id, retptr, Ok(()))
        }
        "[method]fields.append" => {
            let m = mem_id.ok_or_else(|| "missing memory for fields.append".to_owned())?;
            let h = req_u32(args, 0)?;
            let key = read_cabi_string(m, encoding, req_u32(args, 1)?, req_u32(args, 2)?)?;
            let vp = req_u32(args, 3)?;
            let vl = req_u32(args, 4)? as usize;
            let retptr = req_u32(args, 5)?;
            if vl > 16_384 {
                return write_res_unit(mem_id, retptr, Err(HEADER_ERR_INVALID_SYNTAX));
            }
            let mut val = vec![0u8; vl];
            if vl > 0 && !guest_mem_read(m, vp, &mut val) {
                return Err("guest memory read fault in fields.append".to_owned());
            }
            if let Err(e) = validate_header_pair(&key, &val) {
                return write_res_unit(mem_id, retptr, Err(e));
            }
            let Some(HostResource::HttpFields { entries, immutable }) = rt.resources.get_mut(h)
            else {
                return Err(format!("invalid fields handle {h}"));
            };
            if *immutable {
                return write_res_unit(mem_id, retptr, Err(HEADER_ERR_IMMUTABLE));
            }
            if entries.len() >= MAX_HTTP_HEADERS {
                return write_res_unit(mem_id, retptr, Err(HEADER_ERR_INVALID_SYNTAX));
            }
            entries.push((key.to_ascii_lowercase(), val));
            write_res_unit(mem_id, retptr, Ok(()))
        }
        "[method]fields.entries" => {
            let m = mem_id.ok_or_else(|| "missing memory for fields.entries".to_owned())?;
            let h = req_u32(args, 0)?;
            let retptr = req_u32(args, 1)?;
            let Some(HostResource::HttpFields { entries, .. }) = rt.resources.get(h) else {
                return Err(format!("invalid fields handle {h}"));
            };
            let vals: Vec<crate::canon::CanonVal> = entries
                .iter()
                .map(|(k, v)| {
                    crate::canon::CanonVal::Tuple(vec![
                        crate::canon::CanonVal::String(k.clone()),
                        crate::canon::CanonVal::Bytes(v.clone()),
                    ])
                })
                .collect();
            let ty = crate::canon::ty_list(crate::canon::ResolvedType::Tuple(vec![
                crate::canon::ty_string(),
                crate::canon::ty_bytes(),
            ]));
            Ok(DispatchStep::lower_canon(
                m,
                realloc,
                encoding,
                retptr,
                ty,
                crate::canon::CanonVal::List(vals),
            ))
        }
        "[method]fields.clone" => {
            let h = req_u32(args, 0)?;
            let entries = match rt.resources.get(h) {
                Some(HostResource::HttpFields { entries, .. }) => entries.clone(),
                _ => return Err(format!("invalid fields handle {h}")),
            };
            let new_h = rt.resources.insert(HostResource::HttpFields {
                entries,
                immutable: false,
            })?;
            Ok(DispatchStep::Done(vec![CoreVal::I32(new_h as i32)]))
        }
        "[resource-drop]fields" => drop_res(rt, req_u32(args, 0)?, |r| {
            matches!(r, HostResource::HttpFields { .. })
        }),

        // -- request-options --
        "[constructor]request-options" => {
            let h = rt.resources.insert(HostResource::HttpRequestOptions {
                connect_timeout: None,
                first_byte_timeout: None,
                between_bytes_timeout: None,
            })?;
            Ok(DispatchStep::Done(vec![CoreVal::I32(h as i32)]))
        }
        "[method]request-options.connect-timeout" => {
            let h = req_u32(args, 0)?;
            let retptr = req_u32(args, 1)?;
            let Some(HostResource::HttpRequestOptions {
                connect_timeout, ..
            }) = rt.resources.get(h)
            else {
                return Err(format!("invalid request-options handle {h}"));
            };
            write_opt_u64(mem_id, retptr, *connect_timeout)
        }
        "[method]request-options.set-connect-timeout" => {
            let h = req_u32(args, 0)?;
            let val = if req_u32(args, 1)? != 0 {
                Some(req_u64(args, 2)?)
            } else {
                None
            };
            let Some(HostResource::HttpRequestOptions {
                connect_timeout, ..
            }) = rt.resources.get_mut(h)
            else {
                return Err(format!("invalid request-options handle {h}"));
            };
            *connect_timeout = val;
            Ok(DispatchStep::Done(vec![CoreVal::I32(0)]))
        }
        "[method]request-options.first-byte-timeout" => {
            let h = req_u32(args, 0)?;
            let retptr = req_u32(args, 1)?;
            let Some(HostResource::HttpRequestOptions {
                first_byte_timeout, ..
            }) = rt.resources.get(h)
            else {
                return Err(format!("invalid request-options handle {h}"));
            };
            write_opt_u64(mem_id, retptr, *first_byte_timeout)
        }
        "[method]request-options.set-first-byte-timeout" => {
            let h = req_u32(args, 0)?;
            let val = if req_u32(args, 1)? != 0 {
                Some(req_u64(args, 2)?)
            } else {
                None
            };
            let Some(HostResource::HttpRequestOptions {
                first_byte_timeout, ..
            }) = rt.resources.get_mut(h)
            else {
                return Err(format!("invalid request-options handle {h}"));
            };
            *first_byte_timeout = val;
            Ok(DispatchStep::Done(vec![CoreVal::I32(0)]))
        }
        "[method]request-options.between-bytes-timeout" => {
            let h = req_u32(args, 0)?;
            let retptr = req_u32(args, 1)?;
            let Some(HostResource::HttpRequestOptions {
                between_bytes_timeout,
                ..
            }) = rt.resources.get(h)
            else {
                return Err(format!("invalid request-options handle {h}"));
            };
            write_opt_u64(mem_id, retptr, *between_bytes_timeout)
        }
        "[method]request-options.set-between-bytes-timeout" => {
            let h = req_u32(args, 0)?;
            let val = if req_u32(args, 1)? != 0 {
                Some(req_u64(args, 2)?)
            } else {
                None
            };
            let Some(HostResource::HttpRequestOptions {
                between_bytes_timeout,
                ..
            }) = rt.resources.get_mut(h)
            else {
                return Err(format!("invalid request-options handle {h}"));
            };
            *between_bytes_timeout = val;
            Ok(DispatchStep::Done(vec![CoreVal::I32(0)]))
        }
        "[resource-drop]request-options" => drop_res(rt, req_u32(args, 0)?, |r| {
            matches!(r, HostResource::HttpRequestOptions { .. })
        }),

        // -- outgoing-request --
        "[constructor]outgoing-request" => {
            let hdr_h = req_u32(args, 0)?;
            let dropped = rt
                .resources
                .drop_matching(hdr_h, |r| matches!(r, HostResource::HttpFields { .. }))?;
            let HostResource::HttpFields { entries, .. } = dropped else {
                unreachable!();
            };
            let buf_id = rt.alloc_stream_buffer();
            let h = match rt.resources.insert(HostResource::HttpOutgoingRequest {
                method: HttpMethod::Get,
                scheme: None,
                authority: None,
                path_with_query: None,
                headers: entries,
                body_buf_id: buf_id,
                body_taken: false,
            }) {
                Ok(id) => id,
                Err(e) => {
                    rt.stream_buffers.remove(&buf_id);
                    return Err(e);
                }
            };
            Ok(DispatchStep::Done(vec![CoreVal::I32(h as i32)]))
        }
        "[method]outgoing-request.body" => {
            let h = req_u32(args, 0)?;
            let retptr = req_u32(args, 1)?;
            let buf_id = match rt.resources.get_mut(h) {
                Some(HostResource::HttpOutgoingRequest {
                    body_buf_id,
                    body_taken,
                    ..
                }) => {
                    if *body_taken {
                        return write_res_err_unit_u32(mem_id, retptr);
                    }
                    *body_taken = true;
                    *body_buf_id
                }
                _ => return Err(format!("invalid outgoing-request handle {h}")),
            };
            let bh = rt.resources.insert(HostResource::HttpOutgoingBody {
                buf_id,
                stream_taken: false,
            })?;
            write_res_ok_u32(mem_id, retptr, bh)
        }
        "[method]outgoing-request.method" => {
            let m = mem_id.ok_or_else(|| "missing memory for method".to_owned())?;
            let h = req_u32(args, 0)?;
            let retptr = req_u32(args, 1)?;
            let Some(HostResource::HttpOutgoingRequest { method, .. }) = rt.resources.get(h) else {
                return Err(format!("invalid outgoing-request handle {h}"));
            };
            write_method_step(m, realloc, retptr, encoding, method)
        }
        "[method]outgoing-request.set-method" => {
            let h = req_u32(args, 0)?;
            let method = match decode_method_args(mem_id, encoding, args, 1) {
                Ok(m) => m,
                Err(_) => return Ok(DispatchStep::Done(vec![CoreVal::I32(1)])),
            };
            let Some(HostResource::HttpOutgoingRequest { method: slot, .. }) =
                rt.resources.get_mut(h)
            else {
                return Err(format!("invalid outgoing-request handle {h}"));
            };
            *slot = method;
            Ok(DispatchStep::Done(vec![CoreVal::I32(0)]))
        }
        "[method]outgoing-request.path-with-query" => {
            let m = mem_id.ok_or_else(|| "missing memory for path-with-query".to_owned())?;
            let h = req_u32(args, 0)?;
            let retptr = req_u32(args, 1)?;
            let Some(HostResource::HttpOutgoingRequest {
                path_with_query, ..
            }) = rt.resources.get(h)
            else {
                return Err(format!("invalid outgoing-request handle {h}"));
            };
            Ok(DispatchStep::lower_canon(
                m,
                realloc,
                encoding,
                retptr,
                crate::canon::ty_option(crate::canon::ty_string()),
                crate::canon::CanonVal::Option(
                    path_with_query
                        .clone()
                        .map(|s| Box::new(crate::canon::CanonVal::String(s))),
                ),
            ))
        }
        "[method]outgoing-request.set-path-with-query" => {
            let h = req_u32(args, 0)?;
            let val = if req_u32(args, 1)? != 0 {
                let m = mem_id.ok_or_else(|| "missing memory".to_owned())?;
                let s = read_cabi_string(m, encoding, req_u32(args, 2)?, req_u32(args, 3)?)?;
                if s.bytes().any(|b| b <= 0x20 || b == 0x7f) {
                    return Ok(DispatchStep::Done(vec![CoreVal::I32(1)]));
                }
                Some(s)
            } else {
                None
            };
            let Some(HostResource::HttpOutgoingRequest {
                path_with_query, ..
            }) = rt.resources.get_mut(h)
            else {
                return Err(format!("invalid outgoing-request handle {h}"));
            };
            *path_with_query = val;
            Ok(DispatchStep::Done(vec![CoreVal::I32(0)]))
        }
        "[method]outgoing-request.scheme" => {
            let m = mem_id.ok_or_else(|| "missing memory for scheme".to_owned())?;
            let h = req_u32(args, 0)?;
            let retptr = req_u32(args, 1)?;
            let Some(HostResource::HttpOutgoingRequest { scheme, .. }) = rt.resources.get(h) else {
                return Err(format!("invalid outgoing-request handle {h}"));
            };
            write_opt_scheme_step(m, realloc, retptr, encoding, scheme.as_ref())
        }
        "[method]outgoing-request.set-scheme" => {
            let h = req_u32(args, 0)?;
            let val = if req_u32(args, 1)? != 0 {
                match decode_scheme_args(mem_id, encoding, args, 2) {
                    Ok(s) => Some(s),
                    Err(_) => return Ok(DispatchStep::Done(vec![CoreVal::I32(1)])),
                }
            } else {
                None
            };
            let Some(HostResource::HttpOutgoingRequest { scheme, .. }) = rt.resources.get_mut(h)
            else {
                return Err(format!("invalid outgoing-request handle {h}"));
            };
            *scheme = val;
            Ok(DispatchStep::Done(vec![CoreVal::I32(0)]))
        }
        "[method]outgoing-request.authority" => {
            let m = mem_id.ok_or_else(|| "missing memory for authority".to_owned())?;
            let h = req_u32(args, 0)?;
            let retptr = req_u32(args, 1)?;
            let Some(HostResource::HttpOutgoingRequest { authority, .. }) = rt.resources.get(h)
            else {
                return Err(format!("invalid outgoing-request handle {h}"));
            };
            Ok(DispatchStep::lower_canon(
                m,
                realloc,
                encoding,
                retptr,
                crate::canon::ty_option(crate::canon::ty_string()),
                crate::canon::CanonVal::Option(
                    authority
                        .clone()
                        .map(|s| Box::new(crate::canon::CanonVal::String(s))),
                ),
            ))
        }
        "[method]outgoing-request.set-authority" => {
            let h = req_u32(args, 0)?;
            let val = if req_u32(args, 1)? != 0 {
                let m = mem_id.ok_or_else(|| "missing memory".to_owned())?;
                let s = read_cabi_string(m, encoding, req_u32(args, 2)?, req_u32(args, 3)?)?;
                if s.bytes().any(|b| b <= 0x20 || b == 0x7f) {
                    return Ok(DispatchStep::Done(vec![CoreVal::I32(1)]));
                }
                Some(s)
            } else {
                None
            };
            let Some(HostResource::HttpOutgoingRequest { authority, .. }) = rt.resources.get_mut(h)
            else {
                return Err(format!("invalid outgoing-request handle {h}"));
            };
            *authority = val;
            Ok(DispatchStep::Done(vec![CoreVal::I32(0)]))
        }
        "[method]outgoing-request.headers" => {
            let h = req_u32(args, 0)?;
            let entries = match rt.resources.get(h) {
                Some(HostResource::HttpOutgoingRequest { headers, .. }) => headers.clone(),
                _ => return Err(format!("invalid outgoing-request handle {h}")),
            };
            let fh = rt.resources.insert(HostResource::HttpFields {
                entries,
                immutable: true,
            })?;
            Ok(DispatchStep::Done(vec![CoreVal::I32(fh as i32)]))
        }
        "[resource-drop]outgoing-request" => {
            if let Some(dropped) = rt
                .resources
                .drop_resource_matching(req_u32(args, 0)?, |r| {
                    matches!(r, HostResource::HttpOutgoingRequest { .. })
                })?
            {
                reclaim_dropped_http_resource(
                    &mut rt.stream_buffers,
                    &mut rt.stream_trailers,
                    &dropped,
                );
            }
            Ok(DispatchStep::Done(Vec::new()))
        }

        // -- outgoing-body --
        "[method]outgoing-body.write" => {
            let h = req_u32(args, 0)?;
            let retptr = req_u32(args, 1)?;
            let buf_id = match rt.resources.get_mut(h) {
                Some(HostResource::HttpOutgoingBody {
                    buf_id,
                    stream_taken,
                }) => {
                    if *stream_taken {
                        return write_res_err_unit_u32(mem_id, retptr);
                    }
                    *stream_taken = true;
                    *buf_id
                }
                _ => return Err(format!("invalid outgoing-body handle {h}")),
            };
            let sh = rt.resources.insert(HostResource::OutputStream {
                kind: OutputStreamKind::Buffer { target_id: buf_id },
                closed: false,
            })?;
            write_res_ok_u32(mem_id, retptr, sh)
        }
        "[static]outgoing-body.finish" => {
            let h = req_u32(args, 0)?;
            let has_trailers = req_u32(args, 1)? != 0;
            let trailers_h = req_u32(args, 2)?;
            let retptr = req_u32(args, 3)?;
            let body_res = rt
                .resources
                .drop_matching(h, |r| matches!(r, HostResource::HttpOutgoingBody { .. }))?;
            let HostResource::HttpOutgoingBody { buf_id, .. } = body_res else {
                unreachable!();
            };
            let mut ret = [0u8; 40];
            if has_trailers {
                let tr_res = rt
                    .resources
                    .drop_matching(trailers_h, |r| matches!(r, HostResource::HttpFields { .. }))?;
                let HostResource::HttpFields { entries, .. } = tr_res else {
                    unreachable!();
                };
                if !entries.is_empty() {
                    if rt.stream_buffers.contains_key(&buf_id) {
                        rt.stream_trailers.insert(buf_id, entries);
                    } else {
                        ret[0] = 1;
                        ret[8] = HTTP_ERR_HTTP_PROTOCOL_ERROR;
                    }
                }
            }
            // result<_, error-code> (40 bytes, disc 0 = Ok)
            write_retptr(mem_id, retptr, &ret)?;
            Ok(DispatchStep::Done(Vec::new()))
        }
        "[resource-drop]outgoing-body" => drop_res(rt, req_u32(args, 0)?, |r| {
            matches!(r, HostResource::HttpOutgoingBody { .. })
        }),

        // -- incoming-response --
        "[method]incoming-response.status" => {
            let h = req_u32(args, 0)?;
            let Some(HostResource::HttpIncomingResponse { status, .. }) = rt.resources.get(h)
            else {
                return Err(format!("invalid incoming-response handle {h}"));
            };
            Ok(DispatchStep::Done(vec![CoreVal::I32(i32::from(*status))]))
        }
        "[method]incoming-response.headers" => {
            let h = req_u32(args, 0)?;
            let entries = match rt.resources.get(h) {
                Some(HostResource::HttpIncomingResponse { headers, .. }) => headers.clone(),
                _ => return Err(format!("invalid incoming-response handle {h}")),
            };
            let fh = rt.resources.insert(HostResource::HttpFields {
                entries,
                immutable: true,
            })?;
            Ok(DispatchStep::Done(vec![CoreVal::I32(fh as i32)]))
        }
        "[method]incoming-response.consume" => {
            let h = req_u32(args, 0)?;
            let retptr = req_u32(args, 1)?;
            let (body, trailers) = match rt.resources.get_mut(h) {
                Some(HostResource::HttpIncomingResponse { body, trailers, .. }) => {
                    let Some(data) = body.take() else {
                        return write_res_err_unit_u32(mem_id, retptr);
                    };
                    (data, trailers.take())
                }
                _ => return Err(format!("invalid incoming-response handle {h}")),
            };
            let bh = rt.resources.insert(HostResource::HttpIncomingBody {
                data: Some(body),
                trailers,
            })?;
            write_res_ok_u32(mem_id, retptr, bh)
        }
        "[resource-drop]incoming-response" => drop_res(rt, req_u32(args, 0)?, |r| {
            matches!(r, HostResource::HttpIncomingResponse { .. })
        }),

        // -- incoming-body & future-trailers --
        "[method]incoming-body.stream" => {
            let h = req_u32(args, 0)?;
            let retptr = req_u32(args, 1)?;
            let data = match rt.resources.get_mut(h) {
                Some(HostResource::HttpIncomingBody { data, .. }) => match data.take() {
                    Some(d) => d,
                    None => return write_res_err_unit_u32(mem_id, retptr),
                },
                _ => return Err(format!("invalid incoming-body handle {h}")),
            };
            let sh = rt.resources.insert(HostResource::InputStream {
                kind: InputStreamKind::Memory { data, pos: 0 },
                closed: false,
            })?;
            write_res_ok_u32(mem_id, retptr, sh)
        }
        "[static]incoming-body.finish" => {
            let h = req_u32(args, 0)?;
            let dropped = rt
                .resources
                .drop_matching(h, |r| matches!(r, HostResource::HttpIncomingBody { .. }))?;
            let HostResource::HttpIncomingBody { trailers, .. } = dropped else {
                unreachable!();
            };
            let fh = rt.resources.insert(HostResource::HttpFutureTrailers {
                trailers,
                taken: false,
            })?;
            Ok(DispatchStep::Done(vec![CoreVal::I32(fh as i32)]))
        }
        "[resource-drop]incoming-body" => drop_res(rt, req_u32(args, 0)?, |r| {
            matches!(r, HostResource::HttpIncomingBody { .. })
        }),
        "[method]future-trailers.subscribe" => {
            let h = req_u32(args, 0)?;
            if !matches!(
                rt.resources.get(h),
                Some(HostResource::HttpFutureTrailers { .. })
            ) {
                return Err(format!("invalid future-trailers handle {h}"));
            }
            let ph = rt
                .resources
                .insert(HostResource::Pollable(PollableKind::AlwaysReady))?;
            Ok(DispatchStep::Done(vec![CoreVal::I32(ph as i32)]))
        }
        "[method]future-trailers.get" => {
            let h = req_u32(args, 0)?;
            let retptr = req_u32(args, 1)?;
            let mut ret = [0u8; 56];
            let res = match rt.resources.get_mut(h) {
                Some(HostResource::HttpFutureTrailers { trailers, taken }) => {
                    if *taken {
                        None
                    } else {
                        *taken = true;
                        Some(trailers.take())
                    }
                }
                _ => return Err(format!("invalid future-trailers handle {h}")),
            };
            ret[0] = 1; // Some
            match res {
                None => {
                    ret[8] = 1; // Err(()) already taken
                }
                Some(None) => {
                    ret[8] = 0;
                    ret[16] = 0;
                    ret[24] = 0; // None trailers
                }
                Some(Some(entries)) => {
                    let fh = rt.resources.insert(HostResource::HttpFields {
                        entries,
                        immutable: true,
                    })?;
                    ret[8] = 0;
                    ret[16] = 0;
                    ret[24] = 1; // Some(fields)
                    ret[28..32].copy_from_slice(&fh.to_le_bytes());
                }
            }
            write_retptr(mem_id, retptr, &ret)?;
            Ok(DispatchStep::Done(Vec::new()))
        }
        "[resource-drop]future-trailers" => drop_res(rt, req_u32(args, 0)?, |r| {
            matches!(r, HostResource::HttpFutureTrailers { .. })
        }),

        // -- future-incoming-response --
        "[method]future-incoming-response.subscribe" => {
            let h = req_u32(args, 0)?;
            if !matches!(
                rt.resources.get(h),
                Some(HostResource::HttpFutureIncomingResponse { .. })
            ) {
                return Err(format!("invalid future-incoming-response handle {h}"));
            }
            let ph = rt
                .resources
                .insert(HostResource::Pollable(PollableKind::AlwaysReady))?;
            Ok(DispatchStep::Done(vec![CoreVal::I32(ph as i32)]))
        }
        "[method]future-incoming-response.get" => {
            let h = req_u32(args, 0)?;
            let retptr = req_u32(args, 1)?;
            let pending_req = match rt.resources.get_mut(h) {
                Some(HostResource::HttpFutureIncomingResponse { pending, .. }) => pending.take(),
                _ => return Err(format!("invalid future-incoming-response handle {h}")),
            };
            if let Some(req) = pending_req {
                let body = rt
                    .stream_buffers
                    .remove(&req.body_buf_id)
                    .unwrap_or_default();
                let req_trailers = rt.stream_trailers.remove(&req.body_buf_id);
                let outcome =
                    match execute_http_request(rt.svc_handle, &req, &body, req_trailers.as_deref())
                    {
                        Ok((status, headers, resp_body, trailers)) => {
                            let resp_h =
                                rt.resources.insert(HostResource::HttpIncomingResponse {
                                    status,
                                    headers,
                                    body: Some(resp_body),
                                    trailers,
                                })?;
                            Ok(resp_h)
                        }
                        Err(code) => Err(code),
                    };
                if let Some(HostResource::HttpFutureIncomingResponse { result, .. }) =
                    rt.resources.get_mut(h)
                {
                    *result = Some(outcome);
                }
            }
            let mut ret = [0u8; 56];
            let Some(HostResource::HttpFutureIncomingResponse { result, taken, .. }) =
                rt.resources.get_mut(h)
            else {
                return Err(format!("invalid future-incoming-response handle {h}"));
            };
            ret[0] = 1; // Some
            if *taken {
                ret[8] = 1; // Err(()) already taken
            } else {
                *taken = true;
                ret[8] = 0; // Ok
                match result.take() {
                    Some(Ok(resp_h)) => {
                        ret[16] = 0; // Ok(resp_h)
                        ret[24..28].copy_from_slice(&resp_h.to_le_bytes());
                    }
                    Some(Err(code)) => {
                        ret[16] = 1; // Err(error-code)
                        ret[24] = code;
                    }
                    None => {
                        ret[16] = 1;
                        ret[24] = HTTP_ERR_HTTP_PROTOCOL_ERROR;
                    }
                }
            }
            write_retptr(mem_id, retptr, &ret)?;
            Ok(DispatchStep::Done(Vec::new()))
        }
        "[resource-drop]future-incoming-response" => {
            if let Some(dropped) = rt
                .resources
                .drop_resource_matching(req_u32(args, 0)?, |r| {
                    matches!(r, HostResource::HttpFutureIncomingResponse { .. })
                })?
            {
                reclaim_dropped_http_resource(
                    &mut rt.stream_buffers,
                    &mut rt.stream_trailers,
                    &dropped,
                );
            }
            Ok(DispatchStep::Done(Vec::new()))
        }

        // -- incoming-request (server) --
        "[method]incoming-request.method" => {
            let m = mem_id.ok_or_else(|| "missing memory".to_owned())?;
            let h = req_u32(args, 0)?;
            let retptr = req_u32(args, 1)?;
            let Some(HostResource::HttpIncomingRequest { method, .. }) = rt.resources.get(h) else {
                return Err(format!("invalid incoming-request handle {h}"));
            };
            write_method_step(m, realloc, retptr, encoding, method)
        }
        "[method]incoming-request.path-with-query" => {
            let m = mem_id.ok_or_else(|| "missing memory".to_owned())?;
            let h = req_u32(args, 0)?;
            let retptr = req_u32(args, 1)?;
            let Some(HostResource::HttpIncomingRequest {
                path_with_query, ..
            }) = rt.resources.get(h)
            else {
                return Err(format!("invalid incoming-request handle {h}"));
            };
            Ok(DispatchStep::lower_canon(
                m,
                realloc,
                encoding,
                retptr,
                crate::canon::ty_option(crate::canon::ty_string()),
                crate::canon::CanonVal::Option(
                    path_with_query
                        .clone()
                        .map(|s| Box::new(crate::canon::CanonVal::String(s))),
                ),
            ))
        }
        "[method]incoming-request.scheme" => {
            let m = mem_id.ok_or_else(|| "missing memory".to_owned())?;
            let h = req_u32(args, 0)?;
            let retptr = req_u32(args, 1)?;
            let Some(HostResource::HttpIncomingRequest { scheme, .. }) = rt.resources.get(h) else {
                return Err(format!("invalid incoming-request handle {h}"));
            };
            write_opt_scheme_step(m, realloc, retptr, encoding, scheme.as_ref())
        }
        "[method]incoming-request.authority" => {
            let m = mem_id.ok_or_else(|| "missing memory".to_owned())?;
            let h = req_u32(args, 0)?;
            let retptr = req_u32(args, 1)?;
            let Some(HostResource::HttpIncomingRequest { authority, .. }) = rt.resources.get(h)
            else {
                return Err(format!("invalid incoming-request handle {h}"));
            };
            Ok(DispatchStep::lower_canon(
                m,
                realloc,
                encoding,
                retptr,
                crate::canon::ty_option(crate::canon::ty_string()),
                crate::canon::CanonVal::Option(
                    authority
                        .clone()
                        .map(|s| Box::new(crate::canon::CanonVal::String(s))),
                ),
            ))
        }
        "[method]incoming-request.headers" => {
            let h = req_u32(args, 0)?;
            let entries = match rt.resources.get(h) {
                Some(HostResource::HttpIncomingRequest { headers, .. }) => headers.clone(),
                _ => return Err(format!("invalid incoming-request handle {h}")),
            };
            let fh = rt.resources.insert(HostResource::HttpFields {
                entries,
                immutable: true,
            })?;
            Ok(DispatchStep::Done(vec![CoreVal::I32(fh as i32)]))
        }
        "[method]incoming-request.consume" => {
            let h = req_u32(args, 0)?;
            let retptr = req_u32(args, 1)?;
            let (body, trailers) = match rt.resources.get_mut(h) {
                Some(HostResource::HttpIncomingRequest { body, trailers, .. }) => {
                    let Some(data) = body.take() else {
                        return write_res_err_unit_u32(mem_id, retptr);
                    };
                    (data, trailers.take())
                }
                _ => return Err(format!("invalid incoming-request handle {h}")),
            };
            let bh = rt.resources.insert(HostResource::HttpIncomingBody {
                data: Some(body),
                trailers,
            })?;
            write_res_ok_u32(mem_id, retptr, bh)
        }
        "[resource-drop]incoming-request" => drop_res(rt, req_u32(args, 0)?, |r| {
            matches!(r, HostResource::HttpIncomingRequest { .. })
        }),

        // -- outgoing-response & response-outparam (server) --
        "[constructor]outgoing-response" => {
            let hdr_h = req_u32(args, 0)?;
            let dropped = rt
                .resources
                .drop_matching(hdr_h, |r| matches!(r, HostResource::HttpFields { .. }))?;
            let HostResource::HttpFields { entries, .. } = dropped else {
                unreachable!();
            };
            let buf_id = rt.alloc_stream_buffer();
            let h = match rt.resources.insert(HostResource::HttpOutgoingResponse {
                status: 200,
                headers: entries,
                body_buf_id: buf_id,
                body_taken: false,
            }) {
                Ok(id) => id,
                Err(e) => {
                    rt.stream_buffers.remove(&buf_id);
                    return Err(e);
                }
            };
            Ok(DispatchStep::Done(vec![CoreVal::I32(h as i32)]))
        }
        "[method]outgoing-response.status-code" => {
            let h = req_u32(args, 0)?;
            let Some(HostResource::HttpOutgoingResponse { status, .. }) = rt.resources.get(h)
            else {
                return Err(format!("invalid outgoing-response handle {h}"));
            };
            Ok(DispatchStep::Done(vec![CoreVal::I32(i32::from(*status))]))
        }
        "[method]outgoing-response.set-status-code" => {
            let h = req_u32(args, 0)?;
            let code = req_u32(args, 1)? as u16;
            if !(100..=599).contains(&code) {
                return Ok(DispatchStep::Done(vec![CoreVal::I32(1)]));
            }
            let Some(HostResource::HttpOutgoingResponse { status, .. }) = rt.resources.get_mut(h)
            else {
                return Err(format!("invalid outgoing-response handle {h}"));
            };
            *status = code;
            Ok(DispatchStep::Done(vec![CoreVal::I32(0)]))
        }
        "[method]outgoing-response.headers" => {
            let h = req_u32(args, 0)?;
            let entries = match rt.resources.get(h) {
                Some(HostResource::HttpOutgoingResponse { headers, .. }) => headers.clone(),
                _ => return Err(format!("invalid outgoing-response handle {h}")),
            };
            let fh = rt.resources.insert(HostResource::HttpFields {
                entries,
                immutable: true,
            })?;
            Ok(DispatchStep::Done(vec![CoreVal::I32(fh as i32)]))
        }
        "[method]outgoing-response.body" => {
            let h = req_u32(args, 0)?;
            let retptr = req_u32(args, 1)?;
            let buf_id = match rt.resources.get_mut(h) {
                Some(HostResource::HttpOutgoingResponse {
                    body_buf_id,
                    body_taken,
                    ..
                }) => {
                    if *body_taken {
                        return write_res_err_unit_u32(mem_id, retptr);
                    }
                    *body_taken = true;
                    *body_buf_id
                }
                _ => return Err(format!("invalid outgoing-response handle {h}")),
            };
            let bh = rt.resources.insert(HostResource::HttpOutgoingBody {
                buf_id,
                stream_taken: false,
            })?;
            write_res_ok_u32(mem_id, retptr, bh)
        }
        "[resource-drop]outgoing-response" => {
            if let Some(dropped) = rt
                .resources
                .drop_resource_matching(req_u32(args, 0)?, |r| {
                    matches!(r, HostResource::HttpOutgoingResponse { .. })
                })?
            {
                reclaim_dropped_http_resource(
                    &mut rt.stream_buffers,
                    &mut rt.stream_trailers,
                    &dropped,
                );
            }
            Ok(DispatchStep::Done(Vec::new()))
        }
        "[static]response-outparam.set" => {
            // `param: own<response-outparam>`, `response: result<own<outgoing-response>, error-code>`
            let param_h = req_u32(args, 0)?;
            let disc = req_u32(args, 1)?;
            let payload_u32 = req_u32(args, 2)?;
            let dropped = rt.resources.drop_matching(param_h, |r| {
                matches!(r, HostResource::HttpResponseOutparam { .. })
            })?;
            let HostResource::HttpResponseOutparam { slot_id } = dropped else {
                unreachable!();
            };
            if disc == 0 {
                let resp_res = rt.resources.drop_matching(payload_u32, |r| {
                    matches!(r, HostResource::HttpOutgoingResponse { .. })
                })?;
                let HostResource::HttpOutgoingResponse {
                    status,
                    headers,
                    body_buf_id,
                    ..
                } = resp_res
                else {
                    unreachable!();
                };
                rt.pending_http_responses.insert(
                    slot_id,
                    Ok(CompletedServerResponse {
                        status,
                        headers,
                        body_buf_id,
                    }),
                );
            } else {
                rt.pending_http_responses
                    .insert(slot_id, Err(payload_u32 as u8));
            }
            Ok(DispatchStep::Done(Vec::new()))
        }
        "[resource-drop]response-outparam" => drop_res(rt, req_u32(args, 0)?, |r| {
            matches!(r, HostResource::HttpResponseOutparam { .. })
        }),
        _ => Err(format!(
            "unsupported WASI HTTP interface `wasi:http/types::{name}`"
        )),
    }
}

fn handle_outgoing_request(
    rt: &mut ComponentRuntime,
    mem_id: Option<u32>,
    args: &[CoreVal],
) -> Result<DispatchStep, String> {
    let req_h = req_u32(args, 0)?;
    let has_opts = req_u32(args, 1)? != 0;
    let opts_h = req_u32(args, 2)?;
    let retptr = req_u32(args, 3)?;

    let req_res = rt.resources.drop_matching(req_h, |r| {
        matches!(r, HostResource::HttpOutgoingRequest { .. })
    })?;
    let HostResource::HttpOutgoingRequest {
        method,
        scheme,
        authority,
        path_with_query,
        headers,
        body_buf_id,
        ..
    } = req_res
    else {
        unreachable!();
    };
    let (connect_timeout, first_byte_timeout, between_bytes_timeout) = if has_opts {
        match rt.resources.drop_matching(opts_h, |r| {
            matches!(r, HostResource::HttpRequestOptions { .. })
        }) {
            Ok(HostResource::HttpRequestOptions {
                connect_timeout,
                first_byte_timeout,
                between_bytes_timeout,
            }) => (connect_timeout, first_byte_timeout, between_bytes_timeout),
            Ok(_) => unreachable!(),
            Err(e) => {
                rt.stream_buffers.remove(&body_buf_id);
                rt.stream_trailers.remove(&body_buf_id);
                return Err(e);
            }
        }
    } else {
        (None, None, None)
    };

    if authority.as_deref().unwrap_or("").is_empty() {
        rt.stream_buffers.remove(&body_buf_id);
        rt.stream_trailers.remove(&body_buf_id);
        let mut ret = [0u8; 40];
        ret[0] = 1;
        ret[8] = HTTP_ERR_HTTP_REQUEST_URI_INVALID;
        write_retptr(mem_id, retptr, &ret)?;
        return Ok(DispatchStep::Done(Vec::new()));
    }

    let fh = match rt
        .resources
        .insert(HostResource::HttpFutureIncomingResponse {
            pending: Some(PendingHttpRequest {
                method,
                scheme,
                authority,
                path_with_query,
                headers,
                body_buf_id,
                connect_timeout,
                first_byte_timeout,
                between_bytes_timeout,
            }),
            result: None,
            taken: false,
        }) {
        Ok(id) => id,
        Err(e) => {
            rt.stream_buffers.remove(&body_buf_id);
            rt.stream_trailers.remove(&body_buf_id);
            return Err(e);
        }
    };
    let mut ret = [0u8; 40];
    ret[0] = 0; // Ok
    ret[8..12].copy_from_slice(&fh.to_le_bytes());
    write_retptr(mem_id, retptr, &ret)?;
    Ok(DispatchStep::Done(Vec::new()))
}

// ---------------------------------------------------------------------------
// Resource cleanup & ABI helpers
// ---------------------------------------------------------------------------

/// Reclaims any `stream_buffers` and `stream_trailers` entries owned by a dropped HTTP resource.
pub fn reclaim_dropped_http_resource(
    stream_buffers: &mut std::collections::BTreeMap<u32, Vec<u8>>,
    stream_trailers: &mut std::collections::BTreeMap<u32, Vec<(String, Vec<u8>)>>,
    dropped: &HostResource,
) {
    match dropped {
        HostResource::HttpOutgoingRequest { body_buf_id, .. }
        | HostResource::HttpOutgoingResponse { body_buf_id, .. } => {
            stream_buffers.remove(body_buf_id);
            stream_trailers.remove(body_buf_id);
        }
        HostResource::HttpFutureIncomingResponse {
            pending: Some(req), ..
        } => {
            stream_buffers.remove(&req.body_buf_id);
            stream_trailers.remove(&req.body_buf_id);
        }
        _ => {}
    }
}

fn drop_res<F>(rt: &mut ComponentRuntime, h: u32, pred: F) -> Result<DispatchStep, String>
where
    F: FnOnce(&HostResource) -> bool,
{
    let _ = rt.resources.drop_resource_matching(h, pred)?;
    Ok(DispatchStep::Done(Vec::new()))
}

fn write_res_unit(
    mem_id: Option<u32>,
    retptr: u32,
    res: Result<(), u8>,
) -> Result<DispatchStep, String> {
    let bytes = match res {
        Ok(()) => [0u8, 0u8],
        Err(e) => [1u8, e],
    };
    write_retptr(mem_id, retptr, &bytes)?;
    Ok(DispatchStep::Done(Vec::new()))
}

fn write_res_ok_u32(mem_id: Option<u32>, retptr: u32, val: u32) -> Result<DispatchStep, String> {
    let mut ret = [0u8; 8];
    ret[0] = 0;
    ret[4..8].copy_from_slice(&val.to_le_bytes());
    write_retptr(mem_id, retptr, &ret)?;
    Ok(DispatchStep::Done(Vec::new()))
}

fn write_res_err_u32(mem_id: Option<u32>, retptr: u32, err: u8) -> Result<DispatchStep, String> {
    let mut ret = [0u8; 8];
    ret[0] = 1;
    ret[4] = err;
    write_retptr(mem_id, retptr, &ret)?;
    Ok(DispatchStep::Done(Vec::new()))
}

fn write_res_err_unit_u32(mem_id: Option<u32>, retptr: u32) -> Result<DispatchStep, String> {
    let mut ret = [0u8; 8];
    ret[0] = 1;
    write_retptr(mem_id, retptr, &ret)?;
    Ok(DispatchStep::Done(Vec::new()))
}

fn write_opt_u64(
    mem_id: Option<u32>,
    retptr: u32,
    val: Option<u64>,
) -> Result<DispatchStep, String> {
    let mut ret = [0u8; 16];
    if let Some(v) = val {
        ret[0] = 1;
        ret[8..16].copy_from_slice(&v.to_le_bytes());
    }
    write_retptr(mem_id, retptr, &ret)?;
    Ok(DispatchStep::Done(Vec::new()))
}

pub(crate) fn decode_method_args(
    mem_id: Option<u32>,
    encoding: StringEncoding,
    args: &[CoreVal],
    base: usize,
) -> Result<HttpMethod, ()> {
    match req_u32(args, base).map_err(|_| ())? {
        0 => Ok(HttpMethod::Get),
        1 => Ok(HttpMethod::Head),
        2 => Ok(HttpMethod::Post),
        3 => Ok(HttpMethod::Put),
        4 => Ok(HttpMethod::Delete),
        5 => Ok(HttpMethod::Connect),
        6 => Ok(HttpMethod::Options),
        7 => Ok(HttpMethod::Trace),
        8 => Ok(HttpMethod::Patch),
        9 => {
            let m = mem_id.ok_or(())?;
            let s = read_cabi_string(
                m,
                encoding,
                req_u32(args, base + 1).map_err(|_| ())?,
                req_u32(args, base + 2).map_err(|_| ())?,
            )
            .map_err(|_| ())?;
            if !is_valid_header_name(&s) {
                return Err(());
            }
            Ok(HttpMethod::Other(s))
        }
        _ => Err(()),
    }
}

pub(crate) fn decode_scheme_args(
    mem_id: Option<u32>,
    encoding: StringEncoding,
    args: &[CoreVal],
    base: usize,
) -> Result<HttpScheme, ()> {
    match req_u32(args, base).map_err(|_| ())? {
        0 => Ok(HttpScheme::Http),
        1 => Ok(HttpScheme::Https),
        2 => {
            let m = mem_id.ok_or(())?;
            let s = read_cabi_string(
                m,
                encoding,
                req_u32(args, base + 1).map_err(|_| ())?,
                req_u32(args, base + 2).map_err(|_| ())?,
            )
            .map_err(|_| ())?;
            if s.is_empty() {
                return Err(());
            }
            Ok(HttpScheme::Other(s))
        }
        _ => Err(()),
    }
}

pub(crate) fn write_method_step(
    mem_id: u32,
    realloc: Option<u32>,
    retptr: u32,
    encoding: StringEncoding,
    method: &HttpMethod,
) -> Result<DispatchStep, String> {
    match method {
        HttpMethod::Other(s) => {
            let mut cases = vec![None; 9];
            cases.push(Some(crate::canon::ty_string()));
            Ok(DispatchStep::lower_canon(
                mem_id,
                realloc,
                encoding,
                retptr,
                crate::canon::ResolvedType::Variant(cases),
                crate::canon::CanonVal::Variant(
                    9,
                    Some(Box::new(crate::canon::CanonVal::String(s.clone()))),
                ),
            ))
        }
        other => {
            let mut ret = [0u8; 12];
            ret[0] = other.disc();
            write_retptr(Some(mem_id), retptr, &ret)?;
            Ok(DispatchStep::Done(Vec::new()))
        }
    }
}

pub(crate) fn write_opt_scheme_step(
    mem_id: u32,
    realloc: Option<u32>,
    retptr: u32,
    encoding: StringEncoding,
    scheme: Option<&HttpScheme>,
) -> Result<DispatchStep, String> {
    match scheme {
        None => {
            write_retptr(Some(mem_id), retptr, &[0u8; 16])?;
            Ok(DispatchStep::Done(Vec::new()))
        }
        Some(HttpScheme::Other(s)) => {
            let scheme_ty = crate::canon::ResolvedType::Variant(vec![
                None,
                None,
                Some(crate::canon::ty_string()),
            ]);
            Ok(DispatchStep::lower_canon(
                mem_id,
                realloc,
                encoding,
                retptr,
                crate::canon::ty_option(scheme_ty),
                crate::canon::CanonVal::Option(Some(Box::new(crate::canon::CanonVal::Variant(
                    2,
                    Some(Box::new(crate::canon::CanonVal::String(s.clone()))),
                )))),
            ))
        }
        Some(other) => {
            let mut ret = [0u8; 16];
            ret[0] = 1;
            ret[4] = other.disc();
            write_retptr(Some(mem_id), retptr, &ret)?;
            Ok(DispatchStep::Done(Vec::new()))
        }
    }
}
