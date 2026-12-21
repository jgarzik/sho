//! WASI 0.2 `wasi:http/types`, `wasi:http/outgoing-handler`, and
//! `wasi:http/incoming-handler` HTTP/1.1 client/server engine layered over
//! `sho.ring_enter` (`OP_NET_*`, `OP_DNS_RESOLVE`, and optional inline
//! `OP_IPC_CALL` TLS via `HostServiceBroker`).

use crate::canon::read_cabi_string;
use crate::component::{ComponentRuntime, DispatchStep};
use crate::host::{
    CLOCK_MONOTONIC_NS, CoreVal, GuestCqe, GuestSqe, IO_POLL_ERR, IO_POLL_HUP, IO_POLL_IN,
    IO_POLL_RDHUP, MAX_IO_CHUNK_BYTES, NET_AF_INET, NET_AF_INET6, NET_OPT_REUSEADDR,
    NET_OPT_REUSEPORT, NET_RECV_NONBLOCK, NET_SOCK_STREAM, NET_SOCKOPT_LOCAL_ADDR, OP_CANCEL,
    OP_IO_CLOSE, OP_IO_POLL, OP_NET_ACCEPT, OP_NET_BIND, OP_NET_CONNECT, OP_NET_LISTEN,
    OP_NET_RECV, OP_NET_SEND, OP_NET_SOCKET, OP_NET_SOCKOPT, OP_TIMEOUT, RING_EIO, RING_EPERM,
    clock_read_u64, guest_mem_read, ipc_call, ring_enter, ring_submit_one,
};
use crate::plan::StringEncoding;
use crate::resources::{
    CompletedServerResponse, HostResource, HttpMethod, HttpScheme, InputStreamKind,
    OutputStreamKind, PendingHttpRequest, PollableKind,
};
use crate::sockets::{resolve_host_to_wire_addrs, set_sockopt_i32};
use crate::wasi_core::write_retptr;

// `wasi:http/types::header-error` discriminants.
pub const HEADER_ERR_INVALID_SYNTAX: u8 = 0;
pub const HEADER_ERR_FORBIDDEN: u8 = 1;
pub const HEADER_ERR_IMMUTABLE: u8 = 2;

// `wasi:http/types::error-code` discriminants (subset used by client/server).
pub const HTTP_ERR_DNS_ERROR: u8 = 1;
pub const HTTP_ERR_DESTINATION_IP_PROHIBITED: u8 = 4;
pub const HTTP_ERR_CONNECTION_REFUSED: u8 = 6;
pub const HTTP_ERR_CONNECTION_TERMINATED: u8 = 7;
pub const HTTP_ERR_CONNECTION_TIMEOUT: u8 = 8;
pub const HTTP_ERR_CONNECTION_READ_TIMEOUT: u8 = 9;
pub const HTTP_ERR_TLS_PROTOCOL_ERROR: u8 = 12;
pub const HTTP_ERR_HTTP_REQUEST_DENIED: u8 = 15;
pub const HTTP_ERR_HTTP_REQUEST_METHOD_INVALID: u8 = 18;
pub const HTTP_ERR_HTTP_REQUEST_URI_INVALID: u8 = 19;
pub const HTTP_ERR_HTTP_RESPONSE_INCOMPLETE: u8 = 25;
pub const HTTP_ERR_HTTP_PROTOCOL_ERROR: u8 = 35;

// `shojs` `HostServiceBroker` TLS opcodes over `OP_IPC_CALL`.
const SVC_TLS_CLIENT_NEW: u16 = 20;
const SVC_TLS_FEED: u16 = 22;
const SVC_TLS_CLOSE: u16 = 23;

const MAX_HTTP_HEADER_BYTES: usize = 64 * 1024;
const MAX_HTTP_HEADERS: usize = 256;
const MAX_HTTP_BODY_BYTES: usize = 32 * 1024 * 1024;
const MAX_INTERIM_RESPONSES: usize = 16;
const SERVER_HEADER_TIMEOUT_NS: u64 = 10_000_000_000;
const SERVER_IDLE_TIMEOUT_NS: u64 = 30_000_000_000;

// ---------------------------------------------------------------------------
// Header validation
// ---------------------------------------------------------------------------

pub fn is_valid_header_name(name: &str) -> bool {
    !name.is_empty()
        && name.len() <= 256
        && name.bytes().all(|b| {
            b.is_ascii_alphanumeric()
                || matches!(
                    b,
                    b'!' | b'#'
                        | b'$'
                        | b'%'
                        | b'&'
                        | b'\''
                        | b'*'
                        | b'+'
                        | b'-'
                        | b'.'
                        | b'^'
                        | b'_'
                        | b'`'
                        | b'|'
                        | b'~'
                )
        })
}

pub fn is_valid_header_value(val: &[u8]) -> bool {
    val.len() <= 16_384 && !val.iter().any(|&b| b == b'\r' || b == b'\n' || b == 0)
}

fn validate_header_name_mutable(name: &str) -> Result<(), u8> {
    if !is_valid_header_name(name) {
        return Err(HEADER_ERR_INVALID_SYNTAX);
    }
    if name.eq_ignore_ascii_case("host")
        || name.eq_ignore_ascii_case("connection")
        || name.eq_ignore_ascii_case("keep-alive")
        || name.eq_ignore_ascii_case("proxy-connection")
        || name.eq_ignore_ascii_case("transfer-encoding")
        || name.eq_ignore_ascii_case("upgrade")
    {
        return Err(HEADER_ERR_FORBIDDEN);
    }
    Ok(())
}

fn validate_header_pair(name: &str, val: &[u8]) -> Result<(), u8> {
    validate_header_name_mutable(name)?;
    if !is_valid_header_value(val) {
        return Err(HEADER_ERR_INVALID_SYNTAX);
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// `wasi:http/*` Component ABI dispatcher
// ---------------------------------------------------------------------------

pub fn dispatch_wasi_http(
    rt: &mut ComponentRuntime,
    iface: &str,
    name: &str,
    mem_id: Option<u32>,
    realloc: Option<u32>,
    encoding: StringEncoding,
    args: &[CoreVal],
) -> Result<DispatchStep, String> {
    match (iface, name) {
        ("wasi:http/outgoing-handler", "handle") => handle_outgoing_request(rt, mem_id, args),
        ("wasi:http/types", _) => dispatch_http_types(rt, name, mem_id, realloc, encoding, args),
        _ => Err(format!("unsupported WASI HTTP interface `{iface}::{name}`")),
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
            let retptr = arg_u32(args, 1);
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
            let list_ptr = arg_u32(args, 0);
            let list_len = arg_u32(args, 1) as usize;
            let retptr = arg_u32(args, 2);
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
            let h = arg_u32(args, 0);
            let kp = arg_u32(args, 1);
            let kl = arg_u32(args, 2);
            let retptr = arg_u32(args, 3);
            let key = read_cabi_string(m, encoding, kp, kl)?;
            let Some(HostResource::HttpFields { entries, .. }) = rt.resources.get(h) else {
                return Err(format!("invalid fields handle {h}"));
            };
            let vals: Vec<Vec<u8>> = entries
                .iter()
                .filter(|(k, _)| k.eq_ignore_ascii_case(&key))
                .map(|(_, v)| v.clone())
                .collect();
            Ok(DispatchStep::WriteBytesListRetptr {
                mem_id: m,
                realloc,
                retptr,
                items: vals,
            })
        }
        "[method]fields.has" => {
            let m = mem_id.ok_or_else(|| "missing memory for fields.has".to_owned())?;
            let h = arg_u32(args, 0);
            let key = read_cabi_string(m, encoding, arg_u32(args, 1), arg_u32(args, 2))?;
            let Some(HostResource::HttpFields { entries, .. }) = rt.resources.get(h) else {
                return Err(format!("invalid fields handle {h}"));
            };
            let found = entries.iter().any(|(k, _)| k.eq_ignore_ascii_case(&key));
            Ok(DispatchStep::Done(vec![CoreVal::I32(i32::from(found))]))
        }
        "[method]fields.set" => {
            let m = mem_id.ok_or_else(|| "missing memory for fields.set".to_owned())?;
            let h = arg_u32(args, 0);
            let key = read_cabi_string(m, encoding, arg_u32(args, 1), arg_u32(args, 2))?;
            let list_ptr = arg_u32(args, 3);
            let list_len = arg_u32(args, 4) as usize;
            let retptr = arg_u32(args, 5);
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
            let h = arg_u32(args, 0);
            let key = read_cabi_string(m, encoding, arg_u32(args, 1), arg_u32(args, 2))?;
            let retptr = arg_u32(args, 3);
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
            let h = arg_u32(args, 0);
            let key = read_cabi_string(m, encoding, arg_u32(args, 1), arg_u32(args, 2))?;
            let vp = arg_u32(args, 3);
            let vl = arg_u32(args, 4) as usize;
            let retptr = arg_u32(args, 5);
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
            let h = arg_u32(args, 0);
            let retptr = arg_u32(args, 1);
            let Some(HostResource::HttpFields { entries, .. }) = rt.resources.get(h) else {
                return Err(format!("invalid fields handle {h}"));
            };
            Ok(DispatchStep::WriteHeaderEntriesRetptr {
                mem_id: m,
                realloc,
                retptr,
                encoding,
                entries: entries.clone(),
            })
        }
        "[method]fields.clone" => {
            let h = arg_u32(args, 0);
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
        "[resource-drop]fields" => drop_res(rt, arg_u32(args, 0), |r| {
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
            let h = arg_u32(args, 0);
            let retptr = arg_u32(args, 1);
            let Some(HostResource::HttpRequestOptions {
                connect_timeout, ..
            }) = rt.resources.get(h)
            else {
                return Err(format!("invalid request-options handle {h}"));
            };
            write_opt_u64(mem_id, retptr, *connect_timeout)
        }
        "[method]request-options.set-connect-timeout" => {
            let h = arg_u32(args, 0);
            let val = if arg_u32(args, 1) != 0 {
                Some(arg_u64(args, 2))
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
            let h = arg_u32(args, 0);
            let retptr = arg_u32(args, 1);
            let Some(HostResource::HttpRequestOptions {
                first_byte_timeout, ..
            }) = rt.resources.get(h)
            else {
                return Err(format!("invalid request-options handle {h}"));
            };
            write_opt_u64(mem_id, retptr, *first_byte_timeout)
        }
        "[method]request-options.set-first-byte-timeout" => {
            let h = arg_u32(args, 0);
            let val = if arg_u32(args, 1) != 0 {
                Some(arg_u64(args, 2))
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
            let h = arg_u32(args, 0);
            let retptr = arg_u32(args, 1);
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
            let h = arg_u32(args, 0);
            let val = if arg_u32(args, 1) != 0 {
                Some(arg_u64(args, 2))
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
        "[resource-drop]request-options" => drop_res(rt, arg_u32(args, 0), |r| {
            matches!(r, HostResource::HttpRequestOptions { .. })
        }),

        // -- outgoing-request --
        "[constructor]outgoing-request" => {
            let hdr_h = arg_u32(args, 0);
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
            let h = arg_u32(args, 0);
            let retptr = arg_u32(args, 1);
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
            let h = arg_u32(args, 0);
            let retptr = arg_u32(args, 1);
            let Some(HostResource::HttpOutgoingRequest { method, .. }) = rt.resources.get(h) else {
                return Err(format!("invalid outgoing-request handle {h}"));
            };
            write_method_step(m, realloc, retptr, encoding, method)
        }
        "[method]outgoing-request.set-method" => {
            let h = arg_u32(args, 0);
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
            let h = arg_u32(args, 0);
            let retptr = arg_u32(args, 1);
            let Some(HostResource::HttpOutgoingRequest {
                path_with_query, ..
            }) = rt.resources.get(h)
            else {
                return Err(format!("invalid outgoing-request handle {h}"));
            };
            Ok(DispatchStep::WriteOptionStringRetptr {
                mem_id: m,
                realloc,
                retptr,
                encoding,
                text: path_with_query.clone(),
            })
        }
        "[method]outgoing-request.set-path-with-query" => {
            let h = arg_u32(args, 0);
            let val = if arg_u32(args, 1) != 0 {
                let m = mem_id.ok_or_else(|| "missing memory".to_owned())?;
                let s = read_cabi_string(m, encoding, arg_u32(args, 2), arg_u32(args, 3))?;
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
            let h = arg_u32(args, 0);
            let retptr = arg_u32(args, 1);
            let Some(HostResource::HttpOutgoingRequest { scheme, .. }) = rt.resources.get(h) else {
                return Err(format!("invalid outgoing-request handle {h}"));
            };
            write_opt_scheme_step(m, realloc, retptr, encoding, scheme.as_ref())
        }
        "[method]outgoing-request.set-scheme" => {
            let h = arg_u32(args, 0);
            let val = if arg_u32(args, 1) != 0 {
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
            let h = arg_u32(args, 0);
            let retptr = arg_u32(args, 1);
            let Some(HostResource::HttpOutgoingRequest { authority, .. }) = rt.resources.get(h)
            else {
                return Err(format!("invalid outgoing-request handle {h}"));
            };
            Ok(DispatchStep::WriteOptionStringRetptr {
                mem_id: m,
                realloc,
                retptr,
                encoding,
                text: authority.clone(),
            })
        }
        "[method]outgoing-request.set-authority" => {
            let h = arg_u32(args, 0);
            let val = if arg_u32(args, 1) != 0 {
                let m = mem_id.ok_or_else(|| "missing memory".to_owned())?;
                let s = read_cabi_string(m, encoding, arg_u32(args, 2), arg_u32(args, 3))?;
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
            let h = arg_u32(args, 0);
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
            if let Some(dropped) = rt.resources.drop_resource_matching(arg_u32(args, 0), |r| {
                matches!(r, HostResource::HttpOutgoingRequest { .. })
            })? {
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
            let h = arg_u32(args, 0);
            let retptr = arg_u32(args, 1);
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
            let h = arg_u32(args, 0);
            let has_trailers = arg_u32(args, 1) != 0;
            let trailers_h = arg_u32(args, 2);
            let retptr = arg_u32(args, 3);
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
        "[resource-drop]outgoing-body" => drop_res(rt, arg_u32(args, 0), |r| {
            matches!(r, HostResource::HttpOutgoingBody { .. })
        }),

        // -- incoming-response --
        "[method]incoming-response.status" => {
            let h = arg_u32(args, 0);
            let Some(HostResource::HttpIncomingResponse { status, .. }) = rt.resources.get(h)
            else {
                return Err(format!("invalid incoming-response handle {h}"));
            };
            Ok(DispatchStep::Done(vec![CoreVal::I32(i32::from(*status))]))
        }
        "[method]incoming-response.headers" => {
            let h = arg_u32(args, 0);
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
            let h = arg_u32(args, 0);
            let retptr = arg_u32(args, 1);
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
        "[resource-drop]incoming-response" => drop_res(rt, arg_u32(args, 0), |r| {
            matches!(r, HostResource::HttpIncomingResponse { .. })
        }),

        // -- incoming-body & future-trailers --
        "[method]incoming-body.stream" => {
            let h = arg_u32(args, 0);
            let retptr = arg_u32(args, 1);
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
            let h = arg_u32(args, 0);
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
        "[resource-drop]incoming-body" => drop_res(rt, arg_u32(args, 0), |r| {
            matches!(r, HostResource::HttpIncomingBody { .. })
        }),
        "[method]future-trailers.subscribe" => {
            let h = arg_u32(args, 0);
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
            let h = arg_u32(args, 0);
            let retptr = arg_u32(args, 1);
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
        "[resource-drop]future-trailers" => drop_res(rt, arg_u32(args, 0), |r| {
            matches!(r, HostResource::HttpFutureTrailers { .. })
        }),

        // -- future-incoming-response --
        "[method]future-incoming-response.subscribe" => {
            let h = arg_u32(args, 0);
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
            let h = arg_u32(args, 0);
            let retptr = arg_u32(args, 1);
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
            if let Some(dropped) = rt.resources.drop_resource_matching(arg_u32(args, 0), |r| {
                matches!(r, HostResource::HttpFutureIncomingResponse { .. })
            })? {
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
            let h = arg_u32(args, 0);
            let retptr = arg_u32(args, 1);
            let Some(HostResource::HttpIncomingRequest { method, .. }) = rt.resources.get(h) else {
                return Err(format!("invalid incoming-request handle {h}"));
            };
            write_method_step(m, realloc, retptr, encoding, method)
        }
        "[method]incoming-request.path-with-query" => {
            let m = mem_id.ok_or_else(|| "missing memory".to_owned())?;
            let h = arg_u32(args, 0);
            let retptr = arg_u32(args, 1);
            let Some(HostResource::HttpIncomingRequest {
                path_with_query, ..
            }) = rt.resources.get(h)
            else {
                return Err(format!("invalid incoming-request handle {h}"));
            };
            Ok(DispatchStep::WriteOptionStringRetptr {
                mem_id: m,
                realloc,
                retptr,
                encoding,
                text: path_with_query.clone(),
            })
        }
        "[method]incoming-request.scheme" => {
            let m = mem_id.ok_or_else(|| "missing memory".to_owned())?;
            let h = arg_u32(args, 0);
            let retptr = arg_u32(args, 1);
            let Some(HostResource::HttpIncomingRequest { scheme, .. }) = rt.resources.get(h) else {
                return Err(format!("invalid incoming-request handle {h}"));
            };
            write_opt_scheme_step(m, realloc, retptr, encoding, scheme.as_ref())
        }
        "[method]incoming-request.authority" => {
            let m = mem_id.ok_or_else(|| "missing memory".to_owned())?;
            let h = arg_u32(args, 0);
            let retptr = arg_u32(args, 1);
            let Some(HostResource::HttpIncomingRequest { authority, .. }) = rt.resources.get(h)
            else {
                return Err(format!("invalid incoming-request handle {h}"));
            };
            Ok(DispatchStep::WriteOptionStringRetptr {
                mem_id: m,
                realloc,
                retptr,
                encoding,
                text: authority.clone(),
            })
        }
        "[method]incoming-request.headers" => {
            let h = arg_u32(args, 0);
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
            let h = arg_u32(args, 0);
            let retptr = arg_u32(args, 1);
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
        "[resource-drop]incoming-request" => drop_res(rt, arg_u32(args, 0), |r| {
            matches!(r, HostResource::HttpIncomingRequest { .. })
        }),

        // -- outgoing-response & response-outparam (server) --
        "[constructor]outgoing-response" => {
            let hdr_h = arg_u32(args, 0);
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
            let h = arg_u32(args, 0);
            let Some(HostResource::HttpOutgoingResponse { status, .. }) = rt.resources.get(h)
            else {
                return Err(format!("invalid outgoing-response handle {h}"));
            };
            Ok(DispatchStep::Done(vec![CoreVal::I32(i32::from(*status))]))
        }
        "[method]outgoing-response.set-status-code" => {
            let h = arg_u32(args, 0);
            let code = arg_u32(args, 1) as u16;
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
            let h = arg_u32(args, 0);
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
            let h = arg_u32(args, 0);
            let retptr = arg_u32(args, 1);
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
            if let Some(dropped) = rt.resources.drop_resource_matching(arg_u32(args, 0), |r| {
                matches!(r, HostResource::HttpOutgoingResponse { .. })
            })? {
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
            let param_h = arg_u32(args, 0);
            let disc = arg_u32(args, 1);
            let payload_u32 = arg_u32(args, 2);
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
        "[resource-drop]response-outparam" => drop_res(rt, arg_u32(args, 0), |r| {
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
    let req_h = arg_u32(args, 0);
    let has_opts = arg_u32(args, 1) != 0;
    let opts_h = arg_u32(args, 2);
    let retptr = arg_u32(args, 3);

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
// HTTP/1.1 client execution (plain TCP + optional inline HostServiceBroker TLS)
// ---------------------------------------------------------------------------

type ParsedHttpResponse = (
    u16,
    Vec<(String, Vec<u8>)>,
    Vec<u8>,
    Option<Vec<(String, Vec<u8>)>>,
);

pub(crate) fn execute_http_request(
    svc_handle: u32,
    req: &PendingHttpRequest,
    body: &[u8],
    trailers: Option<&[(String, Vec<u8>)]>,
) -> Result<ParsedHttpResponse, u8> {
    let is_https = match &req.scheme {
        None | Some(HttpScheme::Http) => false,
        Some(HttpScheme::Https) => true,
        Some(HttpScheme::Other(_)) => return Err(HTTP_ERR_HTTP_REQUEST_URI_INVALID),
    };
    let authority = req
        .authority
        .as_deref()
        .ok_or(HTTP_ERR_HTTP_REQUEST_URI_INVALID)?;
    let default_port = if is_https { 443 } else { 80 };
    let (host, port) = parse_authority(authority, default_port)?;
    let path = req.path_with_query.as_deref().unwrap_or("/");
    if !path.starts_with('/') && path != "*" {
        return Err(HTTP_ERR_HTTP_REQUEST_URI_INVALID);
    }

    let wire_addrs = if let Some(lit) = parse_ip_literal_wire(&host, port) {
        vec![lit]
    } else {
        resolve_host_to_wire_addrs(&host, port).map_err(|e| {
            if e == crate::sockets::SOCK_ERR_ACCESS_DENIED {
                HTTP_ERR_HTTP_REQUEST_DENIED
            } else {
                HTTP_ERR_DNS_ERROR
            }
        })?
    };

    // Connect to the first reachable resolved address, honoring connect_timeout.
    let mut connected_cap = None;
    let mut last_err = HTTP_ERR_CONNECTION_REFUSED;
    for wire in &wire_addrs {
        let af = match wire.first().copied() {
            Some(1) => NET_AF_INET,
            Some(2) => NET_AF_INET6,
            _ => continue,
        };
        let scqe = ring_submit_one(GuestSqe {
            opcode: OP_NET_SOCKET,
            flags: af | NET_SOCK_STREAM,
            ..GuestSqe::default()
        });
        if scqe.status < 0 {
            last_err = if scqe.status == RING_EPERM {
                HTTP_ERR_DESTINATION_IP_PROHIBITED
            } else {
                HTTP_ERR_CONNECTION_REFUSED
            };
            continue;
        }
        let cap = scqe.aux;
        if let Err(err_code) = connect_with_timeout(cap, wire, req.connect_timeout) {
            let _ = ring_submit_one(GuestSqe {
                opcode: OP_IO_CLOSE,
                handle: cap,
                ..GuestSqe::default()
            });
            last_err = err_code;
            continue;
        }
        connected_cap = Some(cap);
        break;
    }
    let sock_cap = connected_cap.ok_or(last_err)?;

    let is_head = req.method == HttpMethod::Head;
    let wire_req = serialize_http1_request(req, authority, path, body, trailers);
    let raw_resp = if is_https {
        exchange_https(
            svc_handle,
            sock_cap,
            &host,
            &wire_req,
            is_head,
            req.first_byte_timeout,
            req.between_bytes_timeout,
        )
    } else {
        exchange_plain_http(
            sock_cap,
            &wire_req,
            is_head,
            req.first_byte_timeout,
            req.between_bytes_timeout,
        )
        .map(|b| (b, true))
    };
    let _ = ring_submit_one(GuestSqe {
        opcode: OP_IO_CLOSE,
        handle: sock_cap,
        ..GuestSqe::default()
    });
    let (raw_bytes, eof_authenticated) = raw_resp?;
    parse_http1_response_checked(&raw_bytes, eof_authenticated, is_head)
}

enum RecvErr {
    TimedOut,
    Io,
}

/// Runs a 2-SQE race (`primary` at `user_data = 1` vs `OP_TIMEOUT` at `user_data = 2`),
/// cleanly cancelling and draining both target and cancel CQEs.
fn race_with_timeout(primary: GuestSqe, timeout_ns: u64) -> Result<GuestCqe, ()> {
    let mut sqe1 = primary;
    sqe1.user_data = 1;
    let sqes = [
        sqe1,
        GuestSqe {
            opcode: OP_TIMEOUT,
            arg: timeout_ns,
            user_data: 2,
            ..GuestSqe::default()
        },
    ];
    let mut cqes = [GuestCqe::default(); 8];
    let mut got1: Option<GuestCqe> = None;
    let mut got2 = false;
    let mut submitted = false;
    while got1.is_none() && !got2 {
        let n = if !submitted {
            submitted = true;
            ring_enter(&sqes, &mut cqes, 1)
        } else {
            ring_enter(&[], &mut cqes, 1)
        };
        if n <= 0 {
            return Err(());
        }
        for c in &cqes[..(n as usize).min(cqes.len())] {
            if c.user_data == 1 {
                got1 = Some(*c);
            } else if c.user_data == 2 {
                got2 = true;
            } else {
                crate::host::stash_async_cqe(*c);
            }
        }
    }
    let mut cancels = Vec::with_capacity(2);
    let mut need_c1 = false;
    let mut need_c2 = false;
    if got1.is_none() {
        need_c1 = true;
        cancels.push(GuestSqe {
            opcode: OP_CANCEL,
            arg: 1,
            user_data: 99,
            ..GuestSqe::default()
        });
    }
    if !got2 {
        need_c2 = true;
        cancels.push(GuestSqe {
            opcode: OP_CANCEL,
            arg: 2,
            user_data: 98,
            ..GuestSqe::default()
        });
    }
    if !cancels.is_empty() {
        let mut drain = [GuestCqe::default(); 8];
        let mut got_c1 = !need_c1;
        let mut got_c2 = !need_c2;
        let k = ring_enter(&cancels, &mut drain, cancels.len() as u32);
        if k > 0 {
            for c in &drain[..(k as usize).min(drain.len())] {
                match c.user_data {
                    1 => {
                        if got1.is_none() {
                            got1 = Some(*c);
                        }
                    }
                    2 => got2 = true,
                    99 => got_c1 = true,
                    98 => got_c2 = true,
                    _ => crate::host::stash_async_cqe(*c),
                }
            }
        }
        while !(got1.is_some() && got2 && got_c1 && got_c2) {
            let k2 = ring_enter(&[], &mut drain, 1);
            if k2 <= 0 {
                break;
            }
            for c in &drain[..(k2 as usize).min(drain.len())] {
                match c.user_data {
                    1 => {
                        if got1.is_none() {
                            got1 = Some(*c);
                        }
                    }
                    2 => got2 = true,
                    99 => got_c1 = true,
                    98 => got_c2 = true,
                    _ => crate::host::stash_async_cqe(*c),
                }
            }
        }
    }
    match got1 {
        Some(c) if !need_c1 || c.status >= 0 => Ok(c),
        _ => Err(()),
    }
}

fn connect_with_timeout(cap: u32, wire: &[u8], timeout_ns: Option<u64>) -> Result<(), u8> {
    let sqe = GuestSqe {
        opcode: OP_NET_CONNECT,
        handle: cap,
        ptr: wire.as_ptr() as u32,
        len: wire.len() as u32,
        ..GuestSqe::default()
    };
    let cqe = match timeout_ns {
        None => ring_submit_one(sqe),
        Some(ns) => race_with_timeout(sqe, ns).map_err(|()| HTTP_ERR_CONNECTION_TIMEOUT)?,
    };
    if cqe.status < 0 {
        Err(if cqe.status == RING_EPERM {
            HTTP_ERR_DESTINATION_IP_PROHIBITED
        } else {
            HTTP_ERR_CONNECTION_REFUSED
        })
    } else {
        Ok(())
    }
}

/// Receives from `sock_cap` into `buf`, enforcing an optional relative timeout
/// (nanoseconds). Uses non-blocking fast path when ready to avoid poll overhead.
fn recv_with_timeout(
    sock_cap: u32,
    buf: &mut [u8],
    timeout_ns: Option<u64>,
) -> Result<usize, RecvErr> {
    let Some(ns) = timeout_ns else {
        let cqe = ring_submit_one(GuestSqe {
            opcode: OP_NET_RECV,
            handle: sock_cap,
            ptr: buf.as_mut_ptr() as u32,
            len: buf.len() as u32,
            ..GuestSqe::default()
        });
        return if cqe.status < 0 {
            Err(RecvErr::Io)
        } else {
            Ok((cqe.status as usize).min(buf.len()))
        };
    };
    let deadline = clock_read_u64(CLOCK_MONOTONIC_NS)
        .unwrap_or(0)
        .saturating_add(ns);
    loop {
        let cqe = ring_submit_one(GuestSqe {
            opcode: OP_NET_RECV,
            flags: NET_RECV_NONBLOCK,
            handle: sock_cap,
            ptr: buf.as_mut_ptr() as u32,
            len: buf.len() as u32,
            ..GuestSqe::default()
        });
        if cqe.status >= 0 {
            return Ok((cqe.status as usize).min(buf.len()));
        }
        if !(cqe.status == RING_EIO && cqe.aux == 11) {
            return Err(RecvErr::Io);
        }
        let now = clock_read_u64(CLOCK_MONOTONIC_NS).unwrap_or(0);
        if now >= deadline {
            return Err(RecvErr::TimedOut);
        }
        let rem = deadline - now;
        let poll_sqe = GuestSqe {
            opcode: OP_IO_POLL,
            flags: IO_POLL_IN | IO_POLL_HUP | IO_POLL_RDHUP | IO_POLL_ERR,
            handle: sock_cap,
            ..GuestSqe::default()
        };
        match race_with_timeout(poll_sqe, rem) {
            Ok(pcqe) if pcqe.status >= 0 => {}
            Ok(_) => return Err(RecvErr::Io),
            Err(()) => return Err(RecvErr::TimedOut),
        }
    }
}

fn is_hop_by_hop_or_managed_header(name: &str, strip_host: bool) -> bool {
    name.eq_ignore_ascii_case("content-length")
        || name.eq_ignore_ascii_case("connection")
        || name.eq_ignore_ascii_case("transfer-encoding")
        || name.eq_ignore_ascii_case("keep-alive")
        || name.eq_ignore_ascii_case("proxy-connection")
        || name.eq_ignore_ascii_case("upgrade")
        || (strip_host && name.eq_ignore_ascii_case("host"))
}

fn write_chunked_body_and_trailers(out: &mut Vec<u8>, body: &[u8], trailers: &[(String, Vec<u8>)]) {
    if !body.is_empty() {
        out.extend_from_slice(format!("{:x}\r\n", body.len()).as_bytes());
        out.extend_from_slice(body);
        out.extend_from_slice(b"\r\n");
    }
    out.extend_from_slice(b"0\r\n");
    for (k, v) in trailers {
        if is_hop_by_hop_or_managed_header(k, true)
            || !is_valid_header_name(k)
            || !is_valid_header_value(v)
        {
            continue;
        }
        out.extend_from_slice(k.as_bytes());
        out.extend_from_slice(b": ");
        out.extend_from_slice(v);
        out.extend_from_slice(b"\r\n");
    }
    out.extend_from_slice(b"\r\n");
}

fn serialize_http1_request(
    req: &PendingHttpRequest,
    authority: &str,
    path: &str,
    body: &[u8],
    trailers: Option<&[(String, Vec<u8>)]>,
) -> Vec<u8> {
    let use_chunked = trailers.is_some_and(|t| !t.is_empty());
    let mut out = Vec::with_capacity(256 + body.len());
    out.extend_from_slice(req.method.as_str().as_bytes());
    out.push(b' ');
    out.extend_from_slice(path.as_bytes());
    out.extend_from_slice(b" HTTP/1.1\r\n");
    out.extend_from_slice(b"Host: ");
    out.extend_from_slice(authority.as_bytes());
    out.extend_from_slice(b"\r\nConnection: close\r\n");
    for (k, v) in &req.headers {
        // Always emit exact Content-Length derived from `body.len()`, strip
        // hop-by-hop headers, and reject any invalid header syntax (e.g.
        // headers forwarded from an incoming message).
        if is_hop_by_hop_or_managed_header(k, true)
            || !is_valid_header_name(k)
            || !is_valid_header_value(v)
        {
            continue;
        }
        out.extend_from_slice(k.as_bytes());
        out.extend_from_slice(b": ");
        out.extend_from_slice(v);
        out.extend_from_slice(b"\r\n");
    }
    if use_chunked {
        out.extend_from_slice(b"Transfer-Encoding: chunked\r\n\r\n");
        write_chunked_body_and_trailers(&mut out, body, trailers.unwrap());
    } else {
        if !body.is_empty()
            || matches!(
                req.method,
                HttpMethod::Post | HttpMethod::Put | HttpMethod::Patch
            )
        {
            out.extend_from_slice(format!("Content-Length: {}\r\n", body.len()).as_bytes());
        }
        out.extend_from_slice(b"\r\n");
        out.extend_from_slice(body);
    }
    out
}

fn tcp_send_all(cap: u32, data: &[u8]) -> Result<(), u8> {
    let mut off = 0usize;
    while off < data.len() {
        let chunk = (data.len() - off).min(MAX_IO_CHUNK_BYTES);
        let cqe = ring_submit_one(GuestSqe {
            opcode: OP_NET_SEND,
            handle: cap,
            ptr: data[off..].as_ptr() as u32,
            len: chunk as u32,
            ..GuestSqe::default()
        });
        if cqe.status <= 0 {
            return Err(HTTP_ERR_CONNECTION_TERMINATED);
        }
        off += cqe.status as usize;
    }
    Ok(())
}

fn exchange_plain_http(
    sock_cap: u32,
    req_bytes: &[u8],
    is_head: bool,
    first_byte_timeout: Option<u64>,
    between_bytes_timeout: Option<u64>,
) -> Result<Vec<u8>, u8> {
    tcp_send_all(sock_cap, req_bytes)?;
    let mut resp = Vec::with_capacity(4096);
    let mut buf = vec![0u8; 16_384];
    loop {
        let timeout = if resp.is_empty() {
            first_byte_timeout
        } else {
            between_bytes_timeout
        };
        let n = match recv_with_timeout(sock_cap, &mut buf, timeout) {
            Ok(0) => break,
            Ok(n) => n,
            Err(RecvErr::TimedOut) => return Err(HTTP_ERR_CONNECTION_READ_TIMEOUT),
            Err(RecvErr::Io) => return Err(HTTP_ERR_CONNECTION_TERMINATED),
        };
        if resp.len().saturating_add(n) > MAX_HTTP_HEADER_BYTES + MAX_HTTP_BODY_BYTES {
            return Err(HTTP_ERR_HTTP_PROTOCOL_ERROR);
        }
        resp.extend_from_slice(&buf[..n]);
        if is_response_framing_complete(&resp, is_head) {
            break;
        }
    }
    Ok(resp)
}

fn exchange_https(
    svc_handle: u32,
    sock_cap: u32,
    sni: &str,
    req_bytes: &[u8],
    is_head: bool,
    first_byte_timeout: Option<u64>,
    between_bytes_timeout: Option<u64>,
) -> Result<(Vec<u8>, bool), u8> {
    if svc_handle == 0 {
        return Err(HTTP_ERR_TLS_PROTOCOL_ERROR);
    }
    // 1. Open rustls client session via HostServiceBroker OP_IPC_CALL.
    let sni_b = sni.as_bytes();
    let alpn = b"http/1.1";
    let mut new_req = Vec::with_capacity(16 + sni_b.len() + alpn.len());
    new_req.extend_from_slice(&SVC_TLS_CLIENT_NEW.to_le_bytes());
    new_req.push(1u8); // reject_unauthorized = true
    new_req.extend_from_slice(&(sni_b.len() as u16).to_le_bytes());
    new_req.extend_from_slice(sni_b);
    new_req.extend_from_slice(&0u32.to_le_bytes()); // default WebPKI roots
    new_req.extend_from_slice(&(alpn.len() as u16).to_le_bytes());
    new_req.extend_from_slice(alpn);
    let rep = ipc_call(svc_handle, &new_req).map_err(|_| HTTP_ERR_TLS_PROTOCOL_ERROR)?;
    if rep.len() < 5 || rep[0] != 0 {
        return Err(HTTP_ERR_TLS_PROTOCOL_ERROR);
    }
    let tls_id = u32::from_le_bytes(rep[1..5].try_into().unwrap());

    let res = run_https_session(
        svc_handle,
        tls_id,
        sock_cap,
        req_bytes,
        is_head,
        first_byte_timeout,
        between_bytes_timeout,
    );

    let mut close_req = [0u8; 6];
    close_req[0..2].copy_from_slice(&SVC_TLS_CLOSE.to_le_bytes());
    close_req[2..6].copy_from_slice(&tls_id.to_le_bytes());
    if let Ok(crep) = ipc_call(svc_handle, &close_req)
        && crep.len() > 1
        && crep[0] == 0
    {
        let _ = tcp_send_all(sock_cap, &crep[1..]);
    }
    res
}

fn tls_feed(
    svc_handle: u32,
    tls_id: u32,
    plain_in: &[u8],
    cipher_in: &[u8],
) -> Result<(bool, bool, Vec<u8>, Vec<u8>), u8> {
    let mut req = Vec::with_capacity(14 + plain_in.len() + cipher_in.len());
    req.extend_from_slice(&SVC_TLS_FEED.to_le_bytes());
    req.extend_from_slice(&tls_id.to_le_bytes());
    req.extend_from_slice(&(plain_in.len() as u32).to_le_bytes());
    req.extend_from_slice(plain_in);
    req.extend_from_slice(&(cipher_in.len() as u32).to_le_bytes());
    req.extend_from_slice(cipher_in);
    let rep = ipc_call(svc_handle, &req).map_err(|_| HTTP_ERR_TLS_PROTOCOL_ERROR)?;
    if rep.len() < 11 || rep[0] != 0 {
        return Err(HTTP_ERR_TLS_PROTOCOL_ERROR);
    }
    let hs_done = rep[1] != 0;
    let peer_eof = rep[2] != 0;
    let plain_len = u32::from_le_bytes(rep[3..7].try_into().unwrap()) as usize;
    let plain_end = 7usize
        .checked_add(plain_len)
        .filter(|&e| e + 4 <= rep.len())
        .ok_or(HTTP_ERR_TLS_PROTOCOL_ERROR)?;
    let plain_out = rep[7..plain_end].to_vec();
    let cipher_len = u32::from_le_bytes(rep[plain_end..plain_end + 4].try_into().unwrap()) as usize;
    let cipher_end = (plain_end + 4)
        .checked_add(cipher_len)
        .filter(|&e| e <= rep.len())
        .ok_or(HTTP_ERR_TLS_PROTOCOL_ERROR)?;
    let cipher_out = rep[plain_end + 4..cipher_end].to_vec();
    Ok((hs_done, peer_eof, plain_out, cipher_out))
}

fn run_https_session(
    svc_handle: u32,
    tls_id: u32,
    sock_cap: u32,
    req_bytes: &[u8],
    is_head: bool,
    first_byte_timeout: Option<u64>,
    between_bytes_timeout: Option<u64>,
) -> Result<(Vec<u8>, bool), u8> {
    const TLS_PLAIN_CHUNK_BYTES: usize = 512 * 1024;
    let mut resp = Vec::with_capacity(4096);
    let mut recv_buf = vec![0u8; 16_384];

    // 1. Drive TLS handshake to completion before streaming plaintext so
    //    requests >4 MiB never overflow rustls's pre-handshake buffer limit.
    let (mut hs_done, mut peer_eof, p0, c0) = tls_feed(svc_handle, tls_id, &[], &[])?;
    resp.extend_from_slice(&p0);
    if !c0.is_empty() {
        tcp_send_all(sock_cap, &c0)?;
    }
    while !hs_done && !peer_eof {
        let n = match recv_with_timeout(sock_cap, &mut recv_buf, first_byte_timeout) {
            Ok(0) => return Err(HTTP_ERR_TLS_PROTOCOL_ERROR),
            Ok(n) => n,
            Err(RecvErr::TimedOut) => return Err(HTTP_ERR_CONNECTION_READ_TIMEOUT),
            Err(RecvErr::Io) => return Err(HTTP_ERR_TLS_PROTOCOL_ERROR),
        };
        let (done, eof, plain, cipher) = tls_feed(svc_handle, tls_id, &[], &recv_buf[..n])?;
        if !cipher.is_empty() {
            tcp_send_all(sock_cap, &cipher)?;
        }
        resp.extend_from_slice(&plain);
        hs_done = done;
        peer_eof = eof;
    }
    if !hs_done {
        return Err(HTTP_ERR_TLS_PROTOCOL_ERROR);
    }

    // 2. Stream HTTP request plaintext in bounded <=512 KiB chunks.
    for chunk in req_bytes.chunks(TLS_PLAIN_CHUNK_BYTES) {
        let (_, eof, plain, cipher) = tls_feed(svc_handle, tls_id, chunk, &[])?;
        if !cipher.is_empty() {
            tcp_send_all(sock_cap, &cipher)?;
        }
        if resp.len().saturating_add(plain.len()) > MAX_HTTP_HEADER_BYTES + MAX_HTTP_BODY_BYTES {
            return Err(HTTP_ERR_HTTP_PROTOCOL_ERROR);
        }
        resp.extend_from_slice(&plain);
        if eof {
            peer_eof = true;
            break;
        }
    }

    // 3. Receive encrypted HTTP response until framing completes, TLS close_notify, or TCP EOF.
    while !peer_eof && !is_response_framing_complete(&resp, is_head) {
        let timeout = if resp.is_empty() {
            first_byte_timeout
        } else {
            between_bytes_timeout
        };
        let n = match recv_with_timeout(sock_cap, &mut recv_buf, timeout) {
            Ok(0) => break,
            Ok(n) => n,
            Err(RecvErr::TimedOut) => return Err(HTTP_ERR_CONNECTION_READ_TIMEOUT),
            Err(RecvErr::Io) => return Err(HTTP_ERR_CONNECTION_TERMINATED),
        };
        let (_, eof, plain, cipher) = tls_feed(svc_handle, tls_id, &[], &recv_buf[..n])?;
        if !cipher.is_empty() {
            tcp_send_all(sock_cap, &cipher)?;
        }
        if resp.len().saturating_add(plain.len()) > MAX_HTTP_HEADER_BYTES + MAX_HTTP_BODY_BYTES {
            return Err(HTTP_ERR_HTTP_PROTOCOL_ERROR);
        }
        resp.extend_from_slice(&plain);
        peer_eof = eof;
    }
    Ok((resp, peer_eof))
}

// ---------------------------------------------------------------------------
// HTTP/1.1 parser & serializer (shared by client and incoming-handler server)
// ---------------------------------------------------------------------------

fn trim_ows(s: &str) -> &str {
    s.trim_matches([' ', '\t'])
}

fn has_bare_ctl_line_break(s: &str) -> bool {
    s.bytes().any(|b| matches!(b, b'\r' | b'\n' | 0))
}

pub fn parse_http1_response(raw: &[u8]) -> Result<ParsedHttpResponse, u8> {
    parse_http1_response_checked(raw, true, false)
}

/// Parses one response header block starting at `raw`, returning
/// `(status, headers, content_len, is_chunked, body_offset)`.
fn parse_response_head(raw: &[u8]) -> Result<(u16, HeaderList, Option<usize>, bool, usize), u8> {
    let hdr_end = find_crlf2(raw).ok_or(HTTP_ERR_HTTP_RESPONSE_INCOMPLETE)?;
    if hdr_end > MAX_HTTP_HEADER_BYTES {
        return Err(HTTP_ERR_HTTP_PROTOCOL_ERROR);
    }
    let head = core::str::from_utf8(&raw[..hdr_end]).map_err(|_| HTTP_ERR_HTTP_PROTOCOL_ERROR)?;
    let mut lines = head.split("\r\n");
    let status_line = lines.next().ok_or(HTTP_ERR_HTTP_PROTOCOL_ERROR)?;
    if has_bare_ctl_line_break(status_line) {
        return Err(HTTP_ERR_HTTP_PROTOCOL_ERROR);
    }
    let mut parts = status_line.splitn(3, ' ');
    let version = parts.next().ok_or(HTTP_ERR_HTTP_PROTOCOL_ERROR)?;
    if version != "HTTP/1.1" && version != "HTTP/1.0" {
        return Err(HTTP_ERR_HTTP_PROTOCOL_ERROR);
    }
    let status_str = parts.next().ok_or(HTTP_ERR_HTTP_PROTOCOL_ERROR)?;
    if status_str.len() != 3 || !status_str.bytes().all(|b| b.is_ascii_digit()) {
        return Err(HTTP_ERR_HTTP_PROTOCOL_ERROR);
    }
    let status: u16 = status_str
        .parse()
        .ok()
        .filter(|&c| (100..=599).contains(&c))
        .ok_or(HTTP_ERR_HTTP_PROTOCOL_ERROR)?;
    let (headers, content_len, is_chunked) = parse_header_lines(lines)?;
    Ok((status, headers, content_len, is_chunked, hdr_end + 4))
}

/// Returns `true` when `raw` already contains a complete framed HTTP/1.1
/// response (skipping any 1xx interim blocks) or an unrecoverable framing error
/// so the client stops waiting instead of blocking until peer EOF.
fn is_response_framing_complete(raw: &[u8], is_head: bool) -> bool {
    let mut pos = 0usize;
    for _ in 0..=MAX_INTERIM_RESPONSES {
        match parse_response_head(&raw[pos..]) {
            Ok((status, _, content_len, is_chunked, body_off)) => {
                if (100..200).contains(&status) && status != 101 {
                    pos += body_off;
                    continue;
                }
                if is_head || status == 101 || status == 204 || status == 304 {
                    return true;
                }
                let body_raw = &raw[pos + body_off..];
                if is_chunked {
                    let mut scanner = ChunkFrameScanner::new();
                    return matches!(scanner.advance(body_raw), Ok(true) | Err(()));
                }
                if let Some(cl) = content_len {
                    return body_raw.len() >= cl;
                }
                // Close-delimited response: must wait for peer EOF.
                return false;
            }
            Err(HTTP_ERR_HTTP_RESPONSE_INCOMPLETE) => return false,
            Err(_) => return true,
        }
    }
    true
}

pub fn parse_http1_response_checked(
    raw: &[u8],
    eof_authenticated: bool,
    is_head: bool,
) -> Result<ParsedHttpResponse, u8> {
    // RFC 9110 §15.2: skip interim 1xx responses (other than 101 Switching
    // Protocols) and parse the final response block that follows.
    let mut pos = 0usize;
    let (status, headers, content_len, is_chunked, body_off) = {
        let mut interim = 0usize;
        loop {
            let parsed = parse_response_head(&raw[pos..])?;
            if (100..200).contains(&parsed.0) && parsed.0 != 101 {
                interim += 1;
                if interim > MAX_INTERIM_RESPONSES {
                    return Err(HTTP_ERR_HTTP_PROTOCOL_ERROR);
                }
                pos += parsed.4;
                continue;
            }
            break parsed;
        }
    };
    // RFC 9112 §6.3: responses to HEAD and 101/204/304 status codes never carry
    // a message body regardless of Content-Length or Transfer-Encoding.
    if is_head || status == 101 || status == 204 || status == 304 {
        return Ok((status, headers, Vec::new(), None));
    }
    let body_raw = &raw[pos + body_off..];
    let (body, trailers) = if is_chunked {
        decode_chunked_body(body_raw)?
    } else if let Some(cl) = content_len {
        if body_raw.len() < cl {
            return Err(HTTP_ERR_HTTP_RESPONSE_INCOMPLETE);
        }
        (body_raw[..cl].to_vec(), None)
    } else {
        // An EOF-delimited HTTPS response without TLS `close_notify` is a
        // potential truncation attack; reject explicitly.
        if !eof_authenticated {
            return Err(HTTP_ERR_TLS_PROTOCOL_ERROR);
        }
        (body_raw.to_vec(), None)
    };
    Ok((status, headers, body, trailers))
}

pub struct ParsedHttpRequest {
    pub method: HttpMethod,
    pub path_with_query: String,
    pub authority: Option<String>,
    pub headers: Vec<(String, Vec<u8>)>,
    pub body: Vec<u8>,
    pub trailers: Option<Vec<(String, Vec<u8>)>>,
}

pub fn parse_http1_request(raw: &[u8]) -> Result<ParsedHttpRequest, u8> {
    let hdr_end = find_crlf2(raw).ok_or(HTTP_ERR_HTTP_PROTOCOL_ERROR)?;
    if hdr_end > MAX_HTTP_HEADER_BYTES {
        return Err(HTTP_ERR_HTTP_PROTOCOL_ERROR);
    }
    let head = core::str::from_utf8(&raw[..hdr_end]).map_err(|_| HTTP_ERR_HTTP_PROTOCOL_ERROR)?;
    let mut lines = head.split("\r\n");
    let req_line = lines.next().ok_or(HTTP_ERR_HTTP_PROTOCOL_ERROR)?;
    if has_bare_ctl_line_break(req_line) {
        return Err(HTTP_ERR_HTTP_PROTOCOL_ERROR);
    }
    let mut parts = req_line.split(' ');
    let method_str = parts.next().ok_or(HTTP_ERR_HTTP_REQUEST_METHOD_INVALID)?;
    let path = parts.next().ok_or(HTTP_ERR_HTTP_REQUEST_URI_INVALID)?;
    let version = parts.next().ok_or(HTTP_ERR_HTTP_PROTOCOL_ERROR)?;
    if parts.next().is_some()
        || path.is_empty()
        || !path.bytes().all(|b| b > 0x20 && b != 0x7f)
        || (version != "HTTP/1.1" && version != "HTTP/1.0")
        || !is_valid_header_name(method_str)
    {
        return Err(HTTP_ERR_HTTP_PROTOCOL_ERROR);
    }
    let (headers, content_len, is_chunked) = parse_header_lines(lines)?;
    let host_count = headers.iter().filter(|(k, _)| k == "host").count();
    if version == "HTTP/1.1" && host_count != 1 {
        // RFC 9112 §3.2: HTTP/1.1 requests MUST include exactly one Host header.
        return Err(HTTP_ERR_HTTP_PROTOCOL_ERROR);
    }
    let authority = headers
        .iter()
        .find(|(k, _)| k == "host")
        .and_then(|(_, v)| core::str::from_utf8(v).ok())
        .map(str::to_owned);
    let body_raw = &raw[hdr_end + 4..];
    let (body, trailers) = if is_chunked {
        decode_chunked_body(body_raw)?
    } else if let Some(cl) = content_len {
        if body_raw.len() < cl {
            return Err(HTTP_ERR_HTTP_PROTOCOL_ERROR);
        }
        (body_raw[..cl].to_vec(), None)
    } else {
        (Vec::new(), None)
    };
    Ok(ParsedHttpRequest {
        method: HttpMethod::from_token(method_str),
        path_with_query: path.to_owned(),
        authority,
        headers,
        body,
        trailers,
    })
}

type HeaderList = Vec<(String, Vec<u8>)>;
type ParsedHeaders = (HeaderList, Option<usize>, bool);

fn parse_header_lines<'a>(lines: impl Iterator<Item = &'a str>) -> Result<ParsedHeaders, u8> {
    let mut headers = Vec::new();
    let mut content_len: Option<usize> = None;
    let mut is_chunked = false;
    for line in lines {
        if has_bare_ctl_line_break(line) {
            return Err(HTTP_ERR_HTTP_PROTOCOL_ERROR);
        }
        if line.is_empty() {
            continue;
        }
        if headers.len() >= MAX_HTTP_HEADERS {
            return Err(HTTP_ERR_HTTP_PROTOCOL_ERROR);
        }
        let (name, val) = line.split_once(':').ok_or(HTTP_ERR_HTTP_PROTOCOL_ERROR)?;
        // RFC 9112 §5.1: no whitespace is allowed between the field name and colon.
        if !is_valid_header_name(name) {
            return Err(HTTP_ERR_HTTP_PROTOCOL_ERROR);
        }
        let name_lower = name.to_ascii_lowercase();
        let val_trimmed = trim_ows(val);
        if !is_valid_header_value(val_trimmed.as_bytes()) {
            return Err(HTTP_ERR_HTTP_PROTOCOL_ERROR);
        }
        if name_lower == "content-length" {
            if is_chunked {
                // RFC 9112 §6.3: reject messages containing both TE and CL.
                return Err(HTTP_ERR_HTTP_PROTOCOL_ERROR);
            }
            if val_trimmed.is_empty() || !val_trimmed.bytes().all(|b| b.is_ascii_digit()) {
                return Err(HTTP_ERR_HTTP_PROTOCOL_ERROR);
            }
            let parsed: usize = val_trimmed
                .parse()
                .map_err(|_| HTTP_ERR_HTTP_PROTOCOL_ERROR)?;
            if parsed > MAX_HTTP_BODY_BYTES {
                return Err(HTTP_ERR_HTTP_PROTOCOL_ERROR);
            }
            if let Some(prev) = content_len
                && prev != parsed
            {
                // RFC 9112 §6.3: reject conflicting Content-Length headers.
                return Err(HTTP_ERR_HTTP_PROTOCOL_ERROR);
            }
            content_len = Some(parsed);
        } else if name_lower == "transfer-encoding" {
            if content_len.is_some() || is_chunked {
                // Reject both TE+CL and duplicate Transfer-Encoding headers.
                return Err(HTTP_ERR_HTTP_PROTOCOL_ERROR);
            }
            if !val_trimmed.eq_ignore_ascii_case("chunked") {
                // Only plain `chunked` transfer-coding is supported; reject others.
                return Err(HTTP_ERR_HTTP_PROTOCOL_ERROR);
            }
            is_chunked = true;
        }
        headers.push((name_lower, val_trimmed.as_bytes().to_vec()));
    }
    Ok((headers, content_len, is_chunked))
}

fn parse_chunk_size_line(size_line: &str) -> Result<usize, u8> {
    if has_bare_ctl_line_break(size_line) {
        return Err(HTTP_ERR_HTTP_PROTOCOL_ERROR);
    }
    let hex = trim_ows(size_line.split(';').next().unwrap_or(""));
    if hex.is_empty() || !hex.bytes().all(|b| b.is_ascii_hexdigit()) {
        return Err(HTTP_ERR_HTTP_PROTOCOL_ERROR);
    }
    usize::from_str_radix(hex, 16).map_err(|_| HTTP_ERR_HTTP_PROTOCOL_ERROR)
}

fn decode_chunked_body(raw: &[u8]) -> Result<(Vec<u8>, Option<HeaderList>), u8> {
    let mut out = Vec::new();
    let mut pos = 0usize;
    loop {
        let crlf = find_crlf(&raw[pos..]).ok_or(HTTP_ERR_HTTP_RESPONSE_INCOMPLETE)?;
        let size_line = core::str::from_utf8(&raw[pos..pos + crlf])
            .map_err(|_| HTTP_ERR_HTTP_PROTOCOL_ERROR)?;
        let chunk_len = parse_chunk_size_line(size_line)?;
        pos += crlf + 2;
        if chunk_len == 0 {
            // Optional trailing headers strictly terminated by `\r\n`.
            let mut trailers = Vec::new();
            let mut saw_end = false;
            while pos < raw.len() {
                if raw[pos..].starts_with(b"\r\n") {
                    saw_end = true;
                    break;
                }
                let Some(line_end) = find_crlf(&raw[pos..]) else {
                    return Err(HTTP_ERR_HTTP_RESPONSE_INCOMPLETE);
                };
                let line = core::str::from_utf8(&raw[pos..pos + line_end])
                    .map_err(|_| HTTP_ERR_HTTP_PROTOCOL_ERROR)?;
                if has_bare_ctl_line_break(line) {
                    return Err(HTTP_ERR_HTTP_PROTOCOL_ERROR);
                }
                let (k, v) = line.split_once(':').ok_or(HTTP_ERR_HTTP_PROTOCOL_ERROR)?;
                let vt = trim_ows(v);
                if !is_valid_header_name(k)
                    || !is_valid_header_value(vt.as_bytes())
                    || trailers.len() >= MAX_HTTP_HEADERS
                {
                    return Err(HTTP_ERR_HTTP_PROTOCOL_ERROR);
                }
                trailers.push((k.to_ascii_lowercase(), vt.as_bytes().to_vec()));
                pos += line_end + 2;
            }
            if !saw_end {
                return Err(HTTP_ERR_HTTP_RESPONSE_INCOMPLETE);
            }
            return Ok((
                out,
                if trailers.is_empty() {
                    None
                } else {
                    Some(trailers)
                },
            ));
        }
        if out.len().saturating_add(chunk_len) > MAX_HTTP_BODY_BYTES {
            return Err(HTTP_ERR_HTTP_PROTOCOL_ERROR);
        }
        let end = pos
            .checked_add(chunk_len)
            .filter(|&e| e + 2 <= raw.len())
            .ok_or(HTTP_ERR_HTTP_RESPONSE_INCOMPLETE)?;
        out.extend_from_slice(&raw[pos..end]);
        if &raw[end..end + 2] != b"\r\n" {
            return Err(HTTP_ERR_HTTP_PROTOCOL_ERROR);
        }
        pos = end + 2;
    }
}

/// Incremental O(N) chunked framing scanner used during server socket reads so
/// large chunked requests never trigger O(N²) full-body re-decodes.
enum ChunkScanState {
    SizeLine,
    Data(usize),
    Trailers,
}

struct ChunkFrameScanner {
    pos: usize,
    total_body: usize,
    trailer_count: usize,
    state: ChunkScanState,
}

impl ChunkFrameScanner {
    fn new() -> Self {
        Self {
            pos: 0,
            total_body: 0,
            trailer_count: 0,
            state: ChunkScanState::SizeLine,
        }
    }

    /// Advances over `buf`, returning `Ok(true)` when the final `0\r\n...\r\n`
    /// terminator has been reached, `Ok(false)` when more bytes are needed, or
    /// `Err(())` on invalid framing/limits.
    fn advance(&mut self, buf: &[u8]) -> Result<bool, ()> {
        loop {
            match self.state {
                ChunkScanState::SizeLine => {
                    let Some(crlf) = find_crlf(&buf[self.pos..]) else {
                        return Ok(false);
                    };
                    let size_line =
                        core::str::from_utf8(&buf[self.pos..self.pos + crlf]).map_err(|_| ())?;
                    let chunk_len = parse_chunk_size_line(size_line).map_err(|_| ())?;
                    self.pos += crlf + 2;
                    if chunk_len == 0 {
                        self.state = ChunkScanState::Trailers;
                    } else {
                        self.total_body = self
                            .total_body
                            .checked_add(chunk_len)
                            .filter(|&t| t <= MAX_HTTP_BODY_BYTES)
                            .ok_or(())?;
                        self.state = ChunkScanState::Data(chunk_len);
                    }
                }
                ChunkScanState::Data(chunk_len) => {
                    let Some(end) = self
                        .pos
                        .checked_add(chunk_len)
                        .and_then(|e| e.checked_add(2))
                    else {
                        return Err(());
                    };
                    if end > buf.len() {
                        return Ok(false);
                    }
                    if &buf[end - 2..end] != b"\r\n" {
                        return Err(());
                    }
                    self.pos = end;
                    self.state = ChunkScanState::SizeLine;
                }
                ChunkScanState::Trailers => {
                    if self.pos + 2 <= buf.len() && &buf[self.pos..self.pos + 2] == b"\r\n" {
                        self.pos += 2;
                        return Ok(true);
                    }
                    let Some(line_end) = find_crlf(&buf[self.pos..]) else {
                        return Ok(false);
                    };
                    self.trailer_count += 1;
                    if self.trailer_count > MAX_HTTP_HEADERS {
                        return Err(());
                    }
                    self.pos += line_end + 2;
                }
            }
        }
    }
}

pub fn serialize_http1_response(
    status: u16,
    headers: &[(String, Vec<u8>)],
    body: &[u8],
) -> Vec<u8> {
    serialize_http1_response_with_trailers(status, headers, body, None)
}

pub fn serialize_http1_response_with_trailers(
    status: u16,
    headers: &[(String, Vec<u8>)],
    body: &[u8],
    trailers: Option<&[(String, Vec<u8>)]>,
) -> Vec<u8> {
    let reason = match status {
        200 => "OK",
        201 => "Created",
        202 => "Accepted",
        204 => "No Content",
        206 => "Partial Content",
        301 => "Moved Permanently",
        302 => "Found",
        303 => "See Other",
        304 => "Not Modified",
        307 => "Temporary Redirect",
        308 => "Permanent Redirect",
        400 => "Bad Request",
        401 => "Unauthorized",
        403 => "Forbidden",
        404 => "Not Found",
        405 => "Method Not Allowed",
        408 => "Request Timeout",
        409 => "Conflict",
        410 => "Gone",
        413 => "Content Too Large",
        415 => "Unsupported Media Type",
        422 => "Unprocessable Content",
        429 => "Too Many Requests",
        500 => "Internal Server Error",
        501 => "Not Implemented",
        502 => "Bad Gateway",
        503 => "Service Unavailable",
        504 => "Gateway Timeout",
        _ => "",
    };
    let forbid_content_length = (100..200).contains(&status) || status == 204;
    let is_304 = status == 304;
    let forbid_body = forbid_content_length || is_304;
    let use_chunked = !forbid_body && trailers.is_some_and(|t| !t.is_empty());
    let mut out = Vec::with_capacity(256 + if forbid_body { 0 } else { body.len() });
    out.extend_from_slice(format!("HTTP/1.1 {status} {reason}\r\n").as_bytes());
    let mut guest_304_cl: Option<&[u8]> = None;
    for (k, v) in headers {
        if is_304
            && k.eq_ignore_ascii_case("content-length")
            && !v.is_empty()
            && v.iter().all(|b| b.is_ascii_digit())
        {
            guest_304_cl = Some(v.as_slice());
            continue;
        }
        // Always emit exact Content-Length derived from `body.len()` (or
        // chunked encoding for trailers), strip hop-by-hop headers, and reject
        // invalid header syntax.
        if is_hop_by_hop_or_managed_header(k, false)
            || !is_valid_header_name(k)
            || !is_valid_header_value(v)
        {
            continue;
        }
        out.extend_from_slice(k.as_bytes());
        out.extend_from_slice(b": ");
        out.extend_from_slice(v);
        out.extend_from_slice(b"\r\n");
    }
    if is_304 {
        // RFC 9110 §8.6: on 304 Not Modified, preserve a valid guest
        // Content-Length (representing the 200 payload length) rather than
        // fabricating Content-Length: 0, and never emit body bytes.
        if let Some(cl) = guest_304_cl {
            out.extend_from_slice(b"Content-Length: ");
            out.extend_from_slice(cl);
            out.extend_from_slice(b"\r\n");
        }
        out.extend_from_slice(b"Connection: close\r\n\r\n");
    } else if use_chunked {
        out.extend_from_slice(b"Transfer-Encoding: chunked\r\nConnection: close\r\n\r\n");
        write_chunked_body_and_trailers(&mut out, body, trailers.unwrap());
    } else {
        if !forbid_content_length {
            out.extend_from_slice(format!("Content-Length: {}\r\n", body.len()).as_bytes());
        }
        out.extend_from_slice(b"Connection: close\r\n\r\n");
        if !forbid_body {
            out.extend_from_slice(body);
        }
    }
    out
}

// ---------------------------------------------------------------------------
// `wasi:http/incoming-handler` TCP listener helpers (used by `shojs --serve`)
// ---------------------------------------------------------------------------

/// Binds and listens on `bind_addr` (e.g. `"127.0.0.1:8080"` or `"[::1]:0"`),
/// returning `(listener_cap, actual_port)`.
pub fn bind_http_listener(bind_addr: &str, reuse_port: bool) -> Result<(u32, u16), String> {
    let (host, port) = parse_authority(bind_addr, 8080)
        .map_err(|_| format!("invalid --serve address `{bind_addr}`"))?;
    let wire = parse_ip_literal_wire(&host, port)
        .ok_or_else(|| format!("--serve requires a numeric IP:PORT address, got `{bind_addr}`"))?;
    let af = if wire[0] == 2 {
        NET_AF_INET6
    } else {
        NET_AF_INET
    };
    let scqe = ring_submit_one(GuestSqe {
        opcode: OP_NET_SOCKET,
        flags: af | NET_SOCK_STREAM,
        ..GuestSqe::default()
    });
    if scqe.status < 0 {
        return Err(format!(
            "failed to create HTTP listener socket (status {}, aux {})",
            scqe.status, scqe.aux
        ));
    }
    let cap = scqe.aux;
    let _ = set_sockopt_i32(cap, NET_OPT_REUSEADDR, 1);
    if reuse_port {
        let _ = set_sockopt_i32(cap, NET_OPT_REUSEPORT, 1);
    }
    let bcqe = ring_submit_one(GuestSqe {
        opcode: OP_NET_BIND,
        handle: cap,
        ptr: wire.as_ptr() as u32,
        len: wire.len() as u32,
        ..GuestSqe::default()
    });
    if bcqe.status < 0 {
        let _ = ring_submit_one(GuestSqe {
            opcode: OP_IO_CLOSE,
            handle: cap,
            ..GuestSqe::default()
        });
        return Err(format!(
            "failed to bind `{bind_addr}` (status {}, aux {})",
            bcqe.status, bcqe.aux
        ));
    }
    let lcqe = ring_submit_one(GuestSqe {
        opcode: OP_NET_LISTEN,
        handle: cap,
        arg: 256,
        ..GuestSqe::default()
    });
    if lcqe.status < 0 {
        let _ = ring_submit_one(GuestSqe {
            opcode: OP_IO_CLOSE,
            handle: cap,
            ..GuestSqe::default()
        });
        return Err(format!(
            "failed to listen on `{bind_addr}` (status {}, aux {})",
            lcqe.status, lcqe.aux
        ));
    }
    // Query actual bound port (important when port == 0).
    let mut local_wire = [0u8; 32];
    let acqe = ring_submit_one(GuestSqe {
        opcode: OP_NET_SOCKOPT,
        flags: NET_SOCKOPT_LOCAL_ADDR,
        handle: cap,
        ptr: local_wire.as_mut_ptr() as u32,
        len: local_wire.len() as u32,
        ..GuestSqe::default()
    });
    let actual_port = if acqe.status >= 0 && acqe.aux >= 4 {
        u16::from_le_bytes([local_wire[2], local_wire[3]])
    } else {
        port
    };
    Ok((cap, actual_port))
}

pub enum AcceptError {
    Listener(i32),
    ClientRequest,
}

/// Accepts one TCP client and reads a complete HTTP/1.1 request from it,
/// enforcing header and body-idle deadlines to defend against slowloris DoS.
pub fn accept_http_client(listener_cap: u32) -> Result<(u32, ParsedHttpRequest), AcceptError> {
    let acqe = ring_submit_one(GuestSqe {
        opcode: OP_NET_ACCEPT,
        handle: listener_cap,
        ..GuestSqe::default()
    });
    if acqe.status < 0 {
        return Err(AcceptError::Listener(acqe.status));
    }
    let client_cap = acqe.aux;
    let mut raw = Vec::with_capacity(4096);
    let mut buf = vec![0u8; 16_384];
    let mut hdr_end: Option<usize> = None;
    let mut expected_total: Option<usize> = None;
    let mut chunk_scanner: Option<ChunkFrameScanner> = None;
    let header_deadline = clock_read_u64(CLOCK_MONOTONIC_NS)
        .unwrap_or(0)
        .saturating_add(SERVER_HEADER_TIMEOUT_NS);

    loop {
        let timeout_ns = if hdr_end.is_none() {
            let now = clock_read_u64(CLOCK_MONOTONIC_NS).unwrap_or(0);
            if now >= header_deadline {
                let _ = tcp_send_all(
                    client_cap,
                    b"HTTP/1.1 408 Request Timeout\r\nContent-Length: 0\r\nConnection: close\r\n\r\n",
                );
                let _ = ring_submit_one(GuestSqe {
                    opcode: OP_IO_CLOSE,
                    handle: client_cap,
                    ..GuestSqe::default()
                });
                return Err(AcceptError::ClientRequest);
            }
            header_deadline - now
        } else {
            SERVER_IDLE_TIMEOUT_NS
        };
        let n = match recv_with_timeout(client_cap, &mut buf, Some(timeout_ns)) {
            Ok(0) => break,
            Ok(n) => n,
            Err(RecvErr::TimedOut) => {
                let _ = tcp_send_all(
                    client_cap,
                    b"HTTP/1.1 408 Request Timeout\r\nContent-Length: 0\r\nConnection: close\r\n\r\n",
                );
                let _ = ring_submit_one(GuestSqe {
                    opcode: OP_IO_CLOSE,
                    handle: client_cap,
                    ..GuestSqe::default()
                });
                return Err(AcceptError::ClientRequest);
            }
            Err(RecvErr::Io) => break,
        };
        if raw.len().saturating_add(n) > MAX_HTTP_HEADER_BYTES + MAX_HTTP_BODY_BYTES {
            let _ = ring_submit_one(GuestSqe {
                opcode: OP_IO_CLOSE,
                handle: client_cap,
                ..GuestSqe::default()
            });
            return Err(AcceptError::ClientRequest);
        }
        raw.extend_from_slice(&buf[..n]);
        if hdr_end.is_none() {
            if let Some(he) = find_crlf2(&raw) {
                if he > MAX_HTTP_HEADER_BYTES {
                    break;
                }
                hdr_end = Some(he);
                match core::str::from_utf8(&raw[..he])
                    .ok()
                    .and_then(|head| parse_header_lines(head.split("\r\n").skip(1)).ok())
                {
                    Some((hdrs, cl, chunked)) => {
                        let expect_continue = hdrs
                            .iter()
                            .any(|(k, v)| k == "expect" && v.eq_ignore_ascii_case(b"100-continue"));
                        if chunked {
                            chunk_scanner = Some(ChunkFrameScanner::new());
                            if expect_continue && raw.len() == he + 4 {
                                let _ = tcp_send_all(client_cap, b"HTTP/1.1 100 Continue\r\n\r\n");
                            }
                        } else {
                            let body_len = cl.unwrap_or(0);
                            let total = he + 4 + body_len;
                            expected_total = Some(total);
                            if expect_continue && body_len > 0 && raw.len() < total {
                                let _ = tcp_send_all(client_cap, b"HTTP/1.1 100 Continue\r\n\r\n");
                            }
                        }
                    }
                    // Malformed header block: break immediately to send 400 Bad Request.
                    None => break,
                }
            } else if raw.len() > MAX_HTTP_HEADER_BYTES {
                break;
            }
        }
        if let Some(total) = expected_total
            && raw.len() >= total
        {
            break;
        }
        if let (Some(he), Some(scanner)) = (hdr_end, chunk_scanner.as_mut()) {
            match scanner.advance(&raw[he + 4..]) {
                Ok(true) | Err(()) => break,
                Ok(false) => {}
            }
        }
    }
    match parse_http1_request(&raw) {
        Ok(req) => Ok((client_cap, req)),
        Err(_) => {
            let _ = tcp_send_all(
                client_cap,
                b"HTTP/1.1 400 Bad Request\r\nContent-Length: 0\r\nConnection: close\r\n\r\n",
            );
            let _ = ring_submit_one(GuestSqe {
                opcode: OP_IO_CLOSE,
                handle: client_cap,
                ..GuestSqe::default()
            });
            Err(AcceptError::ClientRequest)
        }
    }
}

pub fn write_and_close_http_client(client_cap: u32, wire_response: &[u8]) {
    let _ = tcp_send_all(client_cap, wire_response);
    let _ = ring_submit_one(GuestSqe {
        opcode: OP_IO_CLOSE,
        handle: client_cap,
        ..GuestSqe::default()
    });
}

// ---------------------------------------------------------------------------
// Parsing & ABI helpers
// ---------------------------------------------------------------------------

fn parse_strict_port(pstr: &str) -> Result<u16, u8> {
    if pstr.is_empty() || !pstr.bytes().all(|b| b.is_ascii_digit()) {
        return Err(HTTP_ERR_HTTP_REQUEST_URI_INVALID);
    }
    pstr.parse::<u16>()
        .map_err(|_| HTTP_ERR_HTTP_REQUEST_URI_INVALID)
}

pub fn parse_authority(authority: &str, default_port: u16) -> Result<(String, u16), u8> {
    if authority.is_empty() {
        return Err(HTTP_ERR_HTTP_REQUEST_URI_INVALID);
    }
    if let Some(rest) = authority.strip_prefix('[') {
        let (host, after) = rest
            .split_once(']')
            .ok_or(HTTP_ERR_HTTP_REQUEST_URI_INVALID)?;
        if host.is_empty() || host.parse::<core::net::Ipv6Addr>().is_err() {
            return Err(HTTP_ERR_HTTP_REQUEST_URI_INVALID);
        }
        let port = if let Some(pstr) = after.strip_prefix(':') {
            parse_strict_port(pstr)?
        } else if after.is_empty() {
            default_port
        } else {
            return Err(HTTP_ERR_HTTP_REQUEST_URI_INVALID);
        };
        Ok((host.to_owned(), port))
    } else if let Some((host, pstr)) = authority.rsplit_once(':') {
        if host.is_empty() || host.contains(':') {
            return Err(HTTP_ERR_HTTP_REQUEST_URI_INVALID);
        }
        let port = parse_strict_port(pstr)?;
        Ok((host.to_owned(), port))
    } else {
        Ok((authority.to_owned(), default_port))
    }
}

pub fn parse_ip_literal_wire(host: &str, port: u16) -> Option<Vec<u8>> {
    if let Ok(v4) = host.parse::<core::net::Ipv4Addr>() {
        let mut out = Vec::with_capacity(8);
        out.push(1);
        out.push(0);
        out.extend_from_slice(&port.to_le_bytes());
        out.extend_from_slice(&v4.octets());
        return Some(out);
    }
    if let Ok(v6) = host.parse::<core::net::Ipv6Addr>() {
        let mut out = Vec::with_capacity(28);
        out.push(2);
        out.push(0);
        out.extend_from_slice(&port.to_le_bytes());
        out.extend_from_slice(&v6.octets());
        out.extend_from_slice(&0u32.to_le_bytes());
        out.extend_from_slice(&0u32.to_le_bytes());
        return Some(out);
    }
    None
}

fn find_crlf2(buf: &[u8]) -> Option<usize> {
    buf.windows(4).position(|w| w == b"\r\n\r\n")
}

fn find_crlf(buf: &[u8]) -> Option<usize> {
    buf.windows(2).position(|w| w == b"\r\n")
}

fn arg_u32(args: &[CoreVal], idx: usize) -> u32 {
    args.get(idx).map_or(0u32, |v| v.as_i32() as u32)
}

fn arg_u64(args: &[CoreVal], idx: usize) -> u64 {
    args.get(idx).map_or(0u64, |v| v.as_i64() as u64)
}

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
    match arg_u32(args, base) {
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
                arg_u32(args, base + 1),
                arg_u32(args, base + 2),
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
    match arg_u32(args, base) {
        0 => Ok(HttpScheme::Http),
        1 => Ok(HttpScheme::Https),
        2 => {
            let m = mem_id.ok_or(())?;
            let s = read_cabi_string(
                m,
                encoding,
                arg_u32(args, base + 1),
                arg_u32(args, base + 2),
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
        HttpMethod::Other(s) => Ok(DispatchStep::WriteVariantStringRetptr {
            mem_id,
            realloc,
            retptr,
            encoding,
            prefix: vec![9, 0, 0, 0],
            text: s.clone(),
        }),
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
        Some(HttpScheme::Other(s)) => Ok(DispatchStep::WriteVariantStringRetptr {
            mem_id,
            realloc,
            retptr,
            encoding,
            prefix: vec![1, 0, 0, 0, 2, 0, 0, 0],
            text: s.clone(),
        }),
        Some(other) => {
            let mut ret = [0u8; 16];
            ret[0] = 1;
            ret[4] = other.disc();
            write_retptr(Some(mem_id), retptr, &ret)?;
            Ok(DispatchStep::Done(Vec::new()))
        }
    }
}
