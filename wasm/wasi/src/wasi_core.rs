//! WASI 0.2 core host interfaces: `wasi:cli/*`, `wasi:io/*`, `wasi:clocks/*`,
//! and `wasi:random/*`, layered directly over `sho.ring_enter`.

use crate::component::{ComponentRuntime, DispatchStep};
use crate::host::{
    CLOCK_MONOTONIC_NS, CLOCK_MONOTONIC_RES, CLOCK_REALTIME_NS, CLOCK_REALTIME_RES, CoreVal,
    FS_WRITE_APPEND, GuestCqe, GuestSqe, IO_POLL_ERR, IO_POLL_HUP, IO_POLL_IN, IO_POLL_OUT,
    IO_POLL_RDHUP, MAX_IO_CHUNK_BYTES, MAX_RANDOM_BYTES, NET_RECV_NONBLOCK, OP_CANCEL, OP_FS_READ,
    OP_FS_WRITE, OP_IO_POLL, OP_NET_RECV, OP_NET_SEND, OP_RANDOM_BYTES, OP_TIMEOUT, PROC_INFO_ARGV,
    PROC_INFO_CWD, PROC_INFO_ENV, RING_EIO, clock_read_u64, guest_mem_read, guest_mem_write,
    proc_info_bytes, ring_enter, ring_submit_one,
};
use crate::host_abi::{HostInterface, req_u32, req_u64};
use crate::plan::StringEncoding;
use crate::resources::{HostResource, InputStreamKind, OutputStreamKind, PollableKind};

const MAX_BUFFER_STREAM_BYTES: usize = 32 * 1024 * 1024;
const MAX_BATCH_SQES: usize = 256;
const MAX_POLL_HANDLES: usize = 4_096;

pub fn write_retptr(mem_id: Option<u32>, retptr: u32, bytes: &[u8]) -> Result<(), String> {
    let m = mem_id.ok_or_else(|| "missing canonical memory for retptr write".to_owned())?;
    if !guest_mem_write(m, retptr, bytes) {
        return Err("guest memory write fault at retptr".to_owned());
    }
    Ok(())
}

pub fn dispatch_wasi_core(
    rt: &mut ComponentRuntime,
    iface: HostInterface,
    name: &str,
    mem_id: Option<u32>,
    realloc: Option<u32>,
    encoding: StringEncoding,
    args: &[CoreVal],
) -> Result<DispatchStep, String> {
    match (iface, name) {
        // -- wasi:cli/exit --
        (HostInterface::CliExit, "exit") => {
            let status = req_u32(args, 0)?;
            rt.exit_code = Some(if status == 0 { 0 } else { 1 });
            Err("wasi:cli/exit".to_owned())
        }
        (HostInterface::CliExit, "exit-with-code") => {
            rt.exit_code = Some(i32::from(req_u32(args, 0)? as u8));
            Err("wasi:cli/exit-with-code".to_owned())
        }

        // -- wasi:cli/environment --
        (HostInterface::CliEnvironment, "get-arguments") => {
            let m = mem_id.ok_or_else(|| "missing memory for get-arguments".to_owned())?;
            let retptr = req_u32(args, 0)?;
            let raw = proc_info_bytes(PROC_INFO_ARGV)
                .map(|(b, _)| b)
                .unwrap_or_default();
            let items = split_nul_strings(&raw);
            let vals = items
                .into_iter()
                .map(crate::canon::CanonVal::String)
                .collect();
            Ok(DispatchStep::lower_canon(
                m,
                realloc,
                encoding,
                retptr,
                crate::canon::ty_list(crate::canon::ty_string()),
                crate::canon::CanonVal::List(vals),
            ))
        }
        (HostInterface::CliEnvironment, "get-environment") => {
            let m = mem_id.ok_or_else(|| "missing memory for get-environment".to_owned())?;
            let retptr = req_u32(args, 0)?;
            let raw = proc_info_bytes(PROC_INFO_ENV)
                .map(|(b, _)| b)
                .unwrap_or_default();
            let pairs: Vec<_> = split_nul_strings(&raw)
                .into_iter()
                .map(|entry| match entry.split_once('=') {
                    Some((k, v)) => (k.to_owned(), v.to_owned()),
                    None => (entry, String::new()),
                })
                .collect();
            let vals = pairs
                .into_iter()
                .map(|(k, v)| {
                    crate::canon::CanonVal::Tuple(vec![
                        crate::canon::CanonVal::String(k),
                        crate::canon::CanonVal::String(v),
                    ])
                })
                .collect();
            let ty = crate::canon::ty_list(crate::canon::ResolvedType::Tuple(vec![
                crate::canon::ty_string(),
                crate::canon::ty_string(),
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
        (HostInterface::CliEnvironment, "initial-cwd") => {
            let m = mem_id.ok_or_else(|| "missing memory for initial-cwd".to_owned())?;
            let retptr = req_u32(args, 0)?;
            let text = proc_info_bytes(PROC_INFO_CWD)
                .ok()
                .and_then(|(bytes, _)| String::from_utf8(bytes).ok())
                .filter(|s| !s.is_empty());
            let val = crate::canon::CanonVal::Option(
                text.map(|s| Box::new(crate::canon::CanonVal::String(s))),
            );
            Ok(DispatchStep::lower_canon(
                m,
                realloc,
                encoding,
                retptr,
                crate::canon::ty_option(crate::canon::ty_string()),
                val,
            ))
        }

        // -- wasi:cli/stdin, stdout, stderr --
        (HostInterface::CliStdin, "get-stdin") => {
            let h = rt.resources.insert(HostResource::InputStream {
                kind: InputStreamKind::Fd {
                    cap_handle: rt.stdio_caps[0],
                    file_offset: None,
                },
                closed: rt.stdio_caps[0] == 0,
            })?;
            Ok(DispatchStep::Done(vec![CoreVal::I32(h as i32)]))
        }
        (HostInterface::CliStdout, "get-stdout") => {
            let h = rt.resources.insert(HostResource::OutputStream {
                kind: OutputStreamKind::Fd {
                    cap_handle: rt.stdio_caps[1],
                    file_offset: None,
                    append: false,
                },
                closed: rt.stdio_caps[1] == 0,
            })?;
            Ok(DispatchStep::Done(vec![CoreVal::I32(h as i32)]))
        }
        (HostInterface::CliStderr, "get-stderr") => {
            let h = rt.resources.insert(HostResource::OutputStream {
                kind: OutputStreamKind::Fd {
                    cap_handle: rt.stdio_caps[2],
                    file_offset: None,
                    append: false,
                },
                closed: rt.stdio_caps[2] == 0,
            })?;
            Ok(DispatchStep::Done(vec![CoreVal::I32(h as i32)]))
        }

        // -- wasi:clocks/monotonic-clock --
        (HostInterface::ClocksMonotonicClock, "now") => {
            let ns = clock_read_u64(CLOCK_MONOTONIC_NS)
                .map_err(|_| "monotonic clock read failed".to_owned())?;
            Ok(DispatchStep::Done(vec![CoreVal::I64(ns as i64)]))
        }
        (HostInterface::ClocksMonotonicClock, "resolution") => {
            let ns = clock_read_u64(CLOCK_MONOTONIC_RES).unwrap_or(1);
            Ok(DispatchStep::Done(vec![CoreVal::I64(ns as i64)]))
        }
        (HostInterface::ClocksMonotonicClock, "subscribe-instant") => {
            let when = req_u64(args, 0)?;
            let h =
                rt.resources
                    .insert(HostResource::Pollable(PollableKind::MonotonicDeadline(
                        when,
                    )))?;
            Ok(DispatchStep::Done(vec![CoreVal::I32(h as i32)]))
        }
        (HostInterface::ClocksMonotonicClock, "subscribe-duration") => {
            let dur = req_u64(args, 0)?;
            let now = clock_read_u64(CLOCK_MONOTONIC_NS).unwrap_or(0);
            let h =
                rt.resources
                    .insert(HostResource::Pollable(PollableKind::MonotonicDeadline(
                        now.saturating_add(dur),
                    )))?;
            Ok(DispatchStep::Done(vec![CoreVal::I32(h as i32)]))
        }

        // -- wasi:clocks/wall-clock --
        (HostInterface::ClocksWallClock, "now") => {
            let retptr = req_u32(args, 0)?;
            let ns = clock_read_u64(CLOCK_REALTIME_NS)
                .map_err(|_| "wall clock read failed".to_owned())?;
            let secs = ns / 1_000_000_000;
            let nsecs = (ns % 1_000_000_000) as u32;
            let mut ret = [0u8; 16];
            ret[0..8].copy_from_slice(&secs.to_le_bytes());
            ret[8..12].copy_from_slice(&nsecs.to_le_bytes());
            write_retptr(mem_id, retptr, &ret)?;
            Ok(DispatchStep::Done(Vec::new()))
        }
        (HostInterface::ClocksWallClock, "resolution") => {
            let retptr = req_u32(args, 0)?;
            let ns = clock_read_u64(CLOCK_REALTIME_RES).unwrap_or(1);
            let secs = ns / 1_000_000_000;
            let nsecs = (ns % 1_000_000_000) as u32;
            let mut ret = [0u8; 16];
            ret[0..8].copy_from_slice(&secs.to_le_bytes());
            ret[8..12].copy_from_slice(&nsecs.to_le_bytes());
            write_retptr(mem_id, retptr, &ret)?;
            Ok(DispatchStep::Done(Vec::new()))
        }

        // -- wasi:random/random, insecure, insecure-seed --
        (HostInterface::RandomRandom, "get-random-u64")
        | (HostInterface::RandomInsecure, "get-insecure-random-u64") => {
            let mut buf = [0u8; 8];
            let cqe = ring_submit_one(GuestSqe {
                opcode: OP_RANDOM_BYTES,
                ptr: buf.as_mut_ptr() as u32,
                len: 8,
                ..GuestSqe::default()
            });
            if cqe.status < 0 {
                return Err("random bytes denied".to_owned());
            }
            Ok(DispatchStep::Done(vec![CoreVal::I64(
                u64::from_le_bytes(buf) as i64,
            )]))
        }
        (HostInterface::RandomRandom, "get-random-bytes")
        | (HostInterface::RandomInsecure, "get-insecure-random-bytes") => {
            let m = mem_id.ok_or_else(|| "missing memory for get-random-bytes".to_owned())?;
            let req_len = req_u64(args, 0)?;
            if req_len > 16 * 1024 * 1024 {
                return Err(format!(
                    "get-random-bytes length {req_len} exceeds 16 MiB limit"
                ));
            }
            let len = req_len as usize;
            let retptr = req_u32(args, 1)?;
            let mut out = vec![0u8; len];
            let mut done = 0usize;
            while done < len {
                let chunk = (len - done).min(MAX_RANDOM_BYTES);
                let cqe = ring_submit_one(GuestSqe {
                    opcode: OP_RANDOM_BYTES,
                    ptr: out[done..].as_mut_ptr() as u32,
                    len: chunk as u32,
                    ..GuestSqe::default()
                });
                if cqe.status < 0 {
                    return Err("random bytes denied".to_owned());
                }
                done += chunk;
            }
            Ok(DispatchStep::lower_canon(
                m,
                realloc,
                StringEncoding::Utf8,
                retptr,
                crate::canon::ty_bytes(),
                crate::canon::CanonVal::Bytes(out),
            ))
        }
        (HostInterface::RandomInsecureSeed, "insecure-seed") => {
            let retptr = req_u32(args, 0)?;
            let mut buf = [0u8; 16];
            let cqe = ring_submit_one(GuestSqe {
                opcode: OP_RANDOM_BYTES,
                ptr: buf.as_mut_ptr() as u32,
                len: 16,
                ..GuestSqe::default()
            });
            if cqe.status < 0 {
                return Err("random bytes denied".to_owned());
            }
            write_retptr(mem_id, retptr, &buf)?;
            Ok(DispatchStep::Done(Vec::new()))
        }

        // -- wasi:cli/terminal-* --
        (HostInterface::CliTerminalStdin, "get-terminal-stdin")
        | (HostInterface::CliTerminalStdout, "get-terminal-stdout")
        | (HostInterface::CliTerminalStderr, "get-terminal-stderr") => {
            let retptr = req_u32(args, 0)?;
            write_retptr(mem_id, retptr, &[0u8; 8])?;
            Ok(DispatchStep::Done(Vec::new()))
        }
        (HostInterface::CliTerminalInput, "[resource-drop]terminal-input")
        | (HostInterface::CliTerminalOutput, "[resource-drop]terminal-output") => {
            Ok(DispatchStep::Done(Vec::new()))
        }

        // -- wasi:io/error --
        (HostInterface::IoError, "[method]error.to-debug-string") => {
            let m = mem_id.ok_or_else(|| "missing memory for to-debug-string".to_owned())?;
            let h = req_u32(args, 0)?;
            let retptr = req_u32(args, 1)?;
            let msg = match rt.resources.get(h) {
                Some(HostResource::IoError { msg, .. }) => msg.clone(),
                _ => return Err(format!("invalid error handle {h}")),
            };
            Ok(DispatchStep::lower_canon(
                m,
                realloc,
                encoding,
                retptr,
                crate::canon::ty_string(),
                crate::canon::CanonVal::String(msg),
            ))
        }
        (HostInterface::IoError, "[resource-drop]error") => {
            let h = req_u32(args, 0)?;
            let _ = rt
                .resources
                .drop_resource_matching(h, |r| matches!(r, HostResource::IoError { .. }))?;
            Ok(DispatchStep::Done(Vec::new()))
        }
        (HostInterface::IoPoll, "[resource-drop]pollable") => {
            let h = req_u32(args, 0)?;
            let _ = rt
                .resources
                .drop_resource_matching(h, |r| matches!(r, HostResource::Pollable(_)))?;
            Ok(DispatchStep::Done(Vec::new()))
        }
        (HostInterface::IoStreams, "[resource-drop]input-stream") => {
            let h = req_u32(args, 0)?;
            let _ = rt
                .resources
                .drop_resource_matching(h, |r| matches!(r, HostResource::InputStream { .. }))?;
            Ok(DispatchStep::Done(Vec::new()))
        }
        (HostInterface::IoStreams, "[resource-drop]output-stream") => {
            let h = req_u32(args, 0)?;
            let _ = rt
                .resources
                .drop_resource_matching(h, |r| matches!(r, HostResource::OutputStream { .. }))?;
            Ok(DispatchStep::Done(Vec::new()))
        }

        // -- wasi:io/poll --
        (HostInterface::IoPoll, "[method]pollable.ready") => {
            let h = req_u32(args, 0)?;
            let ready = pollable_is_ready(rt, h)?;
            Ok(DispatchStep::Done(vec![CoreVal::I32(i32::from(ready))]))
        }
        (HostInterface::IoPoll, "[method]pollable.block") => {
            let h = req_u32(args, 0)?;
            let _ = poll_handles(rt, &[h])?;
            Ok(DispatchStep::Done(Vec::new()))
        }
        (HostInterface::IoPoll, "poll") => {
            let m = mem_id.ok_or_else(|| "missing memory for poll".to_owned())?;
            let list_ptr = req_u32(args, 0)?;
            let list_len = req_u32(args, 1)? as usize;
            let retptr = req_u32(args, 2)?;
            if list_len == 0 || list_len > MAX_POLL_HANDLES {
                return Err("invalid pollable list length".to_owned());
            }
            let mut raw = vec![0u8; list_len * 4];
            if !guest_mem_read(m, list_ptr, &mut raw) {
                return Err("guest memory read fault in poll".to_owned());
            }
            let handles: Vec<u32> = (0..list_len)
                .map(|i| u32::from_le_bytes(raw[i * 4..i * 4 + 4].try_into().unwrap()))
                .collect();
            let ready_indices = poll_handles(rt, &handles)?;
            let vals = ready_indices
                .into_iter()
                .map(crate::canon::CanonVal::U32)
                .collect();
            Ok(DispatchStep::lower_canon(
                m,
                realloc,
                StringEncoding::Utf8,
                retptr,
                crate::canon::ty_list(crate::canon::ResolvedType::Prim(crate::plan::PlanPrim::U32)),
                crate::canon::CanonVal::List(vals),
            ))
        }

        // -- wasi:io/streams --
        (HostInterface::IoStreams, _) => dispatch_io_streams(rt, name, mem_id, realloc, args),

        _ => Err(format!(
            "unsupported WASI Component interface `{iface:?}::{name}`"
        )),
    }
}

enum StreamReadResult {
    Data(Vec<u8>),
    Closed,
    Error(u32),
}

enum StreamWriteResult {
    Ok,
    Closed,
    Error(u32),
}

fn stream_read_chunk(
    rt: &mut ComponentRuntime,
    h: u32,
    max_len: usize,
    blocking: bool,
) -> Result<StreamReadResult, String> {
    let (kind, closed) = match rt.resources.get(h) {
        Some(HostResource::InputStream { kind, closed }) => (kind.clone(), *closed),
        _ => return Err(format!("invalid input-stream handle {h}")),
    };
    if closed {
        return Ok(StreamReadResult::Closed);
    }
    if max_len == 0 {
        return Ok(StreamReadResult::Data(Vec::new()));
    }
    match kind {
        InputStreamKind::Memory { data, pos } => {
            if pos >= data.len() {
                if let Some(HostResource::InputStream { closed, .. }) = rt.resources.get_mut(h) {
                    *closed = true;
                }
                return Ok(StreamReadResult::Closed);
            }
            let take = (data.len() - pos).min(max_len);
            let out = data[pos..pos + take].to_vec();
            if let Some(HostResource::InputStream {
                kind: InputStreamKind::Memory { pos: p, .. },
                ..
            }) = rt.resources.get_mut(h)
            {
                *p = pos + take;
            }
            Ok(StreamReadResult::Data(out))
        }
        InputStreamKind::Socket { cap_handle } => {
            let mut buf = vec![0u8; max_len];
            let cqe = ring_submit_one(GuestSqe {
                opcode: OP_NET_RECV,
                flags: if blocking { 0 } else { NET_RECV_NONBLOCK },
                handle: cap_handle,
                ptr: buf.as_mut_ptr() as u32,
                len: max_len as u32,
                ..GuestSqe::default()
            });
            if cqe.status < 0 {
                if !blocking && cqe.status == RING_EIO && cqe.aux == 11 {
                    return Ok(StreamReadResult::Data(Vec::new()));
                }
                let err_h = rt.resources.insert(HostResource::io_error(format!(
                    "socket recv error {}",
                    cqe.status
                )))?;
                Ok(StreamReadResult::Error(err_h))
            } else if cqe.status == 0 {
                if let Some(HostResource::InputStream { closed, .. }) = rt.resources.get_mut(h) {
                    *closed = true;
                }
                Ok(StreamReadResult::Closed)
            } else {
                buf.truncate(cqe.status as usize);
                Ok(StreamReadResult::Data(buf))
            }
        }
        InputStreamKind::Fd {
            cap_handle,
            file_offset,
        } => {
            if let Some(off) = file_offset
                && off > i64::MAX as u64
            {
                let err_h = rt.resources.insert(HostResource::fs_io_error(
                    "invalid file offset",
                    crate::fs::FS_ERR_INVALID,
                ))?;
                return Ok(StreamReadResult::Error(err_h));
            }
            if !blocking
                && file_offset.is_none()
                && !fd_poll_ready_now(
                    cap_handle,
                    IO_POLL_IN | IO_POLL_HUP | IO_POLL_RDHUP | IO_POLL_ERR,
                )
            {
                return Ok(StreamReadResult::Data(Vec::new()));
            }
            let mut buf = vec![0u8; max_len];
            let cqe = ring_submit_one(GuestSqe {
                opcode: OP_FS_READ,
                handle: cap_handle,
                ptr: buf.as_mut_ptr() as u32,
                len: max_len as u32,
                arg: file_offset.unwrap_or(u64::MAX),
                ..GuestSqe::default()
            });
            if cqe.status < 0 {
                let err_h = rt.resources.insert(HostResource::fs_io_error(
                    format!("read error {}", cqe.status),
                    crate::fs::cqe_to_fs_error(cqe),
                ))?;
                Ok(StreamReadResult::Error(err_h))
            } else if cqe.status == 0 {
                if let Some(HostResource::InputStream { closed, .. }) = rt.resources.get_mut(h) {
                    *closed = true;
                }
                Ok(StreamReadResult::Closed)
            } else {
                let n = cqe.status as usize;
                if let Some(HostResource::InputStream {
                    kind:
                        InputStreamKind::Fd {
                            file_offset: Some(off),
                            ..
                        },
                    ..
                }) = rt.resources.get_mut(h)
                {
                    *off = off.checked_add(n as u64).unwrap_or(i64::MAX as u64 + 1);
                }
                buf.truncate(n);
                Ok(StreamReadResult::Data(buf))
            }
        }
    }
}

fn stream_write_all(
    rt: &mut ComponentRuntime,
    h: u32,
    bytes: &[u8],
) -> Result<StreamWriteResult, String> {
    let (kind, closed) = match rt.resources.get(h) {
        Some(HostResource::OutputStream { kind, closed }) => (kind.clone(), *closed),
        _ => return Err(format!("invalid output-stream handle {h}")),
    };
    if closed {
        return Ok(StreamWriteResult::Closed);
    }
    match kind {
        OutputStreamKind::Buffer { target_id } => {
            let Some(entry) = rt.stream_buffers.get_mut(&target_id) else {
                if let Some(HostResource::OutputStream { closed, .. }) = rt.resources.get_mut(h) {
                    *closed = true;
                }
                return Ok(StreamWriteResult::Closed);
            };
            if entry.len().saturating_add(bytes.len()) > MAX_BUFFER_STREAM_BYTES {
                let err_h = rt
                    .resources
                    .insert(HostResource::io_error("HTTP body buffer limit exceeded"))?;
                return Ok(StreamWriteResult::Error(err_h));
            }
            entry.extend_from_slice(bytes);
            Ok(StreamWriteResult::Ok)
        }
        OutputStreamKind::Socket { cap_handle } => {
            let mut written = 0usize;
            while written < bytes.len() {
                let chunk = (bytes.len() - written).min(MAX_IO_CHUNK_BYTES);
                let cqe = ring_submit_one(GuestSqe {
                    opcode: OP_NET_SEND,
                    handle: cap_handle,
                    ptr: bytes[written..].as_ptr() as u32,
                    len: chunk as u32,
                    ..GuestSqe::default()
                });
                if cqe.status < 0 {
                    let err_h = rt.resources.insert(HostResource::io_error(format!(
                        "socket send error {}",
                        cqe.status
                    )))?;
                    return Ok(StreamWriteResult::Error(err_h));
                }
                if cqe.status == 0 {
                    if let Some(HostResource::OutputStream { closed, .. }) = rt.resources.get_mut(h)
                    {
                        *closed = true;
                    }
                    return Ok(StreamWriteResult::Closed);
                }
                written += cqe.status as usize;
            }
            Ok(StreamWriteResult::Ok)
        }
        OutputStreamKind::Fd {
            cap_handle,
            mut file_offset,
            append,
        } => {
            if !append
                && let Some(off) = file_offset
                && off > i64::MAX as u64
            {
                let err_h = rt.resources.insert(HostResource::fs_io_error(
                    "invalid file offset",
                    crate::fs::FS_ERR_INVALID,
                ))?;
                return Ok(StreamWriteResult::Error(err_h));
            }
            let mut written = 0usize;
            while written < bytes.len() {
                if !append
                    && let Some(off) = file_offset
                    && off > i64::MAX as u64
                {
                    let err_h = rt.resources.insert(HostResource::fs_io_error(
                        "file offset overflow",
                        crate::fs::FS_ERR_OVERFLOW,
                    ))?;
                    return Ok(StreamWriteResult::Error(err_h));
                }
                let chunk = (bytes.len() - written).min(MAX_IO_CHUNK_BYTES);
                let cqe = ring_submit_one(GuestSqe {
                    opcode: OP_FS_WRITE,
                    flags: if append { FS_WRITE_APPEND } else { 0 },
                    handle: cap_handle,
                    ptr: bytes[written..].as_ptr() as u32,
                    len: chunk as u32,
                    arg: if append {
                        u64::MAX
                    } else {
                        file_offset.unwrap_or(u64::MAX)
                    },
                    ..GuestSqe::default()
                });
                if cqe.status < 0 {
                    let err_h = rt.resources.insert(HostResource::fs_io_error(
                        format!("write error {}", cqe.status),
                        crate::fs::cqe_to_fs_error(cqe),
                    ))?;
                    return Ok(StreamWriteResult::Error(err_h));
                }
                if cqe.status == 0 {
                    if let Some(HostResource::OutputStream { closed, .. }) = rt.resources.get_mut(h)
                    {
                        *closed = true;
                    }
                    return Ok(StreamWriteResult::Closed);
                }
                let n = cqe.status as usize;
                if let Some(off) = &mut file_offset {
                    *off = off.checked_add(n as u64).unwrap_or(i64::MAX as u64 + 1);
                }
                written += n;
            }
            if let Some(HostResource::OutputStream {
                kind:
                    OutputStreamKind::Fd {
                        file_offset: slot_off,
                        ..
                    },
                ..
            }) = rt.resources.get_mut(h)
            {
                *slot_off = file_offset;
            }
            Ok(StreamWriteResult::Ok)
        }
    }
}

fn dispatch_io_streams(
    rt: &mut ComponentRuntime,
    name: &str,
    mem_id: Option<u32>,
    realloc: Option<u32>,
    args: &[CoreVal],
) -> Result<DispatchStep, String> {
    match name {
        "[method]input-stream.read" | "[method]input-stream.blocking-read" => {
            let m = mem_id.ok_or_else(|| "missing memory for input-stream.read".to_owned())?;
            let h = req_u32(args, 0)?;
            let max_len = req_u64(args, 1)?.min(MAX_IO_CHUNK_BYTES as u64) as usize;
            let retptr = req_u32(args, 2)?;
            let blocking = name == "[method]input-stream.blocking-read";
            match stream_read_chunk(rt, h, max_len, blocking)? {
                StreamReadResult::Data(bytes) => {
                    let ty = crate::canon::ty_result(
                        Some(crate::canon::ty_bytes()),
                        Some(crate::canon::ResolvedType::Variant(vec![
                            Some(crate::canon::ResolvedType::Prim(crate::plan::PlanPrim::U32)),
                            None,
                        ])),
                    );
                    let val = crate::canon::CanonVal::Result(Ok(Some(Box::new(
                        crate::canon::CanonVal::Bytes(bytes),
                    ))));
                    Ok(DispatchStep::lower_canon(
                        m,
                        realloc,
                        StringEncoding::Utf8,
                        retptr,
                        ty,
                        val,
                    ))
                }
                StreamReadResult::Closed => {
                    let mut ret = [0u8; 12];
                    ret[0] = 1;
                    ret[4] = 1;
                    write_retptr(mem_id, retptr, &ret)?;
                    Ok(DispatchStep::Done(Vec::new()))
                }
                StreamReadResult::Error(err_h) => {
                    let mut ret = [0u8; 12];
                    ret[0] = 1;
                    ret[4] = 0;
                    ret[8..12].copy_from_slice(&err_h.to_le_bytes());
                    write_retptr(mem_id, retptr, &ret)?;
                    Ok(DispatchStep::Done(Vec::new()))
                }
            }
        }
        "[method]input-stream.skip" | "[method]input-stream.blocking-skip" => {
            let h = req_u32(args, 0)?;
            let max_len = req_u64(args, 1)?.min(MAX_IO_CHUNK_BYTES as u64) as usize;
            let retptr = req_u32(args, 2)?;
            let blocking = name == "[method]input-stream.blocking-skip";
            let mut ret = [0u8; 16];
            match stream_read_chunk(rt, h, max_len, blocking)? {
                StreamReadResult::Data(bytes) => {
                    ret[0] = 0;
                    ret[8..16].copy_from_slice(&(bytes.len() as u64).to_le_bytes());
                }
                StreamReadResult::Closed => {
                    ret[0] = 1;
                    ret[8] = 1;
                }
                StreamReadResult::Error(err_h) => {
                    ret[0] = 1;
                    ret[8] = 0;
                    ret[12..16].copy_from_slice(&err_h.to_le_bytes());
                }
            }
            write_retptr(mem_id, retptr, &ret)?;
            Ok(DispatchStep::Done(Vec::new()))
        }
        "[method]input-stream.subscribe" => {
            let h = req_u32(args, 0)?;
            let kind = match rt.resources.get(h) {
                Some(HostResource::InputStream { closed: true, .. })
                | Some(HostResource::InputStream {
                    kind: InputStreamKind::Memory { .. },
                    ..
                })
                | Some(HostResource::InputStream {
                    kind:
                        InputStreamKind::Fd {
                            file_offset: Some(_),
                            ..
                        },
                    ..
                }) => PollableKind::AlwaysReady,
                Some(HostResource::InputStream {
                    kind:
                        InputStreamKind::Fd { cap_handle, .. } | InputStreamKind::Socket { cap_handle },
                    closed: false,
                }) => PollableKind::FdReady {
                    cap_handle: *cap_handle,
                    mask: IO_POLL_IN | IO_POLL_HUP | IO_POLL_RDHUP | IO_POLL_ERR,
                },
                _ => return Err(format!("invalid input-stream handle {h}")),
            };
            let ph = rt.resources.insert(HostResource::Pollable(kind))?;
            Ok(DispatchStep::Done(vec![CoreVal::I32(ph as i32)]))
        }
        "[method]output-stream.check-write" => {
            let h = req_u32(args, 0)?;
            let retptr = req_u32(args, 1)?;
            let closed = match rt.resources.get(h) {
                Some(HostResource::OutputStream { closed, .. }) => *closed,
                _ => return Err(format!("invalid output-stream handle {h}")),
            };
            let mut ret = [0u8; 16];
            if closed {
                ret[0] = 1;
                ret[8] = 1;
            } else {
                ret[0] = 0;
                ret[8..16].copy_from_slice(&(65_536u64).to_le_bytes());
            }
            write_retptr(mem_id, retptr, &ret)?;
            Ok(DispatchStep::Done(Vec::new()))
        }
        "[method]output-stream.write" | "[method]output-stream.blocking-write-and-flush" => {
            let m = mem_id.ok_or_else(|| "missing memory for output-stream.write".to_owned())?;
            let h = req_u32(args, 0)?;
            let ptr = req_u32(args, 1)?;
            let len = req_u32(args, 2)? as usize;
            let retptr = req_u32(args, 3)?;
            let mut buf = vec![0u8; len.min(MAX_IO_CHUNK_BYTES)];
            let mut offset = 0usize;
            let mut ret = [0u8; 12];
            if len == 0 {
                match stream_write_all(rt, h, &[])? {
                    StreamWriteResult::Ok => {}
                    StreamWriteResult::Closed => {
                        ret[0] = 1;
                        ret[4] = 1;
                    }
                    StreamWriteResult::Error(err_h) => {
                        ret[0] = 1;
                        ret[4] = 0;
                        ret[8..12].copy_from_slice(&err_h.to_le_bytes());
                    }
                }
            }
            while offset < len {
                let chunk_len = (len - offset).min(buf.len());
                let Some(guest_ptr) = ptr.checked_add(offset as u32) else {
                    return Err("guest pointer overflow in output-stream.write".to_owned());
                };
                if !guest_mem_read(m, guest_ptr, &mut buf[..chunk_len]) {
                    return Err("guest memory read fault in output-stream.write".to_owned());
                }
                match stream_write_all(rt, h, &buf[..chunk_len])? {
                    StreamWriteResult::Ok => {}
                    StreamWriteResult::Closed => {
                        ret[0] = 1;
                        ret[4] = 1;
                        break;
                    }
                    StreamWriteResult::Error(err_h) => {
                        ret[0] = 1;
                        ret[4] = 0;
                        ret[8..12].copy_from_slice(&err_h.to_le_bytes());
                        break;
                    }
                }
                offset += chunk_len;
            }
            write_retptr(mem_id, retptr, &ret)?;
            Ok(DispatchStep::Done(Vec::new()))
        }
        "[method]output-stream.write-zeroes"
        | "[method]output-stream.blocking-write-zeroes-and-flush" => {
            let h = req_u32(args, 0)?;
            let mut rem = req_u64(args, 1)?;
            let retptr = req_u32(args, 2)?;
            let zeros = vec![0u8; 4096];
            let mut ret = [0u8; 12];
            if rem == 0 {
                match stream_write_all(rt, h, &[])? {
                    StreamWriteResult::Ok => {}
                    StreamWriteResult::Closed => {
                        ret[0] = 1;
                        ret[4] = 1;
                    }
                    StreamWriteResult::Error(err_h) => {
                        ret[0] = 1;
                        ret[4] = 0;
                        ret[8..12].copy_from_slice(&err_h.to_le_bytes());
                    }
                }
            }
            while rem > 0 {
                let chunk = rem.min(zeros.len() as u64) as usize;
                match stream_write_all(rt, h, &zeros[..chunk])? {
                    StreamWriteResult::Ok => rem = rem.saturating_sub(chunk as u64),
                    StreamWriteResult::Closed => {
                        ret[0] = 1;
                        ret[4] = 1;
                        break;
                    }
                    StreamWriteResult::Error(err_h) => {
                        ret[0] = 1;
                        ret[4] = 0;
                        ret[8..12].copy_from_slice(&err_h.to_le_bytes());
                        break;
                    }
                }
            }
            write_retptr(mem_id, retptr, &ret)?;
            Ok(DispatchStep::Done(Vec::new()))
        }
        "[method]output-stream.splice" | "[method]output-stream.blocking-splice" => {
            let out_h = req_u32(args, 0)?;
            let in_h = req_u32(args, 1)?;
            let max_len = req_u64(args, 2)?.min(MAX_IO_CHUNK_BYTES as u64) as usize;
            let retptr = req_u32(args, 3)?;
            let blocking = name == "[method]output-stream.blocking-splice";
            let mut ret = [0u8; 16];
            match stream_read_chunk(rt, in_h, max_len, blocking)? {
                StreamReadResult::Data(bytes) => match stream_write_all(rt, out_h, &bytes)? {
                    StreamWriteResult::Ok => {
                        ret[0] = 0;
                        ret[8..16].copy_from_slice(&(bytes.len() as u64).to_le_bytes());
                    }
                    StreamWriteResult::Closed => {
                        ret[0] = 1;
                        ret[8] = 1;
                    }
                    StreamWriteResult::Error(err_h) => {
                        ret[0] = 1;
                        ret[8] = 0;
                        ret[12..16].copy_from_slice(&err_h.to_le_bytes());
                    }
                },
                StreamReadResult::Closed => {
                    ret[0] = 1;
                    ret[8] = 1;
                }
                StreamReadResult::Error(err_h) => {
                    ret[0] = 1;
                    ret[8] = 0;
                    ret[12..16].copy_from_slice(&err_h.to_le_bytes());
                }
            }
            write_retptr(mem_id, retptr, &ret)?;
            Ok(DispatchStep::Done(Vec::new()))
        }
        "[method]output-stream.flush" | "[method]output-stream.blocking-flush" => {
            let h = req_u32(args, 0)?;
            let retptr = req_u32(args, 1)?;
            let closed = match rt.resources.get(h) {
                Some(HostResource::OutputStream { closed, .. }) => *closed,
                _ => return Err(format!("invalid output-stream handle {h}")),
            };
            let mut ret = [0u8; 12];
            if closed {
                ret[0] = 1;
                ret[4] = 1;
            }
            write_retptr(mem_id, retptr, &ret)?;
            Ok(DispatchStep::Done(Vec::new()))
        }
        "[method]output-stream.subscribe" => {
            let h = req_u32(args, 0)?;
            let kind = match rt.resources.get(h) {
                Some(HostResource::OutputStream { closed: true, .. })
                | Some(HostResource::OutputStream {
                    kind: OutputStreamKind::Buffer { .. },
                    ..
                })
                | Some(HostResource::OutputStream {
                    kind:
                        OutputStreamKind::Fd {
                            file_offset: Some(_),
                            ..
                        },
                    ..
                })
                | Some(HostResource::OutputStream {
                    kind: OutputStreamKind::Fd { append: true, .. },
                    ..
                }) => PollableKind::AlwaysReady,
                Some(HostResource::OutputStream {
                    kind:
                        OutputStreamKind::Fd { cap_handle, .. }
                        | OutputStreamKind::Socket { cap_handle },
                    closed: false,
                }) => PollableKind::FdReady {
                    cap_handle: *cap_handle,
                    mask: IO_POLL_OUT | IO_POLL_HUP | IO_POLL_ERR,
                },
                _ => return Err(format!("invalid output-stream handle {h}")),
            };
            let ph = rt.resources.insert(HostResource::Pollable(kind))?;
            Ok(DispatchStep::Done(vec![CoreVal::I32(ph as i32)]))
        }
        _ => Err(format!(
            "unsupported WASI Component interface `wasi:io/streams::{name}`"
        )),
    }
}

pub fn fd_poll_ready_now(cap_handle: u32, mask: u16) -> bool {
    let sqes = [
        GuestSqe {
            opcode: OP_IO_POLL,
            flags: mask,
            handle: cap_handle,
            user_data: 1,
            ..GuestSqe::default()
        },
        GuestSqe {
            opcode: OP_TIMEOUT,
            arg: 0,
            user_data: 2,
            ..GuestSqe::default()
        },
    ];
    let mut cqes = [GuestCqe::default(); 8];
    let mut fd_ready = false;
    let mut got1 = false;
    let mut got2 = false;
    let mut submitted = false;
    while !got1 && !got2 {
        let n = if !submitted {
            submitted = true;
            ring_enter(&sqes, &mut cqes, 1)
        } else {
            ring_enter(&[], &mut cqes, 1)
        };
        if n <= 0 {
            return false;
        }
        for c in &cqes[..(n as usize).min(cqes.len())] {
            if c.user_data == 1 {
                got1 = true;
                fd_ready = c.status >= 0;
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
    if !got1 {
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
                        got1 = true;
                        if c.status >= 0 {
                            fd_ready = true;
                        }
                    }
                    2 => got2 = true,
                    99 => got_c1 = true,
                    98 => got_c2 = true,
                    _ => crate::host::stash_async_cqe(*c),
                }
            }
        }
        while !(got1 && got2 && got_c1 && got_c2) {
            let k2 = ring_enter(&[], &mut drain, 1);
            if k2 <= 0 {
                break;
            }
            for c in &drain[..(k2 as usize).min(drain.len())] {
                match c.user_data {
                    1 => {
                        got1 = true;
                        if c.status >= 0 {
                            fd_ready = true;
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
    fd_ready
}

pub fn pollable_is_ready(rt: &ComponentRuntime, handle: u32) -> Result<bool, String> {
    let Some(HostResource::Pollable(kind)) = rt.resources.get(handle) else {
        return Err(format!("invalid pollable handle {handle}"));
    };
    match *kind {
        PollableKind::AlwaysReady => Ok(true),
        PollableKind::MonotonicDeadline(deadline) => {
            let now = clock_read_u64(CLOCK_MONOTONIC_NS).unwrap_or(0);
            Ok(now >= deadline)
        }
        PollableKind::FdReady { cap_handle, mask } => Ok(fd_poll_ready_now(cap_handle, mask)),
    }
}

pub fn poll_handles(rt: &ComponentRuntime, handles: &[u32]) -> Result<Vec<u32>, String> {
    let now = clock_read_u64(CLOCK_MONOTONIC_NS).unwrap_or(0);
    let mut ready = Vec::new();
    let mut sqes = Vec::new();
    let mut slot_to_idx = Vec::new();

    for (i, &h) in handles.iter().enumerate() {
        let Some(HostResource::Pollable(kind)) = rt.resources.get(h) else {
            return Err(format!("invalid pollable handle {h}"));
        };
        match *kind {
            PollableKind::AlwaysReady => ready.push(i as u32),
            PollableKind::MonotonicDeadline(dl) => {
                if now >= dl {
                    ready.push(i as u32);
                } else {
                    let ud = (slot_to_idx.len() + 1) as u64;
                    slot_to_idx.push(i as u32);
                    sqes.push(GuestSqe {
                        opcode: OP_TIMEOUT,
                        arg: dl - now,
                        user_data: ud,
                        ..GuestSqe::default()
                    });
                }
            }
            PollableKind::FdReady { cap_handle, mask } => {
                let ud = (slot_to_idx.len() + 1) as u64;
                slot_to_idx.push(i as u32);
                sqes.push(GuestSqe {
                    opcode: OP_IO_POLL,
                    flags: mask,
                    handle: cap_handle,
                    user_data: ud,
                    ..GuestSqe::default()
                });
            }
        }
    }
    if !ready.is_empty() || sqes.is_empty() {
        return Ok(ready);
    }

    // Submit poll/timeout SQEs in kernel-sized batches (<= MAX_BATCH_SQES).
    // Earlier batches use min_complete = 0 so we never block while staging;
    // the final batch blocks with min_complete = 1 unless an earlier batch
    // already yielded a ready completion.
    let mut done = vec![false; sqes.len()];
    let mut cqes = vec![GuestCqe::default(); MAX_BATCH_SQES];
    let mut submitted = 0usize;
    while submitted < sqes.len() {
        let end = (submitted + MAX_BATCH_SQES).min(sqes.len());
        let is_last = end == sqes.len();
        let min_complete = u32::from(is_last && ready.is_empty());
        let n = ring_enter(&sqes[submitted..end], &mut cqes, min_complete);
        if n < 0 {
            // Cancel any previously submitted batches before surfacing error.
            if submitted > 0 {
                let _ = cancel_and_drain_poll(&mut done[..submitted]);
            }
            return Err("ring_enter failed during poll".to_owned());
        }
        submitted = end;
        for c in &cqes[..(n as usize).min(cqes.len())] {
            if c.user_data >= 1 && (c.user_data as usize) <= submitted {
                let s = (c.user_data - 1) as usize;
                if !done[s] {
                    done[s] = true;
                    ready.push(slot_to_idx[s]);
                }
            } else {
                crate::host::stash_async_cqe(*c);
            }
        }
        if !ready.is_empty() {
            break;
        }
        // On the final batch, if `min_complete = 1` woke solely for an
        // unrelated async CQE, keep waiting until one of our poll SQEs fires.
        if is_last {
            while ready.is_empty() {
                let k = ring_enter(&[], &mut cqes, 1);
                if k <= 0 {
                    let _ = cancel_and_drain_poll(&mut done[..submitted]);
                    return Err("ring_enter failed during poll wait".to_owned());
                }
                for c in &cqes[..(k as usize).min(cqes.len())] {
                    if c.user_data >= 1 && (c.user_data as usize) <= submitted {
                        let s = (c.user_data - 1) as usize;
                        if !done[s] {
                            done[s] = true;
                            ready.push(slot_to_idx[s]);
                        }
                    } else {
                        crate::host::stash_async_cqe(*c);
                    }
                }
            }
            break;
        }
    }
    cancel_and_drain_poll(&mut done[..submitted])?;
    Ok(ready)
}

fn cancel_and_drain_poll(done: &mut [bool]) -> Result<(), String> {
    let mut cancels = Vec::new();
    for (s, &d) in done.iter().enumerate() {
        if !d {
            cancels.push(GuestSqe {
                opcode: OP_CANCEL,
                arg: (s + 1) as u64,
                user_data: 0x8000_0000 + s as u64,
                ..GuestSqe::default()
            });
        }
    }
    if cancels.is_empty() {
        return Ok(());
    }
    let mut cancel_done = vec![true; done.len()];
    for c in &cancels {
        let s = (c.user_data - 0x8000_0000) as usize;
        cancel_done[s] = false;
    }
    let mut rem_targets = done.iter().filter(|&&d| !d).count();
    let mut rem_cancels = cancels.len();
    let mut drain = vec![GuestCqe::default(); MAX_BATCH_SQES * 2];
    let record_batch = |batch: &[GuestCqe],
                        done: &mut [bool],
                        cancel_done: &mut [bool],
                        rem_targets: &mut usize,
                        rem_cancels: &mut usize| {
        for c in batch {
            if c.user_data >= 1 && (c.user_data as usize) <= done.len() {
                let s = (c.user_data - 1) as usize;
                if !done[s] {
                    done[s] = true;
                    *rem_targets = rem_targets.saturating_sub(1);
                }
            } else if c.user_data >= 0x8000_0000
                && ((c.user_data - 0x8000_0000) as usize) < cancel_done.len()
            {
                let s = (c.user_data - 0x8000_0000) as usize;
                if !cancel_done[s] {
                    cancel_done[s] = true;
                    *rem_cancels = rem_cancels.saturating_sub(1);
                }
            } else {
                crate::host::stash_async_cqe(*c);
            }
        }
    };
    for chunk in cancels.chunks(MAX_BATCH_SQES) {
        let k = ring_enter(chunk, &mut drain, chunk.len() as u32);
        if k < 0 {
            return Err("ring_enter cancel failed during poll".to_owned());
        }
        record_batch(
            &drain[..k as usize],
            done,
            &mut cancel_done,
            &mut rem_targets,
            &mut rem_cancels,
        );
    }
    while rem_targets > 0 || rem_cancels > 0 {
        let k2 = ring_enter(&[], &mut drain, 1);
        if k2 <= 0 {
            break;
        }
        record_batch(
            &drain[..k2 as usize],
            done,
            &mut cancel_done,
            &mut rem_targets,
            &mut rem_cancels,
        );
    }
    Ok(())
}

fn split_nul_strings(raw: &[u8]) -> Vec<String> {
    let mut out = Vec::new();
    let mut start = 0usize;
    for (i, &b) in raw.iter().enumerate() {
        if b == 0 {
            if let Ok(s) = core::str::from_utf8(&raw[start..i]) {
                out.push(s.to_owned());
            }
            start = i + 1;
        }
    }
    out
}
