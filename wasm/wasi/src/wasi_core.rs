//! WASI 0.2 core host interfaces: `wasi:cli/*`, `wasi:io/*`, `wasi:clocks/*`,
//! and `wasi:random/*`, layered directly over `sho.ring_enter`.

use crate::component::{ComponentRuntime, DispatchStep};
use crate::host::{
    CoreVal, GuestSqe, IO_POLL_ERR, IO_POLL_HUP, IO_POLL_IN, IO_POLL_OUT, IO_POLL_RDHUP,
    MAX_IO_CHUNK_BYTES, OP_IO_POLL, OP_TIMEOUT, PROC_INFO_ARGV, PROC_INFO_CWD, PROC_INFO_ENV,
    guest_mem_read, guest_mem_write, proc_info_bytes,
};
use crate::host_abi::{CoreOp, HostCallCtx};
use crate::ops::clock::{
    monotonic_now_ns, monotonic_res_ns, random_16, random_fill, random_u64, split_ns_secs_nsecs,
    wall_now_ns, wall_res_ns,
};
pub use crate::ops::fd_poll_ready_now;
use crate::ops::ring_poll_any;
use crate::plan::StringEncoding;
use crate::resources::{HostResource, InputStreamKind, OutputStreamKind, PollableKind};
use crate::stream_io::{
    IoReadOutcome, IoWriteOutcome, read_fd_chunk, read_socket_chunk, write_fd_all, write_socket_all,
};

const MAX_BUFFER_STREAM_BYTES: usize = 32 * 1024 * 1024;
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
    op: CoreOp,
    mut ctx: HostCallCtx<'_>,
) -> Result<DispatchStep, String> {
    match op {
        // -- wasi:cli/exit --
        CoreOp::CliExit => {
            let status = ctx.args.next_u32()?;
            rt.exit_code = Some(if status == 0 { 0 } else { 1 });
            Err("wasi:cli/exit".to_owned())
        }
        CoreOp::CliExitWithCode => {
            rt.exit_code = Some(i32::from(ctx.args.next_u8()?));
            Err("wasi:cli/exit-with-code".to_owned())
        }

        // -- wasi:cli/environment --
        CoreOp::CliGetArguments => {
            let retptr = ctx.args.next_u32()?;
            let raw = proc_info_bytes(PROC_INFO_ARGV)
                .map(|(b, _)| b)
                .unwrap_or_default();
            let vals = split_nul_strings(&raw)
                .into_iter()
                .map(crate::canon::CanonVal::String)
                .collect();
            ctx.lower_canon(
                retptr,
                crate::canon::ty_list(crate::canon::ty_string()),
                crate::canon::CanonVal::List(vals),
                "get-arguments",
            )
        }
        CoreOp::CliGetEnvironment => {
            let retptr = ctx.args.next_u32()?;
            let raw = proc_info_bytes(PROC_INFO_ENV)
                .map(|(b, _)| b)
                .unwrap_or_default();
            let vals = split_nul_strings(&raw)
                .into_iter()
                .map(|entry| match entry.split_once('=') {
                    Some((k, v)) => (k.to_owned(), v.to_owned()),
                    None => (entry, String::new()),
                })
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
            ctx.lower_canon(
                retptr,
                ty,
                crate::canon::CanonVal::List(vals),
                "get-environment",
            )
        }
        CoreOp::CliInitialCwd => {
            let retptr = ctx.args.next_u32()?;
            let text = proc_info_bytes(PROC_INFO_CWD)
                .ok()
                .and_then(|(bytes, _)| String::from_utf8(bytes).ok())
                .filter(|s| !s.is_empty());
            let val = crate::canon::CanonVal::Option(
                text.map(|s| Box::new(crate::canon::CanonVal::String(s))),
            );
            ctx.lower_canon(
                retptr,
                crate::canon::ty_option(crate::canon::ty_string()),
                val,
                "initial-cwd",
            )
        }

        // -- wasi:cli/stdin, stdout, stderr --
        CoreOp::CliGetStdin => {
            let h = rt.resources.insert(HostResource::InputStream {
                kind: InputStreamKind::Fd {
                    cap_handle: rt.stdio_caps[0],
                    file_offset: None,
                },
                closed: rt.stdio_caps[0] == 0,
            })?;
            Ok(DispatchStep::Done(vec![CoreVal::I32(h as i32)]))
        }
        CoreOp::CliGetStdout => {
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
        CoreOp::CliGetStderr => {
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
        CoreOp::MonotonicNow => {
            let ns = monotonic_now_ns().map_err(|_| "monotonic clock read failed".to_owned())?;
            Ok(DispatchStep::Done(vec![CoreVal::I64(ns as i64)]))
        }
        CoreOp::MonotonicResolution => {
            let ns = monotonic_res_ns().unwrap_or(1);
            Ok(DispatchStep::Done(vec![CoreVal::I64(ns as i64)]))
        }
        CoreOp::MonotonicSubscribeInstant => {
            let when = ctx.args.next_u64()?;
            let h =
                rt.resources
                    .insert(HostResource::Pollable(PollableKind::MonotonicDeadline(
                        when,
                    )))?;
            Ok(DispatchStep::Done(vec![CoreVal::I32(h as i32)]))
        }
        CoreOp::MonotonicSubscribeDuration => {
            let dur = ctx.args.next_u64()?;
            let now = monotonic_now_ns().unwrap_or(0);
            let h =
                rt.resources
                    .insert(HostResource::Pollable(PollableKind::MonotonicDeadline(
                        now.saturating_add(dur),
                    )))?;
            Ok(DispatchStep::Done(vec![CoreVal::I32(h as i32)]))
        }

        // -- wasi:clocks/wall-clock --
        CoreOp::WallNow => {
            let retptr = ctx.args.next_u32()?;
            let ns = wall_now_ns().map_err(|_| "wall clock read failed".to_owned())?;
            let (secs, nsecs) = split_ns_secs_nsecs(ns);
            let mut ret = [0u8; 16];
            ret[0..8].copy_from_slice(&secs.to_le_bytes());
            ret[8..12].copy_from_slice(&nsecs.to_le_bytes());
            ctx.writer(retptr).done_bytes(&ret)
        }
        CoreOp::WallResolution => {
            let retptr = ctx.args.next_u32()?;
            let ns = wall_res_ns().unwrap_or(1);
            let (secs, nsecs) = split_ns_secs_nsecs(ns);
            let mut ret = [0u8; 16];
            ret[0..8].copy_from_slice(&secs.to_le_bytes());
            ret[8..12].copy_from_slice(&nsecs.to_le_bytes());
            ctx.writer(retptr).done_bytes(&ret)
        }

        // -- wasi:random/random, insecure, insecure-seed --
        CoreOp::RandomU64 => {
            let val = random_u64().map_err(|_| "random bytes denied".to_owned())?;
            Ok(DispatchStep::Done(vec![CoreVal::I64(val as i64)]))
        }
        CoreOp::RandomBytes => {
            let m = ctx.require_mem("get-random-bytes")?;
            let req_len = ctx.args.next_u64()?;
            if req_len > 16 * 1024 * 1024 {
                return Err(format!(
                    "get-random-bytes length {req_len} exceeds 16 MiB limit"
                ));
            }
            let len = req_len as usize;
            let retptr = ctx.args.next_u32()?;
            let mut out = vec![0u8; len];
            random_fill(&mut out).map_err(|_| "random bytes denied".to_owned())?;
            Ok(DispatchStep::lower_canon(
                m,
                ctx.realloc,
                StringEncoding::Utf8,
                retptr,
                crate::canon::ty_bytes(),
                crate::canon::CanonVal::Bytes(out),
            ))
        }
        CoreOp::RandomInsecureSeed => {
            let retptr = ctx.args.next_u32()?;
            let buf = random_16().map_err(|_| "random bytes denied".to_owned())?;
            ctx.writer(retptr).done_bytes(&buf)
        }

        // -- wasi:cli/terminal-* --
        CoreOp::CliGetTerminal => {
            let retptr = ctx.args.next_u32()?;
            ctx.writer(retptr)
        }
        .done_bytes(&[0u8; 8]),
        CoreOp::CliDropTerminal => Ok(DispatchStep::Done(Vec::new())),

        // -- wasi:io/error --
        CoreOp::IoErrorToDebugString => {
            let h = ctx.args.next_u32()?;
            let retptr = ctx.args.next_u32()?;
            let msg = match rt.resources.get(h) {
                Some(HostResource::IoError { msg, .. }) => msg.clone(),
                _ => return Err(format!("invalid error handle {h}")),
            };
            ctx.lower_canon(
                retptr,
                crate::canon::ty_string(),
                crate::canon::CanonVal::String(msg),
                "to-debug-string",
            )
        }
        CoreOp::IoDropError => {
            let h = ctx.args.next_u32()?;
            let _ = rt
                .resources
                .drop_resource_matching(h, |r| matches!(r, HostResource::IoError { .. }))?;
            Ok(DispatchStep::Done(Vec::new()))
        }
        CoreOp::IoDropPollable => {
            let h = ctx.args.next_u32()?;
            let _ = rt
                .resources
                .drop_resource_matching(h, |r| matches!(r, HostResource::Pollable(_)))?;
            Ok(DispatchStep::Done(Vec::new()))
        }
        CoreOp::IoDropInputStream => {
            let h = ctx.args.next_u32()?;
            let _ = rt
                .resources
                .drop_resource_matching(h, |r| matches!(r, HostResource::InputStream { .. }))?;
            Ok(DispatchStep::Done(Vec::new()))
        }
        CoreOp::IoDropOutputStream => {
            let h = ctx.args.next_u32()?;
            let _ = rt
                .resources
                .drop_resource_matching(h, |r| matches!(r, HostResource::OutputStream { .. }))?;
            Ok(DispatchStep::Done(Vec::new()))
        }

        // -- wasi:io/poll --
        CoreOp::IoPollableReady => {
            let h = ctx.args.next_u32()?;
            let ready = pollable_is_ready(rt, h)?;
            Ok(DispatchStep::Done(vec![CoreVal::I32(i32::from(ready))]))
        }
        CoreOp::IoPollableBlock => {
            let h = ctx.args.next_u32()?;
            let _ = poll_handles(rt, &[h])?;
            Ok(DispatchStep::Done(Vec::new()))
        }
        CoreOp::IoPoll => {
            let m = ctx.require_mem("poll")?;
            let list_ptr = ctx.args.next_u32()?;
            let list_len = ctx.args.next_u32()? as usize;
            let retptr = ctx.args.next_u32()?;
            if list_len == 0 || list_len > MAX_POLL_HANDLES {
                return Err("invalid pollable list length".to_owned());
            }
            let raw = ctx.read_bytes(list_ptr, list_len * 4, "poll")?;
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
                ctx.realloc,
                StringEncoding::Utf8,
                retptr,
                crate::canon::ty_list(crate::canon::ResolvedType::Prim(crate::plan::PlanPrim::U32)),
                crate::canon::CanonVal::List(vals),
            ))
        }

        // -- wasi:io/streams --
        CoreOp::InputStreamRead { blocking } => {
            let m = ctx.require_mem("input-stream.read")?;
            let h = ctx.args.next_u32()?;
            let max_len = ctx.args.next_u64()?.min(MAX_IO_CHUNK_BYTES as u64) as usize;
            let retptr = ctx.args.next_u32()?;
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
                        ctx.realloc,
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
                    ctx.writer(retptr).done_bytes(&ret)
                }
                StreamReadResult::Error(err_h) => {
                    let mut ret = [0u8; 12];
                    ret[0] = 1;
                    ret[4] = 0;
                    ret[8..12].copy_from_slice(&err_h.to_le_bytes());
                    ctx.writer(retptr).done_bytes(&ret)
                }
            }
        }
        CoreOp::InputStreamSkip { blocking } => {
            let h = ctx.args.next_u32()?;
            let max_len = ctx.args.next_u64()?.min(MAX_IO_CHUNK_BYTES as u64) as usize;
            let retptr = ctx.args.next_u32()?;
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
            ctx.writer(retptr).done_bytes(&ret)
        }
        CoreOp::InputStreamSubscribe => {
            let h = ctx.args.next_u32()?;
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
        CoreOp::OutputStreamCheckWrite => {
            let h = ctx.args.next_u32()?;
            let retptr = ctx.args.next_u32()?;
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
            ctx.writer(retptr).done_bytes(&ret)
        }
        CoreOp::OutputStreamWrite => {
            let m = ctx.require_mem("output-stream.write")?;
            let h = ctx.args.next_u32()?;
            let ptr = ctx.args.next_u32()?;
            let len = ctx.args.next_u32()? as usize;
            let retptr = ctx.args.next_u32()?;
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
            ctx.writer(retptr).done_bytes(&ret)
        }
        CoreOp::OutputStreamWriteZeroes => {
            let h = ctx.args.next_u32()?;
            let mut rem = ctx.args.next_u64()?;
            let retptr = ctx.args.next_u32()?;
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
            ctx.writer(retptr).done_bytes(&ret)
        }
        CoreOp::OutputStreamSplice { blocking } => {
            let out_h = ctx.args.next_u32()?;
            let in_h = ctx.args.next_u32()?;
            let max_len = ctx.args.next_u64()?.min(MAX_IO_CHUNK_BYTES as u64) as usize;
            let retptr = ctx.args.next_u32()?;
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
            ctx.writer(retptr).done_bytes(&ret)
        }
        CoreOp::OutputStreamFlush => {
            let h = ctx.args.next_u32()?;
            let retptr = ctx.args.next_u32()?;
            let closed = match rt.resources.get(h) {
                Some(HostResource::OutputStream { closed, .. }) => *closed,
                _ => return Err(format!("invalid output-stream handle {h}")),
            };
            let mut ret = [0u8; 12];
            if closed {
                ret[0] = 1;
                ret[4] = 1;
            }
            ctx.writer(retptr).done_bytes(&ret)
        }
        CoreOp::OutputStreamSubscribe => {
            let h = ctx.args.next_u32()?;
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
            match read_socket_chunk(cap_handle, max_len, blocking) {
                IoReadOutcome::Data(buf) => Ok(StreamReadResult::Data(buf)),
                IoReadOutcome::WouldBlock => Ok(StreamReadResult::Data(Vec::new())),
                IoReadOutcome::Eof => {
                    if let Some(HostResource::InputStream { closed, .. }) = rt.resources.get_mut(h)
                    {
                        *closed = true;
                    }
                    Ok(StreamReadResult::Closed)
                }
                IoReadOutcome::Err(cqe) => {
                    let err_h = rt.resources.insert(HostResource::io_error(format!(
                        "socket recv error {}",
                        cqe.status
                    )))?;
                    Ok(StreamReadResult::Error(err_h))
                }
                IoReadOutcome::InvalidOffset => unreachable!(),
            }
        }
        InputStreamKind::Fd {
            cap_handle,
            mut file_offset,
        } => {
            let check_stream_poll = file_offset.is_none();
            match read_fd_chunk(
                cap_handle,
                &mut file_offset,
                max_len,
                blocking,
                check_stream_poll,
            ) {
                IoReadOutcome::Data(buf) => {
                    if let Some(HostResource::InputStream {
                        kind:
                            InputStreamKind::Fd {
                                file_offset: slot, ..
                            },
                        ..
                    }) = rt.resources.get_mut(h)
                    {
                        *slot = file_offset;
                    }
                    Ok(StreamReadResult::Data(buf))
                }
                IoReadOutcome::WouldBlock => Ok(StreamReadResult::Data(Vec::new())),
                IoReadOutcome::Eof => {
                    if let Some(HostResource::InputStream { closed, .. }) = rt.resources.get_mut(h)
                    {
                        *closed = true;
                    }
                    Ok(StreamReadResult::Closed)
                }
                IoReadOutcome::InvalidOffset => {
                    let err_h = rt.resources.insert(HostResource::fs_io_error(
                        "invalid file offset",
                        crate::fs::FS_ERR_INVALID,
                    ))?;
                    Ok(StreamReadResult::Error(err_h))
                }
                IoReadOutcome::Err(cqe) => {
                    let err_h = rt.resources.insert(HostResource::fs_io_error(
                        format!("read error {}", cqe.status),
                        crate::fs::cqe_to_fs_error(cqe),
                    ))?;
                    Ok(StreamReadResult::Error(err_h))
                }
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
        OutputStreamKind::Socket { cap_handle } => match write_socket_all(cap_handle, bytes) {
            IoWriteOutcome::Ok => Ok(StreamWriteResult::Ok),
            IoWriteOutcome::Closed => {
                if let Some(HostResource::OutputStream { closed, .. }) = rt.resources.get_mut(h) {
                    *closed = true;
                }
                Ok(StreamWriteResult::Closed)
            }
            IoWriteOutcome::Err(cqe) => {
                let err_h = rt.resources.insert(HostResource::io_error(format!(
                    "socket send error {}",
                    cqe.status
                )))?;
                Ok(StreamWriteResult::Error(err_h))
            }
            IoWriteOutcome::InvalidOffset | IoWriteOutcome::OffsetOverflow => unreachable!(),
        },
        OutputStreamKind::Fd {
            cap_handle,
            mut file_offset,
            append,
        } => {
            let outcome = write_fd_all(cap_handle, &mut file_offset, append, bytes);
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
            match outcome {
                IoWriteOutcome::Ok => Ok(StreamWriteResult::Ok),
                IoWriteOutcome::Closed => {
                    if let Some(HostResource::OutputStream { closed, .. }) = rt.resources.get_mut(h)
                    {
                        *closed = true;
                    }
                    Ok(StreamWriteResult::Closed)
                }
                IoWriteOutcome::InvalidOffset => {
                    let err_h = rt.resources.insert(HostResource::fs_io_error(
                        "invalid file offset",
                        crate::fs::FS_ERR_INVALID,
                    ))?;
                    Ok(StreamWriteResult::Error(err_h))
                }
                IoWriteOutcome::OffsetOverflow => {
                    let err_h = rt.resources.insert(HostResource::fs_io_error(
                        "file offset overflow",
                        crate::fs::FS_ERR_OVERFLOW,
                    ))?;
                    Ok(StreamWriteResult::Error(err_h))
                }
                IoWriteOutcome::Err(cqe) => {
                    let err_h = rt.resources.insert(HostResource::fs_io_error(
                        format!("write error {}", cqe.status),
                        crate::fs::cqe_to_fs_error(cqe),
                    ))?;
                    Ok(StreamWriteResult::Error(err_h))
                }
            }
        }
    }
}

pub fn pollable_is_ready(rt: &ComponentRuntime, handle: u32) -> Result<bool, String> {
    let Some(HostResource::Pollable(kind)) = rt.resources.get(handle) else {
        return Err(format!("invalid pollable handle {handle}"));
    };
    match *kind {
        PollableKind::AlwaysReady => Ok(true),
        PollableKind::MonotonicDeadline(deadline) => {
            let now = monotonic_now_ns().unwrap_or(0);
            Ok(now >= deadline)
        }
        PollableKind::FdReady { cap_handle, mask } => Ok(fd_poll_ready_now(cap_handle, mask)),
    }
}

pub fn poll_handles(rt: &ComponentRuntime, handles: &[u32]) -> Result<Vec<u32>, String> {
    let now = monotonic_now_ns().unwrap_or(0);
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
                    slot_to_idx.push(i as u32);
                    sqes.push(GuestSqe {
                        opcode: OP_TIMEOUT,
                        arg: dl - now,
                        ..GuestSqe::default()
                    });
                }
            }
            PollableKind::FdReady { cap_handle, mask } => {
                slot_to_idx.push(i as u32);
                sqes.push(GuestSqe {
                    opcode: OP_IO_POLL,
                    flags: mask,
                    handle: cap_handle,
                    ..GuestSqe::default()
                });
            }
        }
    }
    if !ready.is_empty() || sqes.is_empty() {
        return Ok(ready);
    }

    let completed = ring_poll_any(&sqes).map_err(|_| "ring_enter failed during poll".to_owned())?;
    for (slot, _) in completed {
        ready.push(slot_to_idx[slot]);
    }
    Ok(ready)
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
