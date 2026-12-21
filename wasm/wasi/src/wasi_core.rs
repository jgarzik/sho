//! WASI 0.2 core host interfaces: `wasi:cli/*`, `wasi:io/*`, `wasi:clocks/*`,
//! and `wasi:random/*`, layered directly over `sho.ring_enter`.

use crate::component::{ComponentRuntime, DispatchStep};
use crate::host::{
    CLOCK_MONOTONIC_NS, CLOCK_MONOTONIC_RES, CLOCK_REALTIME_NS, CLOCK_REALTIME_RES, CoreVal,
    GuestCqe, GuestSqe, IO_POLL_ERR, IO_POLL_HUP, IO_POLL_IN, IO_POLL_OUT, IO_POLL_RDHUP,
    MAX_IO_CHUNK_BYTES, MAX_RANDOM_BYTES, OP_CANCEL, OP_FS_READ, OP_FS_WRITE, OP_IO_POLL,
    OP_RANDOM_BYTES, OP_TIMEOUT, PROC_INFO_ARGV, PROC_INFO_CWD, PROC_INFO_ENV, clock_read_u64,
    guest_mem_read, guest_mem_write, proc_info_bytes, ring_enter, ring_submit_one,
};
use crate::plan::StringEncoding;
use crate::resources::{HostResource, PollableKind};

pub fn write_retptr(mem_id: Option<u32>, retptr: u32, bytes: &[u8]) -> Result<(), String> {
    let m = mem_id.ok_or_else(|| "missing canonical memory for retptr write".to_owned())?;
    if !guest_mem_write(m, retptr, bytes) {
        return Err("guest memory write fault at retptr".to_owned());
    }
    Ok(())
}

pub fn dispatch_wasi_core(
    rt: &mut ComponentRuntime,
    iface: &str,
    name: &str,
    mem_id: Option<u32>,
    realloc: Option<u32>,
    encoding: StringEncoding,
    args: &[CoreVal],
) -> Result<DispatchStep, String> {
    let a32 = |i: usize| args.get(i).map_or(0u32, |v| v.as_i32() as u32);
    let a64 = |i: usize| args.get(i).map_or(0u64, |v| v.as_i64() as u64);

    match (iface, name) {
        // -- wasi:cli/exit --
        ("wasi:cli/exit", "exit") => {
            let status = a32(0);
            rt.exit_code = Some(if status == 0 { 0 } else { 1 });
            Err("wasi:cli/exit".to_owned())
        }
        ("wasi:cli/exit", "exit-with-code") => {
            rt.exit_code = Some(i32::from(a32(0) as u8));
            Err("wasi:cli/exit-with-code".to_owned())
        }

        // -- wasi:cli/environment --
        ("wasi:cli/environment", "get-arguments") => {
            let m = mem_id.ok_or_else(|| "missing memory for get-arguments".to_owned())?;
            let retptr = a32(0);
            let raw = proc_info_bytes(PROC_INFO_ARGV)
                .map(|(b, _)| b)
                .unwrap_or_default();
            let items = split_nul_strings(&raw);
            Ok(DispatchStep::WriteStringListRetptr {
                mem_id: m,
                realloc,
                retptr,
                encoding,
                items,
            })
        }
        ("wasi:cli/environment", "get-environment") => {
            let m = mem_id.ok_or_else(|| "missing memory for get-environment".to_owned())?;
            let retptr = a32(0);
            let raw = proc_info_bytes(PROC_INFO_ENV)
                .map(|(b, _)| b)
                .unwrap_or_default();
            let pairs = split_nul_strings(&raw)
                .into_iter()
                .map(|entry| match entry.split_once('=') {
                    Some((k, v)) => (k.to_owned(), v.to_owned()),
                    None => (entry, String::new()),
                })
                .collect();
            Ok(DispatchStep::WriteStringPairListRetptr {
                mem_id: m,
                realloc,
                retptr,
                encoding,
                pairs,
            })
        }
        ("wasi:cli/environment", "initial-cwd") => {
            let m = mem_id.ok_or_else(|| "missing memory for initial-cwd".to_owned())?;
            let retptr = a32(0);
            let text = proc_info_bytes(PROC_INFO_CWD)
                .ok()
                .and_then(|(bytes, _)| String::from_utf8(bytes).ok())
                .filter(|s| !s.is_empty());
            Ok(DispatchStep::WriteOptionStringRetptr {
                mem_id: m,
                realloc,
                retptr,
                encoding,
                text,
            })
        }

        // -- wasi:cli/stdin, stdout, stderr --
        ("wasi:cli/stdin", "get-stdin") => {
            let h = rt.resources.insert(HostResource::InputStream {
                cap_handle: rt.stdio_caps[0],
                closed: rt.stdio_caps[0] == 0,
                file_offset: None,
            })?;
            Ok(DispatchStep::Done(vec![CoreVal::I32(h as i32)]))
        }
        ("wasi:cli/stdout", "get-stdout") => {
            let h = rt.resources.insert(HostResource::OutputStream {
                cap_handle: rt.stdio_caps[1],
                closed: rt.stdio_caps[1] == 0,
                file_offset: None,
                append: false,
            })?;
            Ok(DispatchStep::Done(vec![CoreVal::I32(h as i32)]))
        }
        ("wasi:cli/stderr", "get-stderr") => {
            let h = rt.resources.insert(HostResource::OutputStream {
                cap_handle: rt.stdio_caps[2],
                closed: rt.stdio_caps[2] == 0,
                file_offset: None,
                append: false,
            })?;
            Ok(DispatchStep::Done(vec![CoreVal::I32(h as i32)]))
        }

        // -- wasi:clocks/monotonic-clock --
        ("wasi:clocks/monotonic-clock", "now") => {
            let ns = clock_read_u64(CLOCK_MONOTONIC_NS)
                .map_err(|_| "monotonic clock read failed".to_owned())?;
            Ok(DispatchStep::Done(vec![CoreVal::I64(ns as i64)]))
        }
        ("wasi:clocks/monotonic-clock", "resolution") => {
            let ns = clock_read_u64(CLOCK_MONOTONIC_RES).unwrap_or(1);
            Ok(DispatchStep::Done(vec![CoreVal::I64(ns as i64)]))
        }
        ("wasi:clocks/monotonic-clock", "subscribe-instant") => {
            let when = a64(0);
            let h =
                rt.resources
                    .insert(HostResource::Pollable(PollableKind::MonotonicDeadline(
                        when,
                    )))?;
            Ok(DispatchStep::Done(vec![CoreVal::I32(h as i32)]))
        }
        ("wasi:clocks/monotonic-clock", "subscribe-duration") => {
            let dur = a64(0);
            let now = clock_read_u64(CLOCK_MONOTONIC_NS).unwrap_or(0);
            let h =
                rt.resources
                    .insert(HostResource::Pollable(PollableKind::MonotonicDeadline(
                        now.saturating_add(dur),
                    )))?;
            Ok(DispatchStep::Done(vec![CoreVal::I32(h as i32)]))
        }

        // -- wasi:clocks/wall-clock --
        ("wasi:clocks/wall-clock", "now") => {
            let retptr = a32(0);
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
        ("wasi:clocks/wall-clock", "resolution") => {
            let retptr = a32(0);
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
        ("wasi:random/random", "get-random-u64")
        | ("wasi:random/insecure", "get-insecure-random-u64") => {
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
        ("wasi:random/random", "get-random-bytes")
        | ("wasi:random/insecure", "get-insecure-random-bytes") => {
            let m = mem_id.ok_or_else(|| "missing memory for get-random-bytes".to_owned())?;
            let req_len = a64(0);
            if req_len > 16 * 1024 * 1024 {
                return Err(format!(
                    "get-random-bytes length {req_len} exceeds 16 MiB limit"
                ));
            }
            let len = req_len as usize;
            let retptr = a32(1);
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
            Ok(DispatchStep::WriteBytesRetptr {
                mem_id: m,
                realloc,
                retptr,
                bytes: out,
            })
        }
        ("wasi:random/insecure-seed", "insecure-seed") => {
            let retptr = a32(0);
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
        ("wasi:cli/terminal-stdin", "get-terminal-stdin")
        | ("wasi:cli/terminal-stdout", "get-terminal-stdout")
        | ("wasi:cli/terminal-stderr", "get-terminal-stderr") => {
            let retptr = a32(0);
            write_retptr(mem_id, retptr, &[0u8; 8])?;
            Ok(DispatchStep::Done(Vec::new()))
        }
        ("wasi:cli/terminal-input", "[resource-drop]terminal-input")
        | ("wasi:cli/terminal-output", "[resource-drop]terminal-output") => {
            Ok(DispatchStep::Done(Vec::new()))
        }

        // -- wasi:io/error --
        ("wasi:io/error", "[method]error.to-debug-string") => {
            let m = mem_id.ok_or_else(|| "missing memory for to-debug-string".to_owned())?;
            let h = a32(0);
            let retptr = a32(1);
            let msg = match rt.resources.get(h) {
                Some(HostResource::IoError { msg, .. }) => msg.clone(),
                _ => return Err(format!("invalid error handle {h}")),
            };
            Ok(DispatchStep::WriteStringRetptr {
                mem_id: m,
                realloc,
                retptr,
                encoding,
                text: msg,
            })
        }
        ("wasi:io/error", "[resource-drop]error") => {
            let h = a32(0);
            let _ = rt
                .resources
                .drop_matching(h, |r| matches!(r, HostResource::IoError { .. }))?;
            Ok(DispatchStep::Done(Vec::new()))
        }
        ("wasi:io/poll", "[resource-drop]pollable") => {
            let h = a32(0);
            let _ = rt
                .resources
                .drop_matching(h, |r| matches!(r, HostResource::Pollable(_)))?;
            Ok(DispatchStep::Done(Vec::new()))
        }
        ("wasi:io/streams", "[resource-drop]input-stream") => {
            let h = a32(0);
            let _ = rt
                .resources
                .drop_matching(h, |r| matches!(r, HostResource::InputStream { .. }))?;
            Ok(DispatchStep::Done(Vec::new()))
        }
        ("wasi:io/streams", "[resource-drop]output-stream") => {
            let h = a32(0);
            let _ = rt
                .resources
                .drop_matching(h, |r| matches!(r, HostResource::OutputStream { .. }))?;
            Ok(DispatchStep::Done(Vec::new()))
        }

        // -- wasi:io/poll --
        ("wasi:io/poll", "[method]pollable.ready") => {
            let h = a32(0);
            let ready = pollable_is_ready(rt, h)?;
            Ok(DispatchStep::Done(vec![CoreVal::I32(i32::from(ready))]))
        }
        ("wasi:io/poll", "[method]pollable.block") => {
            let h = a32(0);
            let _ = poll_handles(rt, &[h])?;
            Ok(DispatchStep::Done(Vec::new()))
        }
        ("wasi:io/poll", "poll") => {
            let m = mem_id.ok_or_else(|| "missing memory for poll".to_owned())?;
            let list_ptr = a32(0);
            let list_len = a32(1) as usize;
            let retptr = a32(2);
            if list_len == 0 || list_len > 256 {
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
            Ok(DispatchStep::WriteU32ListRetptr {
                mem_id: m,
                realloc,
                retptr,
                items: ready_indices,
            })
        }

        // -- wasi:io/streams --
        ("wasi:io/streams", _) => dispatch_io_streams(rt, name, mem_id, realloc, args),

        _ => Err(format!(
            "unsupported WASI Component interface `{iface}::{name}`"
        )),
    }
}

fn dispatch_io_streams(
    rt: &mut ComponentRuntime,
    name: &str,
    mem_id: Option<u32>,
    realloc: Option<u32>,
    args: &[CoreVal],
) -> Result<DispatchStep, String> {
    let a32 = |i: usize| args.get(i).map_or(0u32, |v| v.as_i32() as u32);
    let a64 = |i: usize| args.get(i).map_or(0u64, |v| v.as_i64() as u64);

    match name {
        "[method]input-stream.read" | "[method]input-stream.blocking-read" => {
            let m = mem_id.ok_or_else(|| "missing memory for input-stream.read".to_owned())?;
            let h = a32(0);
            let max_len = a64(1).min(MAX_IO_CHUNK_BYTES as u64) as usize;
            let retptr = a32(2);
            let is_blocking = name == "[method]input-stream.blocking-read";
            let (cap_handle, closed, file_offset) = match rt.resources.get(h) {
                Some(HostResource::InputStream {
                    cap_handle,
                    closed,
                    file_offset,
                }) => (*cap_handle, *closed, *file_offset),
                _ => return Err(format!("invalid input-stream handle {h}")),
            };
            if closed {
                let mut ret = [0u8; 12];
                ret[0] = 1;
                ret[4] = 1;
                write_retptr(mem_id, retptr, &ret)?;
                return Ok(DispatchStep::Done(Vec::new()));
            }
            if max_len == 0
                || (!is_blocking
                    && file_offset.is_none()
                    && !fd_poll_ready_now(
                        cap_handle,
                        IO_POLL_IN | IO_POLL_HUP | IO_POLL_RDHUP | IO_POLL_ERR,
                    ))
            {
                return Ok(DispatchStep::WriteOkBytesRetptr {
                    mem_id: m,
                    realloc,
                    retptr,
                    bytes: Vec::new(),
                });
            }
            let mut buf = vec![0u8; max_len];
            let cqe = ring_submit_one(GuestSqe {
                opcode: OP_FS_READ,
                flags: 0,
                handle: cap_handle,
                ptr: buf.as_mut_ptr() as u32,
                len: max_len as u32,
                arg: file_offset.unwrap_or(u64::MAX),
                user_data: 0,
            });
            let mut ret = [0u8; 12];
            if cqe.status < 0 {
                let err_h = rt.resources.insert(HostResource::fs_io_error(
                    format!("read error {}", cqe.status),
                    crate::fs::cqe_to_fs_error(cqe),
                ))?;
                ret[0] = 1;
                ret[4] = 0;
                ret[8..12].copy_from_slice(&err_h.to_le_bytes());
                write_retptr(mem_id, retptr, &ret)?;
                Ok(DispatchStep::Done(Vec::new()))
            } else if cqe.status == 0 {
                if let Some(HostResource::InputStream { closed, .. }) = rt.resources.get_mut(h) {
                    *closed = true;
                }
                ret[0] = 1;
                ret[4] = 1;
                write_retptr(mem_id, retptr, &ret)?;
                Ok(DispatchStep::Done(Vec::new()))
            } else {
                let n = cqe.status as usize;
                if let Some(HostResource::InputStream {
                    file_offset: Some(off),
                    ..
                }) = rt.resources.get_mut(h)
                {
                    *off = off.saturating_add(n as u64);
                }
                buf.truncate(n);
                Ok(DispatchStep::WriteOkBytesRetptr {
                    mem_id: m,
                    realloc,
                    retptr,
                    bytes: buf,
                })
            }
        }
        "[method]input-stream.skip" | "[method]input-stream.blocking-skip" => {
            let h = a32(0);
            let max_len = a64(1).min(MAX_IO_CHUNK_BYTES as u64) as usize;
            let retptr = a32(2);
            let is_blocking = name == "[method]input-stream.blocking-skip";
            let (cap_handle, closed, file_offset) = match rt.resources.get(h) {
                Some(HostResource::InputStream {
                    cap_handle,
                    closed,
                    file_offset,
                }) => (*cap_handle, *closed, *file_offset),
                _ => return Err(format!("invalid input-stream handle {h}")),
            };
            let mut ret = [0u8; 16];
            if closed {
                ret[0] = 1;
                ret[8] = 1;
                write_retptr(mem_id, retptr, &ret)?;
                return Ok(DispatchStep::Done(Vec::new()));
            }
            if max_len == 0
                || (!is_blocking
                    && file_offset.is_none()
                    && !fd_poll_ready_now(
                        cap_handle,
                        IO_POLL_IN | IO_POLL_HUP | IO_POLL_RDHUP | IO_POLL_ERR,
                    ))
            {
                write_retptr(mem_id, retptr, &ret)?;
                return Ok(DispatchStep::Done(Vec::new()));
            }
            let mut buf = vec![0u8; max_len];
            let cqe = ring_submit_one(GuestSqe {
                opcode: OP_FS_READ,
                flags: 0,
                handle: cap_handle,
                ptr: buf.as_mut_ptr() as u32,
                len: max_len as u32,
                arg: file_offset.unwrap_or(u64::MAX),
                user_data: 0,
            });
            if cqe.status < 0 {
                let err_h = rt.resources.insert(HostResource::fs_io_error(
                    format!("skip error {}", cqe.status),
                    crate::fs::cqe_to_fs_error(cqe),
                ))?;
                ret[0] = 1;
                ret[8] = 0;
                ret[12..16].copy_from_slice(&err_h.to_le_bytes());
            } else if cqe.status == 0 {
                if let Some(HostResource::InputStream { closed, .. }) = rt.resources.get_mut(h) {
                    *closed = true;
                }
                ret[0] = 1;
                ret[8] = 1;
            } else {
                if let Some(HostResource::InputStream {
                    file_offset: Some(off),
                    ..
                }) = rt.resources.get_mut(h)
                {
                    *off = off.saturating_add(cqe.status as u64);
                }
                ret[0] = 0;
                ret[8..16].copy_from_slice(&(cqe.status as u64).to_le_bytes());
            }
            write_retptr(mem_id, retptr, &ret)?;
            Ok(DispatchStep::Done(Vec::new()))
        }
        "[method]input-stream.subscribe" => {
            let h = a32(0);
            let kind = match rt.resources.get(h) {
                Some(HostResource::InputStream {
                    file_offset: Some(_),
                    ..
                }) => PollableKind::AlwaysReady,
                Some(HostResource::InputStream {
                    cap_handle,
                    closed: false,
                    file_offset: None,
                }) => PollableKind::FdReady {
                    cap_handle: *cap_handle,
                    mask: IO_POLL_IN | IO_POLL_HUP | IO_POLL_RDHUP | IO_POLL_ERR,
                },
                Some(HostResource::InputStream { closed: true, .. }) => PollableKind::AlwaysReady,
                _ => return Err(format!("invalid input-stream handle {h}")),
            };
            let ph = rt.resources.insert(HostResource::Pollable(kind))?;
            Ok(DispatchStep::Done(vec![CoreVal::I32(ph as i32)]))
        }
        "[method]output-stream.check-write" => {
            let h = a32(0);
            let retptr = a32(1);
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
            let h = a32(0);
            let ptr = a32(1);
            let len = a32(2) as usize;
            let retptr = a32(3);
            let (cap_handle, closed, mut file_offset, append) = match rt.resources.get(h) {
                Some(HostResource::OutputStream {
                    cap_handle,
                    closed,
                    file_offset,
                    append,
                }) => (*cap_handle, *closed, *file_offset, *append),
                _ => return Err(format!("invalid output-stream handle {h}")),
            };
            let mut ret = [0u8; 12];
            if closed {
                ret[0] = 1;
                ret[4] = 1;
                write_retptr(mem_id, retptr, &ret)?;
                return Ok(DispatchStep::Done(Vec::new()));
            }
            let mut buf = vec![0u8; len.min(MAX_IO_CHUNK_BYTES)];
            let mut offset = 0usize;
            while offset < len {
                let chunk_len = (len - offset).min(buf.len());
                let Some(guest_ptr) = ptr.checked_add(offset as u32) else {
                    return Err("guest pointer overflow in output-stream.write".to_owned());
                };
                if !guest_mem_read(m, guest_ptr, &mut buf[..chunk_len]) {
                    return Err("guest memory read fault in output-stream.write".to_owned());
                }
                let mut written = 0usize;
                while written < chunk_len {
                    let cqe = ring_submit_one(GuestSqe {
                        opcode: OP_FS_WRITE,
                        flags: 0,
                        handle: cap_handle,
                        ptr: buf[written..].as_ptr() as u32,
                        len: (chunk_len - written) as u32,
                        arg: if append {
                            u64::MAX
                        } else {
                            file_offset.unwrap_or(u64::MAX)
                        },
                        user_data: 0,
                    });
                    if cqe.status < 0 {
                        let err_h = rt.resources.insert(HostResource::fs_io_error(
                            format!("write error {}", cqe.status),
                            crate::fs::cqe_to_fs_error(cqe),
                        ))?;
                        ret[0] = 1;
                        ret[4] = 0;
                        ret[8..12].copy_from_slice(&err_h.to_le_bytes());
                        write_retptr(mem_id, retptr, &ret)?;
                        return Ok(DispatchStep::Done(Vec::new()));
                    }
                    if cqe.status == 0 {
                        if let Some(HostResource::OutputStream { closed, .. }) =
                            rt.resources.get_mut(h)
                        {
                            *closed = true;
                        }
                        ret[0] = 1;
                        ret[4] = 1;
                        write_retptr(mem_id, retptr, &ret)?;
                        return Ok(DispatchStep::Done(Vec::new()));
                    }
                    let n = cqe.status as usize;
                    if let Some(off) = &mut file_offset {
                        *off = off.saturating_add(n as u64);
                    }
                    written += n;
                }
                offset += chunk_len;
            }
            if let Some(HostResource::OutputStream {
                file_offset: slot_off,
                ..
            }) = rt.resources.get_mut(h)
            {
                *slot_off = file_offset;
            }
            write_retptr(mem_id, retptr, &ret)?;
            Ok(DispatchStep::Done(Vec::new()))
        }
        "[method]output-stream.write-zeroes"
        | "[method]output-stream.blocking-write-zeroes-and-flush" => {
            let h = a32(0);
            let mut rem = a64(1);
            let retptr = a32(2);
            let (cap_handle, closed, mut file_offset, append) = match rt.resources.get(h) {
                Some(HostResource::OutputStream {
                    cap_handle,
                    closed,
                    file_offset,
                    append,
                }) => (*cap_handle, *closed, *file_offset, *append),
                _ => return Err(format!("invalid output-stream handle {h}")),
            };
            let mut ret = [0u8; 12];
            if closed {
                ret[0] = 1;
                ret[4] = 1;
                write_retptr(mem_id, retptr, &ret)?;
                return Ok(DispatchStep::Done(Vec::new()));
            }
            let zeros = [0u8; 4096];
            while rem > 0 {
                let chunk = rem.min(zeros.len() as u64) as usize;
                let cqe = ring_submit_one(GuestSqe {
                    opcode: OP_FS_WRITE,
                    flags: 0,
                    handle: cap_handle,
                    ptr: zeros.as_ptr() as u32,
                    len: chunk as u32,
                    arg: if append {
                        u64::MAX
                    } else {
                        file_offset.unwrap_or(u64::MAX)
                    },
                    user_data: 0,
                });
                if cqe.status < 0 {
                    let err_h = rt.resources.insert(HostResource::fs_io_error(
                        format!("write error {}", cqe.status),
                        crate::fs::cqe_to_fs_error(cqe),
                    ))?;
                    ret[0] = 1;
                    ret[4] = 0;
                    ret[8..12].copy_from_slice(&err_h.to_le_bytes());
                    write_retptr(mem_id, retptr, &ret)?;
                    return Ok(DispatchStep::Done(Vec::new()));
                }
                if cqe.status == 0 {
                    if let Some(HostResource::OutputStream { closed, .. }) = rt.resources.get_mut(h)
                    {
                        *closed = true;
                    }
                    ret[0] = 1;
                    ret[4] = 1;
                    write_retptr(mem_id, retptr, &ret)?;
                    return Ok(DispatchStep::Done(Vec::new()));
                }
                let n = cqe.status as u64;
                if let Some(off) = &mut file_offset {
                    *off = off.saturating_add(n);
                }
                rem = rem.saturating_sub(n);
            }
            if let Some(HostResource::OutputStream {
                file_offset: slot_off,
                ..
            }) = rt.resources.get_mut(h)
            {
                *slot_off = file_offset;
            }
            write_retptr(mem_id, retptr, &ret)?;
            Ok(DispatchStep::Done(Vec::new()))
        }
        "[method]output-stream.splice" | "[method]output-stream.blocking-splice" => {
            let out_h = a32(0);
            let in_h = a32(1);
            let max_len = a64(2).min(MAX_IO_CHUNK_BYTES as u64) as usize;
            let retptr = a32(3);
            let is_blocking = name == "[method]output-stream.blocking-splice";
            let (out_cap, out_closed, mut out_off, out_append) = match rt.resources.get(out_h) {
                Some(HostResource::OutputStream {
                    cap_handle,
                    closed,
                    file_offset,
                    append,
                }) => (*cap_handle, *closed, *file_offset, *append),
                _ => return Err(format!("invalid output-stream handle {out_h}")),
            };
            let (in_cap, in_closed, in_off) = match rt.resources.get(in_h) {
                Some(HostResource::InputStream {
                    cap_handle,
                    closed,
                    file_offset,
                }) => (*cap_handle, *closed, *file_offset),
                _ => return Err(format!("invalid input-stream handle {in_h}")),
            };
            let mut ret = [0u8; 16];
            if out_closed || in_closed {
                ret[0] = 1;
                ret[8] = 1;
                write_retptr(mem_id, retptr, &ret)?;
                return Ok(DispatchStep::Done(Vec::new()));
            }
            if max_len == 0
                || (!is_blocking
                    && in_off.is_none()
                    && !fd_poll_ready_now(
                        in_cap,
                        IO_POLL_IN | IO_POLL_HUP | IO_POLL_RDHUP | IO_POLL_ERR,
                    ))
            {
                write_retptr(mem_id, retptr, &ret)?;
                return Ok(DispatchStep::Done(Vec::new()));
            }
            let mut buf = vec![0u8; max_len];
            let rcqe = ring_submit_one(GuestSqe {
                opcode: OP_FS_READ,
                flags: 0,
                handle: in_cap,
                ptr: buf.as_mut_ptr() as u32,
                len: max_len as u32,
                arg: in_off.unwrap_or(u64::MAX),
                user_data: 0,
            });
            if rcqe.status < 0 {
                let err_h = rt.resources.insert(HostResource::fs_io_error(
                    format!("read error {}", rcqe.status),
                    crate::fs::cqe_to_fs_error(rcqe),
                ))?;
                ret[0] = 1;
                ret[8] = 0;
                ret[12..16].copy_from_slice(&err_h.to_le_bytes());
                write_retptr(mem_id, retptr, &ret)?;
                return Ok(DispatchStep::Done(Vec::new()));
            }
            if rcqe.status == 0 {
                if let Some(HostResource::InputStream { closed, .. }) = rt.resources.get_mut(in_h) {
                    *closed = true;
                }
                ret[0] = 1;
                ret[8] = 1;
                write_retptr(mem_id, retptr, &ret)?;
                return Ok(DispatchStep::Done(Vec::new()));
            }
            let nread = rcqe.status as usize;
            if let Some(HostResource::InputStream {
                file_offset: Some(off),
                ..
            }) = rt.resources.get_mut(in_h)
            {
                *off = off.saturating_add(nread as u64);
            }
            let mut written = 0usize;
            while written < nread {
                let wcqe = ring_submit_one(GuestSqe {
                    opcode: OP_FS_WRITE,
                    flags: 0,
                    handle: out_cap,
                    ptr: buf[written..].as_ptr() as u32,
                    len: (nread - written) as u32,
                    arg: if out_append {
                        u64::MAX
                    } else {
                        out_off.unwrap_or(u64::MAX)
                    },
                    user_data: 0,
                });
                if wcqe.status < 0 {
                    let err_h = rt.resources.insert(HostResource::fs_io_error(
                        format!("write error {}", wcqe.status),
                        crate::fs::cqe_to_fs_error(wcqe),
                    ))?;
                    ret[0] = 1;
                    ret[8] = 0;
                    ret[12..16].copy_from_slice(&err_h.to_le_bytes());
                    write_retptr(mem_id, retptr, &ret)?;
                    return Ok(DispatchStep::Done(Vec::new()));
                }
                if wcqe.status == 0 {
                    if let Some(HostResource::OutputStream { closed, .. }) =
                        rt.resources.get_mut(out_h)
                    {
                        *closed = true;
                    }
                    ret[0] = 1;
                    ret[8] = 1;
                    write_retptr(mem_id, retptr, &ret)?;
                    return Ok(DispatchStep::Done(Vec::new()));
                }
                let n = wcqe.status as usize;
                if let Some(off) = &mut out_off {
                    *off = off.saturating_add(n as u64);
                }
                written += n;
            }
            if let Some(HostResource::OutputStream {
                file_offset: slot_off,
                ..
            }) = rt.resources.get_mut(out_h)
            {
                *slot_off = out_off;
            }
            ret[0] = 0;
            ret[8..16].copy_from_slice(&(written as u64).to_le_bytes());
            write_retptr(mem_id, retptr, &ret)?;
            Ok(DispatchStep::Done(Vec::new()))
        }
        "[method]output-stream.flush" | "[method]output-stream.blocking-flush" => {
            let h = a32(0);
            let retptr = a32(1);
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
            let h = a32(0);
            let kind = match rt.resources.get(h) {
                Some(HostResource::OutputStream {
                    file_offset: Some(_),
                    ..
                })
                | Some(HostResource::OutputStream { append: true, .. }) => {
                    PollableKind::AlwaysReady
                }
                Some(HostResource::OutputStream {
                    cap_handle,
                    closed: false,
                    ..
                }) => PollableKind::FdReady {
                    cap_handle: *cap_handle,
                    mask: IO_POLL_OUT | IO_POLL_HUP | IO_POLL_ERR,
                },
                Some(HostResource::OutputStream { closed: true, .. }) => PollableKind::AlwaysReady,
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
    let mut cqes = [GuestCqe::default(); 4];
    let n = ring_enter(&sqes, &mut cqes, 1);
    let mut fd_ready = false;
    let mut got1 = false;
    let mut got2 = false;
    if n > 0 {
        for c in &cqes[..n as usize] {
            if c.user_data == 1 {
                got1 = true;
                fd_ready = c.status >= 0;
            } else if c.user_data == 2 {
                got2 = true;
            }
        }
    }
    if !got1 {
        let _ = ring_submit_one(GuestSqe {
            opcode: OP_CANCEL,
            arg: 1,
            user_data: 99,
            ..GuestSqe::default()
        });
        let mut drain = [GuestCqe::default(); 4];
        let _ = ring_enter(&[], &mut drain, 1);
    }
    if !got2 {
        let _ = ring_submit_one(GuestSqe {
            opcode: OP_CANCEL,
            arg: 2,
            user_data: 98,
            ..GuestSqe::default()
        });
        let mut drain = [GuestCqe::default(); 4];
        let _ = ring_enter(&[], &mut drain, 1);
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

    let mut cqes = vec![GuestCqe::default(); sqes.len()];
    let n = ring_enter(&sqes, &mut cqes, 1);
    if n < 0 {
        return Err("ring_enter failed during poll".to_owned());
    }
    let mut done = vec![false; sqes.len()];
    for c in &cqes[..n as usize] {
        if c.user_data >= 1 && (c.user_data as usize) <= slot_to_idx.len() {
            let s = (c.user_data - 1) as usize;
            if !done[s] {
                done[s] = true;
                ready.push(slot_to_idx[s]);
            }
        }
    }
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
    if !cancels.is_empty() {
        let mut drain = vec![GuestCqe::default(); cancels.len() * 2 + 4];
        let k = ring_enter(&cancels, &mut drain, cancels.len() as u32);
        let mut rem = done.iter().filter(|&&d| !d).count();
        if k > 0 {
            for c in &drain[..k as usize] {
                if c.user_data >= 1 && (c.user_data as usize) <= done.len() {
                    let s = (c.user_data - 1) as usize;
                    if !done[s] {
                        done[s] = true;
                        rem = rem.saturating_sub(1);
                    }
                }
            }
        }
        while rem > 0 {
            let k2 = ring_enter(&[], &mut drain, 1);
            if k2 <= 0 {
                break;
            }
            for c in &drain[..k2 as usize] {
                if c.user_data >= 1 && (c.user_data as usize) <= done.len() {
                    let s = (c.user_data - 1) as usize;
                    if !done[s] {
                        done[s] = true;
                        rem = rem.saturating_sub(1);
                    }
                }
            }
        }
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
