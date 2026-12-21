//! WASI 0.3 (`@0.3*`) native async host interfaces (`wasi:clocks`, `wasi:random`,
//! `wasi:cli`, `wasi:filesystem`, `wasi:sockets`) built over `async_abi`
//! (`stream<T>`, `future<T>`, waitable subtasks) and `sho.ring_enter`.

use crate::async_abi::{
    CallerResultSink, HostErrStyle, HostPollAction, SUBTASK_RETURNED, SUBTASK_STARTED,
    YIELD_TAG_SYNC_SUBTASK_WAIT, pack_subtask_start,
};
use crate::canon::{CanonVal, ResolvedType, read_cabi_string};
use crate::component::{ComponentRuntime, DispatchStep};
use crate::fs::{FS_ERR_ACCESS, FS_ERR_NOT_DIRECTORY, dispatch_wasi_filesystem, get_descriptor};
use crate::host::{
    CLOCK_MONOTONIC_NS, CLOCK_MONOTONIC_RES, CLOCK_REALTIME_NS, CLOCK_REALTIME_RES, CoreVal,
    GuestSqe, IO_POLL_OUT, NET_MSG_ADDR, NET_OPT_REUSEADDR, NET_SOCKOPT_LOCAL_ADDR,
    NET_SOCKOPT_PEER_ADDR, OP_NET_BIND, OP_NET_CONNECT, OP_NET_LISTEN, OP_NET_RECV, OP_NET_SEND,
    OP_TIMEOUT, RING_EIO, clock_read_u64, guest_mem_read, ring_submit_one,
};
use crate::plan::{PlanPrim, StringEncoding};
use crate::resources::{HostResource, TcpState, UdpState};
use crate::sockets::{
    SOCK_ERR_INVALID_ARGUMENT, SOCK_ERR_INVALID_STATE, SOCK_ERR_NOT_SUPPORTED, cqe_to_sock_error,
    create_socket, decode_flat_sockaddr, dispatch_wasi_sockets, get_sockaddr_wasi, get_tcp,
    get_udp, resolve_host_to_wasi_ips, set_sockopt_i32, wire_to_wasi_sockaddr,
};
use crate::wasi_core::{dispatch_wasi_core, write_retptr};

/// Returns `true` when a WIT interface name carries a WASI 0.3 version suffix.
pub fn is_wasi_03_interface(full_iface: &str) -> bool {
    full_iface
        .split_once('@')
        .is_some_and(|(_, ver)| ver.starts_with("0.3"))
}

#[inline]
fn arg_u32(args: &[CoreVal], idx: usize) -> u32 {
    args.get(idx).map_or(0u32, |v| v.as_i32() as u32)
}

#[inline]
fn arg_u64(args: &[CoreVal], idx: usize) -> u64 {
    args.get(idx).map_or(0u64, |v| v.as_i64() as u64)
}

fn finish_async_or_sync(_is_async: bool, step: DispatchStep) -> DispatchStep {
    // Async-lowered result wrapping (writing flat values to retptr and returning
    // `SUBTASK_RETURNED`) is handled uniformly in `LoweredAction::HostCall`.
    step
}

fn write_stream_future_pair(
    mem_id: Option<u32>,
    retptr: u32,
    stream_h: u32,
    future_h: u32,
) -> Result<DispatchStep, String> {
    let mut out = [0u8; 8];
    out[0..4].copy_from_slice(&stream_h.to_le_bytes());
    out[4..8].copy_from_slice(&future_h.to_le_bytes());
    write_retptr(mem_id, retptr, &out)?;
    Ok(DispatchStep::Done(Vec::new()))
}

fn result_unit_enum_type(num_err_cases: usize) -> ResolvedType {
    ResolvedType::Result {
        ok: None,
        err: Some(Box::new(ResolvedType::Enum(num_err_cases))),
    }
}

fn finish_subtask_for_sync_or_async(
    rt: &ComponentRuntime,
    is_async: bool,
    sub_h: u32,
) -> DispatchStep {
    if is_async {
        DispatchStep::AsyncSubtaskStatus(pack_subtask_start(SUBTASK_STARTED, sub_h))
    } else if rt.async_state.is_in_stackful_sub_fiber() {
        DispatchStep::FiberYieldWait {
            tag: YIELD_TAG_SYNC_SUBTASK_WAIT,
            handle: sub_h,
            mem_id: None,
            retptr: 0,
        }
    } else {
        DispatchStep::DriveSyncWait {
            tag: YIELD_TAG_SYNC_SUBTASK_WAIT,
            handle: sub_h,
            caller_lower: None,
            result_ty: None,
            caller_retptr: None,
        }
    }
}

/// Dispatches WASI 0.3 (`@0.3*`) host interface calls (`clocks`, `random`,
/// `cli`, `filesystem`, `sockets`).
#[allow(clippy::too_many_arguments)]
pub fn dispatch_wasi_03(
    rt: &mut ComponentRuntime,
    clean_iface: &str,
    name: &str,
    mem_id: Option<u32>,
    realloc: Option<u32>,
    encoding: StringEncoding,
    is_async: bool,
    args: &[CoreVal],
) -> Result<DispatchStep, String> {
    match clean_iface {
        "wasi:clocks/monotonic-clock" => dispatch_monotonic_clock_03(rt, name, is_async, args),
        "wasi:clocks/system-clock" | "wasi:clocks/wall-clock" => {
            dispatch_system_clock_03(name, mem_id, args)
        }
        "wasi:random/random" | "wasi:random/insecure" | "wasi:random/insecure-seed" => {
            dispatch_wasi_core(rt, clean_iface, name, mem_id, realloc, encoding, args)
        }
        "wasi:cli/environment" => {
            let mapped = if name == "get-initial-cwd" {
                "initial-cwd"
            } else {
                name
            };
            dispatch_wasi_core(rt, clean_iface, mapped, mem_id, realloc, encoding, args)
        }
        "wasi:cli/exit"
        | "wasi:cli/terminal-input"
        | "wasi:cli/terminal-output"
        | "wasi:cli/terminal-stdin"
        | "wasi:cli/terminal-stdout"
        | "wasi:cli/terminal-stderr" => {
            dispatch_wasi_core(rt, clean_iface, name, mem_id, realloc, encoding, args)
        }
        "wasi:cli/stdin" => dispatch_cli_stdin_03(rt, name, mem_id, args),
        "wasi:cli/stdout" => dispatch_cli_out_03(rt, 1, name, mem_id, is_async, args),
        "wasi:cli/stderr" => dispatch_cli_out_03(rt, 2, name, mem_id, is_async, args),
        "wasi:filesystem/preopens" => {
            dispatch_wasi_filesystem(rt, clean_iface, name, mem_id, realloc, encoding, args)
        }
        "wasi:filesystem/types" => {
            dispatch_fs_types_03(rt, name, mem_id, realloc, encoding, is_async, args)
        }
        "wasi:sockets/types" => {
            dispatch_sockets_types_03(rt, name, mem_id, realloc, encoding, is_async, args)
        }
        "wasi:sockets/ip-name-lookup" => {
            dispatch_dns_03(rt, name, mem_id, realloc, encoding, is_async, args)
        }
        other => Err(format!("unsupported WASI 0.3 interface `{other}::{name}`")),
    }
}

// ---------------------------------------------------------------------------
// `wasi:clocks/*@0.3`
// ---------------------------------------------------------------------------

fn dispatch_monotonic_clock_03(
    rt: &mut ComponentRuntime,
    name: &str,
    is_async: bool,
    args: &[CoreVal],
) -> Result<DispatchStep, String> {
    match name {
        "now" => {
            let ns = clock_read_u64(CLOCK_MONOTONIC_NS).unwrap_or(0);
            Ok(DispatchStep::Done(vec![CoreVal::I64(ns as i64)]))
        }
        "get-resolution" | "resolution" => {
            let ns = clock_read_u64(CLOCK_MONOTONIC_RES).unwrap_or(1);
            Ok(DispatchStep::Done(vec![CoreVal::I64(ns as i64)]))
        }
        "wait-for" => {
            let dur_ns = arg_u64(args, 0);
            if is_async {
                if dur_ns == 0 {
                    return Ok(DispatchStep::AsyncSubtaskStatus(SUBTASK_RETURNED));
                }
                let sub_h = rt.async_state.spawn_timer_subtask(dur_ns)?;
                Ok(DispatchStep::AsyncSubtaskStatus(pack_subtask_start(
                    SUBTASK_STARTED,
                    sub_h,
                )))
            } else if dur_ns > 0 {
                if rt.async_state.is_in_stackful_sub_fiber() {
                    let sub_h = rt.async_state.spawn_timer_subtask(dur_ns)?;
                    return Ok(DispatchStep::FiberYieldWait {
                        tag: YIELD_TAG_SYNC_SUBTASK_WAIT,
                        handle: sub_h,
                        mem_id: None,
                        retptr: 0,
                    });
                }
                if !rt.async_state.tasks.is_empty() {
                    let sub_h = rt.async_state.spawn_timer_subtask(dur_ns)?;
                    return Ok(DispatchStep::DriveSyncWait {
                        tag: YIELD_TAG_SYNC_SUBTASK_WAIT,
                        handle: sub_h,
                        caller_lower: None,
                        result_ty: None,
                        caller_retptr: None,
                    });
                }
                let _ = ring_submit_one(GuestSqe {
                    opcode: OP_TIMEOUT,
                    arg: dur_ns,
                    ..GuestSqe::default()
                });
                Ok(DispatchStep::Done(Vec::new()))
            } else {
                Ok(DispatchStep::Done(Vec::new()))
            }
        }
        "wait-until" => {
            let when = arg_u64(args, 0);
            let now = clock_read_u64(CLOCK_MONOTONIC_NS).unwrap_or(0);
            let dur_ns = when.saturating_sub(now);
            if is_async {
                if dur_ns == 0 {
                    return Ok(DispatchStep::AsyncSubtaskStatus(SUBTASK_RETURNED));
                }
                let sub_h = rt.async_state.spawn_timer_subtask(dur_ns)?;
                Ok(DispatchStep::AsyncSubtaskStatus(pack_subtask_start(
                    SUBTASK_STARTED,
                    sub_h,
                )))
            } else if dur_ns > 0 {
                if rt.async_state.is_in_stackful_sub_fiber() {
                    let sub_h = rt.async_state.spawn_timer_subtask(dur_ns)?;
                    return Ok(DispatchStep::FiberYieldWait {
                        tag: YIELD_TAG_SYNC_SUBTASK_WAIT,
                        handle: sub_h,
                        mem_id: None,
                        retptr: 0,
                    });
                }
                if !rt.async_state.tasks.is_empty() {
                    let sub_h = rt.async_state.spawn_timer_subtask(dur_ns)?;
                    return Ok(DispatchStep::DriveSyncWait {
                        tag: YIELD_TAG_SYNC_SUBTASK_WAIT,
                        handle: sub_h,
                        caller_lower: None,
                        result_ty: None,
                        caller_retptr: None,
                    });
                }
                let _ = ring_submit_one(GuestSqe {
                    opcode: OP_TIMEOUT,
                    arg: dur_ns,
                    ..GuestSqe::default()
                });
                Ok(DispatchStep::Done(Vec::new()))
            } else {
                Ok(DispatchStep::Done(Vec::new()))
            }
        }
        _ => Err(format!(
            "unsupported wasi:clocks/monotonic-clock@0.3::{name}"
        )),
    }
}

fn dispatch_system_clock_03(
    name: &str,
    mem_id: Option<u32>,
    args: &[CoreVal],
) -> Result<DispatchStep, String> {
    match name {
        "now" => {
            let ns = clock_read_u64(CLOCK_REALTIME_NS).unwrap_or(0);
            let secs = (ns / 1_000_000_000) as i64;
            let nsecs = (ns % 1_000_000_000) as u32;
            let mut out = [0u8; 16];
            out[0..8].copy_from_slice(&secs.to_le_bytes());
            out[8..12].copy_from_slice(&nsecs.to_le_bytes());
            write_retptr(mem_id, arg_u32(args, 0), &out)?;
            Ok(DispatchStep::Done(Vec::new()))
        }
        "get-resolution" | "resolution" => {
            let ns = clock_read_u64(CLOCK_REALTIME_RES).unwrap_or(1);
            Ok(DispatchStep::Done(vec![CoreVal::I64(ns as i64)]))
        }
        _ => Err(format!("unsupported wasi:clocks/system-clock@0.3::{name}")),
    }
}

// ---------------------------------------------------------------------------
// `wasi:cli/{stdin,stdout,stderr}@0.3`
// ---------------------------------------------------------------------------

fn dispatch_cli_stdin_03(
    rt: &mut ComponentRuntime,
    name: &str,
    mem_id: Option<u32>,
    args: &[CoreVal],
) -> Result<DispatchStep, String> {
    if name != "read-via-stream" {
        return Err(format!("unsupported wasi:cli/stdin@0.3::{name}"));
    }
    let retptr = arg_u32(args, 0);
    let fut_ty = result_unit_enum_type(4);
    let cap = rt.stdio_caps[0];
    let (stream_h, future_h) = if cap == 0 {
        let sh = rt.async_state.stream_from_host_bytes(Vec::new(), true)?;
        let fh = rt
            .async_state
            .future_from_host(Some(fut_ty), Some(Some(CanonVal::Result(Ok(None)))))?;
        (sh, fh)
    } else {
        // Live non-blocking stdin stream backed by OP_IO_POLL + OP_FS_READ.
        let fh = rt.async_state.future_from_host(Some(fut_ty), None)?;
        let sh = rt.async_state.stream_from_host_fd(
            cap,
            None,
            false,
            true,
            Some(fh),
            HostErrStyle::IoError,
        )?;
        (sh, fh)
    };
    write_stream_future_pair(mem_id, retptr, stream_h, future_h)
}

fn dispatch_cli_out_03(
    rt: &mut ComponentRuntime,
    stdio_idx: usize,
    name: &str,
    mem_id: Option<u32>,
    is_async: bool,
    args: &[CoreVal],
) -> Result<DispatchStep, String> {
    if name != "write-via-stream" {
        return Err(format!("unsupported wasi:cli/stdout|stderr@0.3::{name}"));
    }
    let stream_h = arg_u32(args, 0);
    let retptr = arg_u32(args, 1);
    let cap = rt.stdio_caps[stdio_idx];
    let sink = CallerResultSink {
        mem_id,
        realloc_slot: None,
        encoding: StringEncoding::Utf8,
        retptr,
        result_ty: Some(result_unit_enum_type(4)),
    };
    match rt.async_state.attach_fd_write_consumer(
        stream_h,
        cap,
        None,
        false,
        false,
        HostErrStyle::IoError,
        sink,
    )? {
        Ok(Some(sub_h)) => Ok(finish_subtask_for_sync_or_async(rt, is_async, sub_h)),
        Ok(None) => {
            if mem_id.is_some() && retptr != 0 {
                write_retptr(mem_id, retptr, &[0u8, 0])?;
            }
            Ok(DispatchStep::Done(Vec::new()))
        }
        Err(e) => {
            if mem_id.is_some() && retptr != 0 {
                write_retptr(mem_id, retptr, &[1u8, e])?;
            }
            Ok(DispatchStep::Done(Vec::new()))
        }
    }
}

// ---------------------------------------------------------------------------
// `wasi:filesystem/types@0.3`
// ---------------------------------------------------------------------------

#[allow(clippy::too_many_arguments)]
fn dispatch_fs_types_03(
    rt: &mut ComponentRuntime,
    name: &str,
    mem_id: Option<u32>,
    realloc: Option<u32>,
    encoding: StringEncoding,
    is_async: bool,
    args: &[CoreVal],
) -> Result<DispatchStep, String> {
    match name {
        "[method]descriptor.read-via-stream" => {
            let desc_h = arg_u32(args, 0);
            let offset = arg_u64(args, 1);
            let retptr = arg_u32(args, 2);
            let (fd_cap, flags, _) = get_descriptor(rt, desc_h)?;
            let fut_ty = result_unit_enum_type(37);
            let (stream_h, future_h) = if (flags & crate::fs::DFLAG_READ) == 0 {
                let sh = rt.async_state.stream_from_host_bytes(Vec::new(), true)?;
                let fh = rt.async_state.future_from_host(
                    Some(fut_ty),
                    Some(Some(CanonVal::Result(Err(Some(Box::new(CanonVal::Enum(
                        u32::from(FS_ERR_ACCESS),
                    ))))))),
                )?;
                (sh, fh)
            } else {
                // Live incremental file read stream (zero size cap!).
                let fh = rt.async_state.future_from_host(Some(fut_ty), None)?;
                let sh = rt.async_state.stream_from_host_fd(
                    fd_cap,
                    Some(offset),
                    false,
                    false,
                    Some(fh),
                    HostErrStyle::FsError,
                )?;
                (sh, fh)
            };
            write_stream_future_pair(mem_id, retptr, stream_h, future_h)
        }
        "[method]descriptor.write-via-stream" => {
            let desc_h = arg_u32(args, 0);
            let data_h = arg_u32(args, 1);
            let offset = arg_u64(args, 2);
            let retptr = arg_u32(args, 3);
            let (fd_cap, flags, _) = get_descriptor(rt, desc_h)?;
            if (flags & crate::fs::DFLAG_WRITE) == 0 {
                let _ = rt.async_state.stream_drop_readable(data_h);
                write_retptr(mem_id, retptr, &[1u8, FS_ERR_ACCESS])?;
                return Ok(DispatchStep::Done(Vec::new()));
            }
            let sink = CallerResultSink {
                mem_id,
                realloc_slot: realloc,
                encoding,
                retptr,
                result_ty: Some(result_unit_enum_type(37)),
            };
            match rt.async_state.attach_fd_write_consumer(
                data_h,
                fd_cap,
                Some(offset),
                false,
                false,
                HostErrStyle::FsError,
                sink,
            )? {
                Ok(Some(sub_h)) => Ok(finish_subtask_for_sync_or_async(rt, is_async, sub_h)),
                Ok(None) => {
                    write_retptr(mem_id, retptr, &[0u8, 0])?;
                    Ok(DispatchStep::Done(Vec::new()))
                }
                Err(e) => {
                    write_retptr(mem_id, retptr, &[1u8, e])?;
                    Ok(DispatchStep::Done(Vec::new()))
                }
            }
        }
        "[method]descriptor.append-via-stream" => {
            let desc_h = arg_u32(args, 0);
            let data_h = arg_u32(args, 1);
            let retptr = arg_u32(args, 2);
            let (fd_cap, flags, _) = get_descriptor(rt, desc_h)?;
            if (flags & crate::fs::DFLAG_WRITE) == 0 {
                let _ = rt.async_state.stream_drop_readable(data_h);
                write_retptr(mem_id, retptr, &[1u8, FS_ERR_ACCESS])?;
                return Ok(DispatchStep::Done(Vec::new()));
            }
            let sink = CallerResultSink {
                mem_id,
                realloc_slot: realloc,
                encoding,
                retptr,
                result_ty: Some(result_unit_enum_type(37)),
            };
            match rt.async_state.attach_fd_write_consumer(
                data_h,
                fd_cap,
                None,
                true,
                false,
                HostErrStyle::FsError,
                sink,
            )? {
                Ok(Some(sub_h)) => Ok(finish_subtask_for_sync_or_async(rt, is_async, sub_h)),
                Ok(None) => {
                    write_retptr(mem_id, retptr, &[0u8, 0])?;
                    Ok(DispatchStep::Done(Vec::new()))
                }
                Err(e) => {
                    write_retptr(mem_id, retptr, &[1u8, e])?;
                    Ok(DispatchStep::Done(Vec::new()))
                }
            }
        }
        "[method]descriptor.read-directory" => {
            let desc_h = arg_u32(args, 0);
            let retptr = arg_u32(args, 1);
            let (fd_cap, _, is_dir) = get_descriptor(rt, desc_h)?;
            let entry_ty = ResolvedType::Record(vec![
                ResolvedType::Enum(8),
                ResolvedType::Prim(PlanPrim::String),
            ]);
            let fut_ty = result_unit_enum_type(37);
            let (stream_h, future_h) = if !is_dir {
                let sh = rt.async_state.stream_empty_eof(entry_ty)?;
                let fh = rt.async_state.future_from_host(
                    Some(fut_ty),
                    Some(Some(CanonVal::Result(Err(Some(Box::new(CanonVal::Enum(
                        u32::from(FS_ERR_NOT_DIRECTORY),
                    ))))))),
                )?;
                (sh, fh)
            } else {
                // Live incremental directory stream (no entry limit!).
                let fh = rt.async_state.future_from_host(Some(fut_ty), None)?;
                let sh = rt
                    .async_state
                    .stream_from_host_dir(entry_ty, fd_cap, Some(fh))?;
                (sh, fh)
            };
            write_stream_future_pair(mem_id, retptr, stream_h, future_h)
        }
        _ => {
            let step = dispatch_wasi_filesystem(
                rt,
                "wasi:filesystem/types",
                name,
                mem_id,
                realloc,
                encoding,
                args,
            )?;
            Ok(finish_async_or_sync(is_async, step))
        }
    }
}

// ---------------------------------------------------------------------------
// `wasi:sockets/types@0.3` & `wasi:sockets/ip-name-lookup@0.3`
// ---------------------------------------------------------------------------

#[allow(clippy::too_many_arguments)]
fn dispatch_sockets_types_03(
    rt: &mut ComponentRuntime,
    name: &str,
    mem_id: Option<u32>,
    realloc: Option<u32>,
    encoding: StringEncoding,
    is_async: bool,
    args: &[CoreVal],
) -> Result<DispatchStep, String> {
    match name {
        "[static]tcp-socket.create" => {
            create_socket(rt, true, arg_u32(args, 0) as u8, mem_id, arg_u32(args, 1))
        }
        "[static]udp-socket.create" => {
            create_socket(rt, false, arg_u32(args, 0) as u8, mem_id, arg_u32(args, 1))
        }
        "[method]tcp-socket.bind" => {
            let sock_h = arg_u32(args, 0);
            let retptr = arg_u32(args, 13);
            let (cap_handle, family, state) = get_tcp(rt, sock_h)?;
            if state != TcpState::Unbound {
                write_retptr(mem_id, retptr, &[1, SOCK_ERR_INVALID_STATE])?;
                return Ok(DispatchStep::Done(Vec::new()));
            }
            let wire = match decode_flat_sockaddr(args, 1, family) {
                Ok(w) => w,
                Err(e) => {
                    write_retptr(mem_id, retptr, &[1, e])?;
                    return Ok(DispatchStep::Done(Vec::new()));
                }
            };
            let _ = set_sockopt_i32(cap_handle, NET_OPT_REUSEADDR, 1);
            let cqe = ring_submit_one(GuestSqe {
                opcode: OP_NET_BIND,
                handle: cap_handle,
                ptr: wire.as_ptr() as u32,
                len: wire.len() as u32,
                ..GuestSqe::default()
            });
            if cqe.status < 0 {
                write_retptr(mem_id, retptr, &[1, cqe_to_sock_error(cqe)])?;
                return Ok(DispatchStep::Done(Vec::new()));
            }
            if let Some(HostResource::TcpSocket { state: st, .. }) = rt.resources.get_mut(sock_h) {
                *st = TcpState::Bound;
            }
            write_retptr(mem_id, retptr, &[0, 0])?;
            Ok(DispatchStep::Done(Vec::new()))
        }
        "[method]tcp-socket.connect" => {
            let sock_h = arg_u32(args, 0);
            let retptr = arg_u32(args, 13);
            let (cap_handle, family, state) = get_tcp(rt, sock_h)?;
            if !matches!(state, TcpState::Unbound | TcpState::Bound) {
                write_retptr(mem_id, retptr, &[1, SOCK_ERR_INVALID_STATE])?;
                return Ok(finish_async_or_sync(
                    is_async,
                    DispatchStep::Done(Vec::new()),
                ));
            }
            let wire = match decode_flat_sockaddr(args, 1, family) {
                Ok(w) => w,
                Err(e) => {
                    write_retptr(mem_id, retptr, &[1, e])?;
                    return Ok(finish_async_or_sync(
                        is_async,
                        DispatchStep::Done(Vec::new()),
                    ));
                }
            };
            let cqe = ring_submit_one(GuestSqe {
                opcode: OP_NET_CONNECT,
                handle: cap_handle,
                ptr: wire.as_ptr() as u32,
                len: wire.len() as u32,
                ..GuestSqe::default()
            });
            if cqe.status == RING_EIO && cqe.aux == 115 {
                if is_async {
                    // EINPROGRESS: multiplex real kernel OP_IO_POLL(IO_POLL_OUT).
                    let sink = CallerResultSink {
                        mem_id,
                        realloc_slot: realloc,
                        encoding,
                        retptr,
                        result_ty: Some(result_unit_enum_type(21)),
                    };
                    if let Some(HostResource::TcpSocket { state: st, .. }) =
                        rt.resources.get_mut(sock_h)
                    {
                        *st = TcpState::Connected;
                    }
                    let sub_h = rt.async_state.spawn_io_poll_subtask(
                        cap_handle,
                        IO_POLL_OUT,
                        Some(sink),
                        HostPollAction::TcpConnect {
                            sock_cap: cap_handle,
                        },
                    )?;
                    return Ok(DispatchStep::AsyncSubtaskStatus(pack_subtask_start(
                        SUBTASK_STARTED,
                        sub_h,
                    )));
                }
                // Synchronous EINPROGRESS: wait for OP_IO_POLL(IO_POLL_OUT) + SO_ERROR.
                let poll_cqe = ring_submit_one(GuestSqe {
                    opcode: crate::host::OP_IO_POLL,
                    flags: IO_POLL_OUT,
                    handle: cap_handle,
                    ..GuestSqe::default()
                });
                let mut err_buf = [0u8; 4];
                let so_cqe = ring_submit_one(GuestSqe {
                    opcode: crate::host::OP_NET_SOCKOPT,
                    flags: crate::host::NET_SOCKOPT_GET,
                    handle: cap_handle,
                    ptr: err_buf.as_mut_ptr() as u32,
                    len: 4,
                    arg: crate::host::NET_OPT_SO_ERROR,
                    user_data: 0,
                });
                let so_err = if so_cqe.status == crate::host::RING_OK {
                    i32::from_le_bytes(err_buf)
                } else {
                    so_cqe.aux as i32
                };
                if poll_cqe.status >= 0 && so_err == 0 {
                    if let Some(HostResource::TcpSocket { state: st, .. }) =
                        rt.resources.get_mut(sock_h)
                    {
                        *st = TcpState::Connected;
                    }
                    write_retptr(mem_id, retptr, &[0, 0])?;
                } else {
                    let code = crate::sockets::linux_errno_to_sock_error(so_err.max(1) as u32);
                    write_retptr(mem_id, retptr, &[1, code])?;
                }
                return Ok(DispatchStep::Done(Vec::new()));
            }
            if cqe.status < 0 {
                write_retptr(mem_id, retptr, &[1, cqe_to_sock_error(cqe)])?;
            } else {
                if let Some(HostResource::TcpSocket { state: st, .. }) =
                    rt.resources.get_mut(sock_h)
                {
                    *st = TcpState::Connected;
                }
                write_retptr(mem_id, retptr, &[0, 0])?;
            }
            Ok(finish_async_or_sync(
                is_async,
                DispatchStep::Done(Vec::new()),
            ))
        }
        "[method]tcp-socket.listen" => {
            let sock_h = arg_u32(args, 0);
            let retptr = arg_u32(args, 1);
            let (cap_handle, family, state) = get_tcp(rt, sock_h)?;
            if !matches!(state, TcpState::Unbound | TcpState::Bound) {
                write_retptr(
                    mem_id,
                    retptr,
                    &[1, 0, 0, 0, SOCK_ERR_INVALID_STATE, 0, 0, 0],
                )?;
                return Ok(DispatchStep::Done(Vec::new()));
            }
            let cqe = ring_submit_one(GuestSqe {
                opcode: OP_NET_LISTEN,
                handle: cap_handle,
                arg: 128,
                ..GuestSqe::default()
            });
            if cqe.status < 0 {
                write_retptr(
                    mem_id,
                    retptr,
                    &[1, 0, 0, 0, cqe_to_sock_error(cqe), 0, 0, 0],
                )?;
                return Ok(DispatchStep::Done(Vec::new()));
            }
            if let Some(HostResource::TcpSocket { state: st, .. }) = rt.resources.get_mut(sock_h) {
                *st = TcpState::Listening;
            }
            // Return an open live TCP accept stream driven via OP_IO_POLL(IO_POLL_IN).
            let stream_h = rt
                .async_state
                .stream_from_host_tcp_accept(cap_handle, family)?;
            let mut out = [0u8; 8];
            out[0] = 0; // Ok
            out[4..8].copy_from_slice(&stream_h.to_le_bytes());
            write_retptr(mem_id, retptr, &out)?;
            Ok(DispatchStep::Done(Vec::new()))
        }
        "[method]tcp-socket.send" => {
            let sock_h = arg_u32(args, 0);
            let data_h = arg_u32(args, 1);
            let retptr = arg_u32(args, 2);
            let (cap_handle, _, state) = get_tcp(rt, sock_h)?;
            if state != TcpState::Connected {
                let _ = rt.async_state.stream_drop_readable(data_h);
                write_retptr(mem_id, retptr, &[1, SOCK_ERR_INVALID_STATE])?;
                return Ok(DispatchStep::Done(Vec::new()));
            }
            let sink = CallerResultSink {
                mem_id,
                realloc_slot: realloc,
                encoding,
                retptr,
                result_ty: Some(result_unit_enum_type(21)),
            };
            match rt.async_state.attach_fd_write_consumer(
                data_h,
                cap_handle,
                None,
                false,
                true,
                HostErrStyle::SockError,
                sink,
            )? {
                Ok(Some(sub_h)) => Ok(finish_subtask_for_sync_or_async(rt, is_async, sub_h)),
                Ok(None) => {
                    write_retptr(mem_id, retptr, &[0u8, 0])?;
                    Ok(DispatchStep::Done(Vec::new()))
                }
                Err(e) => {
                    write_retptr(mem_id, retptr, &[1u8, e])?;
                    Ok(DispatchStep::Done(Vec::new()))
                }
            }
        }
        "[method]tcp-socket.receive" => {
            let sock_h = arg_u32(args, 0);
            let retptr = arg_u32(args, 1);
            let (cap_handle, _, state) = get_tcp(rt, sock_h)?;
            let fut_ty = result_unit_enum_type(21);
            let (stream_h, future_h) = if state != TcpState::Connected {
                let sh = rt.async_state.stream_from_host_bytes(Vec::new(), true)?;
                let fh = rt.async_state.future_from_host(
                    Some(fut_ty),
                    Some(Some(CanonVal::Result(Err(Some(Box::new(CanonVal::Enum(
                        u32::from(SOCK_ERR_INVALID_STATE),
                    ))))))),
                )?;
                (sh, fh)
            } else {
                // Live non-blocking TCP receive stream across unlimited chunks until EOF.
                let fh = rt.async_state.future_from_host(Some(fut_ty), None)?;
                let sh = rt.async_state.stream_from_host_fd(
                    cap_handle,
                    None,
                    true,
                    true,
                    Some(fh),
                    HostErrStyle::SockError,
                )?;
                (sh, fh)
            };
            write_stream_future_pair(mem_id, retptr, stream_h, future_h)
        }
        "[method]tcp-socket.get-local-address" => {
            let (cap_handle, _, _) = get_tcp(rt, arg_u32(args, 0))?;
            write_sockaddr_result_03(
                mem_id,
                arg_u32(args, 1),
                get_sockaddr_wasi(cap_handle, NET_SOCKOPT_LOCAL_ADDR),
            )
        }
        "[method]tcp-socket.get-remote-address" => {
            let (cap_handle, _, _) = get_tcp(rt, arg_u32(args, 0))?;
            write_sockaddr_result_03(
                mem_id,
                arg_u32(args, 1),
                get_sockaddr_wasi(cap_handle, NET_SOCKOPT_PEER_ADDR),
            )
        }
        "[method]udp-socket.bind" => {
            let sock_h = arg_u32(args, 0);
            let retptr = arg_u32(args, 13);
            let (cap_handle, family, state) = get_udp(rt, sock_h)?;
            if state != UdpState::Unbound {
                write_retptr(mem_id, retptr, &[1, SOCK_ERR_INVALID_STATE])?;
                return Ok(DispatchStep::Done(Vec::new()));
            }
            let wire = match decode_flat_sockaddr(args, 1, family) {
                Ok(w) => w,
                Err(e) => {
                    write_retptr(mem_id, retptr, &[1, e])?;
                    return Ok(DispatchStep::Done(Vec::new()));
                }
            };
            let cqe = ring_submit_one(GuestSqe {
                opcode: OP_NET_BIND,
                handle: cap_handle,
                ptr: wire.as_ptr() as u32,
                len: wire.len() as u32,
                ..GuestSqe::default()
            });
            if cqe.status < 0 {
                write_retptr(mem_id, retptr, &[1, cqe_to_sock_error(cqe)])?;
                return Ok(DispatchStep::Done(Vec::new()));
            }
            if let Some(HostResource::UdpSocket { state: st, .. }) = rt.resources.get_mut(sock_h) {
                *st = UdpState::Bound;
            }
            write_retptr(mem_id, retptr, &[0, 0])?;
            Ok(DispatchStep::Done(Vec::new()))
        }
        "[method]udp-socket.send" => {
            let sock_h = arg_u32(args, 0);
            let data_ptr = arg_u32(args, 1);
            let data_len = arg_u32(args, 2) as usize;
            let has_addr = arg_u32(args, 3) != 0;
            let retptr = arg_u32(args, 16);
            let (cap_handle, family, _) = get_udp(rt, sock_h)?;
            let m = mem_id.ok_or_else(|| "missing memory for udp.send".to_owned())?;
            if data_len > 65_507 {
                write_retptr(mem_id, retptr, &[1, SOCK_ERR_INVALID_ARGUMENT])?;
                return Ok(finish_async_or_sync(
                    is_async,
                    DispatchStep::Done(Vec::new()),
                ));
            }
            let mut payload = vec![0u8; data_len];
            if data_len > 0 && !guest_mem_read(m, data_ptr, &mut payload) {
                return Err("guest memory read fault in udp.send".to_owned());
            }
            let cqe = if has_addr {
                let wire = match decode_flat_sockaddr(args, 4, family) {
                    Ok(w) => w,
                    Err(e) => {
                        write_retptr(mem_id, retptr, &[1, e])?;
                        return Ok(finish_async_or_sync(
                            is_async,
                            DispatchStep::Done(Vec::new()),
                        ));
                    }
                };
                let mut msg = Vec::with_capacity(2 + wire.len() + payload.len());
                msg.extend_from_slice(&(wire.len() as u16).to_le_bytes());
                msg.extend_from_slice(&wire);
                msg.extend_from_slice(&payload);
                ring_submit_one(GuestSqe {
                    opcode: OP_NET_SEND,
                    flags: NET_MSG_ADDR,
                    handle: cap_handle,
                    ptr: msg.as_ptr() as u32,
                    len: msg.len() as u32,
                    ..GuestSqe::default()
                })
            } else {
                ring_submit_one(GuestSqe {
                    opcode: OP_NET_SEND,
                    handle: cap_handle,
                    ptr: payload.as_ptr() as u32,
                    len: payload.len() as u32,
                    ..GuestSqe::default()
                })
            };
            let out = if cqe.status < 0 {
                [1u8, cqe_to_sock_error(cqe)]
            } else {
                [0u8, 0]
            };
            write_retptr(mem_id, retptr, &out)?;
            Ok(finish_async_or_sync(
                is_async,
                DispatchStep::Done(Vec::new()),
            ))
        }
        "[method]udp-socket.receive" => {
            let sock_h = arg_u32(args, 0);
            let retptr = arg_u32(args, 1);
            let (cap_handle, _, _) = get_udp(rt, sock_h)?;
            let m = mem_id.ok_or_else(|| "missing memory for udp.receive".to_owned())?;
            let mut raw = vec![0u8; 65_600];
            let cqe = ring_submit_one(GuestSqe {
                opcode: OP_NET_RECV,
                flags: NET_MSG_ADDR,
                handle: cap_handle,
                ptr: raw.as_mut_ptr() as u32,
                len: raw.len() as u32,
                ..GuestSqe::default()
            });
            if cqe.status < 0 {
                let mut out = [0u8; 44];
                out[0] = 1;
                out[4] = cqe_to_sock_error(cqe);
                write_retptr(mem_id, retptr, &out)?;
                return Ok(finish_async_or_sync(
                    is_async,
                    DispatchStep::Done(Vec::new()),
                ));
            }
            let total = cqe.status as usize;
            if total < 2 {
                let mut out = [0u8; 44];
                out[0] = 1;
                out[4] = SOCK_ERR_NOT_SUPPORTED;
                write_retptr(mem_id, retptr, &out)?;
                return Ok(finish_async_or_sync(
                    is_async,
                    DispatchStep::Done(Vec::new()),
                ));
            }
            let addr_len = u16::from_le_bytes([raw[0], raw[1]]) as usize;
            let payload_start = 2 + addr_len;
            let addr =
                wire_to_wasi_sockaddr(&raw[2..payload_start.min(total)]).unwrap_or([0u8; 32]);
            let data = raw[payload_start.min(total)..total].to_vec();
            let ty = crate::canon::ty_result(
                Some(crate::canon::ResolvedType::Tuple(vec![
                    crate::canon::ty_bytes(),
                    crate::canon::ty_ip_socket_address(),
                ])),
                Some(crate::canon::ResolvedType::Enum(21)),
            );
            let val = crate::canon::CanonVal::Result(Ok(Some(Box::new(
                crate::canon::CanonVal::Tuple(vec![
                    crate::canon::CanonVal::Bytes(data),
                    crate::canon::ip_socket_address_bytes_to_canon(&addr),
                ]),
            ))));
            let step = DispatchStep::lower_canon(m, realloc, encoding, retptr, ty, val);
            Ok(finish_async_or_sync(is_async, step))
        }
        "[method]udp-socket.get-local-address" => {
            let (cap_handle, _, _) = get_udp(rt, arg_u32(args, 0))?;
            write_sockaddr_result_03(
                mem_id,
                arg_u32(args, 1),
                get_sockaddr_wasi(cap_handle, NET_SOCKOPT_LOCAL_ADDR),
            )
        }
        "[method]udp-socket.get-remote-address" => {
            let (cap_handle, _, _) = get_udp(rt, arg_u32(args, 0))?;
            write_sockaddr_result_03(
                mem_id,
                arg_u32(args, 1),
                get_sockaddr_wasi(cap_handle, NET_SOCKOPT_PEER_ADDR),
            )
        }
        "[resource-drop]tcp-socket" => dispatch_wasi_sockets(
            rt,
            "wasi:sockets/tcp",
            "[resource-drop]tcp-socket",
            mem_id,
            realloc,
            encoding,
            args,
        ),
        "[resource-drop]udp-socket" => dispatch_wasi_sockets(
            rt,
            "wasi:sockets/udp",
            "[resource-drop]udp-socket",
            mem_id,
            realloc,
            encoding,
            args,
        ),
        other if other.starts_with("[method]tcp-socket.") => {
            let step = dispatch_wasi_sockets(
                rt,
                "wasi:sockets/tcp",
                other,
                mem_id,
                realloc,
                encoding,
                args,
            )?;
            Ok(finish_async_or_sync(is_async, step))
        }
        other if other.starts_with("[method]udp-socket.") => {
            let step = dispatch_wasi_sockets(
                rt,
                "wasi:sockets/udp",
                other,
                mem_id,
                realloc,
                encoding,
                args,
            )?;
            Ok(finish_async_or_sync(is_async, step))
        }
        _ => Err(format!("unsupported wasi:sockets/types@0.3::{name}")),
    }
}

fn write_sockaddr_result_03(
    mem_id: Option<u32>,
    retptr: u32,
    res: Result<[u8; 32], u8>,
) -> Result<DispatchStep, String> {
    let mut out = [0u8; 36];
    match res {
        Ok(addr) => {
            out[0] = 0;
            out[4..36].copy_from_slice(&addr);
        }
        Err(e) => {
            out[0] = 1;
            out[4] = e;
        }
    }
    write_retptr(mem_id, retptr, &out)?;
    Ok(DispatchStep::Done(Vec::new()))
}

fn dispatch_dns_03(
    _rt: &mut ComponentRuntime,
    name: &str,
    mem_id: Option<u32>,
    realloc: Option<u32>,
    encoding: StringEncoding,
    is_async: bool,
    args: &[CoreVal],
) -> Result<DispatchStep, String> {
    if name != "resolve-addresses" {
        return Err(format!(
            "unsupported wasi:sockets/ip-name-lookup@0.3::{name}"
        ));
    }
    let m = mem_id.ok_or_else(|| "missing memory for resolve-addresses".to_owned())?;
    let host_ptr = arg_u32(args, 0);
    let host_len = arg_u32(args, 1);
    let retptr = arg_u32(args, 2);
    let host = read_cabi_string(m, encoding, host_ptr, host_len)?;
    let (ips, err_opt) = resolve_host_to_wasi_ips(&host);
    if let Some(err) = err_opt {
        let mut out = [0u8; 12];
        out[0] = 1;
        out[4] = err;
        write_retptr(mem_id, retptr, &out)?;
        return Ok(finish_async_or_sync(
            is_async,
            DispatchStep::Done(Vec::new()),
        ));
    }
    let ip_vals: Vec<crate::canon::CanonVal> = ips
        .iter()
        .map(crate::canon::ip_address_bytes_to_canon)
        .collect();
    let ty = crate::canon::ty_result(
        Some(crate::canon::ty_list(crate::canon::ty_ip_address())),
        Some(crate::canon::ResolvedType::Enum(21)),
    );
    let val =
        crate::canon::CanonVal::Result(Ok(Some(Box::new(crate::canon::CanonVal::List(ip_vals)))));
    let step = DispatchStep::lower_canon(m, realloc, encoding, retptr, ty, val);
    Ok(finish_async_or_sync(is_async, step))
}
