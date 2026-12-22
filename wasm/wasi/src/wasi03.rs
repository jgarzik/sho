//! WASI 0.3 (`@0.3*`) native async host interfaces (`wasi:clocks`, `wasi:cli`,
//! `wasi:filesystem`, `wasi:sockets`) built over `async_abi` (`stream<T>`,
//! `future<T>`, waitable subtasks) and `sho.ring_enter`.

use crate::async_abi::{
    CallerResultSink, HostErrStyle, HostPollAction, SUBTASK_RETURNED, SUBTASK_STARTED,
    YIELD_TAG_SYNC_SUBTASK_WAIT, pack_subtask_start,
};
use crate::canon::{CanonVal, ResolvedType};
use crate::component::{ComponentRuntime, DispatchStep};
use crate::fs::{FS_ERR_ACCESS, FS_ERR_NOT_DIRECTORY, get_descriptor};
use crate::host::{
    CoreVal, GuestSqe, IO_POLL_OUT, NET_OPT_REUSEADDR, NET_OPT_SO_ERROR, NET_SOCKOPT_LOCAL_ADDR,
    NET_SOCKOPT_PEER_ADDR, OP_IO_POLL, RING_EIO, ring_submit_one,
};
use crate::host_abi::{HostCallCtx, Wasi03Op};
use crate::ops::clock::{
    monotonic_now_ns, monotonic_res_ns, sleep_ns, split_ns_secs_nsecs, wall_now_ns, wall_res_ns,
};
use crate::ops::net as ops_net;
use crate::plan::{PlanPrim, StringEncoding};
use crate::resources::{HostResource, TcpState, UdpState};
use crate::sockets::{
    SOCK_ERR_INVALID_ARGUMENT, SOCK_ERR_INVALID_STATE, cqe_to_sock_error, create_socket,
    decode_flat_sockaddr, get_sockaddr_wasi, get_tcp, get_udp, resolve_host_to_wasi_ips,
    set_sockopt_i32, wire_to_wasi_sockaddr,
};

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

/// Dispatches pre-resolved WASI 0.3 (`@0.3*`) host operations.
pub fn dispatch_wasi_03(
    rt: &mut ComponentRuntime,
    op: Wasi03Op,
    mut ctx: HostCallCtx<'_>,
) -> Result<DispatchStep, String> {
    match op {
        Wasi03Op::MonotonicNow => {
            let ns = monotonic_now_ns().unwrap_or(0);
            Ok(DispatchStep::Done(vec![CoreVal::I64(ns as i64)]))
        }
        Wasi03Op::MonotonicResolution => {
            let ns = monotonic_res_ns().unwrap_or(1);
            Ok(DispatchStep::Done(vec![CoreVal::I64(ns as i64)]))
        }
        Wasi03Op::MonotonicWaitFor | Wasi03Op::MonotonicWaitUntil => {
            let dur_ns = if op == Wasi03Op::MonotonicWaitFor {
                ctx.args.next_u64()?
            } else {
                let when = ctx.args.next_u64()?;
                when.saturating_sub(monotonic_now_ns().unwrap_or(0))
            };
            if ctx.is_async {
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
                sleep_ns(dur_ns);
                Ok(DispatchStep::Done(Vec::new()))
            } else {
                Ok(DispatchStep::Done(Vec::new()))
            }
        }
        Wasi03Op::SystemClockNow => {
            let retptr = ctx.args.next_u32()?;
            let (secs, nsecs) = split_ns_secs_nsecs(wall_now_ns().unwrap_or(0));
            let mut out = [0u8; 16];
            out[0..8].copy_from_slice(&(secs as i64).to_le_bytes());
            out[8..12].copy_from_slice(&nsecs.to_le_bytes());
            ctx.writer(retptr).done_bytes(&out)
        }
        Wasi03Op::SystemClockResolution => {
            let ns = wall_res_ns().unwrap_or(1);
            Ok(DispatchStep::Done(vec![CoreVal::I64(ns as i64)]))
        }
        Wasi03Op::CliStdinReadViaStream => {
            let retptr = ctx.args.next_u32()?;
            let fut_ty = result_unit_enum_type(4);
            let cap = rt.stdio_caps[0];
            let (stream_h, future_h) = if cap == 0 {
                let sh = rt.async_state.stream_from_host_bytes(Vec::new(), true)?;
                let fh = rt
                    .async_state
                    .future_from_host(Some(fut_ty), Some(Some(CanonVal::Result(Ok(None)))))?;
                (sh, fh)
            } else {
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
            ctx.writer(retptr).u32_pair(stream_h, future_h)
        }
        Wasi03Op::CliStdoutWriteViaStream | Wasi03Op::CliStderrWriteViaStream => {
            let stdio_idx = if op == Wasi03Op::CliStdoutWriteViaStream {
                1
            } else {
                2
            };
            let stream_h = ctx.args.next_u32()?;
            let retptr = ctx.args.next_u32()?;
            let cap = rt.stdio_caps[stdio_idx];
            let sink = CallerResultSink {
                mem_id: ctx.mem_id,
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
                Ok(Some(sub_h)) => Ok(finish_subtask_for_sync_or_async(rt, ctx.is_async, sub_h)),
                Ok(None) => {
                    if ctx.mem_id.is_some() && retptr != 0 {
                        ctx.writer(retptr).res_unit(Ok(()))
                    } else {
                        Ok(DispatchStep::Done(Vec::new()))
                    }
                }
                Err(e) => {
                    if ctx.mem_id.is_some() && retptr != 0 {
                        ctx.writer(retptr).res_unit(Err(e))
                    } else {
                        Ok(DispatchStep::Done(Vec::new()))
                    }
                }
            }
        }
        Wasi03Op::FsReadViaStream => {
            let desc_h = ctx.args.next_u32()?;
            let offset = ctx.args.next_u64()?;
            let retptr = ctx.args.next_u32()?;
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
            ctx.writer(retptr).u32_pair(stream_h, future_h)
        }
        Wasi03Op::FsWriteViaStream => {
            let desc_h = ctx.args.next_u32()?;
            let data_h = ctx.args.next_u32()?;
            let offset = ctx.args.next_u64()?;
            let retptr = ctx.args.next_u32()?;
            let (fd_cap, flags, _) = get_descriptor(rt, desc_h)?;
            if (flags & crate::fs::DFLAG_WRITE) == 0 {
                let _ = rt.async_state.stream_drop_readable(data_h);
                return ctx.writer(retptr).res_unit(Err(FS_ERR_ACCESS));
            }
            let sink = CallerResultSink {
                mem_id: ctx.mem_id,
                realloc_slot: ctx.realloc,
                encoding: ctx.encoding,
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
                Ok(Some(sub_h)) => Ok(finish_subtask_for_sync_or_async(rt, ctx.is_async, sub_h)),
                Ok(None) => ctx.writer(retptr).res_unit(Ok(())),
                Err(e) => ctx.writer(retptr).res_unit(Err(e)),
            }
        }
        Wasi03Op::FsAppendViaStream => {
            let desc_h = ctx.args.next_u32()?;
            let data_h = ctx.args.next_u32()?;
            let retptr = ctx.args.next_u32()?;
            let (fd_cap, flags, _) = get_descriptor(rt, desc_h)?;
            if (flags & crate::fs::DFLAG_WRITE) == 0 {
                let _ = rt.async_state.stream_drop_readable(data_h);
                return ctx.writer(retptr).res_unit(Err(FS_ERR_ACCESS));
            }
            let sink = CallerResultSink {
                mem_id: ctx.mem_id,
                realloc_slot: ctx.realloc,
                encoding: ctx.encoding,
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
                Ok(Some(sub_h)) => Ok(finish_subtask_for_sync_or_async(rt, ctx.is_async, sub_h)),
                Ok(None) => ctx.writer(retptr).res_unit(Ok(())),
                Err(e) => ctx.writer(retptr).res_unit(Err(e)),
            }
        }
        Wasi03Op::FsReadDirectory => {
            let desc_h = ctx.args.next_u32()?;
            let retptr = ctx.args.next_u32()?;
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
                let fh = rt.async_state.future_from_host(Some(fut_ty), None)?;
                let sh = rt
                    .async_state
                    .stream_from_host_dir(entry_ty, fd_cap, Some(fh))?;
                (sh, fh)
            };
            ctx.writer(retptr).u32_pair(stream_h, future_h)
        }
        Wasi03Op::TcpCreate => create_socket(
            rt,
            true,
            ctx.args.next_u8()?,
            ctx.mem_id,
            ctx.args.next_u32()?,
        ),
        Wasi03Op::UdpCreate => create_socket(
            rt,
            false,
            ctx.args.next_u8()?,
            ctx.mem_id,
            ctx.args.next_u32()?,
        ),
        Wasi03Op::TcpBind => {
            let sock_h = ctx.args.u32_at(0)?;
            let retptr = ctx.args.u32_at(13)?;
            let (cap_handle, family, state) = get_tcp(rt, sock_h)?;
            if state != TcpState::Unbound {
                return ctx.writer(retptr).res_unit(Err(SOCK_ERR_INVALID_STATE));
            }
            let wire = match decode_flat_sockaddr(ctx.args.as_slice(), 1, family) {
                Ok(w) => w,
                Err(e) => return ctx.writer(retptr).res_unit(Err(e)),
            };
            let _ = set_sockopt_i32(cap_handle, NET_OPT_REUSEADDR, 1);
            if let Err(cqe) = ops_net::socket_bind(cap_handle, &wire) {
                return ctx.writer(retptr).res_unit(Err(cqe_to_sock_error(cqe)));
            }
            if let Some(HostResource::TcpSocket { state: st, .. }) = rt.resources.get_mut(sock_h) {
                *st = TcpState::Bound;
            }
            ctx.writer(retptr).res_unit(Ok(()))
        }
        Wasi03Op::TcpConnect => {
            let sock_h = ctx.args.u32_at(0)?;
            let retptr = ctx.args.u32_at(13)?;
            let (cap_handle, family, state) = get_tcp(rt, sock_h)?;
            if !matches!(state, TcpState::Unbound | TcpState::Bound) {
                return ctx.writer(retptr).res_unit(Err(SOCK_ERR_INVALID_STATE));
            }
            let wire = match decode_flat_sockaddr(ctx.args.as_slice(), 1, family) {
                Ok(w) => w,
                Err(e) => return ctx.writer(retptr).res_unit(Err(e)),
            };
            match ops_net::socket_connect(cap_handle, &wire) {
                Err(cqe) if cqe.status == RING_EIO && cqe.aux == 115 => {
                    if ctx.is_async {
                        let sink = CallerResultSink {
                            mem_id: ctx.mem_id,
                            realloc_slot: ctx.realloc,
                            encoding: ctx.encoding,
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
                    let poll_cqe = ring_submit_one(GuestSqe {
                        opcode: OP_IO_POLL,
                        flags: IO_POLL_OUT,
                        handle: cap_handle,
                        ..GuestSqe::default()
                    });
                    let so_err = match ops_net::socket_get_opt_i32(cap_handle, NET_OPT_SO_ERROR) {
                        Ok(v) => v,
                        Err(e) => e.aux as i32,
                    };
                    if poll_cqe.status >= 0 && so_err == 0 {
                        if let Some(HostResource::TcpSocket { state: st, .. }) =
                            rt.resources.get_mut(sock_h)
                        {
                            *st = TcpState::Connected;
                        }
                        ctx.writer(retptr).res_unit(Ok(()))
                    } else {
                        let code = crate::sockets::linux_errno_to_sock_error(so_err.max(1) as u32);
                        ctx.writer(retptr).res_unit(Err(code))
                    }
                }
                Err(cqe) => ctx.writer(retptr).res_unit(Err(cqe_to_sock_error(cqe))),
                Ok(()) => {
                    if let Some(HostResource::TcpSocket { state: st, .. }) =
                        rt.resources.get_mut(sock_h)
                    {
                        *st = TcpState::Connected;
                    }
                    ctx.writer(retptr).res_unit(Ok(()))
                }
            }
        }
        Wasi03Op::TcpListen => {
            let sock_h = ctx.args.next_u32()?;
            let retptr = ctx.args.next_u32()?;
            let (cap_handle, family, state) = get_tcp(rt, sock_h)?;
            if !matches!(state, TcpState::Unbound | TcpState::Bound) {
                return ctx.writer(retptr).err_u32(SOCK_ERR_INVALID_STATE);
            }
            if let Err(cqe) = ops_net::socket_listen(cap_handle, 128) {
                return ctx.writer(retptr).err_u32(cqe_to_sock_error(cqe));
            }
            if let Some(HostResource::TcpSocket { state: st, .. }) = rt.resources.get_mut(sock_h) {
                *st = TcpState::Listening;
            }
            let stream_h = rt
                .async_state
                .stream_from_host_tcp_accept(cap_handle, family)?;
            ctx.writer(retptr).ok_u32(stream_h)
        }
        Wasi03Op::TcpSend => {
            let sock_h = ctx.args.next_u32()?;
            let data_h = ctx.args.next_u32()?;
            let retptr = ctx.args.next_u32()?;
            let (cap_handle, _, state) = get_tcp(rt, sock_h)?;
            if state != TcpState::Connected {
                let _ = rt.async_state.stream_drop_readable(data_h);
                return ctx.writer(retptr).res_unit(Err(SOCK_ERR_INVALID_STATE));
            }
            let sink = CallerResultSink {
                mem_id: ctx.mem_id,
                realloc_slot: ctx.realloc,
                encoding: ctx.encoding,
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
                Ok(Some(sub_h)) => Ok(finish_subtask_for_sync_or_async(rt, ctx.is_async, sub_h)),
                Ok(None) => ctx.writer(retptr).res_unit(Ok(())),
                Err(e) => ctx.writer(retptr).res_unit(Err(e)),
            }
        }
        Wasi03Op::TcpReceive => {
            let sock_h = ctx.args.next_u32()?;
            let retptr = ctx.args.next_u32()?;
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
            ctx.writer(retptr).u32_pair(stream_h, future_h)
        }
        Wasi03Op::TcpGetLocalAddress => {
            let (cap_handle, _, _) = get_tcp(rt, ctx.args.next_u32()?)?;
            {
                let retptr = ctx.args.next_u32()?;
                ctx.writer(retptr)
            }
            .sockaddr_res(get_sockaddr_wasi(cap_handle, NET_SOCKOPT_LOCAL_ADDR))
        }
        Wasi03Op::TcpGetRemoteAddress => {
            let (cap_handle, _, _) = get_tcp(rt, ctx.args.next_u32()?)?;
            {
                let retptr = ctx.args.next_u32()?;
                ctx.writer(retptr)
            }
            .sockaddr_res(get_sockaddr_wasi(cap_handle, NET_SOCKOPT_PEER_ADDR))
        }
        Wasi03Op::UdpBind => {
            let sock_h = ctx.args.u32_at(0)?;
            let retptr = ctx.args.u32_at(13)?;
            let (cap_handle, family, state) = get_udp(rt, sock_h)?;
            if state != UdpState::Unbound {
                return ctx.writer(retptr).res_unit(Err(SOCK_ERR_INVALID_STATE));
            }
            let wire = match decode_flat_sockaddr(ctx.args.as_slice(), 1, family) {
                Ok(w) => w,
                Err(e) => return ctx.writer(retptr).res_unit(Err(e)),
            };
            if let Err(cqe) = ops_net::socket_bind(cap_handle, &wire) {
                return ctx.writer(retptr).res_unit(Err(cqe_to_sock_error(cqe)));
            }
            if let Some(HostResource::UdpSocket { state: st, .. }) = rt.resources.get_mut(sock_h) {
                *st = UdpState::Bound;
            }
            ctx.writer(retptr).res_unit(Ok(()))
        }
        Wasi03Op::UdpSend => {
            let sock_h = ctx.args.u32_at(0)?;
            let data_ptr = ctx.args.u32_at(1)?;
            let data_len = ctx.args.u32_at(2)? as usize;
            let has_addr = ctx.args.u32_at(3)? != 0;
            let retptr = ctx.args.u32_at(16)?;
            let (cap_handle, family, _) = get_udp(rt, sock_h)?;
            if data_len > 65_507 {
                return ctx.writer(retptr).res_unit(Err(SOCK_ERR_INVALID_ARGUMENT));
            }
            let payload = ctx.read_bytes(data_ptr, data_len, "udp.send")?;
            let send_res = if has_addr {
                let wire = match decode_flat_sockaddr(ctx.args.as_slice(), 4, family) {
                    Ok(w) => w,
                    Err(e) => return ctx.writer(retptr).res_unit(Err(e)),
                };
                ops_net::socket_sendto(cap_handle, &wire, &payload, 0)
            } else {
                ops_net::socket_send(cap_handle, &payload, 0)
            };
            ctx.writer(retptr)
                .res_unit(send_res.map(|_| ()).map_err(cqe_to_sock_error))
        }
        Wasi03Op::UdpReceive => {
            let sock_h = ctx.args.next_u32()?;
            let retptr = ctx.args.next_u32()?;
            let (cap_handle, _, _) = get_udp(rt, sock_h)?;
            let mut addr_buf = [0u8; 32];
            let mut data_buf = vec![0u8; 65_507];
            let (data_len, addr_len) =
                match ops_net::socket_recvfrom(cap_handle, &mut addr_buf, &mut data_buf, 0) {
                    Ok(lens) => lens,
                    Err(cqe) => {
                        let mut out = [0u8; 44];
                        out[0] = 1;
                        out[4] = cqe_to_sock_error(cqe);
                        return ctx.writer(retptr).done_bytes(&out);
                    }
                };
            let addr = wire_to_wasi_sockaddr(&addr_buf[..addr_len]).unwrap_or([0u8; 32]);
            data_buf.truncate(data_len);
            let ty = crate::canon::ty_result(
                Some(ResolvedType::Tuple(vec![
                    crate::canon::ty_bytes(),
                    crate::canon::ty_ip_socket_address(),
                ])),
                Some(ResolvedType::Enum(21)),
            );
            let val = CanonVal::Result(Ok(Some(Box::new(CanonVal::Tuple(vec![
                CanonVal::Bytes(data_buf),
                crate::canon::ip_socket_address_bytes_to_canon(&addr),
            ])))));
            ctx.lower_canon(retptr, ty, val, "udp.receive")
        }
        Wasi03Op::UdpGetLocalAddress => {
            let (cap_handle, _, _) = get_udp(rt, ctx.args.next_u32()?)?;
            {
                let retptr = ctx.args.next_u32()?;
                ctx.writer(retptr)
            }
            .sockaddr_res(get_sockaddr_wasi(cap_handle, NET_SOCKOPT_LOCAL_ADDR))
        }
        Wasi03Op::UdpGetRemoteAddress => {
            let (cap_handle, _, _) = get_udp(rt, ctx.args.next_u32()?)?;
            {
                let retptr = ctx.args.next_u32()?;
                ctx.writer(retptr)
            }
            .sockaddr_res(get_sockaddr_wasi(cap_handle, NET_SOCKOPT_PEER_ADDR))
        }
        Wasi03Op::DnsResolveAddresses => {
            let host_ptr = ctx.args.next_u32()?;
            let host_len = ctx.args.next_u32()?;
            let retptr = ctx.args.next_u32()?;
            let host = ctx.read_string(host_ptr, host_len, "resolve-addresses")?;
            let (ips, err_opt) = resolve_host_to_wasi_ips(&host);
            if let Some(err) = err_opt {
                let mut out = [0u8; 12];
                out[0] = 1;
                out[4] = err;
                return ctx.writer(retptr).done_bytes(&out);
            }
            let ip_vals: Vec<CanonVal> = ips
                .iter()
                .map(crate::canon::ip_address_bytes_to_canon)
                .collect();
            let ty = crate::canon::ty_result(
                Some(crate::canon::ty_list(crate::canon::ty_ip_address())),
                Some(ResolvedType::Enum(21)),
            );
            let val = CanonVal::Result(Ok(Some(Box::new(CanonVal::List(ip_vals)))));
            ctx.lower_canon(retptr, ty, val, "resolve-addresses")
        }
    }
}
