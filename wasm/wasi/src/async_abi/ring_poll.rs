//! `sho.ring_enter` async polling, CQE dispatch, and cancellation.

use crate::canon::CanonVal;
use crate::host::{
    GuestCqe, GuestSqe, IO_POLL_HUP, IO_POLL_IN, IO_POLL_RDHUP, OP_CANCEL, OP_IO_POLL,
    OP_NET_ACCEPT, RING_OK, guest_mem_write, ring_enter, ring_submit_one,
};
use crate::resources::{HostResource, ResourceTable, TcpState};

use super::host_streams::try_read_live_fd;
use super::{
    AsyncState, DeferredLowerResult, EVENT_STREAM_READ, HostPollAction, HostStreamSource,
    PendingRingOp, RETURN_COMPLETED, RETURN_DROPPED, STREAM_COPY_CHUNK, SUBTASK_RETURNED,
    WaitEvent, pack_stream_result,
};

impl AsyncState {
    pub(super) fn arm_stream_io_poll(
        &mut self,
        pair_id: u32,
        fd_cap: u32,
        flags: u16,
        op: PendingRingOp,
    ) -> Result<(), String> {
        let ud = self.alloc_ring_ud();
        let sqe = GuestSqe {
            opcode: OP_IO_POLL,
            flags,
            handle: fd_cap,
            user_data: ud,
            ..GuestSqe::default()
        };
        let mut cqes = [GuestCqe::default(); 8];
        let n = ring_enter(&[sqe], &mut cqes, 0);
        if n < 0 {
            return Err(format!("stream OP_IO_POLL failed ({n})"));
        }
        if let Some(pair) = self.streams.get_mut(&pair_id) {
            pair.poll_ring_ud = Some(ud);
        }
        self.pending_ring_ops.insert(ud, op);
        for cqe in &cqes[..(n as usize).min(cqes.len())] {
            crate::host::stash_async_cqe(*cqe);
        }
        Ok(())
    }

    pub(super) fn cancel_ring_op(&mut self, ud: u64) {
        self.pending_ring_ops.remove(&ud);
        let _ = ring_submit_one(GuestSqe {
            opcode: OP_CANCEL,
            arg: ud,
            ..GuestSqe::default()
        });
    }

    // -----------------------------------------------------------------------
    // Kernel `sho.ring_enter` polling & completion dispatch
    // -----------------------------------------------------------------------

    /// Polls or blocks on `sho.ring_enter` for pending host async operations.
    pub fn poll_ring(
        &mut self,
        block: bool,
        resources: &mut ResourceTable,
    ) -> Result<bool, String> {
        let stashed = crate::host::drain_stashed_cqes();
        if !stashed.is_empty() {
            for cqe in stashed {
                self.process_ring_cqe(cqe, Some(resources))?;
            }
            return Ok(true);
        }
        if self.pending_ring_ops.is_empty() {
            return Ok(false);
        }
        let mut cqes = [GuestCqe::default(); 32];
        let min_complete = u32::from(block);
        let n = ring_enter(&[], &mut cqes, min_complete);
        if n < 0 {
            return Err(format!("async ring_enter failed ({n})"));
        }
        let count = (n as usize).min(cqes.len());
        for cqe in &cqes[..count] {
            self.process_ring_cqe(*cqe, Some(resources))?;
        }
        Ok(count > 0)
    }

    pub fn process_ring_cqe(
        &mut self,
        cqe: GuestCqe,
        resources: Option<&mut ResourceTable>,
    ) -> Result<(), String> {
        self.orphaned_dns_bufs.remove(&cqe.user_data);
        let Some(op) = self.pending_ring_ops.remove(&cqe.user_data) else {
            return Ok(());
        };
        match op {
            PendingRingOp::SubtaskTimeout { subtask_handle } => {
                if let Some(sub) = self.subtasks.get_mut(&subtask_handle) {
                    sub.ring_user_data = None;
                }
                self.transition_subtask(subtask_handle, SUBTASK_RETURNED);
            }
            PendingRingOp::SubtaskIoPoll {
                subtask_handle,
                on_ready,
            } => {
                let result_val = match on_ready {
                    HostPollAction::TcpConnect { sock_cap } => {
                        let mut err_buf = [0u8; 4];
                        let so_cqe = ring_submit_one(GuestSqe {
                            opcode: crate::host::OP_NET_SOCKOPT,
                            flags: crate::host::NET_SOCKOPT_GET,
                            handle: sock_cap,
                            ptr: err_buf.as_mut_ptr() as u32,
                            len: 4,
                            arg: crate::host::NET_OPT_SO_ERROR,
                            user_data: 0,
                        });
                        let so_err = if so_cqe.status == RING_OK {
                            i32::from_le_bytes(err_buf)
                        } else {
                            so_cqe.aux as i32
                        };
                        if so_err == 0 && cqe.status >= 0 {
                            CanonVal::Result(Ok(None))
                        } else {
                            let code =
                                crate::sockets::linux_errno_to_sock_error(so_err.max(1) as u32);
                            CanonVal::Result(Err(Some(Box::new(CanonVal::Enum(u32::from(code))))))
                        }
                    }
                };
                let sink = self.subtasks.get_mut(&subtask_handle).and_then(|s| {
                    s.ring_user_data = None;
                    s.host_result = Some(result_val.clone());
                    s.caller_sink.clone()
                });
                if let Some(s) = sink {
                    self.deferred_lowers.push_back(DeferredLowerResult {
                        sink: s,
                        val: result_val,
                    });
                }
                self.transition_subtask(subtask_handle, SUBTASK_RETURNED);
            }
            PendingRingOp::HttpListenerPoll { .. } => {
                self.http_listener_ready = true;
            }
            PendingRingOp::StreamFdReadable { pair_id } => {
                let mut wake_reader: Option<(Option<u32>, WaitEvent)> = None;
                let mut resolve_fut: Option<(u32, CanonVal)> = None;
                let mut rearm: Option<(u32, u16)> = None;
                if let Some(pair) = self.streams.get_mut(&pair_id) {
                    pair.poll_ring_ud = None;
                    if let (
                        Some(reader),
                        Some(HostStreamSource::FdRead {
                            fd_cap,
                            offset,
                            is_socket,
                            is_stream_fd,
                            done_future,
                            err_style,
                            eof,
                        }),
                    ) = (pair.pending_read.take(), &mut pair.host_source)
                    {
                        if reader.len == 0 {
                            wake_reader = Some((
                                pair.read_ws,
                                WaitEvent {
                                    code: EVENT_STREAM_READ,
                                    handle: pair.readable_h,
                                    payload: pack_stream_result(RETURN_COMPLETED, 0),
                                },
                            ));
                        } else {
                            let want = (reader.len as usize).min(STREAM_COPY_CHUNK);
                            match try_read_live_fd(
                                *fd_cap,
                                offset,
                                *is_socket,
                                *is_stream_fd,
                                *err_style,
                                want,
                            ) {
                                Ok(Some(data)) if !data.is_empty() => {
                                    let mem = reader.mem_id.ok_or_else(|| {
                                        "stream.read requires memory option".to_owned()
                                    })?;
                                    if !guest_mem_write(mem, reader.ptr, &data) {
                                        return Err(
                                            "guest memory write fault in async stream.read"
                                                .to_owned(),
                                        );
                                    }
                                    wake_reader = Some((
                                        pair.read_ws,
                                        WaitEvent {
                                            code: EVENT_STREAM_READ,
                                            handle: pair.readable_h,
                                            payload: pack_stream_result(
                                                RETURN_COMPLETED,
                                                data.len() as u32,
                                            ),
                                        },
                                    ));
                                }
                                Ok(Some(_)) => {
                                    *eof = true;
                                    pair.writable_dropped = true;
                                    if let Some(fh) = done_future.take() {
                                        resolve_fut = Some((fh, CanonVal::Result(Ok(None))));
                                    }
                                    wake_reader = Some((
                                        pair.read_ws,
                                        WaitEvent {
                                            code: EVENT_STREAM_READ,
                                            handle: pair.readable_h,
                                            payload: pack_stream_result(RETURN_DROPPED, 0),
                                        },
                                    ));
                                }
                                Err(code) => {
                                    *eof = true;
                                    pair.writable_dropped = true;
                                    if let Some(fh) = done_future.take() {
                                        resolve_fut = Some((
                                            fh,
                                            CanonVal::Result(Err(Some(Box::new(CanonVal::Enum(
                                                u32::from(code),
                                            ))))),
                                        ));
                                    }
                                    wake_reader = Some((
                                        pair.read_ws,
                                        WaitEvent {
                                            code: EVENT_STREAM_READ,
                                            handle: pair.readable_h,
                                            payload: pack_stream_result(RETURN_DROPPED, 0),
                                        },
                                    ));
                                }
                                Ok(None) => {
                                    pair.pending_read = Some(reader);
                                    rearm =
                                        Some((*fd_cap, IO_POLL_IN | IO_POLL_HUP | IO_POLL_RDHUP));
                                }
                            }
                        }
                    }
                }
                if let Some((fh, val)) = resolve_fut {
                    let _ = self.resolve_host_future(fh, Some(val));
                }
                if let Some((ws, ev)) = wake_reader {
                    self.emit_waitable_event(ws, ev);
                }
                if let Some((cap, flags)) = rearm {
                    self.arm_stream_io_poll(
                        pair_id,
                        cap,
                        flags,
                        PendingRingOp::StreamFdReadable { pair_id },
                    )?;
                }
            }
            PendingRingOp::StreamTcpAccept { pair_id } => {
                let Some(res_tbl) = resources else {
                    self.pending_ring_ops
                        .insert(cqe.user_data, PendingRingOp::StreamTcpAccept { pair_id });
                    crate::host::stash_async_cqe(cqe);
                    return Ok(());
                };
                let mut wake_reader: Option<(Option<u32>, WaitEvent)> = None;
                let mut rearm: Option<u32> = None;
                if let Some(pair) = self.streams.get_mut(&pair_id) {
                    pair.poll_ring_ud = None;
                    if let (
                        Some(reader),
                        Some(HostStreamSource::TcpAccept {
                            listener_cap,
                            family,
                            eof,
                        }),
                    ) = (pair.pending_read.take(), &mut pair.host_source)
                    {
                        if reader.len == 0 {
                            wake_reader = Some((
                                pair.read_ws,
                                WaitEvent {
                                    code: EVENT_STREAM_READ,
                                    handle: pair.readable_h,
                                    payload: pack_stream_result(RETURN_COMPLETED, 0),
                                },
                            ));
                        } else {
                            let acqe = ring_submit_one(GuestSqe {
                                opcode: OP_NET_ACCEPT,
                                handle: *listener_cap,
                                ..GuestSqe::default()
                            });
                            if acqe.status >= 0 {
                                let peer_h = res_tbl.insert(HostResource::TcpSocket {
                                    cap_handle: acqe.aux,
                                    family: *family,
                                    state: TcpState::Connected,
                                    backlog: 128,
                                })?;
                                let mem = reader.mem_id.ok_or_else(|| {
                                    "stream.read requires memory option".to_owned()
                                })?;
                                if !guest_mem_write(mem, reader.ptr, &peer_h.to_le_bytes()) {
                                    return Err(
                                        "guest memory write fault in tcp accept stream".to_owned()
                                    );
                                }
                                wake_reader = Some((
                                    pair.read_ws,
                                    WaitEvent {
                                        code: EVENT_STREAM_READ,
                                        handle: pair.readable_h,
                                        payload: pack_stream_result(RETURN_COMPLETED, 1),
                                    },
                                ));
                            } else if matches!(
                                acqe.status,
                                crate::host::RING_ECLOSED
                                    | crate::host::RING_EINVAL
                                    | crate::host::RING_ENOENT
                                    | crate::host::RING_EPERM
                            ) {
                                *eof = true;
                                pair.writable_dropped = true;
                                wake_reader = Some((
                                    pair.read_ws,
                                    WaitEvent {
                                        code: EVENT_STREAM_READ,
                                        handle: pair.readable_h,
                                        payload: pack_stream_result(RETURN_DROPPED, 0),
                                    },
                                ));
                            } else {
                                pair.pending_read = Some(reader);
                                rearm = Some(*listener_cap);
                            }
                        }
                    }
                }
                if let Some((ws, ev)) = wake_reader {
                    self.emit_waitable_event(ws, ev);
                }
                if let Some(lcap) = rearm {
                    self.arm_stream_io_poll(
                        pair_id,
                        lcap,
                        IO_POLL_IN,
                        PendingRingOp::StreamTcpAccept { pair_id },
                    )?;
                }
            }
            PendingRingOp::HttpClientIo { subtask_handle } => {
                let Some(res_tbl) = resources else {
                    self.pending_ring_ops.insert(
                        cqe.user_data,
                        PendingRingOp::HttpClientIo { subtask_handle },
                    );
                    crate::host::stash_async_cqe(cqe);
                    return Ok(());
                };
                self.on_http_client_io_cqe(subtask_handle, cqe, res_tbl)?;
            }
            PendingRingOp::HttpClientTimeout { subtask_handle } => {
                let Some(res_tbl) = resources else {
                    self.pending_ring_ops.insert(
                        cqe.user_data,
                        PendingRingOp::HttpClientTimeout { subtask_handle },
                    );
                    crate::host::stash_async_cqe(cqe);
                    return Ok(());
                };
                let _ = self.on_http_client_timeout_cqe(subtask_handle, cqe, res_tbl)?;
            }
        }
        Ok(())
    }

    /// Cancels all in-flight kernel ring ops when tearing down the runtime.
    pub fn cancel_all_ring_ops(&mut self) {
        let http_subs: Vec<u32> = self.http_client_ops.keys().copied().collect();
        for sub_h in http_subs {
            self.cancel_http_client_subtask(sub_h);
        }
        let uds: Vec<u64> = self.pending_ring_ops.keys().copied().collect();
        self.pending_ring_ops.clear();
        for ud in uds {
            let _ = crate::host::ring_submit_one(GuestSqe {
                opcode: OP_CANCEL,
                arg: ud,
                ..GuestSqe::default()
            });
        }
    }
}
