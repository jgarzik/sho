//! Host-backed readable stream sources and writable stream consumers.

use std::collections::VecDeque;

use crate::canon::{CanonVal, ResolvedType};
use crate::host::{GuestCqe, guest_mem_read};
use crate::plan::{HostResourceKind, PlanPrim};
use crate::resources::{HostResource, PendingHttpRequest, ResourceTable};

use super::{
    AsyncState, CallerResultSink, DeferredLowerResult, EVENT_STREAM_WRITE, HostErrStyle,
    HostStreamConsumer, HostStreamSource, MAX_HOST_DRAIN_BYTES, MAX_PACKED_28BIT, RETURN_COMPLETED,
    RETURN_DROPPED, STREAM_COPY_CHUNK, SUBTASK_RETURNED, SUBTASK_STARTED, SubtaskEntry, WaitEvent,
    pack_stream_result,
};

impl AsyncState {
    /// Creates a readable-only host-backed `stream<u8>` pre-populated with bytes.
    pub fn stream_from_host_bytes(&mut self, data: Vec<u8>, eof: bool) -> Result<u32, String> {
        let (rh, wh) = self.stream_new(Some(ResolvedType::Prim(PlanPrim::U8)))?;
        if let Some(pair) = self.streams.get_mut(&rh) {
            pair.host_source = Some(HostStreamSource::Bytes {
                buf: data.into(),
                eof,
            });
            pair.writable_dropped = eof;
        }
        self.stream_end_to_pair.remove(&wh);
        Ok(rh)
    }

    /// Creates an immediately-closed (EOF) readable stream of `elem_ty`.
    pub fn stream_empty_eof(&mut self, elem_ty: ResolvedType) -> Result<u32, String> {
        let (rh, wh) = self.stream_new(Some(elem_ty))?;
        if let Some(pair) = self.streams.get_mut(&rh) {
            pair.writable_dropped = true;
        }
        self.stream_end_to_pair.remove(&wh);
        Ok(rh)
    }

    /// Creates a live incremental OS fd / socket / stdin readable `stream<u8>`.
    pub fn stream_from_host_fd(
        &mut self,
        fd_cap: u32,
        offset: Option<u64>,
        is_socket: bool,
        is_stream_fd: bool,
        done_future: Option<u32>,
        err_style: HostErrStyle,
    ) -> Result<u32, String> {
        let (rh, wh) = self.stream_new(Some(ResolvedType::Prim(PlanPrim::U8)))?;
        if let Some(pair) = self.streams.get_mut(&rh) {
            pair.host_source = Some(HostStreamSource::FdRead {
                fd_cap,
                offset,
                is_socket,
                is_stream_fd,
                done_future,
                err_style,
                eof: false,
            });
        }
        self.stream_end_to_pair.remove(&wh);
        Ok(rh)
    }

    /// Creates a live incremental directory entry stream (`descriptor.read-directory`).
    pub fn stream_from_host_dir(
        &mut self,
        elem_ty: ResolvedType,
        fd_cap: u32,
        done_future: Option<u32>,
    ) -> Result<u32, String> {
        let (rh, wh) = self.stream_new(Some(elem_ty))?;
        if let Some(pair) = self.streams.get_mut(&rh) {
            pair.host_source = Some(HostStreamSource::DirRead {
                fd_cap,
                cookie: 0,
                buffered: VecDeque::new(),
                done_future,
                eof: false,
            });
        }
        self.stream_end_to_pair.remove(&wh);
        Ok(rh)
    }

    /// Creates a live non-blocking TCP accept stream (`tcp-socket.listen`).
    pub fn stream_from_host_tcp_accept(
        &mut self,
        listener_cap: u32,
        family: u8,
    ) -> Result<u32, String> {
        let elem_ty = ResolvedType::Own(crate::canon::ResourceExpectation::Host(
            HostResourceKind::TcpSocket,
        ));
        let (rh, wh) = self.stream_new(Some(elem_ty))?;
        if let Some(pair) = self.streams.get_mut(&rh) {
            pair.host_source = Some(HostStreamSource::TcpAccept {
                listener_cap,
                family,
                eof: false,
            });
        }
        self.stream_end_to_pair.remove(&wh);
        Ok(rh)
    }

    /// Attaches a live host fd/socket write consumer to guest-owned readable
    /// `stream<u8>` handle `readable_h`.
    #[allow(clippy::too_many_arguments)]
    pub fn attach_fd_write_consumer(
        &mut self,
        readable_h: u32,
        fd_cap: u32,
        mut offset: Option<u64>,
        append: bool,
        is_socket: bool,
        err_style: HostErrStyle,
        caller_sink: CallerResultSink,
    ) -> Result<Result<Option<u32>, u8>, String> {
        let (pair_id, is_readable) = self
            .stream_end_to_pair
            .remove(&readable_h)
            .ok_or_else(|| format!("invalid stream readable handle {readable_h}"))?;
        if !is_readable {
            self.stream_end_to_pair.insert(readable_h, (pair_id, false));
            return Err(format!("handle {readable_h} is not a readable stream end"));
        }

        let mut initial_bytes = Vec::new();
        let mut wake_writer: Option<(Option<u32>, WaitEvent)> = None;
        let (read_ws, writable_closed) = {
            let pair = self
                .streams
                .get_mut(&pair_id)
                .ok_or_else(|| format!("missing stream {pair_id}"))?;
            if let Some(HostStreamSource::Bytes { buf, .. }) = &mut pair.host_source {
                let take = buf.len().min(MAX_HOST_DRAIN_BYTES);
                for _ in 0..take {
                    if let Some(b) = buf.pop_front() {
                        initial_bytes.push(b);
                    }
                }
            }
            if let Some(w) = pair.pending_write.take() {
                let n = (w.len as usize).min(MAX_PACKED_28BIT as usize);
                if n > 0 {
                    let mem = w
                        .mem_id
                        .ok_or_else(|| "stream writer missing memory".to_owned())?;
                    let mut copied = 0usize;
                    let mut tmp = vec![0u8; n.min(STREAM_COPY_CHUNK)];
                    while copied < n {
                        let step = (n - copied).min(tmp.len());
                        let sp = w
                            .ptr
                            .checked_add(copied as u32)
                            .ok_or("stream writer pointer overflow")?;
                        if !guest_mem_read(mem, sp, &mut tmp[..step]) {
                            return Err("guest memory read fault on stream write".to_owned());
                        }
                        initial_bytes.extend_from_slice(&tmp[..step]);
                        copied += step;
                    }
                }
                wake_writer = Some((
                    pair.write_ws,
                    WaitEvent {
                        code: EVENT_STREAM_WRITE,
                        handle: pair.writable_h,
                        payload: pack_stream_result(RETURN_COMPLETED, n as u32),
                    },
                ));
            }
            let closed =
                pair.writable_dropped || !self.stream_end_to_pair.contains_key(&pair.writable_h);
            (pair.read_ws.take(), closed)
        };
        self.detach_from_waitable_set(read_ws, readable_h);

        let mut failed_errno: Option<u8> = None;
        if !initial_bytes.is_empty()
            && let Err(e) = write_fd_bytes_chunked(
                fd_cap,
                &mut offset,
                append,
                is_socket,
                err_style,
                &initial_bytes,
            )
        {
            failed_errno = Some(e);
        }
        if let Some((ws, ev)) = wake_writer {
            self.emit_waitable_event(ws, ev);
        }

        if writable_closed {
            self.streams.remove(&pair_id);
            return match failed_errno {
                None => Ok(Ok(None)),
                Some(e) => Ok(Err(e)),
            };
        }

        let sub_h = self.alloc_handle()?;
        self.subtasks.insert(
            sub_h,
            SubtaskEntry {
                handle: sub_h,
                child_task_id: None,
                state: SUBTASK_STARTED,
                waitable_set: None,
                pending_event: None,
                dropped: false,
                caller_sink: Some(caller_sink),
                host_result: None,
                ring_user_data: None,
            },
        );
        if let Some(pair) = self.streams.get_mut(&pair_id) {
            pair.host_consumer = Some(HostStreamConsumer::FdWrite {
                fd_cap,
                offset,
                append,
                is_socket,
                subtask_handle: sub_h,
                failed_errno,
                err_style,
            });
        }
        Ok(Ok(Some(sub_h)))
    }

    /// Attaches a live `wasi:http/client@0.3.send` body consumer to `readable_h`.
    #[allow(clippy::too_many_arguments, clippy::type_complexity)]
    pub fn attach_http_send_consumer(
        &mut self,
        readable_h: u32,
        svc_handle: u32,
        pending: PendingHttpRequest,
        trailers: Option<Vec<(String, Vec<u8>)>>,
        caller_sink: CallerResultSink,
    ) -> Result<Result<u32, (PendingHttpRequest, Option<Vec<(String, Vec<u8>)>>, Vec<u8>)>, String>
    {
        let (pair_id, is_readable) = self
            .stream_end_to_pair
            .remove(&readable_h)
            .ok_or_else(|| format!("invalid stream readable handle {readable_h}"))?;
        if !is_readable {
            self.stream_end_to_pair.insert(readable_h, (pair_id, false));
            return Err(format!("handle {readable_h} is not a readable stream end"));
        }

        let mut body = Vec::new();
        let mut overflowed = false;
        let mut wake_writer: Option<(Option<u32>, WaitEvent)> = None;
        let (read_ws, writable_closed) = {
            let pair = self
                .streams
                .get_mut(&pair_id)
                .ok_or_else(|| format!("missing stream {pair_id}"))?;
            if let Some(HostStreamSource::Bytes { buf, .. }) = &mut pair.host_source {
                let take = buf.len().min(MAX_HOST_DRAIN_BYTES);
                if buf.len() > take {
                    overflowed = true;
                }
                for _ in 0..take {
                    if let Some(b) = buf.pop_front() {
                        body.push(b);
                    }
                }
            }
            if let Some(w) = pair.pending_write.take() {
                let room = MAX_HOST_DRAIN_BYTES.saturating_sub(body.len());
                let n = (w.len as usize).min(room).min(MAX_PACKED_28BIT as usize);
                if (w.len as usize) > room {
                    overflowed = true;
                }
                if n > 0 {
                    let mem = w
                        .mem_id
                        .ok_or_else(|| "stream writer missing memory".to_owned())?;
                    let mut copied = 0usize;
                    let mut tmp = vec![0u8; n.min(STREAM_COPY_CHUNK)];
                    while copied < n {
                        let step = (n - copied).min(tmp.len());
                        let sp = w
                            .ptr
                            .checked_add(copied as u32)
                            .ok_or("stream writer pointer overflow")?;
                        if !guest_mem_read(mem, sp, &mut tmp[..step]) {
                            return Err("guest memory read fault on stream write".to_owned());
                        }
                        body.extend_from_slice(&tmp[..step]);
                        copied += step;
                    }
                }
                let st = if overflowed {
                    RETURN_DROPPED
                } else {
                    RETURN_COMPLETED
                };
                wake_writer = Some((
                    pair.write_ws,
                    WaitEvent {
                        code: EVENT_STREAM_WRITE,
                        handle: pair.writable_h,
                        payload: pack_stream_result(st, n as u32),
                    },
                ));
            }
            let closed =
                pair.writable_dropped || !self.stream_end_to_pair.contains_key(&pair.writable_h);
            (pair.read_ws.take(), closed)
        };
        self.detach_from_waitable_set(read_ws, readable_h);
        if let Some((ws, ev)) = wake_writer {
            self.emit_waitable_event(ws, ev);
        }

        if writable_closed {
            self.streams.remove(&pair_id);
            return Ok(Err((pending, trailers, body)));
        }

        let sub_h = self.alloc_handle()?;
        self.subtasks.insert(
            sub_h,
            SubtaskEntry {
                handle: sub_h,
                child_task_id: None,
                state: SUBTASK_STARTED,
                waitable_set: None,
                pending_event: None,
                dropped: false,
                caller_sink: Some(caller_sink),
                host_result: None,
                ring_user_data: None,
            },
        );
        if let Some(pair) = self.streams.get_mut(&pair_id) {
            pair.host_consumer = Some(HostStreamConsumer::HttpClientSend {
                svc_handle,
                pending: Box::new(pending),
                trailers,
                body,
                max_bytes: MAX_HOST_DRAIN_BYTES,
                overflowed,
                subtask_handle: sub_h,
            });
        }
        Ok(Ok(sub_h))
    }

    /// Drains currently readable bytes from a guest-owned readable `stream<u8>`
    /// (capped at `MAX_HOST_DRAIN_BYTES` and read in bounded chunks).
    pub fn drain_host_bytes_from_readable(&mut self, readable_h: u32) -> Result<Vec<u8>, String> {
        let mut out = Vec::new();
        let _ = self.drain_host_bytes_step(readable_h, &mut out, MAX_HOST_DRAIN_BYTES)?;
        Ok(out)
    }

    /// Incrementally drains readable bytes from a guest-owned `stream<u8>` into
    /// `dst` (capped at `max_bytes`), waking any blocked writer, and returns
    /// `Ok((progressed, eof))` once the writable end closes or `max_bytes` is hit.
    pub fn drain_host_bytes_step(
        &mut self,
        readable_h: u32,
        dst: &mut Vec<u8>,
        max_bytes: usize,
    ) -> Result<(bool, bool), String> {
        let Some(&(pair_id, true)) = self.stream_end_to_pair.get(&readable_h) else {
            return Ok((false, true));
        };
        let mut progressed = false;
        let mut wake_writer: Option<(Option<u32>, WaitEvent)> = None;
        let mut eof = false;
        let writable_closed;
        if let Some(pair) = self.streams.get_mut(&pair_id) {
            if let Some(HostStreamSource::Bytes { buf, eof: src_eof }) = &mut pair.host_source {
                let room = max_bytes.saturating_sub(dst.len());
                let take = room.min(buf.len());
                for _ in 0..take {
                    if let Some(b) = buf.pop_front() {
                        dst.push(b);
                    }
                }
                if take > 0 {
                    progressed = true;
                }
                if *src_eof && buf.is_empty() {
                    eof = true;
                }
            }
            if let Some(w) = pair.pending_write.take() {
                let room = max_bytes.saturating_sub(dst.len());
                let n = (w.len as usize).min(room).min(MAX_PACKED_28BIT as usize);
                if n > 0 {
                    let mem = w
                        .mem_id
                        .ok_or_else(|| "stream writer missing memory".to_owned())?;
                    let mut copied = 0usize;
                    let mut tmp = vec![0u8; n.min(STREAM_COPY_CHUNK)];
                    while copied < n {
                        let chunk = (n - copied).min(tmp.len());
                        let sp = w
                            .ptr
                            .checked_add(copied as u32)
                            .ok_or("stream writer pointer overflow")?;
                        if !guest_mem_read(mem, sp, &mut tmp[..chunk]) {
                            return Err("guest memory read fault on stream write".to_owned());
                        }
                        dst.extend_from_slice(&tmp[..chunk]);
                        copied += chunk;
                    }
                }
                progressed = true;
                let status = if n < w.len as usize {
                    RETURN_DROPPED
                } else {
                    RETURN_COMPLETED
                };
                wake_writer = Some((
                    pair.write_ws,
                    WaitEvent {
                        code: EVENT_STREAM_WRITE,
                        handle: pair.writable_h,
                        payload: pack_stream_result(status, n as u32),
                    },
                ));
            }
            writable_closed =
                pair.writable_dropped || !self.stream_end_to_pair.contains_key(&pair.writable_h);
            if writable_closed || dst.len() >= max_bytes {
                eof = true;
            }
        }
        if let Some((ws, ev)) = wake_writer {
            self.emit_waitable_event(ws, ev);
        }
        Ok((progressed, eof))
    }

    pub(super) fn finish_host_stream_consumer(
        &mut self,
        consumer: HostStreamConsumer,
        resources: &mut ResourceTable,
    ) -> Result<(), String> {
        match consumer {
            HostStreamConsumer::FdWrite {
                subtask_handle,
                failed_errno,
                ..
            } => {
                let result_val = match failed_errno {
                    None => CanonVal::Result(Ok(None)),
                    Some(code) => {
                        CanonVal::Result(Err(Some(Box::new(CanonVal::Enum(u32::from(code))))))
                    }
                };
                let sink = self.subtasks.get_mut(&subtask_handle).and_then(|s| {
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
            HostStreamConsumer::HttpClientSend {
                svc_handle,
                pending,
                trailers,
                body,
                overflowed,
                subtask_handle,
                ..
            } => {
                let outcome = if overflowed {
                    Err(crate::http::HTTP_ERR_HTTP_PROTOCOL_ERROR)
                } else {
                    crate::http::execute_http_request(
                        svc_handle,
                        &pending,
                        &body,
                        trailers.as_deref(),
                    )
                };
                let sink = self
                    .subtasks
                    .get(&subtask_handle)
                    .and_then(|s| s.caller_sink.clone());
                match outcome {
                    Ok((status_code, resp_headers, resp_body, resp_trailers)) => {
                        let resp_h = resources.insert(HostResource::HttpResponse {
                            status_code,
                            headers: resp_headers,
                            body_bytes: Some(resp_body),
                            body_stream: None,
                            trailers: resp_trailers,
                            trailers_future: None,
                        })?;
                        if let Some(s) = sink {
                            let mut out = [0u8; 40];
                            out[0] = 0; // Ok
                            out[8..12].copy_from_slice(&resp_h.to_le_bytes());
                            crate::wasi_core::write_retptr(s.mem_id, s.retptr, &out)?;
                        }
                    }
                    Err(code) => {
                        if let Some(s) = sink {
                            let mut out = [0u8; 40];
                            out[0] = 1; // Err
                            out[8] = code;
                            crate::wasi_core::write_retptr(s.mem_id, s.retptr, &out)?;
                        }
                    }
                }
                self.transition_subtask(subtask_handle, SUBTASK_RETURNED);
            }
        }
        Ok(())
    }

    // -----------------------------------------------------------------------
    // Futures (`future<T?>`)
    // -----------------------------------------------------------------------
}

pub(super) fn map_host_io_err(cqe: GuestCqe, style: HostErrStyle) -> u8 {
    match style {
        HostErrStyle::IoError => 0,
        HostErrStyle::FsError => crate::fs::cqe_to_fs_error(cqe),
        HostErrStyle::SockError => crate::sockets::cqe_to_sock_error(cqe),
    }
}

/// Attempts a single bounded non-blocking (for sockets/stdin) or positioned
/// (for regular files) read of up to `want` bytes via shared [`crate::stream_io`].
pub(super) fn try_read_live_fd(
    fd_cap: u32,
    offset: &mut Option<u64>,
    is_socket: bool,
    is_stream_fd: bool,
    style: HostErrStyle,
    want: usize,
) -> Result<Option<Vec<u8>>, u8> {
    let outcome = if is_socket {
        crate::stream_io::read_socket_chunk(fd_cap, want, false)
    } else {
        crate::stream_io::read_fd_chunk(fd_cap, offset, want, false, is_stream_fd)
    };
    match outcome {
        crate::stream_io::IoReadOutcome::Data(buf) => Ok(Some(buf)),
        crate::stream_io::IoReadOutcome::Eof => Ok(Some(Vec::new())),
        crate::stream_io::IoReadOutcome::WouldBlock => Ok(None),
        crate::stream_io::IoReadOutcome::InvalidOffset => Err(match style {
            HostErrStyle::IoError => 0,
            HostErrStyle::FsError => crate::fs::FS_ERR_INVALID,
            HostErrStyle::SockError => crate::sockets::SOCK_ERR_INVALID_ARGUMENT,
        }),
        crate::stream_io::IoReadOutcome::Err(cqe) => Err(map_host_io_err(cqe, style)),
    }
}

pub(super) fn write_fd_bytes_chunked(
    fd_cap: u32,
    offset: &mut Option<u64>,
    append: bool,
    is_socket: bool,
    style: HostErrStyle,
    data: &[u8],
) -> Result<(), u8> {
    let outcome = if is_socket {
        crate::stream_io::write_socket_all(fd_cap, data)
    } else {
        crate::stream_io::write_fd_all(fd_cap, offset, append, data)
    };
    match outcome {
        crate::stream_io::IoWriteOutcome::Ok => Ok(()),
        crate::stream_io::IoWriteOutcome::Closed => Err(match style {
            HostErrStyle::IoError => 0,
            HostErrStyle::FsError => crate::fs::FS_ERR_IO,
            HostErrStyle::SockError => crate::sockets::SOCK_ERR_UNKNOWN,
        }),
        crate::stream_io::IoWriteOutcome::InvalidOffset => Err(match style {
            HostErrStyle::IoError => 0,
            HostErrStyle::FsError => crate::fs::FS_ERR_INVALID,
            HostErrStyle::SockError => crate::sockets::SOCK_ERR_INVALID_ARGUMENT,
        }),
        crate::stream_io::IoWriteOutcome::OffsetOverflow => Err(match style {
            HostErrStyle::IoError => 0,
            HostErrStyle::FsError => crate::fs::FS_ERR_OVERFLOW,
            HostErrStyle::SockError => crate::sockets::SOCK_ERR_INVALID_ARGUMENT,
        }),
        crate::stream_io::IoWriteOutcome::Err(cqe) => Err(map_host_io_err(cqe, style)),
    }
}
