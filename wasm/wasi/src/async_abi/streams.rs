//! Component Model async `stream.*` operations and item transfer.

use std::collections::VecDeque;

use crate::canon::{CanonVal, LiftCtx, ResolvedType, lift_value_from_mem, size_align};
use crate::host::{
    GuestSqe, IO_POLL_HUP, IO_POLL_IN, IO_POLL_RDHUP, OP_NET_ACCEPT, guest_mem_read,
    guest_mem_write, ring_submit_one,
};
use crate::plan::PlanPrim;
use crate::resources::{HostResource, ResourceTable, TcpState};

use super::host_streams::{try_read_live_fd, write_fd_bytes_chunked};
use super::{
    AsyncState, BLOCKED, CallerResultSink, DeferredLowerResult, EVENT_STREAM_READ,
    EVENT_STREAM_WRITE, GuestIoBuf, HostStreamConsumer, HostStreamSource, MAX_PACKED_28BIT,
    PendingRingOp, RETURN_CANCELLED, RETURN_COMPLETED, RETURN_DROPPED, STREAM_COPY_CHUNK,
    StreamPair, WaitEvent, pack_stream_result,
};

impl AsyncState {
    pub fn stream_new(&mut self, elem_ty: Option<ResolvedType>) -> Result<(u32, u32), String> {
        let readable_h = self.alloc_handle()?;
        let writable_h = self.alloc_handle()?;
        let pair_id = readable_h;
        self.streams.insert(
            pair_id,
            StreamPair {
                readable_h,
                writable_h,
                elem_ty,
                readable_dropped: false,
                writable_dropped: false,
                pending_read: None,
                pending_write: None,
                host_source: None,
                host_consumer: None,
                poll_ring_ud: None,
                read_ws: None,
                write_ws: None,
                read_event: None,
                write_event: None,
            },
        );
        self.stream_end_to_pair.insert(readable_h, (pair_id, true));
        self.stream_end_to_pair.insert(writable_h, (pair_id, false));
        Ok((readable_h, writable_h))
    }

    pub fn stream_read(
        &mut self,
        handle: u32,
        buf: GuestIoBuf,
        resources: &mut ResourceTable,
    ) -> Result<u32, String> {
        let &(pair_id, is_readable) = self
            .stream_end_to_pair
            .get(&handle)
            .ok_or_else(|| format!("invalid stream readable handle {handle}"))?;
        if !is_readable {
            return Err(format!("handle {handle} is not a readable stream end"));
        }
        let pair = self
            .streams
            .get_mut(&pair_id)
            .ok_or_else(|| format!("missing stream {pair_id}"))?;
        if pair.pending_read.is_some() {
            return Err(format!("concurrent stream.read on handle {handle}"));
        }

        // 1. Host-backed source (bytes, values, live fd/socket/stdin, live dir, live tcp accept).
        if let Some(src) = &mut pair.host_source {
            match src {
                HostStreamSource::Bytes { buf: q, eof } => {
                    if !q.is_empty() {
                        let n = (buf.len as usize)
                            .min(q.len())
                            .min(MAX_PACKED_28BIT as usize);
                        if n > 0 {
                            let mem = buf
                                .mem_id
                                .ok_or_else(|| "stream.read requires memory option".to_owned())?;
                            let mut copied = 0usize;
                            let mut chunk = vec![0u8; n.min(STREAM_COPY_CHUNK)];
                            while copied < n {
                                let step = (n - copied).min(chunk.len());
                                for b in &mut chunk[..step] {
                                    *b = q.pop_front().unwrap();
                                }
                                let dp = buf
                                    .ptr
                                    .checked_add(copied as u32)
                                    .ok_or("stream.read dst pointer overflow")?;
                                if !guest_mem_write(mem, dp, &chunk[..step]) {
                                    return Err(
                                        "guest memory write fault in stream.read".to_owned()
                                    );
                                }
                                copied += step;
                            }
                        }
                        return Ok(pack_stream_result(RETURN_COMPLETED, n as u32));
                    } else if *eof || pair.writable_dropped {
                        return Ok(pack_stream_result(RETURN_DROPPED, 0));
                    } else {
                        pair.pending_read = Some(buf);
                        return Ok(BLOCKED);
                    }
                }
                HostStreamSource::FdRead {
                    fd_cap,
                    offset,
                    is_socket,
                    is_stream_fd,
                    done_future,
                    err_style,
                    eof,
                } => {
                    if *eof {
                        return Ok(pack_stream_result(RETURN_DROPPED, 0));
                    }
                    let cap = *fd_cap;
                    let is_sock = *is_socket;
                    let is_sfd = *is_stream_fd;
                    let style = *err_style;
                    if buf.len == 0 {
                        if !is_sfd
                            || cap == 0
                            || crate::wasi_core::fd_poll_ready_now(
                                cap,
                                IO_POLL_IN | IO_POLL_HUP | IO_POLL_RDHUP,
                            )
                        {
                            return Ok(pack_stream_result(RETURN_COMPLETED, 0));
                        }
                        pair.pending_read = Some(buf);
                        self.arm_stream_io_poll(
                            pair_id,
                            cap,
                            IO_POLL_IN | IO_POLL_HUP | IO_POLL_RDHUP,
                            PendingRingOp::StreamFdReadable { pair_id },
                        )?;
                        return Ok(BLOCKED);
                    }
                    let want = (buf.len as usize).min(STREAM_COPY_CHUNK);
                    match try_read_live_fd(cap, offset, is_sock, is_sfd, style, want) {
                        Ok(Some(data)) if !data.is_empty() => {
                            let mem = buf
                                .mem_id
                                .ok_or_else(|| "stream.read requires memory option".to_owned())?;
                            if !guest_mem_write(mem, buf.ptr, &data) {
                                return Err("guest memory write fault in stream.read".to_owned());
                            }
                            return Ok(pack_stream_result(RETURN_COMPLETED, data.len() as u32));
                        }
                        Ok(Some(_)) => {
                            *eof = true;
                            pair.writable_dropped = true;
                            let fh = done_future.take();
                            if let Some(f) = fh {
                                let _ =
                                    self.resolve_host_future(f, Some(CanonVal::Result(Ok(None))));
                            }
                            return Ok(pack_stream_result(RETURN_DROPPED, 0));
                        }
                        Err(code) => {
                            *eof = true;
                            pair.writable_dropped = true;
                            let fh = done_future.take();
                            if let Some(f) = fh {
                                let _ = self.resolve_host_future(
                                    f,
                                    Some(CanonVal::Result(Err(Some(Box::new(CanonVal::Enum(
                                        u32::from(code),
                                    )))))),
                                );
                            }
                            return Ok(pack_stream_result(RETURN_DROPPED, 0));
                        }
                        Ok(None) => {
                            pair.pending_read = Some(buf);
                            self.arm_stream_io_poll(
                                pair_id,
                                cap,
                                IO_POLL_IN | IO_POLL_HUP | IO_POLL_RDHUP,
                                PendingRingOp::StreamFdReadable { pair_id },
                            )?;
                            return Ok(BLOCKED);
                        }
                    }
                }
                HostStreamSource::DirRead {
                    fd_cap,
                    cookie,
                    buffered,
                    done_future,
                    eof,
                } => {
                    let mut err_resolve: Option<(u32, CanonVal)> = None;
                    while buffered.is_empty() && !*eof {
                        let mut raw_q = VecDeque::new();
                        let mut dir_eof = false;
                        match crate::fs::read_next_dir_batch(
                            *fd_cap,
                            cookie,
                            &mut raw_q,
                            &mut dir_eof,
                        ) {
                            Ok(()) => {
                                let mut batch_err = None;
                                while let Some(it) = raw_q.pop_front() {
                                    match it {
                                        Ok((dt, nm)) => buffered.push_back(CanonVal::Record(vec![
                                            CanonVal::Enum(u32::from(dt)),
                                            CanonVal::String(nm),
                                        ])),
                                        Err(e) => {
                                            batch_err = Some(e);
                                            break;
                                        }
                                    }
                                }
                                if let Some(e) = batch_err {
                                    *eof = true;
                                    pair.writable_dropped = true;
                                    if let Some(f) = done_future.take() {
                                        err_resolve = Some((
                                            f,
                                            CanonVal::Result(Err(Some(Box::new(CanonVal::Enum(
                                                u32::from(e),
                                            ))))),
                                        ));
                                    }
                                    break;
                                }
                                if dir_eof {
                                    *eof = true;
                                    pair.writable_dropped = true;
                                    if let Some(f) = done_future.take() {
                                        err_resolve = Some((f, CanonVal::Result(Ok(None))));
                                    }
                                }
                            }
                            Err(e) => {
                                *eof = true;
                                pair.writable_dropped = true;
                                if let Some(f) = done_future.take() {
                                    err_resolve = Some((
                                        f,
                                        CanonVal::Result(Err(Some(Box::new(CanonVal::Enum(
                                            u32::from(e),
                                        ))))),
                                    ));
                                }
                                break;
                            }
                        }
                    }
                    let mut queued: Vec<DeferredLowerResult> = Vec::new();
                    let count = if !buffered.is_empty() {
                        let n = (buf.len as usize)
                            .min(buffered.len())
                            .min(MAX_PACKED_28BIT as usize);
                        if n > 0 {
                            let elem_ty = pair
                                .elem_ty
                                .clone()
                                .ok_or_else(|| "missing dir stream element type".to_owned())?;
                            let (elem_sz, elem_align) = size_align(&elem_ty)?;
                            if !buf.ptr.is_multiple_of(elem_align) {
                                return Err("misaligned stream.read destination pointer".to_owned());
                            }
                            for i in 0..n {
                                let off = (i as u32)
                                    .checked_mul(elem_sz)
                                    .ok_or("stream.read offset overflow")?;
                                buf.ptr
                                    .checked_add(off)
                                    .ok_or("stream.read dst pointer overflow")?;
                            }
                            queued.reserve(n);
                            for i in 0..n {
                                let val = buffered.pop_front().unwrap();
                                let dst = buf.ptr + (i as u32) * elem_sz;
                                queued.push(DeferredLowerResult {
                                    sink: CallerResultSink {
                                        mem_id: buf.mem_id,
                                        realloc_slot: buf.realloc_slot,
                                        encoding: buf.encoding,
                                        retptr: dst,
                                        result_ty: Some(elem_ty.clone()),
                                    },
                                    val,
                                });
                            }
                        }
                        Some(n as u32)
                    } else {
                        None
                    };
                    if let Some((f, v)) = err_resolve {
                        let _ = self.resolve_host_future(f, Some(v));
                    }
                    for item in queued {
                        self.deferred_lowers.push_back(item);
                    }
                    return match count {
                        Some(n) => Ok(pack_stream_result(RETURN_COMPLETED, n)),
                        None => Ok(pack_stream_result(RETURN_DROPPED, 0)),
                    };
                }
                HostStreamSource::TcpAccept {
                    listener_cap,
                    family,
                    eof,
                } => {
                    if *eof {
                        return Ok(pack_stream_result(RETURN_DROPPED, 0));
                    }
                    let lcap = *listener_cap;
                    let fam = *family;
                    if buf.len == 0 {
                        if crate::wasi_core::fd_poll_ready_now(lcap, IO_POLL_IN) {
                            return Ok(pack_stream_result(RETURN_COMPLETED, 0));
                        }
                        pair.pending_read = Some(buf);
                        self.arm_stream_io_poll(
                            pair_id,
                            lcap,
                            IO_POLL_IN,
                            PendingRingOp::StreamTcpAccept { pair_id },
                        )?;
                        return Ok(BLOCKED);
                    }
                    if !buf.ptr.is_multiple_of(4) {
                        return Err("misaligned stream.read destination pointer".to_owned());
                    }
                    let mem = buf
                        .mem_id
                        .ok_or_else(|| "stream.read requires memory option".to_owned())?;
                    let max_n = (buf.len as usize).min(64);
                    let mut accepted = 0u32;
                    while (accepted as usize) < max_n
                        && crate::wasi_core::fd_poll_ready_now(lcap, IO_POLL_IN)
                    {
                        let acqe = ring_submit_one(GuestSqe {
                            opcode: OP_NET_ACCEPT,
                            handle: lcap,
                            ..GuestSqe::default()
                        });
                        if acqe.status < 0 {
                            if accepted == 0
                                && matches!(
                                    acqe.status,
                                    crate::host::RING_ECLOSED
                                        | crate::host::RING_EINVAL
                                        | crate::host::RING_ENOENT
                                        | crate::host::RING_EPERM
                                )
                            {
                                *eof = true;
                                pair.writable_dropped = true;
                                return Ok(pack_stream_result(RETURN_DROPPED, 0));
                            }
                            break;
                        }
                        let peer_h = resources.insert(HostResource::TcpSocket {
                            cap_handle: acqe.aux,
                            family: fam,
                            state: TcpState::Connected,
                            backlog: 128,
                        })?;
                        let dp = buf
                            .ptr
                            .checked_add(accepted * 4)
                            .ok_or("stream.read dst pointer overflow")?;
                        if !guest_mem_write(mem, dp, &peer_h.to_le_bytes()) {
                            return Err("guest memory write fault in tcp accept stream".to_owned());
                        }
                        accepted += 1;
                    }
                    if accepted > 0 {
                        return Ok(pack_stream_result(RETURN_COMPLETED, accepted));
                    }
                    pair.pending_read = Some(buf);
                    self.arm_stream_io_poll(
                        pair_id,
                        lcap,
                        IO_POLL_IN,
                        PendingRingOp::StreamTcpAccept { pair_id },
                    )?;
                    return Ok(BLOCKED);
                }
            }
        }

        // 2. Rendezvous with an already-waiting guest writer.
        if let Some(writer) = pair.pending_write.take() {
            let elem_ty = pair.elem_ty.clone();
            let mut deferred = Vec::new();
            let count = transfer_stream_items(elem_ty.as_ref(), &writer, &buf, &mut deferred)?;
            let write_ws = pair.write_ws;
            let writable_h = pair.writable_h;
            for item in deferred {
                self.deferred_lowers.push_back(item);
            }
            self.emit_waitable_event(
                write_ws,
                WaitEvent {
                    code: EVENT_STREAM_WRITE,
                    handle: writable_h,
                    payload: pack_stream_result(RETURN_COMPLETED, count),
                },
            );
            return Ok(pack_stream_result(RETURN_COMPLETED, count));
        }

        // 3. Peer already dropped.
        if pair.writable_dropped {
            return Ok(pack_stream_result(RETURN_DROPPED, 0));
        }

        // 4. Otherwise block until a writer arrives or drops.
        pair.pending_read = Some(buf);
        Ok(BLOCKED)
    }

    pub fn stream_write(&mut self, handle: u32, buf: GuestIoBuf) -> Result<u32, String> {
        let &(pair_id, is_readable) = self
            .stream_end_to_pair
            .get(&handle)
            .ok_or_else(|| format!("invalid stream writable handle {handle}"))?;
        if is_readable {
            return Err(format!("handle {handle} is not a writable stream end"));
        }
        let pair = self
            .streams
            .get_mut(&pair_id)
            .ok_or_else(|| format!("missing stream {pair_id}"))?;
        if pair.pending_write.is_some() {
            return Err(format!("concurrent stream.write on handle {handle}"));
        }

        // 1. Live host consumer (`stdout`/`stderr`/`fs.write-via-stream`/`tcp.send`/`http.client.send`).
        if let Some(consumer) = &mut pair.host_consumer {
            let total = (buf.len as usize).min(MAX_PACKED_28BIT as usize);
            match consumer {
                HostStreamConsumer::FdWrite {
                    fd_cap,
                    offset,
                    append,
                    is_socket,
                    failed_errno,
                    err_style,
                    ..
                } => {
                    if failed_errno.is_some() {
                        return Ok(pack_stream_result(RETURN_DROPPED, 0));
                    }
                    if total > 0 {
                        let mem = buf
                            .mem_id
                            .ok_or_else(|| "stream.write requires memory option".to_owned())?;
                        let mut copied = 0usize;
                        let mut tmp = vec![0u8; total.min(STREAM_COPY_CHUNK)];
                        while copied < total {
                            let step = (total - copied).min(tmp.len());
                            let sp = buf
                                .ptr
                                .checked_add(copied as u32)
                                .ok_or("stream.write pointer overflow")?;
                            if !guest_mem_read(mem, sp, &mut tmp[..step]) {
                                return Err("guest memory read fault in stream.write".to_owned());
                            }
                            if let Err(e) = write_fd_bytes_chunked(
                                *fd_cap,
                                offset,
                                *append,
                                *is_socket,
                                *err_style,
                                &tmp[..step],
                            ) {
                                *failed_errno = Some(e);
                                return Ok(pack_stream_result(RETURN_DROPPED, copied as u32));
                            }
                            copied += step;
                        }
                    }
                    return Ok(pack_stream_result(RETURN_COMPLETED, total as u32));
                }
                HostStreamConsumer::HttpClientSend {
                    body,
                    max_bytes,
                    overflowed,
                    ..
                } => {
                    if *overflowed {
                        return Ok(pack_stream_result(RETURN_DROPPED, 0));
                    }
                    let room = max_bytes.saturating_sub(body.len());
                    let take = total.min(room);
                    if total > room {
                        *overflowed = true;
                    }
                    if take > 0 {
                        let mem = buf
                            .mem_id
                            .ok_or_else(|| "stream.write requires memory option".to_owned())?;
                        let mut copied = 0usize;
                        let mut tmp = vec![0u8; take.min(STREAM_COPY_CHUNK)];
                        while copied < take {
                            let step = (take - copied).min(tmp.len());
                            let sp = buf
                                .ptr
                                .checked_add(copied as u32)
                                .ok_or("stream.write pointer overflow")?;
                            if !guest_mem_read(mem, sp, &mut tmp[..step]) {
                                return Err("guest memory read fault in stream.write".to_owned());
                            }
                            body.extend_from_slice(&tmp[..step]);
                            copied += step;
                        }
                    }
                    let st = if *overflowed {
                        RETURN_DROPPED
                    } else {
                        RETURN_COMPLETED
                    };
                    return Ok(pack_stream_result(st, take as u32));
                }
            }
        }

        // 2. Rendezvous with an already-waiting guest reader.
        if let Some(reader) = pair.pending_read.take() {
            let elem_ty = pair.elem_ty.clone();
            let mut deferred = Vec::new();
            let count = transfer_stream_items(elem_ty.as_ref(), &buf, &reader, &mut deferred)?;
            let read_ws = pair.read_ws;
            let readable_h = pair.readable_h;
            for item in deferred {
                self.deferred_lowers.push_back(item);
            }
            self.emit_waitable_event(
                read_ws,
                WaitEvent {
                    code: EVENT_STREAM_READ,
                    handle: readable_h,
                    payload: pack_stream_result(RETURN_COMPLETED, count),
                },
            );
            Ok(pack_stream_result(RETURN_COMPLETED, count))
        } else if pair.readable_dropped {
            Ok(pack_stream_result(RETURN_DROPPED, 0))
        } else {
            pair.pending_write = Some(buf);
            Ok(BLOCKED)
        }
    }

    pub fn stream_cancel_read(&mut self, handle: u32) -> Result<u32, String> {
        let &(pair_id, is_readable) = self
            .stream_end_to_pair
            .get(&handle)
            .ok_or_else(|| format!("invalid stream readable handle {handle}"))?;
        if !is_readable {
            return Err(format!("handle {handle} is not a readable stream end"));
        }
        let read_ws = self
            .streams
            .get(&pair_id)
            .ok_or_else(|| format!("missing stream {pair_id}"))?
            .read_ws;
        if let Some(ev) = self.take_waitable_set_event(read_ws, handle, EVENT_STREAM_READ) {
            return Ok(ev);
        }
        let (stashed, cancel_ud) = {
            let pair = self
                .streams
                .get_mut(&pair_id)
                .ok_or_else(|| format!("missing stream {pair_id}"))?;
            if let Some(ev) = pair.read_event.take() {
                (Some(ev), None)
            } else if pair.pending_read.take().is_some() {
                (None, pair.poll_ring_ud.take())
            } else {
                (None, None)
            }
        };
        if let Some(ud) = cancel_ud {
            self.cancel_ring_op(ud);
        }
        Ok(stashed.unwrap_or_else(|| pack_stream_result(RETURN_CANCELLED, 0)))
    }

    pub fn stream_cancel_write(&mut self, handle: u32) -> Result<u32, String> {
        let &(pair_id, is_readable) = self
            .stream_end_to_pair
            .get(&handle)
            .ok_or_else(|| format!("invalid stream writable handle {handle}"))?;
        if is_readable {
            return Err(format!("handle {handle} is not a writable stream end"));
        }
        let write_ws = self
            .streams
            .get(&pair_id)
            .ok_or_else(|| format!("missing stream {pair_id}"))?
            .write_ws;
        if let Some(ev) = self.take_waitable_set_event(write_ws, handle, EVENT_STREAM_WRITE) {
            return Ok(ev);
        }
        let pair = self
            .streams
            .get_mut(&pair_id)
            .ok_or_else(|| format!("missing stream {pair_id}"))?;
        if let Some(ev) = pair.write_event.take() {
            Ok(ev)
        } else {
            let _ = pair.pending_write.take();
            Ok(pack_stream_result(RETURN_CANCELLED, 0))
        }
    }

    pub fn stream_drop_readable(&mut self, handle: u32) -> Result<(), String> {
        let (pair_id, is_readable) = self
            .stream_end_to_pair
            .remove(&handle)
            .ok_or_else(|| format!("invalid stream readable handle {handle}"))?;
        if !is_readable {
            self.stream_end_to_pair.insert(handle, (pair_id, false));
            return Err(format!("handle {handle} is not a readable stream end"));
        }
        let (read_ws, wake_writer, cancel_ud, done_future, should_remove) = {
            let pair = self
                .streams
                .get_mut(&pair_id)
                .ok_or_else(|| format!("missing stream {pair_id}"))?;
            pair.readable_dropped = true;
            pair.pending_read = None;
            let cancel_ud = pair.poll_ring_ud.take();
            let done_future = match &mut pair.host_source {
                Some(HostStreamSource::FdRead { done_future, .. })
                | Some(HostStreamSource::DirRead { done_future, .. }) => done_future.take(),
                _ => None,
            };
            let wake = if pair.pending_write.take().is_some() {
                Some((
                    pair.write_ws,
                    WaitEvent {
                        code: EVENT_STREAM_WRITE,
                        handle: pair.writable_h,
                        payload: pack_stream_result(RETURN_DROPPED, 0),
                    },
                ))
            } else {
                None
            };
            let remove =
                pair.writable_dropped || !self.stream_end_to_pair.contains_key(&pair.writable_h);
            (pair.read_ws.take(), wake, cancel_ud, done_future, remove)
        };
        if let Some(ud) = cancel_ud {
            self.cancel_ring_op(ud);
        }
        self.detach_from_waitable_set(read_ws, handle);
        if let Some(fh) = done_future {
            let _ = self.resolve_host_future(fh, Some(CanonVal::Result(Ok(None))));
        }
        if let Some((ws, ev)) = wake_writer {
            self.emit_waitable_event(ws, ev);
        }
        if should_remove {
            self.streams.remove(&pair_id);
        }
        Ok(())
    }

    pub fn stream_drop_writable(
        &mut self,
        handle: u32,
        resources: &mut ResourceTable,
    ) -> Result<(), String> {
        let (pair_id, is_readable) = self
            .stream_end_to_pair
            .remove(&handle)
            .ok_or_else(|| format!("invalid stream writable handle {handle}"))?;
        if is_readable {
            self.stream_end_to_pair.insert(handle, (pair_id, true));
            return Err(format!("handle {handle} is not a writable stream end"));
        }
        let (write_ws, wake_reader, consumer, should_remove) = {
            let pair = self
                .streams
                .get_mut(&pair_id)
                .ok_or_else(|| format!("missing stream {pair_id}"))?;
            pair.writable_dropped = true;
            pair.pending_write = None;
            let consumer = pair.host_consumer.take();
            let wake = if pair.pending_read.take().is_some() {
                Some((
                    pair.read_ws,
                    WaitEvent {
                        code: EVENT_STREAM_READ,
                        handle: pair.readable_h,
                        payload: pack_stream_result(RETURN_DROPPED, 0),
                    },
                ))
            } else {
                None
            };
            let remove = consumer.is_some()
                || pair.readable_dropped
                || !self.stream_end_to_pair.contains_key(&pair.readable_h);
            (pair.write_ws.take(), wake, consumer, remove)
        };
        self.detach_from_waitable_set(write_ws, handle);
        if let Some((ws, ev)) = wake_reader {
            self.emit_waitable_event(ws, ev);
        }
        if should_remove {
            self.streams.remove(&pair_id);
        }
        if let Some(c) = consumer {
            self.finish_host_stream_consumer(c, resources)?;
        }
        Ok(())
    }
}

/// Transfers `min(reader.len, writer.len)` items between two guest memories,
/// deferring typed Canonical ABI lowers into `deferred` so `realloc` runs
/// outside `ACTIVE`'s `RefCell` borrow.
fn transfer_stream_items(
    elem_ty: Option<&ResolvedType>,
    writer: &GuestIoBuf,
    reader: &GuestIoBuf,
    deferred: &mut Vec<DeferredLowerResult>,
) -> Result<u32, String> {
    let count = reader.len.min(writer.len).min(MAX_PACKED_28BIT);
    if count == 0 {
        return Ok(0);
    }
    let Some(ty) = elem_ty else {
        // Unit stream (`stream`): synchronization count only, zero bytes copied.
        return Ok(count);
    };

    // Fast bulk-byte path for `stream<u8>`.
    if matches!(ty, ResolvedType::Prim(PlanPrim::U8)) {
        let src_mem = writer
            .mem_id
            .ok_or_else(|| "stream.write requires memory option".to_owned())?;
        let dst_mem = reader
            .mem_id
            .ok_or_else(|| "stream.read requires memory option".to_owned())?;
        let total = count as usize;
        let mut copied = 0usize;
        let mut tmp = vec![0u8; total.min(STREAM_COPY_CHUNK)];
        while copied < total {
            let chunk_len = (total - copied).min(tmp.len());
            let sp = writer
                .ptr
                .checked_add(copied as u32)
                .ok_or("stream.write pointer overflow")?;
            let dp = reader
                .ptr
                .checked_add(copied as u32)
                .ok_or("stream.read pointer overflow")?;
            if !guest_mem_read(src_mem, sp, &mut tmp[..chunk_len]) {
                return Err("guest memory read fault in stream<u8> copy".to_owned());
            }
            if !guest_mem_write(dst_mem, dp, &tmp[..chunk_len]) {
                return Err("guest memory write fault in stream<u8> copy".to_owned());
            }
            copied += chunk_len;
        }
        return Ok(count);
    }

    // General Canonical ABI element lift + deferred lower.
    let (elem_sz, elem_align) = size_align(ty)?;
    if elem_sz == 0 {
        // Zero-sized Canonical ABI type carries no payload bytes; O(1) transfer.
        return Ok(count);
    }
    if !writer.ptr.is_multiple_of(elem_align) || !reader.ptr.is_multiple_of(elem_align) {
        return Err("misaligned stream buffer pointer".to_owned());
    }
    let lift_ctx = LiftCtx {
        mem_id: writer.mem_id,
        encoding: writer.encoding,
    };
    let mut budget = 16 * 1024 * 1024usize;
    for i in 0..count {
        let off = i
            .checked_mul(elem_sz)
            .ok_or("stream element offset overflow")?;
        let sp = writer
            .ptr
            .checked_add(off)
            .ok_or("stream.write pointer overflow")?;
        let dp = reader
            .ptr
            .checked_add(off)
            .ok_or("stream.read pointer overflow")?;
        let val = lift_value_from_mem(lift_ctx, ty, sp, 0, &mut budget)?;
        deferred.push(DeferredLowerResult {
            sink: CallerResultSink {
                mem_id: reader.mem_id,
                realloc_slot: reader.realloc_slot,
                encoding: reader.encoding,
                retptr: dp,
                result_ty: Some(ty.clone()),
            },
            val,
        });
    }
    Ok(count)
}
