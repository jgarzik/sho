//! Non-blocking `sho.ring_enter` state machine for WASI 0.3 outbound HTTP
//! (`wasi:http/client@0.3.send`), multiplexed by [`AsyncState::poll_ring`].
//!
//! Ensures an in-flight outbound HTTP request never blocks concurrent incoming
//! HTTP requests or sibling async tasks running in the same component instance.

use sho_http::MAX_HTTP_HEADER_BYTES;

use crate::host::{
    GuestCqe, GuestSqe, IO_POLL_ERR, IO_POLL_HUP, IO_POLL_IN, IO_POLL_OUT, IO_POLL_RDHUP,
    MAX_IO_CHUNK_BYTES, NET_AF_INET, NET_AF_INET6, NET_RECV_NONBLOCK, NET_SEND_NONBLOCK,
    NET_SOCK_STREAM, OP_DNS_RESOLVE, OP_IO_POLL, OP_NET_CONNECT, OP_TIMEOUT, RING_EIO, RING_ELIMIT,
    RING_EPERM, ring_enter,
};
use crate::ops::close_cap_quiet;
use crate::ops::http::{
    HTTP_ERR_CONNECTION_READ_TIMEOUT, HTTP_ERR_CONNECTION_REFUSED, HTTP_ERR_CONNECTION_TERMINATED,
    HTTP_ERR_CONNECTION_TIMEOUT, HTTP_ERR_DESTINATION_IP_PROHIBITED, HTTP_ERR_DNS_ERROR,
    HTTP_ERR_DNS_TIMEOUT, HTTP_ERR_HTTP_PROTOCOL_ERROR, HTTP_ERR_HTTP_REQUEST_DENIED,
    HTTP_ERR_HTTP_REQUEST_URI_INVALID, HTTP_ERR_TLS_PROTOCOL_ERROR, MAX_HTTP_BODY_BYTES,
    ParsedHttpResponse, is_response_framing_complete, is_valid_http_uri_part, parse_authority,
    parse_http1_response_checked, parse_ip_literal_wire, serialize_http1_request, tls_client_close,
    tls_client_new, tls_feed,
};
use crate::ops::net::{
    encode_msg_addr_desc, parse_dns_wire_addrs, socket_open, socket_recv, socket_send,
};
use crate::resources::{HostResource, HttpMethod, HttpScheme, PendingHttpRequest, ResourceTable};

use super::{AsyncState, CallerResultSink, PendingRingOp, SUBTASK_RETURNED, SubtaskEntry};

const TLS_PLAIN_CHUNK_BYTES: usize = 512 * 1024;
const POLL_READ_MASK: u16 = IO_POLL_IN | IO_POLL_HUP | IO_POLL_RDHUP | IO_POLL_ERR;

#[derive(Debug)]
enum HttpClientStage {
    ResolvingDns {
        out_buf: Box<[u8; 4096]>,
    },
    Connecting {
        addrs: Vec<Vec<u8>>,
        idx: usize,
        sock_cap: u32,
    },
    PlainSending {
        sock_cap: u32,
        send_off: usize,
    },
    PlainReceiving {
        sock_cap: u32,
        resp: Vec<u8>,
    },
    TlsHandshake {
        sock_cap: u32,
        tls_id: u32,
        pending_send: Vec<u8>,
        send_off: usize,
        resp: Vec<u8>,
        peer_eof: bool,
    },
    TlsSending {
        sock_cap: u32,
        tls_id: u32,
        req_off: usize,
        pending_send: Vec<u8>,
        send_off: usize,
        resp: Vec<u8>,
        peer_eof: bool,
    },
    TlsReceiving {
        sock_cap: u32,
        tls_id: u32,
        pending_send: Vec<u8>,
        send_off: usize,
        resp: Vec<u8>,
        peer_eof: bool,
    },
}

/// Active non-blocking outbound HTTP/1.1 (+ optional brokered TLS) client
/// operation owned by [`AsyncState`] and keyed by its waitable subtask handle.
#[derive(Debug)]
pub struct AsyncHttpClientOp {
    svc_handle: u32,
    host: String,
    port: u16,
    is_https: bool,
    is_head: bool,
    wire_req: Vec<u8>,
    connect_timeout: Option<u64>,
    first_byte_timeout: Option<u64>,
    between_bytes_timeout: Option<u64>,
    stage: HttpClientStage,
    io_ud: Option<u64>,
    timer_ud: Option<u64>,
}

enum StepAction {
    Wait {
        sqe: GuestSqe,
        timeout_ns: Option<u64>,
    },
    Done(Result<ParsedHttpResponse, u8>),
}

impl AsyncHttpClientOp {
    fn close_transport(&mut self) {
        match &mut self.stage {
            HttpClientStage::ResolvingDns { .. } => {}
            HttpClientStage::Connecting { sock_cap, .. }
            | HttpClientStage::PlainSending { sock_cap, .. }
            | HttpClientStage::PlainReceiving { sock_cap, .. } => {
                if *sock_cap != 0 {
                    close_cap_quiet(*sock_cap);
                    *sock_cap = 0;
                }
            }
            HttpClientStage::TlsHandshake {
                sock_cap, tls_id, ..
            }
            | HttpClientStage::TlsSending {
                sock_cap, tls_id, ..
            }
            | HttpClientStage::TlsReceiving {
                sock_cap, tls_id, ..
            } => {
                if *tls_id != 0 {
                    if let Some(alert) = tls_client_close(self.svc_handle, *tls_id)
                        && *sock_cap != 0
                    {
                        let _ = socket_send(*sock_cap, &alert, NET_SEND_NONBLOCK);
                    }
                    *tls_id = 0;
                }
                if *sock_cap != 0 {
                    close_cap_quiet(*sock_cap);
                    *sock_cap = 0;
                }
            }
        }
    }

    fn timeout_err(&self) -> u8 {
        match self.stage {
            HttpClientStage::ResolvingDns { .. } => HTTP_ERR_DNS_TIMEOUT,
            HttpClientStage::Connecting { .. } => HTTP_ERR_CONNECTION_TIMEOUT,
            _ => HTTP_ERR_CONNECTION_READ_TIMEOUT,
        }
    }

    /// Extracts the DNS output buffer only when in `ResolvingDns`, leaving all
    /// other stages intact so `close_transport` still closes open sockets and
    /// TLS sessions.
    fn take_dns_out_buf(&mut self) -> Option<Box<[u8; 4096]>> {
        if !matches!(self.stage, HttpClientStage::ResolvingDns { .. }) {
            return None;
        }
        match core::mem::replace(
            &mut self.stage,
            HttpClientStage::PlainSending {
                sock_cap: 0,
                send_off: 0,
            },
        ) {
            HttpClientStage::ResolvingDns { out_buf } => Some(out_buf),
            _ => None,
        }
    }

    /// Returns true if a timed-out `Connecting` stage has another resolved
    /// candidate address to try.
    fn has_next_connect_addr(&self) -> bool {
        matches!(
            &self.stage,
            HttpClientStage::Connecting { addrs, idx, .. } if *idx + 1 < addrs.len()
        )
    }

    /// Closes the timed-out connecting socket and advances to the next
    /// resolved candidate address, if any remain.
    fn try_connect_next_after_timeout(&mut self) -> Option<StepAction> {
        if !self.has_next_connect_addr() {
            return None;
        }
        let HttpClientStage::Connecting {
            addrs,
            idx,
            sock_cap,
        } = core::mem::replace(
            &mut self.stage,
            HttpClientStage::PlainSending {
                sock_cap: 0,
                send_off: 0,
            },
        )
        else {
            return None;
        };
        if sock_cap != 0 {
            close_cap_quiet(sock_cap);
        }
        Some(self.start_connect_from(addrs, idx + 1, HTTP_ERR_CONNECTION_TIMEOUT))
    }

    /// Opens the next candidate address in `addrs[start_idx..]` and prepares an
    /// `OP_NET_CONNECT` SQE.
    fn start_connect_from(
        &mut self,
        addrs: Vec<Vec<u8>>,
        start_idx: usize,
        mut last_err: u8,
    ) -> StepAction {
        for idx in start_idx..addrs.len() {
            let wire = &addrs[idx];
            let af = match wire.first().copied() {
                Some(1) => NET_AF_INET,
                Some(2) => NET_AF_INET6,
                _ => continue,
            };
            let sock_cap = match socket_open(af | NET_SOCK_STREAM) {
                Ok(cap) => cap,
                Err(scqe) => {
                    last_err = if scqe.status == RING_EPERM {
                        HTTP_ERR_DESTINATION_IP_PROHIBITED
                    } else {
                        HTTP_ERR_CONNECTION_REFUSED
                    };
                    continue;
                }
            };
            let sqe = GuestSqe {
                opcode: OP_NET_CONNECT,
                handle: sock_cap,
                ptr: wire.as_ptr() as u32,
                len: wire.len() as u32,
                ..GuestSqe::default()
            };
            self.stage = HttpClientStage::Connecting {
                addrs,
                idx,
                sock_cap,
            };
            return StepAction::Wait {
                sqe,
                timeout_ns: self.connect_timeout,
            };
        }
        StepAction::Done(Err(last_err))
    }

    /// Advances the state machine non-blockingly until it either needs a ring
    /// `OP_IO_POLL` / `OP_NET_CONNECT` / `OP_DNS_RESOLVE` wait or completes.
    fn pump(&mut self, cqe: Option<GuestCqe>) -> StepAction {
        let mut pending_cqe = cqe;
        loop {
            match &mut self.stage {
                HttpClientStage::ResolvingDns { out_buf } => {
                    let Some(c) = pending_cqe.take() else {
                        return StepAction::Wait {
                            sqe: GuestSqe {
                                opcode: OP_DNS_RESOLVE,
                                flags: 0,
                                ptr: 0,
                                len: 16,
                                arg: u64::from(self.port),
                                ..GuestSqe::default()
                            },
                            timeout_ns: self.connect_timeout,
                        };
                    };
                    if c.status < 0 {
                        let err = if c.status == RING_EPERM {
                            HTTP_ERR_HTTP_REQUEST_DENIED
                        } else {
                            HTTP_ERR_DNS_ERROR
                        };
                        return StepAction::Done(Err(err));
                    }
                    let n = (c.status as usize).min(out_buf.len());
                    let addrs = parse_dns_wire_addrs(&out_buf[..n]);
                    if addrs.is_empty() {
                        return StepAction::Done(Err(HTTP_ERR_DNS_ERROR));
                    }
                    return self.start_connect_from(addrs, 0, HTTP_ERR_CONNECTION_REFUSED);
                }
                HttpClientStage::Connecting { .. } => {
                    let Some(c) = pending_cqe.take() else {
                        unreachable!("Connecting always waits for OP_NET_CONNECT CQE");
                    };
                    let HttpClientStage::Connecting {
                        addrs,
                        idx,
                        sock_cap,
                    } = core::mem::replace(
                        &mut self.stage,
                        HttpClientStage::PlainSending {
                            sock_cap: 0,
                            send_off: 0,
                        },
                    )
                    else {
                        unreachable!();
                    };
                    if c.status < 0 {
                        close_cap_quiet(sock_cap);
                        if c.status == RING_ELIMIT {
                            return StepAction::Done(Err(HTTP_ERR_CONNECTION_TERMINATED));
                        }
                        let err = if c.status == RING_EPERM {
                            HTTP_ERR_DESTINATION_IP_PROHIBITED
                        } else {
                            HTTP_ERR_CONNECTION_REFUSED
                        };
                        return self.start_connect_from(addrs, idx + 1, err);
                    }
                    if self.is_https {
                        let tls_id = match tls_client_new(self.svc_handle, &self.host) {
                            Ok(id) => id,
                            Err(code) => {
                                close_cap_quiet(sock_cap);
                                return StepAction::Done(Err(code));
                            }
                        };
                        let (hs_done, peer_eof, p0, c0) =
                            match tls_feed(self.svc_handle, tls_id, &[], &[]) {
                                Ok(v) => v,
                                Err(code) => {
                                    let _ = tls_client_close(self.svc_handle, tls_id);
                                    close_cap_quiet(sock_cap);
                                    return StepAction::Done(Err(code));
                                }
                            };
                        if hs_done {
                            self.stage = HttpClientStage::TlsSending {
                                sock_cap,
                                tls_id,
                                req_off: 0,
                                pending_send: c0,
                                send_off: 0,
                                resp: p0,
                                peer_eof,
                            };
                        } else {
                            self.stage = HttpClientStage::TlsHandshake {
                                sock_cap,
                                tls_id,
                                pending_send: c0,
                                send_off: 0,
                                resp: p0,
                                peer_eof,
                            };
                        }
                    } else {
                        self.stage = HttpClientStage::PlainSending {
                            sock_cap,
                            send_off: 0,
                        };
                    }
                }
                HttpClientStage::PlainSending { sock_cap, send_off } => {
                    if let Some(c) = pending_cqe.take()
                        && c.status < 0
                    {
                        return StepAction::Done(Err(HTTP_ERR_CONNECTION_TERMINATED));
                    }
                    let cap = *sock_cap;
                    while *send_off < self.wire_req.len() {
                        let chunk = (self.wire_req.len() - *send_off).min(MAX_IO_CHUNK_BYTES);
                        match socket_send(
                            cap,
                            &self.wire_req[*send_off..*send_off + chunk],
                            NET_SEND_NONBLOCK,
                        ) {
                            Ok(0) => return StepAction::Done(Err(HTTP_ERR_CONNECTION_TERMINATED)),
                            Ok(n) => *send_off += n,
                            Err(c) if c.status == RING_EIO && (c.aux == 11 || c.aux == 4) => {
                                return StepAction::Wait {
                                    sqe: GuestSqe {
                                        opcode: OP_IO_POLL,
                                        flags: IO_POLL_OUT | IO_POLL_ERR | IO_POLL_HUP,
                                        handle: cap,
                                        ..GuestSqe::default()
                                    },
                                    timeout_ns: self.first_byte_timeout,
                                };
                            }
                            Err(_) => return StepAction::Done(Err(HTTP_ERR_CONNECTION_TERMINATED)),
                        }
                    }
                    self.stage = HttpClientStage::PlainReceiving {
                        sock_cap: cap,
                        resp: Vec::with_capacity(4096),
                    };
                }
                HttpClientStage::PlainReceiving { sock_cap, resp } => {
                    if let Some(c) = pending_cqe.take()
                        && c.status < 0
                    {
                        return StepAction::Done(Err(HTTP_ERR_CONNECTION_TERMINATED));
                    }
                    let cap = *sock_cap;
                    let mut buf = [0u8; 16_384];
                    loop {
                        match socket_recv(cap, &mut buf, NET_RECV_NONBLOCK) {
                            Ok(0) => {
                                let parsed = parse_http1_response_checked(resp, true, self.is_head);
                                return StepAction::Done(parsed);
                            }
                            Ok(n) => {
                                if resp.len().saturating_add(n)
                                    > MAX_HTTP_HEADER_BYTES + MAX_HTTP_BODY_BYTES
                                {
                                    return StepAction::Done(Err(HTTP_ERR_HTTP_PROTOCOL_ERROR));
                                }
                                resp.extend_from_slice(&buf[..n]);
                                if is_response_framing_complete(resp, self.is_head) {
                                    let parsed =
                                        parse_http1_response_checked(resp, true, self.is_head);
                                    return StepAction::Done(parsed);
                                }
                            }
                            Err(c) if c.status == RING_EIO && (c.aux == 11 || c.aux == 4) => {
                                let timeout_ns = if resp.is_empty() {
                                    self.first_byte_timeout
                                } else {
                                    self.between_bytes_timeout
                                };
                                return StepAction::Wait {
                                    sqe: GuestSqe {
                                        opcode: OP_IO_POLL,
                                        flags: POLL_READ_MASK,
                                        handle: cap,
                                        ..GuestSqe::default()
                                    },
                                    timeout_ns,
                                };
                            }
                            Err(_) => return StepAction::Done(Err(HTTP_ERR_CONNECTION_TERMINATED)),
                        }
                    }
                }
                HttpClientStage::TlsHandshake {
                    sock_cap,
                    tls_id,
                    pending_send,
                    send_off,
                    resp,
                    peer_eof,
                } => {
                    if let Some(c) = pending_cqe.take()
                        && c.status < 0
                    {
                        return StepAction::Done(Err(HTTP_ERR_TLS_PROTOCOL_ERROR));
                    }
                    let cap = *sock_cap;
                    if let Some(action) = drain_nonblock_send(
                        cap,
                        pending_send,
                        send_off,
                        self.first_byte_timeout,
                        HTTP_ERR_TLS_PROTOCOL_ERROR,
                    ) {
                        return action;
                    }
                    if *peer_eof {
                        return StepAction::Done(Err(HTTP_ERR_TLS_PROTOCOL_ERROR));
                    }
                    let mut buf = [0u8; 16_384];
                    match socket_recv(cap, &mut buf, NET_RECV_NONBLOCK) {
                        Ok(0) => return StepAction::Done(Err(HTTP_ERR_TLS_PROTOCOL_ERROR)),
                        Ok(n) => {
                            let (done, eof, plain, cipher) =
                                match tls_feed(self.svc_handle, *tls_id, &[], &buf[..n]) {
                                    Ok(v) => v,
                                    Err(code) => return StepAction::Done(Err(code)),
                                };
                            resp.extend_from_slice(&plain);
                            if !cipher.is_empty() {
                                pending_send.clear();
                                pending_send.extend_from_slice(&cipher);
                                *send_off = 0;
                            }
                            *peer_eof = eof;
                            if done {
                                let tid = *tls_id;
                                let ps = core::mem::take(pending_send);
                                let so = *send_off;
                                let r = core::mem::take(resp);
                                let pe = *peer_eof;
                                self.stage = HttpClientStage::TlsSending {
                                    sock_cap: cap,
                                    tls_id: tid,
                                    req_off: 0,
                                    pending_send: ps,
                                    send_off: so,
                                    resp: r,
                                    peer_eof: pe,
                                };
                            }
                        }
                        Err(c) if c.status == RING_EIO && (c.aux == 11 || c.aux == 4) => {
                            return StepAction::Wait {
                                sqe: GuestSqe {
                                    opcode: OP_IO_POLL,
                                    flags: POLL_READ_MASK,
                                    handle: cap,
                                    ..GuestSqe::default()
                                },
                                timeout_ns: self.first_byte_timeout,
                            };
                        }
                        Err(_) => return StepAction::Done(Err(HTTP_ERR_TLS_PROTOCOL_ERROR)),
                    }
                }
                HttpClientStage::TlsSending {
                    sock_cap,
                    tls_id,
                    req_off,
                    pending_send,
                    send_off,
                    resp,
                    peer_eof,
                } => {
                    if let Some(c) = pending_cqe.take()
                        && c.status < 0
                    {
                        return StepAction::Done(Err(HTTP_ERR_CONNECTION_TERMINATED));
                    }
                    let cap = *sock_cap;
                    if let Some(action) = drain_nonblock_send(
                        cap,
                        pending_send,
                        send_off,
                        self.first_byte_timeout,
                        HTTP_ERR_CONNECTION_TERMINATED,
                    ) {
                        return action;
                    }
                    if *req_off < self.wire_req.len() && !*peer_eof {
                        let end = (*req_off + TLS_PLAIN_CHUNK_BYTES).min(self.wire_req.len());
                        let (_, eof, plain, cipher) = match tls_feed(
                            self.svc_handle,
                            *tls_id,
                            &self.wire_req[*req_off..end],
                            &[],
                        ) {
                            Ok(v) => v,
                            Err(code) => return StepAction::Done(Err(code)),
                        };
                        *req_off = end;
                        if resp.len().saturating_add(plain.len())
                            > MAX_HTTP_HEADER_BYTES + MAX_HTTP_BODY_BYTES
                        {
                            return StepAction::Done(Err(HTTP_ERR_HTTP_PROTOCOL_ERROR));
                        }
                        resp.extend_from_slice(&plain);
                        if !cipher.is_empty() {
                            pending_send.clear();
                            pending_send.extend_from_slice(&cipher);
                            *send_off = 0;
                        }
                        if eof {
                            *peer_eof = true;
                        }
                        continue;
                    }
                    let tid = *tls_id;
                    let ps = core::mem::take(pending_send);
                    let so = *send_off;
                    let r = core::mem::take(resp);
                    let pe = *peer_eof;
                    self.stage = HttpClientStage::TlsReceiving {
                        sock_cap: cap,
                        tls_id: tid,
                        pending_send: ps,
                        send_off: so,
                        resp: r,
                        peer_eof: pe,
                    };
                }
                HttpClientStage::TlsReceiving {
                    sock_cap,
                    tls_id,
                    pending_send,
                    send_off,
                    resp,
                    peer_eof,
                } => {
                    if let Some(c) = pending_cqe.take()
                        && c.status < 0
                    {
                        return StepAction::Done(Err(HTTP_ERR_CONNECTION_TERMINATED));
                    }
                    let cap = *sock_cap;
                    if let Some(action) = drain_nonblock_send(
                        cap,
                        pending_send,
                        send_off,
                        self.between_bytes_timeout,
                        HTTP_ERR_CONNECTION_TERMINATED,
                    ) {
                        return action;
                    }
                    if *peer_eof || is_response_framing_complete(resp, self.is_head) {
                        let parsed = parse_http1_response_checked(resp, *peer_eof, self.is_head);
                        return StepAction::Done(parsed);
                    }
                    let mut buf = [0u8; 16_384];
                    match socket_recv(cap, &mut buf, NET_RECV_NONBLOCK) {
                        Ok(0) => {
                            let parsed =
                                parse_http1_response_checked(resp, *peer_eof, self.is_head);
                            return StepAction::Done(parsed);
                        }
                        Ok(n) => {
                            let (_, eof, plain, cipher) =
                                match tls_feed(self.svc_handle, *tls_id, &[], &buf[..n]) {
                                    Ok(v) => v,
                                    Err(code) => return StepAction::Done(Err(code)),
                                };
                            if resp.len().saturating_add(plain.len())
                                > MAX_HTTP_HEADER_BYTES + MAX_HTTP_BODY_BYTES
                            {
                                return StepAction::Done(Err(HTTP_ERR_HTTP_PROTOCOL_ERROR));
                            }
                            resp.extend_from_slice(&plain);
                            if !cipher.is_empty() {
                                pending_send.clear();
                                pending_send.extend_from_slice(&cipher);
                                *send_off = 0;
                            }
                            *peer_eof = eof;
                        }
                        Err(c) if c.status == RING_EIO && (c.aux == 11 || c.aux == 4) => {
                            let timeout_ns = if resp.is_empty() {
                                self.first_byte_timeout
                            } else {
                                self.between_bytes_timeout
                            };
                            return StepAction::Wait {
                                sqe: GuestSqe {
                                    opcode: OP_IO_POLL,
                                    flags: POLL_READ_MASK,
                                    handle: cap,
                                    ..GuestSqe::default()
                                },
                                timeout_ns,
                            };
                        }
                        Err(_) => return StepAction::Done(Err(HTTP_ERR_CONNECTION_TERMINATED)),
                    }
                }
            }
        }
    }
}

fn drain_nonblock_send(
    cap: u32,
    pending_send: &mut Vec<u8>,
    send_off: &mut usize,
    timeout_ns: Option<u64>,
    err_code: u8,
) -> Option<StepAction> {
    while *send_off < pending_send.len() {
        let chunk = (pending_send.len() - *send_off).min(MAX_IO_CHUNK_BYTES);
        match socket_send(
            cap,
            &pending_send[*send_off..*send_off + chunk],
            NET_SEND_NONBLOCK,
        ) {
            Ok(0) => return Some(StepAction::Done(Err(err_code))),
            Ok(n) => *send_off += n,
            Err(c) if c.status == RING_EIO && (c.aux == 11 || c.aux == 4) => {
                return Some(StepAction::Wait {
                    sqe: GuestSqe {
                        opcode: OP_IO_POLL,
                        flags: IO_POLL_OUT | IO_POLL_ERR | IO_POLL_HUP,
                        handle: cap,
                        ..GuestSqe::default()
                    },
                    timeout_ns,
                });
            }
            Err(_) => return Some(StepAction::Done(Err(err_code))),
        }
    }
    if !pending_send.is_empty() {
        pending_send.clear();
        *send_off = 0;
    }
    None
}

impl AsyncState {
    /// Starts a new non-blocking outbound HTTP request, returning `Ok(None)` if
    /// it completed immediately (result already written to `sink`) or
    /// `Ok(Some(sub_h))` if it is now in-flight on `sho.ring_enter`.
    pub fn spawn_http_client_subtask(
        &mut self,
        svc_handle: u32,
        pending: PendingHttpRequest,
        body: Vec<u8>,
        trailers: Option<Vec<(String, Vec<u8>)>>,
        sink: CallerResultSink,
        resources: &mut ResourceTable,
    ) -> Result<Option<u32>, String> {
        let sub_h = self.alloc_handle()?;
        self.subtasks.insert(
            sub_h,
            SubtaskEntry {
                handle: sub_h,
                child_task_id: None,
                state: super::SUBTASK_STARTED,
                waitable_set: None,
                pending_event: None,
                dropped: false,
                caller_sink: Some(sink),
                host_result: None,
                ring_user_data: None,
            },
        );
        let finished_now = self
            .start_http_client_on_subtask(sub_h, svc_handle, pending, body, trailers, resources)?;
        if finished_now {
            // Completed immediately before returning to caller: remove the
            // transient subtask handle so caller gets `SUBTASK_RETURNED`.
            self.subtasks.remove(&sub_h);
            Ok(None)
        } else {
            Ok(Some(sub_h))
        }
    }

    /// Starts non-blocking outbound HTTP I/O on an already-allocated waitable
    /// subtask handle (used both by `spawn_http_client_subtask` and when a
    /// streaming `HostStreamConsumer::HttpClientSend` body closes).
    ///
    /// Returns `Ok(true)` if the HTTP operation already completed and wrote its
    /// result into the subtask's `caller_sink`.
    pub(super) fn start_http_client_on_subtask(
        &mut self,
        sub_h: u32,
        svc_handle: u32,
        pending: PendingHttpRequest,
        body: Vec<u8>,
        trailers: Option<Vec<(String, Vec<u8>)>>,
        resources: &mut ResourceTable,
    ) -> Result<bool, String> {
        let is_https = match &pending.scheme {
            None | Some(HttpScheme::Http) => false,
            Some(HttpScheme::Https) => true,
            Some(HttpScheme::Other(_)) => {
                self.complete_http_client_subtask(
                    sub_h,
                    Err(HTTP_ERR_HTTP_REQUEST_URI_INVALID),
                    resources,
                )?;
                return Ok(true);
            }
        };
        let Some(authority) = pending.authority.as_deref() else {
            self.complete_http_client_subtask(
                sub_h,
                Err(HTTP_ERR_HTTP_REQUEST_URI_INVALID),
                resources,
            )?;
            return Ok(true);
        };
        if !is_valid_http_uri_part(authority) {
            self.complete_http_client_subtask(
                sub_h,
                Err(HTTP_ERR_HTTP_REQUEST_URI_INVALID),
                resources,
            )?;
            return Ok(true);
        }
        let default_port = if is_https { 443 } else { 80 };
        let (host, port) = match parse_authority(authority, default_port) {
            Ok(v) => v,
            Err(code) => {
                self.complete_http_client_subtask(sub_h, Err(code), resources)?;
                return Ok(true);
            }
        };
        let path = pending.path_with_query.as_deref().unwrap_or("/");
        if (!path.starts_with('/') && path != "*") || !is_valid_http_uri_part(path) {
            self.complete_http_client_subtask(
                sub_h,
                Err(HTTP_ERR_HTTP_REQUEST_URI_INVALID),
                resources,
            )?;
            return Ok(true);
        }
        let is_head = pending.method == HttpMethod::Head;
        let wire_req =
            serialize_http1_request(&pending, authority, path, &body, trailers.as_deref());

        let mut op = AsyncHttpClientOp {
            svc_handle,
            host: host.clone(),
            port,
            is_https,
            is_head,
            wire_req,
            connect_timeout: pending.connect_timeout,
            first_byte_timeout: pending.first_byte_timeout,
            between_bytes_timeout: pending.between_bytes_timeout,
            stage: HttpClientStage::PlainSending {
                sock_cap: 0,
                send_off: 0,
            },
            io_ud: None,
            timer_ud: None,
        };

        let first_action = if let Some(lit) = parse_ip_literal_wire(&host, port) {
            op.start_connect_from(vec![lit], 0, HTTP_ERR_CONNECTION_REFUSED)
        } else {
            op.stage = HttpClientStage::ResolvingDns {
                out_buf: Box::new([0u8; 4096]),
            };
            op.pump(None)
        };

        self.http_client_ops.insert(sub_h, op);
        self.apply_http_client_action(sub_h, first_action, resources)
    }

    pub(super) fn on_http_client_io_cqe(
        &mut self,
        sub_h: u32,
        cqe: GuestCqe,
        resources: &mut ResourceTable,
    ) -> Result<(), String> {
        let timer_to_cancel = {
            let Some(op) = self.http_client_ops.get_mut(&sub_h) else {
                return Ok(());
            };
            op.io_ud = None;
            op.timer_ud.take()
        };
        if let Some(tud) = timer_to_cancel {
            self.cancel_ring_op(tud);
        }
        let action = {
            let Some(op) = self.http_client_ops.get_mut(&sub_h) else {
                return Ok(());
            };
            op.pump(Some(cqe))
        };
        let _ = self.apply_http_client_action(sub_h, action, resources)?;
        Ok(())
    }

    pub(super) fn on_http_client_timeout_cqe(
        &mut self,
        sub_h: u32,
        cqe: GuestCqe,
        resources: &mut ResourceTable,
    ) -> Result<bool, String> {
        let Some(mut op) = self.http_client_ops.remove(&sub_h) else {
            return Ok(true);
        };
        op.timer_ud = None;
        if cqe.status >= 0 && op.has_next_connect_addr() {
            if let Some(iud) = op.io_ud.take() {
                self.cancel_ring_op(iud);
            }
            if let Some(next_action) = op.try_connect_next_after_timeout() {
                self.http_client_ops.insert(sub_h, op);
                return self.apply_http_client_action(sub_h, next_action, resources);
            }
        }
        let err = if cqe.status < 0 {
            HTTP_ERR_CONNECTION_TERMINATED
        } else {
            op.timeout_err()
        };
        self.cancel_and_cleanup_http_op(op);
        self.complete_http_client_subtask(sub_h, Err(err), resources)?;
        Ok(true)
    }

    pub(super) fn cancel_http_client_subtask(&mut self, sub_h: u32) -> bool {
        let Some(op) = self.http_client_ops.remove(&sub_h) else {
            return false;
        };
        self.cancel_and_cleanup_http_op(op);
        true
    }

    fn cancel_and_cleanup_http_op(&mut self, mut op: AsyncHttpClientOp) {
        if let Some(tud) = op.timer_ud.take() {
            self.cancel_ring_op(tud);
        }
        if let Some(iud) = op.io_ud.take() {
            // Preserve the DNS output buffer until the late CQE settles so the
            // host DNS worker's `CompletedIo::CopyBytes` never writes to freed memory.
            if let Some(out_buf) = op.take_dns_out_buf() {
                self.orphaned_dns_bufs.insert(iud, out_buf);
            }
            self.cancel_ring_op(iud);
        }
        op.close_transport();
    }

    fn apply_http_client_action(
        &mut self,
        sub_h: u32,
        mut action: StepAction,
        resources: &mut ResourceTable,
    ) -> Result<bool, String> {
        loop {
            match action {
                StepAction::Done(outcome) => {
                    if let Some(mut op) = self.http_client_ops.remove(&sub_h) {
                        if let Some(tud) = op.timer_ud.take() {
                            self.cancel_ring_op(tud);
                        }
                        op.close_transport();
                    }
                    self.complete_http_client_subtask(sub_h, outcome, resources)?;
                    return Ok(true);
                }
                StepAction::Wait {
                    mut sqe,
                    timeout_ns,
                } => {
                    let io_ud = self.alloc_ring_ud();
                    sqe.user_data = io_ud;
                    let dns_desc = if sqe.opcode == OP_DNS_RESOLVE {
                        if let Some(op) = self.http_client_ops.get_mut(&sub_h)
                            && let HttpClientStage::ResolvingDns { out_buf } = &mut op.stage
                        {
                            Some(encode_msg_addr_desc(
                                op.host.as_ptr() as u32,
                                op.host.len() as u32,
                                out_buf.as_mut_ptr() as u32,
                                out_buf.len() as u32,
                            ))
                        } else {
                            None
                        }
                    } else {
                        None
                    };
                    if let Some(ref desc) = dns_desc {
                        sqe.ptr = desc.as_ptr() as u32;
                    }

                    let mut sqes = Vec::with_capacity(2);
                    sqes.push(sqe);
                    let timer_ud = timeout_ns.map(|ns| {
                        let tud = self.alloc_ring_ud();
                        sqes.push(GuestSqe {
                            opcode: OP_TIMEOUT,
                            arg: ns,
                            user_data: tud,
                            ..GuestSqe::default()
                        });
                        tud
                    });

                    let mut cqes = [GuestCqe::default(); 8];
                    let n = ring_enter(&sqes, &mut cqes, 0);
                    if n < 0 {
                        if let Some(mut op) = self.http_client_ops.remove(&sub_h) {
                            op.close_transport();
                        }
                        self.complete_http_client_subtask(
                            sub_h,
                            Err(HTTP_ERR_CONNECTION_TERMINATED),
                            resources,
                        )?;
                        return Ok(true);
                    }

                    // Separate immediate synchronous completions for this op
                    // from unrelated completions (which are stashed for poll_ring).
                    // Drain all currently ready CQEs so a freshly pushed RING_ELIMIT
                    // CQE is never hidden behind >8 older completions.
                    let mut count = (n as usize).min(cqes.len());
                    let mut sync_io_cqe: Option<GuestCqe> = None;
                    let mut sync_timer_cqe: Option<GuestCqe> = None;
                    loop {
                        for &cqe in &cqes[..count] {
                            if cqe.user_data == io_ud {
                                sync_io_cqe = Some(cqe);
                            } else if Some(cqe.user_data) == timer_ud {
                                sync_timer_cqe = Some(cqe);
                            } else {
                                crate::host::stash_async_cqe(cqe);
                            }
                        }
                        if count < cqes.len() {
                            break;
                        }
                        let more = ring_enter(&[], &mut cqes, 0);
                        if more <= 0 {
                            break;
                        }
                        count = (more as usize).min(cqes.len());
                    }

                    if sync_io_cqe.is_none() && sync_timer_cqe.is_none() {
                        if let Some(op) = self.http_client_ops.get_mut(&sub_h) {
                            op.io_ud = Some(io_ud);
                            op.timer_ud = timer_ud;
                        }
                        self.pending_ring_ops.insert(
                            io_ud,
                            PendingRingOp::HttpClientIo {
                                subtask_handle: sub_h,
                            },
                        );
                        if let Some(tud) = timer_ud {
                            self.pending_ring_ops.insert(
                                tud,
                                PendingRingOp::HttpClientTimeout {
                                    subtask_handle: sub_h,
                                },
                            );
                        }
                        return Ok(false);
                    }

                    if let Some(io_cqe) = sync_io_cqe {
                        if let Some(tud) = timer_ud
                            && sync_timer_cqe.is_none()
                        {
                            self.cancel_ring_op(tud);
                        }
                        let Some(op) = self.http_client_ops.get_mut(&sub_h) else {
                            return Ok(true);
                        };
                        action = op.pump(Some(io_cqe));
                        continue;
                    }

                    // Only the timer completed synchronously (e.g. rejected with
                    // RING_ELIMIT or 0ns expiry) while `io_ud` remains in flight.
                    let timer_cqe = sync_timer_cqe.expect("checked above");
                    if let Some(op) = self.http_client_ops.get_mut(&sub_h) {
                        op.io_ud = Some(io_ud);
                    }
                    self.pending_ring_ops.insert(
                        io_ud,
                        PendingRingOp::HttpClientIo {
                            subtask_handle: sub_h,
                        },
                    );
                    return self.on_http_client_timeout_cqe(sub_h, timer_cqe, resources);
                }
            }
        }
    }

    pub(super) fn complete_http_client_subtask(
        &mut self,
        sub_h: u32,
        outcome: Result<ParsedHttpResponse, u8>,
        resources: &mut ResourceTable,
    ) -> Result<(), String> {
        let sink = self
            .subtasks
            .get(&sub_h)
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
        self.transition_subtask(sub_h, SUBTASK_RETURNED);
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn dummy_op(stage: HttpClientStage) -> AsyncHttpClientOp {
        AsyncHttpClientOp {
            svc_handle: 0,
            host: "example.test".to_owned(),
            port: 80,
            is_https: false,
            is_head: false,
            wire_req: Vec::new(),
            connect_timeout: Some(1_000_000_000),
            first_byte_timeout: Some(1_000_000_000),
            between_bytes_timeout: Some(1_000_000_000),
            stage,
            io_ud: None,
            timer_ud: None,
        }
    }

    #[test]
    fn http_client_timeout_err_maps_dns_connect_and_read_stages() {
        let dns_op = dummy_op(HttpClientStage::ResolvingDns {
            out_buf: Box::new([0u8; 4096]),
        });
        assert_eq!(dns_op.timeout_err(), HTTP_ERR_DNS_TIMEOUT);

        let conn_op = dummy_op(HttpClientStage::Connecting {
            addrs: Vec::new(),
            idx: 0,
            sock_cap: 0,
        });
        assert_eq!(conn_op.timeout_err(), HTTP_ERR_CONNECTION_TIMEOUT);

        let recv_op = dummy_op(HttpClientStage::PlainReceiving {
            sock_cap: 0,
            resp: Vec::new(),
        });
        assert_eq!(recv_op.timeout_err(), HTTP_ERR_CONNECTION_READ_TIMEOUT);
    }

    #[test]
    fn http_client_rejected_poll_cqe_terminates_without_rearming() {
        let rejected = GuestCqe::err(1, RING_ELIMIT);
        let cases: [(HttpClientStage, u8); 5] = [
            (
                HttpClientStage::PlainSending {
                    sock_cap: 0,
                    send_off: 0,
                },
                HTTP_ERR_CONNECTION_TERMINATED,
            ),
            (
                HttpClientStage::PlainReceiving {
                    sock_cap: 0,
                    resp: Vec::new(),
                },
                HTTP_ERR_CONNECTION_TERMINATED,
            ),
            (
                HttpClientStage::TlsHandshake {
                    sock_cap: 0,
                    tls_id: 0,
                    pending_send: Vec::new(),
                    send_off: 0,
                    resp: Vec::new(),
                    peer_eof: false,
                },
                HTTP_ERR_TLS_PROTOCOL_ERROR,
            ),
            (
                HttpClientStage::TlsSending {
                    sock_cap: 0,
                    tls_id: 0,
                    req_off: 0,
                    pending_send: Vec::new(),
                    send_off: 0,
                    resp: Vec::new(),
                    peer_eof: false,
                },
                HTTP_ERR_CONNECTION_TERMINATED,
            ),
            (
                HttpClientStage::TlsReceiving {
                    sock_cap: 0,
                    tls_id: 0,
                    pending_send: Vec::new(),
                    send_off: 0,
                    resp: Vec::new(),
                    peer_eof: false,
                },
                HTTP_ERR_CONNECTION_TERMINATED,
            ),
        ];

        for (stage, expected_err) in cases {
            let mut op = dummy_op(stage);
            match op.pump(Some(rejected)) {
                StepAction::Done(Err(code)) => assert_eq!(code, expected_err),
                StepAction::Done(Ok(_)) => panic!("expected Err({expected_err}), got Ok"),
                StepAction::Wait { .. } => panic!("rejected poll CQE must not re-arm"),
            }
        }
    }

    #[test]
    fn http_client_take_dns_buf_preserves_transport_handles() {
        let mut dns_op = dummy_op(HttpClientStage::ResolvingDns {
            out_buf: Box::new([0u8; 4096]),
        });
        assert!(dns_op.take_dns_out_buf().is_some());

        let mut plain_op = dummy_op(HttpClientStage::PlainReceiving {
            sock_cap: 42,
            resp: Vec::new(),
        });
        assert!(plain_op.take_dns_out_buf().is_none());
        assert!(matches!(
            plain_op.stage,
            HttpClientStage::PlainReceiving { sock_cap: 42, .. }
        ));

        let mut tls_op = dummy_op(HttpClientStage::TlsReceiving {
            sock_cap: 99,
            tls_id: 7,
            pending_send: Vec::new(),
            send_off: 0,
            resp: Vec::new(),
            peer_eof: false,
        });
        assert!(tls_op.take_dns_out_buf().is_none());
        assert!(matches!(
            tls_op.stage,
            HttpClientStage::TlsReceiving {
                sock_cap: 99,
                tls_id: 7,
                ..
            }
        ));
    }

    #[test]
    fn http_client_connect_timeout_advances_to_next_addr() {
        let mut single = dummy_op(HttpClientStage::Connecting {
            addrs: vec![vec![1, 127, 0, 0, 1, 0, 80]],
            idx: 0,
            sock_cap: 0,
        });
        assert!(single.try_connect_next_after_timeout().is_none());

        // Second candidate has an unknown address family tag so start_connect_from
        // deterministically skips it and surfaces HTTP_ERR_CONNECTION_TIMEOUT.
        let mut multi = dummy_op(HttpClientStage::Connecting {
            addrs: vec![vec![1, 127, 0, 0, 1, 0, 80], vec![99]],
            idx: 0,
            sock_cap: 0,
        });
        match multi.try_connect_next_after_timeout() {
            Some(StepAction::Done(Err(code))) => assert_eq!(code, HTTP_ERR_CONNECTION_TIMEOUT),
            Some(StepAction::Done(Ok(_))) => panic!("unexpected Ok on invalid candidate"),
            Some(StepAction::Wait { .. }) => panic!("unexpected Wait on invalid candidate"),
            None => panic!("expected failover attempt to run"),
        }
    }

    #[test]
    fn http_client_rejects_smuggled_uri_parts() {
        assert!(is_valid_http_uri_part("example.com:8080"));
        assert!(is_valid_http_uri_part("/api/v1?a=1&b=2"));
        assert!(!is_valid_http_uri_part("/foo HTTP/1.1\r\nX-Evil: 1"));
        assert!(!is_valid_http_uri_part("example.com\r\nHost: evil.com"));
        assert!(!is_valid_http_uri_part("/bad path"));
        assert!(!is_valid_http_uri_part("/bad\0path"));
    }
}
