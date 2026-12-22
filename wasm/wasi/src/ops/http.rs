//! Shared HTTP/1.1 + TLS wire transport, header validation, and server
//! listener primitives used by WASI 0.2 (`http`), WASI 0.3 (`http03`),
//! `async_abi`, and `serve`.

use sho_abi::broker::{SVC_TLS_CLIENT_NEW, SVC_TLS_CLOSE, SVC_TLS_FEED};
use sho_http::MAX_HTTP_HEADER_BYTES;

use crate::host::{
    GuestSqe, IO_POLL_ERR, IO_POLL_HUP, IO_POLL_IN, IO_POLL_RDHUP, MAX_IO_CHUNK_BYTES, NET_AF_INET,
    NET_AF_INET6, NET_OPT_REUSEADDR, NET_OPT_REUSEPORT, NET_RECV_NONBLOCK, NET_SOCK_STREAM,
    NET_SOCKOPT_LOCAL_ADDR, OP_IO_POLL, OP_NET_CONNECT, RING_EIO, RING_EPERM, ipc_call,
    ring_submit_one,
};
use crate::ops::clock::monotonic_now_ns;
use crate::ops::net::{
    socket_accept, socket_bind, socket_get_addr, socket_listen, socket_open, socket_recv,
    socket_send, socket_set_opt_i32,
};
use crate::ops::{close_cap_quiet, ring_race_with_timeout};
use crate::resources::{HttpMethod, HttpScheme, PendingHttpRequest};
use crate::sockets::resolve_host_to_wire_addrs;

// `wasi:http/types::header-error` discriminants.
pub const HEADER_ERR_INVALID_SYNTAX: u8 = 0;
pub const HEADER_ERR_FORBIDDEN: u8 = 1;
pub const HEADER_ERR_IMMUTABLE: u8 = 2;

// `wasi:http/types::error-code` discriminants (subset used by client/server).
pub const HTTP_ERR_DNS_TIMEOUT: u8 = 0;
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

pub const MAX_HTTP_HEADERS: usize = 256;
pub const MAX_HTTP_BODY_BYTES: usize = 32 * 1024 * 1024;
const MAX_INTERIM_RESPONSES: usize = 16;

/// Returns `true` iff `s` contains no ASCII control characters (`<= 0x20` or
/// `0x7f`), rejecting CR/LF/SP request-smuggling injections in HTTP/1.1
/// request-target (`path-with-query`) and `Host` (`authority`) fields.
#[inline]
pub fn is_valid_http_uri_part(s: &str) -> bool {
    !s.bytes().any(|b| b <= 0x20 || b == 0x7f)
}
const SERVER_HEADER_TIMEOUT_NS: u64 = 10_000_000_000;
const SERVER_IDLE_TIMEOUT_NS: u64 = 30_000_000_000;

pub type HeaderList = Vec<(String, Vec<u8>)>;
pub type ParsedHttpResponse = (u16, HeaderList, Vec<u8>, Option<HeaderList>);

pub struct ParsedHttpRequest {
    pub method: HttpMethod,
    pub path_with_query: String,
    pub authority: Option<String>,
    pub headers: HeaderList,
    pub body: Vec<u8>,
    pub trailers: Option<HeaderList>,
}

pub enum AcceptError {
    Listener(i32),
    ClientRequest,
}

// ---------------------------------------------------------------------------
// Header validation (delegated to shared `sho-http`)
// ---------------------------------------------------------------------------

pub fn is_valid_header_name(name: &str) -> bool {
    sho_http::is_valid_header_name(name.as_bytes())
}

pub fn is_valid_header_value(val: &[u8]) -> bool {
    sho_http::is_valid_header_value(val)
}

pub fn validate_header_name_mutable(name: &str) -> Result<(), u8> {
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

pub fn validate_header_pair(name: &str, val: &[u8]) -> Result<(), u8> {
    validate_header_name_mutable(name)?;
    if !is_valid_header_value(val) {
        return Err(HEADER_ERR_INVALID_SYNTAX);
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// Authority & IP literal parsing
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

// ---------------------------------------------------------------------------
// HTTP/1.1 client execution (plain TCP + inline broker TLS)
// ---------------------------------------------------------------------------

pub fn execute_http_request(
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
    if !is_valid_http_uri_part(authority) {
        return Err(HTTP_ERR_HTTP_REQUEST_URI_INVALID);
    }
    let default_port = if is_https { 443 } else { 80 };
    let (host, port) = parse_authority(authority, default_port)?;
    let path = req.path_with_query.as_deref().unwrap_or("/");
    if (!path.starts_with('/') && path != "*") || !is_valid_http_uri_part(path) {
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

    let mut connected_cap = None;
    let mut last_err = HTTP_ERR_CONNECTION_REFUSED;
    for wire in &wire_addrs {
        let af = match wire.first().copied() {
            Some(1) => NET_AF_INET,
            Some(2) => NET_AF_INET6,
            _ => continue,
        };
        let cap = match socket_open(af | NET_SOCK_STREAM) {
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
        if let Err(err_code) = connect_with_timeout(cap, wire, req.connect_timeout) {
            close_cap_quiet(cap);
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
    close_cap_quiet(sock_cap);
    let (raw_bytes, eof_authenticated) = raw_resp?;
    parse_http1_response_checked(&raw_bytes, eof_authenticated, is_head)
}

enum RecvErr {
    TimedOut,
    Io,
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
        Some(ns) => ring_race_with_timeout(sqe, ns).ok_or(HTTP_ERR_CONNECTION_TIMEOUT)?,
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

fn recv_with_timeout(
    sock_cap: u32,
    buf: &mut [u8],
    timeout_ns: Option<u64>,
) -> Result<usize, RecvErr> {
    let Some(ns) = timeout_ns else {
        return socket_recv(sock_cap, buf, 0).map_err(|_| RecvErr::Io);
    };
    let deadline = monotonic_now_ns().unwrap_or(0).saturating_add(ns);
    loop {
        match socket_recv(sock_cap, buf, NET_RECV_NONBLOCK) {
            Ok(n) => return Ok(n),
            Err(cqe) if cqe.status == RING_EIO && cqe.aux == 11 => {}
            Err(_) => return Err(RecvErr::Io),
        }
        let now = monotonic_now_ns().unwrap_or(0);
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
        match ring_race_with_timeout(poll_sqe, rem) {
            Some(pcqe) if pcqe.status >= 0 => {}
            Some(_) => return Err(RecvErr::Io),
            None => return Err(RecvErr::TimedOut),
        }
    }
}

pub fn serialize_http1_request(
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
        if sho_http::is_hop_by_hop_or_managed(k, true)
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
        sho_http::write_chunked_body_and_trailers(&mut out, body, trailers.unwrap());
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
        match socket_send(cap, &data[off..off + chunk], 0) {
            Ok(0) | Err(_) => return Err(HTTP_ERR_CONNECTION_TERMINATED),
            Ok(n) => off += n,
        }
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

pub(crate) fn tls_client_new(svc_handle: u32, sni: &str) -> Result<u32, u8> {
    if svc_handle == 0 {
        return Err(HTTP_ERR_TLS_PROTOCOL_ERROR);
    }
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
    Ok(u32::from_le_bytes(rep[1..5].try_into().unwrap()))
}

pub(crate) fn tls_client_close(svc_handle: u32, tls_id: u32) -> Option<Vec<u8>> {
    let mut close_req = [0u8; 6];
    close_req[0..2].copy_from_slice(&SVC_TLS_CLOSE.to_le_bytes());
    close_req[2..6].copy_from_slice(&tls_id.to_le_bytes());
    ipc_call(svc_handle, &close_req)
        .ok()
        .filter(|crep| crep.len() > 1 && crep[0] == 0)
        .map(|crep| crep[1..].to_vec())
}

pub(crate) fn tls_feed(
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

fn exchange_https(
    svc_handle: u32,
    sock_cap: u32,
    sni: &str,
    req_bytes: &[u8],
    is_head: bool,
    first_byte_timeout: Option<u64>,
    between_bytes_timeout: Option<u64>,
) -> Result<(Vec<u8>, bool), u8> {
    let tls_id = tls_client_new(svc_handle, sni)?;
    let res = run_https_session(
        svc_handle,
        tls_id,
        sock_cap,
        req_bytes,
        is_head,
        first_byte_timeout,
        between_bytes_timeout,
    );
    if let Some(close_alert) = tls_client_close(svc_handle, tls_id) {
        let _ = tcp_send_all(sock_cap, &close_alert);
    }
    res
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
// HTTP/1.1 parser & serializer (delegated to shared `sho-http`)
// ---------------------------------------------------------------------------

const fn wasi_head_opts(is_response: bool) -> sho_http::HeadParseOpts {
    sho_http::HeadParseOpts {
        is_response,
        max_header_bytes: MAX_HTTP_HEADER_BYTES,
        max_headers: MAX_HTTP_HEADERS,
        max_content_length: MAX_HTTP_BODY_BYTES as u64,
        strict_wasi: true,
    }
}

fn materialize_headers(
    raw: &[u8],
    spans: &[(sho_http::ByteSpan, sho_http::ByteSpan)],
) -> HeaderList {
    let mut out = Vec::with_capacity(spans.len());
    for &(ks, vs) in spans {
        let name = core::str::from_utf8(&raw[ks.0 as usize..ks.1 as usize])
            .unwrap_or("")
            .to_ascii_lowercase();
        let val = raw[vs.0 as usize..vs.1 as usize].to_vec();
        out.push((name, val));
    }
    out
}

fn map_chunk_err(err: sho_http::ChunkError) -> u8 {
    match err {
        sho_http::ChunkError::Incomplete => HTTP_ERR_HTTP_RESPONSE_INCOMPLETE,
        _ => HTTP_ERR_HTTP_PROTOCOL_ERROR,
    }
}

pub fn parse_http1_response(raw: &[u8]) -> Result<ParsedHttpResponse, u8> {
    parse_http1_response_checked(raw, true, false)
}

fn parse_response_head(raw: &[u8]) -> Result<(u16, HeaderList, Option<usize>, bool, usize), u8> {
    let parsed = sho_http::parse_head(raw, wasi_head_opts(true))
        .map_err(|_| HTTP_ERR_HTTP_PROTOCOL_ERROR)?
        .ok_or(HTTP_ERR_HTTP_RESPONSE_INCOMPLETE)?;
    let headers = materialize_headers(&raw[..parsed.head_len], &parsed.headers);
    let cl = parsed.content_length.map(|n| n as usize);
    Ok((
        parsed.status_code,
        headers,
        cl,
        parsed.chunked,
        parsed.body_offset,
    ))
}

/// Returns `true` when `raw` already contains a complete framed HTTP/1.1
/// response (skipping any 1xx interim blocks) or an unrecoverable framing error.
pub fn is_response_framing_complete(raw: &[u8], is_head: bool) -> bool {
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
                    let mut scanner =
                        sho_http::ChunkFrameScanner::new(MAX_HTTP_BODY_BYTES, MAX_HTTP_HEADERS);
                    return matches!(scanner.advance(body_raw), Ok(true) | Err(_));
                }
                if let Some(cl) = content_len {
                    return body_raw.len() >= cl;
                }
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
    if is_head || status == 101 || status == 204 || status == 304 {
        return Ok((status, headers, Vec::new(), None));
    }
    let body_raw = &raw[pos + body_off..];
    let (body, trailers) = if is_chunked {
        sho_http::decode_chunked_complete(body_raw, MAX_HTTP_HEADERS, MAX_HTTP_BODY_BYTES)
            .map_err(map_chunk_err)?
    } else if let Some(cl) = content_len {
        if body_raw.len() < cl {
            return Err(HTTP_ERR_HTTP_RESPONSE_INCOMPLETE);
        }
        (body_raw[..cl].to_vec(), None)
    } else {
        if !eof_authenticated {
            return Err(HTTP_ERR_TLS_PROTOCOL_ERROR);
        }
        (body_raw.to_vec(), None)
    };
    Ok((status, headers, body, trailers))
}

pub fn parse_http1_request(raw: &[u8]) -> Result<ParsedHttpRequest, u8> {
    let parsed = sho_http::parse_head(raw, wasi_head_opts(false))
        .map_err(|_| HTTP_ERR_HTTP_PROTOCOL_ERROR)?
        .ok_or(HTTP_ERR_HTTP_PROTOCOL_ERROR)?;
    let head = &raw[..parsed.head_len];
    let mspan = parsed.method.ok_or(HTTP_ERR_HTTP_REQUEST_METHOD_INVALID)?;
    let tspan = parsed.target.ok_or(HTTP_ERR_HTTP_REQUEST_URI_INVALID)?;
    let method_str = core::str::from_utf8(&head[mspan.0 as usize..mspan.1 as usize])
        .map_err(|_| HTTP_ERR_HTTP_REQUEST_METHOD_INVALID)?;
    let path = core::str::from_utf8(&head[tspan.0 as usize..tspan.1 as usize])
        .map_err(|_| HTTP_ERR_HTTP_REQUEST_URI_INVALID)?;
    let headers = materialize_headers(head, &parsed.headers);
    let authority = match headers.iter().find(|(k, _)| k == "host") {
        Some((_, v)) => Some(
            core::str::from_utf8(v)
                .map_err(|_| HTTP_ERR_HTTP_PROTOCOL_ERROR)?
                .to_owned(),
        ),
        None => None,
    };
    let body_raw = &raw[parsed.body_offset..];
    let (body, trailers) = if parsed.chunked {
        sho_http::decode_chunked_complete(body_raw, MAX_HTTP_HEADERS, MAX_HTTP_BODY_BYTES)
            .map_err(map_chunk_err)?
    } else if let Some(cl) = parsed.content_length.map(|n| n as usize) {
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

pub fn serialize_http1_response(
    status: u16,
    headers: &[(String, Vec<u8>)],
    body: &[u8],
) -> Vec<u8> {
    sho_http::serialize_response_with_trailers(status, headers, body, None)
}

pub fn serialize_http1_response_with_trailers(
    status: u16,
    headers: &[(String, Vec<u8>)],
    body: &[u8],
    trailers: Option<&[(String, Vec<u8>)]>,
) -> Vec<u8> {
    sho_http::serialize_response_with_trailers(status, headers, body, trailers)
}

// ---------------------------------------------------------------------------
// `wasi:http/incoming-handler` TCP listener helpers (used by `shojs --serve`)
// ---------------------------------------------------------------------------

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
    let cap = socket_open(af | NET_SOCK_STREAM).map_err(|scqe| {
        format!(
            "failed to create HTTP listener socket (status {}, aux {})",
            scqe.status, scqe.aux
        )
    })?;
    let _ = socket_set_opt_i32(cap, NET_OPT_REUSEADDR, 1);
    if reuse_port {
        let _ = socket_set_opt_i32(cap, NET_OPT_REUSEPORT, 1);
    }
    if let Err(bcqe) = socket_bind(cap, &wire) {
        close_cap_quiet(cap);
        return Err(format!(
            "failed to bind `{bind_addr}` (status {}, aux {})",
            bcqe.status, bcqe.aux
        ));
    }
    if let Err(lcqe) = socket_listen(cap, 256) {
        close_cap_quiet(cap);
        return Err(format!(
            "failed to listen on `{bind_addr}` (status {}, aux {})",
            lcqe.status, lcqe.aux
        ));
    }
    let actual_port = match socket_get_addr(cap, NET_SOCKOPT_LOCAL_ADDR) {
        Ok((local_wire, n)) if n >= 4 => u16::from_le_bytes([local_wire[2], local_wire[3]]),
        _ => port,
    };
    Ok((cap, actual_port))
}

pub fn accept_http_client(listener_cap: u32) -> Result<(u32, ParsedHttpRequest), AcceptError> {
    let client_cap =
        socket_accept(listener_cap).map_err(|cqe| AcceptError::Listener(cqe.status))?;
    let mut raw = Vec::with_capacity(4096);
    let mut buf = vec![0u8; 16_384];
    let mut hdr_end: Option<usize> = None;
    let mut expected_total: Option<usize> = None;
    let mut chunk_scanner: Option<sho_http::ChunkFrameScanner> = None;
    let header_deadline = monotonic_now_ns()
        .unwrap_or(0)
        .saturating_add(SERVER_HEADER_TIMEOUT_NS);

    loop {
        let timeout_ns = if hdr_end.is_none() {
            let now = monotonic_now_ns().unwrap_or(0);
            if now >= header_deadline {
                let _ = tcp_send_all(
                    client_cap,
                    b"HTTP/1.1 408 Request Timeout\r\nContent-Length: 0\r\nConnection: close\r\n\r\n",
                );
                close_cap_quiet(client_cap);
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
                close_cap_quiet(client_cap);
                return Err(AcceptError::ClientRequest);
            }
            Err(RecvErr::Io) => break,
        };
        if raw.len().saturating_add(n) > MAX_HTTP_HEADER_BYTES + MAX_HTTP_BODY_BYTES {
            close_cap_quiet(client_cap);
            return Err(AcceptError::ClientRequest);
        }
        raw.extend_from_slice(&buf[..n]);
        if hdr_end.is_none() {
            if let Some(he) = sho_http::find_crlf_crlf(&raw) {
                if he > MAX_HTTP_HEADER_BYTES {
                    break;
                }
                hdr_end = Some(he);
                match sho_http::parse_head(&raw, wasi_head_opts(false)) {
                    Ok(Some(parsed)) => {
                        let head = &raw[..parsed.head_len];
                        let expect_continue = parsed.headers.iter().any(|&(ks, vs)| {
                            head[ks.0 as usize..ks.1 as usize].eq_ignore_ascii_case(b"expect")
                                && head[vs.0 as usize..vs.1 as usize]
                                    .eq_ignore_ascii_case(b"100-continue")
                        });
                        if parsed.chunked {
                            chunk_scanner = Some(sho_http::ChunkFrameScanner::new(
                                MAX_HTTP_BODY_BYTES,
                                MAX_HTTP_HEADERS,
                            ));
                            if expect_continue && raw.len() == he + 4 {
                                let _ = tcp_send_all(client_cap, b"HTTP/1.1 100 Continue\r\n\r\n");
                            }
                        } else {
                            let body_len = parsed.content_length.unwrap_or(0) as usize;
                            let total = he + 4 + body_len;
                            expected_total = Some(total);
                            if expect_continue && body_len > 0 && raw.len() < total {
                                let _ = tcp_send_all(client_cap, b"HTTP/1.1 100 Continue\r\n\r\n");
                            }
                        }
                    }
                    _ => break,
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
                Ok(true) | Err(_) => break,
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
            close_cap_quiet(client_cap);
            Err(AcceptError::ClientRequest)
        }
    }
}

pub fn write_and_close_http_client(client_cap: u32, wire_response: &[u8]) {
    let _ = tcp_send_all(client_cap, wire_response);
    close_cap_quiet(client_cap);
}

#[cfg(test)]
mod tests {
    use super::{HTTP_ERR_HTTP_PROTOCOL_ERROR, parse_http1_request};

    #[test]
    fn parse_http1_request_extracts_utf8_host_and_rejects_non_utf8_host() {
        let ok = parse_http1_request(b"GET /hello HTTP/1.1\r\nHost: example.com:8080\r\n\r\n")
            .expect("valid request");
        assert_eq!(ok.authority.as_deref(), Some("example.com:8080"));
        assert_eq!(ok.path_with_query, "/hello");

        let bad_host = b"GET /hello HTTP/1.1\r\nHost: bad\xFFhost\r\n\r\n";
        assert_eq!(
            parse_http1_request(bad_host).err(),
            Some(HTTP_ERR_HTTP_PROTOCOL_ERROR)
        );
    }
}
