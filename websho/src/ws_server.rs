//! Pure-Rust RFC 6455 WebSocket + Protobuf v1 remote control server for
//! `websho --listen <addr>`.
//!
//! Security posture:
//! - Rejects any browser-originated cross-site WebSocket upgrade carrying an
//!   `Origin` header (`403 Forbidden`) unless explicitly allowlisted via
//!   [`WsAuthConfig::allowed_origins`].
//! - Supports optional shared-secret authentication (`--auth-token`) checked
//!   via constant-time comparison against `Authorization: Bearer <token>` or
//!   `?token=<token>` (`401 Unauthorized` on mismatch).
//! - Handles RFC 6455 §5.4 interleaved control frames (`Ping`/`Pong`) inside
//!   fragmented binary messages without losing accumulated payload fragments.

use std::io::{Read, Write};
use std::net::{SocketAddr, TcpListener, TcpStream};
use std::sync::{Arc, Mutex};
use std::thread;
use std::time::Duration;

use base64ct::{Base64, Encoding};
use prost::Message;
use sha1::{Digest, Sha1};
use sho_http::{
    HeadParseOpts, MAX_HTTP_HEADER_BYTES, MAX_SAFE_INT_U64, has_conn_token, parse_head,
};

use crate::page::{BrowserConfig, BrowserPage, ScreenshotOptions};
use crate::protocol::{
    BrowserEnvelope, BrowserEvent, BrowserRequest, BrowserResponse, ClickResp, CloseResp,
    ConsoleEvent, EvalResp, GetComputedStyleResp, GetCookiesResp, GetHtmlResp, GetStorageResp,
    NavigateResp, QuerySelectorResp, ScreenshotResp, browser_envelope, browser_event,
    browser_request, browser_response,
};

const WS_GUID: &str = "258EAFA5-E914-47DA-95CA-C5AB0DC85B11";
const MAX_WS_FRAME_BYTES: usize = 16 * 1024 * 1024;

/// WebSocket frame opcodes (RFC 6455 §5.2).
pub const WS_OP_CONT: u8 = 0x0;
pub const WS_OP_TEXT: u8 = 0x1;
pub const WS_OP_BINARY: u8 = 0x2;
pub const WS_OP_CLOSE: u8 = 0x8;
pub const WS_OP_PING: u8 = 0x9;
pub const WS_OP_PONG: u8 = 0xA;

/// Access control policy for the WebSocket control server.
#[derive(Clone, Debug, Default)]
pub struct WsAuthConfig {
    /// Browser `Origin` headers explicitly permitted to connect.
    /// Empty by default: any request carrying an `Origin` header is rejected.
    pub allowed_origins: Vec<String>,
    /// Optional shared bearer token required on upgrade (`Authorization: Bearer`
    /// header or `?token=` query parameter).
    pub auth_token: Option<String>,
}

/// Bound WebSocket + Protobuf control server.
pub struct WsControlServer {
    listener: TcpListener,
    config: BrowserConfig,
    auth: WsAuthConfig,
}

impl WsControlServer {
    /// Binds to `addr` (e.g. `"127.0.0.1:9222"` or `"127.0.0.1:0"`) with default
    /// strict `Origin` rejection.
    pub fn bind(addr: &str, config: BrowserConfig) -> Result<Self, String> {
        Self::bind_with_auth(addr, config, WsAuthConfig::default())
    }

    /// Binds to `addr` with explicit [`WsAuthConfig`].
    pub fn bind_with_auth(
        addr: &str,
        config: BrowserConfig,
        auth: WsAuthConfig,
    ) -> Result<Self, String> {
        let listener =
            TcpListener::bind(addr).map_err(|e| format!("bind WebSocket server on {addr}: {e}"))?;
        Ok(Self {
            listener,
            config,
            auth,
        })
    }

    /// Returns the actual bound local socket address.
    pub fn local_addr(&self) -> Result<SocketAddr, String> {
        self.listener
            .local_addr()
            .map_err(|e| format!("local_addr: {e}"))
    }

    /// Accepts and handles a single WebSocket client connection synchronously.
    pub fn accept_one(&self) -> Result<(), String> {
        let (stream, _peer) = self
            .listener
            .accept()
            .map_err(|e| format!("accept failed: {e}"))?;
        handle_client(stream, self.config.clone(), &self.auth)
    }

    /// Runs the accept loop forever, spawning one thread per WebSocket session.
    pub fn serve(self) -> Result<(), String> {
        let auth = Arc::new(self.auth);
        for conn in self.listener.incoming() {
            match conn {
                Ok(stream) => {
                    let cfg = self.config.clone();
                    let auth = Arc::clone(&auth);
                    let _ = thread::spawn(move || {
                        if let Err(err) = handle_client(stream, cfg, &auth) {
                            eprintln!("websho ws session error: {err}");
                        }
                    });
                }
                Err(err) => {
                    eprintln!("websho accept error: {err}");
                }
            }
        }
        Ok(())
    }
}

/// Computes RFC 6455 `Sec-WebSocket-Accept` from `Sec-WebSocket-Key`.
pub fn compute_ws_accept(key: &str) -> String {
    let mut hasher = Sha1::new();
    hasher.update(key.trim().as_bytes());
    hasher.update(WS_GUID.as_bytes());
    let digest = hasher.finalize();
    Base64::encode_string(&digest)
}

/// Writes an RFC 6455 WebSocket frame with `fin = true`.
pub fn write_ws_frame(
    stream: &mut impl Write,
    opcode: u8,
    payload: &[u8],
    masked: bool,
) -> Result<(), String> {
    write_ws_frame_ex(stream, true, opcode, payload, masked)
}

/// Writes an RFC 6455 WebSocket frame with explicit `fin` bit (for testing
/// fragmented messages).
pub fn write_ws_frame_ex(
    stream: &mut impl Write,
    fin: bool,
    opcode: u8,
    payload: &[u8],
    masked: bool,
) -> Result<(), String> {
    let mut header = Vec::with_capacity(14);
    let fin_bit = if fin { 0x80u8 } else { 0x00u8 };
    header.push(fin_bit | (opcode & 0x0F));
    let mask_bit = if masked { 0x80u8 } else { 0x00u8 };
    let len = payload.len();
    if len <= 125 {
        header.push(mask_bit | (len as u8));
    } else if len <= 65_535 {
        header.push(mask_bit | 126);
        header.extend_from_slice(&(len as u16).to_be_bytes());
    } else {
        header.push(mask_bit | 127);
        header.extend_from_slice(&(len as u64).to_be_bytes());
    }
    if masked {
        let mask_key = [0x37u8, 0xFA, 0x21, 0x3D];
        header.extend_from_slice(&mask_key);
        stream
            .write_all(&header)
            .map_err(|e| format!("ws header write: {e}"))?;
        let mut masked_buf = payload.to_vec();
        for (i, b) in masked_buf.iter_mut().enumerate() {
            *b ^= mask_key[i & 3];
        }
        stream
            .write_all(&masked_buf)
            .map_err(|e| format!("ws body write: {e}"))?;
    } else {
        stream
            .write_all(&header)
            .map_err(|e| format!("ws header write: {e}"))?;
        stream
            .write_all(payload)
            .map_err(|e| format!("ws body write: {e}"))?;
    }
    stream.flush().map_err(|e| format!("ws flush: {e}"))
}

/// Reads one complete RFC 6455 WebSocket message (reassembling fragments),
/// invoking `on_control` immediately for any interleaved `Ping`/`Pong` frames
/// (RFC 6455 §5.4) without losing in-progress message fragments.
pub fn read_ws_message_with_control(
    stream: &mut impl Read,
    require_masked: bool,
    mut on_control: impl FnMut(u8, &[u8]) -> Result<(), String>,
) -> Result<Option<(u8, Vec<u8>)>, String> {
    let mut message_op: Option<u8> = None;
    let mut message_buf = Vec::new();
    loop {
        let mut hdr = [0u8; 2];
        if !read_exact_or_eof(stream, &mut hdr)? {
            return Ok(None);
        }
        let fin = (hdr[0] & 0x80) != 0;
        let opcode = hdr[0] & 0x0F;
        let masked = (hdr[1] & 0x80) != 0;
        if require_masked && !masked {
            return Err("RFC 6455 violation: unmasked client WebSocket frame".to_owned());
        }
        let len_code = hdr[1] & 0x7F;
        let payload_len: usize = match len_code {
            0..=125 => usize::from(len_code),
            126 => {
                let mut ext = [0u8; 2];
                stream
                    .read_exact(&mut ext)
                    .map_err(|e| format!("ws len16 read: {e}"))?;
                usize::from(u16::from_be_bytes(ext))
            }
            127 => {
                let mut ext = [0u8; 8];
                stream
                    .read_exact(&mut ext)
                    .map_err(|e| format!("ws len64 read: {e}"))?;
                let raw = u64::from_be_bytes(ext);
                usize::try_from(raw).map_err(|_| "ws frame length overflow".to_owned())?
            }
            _ => unreachable!(),
        };
        if opcode >= 0x8 {
            if !fin || payload_len > 125 {
                return Err("RFC 6455 violation: invalid control frame".to_owned());
            }
        } else if message_buf.len().saturating_add(payload_len) > MAX_WS_FRAME_BYTES {
            return Err("WebSocket frame exceeds 16 MiB limit".to_owned());
        }
        let mut mask_key = [0u8; 4];
        if masked {
            stream
                .read_exact(&mut mask_key)
                .map_err(|e| format!("ws mask read: {e}"))?;
        }
        let mut payload = vec![0u8; payload_len];
        if payload_len > 0 {
            stream
                .read_exact(&mut payload)
                .map_err(|e| format!("ws payload read: {e}"))?;
        }
        if masked {
            for (i, b) in payload.iter_mut().enumerate() {
                *b ^= mask_key[i & 3];
            }
        }

        // Control frames (Ping, Pong, Close) may be interleaved between data fragments.
        if opcode >= 0x8 {
            if opcode == WS_OP_CLOSE {
                return Ok(Some((WS_OP_CLOSE, payload)));
            }
            on_control(opcode, &payload)?;
            continue;
        }
        if opcode != WS_OP_CONT {
            if message_op.is_some() {
                return Err("RFC 6455 violation: interleaved data frame".to_owned());
            }
            message_op = Some(opcode);
        } else if message_op.is_none() {
            return Err("RFC 6455 violation: unexpected continuation frame".to_owned());
        }
        message_buf.extend_from_slice(&payload);
        if fin {
            return Ok(Some((message_op.unwrap_or(WS_OP_BINARY), message_buf)));
        }
    }
}

/// Reads one complete RFC 6455 WebSocket message (ignoring interleaved pings).
pub fn read_ws_message(
    stream: &mut impl Read,
    require_masked: bool,
) -> Result<Option<(u8, Vec<u8>)>, String> {
    read_ws_message_with_control(stream, require_masked, |_, _| Ok(()))
}

fn read_exact_or_eof(reader: &mut impl Read, buf: &mut [u8]) -> Result<bool, String> {
    let mut got = 0;
    while got < buf.len() {
        match reader.read(&mut buf[got..]) {
            Ok(0) if got == 0 => return Ok(false),
            Ok(0) => return Err("unexpected EOF in WebSocket header".to_owned()),
            Ok(n) => got += n,
            Err(e) if e.kind() == std::io::ErrorKind::Interrupted => continue,
            Err(e) => return Err(format!("ws read: {e}")),
        }
    }
    Ok(true)
}

fn constant_time_eq(a: &[u8], b: &[u8]) -> bool {
    if a.len() != b.len() {
        return false;
    }
    let mut diff = 0u8;
    for (&x, &y) in a.iter().zip(b.iter()) {
        diff |= x ^ y;
    }
    diff == 0
}

fn extract_query_token(target: &str) -> Option<&str> {
    let (_, query) = target.split_once('?')?;
    for pair in query.split('&') {
        if let Some((k, v)) = pair.split_once('=')
            && k == "token"
        {
            return Some(v);
        }
    }
    None
}

fn reject_http(stream: &mut TcpStream, status: &str) {
    let resp = format!("HTTP/1.1 {status}\r\nContent-Length: 0\r\nConnection: close\r\n\r\n");
    let _ = stream.write_all(resp.as_bytes());
    let _ = stream.flush();
}

fn server_ws_handshake(stream: &mut TcpStream, auth: &WsAuthConfig) -> Result<(), String> {
    let _ = stream.set_read_timeout(Some(Duration::from_secs(10)));
    let _ = stream.set_write_timeout(Some(Duration::from_secs(10)));

    let mut buf = Vec::with_capacity(1024);
    let mut chunk = [0u8; 1024];
    let opts = HeadParseOpts {
        is_response: false,
        max_header_bytes: MAX_HTTP_HEADER_BYTES,
        max_headers: 128,
        max_content_length: MAX_SAFE_INT_U64,
        strict_wasi: false,
    };
    let head = loop {
        let n = stream
            .read(&mut chunk)
            .map_err(|e| format!("ws handshake read: {e}"))?;
        if n == 0 {
            return Err("EOF during WebSocket handshake".to_owned());
        }
        buf.extend_from_slice(&chunk[..n]);
        if buf.len() > MAX_HTTP_HEADER_BYTES + 4 {
            return Err("WebSocket handshake headers too large".to_owned());
        }
        if let Some(h) = parse_head(&buf, opts).map_err(|e| e.message().to_owned())? {
            break h;
        }
    };

    let method = head
        .method
        .and_then(|(s, e)| std::str::from_utf8(&buf[s as usize..e as usize]).ok())
        .unwrap_or("");
    let target = head
        .target
        .and_then(|(s, e)| std::str::from_utf8(&buf[s as usize..e as usize]).ok())
        .unwrap_or("/");

    let mut ws_key = None;
    let mut origin = None;
    let mut bearer_token = None;
    let mut has_upgrade = false;
    let mut has_connection = false;
    let mut version_ok = false;

    for &(ks, vs) in &head.headers {
        let k = std::str::from_utf8(&buf[ks.0 as usize..ks.1 as usize]).unwrap_or("");
        let v_bytes = &buf[vs.0 as usize..vs.1 as usize];
        let v = std::str::from_utf8(v_bytes).unwrap_or("").trim();
        if k.eq_ignore_ascii_case("sec-websocket-key") {
            ws_key = Some(v.to_owned());
        } else if k.eq_ignore_ascii_case("origin") {
            origin = Some(v.to_owned());
        } else if k.eq_ignore_ascii_case("authorization") {
            if let Some(tok) = v
                .strip_prefix("Bearer ")
                .or_else(|| v.strip_prefix("bearer "))
            {
                bearer_token = Some(tok.trim().to_owned());
            }
        } else if k.eq_ignore_ascii_case("upgrade") && v.eq_ignore_ascii_case("websocket") {
            has_upgrade = true;
        } else if k.eq_ignore_ascii_case("connection") && has_conn_token(v_bytes, b"upgrade") {
            has_connection = true;
        } else if k.eq_ignore_ascii_case("sec-websocket-version") && v == "13" {
            version_ok = true;
        }
    }

    // Cross-Site WebSocket Hijacking (CSWSH) protection: reject any browser
    // `Origin` header unless explicitly allowlisted.
    if let Some(ref orig) = origin
        && !auth
            .allowed_origins
            .iter()
            .any(|allowed| allowed.eq_ignore_ascii_case(orig))
    {
        reject_http(stream, "403 Forbidden");
        return Err(format!("rejected disallowed WebSocket Origin: {orig}"));
    }

    // Optional shared-secret bearer token authentication.
    if let Some(ref expected) = auth.auth_token {
        let supplied = bearer_token
            .as_deref()
            .or_else(|| extract_query_token(target));
        let ok = supplied.is_some_and(|s| constant_time_eq(s.as_bytes(), expected.as_bytes()));
        if !ok {
            reject_http(stream, "401 Unauthorized");
            return Err("missing or invalid WebSocket auth token".to_owned());
        }
    }

    let Some(key) = ws_key.filter(|k| {
        !k.is_empty() && method == "GET" && has_upgrade && has_connection && version_ok
    }) else {
        reject_http(stream, "400 Bad Request");
        return Err("invalid RFC 6455 WebSocket upgrade request".to_owned());
    };
    let accept = compute_ws_accept(&key);
    let resp = format!(
        "HTTP/1.1 101 Switching Protocols\r\n\
         Upgrade: websocket\r\n\
         Connection: Upgrade\r\n\
         Sec-WebSocket-Accept: {accept}\r\n\r\n"
    );
    stream
        .write_all(resp.as_bytes())
        .map_err(|e| format!("ws handshake write: {e}"))?;
    stream
        .flush()
        .map_err(|e| format!("ws handshake flush: {e}"))?;
    let _ = stream.set_read_timeout(None);
    Ok(())
}

fn handle_client(
    mut stream: TcpStream,
    config: BrowserConfig,
    auth: &WsAuthConfig,
) -> Result<(), String> {
    let _ = stream.set_nodelay(true);
    server_ws_handshake(&mut stream, auth)?;

    let writer = Arc::new(Mutex::new(
        stream
            .try_clone()
            .map_err(|e| format!("clone ws stream: {e}"))?,
    ));
    let mut page = BrowserPage::new(config)?;

    // Stream live console.* messages to the connected client as Protobuf events.
    let console_writer = Arc::clone(&writer);
    page.set_console_sink(Some(Arc::new(move |level: &str, message: &str| {
        let env = BrowserEnvelope {
            kind: Some(browser_envelope::Kind::Event(BrowserEvent {
                kind: Some(browser_event::Kind::Console(ConsoleEvent {
                    level: level.to_owned(),
                    message: message.to_owned(),
                })),
            })),
        };
        let bytes = env.encode_to_vec();
        if let Ok(mut guard) = console_writer.lock() {
            let _ = write_ws_frame(&mut *guard, WS_OP_BINARY, &bytes, false);
        }
    })));

    let ctrl_writer = Arc::clone(&writer);
    while let Some((opcode, payload)) =
        read_ws_message_with_control(&mut stream, true, |ctrl_op, ctrl_payload| {
            if ctrl_op == WS_OP_PING {
                let mut guard = ctrl_writer.lock().unwrap_or_else(|p| p.into_inner());
                write_ws_frame(&mut *guard, WS_OP_PONG, ctrl_payload, false)?;
            }
            Ok(())
        })?
    {
        match opcode {
            WS_OP_CLOSE => {
                let mut guard = writer.lock().unwrap_or_else(|p| p.into_inner());
                let _ = write_ws_frame(&mut *guard, WS_OP_CLOSE, &[], false);
                break;
            }
            WS_OP_BINARY => {
                let (resp, should_close) = dispatch_request(&mut page, &payload);
                let encoded = encode_bounded_response(resp, MAX_WS_FRAME_BYTES);
                {
                    let mut guard = writer.lock().unwrap_or_else(|p| p.into_inner());
                    write_ws_frame(&mut *guard, WS_OP_BINARY, &encoded, false)?;
                }
                if should_close {
                    let mut guard = writer.lock().unwrap_or_else(|p| p.into_inner());
                    let _ = write_ws_frame(&mut *guard, WS_OP_CLOSE, &[], false);
                    break;
                }
            }
            _ => {
                let resp = BrowserResponse {
                    id: 0,
                    error: format!("unsupported WebSocket opcode {opcode} (expected binary)"),
                    result: None,
                };
                let env = BrowserEnvelope {
                    kind: Some(browser_envelope::Kind::Response(resp)),
                };
                let mut guard = writer.lock().unwrap_or_else(|p| p.into_inner());
                write_ws_frame(&mut *guard, WS_OP_BINARY, &env.encode_to_vec(), false)?;
            }
        }
    }

    page.close();
    Ok(())
}

fn dispatch_request(page: &mut BrowserPage, payload: &[u8]) -> (BrowserResponse, bool) {
    let req = match BrowserRequest::decode(payload) {
        Ok(r) => r,
        Err(e) => {
            return (
                BrowserResponse {
                    id: 0,
                    error: format!("protobuf decode error: {e}"),
                    result: None,
                },
                false,
            );
        }
    };
    let id = req.id;
    let Some(cmd) = req.command else {
        return (
            BrowserResponse {
                id,
                error: "BrowserRequest missing command".to_owned(),
                result: None,
            },
            false,
        );
    };

    let mut close_after = false;
    let outcome: Result<browser_response::Result, String> = match cmd {
        browser_request::Command::Navigate(r) => page.navigate(&r.url).map(|n| {
            browser_response::Result::Navigate(NavigateResp {
                url: n.url,
                title: n.title,
                status: u32::from(n.status),
            })
        }),
        browser_request::Command::Eval(r) => page
            .eval(&r.script)
            .map(|value| browser_response::Result::Eval(EvalResp { value })),
        browser_request::Command::QuerySelector(r) => {
            page.query_selector(&r.selector, r.all).map(|matches_json| {
                browser_response::Result::QuerySelector(QuerySelectorResp { matches_json })
            })
        }
        browser_request::Command::GetHtml(r) => {
            let sel = (!r.selector.is_empty()).then_some(r.selector.as_str());
            page.get_html(sel)
                .map(|html| browser_response::Result::GetHtml(GetHtmlResp { html }))
        }
        browser_request::Command::GetComputedStyle(r) => page
            .get_computed_style(&r.selector, &r.property)
            .map(|value| {
                browser_response::Result::GetComputedStyle(GetComputedStyleResp { value })
            }),
        browser_request::Command::Click(r) => page
            .click(&r.selector)
            .map(|clicked| browser_response::Result::Click(ClickResp { clicked })),
        browser_request::Command::GetCookies(_) => page
            .get_cookies()
            .map(|cookies| browser_response::Result::GetCookies(GetCookiesResp { cookies })),
        browser_request::Command::GetStorage(_) => page.get_local_storage().map(|storage_json| {
            browser_response::Result::GetStorage(GetStorageResp { storage_json })
        }),
        browser_request::Command::Close(_) => {
            close_after = true;
            Ok(browser_response::Result::Close(CloseResp {}))
        }
        browser_request::Command::Screenshot(r) => {
            let scale = if r.scale == 0.0 { 1.0 } else { r.scale };
            let selector = (!r.selector.is_empty()).then_some(r.selector);
            page.screenshot(&ScreenshotOptions {
                full_page: r.full_page,
                scale,
                omit_background: r.omit_background,
                selector,
            })
            .map(|shot| {
                browser_response::Result::Screenshot(ScreenshotResp {
                    png: shot.png,
                    width: shot.width,
                    height: shot.height,
                })
            })
        }
    };

    let resp = match outcome {
        Ok(result) => BrowserResponse {
            id,
            error: String::new(),
            result: Some(result),
        },
        Err(error) => BrowserResponse {
            id,
            error,
            result: None,
        },
    };
    (resp, close_after)
}

/// Encodes `resp` inside a [`BrowserEnvelope`], replacing it with a structured
/// error response preserving `resp.id` if the encoded frame exceeds `max_bytes`.
fn encode_bounded_response(resp: BrowserResponse, max_bytes: usize) -> Vec<u8> {
    let resp_id = resp.id;
    let env = BrowserEnvelope {
        kind: Some(browser_envelope::Kind::Response(resp)),
    };
    let encoded = env.encode_to_vec();
    if encoded.len() <= max_bytes {
        return encoded;
    }
    let err_env = BrowserEnvelope {
        kind: Some(browser_envelope::Kind::Response(BrowserResponse {
            id: resp_id,
            error: format!(
                "response exceeds {} MiB WebSocket frame limit",
                MAX_WS_FRAME_BYTES / (1024 * 1024)
            ),
            result: None,
        })),
    };
    err_env.encode_to_vec()
}

#[cfg(test)]
mod tests {
    use prost::Message;

    use crate::protocol::{
        BrowserEnvelope, BrowserResponse, ScreenshotResp, browser_envelope, browser_response,
    };
    use crate::ws_server::encode_bounded_response;

    #[test]
    fn oversized_ws_response_becomes_error_envelope_preserving_id() {
        let resp = BrowserResponse {
            id: 99,
            error: String::new(),
            result: Some(browser_response::Result::Screenshot(ScreenshotResp {
                png: vec![0xAB; 256],
                width: 16,
                height: 16,
            })),
        };
        let encoded = encode_bounded_response(resp, 128);
        assert!(encoded.len() <= 128);
        let decoded = BrowserEnvelope::decode(encoded.as_slice()).expect("decode error envelope");
        let Some(browser_envelope::Kind::Response(r)) = decoded.kind else {
            panic!("expected BrowserResponse");
        };
        assert_eq!(r.id, 99);
        assert!(r.result.is_none());
        assert!(
            r.error.contains("WebSocket frame limit"),
            "got: {}",
            r.error
        );
    }
}
