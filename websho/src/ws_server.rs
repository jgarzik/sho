//! Pure-Rust RFC 6455 WebSocket + Protobuf v1 remote control server for
//! `websho --listen <addr>`.
//!
//! Each accepted WebSocket connection owns an isolated default-deny
//! [`BrowserPage`] domain, dispatches binary [`BrowserRequest`] frames into
//! [`BrowserEnvelope`] responses, and streams guest `console.*` output as
//! [`ConsoleEvent`] frames.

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

use crate::page::{BrowserConfig, BrowserPage};
use crate::protocol::{
    BrowserEnvelope, BrowserEvent, BrowserRequest, BrowserResponse, ClickResp, CloseResp,
    ConsoleEvent, EvalResp, GetComputedStyleResp, GetCookiesResp, GetHtmlResp, GetStorageResp,
    NavigateResp, QuerySelectorResp, browser_envelope, browser_event, browser_request,
    browser_response,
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

/// Bound WebSocket + Protobuf control server.
pub struct WsControlServer {
    listener: TcpListener,
    config: BrowserConfig,
}

impl WsControlServer {
    /// Binds to `addr` (e.g. `"127.0.0.1:9222"` or `"127.0.0.1:0"`).
    pub fn bind(addr: &str, config: BrowserConfig) -> Result<Self, String> {
        let listener =
            TcpListener::bind(addr).map_err(|e| format!("bind WebSocket server on {addr}: {e}"))?;
        Ok(Self { listener, config })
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
        handle_client(stream, self.config.clone())
    }

    /// Runs the accept loop forever, spawning one thread per WebSocket session.
    pub fn serve(self) -> Result<(), String> {
        for conn in self.listener.incoming() {
            match conn {
                Ok(stream) => {
                    let cfg = self.config.clone();
                    let _ = thread::spawn(move || {
                        if let Err(err) = handle_client(stream, cfg) {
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

/// Writes an RFC 6455 WebSocket frame (`masked == true` for client -> server).
pub fn write_ws_frame(
    stream: &mut impl Write,
    opcode: u8,
    payload: &[u8],
    masked: bool,
) -> Result<(), String> {
    let mut header = Vec::with_capacity(14);
    header.push(0x80 | (opcode & 0x0F));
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
/// returning `(opcode, payload)`. When `require_masked` is `true` (server
/// reading client frames per RFC 6455 §5.1), unmasked frames are rejected.
/// Returns `Ok(None)` on clean EOF.
pub fn read_ws_message(
    stream: &mut impl Read,
    require_masked: bool,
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
        if message_buf.len().saturating_add(payload_len) > MAX_WS_FRAME_BYTES {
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

        // Control frames (Ping, Pong, Close) are never fragmented.
        if opcode >= 0x8 {
            return Ok(Some((opcode, payload)));
        }
        if opcode != WS_OP_CONT {
            message_op = Some(opcode);
        }
        message_buf.extend_from_slice(&payload);
        if fin {
            return Ok(Some((message_op.unwrap_or(WS_OP_BINARY), message_buf)));
        }
    }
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

fn server_ws_handshake(stream: &mut TcpStream) -> Result<(), String> {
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
    let mut ws_key = None;
    let mut has_upgrade = false;
    let mut has_connection = false;
    let mut version_ok = false;
    for &(ks, vs) in &head.headers {
        let k = std::str::from_utf8(&buf[ks.0 as usize..ks.1 as usize]).unwrap_or("");
        let v_bytes = &buf[vs.0 as usize..vs.1 as usize];
        let v = std::str::from_utf8(v_bytes).unwrap_or("").trim();
        if k.eq_ignore_ascii_case("sec-websocket-key") {
            ws_key = Some(v.to_owned());
        } else if k.eq_ignore_ascii_case("upgrade") && v.eq_ignore_ascii_case("websocket") {
            has_upgrade = true;
        } else if k.eq_ignore_ascii_case("connection") && has_conn_token(v_bytes, b"upgrade") {
            has_connection = true;
        } else if k.eq_ignore_ascii_case("sec-websocket-version") && v == "13" {
            version_ok = true;
        }
    }
    let Some(key) = ws_key.filter(|k| {
        !k.is_empty() && method == "GET" && has_upgrade && has_connection && version_ok
    }) else {
        let _ = stream.write_all(
            b"HTTP/1.1 400 Bad Request\r\nContent-Length: 0\r\nConnection: close\r\n\r\n",
        );
        let _ = stream.flush();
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

fn handle_client(mut stream: TcpStream, config: BrowserConfig) -> Result<(), String> {
    let _ = stream.set_nodelay(true);
    server_ws_handshake(&mut stream)?;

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

    while let Some((opcode, payload)) = read_ws_message(&mut stream, true)? {
        match opcode {
            WS_OP_PING => {
                let mut guard = writer.lock().unwrap_or_else(|p| p.into_inner());
                write_ws_frame(&mut *guard, WS_OP_PONG, &payload, false)?;
            }
            WS_OP_PONG => {}
            WS_OP_CLOSE => {
                let mut guard = writer.lock().unwrap_or_else(|p| p.into_inner());
                let _ = write_ws_frame(&mut *guard, WS_OP_CLOSE, &[], false);
                break;
            }
            WS_OP_BINARY => {
                let (resp, should_close) = dispatch_request(&mut page, &payload);
                let env = BrowserEnvelope {
                    kind: Some(browser_envelope::Kind::Response(resp)),
                };
                let encoded = env.encode_to_vec();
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
