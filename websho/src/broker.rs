//! Host-side `shoken::ServiceHandler` broker for `websho` browser domains.
//!
//! Mediates all guest-initiated network (`SVC_BROWSER_FETCH`), cookie
//! (`SVC_BROWSER_COOKIE`), origin storage (`SVC_BROWSER_STORAGE`), console
//! (`SVC_BROWSER_CONSOLE`), navigation (`SVC_BROWSER_NAVIGATE`), bundled font
//! (`SVC_BROWSER_FONT`), isolated image decode (`SVC_BROWSER_IMAGE`), and
//! display-list paint handoff (`SVC_BROWSER_PAINT`) requests using
//! host-authoritative document URL/origin state so compromised page scripts
//! can never spoof another origin's cookies/storage or read local files from
//! remote pages.

use std::collections::{BTreeMap, VecDeque};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use base64ct::{Base64, Encoding};
use sho_abi::broker::{
    SVC_BROWSER_CONSOLE, SVC_BROWSER_COOKIE, SVC_BROWSER_FETCH, SVC_BROWSER_FONT,
    SVC_BROWSER_IMAGE, SVC_BROWSER_NAVIGATE, SVC_BROWSER_PAINT, SVC_BROWSER_STORAGE,
};
use shoken::ServiceHandler;

use crate::compositor::{Compositor, PaintSnapshot, encode_bundled_font};
use crate::http_client::{FetchRequest, HttpClient, derive_origin};
use crate::json::{self, JsonVal};
use crate::storage::OriginStorage;

/// Maximum byte length retained for a single console message (16 KiB).
const MAX_CONSOLE_ENTRY_BYTES: usize = 16 * 1024;
/// Maximum cumulative bytes retained across all console entries (1 MiB).
const MAX_CONSOLE_TOTAL_BYTES: usize = 1024 * 1024;
/// Maximum retained console entries.
const MAX_CONSOLE_ENTRIES: usize = 4_096;

/// Optional streaming callback invoked for every guest `console.*` call.
pub type ConsoleSink = Arc<dyn Fn(&str, &str) + Send + Sync>;

#[derive(Default)]
struct ConsoleBuffer {
    entries: VecDeque<(String, String)>,
    total_bytes: usize,
}

impl ConsoleBuffer {
    fn push(&mut self, level: String, mut message: String) {
        if message.len() > MAX_CONSOLE_ENTRY_BYTES {
            let mut cut = MAX_CONSOLE_ENTRY_BYTES;
            while !message.is_char_boundary(cut) {
                cut -= 1;
            }
            message.truncate(cut);
        }
        let added = level.len() + message.len();
        while self.entries.len() >= MAX_CONSOLE_ENTRIES
            || self.total_bytes.saturating_add(added) > MAX_CONSOLE_TOTAL_BYTES
        {
            let Some((old_lvl, old_msg)) = self.entries.pop_front() else {
                break;
            };
            self.total_bytes = self
                .total_bytes
                .saturating_sub(old_lvl.len() + old_msg.len());
        }
        self.total_bytes += added;
        self.entries.push_back((level, message));
    }

    fn snapshot(&self) -> Vec<(String, String)> {
        self.entries.iter().cloned().collect()
    }

    fn clear(&mut self) {
        self.entries.clear();
        self.total_bytes = 0;
    }
}

/// Shared state backing a [`BrowserServiceBroker`].
pub struct BrowserBrokerState {
    pub http: HttpClient,
    pub storage: Mutex<OriginStorage>,
    pub session_storage: Mutex<OriginStorage>,
    /// Host-authoritative active document URL (never trusted from guest JSON).
    active_url: Mutex<String>,
    /// Optional pending navigation requested by guest (`location.href = ...`).
    pending_navigation: Mutex<Option<String>>,
    console_buf: Mutex<ConsoleBuffer>,
    pub console_sink: Mutex<Option<ConsoleSink>>,
    /// Isolated host compositor (lazy rasterizer + disposable image decoder).
    pub compositor: Mutex<Compositor>,
    /// Cumulative wall time spent fetching subresource images on the active page.
    image_fetch_elapsed: Mutex<Duration>,
    /// Latest display list submitted by the page domain via `SVC_BROWSER_PAINT`.
    last_paint: Mutex<Option<PaintSnapshot>>,
}

impl BrowserBrokerState {
    pub fn new(http: HttpClient, initial_url: String) -> Arc<Self> {
        Arc::new(Self {
            http,
            storage: Mutex::new(OriginStorage::default()),
            session_storage: Mutex::new(OriginStorage::default()),
            active_url: Mutex::new(initial_url),
            pending_navigation: Mutex::new(None),
            console_buf: Mutex::new(ConsoleBuffer::default()),
            console_sink: Mutex::new(None),
            compositor: Mutex::new(Compositor::default()),
            image_fetch_elapsed: Mutex::new(Duration::ZERO),
            last_paint: Mutex::new(None),
        })
    }

    /// Resets per-page compositor textures and cached paint snapshots on navigation.
    pub fn reset_visual(&self) {
        self.compositor
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .reset();
        *self
            .image_fetch_elapsed
            .lock()
            .unwrap_or_else(|p| p.into_inner()) = Duration::ZERO;
        *self.last_paint.lock().unwrap_or_else(|p| p.into_inner()) = None;
    }

    /// Takes the most recent display list submitted by the page domain.
    pub fn take_last_paint(&self) -> Option<PaintSnapshot> {
        self.last_paint
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .take()
    }

    /// Updates the host-authoritative active URL for cookie/storage/file checks.
    pub fn set_active_url(&self, url: String) {
        *self.active_url.lock().unwrap_or_else(|p| p.into_inner()) = url;
    }

    /// Returns the host-authoritative active document URL.
    pub fn active_url(&self) -> String {
        self.active_url
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .clone()
    }

    /// Returns the host-authoritative origin derived from [`Self::active_url`].
    pub fn active_origin(&self) -> String {
        derive_origin(&self.active_url())
    }

    /// Records a guest-requested top-level navigation target.
    pub fn set_pending_navigation(&self, url: String) {
        *self
            .pending_navigation
            .lock()
            .unwrap_or_else(|p| p.into_inner()) = Some(url);
    }

    /// Takes any pending guest-requested navigation target.
    pub fn take_pending_navigation(&self) -> Option<String> {
        self.pending_navigation
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .take()
    }

    pub fn set_console_sink(&self, sink: Option<ConsoleSink>) {
        *self.console_sink.lock().unwrap_or_else(|p| p.into_inner()) = sink;
    }

    pub fn console_logs(&self) -> Vec<(String, String)> {
        self.console_buf
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .snapshot()
    }

    pub fn clear_console_logs(&self) {
        self.console_buf
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .clear();
    }
}

/// `ServiceHandler` registered on the browser domain's `svc_call` capability.
pub struct BrowserServiceBroker {
    state: Arc<BrowserBrokerState>,
}

impl BrowserServiceBroker {
    pub fn new(state: Arc<BrowserBrokerState>) -> Self {
        Self { state }
    }

    fn dispatch(&self, op: u16, body: &[u8]) -> Result<Vec<u8>, String> {
        match op {
            SVC_BROWSER_FETCH => self.handle_fetch(body),
            SVC_BROWSER_COOKIE => self.handle_cookie(body),
            SVC_BROWSER_STORAGE => self.handle_storage(body),
            SVC_BROWSER_CONSOLE => self.handle_console(body),
            SVC_BROWSER_NAVIGATE => self.handle_navigate(body),
            SVC_BROWSER_FONT => self.handle_font(body),
            SVC_BROWSER_IMAGE => self.handle_image(body),
            SVC_BROWSER_PAINT => self.handle_paint(body),
            _ => Err(format!("unknown browser service opcode {op}")),
        }
    }

    fn handle_font(&self, body: &[u8]) -> Result<Vec<u8>, String> {
        if body.len() != 1 {
            return Err("invalid font request".to_owned());
        }
        Ok(encode_bundled_font(usize::from(body[0])).unwrap_or_default())
    }

    fn handle_image(&self, body: &[u8]) -> Result<Vec<u8>, String> {
        let url = std::str::from_utf8(body)
            .map_err(|_| "invalid UTF-8 image URL")?
            .trim();
        let max_len = if url.starts_with("data:") {
            8 * 1024 * 1024
        } else {
            8_192
        };
        if url.is_empty() || url.len() > max_len {
            return Err("invalid image URL".to_owned());
        }
        {
            let comp = self
                .state
                .compositor
                .lock()
                .unwrap_or_else(|p| p.into_inner());
            if let Some(info) = comp.cached_image(url) {
                return Ok(encode_image_info(info.handle, info.width, info.height));
            }
            if comp.is_failed_image(url) {
                return Err("image previously failed".to_owned());
            }
        }
        let allow_file_subresource =
            self.state.http.allow_file && self.state.active_origin() == "file://";
        // Give subresource image loads a short bounded per-image and cumulative
        // per-page budget so a stalled/black-holed image server fails soft
        // instead of timing out the enclosing page script.
        let per_image_cap =
            (self.state.http.timeout / 4).clamp(Duration::from_millis(200), Duration::from_secs(3));
        let total_budget = (self.state.http.timeout / 2)
            .clamp(Duration::from_millis(500), Duration::from_secs(10));
        let elapsed_so_far = *self
            .state
            .image_fetch_elapsed
            .lock()
            .unwrap_or_else(|p| p.into_inner());
        let remaining_budget = total_budget.saturating_sub(elapsed_so_far);
        if remaining_budget.is_zero() {
            self.state
                .compositor
                .lock()
                .unwrap_or_else(|p| p.into_inner())
                .mark_failed_image(url);
            return Err("per-page image fetch budget exhausted".to_owned());
        }
        let img_timeout = remaining_budget.min(per_image_cap);
        let started = Instant::now();
        let fetch_res = self.state.http.fetch_with_policy_and_timeout(
            &FetchRequest {
                method: "GET".to_owned(),
                url: url.to_owned(),
                headers: BTreeMap::new(),
                body: None,
            },
            allow_file_subresource,
            img_timeout,
        );
        {
            let mut total = self
                .state
                .image_fetch_elapsed
                .lock()
                .unwrap_or_else(|p| p.into_inner());
            *total = total.saturating_add(started.elapsed());
        }
        let resp = match fetch_res {
            Ok(r) if (200..300).contains(&r.status) => r,
            Ok(r) => {
                self.state
                    .compositor
                    .lock()
                    .unwrap_or_else(|p| p.into_inner())
                    .mark_failed_image(url);
                return Err(format!("image fetch HTTP {}", r.status));
            }
            Err(err) => {
                self.state
                    .compositor
                    .lock()
                    .unwrap_or_else(|p| p.into_inner())
                    .mark_failed_image(url);
                return Err(err);
            }
        };
        let mut comp = self
            .state
            .compositor
            .lock()
            .unwrap_or_else(|p| p.into_inner());
        match comp.decode_and_cache_image(url, &resp.body_bytes) {
            Ok(info) => Ok(encode_image_info(info.handle, info.width, info.height)),
            Err(err) => {
                comp.mark_failed_image(url);
                Err(err)
            }
        }
    }

    fn handle_paint(&self, body: &[u8]) -> Result<Vec<u8>, String> {
        const MAX_PAINT_BYTES: usize = 16 * 1024 * 1024;
        if body.len() < 8 {
            return Err("truncated paint payload".to_owned());
        }
        if body.len() > MAX_PAINT_BYTES {
            return Err("display list exceeds 16 MiB limit".to_owned());
        }
        let page_w = i32::from_le_bytes(body[0..4].try_into().expect("4 bytes"));
        let page_h = i32::from_le_bytes(body[4..8].try_into().expect("4 bytes"));
        if page_w <= 0 || page_h <= 0 {
            return Err(format!("invalid paint page size {page_w}x{page_h}"));
        }
        let snap = PaintSnapshot {
            page_w,
            page_h,
            display_list: body[8..].to_vec(),
        };
        *self
            .state
            .last_paint
            .lock()
            .unwrap_or_else(|p| p.into_inner()) = Some(snap);
        Ok(b"ok".to_vec())
    }

    fn handle_navigate(&self, body: &[u8]) -> Result<Vec<u8>, String> {
        let url = std::str::from_utf8(body)
            .map_err(|_| "invalid UTF-8 navigation URL")?
            .trim();
        if url.is_empty() || url.len() > 8_192 || url.bytes().any(|b| b <= 0x1F || b == 0x7F) {
            return Err("invalid navigation URL".to_owned());
        }
        self.state.set_pending_navigation(url.to_owned());
        Ok(b"ok".to_vec())
    }

    fn handle_fetch(&self, body: &[u8]) -> Result<Vec<u8>, String> {
        let text = std::str::from_utf8(body).map_err(|_| "invalid UTF-8 fetch request")?;
        let val = json::parse(text)?;
        let method = val.get_str("method").unwrap_or("GET").to_owned();
        let url = val
            .get_str("url")
            .ok_or_else(|| "fetch request missing url".to_owned())?
            .to_owned();
        let mut headers = BTreeMap::new();
        if let Some(JsonVal::Obj(hdr_obj)) = val.get("headers") {
            for (k, v) in hdr_obj {
                if let Some(s) = v.as_str() {
                    headers.insert(k.clone(), s.to_owned());
                }
            }
        }
        let req_body = val.get_str("body").map(str::to_owned);

        // Allow `file://` subresources ONLY when `--allow-file` is enabled AND
        // the current top-level document itself was loaded from `file://`.
        let allow_file_subresource =
            self.state.http.allow_file && self.state.active_origin() == "file://";

        let resp = match self.state.http.fetch_with_file_policy(
            &FetchRequest {
                method,
                url,
                headers,
                body: req_body,
            },
            allow_file_subresource,
        ) {
            Ok(r) => {
                let body_text = r.body_text();
                let body_b64 = Base64::encode_string(&r.body_bytes);
                let mut out = String::from("{\"status\":");
                out.push_str(&r.status.to_string());
                out.push_str(",\"statusText\":");
                json::push_escaped(&mut out, &r.status_text);
                out.push_str(",\"url\":");
                json::push_escaped(&mut out, &r.url);
                out.push_str(",\"headers\":");
                out.push_str(&json::encode_string_map(&r.headers));
                out.push_str(",\"body\":");
                json::push_escaped(&mut out, &body_text);
                out.push_str(",\"bodyBase64\":");
                json::push_escaped(&mut out, &body_b64);
                out.push('}');
                out
            }
            Err(err) => {
                let mut out = String::from("{\"status\":0,\"error\":");
                json::push_escaped(&mut out, &err);
                out.push('}');
                out
            }
        };
        Ok(resp.into_bytes())
    }

    fn handle_cookie(&self, body: &[u8]) -> Result<Vec<u8>, String> {
        let text = std::str::from_utf8(body).map_err(|_| "invalid UTF-8 cookie request")?;
        let val = json::parse(text)?;
        let op = val.get_str("op").unwrap_or("");
        // Always scope cookies to the host-authoritative document URL.
        let url = self.state.active_url();
        let mut jar = self
            .state
            .http
            .cookies
            .lock()
            .unwrap_or_else(|p| p.into_inner());
        match op {
            "get" => Ok(jar.header_for(&url, false).into_bytes()),
            "set" => {
                if let Some(raw) = val.get_str("value") {
                    jar.store(&url, raw, false);
                }
                Ok(b"ok".to_vec())
            }
            _ => Err(format!("unknown cookie op: {op}")),
        }
    }

    fn handle_storage(&self, body: &[u8]) -> Result<Vec<u8>, String> {
        let text = std::str::from_utf8(body).map_err(|_| "invalid UTF-8 storage request")?;
        let val = json::parse(text)?;
        let op = val.get_str("op").unwrap_or("");
        let is_session = val.get_str("kind") == Some("session");
        // Always scope localStorage / sessionStorage to the host-authoritative origin.
        let origin = self.state.active_origin();
        let store_mutex = if is_session {
            &self.state.session_storage
        } else {
            &self.state.storage
        };
        let mut storage = store_mutex.lock().unwrap_or_else(|p| p.into_inner());
        match op {
            "dump" => Ok(json::encode_string_map(&storage.dump(&origin)).into_bytes()),
            "set" => {
                if let (Some(k), Some(v)) = (val.get_str("key"), val.get_str("value")) {
                    storage.set(&origin, k.to_owned(), v.to_owned())?;
                }
                Ok(b"ok".to_vec())
            }
            "remove" => {
                if let Some(k) = val.get_str("key") {
                    storage.remove(&origin, k);
                }
                Ok(b"ok".to_vec())
            }
            "clear" => {
                storage.clear(&origin);
                Ok(b"ok".to_vec())
            }
            _ => Err(format!("unknown storage op: {op}")),
        }
    }

    fn handle_console(&self, body: &[u8]) -> Result<Vec<u8>, String> {
        let text = String::from_utf8_lossy(body);
        let (level, msg) = text.split_once('\n').unwrap_or(("log", text.as_ref()));
        self.state
            .console_buf
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .push(level.to_owned(), msg.to_owned());
        if let Some(sink) = self
            .state
            .console_sink
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .clone()
        {
            sink(level, msg);
        }
        Ok(b"ok".to_vec())
    }
}

impl ServiceHandler for BrowserServiceBroker {
    fn call(&mut self, req: &[u8], out: &mut Vec<u8>) {
        out.clear();
        if req.len() < 2 {
            out.push(1);
            out.extend_from_slice(b"truncated service request");
            return;
        }
        let op = u16::from_le_bytes([req[0], req[1]]);
        match self.dispatch(op, &req[2..]) {
            Ok(payload) => {
                out.push(0);
                out.extend_from_slice(&payload);
            }
            Err(err) => {
                out.push(1);
                out.extend_from_slice(err.as_bytes());
            }
        }
    }
}

fn encode_image_info(handle: i64, width: i32, height: i32) -> Vec<u8> {
    let mut out = Vec::with_capacity(16);
    out.extend_from_slice(&handle.to_le_bytes());
    out.extend_from_slice(&width.to_le_bytes());
    out.extend_from_slice(&height.to_le_bytes());
    out
}

#[cfg(test)]
mod tests {
    use std::sync::{Arc, Mutex};
    use std::time::Duration;

    use sho_abi::broker::SVC_BROWSER_PAINT;
    use shoken::ServiceHandler;

    use crate::broker::{BrowserBrokerState, BrowserServiceBroker};
    use crate::cookies::CookieJar;
    use crate::http_client::HttpClient;

    #[test]
    fn handle_paint_enforces_size_limit_and_positive_dimensions() {
        let http = HttpClient::new(
            Arc::new(Mutex::new(CookieJar::default())),
            false,
            Duration::from_secs(2),
            "test".to_owned(),
        );
        let state = BrowserBrokerState::new(http, "about:blank".to_owned());
        let mut broker = BrowserServiceBroker::new(Arc::clone(&state));
        let mut out = Vec::new();

        // Non-positive dimensions rejected.
        let mut bad_dim = Vec::new();
        bad_dim.extend_from_slice(&SVC_BROWSER_PAINT.to_le_bytes());
        bad_dim.extend_from_slice(&0i32.to_le_bytes());
        bad_dim.extend_from_slice(&100i32.to_le_bytes());
        broker.call(&bad_dim, &mut out);
        assert_eq!(out[0], 1);
        assert!(state.take_last_paint().is_none());

        // Oversized (> 16 MiB) paint payload rejected cleanly.
        let mut oversized = vec![0u8; 2 + 16 * 1024 * 1024 + 1];
        oversized[0..2].copy_from_slice(&SVC_BROWSER_PAINT.to_le_bytes());
        oversized[2..6].copy_from_slice(&100i32.to_le_bytes());
        oversized[6..10].copy_from_slice(&100i32.to_le_bytes());
        broker.call(&oversized, &mut out);
        assert_eq!(out[0], 1);
        assert!(String::from_utf8_lossy(&out[1..]).contains("16 MiB"));
        assert!(state.take_last_paint().is_none());
    }
}
