//! Sandboxed headless browser page backed by a single default-deny `shoken`
//! domain linking `unicode`, `regexp`, `dom`, `html`, `css`, and browser `js`.

use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use sho_abi::session::{REQ_BROWSER_HOST, SessionReply, decode_reply, frame_header};
use shoken::{
    CapTable, ChannelEndpoint, ChannelError, DomainHandle, DomainSpec, InstanceConfig, Kernel, Val,
};

use crate::broker::{BrowserBrokerState, BrowserServiceBroker, ConsoleSink};
use crate::cookies::CookieJar;
use crate::http_client::{FetchRequest, HttpClient};
use crate::json;

/// Configuration for a [`BrowserPage`] sandboxed session.
#[derive(Clone, Debug)]
pub struct BrowserConfig {
    pub initial_url: String,
    pub viewport_w: u32,
    pub viewport_h: u32,
    pub allow_file: bool,
    pub timeout_ms: u64,
    pub fuel: Option<u64>,
    pub workers: usize,
    pub user_agent: String,
}

impl Default for BrowserConfig {
    fn default() -> Self {
        Self {
            initial_url: "about:blank".to_owned(),
            viewport_w: 1280,
            viewport_h: 800,
            allow_file: false,
            timeout_ms: 30_000,
            fuel: None,
            workers: 1,
            user_agent: "Mozilla/5.0 (X11; Linux x86_64) ShoWeb/0.1".to_owned(),
        }
    }
}

/// Summary returned by [`BrowserPage::navigate`] or [`BrowserPage::load_html`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct NavigateResult {
    pub url: String,
    pub title: String,
    pub status: u16,
}

/// Live headless browser page running inside a default-deny `shoken` domain.
pub struct BrowserPage {
    _kernel: Kernel,
    handle: Option<DomainHandle>,
    in_tx: Option<ChannelEndpoint>,
    out_rx: ChannelEndpoint,
    broker_state: Arc<BrowserBrokerState>,
    timeout: Duration,
    current_url: String,
}

impl BrowserPage {
    /// Spawns a fresh default-deny browser domain linked with all 6 AOT-compiled
    /// `shomado` guest modules (`unicode`, `regexp`, `dom`, `html`, `css`, `js`).
    pub fn new(config: BrowserConfig) -> Result<Self, String> {
        let timeout = Duration::from_millis(config.timeout_ms.max(100));
        let cookies = Arc::new(Mutex::new(CookieJar::default()));
        let http = HttpClient::new(
            cookies,
            config.allow_file,
            timeout,
            config.user_agent.clone(),
        );
        let broker_state = BrowserBrokerState::new(http, config.initial_url.clone());

        let kernel = Kernel::new(config.workers.max(1));
        let (in_tx, in_rx) = kernel.create_channel(64, 16 * 1024 * 1024);
        let (out_tx, out_rx) = kernel.create_channel(64, 16 * 1024 * 1024);

        // Default-deny capability table: ZERO FS, proc, env, or raw-net caps!
        let mut caps = CapTable::new();
        caps.set_allow_log(true);
        caps.set_allow_code_load(true);
        let h_in = caps
            .insert(in_rx)
            .map_err(|e| format!("insert in_rx: {e:?}"))?;
        let h_out = caps
            .insert(out_tx)
            .map_err(|e| format!("insert out_tx: {e:?}"))?;
        let h_svc = caps
            .insert_service(
                BrowserServiceBroker::new(Arc::clone(&broker_state)),
                16 * 1024 * 1024,
                16 * 1024 * 1024,
            )
            .map_err(|e| format!("insert svc: {e:?}"))?;

        let mut spec = DomainSpec::new(crate::js_browser::compiled_module(), "eval_ipc")
            .with_linked_module("unicode", crate::unicode::compiled_module())
            .with_linked_module("regexp", crate::regexp::compiled_module())
            .with_linked_module("dom", crate::dom::compiled_module())
            .with_linked_module("html", crate::html::compiled_module())
            .with_linked_module("css", crate::css::compiled_module());
        spec.caps = caps;
        spec.args = vec![Val::I32(h_in.raw() as i32), Val::I32(h_out.raw() as i32)];
        spec.config = InstanceConfig {
            max_memory_pages: 8192,
            fuel_budget: config.fuel.unwrap_or(InstanceConfig::default().fuel_budget),
            ..InstanceConfig::default()
        };

        let handle = kernel
            .spawn(spec)
            .map_err(|e| format!("spawn browser domain: {e:?}"))?;

        let svc_str = h_svc.raw().to_string();
        let vw_str = config.viewport_w.to_string();
        let vh_str = config.viewport_h.to_string();
        let boot_frame = encode_browser_boot(&[
            ("svc_call", &svc_str),
            ("url", &config.initial_url),
            ("viewport_w", &vw_str),
            ("viewport_h", &vh_str),
            ("user_agent", &config.user_agent),
        ]);

        let mut page = Self {
            _kernel: kernel,
            handle: Some(handle),
            in_tx: Some(in_tx),
            out_rx,
            broker_state,
            timeout,
            current_url: config.initial_url,
        };

        let boot_reply = page.send_frame(boot_frame)?;
        if boot_reply != "ok" {
            return Err(format!("browser boot failed: {boot_reply}"));
        }
        Ok(page)
    }

    /// Installs an optional real-time callback for guest `console.*` messages.
    pub fn set_console_sink(&self, sink: Option<ConsoleSink>) {
        self.broker_state.set_console_sink(sink);
    }

    /// Returns the shared broker state (cookies, origin storage, console logs).
    pub fn broker_state(&self) -> &Arc<BrowserBrokerState> {
        &self.broker_state
    }

    /// Returns the current page URL.
    pub fn current_url(&self) -> &str {
        &self.current_url
    }

    /// Fetches `url` via the host HTTP/TLS/data/file client and loads the HTML
    /// document (executing `<script>` tags, `document.write()`, CSS, and
    /// `DOMContentLoaded`/`load` events).
    pub fn navigate(&mut self, url: &str) -> Result<NavigateResult, String> {
        let resp = self.broker_state.http.fetch(&FetchRequest {
            method: "GET".to_owned(),
            url: url.to_owned(),
            headers: Default::default(),
            body: None,
        })?;
        self.broker_state.set_active_url(resp.url.clone());
        let body_text = resp.body_text();
        let html = match resp.media_type().as_deref() {
            None | Some("text/html" | "application/xhtml+xml" | "image/svg+xml") => body_text,
            Some(_) => wrap_plain_text_as_html(&body_text),
        };
        let mut res = self.load_html(&html, &resp.url)?;
        res.status = resp.status;
        Ok(res)
    }

    /// Loads raw HTML directly at `url` inside the browser page.
    pub fn load_html(&mut self, html: &str, url: &str) -> Result<NavigateResult, String> {
        self.broker_state.set_active_url(url.to_owned());
        let script = format!(
            "__websho.loadHtml({}, {});",
            json::escape_string(html),
            json::escape_string(url)
        );
        let raw = self.eval_raw(&script)?;
        let parsed = json::parse(&raw)?;
        let final_url = parsed.get_str("url").unwrap_or(url).to_owned();
        let title = parsed.get_str("title").unwrap_or("").to_owned();
        self.current_url = final_url.clone();
        Ok(NavigateResult {
            url: final_url,
            title,
            status: 200,
        })
    }

    /// Evaluates JavaScript `script` in the page's global realm and returns its
    /// display string value.
    pub fn eval(&mut self, script: &str) -> Result<String, String> {
        self.eval_raw(script)
    }

    /// Runs `document.querySelector` or `querySelectorAll` and returns a JSON
    /// array of `{ tag, id, className, text, outerHTML }` matches.
    pub fn query_selector(&mut self, selector: &str, all: bool) -> Result<String, String> {
        let script = format!(
            "__websho.querySelector({}, {});",
            json::escape_string(selector),
            if all { "true" } else { "false" }
        );
        self.eval_raw(&script)
    }

    /// Serializes the document HTML or the `outerHTML` of the first element
    /// matching `selector`.
    pub fn get_html(&mut self, selector: Option<&str>) -> Result<String, String> {
        let script = match selector {
            Some(sel) => format!("__websho.getHtml({});", json::escape_string(sel)),
            None => "__websho.getHtml();".to_owned(),
        };
        self.eval_raw(&script)
    }

    /// Computes CSS property `prop` on the first element matching `selector`.
    pub fn get_computed_style(&mut self, selector: &str, prop: &str) -> Result<String, String> {
        let script = format!(
            "__websho.getComputedStyle({}, {});",
            json::escape_string(selector),
            json::escape_string(prop)
        );
        self.eval_raw(&script)
    }

    /// Dispatches a real `click` event on the first element matching `selector`.
    pub fn click(&mut self, selector: &str) -> Result<bool, String> {
        let script = format!("__websho.click({});", json::escape_string(selector));
        let res = self.eval_raw(&script)?;
        Ok(res == "true")
    }

    /// Returns `document.cookie` for the active page.
    pub fn get_cookies(&mut self) -> Result<String, String> {
        self.eval_raw("__websho.getCookies();")
    }

    /// Returns the JSON snapshot of `localStorage` for the active origin.
    pub fn get_local_storage(&mut self) -> Result<String, String> {
        self.eval_raw("__websho.getLocalStorage();")
    }

    /// Returns all captured `console.*` entries `(level, message)`.
    pub fn console_logs(&self) -> Vec<(String, String)> {
        self.broker_state.console_logs()
    }

    /// Closes the browser domain cleanly.
    pub fn close(mut self) {
        self.shutdown_inner();
    }

    fn eval_raw(&mut self, script: &str) -> Result<String, String> {
        self.send_frame(script.as_bytes().to_vec())
    }

    fn send_frame(&mut self, frame: Vec<u8>) -> Result<String, String> {
        let tx = self
            .in_tx
            .as_ref()
            .ok_or_else(|| "browser page already closed".to_owned())?;
        tx.send_host(frame)
            .map_err(|e| format!("send to browser domain failed: {e:?}"))?;

        let deadline = Instant::now() + self.timeout;
        loop {
            match self.out_rx.recv_host() {
                Ok(raw) => {
                    return match decode_reply(&raw) {
                        Some(SessionReply::Value(s)) => Ok(s.to_owned()),
                        Some(SessionReply::Error(e)) => Err(e.to_owned()),
                        Some(SessionReply::Exit { body, .. }) => Ok(body.to_owned()),
                        None => Ok(String::from_utf8_lossy(&raw).into_owned()),
                    };
                }
                Err(ChannelError::Empty) => {
                    if Instant::now() >= deadline {
                        if let Some(handle) = &self.handle {
                            handle.cancel();
                        }
                        self.shutdown_inner();
                        return Err(format!(
                            "browser script timed out after {} ms",
                            self.timeout.as_millis()
                        ));
                    }
                    std::thread::sleep(Duration::from_millis(1));
                }
                Err(e) => {
                    if let Some(handle) = self.handle.take() {
                        let outcome = handle.join();
                        return Err(format!(
                            "browser domain terminated ({e:?}): {:?}",
                            outcome.result
                        ));
                    }
                    return Err(format!("browser channel closed: {e:?}"));
                }
            }
        }
    }

    fn shutdown_inner(&mut self) {
        self.in_tx.take();
        if let Some(handle) = self.handle.take() {
            handle.cancel();
            let _ = handle.join();
        }
    }
}

impl Drop for BrowserPage {
    fn drop(&mut self) {
        self.shutdown_inner();
    }
}

fn wrap_plain_text_as_html(text: &str) -> String {
    let mut out = String::with_capacity(text.len() + 80);
    out.push_str("<!doctype html><html><head></head><body><pre>");
    for ch in text.chars() {
        match ch {
            '&' => out.push_str("&amp;"),
            '<' => out.push_str("&lt;"),
            '>' => out.push_str("&gt;"),
            '"' => out.push_str("&quot;"),
            c => out.push(c),
        }
    }
    out.push_str("</pre></body></html>");
    out
}

fn encode_browser_boot(pairs: &[(&str, &str)]) -> Vec<u8> {
    let mut out = Vec::new();
    out.extend_from_slice(&frame_header(REQ_BROWSER_HOST));
    for &(k, v) in pairs {
        out.extend_from_slice(&(k.len() as u32).to_le_bytes());
        out.extend_from_slice(k.as_bytes());
        out.extend_from_slice(&(v.len() as u32).to_le_bytes());
        out.extend_from_slice(v.as_bytes());
    }
    out
}
