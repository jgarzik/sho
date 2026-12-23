//! Sandboxed headless browser page backed by a default-deny `shoken` domain
//! linking `unicode`, `regexp`, `dom`, `html`, `css`, `font`, `layout`, and
//! browser `js`, paired with an isolated host compositor (`image`, `raster`).
//!
//! Every top-level navigation respawns a fresh isolated `shoken` domain on the
//! page's `Kernel` while carrying over only host-side origin-partitioned
//! cookies, Web Storage, and console sinks — guaranteeing complete JS realm,
//! listener, global-binding, and DOM memory isolation between pages.

use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use sho_abi::session::{REQ_BROWSER_HOST, SessionReply, decode_reply, frame_header};
use shoken::{
    CapTable, ChannelEndpoint, ChannelError, DomainHandle, DomainSpec, InstanceConfig, Kernel, Val,
};

use crate::broker::{BrowserBrokerState, BrowserServiceBroker, ConsoleSink};
use crate::compositor::{BG_TRANSPARENT, BG_WHITE, SCALE_ONE};
use crate::cookies::CookieJar;
use crate::http_client::{FetchRequest, HttpClient};
use crate::json;

/// Maximum chained guest-initiated `location` navigations followed automatically.
const MAX_GUEST_NAV_HOPS: usize = 5;
/// Minimum allowed screenshot device scale factor.
const MIN_SCREENSHOT_SCALE: f32 = 0.1;
/// Maximum allowed screenshot device scale factor.
const MAX_SCREENSHOT_SCALE: f32 = 8.0;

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

/// Options controlling [`BrowserPage::screenshot`].
#[derive(Clone, Debug, PartialEq)]
pub struct ScreenshotOptions {
    /// Capture the full scrollable page height rather than only the viewport.
    pub full_page: bool,
    /// Device pixel scale factor (`0.1..=8.0`, default `1.0`).
    pub scale: f32,
    /// Render over a transparent background instead of opaque white.
    pub omit_background: bool,
    /// Optional CSS selector cropping the capture to that element's bounding rect.
    pub selector: Option<String>,
}

impl Default for ScreenshotOptions {
    fn default() -> Self {
        Self {
            full_page: false,
            scale: 1.0,
            omit_background: false,
            selector: None,
        }
    }
}

/// Encoded PNG screenshot and its device-pixel dimensions.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ScreenshotResult {
    pub png: Vec<u8>,
    pub width: u32,
    pub height: u32,
}

/// Live headless browser page running inside a default-deny `shoken` domain.
pub struct BrowserPage {
    kernel: Kernel,
    config: BrowserConfig,
    handle: Option<DomainHandle>,
    in_tx: Option<ChannelEndpoint>,
    out_rx: Option<ChannelEndpoint>,
    broker_state: Arc<BrowserBrokerState>,
    timeout: Duration,
    current_url: String,
}

impl BrowserPage {
    /// Spawns a fresh default-deny browser domain linked with all 8 AOT-compiled
    /// renderer modules (`unicode`, `regexp`, `dom`, `html`, `css`, `font`,
    /// `layout`, `js`), backed by the isolated host compositor (`image`, `raster`).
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
        let initial_url = config.initial_url.clone();

        let mut page = Self {
            kernel,
            config,
            handle: None,
            in_tx: None,
            out_rx: None,
            broker_state,
            timeout,
            current_url: initial_url.clone(),
        };
        page.spawn_fresh_domain(&initial_url)?;
        Ok(page)
    }

    /// Tears down the active WASM domain and spawns a completely fresh
    /// default-deny domain (clean JS realm, clean DOM/CSS/HTML linear memory)
    /// bound to the shared host [`BrowserBrokerState`].
    fn spawn_fresh_domain(&mut self, initial_url: &str) -> Result<(), String> {
        self.shutdown_inner();
        self.broker_state.reset_visual();
        let _ = self.broker_state.take_pending_navigation();
        self.broker_state.set_active_url(initial_url.to_owned());

        let (in_tx, in_rx) = self.kernel.create_channel(64, 16 * 1024 * 1024);
        let (out_tx, out_rx) = self.kernel.create_channel(64, 16 * 1024 * 1024);

        // Default-deny capability table: ZERO FS, proc, env, or raw-net caps.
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
                BrowserServiceBroker::new(Arc::clone(&self.broker_state)),
                16 * 1024 * 1024,
                16 * 1024 * 1024,
            )
            .map_err(|e| format!("insert svc: {e:?}"))?;

        let mut spec = DomainSpec::new(crate::js_browser::compiled_module(), "eval_ipc")
            .with_linked_module("unicode", crate::unicode::compiled_module())
            .with_linked_module("regexp", crate::regexp::compiled_module())
            .with_linked_module("dom", crate::dom::compiled_module())
            .with_linked_module("html", crate::html::compiled_module())
            .with_linked_module("css", crate::css::compiled_module())
            .with_linked_module("font", crate::font::compiled_module())
            .with_linked_module("layout", crate::layout::compiled_module());
        spec.caps = caps;
        spec.args = vec![Val::I32(h_in.raw() as i32), Val::I32(h_out.raw() as i32)];
        spec.config = InstanceConfig {
            max_memory_pages: 8192,
            stack_bytes: 1 << 20,
            fuel_budget: self
                .config
                .fuel
                .unwrap_or(InstanceConfig::default().fuel_budget),
            ..InstanceConfig::default()
        };

        let handle = self
            .kernel
            .spawn(spec)
            .map_err(|e| format!("spawn browser domain: {e:?}"))?;

        let svc_str = h_svc.raw().to_string();
        let vw_str = self.config.viewport_w.to_string();
        let vh_str = self.config.viewport_h.to_string();
        let boot_frame = encode_browser_boot(&[
            ("svc_call", &svc_str),
            ("url", initial_url),
            ("viewport_w", &vw_str),
            ("viewport_h", &vh_str),
            ("user_agent", &self.config.user_agent),
        ]);

        self.handle = Some(handle);
        self.in_tx = Some(in_tx);
        self.out_rx = Some(out_rx);
        self.current_url = initial_url.to_owned();

        let boot_reply = self.send_frame(boot_frame)?;
        if boot_reply != "ok" {
            return Err(format!("browser boot failed: {boot_reply}"));
        }
        Ok(())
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

    /// Fetches `url` via the host HTTP/TLS/data/file client and loads the
    /// document in a brand-new isolated JS/DOM domain, following any
    /// guest-initiated `location` redirects up to [`MAX_GUEST_NAV_HOPS`].
    pub fn navigate(&mut self, url: &str) -> Result<NavigateResult, String> {
        self.navigate_with_file_policy(url, self.config.allow_file)
    }

    fn navigate_with_file_policy(
        &mut self,
        url: &str,
        allow_file: bool,
    ) -> Result<NavigateResult, String> {
        let mut target_url = url.to_owned();
        let mut allow_file_hop = allow_file;

        for _hop in 0..=MAX_GUEST_NAV_HOPS {
            let resp = self.broker_state.http.fetch_with_file_policy(
                &FetchRequest {
                    method: "GET".to_owned(),
                    url: target_url.clone(),
                    headers: Default::default(),
                    body: None,
                },
                allow_file_hop,
            )?;
            let body_text = resp.body_text();
            let html = match resp.media_type().as_deref() {
                None | Some("text/html" | "application/xhtml+xml" | "image/svg+xml") => body_text,
                Some(_) => wrap_plain_text_as_html(&body_text),
            };
            let mut res = self.load_html_in_fresh_domain(&html, &resp.url)?;
            res.status = resp.status;

            if let Some(next_url) = self.broker_state.take_pending_navigation() {
                allow_file_hop =
                    self.config.allow_file && self.broker_state.active_origin() == "file://";
                target_url = next_url;
                continue;
            }
            return Ok(res);
        }
        Err(format!(
            "too many client-side navigations (>{MAX_GUEST_NAV_HOPS})"
        ))
    }

    /// Loads raw HTML directly at `url` inside a fresh isolated JS/DOM domain.
    pub fn load_html(&mut self, html: &str, url: &str) -> Result<NavigateResult, String> {
        let res = self.load_html_in_fresh_domain(html, url)?;
        if let Some(next_url) = self.broker_state.take_pending_navigation() {
            let allow_file =
                self.config.allow_file && self.broker_state.active_origin() == "file://";
            return self.navigate_with_file_policy(&next_url, allow_file);
        }
        Ok(res)
    }

    fn load_html_in_fresh_domain(
        &mut self,
        html: &str,
        url: &str,
    ) -> Result<NavigateResult, String> {
        self.spawn_fresh_domain(url)?;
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
        self.broker_state.set_active_url(final_url.clone());
        Ok(NavigateResult {
            url: final_url,
            title,
            status: 200,
        })
    }

    fn follow_guest_navigation_if_pending(&mut self) -> Result<(), String> {
        if let Some(next_url) = self.broker_state.take_pending_navigation() {
            let allow_file =
                self.config.allow_file && self.broker_state.active_origin() == "file://";
            let _ = self.navigate_with_file_policy(&next_url, allow_file)?;
        }
        Ok(())
    }

    /// Evaluates JavaScript `script` in the page's global realm and returns its
    /// display string value (following any `location` navigation triggered).
    pub fn eval(&mut self, script: &str) -> Result<String, String> {
        let res = self.eval_raw(script)?;
        self.follow_guest_navigation_if_pending()?;
        Ok(res)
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

    /// Dispatches a real `click` event on the first element matching `selector`
    /// (following any `location` navigation triggered by click listeners).
    pub fn click(&mut self, selector: &str) -> Result<bool, String> {
        let script = format!("__websho.click({});", json::escape_string(selector));
        let res = self.eval_raw(&script)?;
        self.follow_guest_navigation_if_pending()?;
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

    /// Lays out and paints the active document inside the page domain, then
    /// rasterizes the resulting display list to PNG bytes inside the isolated
    /// host compositor.
    pub fn screenshot(&mut self, opts: &ScreenshotOptions) -> Result<ScreenshotResult, String> {
        if !opts.scale.is_finite()
            || opts.scale < MIN_SCREENSHOT_SCALE
            || opts.scale > MAX_SCREENSHOT_SCALE
        {
            return Err(format!(
                "invalid screenshot scale {} (expected {MIN_SCREENSHOT_SCALE}..={MAX_SCREENSHOT_SCALE})",
                opts.scale
            ));
        }
        let scale_fixed = (f64::from(opts.scale) * f64::from(SCALE_ONE))
            .round()
            .max(1.0) as i32;

        // Clear any prior paint snapshot so we never consume stale guest data.
        let _ = self.broker_state.take_last_paint();

        let has_selector = opts.selector.as_deref().is_some_and(|s| !s.is_empty());
        let mut opts_json = String::from("{\"fullPage\":");
        opts_json.push_str(if opts.full_page { "true" } else { "false" });
        if let Some(sel) = opts.selector.as_deref().filter(|s| !s.is_empty()) {
            opts_json.push_str(",\"selector\":");
            json::push_escaped(&mut opts_json, sel);
        }
        opts_json.push('}');

        let script = format!(
            "__websho.preparePaint({});",
            json::escape_string(&opts_json)
        );
        let meta_raw = self.eval_raw(&script)?;
        let meta = json::parse(&meta_raw)?;
        let snap = self
            .broker_state
            .take_last_paint()
            .ok_or_else(|| "page domain did not submit a display list".to_owned())?;

        let scale_ratio = f64::from(scale_fixed) / f64::from(SCALE_ONE);
        let (tx, ty, tw, th) = if has_selector {
            let clip = meta
                .get("clip")
                .ok_or_else(|| "selector screenshot missing clip rectangle".to_owned())?;
            let cx = clip
                .get_f64("x")
                .filter(|v| v.is_finite())
                .ok_or_else(|| "invalid screenshot clip x".to_owned())?;
            let cy = clip
                .get_f64("y")
                .filter(|v| v.is_finite())
                .ok_or_else(|| "invalid screenshot clip y".to_owned())?;
            let cw = clip
                .get_f64("w")
                .filter(|v| v.is_finite() && *v > 0.0)
                .ok_or_else(|| "invalid screenshot clip width".to_owned())?;
            let ch = clip
                .get_f64("h")
                .filter(|v| v.is_finite() && *v > 0.0)
                .ok_or_else(|| "invalid screenshot clip height".to_owned())?;
            checked_scaled_rect(cx, cy, cw, ch, scale_ratio)?
        } else if opts.full_page {
            let pw = meta
                .get_f64("pageW")
                .filter(|v| v.is_finite() && *v > 0.0)
                .unwrap_or(f64::from(snap.page_w));
            let ph = meta
                .get_f64("pageH")
                .filter(|v| v.is_finite() && *v > 0.0)
                .unwrap_or(f64::from(snap.page_h));
            checked_scaled_rect(0.0, 0.0, pw, ph, scale_ratio)?
        } else {
            checked_scaled_rect(
                0.0,
                0.0,
                f64::from(self.config.viewport_w),
                f64::from(self.config.viewport_h),
                scale_ratio,
            )?
        };

        let bg = if opts.omit_background {
            BG_TRANSPARENT
        } else {
            BG_WHITE
        };
        let png = self
            .broker_state
            .compositor
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .render_png(&snap.display_list, tx, ty, tw, th, scale_fixed, bg)?;

        Ok(ScreenshotResult {
            png,
            width: tw as u32,
            height: th as u32,
        })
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
            let rx = self
                .out_rx
                .as_ref()
                .ok_or_else(|| "browser page already closed".to_owned())?;
            match rx.recv_host() {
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
        self.out_rx.take();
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

/// Converts a CSS-pixel rectangle into checked device-pixel tile bounds
/// without risking signed integer overflow on huge or adversarial inputs.
fn checked_scaled_rect(
    x: f64,
    y: f64,
    w: f64,
    h: f64,
    scale_ratio: f64,
) -> Result<(i32, i32, i32, i32), String> {
    let limit = f64::from(i32::MAX / 2);
    let sx0 = (x * scale_ratio).floor();
    let sy0 = (y * scale_ratio).floor();
    let sx1 = ((x + w) * scale_ratio).ceil();
    let sy1 = ((y + h) * scale_ratio).ceil();
    for v in [sx0, sy0, sx1, sy1] {
        if !v.is_finite() || v.abs() > limit {
            return Err("screenshot rectangle coordinates out of range".to_owned());
        }
    }
    let x0 = sx0 as i64;
    let y0 = sy0 as i64;
    let x1 = sx1 as i64;
    let y1 = sy1 as i64;
    let tw = x1
        .checked_sub(x0)
        .filter(|&d| d > 0)
        .and_then(|d| i32::try_from(d).ok())
        .ok_or_else(|| "screenshot width out of range".to_owned())?;
    let th = y1
        .checked_sub(y0)
        .filter(|&d| d > 0)
        .and_then(|d| i32::try_from(d).ok())
        .ok_or_else(|| "screenshot height out of range".to_owned())?;
    let tx = i32::try_from(x0).map_err(|_| "screenshot x out of range".to_owned())?;
    let ty = i32::try_from(y0).map_err(|_| "screenshot y out of range".to_owned())?;
    Ok((tx, ty, tw, th))
}
