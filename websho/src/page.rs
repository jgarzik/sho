//! Sandboxed headless browser page backed by a per-site `execve` child
//! renderer process jailed with Linux x86-64 `seccomp-bpf` (running native
//! `shomado-js` + `dom`/`html`/`css`/`font`/`layout`/`regexp`/`unicode`),
//! paired with an isolated host WebAssembly compositor (`font`, `image`,
//! `raster`).
//!
//! Every top-level navigation kills the previous renderer process and spawns a
//! brand-new `execve` child (fresh ASLR, empty env, zero leaked fds, strict
//! `seccomp-bpf` allowlist) while carrying over only host-side
//! origin-partitioned cookies, Web Storage, and console sinks.

use std::path::PathBuf;
use std::sync::{Arc, Mutex};
use std::time::Duration;

use crate::broker::{BrowserBrokerState, BrowserServiceBroker, ConsoleSink};
use crate::compositor::{BG_TRANSPARENT, BG_WHITE, SCALE_ONE};
use crate::cookies::CookieJar;
use crate::http_client::{FetchRequest, HttpClient};
use crate::json;
use crate::renderer::{BrokerCodeCache, RendererProcess};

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
    /// Fail closed if Linux namespace/cgroup isolation cannot be entered.
    pub strict_sandbox: bool,
    /// Optional parent-delegated cgroup v2 directory (defaults to `WEBSHO_CGROUP_DIR`).
    pub cgroup_dir: Option<PathBuf>,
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
            strict_sandbox: false,
            cgroup_dir: std::env::var_os("WEBSHO_CGROUP_DIR")
                .filter(|v| !v.is_empty())
                .map(PathBuf::from),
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

/// Live headless browser page backed by a per-site `seccomp-bpf` jailed
/// renderer child process.
pub struct BrowserPage {
    config: BrowserConfig,
    renderer: Option<RendererProcess>,
    broker: BrowserServiceBroker,
    broker_state: Arc<BrowserBrokerState>,
    code_cache: Arc<BrokerCodeCache>,
    timeout: Duration,
    current_url: String,
}

impl BrowserPage {
    /// Spawns a fresh `seccomp-bpf` jailed renderer child running native
    /// `shomado-js` + DOM/HTML/CSS/layout/font, backed by the isolated host
    /// WebAssembly compositor (`font`, `image`, `raster`).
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
        let broker = BrowserServiceBroker::new(Arc::clone(&broker_state));
        let initial_url = config.initial_url.clone();

        let mut page = Self {
            config,
            renderer: None,
            broker,
            broker_state,
            code_cache: Arc::new(BrokerCodeCache::default()),
            timeout,
            current_url: initial_url.clone(),
        };
        page.spawn_fresh_domain(&initial_url)?;
        Ok(page)
    }

    /// Kills the active renderer child process and `execve`s a brand-new
    /// `seccomp-bpf` jailed renderer process (fresh ASLR, clean JS realm,
    /// clean DOM/CSS/HTML state) bound to the shared host [`BrowserBrokerState`].
    fn spawn_fresh_domain(&mut self, initial_url: &str) -> Result<(), String> {
        self.shutdown_inner();
        self.broker_state.reset_visual();
        let _ = self.broker_state.take_pending_navigation();
        self.broker_state.set_active_url(initial_url.to_owned());

        let mut proc = RendererProcess::spawn(
            self.config.fuel,
            self.config.strict_sandbox,
            self.config.cgroup_dir.clone(),
            Arc::clone(&self.code_cache),
        )?;

        let vw_str = self.config.viewport_w.to_string();
        let vh_str = self.config.viewport_h.to_string();
        let boot_kv = encode_browser_boot_kv(&[
            ("svc_call", "1"),
            ("url", initial_url),
            ("viewport_w", &vw_str),
            ("viewport_h", &vh_str),
            ("user_agent", &self.config.user_agent),
        ]);
        // Trusted builtin platform boot gets at least 10s so aggressive per-request
        // `--timeout-ms` values (e.g. 350ms) never flake during cold renderer startup.
        let boot_timeout = self.timeout.max(Duration::from_secs(10));
        proc.boot(&boot_kv, &mut self.broker, boot_timeout)?;

        self.renderer = Some(proc);
        self.current_url = initial_url.to_owned();
        Ok(())
    }

    /// Queries the jailed renderer child to verify `seccomp-bpf` blocks
    /// `openat`, `socket`, `fork`, and `fcntl(F_DUPFD_CLOEXEC)` with `EPERM`,
    /// disables `PR_SET_DUMPABLE`, enforces safe `rlimit`s, and uses sealed
    /// `memfd` SPSC ring IPC.
    pub fn probe_renderer_sandbox(&mut self) -> Result<String, String> {
        let proc = self
            .renderer
            .as_mut()
            .ok_or_else(|| "browser page already closed".to_owned())?;
        proc.probe_sandbox(&mut self.broker, self.timeout)
    }

    /// Returns the active renderer child's startup confinement report.
    pub fn renderer_sandbox_report(&self) -> Option<&str> {
        self.renderer.as_ref().map(RendererProcess::sandbox_report)
    }

    /// Returns the parent-owned read-only [`BrokerCodeCache`] shared with
    /// renderer children over `SCM_RIGHTS`.
    pub fn broker_code_cache(&self) -> &Arc<BrokerCodeCache> {
        &self.code_cache
    }

    /// Compiles and runs `wasm` inside the jailed renderer via the broker's
    /// read-only `SharedCodeMemfd` cache over `SCM_RIGHTS` and verifies kernel
    /// seal immutability.
    pub fn probe_shared_code_cache(&mut self, wasm: &[u8]) -> Result<String, String> {
        let proc = self
            .renderer
            .as_mut()
            .ok_or_else(|| "browser page already closed".to_owned())?;
        proc.probe_shared_code_cache(wasm, &mut self.broker, self.timeout)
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
        let proc = self
            .renderer
            .as_mut()
            .ok_or_else(|| "browser page already closed".to_owned())?;
        proc.eval(script, &mut self.broker, self.timeout)
    }

    fn shutdown_inner(&mut self) {
        if let Some(mut proc) = self.renderer.take() {
            proc.kill_and_reap();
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

fn encode_browser_boot_kv(pairs: &[(&str, &str)]) -> Vec<u8> {
    let mut out = Vec::new();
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
