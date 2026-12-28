//! Command-line interface for `websho` (one-shot URL inspection / JS eval and
//! remote WebSocket + Protobuf control server mode).

use std::fs;
use std::path::PathBuf;

use clap::Parser;

use crate::page::{BrowserConfig, BrowserPage, ScreenshotOptions};

/// Sandboxed pure-Rust headless browser built on `shoken` and `shomado`.
#[derive(Parser, Debug)]
#[command(name = "websho", version, about)]
pub struct Cli {
    /// URL to open (`http://`, `https://`, `data:`, `about:blank`, or opt-in `file://`).
    pub url: Option<String>,

    /// Print the serialized live DOM HTML after scripts finish.
    #[arg(long)]
    pub dump_dom: bool,

    /// Evaluate a JavaScript expression in the page and print the result.
    #[arg(long = "eval", short = 'e')]
    pub eval: Option<String>,

    /// Drain pending timers and microtasks before printing output.
    #[arg(long)]
    pub wait_idle: bool,

    /// Query the first element matching a CSS selector and print its text/HTML.
    #[arg(long)]
    pub query: Option<String>,

    /// Print captured `console.*` messages to stderr.
    #[arg(long)]
    pub console: bool,

    /// Render the page to a PNG screenshot file.
    #[arg(long)]
    pub screenshot: Option<PathBuf>,

    /// Capture the full scrollable page height (for `--screenshot`).
    #[arg(long)]
    pub full_page: bool,

    /// Device pixel scale factor for `--screenshot` (default: `1.0`).
    #[arg(long, default_value_t = 1.0)]
    pub scale: f32,

    /// Render over a transparent background instead of white (for `--screenshot`).
    #[arg(long)]
    pub omit_background: bool,

    /// Start the WebSocket + Protobuf v1 control server on `<host:port>`.
    #[arg(long)]
    pub listen: Option<String>,

    /// Allowlisted browser `Origin` header for `--listen` WebSocket connections (repeatable).
    #[arg(long = "allow-origin")]
    pub allow_origin: Vec<String>,

    /// Optional shared bearer token required on `--listen` WebSocket upgrades.
    #[arg(long)]
    pub auth_token: Option<String>,

    /// Permit loading `file://` URLs (blocked by default-deny sandbox).
    #[arg(long)]
    pub allow_file: bool,

    /// Fail closed if Linux namespace/cgroup isolation cannot be entered (e.g.
    /// when host AppArmor restricts unprivileged `CLONE_NEWUSER`).
    #[arg(long)]
    pub strict_sandbox: bool,

    /// Per-operation execution timeout in milliseconds.
    #[arg(long, default_value_t = 30_000)]
    pub timeout_ms: u64,

    /// Optional WebAssembly instruction fuel cap per browser page.
    #[arg(long)]
    pub fuel: Option<u64>,

    /// Viewport size formatted as `<width>x<height>` (default: `1280x800`).
    #[arg(long, default_value = "1280x800")]
    pub viewport: String,

    /// Number of `shoken` worker threads.
    #[arg(long, default_value_t = 1)]
    pub workers: usize,
}

impl Cli {
    pub fn parse_viewport(&self) -> Result<(u32, u32), String> {
        let (w_str, h_str) = self
            .viewport
            .split_once('x')
            .ok_or_else(|| format!("invalid --viewport `{}` (expected WxH)", self.viewport))?;
        let w = w_str
            .parse::<u32>()
            .map_err(|_| format!("invalid viewport width `{w_str}`"))?;
        let h = h_str
            .parse::<u32>()
            .map_err(|_| format!("invalid viewport height `{h_str}`"))?;
        if w == 0 || h == 0 {
            return Err("viewport dimensions must be positive".to_owned());
        }
        Ok((w, h))
    }

    pub fn to_browser_config(&self, initial_url: String) -> Result<BrowserConfig, String> {
        let (viewport_w, viewport_h) = self.parse_viewport()?;
        Ok(BrowserConfig {
            initial_url,
            viewport_w,
            viewport_h,
            allow_file: self.allow_file,
            strict_sandbox: self.strict_sandbox,
            timeout_ms: self.timeout_ms,
            fuel: self.fuel,
            workers: self.workers.max(1),
            ..BrowserConfig::default()
        })
    }
}

/// Runs the `websho` CLI or WebSocket + Protobuf v1 control server.
pub fn run_cli(cli: Cli) -> Result<u8, String> {
    if let Some(addr) = &cli.listen {
        let cfg = cli.to_browser_config("about:blank".to_owned())?;
        let auth = crate::ws_server::WsAuthConfig {
            allowed_origins: cli.allow_origin.clone(),
            auth_token: cli.auth_token.clone(),
        };
        let server = crate::ws_server::WsControlServer::bind_with_auth(addr, cfg, auth)?;
        let bound = server.local_addr()?;
        eprintln!("websho listening on ws://{bound} (protobuf websho.v1)");
        server.serve()?;
        return Ok(0);
    }

    let url = cli.url.clone().unwrap_or_else(|| "about:blank".to_owned());
    let cfg = cli.to_browser_config("about:blank".to_owned())?;
    let mut page = BrowserPage::new(cfg)?;
    let nav = page.navigate(&url)?;

    if cli.wait_idle {
        let _ = page.eval("undefined;");
    }

    let mut handled = false;
    if let Some(expr) = &cli.eval {
        let result = page.eval(expr)?;
        println!("{result}");
        handled = true;
    } else if let Some(sel) = &cli.query {
        let matches = page.query_selector(sel, false)?;
        println!("{matches}");
        handled = true;
    } else if cli.dump_dom {
        let html = page.get_html(None)?;
        println!("{html}");
        handled = true;
    }

    if let Some(path) = &cli.screenshot {
        let shot = page.screenshot(&ScreenshotOptions {
            full_page: cli.full_page,
            scale: cli.scale,
            omit_background: cli.omit_background,
            selector: None,
        })?;
        fs::write(path, &shot.png)
            .map_err(|e| format!("write screenshot {}: {e}", path.display()))?;
        handled = true;
    }

    if !handled {
        println!("{} ({})", nav.url, nav.title);
    }

    if cli.console {
        for (level, msg) in page.console_logs() {
            eprintln!("[console.{level}] {msg}");
        }
    }

    page.close();
    Ok(0)
}
