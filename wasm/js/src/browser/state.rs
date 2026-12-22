//! Encapsulated per-runtime Browser host state for `websho` and browser tests.

use std::any::Any;

use crate::browser::bridge::DocEngine;
use crate::ext::{HostState, HostTracer};
use crate::fxhash::FxHashMap;
use crate::host::{host_clock_now_ms, host_ipc_call};
use crate::runtime::Runtime;
use crate::value::JsValue;

/// Parsed framed `BrowserHost` boot configuration sent by `websho`.
#[derive(Clone, Debug)]
pub struct BrowserBootConfig {
    pub svc_call: u32,
    pub url: String,
    pub origin: String,
    pub viewport_w: u32,
    pub viewport_h: u32,
    pub user_agent: String,
}

impl Default for BrowserBootConfig {
    fn default() -> Self {
        Self {
            svc_call: 0,
            url: "about:blank".to_owned(),
            origin: "null".to_owned(),
            viewport_w: 1280,
            viewport_h: 800,
            user_agent: "Mozilla/5.0 (X11; Linux x86_64) ShoWeb/0.1".to_owned(),
        }
    }
}

impl BrowserBootConfig {
    /// Parses a length-prefixed `(key, value)` payload from
    /// [`sho_abi::session::SessionReq::BrowserHost`].
    pub fn parse_framed(payload: &[u8]) -> Self {
        let mut cfg = Self::default();
        for (k, v) in sho_abi::session::KvIter::new(payload) {
            match k {
                "svc_call" => cfg.svc_call = v.parse().unwrap_or(0),
                "url" if !v.is_empty() => cfg.url = v.to_owned(),
                "origin" if !v.is_empty() => cfg.origin = v.to_owned(),
                "viewport_w" => cfg.viewport_w = v.parse().unwrap_or(1280).max(1),
                "viewport_h" => cfg.viewport_h = v.parse().unwrap_or(800).max(1),
                "user_agent" if !v.is_empty() => cfg.user_agent = v.to_owned(),
                _ => {}
            }
        }
        cfg
    }
}

/// Active timer entry registered via browser `setTimeout` / `setInterval`.
#[derive(Clone, Debug)]
pub struct BrowserTimer {
    pub id: u32,
    pub callback: JsValue,
    pub due_ms: f64,
    pub interval_ms: Option<f64>,
    pub cancelled: bool,
}

/// Per-`Runtime` browser state implementing [`HostState`] so DOM wrapper
/// caches, named JS roots, and timer callbacks are traced across every GC.
pub struct BrowserState {
    pub boot: BrowserBootConfig,
    pub doc_engine: DocEngine,
    /// Cached `NodeId -> JS wrapper object` preserving `el === el` identity.
    pub wrappers: FxHashMap<i64, JsValue>,
    /// Named JS roots (`__websho`, `document`, `MutationObserver` queue, etc.).
    pub roots: FxHashMap<String, JsValue>,
    /// Pending browser timers (`setTimeout` / `setInterval`).
    pub timers: Vec<BrowserTimer>,
    pub next_timer_id: u32,
    pub boot_ms: f64,
    pub document_id: i64,
    pub master_sheet: i64,
    pub console_logs: Vec<(String, String)>,
}

impl BrowserState {
    /// Creates a fresh [`BrowserState`] from `boot`.
    pub fn from_boot(boot: BrowserBootConfig) -> Self {
        Self {
            boot,
            doc_engine: DocEngine::new(),
            wrappers: FxHashMap::default(),
            roots: FxHashMap::default(),
            timers: Vec::new(),
            next_timer_id: 1,
            boot_ms: host_clock_now_ms() as f64,
            document_id: 0,
            master_sheet: 0,
            console_logs: Vec::new(),
        }
    }

    /// Looks up a named JS root value.
    pub fn root(&self, name: &str) -> Option<JsValue> {
        self.roots.get(name).copied()
    }

    /// Stores a named JS root value so GC keeps it alive.
    pub fn set_root(&mut self, name: impl Into<String>, value: JsValue) {
        self.roots.insert(name.into(), value);
    }

    /// Looks up a cached JS wrapper for DOM `node_id`.
    pub fn wrapper(&self, node_id: i64) -> Option<JsValue> {
        self.wrappers.get(&node_id).copied()
    }

    /// Stores a JS wrapper for DOM `node_id`.
    pub fn set_wrapper(&mut self, node_id: i64, value: JsValue) {
        self.wrappers.insert(node_id, value);
    }

    /// Removes a cached JS wrapper for DOM `node_id`.
    pub fn delete_wrapper(&mut self, node_id: i64) {
        self.wrappers.remove(&node_id);
    }

    /// Clears all cached JS wrappers (e.g. on full document navigation).
    pub fn clear_wrappers(&mut self) {
        self.wrappers.clear();
    }

    /// Invokes the `websho` pure-Rust host service broker over `OP_IPC_CALL`.
    pub fn service_call(&self, op: u16, body: &[u8]) -> Result<Vec<u8>, String> {
        let svc_call = self.boot.svc_call;
        if svc_call == 0 {
            return Err("browser host service channel unavailable".to_owned());
        }
        let mut req = Vec::with_capacity(2 + body.len());
        req.extend_from_slice(&op.to_le_bytes());
        req.extend_from_slice(body);
        let mut resp = Vec::new();
        let n = host_ipc_call(svc_call, &req, &mut resp);
        if n <= 0 || (n as usize) > resp.len() {
            return Err(format!("browser service call failed (ring status {n})"));
        }
        let slice = &resp[..n as usize];
        if slice[0] == 0 {
            Ok(slice[1..].to_vec())
        } else {
            Err(String::from_utf8_lossy(&slice[1..]).into_owned())
        }
    }
}

impl HostState for BrowserState {
    fn as_any(&self) -> &dyn Any {
        self
    }

    fn as_any_mut(&mut self) -> &mut dyn Any {
        self
    }

    fn trace_roots(&self, tracer: &mut HostTracer<'_>) {
        for &v in self.roots.values() {
            tracer.mark_value(v);
        }
        for &v in self.wrappers.values() {
            tracer.mark_value(v);
        }
        for timer in &self.timers {
            if !timer.cancelled {
                tracer.mark_value(timer.callback);
            }
        }
    }
}

/// Returns a shared reference to the installed [`BrowserState`], if any.
pub fn browser_state(rt: &Runtime) -> Option<&BrowserState> {
    rt.host_state::<BrowserState>()
}

/// Returns a mutable reference to the installed [`BrowserState`], if any.
pub fn browser_state_mut(rt: &mut Runtime) -> Option<&mut BrowserState> {
    rt.host_state_mut::<BrowserState>()
}
