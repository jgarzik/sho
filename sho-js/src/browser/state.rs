//! Encapsulated per-runtime Browser host state for `websho` and browser tests.

use std::any::Any;

use crate::browser::bridge::{DocEngine, GetKey, NodeKind};
use crate::ext::{HostState, HostTracer};
use crate::fxhash::FxHashMap;
use crate::host::{CLOCK_MONOTONIC_NS, host_clock_now_ms, host_clock_read_u64, host_ipc_call};
use crate::runtime::Runtime;
use crate::value::{GcRef, JsValue};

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

/// Per-`Runtime` browser state implementing [`HostState`] so DOM wrapper
/// caches and named JS roots are traced across every GC.
pub struct BrowserState {
    pub boot: BrowserBootConfig,
    pub doc_engine: DocEngine,
    /// Cached `NodeId -> JS wrapper object` preserving `el === el` identity.
    pub wrappers: FxHashMap<i64, JsValue>,
    /// Named JS roots (`controller`, `document`, `flushMutations`, etc.).
    pub roots: FxHashMap<String, JsValue>,
    pub boot_ms: f64,
    pub boot_mono_ns: u64,
    pub console_logs: Vec<(String, String)>,
    /// Number of host-bundled fonts already opened into `shomado_font`.
    pub booted_fonts: u8,
}

impl BrowserState {
    /// Creates a fresh [`BrowserState`] from `boot`.
    pub fn from_boot(boot: BrowserBootConfig) -> Self {
        let boot_ms = host_clock_now_ms();
        let boot_mono_ns = host_clock_read_u64(CLOCK_MONOTONIC_NS)
            .unwrap_or_else(|| (boot_ms.max(0) as u64).saturating_mul(1_000_000));
        Self {
            boot,
            doc_engine: DocEngine::new(),
            wrappers: FxHashMap::default(),
            roots: FxHashMap::default(),
            boot_ms: boot_ms as f64,
            boot_mono_ns,
            console_logs: Vec::new(),
            booted_fonts: 0,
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
        // Keep wrappers for connected/document/shadow-hosted nodes strongly
        // rooted so event listeners and expandos on live DOM nodes survive GC.
        // Detached nodes are weakly tracked in `wrappers` and reclaimed by
        // `sweep_weak_refs` once JS drops all references to them.
        for (&node_id, &v) in &self.wrappers {
            let connected = self
                .doc_engine
                .get(node_id, GetKey::Parent)
                .is_ok_and(|p| p > 0)
                || self
                    .doc_engine
                    .get(node_id, GetKey::Host)
                    .is_ok_and(|h| h > 0)
                || self
                    .doc_engine
                    .get(node_id, GetKey::Kind)
                    .is_ok_and(|k| k == NodeKind::Document as i64);
            if connected {
                tracer.mark_value(v);
            }
        }
    }

    fn sweep_weak_refs(&mut self, is_live: &dyn Fn(GcRef) -> bool) {
        let mut dead_ids = Vec::new();
        self.wrappers.retain(|&node_id, &mut val| {
            let keep = match val.as_object_ref() {
                Some(r) => is_live(r),
                None => false,
            };
            if !keep {
                dead_ids.push(node_id);
            }
            keep
        });
        for node_id in dead_ids {
            let is_detached_root = self
                .doc_engine
                .get(node_id, GetKey::Parent)
                .is_ok_and(|p| p == 0)
                && self
                    .doc_engine
                    .get(node_id, GetKey::Host)
                    .is_ok_and(|h| h == 0)
                && self
                    .doc_engine
                    .get(node_id, GetKey::Kind)
                    .is_ok_and(|k| k != NodeKind::Document as i64);
            if is_detached_root {
                let _ = self.doc_engine.free(node_id);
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
