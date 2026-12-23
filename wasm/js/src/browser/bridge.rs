//! Direct O(1) cross-module bridge to `shomado_dom`, `shomado_html`, and
//! `shomado_css`.
//!
//! On `wasm32-unknown-unknown`, [`DocEngine`] is a zero-sized handle calling
//! imported `"dom"::*`, `"html"::*`, and `"css"::*` Core 1.0 functions linked
//! inside the same `shoken::Store` (isolated linear memories, shared fuel).
//! On native host targets, [`DocEngine`] directly owns an isolated
//! `shomado_dom::Dom`, parser table, and CSS sheet store with zero
//! `thread_local!` state.

pub use sho_abi::dom::{
    AttachMode, BoundaryKey, DomError, GetKey, Namespace, NodeId, NodeKind, ReadKey, RecordKey,
    state_bits,
};

/// Parser flags matching `shomado_html::tree::parser_flags`.
pub mod html_parser_flags {
    pub const SCRIPTING: i32 = 1 << 0;
    pub const PAUSE_ELEMENTS: i32 = 1 << 1;
    pub const NO_SNIFF: i32 = 1 << 2;
}

/// Feed flags matching `shomado_html::tree::feed_flags`.
pub mod html_feed_flags {
    pub const EOF: i32 = 1 << 0;
    pub const DOCUMENT_WRITE: i32 = 1 << 1;
}

/// Feed return codes matching `shomado_html::tree::FeedStatus`.
pub mod html_feed_status {
    pub const NEED_MORE: i64 = 0;
    pub const DONE: i64 = 1;
    pub const PAUSED: i64 = 2;
    pub const TRANSCODE: i64 = 3;
}

/// Cascade origin priority matching `shomado_css::sheet::Origin`.
pub mod css_origin {
    pub const DETACH: i32 = -1;
    pub const USER_AGENT: i32 = 0;
    pub const USER: i32 = 1;
    pub const AUTHOR: i32 = 2;
}

/// Snapshot of a single DOM mutation record drained via `poll_records`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct MutationRecordData {
    pub target: NodeId,
    pub previous_sibling: NodeId,
    pub next_sibling: NodeId,
    pub added: Vec<NodeId>,
    pub removed: Vec<NodeId>,
    pub attribute_name: Option<String>,
    pub old_value: Option<String>,
}

#[cfg(target_arch = "wasm32")]
#[link(wasm_import_module = "dom")]
unsafe extern "C" {
    fn dom_stage_reset(slot: i32, cap: i32) -> i64;
    fn dom_push_u64(slot: i32, word: i64, count: i32) -> i64;
    fn dom_pull_u64(offset: i32) -> i64;
    fn dom_create(kind: i32, ns: i32) -> NodeId;
    fn dom_attach(host: NodeId, mode: i32) -> NodeId;
    fn dom_insert(parent: NodeId, child: NodeId, before: NodeId) -> i64;
    fn dom_replace(parent: NodeId, child: NodeId, old: NodeId) -> i64;
    fn dom_remove(node: NodeId) -> i64;
    fn dom_clone(node: NodeId, deep: i32) -> NodeId;
    fn dom_adopt(doc: NodeId, node: NodeId) -> i64;
    fn dom_free(node: NodeId) -> i64;
    fn dom_live_count() -> i64;
    fn dom_revision() -> i64;
    fn dom_set_state(node: NodeId, state: i32) -> i64;
    fn dom_set_data(node: NodeId) -> i64;
    fn dom_append_data(node: NodeId) -> i64;
    fn dom_set_attr(node: NodeId, mode: i32) -> i64;
    fn dom_get(node: NodeId, key: i32) -> i64;
    fn dom_read(node: NodeId, key: i32) -> i64;
    fn dom_watch(node: NodeId, enabled: i32) -> i64;
    fn dom_record(node: NodeId, key: i32, index: i32) -> i64;
    fn dom_flat(node: NodeId, index: i32) -> i64;
    fn dom_event(node: NodeId, composed: i32, index: i32, retarget: i32) -> i64;
}

#[cfg(target_arch = "wasm32")]
#[link(wasm_import_module = "html")]
unsafe extern "C" {
    fn html_stage_reset(cap: i32) -> i64;
    fn html_push_u64(word: i64, count: i32) -> i64;
    fn html_begin(flags: i32) -> i64;
    fn html_feed(doc: NodeId, flags: i32) -> i64;
    fn html_info(doc: NodeId, key: i32) -> i64;
    fn html_free(doc: NodeId) -> i64;
}

#[cfg(target_arch = "wasm32")]
#[link(wasm_import_module = "css")]
unsafe extern "C" {
    fn css_stage_reset(cap: i32) -> i64;
    fn css_push_u64(word: i64, count: i32) -> i64;
    fn css_pull_u64(offset: i32) -> i64;
    fn css_parse() -> i64;
    fn css_ua_sheet() -> i64;
    fn css_matches(node: NodeId, scope: NodeId) -> i64;
    fn css_adopt(handle: NodeId, other: NodeId, origin: i32) -> i64;
    fn css_environment(handle: NodeId, scope: NodeId, width: i32, container: i32) -> i64;
    fn css_viewport(handle: NodeId, width: i32, height: i32) -> i64;
    fn css_get(handle: NodeId, node: NodeId) -> i64;
    fn css_get_pseudo(handle: NodeId, node: NodeId, pseudo: i32) -> i64;
    fn css_clear_cache(handle: NodeId) -> i64;
    fn css_free(handle: NodeId) -> i64;
}

#[cfg(target_arch = "wasm32")]
fn check_rc(rc: i64) -> Result<i64, DomError> {
    if rc < 0 {
        Err(DomError::from_i64(rc))
    } else {
        Ok(rc)
    }
}

#[cfg(target_arch = "wasm32")]
fn stage_dom_bytes(slot: i32, bytes: &[u8]) -> Result<(), DomError> {
    let cap = i32::try_from(bytes.len()).map_err(|_| DomError::Limit)?;
    // SAFETY: `dom_stage_reset` is a scalar `shomado-dom` WASM import.
    check_rc(unsafe { dom_stage_reset(slot, cap) })?;
    for chunk in bytes.chunks(8) {
        let mut buf = [0u8; 8];
        buf[..chunk.len()].copy_from_slice(chunk);
        let word = i64::from_le_bytes(buf);
        // SAFETY: `dom_push_u64` is a scalar `shomado-dom` staging import.
        check_rc(unsafe { dom_push_u64(slot, word, chunk.len() as i32) })?;
    }
    Ok(())
}

#[cfg(target_arch = "wasm32")]
fn pull_dom_string(len: i64) -> Result<String, DomError> {
    let n = usize::try_from(len).map_err(|_| DomError::Invalid)?;
    let mut out = Vec::with_capacity(n);
    let mut off = 0usize;
    while off < n {
        // SAFETY: `dom_pull_u64` is a scalar `shomado-dom` output import.
        let word = unsafe { dom_pull_u64(off as i32) };
        let take = (n - off).min(8);
        out.extend_from_slice(&word.to_le_bytes()[..take]);
        off += take;
    }
    String::from_utf8(out).map_err(|_| DomError::Invalid)
}

#[cfg(target_arch = "wasm32")]
fn stage_html_bytes(bytes: &[u8]) -> Result<(), DomError> {
    let cap = i32::try_from(bytes.len()).map_err(|_| DomError::Limit)?;
    // SAFETY: `html_stage_reset` is a scalar `shomado-html` WASM import.
    check_rc(unsafe { html_stage_reset(cap) })?;
    for chunk in bytes.chunks(8) {
        let mut buf = [0u8; 8];
        buf[..chunk.len()].copy_from_slice(chunk);
        let word = i64::from_le_bytes(buf);
        // SAFETY: `html_push_u64` is a scalar `shomado-html` staging import.
        check_rc(unsafe { html_push_u64(word, chunk.len() as i32) })?;
    }
    Ok(())
}

#[cfg(target_arch = "wasm32")]
fn stage_css_bytes(bytes: &[u8]) -> Result<(), DomError> {
    let cap = i32::try_from(bytes.len()).map_err(|_| DomError::Limit)?;
    // SAFETY: `css_stage_reset` is a scalar `shomado-css` WASM import.
    check_rc(unsafe { css_stage_reset(cap) })?;
    for chunk in bytes.chunks(8) {
        let mut buf = [0u8; 8];
        buf[..chunk.len()].copy_from_slice(chunk);
        let word = i64::from_le_bytes(buf);
        // SAFETY: `css_push_u64` is a scalar `shomado-css` staging import.
        check_rc(unsafe { css_push_u64(word, chunk.len() as i32) })?;
    }
    Ok(())
}

#[cfg(target_arch = "wasm32")]
fn pull_css_string(len: i64) -> Result<String, DomError> {
    let n = usize::try_from(len).map_err(|_| DomError::Invalid)?;
    let mut out = Vec::with_capacity(n);
    let mut off = 0usize;
    while off < n {
        // SAFETY: `css_pull_u64` is a scalar `shomado-css` output import.
        let word = unsafe { css_pull_u64(off as i32) };
        let take = (n - off).min(8);
        out.extend_from_slice(&word.to_le_bytes()[..take]);
        off += take;
    }
    String::from_utf8(out).map_err(|_| DomError::Invalid)
}

/// Per-`BrowserState` handle to the linked DOM, HTML, and CSS engines.
#[cfg(target_arch = "wasm32")]
#[derive(Default)]
pub struct DocEngine;

#[cfg(not(target_arch = "wasm32"))]
#[derive(Default)]
pub(super) struct NativeCssStore {
    pub(super) sheets: std::collections::BTreeMap<NodeId, shomado_css::Sheet>,
    links: std::collections::BTreeMap<NodeId, Vec<(NodeId, shomado_css::Origin)>>,
    dirty: std::collections::BTreeSet<NodeId>,
    next_id: NodeId,
}

#[cfg(not(target_arch = "wasm32"))]
impl NativeCssStore {
    const MAX_SHEETS: usize = 128;

    pub(super) fn refresh(&mut self, id: NodeId) -> Result<(), DomError> {
        if !self.dirty.contains(&id) {
            return Ok(());
        }
        let mut adopted = Vec::new();
        let mut total_bytes = 0usize;
        for &(other, origin) in self.links.get(&id).into_iter().flatten() {
            let rules = &self.sheets.get(&other).ok_or(DomError::Stale)?.source;
            total_bytes = total_bytes.saturating_add(rules.iter().map(String::len).sum::<usize>());
            if total_bytes > shomado_css::sheet::MAX_SHEET_BYTES {
                return Err(DomError::Limit);
            }
            adopted.push((origin, rules.clone()));
        }
        let sheet = self.sheets.get_mut(&id).ok_or(DomError::Stale)?;
        sheet.adopted = adopted;
        sheet.rebuild()?;
        self.dirty.remove(&id);
        Ok(())
    }
}

/// Per-`BrowserState` handle to the native DOM, HTML, CSS, font, and layout engines.
#[cfg(not(target_arch = "wasm32"))]
#[derive(Default)]
pub struct DocEngine {
    pub(super) dom: shomado_dom::Dom,
    parsers: std::collections::BTreeMap<NodeId, shomado_html::tree::Parser>,
    pub(super) css: NativeCssStore,
    pub(super) fonts: shomado_font::FontStore,
    pub(super) layout: shomado_layout::Layout,
    pub(super) css_prop_set: Option<shomado_css::PropertySet>,
    pub(super) layout_sheet: NodeId,
}

impl DocEngine {
    /// Creates a new [`DocEngine`] handle.
    pub fn new() -> Self {
        #[cfg(target_arch = "wasm32")]
        {
            Self
        }
        #[cfg(not(target_arch = "wasm32"))]
        {
            Self::default()
        }
    }

    /// Creates a detached node of `kind` and `ns` initialized with `text`.
    pub fn create(
        &mut self,
        kind: NodeKind,
        ns: Namespace,
        text: &str,
    ) -> Result<NodeId, DomError> {
        #[cfg(target_arch = "wasm32")]
        {
            stage_dom_bytes(0, text.as_bytes())?;
            // SAFETY: `dom_create` is a scalar `shomado-dom` WASM import.
            check_rc(unsafe { dom_create(kind as i32, ns as i32) })
        }
        #[cfg(not(target_arch = "wasm32"))]
        {
            self.dom.create(kind, ns, text)
        }
    }

    /// Attaches a template content fragment or shadow root to `host`.
    pub fn attach(&mut self, host: NodeId, mode: AttachMode) -> Result<NodeId, DomError> {
        #[cfg(target_arch = "wasm32")]
        {
            // SAFETY: `dom_attach` is a scalar `shomado-dom` WASM import.
            check_rc(unsafe { dom_attach(host, mode as i32) })
        }
        #[cfg(not(target_arch = "wasm32"))]
        {
            self.dom.attach(host, mode)
        }
    }

    /// Inserts `child` into `parent` before `before` (`0` appends).
    pub fn insert(
        &mut self,
        parent: NodeId,
        child: NodeId,
        before: NodeId,
    ) -> Result<(), DomError> {
        #[cfg(target_arch = "wasm32")]
        {
            // SAFETY: `dom_insert` is a scalar `shomado-dom` WASM import.
            check_rc(unsafe { dom_insert(parent, child, before) })?;
            Ok(())
        }
        #[cfg(not(target_arch = "wasm32"))]
        {
            self.dom.insert(parent, child, before)
        }
    }

    /// Replaces `old` inside `parent` with `child`.
    pub fn replace(&mut self, parent: NodeId, child: NodeId, old: NodeId) -> Result<(), DomError> {
        #[cfg(target_arch = "wasm32")]
        {
            // SAFETY: `dom_replace` is a scalar `shomado-dom` WASM import.
            check_rc(unsafe { dom_replace(parent, child, old) })?;
            Ok(())
        }
        #[cfg(not(target_arch = "wasm32"))]
        {
            self.dom.replace(parent, child, old)
        }
    }

    /// Detaches `node` from its parent.
    pub fn remove(&mut self, node: NodeId) -> Result<(), DomError> {
        #[cfg(target_arch = "wasm32")]
        {
            // SAFETY: `dom_remove` is a scalar `shomado-dom` WASM import.
            check_rc(unsafe { dom_remove(node) })?;
            Ok(())
        }
        #[cfg(not(target_arch = "wasm32"))]
        {
            self.dom.remove(node)
        }
    }

    /// Clones `node` (`deep` clones descendants and template contents).
    pub fn clone_node(&mut self, node: NodeId, deep: bool) -> Result<NodeId, DomError> {
        #[cfg(target_arch = "wasm32")]
        {
            // SAFETY: `dom_clone` is a scalar `shomado-dom` WASM import.
            check_rc(unsafe { dom_clone(node, i32::from(deep)) })
        }
        #[cfg(not(target_arch = "wasm32"))]
        {
            self.dom.clone_node(node, deep)
        }
    }

    /// Adopts `node` into `doc`.
    pub fn adopt(&mut self, doc: NodeId, node: NodeId) -> Result<(), DomError> {
        #[cfg(target_arch = "wasm32")]
        {
            // SAFETY: `dom_adopt` is a scalar `shomado-dom` WASM import.
            check_rc(unsafe { dom_adopt(doc, node) })?;
            Ok(())
        }
        #[cfg(not(target_arch = "wasm32"))]
        {
            self.dom.adopt(doc, node)
        }
    }

    /// Releases detached subtree `node`.
    pub fn free(&mut self, node: NodeId) -> Result<(), DomError> {
        #[cfg(target_arch = "wasm32")]
        {
            // SAFETY: `dom_free` is a scalar `shomado-dom` WASM import.
            check_rc(unsafe { dom_free(node) })?;
            Ok(())
        }
        #[cfg(not(target_arch = "wasm32"))]
        {
            self.dom.free(node)
        }
    }

    /// Returns the number of currently live DOM nodes.
    pub fn live_count(&self) -> i64 {
        #[cfg(target_arch = "wasm32")]
        {
            // SAFETY: `dom_live_count` is a scalar `shomado-dom` WASM import.
            unsafe { dom_live_count() }
        }
        #[cfg(not(target_arch = "wasm32"))]
        {
            self.dom.live() as i64
        }
    }

    /// Returns the monotonic DOM mutation revision counter.
    pub fn revision(&self) -> i64 {
        #[cfg(target_arch = "wasm32")]
        {
            // SAFETY: `dom_revision` is a scalar `shomado-dom` WASM import.
            unsafe { dom_revision() }
        }
        #[cfg(not(target_arch = "wasm32"))]
        {
            self.dom.revision as i64
        }
    }

    /// Updates pseudo-class state bitflags on `node`.
    pub fn set_state(&mut self, node: NodeId, state: u32) -> Result<(), DomError> {
        #[cfg(target_arch = "wasm32")]
        {
            // SAFETY: `dom_set_state` is a scalar `shomado-dom` WASM import.
            check_rc(unsafe { dom_set_state(node, state as i32) })?;
            Ok(())
        }
        #[cfg(not(target_arch = "wasm32"))]
        {
            self.dom.state(node, state)
        }
    }

    /// Replaces character data of `node`.
    pub fn set_data(&mut self, node: NodeId, text: &str) -> Result<(), DomError> {
        #[cfg(target_arch = "wasm32")]
        {
            stage_dom_bytes(0, text.as_bytes())?;
            // SAFETY: `dom_set_data` is a scalar `shomado-dom` WASM import.
            check_rc(unsafe { dom_set_data(node) })?;
            Ok(())
        }
        #[cfg(not(target_arch = "wasm32"))]
        {
            self.dom.data(node, text)
        }
    }

    /// Appends `text` directly to character data of `node`.
    pub fn append_data(&mut self, node: NodeId, text: &str) -> Result<(), DomError> {
        #[cfg(target_arch = "wasm32")]
        {
            stage_dom_bytes(0, text.as_bytes())?;
            // SAFETY: `dom_append_data` is a scalar `shomado-dom` WASM import.
            check_rc(unsafe { dom_append_data(node) })?;
            Ok(())
        }
        #[cfg(not(target_arch = "wasm32"))]
        {
            self.dom.append_data(node, text)
        }
    }

    /// Sets attribute `key` to `val` on `node`.
    pub fn set_attr(&mut self, node: NodeId, key: &str, val: &str) -> Result<(), DomError> {
        #[cfg(target_arch = "wasm32")]
        {
            stage_dom_bytes(0, key.as_bytes())?;
            stage_dom_bytes(1, val.as_bytes())?;
            // SAFETY: `dom_set_attr` is a scalar `shomado-dom` WASM import.
            check_rc(unsafe { dom_set_attr(node, 0) })?;
            Ok(())
        }
        #[cfg(not(target_arch = "wasm32"))]
        {
            self.dom.attr(node, key, Some(val))
        }
    }

    /// Removes attribute `key` from `node`.
    pub fn remove_attr(&mut self, node: NodeId, key: &str) -> Result<(), DomError> {
        #[cfg(target_arch = "wasm32")]
        {
            stage_dom_bytes(0, key.as_bytes())?;
            // SAFETY: `dom_set_attr` is a scalar `shomado-dom` WASM import.
            check_rc(unsafe { dom_set_attr(node, 1) })?;
            Ok(())
        }
        #[cfg(not(target_arch = "wasm32"))]
        {
            self.dom.attr(node, key, None)
        }
    }

    /// Reads scalar property `key` of `node`.
    pub fn get(&self, node: NodeId, key: GetKey) -> Result<i64, DomError> {
        #[cfg(target_arch = "wasm32")]
        {
            // SAFETY: `dom_get` is a scalar `shomado-dom` WASM import.
            check_rc(unsafe { dom_get(node, key as i32) })
        }
        #[cfg(not(target_arch = "wasm32"))]
        {
            self.dom.get_scalar(node, key)
        }
    }

    /// Reads string/serialization `key` (`ReadKey`) of `node`.
    pub fn read(&self, node: NodeId, key: i32) -> Result<String, DomError> {
        #[cfg(target_arch = "wasm32")]
        {
            // SAFETY: `dom_read` is a scalar `shomado-dom` WASM import.
            let len = check_rc(unsafe { dom_read(node, key) })?;
            pull_dom_string(len)
        }
        #[cfg(not(target_arch = "wasm32"))]
        {
            let n = self.dom.get(node)?;
            match key {
                ReadKey::NAME => Ok(self.dom.pool_str(n.name).to_owned()),
                ReadKey::DATA => Ok(n.data.clone()),
                ReadKey::TEXT_CONTENT => self.dom.text_content(node),
                ReadKey::HTML => self.dom.serialize(node, false),
                ReadKey::TEST_TREE => self.dom.serialize(node, true),
                i if i >= ReadKey::ATTR_BASE => {
                    let offset = (i - ReadKey::ATTR_BASE) as usize;
                    let &(k_id, v_id) = n.attrs.get(offset / 2).ok_or(DomError::Missing)?;
                    let s = if offset.is_multiple_of(2) {
                        self.dom.pool_str(k_id)
                    } else {
                        self.dom.pool_str(v_id)
                    };
                    Ok(s.to_owned())
                }
                _ => Err(DomError::Invalid),
            }
        }
    }

    /// Reads attribute `attr_name` of `node`, returning `Ok(None)` if absent.
    pub fn read_attr(&self, node: NodeId, attr_name: &str) -> Result<Option<String>, DomError> {
        #[cfg(target_arch = "wasm32")]
        {
            stage_dom_bytes(0, attr_name.as_bytes())?;
            // SAFETY: `dom_read` is a scalar `shomado-dom` WASM import.
            let rc = unsafe { dom_read(node, ReadKey::ATTR_VALUE) };
            if rc == DomError::Missing as i64 {
                return Ok(None);
            }
            let len = check_rc(rc)?;
            pull_dom_string(len).map(Some)
        }
        #[cfg(not(target_arch = "wasm32"))]
        {
            let n = self.dom.get(node)?;
            Ok(self.dom.node_attr(n, attr_name).map(str::to_owned))
        }
    }

    /// Returns flattened shadow/slot children of `node`.
    pub fn flat_children(&self, node: NodeId) -> Result<Vec<NodeId>, DomError> {
        #[cfg(target_arch = "wasm32")]
        {
            // SAFETY: `dom_flat` is a scalar `shomado-dom` WASM import.
            let count = check_rc(unsafe { dom_flat(node, -1) })? as usize;
            let mut out = Vec::with_capacity(count);
            for idx in 0..count {
                // SAFETY: `dom_flat` is a scalar `shomado-dom` WASM import.
                out.push(check_rc(unsafe { dom_flat(node, idx as i32) })?);
            }
            Ok(out)
        }
        #[cfg(not(target_arch = "wasm32"))]
        {
            self.dom.flat_children(node)
        }
    }

    /// Computes the DOM event dispatch path `(current_target, retargeted_target)`
    /// starting at `node` and walking outward to the root.
    pub fn event_path(
        &self,
        node: NodeId,
        composed: bool,
    ) -> Result<Vec<(NodeId, NodeId)>, DomError> {
        #[cfg(target_arch = "wasm32")]
        {
            let comp = i32::from(composed);
            // SAFETY: `dom_event` is a scalar `shomado-dom` WASM import.
            let len = check_rc(unsafe { dom_event(node, comp, -1, 0) })? as usize;
            let mut out = Vec::with_capacity(len);
            for idx in 0..len {
                // SAFETY: `dom_event` is a scalar `shomado-dom` WASM import.
                let cur = check_rc(unsafe { dom_event(node, comp, idx as i32, 0) })?;
                // SAFETY: `dom_event` is a scalar `shomado-dom` WASM import.
                let tgt = check_rc(unsafe { dom_event(node, comp, idx as i32, 1) })?;
                out.push((cur, tgt));
            }
            Ok(out)
        }
        #[cfg(not(target_arch = "wasm32"))]
        {
            self.dom.event_path(node, composed)
        }
    }

    /// Enables or disables mutation observation on `node`.
    pub fn watch(&mut self, node: NodeId, enabled: bool) -> Result<(), DomError> {
        #[cfg(target_arch = "wasm32")]
        {
            // SAFETY: `dom_watch` is a scalar `shomado-dom` WASM import.
            check_rc(unsafe { dom_watch(node, i32::from(enabled)) })?;
            Ok(())
        }
        #[cfg(not(target_arch = "wasm32"))]
        {
            self.dom.set_watch(node, enabled)
        }
    }

    /// Drains all queued mutation records on watched subtree `node`.
    pub fn poll_records(&mut self, node: NodeId) -> Result<Vec<MutationRecordData>, DomError> {
        #[cfg(target_arch = "wasm32")]
        {
            // SAFETY: `dom_record` is a scalar `shomado-dom` WASM import.
            let count_rc = unsafe { dom_record(node, RecordKey::Count as i32, 0) };
            if count_rc == DomError::Missing as i64 {
                return Ok(Vec::new());
            }
            let count = check_rc(count_rc)? as usize;
            let mut records = Vec::with_capacity(count);
            for _ in 0..count {
                // SAFETY: `dom_record` is a scalar `shomado-dom` WASM import.
                let target = check_rc(unsafe { dom_record(node, RecordKey::Target as i32, 0) })?;
                // SAFETY: `dom_record` is a scalar `shomado-dom` WASM import.
                let previous_sibling =
                    check_rc(unsafe { dom_record(node, RecordKey::PreviousSibling as i32, 0) })?;
                // SAFETY: `dom_record` is a scalar `shomado-dom` WASM import.
                let next_sibling =
                    check_rc(unsafe { dom_record(node, RecordKey::NextSibling as i32, 0) })?;
                // SAFETY: `dom_record` is a scalar `shomado-dom` WASM import.
                let added_len =
                    check_rc(unsafe { dom_record(node, RecordKey::AddedCount as i32, 0) })?
                        as usize;
                let mut added = Vec::with_capacity(added_len);
                for idx in 0..added_len {
                    // SAFETY: `dom_record` is a scalar `shomado-dom` WASM import.
                    added.push(check_rc(unsafe {
                        dom_record(node, RecordKey::AddedAt as i32, idx as i32)
                    })?);
                }
                // SAFETY: `dom_record` is a scalar `shomado-dom` WASM import.
                let removed_len =
                    check_rc(unsafe { dom_record(node, RecordKey::RemovedCount as i32, 0) })?
                        as usize;
                let mut removed = Vec::with_capacity(removed_len);
                for idx in 0..removed_len {
                    // SAFETY: `dom_record` is a scalar `shomado-dom` WASM import.
                    removed.push(check_rc(unsafe {
                        dom_record(node, RecordKey::RemovedAt as i32, idx as i32)
                    })?);
                }
                // SAFETY: `dom_record` is a scalar `shomado-dom` WASM import.
                let attr_rc = unsafe { dom_record(node, RecordKey::AttributeName as i32, 0) };
                let attribute_name = if attr_rc == DomError::Missing as i64 {
                    None
                } else {
                    Some(pull_dom_string(check_rc(attr_rc)?)?)
                };
                // SAFETY: `dom_record` is a scalar `shomado-dom` WASM import.
                let old_rc = unsafe { dom_record(node, RecordKey::OldValue as i32, 0) };
                let old_value = if old_rc == DomError::Missing as i64 {
                    None
                } else {
                    Some(pull_dom_string(check_rc(old_rc)?)?)
                };
                // SAFETY: `dom_record` is a scalar `shomado-dom` WASM import.
                check_rc(unsafe { dom_record(node, RecordKey::Pop as i32, 0) })?;
                records.push(MutationRecordData {
                    target,
                    previous_sibling,
                    next_sibling,
                    added,
                    removed,
                    attribute_name,
                    old_value,
                });
            }
            Ok(records)
        }
        #[cfg(not(target_arch = "wasm32"))]
        {
            let mut records = Vec::new();
            while let Ok(rec) = self.dom.pop_record(node) {
                records.push(MutationRecordData {
                    target: rec.target,
                    previous_sibling: rec.previous,
                    next_sibling: rec.next,
                    added: rec.added,
                    removed: rec.removed,
                    attribute_name: rec.attribute,
                    old_value: rec.old,
                });
            }
            Ok(records)
        }
    }

    /// Starts a streaming HTML document (`context == ""`) or fragment parser.
    pub fn html_begin(&mut self, context: &str, flags: i32) -> Result<NodeId, DomError> {
        #[cfg(target_arch = "wasm32")]
        {
            stage_html_bytes(context.as_bytes())?;
            // SAFETY: `html_begin` is a scalar `shomado-html` WASM import.
            check_rc(unsafe { html_begin(flags) })
        }
        #[cfg(not(target_arch = "wasm32"))]
        {
            if self.parsers.len() >= 128 {
                return Err(DomError::Limit);
            }
            let parser = shomado_html::tree::Parser::new(&mut self.dom, context, flags)?;
            let doc = parser.doc;
            self.parsers.insert(doc, parser);
            Ok(doc)
        }
    }

    /// Feeds HTML bytes into active parser `doc` with `html_feed_flags`.
    pub fn html_feed(&mut self, doc: NodeId, bytes: &[u8], flags: i32) -> Result<i64, DomError> {
        #[cfg(target_arch = "wasm32")]
        {
            stage_html_bytes(bytes)?;
            // SAFETY: `html_feed` is a scalar `shomado-html` WASM import.
            check_rc(unsafe { html_feed(doc, flags) })
        }
        #[cfg(not(target_arch = "wasm32"))]
        {
            let parser = self.parsers.get_mut(&doc).ok_or(DomError::Stale)?;
            if parser.done || parser.failed {
                return Err(DomError::Invalid);
            }
            let is_doc_write = flags & html_feed_flags::DOCUMENT_WRITE != 0;
            if is_doc_write {
                parser.input.splice(..0, bytes.iter().copied());
            } else {
                parser.input.extend_from_slice(bytes);
            }
            parser.eof |= flags & html_feed_flags::EOF != 0;
            let status = parser.run(&mut self.dom, is_doc_write)?;
            Ok(status as i64)
        }
    }

    /// Returns the `<script>` node handle that caused `doc` to pause (`0` if none).
    pub fn html_info_pause(&self, doc: NodeId) -> Result<NodeId, DomError> {
        #[cfg(target_arch = "wasm32")]
        {
            // SAFETY: `html_info` is a scalar `shomado-html` WASM import.
            check_rc(unsafe { html_info(doc, 0) })
        }
        #[cfg(not(target_arch = "wasm32"))]
        {
            Ok(self.parsers.get(&doc).ok_or(DomError::Stale)?.pause)
        }
    }

    /// Returns the quirks mode of parser `doc` (`0=NoQuirks`, `1=LimitedQuirks`, `2=Quirks`).
    pub fn html_info_quirks(&self, doc: NodeId) -> Result<i64, DomError> {
        #[cfg(target_arch = "wasm32")]
        {
            // SAFETY: `html_info` is a scalar `shomado-html` WASM import.
            check_rc(unsafe { html_info(doc, 1) })
        }
        #[cfg(not(target_arch = "wasm32"))]
        {
            Ok(i64::from(
                self.parsers.get(&doc).ok_or(DomError::Stale)?.quirks as i32,
            ))
        }
    }

    /// Releases parser state associated with `doc` (preserves DOM nodes).
    pub fn html_free(&mut self, doc: NodeId) -> Result<(), DomError> {
        #[cfg(target_arch = "wasm32")]
        {
            // SAFETY: `html_free` is a scalar `shomado-html` WASM import.
            check_rc(unsafe { html_free(doc) })?;
            Ok(())
        }
        #[cfg(not(target_arch = "wasm32"))]
        {
            self.parsers.remove(&doc).map(|_| ()).ok_or(DomError::Stale)
        }
    }

    /// Parses CSS stylesheet source and returns its handle.
    pub fn css_parse(&mut self, css_text: &str) -> Result<NodeId, DomError> {
        #[cfg(target_arch = "wasm32")]
        {
            stage_css_bytes(css_text.as_bytes())?;
            // SAFETY: `css_parse` is a scalar `shomado-css` WASM import.
            check_rc(unsafe { css_parse() })
        }
        #[cfg(not(target_arch = "wasm32"))]
        {
            if self.css.sheets.len() >= NativeCssStore::MAX_SHEETS {
                return Err(DomError::Limit);
            }
            let sheet = shomado_css::Sheet::parse(css_text)?;
            self.css.next_id = self.css.next_id.checked_add(1).ok_or(DomError::Limit)?;
            self.css.sheets.insert(self.css.next_id, sheet);
            Ok(self.css.next_id)
        }
    }

    /// Creates a stylesheet handle holding the default user-agent stylesheet.
    pub fn css_ua_sheet(&mut self) -> Result<NodeId, DomError> {
        #[cfg(target_arch = "wasm32")]
        {
            // SAFETY: `css_ua_sheet` is a scalar `shomado-css` WASM import.
            check_rc(unsafe { css_ua_sheet() })
        }
        #[cfg(not(target_arch = "wasm32"))]
        {
            self.css_parse(shomado_css::UA_CSS)
        }
    }

    /// Releases stylesheet `handle`.
    pub fn css_free(&mut self, handle: NodeId) -> Result<(), DomError> {
        #[cfg(target_arch = "wasm32")]
        {
            // SAFETY: `css_free` is a scalar `shomado-css` WASM import.
            check_rc(unsafe { css_free(handle) })?;
            Ok(())
        }
        #[cfg(not(target_arch = "wasm32"))]
        {
            if self
                .css
                .links
                .values()
                .flatten()
                .any(|&(other_id, _)| other_id == handle)
            {
                return Err(DomError::Hierarchy);
            }
            self.css.links.remove(&handle);
            self.css.dirty.remove(&handle);
            self.css
                .sheets
                .remove(&handle)
                .map(|_| ())
                .ok_or(DomError::Stale)
        }
    }

    /// Adopts (`origin in 0..=2`) or detaches (`origin == -1`) `other` into `handle`.
    pub fn css_adopt(
        &mut self,
        handle: NodeId,
        other: NodeId,
        origin: i32,
    ) -> Result<(), DomError> {
        #[cfg(target_arch = "wasm32")]
        {
            // SAFETY: `css_adopt` is a scalar `shomado-css` WASM import.
            check_rc(unsafe { css_adopt(handle, other, origin) })?;
            Ok(())
        }
        #[cfg(not(target_arch = "wasm32"))]
        {
            if handle == other {
                return Err(DomError::Invalid);
            }
            let parsed_origin = if origin == css_origin::DETACH {
                None
            } else {
                Some(shomado_css::Origin::from_i32(origin).ok_or(DomError::Invalid)?)
            };
            if !self.css.sheets.contains_key(&handle) || !self.css.sheets.contains_key(&other) {
                return Err(DomError::Stale);
            }
            let list = self.css.links.entry(handle).or_default();
            list.retain(|&(id, _)| id != other);
            if let Some(orig) = parsed_origin {
                list.push((other, orig));
            }
            self.css.dirty.insert(handle);
            Ok(())
        }
    }

    /// Tests whether CSS `selector` matches `node` relative to `scope`.
    pub fn css_matches(
        &self,
        selector: &str,
        node: NodeId,
        scope: NodeId,
    ) -> Result<bool, DomError> {
        #[cfg(target_arch = "wasm32")]
        {
            stage_css_bytes(selector.as_bytes())?;
            // SAFETY: `css_matches` is a scalar `shomado-css` WASM import.
            Ok(check_rc(unsafe { css_matches(node, scope) })? != 0)
        }
        #[cfg(not(target_arch = "wasm32"))]
        {
            let sel = shomado_css::Selector::parse(selector)?;
            sel.matches(&self.dom, node, scope)
        }
    }

    /// Computes CSS `property` on `node` using stylesheet `handle`.
    pub fn css_get(
        &mut self,
        handle: NodeId,
        node: NodeId,
        property: &str,
    ) -> Result<String, DomError> {
        #[cfg(target_arch = "wasm32")]
        {
            stage_css_bytes(property.as_bytes())?;
            // SAFETY: `css_get` is a scalar `shomado-css` WASM import.
            let len = check_rc(unsafe { css_get(handle, node) })?;
            pull_css_string(len)
        }
        #[cfg(not(target_arch = "wasm32"))]
        {
            self.css.refresh(handle)?;
            let sheet = self.css.sheets.get_mut(&handle).ok_or(DomError::Stale)?;
            sheet.get(&self.dom, node, property)
        }
    }

    /// Computes CSS `property` on pseudo-element `pseudo` (`1..=4`) of `node`.
    pub fn css_get_pseudo(
        &mut self,
        handle: NodeId,
        node: NodeId,
        pseudo: i32,
        property: &str,
    ) -> Result<String, DomError> {
        #[cfg(target_arch = "wasm32")]
        {
            stage_css_bytes(property.as_bytes())?;
            // SAFETY: `css_get_pseudo` is a scalar `shomado-css` WASM import.
            let len = check_rc(unsafe { css_get_pseudo(handle, node, pseudo) })?;
            pull_css_string(len)
        }
        #[cfg(not(target_arch = "wasm32"))]
        {
            let pseudo = shomado_css::Pseudo::from_i32(pseudo).ok_or(DomError::Invalid)?;
            self.css.refresh(handle)?;
            let sheet = self.css.sheets.get_mut(&handle).ok_or(DomError::Stale)?;
            sheet.get_pseudo(&self.dom, node, pseudo, property)
        }
    }

    /// Updates viewport/container widths and default scope for `handle`.
    pub fn css_set_env(
        &mut self,
        handle: NodeId,
        scope: NodeId,
        width: u32,
        container: u32,
    ) -> Result<(), DomError> {
        #[cfg(target_arch = "wasm32")]
        {
            let w = i32::try_from(width).map_err(|_| DomError::Invalid)?;
            let c = i32::try_from(container).map_err(|_| DomError::Invalid)?;
            // SAFETY: `css_environment` is a scalar `shomado-css` WASM import.
            check_rc(unsafe { css_environment(handle, scope, w, c) })?;
            Ok(())
        }
        #[cfg(not(target_arch = "wasm32"))]
        {
            let sheet = self.css.sheets.get_mut(&handle).ok_or(DomError::Stale)?;
            sheet.scope = scope;
            sheet.width = width;
            sheet.container = container;
            sheet.clear_cache();
            Ok(())
        }
    }

    /// Updates viewport width and height used by media queries and `vw`/`vh`.
    pub fn css_viewport(
        &mut self,
        handle: NodeId,
        width: u32,
        height: u32,
    ) -> Result<(), DomError> {
        #[cfg(target_arch = "wasm32")]
        {
            let w = i32::try_from(width).map_err(|_| DomError::Invalid)?;
            let h = i32::try_from(height).map_err(|_| DomError::Invalid)?;
            // SAFETY: `css_viewport` is a scalar `shomado-css` WASM import.
            check_rc(unsafe { css_viewport(handle, w, h) })?;
            Ok(())
        }
        #[cfg(not(target_arch = "wasm32"))]
        {
            let sheet = self.css.sheets.get_mut(&handle).ok_or(DomError::Stale)?;
            sheet.width = width;
            sheet.height = height;
            sheet.clear_cache();
            Ok(())
        }
    }

    /// Clears the computed-style cache of stylesheet `handle`.
    pub fn css_clear_cache(&mut self, handle: NodeId) -> Result<(), DomError> {
        #[cfg(target_arch = "wasm32")]
        {
            // SAFETY: `css_clear_cache` is a scalar `shomado-css` WASM import.
            check_rc(unsafe { css_clear_cache(handle) })?;
            Ok(())
        }
        #[cfg(not(target_arch = "wasm32"))]
        {
            self.css
                .sheets
                .get_mut(&handle)
                .ok_or(DomError::Stale)?
                .clear_cache();
            Ok(())
        }
    }
}
