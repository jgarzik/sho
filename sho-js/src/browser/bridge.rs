//! Direct O(1) in-process bridge to `shomado_dom`, `shomado_html`, and
//! `shomado_css`.
//!
//! [`DocEngine`] directly owns an isolated `shomado_dom::Dom`, parser table,
//! CSS sheet store, font store, and layout engine with zero `thread_local!`
//! state.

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

#[derive(Default)]
pub(super) struct NativeCssStore {
    pub(super) sheets: std::collections::BTreeMap<NodeId, shomado_css::Sheet>,
    links: std::collections::BTreeMap<NodeId, Vec<(NodeId, shomado_css::Origin)>>,
    dirty: std::collections::BTreeSet<NodeId>,
    next_id: NodeId,
}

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
        Self::default()
    }

    /// Creates a detached node of `kind` and `ns` initialized with `text`.
    pub fn create(
        &mut self,
        kind: NodeKind,
        ns: Namespace,
        text: &str,
    ) -> Result<NodeId, DomError> {
        self.dom.create(kind, ns, text)
    }

    /// Attaches a template content fragment or shadow root to `host`.
    pub fn attach(&mut self, host: NodeId, mode: AttachMode) -> Result<NodeId, DomError> {
        self.dom.attach(host, mode)
    }

    /// Inserts `child` into `parent` before `before` (`0` appends).
    pub fn insert(
        &mut self,
        parent: NodeId,
        child: NodeId,
        before: NodeId,
    ) -> Result<(), DomError> {
        self.dom.insert(parent, child, before)
    }

    /// Replaces `old` inside `parent` with `child`.
    pub fn replace(&mut self, parent: NodeId, child: NodeId, old: NodeId) -> Result<(), DomError> {
        self.dom.replace(parent, child, old)
    }

    /// Detaches `node` from its parent.
    pub fn remove(&mut self, node: NodeId) -> Result<(), DomError> {
        self.dom.remove(node)
    }

    /// Clones `node` (`deep` clones descendants and template contents).
    pub fn clone_node(&mut self, node: NodeId, deep: bool) -> Result<NodeId, DomError> {
        self.dom.clone_node(node, deep)
    }

    /// Adopts `node` into `doc`.
    pub fn adopt(&mut self, doc: NodeId, node: NodeId) -> Result<(), DomError> {
        self.dom.adopt(doc, node)
    }

    /// Releases detached subtree `node`.
    pub fn free(&mut self, node: NodeId) -> Result<(), DomError> {
        self.dom.free(node)
    }

    /// Returns the number of currently live DOM nodes.
    pub fn live_count(&self) -> i64 {
        self.dom.live() as i64
    }

    /// Returns the monotonic DOM mutation revision counter.
    pub fn revision(&self) -> i64 {
        self.dom.revision as i64
    }

    /// Updates pseudo-class state bitflags on `node`.
    pub fn set_state(&mut self, node: NodeId, state: u32) -> Result<(), DomError> {
        self.dom.state(node, state)
    }

    /// Replaces character data of `node`.
    pub fn set_data(&mut self, node: NodeId, text: &str) -> Result<(), DomError> {
        self.dom.data(node, text)
    }

    /// Appends `text` directly to character data of `node`.
    pub fn append_data(&mut self, node: NodeId, text: &str) -> Result<(), DomError> {
        self.dom.append_data(node, text)
    }

    /// Sets attribute `key` to `val` on `node`.
    pub fn set_attr(&mut self, node: NodeId, key: &str, val: &str) -> Result<(), DomError> {
        self.dom.attr(node, key, Some(val))
    }

    /// Removes attribute `key` from `node`.
    pub fn remove_attr(&mut self, node: NodeId, key: &str) -> Result<(), DomError> {
        self.dom.attr(node, key, None)
    }

    /// Reads scalar property `key` of `node`.
    pub fn get(&self, node: NodeId, key: GetKey) -> Result<i64, DomError> {
        self.dom.get_scalar(node, key)
    }

    /// Reads string/serialization `key` (`ReadKey`) of `node`.
    pub fn read(&self, node: NodeId, key: i32) -> Result<String, DomError> {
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

    /// Reads attribute `attr_name` of `node`, returning `Ok(None)` if absent.
    pub fn read_attr(&self, node: NodeId, attr_name: &str) -> Result<Option<String>, DomError> {
        let n = self.dom.get(node)?;
        Ok(self.dom.node_attr(n, attr_name).map(str::to_owned))
    }

    /// Returns flattened shadow/slot children of `node`.
    pub fn flat_children(&self, node: NodeId) -> Result<Vec<NodeId>, DomError> {
        self.dom.flat_children(node)
    }

    /// Computes the DOM event dispatch path `(current_target, retargeted_target)`
    /// starting at `node` and walking outward to the root.
    pub fn event_path(
        &self,
        node: NodeId,
        composed: bool,
    ) -> Result<Vec<(NodeId, NodeId)>, DomError> {
        self.dom.event_path(node, composed)
    }

    /// Enables or disables mutation observation on `node`.
    pub fn watch(&mut self, node: NodeId, enabled: bool) -> Result<(), DomError> {
        self.dom.set_watch(node, enabled)
    }

    /// Drains all queued mutation records on watched subtree `node`.
    pub fn poll_records(&mut self, node: NodeId) -> Result<Vec<MutationRecordData>, DomError> {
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

    /// Starts a streaming HTML document (`context == ""`) or fragment parser.
    pub fn html_begin(&mut self, context: &str, flags: i32) -> Result<NodeId, DomError> {
        if self.parsers.len() >= 128 {
            return Err(DomError::Limit);
        }
        let parser = shomado_html::tree::Parser::new(&mut self.dom, context, flags)?;
        let doc = parser.doc;
        self.parsers.insert(doc, parser);
        Ok(doc)
    }

    /// Feeds HTML bytes into active parser `doc` with `html_feed_flags`.
    pub fn html_feed(&mut self, doc: NodeId, bytes: &[u8], flags: i32) -> Result<i64, DomError> {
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

    /// Returns the `<script>` node handle that caused `doc` to pause (`0` if none).
    pub fn html_info_pause(&self, doc: NodeId) -> Result<NodeId, DomError> {
        Ok(self.parsers.get(&doc).ok_or(DomError::Stale)?.pause)
    }

    /// Returns the quirks mode of parser `doc` (`0=NoQuirks`, `1=LimitedQuirks`, `2=Quirks`).
    pub fn html_info_quirks(&self, doc: NodeId) -> Result<i64, DomError> {
        Ok(i64::from(
            self.parsers.get(&doc).ok_or(DomError::Stale)?.quirks as i32,
        ))
    }

    /// Releases parser state associated with `doc` (preserves DOM nodes).
    pub fn html_free(&mut self, doc: NodeId) -> Result<(), DomError> {
        self.parsers.remove(&doc).map(|_| ()).ok_or(DomError::Stale)
    }

    /// Parses CSS stylesheet source and returns its handle.
    pub fn css_parse(&mut self, css_text: &str) -> Result<NodeId, DomError> {
        if self.css.sheets.len() >= NativeCssStore::MAX_SHEETS {
            return Err(DomError::Limit);
        }
        let sheet = shomado_css::Sheet::parse(css_text)?;
        self.css.next_id = self.css.next_id.checked_add(1).ok_or(DomError::Limit)?;
        self.css.sheets.insert(self.css.next_id, sheet);
        Ok(self.css.next_id)
    }

    /// Creates a stylesheet handle holding the default user-agent stylesheet.
    pub fn css_ua_sheet(&mut self) -> Result<NodeId, DomError> {
        self.css_parse(shomado_css::UA_CSS)
    }

    /// Releases stylesheet `handle`.
    pub fn css_free(&mut self, handle: NodeId) -> Result<(), DomError> {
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

    /// Adopts (`origin in 0..=2`) or detaches (`origin == -1`) `other` into `handle`.
    pub fn css_adopt(
        &mut self,
        handle: NodeId,
        other: NodeId,
        origin: i32,
    ) -> Result<(), DomError> {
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

    /// Tests whether CSS `selector` matches `node` relative to `scope`.
    pub fn css_matches(
        &self,
        selector: &str,
        node: NodeId,
        scope: NodeId,
    ) -> Result<bool, DomError> {
        let sel = shomado_css::Selector::parse(selector)?;
        sel.matches(&self.dom, node, scope)
    }

    /// Computes CSS `property` on `node` using stylesheet `handle`.
    pub fn css_get(
        &mut self,
        handle: NodeId,
        node: NodeId,
        property: &str,
    ) -> Result<String, DomError> {
        self.css.refresh(handle)?;
        let sheet = self.css.sheets.get_mut(&handle).ok_or(DomError::Stale)?;
        sheet.get(&self.dom, node, property)
    }

    /// Computes CSS `property` on pseudo-element `pseudo` (`1..=4`) of `node`.
    pub fn css_get_pseudo(
        &mut self,
        handle: NodeId,
        node: NodeId,
        pseudo: i32,
        property: &str,
    ) -> Result<String, DomError> {
        let pseudo = shomado_css::Pseudo::from_i32(pseudo).ok_or(DomError::Invalid)?;
        self.css.refresh(handle)?;
        let sheet = self.css.sheets.get_mut(&handle).ok_or(DomError::Stale)?;
        sheet.get_pseudo(&self.dom, node, pseudo, property)
    }

    /// Updates viewport/container widths and default scope for `handle`.
    pub fn css_set_env(
        &mut self,
        handle: NodeId,
        scope: NodeId,
        width: u32,
        container: u32,
    ) -> Result<(), DomError> {
        let sheet = self.css.sheets.get_mut(&handle).ok_or(DomError::Stale)?;
        sheet.scope = scope;
        sheet.width = width;
        sheet.container = container;
        sheet.clear_cache();
        Ok(())
    }

    /// Updates viewport width and height used by media queries and `vw`/`vh`.
    pub fn css_viewport(
        &mut self,
        handle: NodeId,
        width: u32,
        height: u32,
    ) -> Result<(), DomError> {
        let sheet = self.css.sheets.get_mut(&handle).ok_or(DomError::Stale)?;
        sheet.width = width;
        sheet.height = height;
        sheet.clear_cache();
        Ok(())
    }

    /// Clears the computed-style cache of stylesheet `handle`.
    pub fn css_clear_cache(&mut self, handle: NodeId) -> Result<(), DomError> {
        self.css
            .sheets
            .get_mut(&handle)
            .ok_or(DomError::Stale)?
            .clear_cache();
        Ok(())
    }
}
