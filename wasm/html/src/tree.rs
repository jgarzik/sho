//! Iterative WHATWG HTML5 tree builder.
//!
//! Only the linked DOM owns tree links; the parser maintains only the open
//! element stack, active formatting list, template insertion mode stack, and
//! streaming input buffer. All DOM operations take `&mut impl DomMut`, so
//! native callers pass `&mut Dom` directly with zero `thread_local!` state.

use crate::dom_bridge::{
    AttachMode, DomError, DomMut, GetKey, Namespace, NodeId, NodeKind, PeerResult,
};
use crate::tags::{
    MetaEncoding, adjust_foreign_name, breaks_foreign_content, clears_frameset_ok,
    is_base_scope_barrier, is_block_tag, is_foreign_integration_point, is_formatting_tag,
    is_foster_table_parent, is_head_content_tag, is_heading_tag, is_special_tag,
    is_table_section_tag, is_table_structure_tag, is_valid_shadow_host, is_void_tag,
    normalize_meta_encoding, raw_text_mode,
};
use crate::token::{self, Token, TokenizerMode, is_ascii_whitespace};

/// Maximum number of blocked element or attribute names registered via `filter`.
const MAX_FILTER_ENTRIES: usize = 256;
/// Maximum nested element depth tracked while skipping a filtered subtree.
const MAX_SKIP_DEPTH: usize = 512;
/// Maximum byte offset from start of stream eligible for `<meta charset>` prescan.
const PRESCAN_BYTE_LIMIT: usize = 1024;
/// Maximum DOM tree insertion depth before flattening (below DOM `MAX_DEPTH = 512`).
const MAX_OPEN_DEPTH: usize = 510;
/// Maximum open-element stack entries permitted before rejecting unbounded nesting.
const MAX_OPEN_STACK: usize = 4_096;

type Attrs = Vec<(String, String)>;

/// Document quirks mode determined from the initial DOCTYPE.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[repr(i32)]
pub enum QuirksMode {
    #[default]
    NoQuirks = 0,
    LimitedQuirks = 1,
    Quirks = 2,
}

/// High-level document phase before entering general body tree construction.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord)]
#[repr(u8)]
enum ParserPhase {
    #[default]
    Initial = 0,
    BeforeHead = 1,
    InHead = 2,
    InBody = 3,
}

/// Insertion mode tracked on the `<template>` mode stack.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
enum TemplateMode {
    Initial = 0,
    InTable = 1,
    InColumnGroup = 2,
    InTableBody = 3,
    InRow = 4,
    InBody = 5,
}

/// Trailing phase after `</body>` or `</html>`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[repr(u8)]
enum AfterBodyState {
    #[default]
    None = 0,
    AfterBody = 1,
    AfterAfterBody = 2,
}

/// Status code returned by `html_feed` / [`Parser::run`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(i64)]
pub enum FeedStatus {
    /// More input needed.
    NeedMore = 0,
    /// Document parsing finished cleanly (`eof` reached).
    Done = 1,
    /// Paused on a script element or element creation hook (`Parser::pause`).
    Paused = 2,
    /// Non-UTF-8 encoding detected; caller should transcode and re-parse.
    Transcode = 3,
}

/// Query keys accepted by `html_info(doc, key)`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(i32)]
pub enum InfoKey {
    /// Node handle where parser paused (`0` if not paused).
    PauseNode = 0,
    /// Quirks mode (`0` = no quirks, `1` = limited quirks, `2` = quirks).
    QuirksMode = 1,
    /// Detected encoding name (written to guest output buffer).
    Encoding = 2,
}

impl InfoKey {
    #[inline]
    pub const fn from_i32(raw: i32) -> Option<Self> {
        match raw {
            0 => Some(Self::PauseNode),
            1 => Some(Self::QuirksMode),
            2 => Some(Self::Encoding),
            _ => None,
        }
    }
}

/// Parser configuration bitflags accepted by `html_begin(flags)` / [`Parser::new`].
pub mod parser_flags {
    /// Scripting is enabled (`<noscript>` parsed as raw text; `<script>` pauses).
    pub const SCRIPTING: i32 = 1 << 0;
    /// Pause after every element insertion (for custom-element upgrade hooks).
    pub const PAUSE_ELEMENTS: i32 = 1 << 1;
    /// Disable BOM / `<meta charset>` encoding prescan.
    pub const NO_SNIFF: i32 = 1 << 2;
}

/// Feed bitflags accepted by `html_feed(doc, flags)`.
pub mod feed_flags {
    /// End of input stream.
    pub const EOF: i32 = 1 << 0;
    /// Prepend staged bytes ahead of buffered input (`document.write` insertion).
    pub const DOCUMENT_WRITE: i32 = 1 << 1;
}

#[derive(Clone, Default)]
struct StackEntry {
    handle: NodeId,
    name: String,
    ns: Namespace,
    content: NodeId,
    attrs: Attrs,
}

impl StackEntry {
    #[inline]
    fn target(&self) -> NodeId {
        if self.content != 0 {
            self.content
        } else {
            self.handle
        }
    }
}

/// Streaming HTML5 parser operating against any [`DomMut`] backend.
pub struct Parser {
    /// Root `Document` or `DocumentFragment` node handle in the DOM.
    pub doc: NodeId,
    /// Most recent paused element handle (`0` when not paused).
    pub pause: NodeId,
    /// Unconsumed input bytes waiting for more data or resume.
    pub input: Vec<u8>,
    /// `true` once EOF processing completed.
    pub done: bool,
    /// `true` if a fatal DOM/parser error poisoned this parser.
    pub failed: bool,
    /// `true` once the caller signaled EOF.
    pub eof: bool,
    /// Non-UTF-8 encoding label detected by BOM or `<meta charset>` prescan.
    pub encoding: String,
    /// Scripting-enabled flag.
    pub scripting: bool,
    /// Pause-on-every-element flag.
    pub pause_elements: bool,
    /// Document quirks mode.
    pub quirks: QuirksMode,

    open: Vec<StackEntry>,
    active: Vec<StackEntry>,
    mode: TokenizerMode,
    script_escape: u8,
    last_start_tag: String,
    fragment: bool,
    template_modes: Vec<TemplateMode>,
    selects: Vec<NodeId>,
    after_body: AfterBodyState,
    frameset_ok: bool,
    frameset: bool,
    head: NodeId,
    body: NodeId,
    phase: ParserPhase,
    skip_lf: bool,
    form: NodeId,
    started: bool,
    sniff: bool,
    bytes_scanned: usize,
    blocked_tags: Vec<String>,
    blocked_attrs: Vec<String>,
    skip_stack: Vec<(String, Namespace)>,
    pending_table_chars: String,
    pending_table_foster: bool,
}

/// Inserts `child` into `parent` before `before`, freeing `child` if insertion fails.
fn insert_or_free(
    dom: &mut impl DomMut,
    parent: NodeId,
    child: NodeId,
    before: NodeId,
) -> PeerResult<()> {
    if let Err(err) = dom.insert(parent, child, before) {
        let _ = dom.free_node(child);
        return Err(err);
    }
    Ok(())
}

/// Extracts a `charset` parameter from a `Content-Type` header value, handling
/// optional whitespace around `=` and optional quotes.
fn extract_meta_content_charset(content: &str) -> Option<String> {
    let lower = content.to_ascii_lowercase();
    let mut rest = lower.as_str();
    while let Some(idx) = rest.find("charset") {
        rest = &rest[idx + 7..];
        let trimmed = rest.trim_start_matches(is_ascii_whitespace);
        let Some(after_eq) = trimmed.strip_prefix('=') else {
            continue;
        };
        let value = after_eq.trim_start_matches(is_ascii_whitespace);
        if let Some(quote @ ('"' | '\'')) = value.chars().next() {
            let quoted = &value[1..];
            let end = quoted.find(quote)?;
            return Some(quoted[..end].to_owned());
        }
        let end = value
            .find(|c: char| is_ascii_whitespace(c) || c == ';')
            .unwrap_or(value.len());
        return Some(value[..end].to_owned());
    }
    None
}

impl Parser {
    /// Creates a new document (`ctx == ""`) or fragment parser in `dom`.
    pub fn new(dom: &mut impl DomMut, ctx: &str, flags: i32) -> PeerResult<Self> {
        let fragment = !ctx.is_empty();
        let root_kind = if fragment {
            NodeKind::DocumentFragment
        } else {
            NodeKind::Document
        };
        let doc = dom.create_node(root_kind, Namespace::None, "")?;
        let (ns, name) = match ctx.split_once(' ') {
            Some(("svg", tag)) => (Namespace::Svg, tag),
            Some(("math", tag)) => (Namespace::MathMl, tag),
            _ => (Namespace::Html, ctx),
        };
        let scripting = flags & parser_flags::SCRIPTING != 0;
        let pause_elements = flags & parser_flags::PAUSE_ELEMENTS != 0;
        let sniff = !fragment && (flags & parser_flags::NO_SNIFF == 0);
        let phase = if ctx == "html" {
            ParserPhase::BeforeHead
        } else if fragment {
            ParserPhase::InBody
        } else {
            ParserPhase::Initial
        };
        let mode = if ns == Namespace::Html {
            raw_text_mode(name, scripting)
        } else {
            TokenizerMode::Data
        };
        Ok(Self {
            doc,
            pause: 0,
            input: Vec::new(),
            done: false,
            failed: false,
            eof: false,
            encoding: String::new(),
            scripting,
            pause_elements,
            quirks: QuirksMode::NoQuirks,
            open: vec![StackEntry {
                handle: doc,
                name: name.to_owned(),
                ns,
                ..StackEntry::default()
            }],
            active: Vec::new(),
            mode,
            script_escape: 0,
            last_start_tag: String::new(),
            fragment,
            template_modes: if ctx == "template" {
                vec![TemplateMode::Initial]
            } else {
                Vec::new()
            },
            selects: Vec::new(),
            after_body: AfterBodyState::None,
            frameset_ok: !fragment,
            frameset: false,
            head: 0,
            body: 0,
            phase,
            skip_lf: false,
            form: 0,
            started: false,
            sniff,
            bytes_scanned: 0,
            blocked_tags: Vec::new(),
            blocked_attrs: Vec::new(),
            skip_stack: Vec::new(),
            pending_table_chars: String::new(),
            pending_table_foster: false,
        })
    }

    /// Registers a lowercased element or attribute name to strip before tree
    /// construction begins.
    pub fn filter(&mut self, name: &str, is_attribute: bool) -> PeerResult<()> {
        if self.started || name.is_empty() || name.len() > 128 {
            return Err(DomError::Invalid);
        }
        let list = if is_attribute {
            &mut self.blocked_attrs
        } else {
            &mut self.blocked_tags
        };
        if list.len() >= MAX_FILTER_ENTRIES {
            return Err(DomError::Limit);
        }
        list.push(name.to_ascii_lowercase());
        Ok(())
    }

    #[inline]
    fn top(&self) -> &StackEntry {
        // `self.open` always keeps the root entry at index 0.
        &self.open[self.open.len() - 1]
    }

    #[inline]
    fn top_name(&self) -> &str {
        &self.top().name
    }

    fn find_open(&self, pred: impl Fn(&str) -> bool) -> Option<usize> {
        self.open
            .iter()
            .enumerate()
            .rev()
            .find(|(i, e)| *i > 0 && e.ns == Namespace::Html && pred(&e.name))
            .map(|(i, _)| i)
    }

    fn close_open(&mut self, pred: impl Fn(&str) -> bool) -> bool {
        if let Some(i) = self.find_open(pred) {
            self.open.truncate(i);
            true
        } else {
            false
        }
    }

    #[inline]
    fn pop_open(&mut self) {
        if self.open.len() > 1 {
            self.open.pop();
        }
    }

    fn placement(&self, dom: &impl DomMut, foster: bool) -> PeerResult<(NodeId, NodeId)> {
        if foster && let Some(idx) = self.find_open(|n| matches!(n, "table" | "template")) {
            let entry = &self.open[idx];
            if entry.name == "template" {
                return Ok((entry.target(), 0));
            }
            let parent = dom.get_scalar(entry.handle, GetKey::Parent)?;
            if parent != 0 && dom.get_scalar(parent, GetKey::Kind)? != NodeKind::Document as i64 {
                return Ok((parent, entry.handle));
            }
            return Ok((self.open[idx - 1].target(), 0));
        }
        // Clamp DOM insertion parent at `MAX_OPEN_DEPTH` so deeply nested
        // pages flatten cleanly instead of aborting the parse at DOM `MAX_DEPTH`.
        let parent_idx = self.open.len().min(MAX_OPEN_DEPTH) - 1;
        Ok((self.open[parent_idx].target(), 0))
    }

    fn insert_node(
        &self,
        dom: &mut impl DomMut,
        kind: NodeKind,
        value: &str,
        foster: bool,
    ) -> PeerResult<NodeId> {
        let (parent, before) = self.placement(dom, foster)?;
        let handle = dom.create_node(kind, Namespace::None, value)?;
        insert_or_free(dom, parent, handle, before)?;
        Ok(handle)
    }

    fn create_element_node(
        dom: &mut impl DomMut,
        name: &str,
        ns: Namespace,
        attrs: &Attrs,
    ) -> PeerResult<NodeId> {
        let handle = dom.create_node(NodeKind::Element, ns, name)?;
        for (k, v) in attrs {
            if let Err(err) = dom.init_attr(handle, &adjust_foreign_name(k, ns), v) {
                let _ = dom.free_node(handle);
                return Err(err);
            }
        }
        Ok(handle)
    }

    fn insert_element(
        &mut self,
        dom: &mut impl DomMut,
        name: &str,
        ns: Namespace,
        attrs: &Attrs,
        foster: bool,
    ) -> PeerResult<NodeId> {
        if self.open.len() >= MAX_OPEN_STACK {
            return Err(DomError::Limit);
        }
        let (parent, before) = self.placement(dom, foster)?;
        let adjusted = adjust_foreign_name(name, ns);
        let handle = Self::create_element_node(dom, &adjusted, ns, attrs)?;
        let content = if ns == Namespace::Html && adjusted == "template" {
            match dom.attach(handle, AttachMode::TemplateContent) {
                Ok(c) => c,
                Err(err) => {
                    let _ = dom.free_node(handle);
                    return Err(err);
                }
            }
        } else {
            0
        };
        insert_or_free(dom, parent, handle, before)?;
        if self.pause_elements {
            self.pause = handle;
        }
        let saved_attrs = if is_formatting_tag(name) {
            attrs.clone()
        } else {
            Vec::new()
        };
        self.open.push(StackEntry {
            handle,
            name: adjusted,
            ns,
            content,
            attrs: saved_attrs,
        });
        Ok(handle)
    }

    fn insert_implicit(&mut self, dom: &mut impl DomMut, name: &str) -> PeerResult<NodeId> {
        self.insert_element(dom, name, Namespace::Html, &Vec::new(), false)
    }

    fn merge_missing_attrs(dom: &mut impl DomMut, handle: NodeId, attrs: &Attrs) -> PeerResult<()> {
        for (k, v) in attrs {
            if dom.read_attr(handle, k)?.is_none() {
                dom.set_attr(handle, k, Some(v))?;
            }
        }
        Ok(())
    }

    fn reconstruct_active_formatting(
        &mut self,
        dom: &mut impl DomMut,
        foster: bool,
    ) -> PeerResult<()> {
        let start = self
            .active
            .iter()
            .rposition(|a| a.handle == 0 || self.open.iter().any(|o| o.handle == a.handle))
            .map_or(0, |i| i + 1);
        for i in start..self.active.len() {
            let (parent, before) = self.placement(dom, foster)?;
            let e = &self.active[i];
            let cloned = Self::create_element_node(dom, &e.name, e.ns, &e.attrs)?;
            insert_or_free(dom, parent, cloned, before)?;
            self.active[i].handle = cloned;
            self.open.push(self.active[i].clone());
        }
        Ok(())
    }

    fn insert_text(&mut self, dom: &mut impl DomMut, text: &str, foster: bool) -> PeerResult<()> {
        if text.is_empty() {
            return Ok(());
        }
        let (parent, before) = self.placement(dom, foster)?;
        let prev = if before != 0 {
            dom.get_scalar(before, GetKey::PrevSibling)?
        } else {
            dom.get_scalar(parent, GetKey::LastChild)?
        };
        if prev != 0 && dom.get_scalar(prev, GetKey::Kind)? == NodeKind::Text as i64 {
            dom.append_data(prev, text)?;
        } else {
            self.insert_node(dom, NodeKind::Text, text, foster)?;
        }
        Ok(())
    }

    fn in_foreign_content(&self, dom: &impl DomMut) -> PeerResult<bool> {
        let top = self.top();
        Ok(match top.ns {
            Namespace::Svg => !matches!(top.name.as_str(), "foreignObject" | "desc" | "title"),
            Namespace::MathMl => {
                !matches!(top.name.as_str(), "mi" | "mo" | "mn" | "ms" | "mtext")
                    && !(top.name == "annotation-xml"
                        && dom.read_attr(top.handle, "encoding")?.is_some_and(|enc| {
                            enc.eq_ignore_ascii_case("text/html")
                                || enc.eq_ignore_ascii_case("application/xhtml+xml")
                        }))
            }
            _ => false,
        })
    }

    fn handle_head_phase(&mut self, dom: &mut impl DomMut, token: &mut Token) -> PeerResult<bool> {
        if self.phase >= ParserPhase::InBody {
            return Ok(false);
        }
        if self.phase == ParserPhase::InHead && self.top().handle != self.head {
            return Ok(false);
        }
        match token {
            Token::Comment(_) | Token::Pi(..) => return Ok(false),
            Token::Doctype(name, public_id, system_id, valid) => {
                if self.phase == ParserPhase::Initial && self.quirks == QuirksMode::NoQuirks {
                    let dt_name = name.clone().unwrap_or_default();
                    self.quirks = compute_quirks_mode(
                        &dt_name,
                        public_id.as_deref(),
                        system_id.as_deref(),
                        *valid,
                    );
                    let handle = self.insert_node(dom, NodeKind::DocumentType, &dt_name, false)?;
                    if public_id.is_some() || system_id.is_some() {
                        let suffix = format!(
                            " \"{}\" \"{}\"",
                            public_id.as_deref().unwrap_or(""),
                            system_id.as_deref().unwrap_or("")
                        );
                        dom.set_data(handle, &suffix)?;
                    }
                    self.phase = ParserPhase::BeforeHead;
                }
                return Ok(true);
            }
            Token::Text(text) => {
                let ws_len = text.len() - text.trim_start_matches(is_ascii_whitespace).len();
                if self.phase >= ParserPhase::InHead {
                    self.insert_text(dom, &text[..ws_len], false)?;
                }
                text.drain(..ws_len);
                if text.is_empty() {
                    return Ok(true);
                }
            }
            Token::End(name)
                if !matches!(name.as_str(), "html" | "head" | "body" | "br" | "template") =>
            {
                return Ok(true);
            }
            _ => {}
        }

        if self.open.len() == 1 && !self.fragment {
            if self.phase == ParserPhase::Initial {
                self.quirks = QuirksMode::Quirks;
            }
            self.phase = ParserPhase::BeforeHead;
            if let Token::Start(name, attrs, _) = token
                && name == "html"
            {
                self.insert_element(dom, name, Namespace::Html, attrs, false)?;
                return Ok(true);
            }
            self.insert_implicit(dom, "html")?;
        }

        if let Token::Start(name, attrs, _) = token
            && name == "html"
        {
            if !self.fragment
                && let Some(html_entry) = self.open.get(1)
            {
                Self::merge_missing_attrs(dom, html_entry.handle, attrs)?;
            }
            return Ok(true);
        }

        if self.phase == ParserPhase::BeforeHead {
            self.phase = ParserPhase::InHead;
            if let Token::Start(name, attrs, _) = token
                && name == "head"
            {
                self.head = self.insert_element(dom, name, Namespace::Html, attrs, false)?;
                return Ok(true);
            }
            self.head = self.insert_implicit(dom, "head")?;
        }

        if self.phase == ParserPhase::InHead {
            if let Token::Start(name, ..) = token {
                if name == "head" {
                    return Ok(true);
                }
                if is_head_content_tag(name) {
                    return Ok(false);
                }
            }
            self.pop_open();
            self.phase = ParserPhase::InBody;
            if matches!(token, Token::End(name) if name == "head") {
                return Ok(true);
            }
        }
        Ok(false)
    }

    fn ensure_body(&mut self, dom: &mut impl DomMut, token: &mut Token) -> PeerResult<bool> {
        let expected_len = if self.fragment { 1 } else { 2 };
        if self.phase != ParserPhase::InBody
            || self.body != 0
            || self.open.len() != expected_len
            || (self.fragment && self.open[0].name != "html")
        {
            return Ok(false);
        }
        match token {
            Token::Comment(_) | Token::Pi(..) | Token::Doctype(..) => return Ok(false),
            Token::Text(text) => {
                let ws_len = text.len() - text.trim_start_matches(is_ascii_whitespace).len();
                self.insert_text(dom, &text[..ws_len], false)?;
                text.drain(..ws_len);
                if text.is_empty() {
                    return Ok(true);
                }
            }
            Token::Start(name, attrs, _) if matches!(name.as_str(), "body" | "frameset") => {
                self.frameset_ok = false;
                self.frameset = name == "frameset";
                self.body = self.insert_element(dom, name, Namespace::Html, attrs, false)?;
                return Ok(true);
            }
            Token::Start(name, ..)
                if matches!(
                    name.as_str(),
                    "base"
                        | "basefont"
                        | "bgsound"
                        | "link"
                        | "meta"
                        | "noframes"
                        | "script"
                        | "style"
                        | "template"
                        | "title"
                ) =>
            {
                if self.head == 0 {
                    self.head = self.insert_implicit(dom, "head")?;
                    self.pop_open();
                }
                self.open.push(StackEntry {
                    handle: self.head,
                    name: "head".to_owned(),
                    ns: Namespace::Html,
                    ..StackEntry::default()
                });
                let cloned = token.clone();
                let res = self.process(dom, cloned);
                let head_idx = if self.fragment { 1 } else { 2 };
                if head_idx < self.open.len() && self.open[head_idx].handle == self.head {
                    self.open.remove(head_idx);
                }
                res?;
                return Ok(true);
            }
            Token::Start(name, ..) if name == "head" => return Ok(true),
            _ => {}
        }
        if matches!(token, Token::End(name) if !matches!(name.as_str(), "html" | "body" | "br")) {
            return Ok(true);
        }
        self.body = self.insert_implicit(dom, "body")?;
        Ok(false)
    }

    fn handle_after_body(&mut self, dom: &mut impl DomMut, token: &Token) -> PeerResult<bool> {
        if self.after_body == AfterBodyState::None {
            return Ok(false);
        }
        let parent = if self.after_body == AfterBodyState::AfterAfterBody || self.fragment {
            self.doc
        } else {
            self.open.get(1).map_or(self.doc, |e| e.handle)
        };
        match token {
            Token::Comment(s) => {
                let handle = dom.create_node(NodeKind::Comment, Namespace::None, s)?;
                insert_or_free(dom, parent, handle, 0)?;
                Ok(true)
            }
            Token::Pi(target, data) => {
                let handle =
                    dom.create_node(NodeKind::ProcessingInstruction, Namespace::None, target)?;
                if let Err(err) = dom.set_data(handle, data) {
                    let _ = dom.free_node(handle);
                    return Err(err);
                }
                insert_or_free(dom, parent, handle, 0)?;
                Ok(true)
            }
            Token::End(name) if name == "html" => {
                self.after_body = AfterBodyState::AfterAfterBody;
                Ok(true)
            }
            Token::Doctype(..) => Ok(true),
            Token::Start(name, ..) if name == "html" => Ok(false),
            Token::Text(v) if v.chars().all(is_ascii_whitespace) => Ok(false),
            _ if self.frameset => Ok(false),
            _ => {
                self.after_body = AfterBodyState::None;
                Ok(false)
            }
        }
    }

    fn handle_foreign(&mut self, dom: &mut impl DomMut, token: &Token) -> PeerResult<bool> {
        let should_dispatch = (self.top().ns == Namespace::MathMl
            && matches!(token, Token::Start(n, ..) if matches!(n.as_str(), "mglyph" | "malignmark")))
            || (self.top().ns != Namespace::Html && matches!(token, Token::End(_)))
            || self.in_foreign_content(dom)?;

        if should_dispatch {
            match token {
                Token::Start(name, attrs, _) if breaks_foreign_content(name, attrs) => {
                    while self.open.len() > 1 && self.in_foreign_content(dom)? {
                        self.pop_open();
                    }
                }
                Token::Start(name, attrs, self_closing) => {
                    let ns = if self.top_name() == "annotation-xml" && name == "svg" {
                        Namespace::Svg
                    } else {
                        self.top().ns
                    };
                    self.insert_element(dom, name, ns, attrs, false)?;
                    if *self_closing {
                        self.pop_open();
                    }
                    return Ok(true);
                }
                Token::Text(s) => {
                    if s.chars().any(|c| !is_ascii_whitespace(c) && c != '\0') {
                        self.frameset_ok = false;
                    }
                    self.insert_text(dom, &s.replace('\0', "\u{FFFD}"), false)?;
                    return Ok(true);
                }
                Token::End(name) if !matches!(name.as_str(), "br" | "p") => {
                    for i in (1..self.open.len()).rev() {
                        let entry = &self.open[i];
                        if entry.ns == Namespace::Html {
                            break;
                        }
                        if entry.name.eq_ignore_ascii_case(name) {
                            self.open.truncate(i);
                            return Ok(true);
                        }
                    }
                }
                _ => {}
            }
        }
        if self.in_foreign_content(dom)?
            && matches!(token, Token::End(name) if matches!(name.as_str(), "br" | "p"))
        {
            while self.open.len() > 1 && self.in_foreign_content(dom)? {
                self.pop_open();
            }
        }
        Ok(false)
    }

    fn handle_template_mode(&mut self, dom: &mut impl DomMut, token: &Token) -> PeerResult<bool> {
        if self.template_modes.is_empty()
            || self.find_open(|n| n == "table") > self.find_open(|n| n == "template")
        {
            return Ok(false);
        }
        let last_idx = self.template_modes.len() - 1;
        if self.template_modes[last_idx] == TemplateMode::Initial {
            self.template_modes[last_idx] = match token {
                Token::Start(n, ..)
                    if matches!(
                        n.as_str(),
                        "template"
                            | "base"
                            | "basefont"
                            | "bgsound"
                            | "link"
                            | "meta"
                            | "noframes"
                            | "script"
                            | "style"
                            | "title"
                    ) =>
                {
                    TemplateMode::Initial
                }
                Token::Start(n, ..)
                    if matches!(
                        n.as_str(),
                        "caption" | "colgroup" | "tbody" | "tfoot" | "thead"
                    ) =>
                {
                    TemplateMode::InTable
                }
                Token::Start(n, ..) if n == "col" => TemplateMode::InColumnGroup,
                Token::Start(n, ..) if n == "tr" => TemplateMode::InTableBody,
                Token::Start(n, ..) if matches!(n.as_str(), "td" | "th") => TemplateMode::InRow,
                Token::Start(..) => TemplateMode::InBody,
                _ => TemplateMode::Initial,
            };
        }
        let mode = self.template_modes[last_idx];
        if mode == TemplateMode::InColumnGroup
            && !matches!(token, Token::Start(n, ..) if matches!(n.as_str(), "col" | "template"))
            && !matches!(token, Token::End(n) if n == "template")
            && !matches!(token, Token::Text(v) if v.chars().all(is_ascii_whitespace))
        {
            return Ok(true);
        }
        if let Token::Start(n, ..) = token
            && is_table_structure_tag(n)
        {
            let ignored = match mode {
                TemplateMode::InBody => true,
                TemplateMode::InRow => !matches!(n.as_str(), "td" | "th"),
                TemplateMode::InTableBody => !matches!(n.as_str(), "tr" | "td" | "th"),
                _ => false,
            };
            if ignored {
                return Ok(true);
            }
            if self.top_name() == "template" {
                if mode == TemplateMode::InTable && matches!(n.as_str(), "tr" | "td" | "th") {
                    self.insert_implicit(dom, "tbody")?;
                }
                if mode == TemplateMode::InTableBody && matches!(n.as_str(), "td" | "th") {
                    self.insert_implicit(dom, "tr")?;
                }
            }
        }
        Ok(false)
    }

    fn process(&mut self, dom: &mut impl DomMut, mut token: Token) -> PeerResult<()> {
        if self.skip_lf {
            self.skip_lf = false;
            if let Token::Text(s) = &mut token
                && s.starts_with('\n')
            {
                s.remove(0);
            }
        }

        if self.phase == ParserPhase::InHead && self.top_name() == "noscript" && !self.scripting {
            match &token {
                Token::Start(n, ..) if matches!(n.as_str(), "head" | "noscript") => return Ok(()),
                Token::Start(n, ..)
                    if matches!(
                        n.as_str(),
                        "html" | "basefont" | "bgsound" | "link" | "meta" | "noframes" | "style"
                    ) => {}
                Token::End(n) if n == "noscript" => {
                    self.pop_open();
                    return Ok(());
                }
                Token::End(n) if n != "br" => return Ok(()),
                Token::Comment(_) | Token::Pi(..) | Token::Doctype(..) => {}
                Token::Text(v) if v.chars().all(is_ascii_whitespace) => {}
                _ => self.pop_open(),
            }
        }

        if self.handle_head_phase(dom, &mut token)? || self.ensure_body(dom, &mut token)? {
            return Ok(());
        }
        if self.handle_after_body(dom, &token)? {
            return Ok(());
        }

        if !matches!(&token, Token::Text(_)) {
            if !self.pending_table_chars.is_empty() {
                let pending = std::mem::take(&mut self.pending_table_chars);
                self.insert_text(dom, &pending, self.pending_table_foster)?;
            }
            self.pending_table_foster = false;
        }

        if let Token::Comment(s) = &token {
            self.insert_node(dom, NodeKind::Comment, s, false)?;
            return Ok(());
        }
        if let Token::Pi(target, data) = &token {
            let handle = self.insert_node(dom, NodeKind::ProcessingInstruction, target, false)?;
            dom.set_data(handle, data)?;
            return Ok(());
        }

        if self.handle_foreign(dom, &token)? {
            return Ok(());
        }

        let context = if self.fragment
            && self
                .find_open(|n| matches!(n, "table" | "template"))
                .is_none()
        {
            self.open[0].name.as_str()
        } else {
            ""
        };
        if context == "colgroup"
            && self.open.len() == 1
            && !matches!(&token, Token::Start(n, ..) if matches!(n.as_str(), "col" | "template"))
            && !matches!(&token, Token::Text(s) if s.chars().all(is_ascii_whitespace))
        {
            return Ok(());
        }
        if let Token::Start(n, ..) = &token
            && ((context == "table" && n == "table")
                || (is_table_section_tag(context)
                    && matches!(
                        n.as_str(),
                        "caption" | "col" | "colgroup" | "tbody" | "thead" | "tfoot"
                    ))
                || (context == "tr"
                    && matches!(
                        n.as_str(),
                        "caption" | "col" | "colgroup" | "tbody" | "thead" | "tfoot" | "tr"
                    ))
                || (context == "select" && matches!(n.as_str(), "select" | "input")))
        {
            return Ok(());
        }

        if self.handle_template_mode(dom, &token)? {
            return Ok(());
        }

        if self.frameset
            && !matches!(self.top_name(), "frameset" | "noframes")
            && !matches!(&token, Token::Start(n, ..) if matches!(n.as_str(), "noframes" | "html"))
            && !matches!(&token, Token::End(n) if n == "html")
        {
            if let Token::Text(s) = token {
                let ws: String = s.chars().filter(|&c| is_ascii_whitespace(c)).collect();
                return self.insert_text(dom, &ws, false);
            }
            return Ok(());
        }

        if self.top_name() == "colgroup"
            && matches!(&token, Token::Start(n, ..) if !matches!(n.as_str(), "col" | "template"))
        {
            self.pop_open();
        }

        let in_table = is_foster_table_parent(self.top_name());
        match token {
            Token::Comment(_) | Token::Pi(..) | Token::Doctype(..) => Ok(()),
            Token::Text(s) => self.handle_text(dom, s, in_table),
            Token::Start(name, attrs, self_closing) => {
                self.handle_start_tag(dom, name, attrs, self_closing, in_table)
            }
            Token::End(name) => self.handle_end_tag(dom, name, in_table),
        }
    }

    fn handle_text(
        &mut self,
        dom: &mut impl DomMut,
        raw: String,
        mut in_table: bool,
    ) -> PeerResult<()> {
        let mut s = raw.replace('\0', "");
        if s.is_empty() {
            return Ok(());
        }
        let all_ws = s.chars().all(is_ascii_whitespace);
        if !all_ws && self.mode == TokenizerMode::Data && self.body != 0 {
            self.frameset_ok = false;
        }
        if self.top_name() == "colgroup" && !all_ws {
            let ws_len = s.len() - s.trim_start_matches(is_ascii_whitespace).len();
            self.insert_text(dom, &s[..ws_len], false)?;
            s.drain(..ws_len);
            self.pop_open();
            in_table = self.top_name() == "table";
        }
        if self.top_name() == "frameset" {
            let ws: String = s.chars().filter(|&c| is_ascii_whitespace(c)).collect();
            return self.insert_text(dom, &ws, false);
        }
        let foster = in_table && (!all_ws || self.pending_table_foster);
        if in_table && all_ws && !self.pending_table_foster && self.mode == TokenizerMode::Data {
            self.pending_table_chars.push_str(&s);
            return Ok(());
        }
        if foster {
            self.pending_table_foster = true;
        }
        if !self.pending_table_chars.is_empty() {
            let mut combined = std::mem::take(&mut self.pending_table_chars);
            combined.push_str(&s);
            s = combined;
        }
        if matches!(self.mode, TokenizerMode::Data | TokenizerMode::PlainText)
            && (!in_table || foster)
        {
            self.reconstruct_active_formatting(dom, foster)?;
        }
        let do_foster = foster && is_foster_table_parent(self.top_name());
        self.insert_text(dom, &s, do_foster)
    }

    fn handle_start_tag(
        &mut self,
        dom: &mut impl DomMut,
        mut name: String,
        attrs: Attrs,
        self_closing: bool,
        in_table: bool,
    ) -> PeerResult<()> {
        if name == "frameset" && self.frameset_ok && self.body != 0 {
            self.open.truncate(2);
            self.active.clear();
            dom.remove(self.body)?;
            dom.free_node(self.body)?;
            self.body = self.insert_element(dom, &name, Namespace::Html, &attrs, false)?;
            self.frameset = true;
            self.frameset_ok = false;
            return Ok(());
        }
        if (self.body != 0 && clears_frameset_ok(&name, &attrs))
            || (name == "input"
                && !attrs
                    .iter()
                    .any(|(k, v)| k == "type" && v.eq_ignore_ascii_case("hidden")))
        {
            self.frameset_ok = false;
        }
        if name == "image" {
            name = "img".to_owned();
        }
        if name == "body" && self.body != 0 {
            self.frameset_ok = false;
        }
        if matches!(name.as_str(), "html" | "body") {
            if !self.fragment && self.find_open(|n| n == "template").is_none() {
                let target = if name == "html" {
                    self.open.get(1).map_or(0, |e| e.handle)
                } else {
                    self.body
                };
                if target != 0 {
                    Self::merge_missing_attrs(dom, target, &attrs)?;
                }
            }
            return Ok(());
        }
        if matches!(name.as_str(), "head" | "frame" | "frameset")
            && !(matches!(name.as_str(), "frame" | "frameset") && self.top_name() == "frameset")
        {
            return Ok(());
        }
        if self.top_name() == "frameset"
            && !matches!(name.as_str(), "frame" | "frameset" | "noframes")
        {
            return Ok(());
        }
        if name == "template" {
            self.template_modes.push(TemplateMode::Initial);
            let shadow_mode =
                attrs
                    .iter()
                    .find(|(k, _)| k == "shadowrootmode")
                    .and_then(|(_, v)| {
                        if v.eq_ignore_ascii_case("open") {
                            Some(AttachMode::OpenShadow)
                        } else if v.eq_ignore_ascii_case("closed") {
                            Some(AttachMode::ClosedShadow)
                        } else {
                            None
                        }
                    });
            if let Some(attach_mode) = shadow_mode
                && is_valid_shadow_host(&self.top().name, self.top().ns)
                && dom.get_scalar(self.top().handle, GetKey::Kind)? == NodeKind::Element as i64
                && dom.get_scalar(self.top().handle, GetKey::ShadowRoot)? == 0
            {
                let shadow = dom.attach(self.top().handle, attach_mode)?;
                self.open.push(StackEntry {
                    handle: shadow,
                    name,
                    ns: Namespace::Html,
                    ..StackEntry::default()
                });
            } else {
                self.insert_element(dom, &name, Namespace::Html, &attrs, false)?;
            }
            self.active.push(StackEntry::default());
            return Ok(());
        }

        if self.top_name() == "colgroup" && name != "col" {
            self.pop_open();
        }
        let mut foster = in_table
            && !matches!(name.as_str(), "style" | "script" | "form")
            && !(name == "input"
                && attrs
                    .iter()
                    .any(|(k, v)| k == "type" && v.eq_ignore_ascii_case("hidden")));

        if is_table_structure_tag(&name) {
            if self
                .find_open(|n| matches!(n, "table" | "template"))
                .is_none()
                && self.template_modes.is_empty()
                && !(self.fragment
                    && matches!(
                        self.open[0].name.as_str(),
                        "table" | "tbody" | "thead" | "tfoot" | "tr" | "colgroup"
                    ))
            {
                return Ok(());
            }
            let min_open = if self.fragment { 1 } else { 2 };
            while self.open.len() > min_open {
                let top = self.top_name();
                let allowed = match name.as_str() {
                    "td" | "th" => matches!(
                        top,
                        "table" | "template" | "tbody" | "tfoot" | "thead" | "tr"
                    ),
                    "tr" => matches!(top, "table" | "template" | "tbody" | "tfoot" | "thead"),
                    "col" => matches!(top, "table" | "template" | "colgroup"),
                    _ => matches!(top, "table" | "template"),
                };
                if allowed {
                    break;
                }
                self.pop_open();
            }
            if name == "col" && self.top_name() == "table" {
                self.insert_implicit(dom, "colgroup")?;
            }
            if matches!(name.as_str(), "td" | "th" | "tr") && self.top_name() == "table" {
                self.insert_implicit(dom, "tbody")?;
            }
            if matches!(name.as_str(), "td" | "th") && is_table_section_tag(self.top_name()) {
                self.insert_implicit(dom, "tr")?;
            }
            foster = false;
        } else if name == "table"
            && self.find_open(|n| n == "table")
                > self.find_open(|n| matches!(n, "td" | "th" | "caption" | "template"))
        {
            self.close_open(|n| n == "table");
            foster = false;
        }

        if name == "form" && self.form != 0 && self.template_modes.is_empty() {
            return Ok(());
        }
        if is_block_tag(&name)
            || is_heading_tag(&name)
            || matches!(
                name.as_str(),
                "pre" | "listing" | "li" | "dd" | "dt" | "form" | "hr" | "plaintext" | "xmp"
            )
            || (name == "table" && self.quirks != QuirksMode::Quirks)
        {
            self.close_scoped(|n| n == "p", |n| n == "button");
        }
        if is_heading_tag(&name) && is_heading_tag(self.top_name()) {
            self.pop_open();
        }
        if name == "li" {
            self.close_list_item(|n| n == "li");
        }
        if matches!(name.as_str(), "dd" | "dt") {
            self.close_list_item(|n| matches!(n, "dd" | "dt"));
        }
        if name == "button" {
            self.close_scoped(|n| n == "button", |_| false);
        }
        if matches!(name.as_str(), "input" | "select")
            && self.close_scoped(|n| n == "select", |_| false)
            && name == "select"
        {
            return Ok(());
        }
        if name == "hr" && self.find_open(|n| n == "select").is_some() {
            while matches!(self.top_name(), "option" | "optgroup") {
                self.pop_open();
            }
        }
        if matches!(name.as_str(), "option" | "optgroup") && self.top_name() == "option" {
            self.pop_open();
        }
        if name == "optgroup" && self.top_name() == "optgroup" {
            self.pop_open();
        }
        while matches!(name.as_str(), "rt" | "rp" | "rb" | "rtc")
            && self.open.len() > 1
            && self.find_open(|n| n == "ruby").is_some()
            && !(self.top_name() == "rtc" && matches!(name.as_str(), "rt" | "rp"))
            && matches!(
                self.top_name(),
                "rt" | "rp" | "rb" | "rtc" | "p" | "dd" | "dt" | "li" | "option" | "optgroup"
            )
        {
            self.pop_open();
        }

        if name == "nobr" {
            self.reconstruct_active_formatting(dom, foster)?;
        }
        if matches!(name.as_str(), "a" | "nobr") {
            let old = self
                .active
                .iter()
                .rev()
                .take_while(|e| e.handle != 0)
                .find(|e| e.name == name)
                .map(|e| e.handle);
            if name == "nobr" && old.is_none() {
                self.close_scoped(|n| n == "nobr", |_| false);
            } else if old.is_some() {
                self.adoption_agency(dom, &name, false)?;
            }
            foster = is_foster_table_parent(self.top_name());
            if name == "a"
                && let Some(old_handle) = old
            {
                self.active.retain(|e| e.handle != old_handle);
                self.open.retain(|e| e.handle != old_handle);
            }
        }

        if !is_special_tag(&name)
            || matches!(
                name.as_str(),
                "button"
                    | "img"
                    | "input"
                    | "select"
                    | "br"
                    | "embed"
                    | "wbr"
                    | "area"
                    | "marquee"
                    | "object"
                    | "applet"
                    | "xmp"
            )
        {
            self.reconstruct_active_formatting(dom, foster)?;
        }

        let ns = match name.as_str() {
            "svg" => Namespace::Svg,
            "math" => Namespace::MathMl,
            _ => Namespace::Html,
        };
        if !matches!(
            name.as_str(),
            "style" | "script" | "form" | "input" | "table"
        ) && !is_table_structure_tag(&name)
        {
            foster = is_foster_table_parent(self.top_name());
        }

        let handle = self.insert_element(dom, &name, ns, &attrs, foster)?;
        if name == "select" {
            self.selects.push(handle);
        }
        if name == "form" && self.template_modes.is_empty() {
            self.form = handle;
            if in_table {
                self.pop_open();
            }
        }
        if is_formatting_tag(&name) {
            self.push_active_formatting(&name, &attrs);
        }
        if matches!(
            name.as_str(),
            "applet" | "marquee" | "object" | "caption" | "td" | "th"
        ) {
            self.active.push(StackEntry::default());
        }
        self.skip_lf = matches!(name.as_str(), "pre" | "listing" | "textarea");
        self.mode = raw_text_mode(&name, self.scripting);
        self.last_start_tag = name.clone();
        if is_void_tag(&name) || (ns != Namespace::Html && self_closing) {
            self.pop_open();
        }
        Ok(())
    }

    fn push_active_formatting(&mut self, name: &str, attrs: &Attrs) {
        let mut dups = self
            .active
            .iter()
            .enumerate()
            .rev()
            .take_while(|(_, e)| e.handle != 0)
            .filter(|(_, e)| e.name == name && e.attrs == *attrs)
            .map(|(i, _)| i);
        if let Some(third) = dups.nth(2) {
            self.active.remove(third);
        }
        self.active.push(self.top().clone());
    }

    fn handle_end_tag(
        &mut self,
        dom: &mut impl DomMut,
        name: String,
        in_table: bool,
    ) -> PeerResult<()> {
        if name == "script" && self.top_name() == "script" && self.scripting && !self.fragment {
            self.pause = self.top().handle;
        }
        if (!self.fragment || self.open[0].name == "html")
            && self.body != 0
            && matches!(name.as_str(), "html" | "body")
            && self.find_open(|n| n == "template").is_none()
        {
            self.after_body = if name == "html" {
                AfterBodyState::AfterAfterBody
            } else {
                AfterBodyState::AfterBody
            };
        }
        if matches!(name.as_str(), "html" | "body" | "head") {
            return Ok(());
        }
        if name == "li" {
            self.close_scoped(|n| n == "li", |n| matches!(n, "ul" | "ol"));
            return Ok(());
        }
        if name == "br" {
            return self.process(dom, Token::Start(name, Vec::new(), false));
        }
        if is_formatting_tag(&name) {
            if self.top_name() == name && !self.active.iter().any(|a| a.handle == self.top().handle)
            {
                self.pop_open();
                return Ok(());
            }
            return self.adoption_agency(dom, &name, true);
        }
        if name == "p" {
            if !self.close_scoped(|n| n == "p", |n| n == "button") {
                self.insert_element(dom, "p", Namespace::Html, &Vec::new(), in_table)?;
                self.pop_open();
            }
            return Ok(());
        }
        if name == "form" && self.template_modes.is_empty() {
            if let Some(i) = self.open.iter().position(|e| e.handle == self.form) {
                self.open.remove(i);
            }
            self.form = 0;
            return Ok(());
        }
        if is_foster_table_parent(&name) && self.has_in_table_scope(|n| n == name) {
            if self.has_in_table_scope(|n| matches!(n, "td" | "th")) {
                self.close_in_table_scope(|n| matches!(n, "td" | "th"));
                while self.active.pop().is_some_and(|e| e.handle != 0) {}
            }
            self.close_in_table_scope(|n| n == name);
            return Ok(());
        }

        if is_heading_tag(&name) {
            self.close_scoped(is_heading_tag, |_| false);
        } else if name == "template" {
            if self.close_open(|n| n == "template") {
                self.template_modes.pop();
                while self.active.pop().is_some_and(|e| e.handle != 0) {}
            }
        } else if matches!(name.as_str(), "caption" | "td" | "th") {
            if self.close_in_table_scope(|n| n == name) {
                while self.active.pop().is_some_and(|e| e.handle != 0) {}
            }
        } else if matches!(name.as_str(), "applet" | "marquee" | "object") {
            if self.close_scoped(|n| n == name, |_| false) {
                while self.active.pop().is_some_and(|e| e.handle != 0) {}
            }
        } else if name == "select" {
            self.close_in_select_scope();
        } else if is_block_tag(&name)
            || matches!(
                name.as_str(),
                "button" | "dd" | "dt" | "pre" | "listing" | "plaintext" | "xmp"
            )
        {
            self.close_scoped(|n| n == name, |_| false);
        } else if is_special_tag(&name) {
            if self.find_open(|n| n == name) > self.find_open(|n| n == "template") {
                self.close_open(|n| n == name);
            }
        } else {
            self.close_any_other_end_tag(&name);
        }
        Ok(())
    }

    fn close_any_other_end_tag(&mut self, name: &str) {
        for i in (1..self.open.len()).rev() {
            let entry = &self.open[i];
            if entry.name.eq_ignore_ascii_case(name) {
                self.open.truncate(i);
                break;
            }
            if entry.ns == Namespace::Html && is_special_tag(&entry.name) {
                break;
            }
        }
    }

    fn close_list_item(&mut self, target: impl Fn(&str) -> bool) -> bool {
        for i in (1..self.open.len()).rev() {
            let entry = &self.open[i];
            let name = entry.name.as_str();
            if entry.ns == Namespace::Html && target(name) {
                self.open.truncate(i);
                return true;
            }
            if (entry.ns != Namespace::Html && is_foreign_integration_point(name))
                || (entry.ns == Namespace::Html
                    && is_special_tag(name)
                    && !matches!(name, "address" | "div" | "p"))
            {
                break;
            }
        }
        false
    }

    fn has_in_table_scope(&self, target: impl Fn(&str) -> bool) -> bool {
        for i in (1..self.open.len()).rev() {
            let entry = &self.open[i];
            if entry.ns == Namespace::Html && target(&entry.name) {
                return true;
            }
            if entry.ns == Namespace::Html
                && matches!(entry.name.as_str(), "html" | "table" | "template")
            {
                break;
            }
        }
        false
    }

    fn close_in_table_scope(&mut self, target: impl Fn(&str) -> bool) -> bool {
        for i in (1..self.open.len()).rev() {
            let entry = &self.open[i];
            if entry.ns == Namespace::Html && target(&entry.name) {
                self.open.truncate(i);
                return true;
            }
            if entry.ns == Namespace::Html
                && matches!(entry.name.as_str(), "html" | "table" | "template")
            {
                break;
            }
        }
        false
    }

    fn close_in_select_scope(&mut self) -> bool {
        for i in (1..self.open.len()).rev() {
            let entry = &self.open[i];
            if entry.ns == Namespace::Html && entry.name == "select" {
                self.open.truncate(i);
                return true;
            }
            if entry.ns != Namespace::Html || !matches!(entry.name.as_str(), "optgroup" | "option")
            {
                break;
            }
        }
        false
    }

    fn close_scoped(
        &mut self,
        target: impl Fn(&str) -> bool,
        extra_barrier: impl Fn(&str) -> bool,
    ) -> bool {
        for i in (1..self.open.len()).rev() {
            let name = self.open[i].name.as_str();
            if self.open[i].ns == Namespace::Html && target(name) {
                self.open.truncate(i);
                return true;
            }
            if (self.open[i].ns != Namespace::Html && is_foreign_integration_point(name))
                || (self.open[i].ns == Namespace::Html
                    && (is_base_scope_barrier(name) || extra_barrier(name)))
            {
                break;
            }
        }
        false
    }

    /// WHATWG adoption agency algorithm for misnested formatting elements.
    fn adoption_agency(
        &mut self,
        dom: &mut impl DomMut,
        tag_name: &str,
        fallback_any_other: bool,
    ) -> PeerResult<()> {
        for outer in 0..8 {
            let Some(mut active_idx) = self
                .active
                .iter()
                .rposition(|e| e.handle == 0 || e.name == tag_name)
            else {
                if outer == 0 && fallback_any_other {
                    self.close_any_other_end_tag(tag_name);
                }
                return Ok(());
            };
            let formatting = self.active[active_idx].handle;
            if formatting == 0 {
                if outer == 0 && fallback_any_other {
                    self.close_any_other_end_tag(tag_name);
                }
                return Ok(());
            }
            let Some(open_idx) = self.open.iter().position(|e| e.handle == formatting) else {
                self.active.remove(active_idx);
                return Ok(());
            };
            // Formatting element must be in element scope (including foreign integration points).
            if self.open[open_idx + 1..].iter().any(|e| {
                (e.ns != Namespace::Html && is_foreign_integration_point(&e.name))
                    || (e.ns == Namespace::Html
                        && (is_base_scope_barrier(&e.name) || e.name == "select"))
            }) {
                return Ok(());
            }
            let Some(furthest_idx) = (open_idx + 1..self.open.len()).find(|&j| {
                self.open[j].ns == Namespace::Html && is_special_tag(&self.open[j].name)
            }) else {
                self.open.truncate(open_idx);
                self.active.remove(active_idx);
                return Ok(());
            };

            let block = self.open[furthest_idx].handle;
            let mut last = block;
            let mut bookmark = active_idx + 1;
            let mut inner_counter = 0usize;
            for k in (open_idx + 1..furthest_idx).rev() {
                inner_counter += 1;
                let id = self.open[k].handle;
                let Some(pos) = self.active.iter().position(|e| e.handle == id) else {
                    self.open.remove(k);
                    continue;
                };
                if inner_counter > 3 {
                    self.active.remove(pos);
                    if pos < bookmark {
                        bookmark -= 1;
                    }
                    if pos < active_idx {
                        active_idx -= 1;
                    }
                    self.open.remove(k);
                    continue;
                }
                let e = &self.active[pos];
                let cloned = Self::create_element_node(dom, &e.name, e.ns, &e.attrs)?;
                if let Err(err) = dom.insert(cloned, last, 0) {
                    let _ = dom.free_node(cloned);
                    return Err(err);
                }
                self.active[pos].handle = cloned;
                self.open[k].handle = cloned;
                if last == block {
                    bookmark = pos + 1;
                }
                last = cloned;
            }

            let ancestor = &self.open[open_idx - 1];
            let (parent, before) = if is_foster_table_parent(&ancestor.name) {
                self.placement(dom, true)?
            } else {
                (ancestor.target(), 0)
            };
            dom.insert(parent, last, before)?;

            let e = &self.active[active_idx];
            let cloned = Self::create_element_node(dom, &e.name, e.ns, &e.attrs)?;
            loop {
                let child = dom.get_scalar(block, GetKey::FirstChild)?;
                if child == 0 {
                    break;
                }
                if let Err(err) = dom.insert(cloned, child, 0) {
                    let _ = dom.free_node(cloned);
                    return Err(err);
                }
            }
            insert_or_free(dom, block, cloned, 0)?;

            let mut new_entry = self.active.remove(active_idx);
            new_entry.handle = cloned;
            if active_idx < bookmark {
                bookmark -= 1;
            }
            self.active.insert(bookmark, new_entry.clone());
            self.open.remove(open_idx);
            let block_pos = self
                .open
                .iter()
                .position(|e| e.handle == block)
                .ok_or(DomError::Hierarchy)?;
            self.open.insert(block_pos + 1, new_entry);
        }
        Ok(())
    }

    fn process_filtered(&mut self, dom: &mut impl DomMut, mut token: Token) -> PeerResult<()> {
        if let Token::Start(name, attrs, self_closing) = &mut token {
            if !self.skip_stack.is_empty() || self.blocked_tags.contains(name) {
                if self.skip_stack.len() >= MAX_SKIP_DEPTH {
                    return Err(DomError::Limit);
                }
                let current_ns = self
                    .skip_stack
                    .last()
                    .map(|(_, ns)| *ns)
                    .unwrap_or(self.top().ns);
                let next_ns = match name.as_str() {
                    "svg" => Namespace::Svg,
                    "math" => Namespace::MathMl,
                    _ => current_ns,
                };
                if !is_void_tag(name) && (!*self_closing || next_ns == Namespace::Html) {
                    if next_ns == Namespace::Html {
                        self.mode = raw_text_mode(name, self.scripting);
                        self.last_start_tag = name.clone();
                    }
                    self.skip_stack.push((name.clone(), next_ns));
                }
                return Ok(());
            }
            if !self.blocked_attrs.is_empty() {
                attrs.retain(|(k, _)| !self.blocked_attrs.contains(k));
            }
        }
        if !self.skip_stack.is_empty() {
            if let Token::End(name) = token
                && let Some(i) = self.skip_stack.iter().rposition(|(v, _)| v == &name)
            {
                self.skip_stack.truncate(i);
            }
            return Ok(());
        }
        self.process(dom, token)
    }

    /// Consumes buffered input bytes, mutating `dom` and returning a [`FeedStatus`].
    ///
    /// Processes complete tokens and flushes text/script/style runs
    /// incrementally regardless of whether the chunk ends with `>`, holding
    /// only incomplete trailing UTF-8 bytes, CRs, tags, comments, or entity
    /// prefixes.
    pub fn run(&mut self, dom: &mut impl DomMut, _immediate: bool) -> PeerResult<FeedStatus> {
        if self.failed || self.done {
            return Err(DomError::Invalid);
        }
        let result = self.run_inner(dom);
        if result.is_err() {
            self.failed = true;
            self.input.clear();
        }
        result
    }

    fn run_inner(&mut self, dom: &mut impl DomMut) -> PeerResult<FeedStatus> {
        self.pause = 0;
        if !self.encoding.is_empty() {
            return Ok(FeedStatus::Transcode);
        }
        // Wait for enough initial bytes to distinguish a UTF-16 or UTF-8 BOM.
        if !self.started && !self.eof {
            if self.input.len() < 2 {
                return Ok(FeedStatus::NeedMore);
            }
            if self.input.len() == 2 && self.input == [0xEF, 0xBB] {
                return Ok(FeedStatus::NeedMore);
            }
        }
        // Detect UTF-16 BOM before tokenizing when encoding sniffing is enabled.
        if self.sniff && !self.started && self.input.len() >= 2 {
            if self.input.starts_with(&[0xFF, 0xFE]) {
                self.started = true;
                self.encoding = "utf-16le".to_owned();
                return Ok(FeedStatus::Transcode);
            }
            if self.input.starts_with(&[0xFE, 0xFF]) {
                self.started = true;
                self.encoding = "utf-16be".to_owned();
                return Ok(FeedStatus::Transcode);
            }
        }

        let (decodable, raw_tail) = split_streaming_bytes(&self.input, self.eof);
        let raw_tail_owned = raw_tail.to_vec();
        let mut normalized = token::normalize(&String::from_utf8_lossy(decodable));
        if !self.started {
            if !decodable.is_empty() || self.eof {
                self.started = true;
            }
            if normalized.starts_with('\u{FEFF}') {
                normalized.remove(0);
                self.sniff = false;
            }
        }

        let mut rest = normalized.as_str();
        while !rest.is_empty() {
            let prev_len = rest.len();
            let in_foreign = self.top().ns != Namespace::Html;
            let (tok, tail) = token::next_streaming(
                rest,
                &mut self.mode,
                &mut self.script_escape,
                &self.last_start_tag,
                in_foreign,
                self.eof,
            );
            let consumed = prev_len.saturating_sub(tail.len());
            rest = tail;

            let Some(tok) = tok else {
                if consumed == 0 {
                    break;
                }
                self.bytes_scanned = self.bytes_scanned.saturating_add(consumed);
                if self.bytes_scanned > PRESCAN_BYTE_LIMIT {
                    self.sniff = false;
                }
                continue;
            };

            if self.sniff
                && let Token::Start(name, attrs, _) = &tok
                && name == "meta"
            {
                match sniff_meta_encoding(attrs) {
                    MetaEncoding::Utf8 => {
                        self.sniff = false;
                    }
                    MetaEncoding::Transcode(label) => {
                        self.sniff = false;
                        self.encoding = label.to_owned();
                        self.save_remaining(rest, &raw_tail_owned);
                        return Ok(FeedStatus::Transcode);
                    }
                    MetaEncoding::Unknown => {}
                }
            }

            self.process_filtered(dom, tok)?;
            self.bytes_scanned = self.bytes_scanned.saturating_add(consumed);
            if self.bytes_scanned > PRESCAN_BYTE_LIMIT {
                self.sniff = false;
            }
            if self.pause != 0 {
                self.save_remaining(rest, &raw_tail_owned);
                return Ok(FeedStatus::Paused);
            }
        }

        self.save_remaining(rest, &raw_tail_owned);
        if !self.eof {
            return Ok(FeedStatus::NeedMore);
        }

        if !self.pending_table_chars.is_empty() {
            let pending = std::mem::take(&mut self.pending_table_chars);
            self.insert_text(dom, &pending, self.pending_table_foster)?;
        }
        self.pending_table_foster = false;

        if (!self.fragment || self.open[0].name == "html") && self.body == 0 {
            if self.open.len() == 1 && !self.fragment {
                self.insert_implicit(dom, "html")?;
            }
            if self.head == 0 {
                self.head = self.insert_implicit(dom, "head")?;
            }
            self.open.truncate(if self.fragment { 1 } else { 2 });
            self.body = self.insert_implicit(dom, "body")?;
        }
        for select in self.selects.drain(..) {
            if dom.get_scalar(select, GetKey::Kind).is_ok() {
                update_selected_content(dom, select)?;
            }
        }
        self.done = true;
        Ok(FeedStatus::Done)
    }

    fn save_remaining(&mut self, rest: &str, raw_tail: &[u8]) {
        let mut next = Vec::with_capacity(rest.len() + raw_tail.len());
        next.extend_from_slice(rest.as_bytes());
        next.extend_from_slice(raw_tail);
        self.input = next;
    }
}

/// Splits raw input bytes into `(decodable_prefix, held_tail)`.
///
/// When `eof == false`, holds back up to 3 trailing incomplete multi-byte UTF-8
/// bytes (so `from_utf8_lossy` never corrupts a character split across chunks
/// or `document.write`) and a single trailing `\r` (for split CRLF).
fn split_streaming_bytes(input: &[u8], eof: bool) -> (&[u8], &[u8]) {
    if eof || input.is_empty() {
        return (input, &[]);
    }
    // Check only the last up-to-3 bytes for an incomplete UTF-8 sequence.
    let mut split = input.len();
    let probe_start = input.len().saturating_sub(4);
    let mut pos = probe_start;
    while pos < input.len() {
        match std::str::from_utf8(&input[pos..]) {
            Ok(_) => break,
            Err(err) => {
                if err.error_len().is_none() {
                    split = pos + err.valid_up_to();
                    break;
                }
                pos += err.valid_up_to() + err.error_len().unwrap_or(1);
            }
        }
    }
    if split > 0 && input[split - 1] == b'\r' {
        split -= 1;
    }
    input.split_at(split)
}

fn compute_quirks_mode(
    name: &str,
    public_id: Option<&str>,
    system_id: Option<&str>,
    valid: bool,
) -> QuirksMode {
    if !valid || name != "html" {
        return QuirksMode::Quirks;
    }
    if system_id.is_some_and(|s| {
        s.eq_ignore_ascii_case("http://www.ibm.com/data/dtd/v11/ibmxhtml1-transitional.dtd")
    }) {
        return QuirksMode::Quirks;
    }
    let Some(raw_pub) = public_id else {
        return QuirksMode::NoQuirks;
    };
    let p = raw_pub.to_ascii_lowercase();
    if matches!(
        p.as_str(),
        "html" | "-//w3o//dtd w3 html strict 3.0//en//" | "-/w3c/dtd html 4.0 transitional/en"
    ) {
        return QuirksMode::Quirks;
    }
    if p.starts_with("-//w3c//dtd xhtml 1.0 frameset//")
        || p.starts_with("-//w3c//dtd xhtml 1.0 transitional//")
    {
        return QuirksMode::LimitedQuirks;
    }
    if p.starts_with("-//w3c//dtd html 4.01 frameset//")
        || p.starts_with("-//w3c//dtd html 4.01 transitional//")
    {
        return if system_id.is_some() {
            QuirksMode::LimitedQuirks
        } else {
            QuirksMode::Quirks
        };
    }
    let is_legacy_quirks = [
        "+//silmaril//dtd html pro v0r11 19970101//",
        "-//advasoft ltd//dtd html 3.0 aswedit + extensions//",
        "-//as//dtd html 3.0 aswedit + extensions//",
        "-//ietf//dtd html",
        "-//metrius//dtd metrius presentational//",
        "-//microsoft//dtd internet explorer ",
        "-//netscape comm. corp.//dtd html//",
        "-//netscape comm. corp.//dtd strict html//",
        "-//o'reilly and associates//dtd html ",
        "-//softquad",
        "-//spyglass//dtd html ",
        "-//sq//dtd html 2.0 hotmetal + extensions//",
        "-//sun microsystems corp.//dtd hotjava ",
        "-//w3c//dtd html 3.",
        "-//w3c//dtd html 4.0 frameset//",
        "-//w3c//dtd html 4.0 transitional//",
        "-//w3c//dtd html experimental ",
        "-//w3c//dtd w3 html//",
        "-//w3o//dtd w3 html 3.0//",
        "-//webtechs//dtd mozilla html",
    ]
    .iter()
    .any(|prefix| p.starts_with(prefix));

    if is_legacy_quirks {
        QuirksMode::Quirks
    } else {
        QuirksMode::NoQuirks
    }
}

/// Checks a `<meta>` start tag for a charset declaration per WHATWG prescan.
fn sniff_meta_encoding(attrs: &Attrs) -> MetaEncoding {
    let get = |key: &str| {
        attrs
            .iter()
            .find(|(k, _)| k == key)
            .map(|(_, v)| v.as_str())
    };
    let raw = if let Some(charset) = get("charset") {
        Some(charset.to_owned())
    } else if get("http-equiv").is_some_and(|v| v.eq_ignore_ascii_case("content-type")) {
        get("content").and_then(extract_meta_content_charset)
    } else {
        None
    };
    match raw {
        Some(label) => normalize_meta_encoding(&label),
        None => MetaEncoding::Unknown,
    }
}

/// Copies the selected `<option>` children into `<selectedcontent>` once tree
/// construction finishes.
fn update_selected_content(dom: &mut impl DomMut, select: NodeId) -> PeerResult<()> {
    if dom.read_attr(select, "multiple")?.is_some() {
        return Ok(());
    }
    let mut target = 0;
    let mut selected = 0;
    let mut todo = vec![select];
    while let Some(node) = todo.pop() {
        if node != select {
            if dom.get_scalar(node, GetKey::Kind)? != NodeKind::Element as i64 {
                continue;
            }
            match dom.read_name(node)?.as_str() {
                "select" => continue,
                "selectedcontent" => {
                    if target == 0 {
                        target = node;
                    }
                    continue;
                }
                "option" => {
                    if dom.read_attr(node, "selected")?.is_some()
                        || (selected == 0 && dom.read_attr(node, "disabled")?.is_none())
                    {
                        selected = node;
                    }
                    continue;
                }
                _ => {}
            }
        }
        let mut child = dom.get_scalar(node, GetKey::LastChild)?;
        while child != 0 {
            todo.push(child);
            child = dom.get_scalar(child, GetKey::PrevSibling)?;
        }
    }
    if target != 0 && selected != 0 {
        loop {
            let child = dom.get_scalar(target, GetKey::FirstChild)?;
            if child == 0 {
                break;
            }
            dom.remove(child)?;
            dom.free_node(child)?;
        }
        let mut child = dom.get_scalar(selected, GetKey::FirstChild)?;
        while child != 0 {
            let cloned = dom.clone_node(child, true)?;
            insert_or_free(dom, target, cloned, 0)?;
            child = dom.get_scalar(child, GetKey::NextSibling)?;
        }
    }
    Ok(())
}
