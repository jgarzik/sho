//! Editable CSS stylesheets, cascade resolution, `@property` registry, and
//! on-demand cached computed styles over any immutable [`DomRead`] backend.

use std::collections::{BTreeMap, BTreeSet};
use std::sync::Arc;

use sho_gfx::calc::{Calc, Units};

use crate::dom_bridge::{DomError, DomRead, GetKey, Namespace, NodeId, NodeKind, PeerResult};
use crate::properties::{PropertyMeta, lookup_property};
use crate::selector::{Pseudo, Selector, Specificity, unescape_css_string};
use crate::shorthand::{alias, expand, is_color, longhands, physical};
use crate::value::{compute, font_size, is_line_width, is_valid};
use crate::{boundary, hints, media, split_top_level};

/// Maximum byte size of a stylesheet input or edit.
pub const MAX_SHEET_BYTES: usize = 1 << 20;
/// Maximum compiled rules per stylesheet.
const MAX_RULES: usize = 8_192;
/// Maximum rule / at-rule nesting depth.
const MAX_NEST_DEPTH: u8 = 24;
/// Maximum recursion depth for `var()` chains.
const MAX_VAR_DEPTH: usize = 24;
/// Maximum total `var()` expansions per property resolution (prevents billion-laughs DoS).
const MAX_VAR_STEPS: usize = 1_024;
/// Maximum cached computed-style nodes per stylesheet.
const MAX_CACHE_NODES: usize = 4_096;
/// Maximum ancestor chain depth walked during style computation.
const MAX_ANCESTOR_DEPTH: usize = 1_024;
/// Maximum names in one [`PropertySet`].
const MAX_SET_NAMES: usize = 256;
/// Maximum bytes of generated `content` text per pseudo-element.
const MAX_CONTENT_BYTES: usize = 1 << 15;
/// Internal inherited marker: the font size no longer tracks the default size.
/// The space keeps it unreachable from any CSS property name.
const ABSOLUTE_SIZE: &str = "absolute size";
/// Maximum registered custom properties (`@property`) per stylesheet.
pub const MAX_REGISTERED_PROPS: usize = 1_024;

type Values = BTreeMap<String, String>;

/// Cascade origin priority (`UserAgent < User < Author` for normal declarations;
/// inverted for `!important`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord)]
#[repr(u8)]
pub enum Origin {
    UserAgent = 0,
    User = 1,
    #[default]
    Author = 2,
}

impl Origin {
    #[inline]
    pub const fn from_i32(raw: i32) -> Option<Self> {
        match raw {
            0 => Some(Self::UserAgent),
            1 => Some(Self::User),
            2 => Some(Self::Author),
            _ => None,
        }
    }
}

/// Preprocesses CRLF/CR/FF newlines to LF, strips CSS `/* ... */` comments
/// (replacing each comment with a single space to preserve token boundaries
/// like `div/**/p` and `10/**/px`), terminates unescaped strings at newlines,
/// and maps NUL bytes to U+FFFD.
pub(crate) fn clean_css(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    let mut chars = s.chars().peekable();
    let mut quote: Option<char> = None;
    while let Some(raw_c) = chars.next() {
        let c = match raw_c {
            '\r' => {
                if chars.peek() == Some(&'\n') {
                    chars.next();
                }
                '\n'
            }
            '\x0C' => '\n',
            '\0' => '\u{FFFD}',
            other => other,
        };
        if c == '\\' {
            out.push(c);
            if let Some(next_raw) = chars.next() {
                let next = match next_raw {
                    '\r' => {
                        if chars.peek() == Some(&'\n') {
                            chars.next();
                        }
                        '\n'
                    }
                    '\x0C' => '\n',
                    '\0' => '\u{FFFD}',
                    other => other,
                };
                out.push(next);
            }
            continue;
        }
        if let Some(q) = quote {
            if c == q || c == '\n' {
                quote = None;
            }
        } else {
            if c == '/' && chars.peek() == Some(&'*') {
                chars.next();
                while let Some(t) = chars.next() {
                    if t == '*' && chars.peek() == Some(&'/') {
                        chars.next();
                        break;
                    }
                }
                out.push(' ');
                continue;
            }
            if matches!(c, '\'' | '"') {
                quote = Some(c);
            }
        }
        out.push(c);
    }
    out
}

/// Splits `s` on ASCII whitespace only at top-level bracket/paren depth and
/// outside quoted strings (preserves `rgb(1, 2, 3)`, `calc(10px + 5px)`,
/// `var(--a, 1px 2px)` intact).
pub(crate) fn split_whitespace_top_level(s: &str) -> Vec<&str> {
    let mut out = Vec::new();
    let mut stack = Vec::new();
    let mut quote: Option<char> = None;
    let mut escape = false;
    let mut start: Option<usize> = None;

    for (i, c) in s.char_indices() {
        if escape {
            escape = false;
            if start.is_none() {
                start = Some(i);
            }
            continue;
        }
        if c == '\\' {
            escape = true;
            if start.is_none() {
                start = Some(i);
            }
            continue;
        }
        if let Some(q) = quote {
            if c == q {
                quote = None;
            }
            continue;
        }
        if stack.is_empty() && c.is_ascii_whitespace() {
            if let Some(st) = start.take() {
                out.push(&s[st..i]);
            }
            continue;
        }
        if start.is_none() {
            start = Some(i);
        }
        if stack.last() == Some(&c) {
            stack.pop();
            continue;
        }
        match c {
            '(' => stack.push(')'),
            '[' => stack.push(']'),
            '{' => stack.push('}'),
            '"' | '\'' => quote = Some(c),
            _ => {}
        }
    }
    if let Some(st) = start {
        out.push(&s[st..]);
    }
    out
}

/// One declaration: a validated longhand, a custom property, or any property
/// (shorthands included) whose `var()` references are still unresolved.
#[derive(Clone, Debug)]
pub(crate) struct Decl {
    pub key: String,
    pub value: String,
    pub important: bool,
}

/// Extracts top-level declarations from a rule body, skipping nested blocks.
/// Unknown properties and invalid values are dropped and counted in `dropped`.
fn parse_declarations(mut s: &str, dropped: &mut usize) -> Vec<Decl> {
    let mut result = Vec::new();
    while !s.is_empty() {
        let Some(idx) = boundary(s, &[';', '{']) else {
            parse_single_decl(s.trim(), &mut result, dropped);
            break;
        };
        let delim = s.as_bytes()[idx];
        let head = s[..idx].trim();
        s = &s[idx + 1..];
        if delim == b'{' {
            // Skip nested block body completely when collecting declarations.
            let close = boundary(s, &['}']).unwrap_or(s.len());
            s = s.get(close + 1..).unwrap_or("");
            continue;
        }
        parse_single_decl(head, &mut result, dropped);
    }
    result
}

fn parse_single_decl(item: &str, out: &mut Vec<Decl>, dropped: &mut usize) {
    let Some(colon) = boundary(item, &[':']) else {
        return;
    };
    let raw_key = item[..colon].trim();
    if raw_key.is_empty() {
        return;
    }
    let mut value = item[colon + 1..].trim();
    let mut important = false;
    if let Some((before_bang, after_bang)) = value.rsplit_once('!')
        && after_bang.trim().eq_ignore_ascii_case("important")
    {
        important = true;
        value = before_bang.trim();
    }
    let decl = |key: &str, value: &str| Decl {
        key: key.to_owned(),
        value: value.to_owned(),
        important,
    };
    if raw_key.starts_with("--") {
        out.push(decl(raw_key, value));
        return;
    }
    let lower = raw_key.to_ascii_lowercase();
    let key = alias(&lower);
    if value.is_empty() {
        return;
    }
    let known = longhands(key).is_some() || lookup_property(key).is_some();
    if known && value.contains("var(") {
        // Expansion and validation wait until `var()` resolves in `compute_node`.
        out.push(decl(key, value));
    } else if let Some(pairs) = longhand_values(key, value) {
        out.extend(pairs.iter().map(|(k, v)| decl(k, v)));
    } else {
        *dropped += 1;
    }
}

/// Expands `key` into validated longhand pairs, or `None` if any part is invalid.
fn longhand_values<'a>(key: &'a str, value: &str) -> Option<Vec<(&'a str, String)>> {
    let pairs = if longhands(key).is_some() {
        expand(key, value)?
    } else {
        lookup_property(key)?;
        vec![(key, value.to_owned())]
    };
    pairs.iter().all(|(k, v)| is_valid(k, v)).then_some(pairs)
}

/// Splits top-level CSS rules/at-rules into `(header, Option<body>)` where
/// `None` denotes a `;`-terminated statement (e.g. `@layer a, b;`) and
/// `Some(body)` denotes a `{ body }` block.
fn parse_blocks(mut s: &str) -> Vec<(&str, Option<&str>)> {
    let mut out = Vec::new();
    while let Some(idx) = boundary(s, &['{', ';']) {
        let head = s[..idx].trim();
        let ch = s.as_bytes()[idx];
        s = &s[idx + 1..];
        if ch == b';' {
            if !head.is_empty() {
                out.push((head, None));
            }
            continue;
        }
        let end = boundary(s, &['}']).unwrap_or(s.len());
        out.push((head, Some(&s[..end])));
        s = s.get(end + 1..).unwrap_or("");
    }
    out
}

#[derive(Default, Clone)]
struct RuleContext {
    layer: usize,
    layer_prefix: String,
    origin: Origin,
    conditions: Vec<String>,
    scope: Option<Selector>,
    prefix: String,
}

struct CompiledRule {
    selector: Selector,
    decls: Arc<[Decl]>,
    context: RuleContext,
}

/// Registered `@property` metadata.
#[derive(Clone, Debug)]
pub struct RegisteredProperty {
    pub syntax: String,
    pub inherits: bool,
    pub initial: String,
}

struct LayerNode {
    name: String,
    children: Vec<usize>,
}

/// Ordered property names for bulk computed-style reads.
///
/// `layout` needs dozens of values per element; one [`Sheet::styles`] call
/// replaces that many string round trips through [`Sheet::get`].
#[derive(Clone, Debug)]
pub struct PropertySet {
    index: BTreeMap<String, u8>,
}

impl PropertySet {
    /// Builds a set from newline-separated standard longhand names. Position in
    /// the list becomes the record tag.
    pub fn parse(names: &str) -> PeerResult<Self> {
        let mut index = BTreeMap::new();
        for (i, name) in names.lines().enumerate() {
            if i >= MAX_SET_NAMES {
                return Err(DomError::Limit);
            }
            lookup_property(name).ok_or(DomError::Missing)?;
            index.insert(name.to_owned(), i as u8);
        }
        Ok(Self { index })
    }
}

/// Compiled, editable CSS stylesheet with bounded per-node computed-style cache.
pub struct Sheet {
    /// Raw top-level rule source strings (editable via `edit`).
    pub source: Vec<String>,
    rules: Vec<CompiledRule>,
    index: BTreeMap<String, Vec<usize>>,
    layer_nodes: Vec<LayerNode>,
    layer_ranks: Vec<usize>,
    anon_layer_seq: usize,
    /// Whether each rule's conditions hold; empty until the next style query.
    active: Vec<bool>,
    /// Bit `n` is set when some rule styles pseudo-element `n`.
    pseudos: u32,
    cache: BTreeMap<NodeId, Values>,
    revision: u64,
    /// Count of ignored/unsupported at-rules and declarations observed during parse.
    pub unsupported: usize,
    /// Viewport width in CSS pixels for `@media` and `vw` evaluation.
    pub width: u32,
    /// Viewport height in CSS pixels for `@media` and `vh` evaluation.
    pub height: u32,
    /// Container width in CSS pixels for `@container` evaluation.
    pub container: u32,
    /// Adopted peer stylesheets `(origin, rule_sources)`.
    pub adopted: Vec<(Origin, Vec<String>)>,
    /// Registered custom properties (`@property`).
    pub registered: BTreeMap<String, RegisteredProperty>,
    /// Default scoping root handle (`:scope` / `:host`).
    pub scope: NodeId,
}

impl Default for Sheet {
    fn default() -> Self {
        Self {
            source: Vec::new(),
            rules: Vec::new(),
            index: BTreeMap::new(),
            layer_nodes: vec![LayerNode {
                name: String::new(),
                children: Vec::new(),
            }],
            layer_ranks: vec![0],
            anon_layer_seq: 0,
            active: Vec::new(),
            pseudos: 0,
            cache: BTreeMap::new(),
            revision: 0,
            unsupported: 0,
            width: 1024,
            height: 768,
            container: 0,
            adopted: Vec::new(),
            registered: BTreeMap::new(),
            scope: 0,
        }
    }
}

impl Sheet {
    /// Parses CSS source text into a compiled [`Sheet`].
    pub fn parse(input: &str) -> PeerResult<Self> {
        if input.len() > MAX_SHEET_BYTES {
            return Err(DomError::Limit);
        }
        let cleaned = clean_css(input);
        let mut sheet = Self::default();
        for (head, body) in parse_blocks(&cleaned) {
            match body {
                Some(b) => sheet.source.push(format!("{head}{{{b}}}")),
                None => sheet.source.push(format!("{head};")),
            }
        }
        sheet.rebuild()?;
        Ok(sheet)
    }

    /// Clears the computed-style cache. Call after changing `width`, `height`,
    /// `container`, or `scope`.
    pub fn clear_cache(&mut self) {
        self.cache.clear();
        self.active.clear();
    }

    /// Registers a typed custom property (`@property` / `CSS.registerProperty`).
    pub fn register_property(
        &mut self,
        name: &str,
        syntax: &str,
        inherits: bool,
        initial: &str,
    ) -> PeerResult<()> {
        if !name.starts_with("--")
            || name.len() == 2
            || !accepts_syntax(syntax, initial)
            || self.registered.contains_key(name)
        {
            return Err(DomError::Invalid);
        }
        if self.registered.len() >= MAX_REGISTERED_PROPS {
            return Err(DomError::Limit);
        }
        self.registered.insert(
            name.to_owned(),
            RegisteredProperty {
                syntax: syntax.to_owned(),
                inherits,
                initial: initial.to_owned(),
            },
        );
        self.cache.clear();
        Ok(())
    }

    /// Rebuilds the rule index and hierarchical layer order from `source` and `adopted`
    /// in true pre-order document traversal.
    pub fn rebuild(&mut self) -> PeerResult<()> {
        self.clear_cache();
        self.pseudos = 0;
        self.rules.clear();
        self.index.clear();
        self.layer_nodes = vec![LayerNode {
            name: String::new(),
            children: Vec::new(),
        }];
        self.layer_ranks.clear();
        self.anon_layer_seq = 0;
        self.unsupported = 0;

        let adopted_snapshot = self.adopted.clone();
        let source_snapshot = self.source.clone();
        let mut expanded_bytes = 0usize;

        for (origin, rules) in &adopted_snapshot {
            let ctx = RuleContext {
                origin: *origin,
                ..Default::default()
            };
            for src in rules {
                self.rebuild_block(src, &ctx, 0, &mut expanded_bytes)?;
            }
        }
        let author_ctx = RuleContext {
            origin: Origin::Author,
            ..Default::default()
        };
        for src in &source_snapshot {
            self.rebuild_block(src, &author_ctx, 0, &mut expanded_bytes)?;
        }

        // Assign post-order cascade ranks: sub-layers always rank below their parent layer.
        self.layer_ranks = vec![0; self.layer_nodes.len()];
        let mut next_rank = 1usize;
        self.assign_layer_ranks(0, &mut next_rank);
        Ok(())
    }

    fn assign_layer_ranks(&mut self, node_id: usize, next_rank: &mut usize) {
        let children = self.layer_nodes[node_id].children.clone();
        for child in children {
            self.assign_layer_ranks(child, next_rank);
        }
        if node_id != 0 {
            self.layer_ranks[node_id] = *next_rank;
            *next_rank += 1;
        }
    }

    fn rebuild_block(
        &mut self,
        chunk: &str,
        ctx: &RuleContext,
        depth: u8,
        expanded_bytes: &mut usize,
    ) -> PeerResult<()> {
        if depth > MAX_NEST_DEPTH || self.rules.len() >= MAX_RULES {
            return Err(DomError::Limit);
        }
        for (header, body_opt) in parse_blocks(chunk) {
            if header.starts_with('@') {
                let mut next = ctx.clone();
                if let Some(rest) = header.strip_prefix("@layer") {
                    let names = rest.trim();
                    if body_opt.is_none() {
                        // Statement form: `@layer a, b;`
                        for raw_name in names.split(',').map(str::trim).filter(|s| !s.is_empty()) {
                            let full = qualify_layer(&ctx.layer_prefix, raw_name);
                            self.ensure_layer(&full);
                        }
                        continue;
                    }
                    let full = if names.is_empty() {
                        let anon = format!("__anon_{}", self.anon_layer_seq);
                        self.anon_layer_seq += 1;
                        qualify_layer(&ctx.layer_prefix, &anon)
                    } else {
                        qualify_layer(&ctx.layer_prefix, names)
                    };
                    let layer_id = self.ensure_layer(&full);
                    next.layer = layer_id;
                    next.layer_prefix = full;
                } else if let Some(rest) = header.strip_prefix("@scope") {
                    let sel_text = rest
                        .trim()
                        .trim_start_matches('(')
                        .trim_end_matches(')')
                        .trim();
                    let Ok(sel) = Selector::parse(sel_text) else {
                        self.unsupported += 1;
                        continue;
                    };
                    next.scope = Some(sel);
                } else if header.starts_with("@media")
                    || header.starts_with("@supports")
                    || header.starts_with("@container")
                {
                    next.conditions.push(header.to_owned());
                } else {
                    self.unsupported += 1;
                    continue;
                }
                if let Some(body) = body_opt {
                    self.rebuild_block(body, &next, depth + 1, expanded_bytes)?;
                }
                continue;
            }

            let Some(body) = body_opt else {
                continue;
            };
            let decls: Arc<[Decl]> = parse_declarations(body, &mut self.unsupported).into();

            let mut selectors = Vec::new();
            let mut invalid_selector = false;
            for sel_str in split_top_level(header, ',') {
                if sel_str.len().saturating_mul(ctx.prefix.len().max(1)) > MAX_SHEET_BYTES {
                    return Err(DomError::Limit);
                }
                let combined = if ctx.prefix.is_empty() {
                    sel_str.to_owned()
                } else if sel_str.contains('&') {
                    sel_str.replace('&', &ctx.prefix)
                } else {
                    format!("{} {sel_str}", ctx.prefix)
                };
                let Ok(parsed) = Selector::parse(&combined) else {
                    selectors.clear();
                    invalid_selector = true;
                    break;
                };
                if selectors.len() + self.rules.len() >= MAX_RULES {
                    return Err(DomError::Limit);
                }
                selectors.push((combined, parsed));
            }
            if invalid_selector {
                self.unsupported += 1;
                continue;
            }

            let has_nested_block = boundary(body, &['{']).is_some();
            for (combined, selector) in selectors {
                *expanded_bytes = expanded_bytes
                    .saturating_add(body.len())
                    .saturating_add(combined.len());
                if *expanded_bytes > MAX_SHEET_BYTES * 4 {
                    return Err(DomError::Limit);
                }
                let rule_idx = self.rules.len();
                let mut keys = Vec::new();
                selector.index_keys(&mut keys);
                for key in keys {
                    self.index.entry(key).or_default().push(rule_idx);
                }
                if let Some(p) = selector.pseudo() {
                    self.pseudos |= 1 << p as u32;
                }
                self.rules.push(CompiledRule {
                    selector,
                    decls: Arc::clone(&decls),
                    context: ctx.clone(),
                });
                if has_nested_block {
                    let child_ctx = RuleContext {
                        prefix: combined,
                        ..ctx.clone()
                    };
                    self.rebuild_block(body, &child_ctx, depth + 1, expanded_bytes)?;
                }
            }
        }
        Ok(())
    }

    fn ensure_layer(&mut self, qualified_name: &str) -> usize {
        let mut cur = 0usize;
        for seg in qualified_name
            .split('.')
            .map(str::trim)
            .filter(|s| !s.is_empty())
        {
            let existing = self.layer_nodes[cur]
                .children
                .iter()
                .copied()
                .find(|&id| self.layer_nodes[id].name == seg);
            cur = match existing {
                Some(id) => id,
                None => {
                    let id = self.layer_nodes.len();
                    self.layer_nodes.push(LayerNode {
                        name: seg.to_owned(),
                        children: Vec::new(),
                    });
                    self.layer_nodes[cur].children.push(id);
                    id
                }
            };
        }
        cur
    }

    /// Inserts (`text == Some`) or deletes (`text == None`) a top-level CSS rule
    /// atomically (on error, the stylesheet remains unchanged).
    pub fn edit(&mut self, index: usize, text: Option<&str>) -> PeerResult<()> {
        if index > self.source.len() || (text.is_none() && index == self.source.len()) {
            return Err(DomError::Missing);
        }
        let existing_bytes: usize = self.source.iter().map(String::len).sum();
        if text.map_or(0, str::len).saturating_add(existing_bytes) > MAX_SHEET_BYTES {
            return Err(DomError::Limit);
        }
        let mut candidate = Self {
            source: self.source.clone(),
            registered: self.registered.clone(),
            adopted: self.adopted.clone(),
            width: self.width,
            height: self.height,
            container: self.container,
            scope: self.scope,
            ..Default::default()
        };
        if let Some(raw) = text {
            let cleaned = clean_css(raw);
            if parse_blocks(&cleaned).len() != 1 {
                return Err(DomError::Invalid);
            }
            candidate.source.insert(index, cleaned);
        } else {
            candidate.source.remove(index);
        }
        candidate.rebuild()?;
        *self = candidate;
        Ok(())
    }

    fn candidate_rules(
        &self,
        dom: &impl DomRead,
        node: NodeId,
        tag: &str,
    ) -> PeerResult<BTreeSet<usize>> {
        let mut keys = vec!["*".to_owned(), tag.to_owned()];
        if let Some(id) = dom.read_attr(node, "id")? {
            keys.push(format!("#{id}"));
        }
        if let Some(classes) = dom.read_attr(node, "class")? {
            keys.extend(classes.split_ascii_whitespace().map(|c| format!(".{c}")));
        }
        Ok(keys
            .iter()
            .filter_map(|k| self.index.get(k))
            .flatten()
            .copied()
            .collect())
    }

    fn compute_node(
        &self,
        dom: &impl DomRead,
        node: NodeId,
        parent: &Values,
        root_font_size: Option<f64>,
        pseudo: Option<Pseudo>,
    ) -> PeerResult<Values> {
        type CascadeKey = (bool, u8, bool, usize, Specificity, usize);
        let mut matched: Vec<(CascadeKey, &Decl)> = Vec::new();
        let tag = dom.read_name(node)?.to_ascii_lowercase();
        for rule_idx in self.candidate_rules(dom, node, &tag)? {
            let rule = &self.rules[rule_idx];
            if !self.active[rule_idx] || rule.selector.pseudo() != pseudo {
                continue;
            }
            let mut scope = self.scope;
            if let Some(scope_sel) = &rule.context.scope {
                let mut cur = node;
                while cur != 0 {
                    let hit = match scope_sel.matches(dom, cur, 0) {
                        Ok(v) => v,
                        Err(DomError::Limit) => false,
                        Err(e) => return Err(e),
                    };
                    if hit {
                        break;
                    }
                    cur = dom.get_scalar(cur, GetKey::Parent)?;
                }
                if cur == 0 {
                    continue;
                }
                scope = cur;
            }
            let rule_matched = match rule.selector.matches_pseudo(dom, node, scope, pseudo) {
                Ok(v) => v,
                Err(DomError::Limit) => false,
                Err(e) => return Err(e),
            };
            if !rule_matched {
                continue;
            }
            let origin_num = rule.context.origin as u8;
            let raw_layer = if rule.context.layer == 0 {
                usize::MAX
            } else {
                self.layer_ranks
                    .get(rule.context.layer)
                    .copied()
                    .unwrap_or(rule.context.layer)
            };
            for decl in rule.decls.iter() {
                let origin_prio = if decl.important {
                    2 - origin_num
                } else {
                    origin_num
                };
                let layer_prio = if decl.important {
                    usize::MAX - raw_layer
                } else {
                    raw_layer
                };
                matched.push((
                    (
                        decl.important,
                        origin_prio,
                        false,
                        layer_prio,
                        rule.selector.specificity,
                        rule_idx,
                    ),
                    decl,
                ));
            }
        }

        let (mut hint_decls, mut inline_decls) = (Vec::new(), Vec::new());
        if pseudo.is_none() {
            if dom.get_scalar(node, GetKey::Namespace)? != Namespace::None as i64 {
                hint_decls = hints::collect(dom, node, &tag)?;
            }
            if let Some(style) = dom.read_attr(node, "style")? {
                inline_decls = parse_declarations(&clean_css(&style), &mut 0);
            }
        }
        // Hints are author-origin but sort below the first cascade layer.
        for decl in &hint_decls {
            matched.push(((false, 2, false, 0, Specificity::ZERO, 0), decl));
        }
        for decl in &inline_decls {
            let origin_prio = if decl.important { 0 } else { 2 };
            matched.push((
                (decl.important, origin_prio, true, 0, Specificity::ZERO, 0),
                decl,
            ));
        }
        matched.sort_by_key(|item| item.0);

        // Walk high to low so `revert` / `revert-layer` roll back declarations
        // from the same origin or layer.
        let mut skip_origin = BTreeSet::new();
        let mut skip_layer = BTreeSet::new();
        matched.reverse();
        matched.retain(|((important, prio, inline, layer, _, _), decl)| {
            let origin = if *important { 2 - *prio } else { *prio };
            let src = (&decl.key, origin);
            let group = (
                src,
                *inline,
                if *important {
                    usize::MAX - *layer
                } else {
                    *layer
                },
            );
            if skip_origin.contains(&src) || skip_layer.contains(&group) {
                return false;
            }
            if decl.value.eq_ignore_ascii_case("revert") {
                skip_origin.insert(src);
                return false;
            }
            if decl.value.eq_ignore_ascii_case("revert-layer") {
                skip_layer.insert(group);
                return false;
            }
            true
        });
        matched.reverse();

        // Seed inherited values from parent.
        let mut values = Values::new();
        for (k, v) in parent {
            if k.starts_with("--") || lookup_property(k).is_some_and(|meta| meta.inherited) {
                values.insert(k.clone(), v.clone());
            }
        }
        for (name, prop) in &self.registered {
            if !prop.inherits || !values.contains_key(name) {
                values.insert(name.clone(), prop.initial.clone());
            }
        }

        // Pass 1: collect unregistered custom properties in cascade order.
        let mut declared_unreg: BTreeSet<String> = BTreeSet::new();
        for (_, decl) in matched
            .iter()
            .filter(|(_, d)| d.key.starts_with("--") && !self.registered.contains_key(&d.key))
        {
            if decl.value.eq_ignore_ascii_case("initial") {
                values.remove(&decl.key);
                declared_unreg.remove(&decl.key);
            } else if decl.value.eq_ignore_ascii_case("inherit")
                || decl.value.eq_ignore_ascii_case("unset")
            {
                if let Some(pv) = parent.get(&decl.key) {
                    values.insert(decl.key.clone(), pv.clone());
                } else {
                    values.remove(&decl.key);
                }
                declared_unreg.remove(&decl.key);
            } else {
                values.insert(decl.key.clone(), decl.value.clone());
                declared_unreg.insert(decl.key.clone());
            }
        }

        // Resolve `var()` inside newly declared unregistered custom properties on
        // the declaring element so descendants inherit computed custom-property values.
        if !declared_unreg.is_empty() {
            let snapshot = values.clone();
            for key in declared_unreg {
                if let Some(raw) = snapshot.get(&key)
                    && raw.contains("var(")
                {
                    let mut steps = MAX_VAR_STEPS;
                    let mut stack = vec![key.clone()];
                    match resolve_vars(raw, &snapshot, &mut stack, &mut steps) {
                        Some(resolved) => {
                            values.insert(key, resolved);
                        }
                        None => {
                            values.remove(&key);
                        }
                    }
                }
            }
        }

        // Pass 2: apply registered `@property` declarations in cascade order
        // (validating syntax AFTER resolving `var()`, keeping prior winners on invalid).
        for (_, decl) in matched
            .iter()
            .filter(|(_, d)| d.key.starts_with("--") && self.registered.contains_key(&d.key))
        {
            let Some(reg) = self.registered.get(&decl.key) else {
                continue;
            };
            if decl.value.eq_ignore_ascii_case("inherit")
                || (decl.value.eq_ignore_ascii_case("unset") && reg.inherits)
            {
                let inherited = parent.get(&decl.key).unwrap_or(&reg.initial).clone();
                values.insert(decl.key.clone(), inherited);
                continue;
            }
            if decl.value.eq_ignore_ascii_case("initial")
                || decl.value.eq_ignore_ascii_case("unset")
            {
                values.insert(decl.key.clone(), reg.initial.clone());
                continue;
            }
            let mut steps = MAX_VAR_STEPS;
            let resolved = resolve_vars(&decl.value, &values, &mut Vec::new(), &mut steps);
            if let Some(val) = resolved
                && accepts_syntax(&reg.syntax, &val)
            {
                values.insert(decl.key.clone(), val);
            }
        }

        // Apply standard properties in cascade order, expanding shorthands and
        // validating values that had to wait for `var()`.
        let rtl = matched
            .iter()
            .rev()
            .find(|(_, d)| d.key == "direction" && !d.value.eq_ignore_ascii_case("inherit"))
            .map_or(parent.get("direction"), |(_, d)| Some(&d.value))
            .is_some_and(|v| v.eq_ignore_ascii_case("rtl"));
        let mut winners = Values::new();
        for (_, decl) in matched {
            if decl.key.starts_with("--") {
                continue;
            }
            let mut set = |key: &str, value: &str| {
                let key = physical(key, rtl);
                if let Some(meta) = lookup_property(key) {
                    winners.insert(key.to_owned(), resolve_css_wide(key, value, meta, parent));
                }
            };
            if !decl.value.contains("var(") {
                set(&decl.key, &decl.value);
                continue;
            }
            let mut steps = MAX_VAR_STEPS;
            let resolved = resolve_vars(&decl.value, &values, &mut Vec::new(), &mut steps);
            match resolved.and_then(|v| longhand_values(&decl.key, &v)) {
                Some(pairs) => pairs.iter().for_each(|(k, v)| set(k, v)),
                // Invalid at computed-value time: every longhand is `unset`.
                None => match longhands(&decl.key) {
                    Some(names) => names.iter().for_each(|k| set(k, "unset")),
                    None => set(&decl.key, "unset"),
                },
            }
        }

        let parent_size = parse_px(parent.get("font-size")).unwrap_or(16.0);
        let mut units = Units {
            em: parent_size,
            rem: root_font_size.unwrap_or(16.0),
            viewport: (f64::from(self.width), f64::from(self.height)),
        };
        let specified = winners.remove("font-size");
        let family = winners.get("font-family").or(parent.get("font-family"));
        let (size, absolute) = compute_font_size(
            specified.as_deref(),
            is_monospace(family) != is_monospace(parent.get("font-family")),
            is_monospace(family),
            parent.contains_key(ABSOLUTE_SIZE),
            &units,
        );
        values.insert("font-size".to_owned(), Calc::px(size).to_css());
        if absolute {
            values.insert(ABSOLUTE_SIZE.to_owned(), String::new());
        }
        units.em = size;
        units.rem = root_font_size.unwrap_or(size);
        let parent_weight = parent
            .get("font-weight")
            .and_then(|w| w.parse().ok())
            .unwrap_or(400.0);
        for (k, v) in winners {
            let computed = if k == "color" && v.eq_ignore_ascii_case("currentcolor") {
                parent
                    .get("color")
                    .map_or("rgb(0, 0, 0)", String::as_str)
                    .to_owned()
            } else if k == "content" {
                generated_text(dom, node, &v)?
            } else {
                compute(&k, &v, &units, parent_weight)
            };
            values.insert(k, computed);
        }
        Ok(values)
    }

    /// Drops cached styles that DOM mutations since the last query may affect.
    fn sync(&mut self, dom: &impl DomRead) -> PeerResult<()> {
        let revision = dom.revision()?;
        if revision != self.revision {
            let delta_too_large = revision
                .checked_sub(self.revision)
                .is_none_or(|delta| delta > 4096);
            if delta_too_large
                || self
                    .rules
                    .iter()
                    .any(|r| !r.selector.is_local() || r.context.scope.is_some())
            {
                self.cache.clear();
            } else {
                let mut changed = BTreeSet::new();
                for rev in self.revision + 1..=revision {
                    changed.insert(dom.change_at(rev)?);
                }
                if changed.contains(&0) {
                    self.cache.clear();
                } else {
                    self.cache.retain(|&cached_node, _| {
                        let mut cur = cached_node;
                        while cur != 0 {
                            if changed.contains(&cur) {
                                return false;
                            }
                            let Ok(parent) = dom.get_scalar(cur, GetKey::Parent) else {
                                return false;
                            };
                            if dom.get_scalar(cur, GetKey::AssignedSlot) != Ok(0)
                                || dom.get_scalar(cur, GetKey::Kind)
                                    == Ok(NodeKind::ShadowRoot as i64)
                            {
                                return false;
                            }
                            cur = parent;
                        }
                        true
                    });
                }
            }
            self.revision = revision;
        }
        if self.active.len() != self.rules.len() {
            let viewport = media::Env {
                width: f64::from(self.width),
                height: f64::from(self.height),
            };
            let container = media::Env {
                width: f64::from(self.container),
                height: f64::from(self.height),
            };
            // Rules under one at-rule share a header; evaluate each text once.
            let mut known: BTreeMap<&str, bool> = BTreeMap::new();
            self.active = self
                .rules
                .iter()
                .map(|rule| {
                    rule.context.conditions.iter().all(|c| {
                        *known
                            .entry(c)
                            .or_insert_with(|| media::applies(c, viewport, container))
                    })
                })
                .collect();
        }
        Ok(())
    }

    /// Computes (or finds cached) values for `node`, returning them with the
    /// root element's font size.
    fn node_values(&mut self, dom: &impl DomRead, node: NodeId) -> PeerResult<(&Values, f64)> {
        if dom.get_scalar(node, GetKey::Kind)? != NodeKind::Element as i64 {
            return Err(DomError::Invalid);
        }
        self.sync(dom)?;
        // Collect the full flat-tree ancestor chain up to the root element so we
        // can both compute uncached ancestors and resolve `rem` against `:root`.
        let mut chain = Vec::new();
        let mut cur = node;
        while cur != 0 && dom.get_scalar(cur, GetKey::Kind)? == NodeKind::Element as i64 {
            chain.push(cur);
            let slot = dom.get_scalar(cur, GetKey::AssignedSlot)?;
            cur = if slot != 0 {
                slot
            } else {
                dom.get_scalar(cur, GetKey::Parent)?
            };
            if cur != 0 && dom.get_scalar(cur, GetKey::Kind)? == NodeKind::ShadowRoot as i64 {
                cur = dom.get_scalar(cur, GetKey::Host)?;
            }
            if chain.len() > MAX_ANCESTOR_DEPTH {
                return Err(DomError::Limit);
            }
        }

        // Root element is the last entry in `chain`.
        let root_node = *chain.last().ok_or(DomError::Invalid)?;
        let mut root_font_size = self
            .cache
            .get(&root_node)
            .map(|vals| parse_px(vals.get("font-size")).unwrap_or(16.0));

        // Find the lowest already-cached ancestor along `chain`.
        let mut uncached_len = 0usize;
        while uncached_len < chain.len() && !self.cache.contains_key(&chain[uncached_len]) {
            uncached_len += 1;
        }

        if self.cache.len().saturating_add(uncached_len) > MAX_CACHE_NODES {
            self.cache.clear();
            uncached_len = chain.len();
            root_font_size = None;
        }

        let mut parent_vals = if uncached_len < chain.len() {
            self.cache
                .get(&chain[uncached_len])
                .cloned()
                .unwrap_or_default()
        } else {
            Values::new()
        };

        for idx in (0..uncached_len).rev() {
            let elem = chain[idx];
            let is_root = elem == root_node;
            let computed = self.compute_node(
                dom,
                elem,
                &parent_vals,
                if is_root { None } else { root_font_size },
                None,
            )?;
            if is_root {
                root_font_size = Some(parse_px(computed.get("font-size")).unwrap_or(16.0));
            }
            self.cache.insert(elem, computed.clone());
            parent_vals = computed;
        }
        let root_size = root_font_size.unwrap_or(16.0);
        Ok((self.cache.get(&node).ok_or(DomError::Invalid)?, root_size))
    }

    /// Computed value of CSS property `key` on element `node`.
    pub fn get(&mut self, dom: &impl DomRead, node: NodeId, key: &str) -> PeerResult<String> {
        let (values, _) = self.node_values(dom, node)?;
        extract_property_value(values, key)
    }

    /// Computed value of CSS property `key` on a pseudo-element of `node`.
    pub fn get_pseudo(
        &mut self,
        dom: &impl DomRead,
        node: NodeId,
        pseudo: Pseudo,
        key: &str,
    ) -> PeerResult<String> {
        let (parent, root_size) = self.node_values(dom, node)?;
        let parent = parent.clone();
        let generated = self.compute_node(dom, node, &parent, Some(root_size), Some(pseudo))?;
        extract_property_value(&generated, key)
    }

    /// Appends one record per property of `set` whose computed value on `node`
    /// (or on its pseudo-element) differs from the initial value:
    /// `[tag: u8][len: u16 le][value utf-8]`, ordered by property name, so equal
    /// styles produce equal bytes.
    ///
    /// Border and outline widths appear only when the matching line style
    /// paints. Fails with [`DomError::Missing`] when no rule styles the
    /// pseudo-element.
    pub fn styles(
        &mut self,
        dom: &impl DomRead,
        node: NodeId,
        pseudo: Option<Pseudo>,
        set: &PropertySet,
        out: &mut Vec<u8>,
    ) -> PeerResult<()> {
        if let Some(p) = pseudo
            && self.pseudos & (1 << p as u32) == 0
        {
            return Err(DomError::Missing);
        }
        let (values, root_size) = self.node_values(dom, node)?;
        let generated;
        let values = if pseudo.is_some() {
            let parent = values.clone();
            generated = self.compute_node(dom, node, &parent, Some(root_size), pseudo)?;
            &generated
        } else {
            values
        };
        let mut emit = |key: &str, value: &str| {
            if let (Some(&tag), Ok(len)) = (set.index.get(key), u16::try_from(value.len())) {
                out.push(tag);
                out.extend_from_slice(&len.to_le_bytes());
                out.extend_from_slice(value.as_bytes());
            }
        };
        for key in values.keys() {
            let Some(meta) = lookup_property(key).filter(|_| !is_line_width(key)) else {
                continue;
            };
            let value = used_value(values, key, meta);
            let raw_is_initial = values[key] == meta.initial;
            if raw_is_initial || value == meta.initial {
                continue;
            }
            emit(key, value);
            if let Some(side) = key.strip_suffix("-style")
                && key != "text-decoration-style"
                && key != "font-style"
            {
                let width = format!("{side}-width");
                let used = used_value(values, &width, PropertyMeta::line_width());
                if used != "0px" {
                    emit(&width, used);
                }
            }
        }
        Ok(())
    }
}

/// Computed value of `key`, falling back to its initial value and applying the
/// adjustments CSS defines between properties.
fn used_value<'a>(values: &'a Values, key: &str, meta: PropertyMeta) -> &'a str {
    if is_line_width(key) {
        let style = values.get(&key.replace("-width", "-style"));
        if style.is_none_or(|s| s == "none" || s == "hidden") {
            return "0px";
        }
        return values.get(key).map_or("3px", String::as_str);
    }
    let value = values.get(key).map_or(meta.initial, String::as_str);
    if value.eq_ignore_ascii_case("currentcolor") {
        return values.get("color").map_or("rgb(0, 0, 0)", String::as_str);
    }
    value
}

fn is_monospace(family: Option<&String>) -> bool {
    family.is_some_and(|f| f.trim().eq_ignore_ascii_case("monospace"))
}

/// Computes the font size and whether it is independent of the default size.
///
/// Browsers default to 16px, but to 13px when the family is exactly
/// `monospace`, and rescale default-derived sizes when crossing between them.
fn compute_font_size(
    specified: Option<&str>,
    family_changed: bool,
    monospace: bool,
    parent_absolute: bool,
    units: &Units,
) -> (f64, bool) {
    const RATIO: f64 = 13.0 / 16.0;
    let keyword = specified.is_some_and(|s| {
        let s = s.trim().to_ascii_lowercase();
        s.ends_with("small") || s.ends_with("large") || s == "medium"
    });
    let parsed = specified.and_then(|s| font_size(s, units));
    let (size, absolute) = match parsed {
        Some((px, true)) => (px, true),
        Some((px, false)) => (px, parent_absolute && !keyword),
        None => (units.em, parent_absolute),
    };
    let size = if keyword {
        if monospace { size * RATIO } else { size }
    } else if absolute || !family_changed {
        size
    } else if monospace {
        size * RATIO
    } else {
        size / RATIO
    };
    (size, absolute)
}

/// Resolves a `content` list to one quoted string, or keeps `none`/`normal`.
fn generated_text(dom: &impl DomRead, node: NodeId, value: &str) -> PeerResult<String> {
    let v = value.trim();
    if v.eq_ignore_ascii_case("none") || v.eq_ignore_ascii_case("normal") {
        return Ok(v.to_ascii_lowercase());
    }
    let mut text = String::new();
    // Alternative text after `/` is for assistive technology only.
    let visible = split_top_level(v, '/').next().unwrap_or("");
    for token in split_whitespace_top_level(visible) {
        // Repeated `attr()` must not multiply one long attribute without bound.
        if text.len() > MAX_CONTENT_BYTES {
            break;
        }
        let lower = token.to_ascii_lowercase();
        if let Some(inner) = token
            .strip_prefix(['"', '\''])
            .and_then(|t| t.strip_suffix(['"', '\'']))
        {
            text.push_str(&unescape_css_string(inner)?);
        } else if let Some(arg) = lower
            .strip_prefix("attr(")
            .and_then(|t| t.strip_suffix(')'))
        {
            let name = arg.split([',', ' ']).next().unwrap_or("");
            let value = dom.read_attr(node, name)?.unwrap_or_default();
            text.extend(value.chars().take(MAX_CONTENT_BYTES / 4));
        } else if lower == "open-quote" {
            text.push('\u{201C}');
        } else if lower == "close-quote" {
            text.push('\u{201D}');
        }
    }
    let escaped = text.replace('\\', "\\\\").replace('"', "\\\"");
    Ok(format!("\"{escaped}\""))
}

fn qualify_layer(prefix: &str, name: &str) -> String {
    if prefix.is_empty() {
        name.to_owned()
    } else {
        format!("{prefix}.{name}")
    }
}

/// Checks whether `value` satisfies a registered `@property` syntax descriptor.
pub(crate) fn accepts_syntax(syntax: &str, value: &str) -> bool {
    let v = value.trim();
    match syntax {
        "*" => true,
        "<number>" => v.parse::<f64>().is_ok_and(f64::is_finite),
        "<integer>" => v.parse::<i32>().is_ok(),
        "<length>" => {
            v == "0"
                || [
                    "px", "rem", "em", "cm", "mm", "in", "pt", "pc", "ch", "ex", "vw", "vh",
                    "vmin", "vmax",
                ]
                .iter()
                .any(|unit| {
                    v.strip_suffix(unit)
                        .is_some_and(|n| accepts_syntax("<number>", n))
                })
        }
        "<percentage>" => v
            .strip_suffix('%')
            .is_some_and(|n| accepts_syntax("<number>", n)),
        "<color>" => is_color(v),
        _ => false,
    }
}

fn resolve_css_wide(key: &str, resolved: &str, meta: PropertyMeta, parent: &Values) -> String {
    let lower = resolved.to_ascii_lowercase();
    match lower.as_str() {
        "initial" => meta.initial.to_owned(),
        "inherit" => parent
            .get(key)
            .map_or(meta.initial, String::as_str)
            .to_owned(),
        "unset" | "revert" | "revert-layer" => {
            if meta.inherited {
                parent
                    .get(key)
                    .map_or(meta.initial, String::as_str)
                    .to_owned()
            } else {
                meta.initial.to_owned()
            }
        }
        _ => resolved.to_owned(),
    }
}

/// Resolves `var(--name[, fallback])` references with cycle detection, depth
/// limit, output size limit, and a shared step budget to defeat billion-laughs
/// custom-property amplification.
fn resolve_vars(
    value: &str,
    vars: &Values,
    stack: &mut Vec<String>,
    steps: &mut usize,
) -> Option<String> {
    if stack.len() > MAX_VAR_DEPTH {
        return None;
    }
    let mut tail = value;
    let mut out = String::new();
    while let Some((before, after)) = tail.split_once("var(") {
        if *steps == 0 {
            return None;
        }
        *steps -= 1;
        out.push_str(before);
        let close = boundary(after, &[')'])?;
        let arg = &after[..close];
        tail = &after[close + 1..];
        let (raw_key, fallback) = match boundary(arg, &[',']) {
            Some(comma) => (&arg[..comma], Some(arg[comma + 1..].trim())),
            None => (arg, None),
        };
        let key = raw_key.trim().to_owned();
        if stack.contains(&key) {
            return None;
        }
        let resolved = if let Some(raw_val) = vars.get(&key) {
            stack.push(key);
            let res = resolve_vars(raw_val, vars, stack, steps);
            stack.pop();
            res.or_else(|| fallback.and_then(|s| resolve_vars(s, vars, stack, steps)))
        } else {
            fallback.and_then(|s| resolve_vars(s, vars, stack, steps))
        };
        out.push_str(&resolved?);
        if out.len() > MAX_SHEET_BYTES {
            return None;
        }
    }
    out.push_str(tail);
    Some(out)
}

#[inline]
fn parse_px(v: Option<&String>) -> Option<f64> {
    v?.strip_suffix("px")?
        .parse::<f64>()
        .ok()
        .filter(|n| n.is_finite())
}

fn extract_property_value(values: &Values, key: &str) -> PeerResult<String> {
    if key.starts_with("--") {
        let raw = values.get(key).ok_or(DomError::Missing)?;
        let mut steps = MAX_VAR_STEPS;
        return resolve_vars(raw, values, &mut Vec::new(), &mut steps).ok_or(DomError::Missing);
    }
    let rtl = values.get("direction").is_some_and(|d| d == "rtl");
    let key = physical(alias(key), rtl);
    let meta = lookup_property(key).ok_or(DomError::Missing)?;
    Ok(used_value(values, key, meta).to_owned())
}
