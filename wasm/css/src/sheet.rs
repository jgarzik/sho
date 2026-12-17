//! Editable CSS stylesheets, cascade resolution, `@property` registry, and
//! on-demand cached computed styles over any immutable [`DomRead`] backend.

use std::collections::{BTreeMap, BTreeSet};

use crate::dom_bridge::{DomError, DomRead, GetKey, NodeId, NodeKind, PeerResult};
use crate::properties::lookup_property;
use crate::selector::{Selector, Specificity};
use crate::{boundary, split_top_level};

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

#[derive(Clone, Debug)]
struct Decl {
    key: String,
    value: String,
    important: bool,
}

/// Extracts top-level declarations from a rule body, cleanly skipping nested
/// `{ ... }` rule blocks and at-rule blocks.
fn parse_declarations(mut s: &str) -> Vec<Decl> {
    let mut result = Vec::new();
    while !s.is_empty() {
        let Some(idx) = boundary(s, &[';', '{']) else {
            parse_single_decl(s.trim(), &mut result);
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
        parse_single_decl(head, &mut result);
    }
    result
}

#[inline]
fn is_box_shorthand(key: &str) -> bool {
    matches!(
        key,
        "margin" | "padding" | "inset" | "border-width" | "border-color" | "border-style"
    )
}

fn expand_box_shorthand(key: &str, value: &str) -> Option<[(String, String); 4]> {
    let parts = split_whitespace_top_level(value);
    let indices = match parts.len() {
        1 => [0, 0, 0, 0],
        2 => [0, 1, 0, 1],
        3 => [0, 1, 2, 1],
        4 => [0, 1, 2, 3],
        _ => return None,
    };
    let sides = ["top", "right", "bottom", "left"];
    Some(std::array::from_fn(|i| {
        let side = sides[i];
        let prop_name = if let Some(suffix) = key.strip_prefix("border-") {
            format!("border-{side}-{suffix}")
        } else if key == "inset" {
            side.to_owned()
        } else {
            format!("{key}-{side}")
        };
        (prop_name, parts[indices[i]].to_owned())
    }))
}

fn parse_single_decl(item: &str, out: &mut Vec<Decl>) {
    let Some(colon) = boundary(item, &[':']) else {
        return;
    };
    let (raw_k, raw_v) = (&item[..colon], &item[colon + 1..]);
    let mut key = raw_k.trim().to_owned();
    if key.is_empty() {
        return;
    }
    if !key.starts_with("--") {
        key.make_ascii_lowercase();
    }
    let mut value = raw_v.trim();
    let mut important = false;
    if let Some((before_bang, after_bang)) = value.rsplit_once('!')
        && after_bang.trim().eq_ignore_ascii_case("important")
    {
        important = true;
        value = before_bang.trim();
    }
    if value.is_empty() && !key.starts_with("--") {
        return;
    }

    if is_box_shorthand(&key) {
        if value.contains("var(") {
            // Defer shorthand expansion until `var()` is resolved in `compute_node`.
            out.push(Decl {
                key,
                value: value.to_owned(),
                important,
            });
        } else if let Some(expanded) = expand_box_shorthand(&key, value) {
            for (prop_name, side_val) in expanded {
                out.push(Decl {
                    key: prop_name,
                    value: side_val,
                    important,
                });
            }
        }
    } else {
        out.push(Decl {
            key,
            value: value.to_owned(),
            important,
        });
    }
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
    decls: Vec<Decl>,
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

/// Compiled, editable CSS stylesheet with bounded per-node computed-style cache.
pub struct Sheet {
    /// Raw top-level rule source strings (editable via `edit`).
    pub source: Vec<String>,
    rules: Vec<CompiledRule>,
    index: BTreeMap<String, Vec<usize>>,
    layer_nodes: Vec<LayerNode>,
    layer_ranks: Vec<usize>,
    anon_layer_seq: usize,
    cache: BTreeMap<NodeId, Values>,
    revision: u64,
    /// Count of ignored/unsupported at-rules and declarations observed during parse.
    pub unsupported: usize,
    /// Viewport width in CSS pixels for `@media` and `vw` evaluation.
    pub width: u32,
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
            cache: BTreeMap::new(),
            revision: 0,
            unsupported: 0,
            width: 1024,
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

    /// Clears the computed-style cache.
    pub fn clear_cache(&mut self) {
        self.cache.clear();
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
        self.cache.clear();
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
            let mut decls = parse_declarations(body);
            decls.retain(|d| {
                let supported = d.key.starts_with("--")
                    || is_box_shorthand(&d.key)
                    || lookup_property(&d.key).is_some();
                if !supported {
                    self.unsupported += 1;
                }
                supported
            });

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
                self.index
                    .entry(selector.index_key())
                    .or_default()
                    .push(rule_idx);
                self.rules.push(CompiledRule {
                    selector,
                    decls: decls.clone(),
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

    fn candidate_rules(&self, dom: &impl DomRead, node: NodeId) -> PeerResult<BTreeSet<usize>> {
        let mut keys = vec!["*".to_owned(), dom.read_name(node)?.to_ascii_lowercase()];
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
    ) -> PeerResult<Values> {
        type CascadeKey = (bool, u8, bool, usize, Specificity, usize);
        let mut matched: Vec<(CascadeKey, &Decl)> = Vec::new();
        for rule_idx in self.candidate_rules(dom, node)? {
            let rule = &self.rules[rule_idx];
            if !rule
                .context
                .conditions
                .iter()
                .all(|cond| eval_condition(cond, self.width, self.container))
            {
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
            let rule_matched = match rule.selector.matches(dom, node, scope) {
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
            for decl in &rule.decls {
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

        let inline_decls = parse_declarations(&clean_css(
            &dom.read_attr(node, "style")?.unwrap_or_default(),
        ));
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
            is_valid_value(&decl.key, &decl.value)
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

        // Apply standard properties (and deferred `var()` box shorthands) in cascade order.
        let mut winners = Values::new();
        for (_, decl) in matched {
            if decl.key.starts_with("--") {
                continue;
            }
            if is_box_shorthand(&decl.key) {
                let mut steps = MAX_VAR_STEPS;
                let Some(resolved) =
                    resolve_vars(&decl.value, &values, &mut Vec::new(), &mut steps)
                else {
                    continue;
                };
                if let Some(expanded) = expand_box_shorthand(&decl.key, &resolved) {
                    for (side_key, side_val) in expanded {
                        let Some(meta) = lookup_property(&side_key) else {
                            continue;
                        };
                        let chosen = resolve_css_wide(&side_key, &side_val, meta, parent);
                        winners.insert(side_key, chosen);
                    }
                }
                continue;
            }
            let Some(meta) = lookup_property(&decl.key) else {
                continue;
            };
            let mut steps = MAX_VAR_STEPS;
            let resolved = resolve_vars(&decl.value, &values, &mut Vec::new(), &mut steps)
                .unwrap_or_else(|| "unset".to_owned());
            let chosen = resolve_css_wide(&decl.key, &resolved, meta, parent);
            winners.insert(decl.key.clone(), chosen);
        }

        let parent_size = parse_px(parent.get("font-size")).unwrap_or(16.0);
        let root_em_for_font = root_font_size.unwrap_or(16.0);
        if let Some(v) = winners.remove("font-size") {
            values.insert(
                "font-size".to_owned(),
                compute_value("font-size", &v, parent_size, root_em_for_font, self.width),
            );
        }
        let own_size = parse_px(values.get("font-size")).unwrap_or(16.0);
        let rem_size = root_font_size.unwrap_or(own_size);
        for (k, v) in winners {
            if k == "color" && v.eq_ignore_ascii_case("currentcolor") {
                let inherited_color = parent
                    .get("color")
                    .map_or("rgb(0, 0, 0)", String::as_str)
                    .to_owned();
                values.insert(k, inherited_color);
            } else {
                values.insert(
                    k.clone(),
                    compute_value(&k, &v, own_size, rem_size, self.width),
                );
            }
        }
        Ok(values)
    }

    /// Computes or retrieves the cached computed value of CSS property `key`
    /// on element `node` from `dom`.
    pub fn get(&mut self, dom: &impl DomRead, node: NodeId, key: &str) -> PeerResult<String> {
        if dom.get_scalar(node, GetKey::Kind)? != NodeKind::Element as i64 {
            return Err(DomError::Invalid);
        }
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
            )?;
            if is_root {
                root_font_size = Some(parse_px(computed.get("font-size")).unwrap_or(16.0));
            }
            self.cache.insert(elem, computed.clone());
            parent_vals = computed;
        }

        let final_vals = self.cache.get(&node).unwrap_or(&parent_vals);
        if key.starts_with("--") {
            let raw = final_vals.get(key).ok_or(DomError::Missing)?;
            let mut steps = MAX_VAR_STEPS;
            return resolve_vars(raw, final_vals, &mut Vec::new(), &mut steps)
                .ok_or(DomError::Missing);
        }
        let meta = lookup_property(key).ok_or(DomError::Missing)?;
        let val = final_vals.get(key).map_or(meta.initial, String::as_str);
        if val.eq_ignore_ascii_case("currentcolor") {
            Ok(final_vals
                .get("color")
                .map_or("rgb(0, 0, 0)", String::as_str)
                .to_owned())
        } else {
            Ok(val.to_owned())
        }
    }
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
        "<color>" => {
            v.strip_prefix('#').is_some_and(|hex| {
                matches!(hex.len(), 3 | 4 | 6 | 8) && hex.bytes().all(|c| c.is_ascii_hexdigit())
            }) || named_color_hex(&v.to_ascii_lowercase()).is_some()
                || v.eq_ignore_ascii_case("transparent")
                || v.eq_ignore_ascii_case("currentcolor")
                || ((v.starts_with("rgb(") || v.starts_with("rgba(")) && v.ends_with(')'))
        }
        _ => false,
    }
}

fn is_valid_value(key: &str, value: &str) -> bool {
    let v = value.trim();
    if v.eq_ignore_ascii_case("inherit")
        || v.eq_ignore_ascii_case("initial")
        || v.eq_ignore_ascii_case("unset")
        || v.contains("var(")
        || v.starts_with("calc(")
    {
        return true;
    }
    match key {
        "opacity" => accepts_syntax("<number>", v) || accepts_syntax("<percentage>", v),
        "position" => matches!(
            v.to_ascii_lowercase().as_str(),
            "static" | "relative" | "absolute" | "fixed" | "sticky"
        ),
        "width" | "height" | "min-width" | "min-height" | "max-width" | "max-height" => {
            matches!(
                v.to_ascii_lowercase().as_str(),
                "auto" | "none" | "max-content" | "min-content" | "fit-content" | "stretch"
            ) || (!v.starts_with('-')
                && (accepts_syntax("<length>", v) || accepts_syntax("<percentage>", v)))
        }
        _ => true,
    }
}

fn resolve_css_wide(
    key: &str,
    resolved: &str,
    meta: crate::properties::PropertyMeta,
    parent: &Values,
) -> String {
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

fn eval_condition(header: &str, width: u32, container: u32) -> bool {
    if let Some(rest) = header.strip_prefix("@supports") {
        return eval_supports_expr(rest.trim());
    }
    if let Some(rest) = header.strip_prefix("@container") {
        return eval_media_or_container_list(rest.trim(), container, false);
    }
    if let Some(rest) = header.strip_prefix("@media") {
        return eval_media_or_container_list(rest.trim(), width, true);
    }
    false
}

fn strip_leading_keyword<'a>(s: &'a str, kw: &str) -> Option<&'a str> {
    let head = s.get(..kw.len())?;
    if !head.eq_ignore_ascii_case(kw) {
        return None;
    }
    let tail = &s[kw.len()..];
    if tail.is_empty() || tail.starts_with(|c: char| c.is_ascii_whitespace() || c == '(') {
        Some(tail.trim_start())
    } else {
        None
    }
}

fn split_top_level_or(s: &str) -> Vec<&str> {
    let mut parts = Vec::new();
    let mut depth = 0usize;
    let mut quote: Option<char> = None;
    let mut start = 0usize;
    let bytes = s.as_bytes();
    let mut i = 0usize;
    while i < bytes.len() {
        let b = bytes[i];
        if let Some(q) = quote {
            if b == b'\\' && i + 1 < bytes.len() {
                i += 2;
                continue;
            }
            if b == q as u8 {
                quote = None;
            }
            i += 1;
            continue;
        }
        match b {
            b'"' | b'\'' => quote = Some(b as char),
            b'(' => depth += 1,
            b')' => depth = depth.saturating_sub(1),
            _ if depth == 0
                && i + 4 <= bytes.len()
                && b.is_ascii_whitespace()
                && bytes[i + 1].eq_ignore_ascii_case(&b'o')
                && bytes[i + 2].eq_ignore_ascii_case(&b'r')
                && (bytes[i + 3].is_ascii_whitespace() || bytes[i + 3] == b'(') =>
            {
                parts.push(s[start..i].trim());
                start = if bytes[i + 3] == b'(' { i + 3 } else { i + 4 };
                i = start;
                continue;
            }
            _ => {}
        }
        i += 1;
    }
    parts.push(s[start..].trim());
    parts
}

fn eval_supports_expr(expr: &str) -> bool {
    split_top_level_or(expr).into_iter().any(|branch| {
        let (neg, inner_expr) = match strip_leading_keyword(branch, "not") {
            Some(rest) => (true, rest),
            None => (false, branch),
        };
        let inner = inner_expr
            .trim_start_matches('(')
            .trim_end_matches(')')
            .trim();
        let ok = inner.split_once(':').is_some_and(|(k, v)| {
            let prop = k.trim().to_ascii_lowercase();
            let val = v.trim();
            !val.is_empty() && lookup_property(&prop).is_some() && is_valid_value(&prop, val)
        });
        ok != neg
    })
}

fn eval_media_or_container_list(rest: &str, target_width: u32, is_media: bool) -> bool {
    if rest.is_empty() {
        return true;
    }
    split_top_level(rest, ',')
        .any(|query| eval_single_media_query(query.trim(), target_width, is_media))
}

fn eval_single_media_query(query: &str, target_width: u32, is_media: bool) -> bool {
    if query.is_empty() {
        return false;
    }
    let (negated, mut expr) = if let Some(r) = strip_leading_keyword(query, "not") {
        (true, r)
    } else if let Some(r) = strip_leading_keyword(query, "only") {
        (false, r)
    } else {
        (false, query)
    };

    if is_media && !expr.starts_with('(') {
        let first_word = expr
            .split(|c: char| c.is_ascii_whitespace() || c == '(')
            .next()
            .unwrap_or("");
        if first_word.eq_ignore_ascii_case("print") {
            return negated;
        }
        if first_word.eq_ignore_ascii_case("screen") || first_word.eq_ignore_ascii_case("all") {
            expr = expr[first_word.len()..].trim_start();
            if let Some(after_and) = strip_leading_keyword(expr, "and") {
                expr = after_and;
            }
        } else if !first_word.is_empty() {
            // Unknown media type (e.g. `speech`).
            return negated;
        }
    }

    if expr.is_empty() {
        return !negated;
    }

    let matched = split_top_level_or(expr).into_iter().any(|branch| {
        let (branch_neg, branch_expr) = match strip_leading_keyword(branch, "not") {
            Some(r) => (true, r),
            None => (false, branch),
        };
        let clauses: Vec<&str> = branch_expr.split('(').skip(1).collect();
        if clauses.is_empty() {
            return false;
        }
        let all_ok = clauses.into_iter().all(|clause| {
            let clause = clause.split(')').next().unwrap_or(clause);
            let Some((k, val)) = clause.split_once(':') else {
                return false;
            };
            let Some((num, _)) = val.split_once("px") else {
                return false;
            };
            let Ok(px_val) = num.trim().parse::<u32>() else {
                return false;
            };
            match k.trim().to_ascii_lowercase().as_str() {
                "min-width" => target_width >= px_val,
                "max-width" => target_width <= px_val,
                "width" => target_width == px_val,
                _ => false,
            }
        });
        all_ok != branch_neg
    });
    matched != negated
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

fn named_color_hex(lower: &str) -> Option<&'static str> {
    Some(match lower {
        "aqua" | "cyan" => "00ffff",
        "black" => "000000",
        "blue" => "0000ff",
        "fuchsia" | "magenta" => "ff00ff",
        "gray" | "grey" => "808080",
        "green" => "008000",
        "lime" => "00ff00",
        "maroon" => "800000",
        "navy" => "000080",
        "olive" => "808000",
        "orange" => "ffa500",
        "purple" => "800080",
        "rebeccapurple" => "663399",
        "red" => "ff0000",
        "silver" => "c0c0c0",
        "teal" => "008080",
        "white" => "ffffff",
        "yellow" => "ffff00",
        _ => return None,
    })
}

fn compute_color(raw: &str) -> Option<String> {
    let lower = raw.to_ascii_lowercase();
    if lower == "transparent" {
        return Some("rgba(0, 0, 0, 0)".to_owned());
    }
    let hex = named_color_hex(&lower).or_else(|| lower.strip_prefix('#'))?;
    if !hex.bytes().all(|c| c.is_ascii_hexdigit()) {
        return None;
    }
    match hex.len() {
        3 => {
            let expanded: String = hex.chars().flat_map(|c| [c, c]).collect();
            let n = u32::from_str_radix(&expanded, 16).ok()?;
            Some(format!(
                "rgb({}, {}, {})",
                n >> 16,
                (n >> 8) & 0xFF,
                n & 0xFF
            ))
        }
        6 => {
            let n = u32::from_str_radix(hex, 16).ok()?;
            Some(format!(
                "rgb({}, {}, {})",
                n >> 16,
                (n >> 8) & 0xFF,
                n & 0xFF
            ))
        }
        4 => {
            let expanded: String = hex.chars().flat_map(|c| [c, c]).collect();
            let n = u32::from_str_radix(&expanded, 16).ok()?;
            let a = (n & 0xFF) as f64 / 255.0;
            Some(format!(
                "rgba({}, {}, {}, {})",
                (n >> 24) & 0xFF,
                (n >> 16) & 0xFF,
                (n >> 8) & 0xFF,
                a
            ))
        }
        8 => {
            let n = u32::from_str_radix(hex, 16).ok()?;
            let a = (n & 0xFF) as f64 / 255.0;
            Some(format!(
                "rgba({}, {}, {}, {})",
                (n >> 24) & 0xFF,
                (n >> 16) & 0xFF,
                (n >> 8) & 0xFF,
                a
            ))
        }
        _ => None,
    }
}

fn compute_value(key: &str, value: &str, em: f64, rem: f64, width: u32) -> String {
    if key.ends_with("color")
        && let Some(rgb) = compute_color(value)
    {
        return rgb;
    }
    for (unit, factor) in [
        ("rem", rem),
        ("em", em),
        ("in", 96.0),
        ("cm", 96.0 / 2.54),
        ("mm", 96.0 / 25.4),
        ("pt", 96.0 / 72.0),
        ("pc", 16.0),
        ("vw", f64::from(width) / 100.0),
        ("px", 1.0),
    ] {
        if let Some(n) = value.strip_suffix(unit).and_then(|s| s.parse::<f64>().ok())
            && n.is_finite()
        {
            return format!("{}px", n * factor);
        }
    }
    if key == "font-size"
        && let Some(n) = value.strip_suffix('%').and_then(|s| s.parse::<f64>().ok())
        && n.is_finite()
    {
        return format!("{}px", n * em / 100.0);
    }
    if key == "opacity" {
        if let Some(n) = value.strip_suffix('%').and_then(|s| s.parse::<f64>().ok())
            && n.is_finite()
        {
            return (n / 100.0).clamp(0.0, 1.0).to_string();
        }
        if let Ok(n) = value.parse::<f64>()
            && n.is_finite()
        {
            return n.clamp(0.0, 1.0).to_string();
        }
    }
    value.to_owned()
}
