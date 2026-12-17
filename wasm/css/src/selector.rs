//! CSS Selectors Level 4 parser and right-to-left matcher.
//!
//! Selectors store compound parts left-to-right and evaluate right-to-left
//! against any immutable [`DomRead`] backend, threading a single shared work
//! budget across `:has()`, `:is()`, `:where()`, and `:not()` sub-evaluations.

use crate::dom_bridge::{
    DomError, DomRead, GetKey, Namespace, NodeId, NodeKind, PeerResult, state_bits,
};
use crate::{boundary, split_top_level};

/// Maximum nesting depth for functional pseudo-classes (`:is`, `:not`, `:has`).
const MAX_SELECTOR_DEPTH: u8 = 16;
/// Maximum byte length of a single selector string.
const MAX_SELECTOR_LEN: usize = 8_192;
/// Maximum compound selector segments in one complex selector.
const MAX_COMPOUND_PARTS: usize = 128;
/// Shared evaluation work budget across an entire selector match (including `:has()`).
const MAX_MATCH_BUDGET: usize = 100_000;

/// CSS selector specificity tuple `(ids, classes_attrs_pseudos, types_pseudo_elements)`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord)]
pub struct Specificity(pub u16, pub u16, pub u16);

impl Specificity {
    pub const ZERO: Self = Self(0, 0, 0);
    pub const ID: Self = Self(1, 0, 0);
    pub const CLASS: Self = Self(0, 1, 0);
    pub const TYPE: Self = Self(0, 0, 1);

    /// Saturating component-wise addition (prevents class overflow into ID column).
    #[inline]
    pub const fn saturating_add(self, rhs: Self) -> Self {
        Self(
            self.0.saturating_add(rhs.0),
            self.1.saturating_add(rhs.1),
            self.2.saturating_add(rhs.2),
        )
    }

    #[inline]
    pub const fn saturating_sub_class(self) -> Self {
        Self(self.0, self.1.saturating_sub(1), self.2)
    }
}

/// Combinator relating a compound selector to the compound on its left.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Combinator {
    Descendant,
    Child,
    NextSibling,
    SubsequentSibling,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum AttrOp {
    Exists,
    Exact,
    WhitespaceWord,
    HyphenPrefix,
    Prefix,
    Suffix,
    Substring,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum ListKind {
    Not,
    Is,
    Where,
    Has,
}

#[derive(Clone, Debug)]
enum SimpleTest {
    Type(String),
    Id(String),
    Class(String),
    Attr {
        key: String,
        op: AttrOp,
        value: String,
        case_insensitive: bool,
    },
    Pseudo {
        name: String,
        arg: String,
    },
    PseudoElement,
    List {
        kind: ListKind,
        selectors: Vec<Selector>,
    },
}

/// Parsed complex CSS selector.
#[derive(Clone, Debug)]
pub struct Selector {
    parts: Vec<(Combinator, Vec<SimpleTest>)>,
    /// Computed specificity `(ids, classes, types)`.
    pub specificity: Specificity,
}

fn parse_ident(s: &mut &str) -> PeerResult<String> {
    let mut value = String::new();
    while let Some(c) = s.chars().next() {
        if c == '\\' {
            *s = &s[1..];
            let hex_len = s.bytes().take(6).take_while(u8::is_ascii_hexdigit).count();
            if hex_len > 0 {
                let code = u32::from_str_radix(&s[..hex_len], 16).map_err(|_| DomError::Invalid)?;
                value.push(char::from_u32(code).unwrap_or('\u{FFFD}'));
                *s = &s[hex_len..];
                if let Some(ws) = s.chars().next().filter(|c| c.is_whitespace()) {
                    *s = &s[ws.len_utf8()..];
                }
            } else {
                let escaped = s.chars().next().ok_or(DomError::Invalid)?;
                value.push(escaped);
                *s = &s[escaped.len_utf8()..];
            }
        } else if c.is_alphanumeric() || matches!(c, '-' | '_') || !c.is_ascii() {
            value.push(c);
            *s = &s[c.len_utf8()..];
        } else {
            break;
        }
    }
    if value.is_empty() {
        Err(DomError::Invalid)
    } else {
        Ok(value)
    }
}

/// Unescapes CSS backslash escapes inside a quoted attribute value.
fn unescape_css_string(mut s: &str) -> PeerResult<String> {
    if !s.contains('\\') {
        return Ok(s.to_owned());
    }
    let mut out = String::with_capacity(s.len());
    while let Some(c) = s.chars().next() {
        if c == '\\' {
            s = &s[1..];
            if s.is_empty() {
                return Err(DomError::Invalid);
            }
            if s.starts_with('\n') {
                s = &s[1..];
                continue;
            }
            let hex_len = s.bytes().take(6).take_while(u8::is_ascii_hexdigit).count();
            if hex_len > 0 {
                let code = u32::from_str_radix(&s[..hex_len], 16).map_err(|_| DomError::Invalid)?;
                out.push(char::from_u32(code).unwrap_or('\u{FFFD}'));
                s = &s[hex_len..];
                if let Some(ws) = s.chars().next().filter(|c| c.is_whitespace()) {
                    s = &s[ws.len_utf8()..];
                }
            } else {
                let escaped = s.chars().next().ok_or(DomError::Invalid)?;
                out.push(escaped);
                s = &s[escaped.len_utf8()..];
            }
        } else {
            out.push(c);
            s = &s[c.len_utf8()..];
        }
    }
    Ok(out)
}

fn take_group<'a>(s: &mut &'a str, close: char) -> PeerResult<&'a str> {
    let end = boundary(s, &[close]).ok_or(DomError::Invalid)?;
    let inner = &s[..end];
    *s = &s[end + 1..];
    Ok(inner.trim())
}

impl Selector {
    /// Parses a single complex CSS selector string.
    pub fn parse(input: &str) -> PeerResult<Self> {
        Self::parse_at(input, 0)
    }

    fn parse_at(input: &str, depth: u8) -> PeerResult<Self> {
        if depth > MAX_SELECTOR_DEPTH || input.len() > MAX_SELECTOR_LEN {
            return Err(DomError::Limit);
        }
        let mut s = input.trim();
        let mut parts = Vec::new();
        let mut specificity = Specificity::ZERO;
        let mut combinator = Combinator::Descendant;

        while !s.is_empty() {
            let mut tests = Vec::new();
            while !s.is_empty()
                && !s.starts_with(|c: char| c.is_whitespace() || matches!(c, '>' | '+' | '~'))
            {
                let c = s.chars().next().ok_or(DomError::Invalid)?;
                if matches!(c, '*' | '#' | '.' | '[' | ':') {
                    s = &s[1..];
                }
                let (test, score) = match c {
                    '*' => (SimpleTest::Type("*".to_owned()), Specificity::ZERO),
                    '#' => (SimpleTest::Id(parse_ident(&mut s)?), Specificity::ID),
                    '.' => (SimpleTest::Class(parse_ident(&mut s)?), Specificity::CLASS),
                    '[' => parse_attr_selector(&mut s)?,
                    ':' => parse_pseudo_selector(&mut s, depth)?,
                    _ if tests.is_empty() => {
                        (SimpleTest::Type(parse_ident(&mut s)?), Specificity::TYPE)
                    }
                    _ => return Err(DomError::Invalid),
                };
                specificity = specificity.saturating_add(score);
                tests.push(test);
            }
            if tests.is_empty() || parts.len() >= MAX_COMPOUND_PARTS {
                return Err(DomError::Invalid);
            }
            parts.push((combinator, tests));
            s = s.trim_start();
            combinator = Combinator::Descendant;
            if let Some(first) = s.as_bytes().first().copied()
                && matches!(first, b'>' | b'+' | b'~')
            {
                combinator = match first {
                    b'>' => Combinator::Child,
                    b'+' => Combinator::NextSibling,
                    _ => Combinator::SubsequentSibling,
                };
                s = s[1..].trim_start();
                if s.is_empty() {
                    return Err(DomError::Invalid);
                }
            }
        }
        if parts.is_empty() {
            Err(DomError::Invalid)
        } else {
            Ok(Self { parts, specificity })
        }
    }

    /// Returns `true` if matching depends only on the element itself (no
    /// ancestor/sibling combinators or relational pseudo-classes).
    pub fn is_local(&self) -> bool {
        self.parts.len() == 1
            && self.parts[0].1.iter().all(|t| {
                !matches!(
                    t,
                    SimpleTest::Pseudo { .. } | SimpleTest::PseudoElement | SimpleTest::List { .. }
                )
            })
    }

    /// Returns the rightmost index bucket key (`#id`, `.class`, `tag`, or `*`).
    pub fn index_key(&self) -> String {
        let Some((_, tests)) = self.parts.last() else {
            return "*".to_owned();
        };
        for test in tests {
            match test {
                SimpleTest::Id(id) => return format!("#{id}"),
                SimpleTest::Class(class) => return format!(".{class}"),
                _ => {}
            }
        }
        if let Some(SimpleTest::Type(tag)) = tests.first() {
            tag.to_ascii_lowercase()
        } else {
            "*".to_owned()
        }
    }

    /// Evaluates whether `node` matches this selector relative to `scope`.
    pub fn matches(&self, dom: &impl DomRead, node: NodeId, scope: NodeId) -> PeerResult<bool> {
        let mut budget = MAX_MATCH_BUDGET;
        self.matches_with_budget(dom, node, scope, &mut budget)
    }

    fn matches_with_budget(
        &self,
        dom: &impl DomRead,
        node: NodeId,
        scope: NodeId,
        budget: &mut usize,
    ) -> PeerResult<bool> {
        if self.parts.is_empty() {
            return Ok(false);
        }
        let mut work = vec![(node, self.parts.len() - 1)];
        while let Some((cur, idx)) = work.pop() {
            if cur == 0 || dom.get_scalar(cur, GetKey::Kind)? != NodeKind::Element as i64 {
                continue;
            }
            if *budget == 0 {
                return Err(DomError::Limit);
            }
            *budget -= 1;

            let (combinator, tests) = &self.parts[idx];
            let mut matched = true;
            for test in tests {
                if !test.matches(dom, cur, scope, budget)? {
                    matched = false;
                    break;
                }
            }
            if !matched {
                continue;
            }
            if idx == 0 {
                return Ok(true);
            }
            let walk_ancestors = matches!(combinator, Combinator::Descendant | Combinator::Child);
            let single_step = matches!(combinator, Combinator::Child | Combinator::NextSibling);
            let mut next = cur;
            loop {
                next = if walk_ancestors {
                    dom.get_scalar(next, GetKey::Parent)?
                } else {
                    element_sibling(dom, next, false)?
                };
                if next == 0 {
                    break;
                }
                work.push((next, idx - 1));
                if single_step {
                    break;
                }
            }
        }
        Ok(false)
    }
}

fn parse_attr_selector(s: &mut &str) -> PeerResult<(SimpleTest, Specificity)> {
    let mut inner = take_group(s, ']')?;
    let key = parse_ident(&mut inner)?;
    inner = inner.trim_start();
    let mut op = AttrOp::Exists;
    let mut value = String::new();
    let mut case_insensitive = false;
    if !inner.is_empty() {
        let (parsed_op, op_len) = if inner.starts_with("~=") {
            (AttrOp::WhitespaceWord, 2)
        } else if inner.starts_with("|=") {
            (AttrOp::HyphenPrefix, 2)
        } else if inner.starts_with("^=") {
            (AttrOp::Prefix, 2)
        } else if inner.starts_with("$=") {
            (AttrOp::Suffix, 2)
        } else if inner.starts_with("*=") {
            (AttrOp::Substring, 2)
        } else if inner.starts_with('=') {
            (AttrOp::Exact, 1)
        } else {
            return Err(DomError::Invalid);
        };
        op = parsed_op;
        let mut raw_val = inner[op_len..].trim();
        if let Some((head, flag)) = raw_val.rsplit_once(char::is_whitespace)
            && matches!(flag, "i" | "I" | "s" | "S")
        {
            case_insensitive = flag.eq_ignore_ascii_case("i");
            raw_val = head.trim_end();
        }
        if raw_val.is_empty() {
            return Err(DomError::Invalid);
        }
        if raw_val.starts_with(['\'', '"']) {
            if raw_val.len() < 2 || raw_val.as_bytes().last() != raw_val.as_bytes().first() {
                return Err(DomError::Invalid);
            }
            value = unescape_css_string(&raw_val[1..raw_val.len() - 1])?;
        } else {
            let mut ident_slice = raw_val;
            value = parse_ident(&mut ident_slice)?;
            if !ident_slice.is_empty() {
                return Err(DomError::Invalid);
            }
        }
    }
    Ok((
        SimpleTest::Attr {
            key,
            op,
            value,
            case_insensitive,
        },
        Specificity::CLASS,
    ))
}

fn parse_pseudo_selector(s: &mut &str, depth: u8) -> PeerResult<(SimpleTest, Specificity)> {
    // Double-colon pseudo-element (`::before`, `::after`, etc.).
    if let Some(rest) = s.strip_prefix(':') {
        *s = rest;
        let name = parse_ident(s)?.to_ascii_lowercase();
        if !matches!(
            name.as_str(),
            "before"
                | "after"
                | "first-line"
                | "first-letter"
                | "placeholder"
                | "marker"
                | "selection"
        ) {
            return Err(DomError::Invalid);
        }
        return Ok((SimpleTest::PseudoElement, Specificity::TYPE));
    }

    let name = parse_ident(s)?.to_ascii_lowercase();
    let arg = if let Some(rest) = s.strip_prefix('(') {
        *s = rest;
        take_group(s, ')')?
    } else {
        ""
    };

    let list_kind = match name.as_str() {
        "not" => Some(ListKind::Not),
        "is" => Some(ListKind::Is),
        "where" => Some(ListKind::Where),
        "has" => Some(ListKind::Has),
        _ => None,
    };

    if let Some(kind) = list_kind {
        let forgiving = matches!(kind, ListKind::Is | ListKind::Where);
        let mut selectors = Vec::new();
        for sub in split_top_level(arg, ',') {
            if sub.is_empty() {
                if forgiving {
                    continue;
                }
                return Err(DomError::Invalid);
            }
            let parsed = if kind == ListKind::Has {
                Selector::parse_at(&format!(":scope {sub}"), depth + 1)
            } else {
                Selector::parse_at(sub, depth + 1)
            };
            match parsed {
                Ok(sel) => selectors.push(sel),
                Err(_) if forgiving => {}
                Err(err) => return Err(err),
            }
        }
        let max_spec = selectors.iter().map(|sel| sel.specificity).max();
        let score = match kind {
            ListKind::Where => Specificity::ZERO,
            ListKind::Is => max_spec.unwrap_or(Specificity::ZERO),
            ListKind::Has => max_spec.ok_or(DomError::Invalid)?.saturating_sub_class(),
            ListKind::Not => max_spec.ok_or(DomError::Invalid)?,
        };
        return Ok((SimpleTest::List { kind, selectors }, score));
    }

    if !matches!(
        name.as_str(),
        "scope"
            | "root"
            | "empty"
            | "first-child"
            | "last-child"
            | "only-child"
            | "nth-child"
            | "nth-last-child"
            | "first-of-type"
            | "last-of-type"
            | "only-of-type"
            | "nth-of-type"
            | "nth-last-of-type"
            | "hover"
            | "focus"
            | "checked"
            | "disabled"
            | "enabled"
            | "defined"
            | "link"
            | "any-link"
            | "host"
    ) {
        return Err(DomError::Invalid);
    }
    Ok((
        SimpleTest::Pseudo {
            name,
            arg: arg.to_owned(),
        },
        Specificity::CLASS,
    ))
}

fn element_sibling(dom: &impl DomRead, node: NodeId, forward: bool) -> PeerResult<NodeId> {
    let key = if forward {
        GetKey::NextSibling
    } else {
        GetKey::PrevSibling
    };
    let mut cur = node;
    loop {
        cur = dom.get_scalar(cur, key)?;
        if cur == 0 || dom.get_scalar(cur, GetKey::Kind)? == NodeKind::Element as i64 {
            return Ok(cur);
        }
    }
}

fn is_root_element(dom: &impl DomRead, node: NodeId) -> PeerResult<bool> {
    let parent = dom.get_scalar(node, GetKey::Parent)?;
    Ok(parent != 0 && dom.get_scalar(parent, GetKey::Kind)? == NodeKind::Document as i64)
}

fn is_form_control(tag: &str) -> bool {
    matches!(
        tag,
        "button" | "input" | "select" | "textarea" | "optgroup" | "option" | "fieldset"
    )
}

fn match_an_plus_b(expr: &str, index: i64) -> bool {
    let cleaned: String = expr
        .to_ascii_lowercase()
        .chars()
        .filter(|c| !c.is_whitespace())
        .collect();
    match cleaned.as_str() {
        "odd" => index % 2 == 1,
        "even" => index % 2 == 0,
        _ => {
            let Some((a_str, b_str)) = cleaned.split_once('n') else {
                return cleaned.parse::<i64>() == Ok(index);
            };
            let a = match a_str {
                "" | "+" => 1i64,
                "-" => -1i64,
                _ => match a_str.parse::<i32>() {
                    Ok(v) => i64::from(v),
                    Err(_) => return false,
                },
            };
            let b = if b_str.is_empty() {
                0i64
            } else {
                match b_str.parse::<i32>() {
                    Ok(v) => i64::from(v),
                    Err(_) => return false,
                }
            };
            if a == 0 {
                index == b
            } else {
                (index - b) % a == 0 && (index - b) / a >= 0
            }
        }
    }
}

impl SimpleTest {
    fn matches(
        &self,
        dom: &impl DomRead,
        node: NodeId,
        scope: NodeId,
        budget: &mut usize,
    ) -> PeerResult<bool> {
        Ok(match self {
            Self::Type(name) => {
                name == "*"
                    || if dom.get_scalar(node, GetKey::Namespace)? == Namespace::Html as i64 {
                        dom.read_name(node)?.eq_ignore_ascii_case(name)
                    } else {
                        dom.read_name(node)? == *name
                    }
            }
            Self::Id(expected) => dom.read_attr(node, "id")?.as_ref() == Some(expected),
            Self::Class(expected) => dom
                .read_attr(node, "class")?
                .is_some_and(|cls| cls.split_ascii_whitespace().any(|c| c == expected)),
            Self::Attr {
                key,
                op,
                value,
                case_insensitive,
            } => {
                let lookup_key =
                    if dom.get_scalar(node, GetKey::Namespace)? == Namespace::Html as i64 {
                        key.to_ascii_lowercase()
                    } else {
                        key.clone()
                    };
                let Some(mut attr_val) = dom.read_attr(node, &lookup_key)? else {
                    return Ok(false);
                };
                let mut target = value.clone();
                if *case_insensitive {
                    attr_val.make_ascii_lowercase();
                    target.make_ascii_lowercase();
                }
                match op {
                    AttrOp::Exists => true,
                    AttrOp::Exact => attr_val == target,
                    AttrOp::WhitespaceWord => {
                        !target.is_empty() && attr_val.split_ascii_whitespace().any(|w| w == target)
                    }
                    AttrOp::HyphenPrefix => {
                        attr_val == target
                            || (attr_val.starts_with(&target)
                                && attr_val.as_bytes().get(target.len()) == Some(&b'-'))
                    }
                    AttrOp::Prefix => !target.is_empty() && attr_val.starts_with(&target),
                    AttrOp::Suffix => !target.is_empty() && attr_val.ends_with(&target),
                    AttrOp::Substring => !target.is_empty() && attr_val.contains(&target),
                }
            }
            Self::PseudoElement => false,
            Self::List { kind, selectors } => {
                let mut found = false;
                if *kind == ListKind::Has {
                    let parent = dom.get_scalar(node, GetKey::Parent)?;
                    let mut todo = vec![if parent == 0 { node } else { parent }];
                    'search: while let Some(cand) = todo.pop() {
                        if *budget == 0 {
                            return Err(DomError::Limit);
                        }
                        *budget -= 1;
                        for sel in selectors {
                            if sel.matches_with_budget(dom, cand, node, budget)? {
                                found = true;
                                break 'search;
                            }
                        }
                        let mut child = dom.get_scalar(cand, GetKey::FirstChild)?;
                        while child != 0 {
                            if dom.get_scalar(child, GetKey::Kind)? == NodeKind::Element as i64 {
                                todo.push(child);
                            }
                            child = dom.get_scalar(child, GetKey::NextSibling)?;
                        }
                    }
                } else {
                    for sel in selectors {
                        if sel.matches_with_budget(dom, node, scope, budget)? {
                            found = true;
                            break;
                        }
                    }
                }
                found != (*kind == ListKind::Not)
            }
            Self::Pseudo { name, arg } => match name.as_str() {
                "scope" => {
                    if scope != 0 {
                        node == scope
                    } else {
                        is_root_element(dom, node)?
                    }
                }
                "host" => scope != 0 && node == scope,
                "root" => is_root_element(dom, node)?,
                "empty" => {
                    let mut child = dom.get_scalar(node, GetKey::FirstChild)?;
                    while child != 0 {
                        let kind = dom.get_scalar(child, GetKey::Kind)?;
                        if kind == NodeKind::Element as i64
                            || (kind == NodeKind::Text as i64 && !dom.read_data(child)?.is_empty())
                        {
                            return Ok(false);
                        }
                        child = dom.get_scalar(child, GetKey::NextSibling)?;
                    }
                    true
                }
                "first-child" => element_sibling(dom, node, false)? == 0,
                "last-child" => element_sibling(dom, node, true)? == 0,
                "only-child" => {
                    element_sibling(dom, node, false)? == 0
                        && element_sibling(dom, node, true)? == 0
                }
                "hover" => dom.get_scalar(node, GetKey::State)? & i64::from(state_bits::HOVER) != 0,
                "focus" => dom.get_scalar(node, GetKey::State)? & i64::from(state_bits::FOCUS) != 0,
                "checked" => {
                    dom.get_scalar(node, GetKey::State)? & i64::from(state_bits::CHECKED) != 0
                        || dom.read_attr(node, "checked")?.is_some()
                }
                "defined" => {
                    dom.get_scalar(node, GetKey::State)? & i64::from(state_bits::DEFINED) != 0
                }
                "enabled" | "disabled" => {
                    let is_html =
                        dom.get_scalar(node, GetKey::Namespace)? == Namespace::Html as i64;
                    if !is_html || !is_form_control(&dom.read_name(node)?.to_ascii_lowercase()) {
                        return Ok(false);
                    }
                    dom.read_attr(node, "disabled")?.is_some() == (name == "disabled")
                }
                "link" | "any-link" => {
                    let is_html =
                        dom.get_scalar(node, GetKey::Namespace)? == Namespace::Html as i64;
                    is_html
                        && matches!(
                            dom.read_name(node)?.to_ascii_lowercase().as_str(),
                            "a" | "area"
                        )
                        && dom.read_attr(node, "href")?.is_some()
                }
                "only-of-type" => {
                    let my_ns = dom.get_scalar(node, GetKey::Namespace)?;
                    let my_name = dom.read_name(node)?;
                    let has_prev = has_typed_sibling(dom, node, false, my_ns, &my_name)?;
                    let has_next = has_typed_sibling(dom, node, true, my_ns, &my_name)?;
                    !has_prev && !has_next
                }
                _ => {
                    let forward = name.contains("last");
                    let of_type = name.contains("of-type");
                    let (my_ns, my_name) = if of_type {
                        (
                            dom.get_scalar(node, GetKey::Namespace)?,
                            dom.read_name(node)?,
                        )
                    } else {
                        (0, String::new())
                    };
                    let mut count = 1i64;
                    let mut cur = node;
                    loop {
                        cur = element_sibling(dom, cur, forward)?;
                        if cur == 0 {
                            break;
                        }
                        if !of_type
                            || (dom.get_scalar(cur, GetKey::Namespace)? == my_ns
                                && dom.read_name(cur)? == my_name)
                        {
                            count += 1;
                        }
                    }
                    if name.starts_with("nth") {
                        match_an_plus_b(arg, count)
                    } else {
                        count == 1
                    }
                }
            },
        })
    }
}

fn has_typed_sibling(
    dom: &impl DomRead,
    node: NodeId,
    forward: bool,
    ns: i64,
    name: &str,
) -> PeerResult<bool> {
    let mut cur = node;
    loop {
        cur = element_sibling(dom, cur, forward)?;
        if cur == 0 {
            return Ok(false);
        }
        if dom.get_scalar(cur, GetKey::Namespace)? == ns && dom.read_name(cur)? == name {
            return Ok(true);
        }
    }
}
