//! CSS Selectors Level 4 parser and right-to-left matcher.
//!
//! Selectors store compound parts left-to-right and evaluate right-to-left
//! against any immutable [`DomRead`] backend, threading a single shared work
//! budget across `:has()`, `:is()`, `:where()`, and `:not()` sub-evaluations.

use std::collections::HashSet;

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

/// Generated-content pseudo-element whose style can be computed.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
#[repr(i32)]
pub enum Pseudo {
    Before = 1,
    After = 2,
    Marker = 3,
    Placeholder = 4,
}

impl Pseudo {
    #[inline]
    pub const fn from_i32(raw: i32) -> Option<Self> {
        match raw {
            1 => Some(Self::Before),
            2 => Some(Self::After),
            3 => Some(Self::Marker),
            4 => Some(Self::Placeholder),
            _ => None,
        }
    }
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
    },
    Host(Option<Box<Selector>>),
    Nth {
        forward: bool,
        of_type: bool,
        a: i64,
        b: i64,
        filter: Vec<Selector>,
    },
    /// Pseudo-element; `None` for one that parses but is never styled here.
    PseudoElement(Option<Pseudo>),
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
                value.push(if code == 0 {
                    '\u{FFFD}'
                } else {
                    char::from_u32(code).unwrap_or('\u{FFFD}')
                });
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
pub(crate) fn unescape_css_string(mut s: &str) -> PeerResult<String> {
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
                out.push(if code == 0 {
                    '\u{FFFD}'
                } else {
                    char::from_u32(code).unwrap_or('\u{FFFD}')
                });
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
        let mut parts: Vec<(Combinator, Vec<SimpleTest>)> = Vec::new();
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
        // Pseudo-elements are only valid on the subject of a top-level selector.
        let last = parts.len().wrapping_sub(1);
        let misplaced = parts.iter().enumerate().any(|(i, (_, tests))| {
            (depth > 0 || i != last)
                && tests
                    .iter()
                    .any(|t| matches!(t, SimpleTest::PseudoElement(_)))
        });
        if parts.is_empty() || misplaced {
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
                    SimpleTest::Pseudo { .. }
                        | SimpleTest::Host(_)
                        | SimpleTest::Nth { .. }
                        | SimpleTest::PseudoElement(_)
                        | SimpleTest::List { .. }
                )
            })
    }

    /// Pseudo-element this selector styles, if any.
    pub fn pseudo(&self) -> Option<Pseudo> {
        let (_, tests) = self.parts.last()?;
        tests.iter().find_map(|t| match t {
            SimpleTest::PseudoElement(p) => *p,
            _ => None,
        })
    }

    /// Appends the index bucket keys (`#id`, `.class`, `tag`, or `*`) under
    /// which every element matching the rightmost compound can be found.
    pub fn index_keys(&self, out: &mut Vec<String>) {
        let tests = self.parts.last().map_or(&[][..], |(_, tests)| tests);
        for test in tests {
            match test {
                SimpleTest::Id(id) => return out.push(format!("#{id}")),
                SimpleTest::Class(class) => return out.push(format!(".{class}")),
                _ => {}
            }
        }
        for test in tests {
            match test {
                SimpleTest::Type(tag) if tag != "*" => return out.push(tag.to_ascii_lowercase()),
                SimpleTest::Pseudo { name } if matches!(name.as_str(), "link" | "any-link") => {
                    return out.extend(["a".to_owned(), "area".to_owned()]);
                }
                // `:is(h1, h2)` is found under each alternative, unless one of
                // them could match anything.
                SimpleTest::List {
                    kind: ListKind::Is | ListKind::Where,
                    selectors,
                } => {
                    let mut keys = Vec::new();
                    for sel in selectors {
                        sel.index_keys(&mut keys);
                    }
                    if !keys.iter().any(|k| k == "*") {
                        return out.append(&mut keys);
                    }
                }
                _ => {}
            }
        }
        out.push("*".to_owned());
    }

    /// Evaluates whether `node` matches this selector relative to `scope`.
    /// Selectors for a pseudo-element never match the element itself.
    pub fn matches(&self, dom: &impl DomRead, node: NodeId, scope: NodeId) -> PeerResult<bool> {
        self.matches_pseudo(dom, node, scope, None)
    }

    /// Evaluates whether this selector styles pseudo-element `pseudo` of
    /// `node`, or `node` itself when `pseudo` is `None`.
    pub fn matches_pseudo(
        &self,
        dom: &impl DomRead,
        node: NodeId,
        scope: NodeId,
        pseudo: Option<Pseudo>,
    ) -> PeerResult<bool> {
        let subject = self.parts.last().map_or(&[][..], |(_, tests)| tests);
        for test in subject {
            if let SimpleTest::PseudoElement(p) = test
                && (p.is_none() || *p != pseudo)
            {
                return Ok(false);
            }
        }
        if pseudo.is_some() && self.pseudo() != pseudo {
            return Ok(false);
        }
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
        let mut visited: HashSet<(NodeId, usize)> = HashSet::new();
        while let Some((cur, idx)) = work.pop() {
            if cur == 0 || dom.get_scalar(cur, GetKey::Kind)? != NodeKind::Element as i64 {
                continue;
            }
            if !visited.insert((cur, idx)) {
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
                if !visited.contains(&(next, idx - 1)) {
                    work.push((next, idx - 1));
                }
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
    // Pseudo-element: double colon, or one of the four CSS 2 legacy names.
    let double = s.starts_with(':');
    let legacy = ["before", "after", "first-line", "first-letter"]
        .iter()
        .any(|n| {
            s.get(..n.len()).is_some_and(|h| h.eq_ignore_ascii_case(n))
                && !s[n.len()..].starts_with(|c: char| c == '-' || c.is_alphanumeric())
        });
    if double || legacy {
        *s = &s[usize::from(double)..];
        let name = parse_ident(s)?.to_ascii_lowercase();
        let pseudo = match name.as_str() {
            "before" => Some(Pseudo::Before),
            "after" => Some(Pseudo::After),
            "marker" => Some(Pseudo::Marker),
            "placeholder" => Some(Pseudo::Placeholder),
            "first-line"
            | "first-letter"
            | "selection"
            | "backdrop"
            | "file-selector-button"
            | "cue"
            | "details-content" => None,
            // Selectors Level 4 keeps unknown `-webkit-` names valid.
            _ if name.starts_with("-webkit-") => None,
            _ => return Err(DomError::Invalid),
        };
        return Ok((SimpleTest::PseudoElement(pseudo), Specificity::TYPE));
    }

    let name = parse_ident(s)?.to_ascii_lowercase();
    let arg = if let Some(rest) = s.strip_prefix('(') {
        *s = rest;
        Some(take_group(s, ')')?)
    } else {
        None
    };

    if name == "host" {
        return match arg {
            None => Ok((SimpleTest::Host(None), Specificity::CLASS)),
            Some(inner) => {
                let sel = Selector::parse_at(inner, depth + 1)?;
                let score = Specificity::CLASS.saturating_add(sel.specificity);
                Ok((SimpleTest::Host(Some(Box::new(sel))), score))
            }
        };
    }

    let list_kind = match name.as_str() {
        "not" => Some(ListKind::Not),
        "is" => Some(ListKind::Is),
        "where" => Some(ListKind::Where),
        "has" => Some(ListKind::Has),
        _ => None,
    };

    if let Some(kind) = list_kind {
        let arg = arg.ok_or(DomError::Invalid)?;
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

    if matches!(
        name.as_str(),
        "nth-child" | "nth-last-child" | "nth-of-type" | "nth-last-of-type"
    ) {
        let raw_arg = arg.ok_or(DomError::Invalid)?;
        let forward = name.contains("last");
        let of_type = name.contains("of-type");
        let (anb_str, filter_opt) = if !of_type {
            split_nth_of_clause(raw_arg)
        } else {
            (raw_arg, None)
        };
        let (a, b) = parse_an_plus_b(anb_str)?;
        let mut filter = Vec::new();
        let mut extra_spec = Specificity::ZERO;
        if let Some(filter_str) = filter_opt {
            for sub in split_top_level(filter_str, ',') {
                let sel = Selector::parse_at(sub, depth + 1)?;
                extra_spec = extra_spec.max(sel.specificity);
                filter.push(sel);
            }
            if filter.is_empty() {
                return Err(DomError::Invalid);
            }
        }
        return Ok((
            SimpleTest::Nth {
                forward,
                of_type,
                a,
                b,
                filter,
            },
            Specificity::CLASS.saturating_add(extra_spec),
        ));
    }

    if arg.is_some()
        || !matches!(
            name.as_str(),
            "scope"
                | "root"
                | "empty"
                | "first-child"
                | "last-child"
                | "only-child"
                | "first-of-type"
                | "last-of-type"
                | "only-of-type"
                | "hover"
                | "focus"
                | "checked"
                | "disabled"
                | "enabled"
                | "defined"
                | "link"
                | "any-link"
                | "active"
                | "visited"
                | "focus-visible"
                | "focus-within"
                | "target"
                | "required"
                | "optional"
                | "read-only"
                | "read-write"
                | "placeholder-shown"
                | "indeterminate"
                | "default"
                | "valid"
                | "invalid"
                | "autofill"
                | "fullscreen"
                | "open"
                | "modal"
        )
    {
        return Err(DomError::Invalid);
    }
    Ok((SimpleTest::Pseudo { name }, Specificity::CLASS))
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

fn split_nth_of_clause(s: &str) -> (&str, Option<&str>) {
    let lower = s.to_ascii_lowercase();
    let bytes = lower.as_bytes();
    for (idx, w) in bytes.windows(4).enumerate() {
        if w[0].is_ascii_whitespace() && &w[1..3] == b"of" && w[3].is_ascii_whitespace() {
            return (s[..idx].trim(), Some(s[idx + 4..].trim()));
        }
    }
    (s.trim(), None)
}

fn parse_an_plus_b(expr: &str) -> PeerResult<(i64, i64)> {
    let cleaned: String = expr
        .to_ascii_lowercase()
        .chars()
        .filter(|c| !c.is_whitespace())
        .collect();
    match cleaned.as_str() {
        "odd" => Ok((2, 1)),
        "even" => Ok((2, 0)),
        _ => {
            let Some((a_str, b_str)) = cleaned.split_once('n') else {
                let b = cleaned.parse::<i32>().map_err(|_| DomError::Invalid)?;
                return Ok((0, i64::from(b)));
            };
            let a = match a_str {
                "" | "+" => 1i64,
                "-" => -1i64,
                _ => i64::from(a_str.parse::<i32>().map_err(|_| DomError::Invalid)?),
            };
            let b = if b_str.is_empty() {
                0i64
            } else {
                if !b_str.starts_with(['+', '-']) {
                    return Err(DomError::Invalid);
                }
                i64::from(b_str.parse::<i32>().map_err(|_| DomError::Invalid)?)
            };
            Ok((a, b))
        }
    }
}

#[inline]
fn matches_an_plus_b(a: i64, b: i64, index: i64) -> bool {
    if a == 0 {
        index == b
    } else {
        (index - b) % a == 0 && (index - b) / a >= 0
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
            // `matches_pseudo` already decided the subject's pseudo-element.
            Self::PseudoElement(_) => true,
            Self::Host(inner) => {
                if scope == 0 || node != scope {
                    return Ok(false);
                }
                match inner {
                    None => true,
                    Some(sel) => sel.matches_with_budget(dom, node, scope, budget)?,
                }
            }
            Self::Nth {
                forward,
                of_type,
                a,
                b,
                filter,
            } => {
                if !filter.is_empty() {
                    let mut self_ok = false;
                    for sel in filter {
                        if sel.matches_with_budget(dom, node, scope, budget)? {
                            self_ok = true;
                            break;
                        }
                    }
                    if !self_ok {
                        return Ok(false);
                    }
                }
                let (my_ns, my_name) = if *of_type {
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
                    cur = element_sibling(dom, cur, *forward)?;
                    if cur == 0 {
                        break;
                    }
                    if *of_type {
                        if dom.get_scalar(cur, GetKey::Namespace)? == my_ns
                            && dom.read_name(cur)? == my_name
                        {
                            count += 1;
                        }
                    } else if !filter.is_empty() {
                        let mut sib_ok = false;
                        for sel in filter {
                            if sel.matches_with_budget(dom, cur, scope, budget)? {
                                sib_ok = true;
                                break;
                            }
                        }
                        if sib_ok {
                            count += 1;
                        }
                    } else {
                        count += 1;
                    }
                }
                matches_an_plus_b(*a, *b, count)
            }
            Self::List { kind, selectors } => {
                let mut found = false;
                if *kind == ListKind::Has {
                    'search: for sel in selectors {
                        if match_has_relative(dom, node, sel, budget)? {
                            found = true;
                            break 'search;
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
            Self::Pseudo { name } => match name.as_str() {
                "scope" => {
                    if scope != 0 {
                        node == scope
                    } else {
                        is_root_element(dom, node)?
                    }
                }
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
                "focus" | "focus-visible" => {
                    dom.get_scalar(node, GetKey::State)? & i64::from(state_bits::FOCUS) != 0
                }
                "active" => {
                    dom.get_scalar(node, GetKey::State)? & i64::from(state_bits::ACTIVE) != 0
                }
                "required" => dom.read_attr(node, "required")?.is_some(),
                "optional" => {
                    let tag = dom.read_name(node)?.to_ascii_lowercase();
                    matches!(tag.as_str(), "input" | "select" | "textarea")
                        && dom.read_attr(node, "required")?.is_none()
                }
                "read-only" | "read-write" => {
                    let tag = dom.read_name(node)?.to_ascii_lowercase();
                    let writable = matches!(tag.as_str(), "input" | "textarea")
                        && dom.read_attr(node, "readonly")?.is_none()
                        && dom.read_attr(node, "disabled")?.is_none();
                    writable == (name == "read-write")
                }
                "placeholder-shown" => {
                    dom.read_attr(node, "placeholder")?
                        .is_some_and(|p| !p.is_empty())
                        && dom.read_attr(node, "value")?.is_none_or(|v| v.is_empty())
                }
                "open" => dom.read_attr(node, "open")?.is_some(),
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
                "first-of-type" | "last-of-type" => {
                    let forward = name == "last-of-type";
                    let my_ns = dom.get_scalar(node, GetKey::Namespace)?;
                    let my_name = dom.read_name(node)?;
                    !has_typed_sibling(dom, node, forward, my_ns, &my_name)?
                }
                _ => false,
            },
        })
    }
}

/// Evaluates a single `:has()` relative selector (`:scope <combinator> ...`)
/// while bounding traversal strictly to candidates reachable from `scope`
/// via the selector's leading combinator (never scanning unrelated parent subtrees).
fn match_has_relative(
    dom: &impl DomRead,
    scope: NodeId,
    sel: &Selector,
    budget: &mut usize,
) -> PeerResult<bool> {
    let leading = sel
        .parts
        .get(1)
        .map_or(Combinator::Descendant, |(comb, _)| *comb);
    let shallow_only = sel.parts.len() == 2;
    let mut todo = Vec::new();
    match leading {
        Combinator::Child => {
            let mut child = dom.get_scalar(scope, GetKey::FirstChild)?;
            while child != 0 {
                if dom.get_scalar(child, GetKey::Kind)? == NodeKind::Element as i64 {
                    todo.push(child);
                }
                child = dom.get_scalar(child, GetKey::NextSibling)?;
            }
        }
        Combinator::Descendant => {
            let mut child = dom.get_scalar(scope, GetKey::FirstChild)?;
            while child != 0 {
                if dom.get_scalar(child, GetKey::Kind)? == NodeKind::Element as i64 {
                    todo.push(child);
                }
                child = dom.get_scalar(child, GetKey::NextSibling)?;
            }
        }
        Combinator::NextSibling => {
            if shallow_only {
                let next = element_sibling(dom, scope, true)?;
                if next != 0 {
                    todo.push(next);
                }
            } else {
                let mut cur = element_sibling(dom, scope, true)?;
                while cur != 0 {
                    todo.push(cur);
                    cur = element_sibling(dom, cur, true)?;
                }
            }
        }
        Combinator::SubsequentSibling => {
            let mut cur = element_sibling(dom, scope, true)?;
            while cur != 0 {
                todo.push(cur);
                cur = element_sibling(dom, cur, true)?;
            }
        }
    }

    let descend = !shallow_only
        || matches!(
            leading,
            Combinator::Descendant | Combinator::SubsequentSibling
        );
    while let Some(cand) = todo.pop() {
        if *budget == 0 {
            return Err(DomError::Limit);
        }
        *budget -= 1;
        if sel.matches_with_budget(dom, cand, scope, budget)? {
            return Ok(true);
        }
        if descend && !matches!(leading, Combinator::NextSibling if shallow_only) {
            // Note: for `~ X` shallow (`parts.len() == 2`), `todo` already has all
            // following siblings so no child descent is needed.
            if !(shallow_only && matches!(leading, Combinator::SubsequentSibling)) {
                let mut child = dom.get_scalar(cand, GetKey::FirstChild)?;
                while child != 0 {
                    if dom.get_scalar(child, GetKey::Kind)? == NodeKind::Element as i64 {
                        todo.push(child);
                    }
                    child = dom.get_scalar(child, GetKey::NextSibling)?;
                }
            }
        }
    }
    Ok(false)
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
