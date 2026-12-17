//! ECMAScript ES2022 + Annex B (non-`u`) regular expression pattern parser
//! operating directly over UTF-16 code units (`&[u16]`).

use std::collections::{BTreeSet, HashMap};

use crate::unicode::{
    CharSet, MAX_CODE_POINT, MAX_CODE_UNIT, canonicalize, charset_digit, charset_space,
    charset_word, combine_surrogates, is_id_continue, is_id_start, is_lead_surrogate,
    is_trail_surrogate,
};
use crate::unicode_bridge::{UnicodeProp, lookup_unicode_property};

/// Maximum parenthesis nesting depth before failing cleanly.
const MAX_NESTING: usize = 512;

/// Maximum number of capturing groups supported in one pattern (`u16::MAX - 1`).
const MAX_CAPTURES: usize = 32_767;

/// Validated ES2024 RegExp flags bitmask.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Flags(pub u8);

impl Flags {
    pub const HAS_INDICES: u8 = 1 << 0; // d
    pub const GLOBAL: u8 = 1 << 1; // g
    pub const IGNORE_CASE: u8 = 1 << 2; // i
    pub const MULTILINE: u8 = 1 << 3; // m
    pub const DOT_ALL: u8 = 1 << 4; // s
    pub const UNICODE: u8 = 1 << 5; // u
    pub const STICKY: u8 = 1 << 6; // y
    pub const UNICODE_SETS: u8 = 1 << 7; // v

    #[inline]
    pub fn has_indices(self) -> bool {
        (self.0 & Self::HAS_INDICES) != 0
    }
    #[inline]
    pub fn global(self) -> bool {
        (self.0 & Self::GLOBAL) != 0
    }
    #[inline]
    pub fn ignore_case(self) -> bool {
        (self.0 & Self::IGNORE_CASE) != 0
    }
    #[inline]
    pub fn multiline(self) -> bool {
        (self.0 & Self::MULTILINE) != 0
    }
    #[inline]
    pub fn dot_all(self) -> bool {
        (self.0 & Self::DOT_ALL) != 0
    }
    #[inline]
    pub fn unicode(self) -> bool {
        (self.0 & Self::UNICODE) != 0
    }
    #[inline]
    pub fn unicode_sets(self) -> bool {
        (self.0 & Self::UNICODE_SETS) != 0
    }
    #[inline]
    pub fn unicode_aware(self) -> bool {
        self.unicode() || self.unicode_sets()
    }
    #[inline]
    pub fn sticky(self) -> bool {
        (self.0 & Self::STICKY) != 0
    }

    /// Parses and validates an ES2024 flags string (UTF-16 code units).
    pub fn parse(units: &[u16]) -> Result<Self, String> {
        let mut bits: u8 = 0;
        for &u in units {
            let bit = match u {
                0x64 => Self::HAS_INDICES,  // 'd'
                0x67 => Self::GLOBAL,       // 'g'
                0x69 => Self::IGNORE_CASE,  // 'i'
                0x6D => Self::MULTILINE,    // 'm'
                0x73 => Self::DOT_ALL,      // 's'
                0x75 => Self::UNICODE,      // 'u'
                0x76 => Self::UNICODE_SETS, // 'v'
                0x79 => Self::STICKY,       // 'y'
                _ => {
                    return Err(format!(
                        "Invalid regular expression flags: unknown flag U+{u:04X}"
                    ));
                }
            };
            if (bits & bit) != 0 {
                return Err("Invalid regular expression flags: duplicate flag".to_owned());
            }
            bits |= bit;
        }
        if (bits & Self::UNICODE) != 0 && (bits & Self::UNICODE_SETS) != 0 {
            return Err(
                "Invalid regular expression flags: 'u' and 'v' cannot both be set".to_owned(),
            );
        }
        Ok(Self(bits))
    }

    /// Returns canonical alphabetical flags string (`dgimsuvy`).
    pub fn to_canonical_string(self) -> String {
        let mut s = String::with_capacity(8);
        if self.has_indices() {
            s.push('d');
        }
        if self.global() {
            s.push('g');
        }
        if self.ignore_case() {
            s.push('i');
        }
        if self.multiline() {
            s.push('m');
        }
        if self.dot_all() {
            s.push('s');
        }
        if self.unicode() {
            s.push('u');
        }
        if self.unicode_sets() {
            s.push('v');
        }
        if self.sticky() {
            s.push('y');
        }
        s
    }
}

/// Parsed regular expression AST.
#[derive(Clone, Debug)]
pub struct ParsedPattern {
    pub root: Node,
    pub flags: Flags,
    /// Total capturing parentheses (excluding group 0).
    pub capture_count: u16,
    /// Ordered list of `(group_index_1based, name)` for named capturing groups.
    pub named_groups: Vec<(u16, String)>,
}

/// AST node representing an ECMA-262 RegExp term.
#[derive(Clone, Debug)]
pub enum Node {
    Empty,
    Seq(Vec<Node>),
    Alt(Vec<Node>),
    Char(u32),
    Any,
    Class {
        set: CharSet,
        negated: bool,
    },
    /// Already-canonicalized character class used in ES2024 `v` + `i` mode so
    /// complements and set operations preserve canonical equivalence classes.
    CanonicalClass(CharSet),
    AssertStart,
    AssertEnd,
    AssertWordBoundary {
        negated: bool,
    },
    Capture {
        index: u16,
        body: Box<Node>,
    },
    Lookaround {
        positive: bool,
        behind: bool,
        body: Box<Node>,
        cap_start: u16,
        cap_end: u16,
    },
    BackRef(u16),
    BackRefMulti(Vec<u16>),
    NamedBackRef(String),
    /// ES2025 inline modifier group `(?ims-ims:...)` overriding `i`/`m`/`s` flags in `body`.
    Modifiers {
        flags: Flags,
        body: Box<Node>,
    },
    Quant {
        body: Box<Node>,
        min: u32,
        max: Option<u32>,
        greedy: bool,
        cap_start: u16,
        cap_end: u16,
    },
}

/// Parses a UTF-16 pattern string with the given validated `flags`.
pub fn parse_pattern(pattern: &[u16], flags: Flags) -> Result<ParsedPattern, String> {
    let (total_captures, has_named_groups) = prescan_pattern(pattern)?;
    if total_captures > MAX_CAPTURES {
        return Err("Too many capturing groups in regular expression".to_owned());
    }
    let mut parser = Parser {
        src: pattern,
        pos: 0,
        flags,
        total_captures: total_captures as u16,
        has_named_groups,
        next_capture: 1,
        named_groups: Vec::new(),
        name_to_indices: HashMap::new(),
        depth: 0,
    };
    let mut root = parser.parse_disjunction()?;
    if parser.pos < parser.src.len() {
        return Err("Unmatched ')' in regular expression".to_owned());
    }
    // Validate ES2025 duplicate named capturing groups: same name is only
    // allowed across different alternatives of a Disjunction, never in the
    // same Alternative or nested inside itself.
    let index_to_name: HashMap<u16, &str> = parser
        .named_groups
        .iter()
        .map(|(idx, name)| (*idx, name.as_str()))
        .collect();
    validate_duplicate_group_names(&root, &index_to_name)?;
    // Resolve named backreferences now that all capturing group names are known.
    resolve_named_backrefs(&mut root, &parser.name_to_indices)?;
    Ok(ParsedPattern {
        root,
        flags,
        capture_count: parser.next_capture - 1,
        named_groups: parser.named_groups,
    })
}

/// Pre-scans `src` to count capturing groups and detect whether any named
/// capturing group (`(?<name>...)`) is present.
fn prescan_pattern(src: &[u16]) -> Result<(usize, bool), String> {
    let mut i = 0;
    let mut in_class = false;
    let mut captures = 0usize;
    let mut has_named = false;
    while i < src.len() {
        let u = src[i];
        if u == b'\\' as u16 {
            i += 2;
            continue;
        }
        if in_class {
            if u == b']' as u16 {
                in_class = false;
            }
            i += 1;
            continue;
        }
        match u {
            x if x == b'[' as u16 => {
                in_class = true;
                i += 1;
            }
            x if x == b'(' as u16 => {
                if i + 1 < src.len() && src[i + 1] == b'?' as u16 {
                    if i + 2 < src.len() && src[i + 2] == b'<' as u16 {
                        if i + 3 < src.len()
                            && src[i + 3] != b'=' as u16
                            && src[i + 3] != b'!' as u16
                        {
                            captures += 1;
                            has_named = true;
                        }
                        i += 3;
                    } else {
                        i += 2;
                    }
                } else {
                    captures += 1;
                    i += 1;
                }
            }
            _ => i += 1,
        }
    }
    Ok((captures, has_named))
}

fn validate_duplicate_group_names<'a>(
    node: &Node,
    index_to_name: &HashMap<u16, &'a str>,
) -> Result<std::collections::HashSet<&'a str>, String> {
    let mut out = std::collections::HashSet::new();
    match node {
        Node::Seq(items) => {
            for item in items {
                for name in validate_duplicate_group_names(item, index_to_name)? {
                    if !out.insert(name) {
                        return Err(format!("Duplicate capture group name '{name}'"));
                    }
                }
            }
        }
        Node::Alt(alts) => {
            for alt in alts {
                out.extend(validate_duplicate_group_names(alt, index_to_name)?);
            }
        }
        Node::Capture { index, body } => {
            out = validate_duplicate_group_names(body, index_to_name)?;
            if let Some(&name) = index_to_name.get(index)
                && !out.insert(name)
            {
                return Err(format!("Duplicate capture group name '{name}'"));
            }
        }
        Node::Lookaround { body, .. } | Node::Quant { body, .. } | Node::Modifiers { body, .. } => {
            out = validate_duplicate_group_names(body, index_to_name)?;
        }
        _ => {}
    }
    Ok(out)
}

fn resolve_named_backrefs(
    node: &mut Node,
    names: &HashMap<String, Vec<u16>>,
) -> Result<(), String> {
    match node {
        Node::Seq(items) | Node::Alt(items) => {
            for item in items {
                resolve_named_backrefs(item, names)?;
            }
        }
        Node::Capture { body, .. }
        | Node::Lookaround { body, .. }
        | Node::Quant { body, .. }
        | Node::Modifiers { body, .. } => {
            resolve_named_backrefs(body, names)?;
        }
        Node::NamedBackRef(name) => {
            let Some(indices) = names.get(name.as_str()) else {
                return Err(format!("Invalid named capture referenced: '{name}'"));
            };
            if indices.len() == 1 {
                *node = Node::BackRef(indices[0]);
            } else {
                *node = Node::BackRefMulti(indices.clone());
            }
        }
        _ => {}
    }
    Ok(())
}

enum ClassAtom {
    Single(u32),
    Set(CharSet),
}

struct Parser<'a> {
    src: &'a [u16],
    pos: usize,
    flags: Flags,
    total_captures: u16,
    has_named_groups: bool,
    next_capture: u16,
    named_groups: Vec<(u16, String)>,
    name_to_indices: HashMap<String, Vec<u16>>,
    depth: usize,
}

impl<'a> Parser<'a> {
    #[inline]
    fn unicode(&self) -> bool {
        self.flags.unicode_aware()
    }

    #[inline]
    fn unicode_sets(&self) -> bool {
        self.flags.unicode_sets()
    }

    #[inline]
    fn max_char(&self) -> u32 {
        if self.unicode() {
            MAX_CODE_POINT
        } else {
            MAX_CODE_UNIT
        }
    }

    #[inline]
    fn peek(&self) -> Option<u16> {
        self.src.get(self.pos).copied()
    }

    #[inline]
    fn peek_at(&self, offset: usize) -> Option<u16> {
        self.src.get(self.pos + offset).copied()
    }

    #[inline]
    fn next_u16(&mut self) -> Option<u16> {
        let u = self.src.get(self.pos).copied()?;
        self.pos += 1;
        Some(u)
    }

    /// Reads one code point in `u` mode (combining surrogate pairs) or one UTF-16
    /// code unit in non-`u` mode.
    fn next_code_point(&mut self) -> Option<u32> {
        let hi = self.next_u16()?;
        if self.unicode()
            && is_lead_surrogate(hi)
            && let Some(lo) = self.peek()
            && is_trail_surrogate(lo)
        {
            self.pos += 1;
            return Some(combine_surrogates(hi, lo));
        }
        Some(u32::from(hi))
    }

    fn parse_disjunction(&mut self) -> Result<Node, String> {
        let mut alts = vec![self.parse_alternative()?];
        while self.peek() == Some(b'|' as u16) {
            self.pos += 1;
            alts.push(self.parse_alternative()?);
        }
        if alts.len() == 1 {
            Ok(alts.pop().unwrap())
        } else {
            Ok(Node::Alt(alts))
        }
    }

    fn parse_alternative(&mut self) -> Result<Node, String> {
        let mut seq = Vec::new();
        while let Some(u) = self.peek() {
            if u == b'|' as u16 || u == b')' as u16 {
                break;
            }
            seq.push(self.parse_term()?);
        }
        match seq.len() {
            0 => Ok(Node::Empty),
            1 => Ok(seq.pop().unwrap()),
            _ => Ok(Node::Seq(seq)),
        }
    }

    fn parse_term(&mut self) -> Result<Node, String> {
        let cap_before = self.next_capture;
        let (atom, quantifiable) = self.parse_atom_or_assertion()?;
        let cap_after = self.next_capture;

        if let Some((min, max, greedy)) = self.try_parse_quantifier()? {
            if !quantifiable {
                return Err("Nothing to repeat in regular expression".to_owned());
            }
            return Ok(Node::Quant {
                body: Box::new(atom),
                min,
                max,
                greedy,
                cap_start: cap_before,
                cap_end: cap_after,
            });
        }
        Ok(atom)
    }

    /// Parses one atom or assertion. Returns `(node, is_quantifiable)`.
    fn parse_atom_or_assertion(&mut self) -> Result<(Node, bool), String> {
        let u = self
            .peek()
            .ok_or_else(|| "Unexpected end of pattern".to_owned())?;
        match u {
            x if x == b'^' as u16 => {
                self.pos += 1;
                Ok((Node::AssertStart, false))
            }
            x if x == b'$' as u16 => {
                self.pos += 1;
                Ok((Node::AssertEnd, false))
            }
            x if x == b'.' as u16 => {
                self.pos += 1;
                Ok((Node::Any, true))
            }
            x if x == b'*' as u16 || x == b'+' as u16 || x == b'?' as u16 => {
                Err("Nothing to repeat in regular expression".to_owned())
            }
            x if x == b'{' as u16 => {
                if self.unicode() {
                    return Err(
                        "Lone quantifier bracket '{' in Unicode regular expression".to_owned()
                    );
                }
                // In Annex B non-`u` mode, a valid `{n}`, `{n,}`, `{n,m}` with no atom is a SyntaxError;
                // otherwise `{` is a literal character!
                if self.try_parse_braced_quantifier_peek().is_some() {
                    return Err("Nothing to repeat in regular expression".to_owned());
                }
                self.pos += 1;
                Ok((Node::Char(u32::from(b'{')), true))
            }
            x if x == b'}' as u16 => {
                if self.unicode() {
                    return Err(
                        "Lone quantifier bracket '}' in Unicode regular expression".to_owned()
                    );
                }
                self.pos += 1;
                Ok((Node::Char(u32::from(b'}')), true))
            }
            x if x == b']' as u16 => {
                if self.unicode() {
                    return Err("Lone ']' in Unicode regular expression".to_owned());
                }
                self.pos += 1;
                Ok((Node::Char(u32::from(b']')), true))
            }
            x if x == b'[' as u16 => {
                let node = self.parse_char_class()?;
                Ok((node, true))
            }
            x if x == b'(' as u16 => self.parse_group(),
            x if x == b'\\' as u16 => self.parse_atom_escape(),
            _ => {
                let cp = self.next_code_point().unwrap();
                Ok((Node::Char(cp), true))
            }
        }
    }

    fn parse_group(&mut self) -> Result<(Node, bool), String> {
        if self.depth >= MAX_NESTING {
            return Err("Regular expression nesting limit exceeded".to_owned());
        }
        self.depth += 1;
        self.pos += 1; // consume '('

        let res = if self.peek() == Some(b'?' as u16) {
            self.pos += 1; // consume '?'
            match self.peek() {
                Some(x) if x == b':' as u16 => {
                    self.pos += 1;
                    let body = self.parse_disjunction()?;
                    self.expect_rparen()?;
                    Ok((body, true))
                }
                Some(x) if x == b'=' as u16 => {
                    self.pos += 1;
                    let cap_start = self.next_capture;
                    let body = self.parse_disjunction()?;
                    let cap_end = self.next_capture;
                    self.expect_rparen()?;
                    // Annex B 1.4: lookahead is quantifiable in non-`u` mode only.
                    let quantifiable = !self.unicode();
                    Ok((
                        Node::Lookaround {
                            positive: true,
                            behind: false,
                            body: Box::new(body),
                            cap_start,
                            cap_end,
                        },
                        quantifiable,
                    ))
                }
                Some(x) if x == b'!' as u16 => {
                    self.pos += 1;
                    let cap_start = self.next_capture;
                    let body = self.parse_disjunction()?;
                    let cap_end = self.next_capture;
                    self.expect_rparen()?;
                    let quantifiable = !self.unicode();
                    Ok((
                        Node::Lookaround {
                            positive: false,
                            behind: false,
                            body: Box::new(body),
                            cap_start,
                            cap_end,
                        },
                        quantifiable,
                    ))
                }
                Some(x) if x == b'<' as u16 => {
                    self.pos += 1;
                    match self.peek() {
                        Some(y) if y == b'=' as u16 => {
                            self.pos += 1;
                            let cap_start = self.next_capture;
                            let body = self.parse_disjunction()?;
                            let cap_end = self.next_capture;
                            self.expect_rparen()?;
                            // Lookbehind is NEVER quantifiable (even in Annex B).
                            Ok((
                                Node::Lookaround {
                                    positive: true,
                                    behind: true,
                                    body: Box::new(body),
                                    cap_start,
                                    cap_end,
                                },
                                false,
                            ))
                        }
                        Some(y) if y == b'!' as u16 => {
                            self.pos += 1;
                            let cap_start = self.next_capture;
                            let body = self.parse_disjunction()?;
                            let cap_end = self.next_capture;
                            self.expect_rparen()?;
                            Ok((
                                Node::Lookaround {
                                    positive: false,
                                    behind: true,
                                    body: Box::new(body),
                                    cap_start,
                                    cap_end,
                                },
                                false,
                            ))
                        }
                        _ => {
                            let name = self.parse_group_name()?;
                            let idx = self.alloc_capture()?;
                            self.name_to_indices
                                .entry(name.clone())
                                .or_default()
                                .push(idx);
                            self.named_groups.push((idx, name));
                            let body = self.parse_disjunction()?;
                            self.expect_rparen()?;
                            Ok((
                                Node::Capture {
                                    index: idx,
                                    body: Box::new(body),
                                },
                                true,
                            ))
                        }
                    }
                }
                Some(x) if matches!(x as u8, b'i' | b'm' | b's' | b'-') && x < 128 => {
                    let (add, remove) = self.parse_inline_modifiers()?;
                    let outer_flags = self.flags;
                    let inner_flags = Flags((outer_flags.0 | add) & !remove);
                    self.flags = inner_flags;
                    let body_res = self.parse_disjunction();
                    self.flags = outer_flags;
                    let body = body_res?;
                    self.expect_rparen()?;
                    Ok((
                        Node::Modifiers {
                            flags: inner_flags,
                            body: Box::new(body),
                        },
                        true,
                    ))
                }
                _ => Err("Invalid group specifier in regular expression".to_owned()),
            }
        } else {
            let idx = self.alloc_capture()?;
            let body = self.parse_disjunction()?;
            self.expect_rparen()?;
            Ok((
                Node::Capture {
                    index: idx,
                    body: Box::new(body),
                },
                true,
            ))
        };

        self.depth -= 1;
        res
    }

    fn alloc_capture(&mut self) -> Result<u16, String> {
        let idx = self.next_capture;
        if usize::from(idx) > MAX_CAPTURES {
            return Err("Too many capturing groups in regular expression".to_owned());
        }
        self.next_capture += 1;
        Ok(idx)
    }

    fn expect_rparen(&mut self) -> Result<(), String> {
        if self.peek() == Some(b')' as u16) {
            self.pos += 1;
            Ok(())
        } else {
            Err("Unterminated group in regular expression".to_owned())
        }
    }

    /// Parses ES2025 inline modifiers `RegularExpressionModifiers` (`[ims]*(-[ims]*)?:`).
    fn parse_inline_modifiers(&mut self) -> Result<(u8, u8), String> {
        let mut add = 0u8;
        let mut remove = 0u8;
        let mut seen_dash = false;
        while let Some(u) = self.peek() {
            if u == b':' as u16 {
                self.pos += 1;
                if add == 0 && remove == 0 {
                    return Err("Empty modifier group in regular expression".to_owned());
                }
                return Ok((add, remove));
            }
            if u == b'-' as u16 {
                if seen_dash {
                    return Err("Repeated '-' in regular expression modifiers".to_owned());
                }
                seen_dash = true;
                self.pos += 1;
                continue;
            }
            let bit = match u {
                x if x == b'i' as u16 => Flags::IGNORE_CASE,
                x if x == b'm' as u16 => Flags::MULTILINE,
                x if x == b's' as u16 => Flags::DOT_ALL,
                _ => {
                    return Err("Invalid modifier flag in regular expression".to_owned());
                }
            };
            self.pos += 1;
            if seen_dash {
                if (remove & bit) != 0 || (add & bit) != 0 {
                    return Err("Duplicate modifier flag in regular expression".to_owned());
                }
                remove |= bit;
            } else {
                if (add & bit) != 0 {
                    return Err("Duplicate modifier flag in regular expression".to_owned());
                }
                add |= bit;
            }
        }
        Err("Unterminated modifier group in regular expression".to_owned())
    }

    /// Parses `RegExpIdentifierName>` after `<` has already been consumed.
    fn parse_group_name(&mut self) -> Result<String, String> {
        let mut out = String::new();
        let mut first = true;
        loop {
            let Some(u) = self.peek() else {
                return Err("Unterminated capture group name".to_owned());
            };
            if u == b'>' as u16 {
                self.pos += 1;
                if first {
                    return Err("Empty capture group name".to_owned());
                }
                return Ok(out);
            }
            let cp = if u == b'\\' as u16 {
                self.pos += 1;
                if self.peek() != Some(b'u' as u16) {
                    return Err("Invalid escape in capture group name".to_owned());
                }
                self.pos += 1;
                self.parse_unicode_escape_strict()?
            } else {
                let hi = self.next_u16().unwrap();
                if is_lead_surrogate(hi)
                    && let Some(lo) = self.peek()
                    && is_trail_surrogate(lo)
                {
                    self.pos += 1;
                    combine_surrogates(hi, lo)
                } else {
                    u32::from(hi)
                }
            };
            let valid = if first {
                is_id_start(cp)
            } else {
                is_id_continue(cp)
            };
            if !valid {
                return Err("Invalid character in capture group name".to_owned());
            }
            let ch = char::from_u32(cp)
                .ok_or_else(|| "Invalid surrogate in capture group name".to_owned())?;
            out.push(ch);
            first = false;
        }
    }

    /// Parses `\u{H...}` or `\uHHHH` (combining surrogate pairs if followed by `\uDC00..\uDFFF`),
    /// always enforcing strict Unicode syntax (used for `RegExpIdentifierName` and `u`-mode `\u`).
    fn parse_unicode_escape_strict(&mut self) -> Result<u32, String> {
        if self.peek() == Some(b'{' as u16) {
            self.pos += 1;
            let mut val: u32 = 0;
            let mut digits = 0usize;
            while let Some(u) = self.peek() {
                if u == b'}' as u16 {
                    self.pos += 1;
                    if digits == 0 {
                        return Err("Empty \\u{} escape in regular expression".to_owned());
                    }
                    return Ok(val);
                }
                let d = hex_val(u).ok_or_else(|| "Invalid hex digit in \\u{} escape".to_owned())?;
                self.pos += 1;
                digits += 1;
                val = val
                    .checked_mul(16)
                    .and_then(|v| v.checked_add(d))
                    .ok_or_else(|| "Unicode escape value out of range".to_owned())?;
                if val > MAX_CODE_POINT {
                    return Err("Unicode escape value exceeds U+10FFFF".to_owned());
                }
            }
            return Err("Unterminated \\u{} escape in regular expression".to_owned());
        }

        let hi = self
            .parse_hex4()
            .ok_or_else(|| "Invalid \\uXXXX escape in regular expression".to_owned())?;
        if is_lead_surrogate(hi as u16) {
            let saved = self.pos;
            if self.peek() == Some(b'\\' as u16) && self.peek_at(1) == Some(b'u' as u16) {
                self.pos += 2;
                if self.peek() != Some(b'{' as u16)
                    && let Some(lo) = self.parse_hex4()
                    && is_trail_surrogate(lo as u16)
                {
                    return Ok(combine_surrogates(hi as u16, lo as u16));
                }
                self.pos = saved;
            }
        }
        Ok(hi)
    }

    fn parse_hex2(&mut self) -> Option<u32> {
        let a = hex_val(self.peek()?)?;
        let b = hex_val(self.peek_at(1)?)?;
        self.pos += 2;
        Some((a << 4) | b)
    }

    fn parse_hex4(&mut self) -> Option<u32> {
        let a = hex_val(self.peek()?)?;
        let b = hex_val(self.peek_at(1)?)?;
        let c = hex_val(self.peek_at(2)?)?;
        let d = hex_val(self.peek_at(3)?)?;
        self.pos += 4;
        Some((a << 12) | (b << 8) | (c << 4) | d)
    }

    fn parse_atom_escape(&mut self) -> Result<(Node, bool), String> {
        self.pos += 1; // consume '\'
        let Some(u) = self.peek() else {
            return Err("\\ at end of regular expression pattern".to_owned());
        };
        match u {
            x if x == b'b' as u16 => {
                self.pos += 1;
                Ok((Node::AssertWordBoundary { negated: false }, false))
            }
            x if x == b'B' as u16 => {
                self.pos += 1;
                Ok((Node::AssertWordBoundary { negated: true }, false))
            }
            x if x == b'd' as u16 => {
                self.pos += 1;
                Ok((
                    Node::Class {
                        set: charset_digit(),
                        negated: false,
                    },
                    true,
                ))
            }
            x if x == b'D' as u16 => {
                self.pos += 1;
                Ok((
                    Node::Class {
                        set: charset_digit(),
                        negated: true,
                    },
                    true,
                ))
            }
            x if x == b'w' as u16 => {
                self.pos += 1;
                Ok((
                    Node::Class {
                        set: charset_word(self.flags.ignore_case(), self.unicode()),
                        negated: false,
                    },
                    true,
                ))
            }
            x if x == b'W' as u16 => {
                self.pos += 1;
                Ok((
                    Node::Class {
                        set: charset_word(self.flags.ignore_case(), self.unicode()),
                        negated: true,
                    },
                    true,
                ))
            }
            x if x == b's' as u16 => {
                self.pos += 1;
                Ok((
                    Node::Class {
                        set: charset_space(),
                        negated: false,
                    },
                    true,
                ))
            }
            x if x == b'S' as u16 => {
                self.pos += 1;
                Ok((
                    Node::Class {
                        set: charset_space(),
                        negated: true,
                    },
                    true,
                ))
            }
            x if x == b'f' as u16 => {
                self.pos += 1;
                Ok((Node::Char(0x000C), true))
            }
            x if x == b'n' as u16 => {
                self.pos += 1;
                Ok((Node::Char(0x000A), true))
            }
            x if x == b'r' as u16 => {
                self.pos += 1;
                Ok((Node::Char(0x000D), true))
            }
            x if x == b't' as u16 => {
                self.pos += 1;
                Ok((Node::Char(0x0009), true))
            }
            x if x == b'v' as u16 => {
                self.pos += 1;
                Ok((Node::Char(0x000B), true))
            }
            x if x == b'0' as u16 => {
                self.pos += 1;
                if let Some(next) = self.peek()
                    && (b'0' as u16..=b'9' as u16).contains(&next)
                {
                    if self.unicode() {
                        return Err(
                            "Invalid decimal escape \\0 in Unicode regular expression".to_owned()
                        );
                    }
                    // Legacy octal escape starting with 0.
                    self.pos -= 1;
                    let val = self.parse_legacy_octal();
                    return Ok((Node::Char(val), true));
                }
                Ok((Node::Char(0), true))
            }
            x if (b'1' as u16..=b'9' as u16).contains(&x) => {
                let start = self.pos;
                let n = self.parse_decimal_u32();
                if n >= 1 && n <= u32::from(self.total_captures) {
                    return Ok((Node::BackRef(n as u16), true));
                }
                if self.unicode() {
                    return Err(format!(
                        "Invalid backreference \\{n} in Unicode regular expression"
                    ));
                }
                // Annex B fallback: legacy octal escape (0-7) or identity escape ('8' / '9').
                self.pos = start;
                if x <= b'7' as u16 {
                    let val = self.parse_legacy_octal();
                    Ok((Node::Char(val), true))
                } else {
                    self.pos += 1;
                    Ok((Node::Char(u32::from(x)), true))
                }
            }
            x if x == b'k' as u16 => {
                self.pos += 1;
                if self.unicode() || self.has_named_groups {
                    if self.peek() != Some(b'<' as u16) {
                        return Err(
                            "Invalid named backreference \\k in regular expression".to_owned()
                        );
                    }
                    self.pos += 1;
                    let name = self.parse_group_name()?;
                    Ok((Node::NamedBackRef(name), true))
                } else {
                    Ok((Node::Char(u32::from(b'k')), true))
                }
            }
            x if x == b'p' as u16 || x == b'P' as u16 => {
                let negated = x == b'P' as u16;
                self.pos += 1;
                if self.unicode() {
                    let prop = self.parse_unicode_property_escape()?;
                    match prop {
                        UnicodeProp::CodePoints(set) => {
                            if negated {
                                if self.unicode_sets() {
                                    Ok((Node::Class { set, negated: true }, true))
                                } else {
                                    Ok((
                                        Node::Class {
                                            set: set.complement(MAX_CODE_POINT),
                                            negated: false,
                                        },
                                        true,
                                    ))
                                }
                            } else {
                                Ok((
                                    Node::Class {
                                        set,
                                        negated: false,
                                    },
                                    true,
                                ))
                            }
                        }
                        UnicodeProp::Strings { chars, strings } => {
                            if negated {
                                return Err(
                                    "Negated \\P{} cannot be used with a property of strings"
                                        .to_owned(),
                                );
                            }
                            let mut cs = ClassSet::from_prop(chars, strings);
                            if self.flags.ignore_case() {
                                cs = cs.case_fold_unicode();
                            }
                            Ok((cs.into_node(self.flags.ignore_case()), true))
                        }
                    }
                } else {
                    Ok((Node::Char(u32::from(x)), true))
                }
            }
            x if x == b'c' as u16 => {
                self.pos += 1;
                if let Some(next) = self.peek()
                    && is_ascii_letter(next)
                {
                    self.pos += 1;
                    return Ok((Node::Char(u32::from(next % 32)), true));
                }
                if self.unicode() {
                    return Err(
                        "Invalid control escape \\c in Unicode regular expression".to_owned()
                    );
                }
                // Annex B: invalid `\c` becomes literal `\` and leaves `c` unconsumed.
                self.pos -= 1;
                Ok((Node::Char(u32::from(b'\\')), true))
            }
            x if x == b'x' as u16 => {
                self.pos += 1;
                if let Some(val) = self.parse_hex2() {
                    Ok((Node::Char(val), true))
                } else if self.unicode() {
                    Err("Invalid hex escape \\x in Unicode regular expression".to_owned())
                } else {
                    Ok((Node::Char(u32::from(b'x')), true))
                }
            }
            x if x == b'u' as u16 => {
                self.pos += 1;
                if self.unicode() {
                    let cp = self.parse_unicode_escape_strict()?;
                    Ok((Node::Char(cp), true))
                } else if let Some(val) = self.parse_hex4() {
                    Ok((Node::Char(val), true))
                } else {
                    Ok((Node::Char(u32::from(b'u')), true))
                }
            }
            _ => {
                if self.unicode() {
                    if is_syntax_char_or_slash(u) {
                        self.pos += 1;
                        Ok((Node::Char(u32::from(u)), true))
                    } else {
                        Err(format!(
                            "Invalid identity escape \\U+{u:04X} in Unicode regular expression"
                        ))
                    }
                } else {
                    self.pos += 1;
                    Ok((Node::Char(u32::from(u)), true))
                }
            }
        }
    }

    fn parse_char_class(&mut self) -> Result<Node, String> {
        if self.unicode_sets() {
            return self.parse_v_char_class();
        }
        self.pos += 1; // consume '['
        let negated = if self.peek() == Some(b'^' as u16) {
            self.pos += 1;
            true
        } else {
            false
        };

        let mut set = CharSet::new();
        loop {
            let Some(u) = self.peek() else {
                return Err("Unterminated character class '[' in regular expression".to_owned());
            };
            if u == b']' as u16 {
                self.pos += 1;
                break;
            }
            let first = self.parse_class_atom()?;
            if self.peek() == Some(b'-' as u16) && self.peek_at(1) != Some(b']' as u16) {
                if self.peek_at(1).is_none() {
                    return Err("Unterminated character class '[' in regular expression".to_owned());
                }
                self.pos += 1; // consume '-'
                let second = self.parse_class_atom()?;
                match (first, second) {
                    (ClassAtom::Single(a), ClassAtom::Single(b)) => {
                        if a > b {
                            return Err("Range out of order in character class".to_owned());
                        }
                        set.push_range(a, b);
                    }
                    (lhs, rhs) => {
                        if self.unicode() {
                            return Err(
                                "Invalid character class range with class escape in Unicode mode"
                                    .to_owned(),
                            );
                        }
                        // Annex B: treat `-` as literal hyphen when either side is a class escape.
                        add_class_atom(&mut set, lhs);
                        set.push_char(u32::from(b'-'));
                        add_class_atom(&mut set, rhs);
                    }
                }
            } else {
                add_class_atom(&mut set, first);
            }
        }
        set.normalize();
        Ok(Node::Class { set, negated })
    }

    fn parse_class_atom(&mut self) -> Result<ClassAtom, String> {
        let u = self
            .peek()
            .ok_or_else(|| "Unterminated character class in regular expression".to_owned())?;
        if u != b'\\' as u16 {
            let cp = self.next_code_point().unwrap();
            return Ok(ClassAtom::Single(cp));
        }
        self.pos += 1; // consume '\'
        let Some(esc) = self.peek() else {
            return Err("Unterminated escape in character class".to_owned());
        };
        let max_ch = self.max_char();
        match esc {
            x if x == b'd' as u16 => {
                self.pos += 1;
                Ok(ClassAtom::Set(charset_digit()))
            }
            x if x == b'D' as u16 => {
                self.pos += 1;
                Ok(ClassAtom::Set(charset_digit().complement(max_ch)))
            }
            x if x == b'w' as u16 => {
                self.pos += 1;
                Ok(ClassAtom::Set(charset_word(
                    self.flags.ignore_case(),
                    self.unicode(),
                )))
            }
            x if x == b'W' as u16 => {
                self.pos += 1;
                Ok(ClassAtom::Set(
                    charset_word(self.flags.ignore_case(), self.unicode()).complement(max_ch),
                ))
            }
            x if x == b's' as u16 => {
                self.pos += 1;
                Ok(ClassAtom::Set(charset_space()))
            }
            x if x == b'S' as u16 => {
                self.pos += 1;
                Ok(ClassAtom::Set(charset_space().complement(max_ch)))
            }
            x if x == b'b' as u16 => {
                self.pos += 1;
                Ok(ClassAtom::Single(0x0008))
            }
            x if x == b'f' as u16 => {
                self.pos += 1;
                Ok(ClassAtom::Single(0x000C))
            }
            x if x == b'n' as u16 => {
                self.pos += 1;
                Ok(ClassAtom::Single(0x000A))
            }
            x if x == b'r' as u16 => {
                self.pos += 1;
                Ok(ClassAtom::Single(0x000D))
            }
            x if x == b't' as u16 => {
                self.pos += 1;
                Ok(ClassAtom::Single(0x0009))
            }
            x if x == b'v' as u16 => {
                self.pos += 1;
                Ok(ClassAtom::Single(0x000B))
            }
            x if x == b'-' as u16 => {
                self.pos += 1;
                Ok(ClassAtom::Single(u32::from(b'-')))
            }
            x if x == b'0' as u16 => {
                self.pos += 1;
                if let Some(next) = self.peek()
                    && (b'0' as u16..=b'9' as u16).contains(&next)
                {
                    if self.unicode() {
                        return Err("Invalid decimal escape in Unicode character class".to_owned());
                    }
                    self.pos -= 1;
                    let val = self.parse_legacy_octal();
                    return Ok(ClassAtom::Single(val));
                }
                Ok(ClassAtom::Single(0))
            }
            x if (b'1' as u16..=b'9' as u16).contains(&x) => {
                if self.unicode() {
                    return Err("Invalid decimal escape in Unicode character class".to_owned());
                }
                if x <= b'7' as u16 {
                    let val = self.parse_legacy_octal();
                    Ok(ClassAtom::Single(val))
                } else {
                    self.pos += 1;
                    Ok(ClassAtom::Single(u32::from(x)))
                }
            }
            x if x == b'c' as u16 => {
                self.pos += 1;
                if let Some(next) = self.peek()
                    && (is_ascii_letter(next)
                        || (!self.unicode()
                            && ((b'0' as u16..=b'9' as u16).contains(&next)
                                || next == b'_' as u16)))
                {
                    self.pos += 1;
                    return Ok(ClassAtom::Single(u32::from(next % 32)));
                }
                if self.unicode() {
                    return Err("Invalid control escape \\c in Unicode character class".to_owned());
                }
                // Annex B: literal '\', leave 'c' unconsumed.
                self.pos -= 1;
                Ok(ClassAtom::Single(u32::from(b'\\')))
            }
            x if x == b'x' as u16 => {
                self.pos += 1;
                if let Some(val) = self.parse_hex2() {
                    Ok(ClassAtom::Single(val))
                } else if self.unicode() {
                    Err("Invalid hex escape \\x in Unicode character class".to_owned())
                } else {
                    Ok(ClassAtom::Single(u32::from(b'x')))
                }
            }
            x if x == b'u' as u16 => {
                self.pos += 1;
                if self.unicode() {
                    let cp = self.parse_unicode_escape_strict()?;
                    Ok(ClassAtom::Single(cp))
                } else if let Some(val) = self.parse_hex4() {
                    Ok(ClassAtom::Single(val))
                } else {
                    Ok(ClassAtom::Single(u32::from(b'u')))
                }
            }
            x if x == b'p' as u16 || x == b'P' as u16 => {
                let negated = x == b'P' as u16;
                self.pos += 1;
                if self.unicode() {
                    let prop = self.parse_unicode_property_escape()?;
                    match prop {
                        UnicodeProp::CodePoints(set) => {
                            if negated {
                                Ok(ClassAtom::Set(set.complement(MAX_CODE_POINT)))
                            } else {
                                Ok(ClassAtom::Set(set))
                            }
                        }
                        UnicodeProp::Strings { .. } => Err(
                            "Property of strings is only valid in Unicode sets ('v') mode"
                                .to_owned(),
                        ),
                    }
                } else {
                    Ok(ClassAtom::Single(u32::from(x)))
                }
            }
            _ => {
                if self.unicode() {
                    if is_syntax_char_or_slash(esc) || esc == b'-' as u16 {
                        self.pos += 1;
                        Ok(ClassAtom::Single(u32::from(esc)))
                    } else {
                        Err(format!(
                            "Invalid identity escape \\U+{esc:04X} in Unicode character class"
                        ))
                    }
                } else {
                    self.pos += 1;
                    Ok(ClassAtom::Single(u32::from(esc)))
                }
            }
        }
    }

    fn try_parse_quantifier(&mut self) -> Result<Option<(u32, Option<u32>, bool)>, String> {
        let Some(u) = self.peek() else {
            return Ok(None);
        };
        let (min, max) = match u {
            x if x == b'*' as u16 => {
                self.pos += 1;
                (0u32, None)
            }
            x if x == b'+' as u16 => {
                self.pos += 1;
                (1u32, None)
            }
            x if x == b'?' as u16 => {
                self.pos += 1;
                (0u32, Some(1u32))
            }
            x if x == b'{' as u16 => {
                let Some((min_big, max_big, end_pos)) = self.try_parse_braced_quantifier_peek()
                else {
                    if self.unicode() {
                        return Err(
                            "Incomplete quantifier '{' in Unicode regular expression".to_owned()
                        );
                    }
                    return Ok(None);
                };
                self.pos = end_pos;
                if let Some(m) = max_big
                    && min_big > m
                {
                    return Err(
                        "Numbers out of order in {} quantifier in regular expression".to_owned(),
                    );
                }
                let min = min_big.min(u128::from(u32::MAX)) as u32;
                let max = max_big.map(|m| m.min(u128::from(u32::MAX)) as u32);
                (min, max)
            }
            _ => return Ok(None),
        };
        let greedy = if self.peek() == Some(b'?' as u16) {
            self.pos += 1;
            false
        } else {
            true
        };
        Ok(Some((min, max, greedy)))
    }

    /// Peeks whether `self.pos` starts a syntactically valid `{n}`, `{n,}`, or `{n,m}`
    /// quantifier. Returns `(min, max, new_pos)` without mutating `self.pos`.
    fn try_parse_braced_quantifier_peek(&self) -> Option<(u128, Option<u128>, usize)> {
        let mut p = self.pos;
        if self.src.get(p).copied() != Some(b'{' as u16) {
            return None;
        }
        p += 1;
        let (min, after_min) = parse_decimal_u128_at(self.src, p)?;
        p = after_min;
        match self.src.get(p).copied() {
            Some(x) if x == b'}' as u16 => Some((min, Some(min), p + 1)),
            Some(x) if x == b',' as u16 => {
                p += 1;
                if self.src.get(p).copied() == Some(b'}' as u16) {
                    return Some((min, None, p + 1));
                }
                let (max, after_max) = parse_decimal_u128_at(self.src, p)?;
                if self.src.get(after_max).copied() == Some(b'}' as u16) {
                    Some((min, Some(max), after_max + 1))
                } else {
                    None
                }
            }
            _ => None,
        }
    }

    /// Parses `{PropertyExpression}` immediately following `\p` or `\P`.
    fn parse_unicode_property_escape(&mut self) -> Result<UnicodeProp, String> {
        if self.peek() != Some(b'{' as u16) {
            return Err("Invalid Unicode property escape: expected '{'".to_owned());
        }
        self.pos += 1;
        let mut expr = String::new();
        loop {
            let Some(u) = self.peek() else {
                return Err("Unterminated Unicode property escape '\\p{'".to_owned());
            };
            self.pos += 1;
            if u == b'}' as u16 {
                break;
            }
            if u > 0x7F {
                return Err("Invalid non-ASCII character in Unicode property escape".to_owned());
            }
            expr.push(u as u8 as char);
        }
        lookup_unicode_property(&expr, self.unicode_sets())
            .ok_or_else(|| format!("Invalid Unicode property name or value '{expr}'"))
    }

    /// Parses an ES2024 `v`-mode (`unicodeSets`) character class `[...]` with nested
    /// classes, set intersection (`&&`), set subtraction (`--`), and `\q{...|...}`.
    fn parse_v_char_class(&mut self) -> Result<Node, String> {
        let cs = self.parse_v_class_nested()?;
        Ok(cs.into_node(self.flags.ignore_case()))
    }

    fn parse_v_class_nested(&mut self) -> Result<ClassSet, String> {
        self.depth += 1;
        if self.depth > MAX_NESTING {
            return Err("Regular expression class nesting too deep".to_owned());
        }
        let res = (|| {
            self.pos += 1; // consume '['
            let negated = if self.peek() == Some(b'^' as u16) {
                self.pos += 1;
                true
            } else {
                false
            };

            if self.peek() == Some(b']' as u16) {
                self.pos += 1;
                let mut empty = ClassSet::empty();
                if negated {
                    empty.chars = CharSet::from_ranges(vec![(0, MAX_CODE_POINT)]);
                }
                return Ok(empty);
            }

            let first = self.parse_v_union_or_operand()?;
            let mut acc = if let VOperand::SingleChar(c) = &first
                && self.peek() == Some(b'-' as u16)
                && self.peek_at(1) != Some(b'-' as u16)
            {
                // Range `a-b` forces ClassUnion mode!
                let start_cp = *c;
                self.pos += 1; // consume '-'
                let end_cp = self.parse_v_range_end()?;
                if start_cp > end_cp {
                    return Err("Range out of order in character class".to_owned());
                }
                let mut set = CharSet::new();
                set.push_range(start_cp, end_cp);
                set.normalize();
                let cs = self.v_maybe_fold(ClassSet::from_chars(set));
                self.parse_v_union_tail(cs)?
            } else if self.peek() == Some(b'-' as u16) && self.peek_at(1) == Some(b'-' as u16) {
                let mut cur = self.v_operand_to_set(first);
                while self.peek() == Some(b'-' as u16) && self.peek_at(1) == Some(b'-' as u16) {
                    self.pos += 2; // consume '--'
                    let rhs_op = self.parse_v_union_or_operand()?;
                    let rhs = self.v_operand_to_set(rhs_op);
                    cur = cur.subtract(&rhs);
                }
                if self.peek() != Some(b']' as u16) {
                    return Err(
                        "Invalid set operation in character class: expected ']' after '--'"
                            .to_owned(),
                    );
                }
                self.pos += 1; // consume ']'
                cur
            } else if self.peek() == Some(b'&' as u16) && self.peek_at(1) == Some(b'&' as u16) {
                let mut cur = self.v_operand_to_set(first);
                while self.peek() == Some(b'&' as u16) && self.peek_at(1) == Some(b'&' as u16) {
                    self.pos += 2; // consume '&&'
                    let rhs_op = self.parse_v_union_or_operand()?;
                    let rhs = self.v_operand_to_set(rhs_op);
                    cur = cur.intersect(&rhs);
                }
                if self.peek() != Some(b']' as u16) {
                    return Err(
                        "Invalid set operation in character class: expected ']' after '&&'"
                            .to_owned(),
                    );
                }
                self.pos += 1; // consume ']'
                cur
            } else {
                let init = self.v_operand_to_set(first);
                self.parse_v_union_tail(init)?
            };

            if negated {
                if !acc.strings.is_empty() {
                    return Err(
                        "Negated character class cannot contain strings in Unicode sets mode"
                            .to_owned(),
                    );
                }
                acc.chars = acc.chars.complement(MAX_CODE_POINT);
            }
            Ok(acc)
        })();
        self.depth -= 1;
        res
    }

    fn parse_v_union_tail(&mut self, mut acc: ClassSet) -> Result<ClassSet, String> {
        loop {
            let Some(u) = self.peek() else {
                return Err("Unterminated character class '[' in regular expression".to_owned());
            };
            if u == b']' as u16 {
                self.pos += 1;
                return Ok(acc);
            }
            if (u == b'-' as u16 && self.peek_at(1) == Some(b'-' as u16))
                || (u == b'&' as u16 && self.peek_at(1) == Some(b'&' as u16))
            {
                return Err(
                    "Invalid set operation in character class: cannot mix union with '--' or '&&'"
                        .to_owned(),
                );
            }
            let op = self.parse_v_union_or_operand()?;
            if let VOperand::SingleChar(start_cp) = op {
                if self.peek() == Some(b'-' as u16) && self.peek_at(1) != Some(b'-' as u16) {
                    self.pos += 1; // consume '-'
                    let end_cp = self.parse_v_range_end()?;
                    if start_cp > end_cp {
                        return Err("Range out of order in character class".to_owned());
                    }
                    let mut set = CharSet::new();
                    set.push_range(start_cp, end_cp);
                    set.normalize();
                    acc = acc.union(&self.v_maybe_fold(ClassSet::from_chars(set)));
                } else {
                    acc = acc.union(&self.v_operand_to_set(VOperand::SingleChar(start_cp)));
                }
            } else {
                if self.peek() == Some(b'-' as u16) && self.peek_at(1) != Some(b'-' as u16) {
                    return Err(
                        "Invalid character class range with non-character operand in 'v' mode"
                            .to_owned(),
                    );
                }
                acc = acc.union(&self.v_operand_to_set(op));
            }
        }
    }

    fn parse_v_range_end(&mut self) -> Result<u32, String> {
        match self.parse_v_union_or_operand()? {
            VOperand::SingleChar(c) => Ok(c),
            VOperand::Set(_) => {
                Err("Invalid character class range end in Unicode sets mode".to_owned())
            }
        }
    }

    fn v_maybe_fold(&self, cs: ClassSet) -> ClassSet {
        if self.flags.ignore_case() {
            cs.case_fold_unicode()
        } else {
            cs
        }
    }

    fn v_operand_to_set(&self, op: VOperand) -> ClassSet {
        match op {
            VOperand::SingleChar(c) => {
                let mut set = CharSet::new();
                set.push_char(c);
                self.v_maybe_fold(ClassSet::from_chars(set))
            }
            VOperand::Set(cs) => cs,
        }
    }

    fn parse_v_union_or_operand(&mut self) -> Result<VOperand, String> {
        let Some(u) = self.peek() else {
            return Err("Unterminated character class '[' in regular expression".to_owned());
        };
        if u == b'[' as u16 {
            return Ok(VOperand::Set(self.parse_v_class_nested()?));
        }
        if u == b'\\' as u16 {
            return self.parse_v_escape();
        }
        if is_v_class_syntax_char(u) {
            return Err(format!(
                "Invalid unescaped character U+{u:04X} in Unicode sets character class"
            ));
        }
        if is_v_double_punctuator_char(u) && self.peek_at(1) == Some(u) {
            return Err(format!(
                "Invalid reserved double punctuator in Unicode sets character class (U+{u:04X})"
            ));
        }
        let cp = self.next_code_point().unwrap();
        Ok(VOperand::SingleChar(cp))
    }

    fn parse_v_escape(&mut self) -> Result<VOperand, String> {
        self.pos += 1; // consume '\'
        let Some(esc) = self.peek() else {
            return Err("Unterminated escape in Unicode sets character class".to_owned());
        };
        match esc {
            x if x == b'd' as u16 => {
                self.pos += 1;
                Ok(VOperand::Set(
                    self.v_maybe_fold(ClassSet::from_chars(charset_digit())),
                ))
            }
            x if x == b'D' as u16 => {
                self.pos += 1;
                let base = self.v_maybe_fold(ClassSet::from_chars(charset_digit()));
                Ok(VOperand::Set(ClassSet::from_chars(
                    base.chars.complement(MAX_CODE_POINT),
                )))
            }
            x if x == b'w' as u16 => {
                self.pos += 1;
                Ok(VOperand::Set(self.v_maybe_fold(ClassSet::from_chars(
                    charset_word(self.flags.ignore_case(), true),
                ))))
            }
            x if x == b'W' as u16 => {
                self.pos += 1;
                let base = self.v_maybe_fold(ClassSet::from_chars(charset_word(
                    self.flags.ignore_case(),
                    true,
                )));
                Ok(VOperand::Set(ClassSet::from_chars(
                    base.chars.complement(MAX_CODE_POINT),
                )))
            }
            x if x == b's' as u16 => {
                self.pos += 1;
                Ok(VOperand::Set(
                    self.v_maybe_fold(ClassSet::from_chars(charset_space())),
                ))
            }
            x if x == b'S' as u16 => {
                self.pos += 1;
                let base = self.v_maybe_fold(ClassSet::from_chars(charset_space()));
                Ok(VOperand::Set(ClassSet::from_chars(
                    base.chars.complement(MAX_CODE_POINT),
                )))
            }
            x if x == b'p' as u16 || x == b'P' as u16 => {
                let negated = x == b'P' as u16;
                self.pos += 1;
                let prop = self.parse_unicode_property_escape()?;
                match prop {
                    UnicodeProp::CodePoints(set) => {
                        let base = self.v_maybe_fold(ClassSet::from_chars(set));
                        if negated {
                            Ok(VOperand::Set(ClassSet::from_chars(
                                base.chars.complement(MAX_CODE_POINT),
                            )))
                        } else {
                            Ok(VOperand::Set(base))
                        }
                    }
                    UnicodeProp::Strings { chars, strings } => {
                        if negated {
                            return Err("Negated \\P{} cannot be used with a property of strings"
                                .to_owned());
                        }
                        Ok(VOperand::Set(
                            self.v_maybe_fold(ClassSet::from_prop(chars, strings)),
                        ))
                    }
                }
            }
            x if x == b'q' as u16 => {
                self.pos += 1;
                let cs = self.parse_v_string_disjunction()?;
                Ok(VOperand::Set(self.v_maybe_fold(cs)))
            }
            _ => {
                let cp = self.parse_v_single_escape_after_backslash(esc)?;
                Ok(VOperand::SingleChar(cp))
            }
        }
    }

    fn parse_v_single_escape_after_backslash(&mut self, esc: u16) -> Result<u32, String> {
        match esc {
            x if x == b'b' as u16 => {
                self.pos += 1;
                Ok(0x0008)
            }
            x if x == b'f' as u16 => {
                self.pos += 1;
                Ok(0x000C)
            }
            x if x == b'n' as u16 => {
                self.pos += 1;
                Ok(0x000A)
            }
            x if x == b'r' as u16 => {
                self.pos += 1;
                Ok(0x000D)
            }
            x if x == b't' as u16 => {
                self.pos += 1;
                Ok(0x0009)
            }
            x if x == b'v' as u16 => {
                self.pos += 1;
                Ok(0x000B)
            }
            x if x == b'0' as u16 => {
                self.pos += 1;
                if let Some(next) = self.peek()
                    && (b'0' as u16..=b'9' as u16).contains(&next)
                {
                    return Err("Invalid decimal escape in Unicode sets character class".to_owned());
                }
                Ok(0)
            }
            x if x == b'c' as u16 => {
                self.pos += 1;
                if let Some(next) = self.peek()
                    && is_ascii_letter(next)
                {
                    self.pos += 1;
                    Ok(u32::from(next % 32))
                } else {
                    Err("Invalid control escape \\c in Unicode sets character class".to_owned())
                }
            }
            x if x == b'x' as u16 => {
                self.pos += 1;
                self.parse_hex2().ok_or_else(|| {
                    "Invalid hex escape \\x in Unicode sets character class".to_owned()
                })
            }
            x if x == b'u' as u16 => {
                self.pos += 1;
                self.parse_unicode_escape_strict()
            }
            _ => {
                if is_syntax_char_or_slash(esc) || is_v_reserved_punctuator(esc) {
                    self.pos += 1;
                    Ok(u32::from(esc))
                } else {
                    Err(format!(
                        "Invalid identity escape \\U+{esc:04X} in Unicode sets character class"
                    ))
                }
            }
        }
    }

    /// Parses `{alt1|alt2|...}` immediately following `\q` inside a `v`-mode class.
    fn parse_v_string_disjunction(&mut self) -> Result<ClassSet, String> {
        if self.peek() != Some(b'{' as u16) {
            return Err("Invalid \\q escape: expected '{'".to_owned());
        }
        self.pos += 1;
        let mut chars = CharSet::new();
        let mut strings: BTreeSet<Vec<u32>> = BTreeSet::new();
        let mut cur: Vec<u32> = Vec::new();
        loop {
            let Some(u) = self.peek() else {
                return Err("Unterminated \\q{ string disjunction in regular expression".to_owned());
            };
            if u == b'}' as u16 {
                self.pos += 1;
                if cur.len() == 1 {
                    chars.push_char(cur[0]);
                } else {
                    strings.insert(cur);
                }
                break;
            }
            if u == b'|' as u16 {
                self.pos += 1;
                if cur.len() == 1 {
                    chars.push_char(cur[0]);
                } else {
                    strings.insert(std::mem::take(&mut cur));
                }
                cur.clear();
                continue;
            }
            if u == b'\\' as u16 {
                self.pos += 1;
                let Some(esc) = self.peek() else {
                    return Err("Unterminated escape inside \\q{...}".to_owned());
                };
                let cp = self.parse_v_single_escape_after_backslash(esc)?;
                cur.push(cp);
                continue;
            }
            if is_v_class_syntax_char(u) {
                return Err(format!(
                    "Invalid unescaped character U+{u:04X} inside \\q{{...}}"
                ));
            }
            if is_v_double_punctuator_char(u) && self.peek_at(1) == Some(u) {
                return Err(format!(
                    "Invalid reserved double punctuator inside \\q{{...}} (U+{u:04X})"
                ));
            }
            cur.push(self.next_code_point().unwrap());
        }
        chars.normalize();
        Ok(ClassSet { chars, strings })
    }

    fn parse_decimal_u32(&mut self) -> u32 {
        let mut val: u32 = 0;
        while let Some(u) = self.peek() {
            if (b'0' as u16..=b'9' as u16).contains(&u) {
                self.pos += 1;
                val = val
                    .saturating_mul(10)
                    .saturating_add(u32::from(u - b'0' as u16));
            } else {
                break;
            }
        }
        val
    }

    /// Parses up to 3 octal digits (`0..=7`) with value `<= 0o377` (255).
    fn parse_legacy_octal(&mut self) -> u32 {
        let mut val: u32 = 0;
        for _ in 0..3 {
            let Some(u) = self.peek() else {
                break;
            };
            if !(b'0' as u16..=b'7' as u16).contains(&u) {
                break;
            }
            let next_val = val * 8 + u32::from(u - b'0' as u16);
            if next_val > 255 {
                break;
            }
            self.pos += 1;
            val = next_val;
        }
        val
    }
}

fn add_class_atom(set: &mut CharSet, atom: ClassAtom) {
    match atom {
        ClassAtom::Single(c) => set.push_char(c),
        ClassAtom::Set(s) => set.extend_set(&s),
    }
}

fn parse_decimal_u128_at(src: &[u16], mut pos: usize) -> Option<(u128, usize)> {
    let start = pos;
    let mut val: u128 = 0;
    while let Some(&u) = src.get(pos) {
        if (b'0' as u16..=b'9' as u16).contains(&u) {
            val = val
                .saturating_mul(10)
                .saturating_add(u128::from(u - b'0' as u16));
            pos += 1;
        } else {
            break;
        }
    }
    if pos == start { None } else { Some((val, pos)) }
}

#[inline]
fn hex_val(u: u16) -> Option<u32> {
    match u {
        0x30..=0x39 => Some(u32::from(u - 0x30)),
        0x41..=0x46 => Some(u32::from(u - 0x41 + 10)),
        0x61..=0x66 => Some(u32::from(u - 0x61 + 10)),
        _ => None,
    }
}

#[inline]
fn is_ascii_letter(u: u16) -> bool {
    (0x41..=0x5A).contains(&u) || (0x61..=0x7A).contains(&u)
}

#[inline]
fn is_syntax_char_or_slash(u: u16) -> bool {
    matches!(
        u,
        0x24 // '$'
        | 0x28 // '('
        | 0x29 // ')'
        | 0x2A // '*'
        | 0x2B // '+'
        | 0x2E // '.'
        | 0x2F // '/'
        | 0x3F // '?'
        | 0x5B // '['
        | 0x5C // '\'
        | 0x5D // ']'
        | 0x5E // '^'
        | 0x7B // '{'
        | 0x7C // '|'
        | 0x7D // '}'
    )
}

/// ES2024 `ClassSetSyntaxCharacter`: `(` `)` `[` `]` `{` `}` `/` `-` `\` `|`
#[inline]
fn is_v_class_syntax_char(u: u16) -> bool {
    matches!(
        u,
        0x28 | 0x29 | 0x2D | 0x2F | 0x5B | 0x5C | 0x5D | 0x7B | 0x7C | 0x7D
    )
}

/// ES2024 `ClassSetReservedDoublePunctuator` characters (`&&`, `!!`, ..., `~~`).
#[inline]
fn is_v_double_punctuator_char(u: u16) -> bool {
    matches!(
        u,
        0x21 | 0x23
            | 0x24
            | 0x25
            | 0x26
            | 0x2A
            | 0x2B
            | 0x2C
            | 0x2E
            | 0x3A
            | 0x3B
            | 0x3C
            | 0x3D
            | 0x3E
            | 0x3F
            | 0x40
            | 0x5E
            | 0x60
            | 0x7E
    )
}

/// ES2024 `ClassSetReservedPunctuator` valid after `\` in `v`-mode classes.
#[inline]
fn is_v_reserved_punctuator(u: u16) -> bool {
    matches!(
        u,
        0x21 | 0x23
            | 0x25
            | 0x26
            | 0x2C
            | 0x2D
            | 0x3A
            | 0x3B
            | 0x3C
            | 0x3D
            | 0x3E
            | 0x40
            | 0x60
            | 0x7E
    )
}

enum VOperand {
    SingleChar(u32),
    Set(ClassSet),
}

/// ES2024 `v`-mode character-and-string set: single code points live in `chars`
/// and empty / multi-code-point strings (`len != 1`) live in `strings`.
#[derive(Clone, Debug)]
struct ClassSet {
    chars: CharSet,
    strings: BTreeSet<Vec<u32>>,
}

impl ClassSet {
    fn empty() -> Self {
        Self {
            chars: CharSet::new(),
            strings: BTreeSet::new(),
        }
    }

    fn from_chars(chars: CharSet) -> Self {
        Self {
            chars,
            strings: BTreeSet::new(),
        }
    }

    fn from_prop(chars: CharSet, seqs: Vec<Vec<u32>>) -> Self {
        let mut strings = BTreeSet::new();
        for s in seqs {
            if s.len() != 1 {
                strings.insert(s);
            }
        }
        Self { chars, strings }
    }

    fn case_fold_unicode(&self) -> Self {
        let chars = self.chars.canonicalize_set(true);
        let mut strings = BTreeSet::new();
        for s in &self.strings {
            strings.insert(s.iter().map(|&cp| canonicalize(cp, true)).collect());
        }
        Self { chars, strings }
    }

    fn union(&self, other: &Self) -> Self {
        let chars = self.chars.union(&other.chars);
        let mut strings = self.strings.clone();
        strings.extend(other.strings.iter().cloned());
        Self { chars, strings }
    }

    fn intersect(&self, other: &Self) -> Self {
        let chars = self.chars.intersect(&other.chars);
        let strings: BTreeSet<Vec<u32>> =
            self.strings.intersection(&other.strings).cloned().collect();
        Self { chars, strings }
    }

    fn subtract(&self, other: &Self) -> Self {
        let chars = self.chars.subtract(&other.chars);
        let strings: BTreeSet<Vec<u32>> =
            self.strings.difference(&other.strings).cloned().collect();
        Self { chars, strings }
    }

    fn into_node(self, pre_canonicalized: bool) -> Node {
        let make_class = |set: CharSet| {
            if pre_canonicalized {
                Node::CanonicalClass(set)
            } else {
                Node::Class {
                    set,
                    negated: false,
                }
            }
        };
        if self.strings.is_empty() {
            return make_class(self.chars);
        }
        // ECMA-262 22.2.2.8.1: try longest strings first, then single code points,
        // then empty string last.
        let mut has_empty = false;
        let mut multi: Vec<Vec<u32>> = Vec::new();
        for s in self.strings {
            if s.is_empty() {
                has_empty = true;
            } else {
                multi.push(s);
            }
        }
        multi.sort_by(|a, b| b.len().cmp(&a.len()).then_with(|| a.cmp(b)));

        let mut alts: Vec<Node> = Vec::with_capacity(multi.len() + 2);
        for s in multi {
            alts.push(Node::Seq(s.into_iter().map(Node::Char).collect()));
        }
        if !self.chars.ranges.is_empty() {
            alts.push(make_class(self.chars));
        }
        if has_empty {
            alts.push(Node::Empty);
        }
        if alts.len() == 1 {
            alts.pop().unwrap()
        } else {
            Node::Alt(alts)
        }
    }
}
