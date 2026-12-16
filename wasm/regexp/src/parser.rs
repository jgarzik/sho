//! ECMAScript ES2022 + Annex B (non-`u`) regular expression pattern parser
//! operating directly over UTF-16 code units (`&[u16]`).

use std::collections::HashMap;

use crate::unicode::{
    CharSet, MAX_CODE_POINT, MAX_CODE_UNIT, charset_digit, charset_space, charset_word,
    combine_surrogates, is_id_continue, is_id_start, is_lead_surrogate, is_trail_surrogate,
};

/// Maximum parenthesis nesting depth before failing cleanly.
const MAX_NESTING: usize = 512;

/// Maximum number of capturing groups supported in one pattern (`u16::MAX - 1`).
const MAX_CAPTURES: usize = 32_767;

/// Validated ES2022 RegExp flags bitmask.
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
    pub fn sticky(self) -> bool {
        (self.0 & Self::STICKY) != 0
    }

    /// Parses and validates an ES2022 flags string (UTF-16 code units).
    pub fn parse(units: &[u16]) -> Result<Self, String> {
        let mut bits: u8 = 0;
        for &u in units {
            let bit = match u {
                0x64 => Self::HAS_INDICES, // 'd'
                0x67 => Self::GLOBAL,      // 'g'
                0x69 => Self::IGNORE_CASE, // 'i'
                0x6D => Self::MULTILINE,   // 'm'
                0x73 => Self::DOT_ALL,     // 's'
                0x75 => Self::UNICODE,     // 'u'
                0x79 => Self::STICKY,      // 'y'
                0x76 => {
                    return Err(
                        "Invalid regular expression flags: 'v' flag is not supported yet"
                            .to_owned(),
                    );
                }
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
        Ok(Self(bits))
    }

    /// Returns canonical alphabetical flags string (`dgimsuy`).
    pub fn to_canonical_string(self) -> String {
        let mut s = String::with_capacity(7);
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
    NamedBackRef(String),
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
        name_to_index: HashMap::new(),
        depth: 0,
    };
    let mut root = parser.parse_disjunction()?;
    if parser.pos < parser.src.len() {
        return Err("Unmatched ')' in regular expression".to_owned());
    }
    // Resolve named backreferences now that all capturing group names are known.
    resolve_named_backrefs(&mut root, &parser.name_to_index)?;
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

fn resolve_named_backrefs(node: &mut Node, names: &HashMap<String, u16>) -> Result<(), String> {
    match node {
        Node::Seq(items) | Node::Alt(items) => {
            for item in items {
                resolve_named_backrefs(item, names)?;
            }
        }
        Node::Capture { body, .. } | Node::Lookaround { body, .. } | Node::Quant { body, .. } => {
            resolve_named_backrefs(body, names)?;
        }
        Node::NamedBackRef(name) => {
            let Some(&idx) = names.get(name.as_str()) else {
                return Err(format!("Invalid named capture referenced: '{name}'"));
            };
            *node = Node::BackRef(idx);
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
    name_to_index: HashMap<String, u16>,
    depth: usize,
}

impl<'a> Parser<'a> {
    #[inline]
    fn unicode(&self) -> bool {
        self.flags.unicode()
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
                            if self.name_to_index.contains_key(&name) {
                                return Err(format!("Duplicate capture group name '{name}'"));
                            }
                            self.name_to_index.insert(name.clone(), idx);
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
                if self.unicode() {
                    return Err(
                        "RegExp Unicode property escapes (\\p{}) are not supported yet".to_owned(),
                    );
                }
                self.pos += 1;
                Ok((Node::Char(u32::from(x)), true))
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
                if self.unicode() {
                    return Err(
                        "RegExp Unicode property escapes (\\p{}) are not supported yet".to_owned(),
                    );
                }
                self.pos += 1;
                Ok(ClassAtom::Single(u32::from(x)))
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
