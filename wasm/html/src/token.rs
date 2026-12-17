//! WHATWG HTML5 tokenizer.
//!
//! Converts normalized UTF-8 HTML input into [`Token`] values across all six
//! content-model states ([`TokenizerMode`]). Named character references resolve
//! via compile-time binary search over [`crate::entities::ENTITIES`] with zero
//! startup initialization or heap allocations.

use crate::entities;

/// WHATWG HTML5 tokenizer state selector.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[repr(u8)]
pub enum TokenizerMode {
    /// Normal HTML data state.
    #[default]
    Data = 0,
    /// RCDATA state (`<title>`, `<textarea>`).
    RcData = 1,
    /// RAWTEXT state (`<style>`, `<xmp>`, `<iframe>`, `<noembed>`, `<noframes>`, `<noscript>`).
    RawText = 2,
    /// Script data state (`<script>`), including escaped comment tracking.
    ScriptData = 3,
    /// Foreign CDATA section state (`<![CDATA[...]]>`).
    Cdata = 4,
    /// Plaintext state (`<plaintext>`), consuming all remaining input as text.
    PlainText = 5,
}

impl TokenizerMode {
    /// Converts a raw ABI integer (`0..=5`) to [`TokenizerMode`].
    #[inline]
    pub const fn from_i32(raw: i32) -> Option<Self> {
        match raw {
            0 => Some(Self::Data),
            1 => Some(Self::RcData),
            2 => Some(Self::RawText),
            3 => Some(Self::ScriptData),
            4 => Some(Self::Cdata),
            5 => Some(Self::PlainText),
            _ => None,
        }
    }
}

/// Token emitted by the HTML5 tokenizer.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Token {
    /// Character data run.
    Text(String),
    /// HTML comment (`<!-- ... -->`) or bogus comment.
    Comment(String),
    /// Processing instruction (`<?target data?>`).
    Pi(String, String),
    /// DOCTYPE token: `(name, public_id, system_id, force_quirks_false)`.
    Doctype(Option<String>, Option<String>, Option<String>, bool),
    /// Start tag: `(lowercase_name, deduplicated_attrs, self_closing)`.
    Start(String, Vec<(String, String)>, bool),
    /// End tag: `lowercase_name`.
    End(String),
}

/// Windows-1252 replacement table for numeric character references `0x80..=0x9F`.
const WINDOWS_1252_C1: [char; 32] = [
    '\u{20AC}', '\u{0081}', '\u{201A}', '\u{0192}', '\u{201E}', '\u{2026}', '\u{2020}', '\u{2021}',
    '\u{02C6}', '\u{2030}', '\u{0160}', '\u{2039}', '\u{0152}', '\u{008D}', '\u{017D}', '\u{008F}',
    '\u{0090}', '\u{2018}', '\u{2019}', '\u{201C}', '\u{201D}', '\u{2022}', '\u{2013}', '\u{2014}',
    '\u{02DC}', '\u{2122}', '\u{0161}', '\u{203A}', '\u{0153}', '\u{009D}', '\u{017E}', '\u{0178}',
];

/// Returns `true` for WHATWG ASCII whitespace (`\t`, `\n`, `\x0C`, `\r`, `' '`).
#[inline]
pub fn is_ascii_whitespace(c: char) -> bool {
    matches!(c, ' ' | '\t' | '\n' | '\r' | '\x0C')
}

/// Normalizes CRLF and lone CR line endings to LF per WHATWG preprocessing.
pub fn normalize(input: &str) -> String {
    if !input.contains('\r') {
        return input.to_owned();
    }
    let mut out = String::with_capacity(input.len());
    let mut chars = input.chars().peekable();
    while let Some(c) = chars.next() {
        if c == '\r' {
            if chars.peek() == Some(&'\n') {
                chars.next();
            }
            out.push('\n');
        } else {
            out.push(c);
        }
    }
    out
}

#[inline]
fn fold_tag_or_attr(s: &str) -> String {
    s.replace('\0', "\u{FFFD}").to_ascii_lowercase()
}

#[inline]
fn starts_ignore_ascii_case(s: &str, prefix: &str) -> bool {
    s.get(..prefix.len())
        .is_some_and(|head| head.eq_ignore_ascii_case(prefix))
}

#[inline]
fn pop_char(s: &mut &str) -> Option<char> {
    let c = s.chars().next()?;
    *s = &s[c.len_utf8()..];
    Some(c)
}

#[inline]
fn take_until<'a>(s: &mut &'a str, stop: impl Fn(char) -> bool) -> &'a str {
    let idx = s.find(stop).unwrap_or(s.len());
    let (head, tail) = s.split_at(idx);
    *s = tail;
    head
}

/// Decodes HTML5 numeric and named character references inside text or
/// attribute values (`in_attr == true`).
pub fn decode_refs(mut s: &str, in_attr: bool) -> String {
    if !s.contains('&') {
        return s.to_owned();
    }
    let mut out = String::with_capacity(s.len());
    while let Some((before, after)) = s.split_once('&') {
        out.push_str(before);
        s = after;
        if let Some(mut num) = s.strip_prefix('#') {
            let radix = if num.starts_with(['x', 'X']) {
                num = &num[1..];
                16
            } else {
                10
            };
            let digits = take_until(&mut num, |c| !c.is_digit(radix));
            if !digits.is_empty() {
                let code = u32::from_str_radix(digits, radix).unwrap_or(0xFFFD);
                let decoded = match code {
                    0 => '\u{FFFD}',
                    0x80..=0x9F => WINDOWS_1252_C1[(code - 0x80) as usize],
                    _ => char::from_u32(code).unwrap_or('\u{FFFD}'),
                };
                out.push(decoded);
                s = num.strip_prefix(';').unwrap_or(num);
                continue;
            }
        } else {
            let max_alnum = s
                .bytes()
                .take(32)
                .take_while(u8::is_ascii_alphanumeric)
                .count();
            let max_end = max_alnum + usize::from(s.as_bytes().get(max_alnum) == Some(&b';'));
            if let Some((len, value)) = (1..=max_end)
                .rev()
                .find_map(|k| entities::lookup(&s[..k]).map(|v| (k, v)))
                && !(in_attr
                    && !s[..len].ends_with(';')
                    && s[len..].starts_with(|c: char| c == '=' || c.is_ascii_alphanumeric()))
            {
                out.push_str(value);
                s = &s[len..];
                continue;
            }
        }
        out.push('&');
    }
    out.push_str(s);
    out
}

fn parse_doctype(mut s: &str) -> Token {
    s = s.trim_start_matches(is_ascii_whitespace);
    let raw_name = take_until(&mut s, |c| is_ascii_whitespace(c) || c == '>');
    let name = (!raw_name.is_empty()).then(|| fold_tag_or_attr(raw_name));
    let mut public_id = None;
    let mut system_id = None;
    s = s.trim_start_matches(is_ascii_whitespace);
    let mut valid = name.is_some();

    if starts_ignore_ascii_case(s, "PUBLIC") || starts_ignore_ascii_case(s, "SYSTEM") {
        let is_public = starts_ignore_ascii_case(s, "PUBLIC");
        s = &s[6..];
        for slot in 0..=usize::from(is_public) {
            s = s.trim_start_matches(is_ascii_whitespace);
            if slot == 1 && s.starts_with('>') {
                break;
            }
            let Some(quote @ ('"' | '\'')) = pop_char(&mut s) else {
                valid = false;
                break;
            };
            let value = take_until(&mut s, |c| c == quote || c == '>').replace('\0', "\u{FFFD}");
            if is_public && slot == 0 {
                public_id = Some(value);
            } else {
                system_id = Some(value);
            }
            if pop_char(&mut s) != Some(quote) {
                valid = false;
                break;
            }
        }
    }

    let trailing = s.trim_start_matches(is_ascii_whitespace);
    valid &= trailing.starts_with('>') || (system_id.is_some() && !trailing.is_empty());
    Token::Doctype(name, public_id, system_id, valid)
}

fn parse_tag(mut s: &str, is_end: bool) -> (Option<Token>, &str) {
    let name = fold_tag_or_attr(take_until(&mut s, |c| {
        is_ascii_whitespace(c) || c == '/' || c == '>'
    }));
    let mut attrs: Vec<(String, String)> = Vec::new();
    loop {
        s = s.trim_start_matches(is_ascii_whitespace);
        if s.is_empty() {
            return (None, s);
        }
        if s.starts_with('>') || s.starts_with("/>") {
            let self_closing = s.starts_with('/');
            let tok = if is_end {
                Token::End(name)
            } else {
                Token::Start(name, attrs, self_closing)
            };
            return (Some(tok), &s[1 + usize::from(self_closing)..]);
        }
        if s.starts_with('/') {
            s = &s[1..];
            continue;
        }
        let key_start = s;
        if s.starts_with('=') {
            s = &s[1..];
        }
        take_until(&mut s, |c| {
            is_ascii_whitespace(c) || matches!(c, '/' | '>' | '=')
        });
        let key = fold_tag_or_attr(&key_start[..key_start.len() - s.len()]);
        s = s.trim_start_matches(is_ascii_whitespace);
        let mut raw_value = "";
        if let Some(rest) = s.strip_prefix('=') {
            s = rest.trim_start_matches(is_ascii_whitespace);
            if let Some(quote @ ('"' | '\'')) = s.chars().next() {
                s = &s[1..];
                raw_value = take_until(&mut s, |c| c == quote);
                pop_char(&mut s);
            } else {
                raw_value = take_until(&mut s, |c| is_ascii_whitespace(c) || c == '>');
            }
        }
        if !attrs.iter().any(|(k, _)| k == &key) {
            attrs.push((key, decode_refs(&raw_value.replace('\0', "\u{FFFD}"), true)));
        }
    }
}

fn parse_comment(s: &str) -> (Token, &str) {
    let (body, rest) = if let Some(rest) = s.strip_prefix('>').or_else(|| s.strip_prefix("->")) {
        ("", rest)
    } else if let Some(close_idx) = s
        .match_indices('>')
        .map(|(idx, _)| idx)
        .find(|&idx| s[..idx].ends_with("--") || s[..idx].ends_with("--!"))
    {
        let trim_len = if s[..close_idx].ends_with("--!") {
            3
        } else {
            2
        };
        (&s[..close_idx - trim_len], &s[close_idx + 1..])
    } else {
        let stripped = s
            .strip_suffix("--!")
            .or_else(|| s.strip_suffix("--"))
            .or_else(|| s.strip_suffix('-'))
            .unwrap_or(s);
        (stripped, "")
    };
    (Token::Comment(body.replace('\0', "\u{FFFD}")), rest)
}

#[inline]
fn is_appropriate_end_tag(s: &str, last_start_tag: &str) -> bool {
    !last_start_tag.is_empty()
        && starts_ignore_ascii_case(s, last_start_tag)
        && s[last_start_tag.len()..].starts_with(|c| is_ascii_whitespace(c) || c == '/' || c == '>')
}

fn has_complete_comment(rest: &str) -> bool {
    rest.starts_with('>')
        || rest.starts_with("->")
        || rest
            .match_indices('>')
            .any(|(idx, _)| rest[..idx].ends_with("--") || rest[..idx].ends_with("--!"))
}

/// Scans the next token from complete (EOF) input `s` in `mode`.
pub fn next<'a>(
    s: &'a str,
    mode: &mut TokenizerMode,
    last_start_tag: &str,
    in_foreign: bool,
) -> (Option<Token>, &'a str) {
    let mut script_escape = 0u8;
    next_streaming(
        s,
        mode,
        &mut script_escape,
        last_start_tag,
        in_foreign,
        true,
    )
}

/// Streaming variant of [`next`] that flushes complete text/script/style runs
/// immediately when `eof == false` while holding only an incomplete trailing
/// tag, comment, entity, or sentinel prefix.
pub fn next_streaming<'a>(
    mut s: &'a str,
    mode: &mut TokenizerMode,
    script_escape: &mut u8,
    last_start_tag: &str,
    in_foreign: bool,
    eof: bool,
) -> (Option<Token>, &'a str) {
    loop {
        if s.is_empty() {
            return (None, s);
        }
        if *mode == TokenizerMode::Cdata {
            if let Some((text, tail)) = s.split_once("]]>") {
                *mode = TokenizerMode::Data;
                return (Some(Token::Text(text.to_owned())), tail);
            }
            if eof {
                *mode = TokenizerMode::Data;
                return (Some(Token::Text(s.to_owned())), "");
            }
            let hold = if s.ends_with("]]") {
                2
            } else if s.ends_with(']') {
                1
            } else {
                0
            };
            let safe = s.len().saturating_sub(hold);
            if safe == 0 {
                return (None, s);
            }
            return (Some(Token::Text(s[..safe].to_owned())), &s[safe..]);
        }
        if *mode != TokenizerMode::Data {
            if *mode == TokenizerMode::PlainText {
                return (Some(Token::Text(s.replace('\0', "\u{FFFD}"))), "");
            }
            let mut esc = *script_escape;
            let mut end = s.len();
            let mut found_close = false;
            for (i, c) in s.char_indices() {
                let tail = &s[i..];
                if c == '<'
                    && tail.starts_with("</")
                    && is_appropriate_end_tag(&tail[2..], last_start_tag)
                    && esc != 2
                {
                    end = i;
                    found_close = true;
                    break;
                }
                if *mode == TokenizerMode::ScriptData {
                    if esc == 0 && tail.starts_with("<!--") {
                        esc = 1;
                    } else if tail.starts_with("-->") {
                        esc = 0;
                    } else if esc == 1
                        && tail.starts_with('<')
                        && is_appropriate_end_tag(&tail[1..], "script")
                    {
                        esc = 2;
                    } else if esc == 2
                        && tail.starts_with("</")
                        && is_appropriate_end_tag(&tail[2..], "script")
                    {
                        esc = 1;
                    }
                }
            }
            if found_close || eof {
                *script_escape = esc;
                if end > 0 {
                    let text = s[..end].replace('\0', "\u{FFFD}");
                    let decoded = if *mode == TokenizerMode::RcData {
                        decode_refs(&text, false)
                    } else {
                        text
                    };
                    return (Some(Token::Text(decoded)), &s[end..]);
                }
                *mode = TokenizerMode::Data;
                *script_escape = 0;
            } else {
                // Streaming non-EOF with no closing tag yet: flush safe prefix.
                let safe = match *mode {
                    TokenizerMode::ScriptData => {
                        let cut = s.floor_char_boundary(s.len().saturating_sub(12));
                        if cut == 0 {
                            return (None, s);
                        }
                        // Advance `script_escape` strictly over the flushed prefix.
                        let mut cur_esc = *script_escape;
                        let prefix = &s[..cut];
                        for (i, _) in prefix.char_indices() {
                            let tail = &s[i..];
                            if cur_esc == 0 && tail.starts_with("<!--") {
                                cur_esc = 1;
                            } else if tail.starts_with("-->") {
                                cur_esc = 0;
                            } else if cur_esc == 1
                                && tail.starts_with('<')
                                && is_appropriate_end_tag(&tail[1..], "script")
                            {
                                cur_esc = 2;
                            } else if cur_esc == 2
                                && tail.starts_with("</")
                                && is_appropriate_end_tag(&tail[2..], "script")
                            {
                                cur_esc = 1;
                            }
                        }
                        *script_escape = cur_esc;
                        cut
                    }
                    TokenizerMode::RawText => {
                        let win_start =
                            s.floor_char_boundary(s.len().saturating_sub(last_start_tag.len() + 4));
                        s[win_start..]
                            .rfind('<')
                            .map_or(s.len(), |rel| win_start + rel)
                    }
                    TokenizerMode::RcData => {
                        let tag_start =
                            s.floor_char_boundary(s.len().saturating_sub(last_start_tag.len() + 4));
                        let amp_start = s.floor_char_boundary(s.len().saturating_sub(36));
                        let lt_pos = s[tag_start..].rfind('<').map(|rel| tag_start + rel);
                        let amp_pos = s[amp_start..].rfind('&').map(|rel| amp_start + rel);
                        match (lt_pos, amp_pos) {
                            (Some(a), Some(b)) => a.min(b),
                            (Some(a), None) => a,
                            (None, Some(b)) => b,
                            (None, None) => s.len(),
                        }
                    }
                    _ => unreachable!(),
                };
                if safe == 0 {
                    return (None, s);
                }
                let text = s[..safe].replace('\0', "\u{FFFD}");
                let decoded = if *mode == TokenizerMode::RcData {
                    decode_refs(&text, false)
                } else {
                    text
                };
                return (Some(Token::Text(decoded)), &s[safe..]);
            }
        }
        if !s.starts_with('<') {
            let text = take_until(&mut s, |c| c == '<');
            if s.is_empty() && !eof {
                let win_start = text.floor_char_boundary(text.len().saturating_sub(36));
                if let Some(rel) = text[win_start..].rfind('&') {
                    let amp = win_start + rel;
                    if amp == 0 {
                        return (None, text);
                    }
                    return (
                        Some(Token::Text(decode_refs(&text[..amp], false))),
                        &text[amp..],
                    );
                }
            }
            return (Some(Token::Text(decode_refs(text, false))), s);
        }
        if !eof {
            // Hold incomplete markup prefixes until more bytes arrive.
            if matches!(s, "<" | "</" | "<!" | "<!-" | "<?") {
                return (None, s);
            }
            if in_foreign && s.len() < 9 && "<![CDATA[".starts_with(s) {
                return (None, s);
            }
            if s.len() < 9 && "<!doctype".starts_with(&s.to_ascii_lowercase()) {
                return (None, s);
            }
        }
        if let Some(rest) = s.strip_prefix("<!--") {
            if !eof && !has_complete_comment(rest) {
                return (None, s);
            }
            let (tok, tail) = parse_comment(rest);
            return (Some(tok), tail);
        }
        if let Some(rest) = s.strip_prefix("<![CDATA[").filter(|_| in_foreign) {
            s = rest;
            *mode = TokenizerMode::Cdata;
            continue;
        }
        if starts_ignore_ascii_case(s, "<!DOCTYPE") {
            if !eof && !s[9..].contains('>') {
                return (None, s);
            }
            let (body, tail) = s[9..]
                .split_once('>')
                .map_or((&s[9..], ""), |(a, b)| (&s[9..10 + a.len()], b));
            return (Some(parse_doctype(body)), tail);
        }
        if s.starts_with("</>") {
            s = &s[3..];
            continue;
        }
        let is_end = s.starts_with("</");
        let rest = &s[1 + usize::from(is_end)..];
        if rest.as_bytes().first().is_some_and(u8::is_ascii_alphabetic) {
            let (tok, tail) = parse_tag(rest, is_end);
            if tok.is_none() && !eof {
                return (None, s);
            }
            return (tok, tail);
        }
        if is_end && rest.is_empty() {
            return (Some(Token::Text("</".to_owned())), "");
        }
        if is_end || s.starts_with("<!") || s.starts_with("<?") {
            if !eof && !s[2..].contains('>') {
                return (None, s);
            }
            let (body, tail) = s[2..].split_once('>').unwrap_or((&s[2..], ""));
            if s.starts_with("<?") {
                if !s.contains('>')
                    && !starts_ignore_ascii_case(body, "xml")
                    && (body.is_empty() || body.starts_with(|c: char| c.is_ascii_alphabetic()))
                {
                    return (None, "");
                }
                let mut trimmed = body.strip_suffix('?').unwrap_or(body);
                let target = take_until(&mut trimmed, |c| is_ascii_whitespace(c) || c == '?');
                if target.starts_with(|c: char| c.is_ascii_alphabetic() || c == '_')
                    && target
                        .chars()
                        .all(|c| c.is_ascii_alphanumeric() || matches!(c, '_' | '-'))
                    && !target.eq_ignore_ascii_case("xml")
                    && !target.eq_ignore_ascii_case("xml-stylesheet")
                {
                    return (
                        Some(Token::Pi(
                            target.to_owned(),
                            trimmed
                                .trim_start_matches(is_ascii_whitespace)
                                .replace('\0', "\u{FFFD}"),
                        )),
                        tail,
                    );
                }
                return (
                    Some(Token::Comment(format!(
                        "?{}",
                        body.replace('\0', "\u{FFFD}")
                    ))),
                    tail,
                );
            }
            return (Some(Token::Comment(body.replace('\0', "\u{FFFD}"))), tail);
        }
        return (Some(Token::Text("<".to_owned())), &s[1..]);
    }
}
