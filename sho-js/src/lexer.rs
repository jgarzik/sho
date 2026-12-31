//! ES6+ lexical analyzer with Automatic Semicolon Insertion (ASI) line-break
//! tracking and template-literal interpolation support.

use crate::error::{CompileError, CompileResult};
use crate::js_string::JsString;

#[derive(Clone, Debug, PartialEq)]
pub enum TokenKind {
    // Literals & identifiers
    Ident(String),
    PrivateIdent(String),
    Number(f64),
    BigInt(String),
    Str(JsString),
    RegExp(String, String),
    /// `` `...` `` with no `${...}` interpolation (`(cooked, raw)`).
    TemplateNoSub(Option<JsString>, JsString),
    /// `` `...${ `` start of an interpolated template literal (`(cooked, raw)`).
    TemplateHead(Option<JsString>, JsString),
    /// `` }...${ `` middle chunk between `${...}` expressions (`(cooked, raw)`).
    TemplateMiddle(Option<JsString>, JsString),
    /// `` }...` `` closing chunk after the last `${...}` expression (`(cooked, raw)`).
    TemplateTail(Option<JsString>, JsString),

    // Keywords
    Var,
    Let,
    Const,
    Function,
    Return,
    If,
    Else,
    While,
    Do,
    For,
    In,
    Break,
    Continue,
    Switch,
    Case,
    Default,
    Try,
    Catch,
    Finally,
    Throw,
    New,
    This,
    Super,
    Class,
    Extends,
    Typeof,
    Void,
    Delete,
    Instanceof,
    True,
    False,
    Null,
    Debugger,
    Import,
    Export,

    // Punctuators
    LParen,
    RParen,
    LBrace,
    RBrace,
    LBracket,
    RBracket,
    Semi,
    Comma,
    Colon,
    Question,
    QuestionDot,
    Nullish,
    NullishAssign,
    Dot,
    DotDotDot,
    Arrow,
    Assign,
    Plus,
    Minus,
    Star,
    StarStar,
    Slash,
    Percent,
    PlusPlus,
    MinusMinus,
    PlusAssign,
    MinusAssign,
    StarAssign,
    StarStarAssign,
    SlashAssign,
    PercentAssign,
    Eq,
    StrictEq,
    Neq,
    StrictNeq,
    Lt,
    Le,
    Gt,
    Ge,
    Shl,
    Shr,
    UShr,
    ShlAssign,
    ShrAssign,
    UShrAssign,
    Amp,
    Pipe,
    Caret,
    Tilde,
    Bang,
    AmpAssign,
    PipeAssign,
    CaretAssign,
    And,
    Or,
    AndAssign,
    OrAssign,

    Eof,
}

#[derive(Clone, Debug)]
pub struct Token {
    pub kind: TokenKind,
    /// True if one or more line terminators occurred between the previous token and this one.
    pub newline_before: bool,
    /// True if an `Ident` token contained a `\uXXXX` or `\u{...}` Unicode escape
    /// (preventing it from acting as a contextual keyword like `async`/`await`/`of`).
    pub escaped_ident: bool,
    /// Strictness is known only when the parser consumes this literal.
    pub legacy_escape: bool,
    /// Byte offset of the first byte of this token in the lexed source slice.
    pub start: u32,
    /// Exclusive end byte offset of this token in the lexed source slice.
    pub end: u32,
}

pub struct Lexer<'a> {
    src: &'a str,
    bytes: &'a [u8],
    pos: usize,
    /// Stack of open brace depths for active `${...}` template expressions.
    template_brace_stack: Vec<usize>,
    brace_depth: usize,
    /// True when `/` at the current position begins a RegExp literal rather than division.
    allow_regexp: bool,
    /// True when the next statement-level `{` or `function`/`class` is in statement position.
    at_stmt_start: bool,
    /// True immediately after `.` or `?.` (so keywords are property identifiers).
    prev_was_dot: bool,
    /// True immediately after `if`, `while`, `for`, or `with` (non-member).
    prev_is_stmt_paren_kw: bool,
    /// Pending `(paren_depth, is_stmt_decl)` for a `function`/`class` awaiting its body `{`.
    pending_fn_class_stmt_brace: Option<(usize, bool)>,
    /// Per-open-`(` flag: true if `/` after the matching `)` starts a RegExp literal.
    paren_stack: Vec<bool>,
    /// Per-open-non-template-`{` flag: true if `/` after the matching `}` starts a RegExp literal.
    brace_stack: Vec<bool>,
}

impl<'a> Lexer<'a> {
    pub fn new(src: &'a str) -> Self {
        let bytes = src.as_bytes();
        let mut pos = 0usize;
        // Allow UTF-8 BOM at byte 0.
        if src.starts_with('\u{FEFF}') {
            pos += 3;
        }
        // Allow POSIX `#!` hashbang on line 1 (ECMA-262 HashbangComment).
        if src[pos..].starts_with("#!") {
            while let Some(&b) = bytes.get(pos) {
                pos += 1;
                if b == b'\n' || b == b'\r' {
                    break;
                }
            }
        }
        Self {
            src,
            bytes,
            pos,
            template_brace_stack: Vec::new(),
            brace_depth: 0,
            allow_regexp: true,
            at_stmt_start: true,
            prev_was_dot: false,
            prev_is_stmt_paren_kw: false,
            pending_fn_class_stmt_brace: None,
            paren_stack: Vec::new(),
            brace_stack: Vec::new(),
        }
    }

    #[inline]
    fn peek(&self) -> Option<u8> {
        self.bytes.get(self.pos).copied()
    }

    #[inline]
    fn peek_at(&self, offset: usize) -> Option<u8> {
        self.bytes.get(self.pos + offset).copied()
    }

    #[inline]
    fn peek_char(&self) -> Option<char> {
        self.src[self.pos..].chars().next()
    }

    #[inline]
    fn bump_char(&mut self) -> Option<char> {
        let ch = self.peek_char()?;
        self.pos += ch.len_utf8();
        Some(ch)
    }

    /// Lexes and returns the next token on demand (streaming cursor, zero
    /// upfront token-vector allocation).
    pub fn next_token(&mut self) -> CompileResult<Token> {
        let newline_before = self.skip_ws_and_comments()?;
        let start = self.pos as u32;
        let Some(b) = self.peek() else {
            return Ok(Token {
                kind: TokenKind::Eof,
                newline_before,
                escaped_ident: false,
                legacy_escape: false,
                start,
                end: start,
            });
        };

        let mut escaped_ident = false;
        let mut legacy_escape = false;
        let kind = match b {
            b'\'' | b'"' => self.lex_string(b, &mut legacy_escape)?,
            b'`' => self.lex_template_chunk(true)?,
            b'/' if self.allow_regexp => self.lex_regexp()?,
            b'0'..=b'9' => self.lex_number()?,
            b'.' if self.peek_at(1).is_some_and(|c| c.is_ascii_digit()) => self.lex_number()?,
            b'{' => {
                self.pos += 1;
                self.brace_depth += 1;
                let is_block = if let Some((p_depth, b_flag)) = self.pending_fn_class_stmt_brace
                    && p_depth == self.paren_stack.len()
                {
                    self.pending_fn_class_stmt_brace = None;
                    b_flag
                } else {
                    // `{` at statement start or immediately after `)` (method/block body) is a block.
                    self.at_stmt_start || !self.allow_regexp
                };
                self.brace_stack.push(is_block);
                TokenKind::LBrace
            }
            b'}' => {
                if self.template_brace_stack.last().copied() == Some(self.brace_depth) {
                    self.template_brace_stack.pop();
                    self.brace_depth -= 1;
                    self.lex_template_chunk(false)?
                } else {
                    self.pos += 1;
                    self.brace_depth = self.brace_depth.saturating_sub(1);
                    TokenKind::RBrace
                }
            }
            b'#' => self.lex_private_ident()?,
            _ if is_ident_start_byte(b) || b == b'\\' || b >= 0x80 => {
                let (k, esc) = self.lex_ident_or_keyword()?;
                escaped_ident = esc;
                k
            }
            _ => self.lex_punct()?,
        };
        self.update_regexp_context(&kind, newline_before, escaped_ident);
        Ok(Token {
            kind,
            newline_before,
            escaped_ident,
            legacy_escape,
            start,
            end: self.pos as u32,
        })
    }

    fn lex_regexp(&mut self) -> CompileResult<TokenKind> {
        self.pos += 1; // opening '/'
        let mut pattern = String::new();
        let mut in_class = false;
        let mut closed = false;
        while let Some(ch) = self.bump_char() {
            match ch {
                '\n' | '\r' | '\u{2028}' | '\u{2029}' => {
                    return Err(CompileError::syntax(
                        "unterminated regular expression literal",
                    ));
                }
                '\\' => {
                    let Some(esc) = self.bump_char() else {
                        return Err(CompileError::syntax(
                            "unterminated regular expression literal",
                        ));
                    };
                    if matches!(esc, '\n' | '\r' | '\u{2028}' | '\u{2029}') {
                        return Err(CompileError::syntax(
                            "unterminated regular expression literal",
                        ));
                    }
                    pattern.push('\\');
                    pattern.push(esc);
                }
                '[' if !in_class => {
                    in_class = true;
                    pattern.push('[');
                }
                ']' if in_class => {
                    in_class = false;
                    pattern.push(']');
                }
                '/' if !in_class => {
                    closed = true;
                    break;
                }
                _ => pattern.push(ch),
            }
        }
        if !closed {
            return Err(CompileError::syntax(
                "unterminated regular expression literal",
            ));
        }
        let mut flags = String::new();
        while let Some(ch) = self.peek_char() {
            if ch == '\\' {
                return Err(CompileError::syntax(
                    "invalid Unicode escape in regular expression flags".to_owned(),
                ));
            }
            if is_ident_continue_char(ch) {
                self.pos += ch.len_utf8();
                flags.push(ch);
            } else {
                break;
            }
        }
        Ok(TokenKind::RegExp(pattern, flags))
    }

    fn update_regexp_context(
        &mut self,
        kind: &TokenKind,
        newline_before: bool,
        escaped_ident: bool,
    ) {
        let was_dot = self.prev_was_dot;
        let was_stmt_paren_kw = self.prev_is_stmt_paren_kw;
        let prev_allow = self.allow_regexp;
        let prev_stmt_start = self.at_stmt_start;
        self.prev_was_dot = matches!(kind, TokenKind::Dot | TokenKind::QuestionDot);
        self.prev_is_stmt_paren_kw = false;

        if was_dot {
            // Member property name (e.g., `obj.return / 2` or `obj.if / 2`): always ends expr.
            self.allow_regexp = false;
            self.at_stmt_start = false;
            return;
        }

        match kind {
            // Literals and primary values: followed by division.
            TokenKind::Number(_)
            | TokenKind::BigInt(_)
            | TokenKind::Str(_)
            | TokenKind::RegExp(_, _)
            | TokenKind::TemplateNoSub(_, _)
            | TokenKind::TemplateTail(_, _)
            | TokenKind::True
            | TokenKind::False
            | TokenKind::Null
            | TokenKind::This
            | TokenKind::Super
            | TokenKind::PrivateIdent(_)
            | TokenKind::RBracket => {
                self.allow_regexp = false;
                self.at_stmt_start = false;
            }
            TokenKind::Ident(s) => {
                if !escaped_ident && s == "with" {
                    self.prev_is_stmt_paren_kw = true;
                    self.allow_regexp = false;
                    self.at_stmt_start = false;
                } else if !escaped_ident && (s == "yield" || s == "await") && prev_allow {
                    // `yield /re/` or `await /re/` in expression position expects an expression.
                    self.allow_regexp = true;
                    self.at_stmt_start = false;
                } else if !escaped_ident && s == "async" && prev_stmt_start {
                    // Preserve `at_stmt_start` for `async function f() {} /re/`.
                    self.allow_regexp = false;
                    self.at_stmt_start = true;
                } else {
                    self.allow_regexp = false;
                    self.at_stmt_start = false;
                }
            }
            // Template interpolation opens an expression.
            TokenKind::TemplateHead(..) | TokenKind::TemplateMiddle(..) => {
                self.allow_regexp = true;
                self.at_stmt_start = false;
            }
            // Statement-header keywords expecting `(...)` then a statement.
            TokenKind::If | TokenKind::While | TokenKind::For => {
                self.prev_is_stmt_paren_kw = true;
                self.allow_regexp = false;
                self.at_stmt_start = false;
            }
            // `switch`/`catch`: their `(...)` is followed by a statement block `{`.
            TokenKind::Switch | TokenKind::Catch => {
                self.prev_is_stmt_paren_kw = true;
                self.allow_regexp = false;
                self.at_stmt_start = false;
            }
            // `function` / `class`: declaration if at statement start, expression otherwise.
            TokenKind::Function | TokenKind::Class => {
                self.pending_fn_class_stmt_brace =
                    Some((self.paren_stack.len(), self.at_stmt_start));
                self.allow_regexp = false;
                self.at_stmt_start = false;
            }
            TokenKind::LParen => {
                self.paren_stack.push(was_stmt_paren_kw);
                self.allow_regexp = true;
                self.at_stmt_start = false;
            }
            TokenKind::RParen => {
                let is_stmt_header = self.paren_stack.pop().unwrap_or(false);
                self.allow_regexp = is_stmt_header;
                self.at_stmt_start = is_stmt_header;
            }
            TokenKind::LBrace => {
                let is_block = self.brace_stack.last().copied().unwrap_or(true);
                self.allow_regexp = true;
                self.at_stmt_start = is_block;
            }
            TokenKind::RBrace => {
                let was_block = self.brace_stack.pop().unwrap_or(true);
                self.allow_regexp = was_block;
                self.at_stmt_start = was_block;
            }
            TokenKind::Semi => {
                self.allow_regexp = true;
                self.at_stmt_start = true;
                self.pending_fn_class_stmt_brace = None;
            }
            TokenKind::Else | TokenKind::Do | TokenKind::Try | TokenKind::Finally => {
                self.allow_regexp = true;
                self.at_stmt_start = true;
            }
            TokenKind::Arrow => {
                // Arrow body `{` is always a block (never an object literal expression).
                self.allow_regexp = true;
                self.at_stmt_start = true;
            }
            TokenKind::Colon => {
                // After `:` in statement/switch context, `{` can be a block; in object literal it's an object.
                let in_block = self.brace_stack.last().copied().unwrap_or(true);
                self.allow_regexp = true;
                self.at_stmt_start = in_block;
            }
            TokenKind::PlusPlus | TokenKind::MinusMinus => {
                // Postfix `a++ / 2` ends an expression; prefix `++` expects an operand.
                self.allow_regexp = prev_allow || newline_before;
                self.at_stmt_start = false;
            }
            // All other operators, delimiters, and expression-taking keywords expect an expression.
            _ => {
                self.allow_regexp = true;
                self.at_stmt_start = false;
            }
        }
    }

    fn skip_ws_and_comments(&mut self) -> CompileResult<bool> {
        let mut saw_newline = false;
        loop {
            let Some(ch) = self.peek_char() else {
                return Ok(saw_newline);
            };
            match ch {
                '\n' | '\r' | '\u{2028}' | '\u{2029}' => {
                    saw_newline = true;
                    self.pos += ch.len_utf8();
                }
                ' ' | '\t' | '\x0b' | '\x0c' | '\u{00A0}' | '\u{FEFF}' => {
                    self.pos += ch.len_utf8();
                }
                c if c.is_whitespace() => {
                    self.pos += c.len_utf8();
                }
                '/' => {
                    if self.peek_at(1) == Some(b'/') {
                        self.pos += 2;
                        while let Some(c) = self.peek_char() {
                            if matches!(c, '\n' | '\r' | '\u{2028}' | '\u{2029}') {
                                break;
                            }
                            self.pos += c.len_utf8();
                        }
                    } else if self.peek_at(1) == Some(b'*') {
                        self.pos += 2;
                        let mut closed = false;
                        while let Some(c) = self.peek_char() {
                            if c == '*' && self.peek_at(1) == Some(b'/') {
                                self.pos += 2;
                                closed = true;
                                break;
                            }
                            if matches!(c, '\n' | '\r' | '\u{2028}' | '\u{2029}') {
                                saw_newline = true;
                            }
                            self.pos += c.len_utf8();
                        }
                        if !closed {
                            return Err(CompileError::syntax("unterminated block comment"));
                        }
                    } else {
                        return Ok(saw_newline);
                    }
                }
                _ => return Ok(saw_newline),
            }
        }
    }

    fn lex_string(&mut self, quote: u8, legacy: &mut bool) -> CompileResult<TokenKind> {
        self.pos += 1; // opening quote
        let mut out: Vec<u16> = Vec::new();
        while let Some(ch) = self.bump_char() {
            if ch as u32 == u32::from(quote) {
                return Ok(TokenKind::Str(JsString::from_utf16(out)));
            }
            if ch == '\n' || ch == '\r' {
                return Err(CompileError::syntax("unterminated string literal"));
            }
            if ch == '\\' {
                if let Some(first @ b'0'..=b'9') = self.peek()
                    && (first != b'0' || self.peek_at(1).is_some_and(|b| b.is_ascii_digit()))
                {
                    *legacy = true;
                    self.pos += 1;
                    if first >= b'8' {
                        out.push(u16::from(first));
                        continue;
                    }
                    // At most three octal digits, with a maximum value of 255.
                    let mut value = first - b'0';
                    for _ in 0..if value < 4 { 2 } else { 1 } {
                        let Some(next @ b'0'..=b'7') = self.peek() else {
                            break;
                        };
                        value = value * 8 + (next - b'0');
                        self.pos += 1;
                    }
                    out.push(u16::from(value));
                } else {
                    self.lex_escape_into_u16(&mut out, false)?;
                }
            } else {
                push_char_u16(&mut out, ch);
            }
        }
        Err(CompileError::syntax("unterminated string literal"))
    }

    fn lex_template_chunk(&mut self, is_start: bool) -> CompileResult<TokenKind> {
        self.pos += 1; // skip opening `` ` `` or closing `}`
        let mut cooked: Option<Vec<u16>> = Some(Vec::new());
        let mut raw: Vec<u16> = Vec::new();
        while let Some(ch) = self.bump_char() {
            if ch == '`' {
                let c = cooked.map(JsString::from_utf16);
                let r = JsString::from_utf16(raw);
                return Ok(if is_start {
                    TokenKind::TemplateNoSub(c, r)
                } else {
                    TokenKind::TemplateTail(c, r)
                });
            }
            if ch == '$' && self.peek() == Some(b'{') {
                self.pos += 1; // consume `{`
                self.brace_depth += 1;
                self.template_brace_stack.push(self.brace_depth);
                let c = cooked.map(JsString::from_utf16);
                let r = JsString::from_utf16(raw);
                return Ok(if is_start {
                    TokenKind::TemplateHead(c, r)
                } else {
                    TokenKind::TemplateMiddle(c, r)
                });
            }
            if ch == '\r' {
                // Normalize CRLF / CR to LF in BOTH cooked and raw per ECMA-262 12.9.6.1.
                if self.peek() == Some(b'\n') {
                    self.pos += 1;
                }
                if let Some(ref mut cu) = cooked {
                    cu.push(u16::from(b'\n'));
                }
                raw.push(u16::from(b'\n'));
            } else if ch == '\\' {
                raw.push(u16::from(b'\\'));
                let esc_start = self.pos;
                if let Some(ref mut cu) = cooked {
                    if self.lex_escape_into_u16(cu, true).is_ok() {
                        push_str_normalized_u16(&mut raw, &self.src[esc_start..self.pos]);
                    } else {
                        // ES2018 Template Literal Revision: invalid escape sets cooked = undefined
                        // for tagged templates while preserving raw text.
                        self.pos = esc_start;
                        cooked = None;
                        if let Some(next_ch) = self.bump_char() {
                            if next_ch == '\r' {
                                if self.peek() == Some(b'\n') {
                                    self.pos += 1;
                                }
                                raw.push(u16::from(b'\n'));
                            } else {
                                push_char_u16(&mut raw, next_ch);
                            }
                        } else {
                            return Err(CompileError::syntax("unterminated template literal"));
                        }
                    }
                } else if let Some(next_ch) = self.bump_char() {
                    if next_ch == '\r' {
                        if self.peek() == Some(b'\n') {
                            self.pos += 1;
                        }
                        raw.push(u16::from(b'\n'));
                    } else {
                        push_char_u16(&mut raw, next_ch);
                    }
                } else {
                    return Err(CompileError::syntax("unterminated template literal"));
                }
            } else {
                if let Some(ref mut cu) = cooked {
                    push_char_u16(cu, ch);
                }
                push_char_u16(&mut raw, ch);
            }
        }
        Err(CompileError::syntax("unterminated template literal"))
    }

    fn lex_escape_into_u16(&mut self, out: &mut Vec<u16>, in_template: bool) -> CompileResult<()> {
        let Some(esc) = self.bump_char() else {
            return Err(CompileError::syntax("unterminated escape sequence"));
        };
        match esc {
            'n' => out.push(u16::from(b'\n')),
            'r' => out.push(u16::from(b'\r')),
            't' => out.push(u16::from(b'\t')),
            'b' => out.push(0x08),
            'f' => out.push(0x0c),
            'v' => out.push(0x0b),
            '0' => {
                if self.peek().is_some_and(|b| b.is_ascii_digit()) {
                    return Err(CompileError::syntax(
                        "octal escape sequences are not allowed",
                    ));
                }
                out.push(0);
            }
            '1'..='9' if in_template => {
                return Err(CompileError::syntax(
                    "octal escape sequences are not allowed in template literals".to_owned(),
                ));
            }
            '\'' => out.push(u16::from(b'\'')),
            '"' => out.push(u16::from(b'"')),
            '`' => out.push(u16::from(b'`')),
            '\\' => out.push(u16::from(b'\\')),
            '\n' | '\u{2028}' | '\u{2029}' => {} // line continuation
            '\r' => {
                if self.peek() == Some(b'\n') {
                    self.pos += 1;
                }
            }
            'x' => {
                let code = self.read_hex_digits(2)?;
                out.push(code as u16);
            }
            'u' => {
                if self.peek() == Some(b'{') {
                    self.pos += 1;
                    let mut code = 0u32;
                    let mut count = 0usize;
                    while let Some(b) = self.peek() {
                        if b == b'}' {
                            self.pos += 1;
                            if count == 0 || code > 0x10_FFFF {
                                return Err(CompileError::syntax("invalid unicode escape"));
                            }
                            if code <= 0xFFFF {
                                out.push(code as u16);
                            } else {
                                let v = code - 0x1_0000;
                                out.push((0xD800 + (v >> 10)) as u16);
                                out.push((0xDC00 + (v & 0x3FF)) as u16);
                            }
                            return Ok(());
                        }
                        let d = (b as char)
                            .to_digit(16)
                            .ok_or_else(|| CompileError::syntax("invalid unicode escape"))?;
                        code = code
                            .checked_mul(16)
                            .and_then(|c| c.checked_add(d))
                            .ok_or_else(|| CompileError::syntax("unicode escape overflow"))?;
                        self.pos += 1;
                        count += 1;
                    }
                    return Err(CompileError::syntax("unterminated unicode escape"));
                }
                let unit = self.read_hex_digits(4)?;
                out.push(unit as u16);
            }
            other => push_char_u16(out, other),
        }
        Ok(())
    }

    fn read_hex_digits(&mut self, n: usize) -> CompileResult<u32> {
        let mut v = 0u32;
        for _ in 0..n {
            let Some(b) = self.peek() else {
                return Err(CompileError::syntax("incomplete hex escape"));
            };
            let Some(d) = (b as char).to_digit(16) else {
                return Err(CompileError::syntax("invalid hex escape"));
            };
            self.pos += 1;
            v = (v << 4) | d;
        }
        Ok(v)
    }

    fn lex_number(&mut self) -> CompileResult<TokenKind> {
        let start = self.pos;
        if self.peek() == Some(b'0') {
            match self.peek_at(1) {
                Some(b'x' | b'X') => {
                    self.pos += 2;
                    return self.lex_radix_int(16);
                }
                Some(b'b' | b'B') => {
                    self.pos += 2;
                    return self.lex_radix_int(2);
                }
                Some(b'o' | b'O') => {
                    self.pos += 2;
                    return self.lex_radix_int(8);
                }
                _ => {}
            }
        }
        while let Some(b) = self.peek() {
            if b.is_ascii_digit() || b == b'_' {
                self.pos += 1;
            } else {
                break;
            }
        }
        let mut has_dot = false;
        let mut has_exp = false;
        if self.peek() == Some(b'.') {
            has_dot = true;
            self.pos += 1;
            while let Some(b) = self.peek() {
                if b.is_ascii_digit() || b == b'_' {
                    self.pos += 1;
                } else {
                    break;
                }
            }
        }
        if matches!(self.peek(), Some(b'e' | b'E')) {
            has_exp = true;
            self.pos += 1;
            if matches!(self.peek(), Some(b'+' | b'-')) {
                self.pos += 1;
            }
            let exp_start = self.pos;
            while let Some(b) = self.peek() {
                if b.is_ascii_digit() || b == b'_' {
                    self.pos += 1;
                } else {
                    break;
                }
            }
            if self.pos == exp_start {
                return Err(CompileError::syntax("missing exponent digits"));
            }
        }
        let raw = &self.src[start..self.pos];
        if raw.contains('_') && (raw.starts_with('_') || raw.ends_with('_') || raw.contains("__")) {
            return Err(CompileError::syntax("invalid numeric separator"));
        }
        if self.peek() == Some(b'n') {
            self.pos += 1;
            if has_dot || has_exp {
                return Err(CompileError::syntax("invalid BigInt literal"));
            }
            let cleaned: String = raw.chars().filter(|&c| c != '_').collect();
            if cleaned.len() > 1 && cleaned.starts_with('0') {
                return Err(CompileError::syntax(
                    "legacy octal BigInt literal not allowed",
                ));
            }
            return Ok(TokenKind::BigInt(cleaned));
        }
        if raw.contains('_') {
            let cleaned: String = raw.chars().filter(|&c| c != '_').collect();
            let val: f64 = cleaned
                .parse()
                .map_err(|_| CompileError::syntax(format!("invalid number literal `{raw}`")))?;
            Ok(TokenKind::Number(val))
        } else {
            let val: f64 = raw
                .parse()
                .map_err(|_| CompileError::syntax(format!("invalid number literal `{raw}`")))?;
            Ok(TokenKind::Number(val))
        }
    }

    fn lex_radix_int(&mut self, radix: u32) -> CompileResult<TokenKind> {
        let prefix = match radix {
            16 => "0x",
            2 => "0b",
            8 => "0o",
            _ => "",
        };
        let digits_start = self.pos;
        let mut acc = 0.0_f64;
        let mut digits = 0usize;
        while let Some(b) = self.peek() {
            if b == b'_' {
                self.pos += 1;
                continue;
            }
            let Some(d) = (b as char).to_digit(radix) else {
                break;
            };
            acc = acc * f64::from(radix) + f64::from(d);
            digits += 1;
            self.pos += 1;
        }
        if digits == 0 {
            return Err(CompileError::syntax("expected digits after radix prefix"));
        }
        let raw_digits = &self.src[digits_start..self.pos];
        if raw_digits.starts_with('_') || raw_digits.ends_with('_') || raw_digits.contains("__") {
            return Err(CompileError::syntax("invalid numeric separator"));
        }
        if self.peek() == Some(b'n') {
            self.pos += 1;
            let mut s = String::with_capacity(prefix.len() + raw_digits.len());
            s.push_str(prefix);
            for ch in raw_digits.chars() {
                if ch != '_' {
                    s.push(ch);
                }
            }
            return Ok(TokenKind::BigInt(s));
        }
        Ok(TokenKind::Number(acc))
    }

    fn lex_ident_escape(&mut self) -> CompileResult<char> {
        self.pos += 1; // consume '\'
        if self.peek() != Some(b'u') {
            return Err(CompileError::syntax(
                "invalid Unicode escape sequence in identifier",
            ));
        }
        self.pos += 1; // consume 'u'
        let cp = if self.peek() == Some(b'{') {
            self.pos += 1;
            let mut val: u32 = 0;
            let mut digits = 0usize;
            while let Some(b) = self.peek() {
                if b == b'}' {
                    self.pos += 1;
                    break;
                }
                let d = match b {
                    b'0'..=b'9' => u32::from(b - b'0'),
                    b'a'..=b'f' => u32::from(b - b'a' + 10),
                    b'A'..=b'F' => u32::from(b - b'A' + 10),
                    _ => return Err(CompileError::syntax("invalid hex digit in Unicode escape")),
                };
                self.pos += 1;
                digits += 1;
                val = val
                    .checked_mul(16)
                    .and_then(|v| v.checked_add(d))
                    .ok_or_else(|| CompileError::syntax("Unicode escape out of range"))?;
                if val > 0x10_FFFF {
                    return Err(CompileError::syntax("Unicode escape out of range"));
                }
            }
            if digits == 0 {
                return Err(CompileError::syntax("empty Unicode escape"));
            }
            val
        } else {
            let mut val: u32 = 0;
            for _ in 0..4 {
                let Some(b) = self.peek() else {
                    return Err(CompileError::syntax("incomplete Unicode escape"));
                };
                let d = match b {
                    b'0'..=b'9' => u32::from(b - b'0'),
                    b'a'..=b'f' => u32::from(b - b'a' + 10),
                    b'A'..=b'F' => u32::from(b - b'A' + 10),
                    _ => return Err(CompileError::syntax("invalid hex digit in Unicode escape")),
                };
                self.pos += 1;
                val = (val << 4) | d;
            }
            val
        };
        char::from_u32(cp)
            .ok_or_else(|| CompileError::syntax("invalid Unicode code point in identifier"))
    }

    fn lex_private_ident(&mut self) -> CompileResult<TokenKind> {
        self.pos += 1; // consume '#'
        let mut word = String::from("#");
        let first = if self.peek() == Some(b'\\') {
            self.lex_ident_escape()?
        } else {
            let Some(c) = self.peek_char() else {
                return Err(CompileError::syntax("unexpected end of input after `#`"));
            };
            self.pos += c.len_utf8();
            c
        };
        if !is_ident_start_char(first) {
            return Err(CompileError::syntax(format!(
                "invalid private identifier start `{first}`"
            )));
        }
        word.push(first);
        while let Some(ch) = self.peek_char() {
            if ch == '\\' {
                let esc = self.lex_ident_escape()?;
                if !is_ident_continue_char(esc) {
                    return Err(CompileError::syntax(format!(
                        "invalid private identifier character `{esc}`"
                    )));
                }
                word.push(esc);
            } else if is_ident_continue_char(ch) {
                self.pos += ch.len_utf8();
                word.push(ch);
            } else {
                break;
            }
        }
        Ok(TokenKind::PrivateIdent(word))
    }

    fn lex_ident_or_keyword(&mut self) -> CompileResult<(TokenKind, bool)> {
        let mut word = String::new();
        let mut has_escape = false;
        let first = if self.peek() == Some(b'\\') {
            has_escape = true;
            self.lex_ident_escape()?
        } else {
            let Some(c) = self.peek_char() else {
                return Err(CompileError::syntax("unexpected end of input"));
            };
            self.pos += c.len_utf8();
            c
        };
        if !is_ident_start_char(first) {
            return Err(CompileError::syntax(format!(
                "unexpected character `{first}`"
            )));
        }
        word.push(first);
        while let Some(ch) = self.peek_char() {
            if ch == '\\' {
                has_escape = true;
                let esc = self.lex_ident_escape()?;
                if !is_ident_continue_char(esc) {
                    return Err(CompileError::syntax(format!(
                        "invalid identifier character `{esc}`"
                    )));
                }
                word.push(esc);
            } else if is_ident_continue_char(ch) {
                self.pos += ch.len_utf8();
                word.push(ch);
            } else {
                break;
            }
        }
        if has_escape {
            return Ok((TokenKind::Ident(word), true));
        }
        let kind = match word.as_str() {
            "var" => TokenKind::Var,
            "let" => TokenKind::Let,
            "const" => TokenKind::Const,
            "function" => TokenKind::Function,
            "return" => TokenKind::Return,
            "if" => TokenKind::If,
            "else" => TokenKind::Else,
            "while" => TokenKind::While,
            "do" => TokenKind::Do,
            "for" => TokenKind::For,
            "in" => TokenKind::In,
            "break" => TokenKind::Break,
            "continue" => TokenKind::Continue,
            "switch" => TokenKind::Switch,
            "case" => TokenKind::Case,
            "default" => TokenKind::Default,
            "try" => TokenKind::Try,
            "catch" => TokenKind::Catch,
            "finally" => TokenKind::Finally,
            "throw" => TokenKind::Throw,
            "new" => TokenKind::New,
            "this" => TokenKind::This,
            "super" => TokenKind::Super,
            "class" => TokenKind::Class,
            "extends" => TokenKind::Extends,
            "typeof" => TokenKind::Typeof,
            "void" => TokenKind::Void,
            "delete" => TokenKind::Delete,
            "instanceof" => TokenKind::Instanceof,
            "true" => TokenKind::True,
            "false" => TokenKind::False,
            "null" => TokenKind::Null,
            "debugger" => TokenKind::Debugger,
            "import" => TokenKind::Import,
            "export" => TokenKind::Export,
            _ => TokenKind::Ident(word),
        };
        Ok((kind, false))
    }

    fn lex_punct(&mut self) -> CompileResult<TokenKind> {
        let b0 = self.bytes[self.pos];
        let b1 = self.peek_at(1).unwrap_or(0);
        let b2 = self.peek_at(2).unwrap_or(0);
        let b3 = self.peek_at(3).unwrap_or(0);

        // 4-char punctuator: >>>=
        if b0 == b'>' && b1 == b'>' && b2 == b'>' && b3 == b'=' {
            self.pos += 4;
            return Ok(TokenKind::UShrAssign);
        }
        // 3-char punctuators
        match (b0, b1, b2) {
            (b'=', b'=', b'=') => {
                self.pos += 3;
                return Ok(TokenKind::StrictEq);
            }
            (b'!', b'=', b'=') => {
                self.pos += 3;
                return Ok(TokenKind::StrictNeq);
            }
            (b'.', b'.', b'.') => {
                self.pos += 3;
                return Ok(TokenKind::DotDotDot);
            }
            (b'>', b'>', b'>') => {
                self.pos += 3;
                return Ok(TokenKind::UShr);
            }
            (b'<', b'<', b'=') => {
                self.pos += 3;
                return Ok(TokenKind::ShlAssign);
            }
            (b'>', b'>', b'=') => {
                self.pos += 3;
                return Ok(TokenKind::ShrAssign);
            }
            (b'*', b'*', b'=') => {
                self.pos += 3;
                return Ok(TokenKind::StarStarAssign);
            }
            (b'&', b'&', b'=') => {
                self.pos += 3;
                return Ok(TokenKind::AndAssign);
            }
            (b'|', b'|', b'=') => {
                self.pos += 3;
                return Ok(TokenKind::OrAssign);
            }
            (b'?', b'?', b'=') => {
                self.pos += 3;
                return Ok(TokenKind::NullishAssign);
            }
            _ => {}
        }
        // 2-char punctuators
        match (b0, b1) {
            (b'=', b'>') => {
                self.pos += 2;
                return Ok(TokenKind::Arrow);
            }
            (b'=', b'=') => {
                self.pos += 2;
                return Ok(TokenKind::Eq);
            }
            (b'!', b'=') => {
                self.pos += 2;
                return Ok(TokenKind::Neq);
            }
            (b'<', b'=') => {
                self.pos += 2;
                return Ok(TokenKind::Le);
            }
            (b'>', b'=') => {
                self.pos += 2;
                return Ok(TokenKind::Ge);
            }
            (b'<', b'<') => {
                self.pos += 2;
                return Ok(TokenKind::Shl);
            }
            (b'>', b'>') => {
                self.pos += 2;
                return Ok(TokenKind::Shr);
            }
            (b'+', b'+') => {
                self.pos += 2;
                return Ok(TokenKind::PlusPlus);
            }
            (b'-', b'-') => {
                self.pos += 2;
                return Ok(TokenKind::MinusMinus);
            }
            (b'*', b'*') => {
                self.pos += 2;
                return Ok(TokenKind::StarStar);
            }
            (b'+', b'=') => {
                self.pos += 2;
                return Ok(TokenKind::PlusAssign);
            }
            (b'-', b'=') => {
                self.pos += 2;
                return Ok(TokenKind::MinusAssign);
            }
            (b'*', b'=') => {
                self.pos += 2;
                return Ok(TokenKind::StarAssign);
            }
            (b'/', b'=') => {
                self.pos += 2;
                return Ok(TokenKind::SlashAssign);
            }
            (b'%', b'=') => {
                self.pos += 2;
                return Ok(TokenKind::PercentAssign);
            }
            (b'&', b'&') => {
                self.pos += 2;
                return Ok(TokenKind::And);
            }
            (b'|', b'|') => {
                self.pos += 2;
                return Ok(TokenKind::Or);
            }
            (b'&', b'=') => {
                self.pos += 2;
                return Ok(TokenKind::AmpAssign);
            }
            (b'|', b'=') => {
                self.pos += 2;
                return Ok(TokenKind::PipeAssign);
            }
            (b'^', b'=') => {
                self.pos += 2;
                return Ok(TokenKind::CaretAssign);
            }
            (b'?', b'?') => {
                self.pos += 2;
                return Ok(TokenKind::Nullish);
            }
            // Optional chaining `?.` (but NOT `?.5` which is `? .5` ternary!)
            (b'?', b'.') if !b2.is_ascii_digit() => {
                self.pos += 2;
                return Ok(TokenKind::QuestionDot);
            }
            _ => {}
        }

        self.pos += 1;
        let kind = match b0 {
            b'(' => TokenKind::LParen,
            b')' => TokenKind::RParen,
            b'[' => TokenKind::LBracket,
            b']' => TokenKind::RBracket,
            b';' => TokenKind::Semi,
            b',' => TokenKind::Comma,
            b':' => TokenKind::Colon,
            b'?' => TokenKind::Question,
            b'.' => TokenKind::Dot,
            b'=' => TokenKind::Assign,
            b'+' => TokenKind::Plus,
            b'-' => TokenKind::Minus,
            b'*' => TokenKind::Star,
            b'/' => TokenKind::Slash,
            b'%' => TokenKind::Percent,
            b'<' => TokenKind::Lt,
            b'>' => TokenKind::Gt,
            b'&' => TokenKind::Amp,
            b'|' => TokenKind::Pipe,
            b'^' => TokenKind::Caret,
            b'~' => TokenKind::Tilde,
            b'!' => TokenKind::Bang,
            _ => {
                return Err(CompileError::syntax(format!(
                    "unexpected token `{}`",
                    b0 as char
                )));
            }
        };
        Ok(kind)
    }
}

#[inline]
fn is_ident_start_byte(b: u8) -> bool {
    b.is_ascii_alphabetic() || b == b'_' || b == b'$'
}

#[inline]
fn is_ident_start_char(ch: char) -> bool {
    if ch.is_ascii() {
        return is_ident_start_byte(ch as u8);
    }
    shomado_unicode::is_id_start(ch as u32)
}

#[inline]
fn push_char_u16(out: &mut Vec<u16>, ch: char) {
    let mut buf = [0u16; 2];
    out.extend_from_slice(ch.encode_utf16(&mut buf));
}

fn push_str_normalized_u16(out: &mut Vec<u16>, s: &str) {
    let mut chars = s.chars().peekable();
    while let Some(ch) = chars.next() {
        if ch == '\r' {
            if chars.peek() == Some(&'\n') {
                chars.next();
            }
            out.push(u16::from(b'\n'));
        } else {
            push_char_u16(out, ch);
        }
    }
}

#[inline]
fn is_ident_continue_char(ch: char) -> bool {
    if ch.is_ascii() {
        return ch.is_ascii_alphanumeric() || ch == '_' || ch == '$';
    }
    if matches!(ch, '\u{200C}' | '\u{200D}') {
        return true;
    }
    shomado_unicode::is_id_continue(ch as u32)
}
