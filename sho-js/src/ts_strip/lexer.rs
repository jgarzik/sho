//! Lexer for erasable TypeScript type stripping.

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum TokKind {
    Ident,
    PrivateIdent,
    Number,
    String,
    Regex,
    /// Complete template literal `` `...` `` with no `${...}`.
    TemplateNoSub,
    /// Opening template chunk `` `...${ ``.
    TemplateHead,
    /// Middle template chunk `` }...${ ``.
    TemplateMiddle,
    /// Closing template chunk `` }...` ``.
    TemplateTail,
    Punct,
}

#[derive(Clone, Copy, Debug)]
pub(super) struct Tok {
    pub(super) kind: TokKind,
    pub(super) start: usize,
    pub(super) end: usize,
    pub(super) line: usize,
    pub(super) col: usize,
    pub(super) line_before: bool,
}

impl Tok {
    #[inline]
    pub(super) fn text(self, src: &str) -> &str {
        &src[self.start..self.end]
    }
}

const REGEX_PRECEDING_KEYWORDS: &[&str] = &[
    "return",
    "throw",
    "case",
    "yield",
    "await",
    "typeof",
    "void",
    "delete",
    "in",
    "instanceof",
    "of",
    "new",
    "else",
    "do",
    "extends",
    "as",
    "satisfies",
];

fn is_ident_start(b: u8) -> bool {
    b.is_ascii_alphabetic() || b == b'_' || b == b'$' || b >= 0x80
}

fn is_ident_continue(b: u8) -> bool {
    b.is_ascii_alphanumeric() || b == b'_' || b == b'$' || b >= 0x80
}

pub(super) fn tokenize(src: &str) -> Vec<Tok> {
    let bytes = src.as_bytes();
    let len = bytes.len();
    let mut toks = Vec::with_capacity(len / 4 + 16);
    let mut i = 0usize;
    let mut line = 1usize;
    let mut line_start = 0usize;
    let mut line_before = true;
    let mut regex_allowed = true;
    let mut template_brace_stack: Vec<usize> = Vec::new();

    // Skip UTF-8 BOM or `#!` shebang on line 1.
    if bytes.starts_with(&[0xEF, 0xBB, 0xBF]) {
        i = 3;
    }
    if i < len && bytes[i..].starts_with(b"#!") {
        while i < len && bytes[i] != b'\n' {
            i += 1;
        }
    }

    let advance_newlines = |slice: &[u8], line: &mut usize, line_start: &mut usize, base: usize| {
        for (off, &ch) in slice.iter().enumerate() {
            if ch == b'\n' {
                *line += 1;
                *line_start = base + off + 1;
            }
        }
    };

    while i < len {
        let b = bytes[i];
        // Whitespace
        if b == b' ' || b == b'\t' || b == b'\r' || b == b'\x0c' || b == b'\x0b' {
            i += 1;
            continue;
        }
        if b == b'\n' {
            i += 1;
            line += 1;
            line_start = i;
            line_before = true;
            continue;
        }
        // Line comment
        if b == b'/' && i + 1 < len && bytes[i + 1] == b'/' {
            i += 2;
            while i < len && bytes[i] != b'\n' {
                i += 1;
            }
            continue;
        }
        // Block comment
        if b == b'/' && i + 1 < len && bytes[i + 1] == b'*' {
            let start = i;
            i += 2;
            while i + 1 < len && !(bytes[i] == b'*' && bytes[i + 1] == b'/') {
                if bytes[i] == b'\n' {
                    line += 1;
                    line_start = i + 1;
                    line_before = true;
                }
                i += 1;
            }
            if i + 1 < len {
                i += 2;
            } else {
                i = len;
            }
            let _ = start;
            continue;
        }

        let start = i;
        let tok_line = line;
        let tok_col = start - line_start + 1;
        let had_nl = line_before;
        line_before = false;

        // Regex literal
        if b == b'/' && regex_allowed {
            i += 1;
            let mut in_class = false;
            while i < len {
                let c = bytes[i];
                if c == b'\\' {
                    i = (i + 2).min(len);
                    continue;
                }
                if c == b'[' {
                    in_class = true;
                } else if c == b']' {
                    in_class = false;
                } else if c == b'/' && !in_class {
                    i += 1;
                    while i < len && bytes[i].is_ascii_alphabetic() {
                        i += 1;
                    }
                    break;
                } else if c == b'\n' || c == b'\r' {
                    break;
                }
                i += 1;
            }
            toks.push(Tok {
                kind: TokKind::Regex,
                start,
                end: i,
                line: tok_line,
                col: tok_col,
                line_before: had_nl,
            });
            regex_allowed = false;
            continue;
        }

        // String literal
        if b == b'\'' || b == b'"' {
            let q = b;
            i += 1;
            while i < len {
                let c = bytes[i];
                if c == b'\\' {
                    if i + 1 < len && bytes[i + 1] == b'\n' {
                        line += 1;
                        line_start = i + 2;
                    }
                    i = (i + 2).min(len);
                    continue;
                }
                if c == q {
                    i += 1;
                    break;
                }
                if c == b'\n' {
                    break;
                }
                i += 1;
            }
            toks.push(Tok {
                kind: TokKind::String,
                start,
                end: i,
                line: tok_line,
                col: tok_col,
                line_before: had_nl,
            });
            regex_allowed = false;
            continue;
        }

        // Template literal start or continuation after `}`
        if b == b'`' || (b == b'}' && template_brace_stack.last() == Some(&0)) {
            let is_cont = b == b'}';
            if is_cont {
                template_brace_stack.pop();
            }
            i += 1;
            let mut hit_sub = false;
            while i < len {
                let c = bytes[i];
                if c == b'\\' {
                    if i + 1 < len && bytes[i + 1] == b'\n' {
                        line += 1;
                        line_start = i + 2;
                    }
                    i = (i + 2).min(len);
                    continue;
                }
                if c == b'`' {
                    i += 1;
                    break;
                }
                if c == b'$' && i + 1 < len && bytes[i + 1] == b'{' {
                    i += 2;
                    template_brace_stack.push(0);
                    hit_sub = true;
                    break;
                }
                if c == b'\n' {
                    line += 1;
                    line_start = i + 1;
                }
                i += 1;
            }
            let kind = match (is_cont, hit_sub) {
                (false, false) => TokKind::TemplateNoSub,
                (false, true) => TokKind::TemplateHead,
                (true, true) => TokKind::TemplateMiddle,
                (true, false) => TokKind::TemplateTail,
            };
            toks.push(Tok {
                kind,
                start,
                end: i,
                line: tok_line,
                col: tok_col,
                line_before: had_nl,
            });
            regex_allowed = hit_sub;
            continue;
        }

        // Private identifier `#foo`
        if b == b'#' && i + 1 < len && is_ident_start(bytes[i + 1]) {
            i += 2;
            while i < len && is_ident_continue(bytes[i]) {
                i += 1;
            }
            toks.push(Tok {
                kind: TokKind::PrivateIdent,
                start,
                end: i,
                line: tok_line,
                col: tok_col,
                line_before: had_nl,
            });
            regex_allowed = false;
            continue;
        }

        // Identifier or keyword
        if is_ident_start(b) {
            i += 1;
            while i < len && is_ident_continue(bytes[i]) {
                i += 1;
            }
            let text = &src[start..i];
            let preceded_by_dot = toks
                .last()
                .is_some_and(|t| t.kind == TokKind::Punct && matches!(t.text(src), "." | "?."));
            toks.push(Tok {
                kind: TokKind::Ident,
                start,
                end: i,
                line: tok_line,
                col: tok_col,
                line_before: had_nl,
            });
            regex_allowed = !preceded_by_dot && REGEX_PRECEDING_KEYWORDS.contains(&text);
            continue;
        }

        // Numeric literal
        if b.is_ascii_digit() || (b == b'.' && i + 1 < len && bytes[i + 1].is_ascii_digit()) {
            i += 1;
            while i < len {
                let c = bytes[i];
                if (c == b'e' || c == b'E')
                    && i + 1 < len
                    && (bytes[i + 1] == b'+' || bytes[i + 1] == b'-')
                {
                    i += 2;
                    continue;
                }
                if c.is_ascii_alphanumeric() || c == b'_' || c == b'.' {
                    i += 1;
                } else {
                    break;
                }
            }
            toks.push(Tok {
                kind: TokKind::Number,
                start,
                end: i,
                line: tok_line,
                col: tok_col,
                line_before: had_nl,
            });
            regex_allowed = false;
            continue;
        }

        // Punctuators (longest match first, keeping `<` and `>` single-char
        // except `<=`, `>=`, `=>`, `<<`, `<<=` so nested generics `Map<string, Array<number>>`
        // tokenize cleanly as two `>` tokens!).
        let rem = &bytes[i..];
        let plen = if rem.starts_with(b"...")
            || rem.starts_with(b"===")
            || rem.starts_with(b"!==")
            || rem.starts_with(b"&&=")
            || rem.starts_with(b"||=")
            || rem.starts_with(b"??=")
            || rem.starts_with(b"**=")
            || rem.starts_with(b"<<=")
        {
            3
        } else if rem.starts_with(b"=>")
            || rem.starts_with(b"==")
            || rem.starts_with(b"!=")
            || rem.starts_with(b"<=")
            || rem.starts_with(b">=")
            || rem.starts_with(b"&&")
            || rem.starts_with(b"||")
            || rem.starts_with(b"??")
            || rem.starts_with(b"?.")
            || rem.starts_with(b"++")
            || rem.starts_with(b"--")
            || rem.starts_with(b"**")
            || rem.starts_with(b"+=")
            || rem.starts_with(b"-=")
            || rem.starts_with(b"*=")
            || rem.starts_with(b"/=")
            || rem.starts_with(b"%=")
            || rem.starts_with(b"&=")
            || rem.starts_with(b"|=")
            || rem.starts_with(b"^=")
            || rem.starts_with(b"<<")
        {
            // Disambiguate `?.` followed by a digit (e.g. `cond ? .5 : 1`)
            if rem.starts_with(b"?.") && rem.get(2).is_some_and(u8::is_ascii_digit) {
                1
            } else {
                2
            }
        } else {
            1
        };
        i += plen;
        let text = &src[start..i];
        if text == "{" {
            if let Some(depth) = template_brace_stack.last_mut() {
                *depth += 1;
            }
        } else if text == "}"
            && let Some(depth) = template_brace_stack.last_mut()
            && *depth > 0
        {
            *depth -= 1;
        }
        advance_newlines(&bytes[start..i], &mut line, &mut line_start, start);
        toks.push(Tok {
            kind: TokKind::Punct,
            start,
            end: i,
            line: tok_line,
            col: tok_col,
            line_before: had_nl,
        });
        regex_allowed = !matches!(text, ")" | "]" | "++" | "--");
    }

    toks
}

/// Returns `true` if `source` contains top-level ES module syntax (`import`
/// declaration or `export` declaration at depth 0, excluding dynamic
/// `import(...)`, `import.meta`, and `import x =`).
///
/// Mirrors Node.js 23+ automatic ESM syntax detection for ambiguous `.js`/`.ts`
/// files outside `"type": "module"` packages.
pub fn has_top_level_esm_syntax(source: &str) -> bool {
    let toks = tokenize(source);
    let mut depth = 0usize;
    let mut i = 0usize;
    while i < toks.len() {
        let t = toks[i];
        if t.kind == TokKind::Punct {
            match t.text(source) {
                "(" | "[" | "{" => depth += 1,
                ")" | "]" | "}" => depth = depth.saturating_sub(1),
                _ => {}
            }
            i += 1;
            continue;
        }
        if depth == 0 && t.kind == TokKind::Ident {
            let preceded_by_dot = i > 0
                && toks[i - 1].kind == TokKind::Punct
                && matches!(toks[i - 1].text(source), "." | "?.");
            if !preceded_by_dot {
                let text = t.text(source);
                if text == "import"
                    && let Some(next) = toks.get(i + 1)
                {
                    let is_expr =
                        next.kind == TokKind::Punct && matches!(next.text(source), "(" | ".");
                    let is_ts_eq = next.kind == TokKind::Ident
                        && toks
                            .get(i + 2)
                            .is_some_and(|t2| t2.kind == TokKind::Punct && t2.text(source) == "=");
                    if !is_expr && !is_ts_eq {
                        return true;
                    }
                } else if text == "export"
                    && let Some(next) = toks.get(i + 1)
                {
                    let is_not_decl = next.kind == TokKind::Punct
                        && matches!(next.text(source), "=" | ":" | "." | "(" | "[" | ";");
                    if !is_not_decl {
                        return true;
                    }
                }
            }
        }
        i += 1;
    }
    false
}

/// Returns `true` if `source` contains a top-level `await` expression or
/// `for await` loop outside any function, arrow, or class body.
pub fn has_top_level_await(source: &str) -> bool {
    let toks = tokenize(source);
    let mut i = 0usize;
    let mut depth = 0usize;
    let mut fn_skip_depth: Option<usize> = None;

    while i < toks.len() {
        let t = toks[i];
        if let Some(target_depth) = fn_skip_depth {
            if t.kind == TokKind::Punct {
                match t.text(source) {
                    "{" => depth += 1,
                    "}" => {
                        depth = depth.saturating_sub(1);
                        if depth <= target_depth {
                            fn_skip_depth = None;
                        }
                    }
                    _ => {}
                }
            }
            i += 1;
            continue;
        }

        if t.kind == TokKind::Punct {
            let p = t.text(source);
            if p == "=>" {
                // Skip arrow body (`=> { ... }` or single expression up to `;`/`,`/`)`/`}`/newline).
                if let Some(next) = toks.get(i + 1)
                    && next.kind == TokKind::Punct
                    && next.text(source) == "{"
                {
                    fn_skip_depth = Some(depth);
                    depth += 1;
                    i += 2;
                    continue;
                }
                i += 1;
                let mut expr_depth = 0usize;
                while i < toks.len() {
                    let et = toks[i];
                    if expr_depth == 0
                        && et.kind == TokKind::Punct
                        && matches!(et.text(source), ";" | "," | ")" | "]" | "}")
                    {
                        break;
                    }
                    if et.kind == TokKind::Punct {
                        match et.text(source) {
                            "(" | "[" | "{" => expr_depth += 1,
                            ")" | "]" | "}" => expr_depth = expr_depth.saturating_sub(1),
                            _ => {}
                        }
                    }
                    i += 1;
                }
                continue;
            }
            match p {
                "{" => depth += 1,
                "}" => depth = depth.saturating_sub(1),
                _ => {}
            }
            i += 1;
            continue;
        }

        if t.kind == TokKind::Ident {
            let preceded_by_dot = i > 0
                && toks[i - 1].kind == TokKind::Punct
                && matches!(toks[i - 1].text(source), "." | "?.");
            if !preceded_by_dot {
                let text = t.text(source);
                // Object methods also introduce an await boundary.
                let async_method = text == "async"
                    && depth > 0
                    && i > 0
                    && matches!(toks[i - 1].text(source), "{" | ",")
                    && toks.get(i + 1).is_some_and(|t| t.kind == TokKind::Ident)
                    && toks.get(i + 2).is_some_and(|t| t.text(source) == "(");
                if text == "function" || text == "class" || async_method {
                    // Advance to opening `{` of function/class body and skip it.
                    let mut j = i + 1;
                    let mut pdepth = 0usize;
                    while j < toks.len() {
                        if toks[j].kind == TokKind::Punct {
                            match toks[j].text(source) {
                                "(" => pdepth += 1,
                                ")" => pdepth = pdepth.saturating_sub(1),
                                "{" if pdepth == 0 => {
                                    fn_skip_depth = Some(depth);
                                    depth += 1;
                                    i = j + 1;
                                    break;
                                }
                                ";" if pdepth == 0 => {
                                    i = j + 1;
                                    break;
                                }
                                _ => {}
                            }
                        }
                        j += 1;
                    }
                    if j >= toks.len() {
                        break;
                    }
                    continue;
                }
                if text == "await" {
                    return true;
                }
            }
        }
        i += 1;
    }
    false
}
