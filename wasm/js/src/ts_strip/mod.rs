//! Zero-dependency pure-Rust erasable TypeScript type stripper (Node 24 parity).
//!
//! Blanks erasable TypeScript syntax with ASCII spaces while preserving `\n`
//! and `\r` bytes verbatim so line and column numbers stay 1:1 with the
//! original `.ts`/`.mts`/`.cts` source. Non-erasable constructs (`enum`,
//! runtime `namespace`/`module`, constructor parameter properties,
//! `import =` / `export =`) fail explicitly with
//! `ERR_UNSUPPORTED_TYPESCRIPT_SYNTAX`.

use std::fmt;

/// Error returned when a `.ts`/`.mts`/`.cts` file uses non-erasable TypeScript
/// syntax that requires runtime code generation rather than type stripping.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TsStripError {
    pub code: &'static str,
    pub message: String,
    pub line: usize,
    pub col: usize,
}

impl fmt::Display for TsStripError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "SyntaxError [{}]: {} (line {}, col {})",
            self.code, self.message, self.line, self.col
        )
    }
}

/// Returns true if `path` has a TypeScript source extension (`.ts`, `.mts`, `.cts`).
pub fn is_typescript_path(path: &str) -> bool {
    let lower = path.as_bytes();
    let ends = |suf: &[u8]| {
        lower.len() >= suf.len() && lower[lower.len() - suf.len()..].eq_ignore_ascii_case(suf)
    };
    ends(b".ts") || ends(b".mts") || ends(b".cts")
}

mod lexer;

use lexer::{Tok, TokKind, tokenize};

struct Stripper<'a> {
    src: &'a str,
    toks: Vec<Tok>,
    out: Vec<u8>,
}

impl<'a> Stripper<'a> {
    fn new(src: &'a str) -> Self {
        let toks = tokenize(src);
        let out = src.as_bytes().to_vec();
        Self { src, toks, out }
    }

    #[inline]
    fn text(&self, idx: usize) -> &'a str {
        self.toks[idx].text(self.src)
    }

    #[inline]
    fn is_ident(&self, idx: usize, name: &str) -> bool {
        idx < self.toks.len() && self.toks[idx].kind == TokKind::Ident && self.text(idx) == name
    }

    #[inline]
    fn is_punct(&self, idx: usize, p: &str) -> bool {
        idx < self.toks.len() && self.toks[idx].kind == TokKind::Punct && self.text(idx) == p
    }

    #[inline]
    fn is_any_ident(&self, idx: usize) -> bool {
        idx < self.toks.len() && self.toks[idx].kind == TokKind::Ident
    }

    #[inline]
    fn same_line(&self, idx: usize) -> bool {
        idx < self.toks.len() && !self.toks[idx].line_before
    }

    fn blank_bytes(&mut self, start: usize, end: usize) {
        let hi = end.min(self.out.len());
        for b in &mut self.out[start..hi] {
            if *b != b'\n' && *b != b'\r' {
                *b = b' ';
            }
        }
    }

    fn blank_toks(&mut self, from: usize, to_excl: usize) {
        if from < to_excl && from < self.toks.len() {
            let start = self.toks[from].start;
            let end = self.toks[to_excl.min(self.toks.len()) - 1].end;
            self.blank_bytes(start, end);
        }
    }

    fn unsupported(&self, idx: usize, msg: &str) -> TsStripError {
        let t = self.toks.get(idx).copied().unwrap_or(Tok {
            kind: TokKind::Punct,
            start: 0,
            end: 0,
            line: 1,
            col: 1,
            line_before: false,
        });
        TsStripError {
            code: "ERR_UNSUPPORTED_TYPESCRIPT_SYNTAX",
            message: msg.to_owned(),
            line: t.line,
            col: t.col,
        }
    }

    /// Finds the index of the closing delimiter matching `open_idx` (`(`, `[`, `{`).
    fn find_matching(&self, open_idx: usize) -> Option<usize> {
        let open = self.text(open_idx);
        let close = match open {
            "(" => ")",
            "[" => "]",
            "{" => "}",
            _ => return None,
        };
        let mut depth = 0usize;
        let mut i = open_idx;
        while i < self.toks.len() {
            if self.toks[i].kind == TokKind::Punct {
                let t = self.text(i);
                if t == open {
                    depth += 1;
                } else if t == close {
                    depth -= 1;
                    if depth == 0 {
                        return Some(i);
                    }
                }
            }
            i += 1;
        }
        None
    }

    /// Finds matching `>` for `<` in a type parameter or type argument list,
    /// returning the index of `>` if balanced without hitting statement-level
    /// boundaries or invalid tokens.
    fn find_matching_angle(&self, open_idx: usize) -> Option<usize> {
        if !self.is_punct(open_idx, "<") {
            return None;
        }
        let mut angle_depth = 1usize;
        let mut paren_depth = 0usize;
        let mut bracket_depth = 0usize;
        let mut brace_depth = 0usize;
        let mut i = open_idx + 1;
        while i < self.toks.len() {
            let tok = self.toks[i];
            if tok.kind == TokKind::Punct {
                match tok.text(self.src) {
                    "(" => paren_depth += 1,
                    ")" => {
                        if paren_depth == 0 {
                            return None;
                        }
                        paren_depth -= 1;
                    }
                    "[" => bracket_depth += 1,
                    "]" => {
                        if bracket_depth == 0 {
                            return None;
                        }
                        bracket_depth -= 1;
                    }
                    "{" => brace_depth += 1,
                    "}" => {
                        if brace_depth == 0 {
                            return None;
                        }
                        brace_depth -= 1;
                    }
                    "<" if paren_depth == 0 && bracket_depth == 0 && brace_depth == 0 => {
                        angle_depth += 1;
                    }
                    ">" if paren_depth == 0 && bracket_depth == 0 && brace_depth == 0 => {
                        angle_depth -= 1;
                        if angle_depth == 0 {
                            return Some(i);
                        }
                    }
                    ";" if brace_depth == 0 => return None,
                    // Operators that cannot appear at top-level of a type arg list.
                    "&&" | "||" | "??" | "==" | "===" | "!=" | "!==" | "+=" | "-=" | "*="
                    | "/="
                        if paren_depth == 0 && bracket_depth == 0 && brace_depth == 0 =>
                    {
                        return None;
                    }
                    _ => {}
                }
            }
            i += 1;
        }
        None
    }

    /// Skips a TypeScript type expression starting at `idx`, returning the index
    /// of the first token AFTER the type expression.
    ///
    /// `stop_at_arrow`: true when parsing an arrow function's return type (so
    /// top-level `=>` terminates the return type instead of starting a function type).
    /// `stop_at_eq`: true when parsing a binding/field annotation before `= init`.
    /// `stop_at_brace`: true when parsing a return type before `{ body }`.
    fn skip_type_expr(
        &self,
        mut i: usize,
        stop_at_arrow: bool,
        stop_at_eq: bool,
        stop_at_brace: bool,
    ) -> usize {
        // Optional leading `|` or `&`
        while self.is_punct(i, "|") || self.is_punct(i, "&") {
            i += 1;
        }
        i = self.skip_type_primary(i, stop_at_arrow);

        loop {
            if i >= self.toks.len() {
                break;
            }
            // Postfix array/indexed access `[ ... ]`
            if self.is_punct(i, "[") && self.same_line(i) {
                if let Some(close) = self.find_matching(i) {
                    i = close + 1;
                    continue;
                }
                break;
            }
            // Generic arguments `< ... >` (handled inside primary too, also after qualified chains)
            if self.is_punct(i, "<")
                && let Some(close) = self.find_matching_angle(i)
            {
                i = close + 1;
                continue;
            }
            // Union / intersection
            if self.is_punct(i, "|") || self.is_punct(i, "&") {
                i += 1;
                i = self.skip_type_primary(i, stop_at_arrow);
                continue;
            }
            // Type predicate `param is Type`
            if self.is_ident(i, "is") && self.same_line(i) {
                i += 1;
                i = self.skip_type_expr(i, stop_at_arrow, stop_at_eq, stop_at_brace);
                break;
            }
            // Conditional type `T extends U ? X : Y`
            if self.is_ident(i, "extends") && self.same_line(i) {
                i += 1;
                i = self.skip_type_expr(i, stop_at_arrow, stop_at_eq, stop_at_brace);
                if self.is_punct(i, "?") {
                    i += 1;
                    i = self.skip_type_expr(i, false, false, false);
                    if self.is_punct(i, ":") {
                        i += 1;
                        i = self.skip_type_expr(i, stop_at_arrow, stop_at_eq, stop_at_brace);
                    }
                }
                break;
            }
            // Function return arrow `=> RetType` when inside a non-arrow-return type
            if !stop_at_arrow && self.is_punct(i, "=>") {
                i += 1;
                i = self.skip_type_expr(i, false, stop_at_eq, stop_at_brace);
                break;
            }
            // Delimiters that end a type expression
            if self.is_punct(i, ",")
                || self.is_punct(i, ")")
                || self.is_punct(i, "]")
                || self.is_punct(i, "}")
                || self.is_punct(i, ";")
                || (stop_at_eq && self.is_punct(i, "="))
                || (stop_at_brace && self.is_punct(i, "{"))
                || (stop_at_arrow && self.is_punct(i, "=>"))
            {
                break;
            }
            break;
        }
        i
    }

    fn skip_type_primary(&self, mut i: usize, stop_at_arrow: bool) -> usize {
        if i >= self.toks.len() {
            return i;
        }
        // Prefix type operators
        loop {
            if self.is_ident(i, "readonly")
                || self.is_ident(i, "keyof")
                || self.is_ident(i, "unique")
                || self.is_ident(i, "infer")
                || self.is_ident(i, "asserts")
                || self.is_ident(i, "abstract")
                || self.is_ident(i, "new")
            {
                // `abstract new (...) => T` or `new (...) => T` or `typeof x`
                let kw = self.text(i);
                if matches!(kw, "readonly" | "keyof" | "unique" | "infer" | "asserts")
                    || (kw == "new" && (self.is_punct(i + 1, "(") || self.is_punct(i + 1, "<")))
                    || (kw == "abstract" && self.is_ident(i + 1, "new"))
                {
                    i += 1;
                    continue;
                }
            }
            if self.is_ident(i, "typeof") {
                i += 1;
                // `typeof import("...").Foo` or `typeof a.b.c`
                if self.is_ident(i, "import") && self.is_punct(i + 1, "(") {
                    if let Some(close) = self.find_matching(i + 1) {
                        i = close + 1;
                    }
                } else if self.is_any_ident(i) {
                    i += 1;
                }
                while self.is_punct(i, ".") && i + 1 < self.toks.len() {
                    i += 2;
                }
                if self.is_punct(i, "<")
                    && let Some(close) = self.find_matching_angle(i)
                {
                    i = close + 1;
                }
                return i;
            }
            break;
        }

        if i >= self.toks.len() {
            return i;
        }

        // Generic function type `<T>(x: T) => U`
        if self.is_punct(i, "<")
            && let Some(close) = self.find_matching_angle(i)
        {
            i = close + 1;
            if self.is_punct(i, "(")
                && let Some(pclose) = self.find_matching(i)
            {
                i = pclose + 1;
                if !stop_at_arrow && self.is_punct(i, "=>") {
                    i += 1;
                    return self.skip_type_expr(i, false, false, false);
                }
            }
            return i;
        }

        // Parenthesized type or function type `(...)` / `(...) => Ret`
        if self.is_punct(i, "(") {
            if let Some(close) = self.find_matching(i) {
                i = close + 1;
                if self.is_punct(i, "=>") {
                    i += 1;
                    return self.skip_type_expr(i, stop_at_arrow, false, false);
                }
                return i;
            }
            return i + 1;
        }

        // Tuple type `[...]`
        if self.is_punct(i, "[") {
            return self.find_matching(i).map_or(i + 1, |c| c + 1);
        }

        // Object/interface/mapped type `{ ... }`
        if self.is_punct(i, "{") {
            return self.find_matching(i).map_or(i + 1, |c| c + 1);
        }

        // Unary `-1` / `+1` numeric literal type
        if (self.is_punct(i, "-") || self.is_punct(i, "+"))
            && i + 1 < self.toks.len()
            && self.toks[i + 1].kind == TokKind::Number
        {
            return i + 2;
        }

        // Template literal type `` `...${T}...` ``
        if self.toks[i].kind == TokKind::TemplateNoSub {
            return i + 1;
        }
        if self.toks[i].kind == TokKind::TemplateHead {
            i += 1;
            let mut depth = 1usize;
            while i < self.toks.len() && depth > 0 {
                match self.toks[i].kind {
                    TokKind::TemplateHead => depth += 1,
                    TokKind::TemplateTail => depth -= 1,
                    _ => {}
                }
                i += 1;
            }
            return i;
        }

        // `import("mod").Type`
        if self.is_ident(i, "import") && self.is_punct(i + 1, "(") {
            if let Some(close) = self.find_matching(i + 1) {
                i = close + 1;
                while self.is_punct(i, ".") && i + 1 < self.toks.len() {
                    i += 2;
                }
                if self.is_punct(i, "<")
                    && let Some(ac) = self.find_matching_angle(i)
                {
                    i = ac + 1;
                }
                return i;
            }
        }

        // Literal or qualified type reference `Foo.Bar<A, B>`
        match self.toks[i].kind {
            TokKind::Ident | TokKind::Number | TokKind::String => {
                i += 1;
                while self.is_punct(i, ".") && i + 1 < self.toks.len() {
                    i += 2;
                }
                if self.is_punct(i, "<")
                    && let Some(close) = self.find_matching_angle(i)
                {
                    i = close + 1;
                }
                i
            }
            _ => i,
        }
    }

    /// Strips a parameter list `( ... )`, returning the index AFTER `)`.
    /// If `reject_param_props` is true (inside a class `constructor`), rejects
    /// `public`/`private`/`protected`/`readonly`/`override` parameter properties.
    fn strip_param_list(
        &mut self,
        open_paren: usize,
        reject_param_props: bool,
    ) -> Result<usize, TsStripError> {
        let Some(close_paren) = self.find_matching(open_paren) else {
            return Ok(open_paren + 1);
        };
        let mut i = open_paren + 1;
        let mut first_param = true;
        while i < close_paren {
            // Parameter property modifiers (`constructor(public x: number)`).
            if self.is_any_ident(i)
                && matches!(
                    self.text(i),
                    "public" | "private" | "protected" | "readonly" | "override"
                )
                && (self.is_any_ident(i + 1)
                    || self.is_punct(i + 1, "{")
                    || self.is_punct(i + 1, "["))
            {
                if reject_param_props {
                    return Err(self.unsupported(
                        i,
                        "TypeScript parameter properties are not supported in strip-only mode",
                    ));
                }
            }

            // Fake `this: Type` first parameter
            if first_param && self.is_ident(i, "this") && self.is_punct(i + 1, ":") {
                let start = i;
                let mut end = self.skip_type_expr(i + 2, false, true, false);
                if end < close_paren && self.is_punct(end, ",") {
                    end += 1;
                }
                self.blank_toks(start, end);
                i = end;
                first_param = false;
                continue;
            }
            first_param = false;

            // Optional rest `...`
            if self.is_punct(i, "...") {
                i += 1;
            }

            // Parameter binding pattern: ident, `{ ... }`, or `[ ... ]`
            if self.is_punct(i, "{") || self.is_punct(i, "[") {
                if let Some(pat_end) = self.find_matching(i) {
                    // Recursively strip any default-value expressions inside the destructuring pattern.
                    self.strip_range(i + 1, pat_end, false)?;
                    i = pat_end + 1;
                } else {
                    i += 1;
                }
            } else if self.is_any_ident(i) {
                i += 1;
            } else {
                i += 1;
                continue;
            }

            // Optional `?` marker on parameter
            if i < close_paren && self.is_punct(i, "?") {
                self.blank_toks(i, i + 1);
                i += 1;
            }
            // Parameter `: Type` annotation
            if i < close_paren && self.is_punct(i, ":") {
                let colon = i;
                let after = self.skip_type_expr(i + 1, false, true, false);
                self.blank_toks(colon, after);
                i = after;
            }
            // Default value `= expr` (strip TS assertions inside the default expr)
            if i < close_paren && self.is_punct(i, "=") {
                let expr_start = i + 1;
                let expr_end = self.find_top_level_delim(expr_start, close_paren, ",");
                self.strip_range(expr_start, expr_end, false)?;
                i = expr_end;
            }
            if i < close_paren && self.is_punct(i, ",") {
                i += 1;
            }
        }
        Ok(close_paren + 1)
    }

    fn find_top_level_delim(&self, start: usize, limit: usize, delim: &str) -> usize {
        let mut i = start;
        let mut depth = 0usize;
        while i < limit {
            if self.toks[i].kind == TokKind::Punct {
                let t = self.text(i);
                match t {
                    "(" | "[" | "{" => depth += 1,
                    ")" | "]" | "}" => depth = depth.saturating_sub(1),
                    "<" if depth == 0 => {
                        if let Some(ac) = self.find_matching_angle(i)
                            && ac < limit
                            && self.is_punct(ac + 1, "(")
                        {
                            i = ac + 1;
                            continue;
                        }
                    }
                    _ if depth == 0 && t == delim => return i,
                    _ => {}
                }
            }
            i += 1;
        }
        limit
    }

    /// Strips a class body `{ ... }`, returning index AFTER `}`.
    fn strip_class_body(&mut self, open_brace: usize) -> Result<usize, TsStripError> {
        let Some(close_brace) = self.find_matching(open_brace) else {
            return Ok(open_brace + 1);
        };
        let mut i = open_brace + 1;
        while i < close_brace {
            if self.is_punct(i, ";") {
                i += 1;
                continue;
            }
            // Static initialization block `static { ... }`
            if self.is_ident(i, "static") && self.is_punct(i + 1, "{") {
                if let Some(bclose) = self.find_matching(i + 1) {
                    self.strip_range(i + 2, bclose, true)?;
                    i = bclose + 1;
                    continue;
                }
            }

            let member_start = i;
            let mut is_ambient_or_abstract = false;
            let mut modifiers_to_blank: Vec<usize> = Vec::new();
            let mut is_accessor = false;

            // Scan leading member modifiers (only when followed by another member token,
            // never when the keyword itself is the field/method name like `readonly = 1`).
            while i < close_brace && self.is_any_ident(i) {
                let kw = self.text(i);
                let is_ts_mod = matches!(
                    kw,
                    "public"
                        | "private"
                        | "protected"
                        | "readonly"
                        | "override"
                        | "abstract"
                        | "declare"
                );
                let is_js_mod = matches!(kw, "static" | "async" | "get" | "set" | "accessor");
                if !is_ts_mod && !is_js_mod {
                    break;
                }
                let next = i + 1;
                if next >= close_brace
                    || self.is_punct(next, "(")
                    || self.is_punct(next, "=")
                    || self.is_punct(next, ":")
                    || self.is_punct(next, "?")
                    || self.is_punct(next, "!")
                    || self.is_punct(next, ";")
                    || self.is_punct(next, "<")
                {
                    break;
                }
                if matches!(kw, "abstract" | "declare") {
                    is_ambient_or_abstract = true;
                }
                if is_ts_mod {
                    modifiers_to_blank.push(i);
                }
                if kw == "get" || kw == "set" {
                    is_accessor = true;
                }
                i += 1;
            }

            // Index signature `[key: string]: Value;`
            if self.is_punct(i, "[")
                && let Some(bclose) = self.find_matching(i)
                && self.is_punct(bclose + 1, ":")
            {
                let mut end = self.skip_type_expr(bclose + 2, false, false, false);
                if end < close_brace && self.is_punct(end, ";") {
                    end += 1;
                }
                self.blank_toks(member_start, end);
                i = end;
                continue;
            }

            // Generator `*`
            if self.is_punct(i, "*") {
                i += 1;
            }

            // Member name: ident, private `#ident`, string, number, or computed `[expr]`
            let is_constructor = !is_accessor && self.is_ident(i, "constructor");
            if self.is_punct(i, "[") {
                if let Some(bclose) = self.find_matching(i) {
                    self.strip_range(i + 1, bclose, false)?;
                    i = bclose + 1;
                } else {
                    i += 1;
                }
            } else if i < close_brace
                && matches!(
                    self.toks[i].kind,
                    TokKind::Ident | TokKind::PrivateIdent | TokKind::String | TokKind::Number
                )
            {
                i += 1;
            } else {
                i += 1;
                continue;
            }

            // Optional `?` or definite assignment `!`
            let mut has_opt_or_bang = false;
            if i < close_brace && (self.is_punct(i, "?") || self.is_punct(i, "!")) {
                has_opt_or_bang = true;
                if !is_ambient_or_abstract {
                    self.blank_toks(i, i + 1);
                }
                i += 1;
            }

            // Generic method type params `<T>`
            let method_tp_start = i;
            let mut has_method_tp = false;
            if i < close_brace
                && self.is_punct(i, "<")
                && let Some(aclose) = self.find_matching_angle(i)
                && self.is_punct(aclose + 1, "(")
            {
                has_method_tp = true;
                if !is_ambient_or_abstract {
                    self.blank_toks(i, aclose + 1);
                }
                i = aclose + 1;
            }

            // Method or overload signature
            if i < close_brace && self.is_punct(i, "(") {
                let param_open = i;
                let Some(param_close) = self.find_matching(param_open) else {
                    i += 1;
                    continue;
                };
                let mut after = param_close + 1;
                let ret_colon = if after < close_brace && self.is_punct(after, ":") {
                    let c = after;
                    after = self.skip_type_expr(after + 1, false, false, true);
                    Some((c, after))
                } else {
                    None
                };

                if is_ambient_or_abstract || !self.is_punct(after, "{") {
                    // Abstract method, ambient method, or overload signature (no body): blank whole member.
                    if after < close_brace && self.is_punct(after, ";") {
                        after += 1;
                    }
                    self.blank_toks(member_start, after);
                    i = after;
                    continue;
                }

                // Concrete method with `{ ... }` body
                for m in modifiers_to_blank {
                    self.blank_toks(m, m + 1);
                }
                let _ = (has_opt_or_bang, method_tp_start, has_method_tp);
                self.strip_param_list(param_open, is_constructor)?;
                if let Some((rc, rend)) = ret_colon {
                    self.blank_toks(rc, rend);
                }
                if let Some(body_close) = self.find_matching(after) {
                    self.strip_range(after + 1, body_close, true)?;
                    i = body_close + 1;
                } else {
                    i = after + 1;
                }
                continue;
            }

            // Class field (with optional `: Type` and optional `= init`)
            let mut field_end = i;
            let mut colon_span: Option<(usize, usize)> = None;
            if field_end < close_brace && self.is_punct(field_end, ":") {
                let c = field_end;
                field_end = self.skip_type_expr(field_end + 1, false, true, false);
                colon_span = Some((c, field_end));
            }
            if is_ambient_or_abstract {
                // `declare x: number;` or `abstract x: number;` -> erase entirely.
                if field_end < close_brace && self.is_punct(field_end, "=") {
                    field_end = self.skip_field_initializer(field_end + 1, close_brace);
                }
                if field_end < close_brace && self.is_punct(field_end, ";") {
                    field_end += 1;
                }
                self.blank_toks(member_start, field_end);
                i = field_end;
                continue;
            }

            for m in modifiers_to_blank {
                self.blank_toks(m, m + 1);
            }
            if let Some((cs, ce)) = colon_span {
                self.blank_toks(cs, ce);
            }
            if field_end < close_brace && self.is_punct(field_end, "=") {
                let init_start = field_end + 1;
                let init_end = self.skip_field_initializer(init_start, close_brace);
                self.strip_range(init_start, init_end, false)?;
                field_end = init_end;
            }
            if field_end < close_brace && self.is_punct(field_end, ";") {
                field_end += 1;
            }
            i = field_end;
        }
        Ok(close_brace + 1)
    }

    fn skip_field_initializer(&self, mut i: usize, limit: usize) -> usize {
        let mut depth = 0usize;
        while i < limit {
            if depth == 0 {
                if self.is_punct(i, ";") {
                    return i;
                }
                // ASI at newline when next token starts a new class member
                if i > 0
                    && self.toks[i].line_before
                    && self.toks[i - 1].kind != TokKind::Punct
                    && !self.is_punct(i, ".")
                    && !self.is_punct(i, "?.")
                    && !self.is_punct(i, "(")
                    && !self.is_punct(i, "[")
                    && !self.is_punct(i, "+")
                    && !self.is_punct(i, "-")
                    && !self.is_punct(i, "?")
                    && !self.is_punct(i, ":")
                    && !self.is_punct(i, "&&")
                    && !self.is_punct(i, "||")
                    && !self.is_punct(i, "??")
                    && !self.is_ident(i, "as")
                    && !self.is_ident(i, "satisfies")
                {
                    return i;
                }
            }
            if self.toks[i].kind == TokKind::Punct {
                match self.text(i) {
                    "(" | "[" | "{" => depth += 1,
                    ")" | "]" | "}" => depth = depth.saturating_sub(1),
                    _ => {}
                }
            }
            i += 1;
        }
        limit
    }

    /// Strips a `class` declaration or expression starting at `class_idx`,
    /// returning the index AFTER the class body `}`.
    fn strip_class(&mut self, class_idx: usize) -> Result<usize, TsStripError> {
        let mut i = class_idx + 1;
        // Optional class name
        if self.is_any_ident(i) && !self.is_ident(i, "extends") && !self.is_ident(i, "implements") {
            i += 1;
        }
        // Optional class type params `<T>`
        if self.is_punct(i, "<")
            && let Some(aclose) = self.find_matching_angle(i)
        {
            self.blank_toks(i, aclose + 1);
            i = aclose + 1;
        }
        // Optional `extends BaseExpr<T>`
        if self.is_ident(i, "extends") {
            i += 1;
            let ext_start = i;
            let mut depth = 0usize;
            while i < self.toks.len() {
                if depth == 0 && (self.is_punct(i, "{") || self.is_ident(i, "implements")) {
                    break;
                }
                if self.toks[i].kind == TokKind::Punct {
                    match self.text(i) {
                        "(" | "[" | "{" => depth += 1,
                        ")" | "]" | "}" => depth = depth.saturating_sub(1),
                        "<" if depth == 0 => {
                            if let Some(aclose) = self.find_matching_angle(i)
                                && (self.is_punct(aclose + 1, "{")
                                    || self.is_ident(aclose + 1, "implements"))
                            {
                                self.blank_toks(i, aclose + 1);
                                i = aclose + 1;
                                continue;
                            }
                        }
                        _ => {}
                    }
                }
                i += 1;
            }
            self.strip_range(ext_start, i, false)?;
        }
        // Optional `implements A, B<T>`
        if self.is_ident(i, "implements") {
            let impl_start = i;
            i += 1;
            while i < self.toks.len() && !self.is_punct(i, "{") {
                i = self.skip_type_expr(i, false, false, true);
                if self.is_punct(i, ",") {
                    i += 1;
                } else {
                    break;
                }
            }
            self.blank_toks(impl_start, i);
        }
        if self.is_punct(i, "{") {
            return self.strip_class_body(i);
        }
        Ok(i)
    }

    /// Strips a `function` declaration/expression (or blanks an overload signature).
    fn strip_function(
        &mut self,
        decl_start: usize,
        fn_idx: usize,
        stmt_ctx: bool,
    ) -> Result<usize, TsStripError> {
        let mut i = fn_idx + 1;
        if self.is_punct(i, "*") {
            i += 1;
        }
        if self.is_any_ident(i) {
            i += 1;
        }
        let mut tp_span = None;
        if self.is_punct(i, "<")
            && let Some(aclose) = self.find_matching_angle(i)
        {
            tp_span = Some((i, aclose + 1));
            i = aclose + 1;
        }
        if !self.is_punct(i, "(") {
            return Ok(i);
        }
        let param_open = i;
        let Some(param_close) = self.find_matching(param_open) else {
            return Ok(param_open + 1);
        };
        let mut after = param_close + 1;
        let ret_span = if self.is_punct(after, ":") {
            let c = after;
            after = self.skip_type_expr(after + 1, false, false, true);
            Some((c, after))
        } else {
            None
        };

        if stmt_ctx && !self.is_punct(after, "{") {
            // Function overload signature (no body): blank whole declaration.
            if self.is_punct(after, ";") {
                after += 1;
            }
            self.blank_toks(decl_start, after);
            return Ok(after);
        }

        if let Some((ts, te)) = tp_span {
            self.blank_toks(ts, te);
        }
        self.strip_param_list(param_open, false)?;
        if let Some((rs, re)) = ret_span {
            self.blank_toks(rs, re);
        }
        if self.is_punct(after, "{")
            && let Some(bclose) = self.find_matching(after)
        {
            self.strip_range(after + 1, bclose, true)?;
            return Ok(bclose + 1);
        }
        Ok(after)
    }

    /// Handles `import ...` and `export ...` declarations.
    fn strip_import_export(
        &mut self,
        start: usize,
        end_limit: usize,
    ) -> Result<usize, TsStripError> {
        let is_import = self.is_ident(start, "import");
        let mut i = start + 1;

        // Dynamic `import(...)` or `import.meta` is an expression, not a declaration.
        if is_import && (self.is_punct(i, "(") || self.is_punct(i, ".")) {
            return Ok(start + 1);
        }

        // Reject `export = expr` and `import X = require(...)` (non-erasable CJS TS syntax).
        if !is_import && self.is_punct(i, "=") {
            return Err(self.unsupported(
                start,
                "`export =` is not supported in TypeScript strip-only mode",
            ));
        }
        if is_import && self.is_any_ident(i) && self.is_punct(i + 1, "=") {
            return Err(self.unsupported(
                start,
                "`import =` is not supported in TypeScript strip-only mode",
            ));
        }

        // `import type ...` or `export type ...`
        if self.is_ident(i, "type")
            && self.same_line(i)
            && !self.is_ident(i + 1, "from")
            && !self.is_punct(i + 1, ",")
            && !self.is_punct(i + 1, "as")
        {
            // `export type Foo = ...` -> type alias declaration
            if !is_import
                && self.is_any_ident(i + 1)
                && (self.is_punct(i + 2, "=") || self.is_punct(i + 2, "<"))
            {
                let mut cur = i + 2;
                if self.is_punct(cur, "<")
                    && let Some(ac) = self.find_matching_angle(cur)
                {
                    cur = ac + 1;
                }
                if self.is_punct(cur, "=") {
                    let after = self.skip_type_expr(cur + 1, false, false, false);
                    let fin = if after < end_limit && self.is_punct(after, ";") {
                        after + 1
                    } else {
                        after
                    };
                    self.blank_toks(start, fin);
                    return Ok(fin);
                }
            }
            // `import type { ... } from '...'` / `import type Foo from '...'` / `export type { ... } [from '...']` / `export type * from '...'`
            let mut cur = i + 1;
            while cur < end_limit {
                if self.is_punct(cur, "{")
                    && let Some(bc) = self.find_matching(cur)
                {
                    cur = bc + 1;
                    continue;
                }
                if self.is_punct(cur, ";") {
                    cur += 1;
                    break;
                }
                if cur > i + 1 && self.toks[cur].line_before && !self.is_ident(cur, "from") {
                    break;
                }
                cur += 1;
            }
            self.blank_toks(start, cur);
            return Ok(cur);
        }

        // `export interface ...`
        if !is_import && self.is_ident(i, "interface") && self.same_line(i) {
            if let Some(after) = self.try_skip_interface(i, end_limit) {
                self.blank_toks(start, after);
                return Ok(after);
            }
        }

        // `export declare ...`
        if !is_import && self.is_ident(i, "declare") && self.same_line(i) {
            let after = self.skip_ambient_decl(i + 1, end_limit);
            self.blank_toks(start, after);
            return Ok(after);
        }

        // `export abstract class ...`
        if !is_import && self.is_ident(i, "abstract") && self.is_ident(i + 1, "class") {
            self.blank_toks(i, i + 1);
            return self.strip_class(i + 1);
        }

        // `export [async] function ...` (including overload signatures)
        if !is_import {
            let fn_idx = if self.is_ident(i, "async") && self.is_ident(i + 1, "function") {
                Some(i + 1)
            } else if self.is_ident(i, "function") {
                Some(i)
            } else {
                None
            };
            if let Some(fi) = fn_idx {
                return self.strip_function(start, fi, true);
            }
            if self.is_ident(i, "class") {
                return self.strip_class(i);
            }
            if self.is_ident(i, "enum")
                || (self.is_ident(i, "const") && self.is_ident(i + 1, "enum"))
            {
                return Err(
                    self.unsupported(i, "TypeScript `enum` is not supported in strip-only mode")
                );
            }
            if (self.is_ident(i, "namespace") || self.is_ident(i, "module"))
                && self.same_line(i + 1)
                && self.is_any_ident(i + 1)
            {
                return Err(self.unsupported(
                    i,
                    "TypeScript `namespace` is not supported in strip-only mode",
                ));
            }
            // `export default ...` or `export const/let/var ...` -> continue normal scan at `i`.
            if self.is_ident(i, "default")
                || self.is_ident(i, "const")
                || self.is_ident(i, "let")
                || self.is_ident(i, "var")
            {
                return Ok(i);
            }
        }

        // Handle inline `type` modifiers in `import [def,] { type A, B } from '...'`
        // and `export { type A, B } [from '...']`.
        let mut has_default_or_ns = false;
        if is_import {
            if self.is_any_ident(i) && !self.is_ident(i, "from") {
                has_default_or_ns = true;
                i += 1;
                if self.is_punct(i, ",") {
                    i += 1;
                }
            }
            if self.is_punct(i, "*") {
                has_default_or_ns = true;
            }
        }

        if self.is_punct(i, "{")
            && let Some(bclose) = self.find_matching(i)
        {
            let mut cur = i + 1;
            let mut value_specs = 0usize;
            let mut type_specs = 0usize;
            while cur < bclose {
                let spec_start = cur;
                let is_type_spec = self.is_ident(cur, "type")
                    && cur + 1 < bclose
                    && (self.is_any_ident(cur + 1) || self.toks[cur + 1].kind == TokKind::String)
                    && !self.is_ident(cur + 1, "as");
                if is_type_spec {
                    type_specs += 1;
                    cur += 2;
                    if cur < bclose && self.is_ident(cur, "as") && cur + 1 < bclose {
                        cur += 2;
                    }
                    if cur < bclose && self.is_punct(cur, ",") {
                        cur += 1;
                    }
                    self.blank_toks(spec_start, cur);
                } else {
                    value_specs += 1;
                    while cur < bclose && !self.is_punct(cur, ",") {
                        cur += 1;
                    }
                    if cur < bclose && self.is_punct(cur, ",") {
                        cur += 1;
                    }
                }
            }

            // Advance past optional `from '...' [with { ... }] [;]`
            let mut end = bclose + 1;
            if end < end_limit && self.is_ident(end, "from") {
                end += 1;
                if end < end_limit && self.toks[end].kind == TokKind::String {
                    end += 1;
                }
                if end < end_limit
                    && (self.is_ident(end, "with") || self.is_ident(end, "assert"))
                    && self.is_punct(end + 1, "{")
                    && let Some(wc) = self.find_matching(end + 1)
                {
                    end = wc + 1;
                }
            }
            if end < end_limit && self.is_punct(end, ";") {
                end += 1;
            }
            // If every named specifier was `type`-only and there is no default/ns binding,
            // blank the entire `import` / `export` statement cleanly.
            if type_specs > 0 && value_specs == 0 && !has_default_or_ns {
                self.blank_toks(start, end);
            }
            return Ok(end);
        }

        // Skip plain `import ... from '...'` / `export * as ns from '...'` so `as` isn't misread.
        let mut cur = i;
        while cur < end_limit {
            if self.is_punct(cur, ";") {
                return Ok(cur + 1);
            }
            if cur > i
                && self.toks[cur].line_before
                && !self.is_ident(cur, "from")
                && !self.is_ident(cur, "with")
                && !self.is_ident(cur, "assert")
            {
                return Ok(cur);
            }
            cur += 1;
        }
        Ok(cur)
    }

    fn try_skip_interface(&self, iface_idx: usize, limit: usize) -> Option<usize> {
        let mut i = iface_idx + 1;
        if i >= limit || !self.same_line(i) || !self.is_any_ident(i) {
            return None;
        }
        i += 1;
        if i < limit
            && self.is_punct(i, "<")
            && let Some(ac) = self.find_matching_angle(i)
        {
            i = ac + 1;
        }
        if i < limit && self.is_ident(i, "extends") {
            i += 1;
            while i < limit && !self.is_punct(i, "{") {
                i = self.skip_type_expr(i, false, false, true);
                if self.is_punct(i, ",") {
                    i += 1;
                } else {
                    break;
                }
            }
        }
        if i < limit
            && self.is_punct(i, "{")
            && let Some(bc) = self.find_matching(i)
        {
            return Some(bc + 1);
        }
        None
    }

    fn skip_ambient_decl(&self, mut i: usize, limit: usize) -> usize {
        // `declare global { ... }`, `declare module '...' { ... }`, `declare namespace X { ... }`,
        // `declare class ... { ... }`, `declare interface ... { ... }`, `declare enum ... { ... }`,
        // `declare function ...(...): T;`, `declare const/let/var x: T;`, `declare type X = T;`
        if i >= limit {
            return i;
        }
        if self.is_ident(i, "abstract") || self.is_ident(i, "async") {
            i += 1;
        }
        if self.is_ident(i, "type") {
            i += 1;
            if self.is_any_ident(i) {
                i += 1;
            }
            if self.is_punct(i, "<")
                && let Some(ac) = self.find_matching_angle(i)
            {
                i = ac + 1;
            }
            if self.is_punct(i, "=") {
                i = self.skip_type_expr(i + 1, false, false, false);
            }
            if i < limit && self.is_punct(i, ";") {
                i += 1;
            }
            return i;
        }
        if self.is_ident(i, "interface")
            && let Some(after) = self.try_skip_interface(i, limit)
        {
            return after;
        }
        if self.is_ident(i, "const") && self.is_ident(i + 1, "enum") {
            i += 1;
        }
        if self.is_ident(i, "class")
            || self.is_ident(i, "enum")
            || self.is_ident(i, "namespace")
            || self.is_ident(i, "module")
            || self.is_ident(i, "global")
        {
            let is_mod = self.is_ident(i, "module");
            i += 1;
            while i < limit && !self.is_punct(i, "{") && !self.is_punct(i, ";") {
                if is_mod && self.toks[i].line_before {
                    return i;
                }
                i += 1;
            }
            if i < limit
                && self.is_punct(i, "{")
                && let Some(bc) = self.find_matching(i)
            {
                return bc + 1;
            }
            if i < limit && self.is_punct(i, ";") {
                return i + 1;
            }
            return i;
        }
        // `declare var/let/const/function ...`
        let mut depth = 0usize;
        while i < limit {
            if depth == 0 && self.is_punct(i, ";") {
                return i + 1;
            }
            if depth == 0 && i > 0 && self.toks[i].line_before {
                let prev = self.toks[i - 1];
                let prev_continues = prev.kind == TokKind::Punct
                    && matches!(prev.text(self.src), ":" | "," | "|" | "&" | "=" | "=>");
                if !prev_continues {
                    return i;
                }
            }
            if self.toks[i].kind == TokKind::Punct {
                match self.text(i) {
                    "(" | "[" | "{" => depth += 1,
                    ")" | "]" | "}" => depth = depth.saturating_sub(1),
                    _ => {}
                }
            }
            i += 1;
        }
        i
    }

    /// Strips type annotations on `let`/`const`/`var` declarators.
    fn strip_var_decl(&mut self, kw_idx: usize, limit: usize) -> Result<usize, TsStripError> {
        let mut i = kw_idx + 1;
        while i < limit {
            // Binding pattern
            if self.is_punct(i, "{") || self.is_punct(i, "[") {
                if let Some(pat_end) = self.find_matching(i) {
                    self.strip_range(i + 1, pat_end, false)?;
                    i = pat_end + 1;
                } else {
                    break;
                }
            } else if self.is_any_ident(i) {
                i += 1;
            } else {
                break;
            }

            // Optional definite assignment `!`
            if i < limit && self.is_punct(i, "!") && self.is_punct(i + 1, ":") {
                self.blank_toks(i, i + 1);
                i += 1;
            }

            // Optional `: Type` annotation
            if i < limit && self.is_punct(i, ":") {
                let colon = i;
                let after = self.skip_type_expr(i + 1, false, true, false);
                self.blank_toks(colon, after);
                i = after;
            }

            // Optional `= initializer`
            if i < limit && self.is_punct(i, "=") {
                let init_start = i + 1;
                let init_end = self.find_var_init_end(init_start, limit);
                self.strip_range(init_start, init_end, false)?;
                i = init_end;
            }

            if i < limit && self.is_punct(i, ",") {
                i += 1;
                continue;
            }
            break;
        }
        Ok(i)
    }

    fn find_var_init_end(&self, mut i: usize, limit: usize) -> usize {
        let mut depth = 0usize;
        while i < limit {
            if depth == 0 {
                if self.is_punct(i, ",") || self.is_punct(i, ";") {
                    return i;
                }
                if self.is_ident(i, "of") || self.is_ident(i, "in") {
                    return i;
                }
            }
            if self.toks[i].kind == TokKind::Punct {
                match self.text(i) {
                    "(" | "[" | "{" => depth += 1,
                    ")" | "]" | "}" => {
                        if depth == 0 {
                            return i;
                        }
                        depth -= 1;
                    }
                    "<" if depth == 0 => {
                        if let Some(ac) = self.find_matching_angle(i)
                            && ac < limit
                            && (self.is_punct(ac + 1, "(")
                                || self.toks.get(ac + 1).is_some_and(|t| {
                                    matches!(t.kind, TokKind::TemplateNoSub | TokKind::TemplateHead)
                                }))
                        {
                            i = ac + 1;
                            continue;
                        }
                    }
                    _ => {}
                }
            }
            i += 1;
        }
        limit
    }

    /// Checks whether `(` at `paren_idx` begins an arrow function parameter list
    /// `(...) =>` or `(...): RetType =>`. Returns `Some((close_paren, ret_colon_span))`.
    fn probe_arrow_params(&self, paren_idx: usize) -> Option<(usize, Option<(usize, usize)>)> {
        let close = self.find_matching(paren_idx)?;
        let after = close + 1;
        if self.is_punct(after, "=>") && self.same_line(after) {
            return Some((close, None));
        }
        if self.is_punct(after, ":") {
            let ret_end = self.skip_type_expr(after + 1, true, false, false);
            if self.is_punct(ret_end, "=>") && self.same_line(ret_end) {
                return Some((close, Some((after, ret_end))));
            }
        }
        None
    }

    fn prev_is_expr_end(&self, idx: usize) -> bool {
        if idx == 0 {
            return false;
        }
        let prev = self.toks[idx - 1];
        match prev.kind {
            TokKind::Number
            | TokKind::String
            | TokKind::Regex
            | TokKind::TemplateNoSub
            | TokKind::TemplateTail
            | TokKind::PrivateIdent => true,
            TokKind::Ident => !matches!(
                prev.text(self.src),
                "return"
                    | "throw"
                    | "case"
                    | "yield"
                    | "await"
                    | "typeof"
                    | "void"
                    | "delete"
                    | "in"
                    | "instanceof"
                    | "of"
                    | "new"
                    | "else"
                    | "do"
                    | "const"
                    | "let"
                    | "var"
                    | "function"
                    | "class"
                    | "import"
                    | "export"
            ),
            TokKind::Punct => matches!(prev.text(self.src), ")" | "]"),
            TokKind::TemplateHead | TokKind::TemplateMiddle => false,
        }
    }

    fn strip_range(
        &mut self,
        start: usize,
        end: usize,
        allow_stmts: bool,
    ) -> Result<(), TsStripError> {
        let mut i = start;
        let mut stmt_start = allow_stmts;

        while i < end {
            // Skip comments/trivia already omitted; inspect token `i`.
            let at_stmt = allow_stmts && stmt_start;

            // Statements that only trigger at statement boundaries
            if at_stmt {
                // `import` / `export`
                if self.is_ident(i, "import") || self.is_ident(i, "export") {
                    i = self.strip_import_export(i, end)?;
                    stmt_start = true;
                    continue;
                }
                // `interface Foo { ... }`
                if self.is_ident(i, "interface")
                    && let Some(after) = self.try_skip_interface(i, end)
                {
                    self.blank_toks(i, after);
                    i = after;
                    stmt_start = true;
                    continue;
                }
                // `type Foo<T> = ...`
                if self.is_ident(i, "type") && self.same_line(i + 1) && self.is_any_ident(i + 1) {
                    let mut cur = i + 2;
                    if cur < end
                        && self.is_punct(cur, "<")
                        && let Some(ac) = self.find_matching_angle(cur)
                    {
                        cur = ac + 1;
                    }
                    if cur < end && self.is_punct(cur, "=") {
                        let mut after = self.skip_type_expr(cur + 1, false, false, false);
                        if after < end && self.is_punct(after, ";") {
                            after += 1;
                        }
                        self.blank_toks(i, after);
                        i = after;
                        stmt_start = true;
                        continue;
                    }
                }
                // `declare ...` (ambient declaration, erased completely)
                if self.is_ident(i, "declare")
                    && self.same_line(i + 1)
                    && self.is_any_ident(i + 1)
                    && matches!(
                        self.text(i + 1),
                        "var"
                            | "let"
                            | "const"
                            | "function"
                            | "async"
                            | "class"
                            | "abstract"
                            | "interface"
                            | "type"
                            | "enum"
                            | "namespace"
                            | "module"
                            | "global"
                    )
                {
                    let after = self.skip_ambient_decl(i + 1, end);
                    self.blank_toks(i, after);
                    i = after;
                    stmt_start = true;
                    continue;
                }
                // `abstract class Foo ...`
                if self.is_ident(i, "abstract")
                    && self.same_line(i + 1)
                    && self.is_ident(i + 1, "class")
                {
                    self.blank_toks(i, i + 1);
                    i = self.strip_class(i + 1)?;
                    stmt_start = true;
                    continue;
                }
                // Non-erasable `enum` / `const enum`
                if self.is_ident(i, "enum")
                    || (self.is_ident(i, "const")
                        && self.same_line(i + 1)
                        && self.is_ident(i + 1, "enum"))
                {
                    return Err(self
                        .unsupported(i, "TypeScript `enum` is not supported in strip-only mode"));
                }
                // Non-erasable `namespace Foo { ... }` / `module Foo { ... }`
                if (self.is_ident(i, "namespace") || self.is_ident(i, "module"))
                    && self.same_line(i + 1)
                    && self.is_any_ident(i + 1)
                    && (self.is_punct(i + 2, "{") || self.is_punct(i + 2, "."))
                {
                    return Err(self.unsupported(
                        i,
                        "TypeScript `namespace` is not supported in strip-only mode",
                    ));
                }
                // `async function ...` (overload or decl)
                if self.is_ident(i, "async")
                    && self.same_line(i + 1)
                    && self.is_ident(i + 1, "function")
                {
                    i = self.strip_function(i, i + 1, true)?;
                    stmt_start = true;
                    continue;
                }
            }

            // `const` / `let` / `var` variable declarations (valid at stmt start or `for (let x: T = ...)`)
            if (self.is_ident(i, "const") || self.is_ident(i, "let") || self.is_ident(i, "var"))
                && !(i > start && self.is_punct(i - 1, "."))
                && (self.is_any_ident(i + 1)
                    || self.is_punct(i + 1, "{")
                    || self.is_punct(i + 1, "["))
                && !(self.is_ident(i, "let") && self.is_ident(i + 1, "of"))
            {
                i = self.strip_var_decl(i, end)?;
                stmt_start = false;
                continue;
            }

            // `function` declaration or expression
            if self.is_ident(i, "function") && !(i > start && self.is_punct(i - 1, ".")) {
                i = self.strip_function(i, i, at_stmt)?;
                stmt_start = at_stmt;
                continue;
            }

            // `class` declaration or expression
            if self.is_ident(i, "class") && !(i > start && self.is_punct(i - 1, ".")) {
                i = self.strip_class(i)?;
                stmt_start = at_stmt;
                continue;
            }

            // `catch (e: unknown)`
            if self.is_ident(i, "catch")
                && self.is_punct(i + 1, "(")
                && let Some(pclose) = self.find_matching(i + 1)
            {
                self.strip_param_list(i + 1, false)?;
                i = pclose + 1;
                stmt_start = false;
                continue;
            }

            // Generic arrow function `<T,>(x: T): T => ...` or generic call `fn<T>(...)` / `tag<T>`...``
            if self.is_punct(i, "<")
                && let Some(aclose) = self.find_matching_angle(i)
            {
                let next = aclose + 1;
                // Case 1: Generic arrow function `<T>(...) =>` or `<T>(...): R =>`
                if next < end
                    && self.is_punct(next, "(")
                    && let Some((pclose, ret_span)) = self.probe_arrow_params(next)
                {
                    self.blank_toks(i, next);
                    self.strip_param_list(next, false)?;
                    if let Some((rs, re)) = ret_span {
                        self.blank_toks(rs, re);
                    }
                    i = ret_span.map_or(pclose + 1, |(_, re)| re);
                    stmt_start = false;
                    continue;
                }
                // Case 2: Generic call / constructor / tagged template `expr<T>(...)` or `expr<T>`...``
                if self.prev_is_expr_end(i)
                    && next < end
                    && (self.is_punct(next, "(")
                        || self.toks[next].kind == TokKind::TemplateNoSub
                        || self.toks[next].kind == TokKind::TemplateHead)
                {
                    self.blank_toks(i, next);
                    i = next;
                    stmt_start = false;
                    continue;
                }
            }

            // Non-generic arrow function `(x: T): R => ...`
            if self.is_punct(i, "(")
                && let Some((pclose, ret_span)) = self.probe_arrow_params(i)
            {
                self.strip_param_list(i, false)?;
                if let Some((rs, re)) = ret_span {
                    self.blank_toks(rs, re);
                }
                i = ret_span.map_or(pclose + 1, |(_, re)| re);
                stmt_start = false;
                continue;
            }

            // Object literal method `foo<T>(a: number): string { ... }` inside `{ ... }`
            if !allow_stmts
                && (self.is_any_ident(i) || self.toks[i].kind == TokKind::String)
                && !(i > start && self.is_punct(i - 1, "."))
            {
                let mut cur = i + 1;
                let mut tp_span = None;
                if cur < end
                    && self.is_punct(cur, "<")
                    && let Some(ac) = self.find_matching_angle(cur)
                {
                    tp_span = Some((cur, ac + 1));
                    cur = ac + 1;
                }
                if cur < end
                    && self.is_punct(cur, "(")
                    && let Some(pclose) = self.find_matching(cur)
                {
                    let mut after = pclose + 1;
                    let ret_span = if after < end && self.is_punct(after, ":") {
                        let c = after;
                        after = self.skip_type_expr(after + 1, false, false, true);
                        Some((c, after))
                    } else {
                        None
                    };
                    if after < end && self.is_punct(after, "{") {
                        if let Some((ts, te)) = tp_span {
                            self.blank_toks(ts, te);
                        }
                        self.strip_param_list(cur, false)?;
                        if let Some((rs, re)) = ret_span {
                            self.blank_toks(rs, re);
                        }
                        if let Some(bclose) = self.find_matching(after) {
                            self.strip_range(after + 1, bclose, true)?;
                            i = bclose + 1;
                            continue;
                        }
                    }
                }
            }

            // `expr as Type` / `expr satisfies Type` (restricted: same line, after expression)
            if (self.is_ident(i, "as") || self.is_ident(i, "satisfies"))
                && self.same_line(i)
                && self.prev_is_expr_end(i)
            {
                let after = self.skip_type_expr(i + 1, false, false, false);
                self.blank_toks(i, after);
                i = after;
                stmt_start = false;
                continue;
            }

            // Postfix non-null assertion `expr!` (same line, after expr, not `!=`/`!==`)
            if self.is_punct(i, "!") && self.same_line(i) && self.prev_is_expr_end(i) {
                self.blank_toks(i, i + 1);
                i += 1;
                stmt_start = false;
                continue;
            }

            // Update `stmt_start` tracking for subsequent tokens
            if self.toks[i].kind == TokKind::Punct {
                let p = self.text(i);
                stmt_start = matches!(p, ";" | "{" | "}" | "=>")
                    || (p == ")" && self.closes_control_header(i, start));
            } else if self.toks[i].kind == TokKind::Ident
                && matches!(self.text(i), "else" | "do" | "try" | "finally")
            {
                stmt_start = true;
            } else {
                stmt_start = false;
            }
            i += 1;
        }
        Ok(())
    }

    fn closes_control_header(&self, close_paren: usize, lower_bound: usize) -> bool {
        let mut depth = 0usize;
        let mut i = close_paren;
        while i >= lower_bound {
            if self.toks[i].kind == TokKind::Punct {
                match self.text(i) {
                    ")" => depth += 1,
                    "(" => {
                        depth -= 1;
                        if depth == 0 {
                            return i > lower_bound
                                && self.toks[i - 1].kind == TokKind::Ident
                                && matches!(self.text(i - 1), "if" | "for" | "while" | "with");
                        }
                    }
                    _ => {}
                }
            }
            if i == lower_bound {
                break;
            }
            i -= 1;
        }
        false
    }

    fn finish(mut self) -> Result<String, TsStripError> {
        let len = self.toks.len();
        self.strip_range(0, len, true)?;
        // SAFETY: `self.out` started as valid UTF-8 `self.src.as_bytes()` and
        // `blank_bytes` only replaces whole token byte spans with ASCII spaces
        // (0x20), preserving every untouched UTF-8 sequence intact.
        Ok(String::from_utf8(self.out)
            .unwrap_or_else(|e| String::from_utf8_lossy(e.as_bytes()).into_owned()))
    }
}

/// Strips erasable TypeScript syntax from `source`, preserving 1:1 line and
/// column numbers by replacing removed spans with spaces.
pub fn strip_typescript_types(source: &str) -> Result<String, TsStripError> {
    Stripper::new(source).finish()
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
                if text == "function" || text == "class" {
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::parser::{parse_module, parse_program};

    fn strip_and_parse(src: &str, is_module: bool) -> String {
        let out = strip_typescript_types(src).expect("strip_typescript_types succeeded");
        assert_eq!(
            out.lines().count(),
            src.lines().count(),
            "line count must be preserved 1:1:\n--- input ---\n{src}\n--- output ---\n{out}"
        );
        let parsed = if is_module {
            parse_module(&out)
        } else {
            parse_program(&out, false)
        };
        parsed
            .unwrap_or_else(|e| panic!("stripped JS failed to parse: {e}\n--- output ---\n{out}"));
        out
    }

    #[test]
    fn strips_interfaces_types_imports_and_generics() {
        let src = r#"
import type { Foo, Bar } from './types.ts';
import { type OnlyType } from './only.ts';
import { type Baz, realVal, type Qux as Q } from './mix.ts';
export type Result<T> = { ok: true; value: T } | { ok: false; err: Error };
export interface Greeter<T extends string = string> {
  greet(name: T): string;
}
declare const HOST_FLAG: boolean;
declare namespace Ambient { export const x: number; }
declare enum AmbientEnum { A = 1 }

function id<T>(x: T): T;
function id<T>(x: T): T {
  return x;
}

const arrow = <T,>(v: T): T => v;
const typed: Result<number> = { ok: true, value: id<number>(42) as number satisfies number };
const nonNull = typed!.value;
export { type Result, realVal, arrow, nonNull };
"#;
        let out = strip_and_parse(src, true);
        assert!(!out.contains("./types.ts"));
        assert!(!out.contains("./only.ts"));
        assert!(out.contains("realVal"));
    }

    #[test]
    fn strips_classes_modifiers_and_preserves_uninitialized_fields() {
        let src = r#"
abstract class Base<T> {
  abstract hi(): string;
  declare ghost: number;
  x: number;
  readonly = 99;
}
class Impl extends Base<string> implements Greeter {
  private readonly prefix: string = 'hi ';
  public hi(): string { return this.prefix; }
  override greet(this: Impl, name: string, opt?: number): string {
    return `${this.prefix}${name as string}${(opt ?? 0)!}`;
  }
}
"#;
        let out = strip_and_parse(src, false);
        assert!(out.contains("x        ;"));
        assert!(out.contains("readonly = 99;"));
    }

    #[test]
    fn preserves_comparisons_ternaries_and_regexes() {
        let src = r#"
const a = 1;
const b = 2;
const c = 3;
const d = 4;
const cmp = a < b && c > (d);
const tern = cmp ? a : b;
const re = /foo: string/g;
const type = 10;
const sum = type + 5;
"#;
        let out = strip_and_parse(src, false);
        assert!(out.contains("a < b && c > (d)"));
        assert!(out.contains("cmp ? a : b"));
        assert!(out.contains("/foo: string/g"));
        assert!(out.contains("const type = 10;"));
    }

    #[test]
    fn rejects_non_erasable_typescript_syntax() {
        for bad in [
            "enum Color { Red, Blue }",
            "export enum E { A = 1 }",
            "const enum Fast { X = 1 }",
            "namespace Foo { export const x = 1; }",
            "class C { constructor(public x: number) {} }",
            "import x = require('./a');",
            "export = 42;",
        ] {
            let err = strip_typescript_types(bad).expect_err(&format!("must reject: {bad}"));
            assert_eq!(err.code, "ERR_UNSUPPORTED_TYPESCRIPT_SYNTAX");
        }
    }
}
