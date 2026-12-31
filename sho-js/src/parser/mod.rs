//! ES6+ JavaScript parser with stack-safe true-nesting guards, iterative
//! Pratt expression parsing, Automatic Semicolon Insertion (ASI), and early
//! syntax validation.

mod expr;
mod stmt;
mod validate;

use std::collections::VecDeque;

use crate::ast::{FuncNode, LazyFuncBody, Pattern, Program, PropKey, Stmt};
use crate::error::{CompileError, CompileResult, syntax_err};
use crate::fxhash::FxHashSet;
use crate::lexer::{Lexer, Token, TokenKind};

use self::validate::{validate_function_early_errors_with_lex, validate_stmts_private_names};

const MAX_PARSE_DEPTH: usize = 128;

/// Controls when cold non-IIFE block function bodies are pre-parsed lazily
/// instead of building full ASTs upfront.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct LazyParseConfig {
    /// Minimum total script byte length before lazy pre-parsing activates.
    /// `usize::MAX` disables lazy pre-parsing completely.
    pub min_script_bytes: usize,
    /// Minimum token count inside `{ ... }` (exclusive of `{` and `}`) before
    /// deferring a function body; tiny 1-line helpers stay eager inside the
    /// parent module.
    pub min_func_tokens: usize,
}

impl LazyParseConfig {
    pub const DISABLED: Self = Self {
        min_script_bytes: usize::MAX,
        min_func_tokens: usize::MAX,
    };

    /// Production default: eager for small/medium modules (< 32 KiB) and
    /// small helper functions (<= 48 tokens), lazy for large non-IIFE bodies.
    pub const DEFAULT: Self = Self {
        min_script_bytes: 32 * 1024,
        min_func_tokens: 48,
    };

    /// Forces lazy pre-parsing on every eligible non-IIFE block function
    /// regardless of script or body size (used by tests and benchmarks).
    pub const FORCE_ALL: Self = Self {
        min_script_bytes: 0,
        min_func_tokens: 0,
    };
}

/// Lexical parser context captured when a function is lazily pre-parsed and
/// replayed identically on delazification.
#[derive(Clone, Debug)]
pub struct LazyFuncContext {
    pub name: Option<String>,
    pub is_arrow: bool,
    pub is_method: bool,
    pub is_generator: bool,
    pub is_async: bool,
    pub parent_strict: bool,
    pub is_module: bool,
    pub in_method: bool,
    pub in_derived_ctor: bool,
    pub allow_new_target: bool,
}

pub fn parse_program(src: &str, force_strict: bool) -> CompileResult<Program> {
    parse_eval_program_with_lazy(src, force_strict, false, LazyParseConfig::DISABLED)
}

pub fn parse_program_with_lazy(
    src: &str,
    force_strict: bool,
    lazy: LazyParseConfig,
) -> CompileResult<Program> {
    parse_eval_program_with_lazy(src, force_strict, false, lazy)
}

pub fn parse_eval_program(
    src: &str,
    force_strict: bool,
    allow_new_target: bool,
) -> CompileResult<Program> {
    parse_eval_program_with_lazy(
        src,
        force_strict,
        allow_new_target,
        LazyParseConfig::DISABLED,
    )
}

pub fn parse_eval_program_with_lazy(
    src: &str,
    force_strict: bool,
    allow_new_target: bool,
    lazy: LazyParseConfig,
) -> CompileResult<Program> {
    let mut parser = Parser::new(src, src.len(), 0, force_strict, false, lazy)?;
    if allow_new_target {
        parser.in_function = 1;
    }
    parser.parse_program()
}

pub fn parse_module(src: &str) -> CompileResult<Program> {
    parse_module_with_lazy(src, LazyParseConfig::DISABLED)
}

pub fn parse_module_with_lazy(src: &str, lazy: LazyParseConfig) -> CompileResult<Program> {
    let mut parser = Parser::new(src, src.len(), 0, true, true, lazy)?;
    parser.parse_program()
}

/// Delazifies a single previously pre-parsed function from its root script
/// source `src`, parsing its own parameters and body eagerly while allowing
/// nested cold functions inside its body to remain lazily pre-parsed with
/// root-relative byte offsets.
pub fn parse_lazy_func_slice(
    src: &str,
    params_start: u32,
    body_start: u32,
    body_end: u32,
    ctx: &LazyFuncContext,
    lazy: LazyParseConfig,
) -> CompileResult<FuncNode> {
    let ps = params_start as usize;
    let bs = body_start as usize;
    let be = body_end as usize;
    if ps > bs || bs > be || be > src.len() {
        return Err(syntax_err("invalid lazy function source span"));
    }
    let params_src = &src[ps..bs];
    let body_src = &src[bs..be];

    // 1. Parse parameter list from `params_src`.
    let mut p_parser = Parser::new(
        params_src,
        src.len(),
        params_start,
        ctx.parent_strict,
        ctx.is_module,
        LazyParseConfig::DISABLED,
    )?;
    p_parser.in_method = ctx.in_method;
    p_parser.in_derived_ctor = ctx.in_derived_ctor;
    p_parser.allow_new_target = ctx.allow_new_target;
    let (params, rest) = {
        let res = if ctx.is_arrow {
            if matches!(p_parser.cur_kind(), TokenKind::LParen) {
                let pair = p_parser.parse_param_list(ctx.is_async, false);
                pair.and_then(|pair| {
                    p_parser.expect(&TokenKind::Arrow)?;
                    Ok(pair)
                })
            } else if let TokenKind::Ident(n) = p_parser.cur_kind().clone() {
                p_parser.bump();
                p_parser
                    .expect(&TokenKind::Arrow)
                    .map(|()| (vec![Pattern::Ident(n)], None))
            } else {
                Err(syntax_err("invalid lazy arrow parameter list"))
            }
        } else {
            p_parser.parse_param_list(ctx.is_async, ctx.is_generator)
        };
        p_parser.finish_lex_err(res)?
    };
    if !matches!(p_parser.cur_kind(), TokenKind::Eof) {
        return Err(syntax_err(
            "unexpected trailing token in lazy parameter list",
        ));
    }

    // 2. Parse this function's own body eagerly (nested cold functions inside
    //    `body_src` may still be pre-parsed lazily with `base_offset = body_start`).
    let mut b_parser = Parser::new(
        body_src,
        src.len(),
        body_start,
        ctx.parent_strict,
        ctx.is_module,
        lazy,
    )?;
    b_parser.in_method = ctx.in_method;
    b_parser.in_derived_ctor = ctx.in_derived_ctor;
    b_parser.allow_new_target = ctx.allow_new_target;
    let (stmts, top_lex_names, is_strict, body_has_use_strict) = {
        let res = if ctx.is_arrow && !matches!(b_parser.cur_kind(), TokenKind::LBrace) {
            b_parser.in_function += 1;
            let expr = b_parser.parse_assign_expr();
            b_parser.in_function -= 1;
            expr.map(|expr| {
                (
                    vec![Stmt::Return(Some(expr))],
                    None,
                    ctx.parent_strict,
                    false,
                )
            })
        } else {
            b_parser
                .parse_func_body(
                    ctx.parent_strict,
                    ctx.is_generator,
                    ctx.is_async,
                    ctx.is_arrow,
                    false,
                    params_start,
                )
                .map(|p| (p.stmts, p.top_lex_names, p.is_strict, p.body_has_use_strict))
        };
        b_parser.finish_lex_err(res)?
    };
    if !matches!(b_parser.cur_kind(), TokenKind::Eof) {
        return Err(syntax_err(
            "unexpected trailing token in lazy function body",
        ));
    }
    let check_name = (!ctx.is_method && !ctx.is_arrow)
        .then_some(ctx.name.as_deref())
        .flatten();
    validate_function_early_errors_with_lex(
        check_name,
        &params,
        rest.as_deref(),
        &stmts,
        top_lex_names.as_deref().unwrap_or(&[]),
        ctx.is_arrow,
        is_strict,
        body_has_use_strict,
    )?;
    Ok(FuncNode {
        name: ctx.name.clone(),
        params,
        rest,
        body: stmts,
        lazy: None,
        source_span: Some((params_start, body_start, body_end)),
        is_arrow: ctx.is_arrow,
        is_strict,
        is_method: ctx.is_method,
        is_generator: ctx.is_generator,
        is_async: ctx.is_async,
    })
}

pub(super) fn prop_key_fn_name(key: &PropKey) -> Option<String> {
    match key {
        PropKey::Ident(s) => Some(s.clone()),
        PropKey::Str(s) => Some(s.to_rust_string_lossy()),
        _ => None,
    }
}

pub(super) fn make_method_func(
    name: Option<String>,
    body_parts: ParsedMethodBody,
    is_generator: bool,
    is_async: bool,
    force_strict: bool,
) -> FuncNode {
    let (params, rest, body, lazy, is_strict) = body_parts;
    FuncNode {
        name,
        params,
        rest,
        body,
        lazy,
        source_span: None,
        is_arrow: false,
        is_strict: is_strict || force_strict,
        is_method: true,
        is_generator,
        is_async,
    }
}

pub(super) type ParamList = (Vec<Pattern>, Option<Box<Pattern>>);
pub(super) type ParsedMethodBody = (
    Vec<Pattern>,
    Option<Box<Pattern>>,
    Vec<Stmt>,
    Option<Box<LazyFuncBody>>,
    bool,
);

pub(super) struct ParsedFuncBody {
    pub(super) stmts: Vec<Stmt>,
    pub(super) lazy: Option<Box<LazyFuncBody>>,
    pub(super) top_lex_names: Option<Box<[String]>>,
    pub(super) body_start: u32,
    pub(super) body_end: u32,
    pub(super) is_strict: bool,
    pub(super) body_has_use_strict: bool,
}

#[derive(Default)]
pub(super) struct PreParseAccum {
    pub(super) free_idents: FxHashSet<String>,
    pub(super) private_refs: FxHashSet<String>,
    pub(super) top_lex_names: Vec<String>,
    pub(super) has_direct_eval: bool,
    pub(super) arrow_uses_this: bool,
    pub(super) uses_arguments: bool,
}

pub(super) struct Parser<'a> {
    pub(super) lexer: Lexer<'a>,
    pub(super) buf: VecDeque<Token>,
    pub(super) lex_err: Option<CompileError>,
    strict_escape_error: bool,
    pub(super) last_end: u32,
    pub(super) src_len: usize,
    pub(super) base_offset: u32,
    pub(super) lazy_config: LazyParseConfig,
    pub(super) preparse_depth: usize,
    pub(super) eager_next_func: bool,
    pub(super) depth: usize,
    pub(super) in_function: usize,
    pub(super) in_generator: bool,
    pub(super) in_async: bool,
    pub(super) in_async_params: bool,
    pub(super) in_gen_params: bool,
    pub(super) in_method: bool,
    pub(super) in_derived_ctor: bool,
    pub(super) in_static_block: bool,
    pub(super) allow_new_target: bool,
    pub(super) loop_depth: usize,
    pub(super) switch_depth: usize,
    pub(super) labels: Vec<(String, bool)>, // (label, is_loop)
    pub(super) strict: bool,
    pub(super) is_module: bool,
    pub(super) allow_in: bool,
}

impl<'a> Parser<'a> {
    fn new(
        src: &'a str,
        src_len: usize,
        base_offset: u32,
        strict: bool,
        is_module: bool,
        lazy_config: LazyParseConfig,
    ) -> CompileResult<Self> {
        let mut p = Self {
            lexer: Lexer::new(src),
            buf: VecDeque::with_capacity(8),
            lex_err: None,
            strict_escape_error: false,
            last_end: 0,
            src_len,
            base_offset,
            lazy_config,
            preparse_depth: 0,
            eager_next_func: false,
            depth: 0,
            in_function: 0,
            in_generator: false,
            in_async: is_module,
            in_async_params: false,
            in_gen_params: false,
            in_method: false,
            in_derived_ctor: false,
            in_static_block: false,
            allow_new_target: false,
            loop_depth: 0,
            switch_depth: 0,
            labels: Vec::new(),
            strict,
            is_module,
            allow_in: true,
        };
        p.ensure_buffered(0);
        p.check_lex_err()?;
        Ok(p)
    }

    #[inline]
    fn ensure_buffered(&mut self, offset: usize) {
        while self.buf.len() <= offset {
            if self
                .buf
                .back()
                .is_some_and(|t| matches!(t.kind, TokenKind::Eof))
                || self.lex_err.is_some()
            {
                break;
            }
            match self.lexer.next_token() {
                Ok(tok) => self.buf.push_back(tok),
                Err(e) => {
                    let end = self.last_end;
                    self.lex_err = Some(e);
                    self.buf.push_back(Token {
                        kind: TokenKind::Eof,
                        newline_before: false,
                        escaped_ident: false,
                        legacy_escape: false,
                        start: end,
                        end,
                    });
                    break;
                }
            }
        }
    }

    #[inline]
    pub(super) fn check_lex_err(&mut self) -> CompileResult<()> {
        if self.strict_escape_error {
            return Err(syntax_err("legacy escape in strict string literal"));
        }
        if let Some(e) = self.lex_err.take() {
            return Err(e);
        }
        Ok(())
    }

    /// Surfaces a buffered streaming-lexer error over a synthetic `Eof` parse
    /// error so errors like unterminated strings/comments report their exact
    /// diagnostic rather than `"unexpected token Eof"`.
    fn finish_lex_err<T>(&mut self, res: CompileResult<T>) -> CompileResult<T> {
        match res {
            Ok(v) => {
                self.check_lex_err()?;
                Ok(v)
            }
            Err(e) => {
                if matches!(self.cur_kind(), TokenKind::Eof) {
                    self.check_lex_err()?;
                }
                Err(e)
            }
        }
    }

    /// O(1) bounded lookahead at `{` checking whether a block body has more
    /// than `min_tokens` interior tokens (or contains nested `{`).
    pub(super) fn body_exceeds_min_tokens(&mut self, min_tokens: usize) -> bool {
        if min_tokens == 0 {
            return true;
        }
        let mut depth = 1usize;
        for offset in 1..=min_tokens {
            match self.peek_kind(offset) {
                TokenKind::LBrace => {
                    depth += 1;
                    // Nested blocks/functions indicate a non-trivial body.
                    if depth >= 2 {
                        return true;
                    }
                }
                TokenKind::RBrace => {
                    depth -= 1;
                    if depth == 0 {
                        return false;
                    }
                }
                TokenKind::Eof => return false,
                _ => {}
            }
        }
        true
    }

    #[inline]
    pub(super) fn should_preparse_body(&mut self, allow_lazy: bool) -> bool {
        if self.preparse_depth > 0 {
            return true;
        }
        allow_lazy
            && self.src_len >= self.lazy_config.min_script_bytes
            && self.body_exceeds_min_tokens(self.lazy_config.min_func_tokens)
    }

    #[inline]
    pub(super) fn is_contextual(&self, kw: &str) -> bool {
        let tok = self.cur();
        !tok.escaped_ident && matches!(&tok.kind, TokenKind::Ident(s) if s == kw)
    }

    #[inline]
    pub(super) fn peek_tok(&mut self, offset: usize) -> &Token {
        self.ensure_buffered(offset);
        let idx = offset.min(self.buf.len() - 1);
        &self.buf[idx]
    }

    #[inline]
    pub(super) fn is_async_function_ahead(&mut self) -> bool {
        self.is_contextual("async")
            && matches!(self.peek_kind(1), TokenKind::Function)
            && !self.peek_tok(1).newline_before
    }

    pub(super) fn with_depth<T>(
        &mut self,
        f: impl FnOnce(&mut Self) -> CompileResult<T>,
    ) -> CompileResult<T> {
        self.enter()?;
        let res = f(self);
        self.leave();
        res
    }

    pub(super) fn enter(&mut self) -> CompileResult<()> {
        self.depth += 1;
        if self.depth > MAX_PARSE_DEPTH {
            return Err(syntax_err("maximum nesting depth exceeded"));
        }
        Ok(())
    }

    pub(super) fn leave(&mut self) {
        self.depth = self.depth.saturating_sub(1);
    }

    #[inline]
    pub(super) fn cur(&self) -> &Token {
        &self.buf[0]
    }

    #[inline]
    pub(super) fn cur_kind(&self) -> &TokenKind {
        &self.buf[0].kind
    }

    #[inline]
    pub(super) fn peek_kind(&mut self, offset: usize) -> &TokenKind {
        &self.peek_tok(offset).kind
    }

    #[inline]
    pub(super) fn bump(&mut self) -> Token {
        if matches!(self.buf[0].kind, TokenKind::Eof) {
            return self.buf[0].clone();
        }
        let tok = self.buf.pop_front().unwrap();
        self.last_end = tok.end;
        self.ensure_buffered(0);
        if self.strict && tok.legacy_escape {
            self.strict_escape_error = true;
        }
        tok
    }

    pub(super) fn expect(&mut self, expected: &TokenKind) -> CompileResult<()> {
        if self.cur_kind() == expected {
            self.bump();
            Ok(())
        } else {
            self.check_lex_err()?;
            Err(syntax_err(format!(
                "unexpected token {:?}, expected {:?}",
                self.cur_kind(),
                expected
            )))
        }
    }

    pub(super) fn eat(&mut self, kind: &TokenKind) -> bool {
        if self.cur_kind() == kind {
            self.bump();
            true
        } else {
            false
        }
    }

    pub(super) fn eat_semi(&mut self) -> CompileResult<()> {
        if self.eat(&TokenKind::Semi) {
            return Ok(());
        }
        if matches!(self.cur_kind(), TokenKind::RBrace | TokenKind::Eof)
            || self.cur().newline_before
        {
            return self.check_lex_err();
        }
        self.check_lex_err()?;
        Err(syntax_err(format!(
            "expected `;`, found {:?}",
            self.cur_kind()
        )))
    }

    fn parse_program(&mut self) -> CompileResult<Program> {
        let res = self.parse_program_inner();
        self.finish_lex_err(res)
    }

    // A later strict directive also applies to preceding directives.
    fn strict_directive(&mut self, prologue: &mut bool, legacy: &mut bool) -> bool {
        if !*prologue {
            return false;
        }
        if !matches!(self.cur_kind(), TokenKind::Str(_))
            || !(matches!(
                self.peek_kind(1),
                TokenKind::Semi | TokenKind::Eof | TokenKind::RBrace
            ) || self.peek_tok(1).newline_before)
        {
            *prologue = false;
            return false;
        }
        *legacy |= self.cur().legacy_escape;
        if self.cur().end - self.cur().start == 12
            && matches!(self.cur_kind(), TokenKind::Str(s) if s == "use strict")
        {
            self.strict_escape_error |= *legacy;
            return true;
        }
        false
    }

    fn parse_program_inner(&mut self) -> CompileResult<Program> {
        let mut body = Vec::new();
        let mut saw_strict = self.strict;
        let mut in_prologue = true;
        let mut legacy = false;
        while !matches!(self.cur_kind(), TokenKind::Eof) {
            if self.strict_directive(&mut in_prologue, &mut legacy) {
                saw_strict = true;
                self.strict = true;
            }
            if self.is_module {
                if matches!(self.cur_kind(), TokenKind::Import)
                    && !matches!(self.peek_kind(1), TokenKind::LParen | TokenKind::Dot)
                {
                    in_prologue = false;
                    body.push(self.parse_import_decl()?);
                    continue;
                }
                if matches!(self.cur_kind(), TokenKind::Export) {
                    in_prologue = false;
                    body.push(self.parse_export_decl()?);
                    continue;
                }
            }
            body.push(self.parse_stmt()?);
        }
        self.check_lex_err()?;
        if self.is_module || self.in_function == 0 {
            validate_stmts_private_names(&body, &[])?;
        }
        Ok(Program {
            strict: saw_strict,
            is_module: self.is_module,
            body,
        })
    }

    pub(super) fn parse_binding_ident(&mut self) -> CompileResult<String> {
        match self.cur_kind().clone() {
            TokenKind::Ident(s) => {
                if self.strict && (s == "eval" || s == "arguments") {
                    return Err(syntax_err(format!(
                        "Unexpected `{s}` binding in strict mode"
                    )));
                }
                self.bump();
                Ok(s)
            }
            other => Err(syntax_err(format!("expected identifier, found {other:?}"))),
        }
    }

    pub(super) fn parse_module_export_name(&mut self) -> CompileResult<String> {
        if let TokenKind::Str(s) = self.cur_kind().clone() {
            self.bump();
            return Ok(s.to_rust_string_lossy());
        }
        self.parse_prop_name_ident()
    }

    pub(super) fn expect_string_literal(&mut self) -> CompileResult<String> {
        match self.cur_kind().clone() {
            TokenKind::Str(s) => {
                self.bump();
                Ok(s.to_rust_string_lossy())
            }
            other => Err(syntax_err(format!(
                "expected module specifier string, found {other:?}"
            ))),
        }
    }
}
