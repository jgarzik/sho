//! Recursive-descent ES6+ JavaScript parser with depth guards, Automatic
//! Semicolon Insertion (ASI), and early syntax validation.

use crate::ast::{
    ArrayElem, AssignOp, AssignTarget, BinOp, CallArg, ClassElem, ClassElemKind, ClassNode,
    ExportDefaultKind, ExportNamedSpec, Expr, ForEachLeft, ForInit, FuncNode, ImportSpecifier,
    LazyFuncBody, LogicOp, MemberProp, ObjProp, Pattern, Program, PropKey, Stmt, SwitchCase,
    UnaryOp, UpdateOp, VarDeclarator, VarKind,
};
use crate::fxhash::FxHashSet;
use crate::js_string::JsString;
use crate::lexer::{Token, TokenKind, tokenize};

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

    /// Production default: eager for small scripts (< 8 KiB) and tiny 1-line
    /// helpers (<= 16 tokens), lazy for non-IIFE functions in larger scripts.
    pub const DEFAULT: Self = Self {
        min_script_bytes: 8 * 1024,
        min_func_tokens: 16,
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

pub fn parse_program(src: &str, force_strict: bool) -> Result<Program, String> {
    parse_eval_program_with_lazy(src, force_strict, false, LazyParseConfig::DISABLED)
}

pub fn parse_program_with_lazy(
    src: &str,
    force_strict: bool,
    lazy: LazyParseConfig,
) -> Result<Program, String> {
    parse_eval_program_with_lazy(src, force_strict, false, lazy)
}

pub fn parse_eval_program(
    src: &str,
    force_strict: bool,
    allow_new_target: bool,
) -> Result<Program, String> {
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
) -> Result<Program, String> {
    let tokens = tokenize(src)?;
    let mut parser = Parser::new(tokens, src.len(), 0, force_strict, false, lazy);
    if allow_new_target {
        parser.in_function = 1;
    }
    parser.parse_program()
}

pub fn parse_module(src: &str) -> Result<Program, String> {
    parse_module_with_lazy(src, LazyParseConfig::DISABLED)
}

pub fn parse_module_with_lazy(src: &str, lazy: LazyParseConfig) -> Result<Program, String> {
    let tokens = tokenize(src)?;
    let mut parser = Parser::new(tokens, src.len(), 0, true, true, lazy);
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
) -> Result<FuncNode, String> {
    let ps = params_start as usize;
    let bs = body_start as usize;
    let be = body_end as usize;
    if ps > bs || bs > be || be > src.len() {
        return Err("SyntaxError: invalid lazy function source span".to_owned());
    }
    let params_src = &src[ps..bs];
    let body_src = &src[bs..be];

    // 1. Parse parameter list from `params_src`.
    let param_tokens = tokenize(params_src)?;
    let mut p_parser = Parser::new(
        param_tokens,
        src.len(),
        params_start,
        ctx.parent_strict,
        ctx.is_module,
        LazyParseConfig::DISABLED,
    );
    p_parser.in_method = ctx.in_method;
    p_parser.in_derived_ctor = ctx.in_derived_ctor;
    p_parser.allow_new_target = ctx.allow_new_target;
    let (params, rest) = if ctx.is_arrow {
        if matches!(p_parser.cur_kind(), TokenKind::LParen) {
            let pair = p_parser.parse_param_list(ctx.is_async, false)?;
            p_parser.expect(&TokenKind::Arrow)?;
            pair
        } else if let TokenKind::Ident(n) = p_parser.cur_kind().clone() {
            p_parser.bump();
            p_parser.expect(&TokenKind::Arrow)?;
            (vec![Pattern::Ident(n)], None)
        } else {
            return Err("SyntaxError: invalid lazy arrow parameter list".to_owned());
        }
    } else {
        p_parser.parse_param_list(ctx.is_async, ctx.is_generator)?
    };
    if !matches!(p_parser.cur_kind(), TokenKind::Eof) {
        return Err("SyntaxError: unexpected trailing token in lazy parameter list".to_owned());
    }

    // 2. Parse this function's own body eagerly (nested cold functions inside
    //    `body_src` may still be pre-parsed lazily with `base_offset = body_start`).
    let body_tokens = tokenize(body_src)?;
    let mut b_parser = Parser::new(
        body_tokens,
        src.len(),
        body_start,
        ctx.parent_strict,
        ctx.is_module,
        lazy,
    );
    b_parser.in_method = ctx.in_method;
    b_parser.in_derived_ctor = ctx.in_derived_ctor;
    b_parser.allow_new_target = ctx.allow_new_target;
    let parsed = b_parser.parse_func_body(
        ctx.parent_strict,
        ctx.is_generator,
        ctx.is_async,
        ctx.is_arrow,
        false,
        params_start,
    )?;
    if !matches!(b_parser.cur_kind(), TokenKind::Eof) {
        return Err("SyntaxError: unexpected trailing token in lazy function body".to_owned());
    }
    validate_function_early_errors_with_lex(
        if ctx.is_method {
            None
        } else {
            ctx.name.as_deref()
        },
        &params,
        rest.as_deref(),
        &parsed.stmts,
        parsed.top_lex_names.as_deref().unwrap_or(&[]),
        ctx.is_arrow,
        parsed.is_strict,
        parsed.body_has_use_strict,
    )?;
    Ok(FuncNode {
        name: ctx.name.clone(),
        params,
        rest,
        body: parsed.stmts,
        lazy: None,
        is_arrow: ctx.is_arrow,
        is_strict: parsed.is_strict,
        is_method: ctx.is_method,
        is_generator: ctx.is_generator,
        is_async: ctx.is_async,
    })
}

type ParamList = (Vec<Pattern>, Option<Box<Pattern>>);
type ParsedMethodBody = (
    Vec<Pattern>,
    Option<Box<Pattern>>,
    Vec<Stmt>,
    Option<Box<LazyFuncBody>>,
    bool,
);

struct ParsedFuncBody {
    stmts: Vec<Stmt>,
    lazy: Option<Box<LazyFuncBody>>,
    top_lex_names: Option<Box<[String]>>,
    is_strict: bool,
    body_has_use_strict: bool,
}

#[derive(Default)]
struct PreParseAccum {
    free_idents: FxHashSet<String>,
    private_refs: FxHashSet<String>,
    top_lex_names: Vec<String>,
    has_direct_eval: bool,
    arrow_uses_this: bool,
    uses_arguments: bool,
}

struct Parser {
    tokens: Vec<Token>,
    src_len: usize,
    base_offset: u32,
    lazy_config: LazyParseConfig,
    preparse_depth: usize,
    eager_next_func: bool,
    pos: usize,
    depth: usize,
    in_function: usize,
    in_generator: bool,
    in_async: bool,
    in_async_params: bool,
    in_gen_params: bool,
    in_method: bool,
    in_derived_ctor: bool,
    in_static_block: bool,
    allow_new_target: bool,
    loop_depth: usize,
    switch_depth: usize,
    labels: Vec<(String, bool)>, // (label, is_loop)
    strict: bool,
    is_module: bool,
    allow_in: bool,
}

impl Parser {
    fn new(
        tokens: Vec<Token>,
        src_len: usize,
        base_offset: u32,
        strict: bool,
        is_module: bool,
        lazy_config: LazyParseConfig,
    ) -> Self {
        Self {
            tokens,
            src_len,
            base_offset,
            lazy_config,
            preparse_depth: 0,
            eager_next_func: false,
            pos: 0,
            depth: 0,
            in_function: 0,
            in_generator: false,
            in_async: false,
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
        }
    }

    /// O(1) bounded lookahead at `{` checking whether a block body has more
    /// than `min_tokens` interior tokens (or contains nested `{`).
    fn body_exceeds_min_tokens(&self, min_tokens: usize) -> bool {
        if min_tokens == 0 {
            return true;
        }
        let mut idx = self.pos + 1;
        let limit = (idx + min_tokens).min(self.tokens.len());
        let mut depth = 1usize;
        while idx < limit {
            match self.tokens[idx].kind {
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
            idx += 1;
        }
        true
    }

    #[inline]
    fn should_preparse_body(&self, allow_lazy: bool) -> bool {
        if self.preparse_depth > 0 {
            return true;
        }
        allow_lazy
            && self.src_len >= self.lazy_config.min_script_bytes
            && self.body_exceeds_min_tokens(self.lazy_config.min_func_tokens)
    }

    #[inline]
    fn is_contextual(&self, kw: &str) -> bool {
        let tok = self.cur();
        !tok.escaped_ident && matches!(&tok.kind, TokenKind::Ident(s) if s == kw)
    }

    #[inline]
    fn peek_tok(&self, offset: usize) -> &Token {
        &self.tokens[(self.pos + offset).min(self.tokens.len() - 1)]
    }

    #[inline]
    fn is_async_function_ahead(&self) -> bool {
        self.is_contextual("async")
            && matches!(self.peek_kind(1), TokenKind::Function)
            && !self.peek_tok(1).newline_before
    }

    fn enter(&mut self) -> Result<(), String> {
        self.depth += 1;
        if self.depth > MAX_PARSE_DEPTH {
            return Err("SyntaxError: maximum nesting depth exceeded".to_owned());
        }
        Ok(())
    }

    fn leave(&mut self) {
        self.depth = self.depth.saturating_sub(1);
    }

    #[inline]
    fn cur(&self) -> &Token {
        &self.tokens[self.pos.min(self.tokens.len() - 1)]
    }

    #[inline]
    fn cur_kind(&self) -> &TokenKind {
        &self.cur().kind
    }

    #[inline]
    fn peek_kind(&self, offset: usize) -> &TokenKind {
        &self.tokens[(self.pos + offset).min(self.tokens.len() - 1)].kind
    }

    #[inline]
    fn bump(&mut self) -> Token {
        let tok = self.cur().clone();
        if self.pos + 1 < self.tokens.len() {
            self.pos += 1;
        }
        tok
    }

    fn expect(&mut self, expected: &TokenKind) -> Result<(), String> {
        if self.cur_kind() == expected {
            self.bump();
            Ok(())
        } else {
            Err(format!(
                "SyntaxError: unexpected token {:?}, expected {:?}",
                self.cur_kind(),
                expected
            ))
        }
    }

    fn eat(&mut self, kind: &TokenKind) -> bool {
        if self.cur_kind() == kind {
            self.bump();
            true
        } else {
            false
        }
    }

    fn eat_semi(&mut self) -> Result<(), String> {
        if self.eat(&TokenKind::Semi) {
            return Ok(());
        }
        if matches!(self.cur_kind(), TokenKind::RBrace | TokenKind::Eof)
            || self.cur().newline_before
        {
            return Ok(());
        }
        Err(format!(
            "SyntaxError: expected `;`, found {:?}",
            self.cur_kind()
        ))
    }

    fn parse_program(&mut self) -> Result<Program, String> {
        let mut body = Vec::new();
        let mut saw_strict = self.strict;
        let mut in_prologue = true;
        while !matches!(self.cur_kind(), TokenKind::Eof) {
            if in_prologue && matches!(self.cur_kind(), TokenKind::Str(s) if s == "use strict") {
                if matches!(
                    self.peek_kind(1),
                    TokenKind::Semi | TokenKind::Eof | TokenKind::RBrace
                ) || self
                    .tokens
                    .get(self.pos + 1)
                    .is_some_and(|t| t.newline_before)
                {
                    saw_strict = true;
                    self.strict = true;
                }
            } else {
                in_prologue = false;
            }
            if self.is_module {
                match self.cur_kind() {
                    TokenKind::Import
                        if !matches!(self.peek_kind(1), TokenKind::LParen | TokenKind::Dot) =>
                    {
                        in_prologue = false;
                        body.push(self.parse_import_decl()?);
                        continue;
                    }
                    TokenKind::Export => {
                        in_prologue = false;
                        body.push(self.parse_export_decl()?);
                        continue;
                    }
                    _ => {}
                }
            }
            body.push(self.parse_stmt()?);
        }
        if self.is_module || self.in_function == 0 {
            validate_stmts_private_names(&body, &[])?;
        }
        Ok(Program {
            strict: saw_strict,
            is_module: self.is_module,
            body,
        })
    }

    fn parse_binding_ident(&mut self) -> Result<String, String> {
        match self.cur_kind().clone() {
            TokenKind::Ident(s) => {
                if self.strict && (s == "eval" || s == "arguments") {
                    return Err(format!(
                        "SyntaxError: Unexpected `{s}` binding in strict mode"
                    ));
                }
                self.bump();
                Ok(s)
            }
            other => Err(format!("SyntaxError: expected identifier, found {other:?}")),
        }
    }

    fn parse_module_export_name(&mut self) -> Result<String, String> {
        if let TokenKind::Str(s) = self.cur_kind().clone() {
            self.bump();
            return Ok(s.to_rust_string_lossy());
        }
        self.parse_prop_name_ident()
    }

    fn expect_string_literal(&mut self) -> Result<String, String> {
        match self.cur_kind().clone() {
            TokenKind::Str(s) => {
                self.bump();
                Ok(s.to_rust_string_lossy())
            }
            other => Err(format!(
                "SyntaxError: expected module specifier string, found {other:?}"
            )),
        }
    }

    fn parse_import_decl(&mut self) -> Result<Stmt, String> {
        self.bump(); // consume `import`
        // Side-effect import: `import "mod";`
        if matches!(self.cur_kind(), TokenKind::Str(_)) {
            let source = self.expect_string_literal()?;
            self.eat_semi()?;
            return Ok(Stmt::ImportDecl {
                specifiers: Vec::new(),
                source,
            });
        }

        let mut specifiers = Vec::new();
        // Optional default binding: `import def ...`
        if matches!(self.cur_kind(), TokenKind::Ident(_)) {
            let local = self.parse_binding_ident()?;
            specifiers.push(ImportSpecifier::Default(local));
            if self.eat(&TokenKind::Comma) {
                self.parse_import_clause_tail(&mut specifiers)?;
            }
        } else {
            self.parse_import_clause_tail(&mut specifiers)?;
        }

        if !self.is_contextual("from") {
            return Err(format!(
                "SyntaxError: expected `from` in import declaration, found {:?}",
                self.cur_kind()
            ));
        }
        self.bump(); // consume `from`
        let source = self.expect_string_literal()?;
        self.eat_semi()?;
        Ok(Stmt::ImportDecl { specifiers, source })
    }

    fn parse_import_clause_tail(
        &mut self,
        specifiers: &mut Vec<ImportSpecifier>,
    ) -> Result<(), String> {
        if self.eat(&TokenKind::Star) {
            if !self.is_contextual("as") {
                return Err("SyntaxError: expected `as` after `*` in import".to_owned());
            }
            self.bump();
            let local = self.parse_binding_ident()?;
            specifiers.push(ImportSpecifier::Namespace(local));
            Ok(())
        } else if self.eat(&TokenKind::LBrace) {
            while !matches!(self.cur_kind(), TokenKind::RBrace | TokenKind::Eof) {
                let imported = self.parse_module_export_name()?;
                let local = if self.is_contextual("as") {
                    self.bump();
                    self.parse_binding_ident()?
                } else {
                    imported.clone()
                };
                specifiers.push(ImportSpecifier::Named { imported, local });
                if !self.eat(&TokenKind::Comma) {
                    break;
                }
            }
            self.expect(&TokenKind::RBrace)?;
            Ok(())
        } else {
            Err(format!(
                "SyntaxError: unexpected token in import clause: {:?}",
                self.cur_kind()
            ))
        }
    }

    fn parse_export_decl(&mut self) -> Result<Stmt, String> {
        self.bump(); // consume `export`
        // `export * [as ns] from "mod";`
        if self.eat(&TokenKind::Star) {
            let alias = if self.is_contextual("as") {
                self.bump();
                Some(self.parse_module_export_name()?)
            } else {
                None
            };
            if !self.is_contextual("from") {
                return Err("SyntaxError: expected `from` in `export *` declaration".to_owned());
            }
            self.bump();
            let source = self.expect_string_literal()?;
            self.eat_semi()?;
            return Ok(Stmt::ExportAll { alias, source });
        }

        // `export default ...`
        if self.eat(&TokenKind::Default) {
            let kind = if matches!(self.cur_kind(), TokenKind::Function) {
                ExportDefaultKind::Func(self.parse_function(false, false, false)?)
            } else if self.is_async_function_ahead() {
                self.bump();
                ExportDefaultKind::Func(self.parse_function(false, false, true)?)
            } else if matches!(self.cur_kind(), TokenKind::Class) {
                ExportDefaultKind::Class(self.parse_class(false)?)
            } else {
                let expr = self.parse_assign_expr()?;
                self.eat_semi()?;
                ExportDefaultKind::Expr(expr)
            };
            return Ok(Stmt::ExportDefault(Box::new(kind)));
        }

        // `export { ... } [from "mod"];`
        if self.eat(&TokenKind::LBrace) {
            let mut specifiers = Vec::new();
            while !matches!(self.cur_kind(), TokenKind::RBrace | TokenKind::Eof) {
                let local = self.parse_module_export_name()?;
                let exported = if self.is_contextual("as") {
                    self.bump();
                    self.parse_module_export_name()?
                } else {
                    local.clone()
                };
                specifiers.push(ExportNamedSpec { local, exported });
                if !self.eat(&TokenKind::Comma) {
                    break;
                }
            }
            self.expect(&TokenKind::RBrace)?;
            let source = if self.is_contextual("from") {
                self.bump();
                Some(self.expect_string_literal()?)
            } else {
                None
            };
            self.eat_semi()?;
            return Ok(Stmt::ExportNamed {
                decl: None,
                specifiers,
                source,
            });
        }

        // `export var / let / const / function / async function / class ...`
        let decl = match self.cur_kind() {
            TokenKind::Var => self.parse_var_stmt(VarKind::Var)?,
            TokenKind::Let => self.parse_var_stmt(VarKind::Let)?,
            TokenKind::Const => self.parse_var_stmt(VarKind::Const)?,
            TokenKind::Function => Stmt::FuncDecl(self.parse_function(true, false, false)?),
            TokenKind::Ident(_) if self.is_async_function_ahead() => {
                self.bump();
                Stmt::FuncDecl(self.parse_function(true, false, true)?)
            }
            TokenKind::Class => Stmt::ClassDecl(self.parse_class(true)?),
            other => {
                return Err(format!(
                    "SyntaxError: unexpected token after `export`: {other:?}"
                ));
            }
        };
        Ok(Stmt::ExportNamed {
            decl: Some(Box::new(decl)),
            specifiers: Vec::new(),
            source: None,
        })
    }

    /// Parses a single `Statement` (ECMA-262: lexical `let`/`const`/`class`, and
    /// `function` in strict mode, are forbidden directly as single-statement bodies
    /// of `if`, `while`, `do`, `for`, or `label` without braces).
    fn parse_single_stmt(&mut self) -> Result<Stmt, String> {
        if self.is_async_function_ahead() {
            return Err(
                "SyntaxError: async function declaration cannot appear in a single-statement context"
                    .to_owned(),
            );
        }
        match self.cur_kind() {
            TokenKind::Let | TokenKind::Const | TokenKind::Class => {
                return Err(
                    "SyntaxError: lexical declaration cannot appear in a single-statement context"
                        .to_owned(),
                );
            }
            TokenKind::Function if self.strict || matches!(self.peek_kind(1), TokenKind::Star) => {
                return Err(
                    "SyntaxError: function or generator declaration cannot appear in a single-statement context"
                        .to_owned(),
                );
            }
            _ => {}
        }
        self.parse_stmt()
    }
    fn parse_stmt(&mut self) -> Result<Stmt, String> {
        self.enter()?;
        let res = self.parse_stmt_inner();
        self.leave();
        res
    }

    fn parse_if_stmt(&mut self) -> Result<Stmt, String> {
        self.bump();
        self.expect(&TokenKind::LParen)?;
        let test = self.parse_expr()?;
        self.expect(&TokenKind::RParen)?;
        let cons = Box::new(self.parse_single_stmt()?);
        let alt = if self.eat(&TokenKind::Else) {
            Some(Box::new(self.parse_single_stmt()?))
        } else {
            None
        };
        Ok(Stmt::If { test, cons, alt })
    }

    fn parse_while_stmt(&mut self) -> Result<Stmt, String> {
        self.bump();
        self.expect(&TokenKind::LParen)?;
        let test = self.parse_expr()?;
        self.expect(&TokenKind::RParen)?;
        self.loop_depth += 1;
        let body = self.parse_single_stmt();
        self.loop_depth -= 1;
        Ok(Stmt::While {
            test,
            body: Box::new(body?),
        })
    }

    fn parse_do_while_stmt(&mut self) -> Result<Stmt, String> {
        self.bump();
        self.loop_depth += 1;
        let body = self.parse_single_stmt();
        self.loop_depth -= 1;
        let body = body?;
        self.expect(&TokenKind::While)?;
        self.expect(&TokenKind::LParen)?;
        let test = self.parse_expr()?;
        self.expect(&TokenKind::RParen)?;
        let _ = self.eat(&TokenKind::Semi);
        Ok(Stmt::DoWhile {
            body: Box::new(body),
            test,
        })
    }

    fn parse_stmt_inner(&mut self) -> Result<Stmt, String> {
        match self.cur_kind().clone() {
            TokenKind::Semi => {
                self.bump();
                Ok(Stmt::Empty)
            }
            TokenKind::Debugger => {
                self.bump();
                self.eat_semi()?;
                Ok(Stmt::Empty)
            }
            TokenKind::LBrace => self.parse_block_stmt(),
            TokenKind::Var => self.parse_var_stmt(VarKind::Var),
            TokenKind::Let => self.parse_var_stmt(VarKind::Let),
            TokenKind::Const => self.parse_var_stmt(VarKind::Const),
            TokenKind::If => self.parse_if_stmt(),
            TokenKind::While => self.parse_while_stmt(),
            TokenKind::Do => self.parse_do_while_stmt(),
            TokenKind::For => self.parse_for_stmt(),
            TokenKind::Switch => self.parse_switch_stmt(),
            TokenKind::Try => self.parse_try_stmt(),
            TokenKind::Function => Ok(Stmt::FuncDecl(self.parse_function(true, false, false)?)),
            TokenKind::Ident(_) if self.is_async_function_ahead() => {
                self.bump(); // consume `async`
                Ok(Stmt::FuncDecl(self.parse_function(true, false, true)?))
            }
            TokenKind::Class => Ok(Stmt::ClassDecl(self.parse_class(true)?)),
            TokenKind::Return => {
                if self.in_function == 0 {
                    return Err(
                        "SyntaxError: illegal `return` statement outside function".to_owned()
                    );
                }
                self.bump();
                let arg = if matches!(
                    self.cur_kind(),
                    TokenKind::Semi | TokenKind::RBrace | TokenKind::Eof
                ) || self.cur().newline_before
                {
                    None
                } else {
                    Some(self.parse_expr()?)
                };
                self.eat_semi()?;
                Ok(Stmt::Return(arg))
            }
            TokenKind::Throw => {
                self.bump();
                if self.cur().newline_before {
                    return Err("SyntaxError: illegal newline after `throw`".to_owned());
                }
                let expr = self.parse_expr()?;
                self.eat_semi()?;
                Ok(Stmt::Throw(expr))
            }
            TokenKind::Break => {
                self.bump();
                let label = if !self.cur().newline_before
                    && let TokenKind::Ident(name) = self.cur_kind().clone()
                {
                    if self.in_async && name == "await" {
                        return Err(
                            "SyntaxError: `await` is not a valid label in an async function"
                                .to_owned(),
                        );
                    }
                    if self.in_generator && name == "yield" {
                        return Err(
                            "SyntaxError: `yield` is not a valid label in a generator".to_owned()
                        );
                    }
                    self.bump();
                    if !self.labels.iter().any(|(l, _)| l == &name) {
                        return Err(format!("SyntaxError: undefined label `{name}`"));
                    }
                    Some(name)
                } else {
                    if self.loop_depth == 0 && self.switch_depth == 0 {
                        return Err("SyntaxError: illegal `break` statement".to_owned());
                    }
                    None
                };
                self.eat_semi()?;
                Ok(Stmt::Break(label))
            }
            TokenKind::Continue => {
                self.bump();
                let label = if !self.cur().newline_before
                    && let TokenKind::Ident(name) = self.cur_kind().clone()
                {
                    if self.in_async && name == "await" {
                        return Err(
                            "SyntaxError: `await` is not a valid label in an async function"
                                .to_owned(),
                        );
                    }
                    if self.in_generator && name == "yield" {
                        return Err(
                            "SyntaxError: `yield` is not a valid label in a generator".to_owned()
                        );
                    }
                    self.bump();
                    if !self
                        .labels
                        .iter()
                        .any(|(l, is_loop)| l == &name && *is_loop)
                    {
                        return Err(format!("SyntaxError: undefined loop label `{name}`"));
                    }
                    Some(name)
                } else {
                    if self.loop_depth == 0 {
                        return Err("SyntaxError: illegal `continue` statement".to_owned());
                    }
                    None
                };
                self.eat_semi()?;
                Ok(Stmt::Continue(label))
            }
            TokenKind::Ident(label) if matches!(self.peek_kind(1), TokenKind::Colon) => {
                if self.in_async && label == "await" {
                    return Err(
                        "SyntaxError: `await` is not a valid label in an async function".to_owned(),
                    );
                }
                if self.in_generator && label == "yield" {
                    return Err(
                        "SyntaxError: `yield` is not a valid label in a generator".to_owned()
                    );
                }
                self.bump();
                self.bump(); // `:`
                let is_loop = matches!(
                    self.cur_kind(),
                    TokenKind::For | TokenKind::While | TokenKind::Do
                );
                self.labels.push((label.clone(), is_loop));
                let body = self.parse_single_stmt();
                self.labels.pop();
                Ok(Stmt::Labeled {
                    label,
                    body: Box::new(body?),
                })
            }
            _ => {
                let expr = self.parse_expr()?;
                self.eat_semi()?;
                Ok(Stmt::Expr(expr))
            }
        }
    }

    fn parse_block_stmt(&mut self) -> Result<Stmt, String> {
        Ok(Stmt::Block(self.parse_block_body()?))
    }

    fn parse_block_body(&mut self) -> Result<Vec<Stmt>, String> {
        self.expect(&TokenKind::LBrace)?;
        let mut stmts = Vec::new();
        while !matches!(self.cur_kind(), TokenKind::RBrace | TokenKind::Eof) {
            stmts.push(self.parse_stmt()?);
        }
        self.expect(&TokenKind::RBrace)?;
        Ok(stmts)
    }

    fn parse_var_stmt(&mut self, kind: VarKind) -> Result<Stmt, String> {
        self.bump(); // var/let/const
        let decls = self.parse_var_decls(kind, true)?;
        self.eat_semi()?;
        Ok(Stmt::VarDecl { kind, decls })
    }

    fn parse_var_decls(
        &mut self,
        kind: VarKind,
        require_const_init: bool,
    ) -> Result<Vec<VarDeclarator>, String> {
        let mut decls = Vec::new();
        loop {
            let pat = self.parse_pattern()?;
            let init = if self.eat(&TokenKind::Assign) {
                Some(self.parse_assign_expr()?)
            } else {
                if kind == VarKind::Const && require_const_init {
                    return Err(
                        "SyntaxError: missing initializer in `const` declaration".to_owned()
                    );
                }
                None
            };
            decls.push(VarDeclarator { pat, init });
            if !self.eat(&TokenKind::Comma) {
                break;
            }
        }
        Ok(decls)
    }

    fn parse_pattern(&mut self) -> Result<Pattern, String> {
        self.enter()?;
        let res = self.parse_pattern_inner();
        self.leave();
        res
    }

    fn parse_pattern_inner(&mut self) -> Result<Pattern, String> {
        match self.cur_kind().clone() {
            TokenKind::Ident(name) => {
                if name == "await" && (self.in_async || self.in_async_params) {
                    return Err(
                        "SyntaxError: `await` is not a valid binding identifier in async context"
                            .to_owned(),
                    );
                }
                if name == "yield" && (self.in_generator || self.in_gen_params) {
                    return Err(
                        "SyntaxError: `yield` is not a valid binding identifier in generator context"
                            .to_owned(),
                    );
                }
                self.bump();
                Ok(Pattern::Ident(name))
            }
            TokenKind::LBracket => {
                self.bump();
                let mut elems = Vec::new();
                let mut rest = None;
                while !matches!(self.cur_kind(), TokenKind::RBracket | TokenKind::Eof) {
                    if self.eat(&TokenKind::Comma) {
                        elems.push(None);
                        continue;
                    }
                    if self.eat(&TokenKind::DotDotDot) {
                        rest = Some(Box::new(self.parse_pattern()?));
                        let _ = self.eat(&TokenKind::Comma);
                        break;
                    }
                    let pat = self.parse_pattern_with_default()?;
                    elems.push(Some(pat));
                    if !self.eat(&TokenKind::Comma) {
                        break;
                    }
                }
                self.expect(&TokenKind::RBracket)?;
                Ok(Pattern::Array { elems, rest })
            }
            TokenKind::LBrace => {
                self.bump();
                let mut props = Vec::new();
                let mut rest = None;
                while !matches!(self.cur_kind(), TokenKind::RBrace | TokenKind::Eof) {
                    if self.eat(&TokenKind::DotDotDot) {
                        rest = Some(Box::new(self.parse_pattern()?));
                        let _ = self.eat(&TokenKind::Comma);
                        break;
                    }
                    let key = self.parse_prop_key()?;
                    let pat = if self.eat(&TokenKind::Colon) {
                        self.parse_pattern_with_default()?
                    } else {
                        let PropKey::Ident(name) = &key else {
                            return Err(
                                "SyntaxError: expected `:` in object destructuring".to_owned()
                            );
                        };
                        let base = Pattern::Ident(name.clone());
                        if self.eat(&TokenKind::Assign) {
                            let default = self.parse_assign_expr()?;
                            Pattern::Default {
                                pat: Box::new(base),
                                default: Box::new(default),
                            }
                        } else {
                            base
                        }
                    };
                    props.push((key, pat));
                    if !self.eat(&TokenKind::Comma) {
                        break;
                    }
                }
                self.expect(&TokenKind::RBrace)?;
                Ok(Pattern::Object { props, rest })
            }
            other => Err(format!(
                "SyntaxError: expected binding identifier or pattern, found {other:?}"
            )),
        }
    }

    fn parse_pattern_with_default(&mut self) -> Result<Pattern, String> {
        let pat = self.parse_pattern()?;
        if self.eat(&TokenKind::Assign) {
            let default = self.parse_assign_expr()?;
            Ok(Pattern::Default {
                pat: Box::new(pat),
                default: Box::new(default),
            })
        } else {
            Ok(pat)
        }
    }

    fn parse_prop_key(&mut self) -> Result<PropKey, String> {
        match self.cur_kind().clone() {
            TokenKind::LBracket => {
                self.bump();
                let expr = self.parse_assign_expr()?;
                self.expect(&TokenKind::RBracket)?;
                Ok(PropKey::Computed(Box::new(expr)))
            }
            TokenKind::Str(s) => {
                self.bump();
                Ok(PropKey::Str(s))
            }
            TokenKind::Number(n) => {
                self.bump();
                Ok(PropKey::Num(n))
            }
            TokenKind::BigInt(raw) => {
                self.bump();
                let bi = crate::bigint::JsBigInt::parse_literal(&raw)
                    .ok_or_else(|| format!("SyntaxError: invalid BigInt literal `{raw}n`"))?;
                Ok(PropKey::Str(JsString::from(bi.to_radix_string(10))))
            }
            _ => {
                let name = self.parse_prop_name_ident()?;
                Ok(PropKey::Ident(name))
            }
        }
    }

    fn parse_prop_name_ident(&mut self) -> Result<String, String> {
        let tok = self.bump();
        let name = match tok.kind {
            TokenKind::Ident(s) => s,
            TokenKind::Var => "var".to_owned(),
            TokenKind::Let => "let".to_owned(),
            TokenKind::Const => "const".to_owned(),
            TokenKind::Function => "function".to_owned(),
            TokenKind::Return => "return".to_owned(),
            TokenKind::If => "if".to_owned(),
            TokenKind::Else => "else".to_owned(),
            TokenKind::While => "while".to_owned(),
            TokenKind::Do => "do".to_owned(),
            TokenKind::For => "for".to_owned(),
            TokenKind::In => "in".to_owned(),
            TokenKind::Break => "break".to_owned(),
            TokenKind::Continue => "continue".to_owned(),
            TokenKind::Switch => "switch".to_owned(),
            TokenKind::Case => "case".to_owned(),
            TokenKind::Default => "default".to_owned(),
            TokenKind::Try => "try".to_owned(),
            TokenKind::Catch => "catch".to_owned(),
            TokenKind::Finally => "finally".to_owned(),
            TokenKind::Throw => "throw".to_owned(),
            TokenKind::New => "new".to_owned(),
            TokenKind::This => "this".to_owned(),
            TokenKind::Super => "super".to_owned(),
            TokenKind::Class => "class".to_owned(),
            TokenKind::Extends => "extends".to_owned(),
            TokenKind::Typeof => "typeof".to_owned(),
            TokenKind::Void => "void".to_owned(),
            TokenKind::Delete => "delete".to_owned(),
            TokenKind::Instanceof => "instanceof".to_owned(),
            TokenKind::True => "true".to_owned(),
            TokenKind::False => "false".to_owned(),
            TokenKind::Null => "null".to_owned(),
            TokenKind::Debugger => "debugger".to_owned(),
            TokenKind::Import => "import".to_owned(),
            TokenKind::Export => "export".to_owned(),
            other => {
                return Err(format!(
                    "SyntaxError: expected property name, found {other:?}"
                ));
            }
        };
        Ok(name)
    }

    fn parse_for_stmt(&mut self) -> Result<Stmt, String> {
        self.bump();
        let is_await = if self.is_contextual("await") {
            if !self.in_async {
                return Err(
                    "SyntaxError: `for await...of` is only valid in async functions and async generators"
                        .to_owned(),
                );
            }
            self.bump();
            true
        } else {
            false
        };
        self.expect(&TokenKind::LParen)?;

        let saved_in = self.allow_in;
        self.allow_in = false;

        let init = if self.eat(&TokenKind::Semi) {
            self.allow_in = saved_in;
            if is_await {
                return Err("SyntaxError: `for await` requires `of`".to_owned());
            }
            None
        } else if matches!(
            self.cur_kind(),
            TokenKind::Var | TokenKind::Let | TokenKind::Const
        ) {
            let kind = match self.bump().kind {
                TokenKind::Var => VarKind::Var,
                TokenKind::Let => VarKind::Let,
                _ => VarKind::Const,
            };
            let decls = self.parse_var_decls(kind, false)?;
            self.allow_in = saved_in;

            if matches!(self.cur_kind(), TokenKind::In) || self.is_contextual("of") {
                let is_of = self.is_contextual("of");
                if is_await && !is_of {
                    return Err("SyntaxError: `for await` requires `of`, not `in`".to_owned());
                }
                self.bump();
                if decls.len() != 1 || decls[0].init.is_some() {
                    return Err("SyntaxError: invalid for-in/of left-hand side".to_owned());
                }
                let pat = decls.into_iter().next().unwrap().pat;
                let right = if is_of {
                    self.parse_assign_expr()?
                } else {
                    self.parse_expr()?
                };
                self.expect(&TokenKind::RParen)?;
                self.loop_depth += 1;
                let body = self.parse_single_stmt();
                self.loop_depth -= 1;
                return Ok(if is_of {
                    Stmt::ForOf {
                        left: ForEachLeft::Var(kind, pat),
                        right,
                        body: Box::new(body?),
                        is_await,
                    }
                } else {
                    Stmt::ForIn {
                        left: ForEachLeft::Var(kind, pat),
                        right,
                        body: Box::new(body?),
                    }
                });
            }
            if is_await {
                return Err("SyntaxError: `for await` requires `of`".to_owned());
            }
            if kind == VarKind::Const && decls.iter().any(|d| d.init.is_none()) {
                return Err("SyntaxError: missing initializer in `const` declaration".to_owned());
            }
            self.expect(&TokenKind::Semi)?;
            Some(ForInit::Var(kind, decls))
        } else {
            let expr = self.parse_expr()?;
            self.allow_in = saved_in;

            if matches!(self.cur_kind(), TokenKind::In) || self.is_contextual("of") {
                let is_of = self.is_contextual("of");
                if is_await && !is_of {
                    return Err("SyntaxError: `for await` requires `of`, not `in`".to_owned());
                }
                self.bump();
                let target = expr_to_assign_target(expr)?;
                let right = if is_of {
                    self.parse_assign_expr()?
                } else {
                    self.parse_expr()?
                };
                self.expect(&TokenKind::RParen)?;
                self.loop_depth += 1;
                let body = self.parse_single_stmt();
                self.loop_depth -= 1;
                return Ok(if is_of {
                    Stmt::ForOf {
                        left: ForEachLeft::Target(target),
                        right,
                        body: Box::new(body?),
                        is_await,
                    }
                } else {
                    Stmt::ForIn {
                        left: ForEachLeft::Target(target),
                        right,
                        body: Box::new(body?),
                    }
                });
            }
            if is_await {
                return Err("SyntaxError: `for await` requires `of`".to_owned());
            }
            self.expect(&TokenKind::Semi)?;
            Some(ForInit::Expr(expr))
        };

        let test = if matches!(self.cur_kind(), TokenKind::Semi) {
            None
        } else {
            Some(self.parse_expr()?)
        };
        self.expect(&TokenKind::Semi)?;

        let update = if matches!(self.cur_kind(), TokenKind::RParen) {
            None
        } else {
            Some(self.parse_expr()?)
        };
        self.expect(&TokenKind::RParen)?;

        self.loop_depth += 1;
        let body = self.parse_single_stmt();
        self.loop_depth -= 1;
        Ok(Stmt::For {
            init: init.map(Box::new),
            test: test.map(Box::new),
            update: update.map(Box::new),
            body: Box::new(body?),
        })
    }

    fn parse_switch_stmt(&mut self) -> Result<Stmt, String> {
        self.bump();
        self.expect(&TokenKind::LParen)?;
        let disc = self.parse_expr()?;
        self.expect(&TokenKind::RParen)?;
        self.expect(&TokenKind::LBrace)?;
        self.switch_depth += 1;
        let mut cases = Vec::new();
        let mut has_default = false;
        while !matches!(self.cur_kind(), TokenKind::RBrace | TokenKind::Eof) {
            let test = if self.eat(&TokenKind::Case) {
                let expr = self.parse_expr()?;
                self.expect(&TokenKind::Colon)?;
                Some(expr)
            } else if self.eat(&TokenKind::Default) {
                if has_default {
                    self.switch_depth -= 1;
                    return Err("SyntaxError: multiple `default` clauses in switch".to_owned());
                }
                has_default = true;
                self.expect(&TokenKind::Colon)?;
                None
            } else {
                self.switch_depth -= 1;
                return Err(format!(
                    "SyntaxError: expected `case` or `default`, found {:?}",
                    self.cur_kind()
                ));
            };
            let mut body = Vec::new();
            while !matches!(
                self.cur_kind(),
                TokenKind::Case | TokenKind::Default | TokenKind::RBrace | TokenKind::Eof
            ) {
                body.push(self.parse_stmt()?);
            }
            cases.push(SwitchCase { test, body });
        }
        self.switch_depth -= 1;
        self.expect(&TokenKind::RBrace)?;
        Ok(Stmt::Switch { disc, cases })
    }

    fn parse_try_stmt(&mut self) -> Result<Stmt, String> {
        self.bump();
        let body = self.parse_block_body()?;
        let catch = if self.eat(&TokenKind::Catch) {
            let pat = if self.eat(&TokenKind::LParen) {
                let p = self.parse_pattern()?;
                self.expect(&TokenKind::RParen)?;
                Some(p)
            } else {
                None
            };
            let cbody = self.parse_block_body()?;
            Some((pat, cbody))
        } else {
            None
        };
        let finally = if self.eat(&TokenKind::Finally) {
            Some(self.parse_block_body()?)
        } else {
            None
        };
        if catch.is_none() && finally.is_none() {
            return Err("SyntaxError: missing `catch` or `finally` after `try`".to_owned());
        }
        Ok(Stmt::Try {
            body,
            catch,
            finally,
        })
    }

    fn parse_function(
        &mut self,
        require_name: bool,
        is_method: bool,
        is_async: bool,
    ) -> Result<FuncNode, String> {
        let mut is_generator = false;
        if !is_method {
            self.expect(&TokenKind::Function)?;
            is_generator = self.eat(&TokenKind::Star);
        }
        let name = if let TokenKind::Ident(n) = self.cur_kind().clone() {
            if n == "await" && (self.in_async || (is_async && !require_name)) {
                return Err(
                    "SyntaxError: `await` is not a valid function name in async context".to_owned(),
                );
            }
            if n == "yield" && (self.in_generator || (is_generator && !require_name)) {
                return Err(
                    "SyntaxError: `yield` is not a valid function name in generator context"
                        .to_owned(),
                );
            }
            self.bump();
            Some(n)
        } else if require_name {
            return Err("SyntaxError: expected function name".to_owned());
        } else {
            None
        };
        let saved_method = self.in_method;
        let saved_derived = self.in_derived_ctor;
        let is_iife = !require_name && !is_method && self.eager_next_func;
        self.eager_next_func = false;
        self.in_method = is_method;
        self.in_derived_ctor = false;
        let parsed: Result<_, String> = (|| {
            let params_start = self.base_offset + self.cur().start;
            let (params, rest) = self.parse_param_list(is_async, is_generator)?;
            let pb = self.parse_func_body(
                self.strict,
                is_generator,
                is_async,
                false,
                !is_iife,
                params_start,
            )?;
            validate_function_early_errors_with_lex(
                if is_method { None } else { name.as_deref() },
                &params,
                rest.as_deref(),
                &pb.stmts,
                pb.top_lex_names.as_deref().unwrap_or(&[]),
                false,
                pb.is_strict,
                pb.body_has_use_strict,
            )?;
            Ok((params, rest, pb.stmts, pb.lazy, pb.is_strict))
        })();
        self.in_method = saved_method;
        self.in_derived_ctor = saved_derived;
        let (params, rest, body, lazy, is_strict) = parsed?;
        Ok(FuncNode {
            name,
            params,
            rest,
            body,
            lazy,
            is_arrow: false,
            is_strict,
            is_method,
            is_generator,
            is_async,
        })
    }

    fn parse_param_list(
        &mut self,
        is_async: bool,
        is_generator: bool,
    ) -> Result<ParamList, String> {
        let saved_gen = self.in_generator;
        let saved_async = self.in_async;
        let saved_async_params = self.in_async_params;
        let saved_gen_params = self.in_gen_params;
        let saved_sb = self.in_static_block;
        self.in_generator = false;
        self.in_async = false;
        self.in_async_params = is_async;
        self.in_gen_params = is_generator;
        self.in_static_block = false;
        let res = (|| {
            self.expect(&TokenKind::LParen)?;
            let mut params = Vec::new();
            let mut rest = None;
            while !matches!(self.cur_kind(), TokenKind::RParen | TokenKind::Eof) {
                if self.eat(&TokenKind::DotDotDot) {
                    rest = Some(Box::new(self.parse_pattern()?));
                    break;
                }
                params.push(self.parse_pattern_with_default()?);
                if !self.eat(&TokenKind::Comma) {
                    break;
                }
            }
            self.expect(&TokenKind::RParen)?;
            Ok((params, rest))
        })();
        self.in_generator = saved_gen;
        self.in_async = saved_async;
        self.in_async_params = saved_async_params;
        self.in_gen_params = saved_gen_params;
        self.in_static_block = saved_sb;
        res
    }

    fn parse_func_body(
        &mut self,
        parent_strict: bool,
        is_generator: bool,
        is_async: bool,
        is_arrow: bool,
        allow_lazy: bool,
        params_start: u32,
    ) -> Result<ParsedFuncBody, String> {
        if !matches!(self.cur_kind(), TokenKind::LBrace) {
            return Err(format!(
                "SyntaxError: unexpected token {:?}, expected {:?}",
                self.cur_kind(),
                TokenKind::LBrace
            ));
        }
        let body_start = self.base_offset + self.cur().start;
        let do_preparse = self.should_preparse_body(allow_lazy);
        self.bump(); // consume `{`

        let saved_strict = self.strict;
        let saved_gen = self.in_generator;
        let saved_async = self.in_async;
        let saved_async_params = self.in_async_params;
        let saved_gen_params = self.in_gen_params;
        let saved_sb = self.in_static_block;
        let saved_loop = self.loop_depth;
        let saved_switch = self.switch_depth;
        let saved_labels = std::mem::take(&mut self.labels);
        let saved_eager = self.eager_next_func;
        self.strict = parent_strict;
        self.in_generator = is_generator;
        self.in_async = is_async;
        self.in_async_params = false;
        self.in_gen_params = false;
        self.in_static_block = false;
        self.in_function += 1;
        self.loop_depth = 0;
        self.switch_depth = 0;
        self.eager_next_func = false;
        if do_preparse {
            self.preparse_depth += 1;
        }

        let mut body = Vec::new();
        let mut acc = if do_preparse {
            Some(Box::new(PreParseAccum::default()))
        } else {
            None
        };
        let mut is_strict = parent_strict;
        let mut body_has_use_strict = false;
        let mut in_prologue = true;
        let mut err = None;
        while !matches!(self.cur_kind(), TokenKind::RBrace | TokenKind::Eof) {
            if in_prologue && matches!(self.cur_kind(), TokenKind::Str(s) if s == "use strict") {
                is_strict = true;
                body_has_use_strict = true;
                self.strict = true;
            } else if in_prologue && matches!(self.cur_kind(), TokenKind::Str(_)) {
                // Other directive prologue strings keep `in_prologue = true`.
            } else {
                in_prologue = false;
            }
            if let Some(acc_ref) = acc.as_deref_mut() {
                // Parse one statement at a time in the scratch bump arena,
                // harvest captures/private-refs/top-lexicals, and immediately
                // drop & rewind so cold bodies retain zero AST nodes.
                let res = crate::slab_alloc::with_scratch_checkpoint(|| {
                    let s = self.parse_stmt()?;
                    harvest_top_lex_names(&s, &mut acc_ref.top_lex_names);
                    harvest_stmt_preparse(&s, is_arrow, acc_ref)?;
                    Ok::<(), String>(())
                });
                if let Err(e) = res {
                    err = Some(e);
                    break;
                }
            } else {
                match self.parse_stmt() {
                    Ok(s) => body.push(s),
                    Err(e) => {
                        err = Some(e);
                        break;
                    }
                }
            }
        }

        if do_preparse {
            self.preparse_depth -= 1;
        }
        self.in_function -= 1;
        self.loop_depth = saved_loop;
        self.switch_depth = saved_switch;
        self.labels = saved_labels;
        self.strict = saved_strict;
        self.in_generator = saved_gen;
        self.in_async = saved_async;
        self.in_async_params = saved_async_params;
        self.in_gen_params = saved_gen_params;
        self.in_static_block = saved_sb;
        self.eager_next_func = saved_eager;

        if let Some(e) = err {
            return Err(e);
        }
        let body_end = self.base_offset + self.cur().end;
        self.expect(&TokenKind::RBrace)?;
        let (lazy, top_lex_names) = if let Some(acc) = acc {
            let acc = *acc;
            let top_lex = if acc.top_lex_names.is_empty() {
                None
            } else {
                Some(acc.top_lex_names.into_boxed_slice())
            };
            let lb = Box::new(LazyFuncBody {
                params_start,
                body_start,
                body_end,
                parent_strict,
                is_module: self.is_module,
                in_method: self.in_method,
                in_derived_ctor: self.in_derived_ctor,
                allow_new_target: self.in_function > 0 || self.allow_new_target,
                free_idents: acc.free_idents.into_iter().collect(),
                private_refs: acc.private_refs.into_iter().collect(),
                has_direct_eval: acc.has_direct_eval,
                arrow_uses_this: acc.arrow_uses_this,
                uses_arguments: acc.uses_arguments,
            });
            (Some(lb), top_lex)
        } else {
            (None, None)
        };
        Ok(ParsedFuncBody {
            stmts: body,
            lazy,
            top_lex_names,
            is_strict,
            body_has_use_strict,
        })
    }

    fn parse_class(&mut self, require_name: bool) -> Result<ClassNode, String> {
        self.expect(&TokenKind::Class)?;
        let name = if let TokenKind::Ident(n) = self.cur_kind().clone() {
            self.bump();
            Some(n)
        } else if require_name {
            return Err("SyntaxError: expected class name".to_owned());
        } else {
            None
        };
        let super_class = if self.eat(&TokenKind::Extends) {
            Some(Box::new(self.parse_left_hand_side_expr()?))
        } else {
            None
        };
        self.expect(&TokenKind::LBrace)?;
        let saved_strict = self.strict;
        self.strict = true; // Class bodies are always strict per ECMA-262.

        let mut constructor = None;
        let mut elems = Vec::new();
        // Track declared private names: name -> (is_static, PrivateDecl)
        let mut priv_decls: crate::fxhash::FxHashMap<String, (bool, u8)> = Default::default();
        let mut err = None;
        while !matches!(self.cur_kind(), TokenKind::RBrace | TokenKind::Eof) {
            if self.eat(&TokenKind::Semi) {
                continue;
            }
            // ES2022 ClassStaticBlock: `static { StatementList }`
            if self.is_contextual("static") && matches!(self.peek_kind(1), TokenKind::LBrace) {
                self.bump(); // consume `static`
                let saved_fn = self.in_function;
                let saved_gen = self.in_generator;
                let saved_async = self.in_async;
                let saved_method = self.in_method;
                let saved_derived = self.in_derived_ctor;
                let saved_sb = self.in_static_block;
                let saved_allow_nt = self.allow_new_target;
                let saved_loop = self.loop_depth;
                let saved_switch = self.switch_depth;
                let saved_labels = std::mem::take(&mut self.labels);
                self.in_function = 0;
                self.in_generator = false;
                self.in_async = false;
                self.in_method = true;
                self.in_derived_ctor = false;
                self.in_static_block = true;
                self.allow_new_target = true;
                self.loop_depth = 0;
                self.switch_depth = 0;
                let block_res = (|| -> Result<Vec<Stmt>, String> {
                    self.expect(&TokenKind::LBrace)?;
                    let mut stmts = Vec::new();
                    while !matches!(self.cur_kind(), TokenKind::RBrace | TokenKind::Eof) {
                        stmts.push(self.parse_stmt()?);
                    }
                    self.expect(&TokenKind::RBrace)?;
                    Ok(stmts)
                })();
                self.in_function = saved_fn;
                self.in_generator = saved_gen;
                self.in_async = saved_async;
                self.in_method = saved_method;
                self.in_derived_ctor = saved_derived;
                self.in_static_block = saved_sb;
                self.allow_new_target = saved_allow_nt;
                self.loop_depth = saved_loop;
                self.switch_depth = saved_switch;
                self.labels = saved_labels;
                match block_res {
                    Ok(stmts) => {
                        if stmts_contain_bare_arguments(&stmts) {
                            err = Some(
                                "SyntaxError: `arguments` is not allowed in class static block"
                                    .to_owned(),
                            );
                            break;
                        }
                        elems.push(ClassElem::StaticBlock(stmts));
                    }
                    Err(e) => {
                        err = Some(e);
                        break;
                    }
                }
                continue;
            }
            let is_static = if self.is_contextual("static")
                && !matches!(
                    self.peek_kind(1),
                    TokenKind::LParen | TokenKind::Assign | TokenKind::Semi | TokenKind::RBrace
                ) {
                self.bump();
                true
            } else {
                false
            };
            let is_async = if self.is_contextual("async")
                && !self.peek_tok(1).newline_before
                && !matches!(
                    self.peek_kind(1),
                    TokenKind::LParen | TokenKind::Assign | TokenKind::Semi | TokenKind::RBrace
                ) {
                self.bump();
                true
            } else {
                false
            };
            let kind = if !is_async
                && self.is_contextual("get")
                && !matches!(
                    self.peek_kind(1),
                    TokenKind::LParen | TokenKind::Assign | TokenKind::Semi | TokenKind::RBrace
                ) {
                self.bump();
                ClassElemKind::Getter
            } else if !is_async
                && self.is_contextual("set")
                && !matches!(
                    self.peek_kind(1),
                    TokenKind::LParen | TokenKind::Assign | TokenKind::Semi | TokenKind::RBrace
                )
            {
                self.bump();
                ClassElemKind::Setter
            } else {
                ClassElemKind::Method
            };
            let is_generator = kind == ClassElemKind::Method && self.eat(&TokenKind::Star);
            let (key, is_private) = if let TokenKind::PrivateIdent(s) = self.cur_kind().clone() {
                self.bump();
                if s == "#constructor" {
                    err = Some(
                        "SyntaxError: class private member may not be named `#constructor`"
                            .to_owned(),
                    );
                    break;
                }
                (PropKey::Private(s), true)
            } else {
                match self.parse_prop_key() {
                    Ok(k) => (k, false),
                    Err(e) => {
                        err = Some(e);
                        break;
                    }
                }
            };

            let is_field = !is_async
                && !is_generator
                && kind == ClassElemKind::Method
                && !matches!(self.cur_kind(), TokenKind::LParen);

            if is_field {
                if is_private {
                    if let PropKey::Private(ref pname) = key
                        && priv_decls.insert(pname.clone(), (is_static, 0)).is_some()
                    {
                        err = Some(format!(
                            "SyntaxError: identifier `{pname}` has already been declared"
                        ));
                        break;
                    }
                } else {
                    let is_ctor_name = match &key {
                        PropKey::Ident(s) => s == "constructor",
                        PropKey::Str(s) => s.as_ascii_str() == Some("constructor"),
                        _ => false,
                    };
                    if is_ctor_name {
                        err = Some(
                            "SyntaxError: class field may not be named `constructor`".to_owned(),
                        );
                        break;
                    }
                    let is_proto_name = is_static
                        && match &key {
                            PropKey::Ident(s) => s == "prototype",
                            PropKey::Str(s) => s.as_ascii_str() == Some("prototype"),
                            _ => false,
                        };
                    if is_proto_name {
                        err = Some(
                            "SyntaxError: classes may not have a static property named `prototype`"
                                .to_owned(),
                        );
                        break;
                    }
                }
                let init = if self.eat(&TokenKind::Assign) {
                    let saved_method = self.in_method;
                    let saved_derived = self.in_derived_ctor;
                    let saved_async = self.in_async;
                    let saved_gen = self.in_generator;
                    let saved_allow_nt = self.allow_new_target;
                    self.in_method = true;
                    self.in_derived_ctor = false;
                    self.in_async = false;
                    self.in_generator = false;
                    self.allow_new_target = true;
                    let init_res = self.parse_assign_expr();
                    self.in_method = saved_method;
                    self.in_derived_ctor = saved_derived;
                    self.in_async = saved_async;
                    self.in_generator = saved_gen;
                    self.allow_new_target = saved_allow_nt;
                    match init_res {
                        Ok(e) => {
                            if expr_contains_bare_arguments(&e) {
                                err = Some(
                                    "SyntaxError: `arguments` is not allowed in class field initializer"
                                        .to_owned(),
                                );
                                break;
                            }
                            Some(e)
                        }
                        Err(e) => {
                            err = Some(e);
                            break;
                        }
                    }
                } else {
                    None
                };
                if let Err(e) = self.eat_semi() {
                    err = Some(e);
                    break;
                }
                elems.push(ClassElem::Field {
                    key,
                    init,
                    is_static,
                    is_private,
                });
                continue;
            }

            if is_private {
                if let PropKey::Private(ref pname) = key {
                    let bit: u8 = match kind {
                        ClassElemKind::Method => 0,
                        ClassElemKind::Getter => 1,
                        ClassElemKind::Setter => 2,
                    };
                    if let Some(&(prev_static, prev_bits)) = priv_decls.get(pname) {
                        // Only valid duplicate: matching-staticness getter + setter.
                        let ok = prev_static == is_static
                            && ((prev_bits == 1 && bit == 2) || (prev_bits == 2 && bit == 1));
                        if !ok {
                            err = Some(format!(
                                "SyntaxError: identifier `{pname}` has already been declared"
                            ));
                            break;
                        }
                        priv_decls.insert(pname.clone(), (is_static, prev_bits | bit));
                    } else {
                        priv_decls.insert(pname.clone(), (is_static, bit));
                    }
                }
            } else if is_static {
                let is_proto_name = match &key {
                    PropKey::Ident(s) => s == "prototype",
                    PropKey::Str(s) => s.as_ascii_str() == Some("prototype"),
                    _ => false,
                };
                if is_proto_name {
                    err = Some(
                        "SyntaxError: classes may not have a static property named `prototype`"
                            .to_owned(),
                    );
                    break;
                }
            }

            let is_ctor = !is_static
                && !is_private
                && match &key {
                    PropKey::Ident(s) => s == "constructor",
                    PropKey::Str(s) => s.as_ascii_str() == Some("constructor"),
                    _ => false,
                };
            if is_ctor && kind != ClassElemKind::Method {
                err = Some("SyntaxError: class constructor may not be an accessor".to_owned());
                break;
            }
            let saved_method = self.in_method;
            let saved_derived = self.in_derived_ctor;
            self.in_method = true;
            self.in_derived_ctor = is_ctor && super_class.is_some();
            let method_res: Result<_, String> = (|| {
                let params_start = self.base_offset + self.cur().start;
                let (params, rest) = self.parse_param_list(is_async, is_generator)?;
                // Keep class constructors eager because `compile_class` may
                // synthesize instance field initializers into their AST body.
                let pb = self.parse_func_body(
                    true,
                    is_generator,
                    is_async,
                    false,
                    !is_ctor,
                    params_start,
                )?;
                validate_function_early_errors_with_lex(
                    None,
                    &params,
                    rest.as_deref(),
                    &pb.stmts,
                    pb.top_lex_names.as_deref().unwrap_or(&[]),
                    false,
                    true,
                    pb.body_has_use_strict,
                )?;
                Ok((params, rest, pb.stmts, pb.lazy))
            })();
            self.in_method = saved_method;
            self.in_derived_ctor = saved_derived;
            let (params, rest, body, lazy) = match method_res {
                Ok(v) => v,
                Err(e) => {
                    err = Some(e);
                    break;
                }
            };
            let fn_name = match &key {
                PropKey::Ident(s) | PropKey::Private(s) => Some(s.clone()),
                PropKey::Str(s) => Some(s.to_rust_string_lossy()),
                _ => None,
            };
            let func = FuncNode {
                name: fn_name,
                params,
                rest,
                body,
                lazy,
                is_arrow: false,
                is_strict: true,
                is_method: true,
                is_generator,
                is_async,
            };
            if is_ctor {
                if constructor.is_some() {
                    err = Some("SyntaxError: a class may only have one constructor".to_owned());
                    break;
                }
                if is_generator {
                    err = Some("SyntaxError: class constructor may not be a generator".to_owned());
                    break;
                }
                if is_async {
                    err = Some("SyntaxError: class constructor may not be async".to_owned());
                    break;
                }
                constructor = Some(func);
            } else {
                elems.push(ClassElem::Method {
                    key,
                    func,
                    kind,
                    is_static,
                    is_private,
                });
            }
        }
        self.strict = saved_strict;
        if let Some(e) = err {
            return Err(e);
        }
        self.expect(&TokenKind::RBrace)?;
        Ok(ClassNode {
            name,
            super_class,
            constructor,
            elems,
        })
    }

    // -----------------------------------------------------------------------
    // Expressions
    // -----------------------------------------------------------------------

    fn parse_expr(&mut self) -> Result<Expr, String> {
        let first = self.parse_assign_expr()?;
        if !matches!(self.cur_kind(), TokenKind::Comma) {
            return Ok(first);
        }
        let mut list = vec![first];
        while self.eat(&TokenKind::Comma) {
            list.push(self.parse_assign_expr()?);
        }
        Ok(Expr::Sequence(list))
    }

    fn parse_assign_expr(&mut self) -> Result<Expr, String> {
        self.enter()?;
        let res = self.parse_assign_expr_inner();
        self.leave();
        res
    }

    fn parse_assign_expr_inner(&mut self) -> Result<Expr, String> {
        // ES6 YieldExpression inside generator functions (and forbidden in generator params).
        if (self.in_generator || self.in_gen_params) && self.is_contextual("yield") {
            if self.in_gen_params {
                return Err(
                    "SyntaxError: `yield` expression not allowed in formal parameters".to_owned(),
                );
            }
            self.bump();
            if !self.cur().newline_before && self.eat(&TokenKind::Star) {
                let arg = self.parse_assign_expr()?;
                return Ok(Expr::Yield {
                    arg: Some(Box::new(arg)),
                    delegate: true,
                });
            }
            if !self.cur().newline_before
                && !matches!(
                    self.cur_kind(),
                    TokenKind::Semi
                        | TokenKind::RBrace
                        | TokenKind::RParen
                        | TokenKind::RBracket
                        | TokenKind::Comma
                        | TokenKind::Colon
                        | TokenKind::TemplateMiddle(..)
                        | TokenKind::TemplateTail(..)
                        | TokenKind::Eof
                )
            {
                let arg = self.parse_assign_expr()?;
                return Ok(Expr::Yield {
                    arg: Some(Box::new(arg)),
                    delegate: false,
                });
            }
            return Ok(Expr::Yield {
                arg: None,
                delegate: false,
            });
        }
        // Lookahead for async arrow function:
        //   `async x => ...` or `async (...) => ...`
        if self.is_contextual("async") && !self.peek_tok(1).newline_before {
            if let TokenKind::Ident(name) = self.peek_kind(1).clone()
                && matches!(self.peek_kind(2), TokenKind::Arrow)
                && !self.peek_tok(2).newline_before
            {
                if name == "await" {
                    return Err(
                        "SyntaxError: `await` is not a valid async arrow parameter name".to_owned(),
                    );
                }
                if (self.in_generator || self.in_gen_params) && name == "yield" {
                    return Err(
                        "SyntaxError: `yield` is not a valid parameter name here".to_owned()
                    );
                }
                self.bump(); // async
                let params_start = self.base_offset + self.cur().start;
                self.bump(); // ident
                self.bump(); // =>
                return self.parse_arrow_body(vec![Pattern::Ident(name)], None, true, params_start);
            }
            if matches!(self.peek_kind(1), TokenKind::LParen)
                && self.has_arrow_after_parens_at(self.pos + 1)
            {
                self.bump(); // async
                let params_start = self.base_offset + self.cur().start;
                let (params, rest) = self.parse_param_list(true, false)?;
                self.expect(&TokenKind::Arrow)?;
                return self.parse_arrow_body(params, rest, true, params_start);
            }
        }
        // Lookahead for single-ident arrow function: `x => ...`
        if let TokenKind::Ident(name) = self.cur_kind().clone()
            && matches!(self.peek_kind(1), TokenKind::Arrow)
            && !self.peek_tok(1).newline_before
        {
            if (self.in_async || self.in_async_params) && name == "await" {
                return Err(
                    "SyntaxError: `await` is not a valid identifier in an async function"
                        .to_owned(),
                );
            }
            if (self.in_generator || self.in_gen_params) && name == "yield" {
                return Err(
                    "SyntaxError: `yield` is not a valid identifier in a generator".to_owned(),
                );
            }
            let params_start = self.base_offset + self.cur().start;
            self.bump();
            self.bump();
            return self.parse_arrow_body(vec![Pattern::Ident(name)], None, false, params_start);
        }
        // Lookahead for parenthesized arrow function: `(...) => ...`
        if matches!(self.cur_kind(), TokenKind::LParen) {
            let params_start = self.base_offset + self.cur().start;
            if let Some((params, rest)) = self.try_parse_arrow_params()? {
                return self.parse_arrow_body(params, rest, false, params_start);
            }
        }

        let left = self.parse_cond_expr()?;
        let op = match self.cur_kind() {
            TokenKind::Assign => Some(AssignOp::Assign),
            TokenKind::PlusAssign => Some(AssignOp::Add),
            TokenKind::MinusAssign => Some(AssignOp::Sub),
            TokenKind::StarAssign => Some(AssignOp::Mul),
            TokenKind::SlashAssign => Some(AssignOp::Div),
            TokenKind::PercentAssign => Some(AssignOp::Mod),
            TokenKind::StarStarAssign => Some(AssignOp::Pow),
            TokenKind::AmpAssign => Some(AssignOp::BitAnd),
            TokenKind::PipeAssign => Some(AssignOp::BitOr),
            TokenKind::CaretAssign => Some(AssignOp::BitXor),
            TokenKind::ShlAssign => Some(AssignOp::Shl),
            TokenKind::ShrAssign => Some(AssignOp::Shr),
            TokenKind::UShrAssign => Some(AssignOp::UShr),
            TokenKind::AndAssign => Some(AssignOp::And),
            TokenKind::OrAssign => Some(AssignOp::Or),
            TokenKind::NullishAssign => Some(AssignOp::Nullish),
            _ => None,
        };
        if let Some(op) = op {
            self.bump();
            let target = expr_to_assign_target(left)?;
            if op != AssignOp::Assign && matches!(target, AssignTarget::Pattern(_)) {
                return Err(
                    "SyntaxError: destructuring target cannot use compound assignment".to_owned(),
                );
            }
            let right = self.parse_assign_expr()?;
            Ok(Expr::Assign {
                op,
                left: target,
                right: Box::new(right),
            })
        } else {
            Ok(left)
        }
    }

    fn has_arrow_after_parens_at(&self, start: usize) -> bool {
        let mut depth = 0usize;
        let mut idx = start;
        while idx < self.tokens.len() {
            match self.tokens[idx].kind {
                TokenKind::LParen => depth += 1,
                TokenKind::RParen => {
                    if depth == 0 {
                        return false;
                    }
                    depth -= 1;
                    if depth == 0 {
                        let next = idx + 1;
                        return next < self.tokens.len()
                            && matches!(self.tokens[next].kind, TokenKind::Arrow)
                            && !self.tokens[next].newline_before;
                    }
                }
                TokenKind::Eof => return false,
                _ => {}
            }
            idx += 1;
        }
        false
    }

    fn try_parse_arrow_params(&mut self) -> Result<Option<ParamList>, String> {
        if self.has_arrow_after_parens_at(self.pos) {
            // Arrow function parameters inherit enclosing async/generator restrictions
            // (so `await` cannot appear in default values of an arrow inside an async fn).
            let inherit_async = self.in_async || self.in_async_params;
            let inherit_gen = self.in_generator || self.in_gen_params;
            let (params, rest) = self.parse_param_list(inherit_async, inherit_gen)?;
            self.expect(&TokenKind::Arrow)?;
            return Ok(Some((params, rest)));
        }
        Ok(None)
    }

    fn parse_arrow_body(
        &mut self,
        params: Vec<Pattern>,
        rest: Option<Box<Pattern>>,
        is_async: bool,
        params_start: u32,
    ) -> Result<Expr, String> {
        let is_iife = self.eager_next_func;
        self.eager_next_func = false;
        let saved_gen = self.in_generator;
        let saved_async = self.in_async;
        let saved_async_params = self.in_async_params;
        let saved_gen_params = self.in_gen_params;
        let saved_sb = self.in_static_block;
        self.in_generator = false;
        self.in_async = is_async;
        self.in_async_params = false;
        self.in_gen_params = false;
        self.in_static_block = false;
        let body_res = if matches!(self.cur_kind(), TokenKind::LBrace) {
            self.parse_func_body(self.strict, false, is_async, true, !is_iife, params_start)
        } else {
            let expr_res = self.parse_assign_expr();
            self.in_generator = saved_gen;
            self.in_async = saved_async;
            self.in_async_params = saved_async_params;
            self.in_gen_params = saved_gen_params;
            self.in_static_block = saved_sb;
            let expr = expr_res?;
            let stmts = vec![Stmt::Return(Some(expr))];
            validate_function_early_errors_with_lex(
                None,
                &params,
                rest.as_deref(),
                &stmts,
                &[],
                true,
                self.strict,
                false,
            )?;
            return Ok(Expr::Arrow(Box::new(FuncNode {
                name: None,
                params,
                rest,
                body: stmts,
                lazy: None,
                is_arrow: true,
                is_strict: self.strict,
                is_method: false,
                is_generator: false,
                is_async,
            })));
        };
        self.in_generator = saved_gen;
        self.in_async = saved_async;
        self.in_async_params = saved_async_params;
        self.in_gen_params = saved_gen_params;
        self.in_static_block = saved_sb;
        let pb = body_res?;
        validate_function_early_errors_with_lex(
            None,
            &params,
            rest.as_deref(),
            &pb.stmts,
            pb.top_lex_names.as_deref().unwrap_or(&[]),
            true,
            pb.is_strict,
            pb.body_has_use_strict,
        )?;
        Ok(Expr::Arrow(Box::new(FuncNode {
            name: None,
            params,
            rest,
            body: pb.stmts,
            lazy: pb.lazy,
            is_arrow: true,
            is_strict: pb.is_strict,
            is_method: false,
            is_generator: false,
            is_async,
        })))
    }

    fn parse_cond_expr(&mut self) -> Result<Expr, String> {
        let test = self.parse_binary_expr(0)?;
        if self.eat(&TokenKind::Question) {
            let saved_in = self.allow_in;
            self.allow_in = true;
            let cons = self.parse_assign_expr()?;
            self.expect(&TokenKind::Colon)?;
            self.allow_in = saved_in;
            let alt = self.parse_assign_expr()?;
            Ok(Expr::Conditional {
                test: Box::new(test),
                cons: Box::new(cons),
                alt: Box::new(alt),
            })
        } else {
            Ok(test)
        }
    }

    fn binary_prec(&self) -> Option<(u8, bool)> {
        // (precedence, right_associative)
        match self.cur_kind() {
            TokenKind::Nullish => Some((1, false)),
            TokenKind::Or => Some((2, false)),
            TokenKind::And => Some((3, false)),
            TokenKind::Pipe => Some((4, false)),
            TokenKind::Caret => Some((5, false)),
            TokenKind::Amp => Some((6, false)),
            TokenKind::Eq | TokenKind::Neq | TokenKind::StrictEq | TokenKind::StrictNeq => {
                Some((7, false))
            }
            TokenKind::Lt
            | TokenKind::Le
            | TokenKind::Gt
            | TokenKind::Ge
            | TokenKind::Instanceof => Some((8, false)),
            TokenKind::In if self.allow_in => Some((8, false)),
            TokenKind::Shl | TokenKind::Shr | TokenKind::UShr => Some((9, false)),
            TokenKind::Plus | TokenKind::Minus => Some((10, false)),
            TokenKind::Star | TokenKind::Slash | TokenKind::Percent => Some((11, false)),
            TokenKind::StarStar => Some((12, true)),
            _ => None,
        }
    }

    #[inline(never)]
    fn parse_private_in_expr(&mut self) -> Result<Expr, String> {
        let TokenKind::PrivateIdent(name) = self.bump().kind else {
            unreachable!()
        };
        self.bump(); // consume `in`
        let rhs = self.parse_binary_expr(9)?;
        Ok(Expr::PrivateIn {
            name,
            rhs: Box::new(rhs),
        })
    }

    fn parse_binary_expr(&mut self, min_prec: u8) -> Result<Expr, String> {
        // ES2022 ergonomic brand check: `#privateField in ShiftExpression` (relational prec 8).
        let mut lhs = if min_prec <= 8
            && self.allow_in
            && matches!(self.cur_kind(), TokenKind::PrivateIdent(_))
            && matches!(self.peek_kind(1), TokenKind::In)
        {
            self.parse_private_in_expr()?
        } else {
            self.parse_unary_expr()?
        };
        let mut saw_nullish = false;
        let mut saw_and_or = false;
        while let Some((prec, right_assoc)) = self.binary_prec() {
            if prec < min_prec {
                break;
            }
            if matches!(self.cur_kind(), TokenKind::Nullish) {
                if saw_and_or {
                    return Err(
                        "SyntaxError: cannot mix `??` with `&&` or `||` without parentheses"
                            .to_owned(),
                    );
                }
                saw_nullish = true;
            } else if matches!(self.cur_kind(), TokenKind::And | TokenKind::Or) {
                if saw_nullish {
                    return Err(
                        "SyntaxError: cannot mix `??` with `&&` or `||` without parentheses"
                            .to_owned(),
                    );
                }
                saw_and_or = true;
            }
            let tok = self.bump();
            let next_min = if matches!(tok.kind, TokenKind::Nullish) {
                4
            } else if right_assoc {
                prec
            } else {
                prec + 1
            };
            let rhs = self.parse_binary_expr(next_min)?;
            lhs = match tok.kind {
                TokenKind::And => Expr::Logical(LogicOp::And, Box::new(lhs), Box::new(rhs)),
                TokenKind::Or => Expr::Logical(LogicOp::Or, Box::new(lhs), Box::new(rhs)),
                TokenKind::Nullish => Expr::Logical(LogicOp::Nullish, Box::new(lhs), Box::new(rhs)),
                TokenKind::Plus => Expr::Binary(BinOp::Add, Box::new(lhs), Box::new(rhs)),
                TokenKind::Minus => Expr::Binary(BinOp::Sub, Box::new(lhs), Box::new(rhs)),
                TokenKind::Star => Expr::Binary(BinOp::Mul, Box::new(lhs), Box::new(rhs)),
                TokenKind::Slash => Expr::Binary(BinOp::Div, Box::new(lhs), Box::new(rhs)),
                TokenKind::Percent => Expr::Binary(BinOp::Mod, Box::new(lhs), Box::new(rhs)),
                TokenKind::StarStar => Expr::Binary(BinOp::Pow, Box::new(lhs), Box::new(rhs)),
                TokenKind::Eq => Expr::Binary(BinOp::Eq, Box::new(lhs), Box::new(rhs)),
                TokenKind::Neq => Expr::Binary(BinOp::Neq, Box::new(lhs), Box::new(rhs)),
                TokenKind::StrictEq => Expr::Binary(BinOp::StrictEq, Box::new(lhs), Box::new(rhs)),
                TokenKind::StrictNeq => {
                    Expr::Binary(BinOp::StrictNeq, Box::new(lhs), Box::new(rhs))
                }
                TokenKind::Lt => Expr::Binary(BinOp::Lt, Box::new(lhs), Box::new(rhs)),
                TokenKind::Le => Expr::Binary(BinOp::Le, Box::new(lhs), Box::new(rhs)),
                TokenKind::Gt => Expr::Binary(BinOp::Gt, Box::new(lhs), Box::new(rhs)),
                TokenKind::Ge => Expr::Binary(BinOp::Ge, Box::new(lhs), Box::new(rhs)),
                TokenKind::Amp => Expr::Binary(BinOp::BitAnd, Box::new(lhs), Box::new(rhs)),
                TokenKind::Pipe => Expr::Binary(BinOp::BitOr, Box::new(lhs), Box::new(rhs)),
                TokenKind::Caret => Expr::Binary(BinOp::BitXor, Box::new(lhs), Box::new(rhs)),
                TokenKind::Shl => Expr::Binary(BinOp::Shl, Box::new(lhs), Box::new(rhs)),
                TokenKind::Shr => Expr::Binary(BinOp::Shr, Box::new(lhs), Box::new(rhs)),
                TokenKind::UShr => Expr::Binary(BinOp::UShr, Box::new(lhs), Box::new(rhs)),
                TokenKind::In => Expr::Binary(BinOp::In, Box::new(lhs), Box::new(rhs)),
                TokenKind::Instanceof => {
                    Expr::Binary(BinOp::Instanceof, Box::new(lhs), Box::new(rhs))
                }
                _ => unreachable!(),
            };
        }
        Ok(lhs)
    }

    fn parse_unary_expr(&mut self) -> Result<Expr, String> {
        self.enter()?;
        let res = self.parse_unary_expr_inner();
        self.leave();
        res
    }

    fn parse_unary_expr_inner(&mut self) -> Result<Expr, String> {
        // ES2017 AwaitExpression inside async functions (and forbidden in async params).
        if (self.in_async || self.in_async_params) && self.is_contextual("await") {
            if self.in_async_params {
                return Err(
                    "SyntaxError: `await` expression not allowed in formal parameters".to_owned(),
                );
            }
            self.bump();
            let arg = self.parse_unary_expr()?;
            if matches!(self.cur_kind(), TokenKind::StarStar) {
                return Err(
                    "SyntaxError: `await` operator cannot be the base of exponentiation".to_owned(),
                );
            }
            return Ok(Expr::Await(Box::new(arg)));
        }
        let unary = match self.cur_kind() {
            TokenKind::Minus => Some(UnaryOp::Neg),
            TokenKind::Plus => Some(UnaryOp::Pos),
            TokenKind::Bang => Some(UnaryOp::Not),
            TokenKind::Tilde => Some(UnaryOp::BitNot),
            TokenKind::Typeof => Some(UnaryOp::Typeof),
            TokenKind::Void => Some(UnaryOp::Void),
            TokenKind::Delete => Some(UnaryOp::Delete),
            _ => None,
        };
        if let Some(op) = unary {
            self.bump();
            let saved_eager = self.eager_next_func;
            if matches!(
                op,
                UnaryOp::Not | UnaryOp::Pos | UnaryOp::Neg | UnaryOp::BitNot | UnaryOp::Void
            ) && (matches!(self.cur_kind(), TokenKind::Function)
                || self.is_async_function_ahead())
            {
                // Unary-prefixed IIFE heuristic (`!function() { ... }()`).
                self.eager_next_func = true;
            }
            let arg = self.parse_unary_expr()?;
            self.eager_next_func = saved_eager;
            if op == UnaryOp::Delete
                && matches!(
                    &arg,
                    Expr::Member {
                        prop: MemberProp::Private(_),
                        ..
                    }
                )
            {
                return Err("SyntaxError: Private fields can not be deleted".to_owned());
            }
            if matches!(self.cur_kind(), TokenKind::StarStar) {
                return Err(
                    "SyntaxError: unary operator cannot be the base of exponentiation".to_owned(),
                );
            }
            return Ok(Expr::Unary(op, Box::new(arg)));
        }
        if matches!(self.cur_kind(), TokenKind::PlusPlus | TokenKind::MinusMinus) {
            let op = if matches!(self.bump().kind, TokenKind::PlusPlus) {
                UpdateOp::Inc
            } else {
                UpdateOp::Dec
            };
            let arg = self.parse_unary_expr()?;
            let target = expr_to_update_target(arg)?;
            return Ok(Expr::Update {
                op,
                prefix: true,
                target,
            });
        }
        let expr = self.parse_left_hand_side_expr()?;
        if !self.cur().newline_before
            && matches!(self.cur_kind(), TokenKind::PlusPlus | TokenKind::MinusMinus)
        {
            let op = if matches!(self.bump().kind, TokenKind::PlusPlus) {
                UpdateOp::Inc
            } else {
                UpdateOp::Dec
            };
            let target = expr_to_update_target(expr)?;
            return Ok(Expr::Update {
                op,
                prefix: false,
                target,
            });
        }
        Ok(expr)
    }

    #[inline(never)]
    fn parse_member_prop_after_dot(&mut self) -> Result<MemberProp, String> {
        if matches!(self.cur_kind(), TokenKind::PrivateIdent(_)) {
            let TokenKind::PrivateIdent(name) = self.bump().kind else {
                unreachable!()
            };
            Ok(MemberProp::Private(name))
        } else {
            Ok(MemberProp::Named(self.parse_prop_name_ident()?))
        }
    }

    fn parse_left_hand_side_expr(&mut self) -> Result<Expr, String> {
        let mut expr = if self.eat(&TokenKind::New) {
            if self.eat(&TokenKind::Dot) {
                let escaped = self.cur().escaped_ident;
                let name = self.parse_prop_name_ident()?;
                if escaped || name != "target" {
                    return Err(format!(
                        "SyntaxError: unexpected meta property `new.{name}`"
                    ));
                }
                if self.in_function == 0 && !self.allow_new_target {
                    return Err("SyntaxError: new.target expression is not allowed here".to_owned());
                }
                Expr::NewTarget
            } else {
                self.parse_new_expr()?
            }
        } else if self.eat(&TokenKind::Import) {
            if self.eat(&TokenKind::Dot) {
                let name = self.parse_prop_name_ident()?;
                if name != "meta" {
                    return Err(format!(
                        "SyntaxError: unexpected meta property `import.{name}`"
                    ));
                }
                if !self.is_module {
                    return Err("SyntaxError: Cannot use 'import.meta' outside a module".to_owned());
                }
                Expr::ImportMeta
            } else if self.eat(&TokenKind::LParen) {
                let spec = self.parse_assign_expr()?;
                let _ = self.eat(&TokenKind::Comma);
                self.expect(&TokenKind::RParen)?;
                Expr::DynamicImport(Box::new(spec))
            } else {
                return Err("SyntaxError: Cannot use import statement outside a module".to_owned());
            }
        } else {
            self.parse_primary_expr()?
        };
        let mut saw_optional = false;
        loop {
            match self.cur_kind() {
                TokenKind::Dot => {
                    self.bump();
                    let prop = self.parse_member_prop_after_dot()?;
                    expr = Expr::Member {
                        obj: Box::new(expr),
                        prop,
                        optional: false,
                    };
                }
                TokenKind::LBracket => {
                    self.bump();
                    let idx = self.parse_expr()?;
                    self.expect(&TokenKind::RBracket)?;
                    expr = Expr::Member {
                        obj: Box::new(expr),
                        prop: MemberProp::Computed(Box::new(idx)),
                        optional: false,
                    };
                }
                TokenKind::LParen => {
                    let args = self.parse_call_args()?;
                    expr = Expr::Call {
                        callee: Box::new(expr),
                        args,
                        optional: false,
                    };
                }
                TokenKind::TemplateNoSub(_, _) | TokenKind::TemplateHead(_, _) => {
                    if saw_optional {
                        return Err(
                            "SyntaxError: tagged template cannot be used with optional chain"
                                .to_owned(),
                        );
                    }
                    expr = self.parse_tagged_template(expr)?;
                }
                TokenKind::QuestionDot => {
                    saw_optional = true;
                    self.bump();
                    if matches!(self.cur_kind(), TokenKind::LParen) {
                        let args = self.parse_call_args()?;
                        expr = Expr::Call {
                            callee: Box::new(expr),
                            args,
                            optional: true,
                        };
                    } else if self.eat(&TokenKind::LBracket) {
                        let idx = self.parse_expr()?;
                        self.expect(&TokenKind::RBracket)?;
                        expr = Expr::Member {
                            obj: Box::new(expr),
                            prop: MemberProp::Computed(Box::new(idx)),
                            optional: true,
                        };
                    } else if matches!(
                        self.cur_kind(),
                        TokenKind::TemplateNoSub(_, _) | TokenKind::TemplateHead(_, _)
                    ) {
                        return Err(
                            "SyntaxError: tagged template cannot be used with optional chain"
                                .to_owned(),
                        );
                    } else {
                        let prop = self.parse_member_prop_after_dot()?;
                        expr = Expr::Member {
                            obj: Box::new(expr),
                            prop,
                            optional: true,
                        };
                    }
                }
                _ => break,
            }
        }
        Ok(expr)
    }

    fn parse_tagged_template(&mut self, tag: Expr) -> Result<Expr, String> {
        match self.bump().kind {
            TokenKind::TemplateNoSub(c, r) => Ok(Expr::TaggedTemplate {
                tag: Box::new(tag),
                cooked: vec![c],
                raw: vec![r],
                exprs: Vec::new(),
            }),
            TokenKind::TemplateHead(c, r) => {
                let mut cooked = vec![c];
                let mut raw = vec![r];
                let mut exprs = Vec::new();
                loop {
                    exprs.push(self.parse_expr()?);
                    match self.bump().kind {
                        TokenKind::TemplateMiddle(mc, mr) => {
                            cooked.push(mc);
                            raw.push(mr);
                        }
                        TokenKind::TemplateTail(tc, tr) => {
                            cooked.push(tc);
                            raw.push(tr);
                            break;
                        }
                        other => {
                            return Err(format!(
                                "SyntaxError: expected template continuation, found {other:?}"
                            ));
                        }
                    }
                }
                Ok(Expr::TaggedTemplate {
                    tag: Box::new(tag),
                    cooked,
                    raw,
                    exprs,
                })
            }
            other => Err(format!(
                "SyntaxError: expected template literal, found {other:?}"
            )),
        }
    }

    fn parse_new_expr(&mut self) -> Result<Expr, String> {
        let mut callee = if self.eat(&TokenKind::New) {
            if self.eat(&TokenKind::Dot) {
                let escaped = self.cur().escaped_ident;
                let name = self.parse_prop_name_ident()?;
                if escaped || name != "target" {
                    return Err(format!(
                        "SyntaxError: unexpected meta property `new.{name}`"
                    ));
                }
                if self.in_function == 0 && !self.allow_new_target {
                    return Err("SyntaxError: new.target expression is not allowed here".to_owned());
                }
                Expr::NewTarget
            } else {
                self.parse_new_expr()?
            }
        } else {
            self.parse_primary_expr()?
        };
        loop {
            match self.cur_kind() {
                TokenKind::Dot => {
                    self.bump();
                    let prop = self.parse_member_prop_after_dot()?;
                    callee = Expr::Member {
                        obj: Box::new(callee),
                        prop,
                        optional: false,
                    };
                }
                TokenKind::LBracket => {
                    self.bump();
                    let idx = self.parse_expr()?;
                    self.expect(&TokenKind::RBracket)?;
                    callee = Expr::Member {
                        obj: Box::new(callee),
                        prop: MemberProp::Computed(Box::new(idx)),
                        optional: false,
                    };
                }
                TokenKind::TemplateNoSub(_, _) | TokenKind::TemplateHead(_, _) => {
                    callee = self.parse_tagged_template(callee)?;
                }
                _ => break,
            }
        }
        let args = if matches!(self.cur_kind(), TokenKind::LParen) {
            self.parse_call_args()?
        } else {
            Vec::new()
        };
        Ok(Expr::New {
            callee: Box::new(callee),
            args,
        })
    }

    fn parse_call_args(&mut self) -> Result<Vec<CallArg>, String> {
        self.expect(&TokenKind::LParen)?;
        let mut args = Vec::new();
        while !matches!(self.cur_kind(), TokenKind::RParen | TokenKind::Eof) {
            if self.eat(&TokenKind::DotDotDot) {
                args.push(CallArg::Spread(self.parse_assign_expr()?));
            } else {
                args.push(CallArg::Expr(self.parse_assign_expr()?));
            }
            if !self.eat(&TokenKind::Comma) {
                break;
            }
        }
        self.expect(&TokenKind::RParen)?;
        Ok(args)
    }

    fn parse_primary_expr(&mut self) -> Result<Expr, String> {
        self.enter()?;
        let res = self.parse_primary_expr_inner();
        self.leave();
        res
    }

    fn parse_primary_expr_inner(&mut self) -> Result<Expr, String> {
        match self.cur_kind().clone() {
            TokenKind::Null => {
                self.bump();
                Ok(Expr::Null)
            }
            TokenKind::True => {
                self.bump();
                Ok(Expr::Bool(true))
            }
            TokenKind::False => {
                self.bump();
                Ok(Expr::Bool(false))
            }
            TokenKind::Number(n) => {
                self.bump();
                Ok(Expr::Number(n))
            }
            TokenKind::BigInt(raw) => {
                self.bump();
                Ok(Expr::BigInt(raw))
            }
            TokenKind::Str(s) => {
                self.bump();
                Ok(Expr::Str(s))
            }
            TokenKind::RegExp(pattern, flags) => {
                self.bump();
                crate::regexp_bridge::validate(&pattern, &flags)?;
                Ok(Expr::RegExp { pattern, flags })
            }
            TokenKind::TemplateNoSub(cooked, _) => {
                self.bump();
                let s = cooked
                    .ok_or_else(|| "SyntaxError: invalid escape sequence in template".to_owned())?;
                Ok(Expr::Str(s))
            }
            TokenKind::TemplateHead(head_c, _) => {
                self.bump();
                let head = head_c
                    .ok_or_else(|| "SyntaxError: invalid escape sequence in template".to_owned())?;
                let mut quasis = vec![head];
                let mut exprs = Vec::new();
                loop {
                    exprs.push(self.parse_expr()?);
                    match self.bump().kind {
                        TokenKind::TemplateMiddle(mid_c, _) => {
                            let mid = mid_c.ok_or_else(|| {
                                "SyntaxError: invalid escape sequence in template".to_owned()
                            })?;
                            quasis.push(mid);
                        }
                        TokenKind::TemplateTail(tail_c, _) => {
                            let tail = tail_c.ok_or_else(|| {
                                "SyntaxError: invalid escape sequence in template".to_owned()
                            })?;
                            quasis.push(tail);
                            break;
                        }
                        other => {
                            return Err(format!(
                                "SyntaxError: expected template continuation, found {other:?}"
                            ));
                        }
                    }
                }
                Ok(Expr::Template { quasis, exprs })
            }
            TokenKind::This => {
                self.bump();
                Ok(Expr::This)
            }
            TokenKind::Super => {
                self.bump();
                if matches!(self.cur_kind(), TokenKind::LParen) {
                    if !self.in_derived_ctor {
                        return Err(
                            "SyntaxError: `super()` call is only allowed in derived class constructors"
                                .to_owned(),
                        );
                    }
                    let args = self.parse_call_args()?;
                    Ok(Expr::SuperCall(args))
                } else if self.eat(&TokenKind::Dot) {
                    if !self.in_method {
                        return Err(
                            "SyntaxError: `super` property access is only allowed in methods"
                                .to_owned(),
                        );
                    }
                    if matches!(self.cur_kind(), TokenKind::PrivateIdent(_)) {
                        return Err(
                            "SyntaxError: Private fields cannot be accessed on `super`".to_owned()
                        );
                    }
                    let name = self.parse_prop_name_ident()?;
                    Ok(Expr::SuperMember(MemberProp::Named(name)))
                } else if self.eat(&TokenKind::LBracket) {
                    if !self.in_method {
                        return Err(
                            "SyntaxError: `super` property access is only allowed in methods"
                                .to_owned(),
                        );
                    }
                    let idx = self.parse_expr()?;
                    self.expect(&TokenKind::RBracket)?;
                    Ok(Expr::SuperMember(MemberProp::Computed(Box::new(idx))))
                } else {
                    Err("SyntaxError: unexpected `super`".to_owned())
                }
            }
            TokenKind::Ident(_) if self.is_async_function_ahead() => {
                self.bump();
                Ok(Expr::Function(Box::new(
                    self.parse_function(false, false, true)?,
                )))
            }
            TokenKind::Ident(name) => {
                if self.cur().escaped_ident && is_reserved_word(&name) {
                    return Err(format!(
                        "SyntaxError: keyword `{name}` cannot contain escaped characters"
                    ));
                }
                if (self.in_async || self.in_async_params || self.in_static_block)
                    && name == "await"
                {
                    return Err(
                        "SyntaxError: `await` is not allowed as an identifier here".to_owned()
                    );
                }
                if (self.in_generator || self.in_gen_params) && name == "yield" {
                    return Err(
                        "SyntaxError: `yield` is not allowed as an identifier in a generator"
                            .to_owned(),
                    );
                }
                self.bump();
                Ok(Expr::Ident(name))
            }
            TokenKind::LParen => {
                self.bump();
                let saved_in = self.allow_in;
                let saved_eager = self.eager_next_func;
                self.allow_in = true;
                // Parenthesized function/arrow IIFE heuristic (`(function(){})()`, `(()=>{})()`).
                self.eager_next_func = matches!(self.cur_kind(), TokenKind::Function)
                    || self.is_async_function_ahead()
                    || (self.is_contextual("async") && !self.peek_tok(1).newline_before)
                    || (matches!(self.cur_kind(), TokenKind::LParen)
                        && self.has_arrow_after_parens_at(self.pos))
                    || (matches!(self.cur_kind(), TokenKind::Ident(_))
                        && matches!(self.peek_kind(1), TokenKind::Arrow)
                        && !self.peek_tok(1).newline_before);
                let expr = self.parse_expr()?;
                self.allow_in = saved_in;
                self.eager_next_func = saved_eager;
                self.expect(&TokenKind::RParen)?;
                Ok(expr)
            }
            TokenKind::LBracket => self.parse_array_literal(),
            TokenKind::LBrace => self.parse_object_literal(),
            TokenKind::Function => Ok(Expr::Function(Box::new(
                self.parse_function(false, false, false)?,
            ))),
            TokenKind::Class => Ok(Expr::Class(Box::new(self.parse_class(false)?))),
            other => Err(format!("SyntaxError: unexpected token {other:?}")),
        }
    }

    fn parse_array_literal(&mut self) -> Result<Expr, String> {
        self.expect(&TokenKind::LBracket)?;
        let saved_in = self.allow_in;
        self.allow_in = true;
        let res = (|| {
            let mut elems = Vec::new();
            while !matches!(self.cur_kind(), TokenKind::RBracket | TokenKind::Eof) {
                if self.eat(&TokenKind::Comma) {
                    elems.push(ArrayElem::Hole);
                    continue;
                }
                if self.eat(&TokenKind::DotDotDot) {
                    elems.push(ArrayElem::Spread(self.parse_assign_expr()?));
                } else {
                    elems.push(ArrayElem::Expr(self.parse_assign_expr()?));
                }
                if !self.eat(&TokenKind::Comma) {
                    break;
                }
            }
            self.expect(&TokenKind::RBracket)?;
            Ok(Expr::Array(elems))
        })();
        self.allow_in = saved_in;
        res
    }

    fn parse_object_method_body(
        &mut self,
        is_async: bool,
        is_generator: bool,
    ) -> Result<ParsedMethodBody, String> {
        let saved_method = self.in_method;
        let saved_derived = self.in_derived_ctor;
        self.in_method = true;
        self.in_derived_ctor = false;
        let res = (|| {
            let params_start = self.base_offset + self.cur().start;
            let (params, rest) = self.parse_param_list(is_async, is_generator)?;
            let pb = self.parse_func_body(
                self.strict,
                is_generator,
                is_async,
                false,
                true,
                params_start,
            )?;
            validate_function_early_errors_with_lex(
                None,
                &params,
                rest.as_deref(),
                &pb.stmts,
                pb.top_lex_names.as_deref().unwrap_or(&[]),
                false,
                pb.is_strict,
                pb.body_has_use_strict,
            )?;
            Ok((params, rest, pb.stmts, pb.lazy, pb.is_strict))
        })();
        self.in_method = saved_method;
        self.in_derived_ctor = saved_derived;
        res
    }

    fn parse_object_literal(&mut self) -> Result<Expr, String> {
        self.expect(&TokenKind::LBrace)?;
        let saved_in = self.allow_in;
        self.allow_in = true;
        let res = (|| {
            let mut props = Vec::new();
            while !matches!(self.cur_kind(), TokenKind::RBrace | TokenKind::Eof) {
                if self.eat(&TokenKind::DotDotDot) {
                    props.push(ObjProp::Spread(self.parse_assign_expr()?));
                    if !self.eat(&TokenKind::Comma) {
                        break;
                    }
                    continue;
                }
                // Async method / async generator method shorthand:
                //   `async method() {}`, `async *method() {}`, `async [expr]() {}`
                if self.is_contextual("async")
                    && !self.peek_tok(1).newline_before
                    && !matches!(
                        self.peek_kind(1),
                        TokenKind::Colon
                            | TokenKind::Comma
                            | TokenKind::RBrace
                            | TokenKind::LParen
                            | TokenKind::Assign
                    )
                {
                    self.bump();
                    let is_generator = self.eat(&TokenKind::Star);
                    let key = self.parse_prop_key()?;
                    let (params, rest, body, lazy, is_strict) =
                        self.parse_object_method_body(true, is_generator)?;
                    let fn_name = match &key {
                        PropKey::Ident(s) => Some(s.clone()),
                        PropKey::Str(s) => Some(s.to_rust_string_lossy()),
                        _ => None,
                    };
                    props.push(ObjProp::Method(
                        key,
                        FuncNode {
                            name: fn_name,
                            params,
                            rest,
                            body,
                            lazy,
                            is_arrow: false,
                            is_strict,
                            is_method: true,
                            is_generator,
                            is_async: true,
                        },
                    ));
                    if !self.eat(&TokenKind::Comma) {
                        break;
                    }
                    continue;
                }
                // Generator method shorthand: `*method() {}` / `*[expr]() {}`
                if self.eat(&TokenKind::Star) {
                    let key = self.parse_prop_key()?;
                    let (params, rest, body, lazy, is_strict) =
                        self.parse_object_method_body(false, true)?;
                    let fn_name = match &key {
                        PropKey::Ident(s) => Some(s.clone()),
                        PropKey::Str(s) => Some(s.to_rust_string_lossy()),
                        _ => None,
                    };
                    props.push(ObjProp::Method(
                        key,
                        FuncNode {
                            name: fn_name,
                            params,
                            rest,
                            body,
                            lazy,
                            is_arrow: false,
                            is_strict,
                            is_method: true,
                            is_generator: true,
                            is_async: false,
                        },
                    ));
                    if !self.eat(&TokenKind::Comma) {
                        break;
                    }
                    continue;
                }
                // Check getter / setter: `get prop() {}` / `set prop(v) {}`
                if (self.is_contextual("get") || self.is_contextual("set"))
                    && !matches!(
                        self.peek_kind(1),
                        TokenKind::Colon
                            | TokenKind::Comma
                            | TokenKind::RBrace
                            | TokenKind::LParen
                            | TokenKind::Assign
                    )
                {
                    let is_get = matches!(self.bump().kind, TokenKind::Ident(ref s) if s == "get");
                    let key = self.parse_prop_key()?;
                    let (params, rest, body, lazy, is_strict) =
                        self.parse_object_method_body(false, false)?;
                    let func = FuncNode {
                        name: None,
                        params,
                        rest,
                        body,
                        lazy,
                        is_arrow: false,
                        is_strict,
                        is_method: true,
                        is_generator: false,
                        is_async: false,
                    };
                    if is_get {
                        props.push(ObjProp::Getter(key, func));
                    } else {
                        props.push(ObjProp::Setter(key, func));
                    }
                    if !self.eat(&TokenKind::Comma) {
                        break;
                    }
                    continue;
                }

                let key = self.parse_prop_key()?;
                if self.eat(&TokenKind::Colon) {
                    let val = self.parse_assign_expr()?;
                    props.push(ObjProp::Prop(key, val));
                } else if matches!(self.cur_kind(), TokenKind::LParen) {
                    let (params, rest, body, lazy, is_strict) =
                        self.parse_object_method_body(false, false)?;
                    let fn_name = match &key {
                        PropKey::Ident(s) => Some(s.clone()),
                        PropKey::Str(s) => Some(s.to_rust_string_lossy()),
                        _ => None,
                    };
                    props.push(ObjProp::Method(
                        key,
                        FuncNode {
                            name: fn_name,
                            params,
                            rest,
                            body,
                            lazy,
                            is_arrow: false,
                            is_strict,
                            is_method: true,
                            is_generator: false,
                            is_async: false,
                        },
                    ));
                } else if let PropKey::Ident(name) = key {
                    if (self.in_async || self.in_async_params) && name == "await" {
                        return Err(
                            "SyntaxError: `await` is not allowed as an identifier in an async function"
                                .to_owned(),
                        );
                    }
                    if (self.in_generator || self.in_gen_params) && name == "yield" {
                        return Err(
                            "SyntaxError: `yield` is not allowed as an identifier in a generator"
                                .to_owned(),
                        );
                    }
                    if self.eat(&TokenKind::Assign) {
                        let default = self.parse_assign_expr()?;
                        props.push(ObjProp::CoverInit(name, default));
                    } else {
                        props.push(ObjProp::Prop(
                            PropKey::Ident(name.clone()),
                            Expr::Ident(name),
                        ));
                    }
                } else {
                    return Err("SyntaxError: expected `:` in object literal".to_owned());
                }

                if !self.eat(&TokenKind::Comma) {
                    break;
                }
            }
            self.expect(&TokenKind::RBrace)?;
            Ok(Expr::Object(props))
        })();
        self.allow_in = saved_in;
        res
    }
}

fn expr_to_update_target(expr: Expr) -> Result<AssignTarget, String> {
    match expr {
        Expr::Ident(name) => Ok(AssignTarget::Ident(name)),
        Expr::Member {
            obj,
            prop,
            optional: false,
        } => Ok(AssignTarget::Member { obj, prop }),
        _ => Err("SyntaxError: invalid left-hand side expression in update".to_owned()),
    }
}

fn expr_to_assign_target(expr: Expr) -> Result<AssignTarget, String> {
    match expr {
        Expr::Ident(name) => Ok(AssignTarget::Ident(name)),
        Expr::Member {
            obj,
            prop,
            optional: false,
        } => Ok(AssignTarget::Member { obj, prop }),
        Expr::Array(_) | Expr::Object(_) => Ok(AssignTarget::Pattern(expr_to_pattern(expr)?)),
        _ => Err("SyntaxError: invalid left-hand side in assignment".to_owned()),
    }
}

fn expr_to_pattern(expr: Expr) -> Result<Pattern, String> {
    match expr {
        Expr::Ident(name) => Ok(Pattern::Ident(name)),
        Expr::Member {
            obj,
            prop,
            optional: false,
        } => Ok(Pattern::Member { obj, prop }),
        Expr::Assign {
            op: AssignOp::Assign,
            left: AssignTarget::Ident(name),
            right,
        } => Ok(Pattern::Default {
            pat: Box::new(Pattern::Ident(name)),
            default: right,
        }),
        Expr::Assign {
            op: AssignOp::Assign,
            left: AssignTarget::Member { obj, prop },
            right,
        } => Ok(Pattern::Default {
            pat: Box::new(Pattern::Member { obj, prop }),
            default: right,
        }),
        Expr::Assign {
            op: AssignOp::Assign,
            left: AssignTarget::Pattern(pat),
            right,
        } => Ok(Pattern::Default {
            pat: Box::new(pat),
            default: right,
        }),
        Expr::Array(items) => {
            let mut elems = Vec::new();
            let mut rest = None;
            for (idx, item) in items.iter().enumerate() {
                match item {
                    ArrayElem::Hole => elems.push(None),
                    ArrayElem::Expr(e) => elems.push(Some(expr_to_pattern(e.clone())?)),
                    ArrayElem::Spread(e) => {
                        if idx + 1 != items.len() {
                            return Err("SyntaxError: rest element must be last".to_owned());
                        }
                        rest = Some(Box::new(expr_to_pattern(e.clone())?));
                    }
                }
            }
            Ok(Pattern::Array { elems, rest })
        }
        Expr::Object(items) => {
            let mut props = Vec::new();
            let mut rest = None;
            for (idx, item) in items.iter().enumerate() {
                match item {
                    ObjProp::Prop(key, val) => {
                        props.push((key.clone(), expr_to_pattern(val.clone())?));
                    }
                    ObjProp::CoverInit(name, default) => {
                        props.push((
                            PropKey::Ident(name.clone()),
                            Pattern::Default {
                                pat: Box::new(Pattern::Ident(name.clone())),
                                default: Box::new(default.clone()),
                            },
                        ));
                    }
                    ObjProp::Spread(e) => {
                        if idx + 1 != items.len() {
                            return Err("SyntaxError: rest property must be last".to_owned());
                        }
                        rest = Some(Box::new(expr_to_pattern(e.clone())?));
                    }
                    _ => {
                        return Err(
                            "SyntaxError: invalid property in destructuring pattern".to_owned()
                        );
                    }
                }
            }
            Ok(Pattern::Object { props, rest })
        }
        _ => Err("SyntaxError: invalid destructuring assignment target".to_owned()),
    }
}

fn is_reserved_word(s: &str) -> bool {
    matches!(
        s,
        "break"
            | "case"
            | "catch"
            | "class"
            | "const"
            | "continue"
            | "debugger"
            | "default"
            | "delete"
            | "do"
            | "else"
            | "enum"
            | "export"
            | "extends"
            | "false"
            | "finally"
            | "for"
            | "function"
            | "if"
            | "import"
            | "in"
            | "instanceof"
            | "new"
            | "null"
            | "return"
            | "super"
            | "switch"
            | "this"
            | "throw"
            | "true"
            | "try"
            | "typeof"
            | "var"
            | "void"
            | "while"
            | "with"
    )
}

fn collect_bound_names_pat(pat: &Pattern, out: &mut Vec<String>) {
    match pat {
        Pattern::Ident(n) => out.push(n.clone()),
        Pattern::Member { .. } => {}
        Pattern::Default { pat, .. } => collect_bound_names_pat(pat, out),
        Pattern::Array { elems, rest } => {
            for e in elems.iter().flatten() {
                collect_bound_names_pat(e, out);
            }
            if let Some(r) = rest {
                collect_bound_names_pat(r, out);
            }
        }
        Pattern::Object { props, rest } => {
            for (_, p) in props {
                collect_bound_names_pat(p, out);
            }
            if let Some(r) = rest {
                collect_bound_names_pat(r, out);
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn validate_function_early_errors_with_lex(
    name: Option<&str>,
    params: &[Pattern],
    rest: Option<&Pattern>,
    body: &[Stmt],
    preparsed_lex_names: &[String],
    is_arrow: bool,
    is_strict: bool,
    body_has_use_strict: bool,
) -> Result<(), String> {
    let is_simple = rest.is_none() && params.iter().all(|p| matches!(p, Pattern::Ident(_)));
    if !is_simple && body_has_use_strict {
        return Err(
            "SyntaxError: illegal 'use strict' directive in function with non-simple parameter list"
                .to_owned(),
        );
    }
    if is_strict && matches!(name, Some("eval" | "arguments")) {
        return Err(
            "SyntaxError: unexpected eval or arguments in strict mode function name".to_owned(),
        );
    }
    let mut param_names = Vec::new();
    for p in params {
        collect_bound_names_pat(p, &mut param_names);
    }
    if let Some(r) = rest {
        collect_bound_names_pat(r, &mut param_names);
    }
    if is_strict {
        for n in &param_names {
            if n == "eval" || n == "arguments" {
                return Err(
                    "SyntaxError: unexpected eval or arguments in strict mode parameter".to_owned(),
                );
            }
        }
    }
    if is_arrow || is_strict || !is_simple {
        let mut seen = crate::fxhash::FxHashSet::with_capacity_and_hasher(
            param_names.len(),
            Default::default(),
        );
        for n in &param_names {
            if !seen.insert(n.as_str()) {
                return Err(format!("SyntaxError: duplicate parameter name `{n}`"));
            }
        }
    }
    let mut lex_names = preparsed_lex_names.to_vec();
    for s in body {
        harvest_top_lex_names(s, &mut lex_names);
    }
    if !lex_names.is_empty() {
        let mut seen_lex =
            crate::fxhash::FxHashSet::with_capacity_and_hasher(lex_names.len(), Default::default());
        for ln in &lex_names {
            if !seen_lex.insert(ln.as_str()) {
                return Err(format!(
                    "SyntaxError: Identifier '{ln}' has already been declared"
                ));
            }
            if param_names.iter().any(|p| p == ln) {
                return Err(format!(
                    "SyntaxError: identifier `{ln}` has already been declared"
                ));
            }
        }
    }
    Ok(())
}

fn harvest_top_lex_names(s: &Stmt, out: &mut Vec<String>) {
    match s {
        Stmt::VarDecl {
            kind: VarKind::Let | VarKind::Const,
            decls,
        } => {
            for d in decls {
                collect_bound_names_pat(&d.pat, out);
            }
        }
        Stmt::ClassDecl(c) => {
            if let Some(cn) = &c.name {
                out.push(cn.clone());
            }
        }
        _ => {}
    }
}

fn stmts_contain_bare_arguments(stmts: &[Stmt]) -> bool {
    stmts.iter().any(stmt_contains_bare_arguments)
}

fn stmt_contains_bare_arguments(stmt: &Stmt) -> bool {
    match stmt {
        Stmt::Empty
        | Stmt::Break(_)
        | Stmt::Continue(_)
        | Stmt::ImportDecl { .. }
        | Stmt::ExportAll { .. } => false,
        Stmt::Expr(e) | Stmt::Throw(e) => expr_contains_bare_arguments(e),
        Stmt::Return(e) => e.as_ref().is_some_and(expr_contains_bare_arguments),
        Stmt::Block(ss) => stmts_contain_bare_arguments(ss),
        Stmt::VarDecl { decls, .. } => decls.iter().any(|d| {
            pat_contains_bare_arguments(&d.pat)
                || d.init.as_ref().is_some_and(expr_contains_bare_arguments)
        }),
        Stmt::If { test, cons, alt } => {
            expr_contains_bare_arguments(test)
                || stmt_contains_bare_arguments(cons)
                || alt.as_deref().is_some_and(stmt_contains_bare_arguments)
        }
        Stmt::While { test, body } | Stmt::DoWhile { body, test } => {
            expr_contains_bare_arguments(test) || stmt_contains_bare_arguments(body)
        }
        Stmt::For {
            init,
            test,
            update,
            body,
        } => {
            init.as_deref().is_some_and(|i| match i {
                ForInit::Var(_, ds) => ds.iter().any(|d| {
                    pat_contains_bare_arguments(&d.pat)
                        || d.init.as_ref().is_some_and(expr_contains_bare_arguments)
                }),
                ForInit::Expr(e) => expr_contains_bare_arguments(e),
            }) || test.as_deref().is_some_and(expr_contains_bare_arguments)
                || update.as_deref().is_some_and(expr_contains_bare_arguments)
                || stmt_contains_bare_arguments(body)
        }
        Stmt::ForIn { left, right, body }
        | Stmt::ForOf {
            left, right, body, ..
        } => {
            (match left {
                ForEachLeft::Var(_, p) => pat_contains_bare_arguments(p),
                ForEachLeft::Target(t) => target_contains_bare_arguments(t),
            }) || expr_contains_bare_arguments(right)
                || stmt_contains_bare_arguments(body)
        }
        Stmt::Switch { disc, cases } => {
            expr_contains_bare_arguments(disc)
                || cases.iter().any(|c| {
                    c.test.as_ref().is_some_and(expr_contains_bare_arguments)
                        || stmts_contain_bare_arguments(&c.body)
                })
        }
        Stmt::Labeled { body, .. } => stmt_contains_bare_arguments(body),
        Stmt::Try {
            body,
            catch,
            finally,
        } => {
            stmts_contain_bare_arguments(body)
                || catch.as_ref().is_some_and(|(p, b)| {
                    p.as_ref().is_some_and(pat_contains_bare_arguments)
                        || stmts_contain_bare_arguments(b)
                })
                || finally.as_deref().is_some_and(stmts_contain_bare_arguments)
        }
        // Nested non-arrow function creates its own `arguments` binding.
        Stmt::FuncDecl(_) => false,
        Stmt::ClassDecl(c) => class_contains_bare_arguments(c),
        Stmt::ExportNamed { decl, .. } => decl.as_deref().is_some_and(stmt_contains_bare_arguments),
        Stmt::ExportDefault(k) => match k.as_ref() {
            ExportDefaultKind::Func(_) => false,
            ExportDefaultKind::Class(c) => class_contains_bare_arguments(c),
            ExportDefaultKind::Expr(e) => expr_contains_bare_arguments(e),
        },
    }
}

fn class_contains_bare_arguments(c: &ClassNode) -> bool {
    if c.super_class
        .as_deref()
        .is_some_and(expr_contains_bare_arguments)
    {
        return true;
    }
    for el in &c.elems {
        match el {
            ClassElem::Method { key, .. } => {
                if let PropKey::Computed(e) = key
                    && expr_contains_bare_arguments(e)
                {
                    return true;
                }
            }
            ClassElem::Field { key, .. } => {
                if let PropKey::Computed(e) = key
                    && expr_contains_bare_arguments(e)
                {
                    return true;
                }
            }
            ClassElem::StaticBlock(_) => {}
        }
    }
    false
}

fn pat_contains_bare_arguments(p: &Pattern) -> bool {
    match p {
        Pattern::Ident(_) => false,
        Pattern::Member { obj, prop } => {
            expr_contains_bare_arguments(obj)
                || matches!(prop, MemberProp::Computed(e) if expr_contains_bare_arguments(e))
        }
        Pattern::Array { elems, rest } => {
            elems.iter().flatten().any(pat_contains_bare_arguments)
                || rest.as_deref().is_some_and(pat_contains_bare_arguments)
        }
        Pattern::Object { props, rest } => {
            props.iter().any(|(k, v)| {
                matches!(k, PropKey::Computed(e) if expr_contains_bare_arguments(e))
                    || pat_contains_bare_arguments(v)
            }) || rest.as_deref().is_some_and(pat_contains_bare_arguments)
        }
        Pattern::Default { pat, default } => {
            pat_contains_bare_arguments(pat) || expr_contains_bare_arguments(default)
        }
    }
}

fn target_contains_bare_arguments(t: &AssignTarget) -> bool {
    match t {
        AssignTarget::Ident(n) => n == "arguments",
        AssignTarget::Member { obj, prop } => {
            expr_contains_bare_arguments(obj)
                || matches!(prop, MemberProp::Computed(e) if expr_contains_bare_arguments(e))
        }
        AssignTarget::Pattern(p) => pat_contains_bare_arguments(p),
    }
}

fn expr_contains_bare_arguments(e: &Expr) -> bool {
    match e {
        Expr::Ident(n) => n == "arguments",
        Expr::Null
        | Expr::Bool(_)
        | Expr::Number(_)
        | Expr::BigInt(_)
        | Expr::Str(_)
        | Expr::RegExp { .. }
        | Expr::This
        | Expr::NewTarget
        | Expr::ImportMeta
        | Expr::Function(_) => false,
        Expr::Arrow(f) => {
            f.params.iter().any(pat_contains_bare_arguments)
                || f.rest.as_deref().is_some_and(pat_contains_bare_arguments)
                || stmts_contain_bare_arguments(&f.body)
        }
        Expr::Class(c) => class_contains_bare_arguments(c),
        Expr::DynamicImport(a) | Expr::Unary(_, a) | Expr::Await(a) => {
            expr_contains_bare_arguments(a)
        }
        Expr::PrivateIn { rhs, .. } => expr_contains_bare_arguments(rhs),
        Expr::Yield { arg, .. } => arg.as_deref().is_some_and(expr_contains_bare_arguments),
        Expr::Update { target, .. } => target_contains_bare_arguments(target),
        Expr::Binary(_, a, b) | Expr::Logical(_, a, b) => {
            expr_contains_bare_arguments(a) || expr_contains_bare_arguments(b)
        }
        Expr::Assign { left, right, .. } => {
            target_contains_bare_arguments(left) || expr_contains_bare_arguments(right)
        }
        Expr::Conditional { test, cons, alt } => {
            expr_contains_bare_arguments(test)
                || expr_contains_bare_arguments(cons)
                || expr_contains_bare_arguments(alt)
        }
        Expr::Sequence(es) => es.iter().any(expr_contains_bare_arguments),
        Expr::Array(es) => es.iter().any(|item| match item {
            ArrayElem::Expr(x) | ArrayElem::Spread(x) => expr_contains_bare_arguments(x),
            ArrayElem::Hole => false,
        }),
        Expr::Object(ps) => ps.iter().any(|p| match p {
            ObjProp::Prop(k, v) => {
                matches!(k, PropKey::Computed(x) if expr_contains_bare_arguments(x))
                    || expr_contains_bare_arguments(v)
            }
            ObjProp::Method(k, _) | ObjProp::Getter(k, _) | ObjProp::Setter(k, _) => {
                matches!(k, PropKey::Computed(x) if expr_contains_bare_arguments(x))
            }
            ObjProp::Spread(v) | ObjProp::CoverInit(_, v) => expr_contains_bare_arguments(v),
        }),
        Expr::Template { exprs, .. } => exprs.iter().any(expr_contains_bare_arguments),
        Expr::TaggedTemplate { tag, exprs, .. } => {
            expr_contains_bare_arguments(tag) || exprs.iter().any(expr_contains_bare_arguments)
        }
        Expr::Member { obj, prop, .. } => {
            expr_contains_bare_arguments(obj)
                || matches!(prop, MemberProp::Computed(x) if expr_contains_bare_arguments(x))
        }
        Expr::Call { callee, args, .. } | Expr::New { callee, args } => {
            expr_contains_bare_arguments(callee)
                || args.iter().any(|a| match a {
                    CallArg::Expr(x) | CallArg::Spread(x) => expr_contains_bare_arguments(x),
                })
        }
        Expr::SuperCall(args) => args.iter().any(|a| match a {
            CallArg::Expr(x) | CallArg::Spread(x) => expr_contains_bare_arguments(x),
        }),
        Expr::SuperMember(p) => {
            matches!(p, MemberProp::Computed(x) if expr_contains_bare_arguments(x))
        }
    }
}

fn validate_stmts_private_names(stmts: &[Stmt], scopes: &[Vec<String>]) -> Result<(), String> {
    for s in stmts {
        validate_stmt_private_names(s, scopes)?;
    }
    Ok(())
}

fn validate_stmt_private_names(stmt: &Stmt, scopes: &[Vec<String>]) -> Result<(), String> {
    match stmt {
        Stmt::Empty
        | Stmt::Break(_)
        | Stmt::Continue(_)
        | Stmt::ImportDecl { .. }
        | Stmt::ExportAll { .. } => Ok(()),
        Stmt::Expr(e) | Stmt::Throw(e) => validate_expr_private_names(e, scopes),
        Stmt::Return(e) => {
            if let Some(x) = e {
                validate_expr_private_names(x, scopes)?;
            }
            Ok(())
        }
        Stmt::Block(ss) => validate_stmts_private_names(ss, scopes),
        Stmt::VarDecl { decls, .. } => {
            for d in decls {
                validate_pat_private_names(&d.pat, scopes)?;
                if let Some(init) = &d.init {
                    validate_expr_private_names(init, scopes)?;
                }
            }
            Ok(())
        }
        Stmt::If { test, cons, alt } => {
            validate_expr_private_names(test, scopes)?;
            validate_stmt_private_names(cons, scopes)?;
            if let Some(a) = alt {
                validate_stmt_private_names(a, scopes)?;
            }
            Ok(())
        }
        Stmt::While { test, body } | Stmt::DoWhile { body, test } => {
            validate_expr_private_names(test, scopes)?;
            validate_stmt_private_names(body, scopes)
        }
        Stmt::For {
            init,
            test,
            update,
            body,
        } => {
            if let Some(i) = init {
                match i.as_ref() {
                    ForInit::Var(_, ds) => {
                        for d in ds {
                            validate_pat_private_names(&d.pat, scopes)?;
                            if let Some(x) = &d.init {
                                validate_expr_private_names(x, scopes)?;
                            }
                        }
                    }
                    ForInit::Expr(e) => validate_expr_private_names(e, scopes)?,
                }
            }
            if let Some(t) = test {
                validate_expr_private_names(t, scopes)?;
            }
            if let Some(u) = update {
                validate_expr_private_names(u, scopes)?;
            }
            validate_stmt_private_names(body, scopes)
        }
        Stmt::ForIn { left, right, body }
        | Stmt::ForOf {
            left, right, body, ..
        } => {
            match left {
                ForEachLeft::Var(_, p) => validate_pat_private_names(p, scopes)?,
                ForEachLeft::Target(t) => validate_target_private_names(t, scopes)?,
            }
            validate_expr_private_names(right, scopes)?;
            validate_stmt_private_names(body, scopes)
        }
        Stmt::Switch { disc, cases } => {
            validate_expr_private_names(disc, scopes)?;
            for c in cases {
                if let Some(t) = &c.test {
                    validate_expr_private_names(t, scopes)?;
                }
                validate_stmts_private_names(&c.body, scopes)?;
            }
            Ok(())
        }
        Stmt::Labeled { body, .. } => validate_stmt_private_names(body, scopes),
        Stmt::Try {
            body,
            catch,
            finally,
        } => {
            validate_stmts_private_names(body, scopes)?;
            if let Some((p, b)) = catch {
                if let Some(pat) = p {
                    validate_pat_private_names(pat, scopes)?;
                }
                validate_stmts_private_names(b, scopes)?;
            }
            if let Some(f) = finally {
                validate_stmts_private_names(f, scopes)?;
            }
            Ok(())
        }
        Stmt::FuncDecl(f) => validate_func_private_names(f, scopes),
        Stmt::ClassDecl(c) => validate_class_private_names(c, scopes),
        Stmt::ExportNamed { decl, .. } => {
            if let Some(d) = decl {
                validate_stmt_private_names(d, scopes)?;
            }
            Ok(())
        }
        Stmt::ExportDefault(k) => match k.as_ref() {
            ExportDefaultKind::Func(f) => validate_func_private_names(f, scopes),
            ExportDefaultKind::Class(c) => validate_class_private_names(c, scopes),
            ExportDefaultKind::Expr(e) => validate_expr_private_names(e, scopes),
        },
    }
}

fn validate_func_private_names(f: &FuncNode, scopes: &[Vec<String>]) -> Result<(), String> {
    for p in &f.params {
        validate_pat_private_names(p, scopes)?;
    }
    if let Some(r) = &f.rest {
        validate_pat_private_names(r, scopes)?;
    }
    if let Some(lazy) = &f.lazy {
        for name in &lazy.private_refs {
            check_private_name_in_scope(name, scopes)?;
        }
        return Ok(());
    }
    validate_stmts_private_names(&f.body, scopes)
}

fn validate_class_private_names(c: &ClassNode, scopes: &[Vec<String>]) -> Result<(), String> {
    if let Some(sup) = &c.super_class {
        validate_expr_private_names(sup, scopes)?;
    }
    let mut own = Vec::new();
    for el in &c.elems {
        match el {
            ClassElem::Method {
                key: PropKey::Private(n),
                ..
            }
            | ClassElem::Field {
                key: PropKey::Private(n),
                ..
            } if !own.contains(n) => {
                own.push(n.clone());
            }
            _ => {}
        }
    }
    let mut next_scopes = scopes.to_vec();
    next_scopes.push(own);
    if let Some(ctor) = &c.constructor {
        validate_func_private_names(ctor, &next_scopes)?;
    }
    for el in &c.elems {
        match el {
            ClassElem::Method { key, func, .. } => {
                if let PropKey::Computed(e) = key {
                    validate_expr_private_names(e, &next_scopes)?;
                }
                validate_func_private_names(func, &next_scopes)?;
            }
            ClassElem::Field { key, init, .. } => {
                if let PropKey::Computed(e) = key {
                    validate_expr_private_names(e, &next_scopes)?;
                }
                if let Some(i) = init {
                    validate_expr_private_names(i, &next_scopes)?;
                }
            }
            ClassElem::StaticBlock(ss) => validate_stmts_private_names(ss, &next_scopes)?,
        }
    }
    Ok(())
}

fn check_private_name_in_scope(name: &str, scopes: &[Vec<String>]) -> Result<(), String> {
    if scopes.iter().rev().any(|s| s.iter().any(|n| n == name)) {
        Ok(())
    } else {
        Err(format!(
            "SyntaxError: Private field `{name}` must be declared in an enclosing class"
        ))
    }
}

fn validate_pat_private_names(p: &Pattern, scopes: &[Vec<String>]) -> Result<(), String> {
    match p {
        Pattern::Ident(_) => Ok(()),
        Pattern::Member { obj, prop } => {
            validate_expr_private_names(obj, scopes)?;
            match prop {
                MemberProp::Computed(e) => validate_expr_private_names(e, scopes),
                MemberProp::Private(name) => {
                    if !scopes.iter().any(|s| s.iter().any(|n| n == name)) {
                        return Err(format!(
                            "SyntaxError: private field '#{name}' must be declared in an enclosing class"
                        ));
                    }
                    Ok(())
                }
                MemberProp::Named(_) => Ok(()),
            }
        }
        Pattern::Array { elems, rest } => {
            for e in elems.iter().flatten() {
                validate_pat_private_names(e, scopes)?;
            }
            if let Some(r) = rest {
                validate_pat_private_names(r, scopes)?;
            }
            Ok(())
        }
        Pattern::Object { props, rest } => {
            for (k, v) in props {
                if let PropKey::Computed(e) = k {
                    validate_expr_private_names(e, scopes)?;
                }
                validate_pat_private_names(v, scopes)?;
            }
            if let Some(r) = rest {
                validate_pat_private_names(r, scopes)?;
            }
            Ok(())
        }
        Pattern::Default { pat, default } => {
            validate_pat_private_names(pat, scopes)?;
            validate_expr_private_names(default, scopes)
        }
    }
}

fn validate_target_private_names(t: &AssignTarget, scopes: &[Vec<String>]) -> Result<(), String> {
    match t {
        AssignTarget::Ident(_) => Ok(()),
        AssignTarget::Member { obj, prop } => {
            validate_expr_private_names(obj, scopes)?;
            match prop {
                MemberProp::Named(_) => Ok(()),
                MemberProp::Computed(e) => validate_expr_private_names(e, scopes),
                MemberProp::Private(name) => check_private_name_in_scope(name, scopes),
            }
        }
        AssignTarget::Pattern(p) => validate_pat_private_names(p, scopes),
    }
}

fn validate_expr_private_names(e: &Expr, scopes: &[Vec<String>]) -> Result<(), String> {
    match e {
        Expr::Null
        | Expr::Bool(_)
        | Expr::Number(_)
        | Expr::BigInt(_)
        | Expr::Str(_)
        | Expr::RegExp { .. }
        | Expr::This
        | Expr::NewTarget
        | Expr::ImportMeta
        | Expr::Ident(_) => Ok(()),
        Expr::Function(f) | Expr::Arrow(f) => validate_func_private_names(f, scopes),
        Expr::Class(c) => validate_class_private_names(c, scopes),
        Expr::DynamicImport(a) | Expr::Unary(_, a) | Expr::Await(a) => {
            validate_expr_private_names(a, scopes)
        }
        Expr::PrivateIn { name, rhs } => {
            check_private_name_in_scope(name, scopes)?;
            validate_expr_private_names(rhs, scopes)
        }
        Expr::Yield { arg, .. } => {
            if let Some(a) = arg {
                validate_expr_private_names(a, scopes)?;
            }
            Ok(())
        }
        Expr::Update { target, .. } => validate_target_private_names(target, scopes),
        Expr::Binary(_, a, b) | Expr::Logical(_, a, b) => {
            validate_expr_private_names(a, scopes)?;
            validate_expr_private_names(b, scopes)
        }
        Expr::Assign { left, right, .. } => {
            validate_target_private_names(left, scopes)?;
            validate_expr_private_names(right, scopes)
        }
        Expr::Conditional { test, cons, alt } => {
            validate_expr_private_names(test, scopes)?;
            validate_expr_private_names(cons, scopes)?;
            validate_expr_private_names(alt, scopes)
        }
        Expr::Sequence(es) => {
            for x in es {
                validate_expr_private_names(x, scopes)?;
            }
            Ok(())
        }
        Expr::Array(es) => {
            for item in es {
                if let ArrayElem::Expr(x) | ArrayElem::Spread(x) = item {
                    validate_expr_private_names(x, scopes)?;
                }
            }
            Ok(())
        }
        Expr::Object(ps) => {
            for p in ps {
                match p {
                    ObjProp::Prop(k, v) => {
                        if let PropKey::Computed(x) = k {
                            validate_expr_private_names(x, scopes)?;
                        }
                        validate_expr_private_names(v, scopes)?;
                    }
                    ObjProp::Method(k, f) | ObjProp::Getter(k, f) | ObjProp::Setter(k, f) => {
                        if let PropKey::Computed(x) = k {
                            validate_expr_private_names(x, scopes)?;
                        }
                        validate_func_private_names(f, scopes)?;
                    }
                    ObjProp::Spread(v) | ObjProp::CoverInit(_, v) => {
                        validate_expr_private_names(v, scopes)?;
                    }
                }
            }
            Ok(())
        }
        Expr::Template { exprs, .. } => {
            for x in exprs {
                validate_expr_private_names(x, scopes)?;
            }
            Ok(())
        }
        Expr::TaggedTemplate { tag, exprs, .. } => {
            validate_expr_private_names(tag, scopes)?;
            for x in exprs {
                validate_expr_private_names(x, scopes)?;
            }
            Ok(())
        }
        Expr::Member { obj, prop, .. } => {
            validate_expr_private_names(obj, scopes)?;
            match prop {
                MemberProp::Named(_) => Ok(()),
                MemberProp::Computed(x) => validate_expr_private_names(x, scopes),
                MemberProp::Private(name) => check_private_name_in_scope(name, scopes),
            }
        }
        Expr::Call { callee, args, .. } | Expr::New { callee, args } => {
            validate_expr_private_names(callee, scopes)?;
            for a in args {
                match a {
                    CallArg::Expr(x) | CallArg::Spread(x) => {
                        validate_expr_private_names(x, scopes)?;
                    }
                }
            }
            Ok(())
        }
        Expr::SuperCall(args) => {
            for a in args {
                match a {
                    CallArg::Expr(x) | CallArg::Spread(x) => {
                        validate_expr_private_names(x, scopes)?;
                    }
                }
            }
            Ok(())
        }
        Expr::SuperMember(p) => match p {
            MemberProp::Computed(x) => validate_expr_private_names(x, scopes),
            MemberProp::Named(_) => Ok(()),
            MemberProp::Private(name) => Err(format!(
                "SyntaxError: Private field `{name}` cannot be accessed on `super`"
            )),
        },
    }
}

fn harvest_stmt_preparse(
    stmt: &Stmt,
    track_arrow_this: bool,
    acc: &mut PreParseAccum,
) -> Result<(), String> {
    match stmt {
        Stmt::Empty | Stmt::Break(_) | Stmt::Continue(_) | Stmt::ImportDecl { .. } => Ok(()),
        Stmt::Expr(e) | Stmt::Throw(e) => harvest_expr_preparse(e, track_arrow_this, acc),
        Stmt::Return(e) => {
            if let Some(e) = e {
                harvest_expr_preparse(e, track_arrow_this, acc)?;
            }
            Ok(())
        }
        Stmt::Block(list) => {
            for s in list {
                harvest_stmt_preparse(s, track_arrow_this, acc)?;
            }
            Ok(())
        }
        Stmt::VarDecl { decls, .. } => {
            for d in decls {
                harvest_pat_preparse(&d.pat, track_arrow_this, acc)?;
                if let Some(e) = &d.init {
                    harvest_expr_preparse(e, track_arrow_this, acc)?;
                }
            }
            Ok(())
        }
        Stmt::If { test, cons, alt } => {
            harvest_expr_preparse(test, track_arrow_this, acc)?;
            harvest_stmt_preparse(cons, track_arrow_this, acc)?;
            if let Some(a) = alt {
                harvest_stmt_preparse(a, track_arrow_this, acc)?;
            }
            Ok(())
        }
        Stmt::While { test, body } | Stmt::DoWhile { body, test } => {
            harvest_expr_preparse(test, track_arrow_this, acc)?;
            harvest_stmt_preparse(body, track_arrow_this, acc)
        }
        Stmt::For {
            init,
            test,
            update,
            body,
        } => {
            if let Some(init) = init {
                match init.as_ref() {
                    ForInit::Var(_, decls) => {
                        for d in decls {
                            harvest_pat_preparse(&d.pat, track_arrow_this, acc)?;
                            if let Some(e) = &d.init {
                                harvest_expr_preparse(e, track_arrow_this, acc)?;
                            }
                        }
                    }
                    ForInit::Expr(e) => harvest_expr_preparse(e, track_arrow_this, acc)?,
                }
            }
            if let Some(t) = test {
                harvest_expr_preparse(t, track_arrow_this, acc)?;
            }
            if let Some(u) = update {
                harvest_expr_preparse(u, track_arrow_this, acc)?;
            }
            harvest_stmt_preparse(body, track_arrow_this, acc)
        }
        Stmt::ForIn { left, right, body }
        | Stmt::ForOf {
            left, right, body, ..
        } => {
            match left {
                ForEachLeft::Var(_, pat) => harvest_pat_preparse(pat, track_arrow_this, acc)?,
                ForEachLeft::Target(t) => harvest_target_preparse(t, track_arrow_this, acc)?,
            }
            harvest_expr_preparse(right, track_arrow_this, acc)?;
            harvest_stmt_preparse(body, track_arrow_this, acc)
        }
        Stmt::Switch { disc, cases } => {
            harvest_expr_preparse(disc, track_arrow_this, acc)?;
            for c in cases {
                if let Some(t) = &c.test {
                    harvest_expr_preparse(t, track_arrow_this, acc)?;
                }
                for s in &c.body {
                    harvest_stmt_preparse(s, track_arrow_this, acc)?;
                }
            }
            Ok(())
        }
        Stmt::Try {
            body,
            catch,
            finally,
        } => {
            for s in body {
                harvest_stmt_preparse(s, track_arrow_this, acc)?;
            }
            if let Some((catch_param, catch_body)) = catch {
                if let Some(p) = catch_param {
                    harvest_pat_preparse(p, track_arrow_this, acc)?;
                }
                for s in catch_body {
                    harvest_stmt_preparse(s, track_arrow_this, acc)?;
                }
            }
            if let Some(fb) = finally {
                for s in fb {
                    harvest_stmt_preparse(s, track_arrow_this, acc)?;
                }
            }
            Ok(())
        }
        Stmt::Labeled { body, .. } => harvest_stmt_preparse(body, track_arrow_this, acc),
        Stmt::FuncDecl(f) => harvest_func_preparse(f, track_arrow_this, acc),
        Stmt::ClassDecl(c) => harvest_class_preparse(c, track_arrow_this, acc),
        Stmt::ExportNamed { decl, .. } => {
            if let Some(d) = decl {
                harvest_stmt_preparse(d, track_arrow_this, acc)?;
            }
            Ok(())
        }
        Stmt::ExportDefault(kind) => match kind.as_ref() {
            ExportDefaultKind::Func(f) => harvest_func_preparse(f, track_arrow_this, acc),
            ExportDefaultKind::Class(c) => harvest_class_preparse(c, track_arrow_this, acc),
            ExportDefaultKind::Expr(e) => harvest_expr_preparse(e, track_arrow_this, acc),
        },
        Stmt::ExportAll { .. } => Ok(()),
    }
}

fn harvest_func_preparse(
    f: &FuncNode,
    outer_arrow_this: bool,
    acc: &mut PreParseAccum,
) -> Result<(), String> {
    let inner_arrow_this = f.is_arrow && outer_arrow_this;
    for p in &f.params {
        harvest_pat_preparse(p, inner_arrow_this, acc)?;
    }
    if let Some(r) = &f.rest {
        harvest_pat_preparse(r, inner_arrow_this, acc)?;
    }
    if let Some(lazy) = &f.lazy {
        for n in &lazy.free_idents {
            acc.free_idents.insert(n.clone());
        }
        for p in &lazy.private_refs {
            acc.private_refs.insert(p.clone());
        }
        if lazy.has_direct_eval {
            acc.has_direct_eval = true;
        }
        if inner_arrow_this && lazy.arrow_uses_this {
            acc.arrow_uses_this = true;
        }
        if f.is_arrow && lazy.uses_arguments {
            acc.uses_arguments = true;
        }
    } else {
        let mut sub = PreParseAccum::default();
        for s in &f.body {
            harvest_stmt_preparse(s, inner_arrow_this, &mut sub)?;
        }
        acc.free_idents.extend(sub.free_idents);
        acc.private_refs.extend(sub.private_refs);
        if sub.has_direct_eval {
            acc.has_direct_eval = true;
        }
        if inner_arrow_this && sub.arrow_uses_this {
            acc.arrow_uses_this = true;
        }
        if f.is_arrow && sub.uses_arguments {
            acc.uses_arguments = true;
        }
    }
    Ok(())
}

fn harvest_class_preparse(
    c: &ClassNode,
    track_arrow_this: bool,
    acc: &mut PreParseAccum,
) -> Result<(), String> {
    if let Some(sup) = &c.super_class {
        harvest_expr_preparse(sup, track_arrow_this, acc)?;
    }
    let mut own_privs: FxHashSet<String> = FxHashSet::default();
    for el in &c.elems {
        match el {
            ClassElem::Method {
                key: PropKey::Private(n),
                ..
            }
            | ClassElem::Field {
                key: PropKey::Private(n),
                ..
            } => {
                own_privs.insert(n.clone());
            }
            _ => {}
        }
    }
    let mut sub = PreParseAccum::default();
    if let Some(ctor) = &c.constructor {
        harvest_func_preparse(ctor, false, &mut sub)?;
    }
    for el in &c.elems {
        match el {
            ClassElem::Method { key, func, .. } => {
                if let PropKey::Computed(e) = key {
                    harvest_expr_preparse(e, track_arrow_this, &mut sub)?;
                }
                harvest_func_preparse(func, false, &mut sub)?;
            }
            ClassElem::Field { key, init, .. } => {
                if let PropKey::Computed(e) = key {
                    harvest_expr_preparse(e, track_arrow_this, &mut sub)?;
                }
                if let Some(i) = init {
                    harvest_expr_preparse(i, false, &mut sub)?;
                }
            }
            ClassElem::StaticBlock(ss) => {
                for s in ss {
                    harvest_stmt_preparse(s, false, &mut sub)?;
                }
            }
        }
    }
    acc.free_idents.extend(sub.free_idents);
    for p in sub.private_refs {
        if !own_privs.contains(&p) {
            acc.private_refs.insert(p);
        }
    }
    if sub.has_direct_eval {
        acc.has_direct_eval = true;
    }
    if track_arrow_this && sub.arrow_uses_this {
        acc.arrow_uses_this = true;
    }
    Ok(())
}

fn harvest_pat_preparse(
    p: &Pattern,
    track_arrow_this: bool,
    acc: &mut PreParseAccum,
) -> Result<(), String> {
    match p {
        Pattern::Ident(n) => {
            acc.free_idents.insert(n.clone());
            Ok(())
        }
        Pattern::Member { obj, prop } => {
            harvest_expr_preparse(obj, track_arrow_this, acc)?;
            match prop {
                MemberProp::Computed(e) => harvest_expr_preparse(e, track_arrow_this, acc),
                MemberProp::Private(name) => {
                    acc.private_refs.insert(name.clone());
                    Ok(())
                }
                MemberProp::Named(_) => Ok(()),
            }
        }
        Pattern::Array { elems, rest } => {
            for e in elems.iter().flatten() {
                harvest_pat_preparse(e, track_arrow_this, acc)?;
            }
            if let Some(r) = rest {
                harvest_pat_preparse(r, track_arrow_this, acc)?;
            }
            Ok(())
        }
        Pattern::Object { props, rest } => {
            for (k, v) in props {
                if let PropKey::Computed(e) = k {
                    harvest_expr_preparse(e, track_arrow_this, acc)?;
                }
                harvest_pat_preparse(v, track_arrow_this, acc)?;
            }
            if let Some(r) = rest {
                harvest_pat_preparse(r, track_arrow_this, acc)?;
            }
            Ok(())
        }
        Pattern::Default { pat, default } => {
            harvest_pat_preparse(pat, track_arrow_this, acc)?;
            harvest_expr_preparse(default, track_arrow_this, acc)
        }
    }
}

fn harvest_target_preparse(
    t: &AssignTarget,
    track_arrow_this: bool,
    acc: &mut PreParseAccum,
) -> Result<(), String> {
    match t {
        AssignTarget::Ident(n) => {
            acc.free_idents.insert(n.clone());
            Ok(())
        }
        AssignTarget::Member { obj, prop } => {
            harvest_expr_preparse(obj, track_arrow_this, acc)?;
            match prop {
                MemberProp::Computed(e) => harvest_expr_preparse(e, track_arrow_this, acc),
                MemberProp::Private(name) => {
                    acc.private_refs.insert(name.clone());
                    Ok(())
                }
                MemberProp::Named(_) => Ok(()),
            }
        }
        AssignTarget::Pattern(p) => harvest_pat_preparse(p, track_arrow_this, acc),
    }
}

fn harvest_expr_preparse(
    e: &Expr,
    track_arrow_this: bool,
    acc: &mut PreParseAccum,
) -> Result<(), String> {
    match e {
        Expr::Null
        | Expr::Bool(_)
        | Expr::Number(_)
        | Expr::BigInt(_)
        | Expr::Str(_)
        | Expr::RegExp { .. }
        | Expr::NewTarget
        | Expr::ImportMeta => Ok(()),
        Expr::This => {
            if track_arrow_this {
                acc.arrow_uses_this = true;
            }
            Ok(())
        }
        Expr::Ident(n) => {
            if n == "arguments" {
                acc.uses_arguments = true;
            }
            acc.free_idents.insert(n.clone());
            Ok(())
        }
        Expr::Function(f) | Expr::Arrow(f) => harvest_func_preparse(f, track_arrow_this, acc),
        Expr::Class(c) => harvest_class_preparse(c, track_arrow_this, acc),
        Expr::DynamicImport(a) | Expr::Unary(_, a) | Expr::Await(a) => {
            harvest_expr_preparse(a, track_arrow_this, acc)
        }
        Expr::PrivateIn { name, rhs } => {
            acc.private_refs.insert(name.clone());
            harvest_expr_preparse(rhs, track_arrow_this, acc)
        }
        Expr::Yield { arg, .. } => {
            if let Some(a) = arg {
                harvest_expr_preparse(a, track_arrow_this, acc)?;
            }
            Ok(())
        }
        Expr::Update { target, .. } => harvest_target_preparse(target, track_arrow_this, acc),
        Expr::Binary(_, a, b) | Expr::Logical(_, a, b) => {
            harvest_expr_preparse(a, track_arrow_this, acc)?;
            harvest_expr_preparse(b, track_arrow_this, acc)
        }
        Expr::Assign { left, right, .. } => {
            harvest_target_preparse(left, track_arrow_this, acc)?;
            harvest_expr_preparse(right, track_arrow_this, acc)
        }
        Expr::Conditional { test, cons, alt } => {
            harvest_expr_preparse(test, track_arrow_this, acc)?;
            harvest_expr_preparse(cons, track_arrow_this, acc)?;
            harvest_expr_preparse(alt, track_arrow_this, acc)
        }
        Expr::Sequence(es) => {
            for x in es {
                harvest_expr_preparse(x, track_arrow_this, acc)?;
            }
            Ok(())
        }
        Expr::Array(elems) => {
            for el in elems {
                match el {
                    ArrayElem::Hole => {}
                    ArrayElem::Expr(x) | ArrayElem::Spread(x) => {
                        harvest_expr_preparse(x, track_arrow_this, acc)?;
                    }
                }
            }
            Ok(())
        }
        Expr::Object(props) => {
            for p in props {
                match p {
                    ObjProp::Prop(k, v) => {
                        if let PropKey::Computed(x) = k {
                            harvest_expr_preparse(x, track_arrow_this, acc)?;
                        }
                        harvest_expr_preparse(v, track_arrow_this, acc)?;
                    }
                    ObjProp::Method(k, f) | ObjProp::Getter(k, f) | ObjProp::Setter(k, f) => {
                        if let PropKey::Computed(x) = k {
                            harvest_expr_preparse(x, track_arrow_this, acc)?;
                        }
                        harvest_func_preparse(f, false, acc)?;
                    }
                    ObjProp::Spread(x) => harvest_expr_preparse(x, track_arrow_this, acc)?,
                    ObjProp::CoverInit(_, _) => {
                        return Err(
                            "SyntaxError: invalid shorthand property initializer".to_owned()
                        );
                    }
                }
            }
            Ok(())
        }
        Expr::Template { exprs, .. } => {
            for x in exprs {
                harvest_expr_preparse(x, track_arrow_this, acc)?;
            }
            Ok(())
        }
        Expr::TaggedTemplate { tag, exprs, .. } => {
            harvest_expr_preparse(tag, track_arrow_this, acc)?;
            for x in exprs {
                harvest_expr_preparse(x, track_arrow_this, acc)?;
            }
            Ok(())
        }
        Expr::Member { obj, prop, .. } => {
            harvest_expr_preparse(obj, track_arrow_this, acc)?;
            match prop {
                MemberProp::Computed(x) => harvest_expr_preparse(x, track_arrow_this, acc),
                MemberProp::Private(name) => {
                    acc.private_refs.insert(name.clone());
                    Ok(())
                }
                MemberProp::Named(_) => Ok(()),
            }
        }
        Expr::Call {
            callee,
            args,
            optional,
        } => {
            if !optional && matches!(callee.as_ref(), Expr::Ident(n) if n == "eval") {
                acc.has_direct_eval = true;
            }
            harvest_expr_preparse(callee, track_arrow_this, acc)?;
            for a in args {
                match a {
                    CallArg::Expr(x) | CallArg::Spread(x) => {
                        harvest_expr_preparse(x, track_arrow_this, acc)?;
                    }
                }
            }
            Ok(())
        }
        Expr::New { callee, args } => {
            harvest_expr_preparse(callee, track_arrow_this, acc)?;
            for a in args {
                match a {
                    CallArg::Expr(x) | CallArg::Spread(x) => {
                        harvest_expr_preparse(x, track_arrow_this, acc)?;
                    }
                }
            }
            Ok(())
        }
        Expr::SuperCall(args) => {
            for a in args {
                match a {
                    CallArg::Expr(x) | CallArg::Spread(x) => {
                        harvest_expr_preparse(x, track_arrow_this, acc)?;
                    }
                }
            }
            Ok(())
        }
        Expr::SuperMember(p) => {
            if let MemberProp::Computed(x) = p {
                harvest_expr_preparse(x, track_arrow_this, acc)?;
            }
            Ok(())
        }
    }
}

#[cfg(test)]
mod preparse_tests {
    use super::*;

    #[test]
    fn preparse_defers_cold_bodies_keeps_iifes_eager_and_delazifies_cleanly() {
        let src = r#"
            const seed = 42;
            (() => {
                function coldA(x, y = 1) {
                    const z = x + y + seed;
                    function nested(k) { return k + z; }
                    return nested(3);
                }
                const coldArrow = (a) => { return a + seed; };
                const eagerTinyArrow = x => x + 1;
                return coldA(1) + coldArrow(2) + eagerTinyArrow(3);
            })();
        "#;
        let prog = parse_program_with_lazy(src, false, LazyParseConfig::FORCE_ALL).unwrap();
        // Top-level IIFE must be eager!
        let Stmt::Expr(Expr::Call { callee, .. }) = &prog.body[1] else {
            panic!("expected IIFE call");
        };
        let Expr::Arrow(iife) = callee.as_ref() else {
            panic!("expected arrow IIFE");
        };
        assert!(iife.lazy.is_none(), "parenthesized IIFE must stay eager");
        assert!(!iife.body.is_empty());

        // Inside the IIFE, `coldA` must be lazily pre-parsed with empty body!
        let Stmt::FuncDecl(cold_a) = &iife.body[0] else {
            panic!("expected FuncDecl coldA");
        };
        let lazy = cold_a
            .lazy
            .as_ref()
            .expect("coldA must be lazily pre-parsed");
        assert!(cold_a.body.is_empty());
        assert!(lazy.free_idents.iter().any(|n| n == "seed"));
        assert!(!lazy.has_direct_eval);

        // Delazify `coldA` from the original source slice; nested `nested` stays lazy!
        let ctx = LazyFuncContext {
            name: cold_a.name.clone(),
            is_arrow: cold_a.is_arrow,
            is_method: cold_a.is_method,
            is_generator: cold_a.is_generator,
            is_async: cold_a.is_async,
            parent_strict: lazy.parent_strict,
            is_module: lazy.is_module,
            in_method: lazy.in_method,
            in_derived_ctor: lazy.in_derived_ctor,
            allow_new_target: lazy.allow_new_target,
        };
        let delazified = parse_lazy_func_slice(
            src,
            lazy.params_start,
            lazy.body_start,
            lazy.body_end,
            &ctx,
            LazyParseConfig::FORCE_ALL,
        )
        .unwrap();
        assert!(delazified.lazy.is_none());
        assert_eq!(delazified.body.len(), 3);
        let Stmt::FuncDecl(nested) = &delazified.body[1] else {
            panic!("expected nested FuncDecl");
        };
        let nested_lazy = nested
            .lazy
            .as_ref()
            .expect("nested fn stays recursively lazy");
        // Verify root-relative byte offsets for nested lazy function!
        let nested_slice = &src[nested_lazy.body_start as usize..nested_lazy.body_end as usize];
        assert!(nested_slice.starts_with('{') && nested_slice.ends_with('}'));
        assert!(nested_slice.contains("return k + z"));
    }

    #[test]
    fn preparse_matches_eager_early_syntax_errors() {
        let bad_cases = [
            "function f(a) { let a = 1; }",
            "function f() { let x = 1; let x = 2; }",
            "function f(a = 1) { 'use strict'; return a; }",
            "function f() { return this.#undeclared; }",
            "function f() { break; }",
            "function f() { super.x; }",
            "function f() { 1 = 2; }",
            "function f() { const x; }",
            "function f() { /a/gg; }",
            "class C { m() { return this.#missing; } }",
        ];
        for src in bad_cases {
            let eager = parse_program_with_lazy(src, false, LazyParseConfig::DISABLED);
            let lazy = parse_program_with_lazy(src, false, LazyParseConfig::FORCE_ALL);
            assert!(
                eager.is_err() && lazy.is_err(),
                "early error mismatch on `{src}`: eager={eager:?}, lazy={lazy:?}"
            );
        }
        // Surviving cover-initialized shorthand outside destructuring must fail in pre-parse too.
        assert!(
            parse_program_with_lazy(
                "function f() { return { a = 1 }; }",
                false,
                LazyParseConfig::FORCE_ALL
            )
            .is_err()
        );

        // Valid class-scoped private field inside lazy method & inner class must succeed!
        let ok_priv = r#"
            class Outer {
                #x = 1;
                m() {
                    class Inner {
                        #y = 2;
                        n() { return this.#y; }
                    }
                    return this.#x + new Inner().n();
                }
            }
        "#;
        assert!(parse_program_with_lazy(ok_priv, false, LazyParseConfig::FORCE_ALL).is_ok());
    }
}
