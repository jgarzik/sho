//! Statement, declaration, pattern, function, and class parsing.

use crate::ast::{
    ClassElem, ClassElemKind, ClassNode, ExportDefaultKind, ExportNamedSpec, ForEachLeft, ForInit,
    FuncNode, ImportSpecifier, LazyFuncBody, Pattern, PropKey, Stmt, SwitchCase, VarDeclarator,
    VarKind,
};
use crate::error::{CompileError, CompileResult, syntax_err};
use crate::js_string::JsString;
use crate::lexer::TokenKind;

use super::validate::{
    expr_contains_bare_arguments, expr_to_assign_target, harvest_stmt_preparse,
    harvest_top_lex_names, stmts_contain_bare_arguments, validate_function_early_errors_with_lex,
};
use super::{ParamList, ParsedFuncBody, Parser, PreParseAccum, make_method_func};

impl<'a> Parser<'a> {
    fn static_module_source(&mut self) -> CompileResult<String> {
        let source = self.expect_string_literal()?;
        if !self.is_contextual("with") {
            return Ok(source);
        }
        self.bump();
        self.expect(&TokenKind::LBrace)?;
        if !self.eat(&TokenKind::RBrace) {
            let name = self.parse_module_export_name()?;
            self.expect(&TokenKind::Colon)?;
            let value = self.expect_string_literal()?;
            // The host currently selects JSON modules by extension. Reject
            // any attribute that this loader cannot enforce.
            if name != "type" || value != "json" || !source.ends_with(".json") {
                return Err(syntax_err("unsupported module import attribute"));
            }
            self.eat(&TokenKind::Comma);
            self.expect(&TokenKind::RBrace)?;
        }
        Ok(source)
    }

    pub(super) fn parse_import_decl(&mut self) -> CompileResult<Stmt> {
        self.bump(); // consume `import`
        // Side-effect import: `import "mod";`
        if matches!(self.cur_kind(), TokenKind::Str(_)) {
            let source = self.static_module_source()?;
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
            return Err(syntax_err(format!(
                "expected `from` in import declaration, found {:?}",
                self.cur_kind()
            )));
        }
        self.bump(); // consume `from`
        let source = self.static_module_source()?;
        self.eat_semi()?;
        Ok(Stmt::ImportDecl { specifiers, source })
    }

    fn parse_import_clause_tail(
        &mut self,
        specifiers: &mut Vec<ImportSpecifier>,
    ) -> CompileResult<()> {
        if self.eat(&TokenKind::Star) {
            if !self.is_contextual("as") {
                return Err(syntax_err("expected `as` after `*` in import"));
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
            Err(syntax_err(format!(
                "unexpected token in import clause: {:?}",
                self.cur_kind()
            )))
        }
    }

    pub(super) fn parse_export_decl(&mut self) -> CompileResult<Stmt> {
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
                return Err(syntax_err("expected `from` in `export *` declaration"));
            }
            self.bump();
            let source = self.static_module_source()?;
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
                Some(self.static_module_source()?)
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
        let decl = if self.is_async_function_ahead() {
            self.bump();
            Stmt::FuncDecl(self.parse_function(true, false, true)?)
        } else {
            match self.cur_kind() {
                TokenKind::Var => self.parse_var_stmt(VarKind::Var)?,
                TokenKind::Let => self.parse_var_stmt(VarKind::Let)?,
                TokenKind::Const => self.parse_var_stmt(VarKind::Const)?,
                TokenKind::Function => Stmt::FuncDecl(self.parse_function(true, false, false)?),
                TokenKind::Class => Stmt::ClassDecl(self.parse_class(true)?),
                other => {
                    return Err(syntax_err(format!(
                        "unexpected token after `export`: {other:?}"
                    )));
                }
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
    fn parse_single_stmt(&mut self) -> CompileResult<Stmt> {
        if self.is_async_function_ahead() {
            return Err(syntax_err(
                "async function declaration cannot appear in a single-statement context".to_owned(),
            ));
        }
        if matches!(
            self.cur_kind(),
            TokenKind::Let | TokenKind::Const | TokenKind::Class
        ) {
            return Err(syntax_err(
                "lexical declaration cannot appear in a single-statement context".to_owned(),
            ));
        }
        if matches!(self.cur_kind(), TokenKind::Function)
            && (self.strict || matches!(self.peek_kind(1), TokenKind::Star))
        {
            return Err(syntax_err(
                "function or generator declaration cannot appear in a single-statement context"
                    .to_owned(),
            ));
        }
        self.parse_stmt()
    }
    pub(super) fn parse_stmt(&mut self) -> CompileResult<Stmt> {
        self.check_lex_err()?;
        self.parse_stmt_inner()
    }

    fn parse_if_stmt(&mut self) -> CompileResult<Stmt> {
        self.with_depth(|this| {
            let mut branches: Vec<(crate::ast::Expr, Stmt)> = Vec::new();
            let final_alt = loop {
                this.bump(); // consume `if`
                this.expect(&TokenKind::LParen)?;
                let test = this.parse_expr()?;
                this.expect(&TokenKind::RParen)?;
                let cons = this.parse_single_stmt()?;
                branches.push((test, cons));
                if !this.eat(&TokenKind::Else) {
                    break None;
                }
                if !matches!(this.cur_kind(), TokenKind::If) {
                    break Some(Box::new(this.parse_single_stmt()?));
                }
                if this.depth + branches.len() > super::MAX_PARSE_DEPTH {
                    return Err(syntax_err("maximum nesting depth exceeded"));
                }
            };
            let mut cur = final_alt;
            for (test, cons) in branches.into_iter().rev() {
                cur = Some(Box::new(Stmt::If {
                    test,
                    cons: Box::new(cons),
                    alt: cur,
                }));
            }
            Ok(*cur.expect("if statement has at least one branch"))
        })
    }

    fn parse_while_stmt(&mut self) -> CompileResult<Stmt> {
        self.with_depth(|this| {
            this.bump();
            this.expect(&TokenKind::LParen)?;
            let test = this.parse_expr()?;
            this.expect(&TokenKind::RParen)?;
            this.loop_depth += 1;
            let body = this.parse_single_stmt();
            this.loop_depth -= 1;
            Ok(Stmt::While {
                test,
                body: Box::new(body?),
            })
        })
    }

    fn parse_do_while_stmt(&mut self) -> CompileResult<Stmt> {
        self.with_depth(|this| {
            this.bump();
            this.loop_depth += 1;
            let body = this.parse_single_stmt();
            this.loop_depth -= 1;
            let body = body?;
            this.expect(&TokenKind::While)?;
            this.expect(&TokenKind::LParen)?;
            let test = this.parse_expr()?;
            this.expect(&TokenKind::RParen)?;
            let _ = this.eat(&TokenKind::Semi);
            Ok(Stmt::DoWhile {
                body: Box::new(body),
                test,
            })
        })
    }

    fn parse_stmt_inner(&mut self) -> CompileResult<Stmt> {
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
                    return Err(syntax_err("illegal `return` statement outside function"));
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
                    return Err(syntax_err("illegal newline after `throw`"));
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
                        return Err(syntax_err(
                            "`await` is not a valid label in an async function".to_owned(),
                        ));
                    }
                    if self.in_generator && name == "yield" {
                        return Err(syntax_err("`yield` is not a valid label in a generator"));
                    }
                    self.bump();
                    if !self.labels.iter().any(|(l, _)| l == &name) {
                        return Err(syntax_err(format!("undefined label `{name}`")));
                    }
                    Some(name)
                } else {
                    if self.loop_depth == 0 && self.switch_depth == 0 {
                        return Err(syntax_err("illegal `break` statement"));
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
                        return Err(syntax_err(
                            "`await` is not a valid label in an async function".to_owned(),
                        ));
                    }
                    if self.in_generator && name == "yield" {
                        return Err(syntax_err("`yield` is not a valid label in a generator"));
                    }
                    self.bump();
                    if !self
                        .labels
                        .iter()
                        .any(|(l, is_loop)| l == &name && *is_loop)
                    {
                        return Err(syntax_err(format!("undefined loop label `{name}`")));
                    }
                    Some(name)
                } else {
                    if self.loop_depth == 0 {
                        return Err(syntax_err("illegal `continue` statement"));
                    }
                    None
                };
                self.eat_semi()?;
                Ok(Stmt::Continue(label))
            }
            TokenKind::Ident(label) if matches!(self.peek_kind(1), TokenKind::Colon) => {
                if self.in_async && label == "await" {
                    return Err(syntax_err(
                        "`await` is not a valid label in an async function".to_owned(),
                    ));
                }
                if self.in_generator && label == "yield" {
                    return Err(syntax_err("`yield` is not a valid label in a generator"));
                }
                self.bump();
                self.bump(); // `:`
                let is_loop = matches!(
                    self.cur_kind(),
                    TokenKind::For | TokenKind::While | TokenKind::Do
                );
                self.labels.push((label.clone(), is_loop));
                let body = self.with_depth(Self::parse_single_stmt);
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

    fn parse_block_stmt(&mut self) -> CompileResult<Stmt> {
        Ok(Stmt::Block(self.parse_block_body()?))
    }

    fn parse_block_body(&mut self) -> CompileResult<Vec<Stmt>> {
        self.with_depth(|this| {
            this.expect(&TokenKind::LBrace)?;
            let mut stmts = Vec::new();
            while !matches!(this.cur_kind(), TokenKind::RBrace | TokenKind::Eof) {
                stmts.push(this.parse_stmt()?);
            }
            this.expect(&TokenKind::RBrace)?;
            Ok(stmts)
        })
    }

    fn parse_var_stmt(&mut self, kind: VarKind) -> CompileResult<Stmt> {
        self.bump(); // var/let/const
        let decls = self.parse_var_decls(kind, true)?;
        self.eat_semi()?;
        Ok(Stmt::VarDecl { kind, decls })
    }

    fn parse_var_decls(
        &mut self,
        kind: VarKind,
        require_const_init: bool,
    ) -> CompileResult<Vec<VarDeclarator>> {
        let mut decls = Vec::new();
        loop {
            let pat = self.parse_pattern()?;
            let init = if self.eat(&TokenKind::Assign) {
                Some(self.parse_assign_expr()?)
            } else {
                if kind == VarKind::Const && require_const_init {
                    return Err(syntax_err("missing initializer in `const` declaration"));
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

    pub(super) fn parse_pattern(&mut self) -> CompileResult<Pattern> {
        match self.cur_kind().clone() {
            TokenKind::Ident(name) => {
                if name == "await" && (self.in_async || self.in_async_params) {
                    return Err(syntax_err(
                        "`await` is not a valid binding identifier in async context".to_owned(),
                    ));
                }
                if name == "yield" && (self.in_generator || self.in_gen_params) {
                    return Err(syntax_err(
                        "`yield` is not a valid binding identifier in generator context".to_owned(),
                    ));
                }
                self.bump();
                Ok(Pattern::Ident(name))
            }
            TokenKind::LBracket | TokenKind::LBrace => self.with_depth(Self::parse_pattern_nested),
            other => Err(syntax_err(format!(
                "expected binding pattern, found {other:?}"
            ))),
        }
    }

    fn parse_pattern_nested(&mut self) -> CompileResult<Pattern> {
        match self.cur_kind().clone() {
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
                            return Err(syntax_err("expected `:` in object destructuring"));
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
            other => Err(syntax_err(format!(
                "expected binding identifier or pattern, found {other:?}"
            ))),
        }
    }

    fn parse_pattern_with_default(&mut self) -> CompileResult<Pattern> {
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

    pub(super) fn parse_prop_key(&mut self) -> CompileResult<PropKey> {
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
                    .ok_or_else(|| syntax_err(format!("invalid BigInt literal `{raw}n`")))?;
                Ok(PropKey::Str(JsString::from(bi.to_radix_string(10))))
            }
            _ => {
                let name = self.parse_prop_name_ident()?;
                Ok(PropKey::Ident(name))
            }
        }
    }

    pub(super) fn parse_prop_name_ident(&mut self) -> CompileResult<String> {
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
                return Err(syntax_err(format!(
                    "expected property name, found {other:?}"
                )));
            }
        };
        Ok(name)
    }

    fn parse_for_stmt(&mut self) -> CompileResult<Stmt> {
        self.with_depth(Self::parse_for_stmt_inner)
    }

    fn parse_for_stmt_inner(&mut self) -> CompileResult<Stmt> {
        self.bump();
        let is_await = if self.is_contextual("await") {
            if !self.in_async {
                return Err(syntax_err(
                    "`for await...of` is only valid in async functions and async generators"
                        .to_owned(),
                ));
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
                return Err(syntax_err("`for await` requires `of`"));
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
                    return Err(syntax_err("`for await` requires `of`, not `in`"));
                }
                self.bump();
                if decls.len() != 1 || decls[0].init.is_some() {
                    return Err(syntax_err("invalid for-in/of left-hand side"));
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
                return Err(syntax_err("`for await` requires `of`"));
            }
            if kind == VarKind::Const && decls.iter().any(|d| d.init.is_none()) {
                return Err(syntax_err("missing initializer in `const` declaration"));
            }
            self.expect(&TokenKind::Semi)?;
            Some(ForInit::Var(kind, decls))
        } else {
            let expr = self.parse_expr()?;
            self.allow_in = saved_in;

            if matches!(self.cur_kind(), TokenKind::In) || self.is_contextual("of") {
                let is_of = self.is_contextual("of");
                if is_await && !is_of {
                    return Err(syntax_err("`for await` requires `of`, not `in`"));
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
                return Err(syntax_err("`for await` requires `of`"));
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

    fn parse_switch_stmt(&mut self) -> CompileResult<Stmt> {
        self.with_depth(Self::parse_switch_stmt_inner)
    }

    fn parse_switch_stmt_inner(&mut self) -> CompileResult<Stmt> {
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
                    return Err(syntax_err("multiple `default` clauses in switch"));
                }
                has_default = true;
                self.expect(&TokenKind::Colon)?;
                None
            } else {
                self.switch_depth -= 1;
                return Err(syntax_err(format!(
                    "expected `case` or `default`, found {:?}",
                    self.cur_kind()
                )));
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

    fn parse_try_stmt(&mut self) -> CompileResult<Stmt> {
        self.with_depth(Self::parse_try_stmt_inner)
    }

    fn parse_try_stmt_inner(&mut self) -> CompileResult<Stmt> {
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
            return Err(syntax_err("missing `catch` or `finally` after `try`"));
        }
        Ok(Stmt::Try {
            body,
            catch,
            finally,
        })
    }

    pub(super) fn parse_function(
        &mut self,
        require_name: bool,
        is_method: bool,
        is_async: bool,
    ) -> CompileResult<FuncNode> {
        let mut is_generator = false;
        if !is_method {
            self.expect(&TokenKind::Function)?;
            is_generator = self.eat(&TokenKind::Star);
        }
        let name = if let TokenKind::Ident(n) = self.cur_kind().clone() {
            if n == "await" && (self.in_async || (is_async && !require_name)) {
                return Err(syntax_err(
                    "`await` is not a valid function name in async context".to_owned(),
                ));
            }
            if n == "yield" && (self.in_generator || (is_generator && !require_name)) {
                return Err(syntax_err(
                    "`yield` is not a valid function name in generator context".to_owned(),
                ));
            }
            self.bump();
            Some(n)
        } else if require_name {
            return Err(syntax_err("expected function name"));
        } else {
            None
        };
        let saved_method = self.in_method;
        let saved_derived = self.in_derived_ctor;
        let is_iife = !require_name && !is_method && self.eager_next_func;
        self.eager_next_func = false;
        self.in_method = is_method;
        self.in_derived_ctor = false;
        let parsed: CompileResult<_> = (|| {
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
            Ok((
                params,
                rest,
                pb.stmts,
                pb.lazy,
                Some((params_start, pb.body_start, pb.body_end)),
                pb.is_strict,
            ))
        })();
        self.in_method = saved_method;
        self.in_derived_ctor = saved_derived;
        let (params, rest, body, lazy, source_span, is_strict) = parsed?;
        Ok(FuncNode {
            name,
            params,
            rest,
            body,
            lazy,
            source_span,
            is_arrow: false,
            is_strict,
            is_method,
            is_generator,
            is_async,
        })
    }

    pub(super) fn parse_param_list(
        &mut self,
        is_async: bool,
        is_generator: bool,
    ) -> CompileResult<ParamList> {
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

    pub(super) fn parse_func_body(
        &mut self,
        parent_strict: bool,
        is_generator: bool,
        is_async: bool,
        is_arrow: bool,
        allow_lazy: bool,
        params_start: u32,
    ) -> CompileResult<ParsedFuncBody> {
        self.enter()?;
        let res = self.parse_func_body_inner(
            parent_strict,
            is_generator,
            is_async,
            is_arrow,
            allow_lazy,
            params_start,
        );
        self.leave();
        res
    }

    fn parse_func_body_inner(
        &mut self,
        parent_strict: bool,
        is_generator: bool,
        is_async: bool,
        is_arrow: bool,
        allow_lazy: bool,
        params_start: u32,
    ) -> CompileResult<ParsedFuncBody> {
        if !matches!(self.cur_kind(), TokenKind::LBrace) {
            return Err(syntax_err(format!(
                "unexpected token {:?}, expected {:?}",
                self.cur_kind(),
                TokenKind::LBrace
            )));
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
        let mut legacy = false;
        let mut err = None;
        while !matches!(self.cur_kind(), TokenKind::RBrace | TokenKind::Eof) {
            if self.strict_directive(&mut in_prologue, &mut legacy) {
                is_strict = true;
                body_has_use_strict = true;
                self.strict = true;
            }
            if let Some(acc_ref) = acc.as_deref_mut() {
                // Parse one statement at a time, harvest captures/private-refs/
                // top-lexicals, and immediately drop so cold bodies retain zero AST nodes.
                let res = (|| {
                    let s = self.parse_stmt()?;
                    harvest_top_lex_names(&s, &mut acc_ref.top_lex_names);
                    harvest_stmt_preparse(&s, is_arrow, acc_ref)?;
                    Ok::<(), CompileError>(())
                })();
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
            body_start,
            body_end,
            is_strict,
            body_has_use_strict,
        })
    }

    pub(super) fn parse_class(&mut self, require_name: bool) -> CompileResult<ClassNode> {
        self.with_depth(|this| this.parse_class_inner(require_name))
    }

    fn parse_class_inner(&mut self, require_name: bool) -> CompileResult<ClassNode> {
        self.expect(&TokenKind::Class)?;
        let name = if let TokenKind::Ident(n) = self.cur_kind().clone() {
            self.bump();
            Some(n)
        } else if require_name {
            return Err(syntax_err("expected class name"));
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
                let block_res = (|| -> CompileResult<Vec<Stmt>> {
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
                            err = Some(syntax_err(
                                "`arguments` is not allowed in class static block",
                            ));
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
                    err = Some(syntax_err(
                        "class private member may not be named `#constructor`",
                    ));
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
                        err = Some(syntax_err(format!(
                            "identifier `{pname}` has already been declared"
                        )));
                        break;
                    }
                } else {
                    let is_ctor_name = match &key {
                        PropKey::Ident(s) => s == "constructor",
                        PropKey::Str(s) => s.as_ascii_str() == Some("constructor"),
                        _ => false,
                    };
                    if is_ctor_name {
                        err = Some(syntax_err("class field may not be named `constructor`"));
                        break;
                    }
                    let is_proto_name = is_static
                        && match &key {
                            PropKey::Ident(s) => s == "prototype",
                            PropKey::Str(s) => s.as_ascii_str() == Some("prototype"),
                            _ => false,
                        };
                    if is_proto_name {
                        err = Some(syntax_err(
                            "classes may not have a static property named `prototype`",
                        ));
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
                                err = Some(syntax_err(
                                    "`arguments` is not allowed in class field initializer",
                                ));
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
                            err = Some(syntax_err(format!(
                                "identifier `{pname}` has already been declared"
                            )));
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
                    err = Some(syntax_err(
                        "classes may not have a static property named `prototype`",
                    ));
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
                err = Some(syntax_err("class constructor may not be an accessor"));
                break;
            }
            let saved_method = self.in_method;
            let saved_derived = self.in_derived_ctor;
            self.in_method = true;
            self.in_derived_ctor = is_ctor && super_class.is_some();
            let method_res: CompileResult<_> = (|| {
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
                _ if is_ctor => name.clone(),
                PropKey::Ident(s) | PropKey::Private(s) => Some(s.clone()),
                PropKey::Str(s) => Some(s.to_rust_string_lossy()),
                _ => None,
            };
            let func = make_method_func(
                fn_name,
                (params, rest, body, lazy, true),
                is_generator,
                is_async,
                true,
            );
            if is_ctor {
                if constructor.is_some() {
                    err = Some(syntax_err("a class may only have one constructor"));
                    break;
                }
                if is_generator {
                    err = Some(syntax_err("class constructor may not be a generator"));
                    break;
                }
                if is_async {
                    err = Some(syntax_err("class constructor may not be async"));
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
}
