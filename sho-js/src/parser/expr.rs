//! Expression, Pratt precedence, postfix/call, primary, and arrow parsing.

use crate::ast::{
    ArrayElem, AssignOp, AssignTarget, BinOp, CallArg, Expr, FuncNode, LogicOp, MemberProp,
    ObjProp, Pattern, PropKey, Stmt, UnaryOp, UpdateOp,
};
use crate::error::{CompileResult, syntax_err};
use crate::lexer::TokenKind;

use super::validate::{
    expr_to_assign_target, expr_to_update_target, is_reserved_word,
    validate_function_early_errors_with_lex,
};
use super::{ParsedMethodBody, Parser, make_method_func, prop_key_fn_name};

impl<'a> Parser<'a> {
    // -----------------------------------------------------------------------
    // Expressions
    // -----------------------------------------------------------------------

    pub(super) fn parse_expr(&mut self) -> CompileResult<Expr> {
        let first = self.parse_assign_expr()?;
        if !matches!(self.cur_kind(), TokenKind::Comma) {
            return Ok(first);
        }
        self.parse_sequence_tail(first)
    }

    #[inline(never)]
    fn parse_sequence_tail(&mut self, first: Expr) -> CompileResult<Expr> {
        let mut list = vec![first];
        while self.eat(&TokenKind::Comma) {
            list.push(self.parse_assign_expr()?);
        }
        Ok(Expr::Sequence(list))
    }

    fn peek_assign_op(&self) -> Option<AssignOp> {
        match self.cur_kind() {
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
        }
    }

    pub(super) fn parse_assign_expr(&mut self) -> CompileResult<Expr> {
        let first = self.parse_assign_step()?;
        let Some(op) = self.peek_assign_op() else {
            return Ok(first);
        };
        self.parse_assign_tail(first, op)
    }

    #[inline(never)]
    fn parse_assign_tail(&mut self, first: Expr, first_op: AssignOp) -> CompileResult<Expr> {
        self.bump();
        let target = expr_to_assign_target(first)?;
        if first_op != AssignOp::Assign && matches!(target, AssignTarget::Pattern(_)) {
            return Err(syntax_err(
                "destructuring target cannot use compound assignment".to_owned(),
            ));
        }
        let mut chain = vec![(target, first_op)];
        let mut cur = loop {
            let expr = self.parse_assign_step()?;
            let Some(op) = self.peek_assign_op() else {
                break expr;
            };
            self.bump();
            let target = expr_to_assign_target(expr)?;
            if op != AssignOp::Assign && matches!(target, AssignTarget::Pattern(_)) {
                return Err(syntax_err(
                    "destructuring target cannot use compound assignment".to_owned(),
                ));
            }
            chain.push((target, op));
        };
        for (left, op) in chain.into_iter().rev() {
            cur = Expr::Assign {
                op,
                left,
                right: Box::new(cur),
            };
        }
        Ok(cur)
    }

    fn parse_assign_step(&mut self) -> CompileResult<Expr> {
        if (self.in_generator || self.in_gen_params) && self.is_contextual("yield") {
            return self.parse_yield_expr();
        }
        if self.is_contextual("async")
            && !self.peek_tok(1).newline_before
            && let Some(res) = self.try_parse_async_arrow()?
        {
            return Ok(res);
        }
        if matches!(self.cur_kind(), TokenKind::Ident(_))
            && matches!(self.peek_kind(1), TokenKind::Arrow)
            && !self.peek_tok(1).newline_before
        {
            return self.parse_single_ident_arrow();
        }
        if matches!(self.cur_kind(), TokenKind::LParen) && self.has_arrow_after_parens_at(0) {
            return self.parse_paren_arrow();
        }
        self.parse_cond_expr()
    }

    #[inline(never)]
    fn parse_yield_expr(&mut self) -> CompileResult<Expr> {
        if self.in_gen_params {
            return Err(syntax_err(
                "`yield` expression not allowed in formal parameters".to_owned(),
            ));
        }
        self.bump();
        if !self.cur().newline_before && self.eat(&TokenKind::Star) {
            let arg = self.with_depth(Self::parse_assign_expr)?;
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
            let arg = self.with_depth(Self::parse_assign_expr)?;
            return Ok(Expr::Yield {
                arg: Some(Box::new(arg)),
                delegate: false,
            });
        }
        Ok(Expr::Yield {
            arg: None,
            delegate: false,
        })
    }

    #[inline(never)]
    fn try_parse_async_arrow(&mut self) -> CompileResult<Option<Expr>> {
        if let TokenKind::Ident(name) = self.peek_kind(1).clone()
            && matches!(self.peek_kind(2), TokenKind::Arrow)
            && !self.peek_tok(2).newline_before
        {
            if name == "await" {
                return Err(syntax_err(
                    "`await` is not a valid async arrow parameter name".to_owned(),
                ));
            }
            if (self.in_generator || self.in_gen_params) && name == "yield" {
                return Err(syntax_err("`yield` is not a valid parameter name here"));
            }
            self.bump(); // async
            let params_start = self.base_offset + self.cur().start;
            self.bump(); // ident
            self.bump(); // =>
            return self
                .parse_arrow_body(vec![Pattern::Ident(name)], None, true, params_start)
                .map(Some);
        }
        if matches!(self.peek_kind(1), TokenKind::LParen) && self.has_arrow_after_parens_at(1) {
            self.bump(); // async
            let params_start = self.base_offset + self.cur().start;
            let (params, rest) = self.parse_param_list(true, false)?;
            self.expect(&TokenKind::Arrow)?;
            return self
                .parse_arrow_body(params, rest, true, params_start)
                .map(Some);
        }
        Ok(None)
    }

    #[inline(never)]
    fn parse_single_ident_arrow(&mut self) -> CompileResult<Expr> {
        let TokenKind::Ident(name) = self.cur_kind().clone() else {
            unreachable!()
        };
        if (self.in_async || self.in_async_params) && name == "await" {
            return Err(syntax_err(
                "`await` is not a valid identifier in an async function".to_owned(),
            ));
        }
        if (self.in_generator || self.in_gen_params) && name == "yield" {
            return Err(syntax_err(
                "`yield` is not a valid identifier in a generator".to_owned(),
            ));
        }
        let params_start = self.base_offset + self.cur().start;
        self.bump();
        self.bump();
        self.parse_arrow_body(vec![Pattern::Ident(name)], None, false, params_start)
    }

    #[inline(never)]
    fn parse_paren_arrow(&mut self) -> CompileResult<Expr> {
        let params_start = self.base_offset + self.cur().start;
        let inherit_async = self.in_async || self.in_async_params;
        let inherit_gen = self.in_generator || self.in_gen_params;
        let (params, rest) = self.parse_param_list(inherit_async, inherit_gen)?;
        self.expect(&TokenKind::Arrow)?;
        self.parse_arrow_body(params, rest, false, params_start)
    }

    fn has_arrow_after_parens_at(&mut self, start_offset: usize) -> bool {
        let mut depth = 0usize;
        let mut offset = start_offset;
        loop {
            match self.peek_kind(offset) {
                TokenKind::LParen => depth += 1,
                TokenKind::RParen => {
                    if depth == 0 {
                        return false;
                    }
                    depth -= 1;
                    if depth == 0 {
                        let next = self.peek_tok(offset + 1);
                        return matches!(next.kind, TokenKind::Arrow) && !next.newline_before;
                    }
                }
                TokenKind::Eof => return false,
                _ => {}
            }
            offset += 1;
        }
    }

    fn parse_arrow_body(
        &mut self,
        params: Vec<Pattern>,
        rest: Option<Box<Pattern>>,
        is_async: bool,
        params_start: u32,
    ) -> CompileResult<Expr> {
        self.enter()?;
        let res = self.parse_arrow_body_inner(params, rest, is_async, params_start);
        self.leave();
        res
    }

    fn parse_arrow_body_inner(
        &mut self,
        params: Vec<Pattern>,
        rest: Option<Box<Pattern>>,
        is_async: bool,
        params_start: u32,
    ) -> CompileResult<Expr> {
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
        let parsed: CompileResult<_> = if matches!(self.cur_kind(), TokenKind::LBrace) {
            self.parse_func_body(self.strict, false, is_async, true, !is_iife, params_start)
                .map(|pb| {
                    (
                        pb.stmts,
                        pb.lazy,
                        pb.top_lex_names,
                        pb.is_strict,
                        pb.body_has_use_strict,
                        Some((params_start, pb.body_start, pb.body_end)),
                    )
                })
        } else {
            let body_start = self.base_offset + self.cur().start;
            self.parse_assign_expr().map(|expr| {
                let body_end = self.base_offset + self.last_end;
                let span = (body_end >= body_start).then_some((params_start, body_start, body_end));
                (
                    vec![Stmt::Return(Some(expr))],
                    None,
                    None,
                    self.strict,
                    false,
                    span,
                )
            })
        };
        self.in_generator = saved_gen;
        self.in_async = saved_async;
        self.in_async_params = saved_async_params;
        self.in_gen_params = saved_gen_params;
        self.in_static_block = saved_sb;
        let (body, lazy, top_lex_names, is_strict, body_has_use_strict, source_span) = parsed?;
        validate_function_early_errors_with_lex(
            None,
            &params,
            rest.as_deref(),
            &body,
            top_lex_names.as_deref().unwrap_or(&[]),
            true,
            is_strict,
            body_has_use_strict,
        )?;
        Ok(Expr::Arrow(Box::new(FuncNode {
            name: None,
            params,
            rest,
            body,
            lazy,
            source_span,
            is_arrow: true,
            is_strict,
            is_method: false,
            is_generator: false,
            is_async,
        })))
    }

    fn parse_cond_expr(&mut self) -> CompileResult<Expr> {
        let first = self.parse_binary_expr(0)?;
        if !self.eat(&TokenKind::Question) {
            return Ok(first);
        }
        self.parse_cond_tail(first)
    }

    #[inline(never)]
    fn parse_cond_tail(&mut self, first: Expr) -> CompileResult<Expr> {
        // Iterative right-associative ternary chain (`a ? b : c ? d : e`).
        let mut frames: Vec<(Expr, Expr)> = Vec::new();
        let mut cur_test = first;
        let final_alt = loop {
            let saved_in = self.allow_in;
            self.allow_in = true;
            let cons = self.with_depth(Self::parse_assign_expr)?;
            self.expect(&TokenKind::Colon)?;
            self.allow_in = saved_in;
            frames.push((cur_test, cons));
            if (self.in_generator || self.in_gen_params) && self.is_contextual("yield")
                || (self.is_contextual("async")
                    && !self.peek_tok(1).newline_before
                    && ((matches!(self.peek_kind(1), TokenKind::Ident(_))
                        && matches!(self.peek_kind(2), TokenKind::Arrow)
                        && !self.peek_tok(2).newline_before)
                        || (matches!(self.peek_kind(1), TokenKind::LParen)
                            && self.has_arrow_after_parens_at(1))))
                || (matches!(self.cur_kind(), TokenKind::Ident(_))
                    && matches!(self.peek_kind(1), TokenKind::Arrow)
                    && !self.peek_tok(1).newline_before)
                || (matches!(self.cur_kind(), TokenKind::LParen)
                    && self.has_arrow_after_parens_at(0))
            {
                break self.parse_assign_expr()?;
            }
            let alt = self.parse_binary_expr(0)?;
            if self.eat(&TokenKind::Question) {
                cur_test = alt;
                continue;
            }
            if let Some(op) = self.peek_assign_op() {
                self.bump();
                let target = expr_to_assign_target(alt)?;
                if op != AssignOp::Assign && matches!(target, AssignTarget::Pattern(_)) {
                    return Err(syntax_err(
                        "destructuring target cannot use compound assignment".to_owned(),
                    ));
                }
                let right = self.parse_assign_expr()?;
                break Expr::Assign {
                    op,
                    left: target,
                    right: Box::new(right),
                };
            }
            break alt;
        };
        let mut alt = final_alt;
        for (test, cons) in frames.into_iter().rev() {
            alt = Expr::Conditional {
                test: Box::new(test),
                cons: Box::new(cons),
                alt: Box::new(alt),
            };
        }
        Ok(alt)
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

    fn build_binary_node(op: TokenKind, lhs: Expr, rhs: Expr) -> Expr {
        match op {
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
            TokenKind::StrictNeq => Expr::Binary(BinOp::StrictNeq, Box::new(lhs), Box::new(rhs)),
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
            TokenKind::Instanceof => Expr::Binary(BinOp::Instanceof, Box::new(lhs), Box::new(rhs)),
            _ => unreachable!(),
        }
    }

    /// Iterative Pratt / operator-stack precedence climber (O(1) Rust call stack
    /// across all 12 ECMAScript binary/logical precedence levels).
    fn parse_binary_expr(&mut self, min_prec: u8) -> CompileResult<Expr> {
        let first = if min_prec <= 8
            && self.allow_in
            && matches!(self.cur_kind(), TokenKind::PrivateIdent(_))
            && matches!(self.peek_kind(1), TokenKind::In)
        {
            let TokenKind::PrivateIdent(name) = self.bump().kind else {
                unreachable!()
            };
            self.bump();
            let rhs = self.parse_binary_expr(9)?;
            Expr::PrivateIn {
                name,
                rhs: Box::new(rhs),
            }
        } else {
            self.parse_unary_expr()?
        };
        if self.binary_prec().is_none_or(|(p, _)| p < min_prec) {
            return Ok(first);
        }
        self.parse_binary_tail(first, min_prec)
    }

    #[inline(never)]
    fn parse_binary_tail(&mut self, mut cur: Expr, min_prec: u8) -> CompileResult<Expr> {
        let mut stack: Vec<(Expr, TokenKind, u8)> = Vec::new();
        let mut saw_nullish = false;
        let mut saw_and_or = false;

        while let Some((prec, right_assoc)) = self.binary_prec() {
            if prec < min_prec {
                break;
            }
            if matches!(self.cur_kind(), TokenKind::Nullish) {
                if saw_and_or {
                    return Err(syntax_err(
                        "cannot mix `??` with `&&` or `||` without parentheses".to_owned(),
                    ));
                }
                saw_nullish = true;
            } else if matches!(self.cur_kind(), TokenKind::And | TokenKind::Or) {
                if saw_nullish {
                    return Err(syntax_err(
                        "cannot mix `??` with `&&` or `||` without parentheses".to_owned(),
                    ));
                }
                saw_and_or = true;
            }
            while let Some(&(_, _, top_prec)) = stack.last() {
                if top_prec > prec || (top_prec == prec && !right_assoc) {
                    let (lhs, op, _) = stack.pop().unwrap();
                    cur = Self::build_binary_node(op, lhs, cur);
                } else {
                    break;
                }
            }
            let op = self.bump().kind;
            let next_min = if matches!(op, TokenKind::Nullish) {
                4
            } else if right_assoc {
                prec
            } else {
                prec + 1
            };
            stack.push((cur, op, prec));
            cur = if next_min <= 8
                && self.allow_in
                && matches!(self.cur_kind(), TokenKind::PrivateIdent(_))
                && matches!(self.peek_kind(1), TokenKind::In)
            {
                let TokenKind::PrivateIdent(name) = self.bump().kind else {
                    unreachable!()
                };
                self.bump();
                let rhs = self.parse_binary_expr(9)?;
                Expr::PrivateIn {
                    name,
                    rhs: Box::new(rhs),
                }
            } else {
                self.parse_unary_expr()?
            };
        }
        while let Some((lhs, op, _)) = stack.pop() {
            cur = Self::build_binary_node(op, lhs, cur);
        }
        Ok(cur)
    }

    fn parse_unary_expr(&mut self) -> CompileResult<Expr> {
        let has_prefix = matches!(
            self.cur_kind(),
            TokenKind::Minus
                | TokenKind::Plus
                | TokenKind::Bang
                | TokenKind::Tilde
                | TokenKind::Typeof
                | TokenKind::Void
                | TokenKind::Delete
                | TokenKind::PlusPlus
                | TokenKind::MinusMinus
        ) || ((self.in_async || self.in_async_params)
            && self.is_contextual("await"));
        if has_prefix {
            return self.parse_unary_prefix_chain();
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

    /// Iterative prefix unary expression chain parser (O(1) Rust call stack
    /// for arbitrarily long unary chains like `!!+~-x`).
    #[inline(never)]
    fn parse_unary_prefix_chain(&mut self) -> CompileResult<Expr> {
        enum PrefixOp {
            Await,
            Unary(UnaryOp),
            Update(UpdateOp),
        }
        let mut prefixes: Vec<PrefixOp> = Vec::new();
        let saved_eager = self.eager_next_func;
        let mut eager_set = false;
        let mut inner = loop {
            if (self.in_async || self.in_async_params) && self.is_contextual("await") {
                if self.in_async_params {
                    self.eager_next_func = saved_eager;
                    return Err(syntax_err(
                        "`await` expression not allowed in formal parameters".to_owned(),
                    ));
                }
                self.bump();
                prefixes.push(PrefixOp::Await);
                continue;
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
                if matches!(
                    op,
                    UnaryOp::Not | UnaryOp::Pos | UnaryOp::Neg | UnaryOp::BitNot | UnaryOp::Void
                ) && (matches!(self.cur_kind(), TokenKind::Function)
                    || self.is_async_function_ahead())
                {
                    self.eager_next_func = true;
                    eager_set = true;
                }
                prefixes.push(PrefixOp::Unary(op));
                continue;
            }
            if matches!(self.cur_kind(), TokenKind::PlusPlus | TokenKind::MinusMinus) {
                let op = if matches!(self.bump().kind, TokenKind::PlusPlus) {
                    UpdateOp::Inc
                } else {
                    UpdateOp::Dec
                };
                prefixes.push(PrefixOp::Update(op));
                continue;
            }
            let expr = self.parse_left_hand_side_expr();
            if eager_set {
                self.eager_next_func = saved_eager;
            }
            let expr = expr?;
            if !self.cur().newline_before
                && matches!(self.cur_kind(), TokenKind::PlusPlus | TokenKind::MinusMinus)
            {
                let op = if matches!(self.bump().kind, TokenKind::PlusPlus) {
                    UpdateOp::Inc
                } else {
                    UpdateOp::Dec
                };
                let target = expr_to_update_target(expr)?;
                break Expr::Update {
                    op,
                    prefix: false,
                    target,
                };
            }
            break expr;
        };
        if prefixes.iter().any(|p| !matches!(p, PrefixOp::Update(_)))
            && matches!(self.cur_kind(), TokenKind::StarStar)
        {
            return Err(syntax_err(
                "unary or await operator cannot be the base of exponentiation".to_owned(),
            ));
        }
        for p in prefixes.into_iter().rev() {
            inner = match p {
                PrefixOp::Await => Expr::Await(Box::new(inner)),
                PrefixOp::Unary(op) => {
                    if op == UnaryOp::Delete
                        && matches!(
                            &inner,
                            Expr::Member {
                                prop: MemberProp::Private(_),
                                ..
                            }
                        )
                    {
                        return Err(syntax_err("Private fields can not be deleted"));
                    }
                    Expr::Unary(op, Box::new(inner))
                }
                PrefixOp::Update(op) => {
                    let target = expr_to_update_target(inner)?;
                    Expr::Update {
                        op,
                        prefix: true,
                        target,
                    }
                }
            };
        }
        Ok(inner)
    }

    #[inline(never)]
    fn parse_member_prop_after_dot(&mut self) -> CompileResult<MemberProp> {
        if matches!(self.cur_kind(), TokenKind::PrivateIdent(_)) {
            let TokenKind::PrivateIdent(name) = self.bump().kind else {
                unreachable!()
            };
            Ok(MemberProp::Private(name))
        } else {
            Ok(MemberProp::Named(self.parse_prop_name_ident()?))
        }
    }

    pub(super) fn parse_left_hand_side_expr(&mut self) -> CompileResult<Expr> {
        let mut expr = if self.eat(&TokenKind::New) {
            if self.eat(&TokenKind::Dot) {
                let escaped = self.cur().escaped_ident;
                let name = self.parse_prop_name_ident()?;
                if escaped || name != "target" {
                    return Err(syntax_err(format!("unexpected meta property `new.{name}`")));
                }
                if self.in_function == 0 && !self.allow_new_target {
                    return Err(syntax_err("new.target expression is not allowed here"));
                }
                Expr::NewTarget
            } else {
                self.parse_new_expr()?
            }
        } else if self.eat(&TokenKind::Import) {
            if self.eat(&TokenKind::Dot) {
                let name = self.parse_prop_name_ident()?;
                if name != "meta" {
                    return Err(syntax_err(format!(
                        "unexpected meta property `import.{name}`"
                    )));
                }
                if !self.is_module {
                    return Err(syntax_err("Cannot use 'import.meta' outside a module"));
                }
                Expr::ImportMeta
            } else if self.eat(&TokenKind::LParen) {
                let spec = self.parse_assign_expr()?;
                let _ = self.eat(&TokenKind::Comma);
                self.expect(&TokenKind::RParen)?;
                Expr::DynamicImport(Box::new(spec))
            } else {
                return Err(syntax_err("Cannot use import statement outside a module"));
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
                    let idx = self.with_depth(Self::parse_expr)?;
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
                        return Err(syntax_err(
                            "tagged template cannot be used with optional chain".to_owned(),
                        ));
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
                        return Err(syntax_err(
                            "tagged template cannot be used with optional chain".to_owned(),
                        ));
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

    fn parse_tagged_template(&mut self, tag: Expr) -> CompileResult<Expr> {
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
                            return Err(syntax_err(format!(
                                "expected template continuation, found {other:?}"
                            )));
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
            other => Err(syntax_err(format!(
                "expected template literal, found {other:?}"
            ))),
        }
    }

    fn parse_new_expr(&mut self) -> CompileResult<Expr> {
        self.with_depth(Self::parse_new_expr_inner)
    }

    fn parse_new_expr_inner(&mut self) -> CompileResult<Expr> {
        let mut callee = if self.eat(&TokenKind::New) {
            if self.eat(&TokenKind::Dot) {
                let escaped = self.cur().escaped_ident;
                let name = self.parse_prop_name_ident()?;
                if escaped || name != "target" {
                    return Err(syntax_err(format!("unexpected meta property `new.{name}`")));
                }
                if self.in_function == 0 && !self.allow_new_target {
                    return Err(syntax_err("new.target expression is not allowed here"));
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

    fn parse_call_args(&mut self) -> CompileResult<Vec<CallArg>> {
        self.with_depth(|this| {
            this.expect(&TokenKind::LParen)?;
            let mut args = Vec::new();
            while !matches!(this.cur_kind(), TokenKind::RParen | TokenKind::Eof) {
                if this.eat(&TokenKind::DotDotDot) {
                    args.push(CallArg::Spread(this.parse_assign_expr()?));
                } else {
                    args.push(CallArg::Expr(this.parse_assign_expr()?));
                }
                if !this.eat(&TokenKind::Comma) {
                    break;
                }
            }
            this.expect(&TokenKind::RParen)?;
            Ok(args)
        })
    }

    fn parse_primary_expr(&mut self) -> CompileResult<Expr> {
        match self.cur_kind() {
            TokenKind::LParen => {
                self.enter()?;
                self.bump();
                let saved_in = self.allow_in;
                let saved_eager = self.eager_next_func;
                self.allow_in = true;
                self.eager_next_func = matches!(self.cur_kind(), TokenKind::Function)
                    || self.is_async_function_ahead()
                    || (self.is_contextual("async") && !self.peek_tok(1).newline_before)
                    || (matches!(self.cur_kind(), TokenKind::LParen)
                        && self.has_arrow_after_parens_at(0))
                    || (matches!(self.cur_kind(), TokenKind::Ident(_))
                        && matches!(self.peek_kind(1), TokenKind::Arrow)
                        && !self.peek_tok(1).newline_before);
                let expr = self.parse_expr();
                self.allow_in = saved_in;
                self.eager_next_func = saved_eager;
                self.leave();
                let expr = expr?;
                self.expect(&TokenKind::RParen)?;
                // Parentheses end short-circuiting before a new member access.
                if matches!(self.cur_kind(), TokenKind::Dot | TokenKind::LBracket) {
                    let mut link = &expr;
                    while let Expr::Member {
                        obj: next,
                        optional,
                        ..
                    }
                    | Expr::Call {
                        callee: next,
                        optional,
                        ..
                    } = link
                    {
                        if *optional {
                            return Ok(Expr::Sequence(vec![expr]));
                        }
                        link = next;
                    }
                }
                Ok(expr)
            }
            TokenKind::LBracket => self.with_depth(Self::parse_array_literal),
            TokenKind::LBrace => self.with_depth(Self::parse_object_literal),
            _ => self.parse_primary_atom(),
        }
    }

    #[inline(never)]
    fn parse_primary_atom(&mut self) -> CompileResult<Expr> {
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
                crate::regexp_bridge::validate(&pattern, &flags).map_err(|msg| {
                    syntax_err(msg.strip_prefix("SyntaxError: ").unwrap_or(&msg).to_owned())
                })?;
                Ok(Expr::RegExp { pattern, flags })
            }
            TokenKind::TemplateNoSub(cooked, _) => {
                self.bump();
                let s = cooked.ok_or_else(|| syntax_err("invalid escape sequence in template"))?;
                Ok(Expr::Str(s))
            }
            TokenKind::TemplateHead(head_c, _) => self.with_depth(|this| {
                this.bump();
                let head =
                    head_c.ok_or_else(|| syntax_err("invalid escape sequence in template"))?;
                let mut quasis = vec![head];
                let mut exprs = Vec::new();
                loop {
                    exprs.push(this.parse_expr()?);
                    match this.bump().kind {
                        TokenKind::TemplateMiddle(mid_c, _) => {
                            let mid = mid_c
                                .ok_or_else(|| syntax_err("invalid escape sequence in template"))?;
                            quasis.push(mid);
                        }
                        TokenKind::TemplateTail(tail_c, _) => {
                            let tail = tail_c
                                .ok_or_else(|| syntax_err("invalid escape sequence in template"))?;
                            quasis.push(tail);
                            break;
                        }
                        other => {
                            return Err(syntax_err(format!(
                                "expected template continuation, found {other:?}"
                            )));
                        }
                    }
                }
                Ok(Expr::Template { quasis, exprs })
            }),
            TokenKind::This => {
                self.bump();
                Ok(Expr::This)
            }
            TokenKind::Super => {
                self.bump();
                if matches!(self.cur_kind(), TokenKind::LParen) {
                    if !self.in_derived_ctor {
                        return Err(syntax_err(
                            "`super()` call is only allowed in derived class constructors"
                                .to_owned(),
                        ));
                    }
                    let args = self.parse_call_args()?;
                    Ok(Expr::SuperCall(args))
                } else if self.eat(&TokenKind::Dot) {
                    if !self.in_method {
                        return Err(syntax_err(
                            "`super` property access is only allowed in methods".to_owned(),
                        ));
                    }
                    if matches!(self.cur_kind(), TokenKind::PrivateIdent(_)) {
                        return Err(syntax_err("Private fields cannot be accessed on `super`"));
                    }
                    let name = self.parse_prop_name_ident()?;
                    Ok(Expr::SuperMember(MemberProp::Named(name)))
                } else if self.eat(&TokenKind::LBracket) {
                    if !self.in_method {
                        return Err(syntax_err(
                            "`super` property access is only allowed in methods".to_owned(),
                        ));
                    }
                    let idx = self.parse_expr()?;
                    self.expect(&TokenKind::RBracket)?;
                    Ok(Expr::SuperMember(MemberProp::Computed(Box::new(idx))))
                } else {
                    Err(syntax_err("unexpected `super`"))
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
                    return Err(syntax_err(format!(
                        "keyword `{name}` cannot contain escaped characters"
                    )));
                }
                if (self.in_async || self.in_async_params || self.in_static_block)
                    && name == "await"
                {
                    return Err(syntax_err("`await` is not allowed as an identifier here"));
                }
                if (self.in_generator || self.in_gen_params) && name == "yield" {
                    return Err(syntax_err(
                        "`yield` is not allowed as an identifier in a generator".to_owned(),
                    ));
                }
                self.bump();
                Ok(Expr::Ident(name))
            }
            TokenKind::Function => Ok(Expr::Function(Box::new(
                self.parse_function(false, false, false)?,
            ))),
            TokenKind::Class => Ok(Expr::Class(Box::new(self.parse_class(false)?))),
            other => Err(syntax_err(format!("unexpected token {other:?}"))),
        }
    }

    fn parse_array_literal(&mut self) -> CompileResult<Expr> {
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
    ) -> CompileResult<ParsedMethodBody> {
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

    fn parse_object_literal(&mut self) -> CompileResult<Expr> {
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
                    let parsed = self.parse_object_method_body(true, is_generator)?;
                    let fn_name = prop_key_fn_name(&key);
                    props.push(ObjProp::Method(
                        key,
                        make_method_func(fn_name, parsed, is_generator, true, false),
                    ));
                    if !self.eat(&TokenKind::Comma) {
                        break;
                    }
                    continue;
                }
                // Generator method shorthand: `*method() {}` / `*[expr]() {}`
                if self.eat(&TokenKind::Star) {
                    let key = self.parse_prop_key()?;
                    let parsed = self.parse_object_method_body(false, true)?;
                    let fn_name = prop_key_fn_name(&key);
                    props.push(ObjProp::Method(
                        key,
                        make_method_func(fn_name, parsed, true, false, false),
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
                    let parsed = self.parse_object_method_body(false, false)?;
                    let func = make_method_func(None, parsed, false, false, false);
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
                    let parsed = self.parse_object_method_body(false, false)?;
                    let fn_name = prop_key_fn_name(&key);
                    props.push(ObjProp::Method(
                        key,
                        make_method_func(fn_name, parsed, false, false, false),
                    ));
                } else if let PropKey::Ident(name) = key {
                    if (self.in_async || self.in_async_params) && name == "await" {
                        return Err(syntax_err(
                            "`await` is not allowed as an identifier in an async function"
                                .to_owned(),
                        ));
                    }
                    if (self.in_generator || self.in_gen_params) && name == "yield" {
                        return Err(syntax_err(
                            "`yield` is not allowed as an identifier in a generator".to_owned(),
                        ));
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
                    return Err(syntax_err("expected `:` in object literal"));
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
