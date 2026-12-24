//! Early-error syntax validation, destructuring cover conversions,
//! private-name scoping, and pre-parse capture harvesting.

use crate::ast::{
    ArrayElem, AssignOp, AssignTarget, CallArg, ClassElem, ClassNode, ExportDefaultKind, Expr,
    ForEachLeft, ForInit, FuncNode, MemberProp, ObjProp, Pattern, PropKey, Stmt, VarKind,
};
use crate::error::{CompileResult, syntax_err};
use crate::fxhash::FxHashSet;

use super::PreParseAccum;

pub(super) fn expr_to_update_target(mut expr: Expr) -> CompileResult<AssignTarget> {
    match &mut expr {
        Expr::Ident(name) => Ok(AssignTarget::Ident(core::mem::take(name))),
        Expr::Member {
            obj,
            prop,
            optional: false,
        } => Ok(AssignTarget::Member {
            obj: core::mem::replace(obj, Box::new(Expr::Null)),
            prop: core::mem::replace(prop, MemberProp::Named(String::new())),
        }),
        _ => Err(syntax_err("invalid left-hand side expression in update")),
    }
}

pub(super) fn expr_to_assign_target(mut expr: Expr) -> CompileResult<AssignTarget> {
    match &mut expr {
        Expr::Ident(name) => Ok(AssignTarget::Ident(core::mem::take(name))),
        Expr::Member {
            obj,
            prop,
            optional: false,
        } => Ok(AssignTarget::Member {
            obj: core::mem::replace(obj, Box::new(Expr::Null)),
            prop: core::mem::replace(prop, MemberProp::Named(String::new())),
        }),
        Expr::Array(_) | Expr::Object(_) => Ok(AssignTarget::Pattern(expr_to_pattern(expr)?)),
        _ => Err(syntax_err("invalid left-hand side in assignment")),
    }
}

fn expr_to_pattern(mut expr: Expr) -> CompileResult<Pattern> {
    match &mut expr {
        Expr::Ident(name) => Ok(Pattern::Ident(core::mem::take(name))),
        Expr::Member {
            obj,
            prop,
            optional: false,
        } => Ok(Pattern::Member {
            obj: core::mem::replace(obj, Box::new(Expr::Null)),
            prop: core::mem::replace(prop, MemberProp::Named(String::new())),
        }),
        Expr::Assign {
            op: AssignOp::Assign,
            left,
            right,
        } => {
            let pat = match left {
                AssignTarget::Ident(name) => Pattern::Ident(core::mem::take(name)),
                AssignTarget::Member { obj, prop } => Pattern::Member {
                    obj: core::mem::replace(obj, Box::new(Expr::Null)),
                    prop: core::mem::replace(prop, MemberProp::Named(String::new())),
                },
                AssignTarget::Pattern(pat) => {
                    core::mem::replace(pat, Pattern::Ident(String::new()))
                }
            };
            Ok(Pattern::Default {
                pat: Box::new(pat),
                default: core::mem::replace(right, Box::new(Expr::Null)),
            })
        }
        Expr::Array(items) => {
            let mut elems = Vec::new();
            let mut rest = None;
            let n = items.len();
            for (idx, item) in core::mem::take(items).into_iter().enumerate() {
                match item {
                    ArrayElem::Hole => elems.push(None),
                    ArrayElem::Expr(e) => elems.push(Some(expr_to_pattern(e)?)),
                    ArrayElem::Spread(e) => {
                        if idx + 1 != n {
                            return Err(syntax_err("rest element must be last"));
                        }
                        rest = Some(Box::new(expr_to_pattern(e)?));
                    }
                }
            }
            Ok(Pattern::Array { elems, rest })
        }
        Expr::Object(items) => {
            let mut props = Vec::new();
            let mut rest = None;
            let n = items.len();
            for (idx, item) in core::mem::take(items).into_iter().enumerate() {
                match item {
                    ObjProp::Prop(key, val) => {
                        props.push((key, expr_to_pattern(val)?));
                    }
                    ObjProp::CoverInit(name, default) => {
                        props.push((
                            PropKey::Ident(name.clone()),
                            Pattern::Default {
                                pat: Box::new(Pattern::Ident(name)),
                                default: Box::new(default),
                            },
                        ));
                    }
                    ObjProp::Spread(e) => {
                        if idx + 1 != n {
                            return Err(syntax_err("rest property must be last"));
                        }
                        rest = Some(Box::new(expr_to_pattern(e)?));
                    }
                    _ => {
                        return Err(syntax_err("invalid property in destructuring pattern"));
                    }
                }
            }
            Ok(Pattern::Object { props, rest })
        }
        _ => Err(syntax_err("invalid destructuring assignment target")),
    }
}

pub(super) fn is_reserved_word(s: &str) -> bool {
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
pub(super) fn validate_function_early_errors_with_lex(
    name: Option<&str>,
    params: &[Pattern],
    rest: Option<&Pattern>,
    body: &[Stmt],
    preparsed_lex_names: &[String],
    is_arrow: bool,
    is_strict: bool,
    body_has_use_strict: bool,
) -> CompileResult<()> {
    let is_simple = rest.is_none() && params.iter().all(|p| matches!(p, Pattern::Ident(_)));
    if !is_simple && body_has_use_strict {
        return Err(syntax_err(
            "illegal 'use strict' directive in function with non-simple parameter list".to_owned(),
        ));
    }
    if is_strict && matches!(name, Some("eval" | "arguments")) {
        return Err(syntax_err(
            "unexpected eval or arguments in strict mode function name".to_owned(),
        ));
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
                return Err(syntax_err(
                    "unexpected eval or arguments in strict mode parameter".to_owned(),
                ));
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
                return Err(syntax_err(format!("duplicate parameter name `{n}`")));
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
                return Err(syntax_err(format!(
                    "Identifier '{ln}' has already been declared"
                )));
            }
            if param_names.iter().any(|p| p == ln) {
                return Err(syntax_err(format!(
                    "identifier `{ln}` has already been declared"
                )));
            }
        }
    }
    Ok(())
}

pub(super) fn harvest_top_lex_names(s: &Stmt, out: &mut Vec<String>) {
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

pub(super) fn stmts_contain_bare_arguments(stmts: &[Stmt]) -> bool {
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

pub(super) fn expr_contains_bare_arguments(e: &Expr) -> bool {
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

pub(super) fn validate_stmts_private_names(
    stmts: &[Stmt],
    scopes: &[Vec<String>],
) -> CompileResult<()> {
    for s in stmts {
        validate_stmt_private_names(s, scopes)?;
    }
    Ok(())
}

fn validate_stmt_private_names(stmt: &Stmt, scopes: &[Vec<String>]) -> CompileResult<()> {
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

fn validate_func_private_names(f: &FuncNode, scopes: &[Vec<String>]) -> CompileResult<()> {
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

fn validate_class_private_names(c: &ClassNode, scopes: &[Vec<String>]) -> CompileResult<()> {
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

fn check_private_name_in_scope(name: &str, scopes: &[Vec<String>]) -> CompileResult<()> {
    if scopes.iter().rev().any(|s| s.iter().any(|n| n == name)) {
        Ok(())
    } else {
        Err(syntax_err(format!(
            "Private field `{name}` must be declared in an enclosing class"
        )))
    }
}

fn validate_pat_private_names(p: &Pattern, scopes: &[Vec<String>]) -> CompileResult<()> {
    match p {
        Pattern::Ident(_) => Ok(()),
        Pattern::Member { obj, prop } => {
            validate_expr_private_names(obj, scopes)?;
            match prop {
                MemberProp::Computed(e) => validate_expr_private_names(e, scopes),
                MemberProp::Private(name) => {
                    if !scopes.iter().any(|s| s.iter().any(|n| n == name)) {
                        return Err(syntax_err(format!(
                            "private field '#{name}' must be declared in an enclosing class"
                        )));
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

fn validate_target_private_names(t: &AssignTarget, scopes: &[Vec<String>]) -> CompileResult<()> {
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

fn validate_expr_private_names(mut e: &Expr, scopes: &[Vec<String>]) -> CompileResult<()> {
    loop {
        match e {
            Expr::DynamicImport(a) | Expr::Unary(_, a) | Expr::Await(a) => e = a,
            Expr::PrivateIn { name, rhs } => {
                check_private_name_in_scope(name, scopes)?;
                e = rhs;
            }
            Expr::Binary(_, a, b) | Expr::Logical(_, a, b) => {
                validate_expr_private_names(b, scopes)?;
                e = a;
            }
            Expr::Assign { left, right, .. } => {
                validate_target_private_names(left, scopes)?;
                e = right;
            }
            Expr::Conditional { test, cons, alt } => {
                validate_expr_private_names(test, scopes)?;
                validate_expr_private_names(cons, scopes)?;
                e = alt;
            }
            Expr::Member { obj, prop, .. } => {
                match prop {
                    MemberProp::Named(_) => {}
                    MemberProp::Computed(x) => validate_expr_private_names(x, scopes)?,
                    MemberProp::Private(name) => check_private_name_in_scope(name, scopes)?,
                }
                e = obj;
            }
            Expr::Call { callee, args, .. } | Expr::New { callee, args } => {
                for a in args {
                    let (CallArg::Expr(x) | CallArg::Spread(x)) = a;
                    validate_expr_private_names(x, scopes)?;
                }
                e = callee;
            }
            Expr::Yield { arg: Some(a), .. } | Expr::SuperMember(MemberProp::Computed(a)) => e = a,
            Expr::Null
            | Expr::Bool(_)
            | Expr::Number(_)
            | Expr::BigInt(_)
            | Expr::Str(_)
            | Expr::RegExp { .. }
            | Expr::This
            | Expr::NewTarget
            | Expr::ImportMeta
            | Expr::Ident(_)
            | Expr::Yield { arg: None, .. }
            | Expr::SuperMember(MemberProp::Named(_)) => return Ok(()),
            Expr::Function(f) | Expr::Arrow(f) => return validate_func_private_names(f, scopes),
            Expr::Class(c) => return validate_class_private_names(c, scopes),
            Expr::Update { target, .. } => return validate_target_private_names(target, scopes),
            Expr::Sequence(es) | Expr::Template { exprs: es, .. } => {
                for x in es {
                    validate_expr_private_names(x, scopes)?;
                }
                return Ok(());
            }
            Expr::Array(es) => {
                for item in es {
                    if let ArrayElem::Expr(x) | ArrayElem::Spread(x) = item {
                        validate_expr_private_names(x, scopes)?;
                    }
                }
                return Ok(());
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
                return Ok(());
            }
            Expr::TaggedTemplate { tag, exprs, .. } => {
                for x in exprs {
                    validate_expr_private_names(x, scopes)?;
                }
                e = tag;
            }
            Expr::SuperCall(args) => {
                for a in args {
                    let (CallArg::Expr(x) | CallArg::Spread(x)) = a;
                    validate_expr_private_names(x, scopes)?;
                }
                return Ok(());
            }
            Expr::SuperMember(MemberProp::Private(name)) => {
                return Err(syntax_err(format!(
                    "Private field `{name}` cannot be accessed on `super`"
                )));
            }
        }
    }
}

pub(super) fn harvest_stmt_preparse(
    stmt: &Stmt,
    track_arrow_this: bool,
    acc: &mut PreParseAccum,
) -> CompileResult<()> {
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
) -> CompileResult<()> {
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
) -> CompileResult<()> {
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
) -> CompileResult<()> {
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
) -> CompileResult<()> {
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
    mut e: &Expr,
    track_arrow_this: bool,
    acc: &mut PreParseAccum,
) -> CompileResult<()> {
    loop {
        match e {
            Expr::DynamicImport(a)
            | Expr::Unary(_, a)
            | Expr::Await(a)
            | Expr::Yield { arg: Some(a), .. }
            | Expr::SuperMember(MemberProp::Computed(a)) => e = a,
            Expr::PrivateIn { name, rhs } => {
                acc.private_refs.insert(name.clone());
                e = rhs;
            }
            Expr::Binary(_, a, b) | Expr::Logical(_, a, b) => {
                harvest_expr_preparse(b, track_arrow_this, acc)?;
                e = a;
            }
            Expr::Assign { left, right, .. } => {
                harvest_target_preparse(left, track_arrow_this, acc)?;
                e = right;
            }
            Expr::Conditional { test, cons, alt } => {
                harvest_expr_preparse(test, track_arrow_this, acc)?;
                harvest_expr_preparse(cons, track_arrow_this, acc)?;
                e = alt;
            }
            Expr::Member { obj, prop, .. } => {
                match prop {
                    MemberProp::Computed(x) => harvest_expr_preparse(x, track_arrow_this, acc)?,
                    MemberProp::Private(name) => {
                        acc.private_refs.insert(name.clone());
                    }
                    MemberProp::Named(_) => {}
                }
                e = obj;
            }
            Expr::Call {
                callee,
                args,
                optional,
            } => {
                if !optional && matches!(callee.as_ref(), Expr::Ident(n) if n == "eval") {
                    acc.has_direct_eval = true;
                }
                for a in args {
                    let (CallArg::Expr(x) | CallArg::Spread(x)) = a;
                    harvest_expr_preparse(x, track_arrow_this, acc)?;
                }
                e = callee;
            }
            Expr::New { callee, args } => {
                for a in args {
                    let (CallArg::Expr(x) | CallArg::Spread(x)) = a;
                    harvest_expr_preparse(x, track_arrow_this, acc)?;
                }
                e = callee;
            }
            Expr::Null
            | Expr::Bool(_)
            | Expr::Number(_)
            | Expr::BigInt(_)
            | Expr::Str(_)
            | Expr::RegExp { .. }
            | Expr::NewTarget
            | Expr::ImportMeta
            | Expr::Yield { arg: None, .. }
            | Expr::SuperMember(_) => return Ok(()),
            Expr::This => {
                if track_arrow_this {
                    acc.arrow_uses_this = true;
                }
                return Ok(());
            }
            Expr::Ident(n) => {
                if n == "arguments" {
                    acc.uses_arguments = true;
                }
                acc.free_idents.insert(n.clone());
                return Ok(());
            }
            Expr::Function(f) | Expr::Arrow(f) => {
                return harvest_func_preparse(f, track_arrow_this, acc);
            }
            Expr::Class(c) => return harvest_class_preparse(c, track_arrow_this, acc),
            Expr::Update { target, .. } => {
                return harvest_target_preparse(target, track_arrow_this, acc);
            }
            Expr::Sequence(es) | Expr::Template { exprs: es, .. } => {
                for x in es {
                    harvest_expr_preparse(x, track_arrow_this, acc)?;
                }
                return Ok(());
            }
            Expr::Array(elems) => {
                for el in elems {
                    if let ArrayElem::Expr(x) | ArrayElem::Spread(x) = el {
                        harvest_expr_preparse(x, track_arrow_this, acc)?;
                    }
                }
                return Ok(());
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
                            return Err(syntax_err("invalid shorthand property initializer"));
                        }
                    }
                }
                return Ok(());
            }
            Expr::TaggedTemplate { tag, exprs, .. } => {
                for x in exprs {
                    harvest_expr_preparse(x, track_arrow_this, acc)?;
                }
                e = tag;
            }
            Expr::SuperCall(args) => {
                for a in args {
                    let (CallArg::Expr(x) | CallArg::Spread(x)) = a;
                    harvest_expr_preparse(x, track_arrow_this, acc)?;
                }
                return Ok(());
            }
        }
    }
}

#[cfg(test)]
mod preparse_tests {
    use super::super::*;
    use crate::ast::Expr;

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
