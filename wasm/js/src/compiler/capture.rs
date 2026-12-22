//! AST capture, hoisting, identifier-reference, and direct-`eval` static analysis.

use crate::ast::{
    ArrayElem, AssignTarget, CallArg, ClassElem, ClassNode, ExportDefaultKind, Expr, ForEachLeft,
    ForInit, FuncNode, MemberProp, ObjProp, Pattern, PropKey, Stmt, VarKind,
};
use crate::fxhash::FxHashSet as HashSet;

pub(super) fn collect_captures_in_stmt(
    stmt: &Stmt,
    in_nested: bool,
    out: &mut HashSet<String>,
    arrow_this: &mut bool,
) {
    match stmt {
        Stmt::Empty | Stmt::Break(_) | Stmt::Continue(_) => {}
        Stmt::Expr(e) | Stmt::Throw(e) => {
            collect_captures_in_expr(e, in_nested, out, arrow_this);
        }
        Stmt::Return(e) => {
            if let Some(e) = e {
                collect_captures_in_expr(e, in_nested, out, arrow_this);
            }
        }
        Stmt::Block(list) => {
            for s in list {
                collect_captures_in_stmt(s, in_nested, out, arrow_this);
            }
        }
        Stmt::VarDecl { decls, .. } => {
            for d in decls {
                collect_captures_in_pattern(&d.pat, in_nested, out, arrow_this);
                if let Some(e) = &d.init {
                    collect_captures_in_expr(e, in_nested, out, arrow_this);
                }
            }
        }
        Stmt::If { test, cons, alt } => {
            collect_captures_in_expr(test, in_nested, out, arrow_this);
            collect_captures_in_stmt(cons, in_nested, out, arrow_this);
            if let Some(a) = alt {
                collect_captures_in_stmt(a, in_nested, out, arrow_this);
            }
        }
        Stmt::While { test, body } | Stmt::DoWhile { body, test } => {
            collect_captures_in_expr(test, in_nested, out, arrow_this);
            collect_captures_in_stmt(body, in_nested, out, arrow_this);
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
                            collect_captures_in_pattern(&d.pat, in_nested, out, arrow_this);
                            if let Some(e) = &d.init {
                                collect_captures_in_expr(e, in_nested, out, arrow_this);
                            }
                        }
                    }
                    ForInit::Expr(e) => collect_captures_in_expr(e, in_nested, out, arrow_this),
                }
            }
            if let Some(t) = test {
                collect_captures_in_expr(t, in_nested, out, arrow_this);
            }
            if let Some(u) = update {
                collect_captures_in_expr(u, in_nested, out, arrow_this);
            }
            collect_captures_in_stmt(body, in_nested, out, arrow_this);
        }
        Stmt::ForIn { left, right, body }
        | Stmt::ForOf {
            left, right, body, ..
        } => {
            match left {
                ForEachLeft::Var(_, p) => {
                    collect_captures_in_pattern(p, in_nested, out, arrow_this);
                }
                ForEachLeft::Target(t) => collect_captures_in_target(t, in_nested, out, arrow_this),
            }
            collect_captures_in_expr(right, in_nested, out, arrow_this);
            collect_captures_in_stmt(body, in_nested, out, arrow_this);
        }
        Stmt::Switch { disc, cases } => {
            collect_captures_in_expr(disc, in_nested, out, arrow_this);
            for c in cases {
                if let Some(t) = &c.test {
                    collect_captures_in_expr(t, in_nested, out, arrow_this);
                }
                for s in &c.body {
                    collect_captures_in_stmt(s, in_nested, out, arrow_this);
                }
            }
        }
        Stmt::Labeled { body, .. } => collect_captures_in_stmt(body, in_nested, out, arrow_this),
        Stmt::Try {
            body,
            catch,
            finally,
        } => {
            for s in body {
                collect_captures_in_stmt(s, in_nested, out, arrow_this);
            }
            if let Some((pat, cbody)) = catch {
                if let Some(p) = pat {
                    collect_captures_in_pattern(p, in_nested, out, arrow_this);
                }
                for s in cbody {
                    collect_captures_in_stmt(s, in_nested, out, arrow_this);
                }
            }
            if let Some(fbody) = finally {
                for s in fbody {
                    collect_captures_in_stmt(s, in_nested, out, arrow_this);
                }
            }
        }
        Stmt::FuncDecl(f) => collect_captures_in_func(f, out, arrow_this),
        Stmt::ClassDecl(c) => collect_captures_in_class(c, in_nested, out, arrow_this),
        Stmt::ImportDecl { .. } | Stmt::ExportAll { .. } => {}
        Stmt::ExportNamed { decl, .. } => {
            if let Some(d) = decl {
                collect_captures_in_stmt(d, in_nested, out, arrow_this);
            }
        }
        Stmt::ExportDefault(kind) => match kind.as_ref() {
            ExportDefaultKind::Func(f) => collect_captures_in_func(f, out, arrow_this),
            ExportDefaultKind::Class(c) => collect_captures_in_class(c, in_nested, out, arrow_this),
            ExportDefaultKind::Expr(e) => collect_captures_in_expr(e, in_nested, out, arrow_this),
        },
    }
}

pub(super) fn collect_captures_in_func(
    f: &FuncNode,
    out: &mut HashSet<String>,
    arrow_this: &mut bool,
) {
    let mut inner_this = false;
    for p in &f.params {
        collect_captures_in_pattern_nested(p, out, &mut inner_this);
    }
    if let Some(r) = &f.rest {
        collect_captures_in_pattern_nested(r, out, &mut inner_this);
    }
    if let Some(lazy) = &f.lazy {
        for name in &lazy.free_idents {
            out.insert(name.clone());
        }
        if lazy.arrow_uses_this {
            inner_this = true;
        }
    } else {
        for s in &f.body {
            collect_captures_in_stmt(s, true, out, &mut inner_this);
        }
    }
    if f.is_arrow && inner_this {
        *arrow_this = true;
    }
}

pub(super) fn collect_captures_in_class(
    c: &ClassNode,
    in_nested: bool,
    out: &mut HashSet<String>,
    arrow_this: &mut bool,
) {
    if let Some(sup) = &c.super_class {
        collect_captures_in_expr(sup, in_nested, out, arrow_this);
        out.insert("$super".to_owned());
    }
    if let Some(ctor) = &c.constructor {
        collect_captures_in_func(ctor, out, arrow_this);
    }
    for el in &c.elems {
        match el {
            ClassElem::Method { key, func, .. } => {
                if let PropKey::Computed(e) = key {
                    collect_captures_in_expr(e, in_nested, out, arrow_this);
                }
                collect_captures_in_func(func, out, arrow_this);
            }
            ClassElem::Field { key, init, .. } => {
                if let PropKey::Computed(e) = key {
                    collect_captures_in_expr(e, in_nested, out, arrow_this);
                }
                if let Some(expr) = init {
                    let mut dummy_this = false;
                    collect_captures_in_expr(expr, true, out, &mut dummy_this);
                }
            }
            ClassElem::StaticBlock(stmts) => {
                let mut dummy_this = false;
                for s in stmts {
                    collect_captures_in_stmt(s, true, out, &mut dummy_this);
                }
            }
        }
    }
}

pub(super) fn collect_captures_in_pattern(
    pat: &Pattern,
    in_nested: bool,
    out: &mut HashSet<String>,
    arrow_this: &mut bool,
) {
    match pat {
        Pattern::Ident(_) => {}
        Pattern::Member { obj, prop } => {
            collect_captures_in_expr(obj, in_nested, out, arrow_this);
            if let MemberProp::Computed(e) = prop {
                collect_captures_in_expr(e, in_nested, out, arrow_this);
            }
        }
        Pattern::Array { elems, rest } => {
            for p in elems.iter().flatten() {
                collect_captures_in_pattern(p, in_nested, out, arrow_this);
            }
            if let Some(r) = rest {
                collect_captures_in_pattern(r, in_nested, out, arrow_this);
            }
        }
        Pattern::Object { props, rest } => {
            for (k, p) in props {
                if let PropKey::Computed(e) = k {
                    collect_captures_in_expr(e, in_nested, out, arrow_this);
                }
                collect_captures_in_pattern(p, in_nested, out, arrow_this);
            }
            if let Some(r) = rest {
                collect_captures_in_pattern(r, in_nested, out, arrow_this);
            }
        }
        Pattern::Default { pat, default } => {
            collect_captures_in_pattern(pat, in_nested, out, arrow_this);
            collect_captures_in_expr(default, in_nested, out, arrow_this);
        }
    }
}

pub(super) fn collect_captures_in_pattern_nested(
    pat: &Pattern,
    out: &mut HashSet<String>,
    arrow_this: &mut bool,
) {
    match pat {
        Pattern::Ident(n) => {
            out.insert(n.clone());
        }
        Pattern::Member { obj, prop } => {
            collect_captures_in_expr(obj, true, out, arrow_this);
            if let MemberProp::Computed(e) = prop {
                collect_captures_in_expr(e, true, out, arrow_this);
            }
        }
        Pattern::Array { elems, rest } => {
            for p in elems.iter().flatten() {
                collect_captures_in_pattern_nested(p, out, arrow_this);
            }
            if let Some(r) = rest {
                collect_captures_in_pattern_nested(r, out, arrow_this);
            }
        }
        Pattern::Object { props, rest } => {
            for (k, p) in props {
                if let PropKey::Computed(e) = k {
                    collect_captures_in_expr(e, true, out, arrow_this);
                }
                collect_captures_in_pattern_nested(p, out, arrow_this);
            }
            if let Some(r) = rest {
                collect_captures_in_pattern_nested(r, out, arrow_this);
            }
        }
        Pattern::Default { pat, default } => {
            collect_captures_in_pattern_nested(pat, out, arrow_this);
            collect_captures_in_expr(default, true, out, arrow_this);
        }
    }
}

pub(super) fn collect_captures_in_target(
    target: &AssignTarget,
    in_nested: bool,
    out: &mut HashSet<String>,
    arrow_this: &mut bool,
) {
    match target {
        AssignTarget::Ident(n) => {
            if in_nested {
                out.insert(n.clone());
            }
        }
        AssignTarget::Member { obj, prop } => {
            collect_captures_in_expr(obj, in_nested, out, arrow_this);
            if let MemberProp::Computed(e) = prop {
                collect_captures_in_expr(e, in_nested, out, arrow_this);
            }
        }
        AssignTarget::Pattern(p) => {
            if in_nested {
                collect_captures_in_pattern_nested(p, out, arrow_this);
            } else {
                collect_captures_in_pattern(p, false, out, arrow_this);
            }
        }
    }
}

pub(super) fn collect_captures_in_expr(
    mut expr: &Expr,
    in_nested: bool,
    out: &mut HashSet<String>,
    arrow_this: &mut bool,
) {
    loop {
        match expr {
            Expr::DynamicImport(e) | Expr::Unary(_, e) | Expr::Await(e) => expr = e,
            Expr::Yield { arg: Some(e), .. } | Expr::SuperMember(MemberProp::Computed(e)) => {
                if matches!(expr, Expr::SuperMember(_)) {
                    out.insert("$super".to_owned());
                    if in_nested {
                        *arrow_this = true;
                    }
                }
                expr = e;
            }
            Expr::Binary(_, a, b) | Expr::Logical(_, a, b) => {
                collect_captures_in_expr(b, in_nested, out, arrow_this);
                expr = a;
            }
            Expr::Member { obj, prop, .. } => {
                match prop {
                    MemberProp::Computed(e) => {
                        collect_captures_in_expr(e, in_nested, out, arrow_this);
                    }
                    MemberProp::Private(name) => {
                        out.insert(format!("\0priv:{name}"));
                    }
                    MemberProp::Named(_) => {}
                }
                expr = obj;
            }
            Expr::Call { callee, args, .. } | Expr::New { callee, args } => {
                for a in args {
                    let (CallArg::Expr(e) | CallArg::Spread(e)) = a;
                    collect_captures_in_expr(e, in_nested, out, arrow_this);
                }
                expr = callee;
            }
            Expr::Assign { left, right, .. } => {
                collect_captures_in_target(left, in_nested, out, arrow_this);
                expr = right;
            }
            Expr::Conditional { test, cons, alt } => {
                collect_captures_in_expr(test, in_nested, out, arrow_this);
                collect_captures_in_expr(cons, in_nested, out, arrow_this);
                expr = alt;
            }
            Expr::PrivateIn { name, rhs } => {
                out.insert(format!("\0priv:{name}"));
                expr = rhs;
            }
            Expr::TaggedTemplate { tag, exprs, .. } => {
                for e in exprs {
                    collect_captures_in_expr(e, in_nested, out, arrow_this);
                }
                expr = tag;
            }
            Expr::Null
            | Expr::Bool(_)
            | Expr::Number(_)
            | Expr::BigInt(_)
            | Expr::Str(_)
            | Expr::RegExp { .. }
            | Expr::ImportMeta
            | Expr::Yield { arg: None, .. } => return,
            Expr::This => {
                if in_nested {
                    *arrow_this = true;
                }
                return;
            }
            Expr::NewTarget => {
                if in_nested {
                    out.insert("$new_target".to_owned());
                }
                return;
            }
            Expr::Ident(n) => {
                if in_nested {
                    out.insert(n.clone());
                }
                return;
            }
            Expr::Array(elems) => {
                for el in elems {
                    if let ArrayElem::Expr(e) | ArrayElem::Spread(e) = el {
                        collect_captures_in_expr(e, in_nested, out, arrow_this);
                    }
                }
                return;
            }
            Expr::Object(props) => {
                for p in props {
                    match p {
                        ObjProp::Prop(k, v) => {
                            if let PropKey::Computed(e) = k {
                                collect_captures_in_expr(e, in_nested, out, arrow_this);
                            }
                            collect_captures_in_expr(v, in_nested, out, arrow_this);
                        }
                        ObjProp::Method(k, f) | ObjProp::Getter(k, f) | ObjProp::Setter(k, f) => {
                            if let PropKey::Computed(e) = k {
                                collect_captures_in_expr(e, in_nested, out, arrow_this);
                            }
                            collect_captures_in_func(f, out, arrow_this);
                        }
                        ObjProp::Spread(e) | ObjProp::CoverInit(_, e) => {
                            collect_captures_in_expr(e, in_nested, out, arrow_this);
                        }
                    }
                }
                return;
            }
            Expr::Template { exprs, .. } | Expr::Sequence(exprs) => {
                for e in exprs {
                    collect_captures_in_expr(e, in_nested, out, arrow_this);
                }
                return;
            }
            Expr::Function(f) | Expr::Arrow(f) => {
                collect_captures_in_func(f, out, arrow_this);
                return;
            }
            Expr::Class(c) => {
                collect_captures_in_class(c, in_nested, out, arrow_this);
                return;
            }
            Expr::Update { target, .. } => {
                collect_captures_in_target(target, in_nested, out, arrow_this);
                return;
            }
            Expr::SuperCall(args) => {
                out.insert("$super".to_owned());
                if in_nested {
                    *arrow_this = true;
                    out.insert("$new_target".to_owned());
                }
                for a in args {
                    let (CallArg::Expr(e) | CallArg::Spread(e)) = a;
                    collect_captures_in_expr(e, in_nested, out, arrow_this);
                }
                return;
            }
            Expr::SuperMember(_) => {
                out.insert("$super".to_owned());
                if in_nested {
                    *arrow_this = true;
                }
                return;
            }
        }
    }
}

pub(super) fn pattern_references_ident(pat: &Pattern, target: &str) -> bool {
    match pat {
        Pattern::Ident(n) => n == target,
        Pattern::Member { obj, prop } => {
            expr_references_ident(obj, target)
                || matches!(prop, MemberProp::Computed(e) if expr_references_ident(e, target))
        }
        Pattern::Default { pat, default } => {
            pattern_references_ident(pat, target) || expr_references_ident(default, target)
        }
        Pattern::Array { elems, rest } => {
            elems
                .iter()
                .flatten()
                .any(|p| pattern_references_ident(p, target))
                || rest
                    .as_deref()
                    .is_some_and(|p| pattern_references_ident(p, target))
        }
        Pattern::Object { props, rest } => {
            props.iter().any(|(k, p)| {
                matches!(k, PropKey::Computed(e) if expr_references_ident(e, target))
                    || pattern_references_ident(p, target)
            }) || rest
                .as_deref()
                .is_some_and(|p| pattern_references_ident(p, target))
        }
    }
}

pub(super) fn assign_target_references_ident(t: &AssignTarget, target: &str) -> bool {
    match t {
        AssignTarget::Ident(n) => n == target,
        AssignTarget::Member { obj, prop } => {
            expr_references_ident(obj, target)
                || matches!(prop, MemberProp::Computed(e) if expr_references_ident(e, target))
        }
        AssignTarget::Pattern(p) => pattern_references_ident(p, target),
    }
}

pub(super) fn stmts_reference_ident(stmts: &[Stmt], target: &str) -> bool {
    stmts.iter().any(|s| stmt_references_ident(s, target))
}

pub(super) fn stmt_references_ident(stmt: &Stmt, target: &str) -> bool {
    match stmt {
        Stmt::Empty | Stmt::Break(_) | Stmt::Continue(_) | Stmt::FuncDecl(_) => false,
        Stmt::Expr(e) | Stmt::Throw(e) => expr_references_ident(e, target),
        Stmt::Return(e) => e.as_ref().is_some_and(|e| expr_references_ident(e, target)),
        Stmt::Block(list) => stmts_reference_ident(list, target),
        Stmt::VarDecl { decls, .. } => decls.iter().any(|d| {
            pattern_references_ident(&d.pat, target)
                || d.init
                    .as_ref()
                    .is_some_and(|e| expr_references_ident(e, target))
        }),
        Stmt::If { test, cons, alt } => {
            expr_references_ident(test, target)
                || stmt_references_ident(cons, target)
                || alt
                    .as_ref()
                    .is_some_and(|a| stmt_references_ident(a, target))
        }
        Stmt::While { test, body } | Stmt::DoWhile { body, test } => {
            expr_references_ident(test, target) || stmt_references_ident(body, target)
        }
        Stmt::For {
            init,
            test,
            update,
            body,
        } => {
            let init_hit = match init.as_deref() {
                Some(ForInit::Var(_, ds)) => ds.iter().any(|d| {
                    pattern_references_ident(&d.pat, target)
                        || d.init
                            .as_ref()
                            .is_some_and(|e| expr_references_ident(e, target))
                }),
                Some(ForInit::Expr(e)) => expr_references_ident(e, target),
                None => false,
            };
            init_hit
                || test
                    .as_ref()
                    .is_some_and(|e| expr_references_ident(e, target))
                || update
                    .as_ref()
                    .is_some_and(|e| expr_references_ident(e, target))
                || stmt_references_ident(body, target)
        }
        Stmt::ForIn { left, right, body }
        | Stmt::ForOf {
            left, right, body, ..
        } => {
            let left_hit = match left {
                ForEachLeft::Var(_, p) => pattern_references_ident(p, target),
                ForEachLeft::Target(t) => assign_target_references_ident(t, target),
            };
            left_hit || expr_references_ident(right, target) || stmt_references_ident(body, target)
        }
        Stmt::Switch { disc, cases } => {
            expr_references_ident(disc, target)
                || cases.iter().any(|c| {
                    c.test
                        .as_ref()
                        .is_some_and(|e| expr_references_ident(e, target))
                        || stmts_reference_ident(&c.body, target)
                })
        }
        Stmt::Labeled { body, .. } => stmt_references_ident(body, target),
        Stmt::Try {
            body,
            catch,
            finally,
        } => {
            stmts_reference_ident(body, target)
                || catch
                    .as_ref()
                    .is_some_and(|(_, b)| stmts_reference_ident(b, target))
                || finally
                    .as_ref()
                    .is_some_and(|b| stmts_reference_ident(b, target))
        }
        Stmt::ClassDecl(c) => c
            .super_class
            .as_ref()
            .is_some_and(|e| expr_references_ident(e, target)),
        Stmt::ImportDecl { .. } | Stmt::ExportAll { .. } => false,
        Stmt::ExportNamed { decl, .. } => decl
            .as_deref()
            .is_some_and(|d| stmt_references_ident(d, target)),
        Stmt::ExportDefault(kind) => match kind.as_ref() {
            ExportDefaultKind::Func(_) => false,
            ExportDefaultKind::Class(c) => c
                .super_class
                .as_ref()
                .is_some_and(|e| expr_references_ident(e, target)),
            ExportDefaultKind::Expr(e) => expr_references_ident(e, target),
        },
    }
}

pub(super) fn expr_references_ident(mut expr: &Expr, target: &str) -> bool {
    loop {
        match expr {
            Expr::DynamicImport(e)
            | Expr::Unary(_, e)
            | Expr::PrivateIn { rhs: e, .. }
            | Expr::Await(e)
            | Expr::Yield { arg: Some(e), .. }
            | Expr::SuperMember(MemberProp::Computed(e)) => expr = e,
            Expr::Binary(_, a, b) | Expr::Logical(_, a, b) => {
                if expr_references_ident(b, target) {
                    return true;
                }
                expr = a;
            }
            Expr::Member { obj, prop, .. } => {
                if matches!(prop, MemberProp::Computed(e) if expr_references_ident(e, target)) {
                    return true;
                }
                expr = obj;
            }
            Expr::Call { callee, args, .. } | Expr::New { callee, args } => {
                if args.iter().any(|a| match a {
                    CallArg::Expr(e) | CallArg::Spread(e) => expr_references_ident(e, target),
                }) {
                    return true;
                }
                expr = callee;
            }
            Expr::Assign { left, right, .. } => {
                if assign_target_references_ident(left, target) {
                    return true;
                }
                expr = right;
            }
            Expr::Conditional { test, cons, alt } => {
                if expr_references_ident(test, target) || expr_references_ident(cons, target) {
                    return true;
                }
                expr = alt;
            }
            Expr::Ident(n) => return n == target,
            Expr::Null
            | Expr::Bool(_)
            | Expr::Number(_)
            | Expr::BigInt(_)
            | Expr::Str(_)
            | Expr::RegExp { .. }
            | Expr::This
            | Expr::NewTarget
            | Expr::ImportMeta
            | Expr::Function(_)
            | Expr::Yield { arg: None, .. }
            | Expr::SuperMember(MemberProp::Named(_) | MemberProp::Private(_)) => return false,
            Expr::Arrow(f) => {
                return f
                    .lazy
                    .as_ref()
                    .is_some_and(|l| l.free_idents.iter().any(|n| n == target))
                    || stmts_reference_ident(&f.body, target);
            }
            Expr::Class(c) => {
                return c
                    .super_class
                    .as_ref()
                    .is_some_and(|e| expr_references_ident(e, target));
            }
            Expr::Array(es) => {
                return es.iter().any(|el| {
                    matches!(el, ArrayElem::Expr(e) | ArrayElem::Spread(e) if expr_references_ident(e, target))
                });
            }
            Expr::Object(ps) => {
                return ps.iter().any(|p| match p {
                    ObjProp::Prop(k, e) => {
                        matches!(k, PropKey::Computed(ke) if expr_references_ident(ke, target))
                            || expr_references_ident(e, target)
                    }
                    ObjProp::Method(k, _) | ObjProp::Getter(k, _) | ObjProp::Setter(k, _) => {
                        matches!(k, PropKey::Computed(ke) if expr_references_ident(ke, target))
                    }
                    ObjProp::Spread(e) | ObjProp::CoverInit(_, e) => {
                        expr_references_ident(e, target)
                    }
                });
            }
            Expr::Template { exprs, .. } | Expr::Sequence(exprs) => {
                return exprs.iter().any(|e| expr_references_ident(e, target));
            }
            Expr::TaggedTemplate { tag, exprs, .. } => {
                if exprs.iter().any(|e| expr_references_ident(e, target)) {
                    return true;
                }
                expr = tag;
            }
            Expr::Update { target: t, .. } => return assign_target_references_ident(t, target),
            Expr::SuperCall(args) => {
                return args.iter().any(|a| match a {
                    CallArg::Expr(e) | CallArg::Spread(e) => expr_references_ident(e, target),
                });
            }
        }
    }
}

pub(super) fn stmts_have_direct_eval(stmts: &[Stmt]) -> bool {
    stmts.iter().any(stmt_has_direct_eval)
}

pub(super) fn pattern_has_direct_eval(pat: &Pattern) -> bool {
    match pat {
        Pattern::Ident(_) => false,
        Pattern::Member { obj, prop } => {
            expr_has_direct_eval(obj)
                || matches!(prop, MemberProp::Computed(e) if expr_has_direct_eval(e))
        }
        Pattern::Default { pat, default } => {
            pattern_has_direct_eval(pat) || expr_has_direct_eval(default)
        }
        Pattern::Array { elems, rest } => {
            elems.iter().flatten().any(pattern_has_direct_eval)
                || rest.as_deref().is_some_and(pattern_has_direct_eval)
        }
        Pattern::Object { props, rest } => {
            props.iter().any(|(k, p)| {
                matches!(k, PropKey::Computed(e) if expr_has_direct_eval(e))
                    || pattern_has_direct_eval(p)
            }) || rest.as_deref().is_some_and(pattern_has_direct_eval)
        }
    }
}

pub(super) fn target_has_direct_eval(t: &AssignTarget) -> bool {
    match t {
        AssignTarget::Ident(_) => false,
        AssignTarget::Member { obj, prop } => {
            expr_has_direct_eval(obj)
                || matches!(prop, MemberProp::Computed(e) if expr_has_direct_eval(e))
        }
        AssignTarget::Pattern(p) => pattern_has_direct_eval(p),
    }
}

pub(super) fn func_has_direct_eval(f: &FuncNode) -> bool {
    f.params.iter().any(pattern_has_direct_eval)
        || f.rest.as_deref().is_some_and(pattern_has_direct_eval)
        || f.lazy.as_ref().is_some_and(|l| l.has_direct_eval)
        || stmts_have_direct_eval(&f.body)
}

pub(super) fn class_has_direct_eval(c: &ClassNode) -> bool {
    c.super_class.as_deref().is_some_and(expr_has_direct_eval)
        || c.constructor.as_ref().is_some_and(func_has_direct_eval)
        || c.elems.iter().any(|el| match el {
            ClassElem::Method { key, func, .. } => {
                matches!(key, PropKey::Computed(e) if expr_has_direct_eval(e))
                    || func_has_direct_eval(func)
            }
            ClassElem::Field { key, init, .. } => {
                matches!(key, PropKey::Computed(e) if expr_has_direct_eval(e))
                    || init.as_ref().is_some_and(expr_has_direct_eval)
            }
            ClassElem::StaticBlock(stmts) => stmts_have_direct_eval(stmts),
        })
}

pub(super) fn stmt_has_direct_eval(stmt: &Stmt) -> bool {
    match stmt {
        Stmt::Empty | Stmt::Break(_) | Stmt::Continue(_) => false,
        Stmt::Expr(e) | Stmt::Throw(e) => expr_has_direct_eval(e),
        Stmt::Return(e) => e.as_ref().is_some_and(expr_has_direct_eval),
        Stmt::Block(ss) => stmts_have_direct_eval(ss),
        Stmt::VarDecl { decls, .. } => decls.iter().any(|d| {
            pattern_has_direct_eval(&d.pat) || d.init.as_ref().is_some_and(expr_has_direct_eval)
        }),
        Stmt::If { test, cons, alt } => {
            expr_has_direct_eval(test)
                || stmt_has_direct_eval(cons)
                || alt.as_deref().is_some_and(stmt_has_direct_eval)
        }
        Stmt::While { test, body } | Stmt::DoWhile { body, test } => {
            expr_has_direct_eval(test) || stmt_has_direct_eval(body)
        }
        Stmt::For {
            init,
            test,
            update,
            body,
        } => {
            let init_hit = match init.as_deref() {
                Some(ForInit::Var(_, ds)) => ds.iter().any(|d| {
                    pattern_has_direct_eval(&d.pat)
                        || d.init.as_ref().is_some_and(expr_has_direct_eval)
                }),
                Some(ForInit::Expr(e)) => expr_has_direct_eval(e),
                None => false,
            };
            init_hit
                || test.as_deref().is_some_and(expr_has_direct_eval)
                || update.as_deref().is_some_and(expr_has_direct_eval)
                || stmt_has_direct_eval(body)
        }
        Stmt::ForIn { left, right, body }
        | Stmt::ForOf {
            left, right, body, ..
        } => {
            let left_hit = match left {
                ForEachLeft::Var(_, p) => pattern_has_direct_eval(p),
                ForEachLeft::Target(t) => target_has_direct_eval(t),
            };
            left_hit || expr_has_direct_eval(right) || stmt_has_direct_eval(body)
        }
        Stmt::Switch { disc, cases } => {
            expr_has_direct_eval(disc)
                || cases.iter().any(|c| {
                    c.test.as_ref().is_some_and(expr_has_direct_eval)
                        || stmts_have_direct_eval(&c.body)
                })
        }
        Stmt::Labeled { body, .. } => stmt_has_direct_eval(body),
        Stmt::Try {
            body,
            catch,
            finally,
        } => {
            stmts_have_direct_eval(body)
                || catch.as_ref().is_some_and(|(p, b)| {
                    p.as_ref().is_some_and(pattern_has_direct_eval) || stmts_have_direct_eval(b)
                })
                || finally.as_deref().is_some_and(stmts_have_direct_eval)
        }
        Stmt::FuncDecl(f) => func_has_direct_eval(f),
        Stmt::ClassDecl(c) => class_has_direct_eval(c),
        Stmt::ImportDecl { .. } | Stmt::ExportAll { .. } => false,
        Stmt::ExportNamed { decl, .. } => decl.as_deref().is_some_and(stmt_has_direct_eval),
        Stmt::ExportDefault(kind) => match kind.as_ref() {
            ExportDefaultKind::Func(f) => func_has_direct_eval(f),
            ExportDefaultKind::Class(c) => class_has_direct_eval(c),
            ExportDefaultKind::Expr(e) => expr_has_direct_eval(e),
        },
    }
}

pub(super) fn expr_has_direct_eval(mut expr: &Expr) -> bool {
    loop {
        match expr {
            Expr::DynamicImport(e)
            | Expr::Unary(_, e)
            | Expr::Await(e)
            | Expr::PrivateIn { rhs: e, .. }
            | Expr::Yield { arg: Some(e), .. }
            | Expr::SuperMember(MemberProp::Computed(e)) => expr = e,
            Expr::Binary(_, a, b) | Expr::Logical(_, a, b) => {
                if expr_has_direct_eval(b) {
                    return true;
                }
                expr = a;
            }
            Expr::Member { obj, prop, .. } => {
                if matches!(prop, MemberProp::Computed(e) if expr_has_direct_eval(e)) {
                    return true;
                }
                expr = obj;
            }
            Expr::Call {
                callee,
                args,
                optional,
            } => {
                if !*optional && matches!(callee.as_ref(), Expr::Ident(n) if n == "eval") {
                    return true;
                }
                if args.iter().any(|a| match a {
                    CallArg::Expr(e) | CallArg::Spread(e) => expr_has_direct_eval(e),
                }) {
                    return true;
                }
                expr = callee;
            }
            Expr::New { callee, args } => {
                if args.iter().any(|a| match a {
                    CallArg::Expr(e) | CallArg::Spread(e) => expr_has_direct_eval(e),
                }) {
                    return true;
                }
                expr = callee;
            }
            Expr::Assign { left, right, .. } => {
                if target_has_direct_eval(left) {
                    return true;
                }
                expr = right;
            }
            Expr::Conditional { test, cons, alt } => {
                if expr_has_direct_eval(test) || expr_has_direct_eval(cons) {
                    return true;
                }
                expr = alt;
            }
            Expr::TaggedTemplate { tag, exprs, .. } => {
                if exprs.iter().any(expr_has_direct_eval) {
                    return true;
                }
                expr = tag;
            }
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
            | Expr::SuperMember(MemberProp::Named(_) | MemberProp::Private(_)) => return false,
            Expr::Function(f) | Expr::Arrow(f) => return func_has_direct_eval(f),
            Expr::Class(c) => return class_has_direct_eval(c),
            Expr::Array(es) => {
                return es.iter().any(|el| {
                    matches!(el, ArrayElem::Expr(e) | ArrayElem::Spread(e) if expr_has_direct_eval(e))
                });
            }
            Expr::Object(ps) => {
                return ps.iter().any(|p| match p {
                    ObjProp::Prop(k, v) => {
                        matches!(k, PropKey::Computed(e) if expr_has_direct_eval(e))
                            || expr_has_direct_eval(v)
                    }
                    ObjProp::Method(k, f) | ObjProp::Getter(k, f) | ObjProp::Setter(k, f) => {
                        matches!(k, PropKey::Computed(e) if expr_has_direct_eval(e))
                            || func_has_direct_eval(f)
                    }
                    ObjProp::Spread(e) | ObjProp::CoverInit(_, e) => expr_has_direct_eval(e),
                });
            }
            Expr::Template { exprs, .. } | Expr::Sequence(exprs) => {
                return exprs.iter().any(expr_has_direct_eval);
            }
            Expr::Update { target, .. } => return target_has_direct_eval(target),
            Expr::SuperCall(args) => {
                return args.iter().any(|a| match a {
                    CallArg::Expr(e) | CallArg::Spread(e) => expr_has_direct_eval(e),
                });
            }
        }
    }
}

pub(super) fn collect_pattern_names(pat: &Pattern, out: &mut Vec<String>) {
    match pat {
        Pattern::Ident(n) => out.push(n.clone()),
        Pattern::Member { .. } => {}
        Pattern::Array { elems, rest } => {
            for p in elems.iter().flatten() {
                collect_pattern_names(p, out);
            }
            if let Some(r) = rest {
                collect_pattern_names(r, out);
            }
        }
        Pattern::Object { props, rest } => {
            for (_, p) in props {
                collect_pattern_names(p, out);
            }
            if let Some(r) = rest {
                collect_pattern_names(r, out);
            }
        }
        Pattern::Default { pat, .. } => collect_pattern_names(pat, out),
    }
}

pub(super) fn is_anonymous_fn_def(expr: &Expr) -> bool {
    match expr {
        Expr::Arrow(_) => true,
        Expr::Function(f) => f.name.is_none(),
        Expr::Class(c) => c.name.is_none(),
        _ => false,
    }
}

pub(super) fn pattern_has_default(pat: &Pattern) -> bool {
    match pat {
        Pattern::Ident(_) | Pattern::Member { .. } => false,
        Pattern::Default { .. } => true,
        Pattern::Array { elems, rest } => {
            elems.iter().flatten().any(pattern_has_default)
                || rest.as_deref().is_some_and(pattern_has_default)
        }
        Pattern::Object { props, rest } => {
            props.iter().any(|(_, p)| pattern_has_default(p))
                || rest.as_deref().is_some_and(pattern_has_default)
        }
    }
}

pub(super) fn collect_hoisted_vars_in_stmts(
    stmts: &[Stmt],
    vars: &mut Vec<String>,
    funcs: &mut Vec<FuncNode>,
) {
    for s in stmts {
        collect_hoisted_vars(s, vars, funcs, true);
    }
}

pub(super) fn collect_hoisted_vars(
    stmt: &Stmt,
    vars: &mut Vec<String>,
    funcs: &mut Vec<FuncNode>,
    top_level_of_fn: bool,
) {
    match stmt {
        Stmt::VarDecl {
            kind: VarKind::Var,
            decls,
        } => {
            for d in decls {
                collect_pattern_names(&d.pat, vars);
            }
        }
        Stmt::FuncDecl(f) if top_level_of_fn => {
            if let Some(name) = &f.name {
                vars.push(name.clone());
            }
            funcs.push(f.clone());
        }
        Stmt::Block(list) => {
            for s in list {
                collect_hoisted_vars(s, vars, funcs, false);
            }
        }
        Stmt::If { cons, alt, .. } => {
            collect_hoisted_vars(cons, vars, funcs, false);
            if let Some(a) = alt {
                collect_hoisted_vars(a, vars, funcs, false);
            }
        }
        Stmt::While { body, .. } | Stmt::DoWhile { body, .. } | Stmt::Labeled { body, .. } => {
            collect_hoisted_vars(body, vars, funcs, false);
        }
        Stmt::For { init, body, .. } => {
            if let Some(ForInit::Var(VarKind::Var, decls)) = init.as_deref() {
                for d in decls {
                    collect_pattern_names(&d.pat, vars);
                }
            }
            collect_hoisted_vars(body, vars, funcs, false);
        }
        Stmt::ForIn { left, body, .. } | Stmt::ForOf { left, body, .. } => {
            if let ForEachLeft::Var(VarKind::Var, pat) = left {
                collect_pattern_names(pat, vars);
            }
            collect_hoisted_vars(body, vars, funcs, false);
        }
        Stmt::Switch { cases, .. } => {
            for c in cases {
                for s in &c.body {
                    collect_hoisted_vars(s, vars, funcs, false);
                }
            }
        }
        Stmt::Try {
            body,
            catch,
            finally,
        } => {
            for s in body {
                collect_hoisted_vars(s, vars, funcs, false);
            }
            if let Some((_, cbody)) = catch {
                for s in cbody {
                    collect_hoisted_vars(s, vars, funcs, false);
                }
            }
            if let Some(fbody) = finally {
                for s in fbody {
                    collect_hoisted_vars(s, vars, funcs, false);
                }
            }
        }
        _ => {}
    }
}

pub(super) fn collect_block_lex_names(stmts: &[Stmt]) -> Vec<(String, bool, bool, Option<usize>)> {
    // Returns (name, is_const, is_func_decl, optional_decl_id_for_ident_declarator)
    let mut out = Vec::new();
    for s in stmts {
        match s {
            Stmt::VarDecl {
                kind: VarKind::Let,
                decls,
            } => {
                for d in decls {
                    if let Pattern::Ident(n) = &d.pat {
                        out.push((
                            n.clone(),
                            false,
                            false,
                            Some(super::num_analysis::decl_id(d)),
                        ));
                    } else {
                        let mut names = Vec::new();
                        collect_pattern_names(&d.pat, &mut names);
                        for n in names {
                            out.push((n, false, false, None));
                        }
                    }
                }
            }
            Stmt::VarDecl {
                kind: VarKind::Const,
                decls,
            } => {
                for d in decls {
                    if let Pattern::Ident(n) = &d.pat {
                        out.push((
                            n.clone(),
                            true,
                            false,
                            Some(super::num_analysis::decl_id(d)),
                        ));
                    } else {
                        let mut names = Vec::new();
                        collect_pattern_names(&d.pat, &mut names);
                        for n in names {
                            out.push((n, true, false, None));
                        }
                    }
                }
            }
            Stmt::ClassDecl(c) => {
                if let Some(name) = &c.name {
                    out.push((name.clone(), false, false, None));
                }
            }
            Stmt::FuncDecl(f) => {
                if let Some(name) = &f.name {
                    out.push((name.clone(), false, true, None));
                }
            }
            _ => {}
        }
    }
    out
}

/// Static summary of a function body used to determine fast register-ABI
/// eligibility, leaf `call_depth` elision, and lazy `ShadowStack` frame mode.
#[derive(Clone, Copy, Debug, Default)]
pub(super) struct FastFuncAnalysis {
    pub uses_this: bool,
    pub this_ref_count: u32,
    pub uses_new_target_or_super: bool,
    pub has_calls: bool,
    pub has_loop: bool,
    pub member_access_count: u32,
    pub sole_member_obj_is_this: bool,
    pub has_try: bool,
    pub has_boxed_local_or_nested_fn: bool,
}

pub(super) fn analyze_fast_func(
    stmts: &[Stmt],
    unboxed_locals: &crate::fxhash::FxHashMap<usize, super::num_analysis::LocalNumKind>,
) -> FastFuncAnalysis {
    let mut out = FastFuncAnalysis::default();
    for s in stmts {
        analyze_fast_stmt(s, unboxed_locals, false, &mut out);
    }
    out
}

fn analyze_fast_stmt(
    stmt: &Stmt,
    unboxed_locals: &crate::fxhash::FxHashMap<usize, super::num_analysis::LocalNumKind>,
    in_arrow: bool,
    out: &mut FastFuncAnalysis,
) {
    match stmt {
        Stmt::Empty | Stmt::Break(_) | Stmt::Continue(_) => {}
        Stmt::Expr(e) | Stmt::Throw(e) => analyze_fast_expr(e, unboxed_locals, in_arrow, out),
        Stmt::Return(e) => {
            if let Some(e) = e {
                analyze_fast_expr(e, unboxed_locals, in_arrow, out);
            }
        }
        Stmt::Block(list) => {
            for s in list {
                analyze_fast_stmt(s, unboxed_locals, in_arrow, out);
            }
        }
        Stmt::VarDecl { decls, .. } => {
            for d in decls {
                if !in_arrow {
                    let id = super::num_analysis::decl_id(d);
                    if !matches!(d.pat, Pattern::Ident(_)) || !unboxed_locals.contains_key(&id) {
                        out.has_boxed_local_or_nested_fn = true;
                    }
                }
                analyze_fast_pattern(&d.pat, unboxed_locals, in_arrow, out);
                if let Some(init) = &d.init {
                    analyze_fast_expr(init, unboxed_locals, in_arrow, out);
                }
            }
        }
        Stmt::If { test, cons, alt } => {
            analyze_fast_expr(test, unboxed_locals, in_arrow, out);
            analyze_fast_stmt(cons, unboxed_locals, in_arrow, out);
            if let Some(a) = alt {
                analyze_fast_stmt(a, unboxed_locals, in_arrow, out);
            }
        }
        Stmt::While { test, body } | Stmt::DoWhile { body, test } => {
            if !in_arrow {
                out.has_loop = true;
            }
            analyze_fast_expr(test, unboxed_locals, in_arrow, out);
            analyze_fast_stmt(body, unboxed_locals, in_arrow, out);
        }
        Stmt::For {
            init,
            test,
            update,
            body,
        } => {
            if !in_arrow {
                out.has_loop = true;
            }
            if let Some(init) = init {
                match init.as_ref() {
                    ForInit::Var(_, decls) => {
                        for d in decls {
                            if !in_arrow {
                                let id = super::num_analysis::decl_id(d);
                                if !matches!(d.pat, Pattern::Ident(_))
                                    || !unboxed_locals.contains_key(&id)
                                {
                                    out.has_boxed_local_or_nested_fn = true;
                                }
                            }
                            analyze_fast_pattern(&d.pat, unboxed_locals, in_arrow, out);
                            if let Some(e) = &d.init {
                                analyze_fast_expr(e, unboxed_locals, in_arrow, out);
                            }
                        }
                    }
                    ForInit::Expr(e) => analyze_fast_expr(e, unboxed_locals, in_arrow, out),
                }
            }
            if let Some(t) = test {
                analyze_fast_expr(t, unboxed_locals, in_arrow, out);
            }
            if let Some(u) = update {
                analyze_fast_expr(u, unboxed_locals, in_arrow, out);
            }
            analyze_fast_stmt(body, unboxed_locals, in_arrow, out);
        }
        Stmt::ForIn { left, right, body }
        | Stmt::ForOf {
            left, right, body, ..
        } => {
            if !in_arrow {
                out.has_calls = true;
                out.has_boxed_local_or_nested_fn = true;
            }
            match left {
                ForEachLeft::Var(_, p) => analyze_fast_pattern(p, unboxed_locals, in_arrow, out),
                ForEachLeft::Target(t) => analyze_fast_target(t, unboxed_locals, in_arrow, out),
            }
            analyze_fast_expr(right, unboxed_locals, in_arrow, out);
            analyze_fast_stmt(body, unboxed_locals, in_arrow, out);
        }
        Stmt::Switch { disc, cases } => {
            analyze_fast_expr(disc, unboxed_locals, in_arrow, out);
            for c in cases {
                if let Some(t) = &c.test {
                    analyze_fast_expr(t, unboxed_locals, in_arrow, out);
                }
                for s in &c.body {
                    analyze_fast_stmt(s, unboxed_locals, in_arrow, out);
                }
            }
        }
        Stmt::Labeled { body, .. } => analyze_fast_stmt(body, unboxed_locals, in_arrow, out),
        Stmt::Try {
            body,
            catch,
            finally,
        } => {
            if !in_arrow {
                out.has_try = true;
            }
            for s in body {
                analyze_fast_stmt(s, unboxed_locals, in_arrow, out);
            }
            if let Some((pat, cbody)) = catch {
                if let Some(p) = pat {
                    if !in_arrow {
                        out.has_boxed_local_or_nested_fn = true;
                    }
                    analyze_fast_pattern(p, unboxed_locals, in_arrow, out);
                }
                for s in cbody {
                    analyze_fast_stmt(s, unboxed_locals, in_arrow, out);
                }
            }
            if let Some(fbody) = finally {
                for s in fbody {
                    analyze_fast_stmt(s, unboxed_locals, in_arrow, out);
                }
            }
        }
        Stmt::FuncDecl(_) => {
            if !in_arrow {
                out.has_boxed_local_or_nested_fn = true;
            }
        }
        Stmt::ClassDecl(c) => {
            if !in_arrow {
                out.has_boxed_local_or_nested_fn = true;
            }
            if let Some(sc) = &c.super_class {
                analyze_fast_expr(sc, unboxed_locals, in_arrow, out);
            }
            for elem in &c.elems {
                match elem {
                    ClassElem::Method { key, .. } => {
                        analyze_fast_prop_key(key, unboxed_locals, in_arrow, out);
                    }
                    ClassElem::Field { key, .. } => {
                        analyze_fast_prop_key(key, unboxed_locals, in_arrow, out);
                    }
                    ClassElem::StaticBlock(_) => {}
                }
            }
        }
        Stmt::ImportDecl { .. }
        | Stmt::ExportNamed { .. }
        | Stmt::ExportDefault(_)
        | Stmt::ExportAll { .. } => {
            if !in_arrow {
                out.has_boxed_local_or_nested_fn = true;
            }
        }
    }
}

fn analyze_fast_prop_key(
    key: &PropKey,
    unboxed_locals: &crate::fxhash::FxHashMap<usize, super::num_analysis::LocalNumKind>,
    in_arrow: bool,
    out: &mut FastFuncAnalysis,
) {
    if let PropKey::Computed(e) = key {
        analyze_fast_expr(e, unboxed_locals, in_arrow, out);
    }
}

fn analyze_fast_pattern(
    pat: &Pattern,
    unboxed_locals: &crate::fxhash::FxHashMap<usize, super::num_analysis::LocalNumKind>,
    in_arrow: bool,
    out: &mut FastFuncAnalysis,
) {
    match pat {
        Pattern::Ident(_) => {}
        Pattern::Member { obj, prop } => {
            analyze_fast_expr(obj, unboxed_locals, in_arrow, out);
            if let MemberProp::Computed(e) = prop {
                analyze_fast_expr(e, unboxed_locals, in_arrow, out);
            }
        }
        Pattern::Array { elems, rest } => {
            for e in elems.iter().flatten() {
                analyze_fast_pattern(e, unboxed_locals, in_arrow, out);
            }
            if let Some(r) = rest {
                analyze_fast_pattern(r, unboxed_locals, in_arrow, out);
            }
        }
        Pattern::Object { props, rest } => {
            for (k, p) in props {
                analyze_fast_prop_key(k, unboxed_locals, in_arrow, out);
                analyze_fast_pattern(p, unboxed_locals, in_arrow, out);
            }
            if let Some(r) = rest {
                analyze_fast_pattern(r, unboxed_locals, in_arrow, out);
            }
        }
        Pattern::Default { pat, default } => {
            analyze_fast_pattern(pat, unboxed_locals, in_arrow, out);
            analyze_fast_expr(default, unboxed_locals, in_arrow, out);
        }
    }
}

fn analyze_fast_target(
    target: &AssignTarget,
    unboxed_locals: &crate::fxhash::FxHashMap<usize, super::num_analysis::LocalNumKind>,
    in_arrow: bool,
    out: &mut FastFuncAnalysis,
) {
    match target {
        AssignTarget::Ident(_) => {}
        AssignTarget::Member { obj, prop } => {
            if !in_arrow {
                out.member_access_count = out.member_access_count.saturating_add(1);
                out.sole_member_obj_is_this = false;
            }
            analyze_fast_expr(obj, unboxed_locals, in_arrow, out);
            if let MemberProp::Computed(e) = prop {
                analyze_fast_expr(e, unboxed_locals, in_arrow, out);
            }
        }
        AssignTarget::Pattern(p) => analyze_fast_pattern(p, unboxed_locals, in_arrow, out),
    }
}

fn analyze_fast_expr(
    mut expr: &Expr,
    unboxed_locals: &crate::fxhash::FxHashMap<usize, super::num_analysis::LocalNumKind>,
    in_arrow: bool,
    out: &mut FastFuncAnalysis,
) {
    loop {
        match expr {
            Expr::Unary(_, e) | Expr::PrivateIn { rhs: e, .. } => {
                expr = e;
                continue;
            }
            Expr::DynamicImport(e) | Expr::Await(e) => {
                if !in_arrow {
                    out.has_calls = true;
                }
                expr = e;
                continue;
            }
            Expr::Binary(_, l, r) | Expr::Logical(_, l, r) => {
                analyze_fast_expr(r, unboxed_locals, in_arrow, out);
                expr = l;
                continue;
            }
            Expr::Member { obj, prop, .. } => {
                if !in_arrow {
                    out.member_access_count = out.member_access_count.saturating_add(1);
                    out.sole_member_obj_is_this = out.member_access_count == 1
                        && matches!(obj.as_ref(), Expr::This)
                        && matches!(prop, MemberProp::Named(_));
                }
                if let MemberProp::Computed(e) = prop {
                    analyze_fast_expr(e, unboxed_locals, in_arrow, out);
                }
                expr = obj;
                continue;
            }
            Expr::Call { callee, args, .. } | Expr::New { callee, args } => {
                if !in_arrow {
                    out.has_calls = true;
                }
                for a in args {
                    match a {
                        CallArg::Expr(e) | CallArg::Spread(e) => {
                            analyze_fast_expr(e, unboxed_locals, in_arrow, out);
                        }
                    }
                }
                expr = callee;
                continue;
            }
            Expr::Null
            | Expr::Bool(_)
            | Expr::Number(_)
            | Expr::BigInt(_)
            | Expr::Str(_)
            | Expr::RegExp { .. }
            | Expr::ImportMeta
            | Expr::Ident(_) => {}
            Expr::This => {
                out.uses_this = true;
                out.this_ref_count = out.this_ref_count.saturating_add(1);
            }
            Expr::NewTarget => out.uses_new_target_or_super = true,
            Expr::SuperCall(args) => {
                out.uses_new_target_or_super = true;
                if !in_arrow {
                    out.has_calls = true;
                }
                for a in args {
                    match a {
                        CallArg::Expr(e) | CallArg::Spread(e) => {
                            analyze_fast_expr(e, unboxed_locals, in_arrow, out);
                        }
                    }
                }
            }
            Expr::SuperMember(prop) => {
                out.uses_new_target_or_super = true;
                if let MemberProp::Computed(e) = prop {
                    expr = e;
                    continue;
                }
            }
            Expr::Yield { arg, .. } => {
                if !in_arrow {
                    out.has_calls = true;
                }
                if let Some(e) = arg {
                    expr = e;
                    continue;
                }
            }
            Expr::Array(elems) => {
                for e in elems {
                    match e {
                        ArrayElem::Expr(x) | ArrayElem::Spread(x) => {
                            analyze_fast_expr(x, unboxed_locals, in_arrow, out);
                        }
                        ArrayElem::Hole => {}
                    }
                }
            }
            Expr::Object(props) => {
                for p in props {
                    match p {
                        ObjProp::Prop(k, v) => {
                            analyze_fast_prop_key(k, unboxed_locals, in_arrow, out);
                            analyze_fast_expr(v, unboxed_locals, in_arrow, out);
                        }
                        ObjProp::Method(k, _) | ObjProp::Getter(k, _) | ObjProp::Setter(k, _) => {
                            if !in_arrow {
                                out.has_boxed_local_or_nested_fn = true;
                            }
                            analyze_fast_prop_key(k, unboxed_locals, in_arrow, out);
                        }
                        ObjProp::Spread(e) | ObjProp::CoverInit(_, e) => {
                            analyze_fast_expr(e, unboxed_locals, in_arrow, out);
                        }
                    }
                }
            }
            Expr::Template { exprs, .. } => {
                for e in exprs {
                    analyze_fast_expr(e, unboxed_locals, in_arrow, out);
                }
            }
            Expr::TaggedTemplate { tag, exprs, .. } => {
                if !in_arrow {
                    out.has_calls = true;
                }
                analyze_fast_expr(tag, unboxed_locals, in_arrow, out);
                for e in exprs {
                    analyze_fast_expr(e, unboxed_locals, in_arrow, out);
                }
            }
            Expr::Function(_) => {
                if !in_arrow {
                    out.has_boxed_local_or_nested_fn = true;
                }
            }
            Expr::Arrow(f) => {
                if !in_arrow {
                    out.has_boxed_local_or_nested_fn = true;
                }
                for p in &f.params {
                    analyze_fast_pattern(p, unboxed_locals, true, out);
                }
                if let Some(r) = &f.rest {
                    analyze_fast_pattern(r, unboxed_locals, true, out);
                }
                if let Some(lazy) = &f.lazy {
                    out.has_boxed_local_or_nested_fn = true;
                    if lazy.arrow_uses_this {
                        out.uses_this = true;
                    }
                } else {
                    for s in &f.body {
                        analyze_fast_stmt(s, unboxed_locals, true, out);
                    }
                }
            }
            Expr::Class(c) => {
                if !in_arrow {
                    out.has_boxed_local_or_nested_fn = true;
                }
                if let Some(sc) = &c.super_class {
                    analyze_fast_expr(sc, unboxed_locals, in_arrow, out);
                }
                for elem in &c.elems {
                    match elem {
                        ClassElem::Method { key, .. } | ClassElem::Field { key, .. } => {
                            analyze_fast_prop_key(key, unboxed_locals, in_arrow, out);
                        }
                        ClassElem::StaticBlock(_) => {}
                    }
                }
            }
            Expr::Update { target, .. } => {
                analyze_fast_target(target, unboxed_locals, in_arrow, out)
            }
            Expr::Assign { left, right, .. } => {
                analyze_fast_target(left, unboxed_locals, in_arrow, out);
                expr = right;
                continue;
            }
            Expr::Conditional { test, cons, alt } => {
                analyze_fast_expr(test, unboxed_locals, in_arrow, out);
                analyze_fast_expr(cons, unboxed_locals, in_arrow, out);
                expr = alt;
                continue;
            }
            Expr::Sequence(list) => {
                for e in list {
                    analyze_fast_expr(e, unboxed_locals, in_arrow, out);
                }
            }
        }
        return;
    }
}

/// Collects every identifier name written by assignment, update, `for-in`/`for-of`,
/// or destructuring anywhere in `stmts` (including nested functions/classes).
pub(super) fn collect_mutated_idents(stmts: &[Stmt], out: &mut HashSet<String>) {
    for s in stmts {
        collect_mutated_in_stmt(s, out);
    }
}

fn collect_mutated_in_func(f: &FuncNode, out: &mut HashSet<String>) {
    for p in &f.params {
        collect_mutated_in_pattern_exprs(p, out);
    }
    if let Some(r) = &f.rest {
        collect_mutated_in_pattern_exprs(r, out);
    }
    if let Some(lazy) = &f.lazy {
        // Conservatively treat any identifier referenced in a deferred body as
        // potentially mutated so outer direct-call analysis never assumes it is
        // invariant across calls.
        for name in &lazy.free_idents {
            out.insert(name.clone());
        }
    } else {
        for s in &f.body {
            collect_mutated_in_stmt(s, out);
        }
    }
}

fn collect_mutated_in_class(c: &ClassNode, out: &mut HashSet<String>) {
    if let Some(sc) = &c.super_class {
        collect_mutated_in_expr(sc, out);
    }
    if let Some(ctor) = &c.constructor {
        collect_mutated_in_func(ctor, out);
    }
    for elem in &c.elems {
        match elem {
            ClassElem::Method { key, func, .. } => {
                if let PropKey::Computed(e) = key {
                    collect_mutated_in_expr(e, out);
                }
                collect_mutated_in_func(func, out);
            }
            ClassElem::Field { key, init, .. } => {
                if let PropKey::Computed(e) = key {
                    collect_mutated_in_expr(e, out);
                }
                if let Some(e) = init {
                    collect_mutated_in_expr(e, out);
                }
            }
            ClassElem::StaticBlock(body) => collect_mutated_idents(body, out),
        }
    }
}

fn collect_mutated_in_pattern_exprs(pat: &Pattern, out: &mut HashSet<String>) {
    match pat {
        Pattern::Ident(_) => {}
        Pattern::Member { obj, prop } => {
            collect_mutated_in_expr(obj, out);
            if let MemberProp::Computed(e) = prop {
                collect_mutated_in_expr(e, out);
            }
        }
        Pattern::Array { elems, rest } => {
            for e in elems.iter().flatten() {
                collect_mutated_in_pattern_exprs(e, out);
            }
            if let Some(r) = rest {
                collect_mutated_in_pattern_exprs(r, out);
            }
        }
        Pattern::Object { props, rest } => {
            for (k, p) in props {
                if let PropKey::Computed(e) = k {
                    collect_mutated_in_expr(e, out);
                }
                collect_mutated_in_pattern_exprs(p, out);
            }
            if let Some(r) = rest {
                collect_mutated_in_pattern_exprs(r, out);
            }
        }
        Pattern::Default { pat, default } => {
            collect_mutated_in_pattern_exprs(pat, out);
            collect_mutated_in_expr(default, out);
        }
    }
}

fn collect_mutated_in_target(target: &AssignTarget, out: &mut HashSet<String>) {
    match target {
        AssignTarget::Ident(name) => {
            out.insert(name.clone());
        }
        AssignTarget::Member { obj, prop } => {
            collect_mutated_in_expr(obj, out);
            if let MemberProp::Computed(e) = prop {
                collect_mutated_in_expr(e, out);
            }
        }
        AssignTarget::Pattern(p) => {
            let mut names = Vec::new();
            collect_pattern_names(p, &mut names);
            out.extend(names);
            collect_mutated_in_pattern_exprs(p, out);
        }
    }
}

fn collect_mutated_in_stmt(stmt: &Stmt, out: &mut HashSet<String>) {
    match stmt {
        Stmt::Empty
        | Stmt::Break(_)
        | Stmt::Continue(_)
        | Stmt::ImportDecl { .. }
        | Stmt::ExportAll { .. } => {}
        Stmt::Expr(e) | Stmt::Throw(e) => collect_mutated_in_expr(e, out),
        Stmt::Return(e) => {
            if let Some(e) = e {
                collect_mutated_in_expr(e, out);
            }
        }
        Stmt::Block(list) => collect_mutated_idents(list, out),
        Stmt::VarDecl { kind, decls } => {
            for d in decls {
                if *kind == VarKind::Var && d.init.is_some() {
                    let mut names = Vec::new();
                    collect_pattern_names(&d.pat, &mut names);
                    out.extend(names);
                }
                collect_mutated_in_pattern_exprs(&d.pat, out);
                if let Some(init) = &d.init {
                    collect_mutated_in_expr(init, out);
                }
            }
        }
        Stmt::If { test, cons, alt } => {
            collect_mutated_in_expr(test, out);
            collect_mutated_in_stmt(cons, out);
            if let Some(a) = alt {
                collect_mutated_in_stmt(a, out);
            }
        }
        Stmt::While { test, body } | Stmt::DoWhile { body, test } => {
            collect_mutated_in_expr(test, out);
            collect_mutated_in_stmt(body, out);
        }
        Stmt::For {
            init,
            test,
            update,
            body,
        } => {
            if let Some(init) = init {
                match init.as_ref() {
                    ForInit::Var(kind, decls) => {
                        for d in decls {
                            if *kind == VarKind::Var && d.init.is_some() {
                                let mut names = Vec::new();
                                collect_pattern_names(&d.pat, &mut names);
                                out.extend(names);
                            }
                            collect_mutated_in_pattern_exprs(&d.pat, out);
                            if let Some(e) = &d.init {
                                collect_mutated_in_expr(e, out);
                            }
                        }
                    }
                    ForInit::Expr(e) => collect_mutated_in_expr(e, out),
                }
            }
            if let Some(t) = test {
                collect_mutated_in_expr(t, out);
            }
            if let Some(u) = update {
                collect_mutated_in_expr(u, out);
            }
            collect_mutated_in_stmt(body, out);
        }
        Stmt::ForIn { left, right, body }
        | Stmt::ForOf {
            left, right, body, ..
        } => {
            match left {
                ForEachLeft::Var(kind, p) => {
                    if *kind == VarKind::Var {
                        let mut names = Vec::new();
                        collect_pattern_names(p, &mut names);
                        out.extend(names);
                    }
                    collect_mutated_in_pattern_exprs(p, out);
                }
                ForEachLeft::Target(t) => collect_mutated_in_target(t, out),
            }
            collect_mutated_in_expr(right, out);
            collect_mutated_in_stmt(body, out);
        }
        Stmt::Switch { disc, cases } => {
            collect_mutated_in_expr(disc, out);
            for c in cases {
                if let Some(t) = &c.test {
                    collect_mutated_in_expr(t, out);
                }
                collect_mutated_idents(&c.body, out);
            }
        }
        Stmt::Labeled { body, .. } => collect_mutated_in_stmt(body, out),
        Stmt::Try {
            body,
            catch,
            finally,
        } => {
            collect_mutated_idents(body, out);
            if let Some((pat, cbody)) = catch {
                if let Some(p) = pat {
                    collect_mutated_in_pattern_exprs(p, out);
                }
                collect_mutated_idents(cbody, out);
            }
            if let Some(fbody) = finally {
                collect_mutated_idents(fbody, out);
            }
        }
        Stmt::FuncDecl(f) => collect_mutated_in_func(f, out),
        Stmt::ClassDecl(c) => collect_mutated_in_class(c, out),
        Stmt::ExportNamed { decl, .. } => {
            if let Some(d) = decl {
                collect_mutated_in_stmt(d, out);
            }
        }
        Stmt::ExportDefault(kind) => match kind.as_ref() {
            ExportDefaultKind::Func(f) => collect_mutated_in_func(f, out),
            ExportDefaultKind::Class(c) => collect_mutated_in_class(c, out),
            ExportDefaultKind::Expr(e) => collect_mutated_in_expr(e, out),
        },
    }
}

fn collect_mutated_in_expr(mut expr: &Expr, out: &mut HashSet<String>) {
    loop {
        match expr {
            Expr::DynamicImport(e)
            | Expr::Await(e)
            | Expr::Unary(_, e)
            | Expr::PrivateIn { rhs: e, .. }
            | Expr::Yield { arg: Some(e), .. }
            | Expr::SuperMember(MemberProp::Computed(e)) => expr = e,
            Expr::Binary(_, l, r) | Expr::Logical(_, l, r) => {
                collect_mutated_in_expr(r, out);
                expr = l;
            }
            Expr::Member { obj, prop, .. } => {
                if let MemberProp::Computed(e) = prop {
                    collect_mutated_in_expr(e, out);
                }
                expr = obj;
            }
            Expr::Call { callee, args, .. } | Expr::New { callee, args } => {
                for a in args {
                    let (CallArg::Expr(e) | CallArg::Spread(e)) = a;
                    collect_mutated_in_expr(e, out);
                }
                expr = callee;
            }
            Expr::Assign { left, right, .. } => {
                collect_mutated_in_target(left, out);
                expr = right;
            }
            Expr::Conditional { test, cons, alt } => {
                collect_mutated_in_expr(test, out);
                collect_mutated_in_expr(cons, out);
                expr = alt;
            }
            Expr::TaggedTemplate { tag, exprs, .. } => {
                for e in exprs {
                    collect_mutated_in_expr(e, out);
                }
                expr = tag;
            }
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
            | Expr::SuperMember(_) => return,
            Expr::Array(elems) => {
                for e in elems {
                    if let ArrayElem::Expr(x) | ArrayElem::Spread(x) = e {
                        collect_mutated_in_expr(x, out);
                    }
                }
                return;
            }
            Expr::Object(props) => {
                for p in props {
                    match p {
                        ObjProp::Prop(k, v) => {
                            if let PropKey::Computed(e) = k {
                                collect_mutated_in_expr(e, out);
                            }
                            collect_mutated_in_expr(v, out);
                        }
                        ObjProp::Method(k, f) | ObjProp::Getter(k, f) | ObjProp::Setter(k, f) => {
                            if let PropKey::Computed(e) = k {
                                collect_mutated_in_expr(e, out);
                            }
                            collect_mutated_in_func(f, out);
                        }
                        ObjProp::Spread(e) | ObjProp::CoverInit(_, e) => {
                            collect_mutated_in_expr(e, out);
                        }
                    }
                }
                return;
            }
            Expr::Template { exprs, .. } | Expr::Sequence(exprs) => {
                for e in exprs {
                    collect_mutated_in_expr(e, out);
                }
                return;
            }
            Expr::Function(f) | Expr::Arrow(f) => {
                collect_mutated_in_func(f, out);
                return;
            }
            Expr::Class(c) => {
                collect_mutated_in_class(c, out);
                return;
            }
            Expr::Update { target, .. } => {
                collect_mutated_in_target(target, out);
                return;
            }
            Expr::SuperCall(args) => {
                for a in args {
                    let (CallArg::Expr(e) | CallArg::Spread(e)) = a;
                    collect_mutated_in_expr(e, out);
                }
                return;
            }
        }
    }
}
