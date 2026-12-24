//! Static AST capture, scope, and loop-bound analysis for the selective Tier-0
//! bytecode compiler.

use crate::ast::{
    ArrayElem, AssignOp, AssignTarget, BinOp, CallArg, Expr, ForInit, FuncNode, MemberProp,
    ObjProp, Pattern, Stmt, UpdateOp, VarKind,
};
use crate::fxhash::{FxHashMap, FxHashSet};

use super::bytecode::Op;

/// Constant loop trip-count threshold above which a lazy function is routed
/// straight to the WASM compiler instead of Tier-0 bytecode.
const MAX_TIER0_CONST_LOOP_BOUND: f64 = 1000.0;

/// Maximum AST recursion depth allowed in Tier-0 analysis/compilation before
/// bailing out cleanly to the iterative WASM IR compiler (protects `wasm32` stack).
pub(super) const MAX_TIER0_AST_DEPTH: usize = 48;

pub(super) fn is_anonymous_fn_expr(expr: &Expr) -> bool {
    match expr {
        Expr::Arrow(_) => true,
        Expr::Function(f) => f.name.is_none(),
        _ => false,
    }
}

/// Returns `true` only when a `for` loop is provably bounded to fewer than
/// `MAX_TIER0_CONST_LOOP_BOUND` iterations (monotonic numeric counter starting
/// in `[0, 1000)` with a constant bound `< 1000` or `.length` of an unmutated
/// local `const` array literal `< 1000`, and counter never mutated in `body`).
/// Any variable/unbounded loop returns `false` so it routes straight to WASM + OSR.
pub(super) fn is_provably_small_for_loop(
    init: Option<&ForInit>,
    test: Option<&Expr>,
    update: Option<&Expr>,
    body: &Stmt,
    const_array_lens: &FxHashMap<String, usize>,
) -> bool {
    let Some(ForInit::Var(VarKind::Let | VarKind::Var, decls)) = init else {
        return false;
    };
    if decls.len() != 1 {
        return false;
    }
    let Pattern::Ident(counter) = &decls[0].pat else {
        return false;
    };
    let Some(Expr::Number(start)) = decls[0].init.as_ref() else {
        return false;
    };
    if !start.is_finite() || *start < 0.0 || *start >= MAX_TIER0_CONST_LOOP_BOUND {
        return false;
    }

    // Check monotonic positive increment on `counter` in `update`.
    let valid_update = match update {
        Some(Expr::Update {
            op: UpdateOp::Inc,
            target: AssignTarget::Ident(uvar),
            ..
        }) => uvar == counter,
        Some(Expr::Assign {
            op: AssignOp::Add,
            left: AssignTarget::Ident(uvar),
            right,
        }) => {
            uvar == counter
                && matches!(
                    right.as_ref(),
                    Expr::Number(step) if step.is_finite() && *step > 0.0
                )
        }
        _ => false,
    };
    if !valid_update {
        return false;
    }

    // Check upper bound on `counter` in `test`.
    let bound_expr = match test {
        Some(Expr::Binary(BinOp::Lt | BinOp::Le, lhs, rhs)) if matches!(lhs.as_ref(), Expr::Ident(v) if v == counter) => {
            rhs.as_ref()
        }
        Some(Expr::Binary(BinOp::Gt | BinOp::Ge, lhs, rhs)) if matches!(rhs.as_ref(), Expr::Ident(v) if v == counter) => {
            lhs.as_ref()
        }
        _ => return false,
    };

    let bound_ok = match bound_expr {
        Expr::Number(n) => n.is_finite() && *n < MAX_TIER0_CONST_LOOP_BOUND,
        Expr::Member {
            obj,
            prop: MemberProp::Named(p),
            optional: false,
        } if p == "length" => {
            if let Expr::Ident(arr_name) = obj.as_ref()
                && const_array_lens
                    .get(arr_name)
                    .is_some_and(|&len| (len as f64) < MAX_TIER0_CONST_LOOP_BOUND)
            {
                stmt_ident_only_read_indexed(body, arr_name, 0)
            } else {
                false
            }
        }
        _ => false,
    };
    if !bound_ok {
        return false;
    }

    !stmt_mutates_ident(body, counter, 0)
}

fn stmt_mutates_ident(stmt: &Stmt, target: &str, depth: usize) -> bool {
    if depth > MAX_TIER0_AST_DEPTH {
        return true;
    }
    match stmt {
        Stmt::Empty | Stmt::Break(_) | Stmt::Continue(_) | Stmt::Return(None) => false,
        Stmt::Expr(e) | Stmt::Throw(e) | Stmt::Return(Some(e)) => {
            expr_mutates_ident(e, target, depth + 1)
        }
        Stmt::VarDecl { decls, .. } => decls.iter().any(|d| {
            d.init
                .as_ref()
                .is_some_and(|e| expr_mutates_ident(e, target, depth + 1))
        }),
        Stmt::Block(stmts) => stmts
            .iter()
            .any(|s| stmt_mutates_ident(s, target, depth + 1)),
        Stmt::If { test, cons, alt } => {
            expr_mutates_ident(test, target, depth + 1)
                || stmt_mutates_ident(cons, target, depth + 1)
                || alt
                    .as_deref()
                    .is_some_and(|a| stmt_mutates_ident(a, target, depth + 1))
        }
        Stmt::While { test, body } | Stmt::DoWhile { body, test } => {
            expr_mutates_ident(test, target, depth + 1)
                || stmt_mutates_ident(body, target, depth + 1)
        }
        Stmt::For {
            init,
            test,
            update,
            body,
        } => {
            let init_mut = init.as_deref().is_some_and(|fi| match fi {
                ForInit::Expr(e) => expr_mutates_ident(e, target, depth + 1),
                ForInit::Var(_, decls) => decls.iter().any(|d| {
                    d.init
                        .as_ref()
                        .is_some_and(|e| expr_mutates_ident(e, target, depth + 1))
                }),
            });
            init_mut
                || test
                    .as_ref()
                    .is_some_and(|e| expr_mutates_ident(e, target, depth + 1))
                || update
                    .as_ref()
                    .is_some_and(|e| expr_mutates_ident(e, target, depth + 1))
                || stmt_mutates_ident(body, target, depth + 1)
        }
        // Conservatively assume nested functions/unsupported statements could mutate `target`.
        _ => true,
    }
}

fn expr_mutates_ident(expr: &Expr, target: &str, depth: usize) -> bool {
    if depth > MAX_TIER0_AST_DEPTH {
        return true;
    }
    match expr {
        Expr::Number(_)
        | Expr::BigInt(_)
        | Expr::Str(_)
        | Expr::Bool(_)
        | Expr::Null
        | Expr::This
        | Expr::Ident(_) => false,
        Expr::Assign { left, right, .. } => {
            let lhs_mut = match left {
                AssignTarget::Ident(n) => n == target,
                AssignTarget::Member { obj, prop } => {
                    expr_mutates_ident(obj, target, depth + 1)
                        || matches!(prop, MemberProp::Computed(k) if expr_mutates_ident(k, target, depth + 1))
                }
                AssignTarget::Pattern(_) => true,
            };
            lhs_mut || expr_mutates_ident(right, target, depth + 1)
        }
        Expr::Update {
            target: upd_target, ..
        } => match upd_target {
            AssignTarget::Ident(n) => n == target,
            AssignTarget::Member { obj, prop } => {
                expr_mutates_ident(obj, target, depth + 1)
                    || matches!(prop, MemberProp::Computed(k) if expr_mutates_ident(k, target, depth + 1))
            }
            AssignTarget::Pattern(_) => true,
        },
        Expr::Unary(_, e) => expr_mutates_ident(e, target, depth + 1),
        Expr::Binary(_, a, b) | Expr::Logical(_, a, b) => {
            expr_mutates_ident(a, target, depth + 1) || expr_mutates_ident(b, target, depth + 1)
        }
        Expr::Conditional { test, cons, alt } => {
            expr_mutates_ident(test, target, depth + 1)
                || expr_mutates_ident(cons, target, depth + 1)
                || expr_mutates_ident(alt, target, depth + 1)
        }
        Expr::Member { obj, prop, .. } => {
            expr_mutates_ident(obj, target, depth + 1)
                || matches!(prop, MemberProp::Computed(k) if expr_mutates_ident(k, target, depth + 1))
        }
        Expr::Call { callee, args, .. } | Expr::New { callee, args } => {
            expr_mutates_ident(callee, target, depth + 1)
                || args.iter().any(|a| {
                    let (CallArg::Expr(e) | CallArg::Spread(e)) = a;
                    expr_mutates_ident(e, target, depth + 1)
                })
        }
        Expr::Array(es) => es.iter().any(|e| match e {
            ArrayElem::Expr(x) | ArrayElem::Spread(x) => expr_mutates_ident(x, target, depth + 1),
            ArrayElem::Hole => false,
        }),
        Expr::Object(ps) => ps.iter().any(|p| match p {
            ObjProp::Prop(_, v) | ObjProp::Spread(v) | ObjProp::CoverInit(_, v) => {
                expr_mutates_ident(v, target, depth + 1)
            }
            _ => true,
        }),
        Expr::Template { exprs, .. } | Expr::Sequence(exprs) => exprs
            .iter()
            .any(|e| expr_mutates_ident(e, target, depth + 1)),
        _ => true,
    }
}

/// Returns `true` only if every reference to `arr_name` in `stmt` is a read of
/// `arr_name.length` or `arr_name[idx]` (never mutated, aliased, or passed to calls).
fn stmt_ident_only_read_indexed(stmt: &Stmt, arr_name: &str, depth: usize) -> bool {
    if depth > MAX_TIER0_AST_DEPTH {
        return false;
    }
    match stmt {
        Stmt::Empty | Stmt::Break(_) | Stmt::Continue(_) | Stmt::Return(None) => true,
        Stmt::Expr(e) | Stmt::Throw(e) | Stmt::Return(Some(e)) => {
            expr_ident_only_read_indexed(e, arr_name, depth + 1)
        }
        Stmt::VarDecl { decls, .. } => decls.iter().all(|d| {
            d.init
                .as_ref()
                .is_none_or(|e| expr_ident_only_read_indexed(e, arr_name, depth + 1))
        }),
        Stmt::Block(stmts) => stmts
            .iter()
            .all(|s| stmt_ident_only_read_indexed(s, arr_name, depth + 1)),
        Stmt::If { test, cons, alt } => {
            expr_ident_only_read_indexed(test, arr_name, depth + 1)
                && stmt_ident_only_read_indexed(cons, arr_name, depth + 1)
                && alt
                    .as_deref()
                    .is_none_or(|a| stmt_ident_only_read_indexed(a, arr_name, depth + 1))
        }
        Stmt::For {
            init,
            test,
            update,
            body,
        } => {
            let init_ok = init.as_deref().is_none_or(|fi| match fi {
                ForInit::Expr(e) => expr_ident_only_read_indexed(e, arr_name, depth + 1),
                ForInit::Var(_, decls) => decls.iter().all(|d| {
                    d.init
                        .as_ref()
                        .is_none_or(|e| expr_ident_only_read_indexed(e, arr_name, depth + 1))
                }),
            });
            init_ok
                && test
                    .as_ref()
                    .is_none_or(|e| expr_ident_only_read_indexed(e, arr_name, depth + 1))
                && update
                    .as_ref()
                    .is_none_or(|e| expr_ident_only_read_indexed(e, arr_name, depth + 1))
                && stmt_ident_only_read_indexed(body, arr_name, depth + 1)
        }
        _ => false,
    }
}

fn expr_ident_only_read_indexed(expr: &Expr, arr_name: &str, depth: usize) -> bool {
    if depth > MAX_TIER0_AST_DEPTH {
        return false;
    }
    match expr {
        Expr::Number(_)
        | Expr::BigInt(_)
        | Expr::Str(_)
        | Expr::Bool(_)
        | Expr::Null
        | Expr::This => true,
        Expr::Ident(n) => n != arr_name,
        Expr::Member { obj, prop, .. } => {
            if matches!(obj.as_ref(), Expr::Ident(n) if n == arr_name) {
                match prop {
                    MemberProp::Named(p) => p == "length",
                    MemberProp::Computed(k) => expr_ident_only_read_indexed(k, arr_name, depth + 1),
                    MemberProp::Private(_) => false,
                }
            } else {
                expr_ident_only_read_indexed(obj, arr_name, depth + 1)
                    && match prop {
                        MemberProp::Computed(k) => {
                            expr_ident_only_read_indexed(k, arr_name, depth + 1)
                        }
                        _ => true,
                    }
            }
        }
        Expr::Assign { left, right, .. } => {
            let lhs_ok = match left {
                AssignTarget::Ident(n) => n != arr_name,
                AssignTarget::Member { obj, prop } => {
                    expr_ident_only_read_indexed(obj, arr_name, depth + 1)
                        && match prop {
                            MemberProp::Computed(k) => {
                                expr_ident_only_read_indexed(k, arr_name, depth + 1)
                            }
                            _ => true,
                        }
                }
                AssignTarget::Pattern(_) => false,
            };
            lhs_ok && expr_ident_only_read_indexed(right, arr_name, depth + 1)
        }
        Expr::Update { target, .. } => match target {
            AssignTarget::Ident(n) => n != arr_name,
            AssignTarget::Member { obj, prop } => {
                expr_ident_only_read_indexed(obj, arr_name, depth + 1)
                    && match prop {
                        MemberProp::Computed(k) => {
                            expr_ident_only_read_indexed(k, arr_name, depth + 1)
                        }
                        _ => true,
                    }
            }
            AssignTarget::Pattern(_) => false,
        },
        Expr::Unary(_, e) => expr_ident_only_read_indexed(e, arr_name, depth + 1),
        Expr::Binary(_, a, b) | Expr::Logical(_, a, b) => {
            expr_ident_only_read_indexed(a, arr_name, depth + 1)
                && expr_ident_only_read_indexed(b, arr_name, depth + 1)
        }
        Expr::Conditional { test, cons, alt } => {
            expr_ident_only_read_indexed(test, arr_name, depth + 1)
                && expr_ident_only_read_indexed(cons, arr_name, depth + 1)
                && expr_ident_only_read_indexed(alt, arr_name, depth + 1)
        }
        Expr::Call { callee, args, .. } | Expr::New { callee, args } => {
            expr_ident_only_read_indexed(callee, arr_name, depth + 1)
                && args.iter().all(|a| {
                    let (CallArg::Expr(e) | CallArg::Spread(e)) = a;
                    expr_ident_only_read_indexed(e, arr_name, depth + 1)
                })
        }
        Expr::Array(es) => es.iter().all(|e| match e {
            ArrayElem::Expr(x) | ArrayElem::Spread(x) => {
                expr_ident_only_read_indexed(x, arr_name, depth + 1)
            }
            ArrayElem::Hole => true,
        }),
        Expr::Object(ps) => ps.iter().all(|p| match p {
            ObjProp::Prop(_, v) | ObjProp::Spread(v) | ObjProp::CoverInit(_, v) => {
                expr_ident_only_read_indexed(v, arr_name, depth + 1)
            }
            _ => false,
        }),
        Expr::Template { exprs, .. } | Expr::Sequence(exprs) => exprs
            .iter()
            .all(|e| expr_ident_only_read_indexed(e, arr_name, depth + 1)),
        _ => false,
    }
}

pub(super) fn has_hoisted_var_or_func(stmts: &[Stmt]) -> bool {
    for s in stmts {
        match s {
            Stmt::VarDecl {
                kind: VarKind::Var, ..
            }
            | Stmt::FuncDecl(_) => return true,
            Stmt::Block(inner) => {
                if has_hoisted_var_or_func(inner) {
                    return true;
                }
            }
            Stmt::If { cons, alt, .. } => {
                if has_hoisted_var_or_func(std::slice::from_ref(cons.as_ref())) {
                    return true;
                }
                if let Some(a) = alt
                    && has_hoisted_var_or_func(std::slice::from_ref(a.as_ref()))
                {
                    return true;
                }
            }
            Stmt::While { body, .. } | Stmt::DoWhile { body, .. } => {
                if has_hoisted_var_or_func(std::slice::from_ref(body.as_ref())) {
                    return true;
                }
            }
            Stmt::For { init, body, .. } => {
                if let Some(fi) = init
                    && matches!(fi.as_ref(), ForInit::Var(VarKind::Var, _))
                {
                    return true;
                }
                if has_hoisted_var_or_func(std::slice::from_ref(body.as_ref())) {
                    return true;
                }
            }
            _ => {}
        }
    }
    false
}

pub(super) fn collect_func_top_bindings<'a>(
    stmts: &'a [Stmt],
    out_vars: &mut Vec<(String, bool, bool)>,
    seen: &mut FxHashSet<String>,
    out_funcs: &mut Vec<&'a FuncNode>,
) -> Option<()> {
    for s in stmts {
        match s {
            Stmt::VarDecl { kind, decls } => {
                let is_const = *kind == VarKind::Const;
                let is_tdz = *kind != VarKind::Var;
                for d in decls {
                    let Pattern::Ident(name) = &d.pat else {
                        return None;
                    };
                    if name == "arguments" {
                        return None;
                    }
                    if seen.insert(name.clone()) {
                        out_vars.push((name.clone(), is_const, is_tdz));
                    } else if is_tdz {
                        return None;
                    }
                }
            }
            Stmt::FuncDecl(f) => {
                let fname = f.name.as_deref()?;
                if fname == "arguments" {
                    return None;
                }
                if seen.insert(fname.to_owned()) {
                    out_vars.push((fname.to_owned(), false, false));
                }
                out_funcs.push(f);
            }
            _ => {
                collect_nested_vars(s, out_vars, seen)?;
            }
        }
    }
    Some(())
}

fn collect_nested_vars(
    stmt: &Stmt,
    out_vars: &mut Vec<(String, bool, bool)>,
    seen: &mut FxHashSet<String>,
) -> Option<()> {
    match stmt {
        Stmt::VarDecl {
            kind: VarKind::Var,
            decls,
        } => {
            for d in decls {
                let Pattern::Ident(name) = &d.pat else {
                    return None;
                };
                if name == "arguments" {
                    return None;
                }
                if seen.insert(name.clone()) {
                    out_vars.push((name.clone(), false, false));
                }
            }
            Some(())
        }
        Stmt::Block(inner) => {
            for s in inner {
                collect_nested_vars(s, out_vars, seen)?;
            }
            Some(())
        }
        Stmt::If { cons, alt, .. } => {
            collect_nested_vars(cons, out_vars, seen)?;
            if let Some(a) = alt {
                collect_nested_vars(a, out_vars, seen)?;
            }
            Some(())
        }
        Stmt::While { body, .. } | Stmt::DoWhile { body, .. } => {
            collect_nested_vars(body, out_vars, seen)
        }
        Stmt::For { init, body, .. } => {
            if let Some(fi) = init
                && let ForInit::Var(VarKind::Var, decls) = fi.as_ref()
            {
                for d in decls {
                    let Pattern::Ident(name) = &d.pat else {
                        return None;
                    };
                    if name == "arguments" {
                        return None;
                    }
                    if seen.insert(name.clone()) {
                        out_vars.push((name.clone(), false, false));
                    }
                }
            }
            collect_nested_vars(body, out_vars, seen)
        }
        _ => Some(()),
    }
}

/// Collects all identifiers referenced inside nested functions (eager or lazy)
/// so the enclosing function knows which variables must live in its `JsEnv`.
pub(super) fn collect_nested_free_stmts(
    stmts: &[Stmt],
    nested_free: &mut FxHashSet<String>,
    uses_this: &mut bool,
    has_captured_block_let: &mut bool,
) -> Option<()> {
    let mut block_lets: FxHashSet<String> = FxHashSet::default();
    collect_nested_free_inner(
        stmts,
        false,
        0,
        &mut block_lets,
        nested_free,
        uses_this,
        has_captured_block_let,
    )
}

fn collect_nested_free_inner(
    stmts: &[Stmt],
    in_block: bool,
    depth: usize,
    block_lets: &mut FxHashSet<String>,
    nested_free: &mut FxHashSet<String>,
    uses_this: &mut bool,
    has_captured_block_let: &mut bool,
) -> Option<()> {
    if depth > MAX_TIER0_AST_DEPTH {
        return None;
    }
    for s in stmts {
        match s {
            Stmt::Empty | Stmt::Break(_) | Stmt::Continue(_) => {}
            Stmt::Expr(e) | Stmt::Throw(e) => {
                collect_nested_free_expr(e, depth + 1, nested_free, uses_this)?;
            }
            Stmt::Return(Some(e)) => {
                collect_nested_free_expr(e, depth + 1, nested_free, uses_this)?;
            }
            Stmt::Return(None) => {}
            Stmt::VarDecl { kind, decls } => {
                for d in decls {
                    if in_block
                        && *kind != VarKind::Var
                        && let Pattern::Ident(n) = &d.pat
                    {
                        block_lets.insert(n.clone());
                    }
                    if let Some(init) = &d.init {
                        collect_nested_free_expr(init, depth + 1, nested_free, uses_this)?;
                    }
                }
            }
            Stmt::Block(inner) => {
                collect_nested_free_inner(
                    inner,
                    true,
                    depth + 1,
                    block_lets,
                    nested_free,
                    uses_this,
                    has_captured_block_let,
                )?;
            }
            Stmt::If { test, cons, alt } => {
                collect_nested_free_expr(test, depth + 1, nested_free, uses_this)?;
                collect_nested_free_inner(
                    std::slice::from_ref(cons.as_ref()),
                    true,
                    depth + 1,
                    block_lets,
                    nested_free,
                    uses_this,
                    has_captured_block_let,
                )?;
                if let Some(a) = alt {
                    collect_nested_free_inner(
                        std::slice::from_ref(a.as_ref()),
                        true,
                        depth + 1,
                        block_lets,
                        nested_free,
                        uses_this,
                        has_captured_block_let,
                    )?;
                }
            }
            Stmt::While { test, body } | Stmt::DoWhile { body, test } => {
                collect_nested_free_expr(test, depth + 1, nested_free, uses_this)?;
                collect_nested_free_inner(
                    std::slice::from_ref(body.as_ref()),
                    true,
                    depth + 1,
                    block_lets,
                    nested_free,
                    uses_this,
                    has_captured_block_let,
                )?;
            }
            Stmt::For {
                init,
                test,
                update,
                body,
            } => {
                if let Some(fi) = init {
                    match fi.as_ref() {
                        ForInit::Expr(e) => {
                            collect_nested_free_expr(e, depth + 1, nested_free, uses_this)?;
                        }
                        ForInit::Var(kind, decls) => {
                            for d in decls {
                                if *kind != VarKind::Var
                                    && let Pattern::Ident(n) = &d.pat
                                {
                                    block_lets.insert(n.clone());
                                }
                                if let Some(e) = &d.init {
                                    collect_nested_free_expr(e, depth + 1, nested_free, uses_this)?;
                                }
                            }
                        }
                    }
                }
                if let Some(t) = test {
                    collect_nested_free_expr(t, depth + 1, nested_free, uses_this)?;
                }
                if let Some(u) = update {
                    collect_nested_free_expr(u, depth + 1, nested_free, uses_this)?;
                }
                collect_nested_free_inner(
                    std::slice::from_ref(body.as_ref()),
                    true,
                    depth + 1,
                    block_lets,
                    nested_free,
                    uses_this,
                    has_captured_block_let,
                )?;
            }
            Stmt::FuncDecl(f) => {
                collect_all_idents_in_func(f, depth + 1, nested_free, uses_this)?;
            }
            _ => return None,
        }
    }
    for b in block_lets.iter() {
        if nested_free.contains(b) {
            *has_captured_block_let = true;
        }
    }
    Some(())
}

fn collect_nested_free_expr(
    expr: &Expr,
    depth: usize,
    nested_free: &mut FxHashSet<String>,
    uses_this: &mut bool,
) -> Option<()> {
    if depth > MAX_TIER0_AST_DEPTH {
        return None;
    }
    match expr {
        Expr::This => *uses_this = true,
        Expr::Function(f) | Expr::Arrow(f) => {
            collect_all_idents_in_func(f, depth + 1, nested_free, uses_this)?;
        }
        Expr::Array(es) => {
            for e in es {
                if let ArrayElem::Expr(x) | ArrayElem::Spread(x) = e {
                    collect_nested_free_expr(x, depth + 1, nested_free, uses_this)?;
                }
            }
        }
        Expr::Object(ps) => {
            for p in ps {
                if let ObjProp::Prop(_, v) | ObjProp::Spread(v) | ObjProp::CoverInit(_, v) = p {
                    collect_nested_free_expr(v, depth + 1, nested_free, uses_this)?;
                }
            }
        }
        Expr::Template { exprs, .. } | Expr::Sequence(exprs) => {
            for e in exprs {
                collect_nested_free_expr(e, depth + 1, nested_free, uses_this)?;
            }
        }
        Expr::Unary(_, e) => collect_nested_free_expr(e, depth + 1, nested_free, uses_this)?,
        Expr::Update {
            target: AssignTarget::Member { obj, prop },
            ..
        } => {
            collect_nested_free_expr(obj, depth + 1, nested_free, uses_this)?;
            if let MemberProp::Computed(k) = prop {
                collect_nested_free_expr(k, depth + 1, nested_free, uses_this)?;
            }
        }
        Expr::Binary(_, a, b) | Expr::Logical(_, a, b) => {
            collect_nested_free_expr(a, depth + 1, nested_free, uses_this)?;
            collect_nested_free_expr(b, depth + 1, nested_free, uses_this)?;
        }
        Expr::Assign { left, right, .. } => {
            if let AssignTarget::Member { obj, prop } = left {
                collect_nested_free_expr(obj, depth + 1, nested_free, uses_this)?;
                if let MemberProp::Computed(k) = prop {
                    collect_nested_free_expr(k, depth + 1, nested_free, uses_this)?;
                }
            }
            collect_nested_free_expr(right, depth + 1, nested_free, uses_this)?;
        }
        Expr::Conditional { test, cons, alt } => {
            collect_nested_free_expr(test, depth + 1, nested_free, uses_this)?;
            collect_nested_free_expr(cons, depth + 1, nested_free, uses_this)?;
            collect_nested_free_expr(alt, depth + 1, nested_free, uses_this)?;
        }
        Expr::Member { obj, prop, .. } => {
            collect_nested_free_expr(obj, depth + 1, nested_free, uses_this)?;
            if let MemberProp::Computed(k) = prop {
                collect_nested_free_expr(k, depth + 1, nested_free, uses_this)?;
            }
        }
        Expr::Call { callee, args, .. } | Expr::New { callee, args } => {
            collect_nested_free_expr(callee, depth + 1, nested_free, uses_this)?;
            for a in args {
                let (CallArg::Expr(e) | CallArg::Spread(e)) = a;
                collect_nested_free_expr(e, depth + 1, nested_free, uses_this)?;
            }
        }
        _ => {}
    }
    Some(())
}

/// Conservatively collects all identifier names referenced anywhere inside `f`
/// (including nested lazy functions via `lazy.free_idents`).
fn collect_all_idents_in_func(
    f: &FuncNode,
    depth: usize,
    out: &mut FxHashSet<String>,
    parent_arrow_uses_this: &mut bool,
) -> Option<()> {
    if depth > MAX_TIER0_AST_DEPTH {
        return None;
    }
    if let Some(lb) = &f.lazy {
        for id in &lb.free_idents {
            out.insert(id.clone());
        }
        if lb.arrow_uses_this {
            *parent_arrow_uses_this = true;
        }
        return Some(());
    }
    let mut inner_this = false;
    collect_idents_stmts(&f.body, depth + 1, out, &mut inner_this)?;
    if f.is_arrow && inner_this {
        *parent_arrow_uses_this = true;
    }
    Some(())
}

pub(super) fn collect_idents_stmts(
    stmts: &[Stmt],
    depth: usize,
    out: &mut FxHashSet<String>,
    uses_this: &mut bool,
) -> Option<()> {
    if depth > MAX_TIER0_AST_DEPTH {
        return None;
    }
    for s in stmts {
        match s {
            Stmt::Expr(e) | Stmt::Throw(e) => collect_idents_expr(e, depth + 1, out, uses_this)?,
            Stmt::Return(Some(e)) => collect_idents_expr(e, depth + 1, out, uses_this)?,
            Stmt::VarDecl { decls, .. } => {
                for d in decls {
                    if let Some(e) = &d.init {
                        collect_idents_expr(e, depth + 1, out, uses_this)?;
                    }
                }
            }
            Stmt::Block(inner) => collect_idents_stmts(inner, depth + 1, out, uses_this)?,
            Stmt::If { test, cons, alt } => {
                collect_idents_expr(test, depth + 1, out, uses_this)?;
                collect_idents_stmts(
                    std::slice::from_ref(cons.as_ref()),
                    depth + 1,
                    out,
                    uses_this,
                )?;
                if let Some(a) = alt {
                    collect_idents_stmts(
                        std::slice::from_ref(a.as_ref()),
                        depth + 1,
                        out,
                        uses_this,
                    )?;
                }
            }
            Stmt::While { test, body } | Stmt::DoWhile { body, test } => {
                collect_idents_expr(test, depth + 1, out, uses_this)?;
                collect_idents_stmts(
                    std::slice::from_ref(body.as_ref()),
                    depth + 1,
                    out,
                    uses_this,
                )?;
            }
            Stmt::For {
                init,
                test,
                update,
                body,
            } => {
                if let Some(fi) = init {
                    match fi.as_ref() {
                        ForInit::Expr(e) => collect_idents_expr(e, depth + 1, out, uses_this)?,
                        ForInit::Var(_, decls) => {
                            for d in decls {
                                if let Some(e) = &d.init {
                                    collect_idents_expr(e, depth + 1, out, uses_this)?;
                                }
                            }
                        }
                    }
                }
                if let Some(t) = test {
                    collect_idents_expr(t, depth + 1, out, uses_this)?;
                }
                if let Some(u) = update {
                    collect_idents_expr(u, depth + 1, out, uses_this)?;
                }
                collect_idents_stmts(
                    std::slice::from_ref(body.as_ref()),
                    depth + 1,
                    out,
                    uses_this,
                )?;
            }
            Stmt::FuncDecl(f) => collect_all_idents_in_func(f, depth + 1, out, uses_this)?,
            _ => {}
        }
    }
    Some(())
}

fn collect_idents_expr(
    expr: &Expr,
    depth: usize,
    out: &mut FxHashSet<String>,
    uses_this: &mut bool,
) -> Option<()> {
    if depth > MAX_TIER0_AST_DEPTH {
        return None;
    }
    match expr {
        Expr::This => *uses_this = true,
        Expr::Ident(n) => {
            out.insert(n.clone());
        }
        Expr::Function(f) | Expr::Arrow(f) => {
            collect_all_idents_in_func(f, depth + 1, out, uses_this)?;
        }
        Expr::Array(es) => {
            for e in es {
                if let ArrayElem::Expr(x) | ArrayElem::Spread(x) = e {
                    collect_idents_expr(x, depth + 1, out, uses_this)?;
                }
            }
        }
        Expr::Object(ps) => {
            for p in ps {
                if let ObjProp::Prop(_, v) | ObjProp::Spread(v) | ObjProp::CoverInit(_, v) = p {
                    collect_idents_expr(v, depth + 1, out, uses_this)?;
                }
            }
        }
        Expr::Template { exprs, .. } | Expr::Sequence(exprs) => {
            for e in exprs {
                collect_idents_expr(e, depth + 1, out, uses_this)?;
            }
        }
        Expr::Unary(_, e) => collect_idents_expr(e, depth + 1, out, uses_this)?,
        Expr::Update { target, .. } => match target {
            AssignTarget::Ident(n) => {
                out.insert(n.clone());
            }
            AssignTarget::Member { obj, prop } => {
                collect_idents_expr(obj, depth + 1, out, uses_this)?;
                if let MemberProp::Computed(k) = prop {
                    collect_idents_expr(k, depth + 1, out, uses_this)?;
                }
            }
            AssignTarget::Pattern(_) => {}
        },
        Expr::Binary(_, a, b) | Expr::Logical(_, a, b) => {
            collect_idents_expr(a, depth + 1, out, uses_this)?;
            collect_idents_expr(b, depth + 1, out, uses_this)?;
        }
        Expr::Assign { left, right, .. } => {
            match left {
                AssignTarget::Ident(n) => {
                    out.insert(n.clone());
                }
                AssignTarget::Member { obj, prop } => {
                    collect_idents_expr(obj, depth + 1, out, uses_this)?;
                    if let MemberProp::Computed(k) = prop {
                        collect_idents_expr(k, depth + 1, out, uses_this)?;
                    }
                }
                AssignTarget::Pattern(_) => {}
            }
            collect_idents_expr(right, depth + 1, out, uses_this)?;
        }
        Expr::Conditional { test, cons, alt } => {
            collect_idents_expr(test, depth + 1, out, uses_this)?;
            collect_idents_expr(cons, depth + 1, out, uses_this)?;
            collect_idents_expr(alt, depth + 1, out, uses_this)?;
        }
        Expr::Member { obj, prop, .. } => {
            collect_idents_expr(obj, depth + 1, out, uses_this)?;
            if let MemberProp::Computed(k) = prop {
                collect_idents_expr(k, depth + 1, out, uses_this)?;
            }
        }
        Expr::Call { callee, args, .. } | Expr::New { callee, args } => {
            collect_idents_expr(callee, depth + 1, out, uses_this)?;
            for a in args {
                let (CallArg::Expr(e) | CallArg::Spread(e)) = a;
                collect_idents_expr(e, depth + 1, out, uses_this)?;
            }
        }
        _ => {}
    }
    Some(())
}

pub(super) fn is_array_index_str(s: &str) -> bool {
    if s.is_empty() || s.len() > 10 {
        return false;
    }
    let bytes = s.as_bytes();
    if bytes.len() > 1 && bytes[0] == b'0' {
        return false;
    }
    if !bytes.iter().all(u8::is_ascii_digit) {
        return false;
    }
    s.parse::<u32>().is_ok_and(|v| v < u32::MAX)
}

pub(super) fn binop_to_vm(op: BinOp) -> Op {
    match op {
        BinOp::Add => Op::Add,
        BinOp::Sub => Op::Sub,
        BinOp::Mul => Op::Mul,
        BinOp::Div => Op::Div,
        BinOp::Mod => Op::Mod,
        BinOp::Pow => Op::Pow,
        BinOp::Eq => Op::Eq,
        BinOp::Neq => Op::Neq,
        BinOp::StrictEq => Op::StrictEq,
        BinOp::StrictNeq => Op::StrictNeq,
        BinOp::Lt => Op::Lt,
        BinOp::Le => Op::Le,
        BinOp::Gt => Op::Gt,
        BinOp::Ge => Op::Ge,
        BinOp::BitAnd => Op::BitAnd,
        BinOp::BitOr => Op::BitOr,
        BinOp::BitXor => Op::BitXor,
        BinOp::Shl => Op::Shl,
        BinOp::Shr => Op::Shr,
        BinOp::UShr => Op::UShr,
        BinOp::In => Op::In,
        BinOp::Instanceof => Op::Instanceof,
    }
}

pub(super) fn assign_compound_op(op: AssignOp) -> Option<Op> {
    Some(match op {
        AssignOp::Add => Op::Add,
        AssignOp::Sub => Op::Sub,
        AssignOp::Mul => Op::Mul,
        AssignOp::Div => Op::Div,
        AssignOp::Mod => Op::Mod,
        AssignOp::Pow => Op::Pow,
        AssignOp::BitAnd => Op::BitAnd,
        AssignOp::BitOr => Op::BitOr,
        AssignOp::BitXor => Op::BitXor,
        AssignOp::Shl => Op::Shl,
        AssignOp::Shr => Op::Shr,
        AssignOp::UShr => Op::UShr,
        AssignOp::Assign | AssignOp::And | AssignOp::Or | AssignOp::Nullish => return None,
    })
}
