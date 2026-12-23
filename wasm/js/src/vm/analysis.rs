//! Static AST capture, scope, and loop-bound analysis for the selective Tier-0
//! bytecode compiler.

use crate::ast::{
    ArrayElem, AssignOp, AssignTarget, BinOp, CallArg, Expr, ForInit, FuncNode, MemberProp,
    ObjProp, Pattern, Stmt, VarKind,
};
use crate::fxhash::FxHashSet;

use super::bytecode::Op;

/// Constant loop trip-count threshold above which a lazy function is routed
/// straight to the WASM compiler instead of Tier-0 bytecode.
const MAX_TIER0_CONST_LOOP_BOUND: f64 = 1000.0;

/// Maximum AST recursion depth allowed in Tier-0 analysis/compilation before
/// bailing out cleanly to the iterative WASM IR compiler (protects `wasm32` stack).
pub(super) const MAX_TIER0_AST_DEPTH: usize = 48;

pub(super) fn has_large_const_bound(test: &Expr) -> bool {
    if let Expr::Binary(
        BinOp::Lt | BinOp::Le | BinOp::Gt | BinOp::Ge | BinOp::Neq | BinOp::StrictNeq,
        lhs,
        rhs,
    ) = test
    {
        if let Expr::Number(n) = rhs.as_ref()
            && *n >= MAX_TIER0_CONST_LOOP_BOUND
        {
            return true;
        }
        if let Expr::Number(n) = lhs.as_ref()
            && *n >= MAX_TIER0_CONST_LOOP_BOUND
        {
            return true;
        }
    }
    false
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
