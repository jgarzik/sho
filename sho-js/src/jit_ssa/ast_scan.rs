//! Pure AST scan helpers used by [`super::build`] for `var` hoisting,
//! loop-carried variable discovery, `f64` widening hints, and inline budgeting.

use crate::ast::{
    ArrayElem, AssignOp, AssignTarget, BinOp, CallArg, Expr, ForInit, FuncNode, MemberProp,
    ObjProp, Pattern, Stmt, UnaryOp, VarKind,
};
use crate::fxhash::FxHashSet as HashSet;
use crate::gc::{ARRAY_ELEM_BOXED, ARRAY_ELEM_F64, ARRAY_ELEM_I32, TypedArrayKind};
use crate::jit_ssa::agg::{MAX_SSA_ARR_LIT_ELEMS, extract_plain_obj_keys};
use crate::jit_ssa::ir::SsaType;

/// Iteratively verifies that `func` is SSA-eligible and has bounded AST depth
/// (`<= 64`) and node count (`<= 2048`) before cloning/retaining its AST for
/// Tier-2 JS-SSA. Prevents deep pathological expression chains (e.g. 1500-deep
/// binary/member chains) from overflowing the stack during recursive `Clone` or
/// SSA lowering.
pub(crate) fn is_ssa_ast_retainable(func: &FuncNode, has_synthetic_class_ctx: bool) -> bool {
    const MAX_DEPTH: usize = 64;
    const MAX_NODES: usize = 2048;

    if has_synthetic_class_ctx || !is_ssa_eligible(func) || func.body.len() > 256 {
        return false;
    }
    let mut nodes = 0usize;
    let mut stmt_stack: Vec<(&Stmt, usize)> = func.body.iter().map(|s| (s, 0)).collect();
    let mut expr_stack: Vec<(&Expr, usize)> = Vec::new();

    while let Some((stmt, depth)) = stmt_stack.pop() {
        nodes += 1;
        if depth > MAX_DEPTH || nodes > MAX_NODES {
            return false;
        }
        match stmt {
            Stmt::Empty | Stmt::Break(_) | Stmt::Continue(_) | Stmt::Return(None) => {}
            Stmt::Block(b) => {
                for s in b {
                    stmt_stack.push((s, depth + 1));
                }
            }
            Stmt::VarDecl { decls, .. } => {
                for d in decls {
                    if let Some(init) = &d.init {
                        expr_stack.push((init, depth + 1));
                    }
                }
            }
            Stmt::Expr(e) | Stmt::Return(Some(e)) => expr_stack.push((e, depth + 1)),
            Stmt::If { test, cons, alt } => {
                expr_stack.push((test, depth + 1));
                stmt_stack.push((cons, depth + 1));
                if let Some(a) = alt {
                    stmt_stack.push((a, depth + 1));
                }
            }
            Stmt::While { test, body } | Stmt::DoWhile { body, test } => {
                expr_stack.push((test, depth + 1));
                stmt_stack.push((body, depth + 1));
            }
            Stmt::For {
                init,
                test,
                update,
                body,
            } => {
                if let Some(fi) = init.as_deref() {
                    match fi {
                        ForInit::Expr(e) => expr_stack.push((e, depth + 1)),
                        ForInit::Var(_, decls) => {
                            for d in decls {
                                if let Some(e) = &d.init {
                                    expr_stack.push((e, depth + 1));
                                }
                            }
                        }
                    }
                }
                if let Some(t) = test {
                    expr_stack.push((t, depth + 1));
                }
                if let Some(u) = update {
                    expr_stack.push((u, depth + 1));
                }
                stmt_stack.push((body, depth + 1));
            }
            // Any other statement kind (`Try`, `With`, `Switch`, nested `Class`,
            // etc.) is not lowered by `jit_ssa::build`, so skip AST retention.
            _ => return false,
        }

        while let Some((expr, edepth)) = expr_stack.pop() {
            nodes += 1;
            if edepth > MAX_DEPTH || nodes > MAX_NODES {
                return false;
            }
            match expr {
                Expr::Number(_) | Expr::Bool(_) | Expr::Null | Expr::This | Expr::Ident(_) => {}
                Expr::Object(props) => {
                    if extract_plain_obj_keys(props).is_none() {
                        return false;
                    }
                    for p in props {
                        if let ObjProp::Prop(_, val) = p {
                            expr_stack.push((val, edepth + 1));
                        }
                    }
                }
                Expr::Array(elems) => {
                    if elems.len() > MAX_SSA_ARR_LIT_ELEMS {
                        return false;
                    }
                    for el in elems {
                        match el {
                            ArrayElem::Expr(e) => expr_stack.push((e, edepth + 1)),
                            ArrayElem::Spread(_) | ArrayElem::Hole => return false,
                        }
                    }
                }
                Expr::Unary(_, a) => expr_stack.push((a, edepth + 1)),
                Expr::Binary(_, l, r) => {
                    expr_stack.push((l, edepth + 1));
                    expr_stack.push((r, edepth + 1));
                }
                Expr::Assign { left, right, .. } => {
                    if let AssignTarget::Member { obj, prop } = left {
                        expr_stack.push((obj, edepth + 1));
                        if let MemberProp::Computed(p) = prop {
                            expr_stack.push((p, edepth + 1));
                        }
                    }
                    expr_stack.push((right, edepth + 1));
                }
                Expr::Update {
                    target: AssignTarget::Ident(_),
                    ..
                } => {}
                Expr::Conditional { test, cons, alt } => {
                    expr_stack.push((test, edepth + 1));
                    expr_stack.push((cons, edepth + 1));
                    expr_stack.push((alt, edepth + 1));
                }
                Expr::Sequence(es) => {
                    for e in es {
                        expr_stack.push((e, edepth + 1));
                    }
                }
                Expr::Member { obj, prop, .. } => {
                    expr_stack.push((obj, edepth + 1));
                    if let MemberProp::Computed(p) = prop {
                        expr_stack.push((p, edepth + 1));
                    }
                }
                Expr::Call { callee, args, .. } => {
                    expr_stack.push((callee, edepth + 1));
                    for a in args {
                        match a {
                            CallArg::Expr(e) => expr_stack.push((e, edepth + 1)),
                            CallArg::Spread(_) => return false,
                        }
                    }
                }
                _ => return false,
            }
        }
    }
    true
}

pub(super) fn is_ssa_eligible(func: &FuncNode) -> bool {
    if func.is_generator || func.is_async || func.rest.is_some() || func.lazy.is_some() {
        return false;
    }
    if func.params.len() > 8 {
        return false;
    }
    func.params.iter().all(|p| matches!(p, Pattern::Ident(_)))
}

pub(super) fn ta_elem_ssa_type(kind: TypedArrayKind) -> Option<SsaType> {
    match kind {
        TypedArrayKind::Int8
        | TypedArrayKind::Uint8
        | TypedArrayKind::Int16
        | TypedArrayKind::Uint16
        | TypedArrayKind::Int32 => Some(SsaType::Int32),
        TypedArrayKind::Uint32 | TypedArrayKind::Float32 | TypedArrayKind::Float64 => {
            Some(SsaType::Float64)
        }
        _ => None,
    }
}

pub(super) fn arr_elem_ssa_type(elem_kind: u8) -> Option<SsaType> {
    match elem_kind {
        ARRAY_ELEM_I32 => Some(SsaType::Int32),
        ARRAY_ELEM_F64 => Some(SsaType::Float64),
        ARRAY_ELEM_BOXED => Some(SsaType::Any),
        _ => None,
    }
}

pub(super) fn unify_ssa_types(a: Option<SsaType>, b: Option<SsaType>) -> SsaType {
    match (a, b) {
        (Some(x), Some(y)) if x == y => x,
        (Some(SsaType::Int32), Some(SsaType::Float64))
        | (Some(SsaType::Float64), Some(SsaType::Int32)) => SsaType::Float64,
        (Some(x), None) | (None, Some(x)) => x,
        _ => SsaType::Any,
    }
}

pub(super) fn assign_to_binop(op: AssignOp) -> Option<BinOp> {
    Some(match op {
        AssignOp::Add => BinOp::Add,
        AssignOp::Sub => BinOp::Sub,
        AssignOp::Mul => BinOp::Mul,
        AssignOp::Div => BinOp::Div,
        AssignOp::BitAnd => BinOp::BitAnd,
        AssignOp::BitOr => BinOp::BitOr,
        AssignOp::BitXor => BinOp::BitXor,
        AssignOp::Shl => BinOp::Shl,
        AssignOp::Shr => BinOp::Shr,
        AssignOp::UShr => BinOp::UShr,
        _ => return None,
    })
}

pub(super) fn collect_var_decls(stmts: &[Stmt], out: &mut HashSet<String>) {
    for s in stmts {
        match s {
            Stmt::VarDecl {
                kind: VarKind::Var,
                decls,
            } => {
                for d in decls {
                    if let Pattern::Ident(n) = &d.pat {
                        out.insert(n.clone());
                    }
                }
            }
            Stmt::Block(b) => collect_var_decls(b, out),
            Stmt::If { cons, alt, .. } => {
                collect_var_decls(std::slice::from_ref(cons), out);
                if let Some(a) = alt {
                    collect_var_decls(std::slice::from_ref(a), out);
                }
            }
            Stmt::While { body, .. } | Stmt::DoWhile { body, .. } => {
                collect_var_decls(std::slice::from_ref(body), out);
            }
            Stmt::For { init, body, .. } => {
                if let Some(ForInit::Var(VarKind::Var, decls)) = init.as_deref() {
                    for d in decls {
                        if let Pattern::Ident(n) = &d.pat {
                            out.insert(n.clone());
                        }
                    }
                }
                collect_var_decls(std::slice::from_ref(body), out);
            }
            _ => {}
        }
    }
}

pub(crate) fn collect_mutated_in_stmt(stmt: &Stmt, out: &mut HashSet<String>) {
    match stmt {
        Stmt::Block(b) => {
            for s in b {
                collect_mutated_in_stmt(s, out);
            }
        }
        Stmt::VarDecl { decls, .. } => {
            for d in decls {
                if let Pattern::Ident(n) = &d.pat {
                    out.insert(n.clone());
                }
                if let Some(init) = &d.init {
                    collect_mutated_in_expr(init, out);
                }
            }
        }
        Stmt::Expr(e) => collect_mutated_in_expr(e, out),
        Stmt::Return(Some(e)) => collect_mutated_in_expr(e, out),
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
            if let Some(fi) = init.as_deref() {
                match fi {
                    ForInit::Var(_, decls) => {
                        for d in decls {
                            if let Pattern::Ident(n) = &d.pat {
                                out.insert(n.clone());
                            }
                            if let Some(i) = &d.init {
                                collect_mutated_in_expr(i, out);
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
        _ => {}
    }
}

pub(super) fn collect_mutated_in_expr(expr: &Expr, out: &mut HashSet<String>) {
    match expr {
        Expr::Assign { left, right, .. } => {
            match left {
                AssignTarget::Ident(n) => {
                    out.insert(n.clone());
                }
                AssignTarget::Member { obj, prop } => {
                    collect_mutated_in_expr(obj, out);
                    if let MemberProp::Computed(p) = prop {
                        collect_mutated_in_expr(p, out);
                    }
                }
                _ => {}
            }
            collect_mutated_in_expr(right, out);
        }
        Expr::Update { target, .. } => match target {
            AssignTarget::Ident(n) => {
                out.insert(n.clone());
            }
            AssignTarget::Member { obj, prop } => {
                collect_mutated_in_expr(obj, out);
                if let MemberProp::Computed(p) = prop {
                    collect_mutated_in_expr(p, out);
                }
            }
            _ => {}
        },
        Expr::Binary(_, left, right) => {
            collect_mutated_in_expr(left, out);
            collect_mutated_in_expr(right, out);
        }
        Expr::Unary(_, arg) => collect_mutated_in_expr(arg, out),
        Expr::Conditional { test, cons, alt } => {
            collect_mutated_in_expr(test, out);
            collect_mutated_in_expr(cons, out);
            collect_mutated_in_expr(alt, out);
        }
        Expr::Sequence(es) => {
            for e in es {
                collect_mutated_in_expr(e, out);
            }
        }
        Expr::Call { callee, args, .. } => {
            collect_mutated_in_expr(callee, out);
            for a in args {
                let (CallArg::Expr(e) | CallArg::Spread(e)) = a;
                collect_mutated_in_expr(e, out);
            }
        }
        Expr::Member { obj, prop, .. } => {
            collect_mutated_in_expr(obj, out);
            if let MemberProp::Computed(p) = prop {
                collect_mutated_in_expr(p, out);
            }
        }
        Expr::Object(props) => {
            for p in props {
                if let ObjProp::Prop(_, val) = p {
                    collect_mutated_in_expr(val, out);
                }
            }
        }
        Expr::Array(elems) => {
            for el in elems {
                if let ArrayElem::Expr(e) | ArrayElem::Spread(e) = el {
                    collect_mutated_in_expr(e, out);
                }
            }
        }
        _ => {}
    }
}

pub(super) fn stmt_may_assign_f64(stmt: &Stmt, update: Option<&Expr>, var_name: &str) -> bool {
    if let Some(u) = update
        && expr_may_assign_f64(u, var_name)
    {
        return true;
    }
    match stmt {
        Stmt::Block(b) => b.iter().any(|s| stmt_may_assign_f64(s, None, var_name)),
        Stmt::Expr(e) => expr_may_assign_f64(e, var_name),
        Stmt::If { cons, alt, .. } => {
            stmt_may_assign_f64(cons, None, var_name)
                || alt
                    .as_deref()
                    .is_some_and(|a| stmt_may_assign_f64(a, None, var_name))
        }
        Stmt::While { body, .. } | Stmt::DoWhile { body, .. } | Stmt::For { body, .. } => {
            stmt_may_assign_f64(body, None, var_name)
        }
        _ => false,
    }
}

fn expr_may_assign_f64(expr: &Expr, var_name: &str) -> bool {
    match expr {
        Expr::Assign { op, left, right } => {
            if let AssignTarget::Ident(n) = left
                && n == var_name
                && (*op == AssignOp::Div || expr_contains_f64(right))
            {
                return true;
            }
            expr_may_assign_f64(right, var_name)
        }
        Expr::Sequence(es) => es.iter().any(|e| expr_may_assign_f64(e, var_name)),
        _ => false,
    }
}

fn expr_contains_f64(expr: &Expr) -> bool {
    match expr {
        Expr::Number(n) => {
            let i = *n as i32;
            f64::from(i) != *n
        }
        // Bitwise operations always truncate their result to a signed 32-bit int.
        Expr::Binary(
            BinOp::BitAnd | BinOp::BitOr | BinOp::BitXor | BinOp::Shl | BinOp::Shr,
            _,
            _,
        )
        | Expr::Unary(UnaryOp::BitNot, _) => false,
        Expr::Binary(BinOp::Div, _, _) => true,
        Expr::Binary(_, left, right) => expr_contains_f64(left) || expr_contains_f64(right),
        Expr::Unary(UnaryOp::Pos, _) => true,
        Expr::Unary(_, arg) => expr_contains_f64(arg),
        Expr::Call { callee, .. } => matches!(
            callee.as_ref(),
            Expr::Member {
                prop: MemberProp::Named(m),
                ..
            } if matches!(m.as_str(), "sqrt" | "abs" | "floor" | "ceil" | "trunc" | "round" | "min" | "max")
        ),
        _ => false,
    }
}

pub(super) fn count_ast_nodes(stmts: &[Stmt]) -> usize {
    let mut n = 0usize;
    let mut stmt_stack: Vec<&Stmt> = stmts.iter().collect();
    let mut expr_stack: Vec<&Expr> = Vec::new();
    while let Some(s) = stmt_stack.pop() {
        n += 1;
        match s {
            Stmt::Block(b) => stmt_stack.extend(b.iter()),
            Stmt::VarDecl { decls, .. } => {
                for d in decls {
                    if let Some(e) = &d.init {
                        expr_stack.push(e);
                    }
                }
            }
            Stmt::Expr(e) | Stmt::Return(Some(e)) => expr_stack.push(e),
            Stmt::If { test, cons, alt } => {
                expr_stack.push(test);
                stmt_stack.push(cons);
                if let Some(a) = alt {
                    stmt_stack.push(a);
                }
            }
            Stmt::While { test, body } | Stmt::DoWhile { body, test } => {
                expr_stack.push(test);
                stmt_stack.push(body);
            }
            Stmt::For {
                init,
                test,
                update,
                body,
            } => {
                if let Some(fi) = init.as_deref() {
                    match fi {
                        ForInit::Expr(e) => expr_stack.push(e),
                        ForInit::Var(_, decls) => {
                            for d in decls {
                                if let Some(e) = &d.init {
                                    expr_stack.push(e);
                                }
                            }
                        }
                    }
                }
                if let Some(t) = test {
                    expr_stack.push(t);
                }
                if let Some(u) = update {
                    expr_stack.push(u);
                }
                stmt_stack.push(body);
            }
            _ => {}
        }
        while let Some(e) = expr_stack.pop() {
            n += 1;
            match e {
                Expr::Unary(_, a) => expr_stack.push(a),
                Expr::Binary(_, l, r) | Expr::Logical(_, l, r) => {
                    expr_stack.push(l);
                    expr_stack.push(r);
                }
                Expr::Assign { left, right, .. } => {
                    if let AssignTarget::Member { obj, prop } = left {
                        expr_stack.push(obj);
                        if let MemberProp::Computed(p) = prop {
                            expr_stack.push(p);
                        }
                    }
                    expr_stack.push(right);
                }
                Expr::Conditional { test, cons, alt } => {
                    expr_stack.push(test);
                    expr_stack.push(cons);
                    expr_stack.push(alt);
                }
                Expr::Sequence(es) => expr_stack.extend(es.iter()),
                Expr::Member { obj, prop, .. } => {
                    expr_stack.push(obj);
                    if let MemberProp::Computed(p) = prop {
                        expr_stack.push(p);
                    }
                }
                Expr::Call { callee, args, .. } => {
                    expr_stack.push(callee);
                    for a in args {
                        let (CallArg::Expr(ae) | CallArg::Spread(ae)) = a;
                        expr_stack.push(ae);
                    }
                }
                Expr::Object(props) => {
                    for p in props {
                        if let ObjProp::Prop(_, val) = p {
                            expr_stack.push(val);
                        }
                    }
                }
                Expr::Array(elems) => {
                    for el in elems {
                        if let ArrayElem::Expr(ae) | ArrayElem::Spread(ae) = el {
                            expr_stack.push(ae);
                        }
                    }
                }
                _ => {}
            }
        }
    }
    n
}

/// Returns `true` if `stmts` contains `Expr::This` (used to reject speculative
/// inlining of callees that reference `this`, preventing caller `this` leakage).
pub(super) fn ast_contains_this(stmts: &[Stmt]) -> bool {
    let mut stmt_stack: Vec<&Stmt> = stmts.iter().collect();
    let mut expr_stack: Vec<&Expr> = Vec::new();
    while let Some(s) = stmt_stack.pop() {
        match s {
            Stmt::Block(b) => stmt_stack.extend(b.iter()),
            Stmt::VarDecl { decls, .. } => {
                for d in decls {
                    if let Some(e) = &d.init {
                        expr_stack.push(e);
                    }
                }
            }
            Stmt::Expr(e) | Stmt::Return(Some(e)) => expr_stack.push(e),
            Stmt::If { test, cons, alt } => {
                expr_stack.push(test);
                stmt_stack.push(cons);
                if let Some(a) = alt {
                    stmt_stack.push(a);
                }
            }
            Stmt::While { test, body } | Stmt::DoWhile { body, test } => {
                expr_stack.push(test);
                stmt_stack.push(body);
            }
            Stmt::For {
                init,
                test,
                update,
                body,
            } => {
                if let Some(fi) = init.as_deref() {
                    match fi {
                        ForInit::Expr(e) => expr_stack.push(e),
                        ForInit::Var(_, decls) => {
                            for d in decls {
                                if let Some(e) = &d.init {
                                    expr_stack.push(e);
                                }
                            }
                        }
                    }
                }
                if let Some(t) = test {
                    expr_stack.push(t);
                }
                if let Some(u) = update {
                    expr_stack.push(u);
                }
                stmt_stack.push(body);
            }
            _ => {}
        }
        while let Some(e) = expr_stack.pop() {
            match e {
                Expr::This => return true,
                Expr::Unary(_, a) => expr_stack.push(a),
                Expr::Binary(_, l, r) | Expr::Logical(_, l, r) => {
                    expr_stack.push(l);
                    expr_stack.push(r);
                }
                Expr::Assign { left, right, .. } => {
                    if let AssignTarget::Member { obj, prop } = left {
                        expr_stack.push(obj);
                        if let MemberProp::Computed(p) = prop {
                            expr_stack.push(p);
                        }
                    }
                    expr_stack.push(right);
                }
                Expr::Conditional { test, cons, alt } => {
                    expr_stack.push(test);
                    expr_stack.push(cons);
                    expr_stack.push(alt);
                }
                Expr::Sequence(es) => expr_stack.extend(es.iter()),
                Expr::Member { obj, prop, .. } => {
                    expr_stack.push(obj);
                    if let MemberProp::Computed(p) = prop {
                        expr_stack.push(p);
                    }
                }
                Expr::Call { callee, args, .. } => {
                    expr_stack.push(callee);
                    for a in args {
                        let (CallArg::Expr(ae) | CallArg::Spread(ae)) = a;
                        expr_stack.push(ae);
                    }
                }
                Expr::Object(props) => {
                    for p in props {
                        if let ObjProp::Prop(_, val) = p {
                            expr_stack.push(val);
                        }
                    }
                }
                Expr::Array(elems) => {
                    for el in elems {
                        if let ArrayElem::Expr(ae) | ArrayElem::Spread(ae) = el {
                            expr_stack.push(ae);
                        }
                    }
                }
                _ => {}
            }
        }
    }
    false
}

/// Collects direct identifier callee names (`foo(...)`) inside `stmt` so Tier-2
/// promotion can eagerly delazify cold global helper callees (e.g. an epilogue
/// helper called once after a hot loop) for speculative inlining.
pub(crate) fn collect_direct_callees_in_stmt(stmt: &Stmt, out: &mut HashSet<String>) {
    match stmt {
        Stmt::Block(b) => {
            for s in b {
                collect_direct_callees_in_stmt(s, out);
            }
        }
        Stmt::VarDecl { decls, .. } => {
            for d in decls {
                if let Some(init) = &d.init {
                    collect_direct_callees_in_expr(init, out);
                }
            }
        }
        Stmt::Expr(e) | Stmt::Return(Some(e)) => collect_direct_callees_in_expr(e, out),
        Stmt::If { test, cons, alt } => {
            collect_direct_callees_in_expr(test, out);
            collect_direct_callees_in_stmt(cons, out);
            if let Some(a) = alt {
                collect_direct_callees_in_stmt(a, out);
            }
        }
        Stmt::While { test, body } | Stmt::DoWhile { body, test } => {
            collect_direct_callees_in_expr(test, out);
            collect_direct_callees_in_stmt(body, out);
        }
        Stmt::For {
            init,
            test,
            update,
            body,
        } => {
            if let Some(fi) = init.as_deref() {
                match fi {
                    ForInit::Expr(e) => collect_direct_callees_in_expr(e, out),
                    ForInit::Var(_, decls) => {
                        for d in decls {
                            if let Some(e) = &d.init {
                                collect_direct_callees_in_expr(e, out);
                            }
                        }
                    }
                }
            }
            if let Some(t) = test {
                collect_direct_callees_in_expr(t, out);
            }
            if let Some(u) = update {
                collect_direct_callees_in_expr(u, out);
            }
            collect_direct_callees_in_stmt(body, out);
        }
        _ => {}
    }
}

fn collect_direct_callees_in_expr(expr: &Expr, out: &mut HashSet<String>) {
    match expr {
        Expr::Call { callee, args, .. } => {
            if let Expr::Ident(name) = callee.as_ref() {
                out.insert(name.clone());
            } else {
                collect_direct_callees_in_expr(callee, out);
            }
            for a in args {
                match a {
                    CallArg::Expr(e) | CallArg::Spread(e) => collect_direct_callees_in_expr(e, out),
                }
            }
        }
        Expr::Binary(_, l, r) | Expr::Logical(_, l, r) => {
            collect_direct_callees_in_expr(l, out);
            collect_direct_callees_in_expr(r, out);
        }
        Expr::Unary(_, a) => collect_direct_callees_in_expr(a, out),
        Expr::Assign { right, .. } => collect_direct_callees_in_expr(right, out),
        Expr::Conditional { test, cons, alt } => {
            collect_direct_callees_in_expr(test, out);
            collect_direct_callees_in_expr(cons, out);
            collect_direct_callees_in_expr(alt, out);
        }
        Expr::Sequence(es) => {
            for e in es {
                collect_direct_callees_in_expr(e, out);
            }
        }
        Expr::Member { obj, prop, .. } => {
            collect_direct_callees_in_expr(obj, out);
            if let MemberProp::Computed(p) = prop {
                collect_direct_callees_in_expr(p, out);
            }
        }
        Expr::Object(props) => {
            for p in props {
                if let ObjProp::Prop(_, val) = p {
                    collect_direct_callees_in_expr(val, out);
                }
            }
        }
        Expr::Array(elems) => {
            for el in elems {
                if let ArrayElem::Expr(e) | ArrayElem::Spread(e) = el {
                    collect_direct_callees_in_expr(e, out);
                }
            }
        }
        _ => {}
    }
}
