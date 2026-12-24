//! Conservative static numeric-type and bounded-integer local inference for
//! synchronous non-eval compiled JS functions.
//!
//! Uses a lexical scope stack keyed by each [`VarDeclarator`]'s AST pointer
//! address (`decl_id = decl as *const VarDeclarator as usize`), so sibling
//! `for (let i = ...)` loops and inner shadowed `let`/`const` bindings are
//! analyzed independently with exact lexical resolution.
//!
//! Identifies non-captured, non-TDZ `let`/`const` locals that are provably:
//! - [`LocalNumKind::Int`]: signed integer guaranteed to stay within
//!   `[-2^48, 2^48]` (stored in a raw WASM `i64` register with zero
//!   `ShadowStack` slot and zero overflow checks), or
//! - [`LocalNumKind::F64`]: IEEE-754 `f64` JS Number (stored in a raw WASM
//!   `f64` register with zero `ShadowStack` slot, exact for all JS Numbers
//!   including `-0.0`, `±Infinity`, `NaN`, and integers beyond `2^53`).

use crate::ast::{
    ArrayElem, AssignOp, AssignTarget, BinOp, CallArg, ClassElem, Expr, ForEachLeft, ForInit,
    MemberProp, ObjProp, Pattern, PropKey, Stmt, UnaryOp, UpdateOp, VarDeclarator, VarKind,
};
use crate::fxhash::{FxHashMap as HashMap, FxHashSet as HashSet};

/// Stable AST identity for one `let`/`const` declarator within a function body.
#[inline]
pub(super) fn decl_id(decl: &VarDeclarator) -> usize {
    decl as *const VarDeclarator as usize
}

/// Statically proven unboxed representations for non-captured locals and
/// function-scoped `var` bindings.
#[derive(Default)]
pub(super) struct NumericAnalysis {
    /// Proven unboxed `let`/`const` declarators keyed by `decl_id`.
    pub(super) locals: HashMap<usize, LocalNumKind>,
    /// Proven unboxed function-scoped `var` bindings keyed by identifier name.
    pub(super) vars: HashMap<String, LocalNumKind>,
}

/// Statically proven unboxed representation for a non-captured local variable.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum LocalNumKind {
    /// Proven signed integer in `[-2^48, 2^48]` (raw WASM `i64`, boxes to `Int50`).
    Int,
    /// Proven IEEE-754 JS Number (raw WASM `f64`, boxes via `i64.reinterpret_f64`).
    F64,
}

/// Safe literal range for `LocalNumKind::Int` (`±2^48`, safely inside `Int50`).
const MAX_SAFE_INT_LIT: f64 = 281_474_976_710_656.0; // 2^48
/// Upper bound for bounded `for`-loop integer counters (`2^30`).
const MAX_LOOP_BOUND: i64 = 1 << 30;

/// Returns `Some(i)` iff `n` is an exact finite integer in `[-2^48, 2^48]`
/// and is NOT `-0.0` (which must preserve sign bit in `f64`).
#[inline]
pub(super) fn as_safe_i64_lit(n: f64) -> Option<i64> {
    if n.is_finite()
        && n.fract() == 0.0
        && !(n == 0.0 && n.is_sign_negative())
        && (-MAX_SAFE_INT_LIT..=MAX_SAFE_INT_LIT).contains(&n)
    {
        Some(n as i64)
    } else {
        None
    }
}

/// Resolved binding in a lexical scope during analysis.
#[derive(Clone, Copy, Debug)]
enum ScopeBinding {
    /// Tracked `let`/`const` declarator (`decl_id`).
    Tracked(usize),
    /// Non-candidate binding (param, `var`, `catch`, `for-in/of`, destructuring, function/class).
    Opaque,
}

#[derive(Clone, Copy, Debug)]
enum WriteKind<'a> {
    Assign(AssignOp, &'a Expr),
    Update,
}

struct VarInfo<'a> {
    is_const: bool,
    is_var: bool,
    init: Option<&'a Expr>,
    disqualified: bool,
    writes: Vec<WriteKind<'a>>,
    for_header: Option<(Option<&'a Expr>, Option<&'a Expr>)>,
    for_update_writes: u32,
}

struct Collector<'a> {
    captured: &'a HashSet<String>,
    /// Stack of lexical scopes; each maps `name -> (binding, initialized)`.
    scopes: Vec<HashMap<String, (ScopeBinding, bool)>>,
    vars: HashMap<usize, VarInfo<'a>>,
    /// Maps synthetic odd `var_id` -> function-scoped `var` identifier name.
    var_id_names: HashMap<usize, String>,
    /// Maps every `Expr::Ident` AST node pointer to the tracked `decl_id`/`var_id` it resolves to.
    ident_res: HashMap<usize, usize>,
    in_for_update_decl: Option<usize>,
    /// Nesting depth inside conditional/loop/exception control flow (`0` = unconditional top-level).
    control_depth: usize,
}

impl<'a> Collector<'a> {
    fn new(
        params: &'a [Pattern],
        rest: Option<&'a Pattern>,
        body: &'a [Stmt],
        captured: &'a HashSet<String>,
        self_expr_name: Option<&str>,
    ) -> Self {
        let mut root = HashMap::default();
        let mut param_names = HashSet::default();
        for p in params {
            collect_pat_names(p, &mut param_names);
        }
        if let Some(r) = rest {
            collect_pat_names(r, &mut param_names);
        }
        for n in param_names {
            root.insert(n, (ScopeBinding::Opaque, true));
        }
        root.insert("arguments".to_owned(), (ScopeBinding::Opaque, true));
        if let Some(sn) = self_expr_name {
            root.entry(sn.to_owned())
                .or_insert((ScopeBinding::Opaque, true));
        }
        // Pre-hoist function declarations as opaque and function-scoped `var`
        // names as uninitialized tracked candidates (odd synthetic IDs disjoint
        // from aligned `VarDeclarator` AST pointers).
        let mut var_names = Vec::new();
        let mut hoisted_funcs = Vec::new();
        collect_var_and_func_decls(body, &mut var_names, &mut hoisted_funcs);
        for fn_name in hoisted_funcs {
            root.insert(fn_name, (ScopeBinding::Opaque, true));
        }
        let mut vars = HashMap::default();
        let mut var_id_names = HashMap::default();
        let mut next_var_id: usize = 1;
        for vn in var_names {
            if root.contains_key(&vn) {
                continue;
            }
            if captured.contains(&vn) {
                root.insert(vn, (ScopeBinding::Opaque, true));
                continue;
            }
            let id = next_var_id;
            next_var_id += 2;
            root.insert(vn.clone(), (ScopeBinding::Tracked(id), false));
            var_id_names.insert(id, vn);
            vars.insert(
                id,
                VarInfo {
                    is_const: false,
                    is_var: true,
                    init: None,
                    disqualified: false,
                    writes: Vec::new(),
                    for_header: None,
                    for_update_writes: 0,
                },
            );
        }
        Self {
            captured,
            scopes: vec![root],
            vars,
            var_id_names,
            ident_res: HashMap::default(),
            in_for_update_decl: None,
            control_depth: 0,
        }
    }

    fn push_scope(&mut self) {
        self.scopes.push(HashMap::default());
    }

    fn pop_scope(&mut self) {
        self.scopes.pop();
    }

    fn resolve(&self, name: &str) -> Option<(ScopeBinding, bool)> {
        for scope in self.scopes.iter().rev() {
            if let Some(&b) = scope.get(name) {
                return Some(b);
            }
        }
        None
    }

    fn disqualify_id(&mut self, id: usize) {
        if let Some(v) = self.vars.get_mut(&id) {
            v.disqualified = true;
        }
    }

    /// Pre-hoists lexical bindings declared directly in `stmts` as uninitialized
    /// (`initialized = false`) so reads appearing earlier in the block detect TDZ
    /// accurately and disqualify the binding.
    fn predeclare_block_lexicals(&mut self, stmts: &'a [Stmt], in_switch_case: bool) {
        for s in stmts {
            match s {
                Stmt::VarDecl {
                    kind: kind @ (VarKind::Let | VarKind::Const),
                    decls,
                } => {
                    for d in decls {
                        if let Pattern::Ident(name) = &d.pat {
                            if in_switch_case || self.captured.contains(name) || d.init.is_none() {
                                self.scopes
                                    .last_mut()
                                    .expect("scope")
                                    .insert(name.clone(), (ScopeBinding::Opaque, false));
                            } else {
                                let id = decl_id(d);
                                let prev = self
                                    .scopes
                                    .last_mut()
                                    .expect("scope")
                                    .insert(name.clone(), (ScopeBinding::Tracked(id), false));
                                let dup = prev.is_some();
                                self.vars.insert(
                                    id,
                                    VarInfo {
                                        is_const: *kind == VarKind::Const,
                                        is_var: false,
                                        init: d.init.as_ref(),
                                        disqualified: dup,
                                        writes: Vec::new(),
                                        for_header: None,
                                        for_update_writes: 0,
                                    },
                                );
                            }
                        } else {
                            let mut names = HashSet::default();
                            collect_pat_names(&d.pat, &mut names);
                            let scope = self.scopes.last_mut().expect("scope");
                            for n in names {
                                scope.insert(n, (ScopeBinding::Opaque, false));
                            }
                        }
                    }
                }
                Stmt::FuncDecl(f) => {
                    if let Some(n) = &f.name {
                        self.scopes
                            .last_mut()
                            .expect("scope")
                            .insert(n.clone(), (ScopeBinding::Opaque, true));
                    }
                }
                Stmt::ClassDecl(c) => {
                    if let Some(n) = &c.name {
                        self.scopes
                            .last_mut()
                            .expect("scope")
                            .insert(n.clone(), (ScopeBinding::Opaque, false));
                    }
                }
                Stmt::VarDecl {
                    kind: VarKind::Var, ..
                } => {
                    // Already pre-registered in `scopes[0]` by `Collector::new`.
                }
                _ => {}
            }
        }
    }

    fn visit_block_stmts(&mut self, stmts: &'a [Stmt], in_switch_case: bool) {
        self.predeclare_block_lexicals(stmts, in_switch_case);
        for s in stmts {
            self.visit_stmt(s);
        }
    }

    fn mark_initialized(&mut self, name: &str) {
        if let Some(entry) = self.scopes.last_mut().and_then(|s| s.get_mut(name)) {
            entry.1 = true;
        }
    }

    fn record_var_decl_init(
        &mut self,
        name: &str,
        init: Option<&'a Expr>,
        for_header: Option<(Option<&'a Expr>, Option<&'a Expr>)>,
    ) -> Option<usize> {
        let Some((ScopeBinding::Tracked(id), initialized)) = self.scopes[0].get(name).copied()
        else {
            return None;
        };
        if let Some(init_e) = init {
            if !initialized {
                if self.control_depth == 0 {
                    self.scopes[0].get_mut(name).expect("root var").1 = true;
                    if let Some(info) = self.vars.get_mut(&id) {
                        info.init = Some(init_e);
                        if for_header.is_some() {
                            info.for_header = for_header;
                        }
                    }
                    return Some(id);
                } else {
                    self.disqualify_id(id);
                }
            } else if let Some(info) = self.vars.get_mut(&id) {
                info.writes
                    .push(WriteKind::Assign(AssignOp::Assign, init_e));
            }
        } else if !initialized {
            // Uninitialized `var x;` stays `initialized = false` so a subsequent
            // unconditional top-level assignment `x = expr;` can initialize it
            // safely, while any earlier read or conditional init disqualifies it.
        }
        None
    }

    fn visit_top_level_expr_stmt(&mut self, expr: &'a Expr) {
        if self.control_depth != 0 {
            self.visit_expr(expr);
            return;
        }
        match expr {
            Expr::Sequence(list) => {
                for e in list {
                    self.visit_top_level_expr_stmt(e);
                }
            }
            Expr::Assign {
                op: AssignOp::Assign,
                left: AssignTarget::Ident(name),
                right,
            } => {
                self.visit_expr(right);
                if let Some((ScopeBinding::Tracked(id), initialized)) = self.resolve(name) {
                    if !initialized {
                        let is_root_var = self.vars.get(&id).is_some_and(|info| info.is_var);
                        if is_root_var {
                            if let Some(entry) = self.scopes[0].get_mut(name) {
                                entry.1 = true;
                            }
                            if let Some(info) = self.vars.get_mut(&id) {
                                info.init = Some(right);
                            }
                        } else {
                            self.disqualify_id(id);
                        }
                    } else if let Some(info) = self.vars.get_mut(&id) {
                        if info.is_const {
                            info.disqualified = true;
                        } else {
                            info.writes.push(WriteKind::Assign(AssignOp::Assign, right));
                        }
                    }
                }
            }
            _ => self.visit_expr(expr),
        }
    }

    fn visit_stmt(&mut self, stmt: &'a Stmt) {
        match stmt {
            Stmt::Empty | Stmt::Break(_) | Stmt::Continue(_) | Stmt::ImportDecl { .. } => {}
            Stmt::Expr(e) => self.visit_top_level_expr_stmt(e),
            Stmt::Throw(e) => self.visit_expr(e),
            Stmt::Return(Some(e)) => self.visit_expr(e),
            Stmt::Return(None) => {}
            Stmt::Block(ss) => {
                self.push_scope();
                self.visit_block_stmts(ss, false);
                self.pop_scope();
            }
            Stmt::VarDecl { kind, decls } => {
                for d in decls {
                    if let Some(init) = &d.init {
                        self.visit_expr(init);
                    }
                    if *kind == VarKind::Var {
                        match &d.pat {
                            Pattern::Ident(name) => {
                                self.record_var_decl_init(name, d.init.as_ref(), None);
                            }
                            other => {
                                let mut names = HashSet::default();
                                collect_pat_names(other, &mut names);
                                for n in names {
                                    if let Some((ScopeBinding::Tracked(id), _)) =
                                        self.scopes[0].get(&n).copied()
                                    {
                                        self.disqualify_id(id);
                                    }
                                }
                                self.visit_pattern_exprs(other);
                            }
                        }
                    } else {
                        match &d.pat {
                            Pattern::Ident(name) => self.mark_initialized(name),
                            other => self.visit_pattern_exprs(other),
                        }
                    }
                }
            }
            Stmt::If { test, cons, alt } => {
                self.visit_expr(test);
                self.control_depth += 1;
                self.visit_stmt(cons);
                if let Some(a) = alt {
                    self.visit_stmt(a);
                }
                self.control_depth -= 1;
            }
            Stmt::While { test, body } => {
                self.visit_expr(test);
                self.control_depth += 1;
                self.visit_stmt(body);
                self.control_depth -= 1;
            }
            Stmt::DoWhile { body, test } => {
                self.control_depth += 1;
                self.visit_stmt(body);
                self.visit_expr(test);
                self.control_depth -= 1;
            }
            Stmt::For {
                init,
                test,
                update,
                body,
            } => {
                self.push_scope();
                let mut header_decl_id: Option<usize> = None;
                if let Some(fi) = init.as_deref() {
                    match fi {
                        ForInit::Var(kind, decls) => {
                            if matches!(kind, VarKind::Let | VarKind::Const) {
                                // Predeclare in the `for` scope.
                                let is_single_let = *kind == VarKind::Let && decls.len() == 1;
                                for d in decls {
                                    if let Pattern::Ident(name) = &d.pat {
                                        if self.captured.contains(name) || d.init.is_none() {
                                            self.scopes.last_mut().expect("scope").insert(
                                                name.clone(),
                                                (ScopeBinding::Opaque, false),
                                            );
                                        } else {
                                            let id = decl_id(d);
                                            if is_single_let {
                                                header_decl_id = Some(id);
                                            }
                                            self.scopes.last_mut().expect("scope").insert(
                                                name.clone(),
                                                (ScopeBinding::Tracked(id), false),
                                            );
                                            self.vars.insert(
                                                id,
                                                VarInfo {
                                                    is_const: *kind == VarKind::Const,
                                                    is_var: false,
                                                    init: d.init.as_ref(),
                                                    disqualified: false,
                                                    writes: Vec::new(),
                                                    for_header: if is_single_let {
                                                        Some((test.as_deref(), update.as_deref()))
                                                    } else {
                                                        None
                                                    },
                                                    for_update_writes: 0,
                                                },
                                            );
                                        }
                                    } else {
                                        let mut names = HashSet::default();
                                        collect_pat_names(&d.pat, &mut names);
                                        let sc = self.scopes.last_mut().expect("scope");
                                        for n in names {
                                            sc.insert(n, (ScopeBinding::Opaque, false));
                                        }
                                    }
                                }
                                for d in decls {
                                    if let Some(e) = &d.init {
                                        self.visit_expr(e);
                                    }
                                    match &d.pat {
                                        Pattern::Ident(name) => self.mark_initialized(name),
                                        other => self.visit_pattern_exprs(other),
                                    }
                                }
                            } else {
                                // `for (var ...)`
                                let single = decls.len() == 1;
                                for d in decls {
                                    if let Some(e) = &d.init {
                                        self.visit_expr(e);
                                    }
                                    match &d.pat {
                                        Pattern::Ident(name) => {
                                            let fh = single
                                                .then_some((test.as_deref(), update.as_deref()));
                                            if let Some(id) =
                                                self.record_var_decl_init(name, d.init.as_ref(), fh)
                                            {
                                                header_decl_id = Some(id);
                                            }
                                        }
                                        other => {
                                            let mut names = HashSet::default();
                                            collect_pat_names(other, &mut names);
                                            for n in names {
                                                if let Some((ScopeBinding::Tracked(id), _)) =
                                                    self.scopes[0].get(&n).copied()
                                                {
                                                    self.disqualify_id(id);
                                                }
                                            }
                                            self.visit_pattern_exprs(other);
                                        }
                                    }
                                }
                            }
                        }
                        ForInit::Expr(e) => {
                            if self.control_depth == 0
                                && let Expr::Assign {
                                    op: AssignOp::Assign,
                                    left: AssignTarget::Ident(name),
                                    right,
                                } = e
                                && let Some((ScopeBinding::Tracked(id), initialized)) =
                                    self.resolve(name)
                                && self.vars.get(&id).is_some_and(|info| {
                                    info.is_var
                                        && info.writes.is_empty()
                                        && info.for_header.is_none()
                                        && (!initialized
                                            || info.init.is_some_and(|prev| {
                                                matches!(prev, Expr::Number(n) if as_safe_i64_lit(*n).is_some_and(|v| (0..=MAX_LOOP_BOUND).contains(&v)))
                                            }))
                                })
                            {
                                self.visit_expr(right);
                                if let Some(entry) = self.scopes[0].get_mut(name) {
                                    entry.1 = true;
                                }
                                if let Some(info) = self.vars.get_mut(&id) {
                                    info.init = Some(right);
                                    info.for_header = Some((test.as_deref(), update.as_deref()));
                                }
                                header_decl_id = Some(id);
                            } else {
                                self.visit_expr(e);
                            }
                        }
                    }
                }
                self.control_depth += 1;
                if let Some(t) = test.as_deref() {
                    self.visit_expr(t);
                }
                if let Some(u) = update.as_deref() {
                    let prev = self.in_for_update_decl;
                    self.in_for_update_decl = header_decl_id;
                    self.visit_expr(u);
                    self.in_for_update_decl = prev;
                }
                self.visit_stmt(body);
                self.control_depth -= 1;
                self.pop_scope();
            }
            Stmt::ForIn { left, right, body }
            | Stmt::ForOf {
                left, right, body, ..
            } => {
                self.visit_expr(right);
                self.push_scope();
                self.control_depth += 1;
                match left {
                    ForEachLeft::Var(kind, pat) => {
                        let mut names = HashSet::default();
                        collect_pat_names(pat, &mut names);
                        if *kind == VarKind::Var {
                            for n in names {
                                if let Some((ScopeBinding::Tracked(id), _)) =
                                    self.scopes[0].get(&n).copied()
                                {
                                    self.disqualify_id(id);
                                }
                            }
                        } else {
                            let sc = self.scopes.last_mut().expect("scope");
                            for n in names {
                                sc.insert(n, (ScopeBinding::Opaque, true));
                            }
                        }
                        self.visit_pattern_exprs(pat);
                    }
                    ForEachLeft::Target(t) => self.disqualify_assign_target(t),
                }
                self.visit_stmt(body);
                self.control_depth -= 1;
                self.pop_scope();
            }
            Stmt::Switch { disc, cases } => {
                self.visit_expr(disc);
                self.push_scope();
                self.control_depth += 1;
                for c in cases {
                    self.predeclare_block_lexicals(&c.body, true);
                }
                for c in cases {
                    if let Some(t) = &c.test {
                        self.visit_expr(t);
                    }
                    for s in &c.body {
                        self.visit_stmt(s);
                    }
                }
                self.control_depth -= 1;
                self.pop_scope();
            }
            Stmt::Labeled { body, .. } => {
                self.control_depth += 1;
                self.visit_stmt(body);
                self.control_depth -= 1;
            }
            Stmt::Try {
                body,
                catch,
                finally,
            } => {
                self.control_depth += 1;
                self.push_scope();
                self.visit_block_stmts(body, false);
                self.pop_scope();
                if let Some((pat, cbody)) = catch {
                    self.push_scope();
                    if let Some(p) = pat {
                        let mut names = HashSet::default();
                        collect_pat_names(p, &mut names);
                        let sc = self.scopes.last_mut().expect("scope");
                        for n in names {
                            sc.insert(n, (ScopeBinding::Opaque, true));
                        }
                        self.visit_pattern_exprs(p);
                    }
                    self.visit_block_stmts(cbody, false);
                    self.pop_scope();
                }
                if let Some(fbody) = finally {
                    self.push_scope();
                    self.visit_block_stmts(fbody, false);
                    self.pop_scope();
                }
                self.control_depth -= 1;
            }
            Stmt::FuncDecl(_) => {}
            Stmt::ClassDecl(c) => self.visit_class_outer_exprs(c),
            Stmt::ExportNamed { decl, .. } => {
                if let Some(d) = decl {
                    self.visit_stmt(d);
                }
            }
            Stmt::ExportDefault(k) => match k.as_ref() {
                crate::ast::ExportDefaultKind::Expr(e) => self.visit_expr(e),
                crate::ast::ExportDefaultKind::Class(c) => self.visit_class_outer_exprs(c),
                crate::ast::ExportDefaultKind::Func(_) => {}
            },
            Stmt::ExportAll { .. } => {}
        }
    }

    fn visit_class_outer_exprs(&mut self, c: &'a crate::ast::ClassNode) {
        if let Some(s) = &c.super_class {
            self.visit_expr(s);
        }
        for el in &c.elems {
            match el {
                ClassElem::Method { key, .. } => self.visit_prop_key(key),
                ClassElem::Field { key, init, .. } => {
                    self.visit_prop_key(key);
                    if let Some(e) = init {
                        self.visit_expr(e);
                    }
                }
                ClassElem::StaticBlock(_) => {}
            }
        }
    }

    fn visit_prop_key(&mut self, key: &'a PropKey) {
        if let PropKey::Computed(e) = key {
            self.visit_expr(e);
        }
    }

    fn visit_pattern_exprs(&mut self, pat: &'a Pattern) {
        match pat {
            Pattern::Ident(_) => {}
            Pattern::Member { obj, prop } => {
                self.visit_expr(obj);
                if let MemberProp::Computed(k) = prop {
                    self.visit_expr(k);
                }
            }
            Pattern::Array { elems, rest } => {
                for el in elems.iter().flatten() {
                    self.visit_pattern_exprs(el);
                }
                if let Some(r) = rest {
                    self.visit_pattern_exprs(r);
                }
            }
            Pattern::Object { props, rest } => {
                for (k, p) in props {
                    self.visit_prop_key(k);
                    self.visit_pattern_exprs(p);
                }
                if let Some(r) = rest {
                    self.visit_pattern_exprs(r);
                }
            }
            Pattern::Default { pat, default } => {
                self.visit_pattern_exprs(pat);
                self.visit_expr(default);
            }
        }
    }

    fn disqualify_assign_target(&mut self, target: &'a AssignTarget) {
        match target {
            AssignTarget::Ident(name) => {
                if let Some((ScopeBinding::Tracked(id), _)) = self.resolve(name) {
                    self.disqualify_id(id);
                }
            }
            AssignTarget::Member { obj, prop } => {
                self.visit_expr(obj);
                if let MemberProp::Computed(k) = prop {
                    self.visit_expr(k);
                }
            }
            AssignTarget::Pattern(pat) => {
                let mut names = HashSet::default();
                collect_pat_names(pat, &mut names);
                for n in names {
                    if let Some((ScopeBinding::Tracked(id), _)) = self.resolve(&n) {
                        self.disqualify_id(id);
                    }
                }
                self.visit_pattern_exprs(pat);
            }
        }
    }

    fn visit_expr(&mut self, mut expr: &'a Expr) {
        loop {
            match expr {
                Expr::DynamicImport(e)
                | Expr::Await(e)
                | Expr::Unary(_, e)
                | Expr::PrivateIn { rhs: e, .. } => {
                    expr = e;
                    continue;
                }
                Expr::Binary(_, l, r) | Expr::Logical(_, l, r) => {
                    self.visit_expr(r);
                    expr = l;
                    continue;
                }
                Expr::Member { obj, prop, .. } => {
                    if let MemberProp::Computed(k) = prop {
                        self.visit_expr(k);
                    }
                    expr = obj;
                    continue;
                }
                Expr::Call { callee, args, .. } | Expr::New { callee, args } => {
                    for a in args {
                        match a {
                            CallArg::Expr(e) | CallArg::Spread(e) => self.visit_expr(e),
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
                | Expr::This
                | Expr::NewTarget
                | Expr::ImportMeta
                | Expr::Function(_)
                | Expr::Arrow(_) => {}
                Expr::Ident(name) => {
                    if let Some((ScopeBinding::Tracked(id), initialized)) = self.resolve(name) {
                        if !initialized {
                            self.disqualify_id(id);
                        } else {
                            self.ident_res.insert(expr as *const Expr as usize, id);
                        }
                    }
                }
                Expr::Class(c) => self.visit_class_outer_exprs(c),
                Expr::Yield { arg, .. } => {
                    if let Some(e) = arg {
                        expr = e;
                        continue;
                    }
                }
                Expr::Array(elems) => {
                    for el in elems {
                        match el {
                            ArrayElem::Expr(e) | ArrayElem::Spread(e) => self.visit_expr(e),
                            ArrayElem::Hole => {}
                        }
                    }
                }
                Expr::Object(props) => {
                    for p in props {
                        match p {
                            ObjProp::Prop(k, v) => {
                                self.visit_prop_key(k);
                                self.visit_expr(v);
                            }
                            ObjProp::Method(k, _)
                            | ObjProp::Getter(k, _)
                            | ObjProp::Setter(k, _) => {
                                self.visit_prop_key(k);
                            }
                            ObjProp::Spread(e) | ObjProp::CoverInit(_, e) => self.visit_expr(e),
                        }
                    }
                }
                Expr::Template { exprs, .. } | Expr::Sequence(exprs) => {
                    for e in exprs {
                        self.visit_expr(e);
                    }
                }
                Expr::TaggedTemplate { tag, exprs, .. } => {
                    self.visit_expr(tag);
                    for e in exprs {
                        self.visit_expr(e);
                    }
                }
                Expr::Update { target, .. } => match target {
                    AssignTarget::Ident(name) => {
                        if let Some((ScopeBinding::Tracked(id), initialized)) = self.resolve(name) {
                            if !initialized {
                                self.disqualify_id(id);
                            } else if let Some(info) = self.vars.get_mut(&id) {
                                if info.is_const {
                                    info.disqualified = true;
                                } else {
                                    info.writes.push(WriteKind::Update);
                                    if self.in_for_update_decl == Some(id) {
                                        info.for_update_writes += 1;
                                    }
                                }
                            }
                        }
                    }
                    other => self.disqualify_assign_target(other),
                },
                Expr::Assign { op, left, right } => {
                    self.visit_expr(right);
                    match left {
                        AssignTarget::Ident(name) => {
                            if let Some((ScopeBinding::Tracked(id), initialized)) =
                                self.resolve(name)
                            {
                                if !initialized {
                                    self.disqualify_id(id);
                                } else if let Some(info) = self.vars.get_mut(&id) {
                                    if info.is_const {
                                        info.disqualified = true;
                                    } else {
                                        info.writes.push(WriteKind::Assign(*op, right));
                                        if self.in_for_update_decl == Some(id) {
                                            info.for_update_writes += 1;
                                        }
                                    }
                                }
                            }
                        }
                        other => self.disqualify_assign_target(other),
                    }
                }
                Expr::Conditional { test, cons, alt } => {
                    self.visit_expr(test);
                    self.visit_expr(cons);
                    expr = alt;
                    continue;
                }
                Expr::SuperMember(prop) => {
                    if let MemberProp::Computed(k) = prop {
                        expr = k;
                        continue;
                    }
                }
                Expr::SuperCall(args) => {
                    for a in args {
                        match a {
                            CallArg::Expr(e) | CallArg::Spread(e) => self.visit_expr(e),
                        }
                    }
                }
            }
            return;
        }
    }
}

fn collect_pat_names(pat: &Pattern, out: &mut HashSet<String>) {
    match pat {
        Pattern::Ident(n) => {
            out.insert(n.clone());
        }
        Pattern::Member { .. } => {}
        Pattern::Array { elems, rest } => {
            for el in elems.iter().flatten() {
                collect_pat_names(el, out);
            }
            if let Some(r) = rest {
                collect_pat_names(r, out);
            }
        }
        Pattern::Object { props, rest } => {
            for (_, p) in props {
                collect_pat_names(p, out);
            }
            if let Some(r) = rest {
                collect_pat_names(r, out);
            }
        }
        Pattern::Default { pat, .. } => collect_pat_names(pat, out),
    }
}

fn known_pos_bound(
    expr: &Expr,
    ident_res: &HashMap<usize, usize>,
    const_ints: &HashMap<usize, i64>,
) -> Option<i64> {
    match expr {
        Expr::Number(n) => as_safe_i64_lit(*n).filter(|&v| (0..=MAX_LOOP_BOUND).contains(&v)),
        Expr::Ident(_) => ident_res
            .get(&(expr as *const Expr as usize))
            .and_then(|id| const_ints.get(id))
            .copied()
            .filter(|&v| (0..=MAX_LOOP_BOUND).contains(&v)),
        _ => None,
    }
}

fn expr_is_i32_int(
    expr: &Expr,
    ident_res: &HashMap<usize, usize>,
    kinds: &HashMap<usize, LocalNumKind>,
) -> bool {
    match expr {
        Expr::Number(n) => as_safe_i64_lit(*n).is_some(),
        Expr::Ident(_) => {
            ident_res
                .get(&(expr as *const Expr as usize))
                .and_then(|id| kinds.get(id))
                == Some(&LocalNumKind::Int)
        }
        Expr::Unary(UnaryOp::BitNot, inner) => expr_is_definitely_number(inner, ident_res, kinds),
        Expr::Binary(BinOp::UShr, _, _) => true,
        Expr::Binary(
            BinOp::BitAnd | BinOp::BitOr | BinOp::BitXor | BinOp::Shl | BinOp::Shr,
            l,
            r,
        ) => {
            expr_is_definitely_number(l, ident_res, kinds)
                || expr_is_definitely_number(r, ident_res, kinds)
        }
        Expr::Conditional { cons, alt, .. } => {
            expr_is_i32_int(cons, ident_res, kinds) && expr_is_i32_int(alt, ident_res, kinds)
        }
        _ => false,
    }
}

fn expr_is_definitely_number(
    expr: &Expr,
    ident_res: &HashMap<usize, usize>,
    kinds: &HashMap<usize, LocalNumKind>,
) -> bool {
    match expr {
        Expr::Number(_) => true,
        Expr::Ident(_) => ident_res
            .get(&(expr as *const Expr as usize))
            .is_some_and(|id| kinds.contains_key(id)),
        Expr::Unary(UnaryOp::Pos, _) => true,
        Expr::Unary(UnaryOp::Neg | UnaryOp::BitNot, inner) => {
            expr_is_definitely_number(inner, ident_res, kinds)
        }
        Expr::Binary(BinOp::Add, l, r) => {
            expr_is_definitely_number(l, ident_res, kinds)
                && expr_is_definitely_number(r, ident_res, kinds)
        }
        Expr::Binary(BinOp::UShr, _, _) => true,
        Expr::Binary(
            BinOp::Sub
            | BinOp::Mul
            | BinOp::Div
            | BinOp::Mod
            | BinOp::Pow
            | BinOp::BitAnd
            | BinOp::BitOr
            | BinOp::BitXor
            | BinOp::Shl
            | BinOp::Shr,
            l,
            r,
        ) => {
            expr_is_definitely_number(l, ident_res, kinds)
                || expr_is_definitely_number(r, ident_res, kinds)
        }
        Expr::Conditional { cons, alt, .. } => {
            expr_is_definitely_number(cons, ident_res, kinds)
                && expr_is_definitely_number(alt, ident_res, kinds)
        }
        _ => false,
    }
}

/// Returns `true` when `expr` is guaranteed to evaluate to an `i32` or `u32`
/// JS Number in `[-2^31, 2^32 - 1]` (never an arbitrary-precision `BigInt`).
fn expr_has_i32_or_u32_bound(
    expr: &Expr,
    ident_res: &HashMap<usize, usize>,
    kinds: &HashMap<usize, LocalNumKind>,
) -> bool {
    match expr {
        Expr::Binary(BinOp::UShr, _, _) => true,
        Expr::Unary(UnaryOp::BitNot, inner) => expr_is_definitely_number(inner, ident_res, kinds),
        Expr::Binary(
            BinOp::BitAnd | BinOp::BitOr | BinOp::BitXor | BinOp::Shl | BinOp::Shr,
            l,
            r,
        ) => {
            expr_is_definitely_number(l, ident_res, kinds)
                || expr_is_definitely_number(r, ident_res, kinds)
        }
        _ => false,
    }
}

fn is_bounded_for_int(
    id: usize,
    info: &VarInfo<'_>,
    ident_res: &HashMap<usize, usize>,
    const_ints: &HashMap<usize, i64>,
    kinds: &HashMap<usize, LocalNumKind>,
    bounded_small_ints: &HashSet<usize>,
) -> bool {
    if info.writes.len() != 1 || info.for_update_writes != 1 {
        return false;
    }
    let Some((Some(test), Some(update))) = info.for_header else {
        return false;
    };
    let Some(init) = info.init else {
        return false;
    };

    let mut is_sq_init = false;
    let init_ok = match init {
        Expr::Number(n) => as_safe_i64_lit(*n).is_some_and(|v| (0..=MAX_LOOP_BOUND).contains(&v)),
        Expr::Ident(_) => ident_res
            .get(&(init as *const Expr as usize))
            .is_some_and(|oid| {
                bounded_small_ints.contains(oid)
                    || const_ints
                        .get(oid)
                        .is_some_and(|v| (0..=MAX_LOOP_BOUND).contains(v))
            }),
        Expr::Binary(BinOp::Add, l, r) => match (l.as_ref(), r.as_ref()) {
            (Expr::Ident(_), Expr::Number(n)) => {
                ident_res
                    .get(&(l.as_ref() as *const Expr as usize))
                    .is_some_and(|oid| bounded_small_ints.contains(oid))
                    && as_safe_i64_lit(*n).is_some_and(|v| (0..=1024).contains(&v))
            }
            _ => false,
        },
        Expr::Binary(BinOp::Mul, l, r) => match (l.as_ref(), r.as_ref()) {
            (Expr::Ident(_), Expr::Ident(_)) => {
                let la = ident_res.get(&(l.as_ref() as *const Expr as usize));
                let lb = ident_res.get(&(r.as_ref() as *const Expr as usize));
                is_sq_init = true;
                la.is_some() && la == lb && bounded_small_ints.contains(la.unwrap())
            }
            _ => false,
        },
        _ => false,
    };
    if !init_ok {
        return false;
    }

    let (test_ok, has_static_bound) = match test {
        Expr::Binary(BinOp::Lt | BinOp::Le, l, r) => {
            let static_bound = known_pos_bound(r, ident_res, const_ints).is_some();
            // Require a provable upper bound <= 2^32 (static literal/const,
            // bounded outer counter, or i32/u32 bitwise expression) so the
            // counter can never wrap past Int50 (`±2^49`). Truly dynamic bounds
            // (e.g. parameters, `.length`, `Infinity`) fall through to exact
            // IEEE-754 `LocalNumKind::F64`.
            let safe_upper_bound = static_bound
                || expr_has_i32_or_u32_bound(r, ident_res, kinds)
                || (matches!(r.as_ref(), Expr::Ident(_))
                    && ident_res
                        .get(&(r.as_ref() as *const Expr as usize))
                        .is_some_and(|rid| bounded_small_ints.contains(rid)));
            match l.as_ref() {
                Expr::Ident(_) => (
                    ident_res.get(&(l.as_ref() as *const Expr as usize)) == Some(&id)
                        && (static_bound || (safe_upper_bound && !is_sq_init)),
                    static_bound,
                ),
                Expr::Binary(BinOp::Mul, ml, mr) => (
                    static_bound
                        && ident_res.get(&(ml.as_ref() as *const Expr as usize)) == Some(&id)
                        && ident_res.get(&(mr.as_ref() as *const Expr as usize)) == Some(&id),
                    static_bound,
                ),
                _ => (false, false),
            }
        }
        _ => (false, false),
    };
    if !test_ok {
        return false;
    }

    match update {
        Expr::Update {
            op: UpdateOp::Inc,
            target: AssignTarget::Ident(_),
            ..
        } => true,
        Expr::Assign {
            op: AssignOp::Add,
            left: AssignTarget::Ident(_),
            right,
        } => match right.as_ref() {
            Expr::Number(step) => as_safe_i64_lit(*step).is_some_and(|v| (1..=1024).contains(&v)),
            Expr::Ident(_) => {
                has_static_bound
                    && ident_res
                        .get(&(right.as_ref() as *const Expr as usize))
                        .is_some_and(|sid| bounded_small_ints.contains(sid))
            }
            _ => false,
        },
        _ => false,
    }
}

/// Collects all hoisted `var` and function declaration names within a function
/// body (without descending into nested functions or classes).
fn collect_var_and_func_decls(
    stmts: &[Stmt],
    var_names: &mut Vec<String>,
    func_names: &mut Vec<String>,
) {
    let mut stack: Vec<&Stmt> = stmts.iter().rev().collect();
    while let Some(stmt) = stack.pop() {
        match stmt {
            Stmt::VarDecl {
                kind: VarKind::Var,
                decls,
            } => {
                let mut set = HashSet::default();
                for d in decls {
                    collect_pat_names(&d.pat, &mut set);
                }
                var_names.extend(set);
            }
            Stmt::FuncDecl(f) => {
                if let Some(n) = &f.name {
                    func_names.push(n.clone());
                }
            }
            Stmt::Block(ss) => stack.extend(ss.iter().rev()),
            Stmt::If { cons, alt, .. } => {
                if let Some(a) = alt {
                    stack.push(a);
                }
                stack.push(cons);
            }
            Stmt::While { body, .. } | Stmt::DoWhile { body, .. } | Stmt::Labeled { body, .. } => {
                stack.push(body);
            }
            Stmt::For { init, body, .. } => {
                if let Some(ForInit::Var(VarKind::Var, decls)) = init.as_deref() {
                    let mut set = HashSet::default();
                    for d in decls {
                        collect_pat_names(&d.pat, &mut set);
                    }
                    var_names.extend(set);
                }
                stack.push(body);
            }
            Stmt::ForIn { left, body, .. } | Stmt::ForOf { left, body, .. } => {
                if let ForEachLeft::Var(VarKind::Var, pat) = left {
                    let mut set = HashSet::default();
                    collect_pat_names(pat, &mut set);
                    var_names.extend(set);
                }
                stack.push(body);
            }
            Stmt::Switch { cases, .. } => {
                for c in cases.iter().rev() {
                    stack.extend(c.body.iter().rev());
                }
            }
            Stmt::Try {
                body,
                catch,
                finally,
            } => {
                if let Some(fb) = finally {
                    stack.extend(fb.iter().rev());
                }
                if let Some((_, cb)) = catch {
                    stack.extend(cb.iter().rev());
                }
                stack.extend(body.iter().rev());
            }
            _ => {}
        }
    }
}

/// Runs conservative static numeric-type inference on a synchronous non-eval
/// function body, returning proven unboxed `let`/`const` and `var` bindings.
pub(super) fn infer_local_numeric_kinds(
    params: &[Pattern],
    rest: Option<&Pattern>,
    body: &[Stmt],
    captured: &HashSet<String>,
    self_expr_name: Option<&str>,
) -> NumericAnalysis {
    let mut collector = Collector::new(params, rest, body, captured, self_expr_name);
    collector.visit_block_stmts(body, false);

    let mut const_ints: HashMap<usize, i64> = HashMap::default();
    let mut kinds: HashMap<usize, LocalNumKind> = HashMap::default();
    let mut bounded_small_ints: HashSet<usize> = HashSet::default();

    // 1. Seed `const` integer literals (used as loop bounds, e.g. `const n = 50000`).
    for (&id, info) in &collector.vars {
        if info.disqualified {
            continue;
        }
        if info.is_const
            && info.writes.is_empty()
            && let Some(Expr::Number(n)) = info.init
            && let Some(v) = as_safe_i64_lit(*n)
        {
            const_ints.insert(id, v);
            kinds.insert(id, LocalNumKind::Int);
        }
    }

    // 2. Fixed-point discovery of bounded `for`-loop integer counters.
    loop {
        let mut changed = false;
        for (&id, info) in &collector.vars {
            if info.disqualified || kinds.contains_key(&id) {
                continue;
            }
            if is_bounded_for_int(
                id,
                info,
                &collector.ident_res,
                &const_ints,
                &kinds,
                &bounded_small_ints,
            ) {
                kinds.insert(id, LocalNumKind::Int);
                let small_init = match info.init {
                    Some(Expr::Number(n)) => {
                        as_safe_i64_lit(*n).is_some_and(|v| (0..=(1 << 24)).contains(&v))
                    }
                    Some(Expr::Ident(ident_name)) => {
                        let _ = ident_name;
                        let ptr = info.init.unwrap() as *const Expr as usize;
                        collector.ident_res.get(&ptr).is_some_and(|oid| {
                            bounded_small_ints.contains(oid)
                                || const_ints
                                    .get(oid)
                                    .is_some_and(|v| (0..=(1 << 24)).contains(v))
                        })
                    }
                    Some(Expr::Binary(BinOp::Add, l, r)) => match (l.as_ref(), r.as_ref()) {
                        (Expr::Ident(_), Expr::Number(n)) => {
                            collector
                                .ident_res
                                .get(&(l.as_ref() as *const Expr as usize))
                                .is_some_and(|oid| bounded_small_ints.contains(oid))
                                && as_safe_i64_lit(*n).is_some_and(|v| (0..=1024).contains(&v))
                        }
                        _ => false,
                    },
                    _ => false,
                };
                let small_bound = matches!(
                    info.for_header,
                    Some((Some(Expr::Binary(BinOp::Lt | BinOp::Le, _, r)), _))
                        if known_pos_bound(r, &collector.ident_res, &const_ints)
                            .is_some_and(|b| b <= (1 << 24))
                );
                if small_init && small_bound {
                    bounded_small_ints.insert(id);
                }
                changed = true;
            }
        }
        if !changed {
            break;
        }
    }

    // 3. Fixed-point discovery of remaining `Int` (i32/Int50) and `F64` (Number) locals.
    loop {
        let mut changed = false;
        for (&id, info) in &collector.vars {
            if info.disqualified || kinds.contains_key(&id) {
                continue;
            }
            let Some(init) = info.init else {
                continue;
            };
            if expr_is_i32_int(init, &collector.ident_res, &kinds)
                && info.writes.iter().all(|w| match w {
                    WriteKind::Assign(AssignOp::Assign, rhs) => {
                        expr_is_i32_int(rhs, &collector.ident_res, &kinds)
                    }
                    WriteKind::Assign(
                        AssignOp::BitAnd
                        | AssignOp::BitOr
                        | AssignOp::BitXor
                        | AssignOp::Shl
                        | AssignOp::Shr
                        | AssignOp::UShr,
                        _,
                    ) => true,
                    _ => false,
                })
            {
                kinds.insert(id, LocalNumKind::Int);
                changed = true;
                continue;
            }
            if expr_is_definitely_number(init, &collector.ident_res, &kinds)
                && info.writes.iter().all(|w| match w {
                    WriteKind::Assign(AssignOp::Assign | AssignOp::Add, rhs) => {
                        expr_is_definitely_number(rhs, &collector.ident_res, &kinds)
                    }
                    WriteKind::Assign(
                        AssignOp::Sub
                        | AssignOp::Mul
                        | AssignOp::Div
                        | AssignOp::Mod
                        | AssignOp::Pow
                        | AssignOp::BitAnd
                        | AssignOp::BitOr
                        | AssignOp::BitXor
                        | AssignOp::Shl
                        | AssignOp::Shr
                        | AssignOp::UShr,
                        _,
                    )
                    | WriteKind::Update => true,
                    WriteKind::Assign(AssignOp::And | AssignOp::Or | AssignOp::Nullish, rhs) => {
                        expr_is_definitely_number(rhs, &collector.ident_res, &kinds)
                    }
                })
            {
                kinds.insert(id, LocalNumKind::F64);
                changed = true;
            }
        }
        if !changed {
            break;
        }
    }

    let mut locals = HashMap::default();
    let mut vars = HashMap::default();
    for (id, kind) in kinds {
        if let Some(name) = collector.var_id_names.get(&id) {
            vars.insert(name.clone(), kind);
        } else {
            locals.insert(id, kind);
        }
    }
    NumericAnalysis { locals, vars }
}

#[cfg(test)]
mod tests {
    use super::{LocalNumKind, infer_local_numeric_kinds};
    use crate::ast::Stmt;
    use crate::fxhash::FxHashSet as HashSet;
    use crate::parser::parse_program;

    fn analyze_fn(src: &str) -> super::NumericAnalysis {
        let prog = parse_program(src, false).expect("parse");
        let Stmt::FuncDecl(f) = &prog.body[0] else {
            panic!("expected FuncDecl");
        };
        infer_local_numeric_kinds(
            &f.params,
            f.rest.as_deref(),
            &f.body,
            &HashSet::default(),
            None,
        )
    }

    #[test]
    fn dynamic_for_bounds_use_f64_while_static_and_bitwise_bounds_use_int() {
        let inf = analyze_fn(
            "function f() { for (let i = 0; i < Infinity; i += 1024) { if (i > 0) break; } }",
        );
        assert_eq!(
            inf.locals.values().copied().collect::<Vec<_>>(),
            vec![LocalNumKind::F64]
        );

        let dyn_p = analyze_fn("function f(n) { for (let i = 0; i < n; i++) {} }");
        assert_eq!(
            dyn_p.locals.values().copied().collect::<Vec<_>>(),
            vec![LocalNumKind::F64]
        );

        let bit_b = analyze_fn("function f(n) { for (let i = 0; i < (n | 0); i++) {} }");
        assert_eq!(
            bit_b.locals.values().copied().collect::<Vec<_>>(),
            vec![LocalNumKind::Int]
        );

        let ushr_b = analyze_fn("function f(a, b) { for (let i = 0; i < (a >>> b); i++) {} }");
        assert_eq!(
            ushr_b.locals.values().copied().collect::<Vec<_>>(),
            vec![LocalNumKind::Int]
        );

        let bigint_shift =
            analyze_fn("function f() { for (let i = 0; i < (1n << 60n); i += 1024) {} }");
        assert_eq!(
            bigint_shift.locals.values().copied().collect::<Vec<_>>(),
            vec![LocalNumKind::F64]
        );

        let dyn_bit = analyze_fn("function f(a, b) { for (let i = 0; i < (a | b); i++) {} }");
        assert_eq!(
            dyn_bit.locals.values().copied().collect::<Vec<_>>(),
            vec![LocalNumKind::F64]
        );

        let lit_b = analyze_fn("function f() { for (let i = 0; i < 1000; i++) {} }");
        assert_eq!(
            lit_b.locals.values().copied().collect::<Vec<_>>(),
            vec![LocalNumKind::Int]
        );
    }
}
