//! Loop-invariant and basic-block property-shape & slot-pointer CSE for
//! synchronous non-eval compiled JS functions.
//!
//! Caches verified ordinary non-prototype object `(shape, slots_base)` and
//! loop-invariant own-data slot addresses in WASM `i32` registers.
//! Soundness is guaranteed unconditionally by `FuncBody`:
//! - Every `call` / `call_defined` / `call_indirect` zeroes all active cache
//!   locals (`shape_local` and `slot_addr` locals).
//! - Every `local_set` / `local_tee` on a cached variable's WASM local zeroes
//!   that variable's cache locals.
//! - Every own-data `FastIc` entry has `shape >= 2` (`0` is `ShapeTable::EMPTY`),
//!   so `shape_local == 0` can never falsely match any IC entry.

use crate::ast::{
    ArrayElem, AssignOp, AssignTarget, CallArg, Expr, ForEachLeft, ForInit, MemberProp, ObjProp,
    Pattern, PropKey, Stmt,
};
use crate::fxhash::{FxHashMap as HashMap, FxHashSet as HashSet};
use crate::wasm_emit::WasmType;

use super::{FuncCompiler, VarStorage};

const MAX_CACHED_OBJS: usize = 4;
const MAX_CACHED_SLOTS_PER_OBJ: usize = 8;
const MAX_REGION_CALLS: usize = 12;

/// Cached per-property direct slot address inside linear memory (`0` = uncached).
#[derive(Clone, Debug)]
pub(super) struct CachedPropSlot {
    pub prop: String,
    /// Valid for GET when non-zero (own non-accessor data slot on Ordinary non-proto).
    pub get_addr: Option<u32>,
    /// Valid for BOTH GET and SET when non-zero (own writable non-accessor data slot
    /// on Ordinary non-proto).
    pub set_addr: Option<u32>,
}

/// Cached object metadata for a non-captured local variable `var_local`.
#[derive(Clone, Debug)]
pub(super) struct CachedObjInfo {
    /// WASM `i32` local holding verified `obj.shape` (`0` = invalid/uncached, `>= 2` = valid).
    pub shape_local: u32,
    /// WASM `i32` local holding `select(heap_ptr, obj_ptr + OBJ_OFF_SLOTS_INLINE, heap_ptr)`.
    pub slots_base_local: u32,
    /// Optional loop-invariant per-property direct slot addresses.
    pub props: Vec<CachedPropSlot>,
}

/// Restoration token returned when entering a loop/block CSE scope.
pub(super) struct PropCseMark {
    added_vars: Vec<u32>,
    inval_marks: (usize, usize),
}

#[derive(Default)]
struct VarPropUses {
    total_uses: usize,
    props: Vec<(String, bool, bool)>, // (prop_name, has_get, has_set)
}

#[derive(Default)]
struct PropScan {
    vars: HashMap<String, VarPropUses>,
    order: Vec<String>,
    mutated: HashSet<String>,
    call_count: usize,
}

impl PropScan {
    fn record_prop(&mut self, var: &str, prop: &str, is_get: bool, is_set: bool) {
        if prop == "length" {
            return;
        }
        let entry = self.vars.entry(var.to_owned()).or_insert_with(|| {
            self.order.push(var.to_owned());
            VarPropUses::default()
        });
        entry.total_uses += usize::from(is_get) + usize::from(is_set);
        if let Some(p) = entry.props.iter_mut().find(|p| p.0 == prop) {
            p.1 |= is_get;
            p.2 |= is_set;
        } else {
            entry.props.push((prop.to_owned(), is_get, is_set));
        }
    }

    fn record_pat_writes(&mut self, pat: &Pattern) {
        match pat {
            Pattern::Ident(n) => {
                self.mutated.insert(n.clone());
            }
            Pattern::Member { obj, prop } => {
                self.scan_expr(obj);
                if let MemberProp::Computed(k) = prop {
                    self.scan_expr(k);
                }
            }
            Pattern::Array { elems, rest } => {
                for el in elems.iter().flatten() {
                    self.record_pat_writes(el);
                }
                if let Some(r) = rest {
                    self.record_pat_writes(r);
                }
            }
            Pattern::Object { props, rest } => {
                for (k, p) in props {
                    if let PropKey::Computed(e) = k {
                        self.scan_expr(e);
                    }
                    self.record_pat_writes(p);
                }
                if let Some(r) = rest {
                    self.record_pat_writes(r);
                }
            }
            Pattern::Default { pat, default } => {
                self.record_pat_writes(pat);
                self.scan_expr(default);
            }
        }
    }

    fn scan_stmts(&mut self, stmts: &[Stmt]) {
        for s in stmts {
            self.scan_stmt(s);
        }
    }

    fn scan_stmt(&mut self, stmt: &Stmt) {
        match stmt {
            Stmt::Empty
            | Stmt::Break(_)
            | Stmt::Continue(_)
            | Stmt::FuncDecl(_)
            | Stmt::ImportDecl { .. }
            | Stmt::ExportAll { .. } => {}
            Stmt::Expr(e) | Stmt::Throw(e) => self.scan_expr(e),
            Stmt::Return(Some(e)) => self.scan_expr(e),
            Stmt::Return(None) => {}
            Stmt::Block(ss) => self.scan_stmts(ss),
            Stmt::VarDecl { decls, .. } => {
                for d in decls {
                    self.record_pat_writes(&d.pat);
                    if let Some(init) = &d.init {
                        self.scan_expr(init);
                    }
                }
            }
            Stmt::If { test, cons, alt } => {
                self.scan_expr(test);
                self.scan_stmt(cons);
                if let Some(a) = alt {
                    self.scan_stmt(a);
                }
            }
            Stmt::While { test, body } | Stmt::DoWhile { body, test } => {
                self.scan_expr(test);
                self.scan_stmt(body);
            }
            Stmt::For {
                init,
                test,
                update,
                body,
            } => {
                if let Some(fi) = init {
                    match fi.as_ref() {
                        ForInit::Var(_, decls) => {
                            for d in decls {
                                self.record_pat_writes(&d.pat);
                                if let Some(init) = &d.init {
                                    self.scan_expr(init);
                                }
                            }
                        }
                        ForInit::Expr(e) => self.scan_expr(e),
                    }
                }
                if let Some(t) = test {
                    self.scan_expr(t);
                }
                if let Some(u) = update {
                    self.scan_expr(u);
                }
                self.scan_stmt(body);
            }
            Stmt::ForIn { left, right, body }
            | Stmt::ForOf {
                left, right, body, ..
            } => {
                self.call_count += 1;
                match left {
                    ForEachLeft::Var(_, p) => self.record_pat_writes(p),
                    ForEachLeft::Target(t) => self.scan_assign_target_write(t, false),
                }
                self.scan_expr(right);
                self.scan_stmt(body);
            }
            Stmt::Switch { disc, cases } => {
                self.scan_expr(disc);
                for c in cases {
                    if let Some(t) = &c.test {
                        self.scan_expr(t);
                    }
                    self.scan_stmts(&c.body);
                }
            }
            Stmt::Labeled { body, .. } => self.scan_stmt(body),
            Stmt::Try {
                body,
                catch,
                finally,
            } => {
                self.scan_stmts(body);
                if let Some((pat, cbody)) = catch {
                    if let Some(p) = pat {
                        self.record_pat_writes(p);
                    }
                    self.scan_stmts(cbody);
                }
                if let Some(fbody) = finally {
                    self.scan_stmts(fbody);
                }
            }
            Stmt::ClassDecl(_) => {
                self.call_count += 1;
            }
            Stmt::ExportNamed { decl, .. } => {
                if let Some(d) = decl {
                    self.scan_stmt(d);
                }
            }
            Stmt::ExportDefault(k) => {
                if let crate::ast::ExportDefaultKind::Expr(e) = k.as_ref() {
                    self.scan_expr(e);
                }
            }
        }
    }

    fn scan_assign_target_write(&mut self, target: &AssignTarget, is_compound: bool) {
        match target {
            AssignTarget::Ident(n) => {
                self.mutated.insert(n.clone());
            }
            AssignTarget::Member { obj, prop } => {
                if let MemberProp::Named(p) = prop
                    && let Expr::Ident(v) = obj.as_ref()
                {
                    self.record_prop(v, p, is_compound, true);
                } else {
                    self.scan_expr(obj);
                    if let MemberProp::Computed(k) = prop {
                        self.scan_expr(k);
                    }
                }
            }
            AssignTarget::Pattern(p) => self.record_pat_writes(p),
        }
    }

    fn scan_expr(&mut self, mut expr: &Expr) {
        loop {
            match expr {
                Expr::Unary(_, e)
                | Expr::Await(e)
                | Expr::DynamicImport(e)
                | Expr::PrivateIn { rhs: e, .. } => {
                    expr = e;
                    continue;
                }
                Expr::Binary(_, l, r) | Expr::Logical(_, l, r) => {
                    self.scan_expr(r);
                    expr = l;
                    continue;
                }
                Expr::Member {
                    obj,
                    prop,
                    optional,
                } => {
                    if !*optional
                        && let MemberProp::Named(p) = prop
                        && let Expr::Ident(v) = obj.as_ref()
                    {
                        self.record_prop(v, p, true, false);
                    } else {
                        if let MemberProp::Computed(k) = prop {
                            self.scan_expr(k);
                        }
                        expr = obj;
                        continue;
                    }
                }
                Expr::Call { callee, args, .. } => {
                    let is_inline_math = matches!(
                        callee.as_ref(),
                        Expr::Member {
                            obj,
                            prop: MemberProp::Named(m),
                            optional: false,
                        } if matches!(obj.as_ref(), Expr::Ident(n) if n == "Math")
                            && matches!(m.as_str(), "sqrt" | "abs" | "floor" | "ceil" | "trunc")
                    );
                    for a in args {
                        match a {
                            CallArg::Expr(e) | CallArg::Spread(e) => self.scan_expr(e),
                        }
                    }
                    if !is_inline_math {
                        self.call_count += 1;
                        expr = callee;
                        continue;
                    }
                }
                Expr::New { callee, args } => {
                    self.call_count += 1;
                    for a in args {
                        match a {
                            CallArg::Expr(e) | CallArg::Spread(e) => self.scan_expr(e),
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
                | Expr::Ident(_)
                | Expr::This
                | Expr::NewTarget
                | Expr::ImportMeta
                | Expr::Function(_)
                | Expr::Arrow(_) => {}
                Expr::Class(_) => {
                    self.call_count += 1;
                }
                Expr::Array(elems) => {
                    for el in elems {
                        match el {
                            ArrayElem::Expr(e) | ArrayElem::Spread(e) => self.scan_expr(e),
                            ArrayElem::Hole => {}
                        }
                    }
                }
                Expr::Object(props) => {
                    for p in props {
                        match p {
                            ObjProp::Prop(k, v) => {
                                if let PropKey::Computed(ke) = k {
                                    self.scan_expr(ke);
                                }
                                self.scan_expr(v);
                            }
                            ObjProp::Method(k, _)
                            | ObjProp::Getter(k, _)
                            | ObjProp::Setter(k, _) => {
                                if let PropKey::Computed(ke) = k {
                                    self.scan_expr(ke);
                                }
                            }
                            ObjProp::Spread(e) | ObjProp::CoverInit(_, e) => self.scan_expr(e),
                        }
                    }
                }
                Expr::Template { exprs, .. } | Expr::Sequence(exprs) => {
                    for e in exprs {
                        self.scan_expr(e);
                    }
                }
                Expr::TaggedTemplate { tag, exprs, .. } => {
                    self.call_count += 1;
                    self.scan_expr(tag);
                    for e in exprs {
                        self.scan_expr(e);
                    }
                }
                Expr::Yield { arg, .. } => {
                    if let Some(e) = arg {
                        expr = e;
                        continue;
                    }
                }
                Expr::Update { target, .. } => self.scan_assign_target_write(target, true),
                Expr::Assign { op, left, right } => {
                    self.scan_assign_target_write(left, *op != AssignOp::Assign);
                    expr = right;
                    continue;
                }
                Expr::Conditional { test, cons, alt } => {
                    self.scan_expr(test);
                    self.scan_expr(cons);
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
                    self.call_count += 1;
                    for a in args {
                        match a {
                            CallArg::Expr(e) | CallArg::Spread(e) => self.scan_expr(e),
                        }
                    }
                }
            }
            return;
        }
    }
}

impl<'a, 'b> FuncCompiler<'a, 'b> {
    fn cse_enabled(&self) -> bool {
        !self.is_suspendable() && !self.has_direct_eval && !self.is_direct_eval
    }

    /// Resolves `expr` to a cacheable local variable's WASM local index if `expr`
    /// is an `Expr::Ident` backed by a `VarStorage::Local` (with `wasm_local`)
    /// or `VarStorage::FastParam`.
    pub(super) fn resolve_prop_cse_var(&self, expr: &Expr) -> Option<u32> {
        let Expr::Ident(name) = expr else {
            return None;
        };
        match self.resolve_var(name)? {
            VarStorage::Local {
                wasm_local: Some(loc),
                ..
            }
            | VarStorage::FastParam {
                wasm_local: loc, ..
            } => Some(loc),
            _ => None,
        }
    }

    /// Looks up `(shape_local, slots_base_local, get_addr_opt, set_addr_opt)` for
    /// a cached variable `var_loc` and property `prop_name`.
    pub(super) fn lookup_prop_cse(
        &self,
        var_loc: u32,
        prop_name: &str,
    ) -> Option<(u32, u32, Option<u32>, Option<u32>)> {
        let info = self.prop_cse.get(&var_loc)?;
        let (get_addr, set_addr) = info
            .props
            .iter()
            .find(|p| p.prop == prop_name)
            .map_or((None, None), |p| (p.get_addr, p.set_addr));
        Some((info.shape_local, info.slots_base_local, get_addr, set_addr))
    }

    /// Enters a loop-invariant property CSE scope for outer variables that are
    /// not mutated in the loop and have named property accesses inside it.
    pub(super) fn enter_loop_prop_cse(
        &mut self,
        test: Option<&Expr>,
        update: Option<&Expr>,
        body: &Stmt,
    ) -> PropCseMark {
        let inval_marks = self.body.save_inval_marks();
        let mut added_vars = Vec::new();
        if !self.cse_enabled() || self.prop_cse.len() >= MAX_CACHED_OBJS {
            return PropCseMark {
                added_vars,
                inval_marks,
            };
        }

        let mut scan = PropScan::default();
        if let Some(t) = test {
            scan.scan_expr(t);
        }
        if let Some(u) = update {
            scan.scan_expr(u);
        }
        scan.scan_stmt(body);
        if scan.call_count > MAX_REGION_CALLS {
            return PropCseMark {
                added_vars,
                inval_marks,
            };
        }

        for var_name in &scan.order {
            if self.prop_cse.len() >= MAX_CACHED_OBJS {
                break;
            }
            if scan.mutated.contains(var_name) {
                continue;
            }
            let Some(var_loc) = (match self.resolve_var(var_name) {
                Some(
                    VarStorage::Local {
                        wasm_local: Some(loc),
                        ..
                    }
                    | VarStorage::FastParam {
                        wasm_local: loc, ..
                    },
                ) => Some(loc),
                _ => None,
            }) else {
                continue;
            };
            if self.prop_cse.contains_key(&var_loc) {
                continue;
            }
            let uses = &scan.vars[var_name];
            if uses.props.is_empty() {
                continue;
            }

            let shape_local = self.body.add_local(self.param_count, WasmType::I32);
            let slots_base_local = self.body.add_local(self.param_count, WasmType::PTR);
            self.body.i32_const(0);
            self.body.local_set(shape_local);
            self.body.register_call_inval(shape_local);
            self.body.register_var_inval(var_loc, shape_local);

            let mut props = Vec::new();
            for (prop_name, has_get, has_set) in uses.props.iter().take(MAX_CACHED_SLOTS_PER_OBJ) {
                let set_addr = if *has_set {
                    let loc = self.body.add_local(self.param_count, WasmType::PTR);
                    self.body.ptr_const(0);
                    self.body.local_set(loc);
                    self.body.register_call_inval_ptr(loc);
                    self.body.register_var_inval_ptr(var_loc, loc);
                    Some(loc)
                } else {
                    None
                };
                // When a property is only read (or also read before set), give it a
                // get_addr only if it is not already covered exclusively by set_addr.
                let get_addr = if *has_get && !*has_set {
                    let loc = self.body.add_local(self.param_count, WasmType::PTR);
                    self.body.ptr_const(0);
                    self.body.local_set(loc);
                    self.body.register_call_inval_ptr(loc);
                    self.body.register_var_inval_ptr(var_loc, loc);
                    Some(loc)
                } else {
                    None
                };
                props.push(CachedPropSlot {
                    prop: prop_name.clone(),
                    get_addr,
                    set_addr,
                });
            }

            self.prop_cse.insert(
                var_loc,
                CachedObjInfo {
                    shape_local,
                    slots_base_local,
                    props,
                },
            );
            added_vars.push(var_loc);
        }

        PropCseMark {
            added_vars,
            inval_marks,
        }
    }

    /// Enters a basic-block property CSE scope for local variables accessed
    /// multiple times (`>= 2` named property accesses) within `stmts`.
    pub(super) fn enter_block_prop_cse(&mut self, stmts: &[Stmt]) -> PropCseMark {
        let inval_marks = self.body.save_inval_marks();
        let mut added_vars = Vec::new();
        if !self.cse_enabled() || self.prop_cse.len() >= MAX_CACHED_OBJS {
            return PropCseMark {
                added_vars,
                inval_marks,
            };
        }

        let mut scan = PropScan::default();
        scan.scan_stmts(stmts);
        if scan.call_count > MAX_REGION_CALLS {
            return PropCseMark {
                added_vars,
                inval_marks,
            };
        }

        for var_name in &scan.order {
            if self.prop_cse.len() >= MAX_CACHED_OBJS {
                break;
            }
            let uses = &scan.vars[var_name];
            if uses.total_uses < 2 {
                continue;
            }
            let Some(var_loc) = (match self.resolve_var(var_name) {
                Some(
                    VarStorage::Local {
                        wasm_local: Some(loc),
                        ..
                    }
                    | VarStorage::FastParam {
                        wasm_local: loc, ..
                    },
                ) => Some(loc),
                _ => None,
            }) else {
                continue;
            };
            if self.prop_cse.contains_key(&var_loc) {
                continue;
            }

            let shape_local = self.body.add_local(self.param_count, WasmType::I32);
            let slots_base_local = self.body.add_local(self.param_count, WasmType::PTR);
            self.body.i32_const(0);
            self.body.local_set(shape_local);
            self.body.register_call_inval(shape_local);
            self.body.register_var_inval(var_loc, shape_local);

            self.prop_cse.insert(
                var_loc,
                CachedObjInfo {
                    shape_local,
                    slots_base_local,
                    props: Vec::new(),
                },
            );
            added_vars.push(var_loc);
        }

        PropCseMark {
            added_vars,
            inval_marks,
        }
    }

    /// Exits a previously entered property CSE scope.
    pub(super) fn exit_prop_cse(&mut self, mark: PropCseMark) {
        self.body.restore_inval_marks(mark.inval_marks);
        for var_loc in mark.added_vars {
            self.prop_cse.remove(&var_loc);
        }
    }
}
