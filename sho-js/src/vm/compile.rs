//! Selective AST-to-Tier-0 bytecode compiler.
//!
//! Returns `None` cleanly whenever a script or function uses an unsupported
//! construct or looks hot (e.g. top-level loops or large constant-bound loops),
//! letting the caller fall back seamlessly to the full WASM compiler.

use std::cell::Cell;
use std::rc::Rc;

use crate::ast::{
    ArrayElem, AssignOp, AssignTarget, CallArg, Expr, ForInit, FuncNode, LogicOp, MemberProp,
    ObjProp, Pattern, Program, PropKey, Stmt, UnaryOp, UpdateOp, VarKind,
};
use crate::fxhash::{FxHashMap, FxHashSet};
use crate::gc::{CompiledFnData, ObjectKind, PropertyAttrs, ShapeTable};
use crate::js_string::JsString;
use crate::parser::LazyFuncContext;
use crate::runtime::{LazyFuncEntry, Runtime};
use crate::value::{GcRef, JsValue, ShapeId, SymId};

use super::analysis::{
    MAX_TIER0_AST_DEPTH, assign_compound_op, binop_to_vm, collect_func_top_bindings,
    collect_idents_stmts, collect_nested_free_stmts, has_hoisted_var_or_func, is_anonymous_fn_expr,
    is_array_index_str, is_provably_small_for_loop,
};
use super::bytecode::{BytecodeFn, BytecodeModule, LazyClosureDesc, Op};

/// Compilation result produced by `try_compile_program` / `try_compile_lazy_func`.
pub(crate) struct CompiledBytecode {
    pub module: Rc<BytecodeModule>,
    pub lazy_entries: Vec<LazyFuncEntry>,
}

/// Shared module-level constant pools accumulated during bytecode compilation.
struct ModuleBuilder<'a> {
    rt: &'a mut Runtime,
    script_id: u32,
    base_lazy_idx: u32,
    const_vals: Vec<JsValue>,
    const_strings: Vec<GcRef>,
    const_syms: Vec<SymId>,
    sym_map: FxHashMap<SymId, u16>,
    const_shapes: Vec<ShapeId>,
    env_metas: Vec<Vec<(SymId, bool)>>,
    lazy_descs: Vec<LazyClosureDesc>,
    lazy_entries: Vec<LazyFuncEntry>,
    funcs: Vec<BytecodeFn>,
}

impl<'a> ModuleBuilder<'a> {
    fn new(rt: &'a mut Runtime, script_id: u32) -> Self {
        Self::new_with_lazy_base(rt, script_id, 0)
    }

    fn new_with_lazy_base(rt: &'a mut Runtime, script_id: u32, base_lazy_idx: u32) -> Self {
        Self {
            rt,
            script_id,
            base_lazy_idx,
            const_vals: Vec::new(),
            const_strings: Vec::new(),
            const_syms: Vec::new(),
            sym_map: FxHashMap::default(),
            const_shapes: Vec::new(),
            env_metas: Vec::new(),
            lazy_descs: Vec::new(),
            lazy_entries: Vec::new(),
            funcs: Vec::new(),
        }
    }

    fn intern_sym(&mut self, name: &str) -> Option<u16> {
        let sym = self.rt.interner.intern(name);
        if let Some(&idx) = self.sym_map.get(&sym) {
            return Some(idx);
        }
        let idx = u16::try_from(self.const_syms.len()).ok()?;
        self.const_syms.push(sym);
        self.sym_map.insert(sym, idx);
        Some(idx)
    }

    fn add_val(&mut self, val: JsValue) -> Option<u16> {
        let idx = u16::try_from(self.const_vals.len()).ok()?;
        self.const_vals.push(val);
        Some(idx)
    }

    fn add_string(&mut self, s: JsString) -> Option<u16> {
        let idx = u16::try_from(self.const_strings.len()).ok()?;
        let r = self.rt.heap.alloc_string(s);
        self.const_strings.push(r);
        Some(idx)
    }

    fn add_str_ascii(&mut self, s: &str) -> Option<u16> {
        self.add_string(JsString::from(s))
    }

    fn add_shape(&mut self, keys: &[SymId]) -> Option<u16> {
        let mut sid = ShapeTable::EMPTY;
        for &sym in keys {
            sid = self
                .rt
                .shapes
                .transition_add(sid, sym, PropertyAttrs::DATA_DEFAULT)
                .0;
        }
        let idx = u16::try_from(self.const_shapes.len()).ok()?;
        self.const_shapes.push(sid);
        Some(idx)
    }

    fn add_env_meta(&mut self, entries: Vec<(SymId, bool)>) -> Option<u16> {
        let idx = u16::try_from(self.env_metas.len()).ok()?;
        self.env_metas.push(entries);
        Some(idx)
    }

    fn finish(self) -> CompiledBytecode {
        let lazy_owner_script_id = (!self.lazy_descs.is_empty() || !self.lazy_entries.is_empty())
            .then_some(self.script_id);
        CompiledBytecode {
            module: Rc::new(BytecodeModule {
                const_vals: self.const_vals,
                const_strings: self.const_strings,
                const_syms: self.const_syms,
                const_shapes: self.const_shapes,
                env_metas: self.env_metas,
                lazy_descs: self.lazy_descs,
                lazy_owner_script_id,
                funcs: self.funcs,
            }),
            lazy_entries: self.lazy_entries,
        }
    }
}

#[derive(Clone, Copy, Debug)]
enum BindingLoc {
    Local { slot: u16, is_const: bool },
    OwnEnv { slot: u16, is_const: bool },
}

#[derive(Clone, Debug)]
struct OuterEnvEntry {
    name: String,
    slot: u16,
    is_const: bool,
}

#[derive(Default)]
struct LoopCtx {
    continue_patches: Vec<usize>,
    break_patches: Vec<usize>,
}

struct FnCompiler<'a, 'b> {
    mb: &'a mut ModuleBuilder<'b>,
    is_strict: bool,
    is_script_entry: bool,
    is_direct_eval: bool,
    allow_loops: bool,
    has_own_env: bool,
    /// Outer `JsEnv` frames (outermost first; last is closest outer env).
    outer_envs: Vec<Vec<OuterEnvEntry>>,
    /// Lexical block scopes inside this function (innermost last).
    scopes: Vec<FxHashMap<String, BindingLoc>>,
    /// Own `JsEnv` slot layout `(name, slot, is_const)` for building `LazyFuncEntry::outer_envs`.
    own_env_entries: Vec<(String, u32, bool)>,
    /// Local `const` array-literal lengths tracked for provably small `for` loops.
    const_array_lens: FxHashMap<String, usize>,
    local_tdz: Vec<bool>,
    code: Vec<Op>,
    loops: Vec<LoopCtx>,
    ast_depth: usize,
}

impl<'a, 'b> FnCompiler<'a, 'b> {
    fn alloc_local(&mut self, is_tdz: bool) -> Option<u16> {
        let idx = u16::try_from(self.local_tdz.len()).ok()?;
        self.local_tdz.push(is_tdz);
        Some(idx)
    }

    fn emit(&mut self, op: Op) -> usize {
        let pos = self.code.len();
        self.code.push(op);
        pos
    }

    fn patch_jump(&mut self, pos: usize, target: usize) {
        let t = target as u32;
        match &mut self.code[pos] {
            Op::Jump(d)
            | Op::JumpIfFalse(d)
            | Op::JumpIfTrue(d)
            | Op::JumpIfFalseKeep(d)
            | Op::JumpIfTrueKeep(d)
            | Op::JumpIfNotNullishKeep(d)
            | Op::Backedge(d) => *d = t,
            other => unreachable!("cannot patch non-jump op {other:?}"),
        }
    }

    /// Resolves `name` through local scopes -> own env -> outer envs.
    fn lookup_var(&self, name: &str) -> Option<ResolvedVar> {
        for scope in self.scopes.iter().rev() {
            if let Some(&loc) = scope.get(name) {
                return Some(match loc {
                    BindingLoc::Local { slot, is_const } => ResolvedVar::Local { slot, is_const },
                    BindingLoc::OwnEnv { slot, is_const } => ResolvedVar::Env {
                        hops: 0,
                        slot,
                        is_const,
                    },
                });
            }
        }
        let base_hop: u16 = u16::from(self.has_own_env);
        for (rev_idx, frame) in self.outer_envs.iter().rev().enumerate() {
            for e in frame {
                if e.name == name {
                    let hops = base_hop.checked_add(u16::try_from(rev_idx).ok()?)?;
                    return Some(ResolvedVar::Env {
                        hops,
                        slot: e.slot,
                        is_const: e.is_const,
                    });
                }
            }
        }
        None
    }

    fn child_outer_envs(&self) -> Vec<Vec<OuterEnvEntry>> {
        let mut out = self.outer_envs.clone();
        if self.has_own_env {
            out.push(
                self.own_env_entries
                    .iter()
                    .map(|(n, s, c)| OuterEnvEntry {
                        name: n.clone(),
                        slot: *s as u16,
                        is_const: *c,
                    })
                    .collect(),
            );
        }
        out
    }

    fn lazy_outer_envs(&self) -> Vec<Vec<(String, u32, bool)>> {
        let mut out: Vec<Vec<(String, u32, bool)>> = self
            .outer_envs
            .iter()
            .map(|f| {
                f.iter()
                    .map(|e| (e.name.clone(), u32::from(e.slot), e.is_const))
                    .collect()
            })
            .collect();
        if self.has_own_env {
            out.push(self.own_env_entries.clone());
        }
        out
    }

    fn emit_get_ident(&mut self, name: &str) -> Option<()> {
        if name == "arguments" {
            return None;
        }
        if let Some(rv) = self.lookup_var(name) {
            match rv {
                ResolvedVar::Local { slot, .. } => {
                    self.emit(Op::GetLocal(slot));
                }
                ResolvedVar::Env { hops, slot, .. } => {
                    self.emit(Op::GetEnv { hops, slot });
                }
            }
            return Some(());
        }
        let sym = self.mb.intern_sym(name)?;
        if self.is_direct_eval {
            self.emit(Op::EnvOrGlobalGet(sym));
        } else {
            self.emit(Op::GetGlobal(sym));
        }
        Some(())
    }

    fn emit_set_ident(&mut self, name: &str) -> Option<()> {
        if name == "arguments" {
            return None;
        }
        if let Some(rv) = self.lookup_var(name) {
            match rv {
                ResolvedVar::Local { slot, is_const } => {
                    if is_const {
                        // Bail out on static const reassignment so Runtime throws exact TypeError
                        // after TDZ check.
                        return None;
                    }
                    self.emit(Op::SetLocal(slot));
                }
                ResolvedVar::Env {
                    hops,
                    slot,
                    is_const,
                } => {
                    self.emit(Op::SetEnv {
                        hops,
                        slot,
                        is_const,
                    });
                }
            }
            return Some(());
        }
        let sym = self.mb.intern_sym(name)?;
        if self.is_direct_eval {
            self.emit(Op::EnvOrGlobalSet(sym));
        } else {
            self.emit(Op::SetGlobal(sym));
        }
        Some(())
    }

    fn compile_stmt(&mut self, stmt: &Stmt, track_completion: bool) -> Option<()> {
        if self.ast_depth >= MAX_TIER0_AST_DEPTH {
            return None;
        }
        self.ast_depth += 1;
        let res = self.compile_stmt_inner(stmt, track_completion);
        self.ast_depth -= 1;
        res
    }

    fn compile_stmt_inner(&mut self, stmt: &Stmt, track_completion: bool) -> Option<()> {
        match stmt {
            Stmt::Empty => Some(()),
            Stmt::Expr(expr) => {
                self.compile_expr(expr)?;
                if track_completion {
                    self.emit(Op::InitLocal(0));
                }
                self.emit(Op::Pop);
                Some(())
            }
            Stmt::Block(stmts) => {
                let mut block_scope = FxHashMap::default();
                for s in stmts {
                    match s {
                        Stmt::VarDecl {
                            kind: VarKind::Let | VarKind::Const,
                            decls,
                        } => {
                            let is_const = matches!(
                                s,
                                Stmt::VarDecl {
                                    kind: VarKind::Const,
                                    ..
                                }
                            );
                            for d in decls {
                                let Pattern::Ident(name) = &d.pat else {
                                    return None;
                                };
                                if name == "arguments" || block_scope.contains_key(name) {
                                    return None;
                                }
                                // Block-scoped bindings inside captured scopes bail out if captured
                                // (checked during pre-analysis).
                                let slot = self.alloc_local(true)?;
                                if !self.loops.is_empty() {
                                    self.emit(Op::ResetLocalTdz(slot));
                                }
                                self.const_array_lens.remove(name);
                                block_scope
                                    .insert(name.clone(), BindingLoc::Local { slot, is_const });
                            }
                        }
                        Stmt::FuncDecl(_) => {
                            // Annex B block-scoped function hoisting -> fall back to WASM.
                            return None;
                        }
                        _ => {}
                    }
                }
                self.scopes.push(block_scope);
                for s in stmts {
                    self.compile_stmt(s, track_completion)?;
                }
                self.scopes.pop();
                Some(())
            }
            Stmt::VarDecl { kind, decls } => {
                for d in decls {
                    let Pattern::Ident(name) = &d.pat else {
                        return None;
                    };
                    if name == "arguments" {
                        return None;
                    }
                    if let Some(init) = &d.init {
                        if *kind == VarKind::Const
                            && !self.is_script_entry
                            && self.scopes.len() == 1
                            && let Expr::Array(elems) = init
                            && elems.len() < 1000
                            && !elems.iter().any(|e| matches!(e, ArrayElem::Spread(_)))
                        {
                            self.const_array_lens.insert(name.clone(), elems.len());
                        }
                        self.compile_expr_named(init, name)?;
                    } else {
                        if *kind == VarKind::Var {
                            continue;
                        }
                        self.emit(Op::Undef);
                    }
                    if self.is_script_entry && self.scopes.len() == 1 && !self.is_direct_eval {
                        let sym = self.mb.intern_sym(name)?;
                        match kind {
                            VarKind::Var => {
                                self.emit(Op::SetGlobal(sym));
                            }
                            VarKind::Let => {
                                self.emit(Op::InitGlobalLex {
                                    sym,
                                    is_const: false,
                                });
                            }
                            VarKind::Const => {
                                self.emit(Op::InitGlobalLex {
                                    sym,
                                    is_const: true,
                                });
                            }
                        }
                        self.emit(Op::Pop);
                    } else {
                        let rv = self.lookup_var(name)?;
                        match rv {
                            ResolvedVar::Local { slot, .. } => {
                                if *kind == VarKind::Var {
                                    self.emit(Op::SetLocal(slot));
                                } else {
                                    self.emit(Op::InitLocal(slot));
                                }
                            }
                            ResolvedVar::Env { hops, slot, .. } => {
                                if hops == 0 {
                                    self.emit(Op::InitEnv(slot));
                                } else {
                                    return None;
                                }
                            }
                        }
                        self.emit(Op::Pop);
                    }
                }
                Some(())
            }
            Stmt::FuncDecl(_) => {
                // Already hoisted at function/script entry.
                Some(())
            }
            Stmt::If { test, cons, alt } => {
                self.compile_expr(test)?;
                let j_false = self.emit(Op::JumpIfFalse(0));
                self.compile_stmt(cons, track_completion)?;
                if let Some(alt_s) = alt {
                    let j_end = self.emit(Op::Jump(0));
                    let alt_pc = self.code.len();
                    self.patch_jump(j_false, alt_pc);
                    self.compile_stmt(alt_s, track_completion)?;
                    let end_pc = self.code.len();
                    self.patch_jump(j_end, end_pc);
                } else {
                    let end_pc = self.code.len();
                    self.patch_jump(j_false, end_pc);
                }
                Some(())
            }
            Stmt::While { .. } | Stmt::DoWhile { .. } => {
                // Route unbounded/variable-condition loops straight to WASM + OSR.
                None
            }
            Stmt::For {
                init,
                test,
                update,
                body,
            } => {
                if !self.allow_loops
                    || !is_provably_small_for_loop(
                        init.as_deref(),
                        test.as_deref(),
                        update.as_deref(),
                        body.as_ref(),
                        &self.const_array_lens,
                    )
                {
                    return None;
                }
                let mut pushed_scope = false;
                if let Some(fi) = init {
                    match fi.as_ref() {
                        ForInit::Expr(e) => {
                            self.compile_expr(e)?;
                            self.emit(Op::Pop);
                        }
                        ForInit::Var(VarKind::Var, decls) => {
                            for d in decls {
                                let Pattern::Ident(name) = &d.pat else {
                                    return None;
                                };
                                if let Some(init_e) = &d.init {
                                    self.compile_expr_named(init_e, name)?;
                                    self.emit_set_ident(name)?;
                                    self.emit(Op::Pop);
                                }
                            }
                        }
                        ForInit::Var(kind @ (VarKind::Let | VarKind::Const), decls) => {
                            let is_const = *kind == VarKind::Const;
                            let mut fscope = FxHashMap::default();
                            for d in decls {
                                let Pattern::Ident(name) = &d.pat else {
                                    return None;
                                };
                                if name == "arguments" || fscope.contains_key(name) {
                                    return None;
                                }
                                let slot = self.alloc_local(true)?;
                                self.const_array_lens.remove(name);
                                fscope.insert(name.clone(), BindingLoc::Local { slot, is_const });
                            }
                            self.scopes.push(fscope);
                            pushed_scope = true;
                            for d in decls {
                                let Pattern::Ident(name) = &d.pat else {
                                    return None;
                                };
                                if let Some(init_e) = &d.init {
                                    self.compile_expr_named(init_e, name)?;
                                } else {
                                    self.emit(Op::Undef);
                                }
                                let Some(ResolvedVar::Local { slot, .. }) = self.lookup_var(name)
                                else {
                                    return None;
                                };
                                self.emit(Op::InitLocal(slot));
                                self.emit(Op::Pop);
                            }
                        }
                    }
                }
                let head = self.code.len();
                let j_exit = if let Some(t) = test {
                    self.compile_expr(t)?;
                    Some(self.emit(Op::JumpIfFalse(0)))
                } else {
                    None
                };
                self.loops.push(LoopCtx::default());
                self.compile_stmt(body, false)?;
                let lctx = self.loops.pop().unwrap();
                let cont = self.code.len();
                for p in lctx.continue_patches {
                    self.patch_jump(p, cont);
                }
                if let Some(u) = update {
                    self.compile_expr(u)?;
                    self.emit(Op::Pop);
                }
                self.emit(Op::Backedge(head as u32));
                let end = self.code.len();
                if let Some(j) = j_exit {
                    self.patch_jump(j, end);
                }
                for p in lctx.break_patches {
                    self.patch_jump(p, end);
                }
                if pushed_scope {
                    self.scopes.pop();
                }
                Some(())
            }
            Stmt::Break(None) => {
                let pos = self.emit(Op::Jump(0));
                self.loops.last_mut()?.break_patches.push(pos);
                Some(())
            }
            Stmt::Continue(None) => {
                let pos = self.emit(Op::Jump(0));
                self.loops.last_mut()?.continue_patches.push(pos);
                Some(())
            }
            Stmt::Return(expr_opt) => {
                if let Some(e) = expr_opt {
                    self.compile_expr(e)?;
                } else {
                    self.emit(Op::Undef);
                }
                self.emit(Op::Return);
                Some(())
            }
            _ => None,
        }
    }

    fn compile_expr(&mut self, expr: &Expr) -> Option<()> {
        if self.ast_depth >= MAX_TIER0_AST_DEPTH {
            return None;
        }
        self.ast_depth += 1;
        let res = self.compile_expr_inner(expr);
        self.ast_depth -= 1;
        res
    }

    fn compile_expr_inner(&mut self, expr: &Expr) -> Option<()> {
        match expr {
            Expr::Null => {
                self.emit(Op::Null);
                Some(())
            }
            Expr::Bool(b) => {
                self.emit(if *b { Op::True } else { Op::False });
                Some(())
            }
            Expr::Number(n) => {
                let v = JsValue::from_number(*n);
                if let Some(i) = v.as_int()
                    && let Ok(i32_v) = i32::try_from(i)
                {
                    self.emit(Op::Int(i32_v));
                } else {
                    let idx = self.mb.add_val(v)?;
                    self.emit(Op::ConstVal(idx));
                }
                Some(())
            }
            Expr::Str(s) => {
                let idx = self.mb.add_string(s.clone())?;
                self.emit(Op::ConstStr(idx));
                Some(())
            }
            Expr::This => {
                self.emit(Op::GetThis);
                Some(())
            }
            Expr::Ident(name) => {
                if name == "undefined" && self.lookup_var(name).is_none() && !self.is_direct_eval {
                    self.emit(Op::Undef);
                    return Some(());
                }
                self.emit_get_ident(name)
            }
            Expr::Array(elems) => {
                let count = u16::try_from(elems.len()).ok()?;
                for el in elems {
                    let ArrayElem::Expr(e) = el else {
                        return None;
                    };
                    self.compile_expr(e)?;
                }
                self.emit(Op::NewArray(count));
                Some(())
            }
            Expr::Object(props) => {
                if props.is_empty() {
                    self.emit(Op::NewObject);
                    return Some(());
                }
                let mut keys: Vec<SymId> = Vec::with_capacity(props.len());
                let mut key_names: Vec<String> = Vec::with_capacity(props.len());
                let mut seen: FxHashSet<SymId> = FxHashSet::default();
                let mut vals: Vec<&Expr> = Vec::with_capacity(props.len());
                for p in props {
                    let ObjProp::Prop(key, val_e) = p else {
                        return None;
                    };
                    let (sym, name_s) = match key {
                        PropKey::Ident(k) => {
                            if k == "__proto__" || is_array_index_str(k) {
                                return None;
                            }
                            (self.mb.rt.interner.intern(k), k.clone())
                        }
                        PropKey::Str(s) => {
                            let rust_s = s.to_rust_string_lossy();
                            if rust_s == "__proto__" || is_array_index_str(&rust_s) {
                                return None;
                            }
                            (self.mb.rt.interner.intern_js_string(s), rust_s)
                        }
                        _ => return None,
                    };
                    if !seen.insert(sym) {
                        return None;
                    }
                    keys.push(sym);
                    key_names.push(name_s);
                    vals.push(val_e);
                }
                let count = u16::try_from(vals.len()).ok()?;
                if count > 32 {
                    return None;
                }
                let shape_idx = self.mb.add_shape(&keys)?;
                for (e, kname) in vals.into_iter().zip(key_names.iter()) {
                    self.compile_expr_named(e, kname)?;
                }
                self.emit(Op::NewObjectShape { shape_idx, count });
                Some(())
            }
            Expr::Template { quasis, exprs } => {
                let mut parts: u16 = 0;
                let mut single_is_expr = false;
                for (i, q) in quasis.iter().enumerate() {
                    if !q.is_empty() {
                        let idx = self.mb.add_string(q.clone())?;
                        self.emit(Op::ConstStr(idx));
                        parts = parts.checked_add(1)?;
                    }
                    if let Some(e) = exprs.get(i) {
                        self.compile_expr(e)?;
                        parts = parts.checked_add(1)?;
                        if parts == 1 {
                            single_is_expr = true;
                        }
                    }
                }
                if parts == 0 {
                    let idx = self.mb.add_str_ascii("")?;
                    self.emit(Op::ConstStr(idx));
                } else if parts > 1 || single_is_expr {
                    self.emit(Op::ConcatStrings(parts));
                }
                Some(())
            }
            Expr::Unary(op, arg) => {
                match op {
                    UnaryOp::Delete => return None,
                    UnaryOp::Typeof => {
                        if let Expr::Ident(name) = arg.as_ref() {
                            if name == "arguments" {
                                return None;
                            }
                            if let Some(rv) = self.lookup_var(name) {
                                match rv {
                                    ResolvedVar::Local { slot, .. } => {
                                        self.emit(Op::GetLocal(slot));
                                    }
                                    ResolvedVar::Env { hops, slot, .. } => {
                                        self.emit(Op::GetEnv { hops, slot });
                                    }
                                }
                                self.emit(Op::Typeof);
                                return Some(());
                            }
                            let sym = self.mb.intern_sym(name)?;
                            if self.is_direct_eval {
                                self.emit(Op::EnvOrGlobalTypeof(sym));
                            } else {
                                self.emit(Op::TypeofGlobal(sym));
                            }
                            return Some(());
                        }
                        self.compile_expr(arg)?;
                        self.emit(Op::Typeof);
                    }
                    UnaryOp::Neg => {
                        self.compile_expr(arg)?;
                        self.emit(Op::Neg);
                    }
                    UnaryOp::Pos => {
                        self.compile_expr(arg)?;
                        self.emit(Op::Pos);
                    }
                    UnaryOp::Not => {
                        self.compile_expr(arg)?;
                        self.emit(Op::Not);
                    }
                    UnaryOp::BitNot => {
                        self.compile_expr(arg)?;
                        self.emit(Op::BitNot);
                    }
                    UnaryOp::Void => {
                        self.compile_expr(arg)?;
                        self.emit(Op::Void);
                    }
                }
                Some(())
            }
            Expr::Update { op, prefix, target } => {
                let inc_op = match op {
                    UpdateOp::Inc => Op::IncNum,
                    UpdateOp::Dec => Op::DecNum,
                };
                match target {
                    AssignTarget::Ident(name) => {
                        self.emit_get_ident(name)?;
                        self.emit(Op::ToNumeric);
                        if !prefix {
                            self.emit(Op::Dup);
                        }
                        self.emit(inc_op);
                        self.emit_set_ident(name)?;
                        if !prefix {
                            self.emit(Op::Pop);
                        }
                        Some(())
                    }
                    AssignTarget::Member { obj, prop } => {
                        self.compile_expr(obj)?;
                        match prop {
                            MemberProp::Named(p) => {
                                let sym = self.mb.intern_sym(p)?;
                                self.emit(Op::Dup);
                                self.emit(Op::GetProp(sym));
                                self.emit(Op::ToNumeric);
                                if *prefix {
                                    self.emit(inc_op);
                                    self.emit(Op::SetProp(sym));
                                } else {
                                    // [obj, old] -> save old in temp local? Simpler: bail on postfix member update.
                                    return None;
                                }
                                Some(())
                            }
                            _ => None,
                        }
                    }
                    AssignTarget::Pattern(_) => None,
                }
            }
            Expr::Binary(op, lhs, rhs) => {
                self.compile_expr(lhs)?;
                self.compile_expr(rhs)?;
                self.emit(binop_to_vm(*op));
                Some(())
            }
            Expr::Logical(op, lhs, rhs) => {
                self.compile_expr(lhs)?;
                let j = match op {
                    LogicOp::And => self.emit(Op::JumpIfFalseKeep(0)),
                    LogicOp::Or => self.emit(Op::JumpIfTrueKeep(0)),
                    LogicOp::Nullish => self.emit(Op::JumpIfNotNullishKeep(0)),
                };
                self.emit(Op::Pop);
                self.compile_expr(rhs)?;
                let end = self.code.len();
                self.patch_jump(j, end);
                Some(())
            }
            Expr::Conditional { test, cons, alt } => {
                self.compile_expr(test)?;
                let j_false = self.emit(Op::JumpIfFalse(0));
                self.compile_expr(cons)?;
                let j_end = self.emit(Op::Jump(0));
                let alt_pc = self.code.len();
                self.patch_jump(j_false, alt_pc);
                self.compile_expr(alt)?;
                let end = self.code.len();
                self.patch_jump(j_end, end);
                Some(())
            }
            Expr::Sequence(exprs) => {
                if exprs.is_empty() {
                    return None;
                }
                for (i, e) in exprs.iter().enumerate() {
                    self.compile_expr(e)?;
                    if i + 1 < exprs.len() {
                        self.emit(Op::Pop);
                    }
                }
                Some(())
            }
            Expr::Assign { op, left, right } => self.compile_assign(*op, left, right),
            Expr::Member {
                obj,
                prop,
                optional,
            } => {
                if *optional {
                    return None;
                }
                self.compile_expr(obj)?;
                match prop {
                    MemberProp::Named(p) => {
                        let sym = self.mb.intern_sym(p)?;
                        self.emit(Op::GetProp(sym));
                        Some(())
                    }
                    MemberProp::Computed(k) => {
                        self.compile_expr(k)?;
                        self.emit(Op::GetElem);
                        Some(())
                    }
                    MemberProp::Private(_) => None,
                }
            }
            Expr::Call {
                callee,
                args,
                optional,
            } => {
                if *optional {
                    return None;
                }
                // Direct `eval(...)` calls need caller lexical scope -> WASM compiler.
                if matches!(callee.as_ref(), Expr::Ident(n) if n == "eval") {
                    return None;
                }
                let argc = u16::try_from(args.len()).ok()?;
                if let Expr::Member {
                    obj,
                    prop,
                    optional: mem_opt,
                } = callee.as_ref()
                {
                    if *mem_opt {
                        return None;
                    }
                    // ECMA-262 13.3.6.1: evaluate receiver and property lookup
                    // BEFORE argument expressions, preserving `this = obj` for
                    // both named (`o.m()`) and computed (`o[k]()`) calls.
                    self.compile_expr(obj)?;
                    self.emit(Op::Dup);
                    match prop {
                        MemberProp::Named(prop_name) => {
                            let sym = self.mb.intern_sym(prop_name)?;
                            self.emit(Op::GetProp(sym));
                        }
                        MemberProp::Computed(key) => {
                            self.compile_expr(key)?;
                            self.emit(Op::GetElem);
                        }
                        MemberProp::Private(_) => return None,
                    }
                    for a in args {
                        let CallArg::Expr(e) = a else { return None };
                        self.compile_expr(e)?;
                    }
                    self.emit(Op::CallWithThis(argc));
                    return Some(());
                }
                self.compile_expr(callee)?;
                for a in args {
                    let CallArg::Expr(e) = a else { return None };
                    self.compile_expr(e)?;
                }
                self.emit(Op::Call(argc));
                Some(())
            }
            Expr::New { callee, args } => {
                let argc = u16::try_from(args.len()).ok()?;
                self.compile_expr(callee)?;
                for a in args {
                    let CallArg::Expr(e) = a else { return None };
                    self.compile_expr(e)?;
                }
                self.emit(Op::New(argc));
                Some(())
            }
            Expr::Function(f) | Expr::Arrow(f) => {
                // Bail on named function expressions (self-name binding edge cases).
                if !f.is_arrow && f.name.is_some() {
                    return None;
                }
                if f.lazy.is_some() {
                    let desc_idx = self.register_lazy_func(f, None)?;
                    self.emit(Op::MakeLazyClosure(desc_idx));
                } else {
                    let fidx = self.compile_nested_func(f)?;
                    self.emit(Op::MakeClosure(fidx));
                }
                Some(())
            }
            _ => None,
        }
    }

    fn compile_expr_named(&mut self, expr: &Expr, name: &str) -> Option<()> {
        self.compile_expr(expr)?;
        if is_anonymous_fn_expr(expr) {
            let sym = self.mb.intern_sym(name)?;
            self.emit(Op::SetFnName(sym));
        }
        Some(())
    }

    fn compile_assign(&mut self, op: AssignOp, left: &AssignTarget, right: &Expr) -> Option<()> {
        match left {
            AssignTarget::Ident(name) => {
                // ECMA-262 13.15.2: strict-mode assignment to an unresolvable
                // identifier must resolve the LHS reference BEFORE evaluating
                // the RHS (e.g. `undeclared = (this.undeclared = 5)` throws
                // ReferenceError). Route to the WASM compiler.
                if self.is_strict && self.lookup_var(name).is_none() {
                    return None;
                }
                match op {
                    AssignOp::Assign => {
                        self.compile_expr_named(right, name)?;
                        self.emit_set_ident(name)?;
                        Some(())
                    }
                    AssignOp::And | AssignOp::Or | AssignOp::Nullish => {
                        self.emit_get_ident(name)?;
                        let j = match op {
                            AssignOp::And => self.emit(Op::JumpIfFalseKeep(0)),
                            AssignOp::Or => self.emit(Op::JumpIfTrueKeep(0)),
                            AssignOp::Nullish => self.emit(Op::JumpIfNotNullishKeep(0)),
                            _ => unreachable!(),
                        };
                        self.emit(Op::Pop);
                        self.compile_expr_named(right, name)?;
                        self.emit_set_ident(name)?;
                        let end = self.code.len();
                        self.patch_jump(j, end);
                        Some(())
                    }
                    other => {
                        self.emit_get_ident(name)?;
                        self.compile_expr(right)?;
                        self.emit(assign_compound_op(other)?);
                        self.emit_set_ident(name)?;
                        Some(())
                    }
                }
            }
            AssignTarget::Member { obj, prop } => match prop {
                MemberProp::Named(p) => {
                    let sym = self.mb.intern_sym(p)?;
                    self.compile_expr(obj)?;
                    match op {
                        AssignOp::Assign => {
                            self.compile_expr(right)?;
                            self.emit(Op::SetProp(sym));
                        }
                        AssignOp::And | AssignOp::Or | AssignOp::Nullish => return None,
                        other => {
                            self.emit(Op::Dup);
                            self.emit(Op::GetProp(sym));
                            self.compile_expr(right)?;
                            self.emit(assign_compound_op(other)?);
                            self.emit(Op::SetProp(sym));
                        }
                    }
                    Some(())
                }
                MemberProp::Computed(k) => {
                    self.compile_expr(obj)?;
                    self.compile_expr(k)?;
                    match op {
                        AssignOp::Assign => {
                            self.compile_expr(right)?;
                            self.emit(Op::SetElem);
                        }
                        AssignOp::And | AssignOp::Or | AssignOp::Nullish => return None,
                        other => {
                            self.emit(Op::Dup2);
                            self.emit(Op::GetElem);
                            self.compile_expr(right)?;
                            self.emit(assign_compound_op(other)?);
                            self.emit(Op::SetElem);
                        }
                    }
                    Some(())
                }
                MemberProp::Private(_) => None,
            },
            AssignTarget::Pattern(_) => None,
        }
    }

    fn register_lazy_func(&mut self, f: &FuncNode, self_expr_name: Option<String>) -> Option<u16> {
        let lb = f.lazy.as_deref()?;
        if lb.arrow_uses_this {
            return None;
        }
        // A lazy child using direct `eval` can dynamically read/write any
        // enclosing local binding (not just statically named `free_idents`),
        // and a lazy arrow using `arguments` captures the enclosing function's
        // `arguments` object. Bail out to WASM whenever local bindings exist.
        if lb.has_direct_eval
            && (!self.is_script_entry || self.is_direct_eval || self.scopes.len() > 1)
        {
            return None;
        }
        if f.is_arrow && lb.uses_arguments {
            return None;
        }
        let is_constructor = !f.is_arrow && !f.is_method && !f.is_generator && !f.is_async;
        let lazy_idx = self
            .mb
            .base_lazy_idx
            .checked_add(u32::try_from(self.mb.lazy_entries.len()).ok()?)?;
        let name_s = f.name.as_deref().unwrap_or("");
        let name_sym = self.mb.rt.interner.intern(name_s);
        let name_str_idx = self.mb.add_str_ascii(name_s)?;
        let arity_usize = f
            .params
            .iter()
            .take_while(|p| !matches!(p, Pattern::Default { .. }))
            .count();
        let arity = u16::try_from(arity_usize).ok()?;
        let mut flags = CompiledFnData::FLAG_LAZY;
        if f.is_strict || self.is_strict {
            flags |= CompiledFnData::FLAG_STRICT;
        }
        if f.is_arrow {
            flags |= CompiledFnData::FLAG_ARROW;
        }
        if f.is_generator {
            flags |= CompiledFnData::FLAG_GENERATOR;
        }
        if f.is_async {
            flags |= CompiledFnData::FLAG_ASYNC;
        }
        if is_constructor {
            flags |= CompiledFnData::FLAG_CONSTRUCTOR;
        }
        if lb.has_direct_eval {
            flags |= CompiledFnData::FLAG_HAS_DIRECT_EVAL;
        }
        self.mb.lazy_entries.push(LazyFuncEntry {
            func_idx: lazy_idx,
            params_start: lb.params_start,
            body_start: lb.body_start,
            body_end: lb.body_end,
            ctx: LazyFuncContext {
                name: f.name.clone(),
                is_arrow: f.is_arrow,
                is_method: f.is_method,
                is_generator: f.is_generator,
                is_async: f.is_async,
                parent_strict: lb.parent_strict,
                is_module: lb.is_module,
                in_method: lb.in_method,
                in_derived_ctor: lb.in_derived_ctor,
                allow_new_target: lb.allow_new_target,
            },
            outer_envs: self.lazy_outer_envs(),
            module_imports: Vec::new(),
            module_ns_imports: Vec::new(),
            self_expr_name,
            is_constructor,
            in_static_class_member: false,
            compiled: None,
            bytecode: None,
        });
        let desc_idx = u16::try_from(self.mb.lazy_descs.len()).ok()?;
        self.mb.lazy_descs.push(LazyClosureDesc {
            script_id: self.mb.script_id,
            lazy_idx,
            arity,
            flags,
            name_sym,
            name_str_idx,
        });
        Some(desc_idx)
    }

    fn compile_nested_func(&mut self, f: &FuncNode) -> Option<u16> {
        let child_outer = self.child_outer_envs();
        let parent_lazy = if let Some((params_start, body_start, body_end)) = f.source_span {
            let lazy_idx = self
                .mb
                .base_lazy_idx
                .checked_add(u32::try_from(self.mb.lazy_entries.len()).ok()?)?;
            let is_constructor = !f.is_arrow && !f.is_method && !f.is_generator && !f.is_async;
            self.mb.lazy_entries.push(LazyFuncEntry {
                func_idx: lazy_idx,
                params_start,
                body_start,
                body_end,
                ctx: LazyFuncContext {
                    name: f.name.clone(),
                    is_arrow: f.is_arrow,
                    is_method: f.is_method,
                    is_generator: f.is_generator,
                    is_async: f.is_async,
                    parent_strict: self.is_strict,
                    is_module: false,
                    in_method: false,
                    in_derived_ctor: false,
                    allow_new_target: !self.is_script_entry,
                },
                outer_envs: self.lazy_outer_envs(),
                module_imports: Vec::new(),
                module_ns_imports: Vec::new(),
                self_expr_name: None,
                is_constructor,
                in_static_class_member: false,
                compiled: None,
                bytecode: None,
            });
            Some((self.mb.script_id, lazy_idx))
        } else {
            None
        };
        let fidx = u16::try_from(self.mb.funcs.len()).ok()?;
        // Reserve slot so recursive calls or index ordering stays valid.
        let placeholder_name = self.mb.rt.interner.intern("");
        self.mb.funcs.push(BytecodeFn {
            name_sym: placeholder_name,
            name_str_idx: 0,
            arity: 0,
            param_count: 0,
            num_locals: 0,
            is_strict: false,
            is_arrow: false,
            is_constructor: false,
            is_script_entry: false,
            has_own_env: false,
            env_meta_idx: 0,
            captured_params: Vec::new(),
            local_params: Vec::new(),
            local_tdz: Vec::new(),
            code: Vec::new(),
            parent_lazy: None,
            hotness: Cell::new(0),
            promotion_failed: Cell::new(false),
            feedback: std::cell::RefCell::new(crate::feedback::FunctionFeedback::default()),
        });
        let mut compiled_fn =
            compile_func_node(self.mb, f, self.is_strict, self.allow_loops, child_outer)?;
        compiled_fn.parent_lazy = parent_lazy;
        self.mb.funcs[fidx as usize] = compiled_fn;
        Some(fidx)
    }
}

#[derive(Clone, Copy)]
enum ResolvedVar {
    Local {
        slot: u16,
        is_const: bool,
    },
    Env {
        hops: u16,
        slot: u16,
        is_const: bool,
    },
}

/// Compiles a single non-lazy [`FuncNode`] into a [`BytecodeFn`].
fn compile_func_node(
    mb: &mut ModuleBuilder<'_>,
    f: &FuncNode,
    parent_strict: bool,
    allow_loops: bool,
    outer_envs: Vec<Vec<OuterEnvEntry>>,
) -> Option<BytecodeFn> {
    if f.is_generator || f.is_async || f.rest.is_some() || f.lazy.is_some() {
        return None;
    }
    // Eager scripts (`!allow_loops`) route unbounded control flow to compiled
    // WASM; self-recursive functions are the recursive equivalent of loops.
    if !allow_loops && let Some(fname) = f.name.as_deref() {
        let mut refs = FxHashSet::default();
        let mut dummy_this = false;
        collect_idents_stmts(&f.body, 0, &mut refs, &mut dummy_this)?;
        if refs.contains(fname) {
            return None;
        }
    }
    let is_strict = f.is_strict || parent_strict;
    let is_constructor = !f.is_arrow && !f.is_method;
    let mut param_names: Vec<String> = Vec::with_capacity(f.params.len());
    let mut param_set: FxHashSet<String> = FxHashSet::default();
    for p in &f.params {
        let Pattern::Ident(name) = p else {
            return None;
        };
        if name == "arguments" || !param_set.insert(name.clone()) {
            return None;
        }
        param_names.push(name.clone());
    }

    // Collect top-level bindings in function body & capture analysis from nested functions.
    let mut top_vars: Vec<(String, bool, bool)> = Vec::new(); // (name, is_const, is_tdz)
    let mut seen_top: FxHashSet<String> = param_set.clone();
    let mut hoisted_funcs: Vec<&FuncNode> = Vec::new();
    let mut nested_free: FxHashSet<String> = FxHashSet::default();
    let mut uses_this = false;
    let mut has_captured_block_let = false;

    collect_nested_free_stmts(
        &f.body,
        &mut nested_free,
        &mut uses_this,
        &mut has_captured_block_let,
    )?;
    if (f.is_arrow && uses_this) || has_captured_block_let {
        return None;
    }

    // Collect function-level `var`, top-level `let`/`const`, and `FuncDecl`.
    collect_func_top_bindings(&f.body, &mut top_vars, &mut seen_top, &mut hoisted_funcs)?;

    // Determine which params / top_vars are captured by nested functions.
    let mut own_env_meta: Vec<(SymId, bool)> = Vec::new();
    let mut own_env_entries: Vec<(String, u32, bool)> = Vec::new();
    let mut top_scope: FxHashMap<String, BindingLoc> = FxHashMap::default();
    let mut local_tdz: Vec<bool> = Vec::new();
    let mut captured_params: Vec<(u16, u16)> = Vec::new();
    let mut local_params: Vec<(u16, u16)> = Vec::new();

    for (pidx, pname) in param_names.iter().enumerate() {
        if nested_free.contains(pname) {
            let eslot = u16::try_from(own_env_meta.len()).ok()?;
            let sym = mb.rt.interner.intern(pname);
            own_env_meta.push((sym, false));
            own_env_entries.push((pname.clone(), u32::from(eslot), false));
            top_scope.insert(
                pname.clone(),
                BindingLoc::OwnEnv {
                    slot: eslot,
                    is_const: false,
                },
            );
            captured_params.push((pidx as u16, eslot));
        } else {
            let lslot = u16::try_from(local_tdz.len()).ok()?;
            local_tdz.push(false);
            top_scope.insert(
                pname.clone(),
                BindingLoc::Local {
                    slot: lslot,
                    is_const: false,
                },
            );
            local_params.push((pidx as u16, lslot));
        }
    }

    for (vname, is_const, is_tdz) in &top_vars {
        if nested_free.contains(vname) {
            let eslot = u16::try_from(own_env_meta.len()).ok()?;
            let sym = mb.rt.interner.intern(vname);
            own_env_meta.push((sym, *is_const));
            own_env_entries.push((vname.clone(), u32::from(eslot), *is_const));
            top_scope.insert(
                vname.clone(),
                BindingLoc::OwnEnv {
                    slot: eslot,
                    is_const: *is_const,
                },
            );
        } else {
            let lslot = u16::try_from(local_tdz.len()).ok()?;
            local_tdz.push(*is_tdz);
            top_scope.insert(
                vname.clone(),
                BindingLoc::Local {
                    slot: lslot,
                    is_const: *is_const,
                },
            );
        }
    }

    let has_own_env = !own_env_meta.is_empty();
    let env_meta_idx = if has_own_env {
        mb.add_env_meta(own_env_meta)?
    } else {
        0
    };

    let name_s = f.name.as_deref().unwrap_or("");
    let name_sym = mb.rt.interner.intern(name_s);
    let name_str_idx = mb.add_str_ascii(name_s)?;
    let arity = u16::try_from(param_names.len()).ok()?;

    let mut fc = FnCompiler {
        mb,
        is_strict,
        is_script_entry: false,
        is_direct_eval: false,
        allow_loops,
        has_own_env,
        outer_envs,
        scopes: vec![top_scope],
        own_env_entries,
        const_array_lens: FxHashMap::default(),
        local_tdz,
        code: Vec::new(),
        loops: Vec::new(),
        ast_depth: 0,
    };

    // Initialize hoisted non-TDZ captured `var` bindings to `undefined` in `cur_env`.
    for (vname, _, is_tdz) in &top_vars {
        if !*is_tdz && let Some(ResolvedVar::Env { hops: 0, slot, .. }) = fc.lookup_var(vname) {
            fc.emit(Op::Undef);
            fc.emit(Op::InitEnv(slot));
            fc.emit(Op::Pop);
        }
    }

    // Hoist nested `FuncDecl`s.
    for hf in hoisted_funcs {
        let fname = hf.name.as_deref()?;
        if hf.lazy.is_some() {
            let desc_idx = fc.register_lazy_func(hf, None)?;
            fc.emit(Op::MakeLazyClosure(desc_idx));
        } else {
            let fidx = fc.compile_nested_func(hf)?;
            fc.emit(Op::MakeClosure(fidx));
        }
        match fc.lookup_var(fname)? {
            ResolvedVar::Local { slot, .. } => {
                fc.emit(Op::InitLocal(slot));
            }
            ResolvedVar::Env { hops: 0, slot, .. } => {
                fc.emit(Op::InitEnv(slot));
            }
            _ => return None,
        }
        fc.emit(Op::Pop);
    }

    for stmt in &f.body {
        fc.compile_stmt(stmt, false)?;
    }
    fc.emit(Op::Undef);
    fc.emit(Op::Return);

    let num_locals = u16::try_from(fc.local_tdz.len()).ok()?;
    Some(BytecodeFn {
        name_sym,
        name_str_idx,
        arity,
        param_count: arity,
        num_locals,
        is_strict,
        is_arrow: f.is_arrow,
        is_constructor,
        is_script_entry: false,
        has_own_env,
        env_meta_idx,
        captured_params,
        local_params,
        local_tdz: fc.local_tdz,
        code: fc.code,
        parent_lazy: None,
        hotness: Cell::new(0),
        promotion_failed: Cell::new(false),
        feedback: std::cell::RefCell::new(crate::feedback::FunctionFeedback::new(arity as usize)),
    })
}

/// Attempts to compile a top-level script or direct `eval` [`Program`] into Tier-0 bytecode.
pub(crate) fn try_compile_program(
    rt: &mut Runtime,
    script_id: u32,
    prog: &Program,
    is_direct_eval: bool,
    outer_env_specs: Vec<Vec<(String, u32, bool)>>,
) -> Option<CompiledBytecode> {
    if prog.is_module {
        return None;
    }
    // Check global object is ordinary for top-level global scripts.
    if !is_direct_eval && !matches!(rt.heap.get_object(rt.global_obj).kind, ObjectKind::Ordinary) {
        return None;
    }
    // Sloppy direct eval with hoisted `var`/`FuncDecl` escapes into caller scope -> WASM.
    if is_direct_eval && !prog.strict && has_hoisted_var_or_func(&prog.body) {
        return None;
    }
    // Top-level global scripts: pre-validate `let`/`const` and `var`/`FuncDecl` conflicts.
    let mut top_lex: Vec<(String, bool)> = Vec::new();
    let mut top_vars: Vec<String> = Vec::new();
    let mut top_funcs: Vec<&FuncNode> = Vec::new();
    if !is_direct_eval {
        let mut lex_seen: FxHashSet<String> = FxHashSet::default();
        let mut var_seen: FxHashSet<String> = FxHashSet::default();
        for s in &prog.body {
            match s {
                Stmt::VarDecl {
                    kind: VarKind::Let | VarKind::Const,
                    decls,
                } => {
                    let is_const = matches!(
                        s,
                        Stmt::VarDecl {
                            kind: VarKind::Const,
                            ..
                        }
                    );
                    for d in decls {
                        let Pattern::Ident(name) = &d.pat else {
                            return None;
                        };
                        if !lex_seen.insert(name.clone()) || var_seen.contains(name) {
                            return None;
                        }
                        let sym = rt.interner.intern(name);
                        if rt.get_global_lex_entry(sym).is_some() {
                            return None;
                        }
                        if let Some(p) = rt
                            .heap
                            .get_object(rt.global_obj)
                            .lookup_prop(&rt.shapes, sym)
                            && !p.attrs.configurable()
                        {
                            return None;
                        }
                        top_lex.push((name.clone(), is_const));
                    }
                }
                Stmt::VarDecl {
                    kind: VarKind::Var,
                    decls,
                } => {
                    for d in decls {
                        let Pattern::Ident(name) = &d.pat else {
                            return None;
                        };
                        if lex_seen.contains(name) {
                            return None;
                        }
                        let sym = rt.interner.intern(name);
                        if rt.get_global_lex_entry(sym).is_some() {
                            return None;
                        }
                        if var_seen.insert(name.clone()) {
                            top_vars.push(name.clone());
                        }
                    }
                }
                Stmt::FuncDecl(f) => {
                    let fname = f.name.as_deref()?;
                    if lex_seen.contains(fname) {
                        return None;
                    }
                    let sym = rt.interner.intern(fname);
                    if rt.get_global_lex_entry(sym).is_some()
                        || rt.has_own_property(rt.global_obj, sym)
                    {
                        return None;
                    }
                    top_funcs.push(f);
                }
                _ => {
                    // Reject hoisted `var` inside nested blocks/ifs at top-level (WASM handles).
                    if has_hoisted_var_or_func(std::slice::from_ref(s)) {
                        return None;
                    }
                }
            }
        }
        // Check ECMA-262 GlobalDeclarationInstantiation restricted global
        // properties (`let undefined`, etc.): bail out so WASM throws SyntaxError.
        for (name, _) in &top_lex {
            let sym = rt.interner.intern(name);
            if rt.has_own_property(rt.global_obj, sym) {
                return None;
            }
        }
    } else {
        // Direct eval inside an arrow function (`$this` in outer_env) or sloppy
        // direct eval with hoisted `var`/`function` routes to the WASM compiler.
        if outer_env_specs
            .iter()
            .any(|layer| layer.iter().any(|(n, _, _)| n == "$this"))
        {
            return None;
        }
        if !prog.strict && has_hoisted_var_or_func(&prog.body) {
            return None;
        }
        for s in &prog.body {
            if matches!(s, Stmt::FuncDecl(_)) {
                return None;
            }
        }
    }

    // Run capture analysis on the entry body so closures capturing block-scoped
    // `let`/`const` (or direct-eval top-level `let`/`const`/strict `var`) route
    // to the WASM compiler instead of reading VM locals as globals.
    let mut entry_nested_free: FxHashSet<String> = FxHashSet::default();
    let mut entry_uses_this = false;
    let mut entry_has_captured_block_let = false;
    collect_nested_free_stmts(
        &prog.body,
        &mut entry_nested_free,
        &mut entry_uses_this,
        &mut entry_has_captured_block_let,
    )?;
    if entry_has_captured_block_let {
        return None;
    }

    let mut mb = ModuleBuilder::new(rt, script_id);
    let entry_name_sym = mb.rt.interner.intern("");
    let entry_name_str_idx = mb.add_str_ascii("")?;
    // Reserve func 0 for the script/eval entry.
    mb.funcs.push(BytecodeFn {
        name_sym: entry_name_sym,
        name_str_idx: entry_name_str_idx,
        arity: 0,
        param_count: 0,
        num_locals: 0,
        is_strict: prog.strict,
        is_arrow: false,
        is_constructor: false,
        is_script_entry: true,
        has_own_env: false,
        env_meta_idx: 0,
        captured_params: Vec::new(),
        local_params: Vec::new(),
        local_tdz: Vec::new(),
        code: Vec::new(),
        parent_lazy: None,
        hotness: Cell::new(0),
        promotion_failed: Cell::new(false),
        feedback: std::cell::RefCell::new(crate::feedback::FunctionFeedback::default()),
    });

    let outer_envs: Vec<Vec<OuterEnvEntry>> = outer_env_specs
        .into_iter()
        .map(|f| {
            f.into_iter()
                .map(|(name, slot, is_const)| OuterEnvEntry {
                    name,
                    slot: slot as u16,
                    is_const,
                })
                .collect()
        })
        .collect();

    // For direct eval with `let`/`const`, bind them in local scope (strict eval lexical scope).
    let mut entry_scope: FxHashMap<String, BindingLoc> = FxHashMap::default();
    // Local 0 is always `r_completion` (initialized to `undefined`).
    let mut local_tdz = vec![false];
    if is_direct_eval {
        for s in &prog.body {
            if let Stmt::VarDecl { kind, decls } = s {
                let is_const = *kind == VarKind::Const;
                let is_tdz = *kind != VarKind::Var;
                for d in decls {
                    let Pattern::Ident(name) = &d.pat else {
                        return None;
                    };
                    if name == "arguments"
                        || entry_scope.contains_key(name)
                        || entry_nested_free.contains(name)
                    {
                        return None;
                    }
                    let slot = u16::try_from(local_tdz.len()).ok()?;
                    local_tdz.push(is_tdz);
                    entry_scope.insert(name.clone(), BindingLoc::Local { slot, is_const });
                }
            }
        }
    }

    let mut fc = FnCompiler {
        mb: &mut mb,
        is_strict: prog.strict,
        is_script_entry: true,
        is_direct_eval,
        allow_loops: false,
        has_own_env: false,
        outer_envs,
        scopes: vec![entry_scope],
        own_env_entries: Vec::new(),
        const_array_lens: FxHashMap::default(),
        local_tdz,
        code: Vec::new(),
        loops: Vec::new(),
        ast_depth: 0,
    };

    // Hoist top-level global `let`/`const` into TDZ (`V_EMPTY`) first.
    for (name, is_const) in &top_lex {
        let sym = fc.mb.intern_sym(name)?;
        fc.emit(Op::DeclareGlobalLex {
            sym,
            is_const: *is_const,
        });
    }
    for vname in &top_vars {
        let sym = fc.mb.intern_sym(vname)?;
        fc.emit(Op::DeclareGlobalVar {
            sym,
            configurable: true,
        });
    }
    for hf in top_funcs {
        let fname = hf.name.as_deref()?;
        let sym = fc.mb.intern_sym(fname)?;
        fc.emit(Op::DeclareGlobalVar {
            sym,
            configurable: true,
        });
        if hf.lazy.is_some() {
            let desc_idx = fc.register_lazy_func(hf, None)?;
            fc.emit(Op::MakeLazyClosure(desc_idx));
        } else {
            let fidx = fc.compile_nested_func(hf)?;
            fc.emit(Op::MakeClosure(fidx));
        }
        fc.emit(Op::SetGlobal(sym));
        fc.emit(Op::Pop);
    }

    for stmt in &prog.body {
        fc.compile_stmt(stmt, true)?;
    }
    fc.emit(Op::GetLocal(0));
    fc.emit(Op::Return);

    let num_locals = u16::try_from(fc.local_tdz.len()).ok()?;
    let local_tdz = fc.local_tdz;
    let code = fc.code;
    mb.funcs[0].num_locals = num_locals;
    mb.funcs[0].local_tdz = local_tdz;
    mb.funcs[0].code = code;

    Some(mb.finish())
}

/// Attempts to compile a single lazily-parsed [`FuncNode`] into a Tier-0 [`BytecodeModule`].
pub(crate) fn try_compile_lazy_func(
    rt: &mut Runtime,
    parent_script_id: u32,
    base_lazy_idx: u32,
    f: &FuncNode,
    outer_env_specs: Vec<Vec<(String, u32, bool)>>,
    parent_strict: bool,
) -> Option<CompiledBytecode> {
    let mut mb = ModuleBuilder::new_with_lazy_base(rt, parent_script_id, base_lazy_idx);
    let outer_envs: Vec<Vec<OuterEnvEntry>> = outer_env_specs
        .into_iter()
        .map(|fr| {
            fr.into_iter()
                .map(|(name, slot, is_const)| OuterEnvEntry {
                    name,
                    slot: slot as u16,
                    is_const,
                })
                .collect()
        })
        .collect();
    let placeholder_name = mb.rt.interner.intern("");
    mb.funcs.push(BytecodeFn {
        name_sym: placeholder_name,
        name_str_idx: 0,
        arity: 0,
        param_count: 0,
        num_locals: 0,
        is_strict: false,
        is_arrow: false,
        is_constructor: false,
        is_script_entry: false,
        has_own_env: false,
        env_meta_idx: 0,
        captured_params: Vec::new(),
        local_params: Vec::new(),
        local_tdz: Vec::new(),
        code: Vec::new(),
        parent_lazy: None,
        hotness: Cell::new(0),
        promotion_failed: Cell::new(false),
        feedback: std::cell::RefCell::new(crate::feedback::FunctionFeedback::default()),
    });
    let compiled = compile_func_node(&mut mb, f, parent_strict, true, outer_envs)?;
    mb.funcs[0] = compiled;
    if !mb.lazy_descs.is_empty() {
        return None;
    }
    Some(mb.finish())
}
