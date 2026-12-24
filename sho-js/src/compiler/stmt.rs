//! Synchronous statement lowering to structured WebAssembly control flow.

use crate::ast::{
    BinOp, ExportDefaultKind, Expr, ForEachLeft, ForInit, Pattern, Stmt, SwitchCase, VarDeclarator,
    VarKind,
};
use crate::error::{CompileError, CompileResult};
use crate::fxhash::FxHashSet as HashSet;

use super::capture::{
    collect_block_lex_names, collect_captures_in_stmt, collect_pattern_names,
    stmts_have_direct_eval,
};
use super::{
    ABRUPT_NORMAL, ABRUPT_RETURN, ABRUPT_THROW, CtrlTarget, EnvVarInfo, FuncCompileFlags,
    FuncCompiler, ModuleCompiler, P_ENV, P_RT, VarStorage,
};
use crate::wasm_emit::FuncBody;

impl<'a> ModuleCompiler<'a> {
    pub(super) fn compile_module_entry(
        &mut self,
        fn_idx: u32,
        stmts: &[Stmt],
        outer_envs: &[Vec<EnvVarInfo>],
        is_async: bool,
    ) -> CompileResult<FuncBody> {
        let mut captured_names = HashSet::default();
        let mut arrow_uses_this = false;
        for s in stmts {
            collect_captures_in_stmt(s, false, &mut captured_names, &mut arrow_uses_this);
        }
        let has_direct_eval = stmts_have_direct_eval(stmts);
        let mut fc = FuncCompiler::new(
            self,
            fn_idx,
            FuncCompileFlags {
                is_strict: true,
                is_async,
                is_async_module: is_async,
                has_direct_eval,
                ..FuncCompileFlags::default()
            },
            captured_names,
            outer_envs.to_vec(),
        );
        fc.ret_tmp_slot = fc.alloc_slot();
        if is_async {
            fc.compile_async_module_body(stmts)?;
            return fc.finish();
        }
        fc.body.local_get(P_ENV);
        fc.body.local_set(fc.l_cur_env);
        fc.body.i32_const(ABRUPT_NORMAL);
        fc.body.local_set(fc.l_abrupt);
        fc.body.block_void();
        fc.wasm_depth += 1;
        fc.targets.push(CtrlTarget::FuncExit {
            wasm_depth: fc.wasm_depth,
        });
        for s in stmts {
            fc.compile_stmt(s)?;
        }
        fc.body.end();
        fc.wasm_depth -= 1;
        fc.targets.pop();
        fc.body.local_get(P_RT);
        fc.body.local_get(fc.l_frame_base);
        fc.body.i32_store(2, 0);
        fc.body.local_get(fc.l_abrupt);
        fc.body.i32_const(ABRUPT_THROW);
        fc.body.i32_eq();
        fc.finish()
    }
}

impl<'a, 'b> FuncCompiler<'a, 'b> {
    // -----------------------------------------------------------------------
    // Statement Compilation
    // -----------------------------------------------------------------------

    pub(super) fn compile_stmt(&mut self, stmt: &Stmt) -> CompileResult<()> {
        let mark = self.save_temps();
        let res = self.compile_stmt_inner(stmt);
        self.restore_temps(mark);
        res
    }

    pub(super) fn compile_stmt_inner(&mut self, stmt: &Stmt) -> CompileResult<()> {
        if self.is_suspendable() {
            return self.compile_gen_stmt_inner(stmt);
        }
        match stmt {
            Stmt::Empty => Ok(()),
            Stmt::FuncDecl(_) => {
                // Already hoisted in function/block prologue!
                Ok(())
            }
            Stmt::Expr(expr) => {
                if self.is_script || self.is_direct_eval {
                    let dst = self.alloc_slot();
                    self.compile_expr(expr, dst)?;
                    self.emit_copy_rel_to_ret(dst);
                } else {
                    self.compile_expr_discard(expr)?;
                }
                Ok(())
            }
            Stmt::Block(stmts) => self.compile_block_stmts(stmts),
            Stmt::VarDecl { kind, decls } => self.compile_var_decl(*kind, decls),
            Stmt::If { test, cons, alt } => {
                if matches!(alt.as_deref(), Some(Stmt::If { .. })) {
                    self.body.block_void();
                    self.wasm_depth += 1;
                    let done_depth = self.wasm_depth;
                    let mut cur_test = test;
                    let mut cur_cons = cons;
                    let mut cur_alt = alt;
                    loop {
                        self.compile_cond_i32(cur_test)?;
                        self.body.if_void();
                        self.wasm_depth += 1;
                        self.compile_stmt(cur_cons)?;
                        self.body.br(self.wasm_depth - done_depth);
                        self.body.end();
                        self.wasm_depth -= 1;
                        match cur_alt.as_deref() {
                            Some(Stmt::If {
                                test: nt,
                                cons: nc,
                                alt: na,
                            }) => {
                                cur_test = nt;
                                cur_cons = nc;
                                cur_alt = na;
                            }
                            Some(final_alt) => {
                                self.compile_stmt(final_alt)?;
                                break;
                            }
                            None => break,
                        }
                    }
                    self.body.end();
                    self.wasm_depth -= 1;
                } else {
                    self.compile_cond_i32(test)?;
                    self.body.if_void();
                    self.wasm_depth += 1;
                    self.compile_stmt(cons)?;
                    if let Some(alt_stmt) = alt {
                        self.body.else_op();
                        self.compile_stmt(alt_stmt)?;
                    }
                    self.body.end();
                    self.wasm_depth -= 1;
                }
                Ok(())
            }
            Stmt::While { test, body } => {
                let label = self.pending_label.take();
                let break_id = self.fresh_jump_id();
                let continue_id = self.fresh_jump_id();
                let saved_env = self.add_i32_local();
                self.body.local_get(self.l_cur_env);
                self.body.local_set(saved_env);
                let loop_tick = self.emit_loop_tick_init();

                let cse_mark = self.enter_loop_prop_cse(Some(test), None, body);
                self.body.block_void(); // break target
                self.wasm_depth += 1;
                let break_depth = self.wasm_depth;

                self.body.loop_void(); // loop header
                self.wasm_depth += 1;
                let loop_depth = self.wasm_depth;

                self.compile_cond_i32(test)?;
                self.body.i32_eqz();
                self.body.br_if(self.wasm_depth - break_depth);

                self.body.block_void(); // continue target
                self.wasm_depth += 1;
                let continue_depth = self.wasm_depth;
                self.targets.push(CtrlTarget::Loop {
                    label,
                    break_depth,
                    continue_depth,
                    break_id,
                    continue_id,
                });

                self.compile_stmt(body)?;

                self.targets.pop();
                self.body.end(); // continue block
                self.wasm_depth -= 1;

                self.body.local_get(saved_env);
                self.body.local_set(self.l_cur_env);

                self.emit_loop_tick_check(loop_tick);
                self.body.br(self.wasm_depth - loop_depth);
                self.body.end(); // loop
                self.wasm_depth -= 1;
                self.body.end(); // break block
                self.wasm_depth -= 1;
                self.exit_prop_cse(cse_mark);

                self.body.local_get(saved_env);
                self.body.local_set(self.l_cur_env);
                Ok(())
            }
            Stmt::DoWhile { body, test } => {
                let label = self.pending_label.take();
                let break_id = self.fresh_jump_id();
                let continue_id = self.fresh_jump_id();
                let saved_env = self.add_i32_local();
                self.body.local_get(self.l_cur_env);
                self.body.local_set(saved_env);
                let loop_tick = self.emit_loop_tick_init();

                let cse_mark = self.enter_loop_prop_cse(Some(test), None, body);
                self.body.block_void();
                self.wasm_depth += 1;
                let break_depth = self.wasm_depth;

                self.body.loop_void();
                self.wasm_depth += 1;
                let loop_depth = self.wasm_depth;

                self.body.block_void();
                self.wasm_depth += 1;
                let continue_depth = self.wasm_depth;
                self.targets.push(CtrlTarget::Loop {
                    label,
                    break_depth,
                    continue_depth,
                    break_id,
                    continue_id,
                });

                self.compile_stmt(body)?;

                self.targets.pop();
                self.body.end();
                self.wasm_depth -= 1;

                self.body.local_get(saved_env);
                self.body.local_set(self.l_cur_env);

                self.emit_loop_tick_check(loop_tick);
                self.compile_cond_i32(test)?;
                self.body.br_if(self.wasm_depth - loop_depth);

                self.body.end();
                self.wasm_depth -= 1;
                self.body.end();
                self.wasm_depth -= 1;
                self.exit_prop_cse(cse_mark);

                self.body.local_get(saved_env);
                self.body.local_set(self.l_cur_env);
                Ok(())
            }
            Stmt::For {
                init,
                test,
                update,
                body,
            } => self.compile_for(init.as_deref(), test.as_deref(), update.as_deref(), body),
            Stmt::ForIn { left, right, body } => self.compile_for_in(left, right, body),
            Stmt::ForOf {
                left,
                right,
                body,
                is_await,
            } => {
                if *is_await {
                    return Err(CompileError::syntax(
                        "for await...of is only valid in async functions".to_owned(),
                    ));
                }
                self.compile_for_of(left, right, body)
            }
            Stmt::Switch { disc, cases } => self.compile_switch(disc, cases),
            Stmt::Labeled { label, body } => {
                if matches!(
                    body.as_ref(),
                    Stmt::While { .. }
                        | Stmt::DoWhile { .. }
                        | Stmt::For { .. }
                        | Stmt::ForIn { .. }
                        | Stmt::ForOf { .. }
                        | Stmt::Switch { .. }
                ) {
                    self.pending_label = Some(label.clone());
                    let res = self.compile_stmt(body);
                    self.pending_label = None;
                    res
                } else {
                    let break_id = self.fresh_jump_id();
                    let saved_env = self.add_i32_local();
                    self.body.local_get(self.l_cur_env);
                    self.body.local_set(saved_env);
                    self.body.block_void();
                    self.wasm_depth += 1;
                    let break_depth = self.wasm_depth;
                    self.targets.push(CtrlTarget::LabeledBlock {
                        label: label.clone(),
                        break_depth,
                        break_id,
                    });
                    let res = self.compile_stmt(body);
                    self.targets.pop();
                    self.body.end();
                    self.wasm_depth -= 1;
                    self.body.local_get(saved_env);
                    self.body.local_set(self.l_cur_env);
                    res
                }
            }
            Stmt::Break(label) => self.compile_break_continue(label.as_deref(), true),
            Stmt::Continue(label) => self.compile_break_continue(label.as_deref(), false),
            Stmt::Return(arg) => {
                if self.is_fast_reg {
                    if let Some(expr) = arg {
                        self.compile_expr_i64(expr)?;
                        self.body.local_set(self.l_ret_val);
                    } else {
                        self.body.i64_const(super::V_UNDEFINED as i64);
                        self.body.local_set(self.l_ret_val);
                    }
                    if self.has_try {
                        self.body.local_get(self.l_faddr);
                        self.body.local_get(self.l_ret_val);
                        self.body.i64_store(3, self.ret_tmp_slot * 8);
                    }
                } else if let Some(expr) = arg {
                    let tmp = self.alloc_slot();
                    self.compile_expr(expr, tmp)?;
                    self.emit_copy_rel_to_rel(tmp, self.ret_tmp_slot);
                } else {
                    self.emit_store_undefined(self.ret_tmp_slot);
                }
                self.body.i32_const(ABRUPT_RETURN);
                self.body.local_set(self.l_abrupt);
                let target = self.nearest_unwind_depth();
                self.body.br(self.wasm_depth - target);
                Ok(())
            }
            Stmt::Throw(expr) => {
                let tmp = self.alloc_slot();
                self.compile_expr(expr, tmp)?;
                let f = self.mc.import_rt(crate::rt_abi::RtFn::Throw);
                self.body.local_get(P_RT);
                self.emit_abs_slot(tmp);
                self.body.call(f);
                self.emit_check_throw();
                Ok(())
            }
            Stmt::Try {
                body,
                catch,
                finally,
            } => self.compile_try(body, catch.as_ref(), finally.as_deref()),
            Stmt::ClassDecl(class) => {
                let tmp = self.alloc_slot();
                self.compile_class(class, tmp)?;
                if let Some(name) = &class.name {
                    self.emit_var_init(name, tmp)?;
                }
                Ok(())
            }
            Stmt::ImportDecl { .. } | Stmt::ExportAll { .. } => Ok(()),
            Stmt::ExportNamed { decl, .. } => {
                if let Some(d) = decl {
                    self.compile_stmt(d)?;
                }
                Ok(())
            }
            Stmt::ExportDefault(kind) => match kind.as_ref() {
                ExportDefaultKind::Func(f) => {
                    if f.name.is_some() {
                        // Already hoisted in `compile_module_init_funcs`!
                        Ok(())
                    } else {
                        let tmp = self.alloc_slot();
                        let env_snap = self.all_envs_snapshot();
                        let child = self.mc.compile_nested_function(f, &env_snap, true, false)?;
                        let f_mk = self.mc.import_rt(crate::rt_abi::RtFn::MakeClosure);
                        self.body.local_get(P_RT);
                        self.body.i32_const(self.mc.script_id as i32);
                        self.body.i32_const(child as i32);
                        self.emit_closure_env_for(child);
                        self.emit_abs_slot(tmp);
                        self.body.call(f_mk);
                        self.emit_var_init("*default*", tmp)
                    }
                }
                ExportDefaultKind::Class(c) => {
                    let tmp = self.alloc_slot();
                    self.compile_class(c, tmp)?;
                    let target = c.name.as_deref().unwrap_or("*default*");
                    self.emit_var_init(target, tmp)
                }
                ExportDefaultKind::Expr(e) => {
                    let tmp = self.alloc_slot();
                    self.compile_expr(e, tmp)?;
                    self.emit_var_init("*default*", tmp)
                }
            },
        }
    }

    pub(super) fn compile_block_stmts(&mut self, stmts: &[Stmt]) -> CompileResult<()> {
        let lex = collect_block_lex_names(stmts);
        let mut lex_seen = HashSet::default();
        let mut env_vars = Vec::new();
        for (n, is_const, _, _) in &lex {
            if !lex_seen.insert(n.clone()) {
                return Err(CompileError::syntax(format!(
                    "Identifier '{n}' has already been declared"
                )));
            }
            if self.needs_env_capture(n) {
                env_vars.push((n.clone(), *is_const));
            }
        }
        self.push_scope(env_vars);

        for (n, is_const, is_fn, decl_id_opt) in &lex {
            if self.scopes.last().unwrap().vars.contains_key(n) {
                continue;
            }
            let storage = self.alloc_local_var_for_decl(*is_const, !*is_fn, *decl_id_opt);
            self.declare_in_current_scope(n.clone(), storage);
        }

        // Hoist block-level function declarations inside the block scope.
        for s in stmts {
            if let Stmt::FuncDecl(f) = s
                && let Some(name) = &f.name
            {
                let env_snap = self.all_envs_snapshot();
                let child_idx = self.mc.compile_nested_function(f, &env_snap, true, false)?;
                let tmp = self.alloc_slot();
                let f_mk = self.mc.import_rt(crate::rt_abi::RtFn::MakeClosure);
                self.body.local_get(P_RT);
                self.body.i32_const(self.mc.script_id as i32);
                self.body.i32_const(child_idx as i32);
                self.emit_closure_env_for(child_idx);
                self.emit_abs_slot(tmp);
                self.body.call(f_mk);
                self.emit_var_init(name, tmp)?;
            }
        }

        let cse_mark = self.enter_block_prop_cse(stmts);
        let res = (|| -> CompileResult<()> {
            for s in stmts {
                self.compile_stmt(s)?;
            }
            Ok(())
        })();
        self.exit_prop_cse(cse_mark);
        self.pop_scope();
        res
    }

    pub(super) fn compile_var_decl(
        &mut self,
        kind: VarKind,
        decls: &[VarDeclarator],
    ) -> CompileResult<()> {
        for d in decls {
            if let Some(init) = &d.init {
                if let Pattern::Ident(name) = &d.pat
                    && !super::capture::is_anonymous_fn_def(init)
                    && let Some(storage) = self.resolve_var(name)
                {
                    match storage {
                        VarStorage::Local {
                            slot,
                            wasm_local: Some(loc),
                            ..
                        } => {
                            self.compile_expr_i64(init)?;
                            self.emit_write_local_from_stack(slot, Some(loc));
                            continue;
                        }
                        VarStorage::UnboxedInt { wasm_local, .. } => {
                            self.compile_expr_int64(init)?;
                            self.body.local_set(wasm_local);
                            continue;
                        }
                        VarStorage::UnboxedF64 { wasm_local, .. } => {
                            self.compile_expr_f64(init)?;
                            self.body.local_set(wasm_local);
                            continue;
                        }
                        _ => {}
                    }
                }
                let mark = self.save_temps();
                let tmp = self.alloc_slot();
                let prev_fn_idx = self.mc.funcs.len();
                if let Pattern::Ident(name) = &d.pat {
                    self.compile_expr_named(init, tmp, name)?;
                } else {
                    self.compile_expr(init, tmp)?;
                }
                self.compile_pattern_bind(&d.pat, tmp, true)?;
                if kind == VarKind::Const
                    && !self.is_script
                    && !self.has_direct_eval
                    && !self.is_direct_eval
                    && !self.is_suspendable()
                    && self.scopes.last().is_some_and(|s| !s.is_switch_scope)
                    && let Pattern::Ident(name) = &d.pat
                    && matches!(init, Expr::Arrow(_) | Expr::Function(_))
                    && let Some((fast_wasm_fn_idx, param_count)) =
                        self.mc.fast_wasm_fns.get(prev_fn_idx).copied().flatten()
                {
                    let env_depth = self.outer_envs.len() + self.local_envs.len();
                    if let Some(scope) = self.scopes.last_mut() {
                        scope.direct_fns.insert(
                            name.clone(),
                            super::DirectFnInfo {
                                fast_wasm_fn_idx,
                                param_count,
                                env_depth,
                            },
                        );
                    }
                }
                self.restore_temps(mark);
            } else if kind == VarKind::Let {
                let mark = self.save_temps();
                let tmp = self.alloc_slot();
                self.emit_store_undefined(tmp);
                self.compile_pattern_bind(&d.pat, tmp, true)?;
                self.restore_temps(mark);
            }
        }
        Ok(())
    }

    /// Allocates and initializes a per-loop register countdown local for
    /// cooperative `--fuel` and `worker.terminate()` interruption checks.
    fn emit_loop_tick_init(&mut self) -> u32 {
        let tick = self.add_i32_local();
        self.body.i32_const(4096);
        self.body.local_set(tick);
        tick
    }

    /// Decrements `tick_local` and calls `RtFn::LoopCheck` once every 4096
    /// loop iterations (register-only fast path on the other 4095 iterations).
    fn emit_loop_tick_check(&mut self, tick_local: u32) {
        self.body.local_get(tick_local);
        self.body.i32_const(1);
        self.body.i32_sub();
        self.body.local_tee(tick_local);
        self.body.i32_eqz();
        self.body.if_void();
        self.wasm_depth += 1;
        self.body.i32_const(4096);
        self.body.local_set(tick_local);
        let f_check = self.mc.import_rt(crate::rt_abi::RtFn::LoopCheck);
        self.body.local_get(P_RT);
        self.body.call(f_check);
        self.emit_check_throw();
        self.body.end();
        self.wasm_depth -= 1;
    }

    pub(super) fn compile_for(
        &mut self,
        init: Option<&ForInit>,
        test: Option<&Expr>,
        update: Option<&Expr>,
        body: &Stmt,
    ) -> CompileResult<()> {
        let label = self.pending_label.take();
        let break_id = self.fresh_jump_id();
        let continue_id = self.fresh_jump_id();

        let mut env_root_for_clone = None;
        let has_lex_init = matches!(init, Some(ForInit::Var(VarKind::Let | VarKind::Const, _)));
        if let Some(ForInit::Var(kind @ (VarKind::Let | VarKind::Const), decls)) = init {
            let mut names = Vec::new();
            for d in decls {
                collect_pattern_names(&d.pat, &mut names);
            }
            let mut env_vars = Vec::new();
            for n in &names {
                if self.needs_env_capture(n) {
                    env_vars.push((n.clone(), *kind == VarKind::Const));
                }
            }
            if let Some((_, root_slot)) = self.push_scope(env_vars) {
                env_root_for_clone = Some(root_slot);
            }
            for d in decls {
                if let Pattern::Ident(n) = &d.pat {
                    if !self.scopes.last().unwrap().vars.contains_key(n) {
                        let storage = self.alloc_local_var_for_decl(
                            *kind == VarKind::Const,
                            true,
                            Some(super::num_analysis::decl_id(d)),
                        );
                        self.declare_in_current_scope(n.clone(), storage);
                    }
                } else {
                    let mut pnames = Vec::new();
                    collect_pattern_names(&d.pat, &mut pnames);
                    for n in pnames {
                        if !self.scopes.last().unwrap().vars.contains_key(&n) {
                            let storage = self.alloc_local_var(*kind == VarKind::Const, true);
                            self.declare_in_current_scope(n, storage);
                        }
                    }
                }
            }
            self.compile_var_decl(*kind, decls)?;
        } else if let Some(ForInit::Var(VarKind::Var, decls)) = init {
            self.compile_var_decl(VarKind::Var, decls)?;
        } else if let Some(ForInit::Expr(e)) = init {
            self.compile_expr_discard(e)?;
        }

        let saved_loop_env = self.add_i32_local();
        self.body.local_get(self.l_cur_env);
        self.body.local_set(saved_loop_env);
        let loop_tick = self.emit_loop_tick_init();

        let cse_mark = self.enter_loop_prop_cse(test, update, body);
        self.body.block_void();
        self.wasm_depth += 1;
        let break_depth = self.wasm_depth;

        self.body.loop_void();
        self.wasm_depth += 1;
        let loop_depth = self.wasm_depth;

        // Snapshot iteration env (may have been cloned on prior iteration) so
        // `continue` past inner block scopes restores the exact iteration env!
        let iter_env = self.add_i32_local();
        self.body.local_get(self.l_cur_env);
        self.body.local_set(iter_env);

        if let Some(t) = test {
            self.compile_cond_i32(t)?;
            self.body.i32_eqz();
            self.body.br_if(self.wasm_depth - break_depth);
        }

        self.body.block_void();
        self.wasm_depth += 1;
        let continue_depth = self.wasm_depth;
        self.targets.push(CtrlTarget::Loop {
            label,
            break_depth,
            continue_depth,
            break_id,
            continue_id,
        });

        self.compile_stmt(body)?;

        self.targets.pop();
        self.body.end();
        self.wasm_depth -= 1;

        self.body.local_get(iter_env);
        self.body.local_set(self.l_cur_env);

        // Per-iteration env clone BEFORE update so closures captured during this
        // iteration keep this iteration's binding values (ES6 14.7.4.3).
        if let Some(root_slot) = env_root_for_clone {
            let f_clone = self.mc.import_rt(crate::rt_abi::RtFn::EnvClone);
            self.body.local_get(P_RT);
            self.body.local_get(self.l_cur_env);
            self.emit_abs_slot(root_slot);
            self.body.call(f_clone);
            self.body.local_set(self.l_cur_env);
        }

        if let Some(u) = update {
            self.compile_expr_discard(u)?;
        }

        self.emit_loop_tick_check(loop_tick);
        self.body.br(self.wasm_depth - loop_depth);
        self.body.end();
        self.wasm_depth -= 1;
        self.body.end();
        self.wasm_depth -= 1;
        self.exit_prop_cse(cse_mark);

        self.body.local_get(saved_loop_env);
        self.body.local_set(self.l_cur_env);

        if has_lex_init {
            self.pop_scope();
        }
        Ok(())
    }

    pub(super) fn compile_for_in(
        &mut self,
        left: &ForEachLeft,
        right: &Expr,
        body: &Stmt,
    ) -> CompileResult<()> {
        let label = self.pending_label.take();
        let break_id = self.fresh_jump_id();
        let continue_id = self.fresh_jump_id();

        let rhs_slot = self.alloc_slot();
        let arr_slot = self.alloc_slot();
        let item_slot = self.alloc_slot();
        self.compile_expr(right, rhs_slot)?;

        let f_iter = self.mc.import_rt(crate::rt_abi::RtFn::ForInKeys);
        self.body.local_get(P_RT);
        self.emit_abs_slot(rhs_slot);
        self.emit_abs_slot(arr_slot);
        self.body.call(f_iter);
        self.emit_check_throw();

        let l_len = self.add_i32_local();
        let l_idx = self.add_i32_local();
        let f_len = self.mc.import_rt(crate::rt_abi::RtFn::ArrayLen);
        self.body.local_get(P_RT);
        self.emit_abs_slot(arr_slot);
        self.body.call(f_len);
        self.body.local_set(l_len);
        self.body.i32_const(0);
        self.body.local_set(l_idx);

        let saved_outer_env = self.add_i32_local();
        self.body.local_get(self.l_cur_env);
        self.body.local_set(saved_outer_env);
        let loop_tick = self.emit_loop_tick_init();

        self.body.block_void();
        self.wasm_depth += 1;
        let break_depth = self.wasm_depth;

        self.body.loop_void();
        self.wasm_depth += 1;
        let loop_depth = self.wasm_depth;

        // if (idx >= len) break;
        self.body.local_get(l_idx);
        self.body.local_get(l_len);
        self.body.i32_lt_u();
        self.body.i32_eqz();
        self.body.br_if(self.wasm_depth - break_depth);

        let f_get = self.mc.import_rt(crate::rt_abi::RtFn::ArrayGetUnchecked);
        self.body.local_get(P_RT);
        self.emit_abs_slot(arr_slot);
        self.body.local_get(l_idx);
        self.emit_abs_slot(item_slot);
        self.body.call(f_get);

        // Fresh lexical scope per iteration for `for (let/const x of/in ...)`!
        let has_lex = matches!(left, ForEachLeft::Var(VarKind::Let | VarKind::Const, _));
        if let ForEachLeft::Var(kind @ (VarKind::Let | VarKind::Const), pat) = left {
            let mut names = Vec::new();
            collect_pattern_names(pat, &mut names);
            let mut env_vars = Vec::new();
            for n in &names {
                if self.needs_env_capture(n) {
                    env_vars.push((n.clone(), *kind == VarKind::Const));
                }
            }
            self.push_scope(env_vars);
            for n in names {
                if !self.scopes.last().unwrap().vars.contains_key(&n) {
                    let storage = self.alloc_local_var(*kind == VarKind::Const, true);
                    self.declare_in_current_scope(n, storage);
                }
            }
            self.compile_pattern_bind(pat, item_slot, true)?;
        } else if let ForEachLeft::Var(VarKind::Var, pat) = left {
            self.compile_pattern_bind(pat, item_slot, false)?;
        } else if let ForEachLeft::Target(target) = left {
            self.compile_assign_target_store(target, item_slot)?;
        }

        self.body.block_void();
        self.wasm_depth += 1;
        let continue_depth = self.wasm_depth;
        self.targets.push(CtrlTarget::Loop {
            label,
            break_depth,
            continue_depth,
            break_id,
            continue_id,
        });

        self.compile_stmt(body)?;

        self.targets.pop();
        self.body.end();
        self.wasm_depth -= 1;

        if has_lex {
            self.pop_scope();
        }
        self.body.local_get(saved_outer_env);
        self.body.local_set(self.l_cur_env);

        self.body.local_get(l_idx);
        self.body.i32_const(1);
        self.body.i32_add();
        self.body.local_set(l_idx);
        self.emit_loop_tick_check(loop_tick);
        self.body.br(self.wasm_depth - loop_depth);

        self.body.end();
        self.wasm_depth -= 1;
        self.body.end();
        self.wasm_depth -= 1;

        // Restore outer env even when `break` exited past an iteration or inner block `JsEnv`!
        self.body.local_get(saved_outer_env);
        self.body.local_set(self.l_cur_env);
        Ok(())
    }

    pub(super) fn compile_for_of(
        &mut self,
        left: &ForEachLeft,
        right: &Expr,
        body: &Stmt,
    ) -> CompileResult<()> {
        let label = self.pending_label.take();
        let break_id = self.fresh_jump_id();
        let continue_id = self.fresh_jump_id();

        let rhs_slot = self.alloc_slot();
        let iter_slot = self.alloc_slot();
        let next_slot = self.alloc_slot();
        let item_slot = self.alloc_slot();
        self.compile_expr(right, rhs_slot)?;

        let f_open = self.mc.import_rt(crate::rt_abi::RtFn::IterOpen);
        self.body.local_get(P_RT);
        self.emit_abs_slot(rhs_slot);
        self.emit_abs_slot(iter_slot);
        self.emit_abs_slot(next_slot);
        self.body.call(f_open);
        self.emit_check_throw();

        let l_iter_open = self.add_i32_local();
        let l_step_status = self.add_i32_local();
        self.body.i32_const(1);
        self.body.local_set(l_iter_open);

        let saved_outer_env = self.add_i32_local();
        self.body.local_get(self.l_cur_env);
        self.body.local_set(saved_outer_env);
        let loop_tick = self.emit_loop_tick_init();

        // Outer unwind block intercepts any return, throw, or outer-label jump so `IteratorClose` runs.
        self.body.block_void();
        self.wasm_depth += 1;
        let unwind_depth = self.wasm_depth;
        self.targets.push(CtrlTarget::TryBody {
            wasm_depth: unwind_depth,
        });

        self.body.block_void();
        self.wasm_depth += 1;
        let break_depth = self.wasm_depth;

        self.body.loop_void();
        self.wasm_depth += 1;
        let loop_depth = self.wasm_depth;

        // Step iterator: 0 = value, 1 = done, 2 = next() threw (do NOT close iterator).
        let f_step = self.mc.import_rt(crate::rt_abi::RtFn::IterStep);
        self.body.local_get(P_RT);
        self.emit_abs_slot(iter_slot);
        self.emit_abs_slot(next_slot);
        self.emit_abs_slot(item_slot);
        self.body.call(f_step);
        self.body.local_set(l_step_status);

        // status != 0 => iterator is no longer open
        self.body.local_get(l_step_status);
        self.body.if_void();
        self.wasm_depth += 1;
        self.body.i32_const(0);
        self.body.local_set(l_iter_open);
        // status == 2 => throw without closing
        self.body.local_get(l_step_status);
        self.body.i32_const(2);
        self.body.i32_eq();
        self.body.if_void();
        self.wasm_depth += 1;
        self.body.i32_const(ABRUPT_THROW);
        self.body.local_set(self.l_abrupt);
        self.body.br(self.wasm_depth - unwind_depth);
        self.body.end();
        self.wasm_depth -= 1;
        // status == 1 => normal completion
        self.body.br(self.wasm_depth - break_depth);
        self.body.end();
        self.wasm_depth -= 1;

        // Fresh lexical scope per iteration for `for (let/const x of ...)`.
        let has_lex = matches!(left, ForEachLeft::Var(VarKind::Let | VarKind::Const, _));
        if let ForEachLeft::Var(kind @ (VarKind::Let | VarKind::Const), pat) = left {
            let mut names = Vec::new();
            collect_pattern_names(pat, &mut names);
            let mut env_vars = Vec::new();
            for n in &names {
                if self.needs_env_capture(n) {
                    env_vars.push((n.clone(), *kind == VarKind::Const));
                }
            }
            self.push_scope(env_vars);
            for n in names {
                if !self.scopes.last().unwrap().vars.contains_key(&n) {
                    let storage = self.alloc_local_var(*kind == VarKind::Const, true);
                    self.declare_in_current_scope(n, storage);
                }
            }
            self.compile_pattern_bind(pat, item_slot, true)?;
        } else if let ForEachLeft::Var(VarKind::Var, pat) = left {
            self.compile_pattern_bind(pat, item_slot, false)?;
        } else if let ForEachLeft::Target(target) = left {
            self.compile_assign_target_store(target, item_slot)?;
        }

        self.body.block_void();
        self.wasm_depth += 1;
        let continue_depth = self.wasm_depth;
        self.targets.push(CtrlTarget::Loop {
            label,
            break_depth,
            continue_depth,
            break_id,
            continue_id,
        });

        self.compile_stmt(body)?;

        self.targets.pop();
        self.body.end();
        self.wasm_depth -= 1;

        if has_lex {
            self.pop_scope();
        }
        self.body.local_get(saved_outer_env);
        self.body.local_set(self.l_cur_env);
        self.emit_loop_tick_check(loop_tick);
        self.body.br(self.wasm_depth - loop_depth);

        self.body.end(); // end loop
        self.wasm_depth -= 1;
        self.body.end(); // end break_block
        self.wasm_depth -= 1;

        self.targets.pop(); // pop TryBody
        self.body.end(); // end unwind_depth
        self.wasm_depth -= 1;

        self.body.local_get(saved_outer_env);
        self.body.local_set(self.l_cur_env);

        self.emit_iter_close_if_open(iter_slot, l_iter_open);
        self.emit_propagate_abrupt();
        Ok(())
    }

    pub(super) fn emit_iter_close_if_open(&mut self, iter_slot: u32, l_iter_open: u32) {
        let l_is_throw = self.add_i32_local();
        let l_close_status = self.add_i32_local();
        let f_close = self.mc.import_rt(crate::rt_abi::RtFn::IterClose);

        self.body.local_get(l_iter_open);
        self.body.if_void();
        self.wasm_depth += 1;

        self.body.local_get(self.l_abrupt);
        self.body.i32_const(ABRUPT_THROW);
        self.body.i32_eq();
        self.body.local_set(l_is_throw);

        self.body.local_get(P_RT);
        self.emit_abs_slot(iter_slot);
        self.body.local_get(l_is_throw);
        self.body.call(f_close);
        self.body.local_set(l_close_status);

        // If iterator.return() threw during a non-throw exit (e.g. break/return),
        // convert abrupt completion to ABRUPT_THROW.
        self.body.local_get(l_is_throw);
        self.body.i32_eqz();
        self.body.if_void();
        self.wasm_depth += 1;
        self.body.local_get(l_close_status);
        self.body.if_void();
        self.wasm_depth += 1;
        self.body.i32_const(ABRUPT_THROW);
        self.body.local_set(self.l_abrupt);
        self.body.end();
        self.wasm_depth -= 1;
        self.body.end();
        self.wasm_depth -= 1;

        self.body.end();
        self.wasm_depth -= 1;
    }

    pub(super) fn emit_propagate_abrupt(&mut self) {
        self.body.local_get(self.l_abrupt);
        self.body.if_void();
        self.wasm_depth += 1;

        let mut outer_unwind = 0u32;
        let mut direct_jumps: Vec<(i32, u32)> = Vec::new();
        for t in self.targets.iter().rev() {
            match *t {
                CtrlTarget::TryBody { wasm_depth }
                | CtrlTarget::CatchBody { wasm_depth }
                | CtrlTarget::FinallyBody { wasm_depth }
                | CtrlTarget::FuncExit { wasm_depth } => {
                    outer_unwind = wasm_depth;
                    break;
                }
                CtrlTarget::Loop {
                    break_depth,
                    continue_depth,
                    break_id,
                    continue_id,
                    ..
                } => {
                    direct_jumps.push((break_id, break_depth));
                    direct_jumps.push((continue_id, continue_depth));
                }
                CtrlTarget::Switch {
                    break_depth,
                    break_id,
                    ..
                }
                | CtrlTarget::LabeledBlock {
                    break_depth,
                    break_id,
                    ..
                } => {
                    direct_jumps.push((break_id, break_depth));
                }
            }
        }
        for (jid, jdepth) in direct_jumps {
            self.body.local_get(self.l_abrupt);
            self.body.i32_const(jid);
            self.body.i32_eq();
            self.body.if_void();
            self.wasm_depth += 1;
            self.body.i32_const(ABRUPT_NORMAL);
            self.body.local_set(self.l_abrupt);
            self.body.br(self.wasm_depth - jdepth);
            self.body.end();
            self.wasm_depth -= 1;
        }
        self.body.br(self.wasm_depth - outer_unwind);
        self.body.end();
        self.wasm_depth -= 1;
    }

    pub(super) fn compile_switch(
        &mut self,
        disc: &Expr,
        cases: &[SwitchCase],
    ) -> CompileResult<()> {
        let label = self.pending_label.take();
        let break_id = self.fresh_jump_id();
        let disc_slot = self.alloc_slot();
        self.compile_expr(disc, disc_slot)?;

        // Match flag: 0 = searching, 1 = matched (fallthrough active).
        let l_matched = self.add_i32_local();
        self.body.i32_const(0);
        self.body.local_set(l_matched);

        // Create single lexical scope shared across all `case`/`default` clauses (ECMA-262 14.12.2).
        let mut all_case_stmts: Vec<&Stmt> = Vec::new();
        for c in cases {
            for s in &c.body {
                all_case_stmts.push(s);
            }
        }
        let mut lex = Vec::new();
        for c in cases {
            lex.extend(collect_block_lex_names(&c.body));
        }
        let mut lex_seen = HashSet::default();
        let mut env_vars = Vec::new();
        for (n, is_const, _, _) in &lex {
            if !lex_seen.insert(n.clone()) {
                return Err(CompileError::syntax(format!(
                    "Identifier '{n}' has already been declared"
                )));
            }
            if self.needs_env_capture(n) {
                env_vars.push((n.clone(), *is_const));
            }
        }
        let saved_switch_env = self.add_i32_local();
        self.body.local_get(self.l_cur_env);
        self.body.local_set(saved_switch_env);
        self.push_scope(env_vars);
        self.scopes.last_mut().unwrap().is_switch_scope = true;
        for (n, is_const, is_fn, _) in &lex {
            if self.scopes.last().unwrap().vars.contains_key(n) {
                continue;
            }
            let storage = self.alloc_local_var(*is_const, !*is_fn);
            self.declare_in_current_scope(n.clone(), storage);
        }
        for s in all_case_stmts {
            if let Stmt::FuncDecl(f) = s
                && let Some(name) = &f.name
            {
                let env_snap = self.all_envs_snapshot();
                let child_idx = self.mc.compile_nested_function(f, &env_snap, true, false)?;
                let tmp = self.alloc_slot();
                let f_mk = self.mc.import_rt(crate::rt_abi::RtFn::MakeClosure);
                self.body.local_get(P_RT);
                self.body.i32_const(self.mc.script_id as i32);
                self.body.i32_const(child_idx as i32);
                self.emit_closure_env_for(child_idx);
                self.emit_abs_slot(tmp);
                self.body.call(f_mk);
                self.emit_var_init(name, tmp)?;
            }
        }

        // Two-pass evaluation: first locate matching case index (ECMA-262 evaluates case tests in order,
        // falling back to `default` only if NO case strictly matched).
        let l_target_case = self.add_i32_local();
        let default_pos = cases.iter().position(|c| c.test.is_none());
        self.body.i32_const(default_pos.map_or(-1, |i| i as i32));
        self.body.local_set(l_target_case);

        let test_slot = self.alloc_slot();
        let l_disc = self.alloc_i64_temp();
        let l_test = self.alloc_i64_temp();
        self.body.block_void();
        self.wasm_depth += 1;
        let find_done = self.wasm_depth;
        for (i, c) in cases.iter().enumerate() {
            if let Some(test_expr) = &c.test {
                self.compile_expr(test_expr, test_slot)?;
                self.body.local_get(self.l_faddr);
                self.body.i64_load(3, disc_slot * 8);
                self.body.local_set(l_disc);
                self.body.local_get(self.l_faddr);
                self.body.i64_load(3, test_slot * 8);
                self.body.local_set(l_test);
                self.emit_cmp_i32_val(BinOp::StrictEq, l_disc, l_test);
                self.body.if_void();
                self.wasm_depth += 1;
                self.body.i32_const(i as i32);
                self.body.local_set(l_target_case);
                self.body.br(self.wasm_depth - find_done);
                self.body.end();
                self.wasm_depth -= 1;
            }
        }
        self.body.end();
        self.wasm_depth -= 1;
        self.free_i64_temp(l_test);
        self.free_i64_temp(l_disc);

        self.body.block_void();
        self.wasm_depth += 1;
        let break_depth = self.wasm_depth;
        self.targets.push(CtrlTarget::Switch {
            label,
            break_depth,
            break_id,
        });

        for (i, c) in cases.iter().enumerate() {
            self.body.local_get(l_matched);
            self.body.local_get(l_target_case);
            self.body.i32_const(i as i32);
            self.body.i32_eq();
            self.body.i32_or();
            self.body.if_void();
            self.wasm_depth += 1;
            self.body.i32_const(1);
            self.body.local_set(l_matched);
            for s in &c.body {
                self.compile_stmt(s)?;
            }
            self.body.end();
            self.wasm_depth -= 1;
        }

        self.targets.pop();
        self.body.end();
        self.wasm_depth -= 1;

        self.pop_scope();
        self.body.local_get(saved_switch_env);
        self.body.local_set(self.l_cur_env);
        Ok(())
    }

    pub(super) fn compile_break_continue(
        &mut self,
        label: Option<&str>,
        is_break: bool,
    ) -> CompileResult<()> {
        let mut crossed_try_depth: Option<u32> = None;
        for t in self.targets.iter().rev() {
            match t {
                CtrlTarget::TryBody { wasm_depth }
                | CtrlTarget::CatchBody { wasm_depth }
                | CtrlTarget::FinallyBody { wasm_depth } => {
                    if crossed_try_depth.is_none() {
                        crossed_try_depth = Some(*wasm_depth);
                    }
                }
                CtrlTarget::Loop {
                    label: tlabel,
                    break_depth,
                    continue_depth,
                    break_id,
                    continue_id,
                } => {
                    if label.is_none() || tlabel.as_deref() == label {
                        let (depth, id) = if is_break {
                            (*break_depth, *break_id)
                        } else {
                            (*continue_depth, *continue_id)
                        };
                        if let Some(try_d) = crossed_try_depth {
                            self.body.i32_const(id);
                            self.body.local_set(self.l_abrupt);
                            self.body.br(self.wasm_depth - try_d);
                        } else {
                            self.body.br(self.wasm_depth - depth);
                        }
                        return Ok(());
                    }
                }
                CtrlTarget::Switch {
                    label: tlabel,
                    break_depth,
                    break_id,
                } if is_break => {
                    if label.is_none() || tlabel.as_deref() == label {
                        if let Some(try_d) = crossed_try_depth {
                            self.body.i32_const(*break_id);
                            self.body.local_set(self.l_abrupt);
                            self.body.br(self.wasm_depth - try_d);
                        } else {
                            self.body.br(self.wasm_depth - *break_depth);
                        }
                        return Ok(());
                    }
                }
                CtrlTarget::LabeledBlock {
                    label: tlabel,
                    break_depth,
                    break_id,
                } if is_break && label == Some(tlabel.as_str()) => {
                    if let Some(try_d) = crossed_try_depth {
                        self.body.i32_const(*break_id);
                        self.body.local_set(self.l_abrupt);
                        self.body.br(self.wasm_depth - try_d);
                    } else {
                        self.body.br(self.wasm_depth - *break_depth);
                    }
                    return Ok(());
                }
                _ => {}
            }
        }
        Err(CompileError::syntax("illegal break/continue target"))
    }

    pub(super) fn compile_try(
        &mut self,
        try_body: &[Stmt],
        catch: Option<&(Option<Pattern>, Vec<Stmt>)>,
        finally: Option<&[Stmt]>,
    ) -> CompileResult<()> {
        // Save cur_env in case `try` exits abruptly from inside a nested block scope!
        let saved_env = self.add_i32_local();
        self.body.local_get(self.l_cur_env);
        self.body.local_set(saved_env);

        // 1. Try block
        self.body.block_void();
        self.wasm_depth += 1;
        self.targets.push(CtrlTarget::TryBody {
            wasm_depth: self.wasm_depth,
        });
        self.compile_block_stmts(try_body)?;
        self.targets.pop();
        self.body.end();
        self.wasm_depth -= 1;

        self.body.local_get(saved_env);
        self.body.local_set(self.l_cur_env);

        // 2. Catch block (if present, `$abrupt == ABRUPT_THROW`, and not exiting via `process.exit`)
        if let Some((pat, cbody)) = catch {
            let f_exiting = self.mc.import_rt(crate::rt_abi::RtFn::IsExiting);
            self.body.local_get(self.l_abrupt);
            self.body.i32_const(ABRUPT_THROW);
            self.body.i32_eq();
            self.body.local_get(P_RT);
            self.body.call(f_exiting);
            self.body.i32_eqz();
            self.body.i32_and();
            self.body.if_void();
            self.wasm_depth += 1;

            self.body.i32_const(ABRUPT_NORMAL);
            self.body.local_set(self.l_abrupt);

            let exc_slot = self.alloc_slot();
            let f_take = self.mc.import_rt(crate::rt_abi::RtFn::TakeException);
            self.body.local_get(P_RT);
            self.emit_abs_slot(exc_slot);
            self.body.call(f_take);

            self.body.block_void();
            self.wasm_depth += 1;
            self.targets.push(CtrlTarget::CatchBody {
                wasm_depth: self.wasm_depth,
            });

            if let Some(p) = pat {
                let mut names = Vec::new();
                collect_pattern_names(p, &mut names);
                let mut env_vars = Vec::new();
                for n in &names {
                    if self.needs_env_capture(n) {
                        env_vars.push((n.clone(), false));
                    }
                }
                self.push_scope(env_vars);
                for n in names {
                    if !self.scopes.last().unwrap().vars.contains_key(&n) {
                        let storage = self.alloc_local_var(false, false);
                        self.declare_in_current_scope(n, storage);
                    }
                }
                self.compile_pattern_bind(p, exc_slot, true)?;
                self.compile_block_stmts(cbody)?;
                self.pop_scope();
            } else {
                self.compile_block_stmts(cbody)?;
            }

            self.targets.pop();
            self.body.end();
            self.wasm_depth -= 1;

            self.body.local_get(saved_env);
            self.body.local_set(self.l_cur_env);

            self.body.end();
            self.wasm_depth -= 1;
        }

        // 3. Finally block (skipped when unwinding an uncatchable `process.exit()`)
        if let Some(fbody) = finally {
            let f_exiting = self.mc.import_rt(crate::rt_abi::RtFn::IsExiting);
            self.body.local_get(self.l_abrupt);
            self.body.i32_const(ABRUPT_THROW);
            self.body.i32_ne();
            self.body.local_get(P_RT);
            self.body.call(f_exiting);
            self.body.i32_eqz();
            self.body.i32_or();
            self.body.if_void();
            self.wasm_depth += 1;

            let l_saved_abrupt = self.add_i32_local();
            let saved_exc_slot = self.alloc_slot();
            self.body.local_get(self.l_abrupt);
            self.body.local_set(l_saved_abrupt);

            self.body.local_get(l_saved_abrupt);
            self.body.i32_const(ABRUPT_THROW);
            self.body.i32_eq();
            self.body.if_void();
            self.wasm_depth += 1;
            let f_take = self.mc.import_rt(crate::rt_abi::RtFn::TakeException);
            self.body.local_get(P_RT);
            self.emit_abs_slot(saved_exc_slot);
            self.body.call(f_take);
            self.body.end();
            self.wasm_depth -= 1;

            self.body.i32_const(ABRUPT_NORMAL);
            self.body.local_set(self.l_abrupt);

            self.body.block_void();
            self.wasm_depth += 1;
            self.targets.push(CtrlTarget::FinallyBody {
                wasm_depth: self.wasm_depth,
            });
            self.compile_block_stmts(fbody)?;
            self.targets.pop();
            self.body.end();
            self.wasm_depth -= 1;

            self.body.local_get(saved_env);
            self.body.local_set(self.l_cur_env);

            // If finally completed normally, restore previous abrupt completion.
            self.body.local_get(self.l_abrupt);
            self.body.i32_eqz();
            self.body.if_void();
            self.wasm_depth += 1;
            self.body.local_get(l_saved_abrupt);
            self.body.local_set(self.l_abrupt);
            self.body.local_get(l_saved_abrupt);
            self.body.i32_const(ABRUPT_THROW);
            self.body.i32_eq();
            self.body.if_void();
            self.wasm_depth += 1;
            let f_restore = self.mc.import_rt(crate::rt_abi::RtFn::RestoreException);
            self.body.local_get(P_RT);
            self.emit_abs_slot(saved_exc_slot);
            self.body.call(f_restore);
            self.body.end();
            self.wasm_depth -= 1;
            self.body.end();
            self.wasm_depth -= 1;

            self.body.end();
            self.wasm_depth -= 1;
        }

        // 4. Propagate any pending abrupt completion outward!
        self.emit_propagate_abrupt();
        Ok(())
    }
}
