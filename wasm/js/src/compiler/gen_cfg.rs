//! Generator / async-function / async-generator flat-CFG state-machine lowering.

use crate::ast::{
    BinOp, ExportDefaultKind, Expr, ForEachLeft, ForInit, Pattern, Stmt, SwitchCase, VarKind,
};
use crate::error::{CompileError, CompileResult};
use crate::fxhash::FxHashSet as HashSet;
use crate::gc::SuspendKind;

use super::capture::{collect_block_lex_names, collect_pattern_names};
use super::{
    ABRUPT_NORMAL, ABRUPT_RETURN, ABRUPT_THROW, FuncCompiler, GenCtrlTarget, P_RT, VarStorage,
};

impl<'a, 'b> FuncCompiler<'a, 'b> {
    // -----------------------------------------------------------------------
    // Generator State-Machine Statement Lowering (Flat CFG Basic Blocks)
    // -----------------------------------------------------------------------

    pub(super) fn compile_gen_stmt_inner(&mut self, stmt: &Stmt) -> CompileResult<()> {
        match stmt {
            Stmt::Empty | Stmt::FuncDecl(_) | Stmt::ImportDecl { .. } | Stmt::ExportAll { .. } => {
                Ok(())
            }
            Stmt::ExportNamed { decl, .. } => {
                if let Some(d) = decl {
                    self.compile_stmt(d)?;
                }
                Ok(())
            }
            Stmt::ExportDefault(kind) => match kind.as_ref() {
                ExportDefaultKind::Func(f) => {
                    if f.name.is_some() {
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
            Stmt::Expr(expr) => {
                let dst = self.alloc_slot();
                self.compile_expr(expr, dst)
            }
            Stmt::Block(stmts) => self.compile_block_stmts(stmts),
            Stmt::VarDecl { kind, decls } => self.compile_var_decl(*kind, decls),
            Stmt::ClassDecl(class) => {
                let tmp = self.alloc_slot();
                self.compile_class(class, tmp)?;
                if let Some(name) = &class.name {
                    self.emit_var_init(name, tmp)?;
                }
                Ok(())
            }
            Stmt::If { test, cons, alt } => {
                let cond = self.alloc_slot();
                self.compile_expr(test, cond)?;
                let then_bb = self.new_gen_block();
                let else_bb = alt.as_ref().map(|_| self.new_gen_block());
                let join_bb = self.new_gen_block();

                self.emit_to_bool_i32(cond);
                self.body.if_void();
                self.wasm_depth += 1;
                self.emit_gen_goto(then_bb);
                self.body.else_op();
                self.emit_gen_goto(else_bb.unwrap_or(join_bb));
                self.body.end();
                self.wasm_depth -= 1;

                self.switch_gen_block(then_bb);
                self.compile_stmt(cons)?;
                self.emit_gen_goto(join_bb);

                if let (Some(alt_stmt), Some(ebb)) = (alt, else_bb) {
                    self.switch_gen_block(ebb);
                    self.compile_stmt(alt_stmt)?;
                    self.emit_gen_goto(join_bb);
                }

                self.switch_gen_block(join_bb);
                Ok(())
            }
            Stmt::While { test, body } => {
                let label = self.pending_label.take();
                let break_id = self.fresh_jump_id();
                let continue_id = self.fresh_jump_id();
                let saved_env_slot = self.alloc_slot();
                self.emit_gen_save_env(saved_env_slot);

                let cond_bb = self.new_gen_block();
                let body_bb = self.new_gen_block();
                let cont_bb = self.new_gen_block();
                let break_bb = self.new_gen_block();

                self.emit_gen_goto(cond_bb);

                self.switch_gen_block(cond_bb);
                let cond = self.alloc_slot();
                self.compile_expr(test, cond)?;
                self.emit_to_bool_i32(cond);
                self.body.if_void();
                self.wasm_depth += 1;
                self.emit_gen_goto(body_bb);
                self.body.else_op();
                self.emit_gen_goto(break_bb);
                self.body.end();
                self.wasm_depth -= 1;

                self.switch_gen_block(body_bb);
                self.gen_targets.push(GenCtrlTarget::Loop {
                    label,
                    break_pc: break_bb,
                    continue_pc: cont_bb,
                    break_id,
                    continue_id,
                });
                self.compile_stmt(body)?;
                self.gen_targets.pop();
                self.emit_gen_goto(cont_bb);

                self.switch_gen_block(cont_bb);
                self.emit_gen_restore_env(saved_env_slot);
                self.emit_gen_goto(cond_bb);

                self.switch_gen_block(break_bb);
                self.emit_gen_restore_env(saved_env_slot);
                Ok(())
            }
            Stmt::DoWhile { body, test } => {
                let label = self.pending_label.take();
                let break_id = self.fresh_jump_id();
                let continue_id = self.fresh_jump_id();
                let saved_env_slot = self.alloc_slot();
                self.emit_gen_save_env(saved_env_slot);

                let body_bb = self.new_gen_block();
                let cont_bb = self.new_gen_block();
                let break_bb = self.new_gen_block();

                self.emit_gen_goto(body_bb);

                self.switch_gen_block(body_bb);
                self.gen_targets.push(GenCtrlTarget::Loop {
                    label,
                    break_pc: break_bb,
                    continue_pc: cont_bb,
                    break_id,
                    continue_id,
                });
                self.compile_stmt(body)?;
                self.gen_targets.pop();
                self.emit_gen_goto(cont_bb);

                self.switch_gen_block(cont_bb);
                self.emit_gen_restore_env(saved_env_slot);
                let cond = self.alloc_slot();
                self.compile_expr(test, cond)?;
                self.emit_to_bool_i32(cond);
                self.body.if_void();
                self.wasm_depth += 1;
                self.emit_gen_goto(body_bb);
                self.body.else_op();
                self.emit_gen_goto(break_bb);
                self.body.end();
                self.wasm_depth -= 1;

                self.switch_gen_block(break_bb);
                self.emit_gen_restore_env(saved_env_slot);
                Ok(())
            }
            Stmt::For {
                init,
                test,
                update,
                body,
            } => self.compile_gen_for(init.as_deref(), test.as_deref(), update.as_deref(), body),
            Stmt::ForIn { left, right, body } => self.compile_gen_for_in(left, right, body),
            Stmt::ForOf {
                left,
                right,
                body,
                is_await,
            } => {
                if *is_await {
                    self.compile_gen_for_await_of(left, right, body)
                } else {
                    self.compile_gen_for_of(left, right, body)
                }
            }
            Stmt::Switch { disc, cases } => self.compile_gen_switch(disc, cases),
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
                    let saved_env_slot = self.alloc_slot();
                    self.emit_gen_save_env(saved_env_slot);
                    let break_bb = self.new_gen_block();
                    self.gen_targets.push(GenCtrlTarget::LabeledBlock {
                        label: label.clone(),
                        break_pc: break_bb,
                        break_id,
                    });
                    self.compile_stmt(body)?;
                    self.gen_targets.pop();
                    self.emit_gen_goto(break_bb);
                    self.switch_gen_block(break_bb);
                    self.emit_gen_restore_env(saved_env_slot);
                    Ok(())
                }
            }
            Stmt::Break(label) => self.compile_gen_break_continue(label.as_deref(), true),
            Stmt::Continue(label) => self.compile_gen_break_continue(label.as_deref(), false),
            Stmt::Return(arg) => {
                if let Some(expr) = arg {
                    let tmp = self.alloc_slot();
                    self.compile_expr(expr, tmp)?;
                    if self.is_async && self.is_generator {
                        let awaited = self.alloc_slot();
                        self.emit_await_slot(tmp, awaited);
                        self.emit_copy_rel_to_rel(awaited, self.ret_tmp_slot);
                    } else {
                        self.emit_copy_rel_to_rel(tmp, self.ret_tmp_slot);
                    }
                } else {
                    self.emit_store_undefined(self.ret_tmp_slot);
                }
                self.emit_slot_i32_set_const(self.gen_abrupt_slot, ABRUPT_RETURN);
                let target_pc = self.nearest_gen_unwind_pc();
                self.emit_gen_goto(target_pc);
                Ok(())
            }
            Stmt::Throw(expr) => {
                let tmp = self.alloc_slot();
                self.compile_expr(expr, tmp)?;
                let f = self.mc.import_rt(crate::rt_abi::RtFn::Throw);
                self.body.local_get(P_RT);
                self.emit_abs_slot(tmp);
                self.body.call(f);
                self.body.op(0x1A); // drop
                self.emit_slot_i32_set_const(self.gen_abrupt_slot, ABRUPT_THROW);
                let target_pc = self.nearest_gen_unwind_pc();
                self.emit_gen_goto(target_pc);
                Ok(())
            }
            Stmt::Try {
                body,
                catch,
                finally,
            } => self.compile_gen_try(
                body,
                catch.as_ref().map(|(p, b)| (p.as_ref(), b.as_slice())),
                finally.as_deref(),
            ),
        }
    }

    pub(super) fn compile_gen_for(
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
            for n in names {
                if !self.scopes.last().unwrap().vars.contains_key(&n) {
                    let slot = self.alloc_slot();
                    self.emit_store_empty(slot);
                    self.declare_in_current_scope(
                        n,
                        VarStorage::Local {
                            slot,
                            wasm_local: None,
                            is_const: *kind == VarKind::Const,
                            tdz: true,
                        },
                    );
                }
            }
            self.compile_var_decl(*kind, decls)?;
        } else if let Some(ForInit::Var(VarKind::Var, decls)) = init {
            self.compile_var_decl(VarKind::Var, decls)?;
        } else if let Some(ForInit::Expr(e)) = init {
            let tmp = self.alloc_slot();
            self.compile_expr(e, tmp)?;
        }

        let saved_env_slot = self.alloc_slot();
        self.emit_gen_save_env(saved_env_slot);
        let iter_env_slot = self.alloc_slot();

        let cond_bb = self.new_gen_block();
        let body_bb = self.new_gen_block();
        let cont_bb = self.new_gen_block();
        let break_bb = self.new_gen_block();

        self.emit_gen_goto(cond_bb);

        self.switch_gen_block(cond_bb);
        self.emit_gen_save_env(iter_env_slot);
        if let Some(t) = test {
            let cond = self.alloc_slot();
            self.compile_expr(t, cond)?;
            self.emit_to_bool_i32(cond);
            self.body.if_void();
            self.wasm_depth += 1;
            self.emit_gen_goto(body_bb);
            self.body.else_op();
            self.emit_gen_goto(break_bb);
            self.body.end();
            self.wasm_depth -= 1;
        } else {
            self.emit_gen_goto(body_bb);
        }

        self.switch_gen_block(body_bb);
        self.gen_targets.push(GenCtrlTarget::Loop {
            label,
            break_pc: break_bb,
            continue_pc: cont_bb,
            break_id,
            continue_id,
        });
        self.compile_stmt(body)?;
        self.gen_targets.pop();
        self.emit_gen_goto(cont_bb);

        self.switch_gen_block(cont_bb);
        self.emit_gen_restore_env(iter_env_slot);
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
            let tmp = self.alloc_slot();
            self.compile_expr(u, tmp)?;
        }
        self.emit_gen_goto(cond_bb);

        self.switch_gen_block(break_bb);
        self.emit_gen_restore_env(saved_env_slot);
        if has_lex_init {
            self.pop_scope();
        }
        Ok(())
    }

    pub(super) fn compile_gen_for_in(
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
        let idx_slot = self.alloc_slot();
        let len_slot = self.alloc_slot();
        self.compile_expr(right, rhs_slot)?;

        let f_iter = self.mc.import_rt(crate::rt_abi::RtFn::ForInKeys);
        self.body.local_get(P_RT);
        self.emit_abs_slot(rhs_slot);
        self.emit_abs_slot(arr_slot);
        self.body.call(f_iter);
        self.emit_check_throw();

        let f_len = self.mc.import_rt(crate::rt_abi::RtFn::ArrayLen);
        self.body.local_get(P_RT);
        self.emit_abs_slot(arr_slot);
        self.body.call(f_len);
        self.body.local_set(self.l_tmp_i32_a);
        self.emit_slot_i32_set_local(len_slot, self.l_tmp_i32_a);
        self.emit_slot_i32_set_const(idx_slot, 0);

        let saved_env_slot = self.alloc_slot();
        self.emit_gen_save_env(saved_env_slot);

        let cond_bb = self.new_gen_block();
        let body_bb = self.new_gen_block();
        let cont_bb = self.new_gen_block();
        let break_bb = self.new_gen_block();

        self.emit_gen_goto(cond_bb);

        self.switch_gen_block(cond_bb);
        self.emit_slot_i32_get(idx_slot);
        self.emit_slot_i32_get(len_slot);
        self.body.i32_lt_u();
        self.body.if_void();
        self.wasm_depth += 1;
        self.emit_gen_goto(body_bb);
        self.body.else_op();
        self.emit_gen_goto(break_bb);
        self.body.end();
        self.wasm_depth -= 1;

        self.switch_gen_block(body_bb);
        let f_get = self.mc.import_rt(crate::rt_abi::RtFn::ArrayGetUnchecked);
        self.body.local_get(P_RT);
        self.emit_abs_slot(arr_slot);
        self.emit_slot_i32_get(idx_slot);
        self.emit_abs_slot(item_slot);
        self.body.call(f_get);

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
                    let slot = self.alloc_slot();
                    self.emit_store_empty(slot);
                    self.declare_in_current_scope(
                        n,
                        VarStorage::Local {
                            slot,
                            wasm_local: None,
                            is_const: *kind == VarKind::Const,
                            tdz: true,
                        },
                    );
                }
            }
            self.compile_pattern_bind(pat, item_slot, true)?;
        } else if let ForEachLeft::Var(VarKind::Var, pat) = left {
            self.compile_pattern_bind(pat, item_slot, false)?;
        } else if let ForEachLeft::Target(target) = left {
            self.compile_assign_target_store(target, item_slot)?;
        }

        self.gen_targets.push(GenCtrlTarget::Loop {
            label,
            break_pc: break_bb,
            continue_pc: cont_bb,
            break_id,
            continue_id,
        });
        self.compile_stmt(body)?;
        self.gen_targets.pop();
        if has_lex {
            self.pop_scope();
        }
        self.emit_gen_goto(cont_bb);

        self.switch_gen_block(cont_bb);
        self.emit_gen_restore_env(saved_env_slot);
        self.emit_slot_i32_get(idx_slot);
        self.body.i32_const(1);
        self.body.i32_add();
        self.body.local_set(self.l_tmp_i32_a);
        self.emit_slot_i32_set_local(idx_slot, self.l_tmp_i32_a);
        self.emit_gen_goto(cond_bb);

        self.switch_gen_block(break_bb);
        self.emit_gen_restore_env(saved_env_slot);
        Ok(())
    }

    pub(super) fn compile_gen_for_of(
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
        let open_slot = self.alloc_slot();
        self.compile_expr(right, rhs_slot)?;

        let f_open = self.mc.import_rt(crate::rt_abi::RtFn::IterOpen);
        self.body.local_get(P_RT);
        self.emit_abs_slot(rhs_slot);
        self.emit_abs_slot(iter_slot);
        self.emit_abs_slot(next_slot);
        self.body.call(f_open);
        self.emit_check_throw();
        self.emit_slot_i32_set_const(open_slot, 1);

        let saved_env_slot = self.alloc_slot();
        self.emit_gen_save_env(saved_env_slot);

        let step_bb = self.new_gen_block();
        let cont_bb = self.new_gen_block();
        let unwind_bb = self.new_gen_block();
        let after_bb = self.new_gen_block();

        self.emit_gen_goto(step_bb);

        self.switch_gen_block(step_bb);
        self.gen_targets.push(GenCtrlTarget::Unwind {
            unwind_pc: unwind_bb,
        });

        let f_step = self.mc.import_rt(crate::rt_abi::RtFn::IterStep);
        self.body.local_get(P_RT);
        self.emit_abs_slot(iter_slot);
        self.emit_abs_slot(next_slot);
        self.emit_abs_slot(item_slot);
        self.body.call(f_step);
        self.body.local_set(self.l_tmp_i32_a);

        self.body.local_get(self.l_tmp_i32_a);
        self.body.if_void();
        self.wasm_depth += 1;
        self.emit_slot_i32_set_const(open_slot, 0);
        self.body.local_get(self.l_tmp_i32_a);
        self.body.i32_const(2);
        self.body.i32_eq();
        self.body.if_void();
        self.wasm_depth += 1;
        self.emit_slot_i32_set_const(self.gen_abrupt_slot, ABRUPT_THROW);
        self.emit_gen_goto(unwind_bb);
        self.body.end();
        self.wasm_depth -= 1;
        self.emit_gen_goto(unwind_bb);
        self.body.end();
        self.wasm_depth -= 1;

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
                    let slot = self.alloc_slot();
                    self.emit_store_empty(slot);
                    self.declare_in_current_scope(
                        n,
                        VarStorage::Local {
                            slot,
                            wasm_local: None,
                            is_const: *kind == VarKind::Const,
                            tdz: true,
                        },
                    );
                }
            }
            self.compile_pattern_bind(pat, item_slot, true)?;
        } else if let ForEachLeft::Var(VarKind::Var, pat) = left {
            self.compile_pattern_bind(pat, item_slot, false)?;
        } else if let ForEachLeft::Target(target) = left {
            self.compile_assign_target_store(target, item_slot)?;
        }

        self.gen_targets.push(GenCtrlTarget::Loop {
            label,
            break_pc: unwind_bb,
            continue_pc: cont_bb,
            break_id,
            continue_id,
        });
        self.compile_stmt(body)?;
        self.gen_targets.pop();
        if has_lex {
            self.pop_scope();
        }
        self.emit_gen_goto(cont_bb);

        self.switch_gen_block(cont_bb);
        self.emit_gen_restore_env(saved_env_slot);
        self.emit_gen_goto(step_bb);

        self.gen_targets.pop(); // pop Unwind

        self.switch_gen_block(unwind_bb);
        self.emit_gen_restore_env(saved_env_slot);
        self.emit_gen_iter_close_if_open(iter_slot, open_slot);
        self.emit_gen_propagate_abrupt();
        self.emit_gen_goto(after_bb);

        self.switch_gen_block(after_bb);
        Ok(())
    }

    pub(super) fn emit_gen_iter_close_if_open(&mut self, iter_slot: u32, open_slot: u32) {
        let f_close = self.mc.import_rt(crate::rt_abi::RtFn::IterClose);
        self.emit_slot_i32_get(open_slot);
        self.body.if_void();
        self.wasm_depth += 1;

        self.emit_slot_i32_get(self.gen_abrupt_slot);
        self.body.i32_const(ABRUPT_THROW);
        self.body.i32_eq();
        self.body.local_set(self.l_tmp_i32_a);

        self.body.local_get(P_RT);
        self.emit_abs_slot(iter_slot);
        self.body.local_get(self.l_tmp_i32_a);
        self.body.call(f_close);
        self.body.local_set(self.l_tmp_i32_b);

        self.body.local_get(self.l_tmp_i32_a);
        self.body.i32_eqz();
        self.body.if_void();
        self.wasm_depth += 1;
        self.body.local_get(self.l_tmp_i32_b);
        self.body.if_void();
        self.wasm_depth += 1;
        self.emit_slot_i32_set_const(self.gen_abrupt_slot, ABRUPT_THROW);
        self.body.end();
        self.wasm_depth -= 1;
        self.body.end();
        self.wasm_depth -= 1;

        self.body.end();
        self.wasm_depth -= 1;
    }

    pub(super) fn compile_gen_for_await_of(
        &mut self,
        left: &ForEachLeft,
        right: &Expr,
        body: &Stmt,
    ) -> CompileResult<()> {
        if !self.is_async {
            return Err(CompileError::syntax(
                "for-await-of is only valid in async functions",
            ));
        }
        let label = self.pending_label.take();
        let break_id = self.fresh_jump_id();
        let continue_id = self.fresh_jump_id();

        let rhs_slot = self.alloc_slot();
        let iter_slot = self.alloc_slot();
        let next_slot = self.alloc_slot();
        let res_slot = self.alloc_slot();
        let item_slot = self.alloc_slot();
        let open_slot = self.alloc_slot();
        self.compile_expr(right, rhs_slot)?;

        let f_open = self.mc.import_rt(crate::rt_abi::RtFn::AsyncIterOpen);
        self.body.local_get(P_RT);
        self.emit_abs_slot(rhs_slot);
        self.emit_abs_slot(iter_slot);
        self.emit_abs_slot(next_slot);
        self.body.call(f_open);
        self.emit_check_throw();
        self.emit_slot_i32_set_const(open_slot, 0);

        let saved_env_slot = self.alloc_slot();
        self.emit_gen_save_env(saved_env_slot);

        let step_bb = self.new_gen_block();
        let cont_bb = self.new_gen_block();
        let unwind_bb = self.new_gen_block();
        let after_bb = self.new_gen_block();

        self.emit_gen_goto(step_bb);

        self.switch_gen_block(step_bb);
        self.gen_targets.push(GenCtrlTarget::Unwind {
            unwind_pc: unwind_bb,
        });

        // Iterator is NOT closed if next() / await / done / value throws (ECMA-262 14.7.5.6).
        self.emit_slot_i32_set_const(open_slot, 0);
        let f_call_next = self.mc.import_rt(crate::rt_abi::RtFn::AsyncIterCallNext);
        self.body.local_get(P_RT);
        self.emit_abs_slot(iter_slot);
        self.emit_abs_slot(next_slot);
        self.emit_abs_slot(res_slot);
        self.body.call(f_call_next);
        self.emit_check_throw();

        self.emit_await_slot(res_slot, res_slot);

        // Unpack IteratorResult without reading `.value` when `done == true`.
        let f_unpack = self.mc.import_rt(crate::rt_abi::RtFn::IterUnpack);
        self.body.local_get(P_RT);
        self.emit_abs_slot(res_slot);
        self.emit_abs_slot(item_slot);
        self.body.i32_const(0); // read_val_on_done = 0
        self.body.call(f_unpack);
        self.body.local_set(self.l_tmp_i32_a);

        // 2 => threw
        self.body.local_get(self.l_tmp_i32_a);
        self.body.i32_const(2);
        self.body.i32_eq();
        self.body.if_void();
        self.wasm_depth += 1;
        self.emit_slot_i32_set_const(self.gen_abrupt_slot, ABRUPT_THROW);
        self.emit_gen_goto(unwind_bb);
        self.body.end();
        self.wasm_depth -= 1;

        // 1 => done
        self.body.local_get(self.l_tmp_i32_a);
        self.body.i32_const(1);
        self.body.i32_eq();
        self.body.if_void();
        self.wasm_depth += 1;
        self.emit_gen_goto(unwind_bb);
        self.body.end();
        self.wasm_depth -= 1;

        // From here through LHS binding & body execution, abrupt exits must close the iterator.
        self.emit_slot_i32_set_const(open_slot, 1);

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
                    let slot = self.alloc_slot();
                    self.emit_store_empty(slot);
                    self.declare_in_current_scope(
                        n,
                        VarStorage::Local {
                            slot,
                            wasm_local: None,
                            is_const: *kind == VarKind::Const,
                            tdz: true,
                        },
                    );
                }
            }
            self.compile_pattern_bind(pat, item_slot, true)?;
        } else if let ForEachLeft::Var(VarKind::Var, pat) = left {
            self.compile_pattern_bind(pat, item_slot, false)?;
        } else if let ForEachLeft::Target(target) = left {
            self.compile_assign_target_store(target, item_slot)?;
        }

        self.gen_targets.push(GenCtrlTarget::Loop {
            label,
            break_pc: unwind_bb,
            continue_pc: cont_bb,
            break_id,
            continue_id,
        });
        self.compile_stmt(body)?;
        self.gen_targets.pop();
        if has_lex {
            self.pop_scope();
        }
        self.emit_gen_goto(cont_bb);

        self.switch_gen_block(cont_bb);
        self.emit_gen_restore_env(saved_env_slot);
        self.emit_gen_goto(step_bb);

        self.gen_targets.pop(); // pop Unwind

        self.switch_gen_block(unwind_bb);
        self.emit_gen_restore_env(saved_env_slot);
        self.emit_gen_async_iter_close_if_open(iter_slot, open_slot);
        self.emit_gen_propagate_abrupt();
        self.emit_gen_goto(after_bb);

        self.switch_gen_block(after_bb);
        Ok(())
    }

    /// Emits ECMA-262 7.4.7 `AsyncIteratorClose(iter, completion)` across basic blocks.
    pub(super) fn emit_gen_async_iter_close_if_open(&mut self, iter_slot: u32, open_slot: u32) {
        let do_close_bb = self.new_gen_block();
        let await_close_bb = self.new_gen_block();
        let after_close_bb = self.new_gen_block();

        self.emit_slot_i32_get(open_slot);
        self.body.if_void();
        self.wasm_depth += 1;
        self.emit_gen_goto(do_close_bb);
        self.body.else_op();
        self.emit_gen_goto(after_close_bb);
        self.body.end();
        self.wasm_depth -= 1;

        self.switch_gen_block(do_close_bb);
        let was_throw_slot = self.alloc_slot();
        let saved_exc_slot = self.alloc_slot();
        let close_res_slot = self.alloc_slot();
        let close_threw_slot = self.alloc_slot();
        self.emit_slot_i32_set_const(close_threw_slot, 0);

        // Save whether we entered close with an active throw, and stash `pending_exception`.
        self.emit_slot_i32_get(self.gen_abrupt_slot);
        self.body.i32_const(ABRUPT_THROW);
        self.body.i32_eq();
        self.body.local_set(self.l_tmp_i32_a);
        self.emit_slot_i32_set_local(was_throw_slot, self.l_tmp_i32_a);
        self.body.local_get(self.l_tmp_i32_a);
        self.body.if_void();
        self.wasm_depth += 1;
        let f_take = self.mc.import_rt(crate::rt_abi::RtFn::TakeException);
        self.body.local_get(P_RT);
        self.emit_abs_slot(saved_exc_slot);
        self.body.call(f_take);
        self.body.end();
        self.wasm_depth -= 1;

        let f_close_start = self.mc.import_rt(crate::rt_abi::RtFn::AsyncIterCloseStart);
        self.body.local_get(P_RT);
        self.emit_abs_slot(iter_slot);
        self.emit_abs_slot(close_res_slot);
        self.body.call(f_close_start);
        self.body.local_set(self.l_tmp_i32_a);

        // 1 => invoked return(); suspend & await `close_res_slot`
        self.body.local_get(self.l_tmp_i32_a);
        self.body.i32_const(1);
        self.body.i32_eq();
        self.body.if_void();
        self.wasm_depth += 1;
        self.emit_gen_suspend(close_res_slot, await_close_bb, SuspendKind::Await);
        self.body.end();
        self.wasm_depth -= 1;

        // 2 => GetMethod or return() threw synchronously
        self.body.local_get(self.l_tmp_i32_a);
        self.body.i32_const(2);
        self.body.i32_eq();
        self.body.if_void();
        self.wasm_depth += 1;
        self.emit_slot_i32_set_const(close_threw_slot, 1);
        self.body.end();
        self.wasm_depth -= 1;

        // Reconcile for the synchronous 0/2 paths.
        let reconcile_bb = self.new_gen_block();
        self.emit_gen_goto(reconcile_bb);

        // Resumed after awaiting `iter.return()` result.
        self.switch_gen_block(await_close_bb);
        let f_info = self.mc.import_rt(crate::rt_abi::RtFn::GenResumeInfo);
        self.body.local_get(P_RT);
        self.emit_p_this();
        self.emit_abs_slot(close_res_slot);
        self.body.call(f_info);
        self.body.local_set(self.l_tmp_i32_a);

        // If rejected (`kind == 2`), mark close_threw = 1.
        self.body.local_get(self.l_tmp_i32_a);
        self.body.i32_const(2);
        self.body.i32_eq();
        self.body.if_void();
        self.wasm_depth += 1;
        self.emit_slot_i32_set_const(close_threw_slot, 1);
        self.body.else_op();
        // Fulfilled: validate result is an Object (only matters if `!was_throw`, checked in reconcile).
        let f_check_obj = self.mc.import_rt(crate::rt_abi::RtFn::CheckIsObject);
        self.body.local_get(P_RT);
        self.emit_abs_slot(close_res_slot);
        self.body.call(f_check_obj);
        self.body.if_void();
        self.wasm_depth += 1;
        self.emit_slot_i32_set_const(close_threw_slot, 1);
        self.body.end();
        self.wasm_depth -= 1;
        self.body.end();
        self.wasm_depth -= 1;
        self.emit_gen_goto(reconcile_bb);

        // Reconcile original completion vs AsyncIteratorClose completion (ECMA-262 7.4.7).
        self.switch_gen_block(reconcile_bb);
        self.emit_slot_i32_get(was_throw_slot);
        self.body.if_void();
        self.wasm_depth += 1;
        let f_restore = self.mc.import_rt(crate::rt_abi::RtFn::RestoreException);
        self.body.local_get(P_RT);
        self.emit_abs_slot(saved_exc_slot);
        self.body.call(f_restore);
        self.body.else_op();
        self.emit_slot_i32_get(close_threw_slot);
        self.body.if_void();
        self.wasm_depth += 1;
        self.emit_slot_i32_set_const(self.gen_abrupt_slot, ABRUPT_THROW);
        self.body.end();
        self.wasm_depth -= 1;
        self.body.end();
        self.wasm_depth -= 1;
        self.emit_gen_goto(after_close_bb);

        self.switch_gen_block(after_close_bb);
    }

    pub(super) fn compile_gen_switch(
        &mut self,
        disc: &Expr,
        cases: &[SwitchCase],
    ) -> CompileResult<()> {
        let label = self.pending_label.take();
        let break_id = self.fresh_jump_id();
        let disc_slot = self.alloc_slot();
        self.compile_expr(disc, disc_slot)?;

        let mut all_case_stmts: Vec<&Stmt> = Vec::new();
        let mut lex_decls = Vec::new();
        for c in cases {
            for s in &c.body {
                all_case_stmts.push(s);
            }
            lex_decls.extend(collect_block_lex_names(&c.body));
        }
        let mut lex_seen = HashSet::default();
        let mut env_vars: Vec<(String, bool)> = Vec::new();
        for (n, is_const, _, _) in &lex_decls {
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
        for (n, is_const, is_fn, _) in &lex_decls {
            if !self.scopes.last().unwrap().vars.contains_key(n) {
                let slot = self.alloc_slot();
                if *is_fn {
                    self.emit_store_undefined(slot);
                } else {
                    self.emit_store_empty(slot);
                }
                self.declare_in_current_scope(
                    n.clone(),
                    VarStorage::Local {
                        slot,
                        wasm_local: None,
                        is_const: *is_const,
                        tdz: !*is_fn,
                    },
                );
            }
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

        let saved_env_slot = self.alloc_slot();
        self.emit_gen_save_env(saved_env_slot);
        let break_bb = self.new_gen_block();

        let case_bbs: Vec<u32> = (0..cases.len()).map(|_| self.new_gen_block()).collect();
        let default_idx = cases.iter().position(|c| c.test.is_none());

        // Evaluate case tests sequentially in source order, jumping to matching case body.
        let test_slot = self.alloc_slot();
        let l_disc = self.alloc_i64_temp();
        let l_test = self.alloc_i64_temp();
        for (i, c) in cases.iter().enumerate() {
            if let Some(t) = &c.test {
                self.compile_expr(t, test_slot)?;
                let next_test_bb = self.new_gen_block();
                self.body.local_get(self.l_faddr);
                self.body.i64_load(3, disc_slot * 8);
                self.body.local_set(l_disc);
                self.body.local_get(self.l_faddr);
                self.body.i64_load(3, test_slot * 8);
                self.body.local_set(l_test);
                self.emit_cmp_i32_val_with_slots(
                    BinOp::StrictEq,
                    l_disc,
                    l_test,
                    Some((disc_slot, test_slot, test_slot)),
                );
                self.body.if_void();
                self.wasm_depth += 1;
                self.emit_gen_goto(case_bbs[i]);
                self.body.else_op();
                self.emit_gen_goto(next_test_bb);
                self.body.end();
                self.wasm_depth -= 1;
                self.switch_gen_block(next_test_bb);
            }
        }
        self.free_i64_temp(l_test);
        self.free_i64_temp(l_disc);
        if let Some(def_i) = default_idx {
            self.emit_gen_goto(case_bbs[def_i]);
        } else {
            self.emit_gen_goto(break_bb);
        }

        self.gen_targets.push(GenCtrlTarget::Switch {
            label,
            break_pc: break_bb,
            break_id,
        });
        for (i, c) in cases.iter().enumerate() {
            self.switch_gen_block(case_bbs[i]);
            for s in &c.body {
                self.compile_stmt(s)?;
            }
            let next_bb = if i + 1 < case_bbs.len() {
                case_bbs[i + 1]
            } else {
                break_bb
            };
            self.emit_gen_goto(next_bb);
        }
        self.gen_targets.pop();

        self.switch_gen_block(break_bb);
        self.emit_gen_restore_env(saved_env_slot);
        self.pop_scope();
        Ok(())
    }

    pub(super) fn compile_gen_try(
        &mut self,
        try_body: &[Stmt],
        catch: Option<(Option<&Pattern>, &[Stmt])>,
        finally: Option<&[Stmt]>,
    ) -> CompileResult<()> {
        let saved_env_slot = self.alloc_slot();
        self.emit_gen_save_env(saved_env_slot);

        let catch_bb = catch.map(|_| self.new_gen_block());
        let finally_bb = self.new_gen_block();
        let after_bb = self.new_gen_block();

        let try_unwind = catch_bb.unwrap_or(finally_bb);

        // 1. Try body
        self.gen_targets.push(GenCtrlTarget::Unwind {
            unwind_pc: try_unwind,
        });
        self.compile_block_stmts(try_body)?;
        self.gen_targets.pop();
        self.emit_gen_goto(try_unwind);

        // 2. Catch block
        if let (Some((pat, cbody)), Some(cbb)) = (catch, catch_bb) {
            self.switch_gen_block(cbb);
            self.emit_gen_restore_env(saved_env_slot);

            let catch_run_bb = self.new_gen_block();
            let f_exiting = self.mc.import_rt(crate::rt_abi::RtFn::IsExiting);
            self.emit_slot_i32_get(self.gen_abrupt_slot);
            self.body.i32_const(ABRUPT_THROW);
            self.body.i32_eq();
            self.body.local_get(P_RT);
            self.body.call(f_exiting);
            self.body.i32_eqz();
            self.body.i32_and();
            self.body.if_void();
            self.wasm_depth += 1;
            self.emit_gen_goto(catch_run_bb);
            self.body.else_op();
            self.emit_gen_goto(finally_bb);
            self.body.end();
            self.wasm_depth -= 1;

            self.switch_gen_block(catch_run_bb);
            self.emit_slot_i32_set_const(self.gen_abrupt_slot, ABRUPT_NORMAL);

            let exc_slot = self.alloc_slot();
            let f_take = self.mc.import_rt(crate::rt_abi::RtFn::TakeException);
            self.body.local_get(P_RT);
            self.emit_abs_slot(exc_slot);
            self.body.call(f_take);

            self.gen_targets.push(GenCtrlTarget::Unwind {
                unwind_pc: finally_bb,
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
                        let slot = self.alloc_slot();
                        self.emit_store_undefined(slot);
                        self.declare_in_current_scope(
                            n,
                            VarStorage::Local {
                                slot,
                                wasm_local: None,
                                is_const: false,
                                tdz: false,
                            },
                        );
                    }
                }
                self.compile_pattern_bind(p, exc_slot, true)?;
                self.compile_block_stmts(cbody)?;
                self.pop_scope();
            } else {
                self.compile_block_stmts(cbody)?;
            }
            self.gen_targets.pop();
            self.emit_gen_goto(finally_bb);
        }

        // 3. Finally block (skipped on uncatchable `process.exit()`)
        self.switch_gen_block(finally_bb);
        self.emit_gen_restore_env(saved_env_slot);
        let fin_prop_bb = self.new_gen_block();
        if let Some(fbody) = finally {
            let fin_run_bb = self.new_gen_block();
            let f_exiting = self.mc.import_rt(crate::rt_abi::RtFn::IsExiting);
            self.emit_slot_i32_get(self.gen_abrupt_slot);
            self.body.i32_const(ABRUPT_THROW);
            self.body.i32_eq();
            self.body.local_get(P_RT);
            self.body.call(f_exiting);
            self.body.i32_and();
            self.body.if_void();
            self.wasm_depth += 1;
            self.emit_gen_goto(fin_prop_bb);
            self.body.else_op();
            self.emit_gen_goto(fin_run_bb);
            self.body.end();
            self.wasm_depth -= 1;

            self.switch_gen_block(fin_run_bb);
            let saved_abrupt_slot = self.alloc_slot();
            let saved_exc_slot = self.alloc_slot();
            let saved_ret_slot = self.alloc_slot();

            self.emit_slot_i32_get(self.gen_abrupt_slot);
            self.body.local_set(self.l_tmp_i32_a);
            self.emit_slot_i32_set_local(saved_abrupt_slot, self.l_tmp_i32_a);
            self.emit_copy_rel_to_rel(self.ret_tmp_slot, saved_ret_slot);

            self.body.local_get(self.l_tmp_i32_a);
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

            self.emit_slot_i32_set_const(self.gen_abrupt_slot, ABRUPT_NORMAL);

            let fin_end_bb = self.new_gen_block();
            self.gen_targets.push(GenCtrlTarget::Unwind {
                unwind_pc: fin_end_bb,
            });
            self.compile_block_stmts(fbody)?;
            self.gen_targets.pop();
            self.emit_gen_goto(fin_end_bb);

            self.switch_gen_block(fin_end_bb);
            self.emit_gen_restore_env(saved_env_slot);

            // If finally completed normally, restore previous abrupt completion + ret/exception.
            self.emit_slot_i32_get(self.gen_abrupt_slot);
            self.body.i32_eqz();
            self.body.if_void();
            self.wasm_depth += 1;
            self.emit_slot_i32_get(saved_abrupt_slot);
            self.body.local_set(self.l_tmp_i32_a);
            self.emit_slot_i32_set_local(self.gen_abrupt_slot, self.l_tmp_i32_a);
            self.emit_copy_rel_to_rel(saved_ret_slot, self.ret_tmp_slot);
            self.body.local_get(self.l_tmp_i32_a);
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
            self.emit_gen_goto(fin_prop_bb);
        } else {
            self.emit_gen_goto(fin_prop_bb);
        }

        self.switch_gen_block(fin_prop_bb);
        self.emit_gen_propagate_abrupt();
        self.emit_gen_goto(after_bb);

        self.switch_gen_block(after_bb);
        Ok(())
    }

    pub(super) fn compile_gen_break_continue(
        &mut self,
        label: Option<&str>,
        is_break: bool,
    ) -> CompileResult<()> {
        let mut first_unwind: Option<u32> = None;
        for t in self.gen_targets.iter().rev() {
            match t {
                GenCtrlTarget::Unwind { unwind_pc } => {
                    if first_unwind.is_none() {
                        first_unwind = Some(*unwind_pc);
                    }
                }
                GenCtrlTarget::Loop {
                    label: t_label,
                    break_pc,
                    continue_pc,
                    break_id,
                    continue_id,
                } => {
                    let matches = match label {
                        Some(l) => t_label.as_deref() == Some(l),
                        None => true,
                    };
                    if matches {
                        let (pc, jid) = if is_break {
                            (*break_pc, *break_id)
                        } else {
                            (*continue_pc, *continue_id)
                        };
                        if let Some(u_pc) = first_unwind {
                            self.emit_slot_i32_set_const(self.gen_abrupt_slot, jid);
                            self.emit_gen_goto(u_pc);
                        } else {
                            self.emit_gen_goto(pc);
                        }
                        return Ok(());
                    }
                }
                GenCtrlTarget::Switch {
                    label: t_label,
                    break_pc,
                    break_id,
                } if is_break => {
                    let matches = match label {
                        Some(l) => t_label.as_deref() == Some(l),
                        None => true,
                    };
                    if matches {
                        if let Some(u_pc) = first_unwind {
                            self.emit_slot_i32_set_const(self.gen_abrupt_slot, *break_id);
                            self.emit_gen_goto(u_pc);
                        } else {
                            self.emit_gen_goto(*break_pc);
                        }
                        return Ok(());
                    }
                }
                GenCtrlTarget::LabeledBlock {
                    label: t_label,
                    break_pc,
                    break_id,
                } if is_break && label == Some(t_label.as_str()) => {
                    if let Some(u_pc) = first_unwind {
                        self.emit_slot_i32_set_const(self.gen_abrupt_slot, *break_id);
                        self.emit_gen_goto(u_pc);
                    } else {
                        self.emit_gen_goto(*break_pc);
                    }
                    return Ok(());
                }
                _ => {}
            }
        }
        Err(CompileError::syntax("illegal break/continue target"))
    }

    pub(super) fn emit_gen_propagate_abrupt(&mut self) {
        self.emit_slot_i32_get(self.gen_abrupt_slot);
        self.body.if_void();
        self.wasm_depth += 1;

        let mut outer_unwind = self.gen_exit_pc;
        let mut direct_jumps: Vec<(i32, u32)> = Vec::new();
        for t in self.gen_targets.iter().rev() {
            match *t {
                GenCtrlTarget::Unwind { unwind_pc } => {
                    outer_unwind = unwind_pc;
                    break;
                }
                GenCtrlTarget::FuncExit { exit_pc } => {
                    outer_unwind = exit_pc;
                    break;
                }
                GenCtrlTarget::Loop {
                    break_pc,
                    continue_pc,
                    break_id,
                    continue_id,
                    ..
                } => {
                    direct_jumps.push((break_id, break_pc));
                    direct_jumps.push((continue_id, continue_pc));
                }
                GenCtrlTarget::Switch {
                    break_pc, break_id, ..
                }
                | GenCtrlTarget::LabeledBlock {
                    break_pc, break_id, ..
                } => {
                    direct_jumps.push((break_id, break_pc));
                }
            }
        }
        for (jid, jpc) in direct_jumps {
            self.emit_slot_i32_get(self.gen_abrupt_slot);
            self.body.i32_const(jid);
            self.body.i32_eq();
            self.body.if_void();
            self.wasm_depth += 1;
            self.emit_slot_i32_set_const(self.gen_abrupt_slot, ABRUPT_NORMAL);
            self.emit_gen_goto(jpc);
            self.body.end();
            self.wasm_depth -= 1;
        }
        self.emit_gen_goto(outer_unwind);
        self.body.end();
        self.wasm_depth -= 1;
    }

    /// Compiles an ES module body containing top-level `await` as a flat-CFG
    /// async state machine using the live module `JsEnv` (`P_ENV`).
    pub(super) fn compile_async_module_body(&mut self, stmts: &[Stmt]) -> CompileResult<()> {
        self.gen_this_slot = self.alloc_slot();
        self.gen_abrupt_slot = self.alloc_slot();
        self.gen_exit_pc = self.new_gen_block();
        self.gen_targets.push(GenCtrlTarget::FuncExit {
            exit_pc: self.gen_exit_pc,
        });
        let f_this = self.mc.import_rt(crate::rt_abi::RtFn::GenGetThis);
        self.body.local_get(P_RT);
        self.emit_p_this();
        self.emit_abs_slot(self.gen_this_slot);
        self.body.call(f_this);
        self.emit_slot_i32_set_const(self.gen_abrupt_slot, ABRUPT_NORMAL);

        let stmt_slot_mark = self.save_temps();
        for s in stmts {
            self.compile_stmt(s)?;
            // Module bindings live in `P_ENV`, so no temp or inner-block frame
            // slots remain live across top-level statement boundaries.
            self.next_slot = stmt_slot_mark;
        }

        self.gen_targets.pop();
        self.emit_store_undefined(self.ret_tmp_slot);
        self.emit_gen_goto(self.gen_exit_pc);

        self.switch_gen_block(self.gen_exit_pc);
        let f_complete = self.mc.import_rt(crate::rt_abi::RtFn::GenComplete);
        self.emit_slot_i32_get(self.gen_abrupt_slot);
        self.body.i32_const(ABRUPT_THROW);
        self.body.i32_eq();
        self.body.if_void();
        self.body.local_get(P_RT);
        self.body.local_get(self.l_frame_base);
        self.body.i32_store(2, 0);
        self.body.i32_const(1);
        self.body.return_op();
        self.body.end();

        self.body.local_get(P_RT);
        self.emit_p_this();
        self.emit_abs_slot(self.ret_tmp_slot);
        self.body.call(f_complete);
        self.body.local_get(P_RT);
        self.body.local_get(self.l_frame_base);
        self.body.i32_store(2, 0);
        self.body.i32_const(0);
        self.body.return_op();
        Ok(())
    }

    pub(super) fn validate_gen_block_count(&self) -> CompileResult<()> {
        const GEN_CHUNK_SIZE: usize = 256;
        const MAX_GEN_BLOCKS: usize = GEN_CHUNK_SIZE * GEN_CHUNK_SIZE;
        if self.gen_blocks.len() > MAX_GEN_BLOCKS {
            let msg = if self.is_async_module {
                "ES module with top-level await too complex"
            } else {
                "generator or async function too complex"
            };
            return Err(CompileError::syntax(msg.to_owned()));
        }
        Ok(())
    }

    /// Emits the state-machine `loop` + `br_table` dispatcher. Uses a flat
    /// single-level `br_table` for up to 256 basic blocks and a two-level
    /// 256x256 chunked `br_table` above that (supporting up to 65,536 basic
    /// blocks while keeping WASM structured control nesting well below 1,024).
    pub(super) fn emit_gen_dispatch_loop(&mut self) {
        const CHUNK_SIZE: usize = 256;
        let n = self.gen_blocks.len();
        self.body.loop_void();
        self.body.block_void(); // $step
        if n <= CHUNK_SIZE {
            for _ in 0..n {
                self.body.block_void();
            }
            let targets: Vec<u32> = (0..n as u32).collect();
            let default_target = (n - 1) as u32;
            self.body.local_get(self.l_gen_pc);
            self.body.br_table(&targets, default_target);
            for (k, block_code) in self.gen_blocks.iter().enumerate() {
                self.body.end(); // ends $b_k
                self.body.block_void(); // $bb_k (depth 0 inside block_code)
                self.body.append_raw(block_code);
                self.body.end(); // ends $bb_k
                self.body.br((n - 1 - k) as u32);
            }
        } else {
            let num_chunks = n.div_ceil(CHUNK_SIZE);
            for _ in 0..num_chunks {
                self.body.block_void();
            }
            let chunk_targets: Vec<u32> = (0..num_chunks as u32).collect();
            self.body.local_get(self.l_gen_pc);
            self.body.i32_const(8);
            self.body.i32_shr_u();
            self.body.br_table(&chunk_targets, (num_chunks - 1) as u32);
            for (c, chunk) in self.gen_blocks.chunks(CHUNK_SIZE).enumerate() {
                self.body.end(); // ends $c_c
                let m = chunk.len();
                for _ in 0..m {
                    self.body.block_void();
                }
                let inner_targets: Vec<u32> = (0..m as u32).collect();
                self.body.local_get(self.l_gen_pc);
                self.body.i32_const((CHUNK_SIZE - 1) as i32);
                self.body.i32_and();
                self.body.br_table(&inner_targets, (m - 1) as u32);
                let outer_rem = num_chunks - 1 - c;
                for (j, block_code) in chunk.iter().enumerate() {
                    self.body.end(); // ends $b_j
                    self.body.block_void(); // $bb_{c*256 + j}
                    self.body.append_raw(block_code);
                    self.body.end(); // ends $bb
                    self.body.br((m - 1 - j + outer_rem) as u32);
                }
            }
        }
        self.body.end(); // ends $step
        self.body.br(0); // back to $dispatch
        self.body.end(); // ends $dispatch
    }

    pub(super) fn compile_await(&mut self, expr: &Expr, dst: u32) -> CompileResult<()> {
        if !self.is_async {
            return Err(CompileError::syntax(
                "await expression is only valid inside an async function".to_owned(),
            ));
        }
        let val_slot = self.alloc_slot();
        self.compile_expr(expr, val_slot)?;
        self.emit_await_slot(val_slot, dst);
        Ok(())
    }

    pub(super) fn compile_yield(
        &mut self,
        arg: Option<&Expr>,
        delegate: bool,
        dst: u32,
    ) -> CompileResult<()> {
        if !self.is_generator {
            return Err(CompileError::syntax(
                "yield expression is only valid inside a generator".to_owned(),
            ));
        }
        if !delegate {
            let val_slot = self.alloc_slot();
            if let Some(e) = arg {
                self.compile_expr(e, val_slot)?;
            } else {
                self.emit_store_undefined(val_slot);
            }
            // Per ECMA-262 15.6.5, `yield expr` in `async function*` awaits `expr` before yielding.
            if self.is_async {
                self.emit_await_slot(val_slot, val_slot);
            }
            let resume_bb = self.new_gen_block();
            self.emit_gen_suspend(val_slot, resume_bb, SuspendKind::Yield);

            self.switch_gen_block(resume_bb);
            let f_info = self.mc.import_rt(crate::rt_abi::RtFn::GenResumeInfo);
            self.body.local_get(P_RT);
            self.emit_p_this();
            self.emit_abs_slot(dst);
            self.body.call(f_info);
            self.body.local_set(self.l_tmp_i32_a);

            // kind == 1 => Return(v)
            if self.is_async {
                // AsyncGeneratorUnwrapYieldResumption: await the `.return(v)` argument BEFORE
                // unwinding `finally` blocks (if it rejects, throws into enclosing try/catch!).
                let return_bb = self.new_gen_block();
                let check_throw_bb = self.new_gen_block();
                self.body.local_get(self.l_tmp_i32_a);
                self.body.i32_const(1);
                self.body.i32_eq();
                self.body.if_void();
                self.wasm_depth += 1;
                self.emit_gen_goto(return_bb);
                self.body.else_op();
                self.emit_gen_goto(check_throw_bb);
                self.body.end();
                self.wasm_depth -= 1;

                self.switch_gen_block(return_bb);
                self.emit_await_slot(dst, self.ret_tmp_slot);
                self.emit_slot_i32_set_const(self.gen_abrupt_slot, ABRUPT_RETURN);
                let unwind_pc = self.nearest_gen_unwind_pc();
                self.emit_gen_goto(unwind_pc);

                self.switch_gen_block(check_throw_bb);
                self.body.local_get(P_RT);
                self.emit_p_this();
                self.emit_abs_slot(dst);
                self.body.call(f_info);
                self.body.i32_const(2);
                self.body.i32_eq();
                self.body.if_void();
                self.wasm_depth += 1;
                self.emit_slot_i32_set_const(self.gen_abrupt_slot, ABRUPT_THROW);
                let unwind_pc = self.nearest_gen_unwind_pc();
                self.emit_gen_goto(unwind_pc);
                self.body.end();
                self.wasm_depth -= 1;
            } else {
                self.body.local_get(self.l_tmp_i32_a);
                self.body.i32_const(1);
                self.body.i32_eq();
                self.body.if_void();
                self.wasm_depth += 1;
                self.emit_copy_rel_to_rel(dst, self.ret_tmp_slot);
                self.emit_slot_i32_set_const(self.gen_abrupt_slot, ABRUPT_RETURN);
                let unwind_pc = self.nearest_gen_unwind_pc();
                self.emit_gen_goto(unwind_pc);
                self.body.end();
                self.wasm_depth -= 1;

                // kind == 2 => Throw(e) (`pending_exception` already set by `js_rt_gen_resume_info`)
                self.body.local_get(self.l_tmp_i32_a);
                self.body.i32_const(2);
                self.body.i32_eq();
                self.body.if_void();
                self.wasm_depth += 1;
                self.emit_slot_i32_set_const(self.gen_abrupt_slot, ABRUPT_THROW);
                let unwind_pc = self.nearest_gen_unwind_pc();
                self.emit_gen_goto(unwind_pc);
                self.body.end();
                self.wasm_depth -= 1;
            }
            return Ok(());
        }

        // `yield* expr` (ECMA-262 15.5.5)
        let expr = arg.ok_or_else(|| CompileError::syntax("yield* requires an expression"))?;
        if self.is_async {
            return self.compile_async_yield_star(expr, dst);
        }
        let rhs_slot = self.alloc_slot();
        let iter_slot = self.alloc_slot();
        let next_slot = self.alloc_slot();
        let send_slot = self.alloc_slot();
        let kind_slot = self.alloc_slot();
        let out_slot = self.alloc_slot();
        self.compile_expr(expr, rhs_slot)?;

        let f_open = self.mc.import_rt(crate::rt_abi::RtFn::IterOpen);
        self.body.local_get(P_RT);
        self.emit_abs_slot(rhs_slot);
        self.emit_abs_slot(iter_slot);
        self.emit_abs_slot(next_slot);
        self.body.call(f_open);
        self.emit_check_throw();

        self.emit_store_undefined(send_slot);
        self.emit_slot_i32_set_const(kind_slot, 0);

        let step_bb = self.new_gen_block();
        let resume_bb = self.new_gen_block();
        let after_bb = self.new_gen_block();
        self.emit_gen_goto(step_bb);

        self.switch_gen_block(step_bb);
        let f_dstep = self.mc.import_rt(crate::rt_abi::RtFn::GenDelegateStep);
        self.body.local_get(P_RT);
        self.emit_abs_slot(iter_slot);
        self.emit_abs_slot(next_slot);
        self.emit_slot_i32_get(kind_slot);
        self.emit_abs_slot(send_slot);
        self.emit_abs_slot(out_slot);
        self.body.call(f_dstep);
        self.body.local_set(self.l_tmp_i32_a);

        // 0 => delegate yielded -> suspend outer generator with raw IteratorResult
        self.body.local_get(self.l_tmp_i32_a);
        self.body.i32_eqz();
        self.body.if_void();
        self.wasm_depth += 1;
        self.emit_gen_suspend(out_slot, resume_bb, SuspendKind::YieldRaw);
        self.body.end();
        self.wasm_depth -= 1;

        // 1 => delegate completed normally -> `yield*` expression result is `out_slot`
        self.body.local_get(self.l_tmp_i32_a);
        self.body.i32_const(1);
        self.body.i32_eq();
        self.body.if_void();
        self.wasm_depth += 1;
        self.emit_copy_rel_to_rel(out_slot, dst);
        self.emit_gen_goto(after_bb);
        self.body.end();
        self.wasm_depth -= 1;

        // 2 => threw -> unwind outer generator
        self.body.local_get(self.l_tmp_i32_a);
        self.body.i32_const(2);
        self.body.i32_eq();
        self.body.if_void();
        self.wasm_depth += 1;
        self.emit_slot_i32_set_const(self.gen_abrupt_slot, ABRUPT_THROW);
        let unwind_pc = self.nearest_gen_unwind_pc();
        self.emit_gen_goto(unwind_pc);
        self.body.end();
        self.wasm_depth -= 1;

        // 3 => delegate completed via `.return()` -> outer generator returns `out_slot`
        self.emit_copy_rel_to_rel(out_slot, self.ret_tmp_slot);
        self.emit_slot_i32_set_const(self.gen_abrupt_slot, ABRUPT_RETURN);
        let unwind_pc = self.nearest_gen_unwind_pc();
        self.emit_gen_goto(unwind_pc);

        self.switch_gen_block(resume_bb);
        let f_info = self.mc.import_rt(crate::rt_abi::RtFn::GenResumeInfo);
        self.body.local_get(P_RT);
        self.emit_p_this();
        self.emit_abs_slot(send_slot);
        self.body.call(f_info);
        self.body.local_set(self.l_tmp_i32_a);
        self.emit_slot_i32_set_local(kind_slot, self.l_tmp_i32_a);
        self.emit_gen_goto(step_bb);

        self.switch_gen_block(after_bb);
        Ok(())
    }

    /// Compiles ES2018 `yield* expr` inside an `async function*` (ECMA-262 15.5.5).
    pub(super) fn compile_async_yield_star(&mut self, expr: &Expr, dst: u32) -> CompileResult<()> {
        let rhs_slot = self.alloc_slot();
        let iter_slot = self.alloc_slot();
        let next_slot = self.alloc_slot();
        let send_slot = self.alloc_slot();
        let kind_slot = self.alloc_slot();
        let res_slot = self.alloc_slot();
        let out_slot = self.alloc_slot();
        let is_ret_slot = self.alloc_slot();
        self.compile_expr(expr, rhs_slot)?;

        let f_open = self.mc.import_rt(crate::rt_abi::RtFn::AsyncIterOpen);
        self.body.local_get(P_RT);
        self.emit_abs_slot(rhs_slot);
        self.emit_abs_slot(iter_slot);
        self.emit_abs_slot(next_slot);
        self.body.call(f_open);
        self.emit_check_throw();

        self.emit_store_undefined(send_slot);
        self.emit_slot_i32_set_const(kind_slot, 0);

        let step_bb = self.new_gen_block();
        let await_res_bb = self.new_gen_block();
        let await_send_ret_bb = self.new_gen_block();
        let await_close_throw_bb = self.new_gen_block();
        let resume_bb = self.new_gen_block();
        let after_bb = self.new_gen_block();
        self.emit_gen_goto(step_bb);

        self.switch_gen_block(step_bb);
        let f_dcall = self.mc.import_rt(crate::rt_abi::RtFn::AsyncDelegateCall);
        self.body.local_get(P_RT);
        self.emit_abs_slot(iter_slot);
        self.emit_abs_slot(next_slot);
        self.emit_slot_i32_get(kind_slot);
        self.emit_abs_slot(send_slot);
        self.emit_abs_slot(res_slot);
        self.body.call(f_dcall);
        self.body.local_set(self.l_tmp_i32_a);

        // 0 => Next/Throw called -> await res_slot (is_ret = 0)
        self.body.local_get(self.l_tmp_i32_a);
        self.body.i32_eqz();
        self.body.if_void();
        self.wasm_depth += 1;
        self.emit_slot_i32_set_const(is_ret_slot, 0);
        self.emit_gen_goto(await_res_bb);
        self.body.end();
        self.wasm_depth -= 1;

        // 1 => Return called -> await res_slot (is_ret = 1)
        self.body.local_get(self.l_tmp_i32_a);
        self.body.i32_const(1);
        self.body.i32_eq();
        self.body.if_void();
        self.wasm_depth += 1;
        self.emit_slot_i32_set_const(is_ret_slot, 1);
        self.emit_gen_goto(await_res_bb);
        self.body.end();
        self.wasm_depth -= 1;

        // 2 => threw synchronously -> unwind outer generator
        self.body.local_get(self.l_tmp_i32_a);
        self.body.i32_const(2);
        self.body.i32_eq();
        self.body.if_void();
        self.wasm_depth += 1;
        self.emit_slot_i32_set_const(self.gen_abrupt_slot, ABRUPT_THROW);
        let unwind_pc = self.nearest_gen_unwind_pc();
        self.emit_gen_goto(unwind_pc);
        self.body.end();
        self.wasm_depth -= 1;

        // 3 => Return with no inner `return` method -> await send_slot and return
        self.body.local_get(self.l_tmp_i32_a);
        self.body.i32_const(3);
        self.body.i32_eq();
        self.body.if_void();
        self.wasm_depth += 1;
        self.emit_gen_goto(await_send_ret_bb);
        self.body.end();
        self.wasm_depth -= 1;

        // 4 => Throw with no inner `throw`, started AsyncIteratorClose -> await res_slot then throw TypeError
        self.emit_gen_goto(await_close_throw_bb);

        // Path 0/1: await inner result, unpack done/value, either finish or yield value.
        self.switch_gen_block(await_res_bb);
        self.emit_await_slot(res_slot, res_slot);
        let f_unpack = self.mc.import_rt(crate::rt_abi::RtFn::IterUnpack);
        self.body.local_get(P_RT);
        self.emit_abs_slot(res_slot);
        self.emit_abs_slot(out_slot);
        self.body.i32_const(1); // read_val_on_done = 1
        self.body.call(f_unpack);
        self.body.local_set(self.l_tmp_i32_a);

        // 2 => unpack threw
        self.body.local_get(self.l_tmp_i32_a);
        self.body.i32_const(2);
        self.body.i32_eq();
        self.body.if_void();
        self.wasm_depth += 1;
        self.emit_slot_i32_set_const(self.gen_abrupt_slot, ABRUPT_THROW);
        let unwind_pc = self.nearest_gen_unwind_pc();
        self.emit_gen_goto(unwind_pc);
        self.body.end();
        self.wasm_depth -= 1;

        // 1 => done
        self.body.local_get(self.l_tmp_i32_a);
        self.body.i32_const(1);
        self.body.i32_eq();
        self.body.if_void();
        self.wasm_depth += 1;
        self.emit_slot_i32_get(is_ret_slot);
        self.body.if_void();
        self.wasm_depth += 1;
        self.emit_copy_rel_to_rel(out_slot, self.ret_tmp_slot);
        self.emit_slot_i32_set_const(self.gen_abrupt_slot, ABRUPT_RETURN);
        let unwind_pc = self.nearest_gen_unwind_pc();
        self.emit_gen_goto(unwind_pc);
        self.body.else_op();
        self.emit_copy_rel_to_rel(out_slot, dst);
        self.emit_gen_goto(after_bb);
        self.body.end();
        self.wasm_depth -= 1;
        self.body.end();
        self.wasm_depth -= 1;

        // 0 => not done -> yield `out_slot` directly (ES2019+: no extra await on inner value)
        self.emit_gen_suspend(out_slot, resume_bb, SuspendKind::Yield);

        // Path 3: inner iterator lacks `.return()` -> await `send_slot` and return from outer generator.
        self.switch_gen_block(await_send_ret_bb);
        self.emit_await_slot(send_slot, self.ret_tmp_slot);
        self.emit_slot_i32_set_const(self.gen_abrupt_slot, ABRUPT_RETURN);
        let unwind_pc = self.nearest_gen_unwind_pc();
        self.emit_gen_goto(unwind_pc);

        // Path 4: inner iterator lacks `.throw()` -> finish AsyncIteratorClose then throw TypeError.
        self.switch_gen_block(await_close_throw_bb);
        self.emit_await_slot(res_slot, res_slot);
        let f_check_obj = self.mc.import_rt(crate::rt_abi::RtFn::CheckIsObject);
        self.body.local_get(P_RT);
        self.emit_abs_slot(res_slot);
        self.body.call(f_check_obj);
        self.emit_check_throw();
        let f_no_throw = self.mc.import_rt(crate::rt_abi::RtFn::ThrowNoIterThrow);
        self.body.local_get(P_RT);
        self.body.call(f_no_throw);
        self.emit_slot_i32_set_const(self.gen_abrupt_slot, ABRUPT_THROW);
        let unwind_pc = self.nearest_gen_unwind_pc();
        self.emit_gen_goto(unwind_pc);

        // Resumed after yielding a delegated value.
        self.switch_gen_block(resume_bb);
        let f_info = self.mc.import_rt(crate::rt_abi::RtFn::GenResumeInfo);
        self.body.local_get(P_RT);
        self.emit_p_this();
        self.emit_abs_slot(send_slot);
        self.body.call(f_info);
        self.body.local_set(self.l_tmp_i32_a);
        self.emit_slot_i32_set_local(kind_slot, self.l_tmp_i32_a);
        self.emit_gen_goto(step_bb);

        self.switch_gen_block(after_bb);
        Ok(())
    }
}
