//! Unified IR emitters for member reads, update operators (`++`/`--`), and
//! simple, compound, logical, private, and destructuring assignments.

use crate::ast::{AssignOp, AssignTarget, BinOp, Expr, MemberProp, Pattern, UpdateOp};
use crate::error::{CompileError, CompileResult};
use crate::value::{V_INT_LO, V_TAG_BASE};

use super::super::capture::is_anonymous_fn_def;
use super::super::fast_ops::{compound_fast_binop, emit_f64_arith_op};
use super::super::ir::{IrArena, IrId, ValRepr};
use super::super::{FuncCompiler, P_RT, VarStorage};
use super::emit_i32_bitop;

impl<'a, 'b> FuncCompiler<'a, 'b> {
    pub(in super::super) fn emit_member_get(
        &mut self,
        obj_slot: u32,
        prop: &MemberProp,
        dst: u32,
    ) -> CompileResult<()> {
        match prop {
            MemberProp::Named(name) => {
                let sym = self.mc.intern_sym(name);
                self.emit_get_prop_ic(obj_slot, sym, dst);
                Ok(())
            }
            MemberProp::Computed(key_expr) => {
                let key_slot = self.alloc_slot();
                self.compile_expr(key_expr, key_slot)?;
                self.emit_get_elem_fast(obj_slot, key_slot, dst);
                Ok(())
            }
            MemberProp::Private(name) => {
                let priv_slot = self.alloc_slot();
                self.emit_var_get(&format!("\0priv:{name}"), priv_slot)?;
                let f = self.mc.import_rt(crate::rt_abi::RtFn::PrivateGet);
                self.body.local_get(P_RT);
                self.emit_abs_slot(obj_slot);
                self.emit_abs_slot(priv_slot);
                self.emit_abs_slot(dst);
                self.body.call(f);
                self.emit_check_throw();
                Ok(())
            }
        }
    }

    pub(super) fn emit_ir_update(
        &mut self,
        op: UpdateOp,
        prefix: bool,
        target: &AssignTarget,
        storage: Option<VarStorage>,
        want: ValRepr,
    ) -> CompileResult<()> {
        if want == ValRepr::Discard
            && !self.is_suspendable()
            && let AssignTarget::Ident(name) = target
            && self.try_emit_update_ident_discard(op, name, storage)
        {
            return Ok(());
        }

        let delta = if op == UpdateOp::Inc { 1.0 } else { -1.0 };
        self.with_dst_slot(want, |this, dst_slot| {
            let old_num = this.alloc_slot();
            let new_num = this.alloc_slot();

            match target {
                AssignTarget::Ident(name) => {
                    this.emit_var_get(name, old_num)?;
                    this.emit_to_number_and_add(old_num, new_num, delta);
                    this.emit_var_set(name, new_num)?;
                    this.emit_copy_rel_to_rel(if prefix { new_num } else { old_num }, dst_slot);
                }
                AssignTarget::Member { obj, prop } => {
                    // Evaluate obj and key ONCE (single-eval LHS per ECMA-262).
                    let obj_slot = this.alloc_slot();
                    this.compile_expr(obj, obj_slot)?;
                    match prop {
                        MemberProp::Named(name) => {
                            let sym = this.mc.intern_sym(name);
                            this.emit_get_prop_ic(obj_slot, sym, old_num);
                            this.emit_to_number_and_add(old_num, new_num, delta);
                            this.emit_set_prop_ic(obj_slot, sym, new_num);
                        }
                        MemberProp::Computed(key_expr) => {
                            let key_slot = this.alloc_slot();
                            this.compile_expr(key_expr, key_slot)?;
                            this.emit_get_elem_fast(obj_slot, key_slot, old_num);
                            this.emit_to_number_and_add(old_num, new_num, delta);
                            this.emit_set_elem_fast(obj_slot, key_slot, new_num);
                        }
                        MemberProp::Private(name) => {
                            let priv_slot = this.alloc_slot();
                            this.emit_var_get(&format!("\0priv:{name}"), priv_slot)?;
                            let f_get = this.mc.import_rt(crate::rt_abi::RtFn::PrivateGet);
                            this.body.local_get(P_RT);
                            this.emit_abs_slot(obj_slot);
                            this.emit_abs_slot(priv_slot);
                            this.emit_abs_slot(old_num);
                            this.body.call(f_get);
                            this.emit_check_throw();

                            this.emit_to_number_and_add(old_num, new_num, delta);

                            let f_set = this.mc.import_rt(crate::rt_abi::RtFn::PrivateSet);
                            this.body.local_get(P_RT);
                            this.emit_abs_slot(obj_slot);
                            this.emit_abs_slot(priv_slot);
                            this.emit_abs_slot(new_num);
                            this.body.call(f_set);
                            this.emit_check_throw();
                        }
                    }
                    this.emit_copy_rel_to_rel(if prefix { new_num } else { old_num }, dst_slot);
                }
                AssignTarget::Pattern(_) => {
                    return Err(CompileError::syntax("invalid update target"));
                }
            }
            Ok(())
        })
    }

    fn emit_to_number_and_add(&mut self, old_slot: u32, new_slot: u32, delta: f64) {
        let o_off = old_slot * 8;
        let n_off = new_slot * 8;
        let is_inc = delta > 0.0;
        let limit = if is_inc { u64::MAX } else { V_INT_LO };

        self.body.local_get(self.l_faddr);
        self.body.i64_load(3, o_off);
        self.body.local_tee(self.l_tmp_i64_a);
        // Fast path 1: Int50 not at boundary -> raw bits ± 1!
        self.body.i64_const(V_INT_LO as i64);
        self.body.i64_ge_u();
        self.body.local_get(self.l_tmp_i64_a);
        self.body.i64_const(limit as i64);
        self.body.i64_ne();
        self.body.i32_and();
        self.body.if_void();
        self.wasm_depth += 1;
        self.body.local_get(self.l_faddr);
        self.body.local_get(self.l_tmp_i64_a);
        self.body.i64_const(if is_inc { 1 } else { -1 });
        self.body.i64_add();
        self.body.i64_store(3, n_off);
        self.body.else_op();
        // Fast path 2: unbiased f64
        self.body.local_get(self.l_tmp_i64_a);
        self.body.i64_const(V_TAG_BASE as i64);
        self.body.i64_lt_u();
        self.body.if_void();
        self.wasm_depth += 1;
        self.body.local_get(self.l_faddr);
        self.body.local_get(self.l_faddr);
        self.body.f64_load(3, o_off);
        self.body.f64_const(delta);
        self.body.f64_add();
        self.body.f64_store(3, n_off);
        self.body.else_op();
        // Slow path: coerce non-number or handle Int50 boundary overflow
        let f_inc = self.mc.import_rt(crate::rt_abi::RtFn::IncDec);
        self.body.local_get(P_RT);
        self.emit_abs_slot(old_slot);
        self.emit_abs_slot(new_slot);
        self.body.i32_const(if is_inc { 1 } else { -1 });
        self.body.call(f_inc);
        self.emit_check_throw();
        self.body.end();
        self.wasm_depth -= 1;
        self.body.end();
        self.wasm_depth -= 1;
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn emit_ir_assign_ident(
        &mut self,
        arena: &IrArena<'_>,
        op: AssignOp,
        name: &str,
        storage: Option<VarStorage>,
        right: IrId,
        right_ast: &Expr,
        want: ValRepr,
    ) -> CompileResult<()> {
        if want == ValRepr::Discard
            && !self.is_suspendable()
            && (op != AssignOp::Assign || !is_anonymous_fn_def(right_ast))
            && self.try_emit_assign_ident_discard(arena, op, name, storage, right)?
        {
            return Ok(());
        }

        self.with_dst_slot(want, |this, dst_slot| {
            if op == AssignOp::Assign {
                this.compile_expr_named(right_ast, dst_slot, name)?;
                this.emit_var_set(name, dst_slot)
            } else {
                let cur_slot = this.alloc_slot();
                let rhs_slot = this.alloc_slot();
                this.emit_var_get(name, cur_slot)?;
                this.emit_compound_rhs(
                    op,
                    cur_slot,
                    right_ast,
                    rhs_slot,
                    dst_slot,
                    |this, val_slot| this.emit_var_set(name, val_slot),
                )
            }
        })
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn emit_ir_assign_member_named(
        &mut self,
        arena: &IrArena<'_>,
        op: AssignOp,
        obj: IrId,
        obj_ast: &Expr,
        name: &str,
        right: IrId,
        right_ast: &Expr,
        want: ValRepr,
    ) -> CompileResult<()> {
        if want == ValRepr::Discard
            && !self.is_suspendable()
            && (op == AssignOp::Assign || compound_fast_binop(op).is_some())
        {
            return self
                .emit_assign_member_named_discard(arena, op, obj, obj_ast, name, right, right_ast);
        }

        self.with_dst_slot(want, |this, dst_slot| {
            let obj_slot = this.alloc_slot();
            this.emit_ir(arena, obj, ValRepr::Slot(obj_slot))?;
            let sym = this.mc.intern_sym(name);
            if op == AssignOp::Assign {
                this.emit_ir(arena, right, ValRepr::Slot(dst_slot))?;
                this.emit_set_prop_ic(obj_slot, sym, dst_slot);
                Ok(())
            } else {
                let cur_slot = this.alloc_slot();
                let rhs_slot = this.alloc_slot();
                this.emit_get_prop_ic(obj_slot, sym, cur_slot);
                this.emit_compound_rhs(
                    op,
                    cur_slot,
                    right_ast,
                    rhs_slot,
                    dst_slot,
                    |this, val_slot| {
                        this.emit_set_prop_ic(obj_slot, sym, val_slot);
                        Ok(())
                    },
                )
            }
        })
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn emit_ir_assign_member_computed(
        &mut self,
        arena: &IrArena<'_>,
        op: AssignOp,
        obj: IrId,
        key: IrId,
        right: IrId,
        right_ast: &Expr,
        want: ValRepr,
    ) -> CompileResult<()> {
        if want == ValRepr::Discard && !self.is_suspendable() && op == AssignOp::Assign {
            return self.emit_assign_member_computed_discard(arena, obj, key, right);
        }

        self.with_dst_slot(want, |this, dst_slot| {
            let obj_slot = this.alloc_slot();
            let key_slot = this.alloc_slot();
            this.emit_ir(arena, obj, ValRepr::Slot(obj_slot))?;
            this.emit_ir(arena, key, ValRepr::Slot(key_slot))?;
            if op == AssignOp::Assign {
                this.emit_ir(arena, right, ValRepr::Slot(dst_slot))?;
                this.emit_set_elem_fast(obj_slot, key_slot, dst_slot);
                Ok(())
            } else {
                let cur_slot = this.alloc_slot();
                let rhs_slot = this.alloc_slot();
                this.emit_get_elem_fast(obj_slot, key_slot, cur_slot);
                this.emit_compound_rhs(
                    op,
                    cur_slot,
                    right_ast,
                    rhs_slot,
                    dst_slot,
                    |this, val_slot| {
                        this.emit_set_elem_fast(obj_slot, key_slot, val_slot);
                        Ok(())
                    },
                )
            }
        })
    }

    pub(super) fn emit_ir_assign_member_private(
        &mut self,
        op: AssignOp,
        obj_ast: &Expr,
        name: &str,
        right_ast: &Expr,
        want: ValRepr,
    ) -> CompileResult<()> {
        self.with_dst_slot(want, |this, dst_slot| {
            let obj_slot = this.alloc_slot();
            let priv_slot = this.alloc_slot();
            this.compile_expr(obj_ast, obj_slot)?;
            this.emit_var_get(&format!("\0priv:{name}"), priv_slot)?;
            if op == AssignOp::Assign {
                this.compile_expr(right_ast, dst_slot)?;
                let f = this.mc.import_rt(crate::rt_abi::RtFn::PrivateSet);
                this.body.local_get(P_RT);
                this.emit_abs_slot(obj_slot);
                this.emit_abs_slot(priv_slot);
                this.emit_abs_slot(dst_slot);
                this.body.call(f);
                this.emit_check_throw();
                Ok(())
            } else {
                let cur_slot = this.alloc_slot();
                let rhs_slot = this.alloc_slot();
                let f_get = this.mc.import_rt(crate::rt_abi::RtFn::PrivateGet);
                this.body.local_get(P_RT);
                this.emit_abs_slot(obj_slot);
                this.emit_abs_slot(priv_slot);
                this.emit_abs_slot(cur_slot);
                this.body.call(f_get);
                this.emit_check_throw();

                this.emit_compound_rhs(
                    op,
                    cur_slot,
                    right_ast,
                    rhs_slot,
                    dst_slot,
                    |this, val_slot| {
                        let f_set = this.mc.import_rt(crate::rt_abi::RtFn::PrivateSet);
                        this.body.local_get(P_RT);
                        this.emit_abs_slot(obj_slot);
                        this.emit_abs_slot(priv_slot);
                        this.emit_abs_slot(val_slot);
                        this.body.call(f_set);
                        this.emit_check_throw();
                        Ok(())
                    },
                )
            }
        })
    }

    pub(super) fn emit_ir_assign_pattern(
        &mut self,
        op: AssignOp,
        pat: &Pattern,
        right_ast: &Expr,
        want: ValRepr,
    ) -> CompileResult<()> {
        if op != AssignOp::Assign {
            return Err(CompileError::syntax("invalid compound assignment target"));
        }
        self.with_dst_slot(want, |this, dst_slot| {
            this.compile_expr(right_ast, dst_slot)?;
            this.compile_pattern_bind(pat, dst_slot, false)
        })
    }

    fn emit_compound_rhs<F>(
        &mut self,
        op: AssignOp,
        cur_slot: u32,
        right: &Expr,
        rhs_slot: u32,
        dst: u32,
        mut store: F,
    ) -> CompileResult<()>
    where
        F: FnMut(&mut Self, u32) -> CompileResult<()>,
    {
        match op {
            AssignOp::And | AssignOp::Or | AssignOp::Nullish => {
                self.emit_copy_rel_to_rel(cur_slot, dst);
                if self.is_suspendable() {
                    let rhs_bb = self.new_gen_block();
                    let join_bb = self.new_gen_block();
                    match op {
                        AssignOp::And => {
                            self.emit_to_bool_i32(dst);
                        }
                        AssignOp::Or => {
                            self.emit_to_bool_i32(dst);
                            self.body.i32_eqz();
                        }
                        AssignOp::Nullish => {
                            self.emit_is_nullish_i32(dst);
                        }
                        _ => unreachable!(),
                    }
                    self.body.if_void();
                    self.wasm_depth += 1;
                    self.emit_gen_goto(rhs_bb);
                    self.body.else_op();
                    self.emit_gen_goto(join_bb);
                    self.body.end();
                    self.wasm_depth -= 1;

                    self.switch_gen_block(rhs_bb);
                    self.compile_expr(right, dst)?;
                    store(self, dst)?;
                    self.emit_gen_goto(join_bb);

                    self.switch_gen_block(join_bb);
                } else {
                    match op {
                        AssignOp::And => {
                            self.emit_to_bool_i32(dst);
                        }
                        AssignOp::Or => {
                            self.emit_to_bool_i32(dst);
                            self.body.i32_eqz();
                        }
                        AssignOp::Nullish => {
                            self.emit_is_nullish_i32(dst);
                        }
                        _ => unreachable!(),
                    }
                    self.body.if_void();
                    self.wasm_depth += 1;
                    self.compile_expr(right, dst)?;
                    store(self, dst)?;
                    self.body.end();
                    self.wasm_depth -= 1;
                }
            }
            other => {
                let bin = match other {
                    AssignOp::Add => BinOp::Add,
                    AssignOp::Sub => BinOp::Sub,
                    AssignOp::Mul => BinOp::Mul,
                    AssignOp::Div => BinOp::Div,
                    AssignOp::Mod => BinOp::Mod,
                    AssignOp::Pow => BinOp::Pow,
                    AssignOp::BitAnd => BinOp::BitAnd,
                    AssignOp::BitOr => BinOp::BitOr,
                    AssignOp::BitXor => BinOp::BitXor,
                    AssignOp::Shl => BinOp::Shl,
                    AssignOp::Shr => BinOp::Shr,
                    AssignOp::UShr => BinOp::UShr,
                    _ => unreachable!(),
                };
                self.compile_expr(right, rhs_slot)?;
                self.emit_binop_slot(bin, cur_slot, rhs_slot, dst);
                store(self, dst)?;
            }
        }
        Ok(())
    }

    pub(in super::super) fn compile_assign_target_store(
        &mut self,
        target: &AssignTarget,
        src: u32,
    ) -> CompileResult<()> {
        match target {
            AssignTarget::Ident(name) => self.emit_var_set(name, src),
            AssignTarget::Pattern(pat) => self.compile_pattern_bind(pat, src, false),
            AssignTarget::Member { obj, prop } => {
                let obj_slot = self.alloc_slot();
                self.compile_expr(obj, obj_slot)?;
                match prop {
                    MemberProp::Named(name) => {
                        let sym = self.mc.intern_sym(name);
                        self.emit_set_prop_ic(obj_slot, sym, src);
                    }
                    MemberProp::Computed(key_expr) => {
                        let key_slot = self.alloc_slot();
                        self.compile_expr(key_expr, key_slot)?;
                        self.emit_set_elem_fast(obj_slot, key_slot, src);
                    }
                    MemberProp::Private(name) => {
                        let priv_slot = self.alloc_slot();
                        self.emit_var_get(&format!("\0priv:{name}"), priv_slot)?;
                        let f = self.mc.import_rt(crate::rt_abi::RtFn::PrivateSet);
                        self.body.local_get(P_RT);
                        self.emit_abs_slot(obj_slot);
                        self.emit_abs_slot(priv_slot);
                        self.emit_abs_slot(src);
                        self.body.call(f);
                        self.emit_check_throw();
                    }
                }
                Ok(())
            }
        }
    }

    // -----------------------------------------------------------------------
    // Discarded Update & Assignment Zero-Temp Fast Paths
    // -----------------------------------------------------------------------

    fn try_emit_update_ident_discard(
        &mut self,
        op: UpdateOp,
        name: &str,
        storage: Option<VarStorage>,
    ) -> bool {
        let Some(st) = storage else {
            return false;
        };
        let is_inc = op == UpdateOp::Inc;
        match st {
            VarStorage::UnboxedInt {
                wasm_local,
                is_const: false,
            } => {
                self.body.local_get(wasm_local);
                self.body.i64_const(if is_inc { 1 } else { -1 });
                self.body.i64_add();
                self.body.local_set(wasm_local);
                true
            }
            VarStorage::UnboxedF64 {
                wasm_local,
                is_const: false,
            } => {
                self.body.local_get(wasm_local);
                self.body.f64_const(if is_inc { 1.0 } else { -1.0 });
                self.body.f64_add();
                self.body.local_set(wasm_local);
                true
            }
            VarStorage::Local {
                slot,
                wasm_local: Some(loc),
                is_const: false,
                tdz,
            } => {
                let delta = if is_inc { 1.0 } else { -1.0 };
                let limit = if is_inc { u64::MAX } else { V_INT_LO };
                if tdz {
                    self.emit_tdz_check_local(name, loc);
                }
                // Fast path 1: Int50 not at boundary -> raw bits ± 1 in register!
                self.body.local_get(loc);
                self.body.i64_const(V_INT_LO as i64);
                self.body.i64_ge_u();
                self.body.local_get(loc);
                self.body.i64_const(limit as i64);
                self.body.i64_ne();
                self.body.i32_and();
                self.body.if_void();
                self.wasm_depth += 1;
                self.body.local_get(loc);
                self.body.i64_const(if is_inc { 1 } else { -1 });
                self.body.i64_add();
                self.emit_write_local_from_stack(slot, Some(loc));
                self.body.else_op();
                // Fast path 2: unbiased f64
                self.body.local_get(loc);
                self.body.i64_const(V_TAG_BASE as i64);
                self.body.i64_lt_u();
                self.body.if_void();
                self.wasm_depth += 1;
                self.body.local_get(loc);
                self.body.f64_reinterpret_i64();
                self.body.f64_const(delta);
                self.body.f64_add();
                self.body.i64_reinterpret_f64();
                self.emit_write_local_from_stack(slot, Some(loc));
                self.body.else_op();
                let mark = self.save_temps();
                let new_slot = self.alloc_slot();
                let f_inc = self.mc.import_rt(crate::rt_abi::RtFn::IncDec);
                self.body.local_get(P_RT);
                self.emit_abs_slot(slot);
                self.emit_abs_slot(new_slot);
                self.body.i32_const(if is_inc { 1 } else { -1 });
                self.body.call(f_inc);
                self.emit_check_throw();
                self.body.local_get(self.l_faddr);
                self.body.i64_load(3, new_slot * 8);
                self.emit_write_local_from_stack(slot, Some(loc));
                self.restore_temps(mark);
                self.body.end();
                self.wasm_depth -= 1;
                self.body.end();
                self.wasm_depth -= 1;
                true
            }
            _ => false,
        }
    }

    fn try_emit_assign_ident_discard(
        &mut self,
        arena: &IrArena<'_>,
        op: AssignOp,
        name: &str,
        storage: Option<VarStorage>,
        right: IrId,
    ) -> CompileResult<bool> {
        let r_flags = arena.get(right).flags;

        if op == AssignOp::Assign {
            if let Some(st) = storage {
                match st {
                    VarStorage::UnboxedInt {
                        wasm_local,
                        is_const: false,
                    } => {
                        self.emit_ir(arena, right, ValRepr::Int64)?;
                        self.body.local_set(wasm_local);
                        return Ok(true);
                    }
                    VarStorage::UnboxedF64 {
                        wasm_local,
                        is_const: false,
                    } => {
                        self.emit_ir(arena, right, ValRepr::Float64)?;
                        self.body.local_set(wasm_local);
                        return Ok(true);
                    }
                    VarStorage::Local {
                        slot,
                        wasm_local: Some(loc),
                        is_const: false,
                        tdz,
                    } => {
                        let val_loc = self.alloc_i64_temp();
                        self.emit_ir(arena, right, ValRepr::JsVal)?;
                        self.body.local_set(val_loc);
                        if tdz {
                            self.emit_tdz_check_local(name, loc);
                        }
                        self.body.local_get(val_loc);
                        self.emit_write_local_from_stack(slot, Some(loc));
                        self.free_i64_temp(val_loc);
                        return Ok(true);
                    }
                    VarStorage::Env {
                        env_idx,
                        slot,
                        is_const: false,
                    } if self.env_hops(env_idx) == 0 => {
                        self.mark_outer_env_if(env_idx);
                        let val_loc = self.alloc_i64_temp();
                        self.emit_ir(arena, right, ValRepr::JsVal)?;
                        self.body.local_set(val_loc);
                        self.emit_env_set_hop0_val(slot, val_loc);
                        self.free_i64_temp(val_loc);
                        return Ok(true);
                    }
                    VarStorage::GlobalLex {
                        sym,
                        cell_idx: Some(idx),
                        is_const: false,
                    } => {
                        let val_loc = self.alloc_i64_temp();
                        self.emit_ir(arena, right, ValRepr::JsVal)?;
                        self.body.local_set(val_loc);
                        self.emit_global_lex_set_val(sym, idx, val_loc);
                        self.free_i64_temp(val_loc);
                        return Ok(true);
                    }
                    _ => return Ok(false),
                }
            } else if !self.has_direct_eval
                && !self.is_direct_eval
                && let Some((lex_sym, idx)) = self.mc.lookup_global_lex_cell(name)
            {
                let val_loc = self.alloc_i64_temp();
                self.emit_ir(arena, right, ValRepr::JsVal)?;
                self.body.local_set(val_loc);
                self.emit_global_lex_set_val(lex_sym, idx, val_loc);
                self.free_i64_temp(val_loc);
                return Ok(true);
            }
            return Ok(false);
        }

        let Some(bin_op) = compound_fast_binop(op) else {
            return Ok(false);
        };
        let Some(st) = storage else {
            return Ok(false);
        };
        match st {
            VarStorage::UnboxedInt {
                wasm_local,
                is_const: false,
            } => match bin_op {
                BinOp::Add => {
                    self.body.local_get(wasm_local);
                    self.emit_ir(arena, right, ValRepr::Int64)?;
                    self.body.i64_add();
                    self.body.local_set(wasm_local);
                    Ok(true)
                }
                BinOp::BitAnd
                | BinOp::BitOr
                | BinOp::BitXor
                | BinOp::Shl
                | BinOp::Shr
                | BinOp::UShr
                    if r_flags.is_unboxed_int() =>
                {
                    self.body.local_get(wasm_local);
                    self.body.i32_wrap_i64();
                    self.emit_ir(arena, right, ValRepr::Int64)?;
                    self.body.i32_wrap_i64();
                    emit_i32_bitop(&mut self.body, bin_op);
                    if matches!(bin_op, BinOp::UShr) {
                        self.body.i64_extend_i32_u();
                    } else {
                        self.body.i64_extend_i32_s();
                    }
                    self.body.local_set(wasm_local);
                    Ok(true)
                }
                _ => Ok(false),
            },
            VarStorage::UnboxedF64 {
                wasm_local,
                is_const: false,
            } if matches!(bin_op, BinOp::Add | BinOp::Sub | BinOp::Mul | BinOp::Div) => {
                if r_flags.is_pure_number() {
                    self.body.local_get(wasm_local);
                    self.emit_ir(arena, right, ValRepr::Float64)?;
                    emit_f64_arith_op(&mut self.body, bin_op);
                    self.body.local_set(wasm_local);
                } else {
                    // Preserve ECMA-262 LHS value capture before evaluating RHS.
                    let lhs_f = self.alloc_f64_temp();
                    self.body.local_get(wasm_local);
                    self.body.local_set(lhs_f);
                    self.emit_ir(arena, right, ValRepr::Float64)?;
                    let rhs_f = self.alloc_f64_temp();
                    self.body.local_set(rhs_f);
                    self.body.local_get(lhs_f);
                    self.body.local_get(rhs_f);
                    emit_f64_arith_op(&mut self.body, bin_op);
                    self.body.local_set(wasm_local);
                    self.free_f64_temp(rhs_f);
                    self.free_f64_temp(lhs_f);
                }
                Ok(true)
            }
            VarStorage::Local {
                slot,
                wasm_local: Some(loc),
                is_const: false,
                tdz,
            } => {
                let mark = self.save_temps();
                let cur_val = self.alloc_i64_temp();
                let rhs_val = self.alloc_i64_temp();
                let res_loc = self.alloc_i64_temp();
                self.emit_read_local_to_stack(name, slot, Some(loc), tdz);
                self.body.local_set(cur_val);
                if !r_flags.cannot_gc() {
                    let root = self.alloc_slot();
                    self.body.local_get(self.l_faddr);
                    self.body.local_get(cur_val);
                    self.body.i64_store(3, root * 8);
                }
                self.emit_ir(arena, right, ValRepr::JsVal)?;
                self.body.local_set(rhs_val);
                self.emit_binop_val(bin_op, cur_val, rhs_val, res_loc);
                self.body.local_get(res_loc);
                self.emit_write_local_from_stack(slot, Some(loc));
                self.free_i64_temp(res_loc);
                self.free_i64_temp(rhs_val);
                self.free_i64_temp(cur_val);
                self.restore_temps(mark);
                Ok(true)
            }
            VarStorage::Env {
                env_idx,
                slot,
                is_const: false,
            } if self.env_hops(env_idx) == 0 => {
                self.mark_outer_env_if(env_idx);
                let mark = self.save_temps();
                let cur_val = self.alloc_i64_temp();
                let rhs_val = self.alloc_i64_temp();
                let res_loc = self.alloc_i64_temp();
                if r_flags.cannot_gc() {
                    let slots_ptr = self.alloc_ptr_temp();
                    self.emit_env_get_hop0_with_slots(slot, cur_val, slots_ptr);
                    self.emit_ir(arena, right, ValRepr::JsVal)?;
                    self.body.local_set(rhs_val);
                    self.emit_binop_val(bin_op, cur_val, rhs_val, res_loc);
                    self.body.local_get(slots_ptr);
                    self.body.ptr_is_non_null();
                    self.body.if_void();
                    self.wasm_depth += 1;
                    self.body.local_get(slots_ptr);
                    self.body.local_get(res_loc);
                    self.body.i64_store(3, slot * 8);
                    self.emit_env_gc_barrier_cur_env(res_loc);
                    self.body.else_op();
                    self.emit_env_set_hop0_val(slot, res_loc);
                    self.body.end();
                    self.wasm_depth -= 1;
                    self.free_ptr_temp(slots_ptr);
                } else {
                    self.emit_env_get_hop0_val(slot, cur_val);
                    let root = self.alloc_slot();
                    self.body.local_get(self.l_faddr);
                    self.body.local_get(cur_val);
                    self.body.i64_store(3, root * 8);
                    self.emit_ir(arena, right, ValRepr::JsVal)?;
                    self.body.local_set(rhs_val);
                    self.emit_binop_val(bin_op, cur_val, rhs_val, res_loc);
                    self.emit_env_set_hop0_val(slot, res_loc);
                }
                self.free_i64_temp(res_loc);
                self.free_i64_temp(rhs_val);
                self.free_i64_temp(cur_val);
                self.restore_temps(mark);
                Ok(true)
            }
            _ => Ok(false),
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn emit_assign_member_named_discard(
        &mut self,
        arena: &IrArena<'_>,
        op: AssignOp,
        obj: IrId,
        obj_ast: &Expr,
        name: &str,
        right: IrId,
        right_ast: &Expr,
    ) -> CompileResult<()> {
        let obj_flags = arena.get(obj).flags;
        let r_flags = arena.get(right).flags;
        let cse = self.resolve_prop_cse_var(obj_ast).and_then(|v| {
            self.lookup_prop_cse(v, name)
                .map(|(s, b, _, sa)| (v, s, b, sa))
        });

        if op == AssignOp::Assign {
            let mark = self.save_temps();
            let obj_val = self.alloc_i64_temp();
            let val_loc = self.alloc_i64_temp();
            self.emit_ir(arena, obj, ValRepr::JsVal)?;
            self.body.local_set(obj_val);
            if !r_flags.cannot_gc() && !obj_flags.is_const_local() {
                let root = self.alloc_slot();
                self.body.local_get(self.l_faddr);
                self.body.local_get(obj_val);
                self.body.i64_store(3, root * 8);
            }
            self.emit_ir(arena, right, ValRepr::JsVal)?;
            self.body.local_set(val_loc);
            let val_non_gc = r_flags.is_definitely_number()
                || matches!(arena.get(right).ty, crate::compiler::ir::IrType::Bool);
            let sym = self.mc.intern_sym(name);
            self.emit_set_prop_ic_val_cse(obj_val, cse, sym, val_loc, val_non_gc);
            self.free_i64_temp(val_loc);
            self.free_i64_temp(obj_val);
            self.restore_temps(mark);
            return Ok(());
        }

        let bin_op = compound_fast_binop(op).expect("caller guards fast compound ops");
        if let Some((var_loc, shape_loc, slots_base_loc, set_addr)) = cse {
            return self.emit_compound_member_assign_cse(
                obj_ast,
                name,
                bin_op,
                right_ast,
                var_loc,
                shape_loc,
                slots_base_loc,
                set_addr,
            );
        }
        let mark = self.save_temps();
        let obj_val = self.alloc_i64_temp();
        let cur_val = self.alloc_i64_temp();
        let rhs_val = self.alloc_i64_temp();
        let res_loc = self.alloc_i64_temp();
        self.emit_ir(arena, obj, ValRepr::JsVal)?;
        self.body.local_set(obj_val);
        if !obj_flags.is_const_local() {
            let root = self.alloc_slot();
            self.body.local_get(self.l_faddr);
            self.body.local_get(obj_val);
            self.body.i64_store(3, root * 8);
        }
        let sym = self.mc.intern_sym(name);
        self.emit_get_prop_ic_val(obj_val, sym, cur_val);
        if !r_flags.cannot_gc() {
            let root = self.alloc_slot();
            self.body.local_get(self.l_faddr);
            self.body.local_get(cur_val);
            self.body.i64_store(3, root * 8);
        }
        let uses_f64_rhs = matches!(bin_op, BinOp::Add | BinOp::Sub | BinOp::Mul | BinOp::Div)
            && r_flags.prefers_f64();
        let res_non_gc = uses_f64_rhs && matches!(bin_op, BinOp::Sub | BinOp::Mul | BinOp::Div);
        if uses_f64_rhs {
            let rhs_f = self.alloc_f64_temp();
            self.emit_ir(arena, right, ValRepr::Float64)?;
            self.body.local_set(rhs_f);
            self.emit_binop_any_f64(bin_op, cur_val, rhs_f, res_loc);
            self.free_f64_temp(rhs_f);
        } else {
            self.emit_ir(arena, right, ValRepr::JsVal)?;
            self.body.local_set(rhs_val);
            self.emit_binop_val(bin_op, cur_val, rhs_val, res_loc);
        }
        self.emit_set_prop_ic_val(obj_val, sym, res_loc, res_non_gc);
        self.free_i64_temp(res_loc);
        self.free_i64_temp(rhs_val);
        self.free_i64_temp(cur_val);
        self.free_i64_temp(obj_val);
        self.restore_temps(mark);
        Ok(())
    }

    fn emit_assign_member_computed_discard(
        &mut self,
        arena: &IrArena<'_>,
        obj: IrId,
        key: IrId,
        right: IrId,
    ) -> CompileResult<()> {
        let obj_flags = arena.get(obj).flags;
        let key_flags = arena.get(key).flags;
        let r_flags = arena.get(right).flags;

        let mark = self.save_temps();
        let obj_val = self.alloc_i64_temp();
        let key_val = self.alloc_i64_temp();
        let val_loc = self.alloc_i64_temp();
        self.emit_ir(arena, obj, ValRepr::JsVal)?;
        self.body.local_set(obj_val);
        if (!key_flags.cannot_gc() || !r_flags.cannot_gc()) && !obj_flags.is_const_local() {
            let root = self.alloc_slot();
            self.body.local_get(self.l_faddr);
            self.body.local_get(obj_val);
            self.body.i64_store(3, root * 8);
        }
        if key_flags.is_unboxed_int() {
            self.emit_ir(arena, key, ValRepr::Int64)?;
            self.body.local_set(key_val);
            self.emit_ir(arena, right, ValRepr::JsVal)?;
            self.body.local_set(val_loc);
            self.emit_set_elem_fast_int_val(obj_val, key_val, val_loc);
        } else if key_flags.is_definitely_number() {
            let key_f = self.alloc_f64_temp();
            self.emit_ir(arena, key, ValRepr::Float64)?;
            self.body.local_set(key_f);
            self.emit_ir(arena, right, ValRepr::JsVal)?;
            self.body.local_set(val_loc);
            self.emit_set_elem_fast_f64_val(obj_val, key_f, val_loc);
            self.free_f64_temp(key_f);
        } else {
            self.emit_ir(arena, key, ValRepr::JsVal)?;
            self.body.local_set(key_val);
            if !r_flags.cannot_gc() && !key_flags.is_const_local() {
                let root = self.alloc_slot();
                self.body.local_get(self.l_faddr);
                self.body.local_get(key_val);
                self.body.i64_store(3, root * 8);
            }
            self.emit_ir(arena, right, ValRepr::JsVal)?;
            self.body.local_set(val_loc);
            self.emit_set_elem_fast_val(obj_val, key_val, val_loc);
        }
        self.free_i64_temp(val_loc);
        self.free_i64_temp(key_val);
        self.free_i64_temp(obj_val);
        self.restore_temps(mark);
        Ok(())
    }
}
