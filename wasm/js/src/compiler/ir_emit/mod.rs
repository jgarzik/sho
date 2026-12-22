//! Unified `ValRepr`-polymorphic WebAssembly emitter for the flat-arena typed
//! expression IR (`ir.rs`).
//!
//! Replaces the five parallel `compile_expr_{int64,f64,i64,discard}` and
//! `compile_cond_i32` AST match trees with a single emitter that selects the
//! optimal WASM representation for each [`IrNode`] and centralizes all value
//! representation coercions in [`FuncCompiler::emit_coerce`].

use crate::ast::{AssignOp, BinOp, Expr, LogicOp, UnaryOp, UpdateOp};
use crate::error::CompileResult;
use crate::value::{TAG_OBJECT, V_BOOL_FALSE, V_INT_BIAS, V_INT_LO, V_TAG_BASE};

mod class;
use super::fast_ops::{
    compound_fast_binop, emit_f64_arith_op, emit_f64_cmp_op, emit_i64_s_cmp_op, emit_num_to_f64,
    is_fast_binop,
};
use super::ir::{BuiltinFastCall, IrArena, IrEnv, IrId, IrKind, IrType, ValRepr, const_truthy};
use super::{FuncCompiler, P_FAST_THIS, P_RT, VarStorage};

impl IrEnv for FuncCompiler<'_, '_> {
    #[inline]
    fn resolve_var(&self, name: &str) -> Option<VarStorage> {
        FuncCompiler::resolve_var(self, name)
    }

    #[inline]
    fn has_direct_eval(&self) -> bool {
        self.has_direct_eval
    }

    #[inline]
    fn is_direct_eval(&self) -> bool {
        self.is_direct_eval
    }

    #[inline]
    fn is_fast_reg(&self) -> bool {
        self.is_fast_reg
    }

    #[inline]
    fn uses_captured_this(&self) -> bool {
        self.uses_captured_this
    }
}

impl<'a, 'b> FuncCompiler<'a, 'b> {
    // -----------------------------------------------------------------------
    // External Expression-Property Queries (backed by single-pass IrArena)
    // -----------------------------------------------------------------------

    pub(super) fn expr_cannot_gc(&self, expr: &Expr) -> bool {
        let mut arena = IrArena::new();
        let root = arena.lower_expr(self, expr);
        arena.get(root).flags.cannot_gc()
    }

    pub(super) fn expr_is_unboxed_int(&self, expr: &Expr) -> bool {
        let mut arena = IrArena::new();
        let root = arena.lower_expr(self, expr);
        arena.get(root).flags.is_unboxed_int()
    }

    pub(super) fn expr_prefers_f64(&self, expr: &Expr) -> bool {
        let mut arena = IrArena::new();
        let root = arena.lower_expr(self, expr);
        arena.get(root).flags.prefers_f64()
    }

    #[inline]
    pub(super) fn expr_is_const_local(&self, expr: &Expr) -> bool {
        matches!(
            expr,
            Expr::Ident(name)
                if matches!(
                    self.resolve_var(name),
                    Some(VarStorage::Local { is_const: true, .. })
                )
        )
    }

    // -----------------------------------------------------------------------
    // Entrypoints (thin wrappers over unified `compile_expr_repr`)
    // -----------------------------------------------------------------------

    /// Evaluates `expr` directly to a raw unboxed signed `i64` in `[-2^48, 2^48]`.
    #[inline]
    pub(super) fn compile_expr_int64(&mut self, expr: &Expr) -> CompileResult<()> {
        self.compile_expr_repr(expr, ValRepr::Int64)
    }

    /// Evaluates `expr` directly to a raw IEEE-754 `f64` register.
    #[inline]
    pub(super) fn compile_expr_f64(&mut self, expr: &Expr) -> CompileResult<()> {
        self.compile_expr_repr(expr, ValRepr::Float64)
    }

    /// Evaluates `expr` and pushes its NaN-boxed 64-bit `JsValue` onto the WASM stack.
    #[inline]
    pub(super) fn compile_expr_i64(&mut self, expr: &Expr) -> CompileResult<()> {
        self.compile_expr_repr(expr, ValRepr::JsVal)
    }

    /// Evaluates `expr` as a truthiness boolean (`0` or `1`) pushed as WASM `i32`.
    #[inline]
    pub(super) fn compile_cond_i32(&mut self, expr: &Expr) -> CompileResult<()> {
        self.compile_expr_repr(expr, ValRepr::BoolI32)
    }

    /// Evaluates `expr` for its side effects only, leaving the WASM stack unchanged.
    #[inline]
    pub(super) fn compile_expr_discard(&mut self, expr: &Expr) -> CompileResult<()> {
        self.compile_expr_repr(expr, ValRepr::Discard)
    }

    /// Lowers `expr` once into a stack-inline [`IrArena`] and emits WASM for `want`.
    fn compile_expr_repr(&mut self, expr: &Expr, want: ValRepr) -> CompileResult<()> {
        if self.is_suspendable() {
            return self.emit_opaque_suspendable(expr, want);
        }
        let mut arena = IrArena::new();
        let root = arena.lower_expr(self, expr);
        self.emit_ir(&arena, root, want)
    }

    fn emit_opaque_suspendable(&mut self, expr: &Expr, want: ValRepr) -> CompileResult<()> {
        let tmp = self.alloc_slot();
        self.compile_expr(expr, tmp)?;
        match want {
            ValRepr::Discard => {}
            ValRepr::BoolI32 => self.emit_to_bool_i32(tmp),
            ValRepr::JsVal => {
                self.body.local_get(self.l_faddr);
                self.body.i64_load(3, tmp * 8);
            }
            ValRepr::Int64 | ValRepr::Float64 => {
                self.body.local_get(self.l_faddr);
                self.body.i64_load(3, tmp * 8);
                self.emit_coerce(ValRepr::JsVal, want);
            }
        }
        Ok(())
    }

    fn emit_opaque(&mut self, expr: &Expr, want: ValRepr) -> CompileResult<()> {
        let mark = self.save_temps();
        let tmp = self.alloc_slot();
        self.compile_expr(expr, tmp)?;
        match want {
            ValRepr::Discard => {}
            ValRepr::JsVal => {
                self.body.local_get(self.l_faddr);
                self.body.i64_load(3, tmp * 8);
            }
            ValRepr::BoolI32 => {
                let val_loc = self.alloc_i64_temp();
                self.body.local_get(self.l_faddr);
                self.body.i64_load(3, tmp * 8);
                self.body.local_set(val_loc);
                self.emit_to_bool_i32_local(val_loc);
                self.free_i64_temp(val_loc);
            }
            ValRepr::Int64 | ValRepr::Float64 => {
                self.body.local_get(self.l_faddr);
                self.body.i64_load(3, tmp * 8);
                self.emit_coerce(ValRepr::JsVal, want);
            }
        }
        self.restore_temps(mark);
        Ok(())
    }

    // -----------------------------------------------------------------------
    // Central Representation Coercion
    // -----------------------------------------------------------------------

    /// Converts the top-of-stack WASM value from `from` representation to `to`.
    fn emit_coerce(&mut self, from: ValRepr, to: ValRepr) {
        if from == to {
            return;
        }
        if to == ValRepr::Discard {
            if from != ValRepr::Discard {
                self.body.drop_op();
            }
            return;
        }
        match (from, to) {
            (ValRepr::Int64, ValRepr::JsVal) => {
                self.body.i64_const(V_INT_BIAS as i64);
                self.body.i64_add();
            }
            (ValRepr::Int64, ValRepr::Float64) => {
                self.body.f64_convert_i64_s();
            }
            (ValRepr::Int64, ValRepr::BoolI32) => {
                self.body.i64_const(0);
                self.body.i64_ne();
            }
            (ValRepr::Float64, ValRepr::JsVal) => {
                self.body.i64_reinterpret_f64();
            }
            (ValRepr::Float64, ValRepr::Int64) => {
                self.body.i64_reinterpret_f64();
                self.emit_any_i64_to_unboxed_int();
            }
            (ValRepr::Float64, ValRepr::BoolI32) => {
                // IEEE-754 ToBoolean: `v != 0.0 && v == v` (handles -0.0 and NaN).
                let tmp = self.alloc_f64_temp();
                self.body.local_tee(tmp);
                self.body.f64_const(0.0);
                self.body.f64_ne();
                self.body.local_get(tmp);
                self.body.local_get(tmp);
                self.body.f64_eq();
                self.body.i32_and();
                self.free_f64_temp(tmp);
            }
            (ValRepr::BoolI32, ValRepr::JsVal) => {
                self.body.i64_extend_i32_u();
                self.body.i64_const(V_BOOL_FALSE as i64);
                self.body.i64_or();
            }
            (ValRepr::BoolI32, ValRepr::Int64) => {
                self.body.i64_extend_i32_u();
            }
            (ValRepr::BoolI32, ValRepr::Float64) => {
                self.body.i64_extend_i32_u();
                self.body.f64_convert_i64_s();
            }
            (ValRepr::JsVal, ValRepr::Int64) => {
                self.emit_any_i64_to_unboxed_int();
            }
            (ValRepr::JsVal, ValRepr::Float64) => {
                self.emit_any_i64_to_f64();
            }
            (ValRepr::JsVal, ValRepr::BoolI32) => {
                let tmp = self.alloc_i64_temp();
                self.body.local_set(tmp);
                self.emit_to_bool_i32_local(tmp);
                self.free_i64_temp(tmp);
            }
            (ValRepr::Discard, _) => unreachable!("cannot coerce from ValRepr::Discard"),
            _ => unreachable!(),
        }
    }

    /// Pops a NaN-boxed `JsValue` (`i64`) from the WASM stack and pushes its
    /// IEEE-754 `f64` value (`ToNumber`), throwing `TypeError` on `Symbol`/`BigInt`.
    pub(super) fn emit_any_i64_to_f64(&mut self) {
        let tmp = self.alloc_i64_temp();
        self.body.local_tee(tmp);
        self.body.i64_const(V_TAG_BASE as i64);
        self.body.i64_lt_u();
        self.body.if_f64();
        self.body.local_get(tmp);
        self.body.f64_reinterpret_i64();
        self.body.else_op();
        self.body.local_get(tmp);
        self.body.i64_const(V_INT_LO as i64);
        self.body.i64_ge_u();
        self.body.if_f64();
        self.body.local_get(tmp);
        self.body.i64_const(V_INT_BIAS as i64);
        self.body.i64_sub();
        self.body.f64_convert_i64_s();
        self.body.else_op();
        self.wasm_depth += 2;
        let mark = self.save_temps();
        let s_slot = self.alloc_slot();
        let d_slot = self.alloc_slot();
        self.body.local_get(self.l_faddr);
        self.body.local_get(tmp);
        self.body.i64_store(3, s_slot * 8);
        let f = self.mc.import_rt(crate::rt_abi::RtFn::Unary);
        self.body.local_get(P_RT);
        self.body.i32_const(crate::abi::UNOP_POS as i32);
        self.emit_abs_slot(s_slot);
        self.emit_abs_slot(d_slot);
        self.body.call(f);
        self.emit_check_throw();
        self.body.local_get(self.l_faddr);
        self.body.i64_load(3, d_slot * 8);
        self.body.local_set(tmp);
        emit_num_to_f64(&mut self.body, tmp);
        self.restore_temps(mark);
        self.wasm_depth -= 2;
        self.body.end();
        self.body.end();
        self.free_i64_temp(tmp);
    }

    /// Pops a NaN-boxed `JsValue` (`i64`) known to hold an integer in `Int50`/`i32`
    /// range and pushes its unboxed signed `i64` value.
    pub(super) fn emit_any_i64_to_unboxed_int(&mut self) {
        let tmp = self.alloc_i64_temp();
        let out = self.alloc_i64_temp();
        self.body.local_tee(tmp);
        self.body.i64_const(V_INT_LO as i64);
        self.body.i64_ge_u();
        self.body.if_void();
        self.body.local_get(tmp);
        self.body.i64_const(V_INT_BIAS as i64);
        self.body.i64_sub();
        self.body.local_set(out);
        self.body.else_op();
        self.wasm_depth += 1;
        let mark = self.save_temps();
        let s_slot = self.alloc_slot();
        let z_slot = self.alloc_slot();
        let d_slot = self.alloc_slot();
        self.body.local_get(self.l_faddr);
        self.body.local_get(tmp);
        self.body.i64_store(3, s_slot * 8);
        self.body.local_get(self.l_faddr);
        self.body.i64_const(V_INT_BIAS as i64);
        self.body.i64_store(3, z_slot * 8);
        let f = self.mc.import_rt(crate::rt_abi::RtFn::Binop);
        self.body.local_get(P_RT);
        self.body.i32_const(crate::abi::BINOP_BIT_OR as i32);
        self.emit_abs_slot(s_slot);
        self.emit_abs_slot(z_slot);
        self.emit_abs_slot(d_slot);
        self.body.call(f);
        self.emit_check_throw();
        self.body.local_get(self.l_faddr);
        self.body.i64_load(3, d_slot * 8);
        self.body.i64_const(V_INT_BIAS as i64);
        self.body.i64_sub();
        self.body.local_set(out);
        self.restore_temps(mark);
        self.wasm_depth -= 1;
        self.body.end();
        self.body.local_get(out);
        self.free_i64_temp(out);
        self.free_i64_temp(tmp);
    }

    // -----------------------------------------------------------------------
    // Single Unified IR Emitter
    // -----------------------------------------------------------------------

    fn emit_ir(&mut self, arena: &IrArena<'_>, id: IrId, want: ValRepr) -> CompileResult<()> {
        let node = *arena.get(id);
        match node.kind {
            IrKind::Empty => unreachable!("uninitialized IrNode"),

            IrKind::Const(val) => {
                match want {
                    ValRepr::Discard => {}
                    ValRepr::JsVal => self.body.i64_const(val.to_bits() as i64),
                    ValRepr::Int64 => {
                        if let Some(i) = val.as_int() {
                            self.body.i64_const(i);
                        } else {
                            self.body.i64_const(val.to_bits() as i64);
                            self.emit_any_i64_to_unboxed_int();
                        }
                    }
                    ValRepr::Float64 => {
                        if let Some(n) = val.as_number() {
                            self.body.f64_const(n);
                        } else {
                            self.body.i64_const(val.to_bits() as i64);
                            self.emit_any_i64_to_f64();
                        }
                    }
                    ValRepr::BoolI32 => {
                        self.body.i32_const(i32::from(const_truthy(val)));
                    }
                }
                Ok(())
            }

            IrKind::This => {
                if want != ValRepr::Discard {
                    self.body.local_get(P_FAST_THIS);
                    self.emit_coerce(ValRepr::JsVal, want);
                }
                Ok(())
            }

            IrKind::Ident { name, storage } => self.emit_ir_ident(name, storage, want),

            IrKind::Unary { op, arg, raw } => self.emit_ir_unary(arena, op, arg, raw, want),

            IrKind::Binary { op, lhs, rhs, raw } => {
                self.emit_ir_binary(arena, id, op, lhs, rhs, raw, want)
            }

            IrKind::Logical { op, lhs, rhs, raw } => {
                if want == ValRepr::BoolI32 {
                    self.emit_ir(arena, lhs, ValRepr::BoolI32)?;
                    self.body.if_i32();
                    self.wasm_depth += 1;
                    if op == LogicOp::And {
                        self.emit_ir(arena, rhs, ValRepr::BoolI32)?;
                        self.body.else_op();
                        self.body.i32_const(0);
                    } else {
                        self.body.i32_const(1);
                        self.body.else_op();
                        self.emit_ir(arena, rhs, ValRepr::BoolI32)?;
                    }
                    self.body.end();
                    self.wasm_depth -= 1;
                    Ok(())
                } else {
                    self.emit_opaque(raw, want)
                }
            }

            IrKind::Conditional { test, cons, alt } => {
                if want == ValRepr::Discard {
                    self.emit_ir(arena, test, ValRepr::BoolI32)?;
                    self.body.if_void();
                    self.wasm_depth += 1;
                    self.emit_ir(arena, cons, ValRepr::Discard)?;
                    self.body.else_op();
                    self.emit_ir(arena, alt, ValRepr::Discard)?;
                    self.body.end();
                    self.wasm_depth -= 1;
                    Ok(())
                } else {
                    let res_loc = self.alloc_i64_temp();
                    self.emit_ir(arena, test, ValRepr::BoolI32)?;
                    self.body.if_void();
                    self.wasm_depth += 1;
                    self.emit_ir(arena, cons, ValRepr::JsVal)?;
                    self.body.local_set(res_loc);
                    self.body.else_op();
                    self.emit_ir(arena, alt, ValRepr::JsVal)?;
                    self.body.local_set(res_loc);
                    self.body.end();
                    self.wasm_depth -= 1;
                    self.body.local_get(res_loc);
                    self.free_i64_temp(res_loc);
                    self.emit_coerce(ValRepr::JsVal, want);
                    Ok(())
                }
            }

            IrKind::MemberNamed { obj_ast, name } => {
                let res_loc = self.alloc_i64_temp();
                self.emit_get_prop_ic_val_cse(obj_ast, name, res_loc)?;
                if want != ValRepr::Discard {
                    self.body.local_get(res_loc);
                    self.emit_coerce(ValRepr::JsVal, want);
                }
                self.free_i64_temp(res_loc);
                Ok(())
            }

            IrKind::MemberComputed { obj, key } => {
                self.emit_ir_member_computed(arena, obj, key, want)
            }

            IrKind::MathUnary {
                math_op,
                obj_ast,
                prop,
                arg,
                args,
                raw,
            } => self.emit_ir_math_unary(arena, math_op, obj_ast, prop, arg, args, raw, want),

            IrKind::BuiltinCall { kind } => self.emit_ir_builtin_call(kind, want),

            IrKind::DirectCall { raw, callee, args } => {
                if want == ValRepr::Discard {
                    if self.try_emit_fast_reg_call_val(raw, callee, args, None)? {
                        return Ok(());
                    }
                    self.emit_opaque(raw, ValRepr::Discard)
                } else {
                    let res_loc = self.alloc_i64_temp();
                    if self.try_emit_fast_reg_call_val(raw, callee, args, Some(res_loc))? {
                        self.body.local_get(res_loc);
                        self.free_i64_temp(res_loc);
                        self.emit_coerce(ValRepr::JsVal, want);
                        return Ok(());
                    }
                    self.free_i64_temp(res_loc);
                    self.emit_opaque(raw, want)
                }
            }

            IrKind::UpdateIdent {
                op,
                name,
                storage,
                raw,
            } => {
                if want == ValRepr::Discard && self.try_emit_update_ident_discard(op, name, storage)
                {
                    return Ok(());
                }
                self.emit_opaque(raw, want)
            }

            IrKind::AssignIdent {
                op,
                name,
                storage,
                right,
                raw,
            } => {
                if want == ValRepr::Discard
                    && self.try_emit_assign_ident_discard(arena, op, name, storage, right)?
                {
                    return Ok(());
                }
                self.emit_opaque(raw, want)
            }

            IrKind::AssignMemberNamed {
                op,
                obj,
                obj_ast,
                name,
                right,
                right_ast,
                raw,
            } => {
                if want == ValRepr::Discard {
                    return self.emit_assign_member_named_discard(
                        arena, op, obj, obj_ast, name, right, right_ast,
                    );
                }
                self.emit_opaque(raw, want)
            }

            IrKind::AssignMemberComputed {
                obj,
                key,
                right,
                raw,
            } => {
                if want == ValRepr::Discard {
                    return self.emit_assign_member_computed_discard(arena, obj, key, right);
                }
                self.emit_opaque(raw, want)
            }

            IrKind::Opaque(raw) => self.emit_opaque(raw, want),
        }
    }

    // -----------------------------------------------------------------------
    // Per-Kind Emitters (each handles ALL ValReprs in one place)
    // -----------------------------------------------------------------------

    fn emit_ir_ident(
        &mut self,
        name: &str,
        storage: Option<VarStorage>,
        want: ValRepr,
    ) -> CompileResult<()> {
        if let Some(st) = storage {
            match st {
                VarStorage::UnboxedInt { wasm_local, .. } => {
                    if want != ValRepr::Discard {
                        self.body.local_get(wasm_local);
                        self.emit_coerce(ValRepr::Int64, want);
                    }
                    return Ok(());
                }
                VarStorage::UnboxedF64 { wasm_local, .. } => {
                    if want != ValRepr::Discard {
                        self.body.local_get(wasm_local);
                        self.emit_coerce(ValRepr::Float64, want);
                    }
                    return Ok(());
                }
                VarStorage::FastParam { wasm_local, .. } => {
                    if want != ValRepr::Discard {
                        self.body.local_get(wasm_local);
                        self.emit_coerce(ValRepr::JsVal, want);
                    }
                    return Ok(());
                }
                VarStorage::Local {
                    slot,
                    wasm_local: Some(loc),
                    tdz,
                    ..
                } => {
                    if want == ValRepr::Discard {
                        if tdz {
                            self.emit_tdz_check_local(name, loc);
                        }
                    } else {
                        self.emit_read_local_to_stack(name, slot, Some(loc), tdz);
                        self.emit_coerce(ValRepr::JsVal, want);
                    }
                    return Ok(());
                }
                VarStorage::Env { env_idx, slot, .. } if self.env_hops(env_idx) == 0 => {
                    let res_loc = self.alloc_i64_temp();
                    self.emit_env_get_hop0_val(slot, res_loc);
                    if want != ValRepr::Discard {
                        self.body.local_get(res_loc);
                        self.emit_coerce(ValRepr::JsVal, want);
                    }
                    self.free_i64_temp(res_loc);
                    return Ok(());
                }
                VarStorage::GlobalLex {
                    sym,
                    cell_idx: Some(idx),
                    ..
                } => {
                    let res_loc = self.alloc_i64_temp();
                    self.emit_global_lex_get_val(sym, idx, res_loc);
                    if want != ValRepr::Discard {
                        self.body.local_get(res_loc);
                        self.emit_coerce(ValRepr::JsVal, want);
                    }
                    self.free_i64_temp(res_loc);
                    return Ok(());
                }
                _ => {}
            }
        } else if !self.has_direct_eval
            && !self.is_direct_eval
            && let Some((lex_sym, idx)) = self.mc.lookup_global_lex_cell(name)
        {
            let res_loc = self.alloc_i64_temp();
            self.emit_global_lex_get_val(lex_sym, idx, res_loc);
            if want != ValRepr::Discard {
                self.body.local_get(res_loc);
                self.emit_coerce(ValRepr::JsVal, want);
            }
            self.free_i64_temp(res_loc);
            return Ok(());
        }
        let mark = self.save_temps();
        let tmp = self.alloc_slot();
        self.emit_var_get(name, tmp)?;
        if want != ValRepr::Discard {
            self.body.local_get(self.l_faddr);
            self.body.i64_load(3, tmp * 8);
            self.emit_coerce(ValRepr::JsVal, want);
        }
        self.restore_temps(mark);
        Ok(())
    }

    fn emit_ir_unary(
        &mut self,
        arena: &IrArena<'_>,
        op: UnaryOp,
        arg: IrId,
        raw: &Expr,
        want: ValRepr,
    ) -> CompileResult<()> {
        match op {
            UnaryOp::Not => {
                self.emit_ir(arena, arg, ValRepr::BoolI32)?;
                if want == ValRepr::Discard {
                    self.body.drop_op();
                } else {
                    self.body.i32_eqz();
                    self.emit_coerce(ValRepr::BoolI32, want);
                }
                Ok(())
            }
            UnaryOp::Pos if want == ValRepr::Float64 => self.emit_ir(arena, arg, ValRepr::Float64),
            UnaryOp::Neg => {
                let arg_node = arena.get(arg);
                if want == ValRepr::Float64 && arg_node.flags.is_definitely_number() {
                    self.emit_ir(arena, arg, ValRepr::Float64)?;
                    self.body.f64_neg();
                    return Ok(());
                }
                let arg_val = self.alloc_i64_temp();
                let res_loc = self.alloc_i64_temp();
                self.emit_ir(arena, arg, ValRepr::JsVal)?;
                self.body.local_set(arg_val);
                // Fast path 1: Int50 with n != 0 and n != INT50_MIN
                self.body.local_get(arg_val);
                self.body.i64_const(V_INT_LO as i64);
                self.body.i64_gt_u();
                self.body.local_get(arg_val);
                self.body.i64_const(V_INT_BIAS as i64);
                self.body.i64_ne();
                self.body.i32_and();
                self.body.if_void();
                self.wasm_depth += 1;
                self.body.i64_const(0xFFFC_0000_0000_0000u64 as i64);
                self.body.local_get(arg_val);
                self.body.i64_sub();
                self.body.local_set(res_loc);
                self.body.else_op();
                // Fast path 2: unbiased f64
                self.body.local_get(arg_val);
                self.body.i64_const(V_TAG_BASE as i64);
                self.body.i64_lt_u();
                self.body.if_void();
                self.wasm_depth += 1;
                self.body.local_get(arg_val);
                self.body.f64_reinterpret_i64();
                self.body.f64_neg();
                self.body.i64_reinterpret_f64();
                self.body.local_set(res_loc);
                self.body.else_op();
                let mark = self.save_temps();
                let s_slot = self.alloc_slot();
                let d_slot = self.alloc_slot();
                self.body.local_get(self.l_faddr);
                self.body.local_get(arg_val);
                self.body.i64_store(3, s_slot * 8);
                let f = self.mc.import_rt(crate::rt_abi::RtFn::Unary);
                self.body.local_get(P_RT);
                self.body.i32_const(crate::abi::UNOP_NEG as i32);
                self.emit_abs_slot(s_slot);
                self.emit_abs_slot(d_slot);
                self.body.call(f);
                self.emit_check_throw();
                self.body.local_get(self.l_faddr);
                self.body.i64_load(3, d_slot * 8);
                self.body.local_set(res_loc);
                self.restore_temps(mark);
                self.body.end();
                self.wasm_depth -= 1;
                self.body.end();
                self.wasm_depth -= 1;
                if want != ValRepr::Discard {
                    self.body.local_get(res_loc);
                    self.emit_coerce(ValRepr::JsVal, want);
                }
                self.free_i64_temp(res_loc);
                self.free_i64_temp(arg_val);
                Ok(())
            }
            _ => self.emit_opaque(raw, want),
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn emit_ir_binary(
        &mut self,
        arena: &IrArena<'_>,
        id: IrId,
        op: BinOp,
        lhs: IrId,
        rhs: IrId,
        raw: &Expr,
        want: ValRepr,
    ) -> CompileResult<()> {
        let node = *arena.get(id);
        let l_flags = arena.get(lhs).flags;
        let r_flags = arena.get(rhs).flags;

        // 1. Fused boolean comparisons when `BoolI32` is requested.
        if want == ValRepr::BoolI32 && node.ty == IrType::Bool {
            if l_flags.is_unboxed_int() && r_flags.is_unboxed_int() {
                self.emit_ir(arena, lhs, ValRepr::Int64)?;
                self.emit_ir(arena, rhs, ValRepr::Int64)?;
                emit_i64_s_cmp_op(&mut self.body, op);
                return Ok(());
            }
            if l_flags.is_definitely_number() && r_flags.is_definitely_number() {
                self.emit_ir(arena, lhs, ValRepr::Float64)?;
                self.emit_ir(arena, rhs, ValRepr::Float64)?;
                emit_f64_cmp_op(&mut self.body, op);
                return Ok(());
            }
            let mark = self.save_temps();
            let l_val = self.alloc_i64_temp();
            let r_val = self.alloc_i64_temp();
            self.emit_ir(arena, lhs, ValRepr::JsVal)?;
            self.body.local_set(l_val);
            if !r_flags.cannot_gc() && !l_flags.is_const_local() {
                self.emit_root_i64_across_gc(l_val);
            }
            self.emit_ir(arena, rhs, ValRepr::JsVal)?;
            self.body.local_set(r_val);
            self.emit_cmp_i32_val(op, l_val, r_val);
            self.free_i64_temp(r_val);
            self.free_i64_temp(l_val);
            self.restore_temps(mark);
            return Ok(());
        }

        // 2. Unboxed i32 bitwise ops on proven `Int64` operands.
        if node.ty == IrType::Int64
            && matches!(
                op,
                BinOp::BitAnd
                    | BinOp::BitOr
                    | BinOp::BitXor
                    | BinOp::Shl
                    | BinOp::Shr
                    | BinOp::UShr
            )
        {
            self.emit_ir(arena, lhs, ValRepr::Int64)?;
            self.body.i32_wrap_i64();
            self.emit_ir(arena, rhs, ValRepr::Int64)?;
            self.body.i32_wrap_i64();
            emit_i32_bitop(&mut self.body, op);
            if matches!(op, BinOp::UShr) {
                self.body.i64_extend_i32_u();
            } else {
                self.body.i64_extend_i32_s();
            }
            self.emit_coerce(ValRepr::Int64, want);
            return Ok(());
        }

        // 3. Unboxed `i64` arithmetic when caller explicitly requests `Int64`.
        if want == ValRepr::Int64
            && matches!(op, BinOp::Add | BinOp::Sub | BinOp::Mul)
            && l_flags.is_unboxed_int()
            && r_flags.is_unboxed_int()
        {
            self.emit_ir(arena, lhs, ValRepr::Int64)?;
            self.emit_ir(arena, rhs, ValRepr::Int64)?;
            match op {
                BinOp::Add => self.body.i64_add(),
                BinOp::Sub => self.body.i64_sub(),
                BinOp::Mul => self.body.i64_mul(),
                _ => unreachable!(),
            }
            return Ok(());
        }

        // 4. Unboxed `f64` arithmetic for proven-number `Add|Sub|Mul|Div` when
        //    either the caller wants `Float64` or the node's inferred type is `Float64`.
        if matches!(op, BinOp::Add | BinOp::Sub | BinOp::Mul | BinOp::Div)
            && node.flags.is_definitely_number()
            && (want == ValRepr::Float64 || node.ty == IrType::Float64)
        {
            if l_flags.is_definitely_number() || r_flags.is_pure_number() {
                self.emit_ir(arena, lhs, ValRepr::Float64)?;
                self.emit_ir(arena, rhs, ValRepr::Float64)?;
                emit_f64_arith_op(&mut self.body, op);
            } else {
                // Evaluate `lhs` before `rhs`, then coerce `lhs` after `rhs` (ECMA-262 order).
                let mark = self.save_temps();
                let l_loc = self.alloc_i64_temp();
                let r_f = self.alloc_f64_temp();
                self.emit_ir(arena, lhs, ValRepr::JsVal)?;
                self.body.local_set(l_loc);
                if !r_flags.cannot_gc() && !l_flags.is_const_local() {
                    let root = self.alloc_slot();
                    self.body.local_get(self.l_faddr);
                    self.body.local_get(l_loc);
                    self.body.i64_store(3, root * 8);
                }
                self.emit_ir(arena, rhs, ValRepr::Float64)?;
                self.body.local_set(r_f);
                self.body.local_get(l_loc);
                self.emit_any_i64_to_f64();
                self.body.local_get(r_f);
                emit_f64_arith_op(&mut self.body, op);
                self.free_f64_temp(r_f);
                self.free_i64_temp(l_loc);
                self.restore_temps(mark);
            }
            self.emit_coerce(ValRepr::Float64, want);
            return Ok(());
        }

        // 5. General fast register-backed NaN-boxed binop.
        if is_fast_binop(op) {
            let mark = self.save_temps();
            let l_val = self.alloc_i64_temp();
            let r_val = self.alloc_i64_temp();
            let res_loc = self.alloc_i64_temp();
            self.emit_ir(arena, lhs, ValRepr::JsVal)?;
            self.body.local_set(l_val);
            if !r_flags.cannot_gc() && !l_flags.is_const_local() {
                self.emit_root_i64_across_gc(l_val);
            }
            self.emit_ir(arena, rhs, ValRepr::JsVal)?;
            self.body.local_set(r_val);
            self.emit_binop_val(op, l_val, r_val, res_loc);
            if want != ValRepr::Discard {
                self.body.local_get(res_loc);
                self.emit_coerce(ValRepr::JsVal, want);
            }
            self.free_i64_temp(res_loc);
            self.free_i64_temp(r_val);
            self.free_i64_temp(l_val);
            self.restore_temps(mark);
            return Ok(());
        }

        self.emit_opaque(raw, want)
    }

    fn emit_ir_member_computed(
        &mut self,
        arena: &IrArena<'_>,
        obj: IrId,
        key: IrId,
        want: ValRepr,
    ) -> CompileResult<()> {
        let obj_flags = arena.get(obj).flags;
        let key_flags = arena.get(key).flags;

        // Fused `i32` array element truthiness fast path for `if (a[i])` / `while (a[i])`.
        if want == ValRepr::BoolI32 && key_flags.is_unboxed_int() {
            let mark = self.save_temps();
            let obj_val = self.alloc_i64_temp();
            let idx_val = self.alloc_i64_temp();
            let res_i32 = self.alloc_i32_temp();
            self.emit_ir(arena, obj, ValRepr::JsVal)?;
            self.body.local_set(obj_val);
            if !key_flags.cannot_gc() && !obj_flags.is_const_local() {
                self.emit_root_i64_across_gc(obj_val);
            }
            self.emit_ir(arena, key, ValRepr::Int64)?;
            self.body.local_set(idx_val);

            self.body.block_void();
            self.wasm_depth += 1;

            self.body.local_get(obj_val);
            self.body.i64_const(32);
            self.body.i64_shr_u();
            self.body.i32_wrap_i64();
            self.body.i32_const(TAG_OBJECT as i32);
            self.body.i32_eq();
            self.body.if_void();

            self.body.local_get(P_RT);
            self.body.i32_load(2, crate::gc::RT_OFF_OBJECTS_PTR);
            self.body.local_get(obj_val);
            self.body.i32_wrap_i64();
            self.body.i32_const(crate::gc::OBJ_SLOT_SHIFT as i32);
            self.body.i32_shl();
            self.body.i32_add();
            self.body.local_tee(self.l_tmp_i32_a);

            self.body.i32_load8_u(0, crate::gc::OBJ_OFF_KIND_TAG);
            self.body.i32_const(crate::gc::OBJ_KIND_ARRAY as i32);
            self.body.i32_eq();
            self.body.local_get(self.l_tmp_i32_a);
            self.body.i32_load8_u(0, crate::gc::OBJ_OFF_ARRAY_ELEM_KIND);
            self.body.i32_const(crate::gc::ARRAY_ELEM_I32 as i32);
            self.body.i32_eq();
            self.body.i32_and();
            self.body.local_get(idx_val);
            self.body.local_get(self.l_tmp_i32_a);
            self.body.i32_load(2, crate::gc::OBJ_OFF_ARRAY_LEN);
            self.body.i64_extend_i32_u();
            self.body.i64_lt_u();
            self.body.i32_and();
            self.body.if_void();

            self.body.local_get(self.l_tmp_i32_a);
            self.body.i32_load(2, crate::gc::OBJ_OFF_ARRAY_PTR);
            self.body.local_get(idx_val);
            self.body.i32_wrap_i64();
            self.body.i32_const(2);
            self.body.i32_shl();
            self.body.i32_add();
            self.body.i32_load(2, 0);
            self.body.i32_const(0);
            self.body.i32_ne();
            self.body.local_set(res_i32);
            self.body.br(2);

            self.body.end();
            self.body.end();

            let val_loc = self.alloc_i64_temp();
            self.emit_get_elem_fast_int_val(obj_val, idx_val, val_loc);
            self.emit_to_bool_i32_local(val_loc);
            self.body.local_set(res_i32);
            self.free_i64_temp(val_loc);

            self.body.end(); // $done
            self.wasm_depth -= 1;

            self.body.local_get(res_i32);
            self.free_i32_temp(res_i32);
            self.free_i64_temp(idx_val);
            self.free_i64_temp(obj_val);
            self.restore_temps(mark);
            return Ok(());
        }

        let mark = self.save_temps();
        let obj_val = self.alloc_i64_temp();
        let key_val = self.alloc_i64_temp();
        let res_loc = self.alloc_i64_temp();
        self.emit_ir(arena, obj, ValRepr::JsVal)?;
        self.body.local_set(obj_val);
        if !key_flags.cannot_gc() && !obj_flags.is_const_local() {
            let root = self.alloc_slot();
            self.body.local_get(self.l_faddr);
            self.body.local_get(obj_val);
            self.body.i64_store(3, root * 8);
        }
        if key_flags.is_unboxed_int() {
            self.emit_ir(arena, key, ValRepr::Int64)?;
            self.body.local_set(key_val);
            self.emit_get_elem_fast_int_val(obj_val, key_val, res_loc);
        } else {
            self.emit_ir(arena, key, ValRepr::JsVal)?;
            self.body.local_set(key_val);
            self.emit_get_elem_fast_val(obj_val, key_val, res_loc);
        }
        if want != ValRepr::Discard {
            self.body.local_get(res_loc);
            self.emit_coerce(ValRepr::JsVal, want);
        }
        self.free_i64_temp(res_loc);
        self.free_i64_temp(key_val);
        self.free_i64_temp(obj_val);
        self.restore_temps(mark);
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn emit_ir_math_unary(
        &mut self,
        arena: &IrArena<'_>,
        math_op: u32,
        obj_ast: &Expr,
        prop: &crate::ast::MemberProp,
        arg: IrId,
        args: &[crate::ast::CallArg],
        raw: &Expr,
        want: ValRepr,
    ) -> CompileResult<()> {
        if want == ValRepr::Float64 {
            let res_f = self.alloc_f64_temp();
            self.body.local_get(P_RT);
            self.body.i32_load(2, crate::gc::RT_OFF_FAST_MATH_VALID);
            self.body.if_void();
            self.wasm_depth += 1;
            self.emit_ir(arena, arg, ValRepr::Float64)?;
            emit_math_unary_f64_op(&mut self.body, math_op);
            self.body.local_set(res_f);
            self.body.else_op();
            self.emit_opaque(raw, ValRepr::Float64)?;
            self.body.local_set(res_f);
            self.body.end();
            self.wasm_depth -= 1;
            self.body.local_get(res_f);
            self.free_f64_temp(res_f);
            return Ok(());
        }

        let res_loc = self.alloc_i64_temp();
        let arg_val = self.alloc_i64_temp();
        self.body.local_get(P_RT);
        self.body.i32_load(2, crate::gc::RT_OFF_FAST_MATH_VALID);
        self.body.if_void();
        self.wasm_depth += 1;

        self.emit_ir(arena, arg, ValRepr::JsVal)?;
        self.body.local_tee(arg_val);
        self.body.i64_const(V_TAG_BASE as i64);
        self.body.i64_lt_u();
        self.body.if_void();
        // Fast path 1: f64
        self.body.local_get(arg_val);
        self.body.f64_reinterpret_i64();
        emit_math_unary_f64_op(&mut self.body, math_op);
        self.body.i64_reinterpret_f64();
        self.body.local_set(res_loc);
        self.body.else_op();
        self.body.local_get(arg_val);
        self.body.i64_const(V_INT_LO as i64);
        self.body.i64_ge_u();
        self.body.if_void();
        // Fast path 2: Int50 -> f64
        self.body.local_get(arg_val);
        self.body.i64_const(V_INT_BIAS as i64);
        self.body.i64_sub();
        self.body.f64_convert_i64_s();
        emit_math_unary_f64_op(&mut self.body, math_op);
        self.body.i64_reinterpret_f64();
        self.body.local_set(res_loc);
        self.body.else_op();
        // Non-numeric argument: invoke original intrinsic Math.<op>.
        self.wasm_depth += 2;
        let mark = self.save_temps();
        let a_slot = self.alloc_slot();
        let d_slot = self.alloc_slot();
        self.body.local_get(self.l_faddr);
        self.body.local_get(arg_val);
        self.body.i64_store(3, a_slot * 8);
        let f_math = self.mc.import_rt(crate::rt_abi::RtFn::MathUnary);
        self.body.local_get(P_RT);
        self.body.i32_const(math_op as i32);
        self.emit_abs_slot(a_slot);
        self.emit_abs_slot(d_slot);
        self.body.call(f_math);
        self.emit_check_throw();
        self.body.local_get(self.l_faddr);
        self.body.i64_load(3, d_slot * 8);
        self.body.local_set(res_loc);
        self.restore_temps(mark);
        self.wasm_depth -= 2;
        self.body.end();
        self.body.end();

        self.body.else_op();
        let mark_slow = self.save_temps();
        let callee_slot = self.alloc_slot();
        let this_slot = self.alloc_slot();
        let d_slot = self.alloc_slot();
        self.compile_expr(obj_ast, this_slot)?;
        self.emit_member_get(this_slot, prop, callee_slot)?;
        self.emit_invoke_maybe_optional(callee_slot, this_slot, args, false, d_slot)?;
        self.body.local_get(self.l_faddr);
        self.body.i64_load(3, d_slot * 8);
        self.body.local_set(res_loc);
        self.restore_temps(mark_slow);

        self.body.end();
        self.wasm_depth -= 1;
        if want != ValRepr::Discard {
            self.body.local_get(res_loc);
            self.emit_coerce(ValRepr::JsVal, want);
        }
        self.free_i64_temp(arg_val);
        self.free_i64_temp(res_loc);
        Ok(())
    }

    fn emit_ir_builtin_call(
        &mut self,
        kind: BuiltinFastCall<'_>,
        want: ValRepr,
    ) -> CompileResult<()> {
        let out = if want == ValRepr::Discard {
            None
        } else {
            Some(self.alloc_i64_temp())
        };
        match kind {
            BuiltinFastCall::ArrayPush { obj, prop, arg } => {
                self.emit_array_push_fast_val(obj, prop, arg, out)?;
            }
            BuiltinFastCall::StrCharCodeAt { obj, prop, idx } => {
                let loc = out.unwrap_or_else(|| self.alloc_i64_temp());
                self.emit_str_char_code_at_fast_val(obj, prop, idx, loc)?;
                if out.is_none() {
                    self.free_i64_temp(loc);
                }
            }
            BuiltinFastCall::StrSlice {
                obj,
                prop,
                start,
                end,
            } => {
                let loc = out.unwrap_or_else(|| self.alloc_i64_temp());
                self.emit_str_slice_fast_val(obj, prop, start, end, loc)?;
                if out.is_none() {
                    self.free_i64_temp(loc);
                }
            }
            BuiltinFastCall::StrIndexOf { obj, prop, needle } => {
                let loc = out.unwrap_or_else(|| self.alloc_i64_temp());
                self.emit_str_index_of_fast_val(obj, prop, needle, loc)?;
                if out.is_none() {
                    self.free_i64_temp(loc);
                }
            }
            BuiltinFastCall::MapGet { obj, prop, key } => {
                self.emit_map_get_fast_val(obj, prop, key, out)?;
            }
            BuiltinFastCall::MapSet {
                obj,
                prop,
                key,
                val,
            } => {
                self.emit_map_set_fast_val(obj, prop, key, val, out)?;
            }
            BuiltinFastCall::SetAdd { obj, prop, key } => {
                self.emit_set_add_fast_val(obj, prop, key, out)?;
            }
            BuiltinFastCall::MapSetBool {
                obj,
                prop,
                key,
                is_delete,
            } => {
                self.emit_map_set_bool_fast_val(obj, prop, key, is_delete, out)?;
            }
            BuiltinFastCall::PromiseThen {
                obj,
                prop,
                ful,
                rej,
            } => {
                self.emit_promise_then_fast_val(obj, prop, ful, rej, out)?;
            }
        }
        if let Some(res_loc) = out {
            self.body.local_get(res_loc);
            self.free_i64_temp(res_loc);
            self.emit_coerce(ValRepr::JsVal, want);
        }
        Ok(())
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
                let mark = self.save_temps();
                let cur_val = self.alloc_i64_temp();
                let rhs_val = self.alloc_i64_temp();
                let res_loc = self.alloc_i64_temp();
                self.emit_env_get_hop0_val(slot, cur_val);
                if !r_flags.cannot_gc() {
                    let root = self.alloc_slot();
                    self.body.local_get(self.l_faddr);
                    self.body.local_get(cur_val);
                    self.body.i64_store(3, root * 8);
                }
                self.emit_ir(arena, right, ValRepr::JsVal)?;
                self.body.local_set(rhs_val);
                self.emit_binop_val(bin_op, cur_val, rhs_val, res_loc);
                self.emit_env_set_hop0_val(slot, res_loc);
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
            let sym = self.mc.intern_sym(name);
            self.emit_set_prop_ic_val_cse(obj_val, cse, sym, val_loc);
            self.free_i64_temp(val_loc);
            self.free_i64_temp(obj_val);
            self.restore_temps(mark);
            return Ok(());
        }

        let bin_op = compound_fast_binop(op).expect("ir only builds fast compound ops");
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
        if matches!(bin_op, BinOp::Add | BinOp::Sub | BinOp::Mul | BinOp::Div)
            && r_flags.prefers_f64()
        {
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
        self.emit_set_prop_ic_val(obj_val, sym, res_loc);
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

#[inline]
fn emit_i32_bitop(body: &mut crate::wasm_emit::FuncBody, op: BinOp) {
    match op {
        BinOp::BitAnd => body.i32_and(),
        BinOp::BitOr => body.i32_or(),
        BinOp::BitXor => body.i32_xor(),
        BinOp::Shl => body.i32_shl(),
        BinOp::Shr => body.i32_shr_s(),
        BinOp::UShr => body.i32_shr_u(),
        _ => unreachable!(),
    }
}

pub(super) fn emit_math_unary_f64_op(body: &mut crate::wasm_emit::FuncBody, op: u32) {
    match op {
        crate::abi::MATH_UNOP_SQRT => body.f64_sqrt(),
        crate::abi::MATH_UNOP_ABS => body.f64_abs(),
        crate::abi::MATH_UNOP_FLOOR => body.f64_floor(),
        crate::abi::MATH_UNOP_CEIL => body.f64_ceil(),
        crate::abi::MATH_UNOP_TRUNC => body.f64_trunc(),
        _ => unreachable!("unknown inline Math unary op"),
    }
}
