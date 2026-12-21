//! Register-backed WASM `i64` value-stack expression lowering and fused `i32`
//! branch conditionals for synchronous compiled JS functions.
//!
//! Keeps hot expression intermediates, monomorphic property ICs, dense array
//! accesses, numeric binary/unary ops, and branch comparisons directly in WASM
//! SSA locals/registers rather than round-tripping through linear-memory
//! `ShadowStack` temporaries. Cold fallback paths materialize `ShadowStack`
//! slots on demand before calling `js_rt_*` runtime helpers.

use crate::ast::{AssignOp, AssignTarget, BinOp, CallArg, Expr, LogicOp, MemberProp, UnaryOp};
use crate::value::{JsValue, TAG_OBJECT, V_BOOL_FALSE, V_INT_BIAS, V_INT_LO, V_TAG_BASE};

use super::capture::is_anonymous_fn_def;
use super::expr::{const_eval_expr, emit_math_unary_f64_op};
use super::fast_ops::{
    compound_fast_binop, emit_f64_arith_op, emit_f64_cmp_op, emit_i64_s_cmp_op, emit_num_to_f64,
    is_fast_binop, is_fast_cmp,
};
use super::{FuncCompiler, P_FAST_THIS, P_RT, VarStorage};

impl<'a, 'b> FuncCompiler<'a, 'b> {
    /// Returns true if evaluating `expr` is guaranteed not to allocate on the
    /// GC heap or invoke any runtime helper that can trigger garbage collection.
    pub(super) fn expr_cannot_gc(&self, expr: &Expr) -> bool {
        match expr {
            Expr::Number(_) | Expr::Bool(_) | Expr::Null => true,
            Expr::Ident(name) => matches!(
                self.resolve_var(name),
                Some(
                    VarStorage::Local {
                        wasm_local: Some(_),
                        tdz: false,
                        ..
                    } | VarStorage::FastParam { .. }
                        | VarStorage::UnboxedInt { .. }
                        | VarStorage::UnboxedF64 { .. }
                )
            ),
            Expr::Unary(UnaryOp::Neg | UnaryOp::Pos | UnaryOp::BitNot, inner) => {
                self.expr_is_pure_number(inner)
            }
            Expr::Binary(
                BinOp::Add
                | BinOp::Sub
                | BinOp::Mul
                | BinOp::Div
                | BinOp::BitAnd
                | BinOp::BitOr
                | BinOp::BitXor
                | BinOp::Shl
                | BinOp::Shr
                | BinOp::UShr,
                l,
                r,
            ) => self.expr_is_pure_number(l) && self.expr_is_pure_number(r),
            _ => false,
        }
    }

    /// Returns true if `expr` is a pure numeric expression with no runtime calls,
    /// property reads, side effects, or throws (literals + unboxed numeric locals
    /// + arithmetic/bitwise ops on them).
    pub(super) fn expr_is_pure_number(&self, expr: &Expr) -> bool {
        match expr {
            Expr::Number(_) => true,
            Expr::Ident(name) => matches!(
                self.resolve_var(name),
                Some(VarStorage::UnboxedInt { .. } | VarStorage::UnboxedF64 { .. })
            ),
            Expr::Unary(UnaryOp::Neg | UnaryOp::Pos | UnaryOp::BitNot, inner) => {
                self.expr_is_pure_number(inner)
            }
            Expr::Binary(
                BinOp::Add
                | BinOp::Sub
                | BinOp::Mul
                | BinOp::Div
                | BinOp::BitAnd
                | BinOp::BitOr
                | BinOp::BitXor
                | BinOp::Shl
                | BinOp::Shr
                | BinOp::UShr,
                l,
                r,
            ) => self.expr_is_pure_number(l) && self.expr_is_pure_number(r),
            _ => false,
        }
    }

    /// Returns true if `expr` can be evaluated directly as an unboxed signed
    /// `i64` in `[-2^48, 2^48]` without boxing/unboxing or overflow checks.
    pub(super) fn expr_is_unboxed_int(&self, expr: &Expr) -> bool {
        match expr {
            Expr::Number(n) => super::num_analysis::as_safe_i64_lit(*n).is_some(),
            Expr::Ident(name) => {
                matches!(self.resolve_var(name), Some(VarStorage::UnboxedInt { .. }))
            }
            Expr::Binary(
                BinOp::BitAnd
                | BinOp::BitOr
                | BinOp::BitXor
                | BinOp::Shl
                | BinOp::Shr
                | BinOp::UShr,
                l,
                r,
            ) => self.expr_is_unboxed_int(l) && self.expr_is_unboxed_int(r),
            _ => false,
        }
    }

    /// Returns true iff `expr` is statically guaranteed to produce a JS Number
    /// whenever it completes without throwing (never a String, BigInt, or Object).
    pub(super) fn expr_is_definitely_number(&self, expr: &Expr) -> bool {
        match expr {
            Expr::Number(_) => true,
            Expr::Ident(name) => matches!(
                self.resolve_var(name),
                Some(VarStorage::UnboxedInt { .. } | VarStorage::UnboxedF64 { .. })
            ),
            Expr::Unary(UnaryOp::Pos, _) => true,
            Expr::Unary(UnaryOp::Neg | UnaryOp::BitNot, inner) => {
                self.expr_is_definitely_number(inner)
            }
            Expr::Binary(BinOp::Add, l, r) => {
                self.expr_is_definitely_number(l) && self.expr_is_definitely_number(r)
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
            ) => self.expr_is_definitely_number(l) || self.expr_is_definitely_number(r),
            Expr::Conditional { cons, alt, .. } => {
                self.expr_is_definitely_number(cons) && self.expr_is_definitely_number(alt)
            }
            _ => false,
        }
    }

    /// Returns true when a proven-Number `Add|Sub|Mul|Div` expression should
    /// lower directly through raw WASM `f64` arithmetic instead of boxed `i64`.
    pub(super) fn expr_prefers_f64(&self, expr: &Expr) -> bool {
        if !self.expr_is_definitely_number(expr) {
            return false;
        }
        fn has_f64_hint(fc: &FuncCompiler<'_, '_>, e: &Expr) -> bool {
            match e {
                Expr::Number(n) => super::num_analysis::as_safe_i64_lit(*n).is_none(),
                Expr::Ident(name) => {
                    matches!(fc.resolve_var(name), Some(VarStorage::UnboxedF64 { .. }))
                }
                Expr::Binary(BinOp::Div, _, _) => true,
                Expr::Binary(BinOp::Add | BinOp::Sub | BinOp::Mul, l, r) => {
                    has_f64_hint(fc, l) || has_f64_hint(fc, r)
                }
                Expr::Unary(UnaryOp::Neg | UnaryOp::Pos, inner) => has_f64_hint(fc, inner),
                _ => false,
            }
        }
        has_f64_hint(self, expr)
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

    /// Evaluates `expr` directly to a raw unboxed signed `i64` (used for
    /// `UnboxedInt` bindings, bounded integer loop bounds/steps, and array indices).
    pub(super) fn compile_expr_int64(&mut self, expr: &Expr) -> Result<(), String> {
        if let Some(i) = const_eval_expr(expr).and_then(JsValue::as_int) {
            self.body.i64_const(i);
            return Ok(());
        }

        match expr {
            Expr::Number(n) => {
                if let Some(i) = super::num_analysis::as_safe_i64_lit(*n) {
                    self.body.i64_const(i);
                    return Ok(());
                }
            }
            Expr::Ident(name) => {
                if let Some(VarStorage::UnboxedInt { wasm_local, .. }) = self.resolve_var(name) {
                    self.body.local_get(wasm_local);
                    return Ok(());
                }
            }
            Expr::Binary(
                op @ (BinOp::BitAnd
                | BinOp::BitOr
                | BinOp::BitXor
                | BinOp::Shl
                | BinOp::Shr
                | BinOp::UShr),
                lhs,
                rhs,
            ) if self.expr_is_unboxed_int(lhs) && self.expr_is_unboxed_int(rhs) => {
                self.compile_expr_int64(lhs)?;
                self.body.i32_wrap_i64();
                self.compile_expr_int64(rhs)?;
                self.body.i32_wrap_i64();
                match op {
                    BinOp::BitAnd => self.body.i32_and(),
                    BinOp::BitOr => self.body.i32_or(),
                    BinOp::BitXor => self.body.i32_xor(),
                    BinOp::Shl => self.body.i32_shl(),
                    BinOp::Shr => self.body.i32_shr_s(),
                    BinOp::UShr => self.body.i32_shr_u(),
                    _ => unreachable!(),
                }
                if matches!(op, BinOp::UShr) {
                    self.body.i64_extend_i32_u();
                } else {
                    self.body.i64_extend_i32_s();
                }
                return Ok(());
            }
            Expr::Binary(op @ (BinOp::Add | BinOp::Sub | BinOp::Mul), lhs, rhs)
                if self.expr_is_unboxed_int(lhs) && self.expr_is_unboxed_int(rhs) =>
            {
                self.compile_expr_int64(lhs)?;
                self.compile_expr_int64(rhs)?;
                match op {
                    BinOp::Add => self.body.i64_add(),
                    BinOp::Sub => self.body.i64_sub(),
                    BinOp::Mul => self.body.i64_mul(),
                    _ => unreachable!(),
                }
                return Ok(());
            }
            _ => {}
        }
        self.compile_expr_i64(expr)?;
        self.emit_any_i64_to_unboxed_int();
        Ok(())
    }

    /// Evaluates `expr` directly to a raw IEEE-754 `f64` register without
    /// NaN-boxing intermediates, preserving exact ECMA-262 evaluation order.
    pub(super) fn compile_expr_f64(&mut self, expr: &Expr) -> Result<(), String> {
        if let Some(n) = const_eval_expr(expr).and_then(JsValue::as_number) {
            self.body.f64_const(n);
            return Ok(());
        }

        match expr {
            Expr::Ident(name) => {
                if let Some(storage) = self.resolve_var(name) {
                    match storage {
                        VarStorage::UnboxedF64 { wasm_local, .. } => {
                            self.body.local_get(wasm_local);
                            return Ok(());
                        }
                        VarStorage::UnboxedInt { wasm_local, .. } => {
                            self.body.local_get(wasm_local);
                            self.body.f64_convert_i64_s();
                            return Ok(());
                        }
                        _ => {}
                    }
                }
            }
            Expr::Unary(UnaryOp::Neg, inner) if self.expr_is_definitely_number(inner) => {
                self.compile_expr_f64(inner)?;
                self.body.f64_neg();
                return Ok(());
            }
            Expr::Unary(UnaryOp::Pos, inner) => {
                self.compile_expr_f64(inner)?;
                return Ok(());
            }
            Expr::Binary(op @ (BinOp::Add | BinOp::Sub | BinOp::Mul | BinOp::Div), lhs, rhs)
                if self.expr_is_definitely_number(expr) =>
            {
                if self.expr_is_definitely_number(lhs) || self.expr_is_pure_number(rhs) {
                    self.compile_expr_f64(lhs)?;
                    self.compile_expr_f64(rhs)?;
                    emit_f64_arith_op(&mut self.body, *op);
                } else {
                    // Evaluate `lhs` before `rhs`, then coerce `lhs` after `rhs` (ECMA-262 order).
                    let mark = self.save_temps();
                    let l_loc = self.alloc_i64_temp();
                    let r_f = self.alloc_f64_temp();
                    self.compile_expr_i64(lhs)?;
                    self.body.local_set(l_loc);
                    if !self.expr_cannot_gc(rhs) && !self.expr_is_const_local(lhs) {
                        let root = self.alloc_slot();
                        self.body.local_get(self.l_faddr);
                        self.body.local_get(l_loc);
                        self.body.i64_store(3, root * 8);
                    }
                    self.compile_expr_f64(rhs)?;
                    self.body.local_set(r_f);
                    self.body.local_get(l_loc);
                    self.emit_any_i64_to_f64();
                    self.body.local_get(r_f);
                    emit_f64_arith_op(&mut self.body, *op);
                    self.free_f64_temp(r_f);
                    self.free_i64_temp(l_loc);
                    self.restore_temps(mark);
                }
                return Ok(());
            }
            Expr::Call {
                callee,
                args,
                optional: false,
            } if !self.has_direct_eval
                && !self.is_direct_eval
                && self.resolve_var("Math").is_none() =>
            {
                if let [CallArg::Expr(arg_expr)] = args.as_slice()
                    && let Expr::Member {
                        obj,
                        prop: MemberProp::Named(method),
                        optional: false,
                    } = callee.as_ref()
                    && matches!(obj.as_ref(), Expr::Ident(id) if id == "Math")
                    && let Some(math_op) = match method.as_str() {
                        "sqrt" => Some(crate::abi::MATH_UNOP_SQRT),
                        "abs" => Some(crate::abi::MATH_UNOP_ABS),
                        "floor" => Some(crate::abi::MATH_UNOP_FLOOR),
                        "ceil" => Some(crate::abi::MATH_UNOP_CEIL),
                        "trunc" => Some(crate::abi::MATH_UNOP_TRUNC),
                        _ => None,
                    }
                {
                    let res_f = self.alloc_f64_temp();
                    self.body.local_get(P_RT);
                    self.body.i32_load(2, crate::gc::RT_OFF_FAST_MATH_VALID);
                    self.body.if_void();
                    self.wasm_depth += 1;
                    self.compile_expr_f64(arg_expr)?;
                    emit_math_unary_f64_op(&mut self.body, math_op);
                    self.body.local_set(res_f);
                    self.body.else_op();
                    self.compile_expr_i64(expr)?;
                    self.emit_any_i64_to_f64();
                    self.body.local_set(res_f);
                    self.body.end();
                    self.wasm_depth -= 1;
                    self.body.local_get(res_f);
                    self.free_f64_temp(res_f);
                    return Ok(());
                }
            }
            _ => {}
        }
        self.compile_expr_i64(expr)?;
        self.emit_any_i64_to_f64();
        Ok(())
    }

    /// Returns true if `expr` is an identifier bound to a `const` local
    /// variable whose `ShadowStack` slot permanently roots its value for the
    /// lifetime of the enclosing scope (cannot be reassigned by subexpressions).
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

    /// Evaluates `expr` and pushes its 64-bit NaN-boxed [`JsValue`] directly
    /// onto the WASM operand stack (avoiding `ShadowStack` temp slots on fast paths).
    pub(super) fn compile_expr_i64(&mut self, expr: &Expr) -> Result<(), String> {
        if self.is_suspendable() {
            let tmp = self.alloc_slot();
            self.compile_expr(expr, tmp)?;
            self.body.local_get(self.l_faddr);
            self.body.i64_load(3, tmp * 8);
            return Ok(());
        }

        if let Some(val) = const_eval_expr(expr) {
            self.body.i64_const(val.to_bits() as i64);
            return Ok(());
        }

        match expr {
            Expr::This if self.is_fast_reg && !self.uses_captured_this => {
                self.body.local_get(P_FAST_THIS);
                Ok(())
            }
            Expr::Conditional { test, cons, alt } => {
                let res_loc = self.alloc_i64_temp();
                self.compile_cond_i32(test)?;
                self.body.if_void();
                self.wasm_depth += 1;
                self.compile_expr_i64(cons)?;
                self.body.local_set(res_loc);
                self.body.else_op();
                self.compile_expr_i64(alt)?;
                self.body.local_set(res_loc);
                self.body.end();
                self.wasm_depth -= 1;
                self.body.local_get(res_loc);
                self.free_i64_temp(res_loc);
                Ok(())
            }
            Expr::Ident(name) => {
                if let Some(storage) = self.resolve_var(name) {
                    match storage {
                        VarStorage::Local {
                            slot,
                            wasm_local: Some(loc),
                            tdz,
                            ..
                        } => {
                            self.emit_read_local_to_stack(name, slot, Some(loc), tdz);
                            return Ok(());
                        }
                        VarStorage::FastParam { wasm_local, .. } => {
                            self.body.local_get(wasm_local);
                            return Ok(());
                        }
                        VarStorage::UnboxedInt { wasm_local, .. } => {
                            self.body.local_get(wasm_local);
                            self.body.i64_const(V_INT_BIAS as i64);
                            self.body.i64_add();
                            return Ok(());
                        }
                        VarStorage::UnboxedF64 { wasm_local, .. } => {
                            self.body.local_get(wasm_local);
                            self.body.i64_reinterpret_f64();
                            return Ok(());
                        }
                        VarStorage::Env { env_idx, slot, .. } if self.env_hops(env_idx) == 0 => {
                            let res_loc = self.alloc_i64_temp();
                            self.emit_env_get_hop0_val(slot, res_loc);
                            self.body.local_get(res_loc);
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
                            self.body.local_get(res_loc);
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
                    self.body.local_get(res_loc);
                    self.free_i64_temp(res_loc);
                    return Ok(());
                }
                let mark = self.save_temps();
                let tmp = self.alloc_slot();
                self.emit_var_get(name, tmp)?;
                self.body.local_get(self.l_faddr);
                self.body.i64_load(3, tmp * 8);
                self.restore_temps(mark);
                Ok(())
            }
            Expr::Member {
                obj,
                prop: MemberProp::Named(name),
                optional: false,
            } => {
                let res_loc = self.alloc_i64_temp();
                self.emit_get_prop_ic_val_cse(obj, name, res_loc)?;
                self.body.local_get(res_loc);
                self.free_i64_temp(res_loc);
                Ok(())
            }
            Expr::Member {
                obj,
                prop: MemberProp::Computed(key_expr),
                optional: false,
            } => {
                let mark = self.save_temps();
                let obj_val = self.alloc_i64_temp();
                let key_val = self.alloc_i64_temp();
                let res_loc = self.alloc_i64_temp();
                self.compile_expr_i64(obj)?;
                self.body.local_set(obj_val);
                if !self.expr_cannot_gc(key_expr) && !self.expr_is_const_local(obj) {
                    let root = self.alloc_slot();
                    self.body.local_get(self.l_faddr);
                    self.body.local_get(obj_val);
                    self.body.i64_store(3, root * 8);
                }
                if self.expr_is_unboxed_int(key_expr) {
                    self.compile_expr_int64(key_expr)?;
                    self.body.local_set(key_val);
                    self.emit_get_elem_fast_int_val(obj_val, key_val, res_loc);
                } else {
                    self.compile_expr_i64(key_expr)?;
                    self.body.local_set(key_val);
                    self.emit_get_elem_fast_val(obj_val, key_val, res_loc);
                }
                self.body.local_get(res_loc);
                self.free_i64_temp(res_loc);
                self.free_i64_temp(key_val);
                self.free_i64_temp(obj_val);
                self.restore_temps(mark);
                Ok(())
            }
            Expr::Binary(op, lhs, rhs) if is_fast_binop(*op) => {
                if matches!(op, BinOp::Add | BinOp::Sub | BinOp::Mul | BinOp::Div)
                    && self.expr_prefers_f64(expr)
                {
                    self.compile_expr_f64(expr)?;
                    self.body.i64_reinterpret_f64();
                    return Ok(());
                }
                if matches!(
                    op,
                    BinOp::BitAnd
                        | BinOp::BitOr
                        | BinOp::BitXor
                        | BinOp::Shl
                        | BinOp::Shr
                        | BinOp::UShr
                ) && self.expr_is_unboxed_int(lhs)
                    && self.expr_is_unboxed_int(rhs)
                {
                    self.compile_expr_int64(expr)?;
                    self.body.i64_const(V_INT_BIAS as i64);
                    self.body.i64_add();
                    return Ok(());
                }
                let mark = self.save_temps();
                let l_val = self.alloc_i64_temp();
                let r_val = self.alloc_i64_temp();
                let res_loc = self.alloc_i64_temp();
                self.compile_expr_i64(lhs)?;
                self.body.local_set(l_val);
                if !self.expr_cannot_gc(rhs) && !self.expr_is_const_local(lhs) {
                    self.emit_root_i64_across_gc(l_val);
                }
                self.compile_expr_i64(rhs)?;
                self.body.local_set(r_val);
                self.emit_binop_val(*op, l_val, r_val, res_loc);
                self.body.local_get(res_loc);
                self.free_i64_temp(res_loc);
                self.free_i64_temp(r_val);
                self.free_i64_temp(l_val);
                self.restore_temps(mark);
                Ok(())
            }
            Expr::Unary(UnaryOp::Not, arg) => {
                self.compile_cond_i32(arg)?;
                self.body.i32_eqz();
                self.body.i64_extend_i32_u();
                self.body.i64_const(V_BOOL_FALSE as i64);
                self.body.i64_or();
                Ok(())
            }
            Expr::Unary(UnaryOp::Neg, arg) => {
                let arg_val = self.alloc_i64_temp();
                let res_loc = self.alloc_i64_temp();
                self.compile_expr_i64(arg)?;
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
                self.body.local_get(res_loc);
                self.free_i64_temp(res_loc);
                self.free_i64_temp(arg_val);
                Ok(())
            }
            Expr::Call {
                callee,
                args,
                optional: false,
            } => {
                if !self.has_direct_eval
                    && !self.is_direct_eval
                    && self.resolve_var("Math").is_none()
                    && let [CallArg::Expr(arg_expr)] = args.as_slice()
                    && let Expr::Member {
                        obj,
                        prop: prop @ MemberProp::Named(method),
                        optional: false,
                    } = callee.as_ref()
                    && matches!(obj.as_ref(), Expr::Ident(id) if id == "Math")
                    && let Some(math_op) = match method.as_str() {
                        "sqrt" => Some(crate::abi::MATH_UNOP_SQRT),
                        "abs" => Some(crate::abi::MATH_UNOP_ABS),
                        "floor" => Some(crate::abi::MATH_UNOP_FLOOR),
                        "ceil" => Some(crate::abi::MATH_UNOP_CEIL),
                        "trunc" => Some(crate::abi::MATH_UNOP_TRUNC),
                        _ => None,
                    }
                {
                    let res_loc = self.alloc_i64_temp();
                    let arg_val = self.alloc_i64_temp();
                    self.body.local_get(P_RT);
                    self.body.i32_load(2, crate::gc::RT_OFF_FAST_MATH_VALID);
                    self.body.if_void();
                    self.wasm_depth += 1;

                    self.compile_expr_i64(arg_expr)?;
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
                    self.compile_expr(obj, this_slot)?;
                    self.emit_member_get(this_slot, prop, callee_slot)?;
                    self.emit_invoke_maybe_optional(callee_slot, this_slot, args, false, d_slot)?;
                    self.body.local_get(self.l_faddr);
                    self.body.i64_load(3, d_slot * 8);
                    self.body.local_set(res_loc);
                    self.restore_temps(mark_slow);

                    self.body.end();
                    self.wasm_depth -= 1;
                    self.body.local_get(res_loc);
                    self.free_i64_temp(arg_val);
                    self.free_i64_temp(res_loc);
                    return Ok(());
                }
                if let Expr::Member {
                    obj,
                    prop: prop @ MemberProp::Named(method),
                    optional: false,
                } = callee.as_ref()
                {
                    match (method.as_str(), args.as_slice()) {
                        ("push", [CallArg::Expr(arg_expr)]) => {
                            let res_loc = self.alloc_i64_temp();
                            self.emit_array_push_fast_val(obj, prop, arg_expr, Some(res_loc))?;
                            self.body.local_get(res_loc);
                            self.free_i64_temp(res_loc);
                            return Ok(());
                        }
                        ("charCodeAt", [CallArg::Expr(idx_expr)]) => {
                            let res_loc = self.alloc_i64_temp();
                            self.emit_str_char_code_at_fast_val(obj, prop, idx_expr, res_loc)?;
                            self.body.local_get(res_loc);
                            self.free_i64_temp(res_loc);
                            return Ok(());
                        }
                        ("slice", [CallArg::Expr(start_expr), CallArg::Expr(end_expr)]) => {
                            let res_loc = self.alloc_i64_temp();
                            self.emit_str_slice_fast_val(obj, prop, start_expr, end_expr, res_loc)?;
                            self.body.local_get(res_loc);
                            self.free_i64_temp(res_loc);
                            return Ok(());
                        }
                        ("indexOf", [CallArg::Expr(needle_expr)]) => {
                            let res_loc = self.alloc_i64_temp();
                            self.emit_str_index_of_fast_val(obj, prop, needle_expr, res_loc)?;
                            self.body.local_get(res_loc);
                            self.free_i64_temp(res_loc);
                            return Ok(());
                        }
                        ("get", [CallArg::Expr(key_expr)]) => {
                            let res_loc = self.alloc_i64_temp();
                            self.emit_map_get_fast_val(obj, prop, key_expr, Some(res_loc))?;
                            self.body.local_get(res_loc);
                            self.free_i64_temp(res_loc);
                            return Ok(());
                        }
                        ("set", [CallArg::Expr(key_expr), CallArg::Expr(val_expr)]) => {
                            let res_loc = self.alloc_i64_temp();
                            self.emit_map_set_fast_val(
                                obj,
                                prop,
                                key_expr,
                                val_expr,
                                Some(res_loc),
                            )?;
                            self.body.local_get(res_loc);
                            self.free_i64_temp(res_loc);
                            return Ok(());
                        }
                        ("add", [CallArg::Expr(key_expr)]) => {
                            let res_loc = self.alloc_i64_temp();
                            self.emit_set_add_fast_val(obj, prop, key_expr, Some(res_loc))?;
                            self.body.local_get(res_loc);
                            self.free_i64_temp(res_loc);
                            return Ok(());
                        }
                        ("has", [CallArg::Expr(key_expr)]) => {
                            let res_loc = self.alloc_i64_temp();
                            self.emit_map_set_bool_fast_val(
                                obj,
                                prop,
                                key_expr,
                                false,
                                Some(res_loc),
                            )?;
                            self.body.local_get(res_loc);
                            self.free_i64_temp(res_loc);
                            return Ok(());
                        }
                        ("delete", [CallArg::Expr(key_expr)]) => {
                            let res_loc = self.alloc_i64_temp();
                            self.emit_map_set_bool_fast_val(
                                obj,
                                prop,
                                key_expr,
                                true,
                                Some(res_loc),
                            )?;
                            self.body.local_get(res_loc);
                            self.free_i64_temp(res_loc);
                            return Ok(());
                        }
                        ("then", [CallArg::Expr(ful_expr)]) => {
                            let res_loc = self.alloc_i64_temp();
                            self.emit_promise_then_fast_val(
                                obj,
                                prop,
                                ful_expr,
                                None,
                                Some(res_loc),
                            )?;
                            self.body.local_get(res_loc);
                            self.free_i64_temp(res_loc);
                            return Ok(());
                        }
                        ("then", [CallArg::Expr(ful_expr), CallArg::Expr(rej_expr)]) => {
                            let res_loc = self.alloc_i64_temp();
                            self.emit_promise_then_fast_val(
                                obj,
                                prop,
                                ful_expr,
                                Some(rej_expr),
                                Some(res_loc),
                            )?;
                            self.body.local_get(res_loc);
                            self.free_i64_temp(res_loc);
                            return Ok(());
                        }
                        _ => {}
                    }
                }
                let res_loc = self.alloc_i64_temp();
                if self.try_emit_fast_reg_call_val(expr, callee, args, Some(res_loc))? {
                    self.body.local_get(res_loc);
                    self.free_i64_temp(res_loc);
                    return Ok(());
                }
                self.free_i64_temp(res_loc);
                let mark = self.save_temps();
                let tmp = self.alloc_slot();
                self.compile_expr(expr, tmp)?;
                self.body.local_get(self.l_faddr);
                self.body.i64_load(3, tmp * 8);
                self.restore_temps(mark);
                Ok(())
            }
            _ => {
                let mark = self.save_temps();
                let tmp = self.alloc_slot();
                self.compile_expr(expr, tmp)?;
                self.body.local_get(self.l_faddr);
                self.body.i64_load(3, tmp * 8);
                self.restore_temps(mark);
                Ok(())
            }
        }
    }

    /// Evaluates `expr` as a boolean condition and pushes `i32` (`0` or `1`)
    /// directly onto the WASM stack, eliminating `V_BOOL_TRUE`/`V_BOOL_FALSE`
    /// boxing and `ShadowStack` round-trips for branches and loop conditions.
    pub(super) fn compile_cond_i32(&mut self, expr: &Expr) -> Result<(), String> {
        if self.is_suspendable() {
            let cond = self.alloc_slot();
            self.compile_expr(expr, cond)?;
            self.emit_to_bool_i32(cond);
            return Ok(());
        }

        match expr {
            Expr::Bool(b) => {
                self.body.i32_const(i32::from(*b));
                Ok(())
            }
            Expr::Unary(UnaryOp::Not, arg) => {
                self.compile_cond_i32(arg)?;
                self.body.i32_eqz();
                Ok(())
            }
            Expr::Logical(LogicOp::And, lhs, rhs) => {
                self.compile_cond_i32(lhs)?;
                self.body.if_i32();
                self.wasm_depth += 1;
                self.compile_cond_i32(rhs)?;
                self.body.else_op();
                self.body.i32_const(0);
                self.body.end();
                self.wasm_depth -= 1;
                Ok(())
            }
            Expr::Logical(LogicOp::Or, lhs, rhs) => {
                self.compile_cond_i32(lhs)?;
                self.body.if_i32();
                self.wasm_depth += 1;
                self.body.i32_const(1);
                self.body.else_op();
                self.compile_cond_i32(rhs)?;
                self.body.end();
                self.wasm_depth -= 1;
                Ok(())
            }
            Expr::Binary(op, lhs, rhs) if is_fast_cmp(*op) => {
                if self.expr_is_unboxed_int(lhs) && self.expr_is_unboxed_int(rhs) {
                    self.compile_expr_int64(lhs)?;
                    self.compile_expr_int64(rhs)?;
                    emit_i64_s_cmp_op(&mut self.body, *op);
                    return Ok(());
                }
                if self.expr_is_definitely_number(lhs) && self.expr_is_definitely_number(rhs) {
                    self.compile_expr_f64(lhs)?;
                    self.compile_expr_f64(rhs)?;
                    emit_f64_cmp_op(&mut self.body, *op);
                    return Ok(());
                }
                let mark = self.save_temps();
                let l_val = self.alloc_i64_temp();
                let r_val = self.alloc_i64_temp();
                self.compile_expr_i64(lhs)?;
                self.body.local_set(l_val);
                if !self.expr_cannot_gc(rhs) && !self.expr_is_const_local(lhs) {
                    self.emit_root_i64_across_gc(l_val);
                }
                self.compile_expr_i64(rhs)?;
                self.body.local_set(r_val);
                self.emit_cmp_i32_val(*op, l_val, r_val);
                self.free_i64_temp(r_val);
                self.free_i64_temp(l_val);
                self.restore_temps(mark);
                Ok(())
            }
            Expr::Member {
                obj: object,
                prop: MemberProp::Computed(idx_expr),
                optional: false,
            } if self.expr_is_unboxed_int(idx_expr) => {
                let mark = self.save_temps();
                let obj_val = self.alloc_i64_temp();
                let idx_val = self.alloc_i64_temp();
                let res_i32 = self.alloc_i32_temp();
                self.compile_expr_i64(object)?;
                self.body.local_set(obj_val);
                if !self.expr_cannot_gc(idx_expr) && !self.expr_is_const_local(object) {
                    self.emit_root_i64_across_gc(obj_val);
                }
                self.compile_expr_int64(idx_expr)?;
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
                Ok(())
            }
            _ => {
                let val_loc = self.alloc_i64_temp();
                self.compile_expr_i64(expr)?;
                self.body.local_set(val_loc);
                self.emit_to_bool_i32_local(val_loc);
                self.free_i64_temp(val_loc);
                Ok(())
            }
        }
    }

    /// Compiles an expression whose result is discarded (expression statements
    /// inside functions, `for` update clauses) using zero-temp register paths
    /// for `i++`/`i--`, `x = rhs`, `x op= rhs`, `o.p = rhs`, `o.p op= rhs`,
    /// and `a[i] = rhs`.
    pub(super) fn compile_expr_discard(&mut self, expr: &Expr) -> Result<(), String> {
        if self.is_suspendable() {
            let tmp = self.alloc_slot();
            return self.compile_expr(expr, tmp);
        }

        match expr {
            Expr::Update {
                op,
                target: AssignTarget::Ident(name),
                ..
            } => {
                if let Some(storage) = self.resolve_var(name) {
                    match storage {
                        VarStorage::UnboxedInt {
                            wasm_local,
                            is_const: false,
                        } => {
                            let step = if *op == crate::ast::UpdateOp::Inc {
                                1
                            } else {
                                -1
                            };
                            self.body.local_get(wasm_local);
                            self.body.i64_const(step);
                            self.body.i64_add();
                            self.body.local_set(wasm_local);
                            return Ok(());
                        }
                        VarStorage::UnboxedF64 {
                            wasm_local,
                            is_const: false,
                        } => {
                            let delta = if *op == crate::ast::UpdateOp::Inc {
                                1.0
                            } else {
                                -1.0
                            };
                            self.body.local_get(wasm_local);
                            self.body.f64_const(delta);
                            self.body.f64_add();
                            self.body.local_set(wasm_local);
                            return Ok(());
                        }
                        VarStorage::Local {
                            slot,
                            wasm_local: Some(loc),
                            is_const: false,
                            tdz,
                        } => {
                            let is_inc = *op == crate::ast::UpdateOp::Inc;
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
                            return Ok(());
                        }
                        _ => {}
                    }
                }
            }
            Expr::Assign {
                op: AssignOp::Assign,
                left: AssignTarget::Ident(name),
                right,
            } if !is_anonymous_fn_def(right) => {
                if let Some(storage) = self.resolve_var(name) {
                    match storage {
                        VarStorage::UnboxedInt {
                            wasm_local,
                            is_const: false,
                        } => {
                            self.compile_expr_int64(right)?;
                            self.body.local_set(wasm_local);
                            return Ok(());
                        }
                        VarStorage::UnboxedF64 {
                            wasm_local,
                            is_const: false,
                        } => {
                            self.compile_expr_f64(right)?;
                            self.body.local_set(wasm_local);
                            return Ok(());
                        }
                        VarStorage::Local {
                            slot,
                            wasm_local: Some(loc),
                            is_const: false,
                            tdz,
                        } => {
                            let val_loc = self.alloc_i64_temp();
                            self.compile_expr_i64(right)?;
                            self.body.local_set(val_loc);
                            if tdz {
                                self.emit_tdz_check_local(name, loc);
                            }
                            self.body.local_get(val_loc);
                            self.emit_write_local_from_stack(slot, Some(loc));
                            self.free_i64_temp(val_loc);
                            return Ok(());
                        }
                        VarStorage::Env {
                            env_idx,
                            slot,
                            is_const: false,
                        } if self.env_hops(env_idx) == 0 => {
                            let val_loc = self.alloc_i64_temp();
                            self.compile_expr_i64(right)?;
                            self.body.local_set(val_loc);
                            self.emit_env_set_hop0_val(slot, val_loc);
                            self.free_i64_temp(val_loc);
                            return Ok(());
                        }
                        VarStorage::GlobalLex {
                            sym,
                            cell_idx: Some(idx),
                            is_const: false,
                        } => {
                            let val_loc = self.alloc_i64_temp();
                            self.compile_expr_i64(right)?;
                            self.body.local_set(val_loc);
                            self.emit_global_lex_set_val(sym, idx, val_loc);
                            self.free_i64_temp(val_loc);
                            return Ok(());
                        }
                        _ => {}
                    }
                } else if !self.has_direct_eval
                    && !self.is_direct_eval
                    && let Some((lex_sym, idx)) = self.mc.lookup_global_lex_cell(name)
                {
                    let val_loc = self.alloc_i64_temp();
                    self.compile_expr_i64(right)?;
                    self.body.local_set(val_loc);
                    self.emit_global_lex_set_val(lex_sym, idx, val_loc);
                    self.free_i64_temp(val_loc);
                    return Ok(());
                }
            }
            Expr::Assign {
                op,
                left: AssignTarget::Ident(name),
                right,
            } => {
                if let Some(bin_op) = compound_fast_binop(*op)
                    && let Some(storage) = self.resolve_var(name)
                {
                    match storage {
                        VarStorage::UnboxedInt {
                            wasm_local,
                            is_const: false,
                        } => match bin_op {
                            BinOp::Add => {
                                self.body.local_get(wasm_local);
                                self.compile_expr_int64(right)?;
                                self.body.i64_add();
                                self.body.local_set(wasm_local);
                                return Ok(());
                            }
                            BinOp::BitAnd
                            | BinOp::BitOr
                            | BinOp::BitXor
                            | BinOp::Shl
                            | BinOp::Shr
                            | BinOp::UShr
                                if self.expr_is_unboxed_int(right) =>
                            {
                                self.body.local_get(wasm_local);
                                self.body.i32_wrap_i64();
                                self.compile_expr_int64(right)?;
                                self.body.i32_wrap_i64();
                                match bin_op {
                                    BinOp::BitAnd => self.body.i32_and(),
                                    BinOp::BitOr => self.body.i32_or(),
                                    BinOp::BitXor => self.body.i32_xor(),
                                    BinOp::Shl => self.body.i32_shl(),
                                    BinOp::Shr => self.body.i32_shr_s(),
                                    BinOp::UShr => self.body.i32_shr_u(),
                                    _ => unreachable!(),
                                }
                                if matches!(bin_op, BinOp::UShr) {
                                    self.body.i64_extend_i32_u();
                                } else {
                                    self.body.i64_extend_i32_s();
                                }
                                self.body.local_set(wasm_local);
                                return Ok(());
                            }
                            _ => {}
                        },
                        VarStorage::UnboxedF64 {
                            wasm_local,
                            is_const: false,
                        } if matches!(
                            bin_op,
                            BinOp::Add | BinOp::Sub | BinOp::Mul | BinOp::Div
                        ) =>
                        {
                            if self.expr_is_pure_number(right) {
                                self.body.local_get(wasm_local);
                                self.compile_expr_f64(right)?;
                                emit_f64_arith_op(&mut self.body, bin_op);
                                self.body.local_set(wasm_local);
                            } else {
                                // Preserve ECMA-262 LHS value capture before evaluating RHS.
                                let lhs_f = self.alloc_f64_temp();
                                self.body.local_get(wasm_local);
                                self.body.local_set(lhs_f);
                                self.compile_expr_f64(right)?;
                                let rhs_f = self.alloc_f64_temp();
                                self.body.local_set(rhs_f);
                                self.body.local_get(lhs_f);
                                self.body.local_get(rhs_f);
                                emit_f64_arith_op(&mut self.body, bin_op);
                                self.body.local_set(wasm_local);
                                self.free_f64_temp(rhs_f);
                                self.free_f64_temp(lhs_f);
                            }
                            return Ok(());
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
                            if !self.expr_cannot_gc(right) {
                                let root = self.alloc_slot();
                                self.body.local_get(self.l_faddr);
                                self.body.local_get(cur_val);
                                self.body.i64_store(3, root * 8);
                            }
                            self.compile_expr_i64(right)?;
                            self.body.local_set(rhs_val);
                            self.emit_binop_val(bin_op, cur_val, rhs_val, res_loc);
                            self.body.local_get(res_loc);
                            self.emit_write_local_from_stack(slot, Some(loc));
                            self.free_i64_temp(res_loc);
                            self.free_i64_temp(rhs_val);
                            self.free_i64_temp(cur_val);
                            self.restore_temps(mark);
                            return Ok(());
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
                            if !self.expr_cannot_gc(right) {
                                let root = self.alloc_slot();
                                self.body.local_get(self.l_faddr);
                                self.body.local_get(cur_val);
                                self.body.i64_store(3, root * 8);
                            }
                            self.compile_expr_i64(right)?;
                            self.body.local_set(rhs_val);
                            self.emit_binop_val(bin_op, cur_val, rhs_val, res_loc);
                            self.emit_env_set_hop0_val(slot, res_loc);
                            self.free_i64_temp(res_loc);
                            self.free_i64_temp(rhs_val);
                            self.free_i64_temp(cur_val);
                            self.restore_temps(mark);
                            return Ok(());
                        }
                        _ => {}
                    }
                }
            }
            Expr::Assign {
                op: AssignOp::Assign,
                left:
                    AssignTarget::Member {
                        obj,
                        prop: MemberProp::Named(name),
                    },
                right,
            } => {
                let mark = self.save_temps();
                let obj_val = self.alloc_i64_temp();
                let val_loc = self.alloc_i64_temp();
                let cse = self.resolve_prop_cse_var(obj).and_then(|v| {
                    self.lookup_prop_cse(v, name)
                        .map(|(s, b, _, sa)| (v, s, b, sa))
                });
                self.compile_expr_i64(obj)?;
                self.body.local_set(obj_val);
                if !self.expr_cannot_gc(right) && !self.expr_is_const_local(obj) {
                    let root = self.alloc_slot();
                    self.body.local_get(self.l_faddr);
                    self.body.local_get(obj_val);
                    self.body.i64_store(3, root * 8);
                }
                self.compile_expr_i64(right)?;
                self.body.local_set(val_loc);
                let sym = self.mc.intern_sym(name);
                self.emit_set_prop_ic_val_cse(obj_val, cse, sym, val_loc);
                self.free_i64_temp(val_loc);
                self.free_i64_temp(obj_val);
                self.restore_temps(mark);
                return Ok(());
            }
            Expr::Assign {
                op,
                left:
                    AssignTarget::Member {
                        obj,
                        prop: MemberProp::Named(name),
                    },
                right,
            } => {
                if let Some(bin_op) = compound_fast_binop(*op) {
                    let cse = self.resolve_prop_cse_var(obj).and_then(|v| {
                        self.lookup_prop_cse(v, name)
                            .map(|(s, b, _, sa)| (v, s, b, sa))
                    });
                    if let Some((var_loc, shape_loc, slots_base_loc, set_addr)) = cse {
                        self.emit_compound_member_assign_cse(
                            obj,
                            name,
                            bin_op,
                            right,
                            var_loc,
                            shape_loc,
                            slots_base_loc,
                            set_addr,
                        )?;
                        return Ok(());
                    }
                    let mark = self.save_temps();
                    let obj_val = self.alloc_i64_temp();
                    let cur_val = self.alloc_i64_temp();
                    let rhs_val = self.alloc_i64_temp();
                    let res_loc = self.alloc_i64_temp();
                    self.compile_expr_i64(obj)?;
                    self.body.local_set(obj_val);
                    if !self.expr_is_const_local(obj) {
                        let root = self.alloc_slot();
                        self.body.local_get(self.l_faddr);
                        self.body.local_get(obj_val);
                        self.body.i64_store(3, root * 8);
                    }
                    let sym = self.mc.intern_sym(name);
                    self.emit_get_prop_ic_val(obj_val, sym, cur_val);
                    if !self.expr_cannot_gc(right) {
                        let root = self.alloc_slot();
                        self.body.local_get(self.l_faddr);
                        self.body.local_get(cur_val);
                        self.body.i64_store(3, root * 8);
                    }
                    if matches!(bin_op, BinOp::Add | BinOp::Sub | BinOp::Mul | BinOp::Div)
                        && self.expr_prefers_f64(right)
                    {
                        let rhs_f = self.alloc_f64_temp();
                        self.compile_expr_f64(right)?;
                        self.body.local_set(rhs_f);
                        self.emit_binop_any_f64(bin_op, cur_val, rhs_f, res_loc);
                        self.free_f64_temp(rhs_f);
                    } else {
                        self.compile_expr_i64(right)?;
                        self.body.local_set(rhs_val);
                        self.emit_binop_val(bin_op, cur_val, rhs_val, res_loc);
                    }
                    self.emit_set_prop_ic_val(obj_val, sym, res_loc);
                    self.free_i64_temp(res_loc);
                    self.free_i64_temp(rhs_val);
                    self.free_i64_temp(cur_val);
                    self.free_i64_temp(obj_val);
                    self.restore_temps(mark);
                    return Ok(());
                }
            }
            Expr::Assign {
                op: AssignOp::Assign,
                left:
                    AssignTarget::Member {
                        obj,
                        prop: MemberProp::Computed(key_expr),
                    },
                right,
            } => {
                let mark = self.save_temps();
                let obj_val = self.alloc_i64_temp();
                let key_val = self.alloc_i64_temp();
                let val_loc = self.alloc_i64_temp();
                self.compile_expr_i64(obj)?;
                self.body.local_set(obj_val);
                if (!self.expr_cannot_gc(key_expr) || !self.expr_cannot_gc(right))
                    && !self.expr_is_const_local(obj)
                {
                    let root = self.alloc_slot();
                    self.body.local_get(self.l_faddr);
                    self.body.local_get(obj_val);
                    self.body.i64_store(3, root * 8);
                }
                if self.expr_is_unboxed_int(key_expr) {
                    self.compile_expr_int64(key_expr)?;
                    self.body.local_set(key_val);
                    self.compile_expr_i64(right)?;
                    self.body.local_set(val_loc);
                    self.emit_set_elem_fast_int_val(obj_val, key_val, val_loc);
                } else {
                    self.compile_expr_i64(key_expr)?;
                    self.body.local_set(key_val);
                    if !self.expr_cannot_gc(right) && !self.expr_is_const_local(key_expr) {
                        let root = self.alloc_slot();
                        self.body.local_get(self.l_faddr);
                        self.body.local_get(key_val);
                        self.body.i64_store(3, root * 8);
                    }
                    self.compile_expr_i64(right)?;
                    self.body.local_set(val_loc);
                    self.emit_set_elem_fast_val(obj_val, key_val, val_loc);
                }
                self.free_i64_temp(val_loc);
                self.free_i64_temp(key_val);
                self.free_i64_temp(obj_val);
                self.restore_temps(mark);
                return Ok(());
            }
            Expr::Call {
                callee,
                args,
                optional: false,
            } => {
                if let Expr::Member {
                    obj,
                    prop: prop @ MemberProp::Named(method),
                    optional: false,
                } = callee.as_ref()
                {
                    match (method.as_str(), args.as_slice()) {
                        ("push", [CallArg::Expr(arg_expr)]) => {
                            self.emit_array_push_fast_val(obj, prop, arg_expr, None)?;
                            return Ok(());
                        }
                        ("set", [CallArg::Expr(key_expr), CallArg::Expr(val_expr)]) => {
                            self.emit_map_set_fast_val(obj, prop, key_expr, val_expr, None)?;
                            return Ok(());
                        }
                        ("add", [CallArg::Expr(key_expr)]) => {
                            self.emit_set_add_fast_val(obj, prop, key_expr, None)?;
                            return Ok(());
                        }
                        ("delete", [CallArg::Expr(key_expr)]) => {
                            self.emit_map_set_bool_fast_val(obj, prop, key_expr, true, None)?;
                            return Ok(());
                        }
                        ("has", [CallArg::Expr(key_expr)]) => {
                            self.emit_map_set_bool_fast_val(obj, prop, key_expr, false, None)?;
                            return Ok(());
                        }
                        ("get", [CallArg::Expr(key_expr)]) => {
                            self.emit_map_get_fast_val(obj, prop, key_expr, None)?;
                            return Ok(());
                        }
                        ("then", [CallArg::Expr(ful_expr)]) => {
                            self.emit_promise_then_fast_val(obj, prop, ful_expr, None, None)?;
                            return Ok(());
                        }
                        ("then", [CallArg::Expr(ful_expr), CallArg::Expr(rej_expr)]) => {
                            self.emit_promise_then_fast_val(
                                obj,
                                prop,
                                ful_expr,
                                Some(rej_expr),
                                None,
                            )?;
                            return Ok(());
                        }
                        _ => {}
                    }
                }
                if self.try_emit_fast_reg_call_val(expr, callee, args, None)? {
                    return Ok(());
                }
            }
            _ => {}
        }

        let mark = self.save_temps();
        let tmp = self.alloc_slot();
        self.compile_expr(expr, tmp)?;
        self.restore_temps(mark);
        Ok(())
    }
}
