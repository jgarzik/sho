//! Register-backed WASM `i64` value-stack expression lowering and fused `i32`
//! branch conditionals for synchronous compiled JS functions.
//!
//! Keeps hot expression intermediates, monomorphic property ICs, dense array
//! accesses, numeric binary/unary ops, and branch comparisons directly in WASM
//! SSA locals/registers rather than round-tripping through linear-memory
//! `ShadowStack` temporaries. Cold fallback paths materialize `ShadowStack`
//! slots on demand before calling `js_rt_*` runtime helpers.

use crate::ast::{AssignOp, AssignTarget, BinOp, CallArg, Expr, LogicOp, MemberProp, UnaryOp};
use crate::value::{
    JsValue, TAG_OBJECT, TAG_STRING, TAG_UNDEFINED, V_BOOL_FALSE, V_BOOL_TRUE, V_EMPTY, V_I32_LO,
    V_INT_BIAS, V_INT_LO, V_NULL, V_TAG_BASE, V_UNDEFINED,
};

use super::capture::is_anonymous_fn_def;
use super::expr::{binop_code, const_eval_expr, emit_math_unary_f64_op};
use super::{ABRUPT_THROW, FuncCompiler, P_FAST_THIS, P_RT, SymRef, VarStorage};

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
    fn expr_prefers_f64(&self, expr: &Expr) -> bool {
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
        let f = self.mc.import_fn("js_rt_unary", 4, true);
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
        let f = self.mc.import_fn("js_rt_binop", 5, true);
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
            Expr::Number(n) => {
                self.body.f64_const(*n);
                return Ok(());
            }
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
            Expr::Number(n) => {
                self.body
                    .i64_const(JsValue::from_number(*n).to_bits() as i64);
                Ok(())
            }
            Expr::Bool(b) => {
                self.body
                    .i64_const(if *b { V_BOOL_TRUE } else { V_BOOL_FALSE } as i64);
                Ok(())
            }
            Expr::Null => {
                self.body.i64_const(V_NULL as i64);
                Ok(())
            }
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
                let f = self.mc.import_fn("js_rt_unary", 4, true);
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
                    let f_math = self.mc.import_fn("js_rt_math_unary", 4, true);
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
                            self.emit_array_push_fast_val(
                                obj,
                                prop,
                                args,
                                arg_expr,
                                Some(res_loc),
                            )?;
                            self.body.local_get(res_loc);
                            self.free_i64_temp(res_loc);
                            return Ok(());
                        }
                        ("charCodeAt", [CallArg::Expr(idx_expr)]) => {
                            let res_loc = self.alloc_i64_temp();
                            self.emit_str_char_code_at_fast_val(
                                obj, prop, args, idx_expr, res_loc,
                            )?;
                            self.body.local_get(res_loc);
                            self.free_i64_temp(res_loc);
                            return Ok(());
                        }
                        ("slice", [CallArg::Expr(start_expr), CallArg::Expr(end_expr)]) => {
                            let res_loc = self.alloc_i64_temp();
                            self.emit_str_slice_fast_val(
                                obj, prop, args, start_expr, end_expr, res_loc,
                            )?;
                            self.body.local_get(res_loc);
                            self.free_i64_temp(res_loc);
                            return Ok(());
                        }
                        ("indexOf", [CallArg::Expr(needle_expr)]) => {
                            let res_loc = self.alloc_i64_temp();
                            self.emit_str_index_of_fast_val(obj, prop, args, needle_expr, res_loc)?;
                            self.body.local_get(res_loc);
                            self.free_i64_temp(res_loc);
                            return Ok(());
                        }
                        ("get", [CallArg::Expr(key_expr)]) => {
                            let res_loc = self.alloc_i64_temp();
                            self.emit_map_get_fast_val(obj, prop, args, key_expr, Some(res_loc))?;
                            self.body.local_get(res_loc);
                            self.free_i64_temp(res_loc);
                            return Ok(());
                        }
                        ("set", [CallArg::Expr(key_expr), CallArg::Expr(val_expr)]) => {
                            let res_loc = self.alloc_i64_temp();
                            self.emit_map_set_fast_val(
                                obj,
                                prop,
                                args,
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
                            self.emit_set_add_fast_val(obj, prop, args, key_expr, Some(res_loc))?;
                            self.body.local_get(res_loc);
                            self.free_i64_temp(res_loc);
                            return Ok(());
                        }
                        ("has", [CallArg::Expr(key_expr)]) => {
                            let res_loc = self.alloc_i64_temp();
                            self.emit_map_set_bool_fast_val(
                                obj,
                                prop,
                                args,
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
                                args,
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
                                args,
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
                                args,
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
                            let f_inc = self.mc.import_fn("js_rt_inc_dec", 4, true);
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
                let cse = self
                    .resolve_prop_cse_var(obj)
                    .and_then(|v| self.lookup_prop_cse(v, name))
                    .map(|(s, b, _, sa)| (s, b, sa));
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
                            self.emit_array_push_fast_val(obj, prop, args, arg_expr, None)?;
                            return Ok(());
                        }
                        ("set", [CallArg::Expr(key_expr), CallArg::Expr(val_expr)]) => {
                            self.emit_map_set_fast_val(obj, prop, args, key_expr, val_expr, None)?;
                            return Ok(());
                        }
                        ("add", [CallArg::Expr(key_expr)]) => {
                            self.emit_set_add_fast_val(obj, prop, args, key_expr, None)?;
                            return Ok(());
                        }
                        ("delete", [CallArg::Expr(key_expr)]) => {
                            self.emit_map_set_bool_fast_val(obj, prop, args, key_expr, true, None)?;
                            return Ok(());
                        }
                        ("has", [CallArg::Expr(key_expr)]) => {
                            self.emit_map_set_bool_fast_val(
                                obj, prop, args, key_expr, false, None,
                            )?;
                            return Ok(());
                        }
                        ("get", [CallArg::Expr(key_expr)]) => {
                            self.emit_map_get_fast_val(obj, prop, args, key_expr, None)?;
                            return Ok(());
                        }
                        ("then", [CallArg::Expr(ful_expr)]) => {
                            self.emit_promise_then_fast_val(obj, prop, args, ful_expr, None, None)?;
                            return Ok(());
                        }
                        ("then", [CallArg::Expr(ful_expr), CallArg::Expr(rej_expr)]) => {
                            self.emit_promise_then_fast_val(
                                obj,
                                prop,
                                args,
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

    // -----------------------------------------------------------------------
    // Inline `Map.prototype.*` and `Set.prototype.*` Fast Paths
    // -----------------------------------------------------------------------

    fn emit_map_get_fast_val(
        &mut self,
        obj: &Expr,
        prop: &MemberProp,
        args: &[CallArg],
        key_expr: &Expr,
        res_loc: Option<u32>,
    ) -> Result<(), String> {
        let mark = self.save_temps();
        let obj_val = self.alloc_i64_temp();
        let key_val = self.alloc_i64_temp();
        self.compile_expr_i64(obj)?;
        self.body.local_set(obj_val);
        if !self.expr_cannot_gc(key_expr) && !self.expr_is_const_local(obj) {
            self.emit_root_i64_across_gc(obj_val);
        }

        self.body.block_void();
        self.wasm_depth += 1;

        self.body.local_get(obj_val);
        self.body.i64_const(32);
        self.body.i64_shr_u();
        self.body.i32_wrap_i64();
        self.body.i32_const(TAG_OBJECT as i32);
        self.body.i32_eq();
        self.body.if_void();
        self.wasm_depth += 1;

        self.body.local_get(P_RT);
        self.body.i32_load(2, crate::gc::RT_OFF_OBJECTS_PTR);
        self.body.local_get(obj_val);
        self.body.i32_wrap_i64();
        self.body.i32_const(crate::gc::OBJ_SLOT_SHIFT as i32);
        self.body.i32_shl();
        self.body.i32_add();
        self.body.local_tee(self.l_tmp_i32_a);

        self.body.i32_load8_u(0, crate::gc::OBJ_OFF_KIND_TAG);
        self.body.i32_const(crate::gc::OBJ_KIND_MAP as i32);
        self.body.i32_eq();
        self.body.local_get(self.l_tmp_i32_a);
        self.body.i32_load(2, crate::gc::OBJ_OFF_SHAPE);
        self.body.i32_eqz();
        self.body.i32_and();
        self.body.local_get(self.l_tmp_i32_a);
        self.body.i32_load(2, crate::gc::OBJ_OFF_PROTO_RAW);
        self.body.local_get(P_RT);
        self.body.i32_load(2, crate::gc::RT_OFF_FAST_MAP_PROTO);
        self.body.i32_eq();
        self.body.i32_and();
        self.body.if_void();
        self.wasm_depth += 1;

        self.compile_expr_i64(key_expr)?;
        self.body.local_set(key_val);
        let f_get = self.mc.import_fn_sig_ret(
            "js_rt_map_get_fast",
            &[
                crate::wasm_emit::WasmType::I32,
                crate::wasm_emit::WasmType::I32,
                crate::wasm_emit::WasmType::I64,
            ],
            &[crate::wasm_emit::WasmType::I64],
        );
        self.body.local_get(P_RT);
        self.body.local_get(obj_val);
        self.body.i32_wrap_i64();
        self.body.local_get(key_val);
        self.body.call(f_get);
        if let Some(dst) = res_loc {
            self.body.local_set(dst);
        } else {
            self.body.drop_op();
        }
        self.body.br(2);

        self.body.end();
        self.wasm_depth -= 1;
        self.body.end();
        self.wasm_depth -= 1;

        // Cold slow path.
        let mark_slow = self.save_temps();
        let this_slot = self.alloc_slot();
        let callee_slot = self.alloc_slot();
        let d_slot = self.alloc_slot();
        self.body.local_get(self.l_faddr);
        self.body.local_get(obj_val);
        self.body.i64_store(3, this_slot * 8);
        self.emit_member_get(this_slot, prop, callee_slot)?;
        self.emit_invoke_maybe_optional(callee_slot, this_slot, args, false, d_slot)?;
        if let Some(dst) = res_loc {
            self.body.local_get(self.l_faddr);
            self.body.i64_load(3, d_slot * 8);
            self.body.local_set(dst);
        }
        self.restore_temps(mark_slow);

        self.body.end();
        self.wasm_depth -= 1;
        self.free_i64_temp(key_val);
        self.free_i64_temp(obj_val);
        self.restore_temps(mark);
        Ok(())
    }

    fn emit_map_set_fast_val(
        &mut self,
        obj: &Expr,
        prop: &MemberProp,
        args: &[CallArg],
        key_expr: &Expr,
        val_expr: &Expr,
        res_loc: Option<u32>,
    ) -> Result<(), String> {
        let mark = self.save_temps();
        let obj_val = self.alloc_i64_temp();
        let key_val = self.alloc_i64_temp();
        let val_loc = self.alloc_i64_temp();
        self.compile_expr_i64(obj)?;
        self.body.local_set(obj_val);
        let args_can_gc = !self.expr_cannot_gc(key_expr) || !self.expr_cannot_gc(val_expr);
        if args_can_gc && !self.expr_is_const_local(obj) {
            self.emit_root_i64_across_gc(obj_val);
        }

        self.body.block_void();
        self.wasm_depth += 1;

        self.body.local_get(obj_val);
        self.body.i64_const(32);
        self.body.i64_shr_u();
        self.body.i32_wrap_i64();
        self.body.i32_const(TAG_OBJECT as i32);
        self.body.i32_eq();
        self.body.if_void();
        self.wasm_depth += 1;

        self.body.local_get(P_RT);
        self.body.i32_load(2, crate::gc::RT_OFF_OBJECTS_PTR);
        self.body.local_get(obj_val);
        self.body.i32_wrap_i64();
        self.body.i32_const(crate::gc::OBJ_SLOT_SHIFT as i32);
        self.body.i32_shl();
        self.body.i32_add();
        self.body.local_tee(self.l_tmp_i32_a);

        self.body.i32_load8_u(0, crate::gc::OBJ_OFF_KIND_TAG);
        self.body.i32_const(crate::gc::OBJ_KIND_MAP as i32);
        self.body.i32_eq();
        self.body.local_get(self.l_tmp_i32_a);
        self.body.i32_load(2, crate::gc::OBJ_OFF_SHAPE);
        self.body.i32_eqz();
        self.body.i32_and();
        self.body.local_get(self.l_tmp_i32_a);
        self.body.i32_load(2, crate::gc::OBJ_OFF_PROTO_RAW);
        self.body.local_get(P_RT);
        self.body.i32_load(2, crate::gc::RT_OFF_FAST_MAP_PROTO);
        self.body.i32_eq();
        self.body.i32_and();
        self.body.if_void();
        self.wasm_depth += 1;

        self.compile_expr_i64(key_expr)?;
        self.body.local_set(key_val);
        if !self.expr_cannot_gc(val_expr) && !self.expr_is_const_local(key_expr) {
            self.emit_root_i64_across_gc(key_val);
        }
        self.compile_expr_i64(val_expr)?;
        self.body.local_set(val_loc);
        let f_set = self.mc.import_fn_sig_ret(
            "js_rt_map_set_fast",
            &[
                crate::wasm_emit::WasmType::I32,
                crate::wasm_emit::WasmType::I32,
                crate::wasm_emit::WasmType::I64,
                crate::wasm_emit::WasmType::I64,
            ],
            &[],
        );
        self.body.local_get(P_RT);
        self.body.local_get(obj_val);
        self.body.i32_wrap_i64();
        self.body.local_get(key_val);
        self.body.local_get(val_loc);
        self.body.call(f_set);
        if let Some(dst) = res_loc {
            self.body.local_get(obj_val);
            self.body.local_set(dst);
        }
        self.body.br(2);

        self.body.end();
        self.wasm_depth -= 1;
        self.body.end();
        self.wasm_depth -= 1;

        // Cold slow path.
        let mark_slow = self.save_temps();
        let this_slot = self.alloc_slot();
        let callee_slot = self.alloc_slot();
        let d_slot = self.alloc_slot();
        self.body.local_get(self.l_faddr);
        self.body.local_get(obj_val);
        self.body.i64_store(3, this_slot * 8);
        self.emit_member_get(this_slot, prop, callee_slot)?;
        self.emit_invoke_maybe_optional(callee_slot, this_slot, args, false, d_slot)?;
        if let Some(dst) = res_loc {
            self.body.local_get(self.l_faddr);
            self.body.i64_load(3, d_slot * 8);
            self.body.local_set(dst);
        }
        self.restore_temps(mark_slow);

        self.body.end();
        self.wasm_depth -= 1;
        self.free_i64_temp(val_loc);
        self.free_i64_temp(key_val);
        self.free_i64_temp(obj_val);
        self.restore_temps(mark);
        Ok(())
    }

    fn emit_set_add_fast_val(
        &mut self,
        obj: &Expr,
        prop: &MemberProp,
        args: &[CallArg],
        key_expr: &Expr,
        res_loc: Option<u32>,
    ) -> Result<(), String> {
        let mark = self.save_temps();
        let obj_val = self.alloc_i64_temp();
        let key_val = self.alloc_i64_temp();
        self.compile_expr_i64(obj)?;
        self.body.local_set(obj_val);
        if !self.expr_cannot_gc(key_expr) && !self.expr_is_const_local(obj) {
            self.emit_root_i64_across_gc(obj_val);
        }

        self.body.block_void();
        self.wasm_depth += 1;

        self.body.local_get(obj_val);
        self.body.i64_const(32);
        self.body.i64_shr_u();
        self.body.i32_wrap_i64();
        self.body.i32_const(TAG_OBJECT as i32);
        self.body.i32_eq();
        self.body.if_void();
        self.wasm_depth += 1;

        self.body.local_get(P_RT);
        self.body.i32_load(2, crate::gc::RT_OFF_OBJECTS_PTR);
        self.body.local_get(obj_val);
        self.body.i32_wrap_i64();
        self.body.i32_const(crate::gc::OBJ_SLOT_SHIFT as i32);
        self.body.i32_shl();
        self.body.i32_add();
        self.body.local_tee(self.l_tmp_i32_a);

        self.body.i32_load8_u(0, crate::gc::OBJ_OFF_KIND_TAG);
        self.body.i32_const(crate::gc::OBJ_KIND_SET as i32);
        self.body.i32_eq();
        self.body.local_get(self.l_tmp_i32_a);
        self.body.i32_load(2, crate::gc::OBJ_OFF_SHAPE);
        self.body.i32_eqz();
        self.body.i32_and();
        self.body.local_get(self.l_tmp_i32_a);
        self.body.i32_load(2, crate::gc::OBJ_OFF_PROTO_RAW);
        self.body.local_get(P_RT);
        self.body.i32_load(2, crate::gc::RT_OFF_FAST_SET_PROTO);
        self.body.i32_eq();
        self.body.i32_and();
        self.body.if_void();
        self.wasm_depth += 1;

        self.compile_expr_i64(key_expr)?;
        self.body.local_set(key_val);
        let f_add = self.mc.import_fn_sig_ret(
            "js_rt_set_add_fast",
            &[
                crate::wasm_emit::WasmType::I32,
                crate::wasm_emit::WasmType::I32,
                crate::wasm_emit::WasmType::I64,
            ],
            &[],
        );
        self.body.local_get(P_RT);
        self.body.local_get(obj_val);
        self.body.i32_wrap_i64();
        self.body.local_get(key_val);
        self.body.call(f_add);
        if let Some(dst) = res_loc {
            self.body.local_get(obj_val);
            self.body.local_set(dst);
        }
        self.body.br(2);

        self.body.end();
        self.wasm_depth -= 1;
        self.body.end();
        self.wasm_depth -= 1;

        // Cold slow path.
        let mark_slow = self.save_temps();
        let this_slot = self.alloc_slot();
        let callee_slot = self.alloc_slot();
        let d_slot = self.alloc_slot();
        self.body.local_get(self.l_faddr);
        self.body.local_get(obj_val);
        self.body.i64_store(3, this_slot * 8);
        self.emit_member_get(this_slot, prop, callee_slot)?;
        self.emit_invoke_maybe_optional(callee_slot, this_slot, args, false, d_slot)?;
        if let Some(dst) = res_loc {
            self.body.local_get(self.l_faddr);
            self.body.i64_load(3, d_slot * 8);
            self.body.local_set(dst);
        }
        self.restore_temps(mark_slow);

        self.body.end();
        self.wasm_depth -= 1;
        self.free_i64_temp(key_val);
        self.free_i64_temp(obj_val);
        self.restore_temps(mark);
        Ok(())
    }

    fn emit_map_set_bool_fast_val(
        &mut self,
        obj: &Expr,
        prop: &MemberProp,
        args: &[CallArg],
        key_expr: &Expr,
        is_delete: bool,
        res_loc: Option<u32>,
    ) -> Result<(), String> {
        let mark = self.save_temps();
        let obj_val = self.alloc_i64_temp();
        let key_val = self.alloc_i64_temp();
        let kind_tmp = self.alloc_i32_temp();
        self.compile_expr_i64(obj)?;
        self.body.local_set(obj_val);
        if !self.expr_cannot_gc(key_expr) && !self.expr_is_const_local(obj) {
            self.emit_root_i64_across_gc(obj_val);
        }

        self.body.block_void();
        self.wasm_depth += 1;

        self.body.local_get(obj_val);
        self.body.i64_const(32);
        self.body.i64_shr_u();
        self.body.i32_wrap_i64();
        self.body.i32_const(TAG_OBJECT as i32);
        self.body.i32_eq();
        self.body.if_void();
        self.wasm_depth += 1;

        self.body.local_get(P_RT);
        self.body.i32_load(2, crate::gc::RT_OFF_OBJECTS_PTR);
        self.body.local_get(obj_val);
        self.body.i32_wrap_i64();
        self.body.i32_const(crate::gc::OBJ_SLOT_SHIFT as i32);
        self.body.i32_shl();
        self.body.i32_add();
        self.body.local_tee(self.l_tmp_i32_a);

        // `kind_tmp = 1` if plain intact Map, `2` if plain intact Set, else `0`.
        self.body.i32_load(2, crate::gc::OBJ_OFF_SHAPE);
        self.body.i32_eqz();
        self.body.if_void();
        self.wasm_depth += 1;

        self.body.i32_const(0);
        self.body.local_set(kind_tmp);

        self.body.local_get(self.l_tmp_i32_a);
        self.body.i32_load8_u(0, crate::gc::OBJ_OFF_KIND_TAG);
        self.body.local_tee(self.l_tmp_i32_b);
        self.body.i32_const(crate::gc::OBJ_KIND_MAP as i32);
        self.body.i32_eq();
        self.body.if_void();
        self.body.local_get(self.l_tmp_i32_a);
        self.body.i32_load(2, crate::gc::OBJ_OFF_PROTO_RAW);
        self.body.local_get(P_RT);
        self.body.i32_load(2, crate::gc::RT_OFF_FAST_MAP_PROTO);
        self.body.i32_eq();
        self.body.if_void();
        self.body.i32_const(1);
        self.body.local_set(kind_tmp);
        self.body.end();
        self.body.else_op();
        self.body.local_get(self.l_tmp_i32_b);
        self.body.i32_const(crate::gc::OBJ_KIND_SET as i32);
        self.body.i32_eq();
        self.body.if_void();
        self.body.local_get(self.l_tmp_i32_a);
        self.body.i32_load(2, crate::gc::OBJ_OFF_PROTO_RAW);
        self.body.local_get(P_RT);
        self.body.i32_load(2, crate::gc::RT_OFF_FAST_SET_PROTO);
        self.body.i32_eq();
        self.body.if_void();
        self.body.i32_const(2);
        self.body.local_set(kind_tmp);
        self.body.end();
        self.body.end();
        self.body.end();

        self.body.local_get(kind_tmp);
        self.body.if_void();
        self.wasm_depth += 1;

        self.compile_expr_i64(key_expr)?;
        self.body.local_set(key_val);
        let map_fn_name = if is_delete {
            "js_rt_map_delete_fast"
        } else {
            "js_rt_map_has_fast"
        };
        let set_fn_name = if is_delete {
            "js_rt_set_delete_fast"
        } else {
            "js_rt_set_has_fast"
        };
        let sig = &[
            crate::wasm_emit::WasmType::I32,
            crate::wasm_emit::WasmType::I32,
            crate::wasm_emit::WasmType::I64,
        ];
        let f_map = self.mc.import_fn_sig(map_fn_name, sig, true);
        let f_set = self.mc.import_fn_sig(set_fn_name, sig, true);
        self.body.local_get(kind_tmp);
        self.body.i32_const(1);
        self.body.i32_eq();
        self.body.if_i32();
        self.body.local_get(P_RT);
        self.body.local_get(obj_val);
        self.body.i32_wrap_i64();
        self.body.local_get(key_val);
        self.body.call(f_map);
        self.body.else_op();
        self.body.local_get(P_RT);
        self.body.local_get(obj_val);
        self.body.i32_wrap_i64();
        self.body.local_get(key_val);
        self.body.call(f_set);
        self.body.end();
        if let Some(dst) = res_loc {
            self.body.i64_extend_i32_u();
            self.body.i64_const(V_BOOL_FALSE as i64);
            self.body.i64_or();
            self.body.local_set(dst);
        } else {
            self.body.drop_op();
        }
        self.body.br(3);

        self.body.end(); // kind_tmp != 0
        self.wasm_depth -= 1;
        self.body.end(); // shape == 0
        self.wasm_depth -= 1;
        self.body.end(); // tag == OBJECT
        self.wasm_depth -= 1;

        // Cold slow path.
        let mark_slow = self.save_temps();
        let this_slot = self.alloc_slot();
        let callee_slot = self.alloc_slot();
        let d_slot = self.alloc_slot();
        self.body.local_get(self.l_faddr);
        self.body.local_get(obj_val);
        self.body.i64_store(3, this_slot * 8);
        self.emit_member_get(this_slot, prop, callee_slot)?;
        self.emit_invoke_maybe_optional(callee_slot, this_slot, args, false, d_slot)?;
        if let Some(dst) = res_loc {
            self.body.local_get(self.l_faddr);
            self.body.i64_load(3, d_slot * 8);
            self.body.local_set(dst);
        }
        self.restore_temps(mark_slow);

        self.body.end();
        self.wasm_depth -= 1;
        self.free_i32_temp(kind_tmp);
        self.free_i64_temp(key_val);
        self.free_i64_temp(obj_val);
        self.restore_temps(mark);
        Ok(())
    }

    fn emit_promise_then_fast_val(
        &mut self,
        obj: &Expr,
        prop: &MemberProp,
        args: &[CallArg],
        ful_expr: &Expr,
        rej_expr: Option<&Expr>,
        res_loc: Option<u32>,
    ) -> Result<(), String> {
        let mark = self.save_temps();
        let obj_val = self.alloc_i64_temp();
        let ful_val = self.alloc_i64_temp();
        let rej_val = self.alloc_i64_temp();
        let out_tmp = self.alloc_i64_temp();
        self.compile_expr_i64(obj)?;
        self.body.local_set(obj_val);
        let args_can_gc =
            !self.expr_cannot_gc(ful_expr) || rej_expr.is_some_and(|e| !self.expr_cannot_gc(e));
        if args_can_gc && !self.expr_is_const_local(obj) {
            self.emit_root_i64_across_gc(obj_val);
        }

        self.body.block_void();
        self.wasm_depth += 1;

        self.body.local_get(obj_val);
        self.body.i64_const(32);
        self.body.i64_shr_u();
        self.body.i32_wrap_i64();
        self.body.i32_const(TAG_OBJECT as i32);
        self.body.i32_eq();
        self.body.if_void();
        self.wasm_depth += 1;

        self.body.local_get(P_RT);
        self.body.i32_load(2, crate::gc::RT_OFF_OBJECTS_PTR);
        self.body.local_get(obj_val);
        self.body.i32_wrap_i64();
        self.body.i32_const(crate::gc::OBJ_SLOT_SHIFT as i32);
        self.body.i32_shl();
        self.body.i32_add();
        self.body.local_tee(self.l_tmp_i32_a);

        self.body.i32_load8_u(0, crate::gc::OBJ_OFF_KIND_TAG);
        self.body.i32_const(crate::gc::OBJ_KIND_PROMISE as i32);
        self.body.i32_eq();
        self.body.local_get(self.l_tmp_i32_a);
        self.body.i32_load(2, crate::gc::OBJ_OFF_SHAPE);
        self.body.i32_eqz();
        self.body.i32_and();
        self.body.local_get(self.l_tmp_i32_a);
        self.body.i32_load(2, crate::gc::OBJ_OFF_PROTO_RAW);
        self.body.local_get(P_RT);
        self.body.i32_load(2, crate::gc::RT_OFF_FAST_PROMISE_PROTO);
        self.body.i32_eq();
        self.body.i32_and();
        self.body.if_void();
        self.wasm_depth += 1;

        self.compile_expr_i64(ful_expr)?;
        self.body.local_set(ful_val);
        if let Some(re) = rej_expr {
            if !self.expr_cannot_gc(re) && !self.expr_is_const_local(ful_expr) {
                self.emit_root_i64_across_gc(ful_val);
            }
            self.compile_expr_i64(re)?;
            self.body.local_set(rej_val);
        } else {
            self.body.i64_const(V_UNDEFINED as i64);
            self.body.local_set(rej_val);
        }
        let f_then = self.mc.import_fn_sig_ret(
            "js_rt_promise_then_fast",
            &[
                crate::wasm_emit::WasmType::I32,
                crate::wasm_emit::WasmType::I32,
                crate::wasm_emit::WasmType::I64,
                crate::wasm_emit::WasmType::I64,
            ],
            &[crate::wasm_emit::WasmType::I64],
        );
        self.body.local_get(P_RT);
        self.body.local_get(obj_val);
        self.body.i32_wrap_i64();
        self.body.local_get(ful_val);
        self.body.local_get(rej_val);
        self.body.call(f_then);
        self.body.local_tee(out_tmp);
        self.body.i64_const(V_EMPTY as i64);
        self.body.i64_eq();
        self.emit_check_throw();
        if let Some(dst) = res_loc {
            self.body.local_get(out_tmp);
            self.body.local_set(dst);
        }
        self.body.br(2);

        self.body.end();
        self.wasm_depth -= 1;
        self.body.end();
        self.wasm_depth -= 1;

        // Cold slow path.
        let mark_slow = self.save_temps();
        let this_slot = self.alloc_slot();
        let callee_slot = self.alloc_slot();
        let d_slot = self.alloc_slot();
        self.body.local_get(self.l_faddr);
        self.body.local_get(obj_val);
        self.body.i64_store(3, this_slot * 8);
        self.emit_member_get(this_slot, prop, callee_slot)?;
        self.emit_invoke_maybe_optional(callee_slot, this_slot, args, false, d_slot)?;
        if let Some(dst) = res_loc {
            self.body.local_get(self.l_faddr);
            self.body.i64_load(3, d_slot * 8);
            self.body.local_set(dst);
        }
        self.restore_temps(mark_slow);

        self.body.end();
        self.wasm_depth -= 1;
        self.free_i64_temp(out_tmp);
        self.free_i64_temp(rej_val);
        self.free_i64_temp(ful_val);
        self.free_i64_temp(obj_val);
        self.restore_temps(mark);
        Ok(())
    }

    // -----------------------------------------------------------------------
    // Inline `Array.prototype.push` and `String.prototype.*` Fast Paths
    // -----------------------------------------------------------------------

    /// Inline single-arg `arr.push(arg)` fast path guarded by
    /// `arr.kind == ARRAY && arr.shape == 0 && arr.flags == WRITABLE_ARRAY && arr.proto == rt.fast_array_proto`
    /// evaluated BEFORE `arg` (preserving exact ECMA-262 evaluation order).
    fn emit_array_push_fast_val(
        &mut self,
        obj: &Expr,
        prop: &MemberProp,
        args: &[CallArg],
        arg_expr: &Expr,
        res_loc: Option<u32>,
    ) -> Result<(), String> {
        let mark = self.save_temps();
        let obj_val = self.alloc_i64_temp();
        let val_loc = self.alloc_i64_temp();
        self.compile_expr_i64(obj)?;
        self.body.local_set(obj_val);
        let need_root = !self.expr_cannot_gc(arg_expr);
        if need_root && !self.expr_is_const_local(obj) {
            let root = self.alloc_slot();
            self.body.local_get(self.l_faddr);
            self.body.local_get(obj_val);
            self.body.i64_store(3, root * 8);
        }

        self.body.block_void();
        self.wasm_depth += 1;

        // 1. Check receiver is a plain writable Array inheriting intact `Array.prototype`
        //    BEFORE evaluating `arg_expr`.
        self.body.local_get(obj_val);
        self.body.i64_const(32);
        self.body.i64_shr_u();
        self.body.i32_wrap_i64();
        self.body.i32_const(TAG_OBJECT as i32);
        self.body.i32_eq();
        self.body.if_void();
        self.wasm_depth += 1;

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
        self.body.i32_load(2, crate::gc::OBJ_OFF_SHAPE);
        self.body.i32_eqz();
        self.body.i32_and();
        self.body.local_get(self.l_tmp_i32_a);
        self.body.i32_load(2, crate::gc::OBJ_OFF_FLAGS_U32);
        self.body
            .i32_const(crate::gc::OBJ_FLAGS_WRITABLE_ARRAY as i32);
        self.body.i32_eq();
        self.body.i32_and();
        self.body.local_get(self.l_tmp_i32_a);
        self.body.i32_load(2, crate::gc::OBJ_OFF_PROTO_RAW);
        self.body.local_get(P_RT);
        self.body.i32_load(2, crate::gc::RT_OFF_FAST_ARRAY_PROTO);
        self.body.i32_eq();
        self.body.i32_and();
        self.body.if_void();
        self.wasm_depth += 1;

        // Callee is now resolved to intrinsic `Array.prototype.push`; evaluate `arg_expr`.
        self.compile_expr_i64(arg_expr)?;
        self.body.local_set(val_loc);

        // Reload `obj_ptr` after evaluating `arg_expr` (in case GC/alloc grew ObjectArena).
        self.body.local_get(P_RT);
        self.body.i32_load(2, crate::gc::RT_OFF_OBJECTS_PTR);
        self.body.local_get(obj_val);
        self.body.i32_wrap_i64();
        self.body.i32_const(crate::gc::OBJ_SLOT_SHIFT as i32);
        self.body.i32_shl();
        self.body.i32_add();
        self.body.local_set(self.l_tmp_i32_a);

        // Fast inline append when `len < cap` (and still writable if `arg_expr` could mutate `obj`).
        self.body.local_get(self.l_tmp_i32_a);
        self.body.i32_load(2, crate::gc::OBJ_OFF_ARRAY_LEN);
        self.body.local_tee(self.l_tmp_i32_b);
        self.body.local_get(self.l_tmp_i32_a);
        self.body.i32_load(2, crate::gc::OBJ_OFF_ARRAY_CAP);
        self.body.i32_lt_u();
        if need_root {
            self.body.local_get(self.l_tmp_i32_a);
            self.body.i32_load(2, crate::gc::OBJ_OFF_FLAGS_U32);
            self.body
                .i32_const(crate::gc::OBJ_FLAGS_WRITABLE_ARRAY as i32);
            self.body.i32_eq();
            self.body.i32_and();
            self.body.local_get(self.l_tmp_i32_a);
            self.body.i32_load(2, crate::gc::OBJ_OFF_SHAPE);
            self.body.i32_eqz();
            self.body.i32_and();
            self.body.local_get(self.l_tmp_i32_a);
            self.body.i32_load(2, crate::gc::OBJ_OFF_PROTO_RAW);
            self.body.local_get(P_RT);
            self.body.i32_load(2, crate::gc::RT_OFF_FAST_ARRAY_PROTO);
            self.body.i32_eq();
            self.body.i32_and();
        }
        self.body.if_void();
        self.body.block_void(); // $fallback
        self.body.block_void(); // $stored
        self.body.local_get(self.l_tmp_i32_a);
        self.body.i32_load8_u(0, crate::gc::OBJ_OFF_ARRAY_ELEM_KIND);
        self.body.i32_const(crate::gc::ARRAY_ELEM_I32 as i32);
        self.body.i32_eq();
        self.body.if_void();
        // `ARRAY_ELEM_I32`: store raw `i32` iff `val_loc` is exact signed `i32`.
        self.body.local_get(val_loc);
        self.body.i64_const(V_I32_LO as i64);
        self.body.i64_sub();
        self.body.i64_const(0x1_0000_0000u64 as i64);
        self.body.i64_ge_u();
        self.body.br_if(2); // -> $fallback
        self.body.local_get(self.l_tmp_i32_a);
        self.body.i32_load(2, crate::gc::OBJ_OFF_ARRAY_PTR);
        self.body.local_get(self.l_tmp_i32_b);
        self.body.i32_const(2);
        self.body.i32_shl();
        self.body.i32_add();
        self.body.local_get(val_loc);
        self.body.i32_wrap_i64();
        self.body.i32_store(2, 0);
        self.body.br(1); // -> $stored
        self.body.else_op();
        self.body.local_get(self.l_tmp_i32_a);
        self.body.i32_load8_u(0, crate::gc::OBJ_OFF_ARRAY_ELEM_KIND);
        self.body.i32_eqz(); // ARRAY_ELEM_BOXED == 0
        self.body.if_void();
        self.body.local_get(self.l_tmp_i32_a);
        self.body.i32_load(2, crate::gc::OBJ_OFF_ARRAY_PTR);
        self.body.local_get(self.l_tmp_i32_b);
        self.body.i32_const(3);
        self.body.i32_shl();
        self.body.i32_add();
        self.body.local_get(val_loc);
        self.body.i64_store(3, 0);
        self.body.br(2); // -> $stored
        self.body.else_op();
        // `ARRAY_ELEM_F64`: store raw `f64` or convert `Int50 -> f64`.
        self.body.local_get(val_loc);
        self.body.i64_const(V_TAG_BASE as i64);
        self.body.i64_lt_u();
        self.body.if_void();
        self.body.local_get(self.l_tmp_i32_a);
        self.body.i32_load(2, crate::gc::OBJ_OFF_ARRAY_PTR);
        self.body.local_get(self.l_tmp_i32_b);
        self.body.i32_const(3);
        self.body.i32_shl();
        self.body.i32_add();
        self.body.local_get(val_loc);
        self.body.i64_store(3, 0);
        self.body.br(3); // -> $stored
        self.body.else_op();
        self.body.local_get(val_loc);
        self.body.i64_const(V_INT_LO as i64);
        self.body.i64_lt_u();
        self.body.br_if(4); // -> $fallback
        self.body.local_get(self.l_tmp_i32_a);
        self.body.i32_load(2, crate::gc::OBJ_OFF_ARRAY_PTR);
        self.body.local_get(self.l_tmp_i32_b);
        self.body.i32_const(3);
        self.body.i32_shl();
        self.body.i32_add();
        self.body.local_get(val_loc);
        self.body.i64_const(V_INT_BIAS as i64);
        self.body.i64_sub();
        self.body.f64_convert_i64_s();
        self.body.f64_store(3, 0);
        self.body.br(3); // -> $stored
        self.body.end();
        self.body.end();
        self.body.end();
        self.body.end(); // $stored

        self.body.local_get(self.l_tmp_i32_a);
        self.body.local_get(self.l_tmp_i32_b);
        self.body.i32_const(1);
        self.body.i32_add();
        self.body.local_tee(self.l_tmp_i32_b);
        self.body.i32_store(2, crate::gc::OBJ_OFF_ARRAY_LEN);
        if let Some(dst_loc) = res_loc {
            self.body.local_get(self.l_tmp_i32_b);
            self.body.i64_extend_i32_u();
            self.body.i64_const(V_INT_BIAS as i64);
            self.body.i64_add();
            self.body.local_set(dst_loc);
        }
        self.body.br(4); // exits $fallback (0), len<cap if (1), arr-check if (2), tag if (3), $done (4)
        self.body.end(); // $fallback
        self.body.end();

        // Intrinsic fallback (capacity growth or post-arg freeze/seal).
        let mark_grow = self.save_temps();
        let a_slot = self.alloc_slot();
        let v_slot = self.alloc_slot();
        let d_slot = self.alloc_slot();
        self.body.local_get(self.l_faddr);
        self.body.local_get(obj_val);
        self.body.i64_store(3, a_slot * 8);
        self.body.local_get(self.l_faddr);
        self.body.local_get(val_loc);
        self.body.i64_store(3, v_slot * 8);
        let f_push = self.mc.import_fn("js_rt_array_push_intrinsic", 4, true);
        self.body.local_get(P_RT);
        self.emit_abs_slot(a_slot);
        self.emit_abs_slot(v_slot);
        self.emit_abs_slot(d_slot);
        self.body.call(f_push);
        self.emit_check_throw();
        if let Some(dst_loc) = res_loc {
            self.body.local_get(self.l_faddr);
            self.body.i64_load(3, d_slot * 8);
            self.body.local_set(dst_loc);
        }
        self.restore_temps(mark_grow);
        self.body.br(2); // exits arr-check if (0), tag if (1), $done (2)

        self.body.end(); // arr-check if
        self.wasm_depth -= 1;
        self.body.end(); // tag if
        self.wasm_depth -= 1;

        // Cold slow path: generic `obj.push(arg)` method lookup and invocation.
        let mark_slow = self.save_temps();
        let this_slot = self.alloc_slot();
        let callee_slot = self.alloc_slot();
        let d_slot = self.alloc_slot();
        self.body.local_get(self.l_faddr);
        self.body.local_get(obj_val);
        self.body.i64_store(3, this_slot * 8);
        self.emit_member_get(this_slot, prop, callee_slot)?;
        self.emit_invoke_maybe_optional(callee_slot, this_slot, args, false, d_slot)?;
        if let Some(dst_loc) = res_loc {
            self.body.local_get(self.l_faddr);
            self.body.i64_load(3, d_slot * 8);
            self.body.local_set(dst_loc);
        }
        self.restore_temps(mark_slow);

        self.body.end(); // $done
        self.wasm_depth -= 1;
        self.free_i64_temp(val_loc);
        self.free_i64_temp(obj_val);
        self.restore_temps(mark);
        Ok(())
    }

    /// Inline `str.charCodeAt(idx)` fast path reading ASCII (`u8`) or WTF-16 (`u16`)
    /// code units directly from `StringArena`, guarded by `rt.fast_string_valid`.
    fn emit_str_char_code_at_fast_val(
        &mut self,
        obj: &Expr,
        prop: &MemberProp,
        args: &[CallArg],
        idx_expr: &Expr,
        res_loc: u32,
    ) -> Result<(), String> {
        let mark = self.save_temps();
        let obj_val = self.alloc_i64_temp();
        let idx_val = self.alloc_i64_temp();
        self.compile_expr_i64(obj)?;
        self.body.local_set(obj_val);
        if !self.expr_cannot_gc(idx_expr) && !self.expr_is_const_local(obj) {
            let root = self.alloc_slot();
            self.body.local_get(self.l_faddr);
            self.body.local_get(obj_val);
            self.body.i64_store(3, root * 8);
        }

        self.body.block_void();
        self.wasm_depth += 1;

        self.body.local_get(obj_val);
        self.body.i64_const(32);
        self.body.i64_shr_u();
        self.body.i32_wrap_i64();
        self.body.i32_const(TAG_STRING as i32);
        self.body.i32_eq();
        self.body.local_get(P_RT);
        self.body.i32_load(2, crate::gc::RT_OFF_FAST_STRING_VALID);
        self.body.i32_const(0);
        self.body.i32_ne();
        self.body.i32_and();
        self.body.if_void();
        self.wasm_depth += 1;

        let unboxed_idx = self.expr_is_unboxed_int(idx_expr);
        if unboxed_idx {
            self.compile_expr_int64(idx_expr)?;
            self.body.local_set(idx_val);
        } else {
            self.compile_expr_i64(idx_expr)?;
            self.body.local_set(idx_val);
        }

        // Load `str_slot = *(u32*)(P_RT + RT_OFF_STRINGS_PTR) + ((obj_val as i32) << STR_SLOT_SHIFT)`.
        self.body.local_get(P_RT);
        self.body.i32_load(2, crate::gc::RT_OFF_STRINGS_PTR);
        self.body.local_get(obj_val);
        self.body.i32_wrap_i64();
        self.body.i32_const(crate::gc::STR_SLOT_SHIFT as i32);
        self.body.i32_shl();
        self.body.i32_add();
        self.body.local_set(self.l_tmp_i32_a);

        // Compute `u64` index `l_tmp_i64_a` and check `<u str.len`.
        if unboxed_idx {
            self.body.local_get(idx_val);
            self.body.local_tee(self.l_tmp_i64_a);
            self.body.local_get(self.l_tmp_i32_a);
            self.body.i32_load(2, crate::gc::STR_OFF_LEN);
            self.body.i64_extend_i32_u();
            self.body.i64_lt_u();
        } else {
            self.body.local_get(idx_val);
            self.body.i64_const(V_INT_BIAS as i64);
            self.body.i64_ge_u();
            self.body.local_get(idx_val);
            self.body.i64_const(V_INT_BIAS as i64);
            self.body.i64_sub();
            self.body.local_tee(self.l_tmp_i64_a);
            self.body.local_get(self.l_tmp_i32_a);
            self.body.i32_load(2, crate::gc::STR_OFF_LEN);
            self.body.i64_extend_i32_u();
            self.body.i64_lt_u();
            self.body.i32_and();
        }
        self.body.if_void();
        self.body.local_get(self.l_tmp_i32_a);
        self.body.i32_load8_u(0, crate::gc::STR_OFF_IS_UTF16);
        self.body.i32_eqz();
        self.body.if_void();
        // ASCII: 1-byte load
        self.body.local_get(self.l_tmp_i32_a);
        self.body.i32_load(2, crate::gc::STR_OFF_PTR);
        self.body.local_get(self.l_tmp_i64_a);
        self.body.i32_wrap_i64();
        self.body.i32_add();
        self.body.i32_load8_u(0, 0);
        self.body.i64_extend_i32_u();
        self.body.i64_const(V_INT_BIAS as i64);
        self.body.i64_add();
        self.body.local_set(res_loc);
        self.body.else_op();
        // WTF-16: 2-byte load
        self.body.local_get(self.l_tmp_i32_a);
        self.body.i32_load(2, crate::gc::STR_OFF_PTR);
        self.body.local_get(self.l_tmp_i64_a);
        self.body.i32_wrap_i64();
        self.body.i32_const(1);
        self.body.i32_shl();
        self.body.i32_add();
        self.body.i32_load16_u(1, 0);
        self.body.i64_extend_i32_u();
        self.body.i64_const(V_INT_BIAS as i64);
        self.body.i64_add();
        self.body.local_set(res_loc);
        self.body.end();
        self.body.br(2);
        self.body.end();

        // Intrinsic fallback (OOB -> NaN, non-int coercion).
        let mark_fb = self.save_temps();
        let s_slot = self.alloc_slot();
        let i_slot = self.alloc_slot();
        let d_slot = self.alloc_slot();
        self.body.local_get(self.l_faddr);
        self.body.local_get(obj_val);
        self.body.i64_store(3, s_slot * 8);
        self.body.local_get(self.l_faddr);
        self.body.local_get(idx_val);
        if unboxed_idx {
            self.body.i64_const(V_INT_BIAS as i64);
            self.body.i64_add();
        }
        self.body.i64_store(3, i_slot * 8);
        let f_cc = self.mc.import_fn("js_rt_str_char_code_at", 4, true);
        self.body.local_get(P_RT);
        self.emit_abs_slot(s_slot);
        self.emit_abs_slot(i_slot);
        self.emit_abs_slot(d_slot);
        self.body.call(f_cc);
        self.emit_check_throw();
        self.body.local_get(self.l_faddr);
        self.body.i64_load(3, d_slot * 8);
        self.body.local_set(res_loc);
        self.restore_temps(mark_fb);
        self.body.br(1);

        self.body.end();
        self.wasm_depth -= 1;

        // Cold slow path (non-string or mutated `String.prototype`).
        let mark_slow = self.save_temps();
        let this_slot = self.alloc_slot();
        let callee_slot = self.alloc_slot();
        let d_slot = self.alloc_slot();
        self.body.local_get(self.l_faddr);
        self.body.local_get(obj_val);
        self.body.i64_store(3, this_slot * 8);
        self.emit_member_get(this_slot, prop, callee_slot)?;
        self.emit_invoke_maybe_optional(callee_slot, this_slot, args, false, d_slot)?;
        self.body.local_get(self.l_faddr);
        self.body.i64_load(3, d_slot * 8);
        self.body.local_set(res_loc);
        self.restore_temps(mark_slow);

        self.body.end(); // $done
        self.wasm_depth -= 1;
        self.free_i64_temp(idx_val);
        self.free_i64_temp(obj_val);
        self.restore_temps(mark);
        Ok(())
    }

    /// Direct `str.slice(start, end)` fast path guarded by `rt.fast_string_valid`.
    fn emit_str_slice_fast_val(
        &mut self,
        obj: &Expr,
        prop: &MemberProp,
        args: &[CallArg],
        start_expr: &Expr,
        end_expr: &Expr,
        res_loc: u32,
    ) -> Result<(), String> {
        let mark = self.save_temps();
        let s_slot = self.alloc_slot();
        self.compile_expr_i64(obj)?;
        self.body.local_set(self.l_tmp_i64_a);
        self.body.local_get(self.l_faddr);
        self.body.local_get(self.l_tmp_i64_a);
        self.body.i64_store(3, s_slot * 8);

        self.body.block_void();
        self.wasm_depth += 1;

        self.body.local_get(self.l_faddr);
        self.body.i32_load(2, s_slot * 8 + 4);
        self.body.i32_const(TAG_STRING as i32);
        self.body.i32_eq();
        self.body.local_get(P_RT);
        self.body.i32_load(2, crate::gc::RT_OFF_FAST_STRING_VALID);
        self.body.i32_const(0);
        self.body.i32_ne();
        self.body.i32_and();
        self.body.if_void();
        self.wasm_depth += 1;

        let mark_fast = self.save_temps();
        let a_slot = self.alloc_slot();
        let b_slot = self.alloc_slot();
        let d_slot = self.alloc_slot();
        self.compile_expr(start_expr, a_slot)?;
        self.compile_expr(end_expr, b_slot)?;
        let f_sl = self.mc.import_fn("js_rt_str_slice", 5, true);
        self.body.local_get(P_RT);
        self.emit_abs_slot(s_slot);
        self.emit_abs_slot(a_slot);
        self.emit_abs_slot(b_slot);
        self.emit_abs_slot(d_slot);
        self.body.call(f_sl);
        self.emit_check_throw();
        self.body.local_get(self.l_faddr);
        self.body.i64_load(3, d_slot * 8);
        self.body.local_set(res_loc);
        self.restore_temps(mark_fast);
        self.body.br(1);

        self.body.end();
        self.wasm_depth -= 1;

        let mark_slow = self.save_temps();
        let callee_slot = self.alloc_slot();
        let d_slot = self.alloc_slot();
        self.emit_member_get(s_slot, prop, callee_slot)?;
        self.emit_invoke_maybe_optional(callee_slot, s_slot, args, false, d_slot)?;
        self.body.local_get(self.l_faddr);
        self.body.i64_load(3, d_slot * 8);
        self.body.local_set(res_loc);
        self.restore_temps(mark_slow);

        self.body.end();
        self.wasm_depth -= 1;
        self.restore_temps(mark);
        Ok(())
    }

    /// Direct `str.indexOf(needle)` fast path guarded by `rt.fast_string_valid`.
    fn emit_str_index_of_fast_val(
        &mut self,
        obj: &Expr,
        prop: &MemberProp,
        args: &[CallArg],
        needle_expr: &Expr,
        res_loc: u32,
    ) -> Result<(), String> {
        let mark = self.save_temps();
        let s_slot = self.alloc_slot();
        self.compile_expr_i64(obj)?;
        self.body.local_set(self.l_tmp_i64_a);
        self.body.local_get(self.l_faddr);
        self.body.local_get(self.l_tmp_i64_a);
        self.body.i64_store(3, s_slot * 8);

        self.body.block_void();
        self.wasm_depth += 1;

        self.body.local_get(self.l_faddr);
        self.body.i32_load(2, s_slot * 8 + 4);
        self.body.i32_const(TAG_STRING as i32);
        self.body.i32_eq();
        self.body.local_get(P_RT);
        self.body.i32_load(2, crate::gc::RT_OFF_FAST_STRING_VALID);
        self.body.i32_const(0);
        self.body.i32_ne();
        self.body.i32_and();
        self.body.if_void();
        self.wasm_depth += 1;

        let mark_fast = self.save_temps();
        let n_slot = self.alloc_slot();
        let d_slot = self.alloc_slot();
        self.compile_expr(needle_expr, n_slot)?;
        let f_io = self.mc.import_fn("js_rt_str_index_of", 4, true);
        self.body.local_get(P_RT);
        self.emit_abs_slot(s_slot);
        self.emit_abs_slot(n_slot);
        self.emit_abs_slot(d_slot);
        self.body.call(f_io);
        self.emit_check_throw();
        self.body.local_get(self.l_faddr);
        self.body.i64_load(3, d_slot * 8);
        self.body.local_set(res_loc);
        self.restore_temps(mark_fast);
        self.body.br(1);

        self.body.end();
        self.wasm_depth -= 1;

        let mark_slow = self.save_temps();
        let callee_slot = self.alloc_slot();
        let d_slot = self.alloc_slot();
        self.emit_member_get(s_slot, prop, callee_slot)?;
        self.emit_invoke_maybe_optional(callee_slot, s_slot, args, false, d_slot)?;
        self.body.local_get(self.l_faddr);
        self.body.i64_load(3, d_slot * 8);
        self.body.local_set(res_loc);
        self.restore_temps(mark_slow);

        self.body.end();
        self.wasm_depth -= 1;
        self.restore_temps(mark);
        Ok(())
    }

    // -----------------------------------------------------------------------
    // Inline `JsEnv` (hops == 0) and Same-Script `call_indirect` Fast Paths
    // -----------------------------------------------------------------------

    /// Inlines a `hops == 0` closure cell read (`envs[l_cur_env].slots[slot]`)
    /// directly in linear memory, falling back to `js_rt_env_get` only on TDZ
    /// (`V_EMPTY`) or null environment.
    pub(super) fn emit_env_get_hop0_val(&mut self, slot: u32, res_loc: u32) {
        self.body.block_void();
        self.wasm_depth += 1;

        self.body.local_get(self.l_cur_env);
        self.body.i32_const(-1);
        self.body.i32_ne();
        self.body.if_void();
        // `env_ptr = *(u32*)(P_RT + RT_OFF_ENVS_PTR) + (l_cur_env << ENV_SLOT_SHIFT)`
        self.body.local_get(P_RT);
        self.body.i32_load(2, crate::gc::RT_OFF_ENVS_PTR);
        self.body.local_get(self.l_cur_env);
        self.body.i32_const(crate::gc::ENV_SLOT_SHIFT as i32);
        self.body.i32_shl();
        self.body.i32_add();
        self.body.i32_load(2, crate::gc::ENV_OFF_SLOTS_PTR);
        self.body.i64_load(3, slot * 8);
        self.body.local_tee(res_loc);
        self.body.i64_const(V_EMPTY as i64);
        self.body.i64_ne();
        self.body.br_if(1); // exits if (0), $done (1)!
        self.body.end();

        // Cold fallback (TDZ ReferenceError).
        let mark = self.save_temps();
        let dst_slot = self.alloc_slot();
        let f = self.mc.import_fn("js_rt_env_get", 5, true);
        self.body.local_get(P_RT);
        self.body.local_get(self.l_cur_env);
        self.body.i32_const(0);
        self.body.i32_const(slot as i32);
        self.emit_abs_slot(dst_slot);
        self.body.call(f);
        self.emit_check_throw();
        self.body.local_get(self.l_faddr);
        self.body.i64_load(3, dst_slot * 8);
        self.body.local_set(res_loc);
        self.restore_temps(mark);

        self.body.end();
        self.wasm_depth -= 1;
    }

    /// Inlines a mutable `hops == 0` closure cell write (`envs[l_cur_env].slots[slot] = val`),
    /// falling back to `js_rt_env_set` only on TDZ (`V_EMPTY`) or null environment.
    pub(super) fn emit_env_set_hop0_val(&mut self, slot: u32, val_loc: u32) {
        self.body.block_void();
        self.wasm_depth += 1;

        self.body.local_get(self.l_cur_env);
        self.body.i32_const(-1);
        self.body.i32_ne();
        self.body.if_void();
        self.body.local_get(P_RT);
        self.body.i32_load(2, crate::gc::RT_OFF_ENVS_PTR);
        self.body.local_get(self.l_cur_env);
        self.body.i32_const(crate::gc::ENV_SLOT_SHIFT as i32);
        self.body.i32_shl();
        self.body.i32_add();
        self.body.i32_load(2, crate::gc::ENV_OFF_SLOTS_PTR);
        self.body.local_tee(self.l_tmp_i32_a);
        self.body.i64_load(3, slot * 8);
        self.body.i64_const(V_EMPTY as i64);
        self.body.i64_ne();
        self.body.if_void();
        self.body.local_get(self.l_tmp_i32_a);
        self.body.local_get(val_loc);
        self.body.i64_store(3, slot * 8);
        self.body.br(2);
        self.body.end();
        self.body.end();

        // Cold fallback (TDZ ReferenceError).
        let mark = self.save_temps();
        let src_slot = self.alloc_slot();
        self.body.local_get(self.l_faddr);
        self.body.local_get(val_loc);
        self.body.i64_store(3, src_slot * 8);
        let f = self.mc.import_fn_sig(
            "js_rt_env_set",
            &[
                crate::wasm_emit::WasmType::I32,
                crate::wasm_emit::WasmType::I32,
                crate::wasm_emit::WasmType::I64,
                crate::wasm_emit::WasmType::I32,
                crate::wasm_emit::WasmType::I32,
            ],
            true,
        );
        let hops_slot = u64::from(slot) << 32;
        self.body.local_get(P_RT);
        self.body.local_get(self.l_cur_env);
        self.body.i64_const(hops_slot as i64);
        self.emit_abs_slot(src_slot);
        self.body.i32_const(0);
        self.body.call(f);
        self.emit_check_throw();
        self.restore_temps(mark);

        self.body.end();
        self.wasm_depth -= 1;
    }

    /// Attempts to lower a non-optional `Expr::Call` directly in WASM `i64`
    /// registers without `ShadowStack` argument/return marshaling:
    /// 1. Direct static WASM `call_defined` for non-reassigned same-script
    ///    functions (`function fib(n) ...`, `const f = (x) => ...`).
    /// 2. Register-ABI `call_indirect` (`(rt, env, this, a0..a_{k-1}) -> i64`)
    ///    for dynamic same-script closures and methods (`f(1)`, `o.step(k)`).
    fn try_emit_fast_reg_call_val(
        &mut self,
        full_expr: &Expr,
        callee: &Expr,
        args: &[CallArg],
        res_loc: Option<u32>,
    ) -> Result<bool, String> {
        if self.is_suspendable() || self.has_direct_eval || self.is_direct_eval {
            return Ok(false);
        }
        // Only handle calls without spread arguments.
        let mut expr_args: Vec<&Expr> = Vec::with_capacity(args.len());
        for a in args {
            let CallArg::Expr(e) = a else {
                return Ok(false);
            };
            expr_args.push(e);
        }

        // Path 1: Direct static WASM `call_defined` to a statically known,
        // non-reassigned same-script fast register-ABI function (`hops == 0`).
        if let Expr::Ident(name) = callee
            && let Some(info) = self.resolve_direct_fn(name)
        {
            let cur_env_depth = self.outer_envs.len() + self.local_envs.len();
            if info.env_depth == 0 || info.env_depth == cur_env_depth {
                let k = usize::from(info.param_count);
                let mark = self.save_temps();
                self.body.local_get(P_RT);
                self.body.i32_load(2, crate::gc::RT_OFF_FAST_CALL_DISABLED);
                self.body.i32_eqz();
                self.body.if_void();
                self.wasm_depth += 1;

                let mut arg_locs = Vec::with_capacity(k);
                for j in 0..k {
                    let loc = self.alloc_i64_temp();
                    if let Some(&arg_e) = expr_args.get(j) {
                        self.compile_expr_i64(arg_e)?;
                        self.body.local_set(loc);
                        let later_can_gc =
                            expr_args[j + 1..].iter().any(|e| !self.expr_cannot_gc(e));
                        if later_can_gc && !self.expr_is_const_local(arg_e) {
                            self.emit_root_i64_across_gc(loc);
                        }
                    } else {
                        self.body.i64_const(V_UNDEFINED as i64);
                        self.body.local_set(loc);
                    }
                    arg_locs.push(loc);
                }
                for &extra in expr_args.iter().skip(k) {
                    self.compile_expr_discard(extra)?;
                }

                self.body.local_get(P_RT);
                if info.env_depth == 0 {
                    self.body.i32_const(-1);
                } else {
                    self.body.local_get(self.l_cur_env);
                }
                self.body.i64_const(V_UNDEFINED as i64);
                for &loc in &arg_locs {
                    self.body.local_get(loc);
                }
                self.body.call_defined(info.fast_wasm_fn_idx);
                let out_loc = res_loc.unwrap_or(self.l_tmp_i64_a);
                self.body.local_tee(out_loc);
                self.body.i64_const(V_EMPTY as i64);
                self.body.i64_eq();
                self.body.if_void();
                self.wasm_depth += 1;
                self.body.i32_const(ABRUPT_THROW);
                self.body.local_set(self.l_abrupt);
                let target = self.nearest_unwind_depth();
                self.body.br(self.wasm_depth - target);
                self.body.end();
                self.wasm_depth -= 1;

                for loc in arg_locs.into_iter().rev() {
                    self.free_i64_temp(loc);
                }

                self.body.else_op();
                let mark_slow = self.save_temps();
                let tmp = self.alloc_slot();
                self.compile_expr(full_expr, tmp)?;
                if let Some(dst_loc) = res_loc {
                    self.body.local_get(self.l_faddr);
                    self.body.i64_load(3, tmp * 8);
                    self.body.local_set(dst_loc);
                }
                self.restore_temps(mark_slow);

                self.body.end();
                self.wasm_depth -= 1;
                self.restore_temps(mark);
                return Ok(true);
            }
        }

        // Path 2: Register-ABI `call_indirect` for dynamic calls with `argc <= 3`.
        let argc = expr_args.len();
        if argc > 3 {
            return Ok(false);
        }
        // Preserve direct `eval(...)` syntax and super/optional/computed/private member calls.
        if matches!(callee, Expr::Ident(s) if s == "eval") {
            return Ok(false);
        }
        let member_named = match callee {
            Expr::Member {
                obj,
                prop: MemberProp::Named(prop_name),
                optional: false,
            } => Some((obj.as_ref(), prop_name.as_str())),
            Expr::Member { .. } | Expr::SuperMember(_) => return Ok(false),
            _ => None,
        };

        self.mc.wasm.enable_table_import();
        let mark = self.save_temps();
        let this_loc = self.alloc_i64_temp();
        let callee_loc = self.alloc_i64_temp();
        let mut arg_locs = Vec::with_capacity(argc);
        let args_can_gc = expr_args.iter().any(|e| !self.expr_cannot_gc(e));

        let callee_rooted = if let Some((obj_expr, prop_name)) = member_named {
            let sym = self.mc.intern_sym(prop_name);
            self.compile_expr_i64(obj_expr)?;
            self.body.local_set(this_loc);
            if !self.expr_is_const_local(obj_expr) {
                self.emit_root_i64_across_gc(this_loc);
            }
            self.emit_get_prop_ic_val(this_loc, sym, callee_loc);
            if args_can_gc {
                self.emit_root_i64_across_gc(callee_loc);
            }
            args_can_gc
        } else {
            let is_const = self.expr_is_const_local(callee);
            self.compile_expr_i64(callee)?;
            self.body.local_set(callee_loc);
            if !is_const && args_can_gc {
                self.emit_root_i64_across_gc(callee_loc);
            }
            self.body.i64_const(V_UNDEFINED as i64);
            self.body.local_set(this_loc);
            is_const || args_can_gc
        };

        for (j, &arg_e) in expr_args.iter().enumerate() {
            let loc = self.alloc_i64_temp();
            self.compile_expr_i64(arg_e)?;
            self.body.local_set(loc);
            let later_can_gc = expr_args[j + 1..].iter().any(|e| !self.expr_cannot_gc(e));
            if later_can_gc && !self.expr_is_const_local(arg_e) {
                self.emit_root_i64_across_gc(loc);
            }
            arg_locs.push(loc);
        }

        self.body.block_void();
        self.wasm_depth += 1;

        // 1. Check `rt.fast_call_disabled == 0 && hi32(callee_loc) == TAG_OBJECT`.
        self.body.local_get(P_RT);
        self.body.i32_load(2, crate::gc::RT_OFF_FAST_CALL_DISABLED);
        self.body.i32_eqz();
        self.body.local_get(callee_loc);
        self.body.i64_const(32);
        self.body.i64_shr_u();
        self.body.i32_wrap_i64();
        self.body.i32_const(TAG_OBJECT as i32);
        self.body.i32_eq();
        self.body.i32_and();
        self.body.if_void();
        self.wasm_depth += 1;

        // 2. `obj_ptr = *(u32*)(P_RT + RT_OFF_OBJECTS_PTR) + ((callee_loc as i32) << OBJ_SLOT_SHIFT)`.
        self.body.local_get(P_RT);
        self.body.i32_load(2, crate::gc::RT_OFF_OBJECTS_PTR);
        self.body.local_get(callee_loc);
        self.body.i32_wrap_i64();
        self.body.i32_const(crate::gc::OBJ_SLOT_SHIFT as i32);
        self.body.i32_shl();
        self.body.i32_add();
        self.body.local_tee(self.l_tmp_i32_a);

        // 3. Check `kind_tag == FUNCTION && func_tag == COMPILED && script_id == MY_SCRIPT && fast_arity == argc`.
        self.body.i32_load8_u(0, crate::gc::OBJ_OFF_KIND_TAG);
        self.body.i32_const(crate::gc::OBJ_KIND_FUNCTION as i32);
        self.body.i32_eq();
        self.body.local_get(self.l_tmp_i32_a);
        self.body.i32_load8_u(0, crate::gc::OBJ_OFF_FUNC_TAG);
        self.body.i32_eqz();
        self.body.i32_and();
        self.body.local_get(self.l_tmp_i32_a);
        self.body.i32_load(2, crate::gc::OBJ_OFF_FN_SCRIPT_ID);
        self.body.i32_const(self.mc.script_id as i32);
        self.body.i32_eq();
        self.body.i32_and();
        self.body.local_get(self.l_tmp_i32_a);
        self.body.i32_load8_u(0, crate::gc::OBJ_OFF_FN_FAST_ARITY);
        self.body.i32_const(argc as i32);
        self.body.i32_eq();
        self.body.i32_and();
        self.body.if_void();
        self.wasm_depth += 1;

        // Keep `callee_loc` (and its captured `JsEnv`) GC-rooted if not already rooted
        // and the callee carries a live environment (`env_raw != u32::MAX`).
        let mut env_loaded = false;
        if !callee_rooted {
            self.body.local_get(self.l_tmp_i32_a);
            self.body.i32_load(2, crate::gc::OBJ_OFF_FN_ENV_RAW);
            self.body.local_tee(self.l_tmp_i32_b);
            self.body.i32_const(-1);
            self.body.i32_ne();
            self.body.if_void();
            self.wasm_depth += 1;
            self.emit_root_i64_across_gc(callee_loc);
            self.body.end();
            self.wasm_depth -= 1;
            env_loaded = true;
        }

        // 4. Direct register-ABI `call_indirect` into `$fn_fast`!
        self.body.local_get(P_RT);
        if env_loaded {
            self.body.local_get(self.l_tmp_i32_b);
        } else {
            self.body.local_get(self.l_tmp_i32_a);
            self.body.i32_load(2, crate::gc::OBJ_OFF_FN_ENV_RAW);
        }
        self.body.local_get(this_loc);
        for &loc in &arg_locs {
            self.body.local_get(loc);
        }
        self.body.local_get(self.l_tmp_i32_a);
        self.body.i32_load(2, crate::gc::OBJ_OFF_FN_FAST_TABLE_SLOT);
        self.body.call_indirect(self.mc.fast_reg_types[argc], 0);
        let out_loc = res_loc.unwrap_or(self.l_tmp_i64_a);
        self.body.local_tee(out_loc);
        self.body.i64_const(V_EMPTY as i64);
        self.body.i64_eq();
        self.body.if_void();
        self.wasm_depth += 1;
        self.body.i32_const(ABRUPT_THROW);
        self.body.local_set(self.l_abrupt);
        let target = self.nearest_unwind_depth();
        self.body.br(self.wasm_depth - target);
        self.body.end();
        self.wasm_depth -= 1;
        self.body.br(2); // exit fast-arity if (0), tag if (1), $done (2)

        self.body.end();
        self.wasm_depth -= 1;
        self.body.end();
        self.wasm_depth -= 1;

        // Cold fallback: materialize ShadowStack slots for already-evaluated
        // callee/this/args and dispatch via `emit_call_fast` -> `js_rt_call`.
        let mark_slow = self.save_temps();
        let callee_slot = self.alloc_slot();
        let this_slot = self.alloc_slot();
        let args_base = if argc > 0 {
            self.alloc_temp_block(argc as u32)
        } else {
            self.alloc_slot()
        };
        let dst_slot = self.alloc_slot();
        self.body.local_get(self.l_faddr);
        self.body.local_get(callee_loc);
        self.body.i64_store(3, callee_slot * 8);
        self.body.local_get(self.l_faddr);
        self.body.local_get(this_loc);
        self.body.i64_store(3, this_slot * 8);
        for (j, &loc) in arg_locs.iter().enumerate() {
            self.body.local_get(self.l_faddr);
            self.body.local_get(loc);
            self.body.i64_store(3, (args_base + j as u32) * 8);
        }
        self.emit_call_fast(callee_slot, this_slot, args_base, argc as u32, dst_slot);
        if let Some(dst_loc) = res_loc {
            self.body.local_get(self.l_faddr);
            self.body.i64_load(3, dst_slot * 8);
            self.body.local_set(dst_loc);
        }
        self.restore_temps(mark_slow);

        self.body.end(); // $done
        self.wasm_depth -= 1;

        for loc in arg_locs.into_iter().rev() {
            self.free_i64_temp(loc);
        }
        self.free_i64_temp(callee_loc);
        self.free_i64_temp(this_loc);
        self.restore_temps(mark);
        Ok(true)
    }

    /// Emits an inline `call_indirect` fast path for same-script compiled JS
    /// functions (zero `js_rt_call` ABI overhead), falling back to `js_rt_call`
    /// while dynamic scripts await Tier-2 promotion, inside `new` constructors,
    /// for cross-script/native/generator/async/direct-eval callees, or on
    /// sloppy primitive `this` boxing.
    pub(super) fn emit_call_fast(
        &mut self,
        callee_slot: u32,
        this_slot: u32,
        args_base: u32,
        argc: u32,
        dst: u32,
    ) {
        debug_assert!(
            dst != callee_slot
                && dst != this_slot
                && (dst < args_base || dst >= args_base.wrapping_add(argc)),
            "emit_call_fast requires dst not to alias callee, this, or args"
        );
        self.mc.wasm.enable_table_import();
        self.body.block_void();
        self.wasm_depth += 1;

        // 1. Check `rt.fast_call_disabled == 0 && rt.call_depth < MAX_CALL_DEPTH && hi32(callee) == TAG_OBJECT`.
        self.body.local_get(P_RT);
        self.body.i32_load(2, crate::gc::RT_OFF_FAST_CALL_DISABLED);
        self.body.i32_eqz();
        self.body.local_get(P_RT);
        self.body.i32_load(2, crate::gc::RT_OFF_CALL_DEPTH);
        self.body.local_tee(self.l_tmp_i32_b);
        self.body.i32_const(crate::runtime::MAX_CALL_DEPTH as i32);
        self.body.i32_lt_u();
        self.body.i32_and();
        self.body.local_get(self.l_faddr);
        self.body.i32_load(2, callee_slot * 8 + 4);
        self.body.i32_const(TAG_OBJECT as i32);
        self.body.i32_eq();
        self.body.i32_and();
        self.body.if_void();
        self.wasm_depth += 1;

        // 2. `obj_ptr = *(u32*)(P_RT + RT_OFF_OBJECTS_PTR) + (lo32 << OBJ_SLOT_SHIFT)`.
        self.body.local_get(P_RT);
        self.body.i32_load(2, crate::gc::RT_OFF_OBJECTS_PTR);
        self.body.local_get(self.l_faddr);
        self.body.i32_load(2, callee_slot * 8);
        self.body.i32_const(crate::gc::OBJ_SLOT_SHIFT as i32);
        self.body.i32_shl();
        self.body.i32_add();
        self.body.local_tee(self.l_tmp_i32_a);

        // 3. Check `kind_tag == FUNCTION && func_tag == COMPILED && script_id == MY_SCRIPT && (flags & SLOW_CALL_MASK) == 0`.
        self.body.i32_load8_u(0, crate::gc::OBJ_OFF_KIND_TAG);
        self.body.i32_const(crate::gc::OBJ_KIND_FUNCTION as i32);
        self.body.i32_eq();
        self.body.local_get(self.l_tmp_i32_a);
        self.body.i32_load8_u(0, crate::gc::OBJ_OFF_FUNC_TAG);
        self.body.i32_eqz();
        self.body.i32_and();
        self.body.local_get(self.l_tmp_i32_a);
        self.body.i32_load(2, crate::gc::OBJ_OFF_FN_SCRIPT_ID);
        self.body.i32_const(self.mc.script_id as i32);
        self.body.i32_eq();
        self.body.i32_and();
        self.body.local_get(self.l_tmp_i32_a);
        self.body.i32_load8_u(0, crate::gc::OBJ_OFF_FN_FLAGS);
        self.body
            .i32_const(crate::gc::CompiledFnData::FLAG_SLOW_CALL_MASK as i32);
        self.body.i32_and();
        self.body.i32_eqz();
        self.body.i32_and();
        // Also ensure sloppy non-arrow doesn't need primitive `this` boxing:
        // allowed iff `(flags & (STRICT|ARROW)) != 0 || hi32(this) == TAG_OBJECT || (hi32(this) - TAG_UNDEFINED) <u 2`.
        self.body.local_get(self.l_tmp_i32_a);
        self.body.i32_load8_u(0, crate::gc::OBJ_OFF_FN_FLAGS);
        self.body.i32_const(
            (crate::gc::CompiledFnData::FLAG_STRICT | crate::gc::CompiledFnData::FLAG_ARROW) as i32,
        );
        self.body.i32_and();
        self.body.i32_const(0);
        self.body.i32_ne();
        self.body.local_get(self.l_faddr);
        self.body.i32_load(2, this_slot * 8 + 4);
        self.body.i32_const(TAG_OBJECT as i32);
        self.body.i32_eq();
        self.body.i32_or();
        self.body.local_get(self.l_faddr);
        self.body.i32_load(2, this_slot * 8 + 4);
        self.body.i32_const(TAG_UNDEFINED as i32);
        self.body.i32_sub();
        self.body.i32_const(2);
        self.body.i32_lt_u();
        self.body.i32_or();
        self.body.i32_and();
        self.body.if_void();
        self.wasm_depth += 1;

        // 4. For sloppy non-arrow with nullish `this`, box to `rt.global_obj`.
        self.body.local_get(self.l_tmp_i32_a);
        self.body.i32_load8_u(0, crate::gc::OBJ_OFF_FN_FLAGS);
        self.body.i32_const(
            (crate::gc::CompiledFnData::FLAG_STRICT | crate::gc::CompiledFnData::FLAG_ARROW) as i32,
        );
        self.body.i32_and();
        self.body.i32_eqz();
        self.body.local_get(self.l_faddr);
        self.body.i32_load(2, this_slot * 8 + 4);
        self.body.i32_const(TAG_UNDEFINED as i32);
        self.body.i32_sub();
        self.body.i32_const(2);
        self.body.i32_lt_u();
        self.body.i32_and();
        self.body.if_void();
        self.body.local_get(self.l_faddr);
        self.body.local_get(P_RT);
        self.body.i32_load(2, crate::gc::RT_OFF_GLOBAL_OBJ);
        self.body.i64_extend_i32_u();
        self.body.i64_const(((TAG_OBJECT as u64) << 32) as i64);
        self.body.i64_or();
        self.body.i64_store(3, this_slot * 8);
        self.body.end();

        // 5. Initialize `shadow[dst] = V_UNDEFINED` and bump `rt.call_depth`.
        self.emit_store_undefined(dst);
        self.body.local_get(P_RT);
        self.body.local_get(self.l_tmp_i32_b);
        self.body.i32_const(1);
        self.body.i32_add();
        self.body.i32_store(2, crate::gc::RT_OFF_CALL_DEPTH);

        // 6. Direct `call_indirect` into `"env"."__indirect_function_table"`!
        self.body.local_get(P_RT);
        self.emit_abs_slot(dst);
        self.body.i64_extend_i32_u();
        self.emit_abs_slot(this_slot);
        self.body.i64_extend_i32_u();
        self.body.i64_const(32);
        self.body.i64_shl();
        self.body.i64_or();
        self.emit_abs_slot(args_base);
        self.body.i32_const(argc as i32);
        self.body.local_get(self.l_tmp_i32_a);
        self.body.i32_load(2, crate::gc::OBJ_OFF_FN_ENV_RAW);
        self.body.local_get(self.l_tmp_i32_a);
        self.body.i32_load(2, crate::gc::OBJ_OFF_FN_TABLE_SLOT);
        self.body.call_indirect(self.mc.js_fn_type, 0);

        // 7. Restore `rt.call_depth = old_depth`, check throw, and exit `$done`.
        self.body.local_get(P_RT);
        self.body.local_get(self.l_tmp_i32_b);
        self.body.i32_store(2, crate::gc::RT_OFF_CALL_DEPTH);
        self.emit_check_throw();
        self.body.br(2);

        self.body.end();
        self.wasm_depth -= 1;
        self.body.end();
        self.wasm_depth -= 1;

        // 8. Cold fallback: `js_rt_call`.
        self.emit_call_helper("js_rt_call", callee_slot, this_slot, args_base, argc, dst);
        self.emit_check_throw();

        self.body.end(); // $done
        self.wasm_depth -= 1;
    }

    // -----------------------------------------------------------------------
    // Register-backed IC, Array, Binary, Comparison & Truthiness Emitters
    // -----------------------------------------------------------------------

    fn emit_to_bool_i32_local(&mut self, val_loc: u32) {
        // Fast path 1: Int50 -> truthy iff != 0 (V_INT_BIAS)
        self.body.local_get(val_loc);
        self.body.i64_const(V_INT_LO as i64);
        self.body.i64_ge_u();
        self.body.if_i32();
        self.wasm_depth += 1;
        self.body.local_get(val_loc);
        self.body.i64_const(V_INT_BIAS as i64);
        self.body.i64_ne();
        self.body.else_op();
        // Fast path 2: V_BOOL_TRUE -> 1
        self.body.local_get(val_loc);
        self.body.i64_const(V_BOOL_TRUE as i64);
        self.body.i64_eq();
        self.body.if_i32();
        self.wasm_depth += 1;
        self.body.i32_const(1);
        self.body.else_op();
        // Fast path 3: f64 -> n != 0.0 && n == n
        self.body.local_get(val_loc);
        self.body.i64_const(V_TAG_BASE as i64);
        self.body.i64_lt_u();
        self.body.if_i32();
        self.wasm_depth += 1;
        self.body.local_get(val_loc);
        self.body.f64_reinterpret_i64();
        self.body.local_tee(self.l_tmp_f64_a);
        self.body.f64_const(0.0);
        self.body.f64_ne();
        self.body.local_get(self.l_tmp_f64_a);
        self.body.local_get(self.l_tmp_f64_a);
        self.body.f64_eq();
        self.body.i32_and();
        self.body.else_op();
        // Fast path 4: UNDEFINED / NULL / FALSE -> 0
        self.body.local_get(val_loc);
        self.body.i64_const(V_BOOL_FALSE as i64);
        self.body.i64_le_u();
        self.body.if_i32();
        self.wasm_depth += 1;
        self.body.i32_const(0);
        self.body.else_op();
        // Slow path: string / object / symbol / bigint
        let mark = self.save_temps();
        let tmp = self.alloc_slot();
        self.body.local_get(self.l_faddr);
        self.body.local_get(val_loc);
        self.body.i64_store(3, tmp * 8);
        let f_to_bool = self.mc.import_fn("js_rt_to_bool", 2, true);
        self.body.local_get(P_RT);
        self.emit_abs_slot(tmp);
        self.body.call(f_to_bool);
        self.restore_temps(mark);
        self.body.end();
        self.wasm_depth -= 1;
        self.body.end();
        self.wasm_depth -= 1;
        self.body.end();
        self.wasm_depth -= 1;
        self.body.end();
        self.wasm_depth -= 1;
    }

    fn emit_get_prop_ic_val_cse(
        &mut self,
        obj: &Expr,
        name: &str,
        res_loc: u32,
    ) -> Result<(), String> {
        let cse = self
            .resolve_prop_cse_var(obj)
            .and_then(|v| self.lookup_prop_cse(v, name));
        let sym = self.mc.intern_sym(name);
        let Some((shape_loc, slots_base_loc, get_addr, set_addr)) = cse else {
            let obj_val = self.alloc_i64_temp();
            self.compile_expr_i64(obj)?;
            self.body.local_set(obj_val);
            self.emit_get_prop_ic_val(obj_val, sym, res_loc);
            self.free_i64_temp(obj_val);
            return Ok(());
        };

        let ic = self.mc.alloc_prop_ic();
        self.used_prop_ic = true;
        let ic_off = ic * crate::gc::FAST_IC_STRIDE;

        self.body.block_void();
        self.wasm_depth += 1;

        // Fast path 0a: direct loop-invariant slot address (zero tag/shape/IC checks).
        if let Some(addr_loc) = set_addr.or(get_addr) {
            self.body.local_get(addr_loc);
            self.body.if_void();
            self.body.local_get(addr_loc);
            self.body.i64_load(3, 0);
            self.body.local_set(res_loc);
            self.body.br(1);
            self.body.end();
        }

        // Fast path 0b: cached object shape + slots_base (`shape_loc == 0` never matches `ic.shape >= 2`).
        self.body.local_get(shape_loc);
        self.body.local_get(self.l_ic_base);
        self.body.i32_load(2, ic_off + crate::gc::FAST_IC_OFF_SHAPE);
        self.body.i32_eq();
        self.body.if_void();
        self.body.local_get(slots_base_loc);
        self.body.local_get(self.l_ic_base);
        self.body
            .i32_load(2, ic_off + crate::gc::FAST_IC_OFF_SLOT_KIND);
        self.body.i32_const(3);
        self.body.i32_shl();
        self.body.i32_add();
        if let Some(ga) = get_addr {
            self.body.local_tee(ga);
        }
        self.body.i64_load(3, 0);
        self.body.local_set(res_loc);
        self.body.br(1);
        self.body.end();

        // Cache-miss / populate path.
        let obj_val = self.alloc_i64_temp();
        self.compile_expr_i64(obj)?;
        self.body.local_set(obj_val);
        self.emit_get_prop_ic_val_inner(
            obj_val,
            sym,
            res_loc,
            ic,
            Some((shape_loc, slots_base_loc, get_addr)),
        );
        self.free_i64_temp(obj_val);

        self.body.end(); // $done
        self.wasm_depth -= 1;
        Ok(())
    }

    pub(super) fn emit_get_prop_ic_val(&mut self, obj_val: u32, sym: SymRef, res_loc: u32) {
        let ic = self.mc.alloc_prop_ic();
        self.used_prop_ic = true;
        self.emit_get_prop_ic_val_inner(obj_val, sym, res_loc, ic, None);
    }

    fn emit_get_prop_ic_val_inner(
        &mut self,
        obj_val: u32,
        sym: SymRef,
        res_loc: u32,
        ic: u32,
        populate_cse: Option<(u32, u32, Option<u32>)>,
    ) {
        let ic_off = ic * crate::gc::FAST_IC_STRIDE;
        let ic_packed = ((self.mc.script_id as u64) << 32) | (ic as u64);
        let f = self.mc.import_fn_sig(
            "js_rt_get_prop_ic",
            &[
                crate::wasm_emit::WasmType::I32,
                crate::wasm_emit::WasmType::I64,
                crate::wasm_emit::WasmType::I32,
                crate::wasm_emit::WasmType::I32,
                crate::wasm_emit::WasmType::I32,
            ],
            true,
        );

        self.body.block_void();
        self.wasm_depth += 1;

        // 0. Fast inline `String.length` when property key is statically `"length"`.
        if matches!(sym, SymRef::Direct(id) if id == crate::intern::SYM_LENGTH.0) {
            self.body.local_get(obj_val);
            self.body.i64_const(32);
            self.body.i64_shr_u();
            self.body.i32_wrap_i64();
            self.body.i32_const(TAG_STRING as i32);
            self.body.i32_eq();
            self.body.if_void();
            self.body.local_get(P_RT);
            self.body.i32_load(2, crate::gc::RT_OFF_STRINGS_PTR);
            self.body.local_get(obj_val);
            self.body.i32_wrap_i64();
            self.body.i32_const(crate::gc::STR_SLOT_SHIFT as i32);
            self.body.i32_shl();
            self.body.i32_add();
            self.body.i32_load(2, crate::gc::STR_OFF_LEN);
            self.body.i64_extend_i32_u();
            self.body.i64_const(V_INT_BIAS as i64);
            self.body.i64_add();
            self.body.local_set(res_loc);
            self.body.br(1);
            self.body.end();
        }

        // 1. Tag check directly on register: `(obj_val >> 32) as i32 == TAG_OBJECT`.
        self.body.local_get(obj_val);
        self.body.i64_const(32);
        self.body.i64_shr_u();
        self.body.i32_wrap_i64();
        self.body.i32_const(TAG_OBJECT as i32);
        self.body.i32_eq();
        self.body.if_void();
        self.wasm_depth += 1;

        // 2. `obj_ptr = *(u32*)(P_RT + RT_OFF_OBJECTS_PTR) + ((obj_val as i32) << OBJ_SLOT_SHIFT)`.
        self.body.local_get(P_RT);
        self.body.i32_load(2, crate::gc::RT_OFF_OBJECTS_PTR);
        self.body.local_get(obj_val);
        self.body.i32_wrap_i64();
        self.body.i32_const(crate::gc::OBJ_SLOT_SHIFT as i32);
        self.body.i32_shl();
        self.body.i32_add();
        self.body.local_set(self.l_tmp_i32_a);

        // 2b. Fast inline `Array.length`.
        if matches!(sym, SymRef::Direct(id) if id == crate::intern::SYM_LENGTH.0) {
            self.body.local_get(self.l_tmp_i32_a);
            self.body.i32_load8_u(0, crate::gc::OBJ_OFF_KIND_TAG);
            self.body.i32_const(crate::gc::OBJ_KIND_ARRAY as i32);
            self.body.i32_eq();
            self.body.if_void();
            self.body.local_get(self.l_tmp_i32_a);
            self.body.i32_load(2, crate::gc::OBJ_OFF_ARRAY_LEN);
            self.body.i64_extend_i32_u();
            self.body.i64_const(V_INT_BIAS as i64);
            self.body.i64_add();
            self.body.local_set(res_loc);
            self.body.br(2);
            self.body.end();
        }

        // 3. Monomorphic Entry 0 own-data hit (proto entries set high bit on shape):
        //    `obj.shape == fast_ic[ic].entries[0].shape && obj.kind_tag == 0`.
        self.body.local_get(self.l_tmp_i32_a);
        self.body.i32_load(2, crate::gc::OBJ_OFF_SHAPE);
        self.body.local_get(self.l_ic_base);
        self.body.i32_load(2, ic_off + crate::gc::FAST_IC_OFF_SHAPE);
        self.body.i32_eq();
        self.body.local_get(self.l_tmp_i32_a);
        self.body.i32_load8_u(0, crate::gc::OBJ_OFF_KIND_TAG);
        self.body.i32_eqz();
        self.body.i32_and();
        self.body.if_void();

        // 4. Hit: load `slots[slot]` straight into `res_loc` and optionally populate CSE cache.
        self.body.local_get(self.l_tmp_i32_a);
        self.body.i32_load(2, crate::gc::OBJ_OFF_SLOTS_HEAP_PTR);
        self.body.local_tee(self.l_tmp_i32_b);
        self.body.local_get(self.l_tmp_i32_a);
        self.body.i32_const(crate::gc::OBJ_OFF_SLOTS_INLINE as i32);
        self.body.i32_add();
        self.body.local_get(self.l_tmp_i32_b);
        self.body.select();
        if let Some((shape_loc, slots_base_loc, get_addr)) = populate_cse {
            self.body.local_tee(self.l_tmp_i32_b);
            self.body.local_get(self.l_ic_base);
            self.body
                .i32_load(2, ic_off + crate::gc::FAST_IC_OFF_SLOT_KIND);
            self.body.i32_const(3);
            self.body.i32_shl();
            self.body.i32_add();
            let slot_addr_tmp = self.alloc_i32_temp();
            self.body.local_tee(slot_addr_tmp);
            self.body.i64_load(3, 0);
            self.body.local_set(res_loc);
            // Populate CSE only when `obj.is_proto == 0` so cached `shape_loc != 0`
            // guarantees non-prototype Ordinary status for subsequent SETs too.
            self.body.local_get(self.l_tmp_i32_a);
            self.body.i32_load8_u(0, crate::gc::OBJ_OFF_IS_PROTO);
            self.body.i32_eqz();
            self.body.if_void();
            self.body.local_get(self.l_tmp_i32_a);
            self.body.i32_load(2, crate::gc::OBJ_OFF_SHAPE);
            self.body.local_set(shape_loc);
            self.body.local_get(self.l_tmp_i32_b);
            self.body.local_set(slots_base_loc);
            if let Some(ga) = get_addr {
                self.body.local_get(slot_addr_tmp);
                self.body.local_set(ga);
            }
            self.body.end();
            self.free_i32_temp(slot_addr_tmp);
        } else {
            self.body.local_get(self.l_ic_base);
            self.body
                .i32_load(2, ic_off + crate::gc::FAST_IC_OFF_SLOT_KIND);
            self.body.i32_const(3);
            self.body.i32_shl();
            self.body.i32_add();
            self.body.i64_load(3, 0);
            self.body.local_set(res_loc);
        }
        self.body.br(2);
        self.body.end();

        // 4b. Register-passing polymorphic / prototype-chain / compiled-getter helper
        //     (zero `ShadowStack` slots allocated on own-data, proto-data, or fast getter hit!).
        if !self.is_suspendable() {
            let poly_fn = self.mc.ensure_ic_get_poly();
            self.body.local_get(P_RT);
            self.body.local_get(self.l_ic_base);
            self.body.i32_const(ic_off as i32);
            self.body.i32_add();
            self.body.local_get(obj_val);
            self.body.call_defined(poly_fn);
            self.body.local_tee(res_loc);
            self.body.i64_const(super::V_POLY_THROW as i64);
            self.body.i64_eq();
            self.emit_check_throw();
            self.body.local_get(res_loc);
            self.body.i64_const(V_EMPTY as i64);
            self.body.i64_ne();
            self.body.br_if(1); // hit! exits outer if (0) -> $done (1)
        }

        self.body.end(); // outer if
        self.wasm_depth -= 1;

        // 5. Cold miss path: materialize shadow slots on demand.
        let mark = self.save_temps();
        let obj_slot = self.alloc_slot();
        let dst_slot = self.alloc_slot();
        self.body.local_get(self.l_faddr);
        self.body.local_get(obj_val);
        self.body.i64_store(3, obj_slot * 8);
        self.body.local_get(P_RT);
        self.body.i64_const(ic_packed as i64);
        self.emit_abs_slot(obj_slot);
        self.emit_sym_ref(sym);
        self.emit_abs_slot(dst_slot);
        self.body.call(f);
        self.emit_check_throw();
        self.body.local_get(self.l_faddr);
        self.body.i64_load(3, dst_slot * 8);
        self.body.local_set(res_loc);
        self.restore_temps(mark);

        self.body.end(); // $done
        self.wasm_depth -= 1;
    }

    fn emit_set_prop_ic_val_cse(
        &mut self,
        obj_val: u32,
        cse: Option<(u32, u32, Option<u32>)>,
        sym: SymRef,
        val_loc: u32,
    ) {
        let Some((shape_loc, slots_base_loc, set_addr)) = cse else {
            self.emit_set_prop_ic_val(obj_val, sym, val_loc);
            return;
        };

        let ic = self.mc.alloc_prop_ic();
        self.used_prop_ic = true;
        let ic_off = ic * crate::gc::FAST_IC_STRIDE;

        self.body.block_void();
        self.wasm_depth += 1;

        // Fast path 0a: direct loop-invariant writable slot address.
        if let Some(addr_loc) = set_addr {
            self.body.local_get(addr_loc);
            self.body.if_void();
            self.body.local_get(addr_loc);
            self.body.local_get(val_loc);
            self.body.i64_store(3, 0);
            self.body.br(1);
            self.body.end();
        }

        // Fast path 0b: cached shape + slots_base (already verified Ordinary && !is_proto).
        self.body.local_get(shape_loc);
        self.body.local_get(self.l_ic_base);
        self.body.i32_load(2, ic_off + crate::gc::FAST_IC_OFF_SHAPE);
        self.body.i32_eq();
        self.body.if_void();
        self.body.local_get(slots_base_loc);
        self.body.local_get(self.l_ic_base);
        self.body
            .i32_load(2, ic_off + crate::gc::FAST_IC_OFF_SLOT_KIND);
        self.body.i32_const(3);
        self.body.i32_shl();
        self.body.i32_add();
        if let Some(sa) = set_addr {
            self.body.local_tee(sa);
        }
        self.body.local_get(val_loc);
        self.body.i64_store(3, 0);
        self.body.br(1);
        self.body.end();

        self.emit_set_prop_ic_val_inner(
            obj_val,
            sym,
            val_loc,
            ic,
            Some((shape_loc, slots_base_loc, set_addr)),
        );

        self.body.end(); // $done
        self.wasm_depth -= 1;
    }

    #[allow(clippy::too_many_arguments)]
    fn emit_compound_member_assign_cse(
        &mut self,
        obj: &Expr,
        name: &str,
        bin_op: BinOp,
        right: &Expr,
        var_loc: u32,
        shape_loc: u32,
        slots_base_loc: u32,
        set_addr: Option<u32>,
    ) -> Result<(), String> {
        let mark = self.save_temps();
        let obj_val = self.alloc_i64_temp();
        let cur_val = self.alloc_i64_temp();
        let rhs_val = self.alloc_i64_temp();
        let res_loc = self.alloc_i64_temp();
        let slot_addr_tmp = self.alloc_i32_temp();
        let sym = self.mc.intern_sym(name);

        let set_ic = self.mc.alloc_prop_ic();
        self.used_prop_ic = true;
        let set_ic_off = set_ic * crate::gc::FAST_IC_STRIDE;

        // 1. Resolve writable own-data `slot_addr_tmp` BEFORE evaluating `right`.
        self.body.i32_const(0);
        self.body.local_set(slot_addr_tmp);

        self.body.block_void();
        self.wasm_depth += 1;

        if let Some(sa) = set_addr {
            self.body.local_get(sa);
            self.body.if_void();
            self.body.local_get(sa);
            self.body.local_set(slot_addr_tmp);
            self.body.local_get(var_loc);
            self.body.local_set(obj_val);
            self.body.br(1);
            self.body.end();
        }

        self.body.local_get(shape_loc);
        self.body.local_get(self.l_ic_base);
        self.body
            .i32_load(2, set_ic_off + crate::gc::FAST_IC_OFF_SHAPE);
        self.body.i32_eq();
        self.body.if_void();
        self.body.local_get(slots_base_loc);
        self.body.local_get(self.l_ic_base);
        self.body
            .i32_load(2, set_ic_off + crate::gc::FAST_IC_OFF_SLOT_KIND);
        self.body.i32_const(3);
        self.body.i32_shl();
        self.body.i32_add();
        self.body.local_set(slot_addr_tmp);
        if let Some(sa) = set_addr {
            self.body.local_get(slot_addr_tmp);
            self.body.local_set(sa);
        }
        self.body.local_get(var_loc);
        self.body.local_set(obj_val);
        self.body.br(1);
        self.body.end();

        // Populate check against `set_ic` Entry 0.
        self.compile_expr_i64(obj)?;
        self.body.local_set(obj_val);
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
        self.body.i32_load(2, crate::gc::OBJ_OFF_SHAPE);
        self.body.local_get(self.l_ic_base);
        self.body
            .i32_load(2, set_ic_off + crate::gc::FAST_IC_OFF_SHAPE);
        self.body.i32_eq();
        self.body.local_get(self.l_tmp_i32_a);
        self.body.i32_load8_u(0, crate::gc::OBJ_OFF_KIND_TAG);
        self.body.local_get(self.l_tmp_i32_a);
        self.body.i32_load8_u(0, crate::gc::OBJ_OFF_IS_PROTO);
        self.body.i32_or();
        self.body.i32_eqz();
        self.body.i32_and();
        self.body.if_void();
        self.body.local_get(self.l_tmp_i32_a);
        self.body.i32_load(2, crate::gc::OBJ_OFF_SLOTS_HEAP_PTR);
        self.body.local_tee(self.l_tmp_i32_b);
        self.body.local_get(self.l_tmp_i32_a);
        self.body.i32_const(crate::gc::OBJ_OFF_SLOTS_INLINE as i32);
        self.body.i32_add();
        self.body.local_get(self.l_tmp_i32_b);
        self.body.select();
        self.body.local_tee(slots_base_loc);
        self.body.local_get(self.l_ic_base);
        self.body
            .i32_load(2, set_ic_off + crate::gc::FAST_IC_OFF_SLOT_KIND);
        self.body.i32_const(3);
        self.body.i32_shl();
        self.body.i32_add();
        self.body.local_set(slot_addr_tmp);
        self.body.local_get(self.l_tmp_i32_a);
        self.body.i32_load(2, crate::gc::OBJ_OFF_SHAPE);
        self.body.local_set(shape_loc);
        if let Some(sa) = set_addr {
            self.body.local_get(slot_addr_tmp);
            self.body.local_set(sa);
        }
        self.body.end();
        self.body.end();

        self.body.end(); // $resolved
        self.wasm_depth -= 1;

        // 2. Read current value via direct slot address when resolved, else fallback GET IC.
        self.body.local_get(slot_addr_tmp);
        self.body.if_void();
        self.wasm_depth += 1;
        self.body.local_get(slot_addr_tmp);
        self.body.i64_load(3, 0);
        self.body.local_set(cur_val);
        self.body.else_op();
        if !self.expr_is_const_local(obj) {
            let root = self.alloc_slot();
            self.body.local_get(self.l_faddr);
            self.body.local_get(obj_val);
            self.body.i64_store(3, root * 8);
        }
        self.emit_get_prop_ic_val(obj_val, sym, cur_val);
        self.body.end();
        self.wasm_depth -= 1;

        // 3. Shared RHS evaluation and binary op (emitted once to avoid code bloat).
        if !self.expr_cannot_gc(right) {
            if !self.expr_is_const_local(obj) {
                let root = self.alloc_slot();
                self.body.local_get(self.l_faddr);
                self.body.local_get(obj_val);
                self.body.i64_store(3, root * 8);
            }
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

        // 4. Write directly when `slot_addr_tmp != 0 && shape_loc != 0` (proving no
        //    call, GC, IC miss, or reassignment of `obj` occurred during RHS/binop).
        self.body.local_get(slot_addr_tmp);
        self.body.i32_const(0);
        self.body.i32_ne();
        self.body.local_get(shape_loc);
        self.body.i32_const(0);
        self.body.i32_ne();
        self.body.i32_and();
        self.body.if_void();
        self.wasm_depth += 1;
        self.body.local_get(slot_addr_tmp);
        self.body.local_get(res_loc);
        self.body.i64_store(3, 0);
        self.body.else_op();
        self.emit_set_prop_ic_val_inner(obj_val, sym, res_loc, set_ic, None);
        self.body.end();
        self.wasm_depth -= 1;

        self.free_i32_temp(slot_addr_tmp);
        self.free_i64_temp(res_loc);
        self.free_i64_temp(rhs_val);
        self.free_i64_temp(cur_val);
        self.free_i64_temp(obj_val);
        self.restore_temps(mark);
        Ok(())
    }

    pub(super) fn emit_set_prop_ic_val(&mut self, obj_val: u32, sym: SymRef, val_loc: u32) {
        let ic = self.mc.alloc_prop_ic();
        self.used_prop_ic = true;
        self.emit_set_prop_ic_val_inner(obj_val, sym, val_loc, ic, None);
    }

    fn emit_set_prop_ic_val_inner(
        &mut self,
        obj_val: u32,
        sym: SymRef,
        val_loc: u32,
        ic: u32,
        populate_cse: Option<(u32, u32, Option<u32>)>,
    ) {
        let ic_off = ic * crate::gc::FAST_IC_STRIDE;
        let ic_packed = ((self.mc.script_id as u64) << 32) | (ic as u64);
        let strict_hi = if self.is_strict { 1u64 << 32 } else { 0u64 };
        let f = self.mc.import_fn_sig(
            "js_rt_set_prop_ic",
            &[
                crate::wasm_emit::WasmType::I32,
                crate::wasm_emit::WasmType::I64,
                crate::wasm_emit::WasmType::I32,
                crate::wasm_emit::WasmType::I64,
                crate::wasm_emit::WasmType::I32,
            ],
            true,
        );

        self.body.block_void();
        self.wasm_depth += 1;

        // 1. Tag check directly on register.
        self.body.local_get(obj_val);
        self.body.i64_const(32);
        self.body.i64_shr_u();
        self.body.i32_wrap_i64();
        self.body.i32_const(TAG_OBJECT as i32);
        self.body.i32_eq();
        self.body.if_void();
        self.wasm_depth += 1;

        // 2. `obj_ptr`.
        self.body.local_get(P_RT);
        self.body.i32_load(2, crate::gc::RT_OFF_OBJECTS_PTR);
        self.body.local_get(obj_val);
        self.body.i32_wrap_i64();
        self.body.i32_const(crate::gc::OBJ_SLOT_SHIFT as i32);
        self.body.i32_shl();
        self.body.i32_add();
        self.body.local_tee(self.l_tmp_i32_a);

        // 3. Monomorphic Entry 0 own-writable hit (proto entries set high bit on shape).
        self.body.i32_load(2, crate::gc::OBJ_OFF_SHAPE);
        self.body.local_get(self.l_ic_base);
        self.body.i32_load(2, ic_off + crate::gc::FAST_IC_OFF_SHAPE);
        self.body.i32_eq();
        self.body.local_get(self.l_tmp_i32_a);
        self.body.i32_load8_u(0, crate::gc::OBJ_OFF_KIND_TAG);
        self.body.local_get(self.l_tmp_i32_a);
        self.body.i32_load8_u(0, crate::gc::OBJ_OFF_IS_PROTO);
        self.body.i32_or();
        self.body.i32_eqz();
        self.body.i32_and();
        self.body.if_void();

        // 4. Hit: store `val_loc` straight into `slots[slot]` and optionally populate CSE cache.
        self.body.local_get(self.l_tmp_i32_a);
        self.body.i32_load(2, crate::gc::OBJ_OFF_SLOTS_HEAP_PTR);
        self.body.local_tee(self.l_tmp_i32_b);
        self.body.local_get(self.l_tmp_i32_a);
        self.body.i32_const(crate::gc::OBJ_OFF_SLOTS_INLINE as i32);
        self.body.i32_add();
        self.body.local_get(self.l_tmp_i32_b);
        self.body.select();
        if let Some((shape_loc, slots_base_loc, set_addr)) = populate_cse {
            self.body.local_tee(slots_base_loc);
            self.body.local_get(self.l_ic_base);
            self.body
                .i32_load(2, ic_off + crate::gc::FAST_IC_OFF_SLOT_KIND);
            self.body.i32_const(3);
            self.body.i32_shl();
            self.body.i32_add();
            if let Some(sa) = set_addr {
                self.body.local_tee(sa);
            }
            self.body.local_get(val_loc);
            self.body.i64_store(3, 0);
            self.body.local_get(self.l_tmp_i32_a);
            self.body.i32_load(2, crate::gc::OBJ_OFF_SHAPE);
            self.body.local_set(shape_loc);
        } else {
            self.body.local_get(self.l_ic_base);
            self.body
                .i32_load(2, ic_off + crate::gc::FAST_IC_OFF_SLOT_KIND);
            self.body.i32_const(3);
            self.body.i32_shl();
            self.body.i32_add();
            self.body.local_get(val_loc);
            self.body.i64_store(3, 0);
        }
        self.body.br(2);
        self.body.end();

        // 4b. Polymorphic own-writable SET helper.
        if !self.is_suspendable() {
            let poly_fn = self.mc.ensure_ic_set_poly();
            let mark_poly = self.save_temps();
            let obj_slot = self.alloc_slot();
            let val_slot = self.alloc_slot();
            self.body.local_get(self.l_faddr);
            self.body.local_get(obj_val);
            self.body.i64_store(3, obj_slot * 8);
            self.body.local_get(self.l_faddr);
            self.body.local_get(val_loc);
            self.body.i64_store(3, val_slot * 8);
            self.body.local_get(P_RT);
            self.body.local_get(self.l_ic_base);
            self.body.i32_const(ic_off as i32);
            self.body.i32_add();
            self.emit_abs_slot(obj_slot);
            self.emit_abs_slot(val_slot);
            self.body.call_defined(poly_fn);
            self.body.i32_eqz();
            self.body.br_if(1);
            self.restore_temps(mark_poly);
        }

        self.body.end();
        self.wasm_depth -= 1;

        // 5. Cold miss path.
        let mark = self.save_temps();
        let obj_slot = self.alloc_slot();
        let val_slot = self.alloc_slot();
        self.body.local_get(self.l_faddr);
        self.body.local_get(obj_val);
        self.body.i64_store(3, obj_slot * 8);
        self.body.local_get(self.l_faddr);
        self.body.local_get(val_loc);
        self.body.i64_store(3, val_slot * 8);
        self.body.local_get(P_RT);
        self.body.i64_const(ic_packed as i64);
        self.emit_abs_slot(obj_slot);
        match sym {
            SymRef::Direct(id) => {
                self.body.i64_const((strict_hi | (id as u64)) as i64);
            }
            SymRef::Portable(idx) => {
                let fs = self.mc.import_fn("js_rt_script_sym", 3, true);
                self.body.local_get(P_RT);
                self.body.i32_const(self.mc.script_id as i32);
                self.body.i32_const(idx as i32);
                self.body.call(fs);
                self.body.i64_extend_i32_u();
                if strict_hi != 0 {
                    self.body.i64_const(strict_hi as i64);
                    self.body.i64_or();
                }
            }
        }
        self.emit_abs_slot(val_slot);
        self.body.call(f);
        self.emit_check_throw();
        self.restore_temps(mark);

        self.body.end(); // $done
        self.wasm_depth -= 1;
    }

    /// Dense-array GET fast path when `idx_val` is already an unboxed signed `i64`.
    pub(super) fn emit_get_elem_fast_int_val(&mut self, obj_val: u32, idx_val: u32, res_loc: u32) {
        let f = self.mc.import_fn("js_rt_get_elem", 4, true);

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
        self.body.local_get(idx_val);
        self.body.local_get(self.l_tmp_i32_a);
        self.body.i32_load(2, crate::gc::OBJ_OFF_ARRAY_LEN);
        self.body.i64_extend_i32_u();
        self.body.i64_lt_u();
        self.body.i32_and();
        self.body.if_void();

        self.emit_dense_array_get_body(idx_val, Some(res_loc), None);

        self.body.end();
        self.body.end();

        let mark = self.save_temps();
        let obj_slot = self.alloc_slot();
        let key_slot = self.alloc_slot();
        let dst_slot = self.alloc_slot();
        self.body.local_get(self.l_faddr);
        self.body.local_get(obj_val);
        self.body.i64_store(3, obj_slot * 8);
        self.body.local_get(self.l_faddr);
        self.body.local_get(idx_val);
        self.body.i64_const(V_INT_BIAS as i64);
        self.body.i64_add();
        self.body.i64_store(3, key_slot * 8);
        self.body.local_get(P_RT);
        self.emit_abs_slot(obj_slot);
        self.emit_abs_slot(key_slot);
        self.emit_abs_slot(dst_slot);
        self.body.call(f);
        self.emit_check_throw();
        self.body.local_get(self.l_faddr);
        self.body.i64_load(3, dst_slot * 8);
        self.body.local_set(res_loc);
        self.restore_temps(mark);

        self.body.end(); // $done
        self.wasm_depth -= 1;
    }

    /// Dense-array SET fast path when `idx_val` is already an unboxed signed `i64`.
    pub(super) fn emit_set_elem_fast_int_val(&mut self, obj_val: u32, idx_val: u32, val_loc: u32) {
        let f = self.mc.import_fn("js_rt_set_elem", 5, true);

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
        self.body.i32_load(2, crate::gc::OBJ_OFF_FLAGS_U32);
        self.body.i32_const(0xFF00_00FFu32 as i32);
        self.body.i32_and();
        self.body.i32_eqz();
        self.body.i32_and();
        self.body.local_get(idx_val);
        self.body.local_get(self.l_tmp_i32_a);
        self.body.i32_load(2, crate::gc::OBJ_OFF_ARRAY_LEN);
        self.body.i64_extend_i32_u();
        self.body.i64_lt_u();
        self.body.i32_and();
        self.body.if_void();

        self.emit_dense_array_set_body(idx_val, val_loc);

        self.body.end();
        self.body.end();

        let mark = self.save_temps();
        let obj_slot = self.alloc_slot();
        let key_slot = self.alloc_slot();
        let val_slot = self.alloc_slot();
        self.body.local_get(self.l_faddr);
        self.body.local_get(obj_val);
        self.body.i64_store(3, obj_slot * 8);
        self.body.local_get(self.l_faddr);
        self.body.local_get(idx_val);
        self.body.i64_const(V_INT_BIAS as i64);
        self.body.i64_add();
        self.body.i64_store(3, key_slot * 8);
        self.body.local_get(self.l_faddr);
        self.body.local_get(val_loc);
        self.body.i64_store(3, val_slot * 8);
        self.body.local_get(P_RT);
        self.emit_abs_slot(obj_slot);
        self.emit_abs_slot(key_slot);
        self.emit_abs_slot(val_slot);
        self.body.i32_const(i32::from(self.is_strict));
        self.body.call(f);
        self.emit_check_throw();
        self.restore_temps(mark);

        self.body.end(); // $done
        self.wasm_depth -= 1;
    }

    /// Evaluates `l_val <op> rhs_f` (`Add|Sub|Mul|Div`) where `rhs_f` is already
    /// an unboxed IEEE-754 `f64`, storing the NaN-boxed result into `res_loc`.
    fn emit_binop_any_f64(&mut self, op: BinOp, l_val: u32, rhs_f: u32, res_loc: u32) {
        self.body.local_get(l_val);
        self.body.i64_const(V_TAG_BASE as i64);
        self.body.i64_lt_u();
        self.body.if_void();
        self.wasm_depth += 1;
        self.body.local_get(l_val);
        self.body.f64_reinterpret_i64();
        self.body.local_get(rhs_f);
        emit_f64_arith_op(&mut self.body, op);
        self.body.i64_reinterpret_f64();
        self.body.local_set(res_loc);
        self.body.else_op();
        self.body.local_get(l_val);
        self.body.i64_const(V_INT_LO as i64);
        self.body.i64_ge_u();
        self.body.if_void();
        self.wasm_depth += 1;
        self.body.local_get(l_val);
        self.body.i64_const(V_INT_BIAS as i64);
        self.body.i64_sub();
        self.body.f64_convert_i64_s();
        self.body.local_get(rhs_f);
        emit_f64_arith_op(&mut self.body, op);
        self.body.i64_reinterpret_f64();
        self.body.local_set(res_loc);
        self.body.else_op();
        let r_boxed = self.alloc_i64_temp();
        self.body.local_get(rhs_f);
        self.body.i64_reinterpret_f64();
        self.body.local_set(r_boxed);
        self.emit_binop_cold_call(binop_code(op), l_val, r_boxed, res_loc);
        self.free_i64_temp(r_boxed);
        self.body.end();
        self.wasm_depth -= 1;
        self.body.end();
        self.wasm_depth -= 1;
    }

    pub(super) fn emit_get_elem_fast_val(&mut self, obj_val: u32, key_val: u32, res_loc: u32) {
        let f = self.mc.import_fn("js_rt_get_elem", 4, true);

        self.body.block_void();
        self.wasm_depth += 1;

        self.body.local_get(key_val);
        self.body.i64_const(V_INT_BIAS as i64);
        self.body.i64_ge_u();
        self.body.local_get(obj_val);
        self.body.i64_const(32);
        self.body.i64_shr_u();
        self.body.i32_wrap_i64();
        self.body.i32_const(TAG_OBJECT as i32);
        self.body.i32_eq();
        self.body.i32_and();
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
        self.body.local_get(key_val);
        self.body.i64_const(V_INT_BIAS as i64);
        self.body.i64_sub();
        self.body.local_tee(self.l_tmp_i64_a);
        self.body.local_get(self.l_tmp_i32_a);
        self.body.i32_load(2, crate::gc::OBJ_OFF_ARRAY_LEN);
        self.body.i64_extend_i32_u();
        self.body.i64_lt_u();
        self.body.i32_and();
        self.body.if_void();

        self.emit_dense_array_get_body(self.l_tmp_i64_a, Some(res_loc), None);

        self.body.end();
        self.body.end();

        // Cold fallback.
        let mark = self.save_temps();
        let obj_slot = self.alloc_slot();
        let key_slot = self.alloc_slot();
        let dst_slot = self.alloc_slot();
        self.body.local_get(self.l_faddr);
        self.body.local_get(obj_val);
        self.body.i64_store(3, obj_slot * 8);
        self.body.local_get(self.l_faddr);
        self.body.local_get(key_val);
        self.body.i64_store(3, key_slot * 8);
        self.body.local_get(P_RT);
        self.emit_abs_slot(obj_slot);
        self.emit_abs_slot(key_slot);
        self.emit_abs_slot(dst_slot);
        self.body.call(f);
        self.emit_check_throw();
        self.body.local_get(self.l_faddr);
        self.body.i64_load(3, dst_slot * 8);
        self.body.local_set(res_loc);
        self.restore_temps(mark);

        self.body.end(); // $done
        self.wasm_depth -= 1;
    }

    pub(super) fn emit_set_elem_fast_val(&mut self, obj_val: u32, key_val: u32, val_loc: u32) {
        let f = self.mc.import_fn("js_rt_set_elem", 5, true);

        self.body.block_void();
        self.wasm_depth += 1;

        self.body.local_get(key_val);
        self.body.i64_const(V_INT_BIAS as i64);
        self.body.i64_ge_u();
        self.body.local_get(obj_val);
        self.body.i64_const(32);
        self.body.i64_shr_u();
        self.body.i32_wrap_i64();
        self.body.i32_const(TAG_OBJECT as i32);
        self.body.i32_eq();
        self.body.i32_and();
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
        self.body.i32_load(2, crate::gc::OBJ_OFF_FLAGS_U32);
        self.body.i32_const(0xFF00_00FFu32 as i32);
        self.body.i32_and();
        self.body.i32_eqz();
        self.body.i32_and();
        self.body.local_get(key_val);
        self.body.i64_const(V_INT_BIAS as i64);
        self.body.i64_sub();
        self.body.local_tee(self.l_tmp_i64_a);
        self.body.local_get(self.l_tmp_i32_a);
        self.body.i32_load(2, crate::gc::OBJ_OFF_ARRAY_LEN);
        self.body.i64_extend_i32_u();
        self.body.i64_lt_u();
        self.body.i32_and();
        self.body.if_void();

        self.emit_dense_array_set_body(self.l_tmp_i64_a, val_loc);

        self.body.end();
        self.body.end();

        // Cold fallback.
        let mark = self.save_temps();
        let obj_slot = self.alloc_slot();
        let key_slot = self.alloc_slot();
        let val_slot = self.alloc_slot();
        self.body.local_get(self.l_faddr);
        self.body.local_get(obj_val);
        self.body.i64_store(3, obj_slot * 8);
        self.body.local_get(self.l_faddr);
        self.body.local_get(key_val);
        self.body.i64_store(3, key_slot * 8);
        self.body.local_get(self.l_faddr);
        self.body.local_get(val_loc);
        self.body.i64_store(3, val_slot * 8);
        self.body.local_get(P_RT);
        self.emit_abs_slot(obj_slot);
        self.emit_abs_slot(key_slot);
        self.emit_abs_slot(val_slot);
        self.body.i32_const(i32::from(self.is_strict));
        self.body.call(f);
        self.emit_check_throw();
        self.restore_temps(mark);

        self.body.end(); // $done
        self.wasm_depth -= 1;
    }

    /// Emits an inline read of a top-level global lexical cell (`Runtime::global_lex_cells`)
    /// into `res_loc`, falling back to `js_rt_global_get` on TDZ (`V_EMPTY`),
    /// undeclared cells, or `vm.runInContext` sandbox swaps (`global_lex_len == 0`).
    pub(super) fn emit_global_lex_get_val(&mut self, sym: SymRef, cell_idx: u32, res_loc: u32) {
        let f = self.mc.import_fn("js_rt_global_get", 3, true);
        let byte_off = cell_idx * crate::gc::GLOBAL_LEX_CELL_STRIDE;

        self.body.block_void();
        self.wasm_depth += 1;

        self.body.i32_const(cell_idx as i32);
        self.body.local_get(P_RT);
        self.body.i32_load(2, crate::gc::RT_OFF_GLOBAL_LEX_LEN);
        self.body.i32_lt_u();
        self.body.if_void();

        self.body.local_get(P_RT);
        self.body.i32_load(2, crate::gc::RT_OFF_GLOBAL_LEX_PTR);
        self.body
            .i64_load(3, byte_off + crate::gc::GLOBAL_LEX_OFF_VAL);
        self.body.local_tee(res_loc);
        self.body.i64_const(V_EMPTY as i64);
        self.body.i64_ne();
        self.body.br_if(1);

        self.body.end();

        let mark = self.save_temps();
        let dst_slot = self.alloc_slot();
        self.emit_ensure_lazy_frame();
        self.body.local_get(P_RT);
        self.emit_sym_ref(sym);
        self.emit_abs_slot(dst_slot);
        self.body.call(f);
        self.emit_check_throw();
        self.body.local_get(self.l_faddr);
        self.body.i64_load(3, dst_slot * 8);
        self.body.local_set(res_loc);
        self.restore_temps(mark);

        self.body.end(); // $done
        self.wasm_depth -= 1;
    }

    /// Emits an inline write of `val_loc` into a mutable top-level global lexical
    /// cell (`flags == GLOBAL_LEX_LET` and `val != V_EMPTY`), falling back to
    /// `js_rt_global_set` on `const` TypeError, TDZ, undeclared cells, or
    /// `vm.runInContext`.
    pub(super) fn emit_global_lex_set_val(&mut self, sym: SymRef, cell_idx: u32, val_loc: u32) {
        let f = self.mc.import_fn("js_rt_global_set", 4, true);
        let byte_off = cell_idx * crate::gc::GLOBAL_LEX_CELL_STRIDE;

        self.body.block_void();
        self.wasm_depth += 1;

        self.body.i32_const(cell_idx as i32);
        self.body.local_get(P_RT);
        self.body.i32_load(2, crate::gc::RT_OFF_GLOBAL_LEX_LEN);
        self.body.i32_lt_u();
        self.body.if_void();

        self.body.local_get(P_RT);
        self.body.i32_load(2, crate::gc::RT_OFF_GLOBAL_LEX_PTR);
        self.body.local_tee(self.l_tmp_i32_a);
        self.body
            .i64_load(3, byte_off + crate::gc::GLOBAL_LEX_OFF_VAL);
        self.body.i64_const(V_EMPTY as i64);
        self.body.i64_ne();
        self.body.local_get(self.l_tmp_i32_a);
        self.body
            .i32_load(2, byte_off + crate::gc::GLOBAL_LEX_OFF_FLAGS);
        self.body.i32_const(crate::gc::GLOBAL_LEX_LET as i32);
        self.body.i32_eq();
        self.body.i32_and();
        self.body.if_void();

        self.body.local_get(self.l_tmp_i32_a);
        self.body.local_get(val_loc);
        self.body
            .i64_store(3, byte_off + crate::gc::GLOBAL_LEX_OFF_VAL);
        self.body.br(2);

        self.body.end();
        self.body.end();

        let mark = self.save_temps();
        let src_slot = self.alloc_slot();
        self.emit_ensure_lazy_frame();
        self.body.local_get(self.l_faddr);
        self.body.local_get(val_loc);
        self.body.i64_store(3, src_slot * 8);
        self.body.local_get(P_RT);
        self.emit_sym_ref(sym);
        self.emit_abs_slot(src_slot);
        self.body.i32_const(i32::from(self.is_strict));
        self.body.call(f);
        self.emit_check_throw();
        self.restore_temps(mark);

        self.body.end(); // $done
        self.wasm_depth -= 1;
    }

    /// Emits the inline element-read body for dense `ARRAY_ELEM_I32` (4-byte,
    /// hole-free) and `ARRAY_ELEM_BOXED`/`ARRAY_ELEM_F64` (8-byte + non-hole
    /// check). Expects `self.l_tmp_i32_a` to hold `obj_ptr`, `idx_local_i64`
    /// to hold a bounds-checked index `< arr.len`, and `$done` at branch depth 2.
    pub(super) fn emit_dense_array_get_body(
        &mut self,
        idx_local_i64: u32,
        dst_loc: Option<u32>,
        dst_slot: Option<u32>,
    ) {
        self.body.local_get(self.l_tmp_i32_a);
        self.body.i32_load8_u(0, crate::gc::OBJ_OFF_ARRAY_ELEM_KIND);
        self.body.i32_const(crate::gc::ARRAY_ELEM_I32 as i32);
        self.body.i32_eq();
        self.body.if_void();
        if dst_slot.is_some() {
            self.body.local_get(self.l_faddr);
        }
        self.body.local_get(self.l_tmp_i32_a);
        self.body.i32_load(2, crate::gc::OBJ_OFF_ARRAY_PTR);
        self.body.local_get(idx_local_i64);
        self.body.i32_wrap_i64();
        self.body.i32_const(2);
        self.body.i32_shl();
        self.body.i32_add();
        self.body.i32_load(2, 0);
        self.body.i64_extend_i32_s();
        self.body.i64_const(V_INT_BIAS as i64);
        self.body.i64_add();
        if let Some(loc) = dst_loc {
            self.body.local_set(loc);
        } else if let Some(slot) = dst_slot {
            self.body.i64_store(3, slot * 8);
        }
        self.body.br(3);
        self.body.else_op();
        self.body.local_get(self.l_tmp_i32_a);
        self.body.i32_load(2, crate::gc::OBJ_OFF_ARRAY_PTR);
        self.body.local_get(idx_local_i64);
        self.body.i32_wrap_i64();
        self.body.i32_const(3);
        self.body.i32_shl();
        self.body.i32_add();
        self.body.i64_load(3, 0);
        if let Some(loc) = dst_loc {
            self.body.local_tee(loc);
            self.body.i64_const(V_EMPTY as i64);
            self.body.i64_ne();
            self.body.br_if(3);
        } else if let Some(slot) = dst_slot {
            self.body.local_tee(self.l_tmp_i64_b);
            self.body.i64_const(V_EMPTY as i64);
            self.body.i64_ne();
            self.body.if_void();
            self.body.local_get(self.l_faddr);
            self.body.local_get(self.l_tmp_i64_b);
            self.body.i64_store(3, slot * 8);
            self.body.br(4);
            self.body.end();
        }
        self.body.end();
    }

    /// Emits the inline element-write body for dense `ARRAY_ELEM_I32`,
    /// `ARRAY_ELEM_BOXED`, and `ARRAY_ELEM_F64`. Falls through to `js_rt_set_elem`
    /// on holes or representation transitions (`I32 -> F64 -> BOXED`).
    /// Expects `self.l_tmp_i32_a` to hold `obj_ptr`, `idx_local_i64` to hold a
    /// bounds-checked index `< arr.len`, `val_loc` to hold the value, and `$done`
    /// at branch depth 2.
    pub(super) fn emit_dense_array_set_body(&mut self, idx_local_i64: u32, val_loc: u32) {
        self.body.local_get(self.l_tmp_i32_a);
        self.body.i32_load8_u(0, crate::gc::OBJ_OFF_ARRAY_ELEM_KIND);
        self.body.i32_const(crate::gc::ARRAY_ELEM_I32 as i32);
        self.body.i32_eq();
        self.body.if_void();
        // `ARRAY_ELEM_I32`: direct 4-byte store iff `val_loc` is exact signed `i32` (no hole check).
        self.body.local_get(val_loc);
        self.body.i64_const(V_I32_LO as i64);
        self.body.i64_sub();
        self.body.i64_const(0x1_0000_0000u64 as i64);
        self.body.i64_lt_u();
        self.body.if_void();
        self.body.local_get(self.l_tmp_i32_a);
        self.body.i32_load(2, crate::gc::OBJ_OFF_ARRAY_PTR);
        self.body.local_get(idx_local_i64);
        self.body.i32_wrap_i64();
        self.body.i32_const(2);
        self.body.i32_shl();
        self.body.i32_add();
        self.body.local_get(val_loc);
        self.body.i32_wrap_i64();
        self.body.i32_store(2, 0);
        self.body.br(4);
        self.body.end();
        self.body.else_op();
        self.body.local_get(self.l_tmp_i32_a);
        self.body.i32_load8_u(0, crate::gc::OBJ_OFF_ARRAY_ELEM_KIND);
        self.body.i32_eqz(); // ARRAY_ELEM_BOXED == 0
        self.body.if_void();
        self.body.local_get(self.l_tmp_i32_a);
        self.body.i32_load(2, crate::gc::OBJ_OFF_ARRAY_PTR);
        self.body.local_get(idx_local_i64);
        self.body.i32_wrap_i64();
        self.body.i32_const(3);
        self.body.i32_shl();
        self.body.i32_add();
        self.body.local_tee(self.l_tmp_i32_b);
        self.body.i64_load(3, 0);
        self.body.i64_const(V_EMPTY as i64);
        self.body.i64_ne();
        self.body.if_void();
        self.body.local_get(self.l_tmp_i32_b);
        self.body.local_get(val_loc);
        self.body.i64_store(3, 0);
        self.body.br(5);
        self.body.end();
        self.body.else_op();
        // `ARRAY_ELEM_F64`: direct 8-byte store for raw `f64` or converted `Int50` (no hole check).
        self.body.local_get(val_loc);
        self.body.i64_const(V_TAG_BASE as i64);
        self.body.i64_lt_u();
        self.body.if_void();
        self.body.local_get(self.l_tmp_i32_a);
        self.body.i32_load(2, crate::gc::OBJ_OFF_ARRAY_PTR);
        self.body.local_get(idx_local_i64);
        self.body.i32_wrap_i64();
        self.body.i32_const(3);
        self.body.i32_shl();
        self.body.i32_add();
        self.body.local_get(val_loc);
        self.body.i64_store(3, 0);
        self.body.br(5);
        self.body.else_op();
        self.body.local_get(val_loc);
        self.body.i64_const(V_INT_LO as i64);
        self.body.i64_ge_u();
        self.body.if_void();
        self.body.local_get(self.l_tmp_i32_a);
        self.body.i32_load(2, crate::gc::OBJ_OFF_ARRAY_PTR);
        self.body.local_get(idx_local_i64);
        self.body.i32_wrap_i64();
        self.body.i32_const(3);
        self.body.i32_shl();
        self.body.i32_add();
        self.body.local_get(val_loc);
        self.body.i64_const(V_INT_BIAS as i64);
        self.body.i64_sub();
        self.body.f64_convert_i64_s();
        self.body.f64_store(3, 0);
        self.body.br(6);
        self.body.end();
        self.body.end();
        self.body.end();
        self.body.end();
    }

    /// Evaluates a fast binary operation directly on WASM `i64` locals `l_val`
    /// and `r_val`, storing the NaN-boxed result into `res_loc`. Includes a
    /// dedicated branch-free `both_f64` fast path ahead of mixed `Int50`/`f64`.
    pub(super) fn emit_binop_val(&mut self, op: BinOp, l_val: u32, r_val: u32, res_loc: u32) {
        let code = binop_code(op);
        let fast_arith = matches!(op, BinOp::Add | BinOp::Sub | BinOp::Mul | BinOp::Div);
        let fast_cmp = is_fast_cmp(op);

        // ---- Fast path 1: Both operands are Int50: `(l & r) >=u V_INT_LO` ----
        self.body.local_get(l_val);
        self.body.local_get(r_val);
        self.body.i64_and();
        self.body.i64_const(V_INT_LO as i64);
        self.body.i64_ge_u();
        self.body.if_void();
        self.wasm_depth += 1;

        match op {
            BinOp::Add => {
                self.body.local_get(l_val);
                self.body.local_get(r_val);
                self.body.i64_add();
                self.body.i64_const(0xFFFA_0000_0000_0000u64 as i64);
                self.body.i64_sub();
                self.body.i64_const(0x0004_0000_0000_0000u64 as i64);
                self.body.i64_lt_u();
                self.body.if_void();
                self.body.local_get(l_val);
                self.body.local_get(r_val);
                self.body.i64_add();
                self.body.i64_const(0x0002_0000_0000_0000u64 as i64);
                self.body.i64_add();
                self.body.local_set(res_loc);
                self.body.else_op();
                self.body.local_get(l_val);
                self.body.i64_const(V_INT_BIAS as i64);
                self.body.i64_sub();
                self.body.f64_convert_i64_s();
                self.body.local_get(r_val);
                self.body.i64_const(V_INT_BIAS as i64);
                self.body.i64_sub();
                self.body.f64_convert_i64_s();
                self.body.f64_add();
                self.body.i64_reinterpret_f64();
                self.body.local_set(res_loc);
                self.body.end();
            }
            BinOp::Sub => {
                self.body.local_get(l_val);
                self.body.local_get(r_val);
                self.body.i64_sub();
                self.body.i64_const(0x0002_0000_0000_0000u64 as i64);
                self.body.i64_add();
                self.body.i64_const(0x0004_0000_0000_0000u64 as i64);
                self.body.i64_lt_u();
                self.body.if_void();
                self.body.local_get(l_val);
                self.body.local_get(r_val);
                self.body.i64_sub();
                self.body.i64_const(V_INT_BIAS as i64);
                self.body.i64_add();
                self.body.local_set(res_loc);
                self.body.else_op();
                self.body.local_get(l_val);
                self.body.i64_const(V_INT_BIAS as i64);
                self.body.i64_sub();
                self.body.f64_convert_i64_s();
                self.body.local_get(r_val);
                self.body.i64_const(V_INT_BIAS as i64);
                self.body.i64_sub();
                self.body.f64_convert_i64_s();
                self.body.f64_sub();
                self.body.i64_reinterpret_f64();
                self.body.local_set(res_loc);
                self.body.end();
            }
            BinOp::Mul => {
                self.body.local_get(l_val);
                self.body.i64_const(V_INT_BIAS as i64);
                self.body.i64_sub();
                self.body.local_tee(self.l_tmp_i64_a);
                self.body.i64_const(1i64 << 24);
                self.body.i64_add();
                self.body.i64_const(1i64 << 25);
                self.body.i64_lt_u();
                self.body.local_get(r_val);
                self.body.i64_const(V_INT_BIAS as i64);
                self.body.i64_sub();
                self.body.local_tee(self.l_tmp_i64_b);
                self.body.i64_const(1i64 << 24);
                self.body.i64_add();
                self.body.i64_const(1i64 << 25);
                self.body.i64_lt_u();
                self.body.i32_and();
                self.body.if_void();
                self.body.local_get(self.l_tmp_i64_a);
                self.body.local_get(self.l_tmp_i64_b);
                self.body.i64_mul();
                self.body.i64_const(0);
                self.body.i64_eq();
                self.body.local_get(self.l_tmp_i64_a);
                self.body.local_get(self.l_tmp_i64_b);
                self.body.i64_or();
                self.body.i64_const(0x8000_0000_0000_0000u64 as i64);
                self.body.i64_ge_u();
                self.body.i32_and();
                self.body.if_void();
                self.body.i64_const(0x8000_0000_0000_0000u64 as i64);
                self.body.local_set(res_loc);
                self.body.else_op();
                self.body.local_get(self.l_tmp_i64_a);
                self.body.local_get(self.l_tmp_i64_b);
                self.body.i64_mul();
                self.body.i64_const(V_INT_BIAS as i64);
                self.body.i64_add();
                self.body.local_set(res_loc);
                self.body.end();
                self.body.else_op();
                self.body.local_get(self.l_tmp_i64_a);
                self.body.f64_convert_i64_s();
                self.body.local_get(self.l_tmp_i64_b);
                self.body.f64_convert_i64_s();
                self.body.f64_mul();
                self.body.i64_reinterpret_f64();
                self.body.local_set(res_loc);
                self.body.end();
            }
            BinOp::Div => {
                self.body.local_get(l_val);
                self.body.i64_const(V_INT_BIAS as i64);
                self.body.i64_sub();
                self.body.f64_convert_i64_s();
                self.body.local_get(r_val);
                self.body.i64_const(V_INT_BIAS as i64);
                self.body.i64_sub();
                self.body.f64_convert_i64_s();
                self.body.f64_div();
                self.body.i64_reinterpret_f64();
                self.body.local_set(res_loc);
            }
            BinOp::Mod => {
                self.body.local_get(r_val);
                self.body.i64_const(V_INT_BIAS as i64);
                self.body.i64_sub();
                self.body.local_tee(self.l_tmp_i64_b);
                self.body.i64_const(0);
                self.body.i64_ne();
                self.body.if_void();
                self.body.local_get(l_val);
                self.body.i64_const(V_INT_BIAS as i64);
                self.body.i64_sub();
                self.body.local_tee(self.l_tmp_i64_a);
                self.body.local_get(self.l_tmp_i64_b);
                self.body.i64_rem_s();
                self.body.local_tee(self.l_tmp_i64_b);
                self.body.i64_const(0);
                self.body.i64_eq();
                self.body.local_get(self.l_tmp_i64_a);
                self.body.i64_const(0x8000_0000_0000_0000u64 as i64);
                self.body.i64_ge_u();
                self.body.i32_and();
                self.body.if_void();
                self.body.i64_const(0x8000_0000_0000_0000u64 as i64);
                self.body.local_set(res_loc);
                self.body.else_op();
                self.body.local_get(self.l_tmp_i64_b);
                self.body.i64_const(V_INT_BIAS as i64);
                self.body.i64_add();
                self.body.local_set(res_loc);
                self.body.end();
                self.body.else_op();
                self.body.i64_const(f64::NAN.to_bits() as i64);
                self.body.local_set(res_loc);
                self.body.end();
            }
            BinOp::Lt
            | BinOp::Le
            | BinOp::Gt
            | BinOp::Ge
            | BinOp::StrictEq
            | BinOp::StrictNeq
            | BinOp::Eq
            | BinOp::Neq => {
                self.body.local_get(l_val);
                self.body.local_get(r_val);
                emit_int50_cmp_op(&mut self.body, op);
                self.body.i64_extend_i32_u();
                self.body.i64_const(V_BOOL_FALSE as i64);
                self.body.i64_or();
                self.body.local_set(res_loc);
            }
            BinOp::BitAnd
            | BinOp::BitOr
            | BinOp::BitXor
            | BinOp::Shl
            | BinOp::Shr
            | BinOp::UShr => {
                self.body.local_get(l_val);
                self.body.i32_wrap_i64();
                self.body.local_get(r_val);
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
                if op == BinOp::UShr {
                    self.body.i64_extend_i32_u();
                    self.body.i64_const(V_INT_BIAS as i64);
                    self.body.i64_or();
                } else {
                    self.body.i64_extend_i32_s();
                    self.body.i64_const(V_INT_BIAS as i64);
                    self.body.i64_add();
                }
                self.body.local_set(res_loc);
            }
            _ => unreachable!(),
        }

        self.body.else_op();

        if fast_arith || fast_cmp {
            // ---- Fast path 2: Both operands are f64: `(l | r) <u V_TAG_BASE` ----
            self.body.local_get(l_val);
            self.body.local_get(r_val);
            self.body.i64_or();
            self.body.i64_const(V_TAG_BASE as i64);
            self.body.i64_lt_u();
            self.body.if_void();
            self.wasm_depth += 1;

            self.body.local_get(l_val);
            self.body.f64_reinterpret_i64();
            self.body.local_get(r_val);
            self.body.f64_reinterpret_i64();
            if fast_arith {
                emit_f64_arith_op(&mut self.body, op);
                self.body.i64_reinterpret_f64();
            } else {
                emit_f64_cmp_op(&mut self.body, op);
                self.body.i64_extend_i32_u();
                self.body.i64_const(V_BOOL_FALSE as i64);
                self.body.i64_or();
            }
            self.body.local_set(res_loc);

            self.body.else_op();

            // ---- Fast path 3: Mixed Int50 / f64 ----
            const NON_NUM_SPAN: u64 = V_INT_LO - V_TAG_BASE;
            self.body.local_get(l_val);
            self.body.i64_const(V_TAG_BASE as i64);
            self.body.i64_sub();
            self.body.i64_const(NON_NUM_SPAN as i64);
            self.body.i64_ge_u();
            self.body.local_get(r_val);
            self.body.i64_const(V_TAG_BASE as i64);
            self.body.i64_sub();
            self.body.i64_const(NON_NUM_SPAN as i64);
            self.body.i64_ge_u();
            self.body.i32_and();
            self.body.if_void();
            self.wasm_depth += 1;

            emit_num_to_f64(&mut self.body, l_val);
            emit_num_to_f64(&mut self.body, r_val);
            if fast_arith {
                emit_f64_arith_op(&mut self.body, op);
                self.body.i64_reinterpret_f64();
            } else {
                emit_f64_cmp_op(&mut self.body, op);
                self.body.i64_extend_i32_u();
                self.body.i64_const(V_BOOL_FALSE as i64);
                self.body.i64_or();
            }
            self.body.local_set(res_loc);

            self.body.else_op();
            self.emit_binop_cold_call(code, l_val, r_val, res_loc);
            self.body.end();
            self.wasm_depth -= 1;

            self.body.end();
            self.wasm_depth -= 1;
        } else {
            self.emit_binop_cold_call(code, l_val, r_val, res_loc);
        }

        self.body.end();
        self.wasm_depth -= 1;
    }

    fn emit_binop_cold_call(&mut self, code: u32, l_val: u32, r_val: u32, res_loc: u32) {
        let mark = self.save_temps();
        let l_slot = self.alloc_slot();
        let r_slot = self.alloc_slot();
        let d_slot = self.alloc_slot();
        self.body.local_get(self.l_faddr);
        self.body.local_get(l_val);
        self.body.i64_store(3, l_slot * 8);
        self.body.local_get(self.l_faddr);
        self.body.local_get(r_val);
        self.body.i64_store(3, r_slot * 8);
        let f = self.mc.import_fn("js_rt_binop", 5, true);
        self.body.local_get(P_RT);
        self.body.i32_const(code as i32);
        self.emit_abs_slot(l_slot);
        self.emit_abs_slot(r_slot);
        self.emit_abs_slot(d_slot);
        self.body.call(f);
        self.emit_check_throw();
        self.body.local_get(self.l_faddr);
        self.body.i64_load(3, d_slot * 8);
        self.body.local_set(res_loc);
        self.restore_temps(mark);
    }

    /// Compares two WASM `i64` NaN-boxed operands directly and pushes `i32` (`0` or `1`).
    fn emit_cmp_i32_val(&mut self, op: BinOp, l_val: u32, r_val: u32) {
        let code = binop_code(op);

        // Fast path 1: both Int50: `(l & r) >=u V_INT_LO`
        self.body.local_get(l_val);
        self.body.local_get(r_val);
        self.body.i64_and();
        self.body.i64_const(V_INT_LO as i64);
        self.body.i64_ge_u();
        self.body.if_i32();
        self.wasm_depth += 1;
        self.body.local_get(l_val);
        self.body.local_get(r_val);
        emit_int50_cmp_op(&mut self.body, op);
        self.body.else_op();

        // Fast path 2: both f64
        self.body.local_get(l_val);
        self.body.i64_const(V_TAG_BASE as i64);
        self.body.i64_lt_u();
        self.body.local_get(r_val);
        self.body.i64_const(V_TAG_BASE as i64);
        self.body.i64_lt_u();
        self.body.i32_and();
        self.body.if_i32();
        self.wasm_depth += 1;
        self.body.local_get(l_val);
        self.body.f64_reinterpret_i64();
        self.body.local_get(r_val);
        self.body.f64_reinterpret_i64();
        emit_f64_cmp_op(&mut self.body, op);
        self.body.else_op();

        // Fast path 3: mixed Int50 / f64
        const NON_NUM_SPAN: u64 = V_INT_LO - V_TAG_BASE;
        self.body.local_get(l_val);
        self.body.i64_const(V_TAG_BASE as i64);
        self.body.i64_sub();
        self.body.i64_const(NON_NUM_SPAN as i64);
        self.body.i64_ge_u();
        self.body.local_get(r_val);
        self.body.i64_const(V_TAG_BASE as i64);
        self.body.i64_sub();
        self.body.i64_const(NON_NUM_SPAN as i64);
        self.body.i64_ge_u();
        self.body.i32_and();
        self.body.if_i32();
        self.wasm_depth += 1;
        emit_num_to_f64(&mut self.body, l_val);
        emit_num_to_f64(&mut self.body, r_val);
        emit_f64_cmp_op(&mut self.body, op);
        self.body.else_op();

        // Cold fallback: call `js_rt_binop` and test `== V_BOOL_TRUE`.
        let mark = self.save_temps();
        let l_slot = self.alloc_slot();
        let r_slot = self.alloc_slot();
        let d_slot = self.alloc_slot();
        self.body.local_get(self.l_faddr);
        self.body.local_get(l_val);
        self.body.i64_store(3, l_slot * 8);
        self.body.local_get(self.l_faddr);
        self.body.local_get(r_val);
        self.body.i64_store(3, r_slot * 8);
        let f = self.mc.import_fn("js_rt_binop", 5, true);
        self.body.local_get(P_RT);
        self.body.i32_const(code as i32);
        self.emit_abs_slot(l_slot);
        self.emit_abs_slot(r_slot);
        self.emit_abs_slot(d_slot);
        self.body.call(f);
        self.emit_check_throw();
        self.body.local_get(self.l_faddr);
        self.body.i64_load(3, d_slot * 8);
        self.body.i64_const(V_BOOL_TRUE as i64);
        self.body.i64_eq();
        self.restore_temps(mark);

        self.body.end();
        self.wasm_depth -= 1;
        self.body.end();
        self.wasm_depth -= 1;
        self.body.end();
        self.wasm_depth -= 1;
    }
}

#[inline]
pub(super) fn is_fast_cmp(op: BinOp) -> bool {
    matches!(
        op,
        BinOp::Lt
            | BinOp::Le
            | BinOp::Gt
            | BinOp::Ge
            | BinOp::StrictEq
            | BinOp::StrictNeq
            | BinOp::Eq
            | BinOp::Neq
    )
}

#[inline]
pub(super) fn is_fast_binop(op: BinOp) -> bool {
    matches!(
        op,
        BinOp::Add
            | BinOp::Sub
            | BinOp::Mul
            | BinOp::Div
            | BinOp::Mod
            | BinOp::BitAnd
            | BinOp::BitOr
            | BinOp::BitXor
            | BinOp::Shl
            | BinOp::Shr
            | BinOp::UShr
    ) || is_fast_cmp(op)
}

#[inline]
fn compound_fast_binop(op: AssignOp) -> Option<BinOp> {
    match op {
        AssignOp::Add => Some(BinOp::Add),
        AssignOp::Sub => Some(BinOp::Sub),
        AssignOp::Mul => Some(BinOp::Mul),
        AssignOp::Div => Some(BinOp::Div),
        AssignOp::Mod => Some(BinOp::Mod),
        AssignOp::BitAnd => Some(BinOp::BitAnd),
        AssignOp::BitOr => Some(BinOp::BitOr),
        AssignOp::BitXor => Some(BinOp::BitXor),
        AssignOp::Shl => Some(BinOp::Shl),
        AssignOp::Shr => Some(BinOp::Shr),
        AssignOp::UShr => Some(BinOp::UShr),
        _ => None,
    }
}

#[inline]
fn emit_i64_s_cmp_op(body: &mut crate::wasm_emit::FuncBody, op: BinOp) {
    match op {
        BinOp::Lt => body.i64_lt_s(),
        BinOp::Le => body.i64_le_s(),
        BinOp::Gt => body.i64_gt_s(),
        BinOp::Ge => body.i64_ge_s(),
        BinOp::StrictEq | BinOp::Eq => body.i64_eq(),
        BinOp::StrictNeq | BinOp::Neq => body.i64_ne(),
        _ => unreachable!(),
    }
}

#[inline]
fn emit_int50_cmp_op(body: &mut crate::wasm_emit::FuncBody, op: BinOp) {
    match op {
        BinOp::Lt => body.i64_lt_u(),
        BinOp::Le => body.i64_le_u(),
        BinOp::Gt => body.i64_gt_u(),
        BinOp::Ge => body.i64_ge_u(),
        BinOp::StrictEq | BinOp::Eq => body.i64_eq(),
        BinOp::StrictNeq | BinOp::Neq => body.i64_ne(),
        _ => unreachable!(),
    }
}

#[inline]
fn emit_f64_arith_op(body: &mut crate::wasm_emit::FuncBody, op: BinOp) {
    match op {
        BinOp::Add => body.f64_add(),
        BinOp::Sub => body.f64_sub(),
        BinOp::Mul => body.f64_mul(),
        BinOp::Div => body.f64_div(),
        _ => unreachable!(),
    }
}

#[inline]
fn emit_f64_cmp_op(body: &mut crate::wasm_emit::FuncBody, op: BinOp) {
    match op {
        BinOp::Lt => body.f64_lt(),
        BinOp::Le => body.f64_le(),
        BinOp::Gt => body.f64_gt(),
        BinOp::Ge => body.f64_ge(),
        BinOp::StrictEq | BinOp::Eq => body.f64_eq(),
        BinOp::StrictNeq | BinOp::Neq => body.f64_ne(),
        _ => unreachable!(),
    }
}

#[inline]
fn emit_num_to_f64(body: &mut crate::wasm_emit::FuncBody, val_loc: u32) {
    body.local_get(val_loc);
    body.i64_const(V_INT_LO as i64);
    body.i64_ge_u();
    body.if_f64();
    body.local_get(val_loc);
    body.i64_const(V_INT_BIAS as i64);
    body.i64_sub();
    body.f64_convert_i64_s();
    body.else_op();
    body.local_get(val_loc);
    body.f64_reinterpret_i64();
    body.end();
}
