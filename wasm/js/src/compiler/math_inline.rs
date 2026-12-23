//! Inline WebAssembly fast paths for intrinsic `Math` operations
//! (`sqrt`, `abs`, `floor`, `ceil`, `trunc`, `clz32`, `fround`, `imul`,
//! `min`, `max`), aliased `Math.imul` calls, inline `f64 -> i32` bitwise
//! operations, and inline `~x` / `+x` unary operators.

use crate::abi::{
    MATH_BINOP_IMUL, MATH_BINOP_MIN, MATH_UNOP_ABS, MATH_UNOP_CEIL, MATH_UNOP_CLZ32,
    MATH_UNOP_FLOOR, MATH_UNOP_FROUND, MATH_UNOP_SQRT, MATH_UNOP_TRUNC, UNOP_BIT_NOT, UNOP_POS,
};
use crate::ast::{BinOp, Expr, MemberProp, UnaryOp};
use crate::error::CompileResult;
use crate::value::{TAG_OBJECT, V_INT_BIAS, V_INT_LO, V_TAG_BASE};
use crate::wasm_emit::{FuncBody, FuncSig, WasmType};

use super::fast_ops::emit_num_to_f64;
use super::ir::{IrArena, IrId, ValRepr, binop_code};
use super::{FuncCompiler, ModuleCompiler, P_RT};

/// Upper bound (`2^52`) of the exact fast `f64 -> ToInt32` conversion range.
/// Every finite `f64` in `[-2^52, 2^52)` truncates losslessly via `i64.trunc_f64_s`
/// without trapping and wraps modulo `2^32` identically to ECMA-262 `ToInt32`.
const FAST_TO_I32_LIMIT: f64 = 4_503_599_627_370_496.0;

impl<'a> ModuleCompiler<'a> {
    /// Reserves (once per module) `$__num_to_i32(v: i64) -> i64`, which
    /// returns `0..=0xFFFF_FFFF` (zero-extended `ToInt32(v)`) for any `Int50`
    /// or finite `f64` in `[-2^52, 2^52)`, or `-1` to signal cold fallback.
    pub(super) fn ensure_num_to_i32(&mut self) -> usize {
        if let Some(idx) = self.num_to_i32_fn {
            return idx;
        }
        let ty = self.wasm.intern_type(FuncSig {
            params: vec![WasmType::I64],
            results: vec![WasmType::I64],
        });
        let idx = self.wasm.reserve_defined_func(String::new(), ty);
        self.num_to_i32_fn = Some(idx);
        idx
    }

    /// Finalizes the per-module `$__num_to_i32` helper if reserved.
    pub(super) fn finish_math_helpers(&mut self) {
        if let Some(def_idx) = self.num_to_i32_fn {
            let body = self.build_num_to_i32_body();
            self.wasm.set_defined_func_body(def_idx, body);
        }
    }

    fn build_num_to_i32_body(&self) -> FuncBody {
        let mut b = FuncBody::new();
        let l_f64 = b.add_local(1, WasmType::F64);

        // Int50: low 32 bits already equal exact ECMA-262 ToInt32.
        b.local_get(0);
        b.i64_const(V_INT_LO as i64);
        b.i64_ge_u();
        b.if_void();
        b.local_get(0);
        b.i64_const(0xFFFF_FFFFu64 as i64);
        b.i64_and();
        b.return_op();
        b.end();

        // Finite f64 in [-2^52, 2^52): safe `i64.trunc_f64_s` + low 32 bits.
        b.local_get(0);
        b.i64_const(V_TAG_BASE as i64);
        b.i64_lt_u();
        b.if_void();
        b.local_get(0);
        b.f64_reinterpret_i64();
        b.local_tee(l_f64);
        b.f64_const(-FAST_TO_I32_LIMIT);
        b.f64_ge();
        b.local_get(l_f64);
        b.f64_const(FAST_TO_I32_LIMIT);
        b.f64_lt();
        b.i32_and();
        b.if_void();
        b.local_get(l_f64);
        b.i64_trunc_f64_s();
        b.i64_const(0xFFFF_FFFFu64 as i64);
        b.i64_and();
        b.return_op();
        b.end();
        b.end();

        b.i64_const(-1);
        b
    }
}

impl<'a, 'b> FuncCompiler<'a, 'b> {
    /// Emits a callee-identity-guarded inline `Math.imul(a, b)` fast path for
    /// 2-argument dynamic calls (handling aliases such as `var w = Math.imul; w(a, b)`).
    /// Expects `$done` to be at branch depth `done_depth - 1` before this call.
    pub(super) fn emit_aliased_math_imul_branch(
        &mut self,
        callee_loc: u32,
        a_loc: u32,
        b_loc: u32,
        res_loc: Option<u32>,
        done_depth: u32,
    ) {
        let num_to_i32 = self.mc.ensure_num_to_i32();
        self.body.local_get(callee_loc);
        self.body.local_get(P_RT);
        self.body.i32_load(2, crate::gc::RT_OFF_FAST_MATH_IMUL_FN);
        self.body.i64_extend_i32_u();
        self.body.i64_const(((TAG_OBJECT as u64) << 32) as i64);
        self.body.i64_or();
        self.body.i64_eq();
        self.body.if_void();

        // Fast path 1: both Int50 (`(a & b) >=u V_INT_LO`).
        self.body.local_get(a_loc);
        self.body.local_get(b_loc);
        self.body.i64_and();
        self.body.i64_const(V_INT_LO as i64);
        self.body.i64_ge_u();
        self.body.if_void();
        if let Some(dst) = res_loc {
            self.body.local_get(a_loc);
            self.body.i32_wrap_i64();
            self.body.local_get(b_loc);
            self.body.i32_wrap_i64();
            self.body.i32_mul();
            self.body.i64_extend_i32_s();
            self.body.i64_const(V_INT_BIAS as i64);
            self.body.i64_add();
            self.body.local_set(dst);
        }
        self.body.br(done_depth + 1);
        self.body.else_op();

        // Fast path 2: mixed Int50 / in-range f64 via `$__num_to_i32`.
        self.body.local_get(a_loc);
        self.body.call_defined(num_to_i32);
        self.body.local_tee(self.l_tmp_i64_a);
        self.body.local_get(b_loc);
        self.body.call_defined(num_to_i32);
        self.body.local_tee(self.l_tmp_i64_b);
        self.body.i64_or();
        self.body.i64_const(0);
        self.body.i64_ge_s();
        self.body.if_void();
        if let Some(dst) = res_loc {
            self.body.local_get(self.l_tmp_i64_a);
            self.body.i32_wrap_i64();
            self.body.local_get(self.l_tmp_i64_b);
            self.body.i32_wrap_i64();
            self.body.i32_mul();
            self.body.i64_extend_i32_s();
            self.body.i64_const(V_INT_BIAS as i64);
            self.body.i64_add();
            self.body.local_set(dst);
        }
        self.body.br(done_depth + 2);
        self.body.end();

        self.body.end();
        self.body.end();
    }

    /// Handles mixed `Int50`/`f64` operands for bitwise operators (`&`, `|`, `^`,
    /// `<<`, `>>`, `>>>`) inline via `$__num_to_i32`, falling back to `js_rt_binop`
    /// only for non-numeric or out-of-range values.
    pub(super) fn emit_bitwise_num_fallback(
        &mut self,
        op: BinOp,
        l_val: u32,
        r_val: u32,
        res_loc: u32,
        cold_slots: Option<(u32, u32, u32)>,
    ) {
        let code = binop_code(op);
        if cold_slots.is_some() || self.is_suspendable() {
            self.emit_binop_cold_call(code, l_val, r_val, Some(res_loc), cold_slots);
            return;
        }
        let num_to_i32 = self.mc.ensure_num_to_i32();
        self.body.local_get(l_val);
        self.body.call_defined(num_to_i32);
        self.body.local_tee(self.l_tmp_i64_a);
        self.body.local_get(r_val);
        self.body.call_defined(num_to_i32);
        self.body.local_tee(self.l_tmp_i64_b);
        self.body.i64_or();
        self.body.i64_const(0);
        self.body.i64_ge_s();
        self.body.if_void();
        self.wasm_depth += 1;
        self.body.local_get(self.l_tmp_i64_a);
        self.body.i32_wrap_i64();
        self.body.local_get(self.l_tmp_i64_b);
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
        self.body.else_op();
        self.emit_binop_cold_call(code, l_val, r_val, Some(res_loc), None);
        self.body.end();
        self.wasm_depth -= 1;
    }

    /// Emits inline fast paths for unary `~x` (`BitNot`) and `+x` (`Pos`) in
    /// non-suspendable functions, falling back to `js_rt_unary` on non-numbers.
    pub(super) fn emit_ir_bitnot_or_pos(
        &mut self,
        arena: &IrArena<'_>,
        op: UnaryOp,
        arg: IrId,
        want: ValRepr,
    ) -> CompileResult<()> {
        let arg_val = self.alloc_i64_temp();
        let res_loc = self.alloc_i64_temp();
        self.emit_ir(arena, arg, ValRepr::JsVal)?;
        self.body.local_set(arg_val);

        if op == UnaryOp::Pos {
            // `+x` is a no-op when `x` is already an `Int50` or `f64` Number.
            const NON_NUM_SPAN: u64 = V_INT_LO - V_TAG_BASE;
            self.body.local_get(arg_val);
            self.body.i64_const(V_TAG_BASE as i64);
            self.body.i64_sub();
            self.body.i64_const(NON_NUM_SPAN as i64);
            self.body.i64_ge_u();
            self.body.if_void();
            self.wasm_depth += 1;
            self.body.local_get(arg_val);
            self.body.local_set(res_loc);
            self.body.else_op();
            self.emit_unary_cold(UNOP_POS, arg_val, res_loc);
            self.body.end();
            self.wasm_depth -= 1;
        } else {
            // `~x`: fast Int50 XOR -1, else `$__num_to_i32`, else `js_rt_unary`.
            let num_to_i32 = self.mc.ensure_num_to_i32();
            self.body.local_get(arg_val);
            self.body.i64_const(V_INT_LO as i64);
            self.body.i64_ge_u();
            self.body.if_void();
            self.wasm_depth += 1;
            self.body.local_get(arg_val);
            self.body.i32_wrap_i64();
            self.body.i32_const(-1);
            self.body.i32_xor();
            self.body.i64_extend_i32_s();
            self.body.i64_const(V_INT_BIAS as i64);
            self.body.i64_add();
            self.body.local_set(res_loc);
            self.body.else_op();
            self.body.local_get(arg_val);
            self.body.call_defined(num_to_i32);
            self.body.local_tee(self.l_tmp_i64_a);
            self.body.i64_const(0);
            self.body.i64_ge_s();
            self.body.if_void();
            self.wasm_depth += 1;
            self.body.local_get(self.l_tmp_i64_a);
            self.body.i32_wrap_i64();
            self.body.i32_const(-1);
            self.body.i32_xor();
            self.body.i64_extend_i32_s();
            self.body.i64_const(V_INT_BIAS as i64);
            self.body.i64_add();
            self.body.local_set(res_loc);
            self.body.else_op();
            self.emit_unary_cold(UNOP_BIT_NOT, arg_val, res_loc);
            self.body.end();
            self.wasm_depth -= 1;
            self.body.end();
            self.wasm_depth -= 1;
        }

        self.emit_deliver_local(res_loc, want);
        self.free_i64_temp(res_loc);
        self.free_i64_temp(arg_val);
        Ok(())
    }

    fn emit_unary_cold(&mut self, code: u32, arg_val: u32, res_loc: u32) {
        let mark = self.save_temps();
        let src_slot = self.alloc_slot();
        let dst_slot = self.alloc_slot();
        self.body.local_get(self.l_faddr);
        self.body.local_get(arg_val);
        self.body.i64_store(3, src_slot * 8);
        let f = self.mc.import_rt(crate::rt_abi::RtFn::Unary);
        self.body.local_get(P_RT);
        self.body.i32_const(code as i32);
        self.emit_abs_slot(src_slot);
        self.emit_abs_slot(dst_slot);
        self.body.call(f);
        self.emit_check_throw();
        self.body.local_get(self.l_faddr);
        self.body.i64_load(3, dst_slot * 8);
        self.body.local_set(res_loc);
        self.restore_temps(mark);
    }

    /// Emits guarded inline `Math.{sqrt,abs,floor,ceil,trunc,clz32,fround}(arg)`.
    pub(super) fn emit_ir_math_unary(
        &mut self,
        arena: &IrArena<'_>,
        math_op: u32,
        obj_ast: &Expr,
        prop: &MemberProp,
        arg: IrId,
        want: ValRepr,
    ) -> CompileResult<()> {
        let mark_outer = self.save_temps();
        let fast_ok = self.alloc_i32_temp();
        let this_slot = self.alloc_raw_slot();
        let callee_slot = self.alloc_raw_slot();

        // Snapshot `fast_math_valid` and resolve `Math.<op>` BEFORE evaluating `arg`.
        self.body.local_get(P_RT);
        self.body.i32_load(2, crate::gc::RT_OFF_FAST_MATH_VALID);
        self.body.local_tee(fast_ok);
        self.body.i32_eqz();
        self.body.if_void();
        self.wasm_depth += 1;
        self.emit_ensure_lazy_frame();
        self.compile_expr(obj_ast, this_slot)?;
        self.emit_member_get(this_slot, prop, callee_slot)?;
        self.body.end();
        self.wasm_depth -= 1;

        if math_op != MATH_UNOP_CLZ32
            && want == ValRepr::Float64
            && arena.get(arg).flags.is_definitely_number()
        {
            let arg_f = self.alloc_f64_temp();
            let res_f = self.alloc_f64_temp();
            self.emit_ir(arena, arg, ValRepr::Float64)?;
            self.body.local_set(arg_f);

            self.body.local_get(fast_ok);
            self.body.if_void();
            self.wasm_depth += 1;
            self.body.local_get(arg_f);
            emit_math_unary_f64_op(&mut self.body, math_op);
            self.body.local_set(res_f);
            self.body.else_op();
            let mark_slow = self.save_temps();
            let arg_slot = self.alloc_slot();
            let d_slot = self.alloc_slot();
            self.body.local_get(self.l_faddr);
            self.body.local_get(arg_f);
            self.body.i64_reinterpret_f64();
            self.body.i64_store(3, arg_slot * 8);
            self.emit_call_helper(
                crate::rt_abi::RtFn::Call,
                callee_slot,
                this_slot,
                arg_slot,
                1,
                d_slot,
            );
            self.emit_check_throw();
            self.body.local_get(self.l_faddr);
            self.body.i64_load(3, d_slot * 8);
            self.emit_any_i64_to_f64();
            self.body.local_set(res_f);
            self.restore_temps(mark_slow);
            self.body.end();
            self.wasm_depth -= 1;

            self.body.local_get(res_f);
            self.free_f64_temp(res_f);
            self.free_f64_temp(arg_f);
            self.free_i32_temp(fast_ok);
            self.restore_temps(mark_outer);
            return Ok(());
        }

        let res_loc = self.alloc_i64_temp();
        let arg_val = self.alloc_i64_temp();
        self.emit_ir(arena, arg, ValRepr::JsVal)?;
        self.body.local_set(arg_val);

        self.body.local_get(fast_ok);
        self.body.if_void();
        self.wasm_depth += 1;

        if math_op == MATH_UNOP_CLZ32 {
            let num_to_i32 = self.mc.ensure_num_to_i32();
            self.body.local_get(arg_val);
            self.body.i64_const(V_INT_LO as i64);
            self.body.i64_ge_u();
            self.body.if_void();
            self.body.local_get(arg_val);
            self.body.i32_wrap_i64();
            self.body.i32_clz();
            self.body.i64_extend_i32_u();
            self.body.i64_const(V_INT_BIAS as i64);
            self.body.i64_add();
            self.body.local_set(res_loc);
            self.body.else_op();
            self.body.local_get(arg_val);
            self.body.call_defined(num_to_i32);
            self.body.local_tee(self.l_tmp_i64_a);
            self.body.i64_const(0);
            self.body.i64_ge_s();
            self.body.if_void();
            self.body.local_get(self.l_tmp_i64_a);
            self.body.i32_wrap_i64();
            self.body.i32_clz();
            self.body.i64_extend_i32_u();
            self.body.i64_const(V_INT_BIAS as i64);
            self.body.i64_add();
            self.body.local_set(res_loc);
            self.body.else_op();
            self.wasm_depth += 2;
            self.emit_math_unary_cold(math_op, arg_val, res_loc);
            self.wasm_depth -= 2;
            self.body.end();
            self.body.end();
        } else {
            self.body.local_get(arg_val);
            self.body.i64_const(V_TAG_BASE as i64);
            self.body.i64_lt_u();
            self.body.if_void();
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
            self.body.local_get(arg_val);
            self.body.i64_const(V_INT_BIAS as i64);
            self.body.i64_sub();
            self.body.f64_convert_i64_s();
            emit_math_unary_f64_op(&mut self.body, math_op);
            self.body.i64_reinterpret_f64();
            self.body.local_set(res_loc);
            self.body.else_op();
            self.wasm_depth += 2;
            self.emit_math_unary_cold(math_op, arg_val, res_loc);
            self.wasm_depth -= 2;
            self.body.end();
            self.body.end();
        }

        self.body.else_op();
        let mark_slow = self.save_temps();
        let arg_slot = self.alloc_slot();
        let d_slot = self.alloc_slot();
        self.body.local_get(self.l_faddr);
        self.body.local_get(arg_val);
        self.body.i64_store(3, arg_slot * 8);
        self.emit_call_helper(
            crate::rt_abi::RtFn::Call,
            callee_slot,
            this_slot,
            arg_slot,
            1,
            d_slot,
        );
        self.emit_check_throw();
        self.body.local_get(self.l_faddr);
        self.body.i64_load(3, d_slot * 8);
        self.body.local_set(res_loc);
        self.restore_temps(mark_slow);

        self.body.end();
        self.wasm_depth -= 1;
        self.emit_deliver_local(res_loc, want);
        self.free_i64_temp(arg_val);
        self.free_i64_temp(res_loc);
        self.free_i32_temp(fast_ok);
        self.restore_temps(mark_outer);
        Ok(())
    }

    fn emit_math_unary_cold(&mut self, math_op: u32, arg_val: u32, res_loc: u32) {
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
    }

    /// Emits guarded inline `Math.{imul,min,max}(lhs, rhs)`.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn emit_ir_math_binary(
        &mut self,
        arena: &IrArena<'_>,
        math_op: u32,
        obj_ast: &Expr,
        prop: &MemberProp,
        lhs: IrId,
        rhs: IrId,
        want: ValRepr,
    ) -> CompileResult<()> {
        let mark_outer = self.save_temps();
        let fast_ok = self.alloc_i32_temp();
        let this_slot = self.alloc_raw_slot();
        let callee_slot = self.alloc_raw_slot();

        // Snapshot `fast_math_valid` and resolve `Math.<op>` BEFORE evaluating args.
        self.body.local_get(P_RT);
        self.body.i32_load(2, crate::gc::RT_OFF_FAST_MATH_VALID);
        self.body.local_tee(fast_ok);
        self.body.i32_eqz();
        self.body.if_void();
        self.wasm_depth += 1;
        self.emit_ensure_lazy_frame();
        self.compile_expr(obj_ast, this_slot)?;
        self.emit_member_get(this_slot, prop, callee_slot)?;
        self.body.end();
        self.wasm_depth -= 1;

        let l_val = self.alloc_i64_temp();
        let r_val = self.alloc_i64_temp();
        let res_loc = self.alloc_i64_temp();

        self.emit_ir(arena, lhs, ValRepr::JsVal)?;
        self.body.local_set(l_val);
        if !arena.get(rhs).flags.cannot_gc() && !arena.get(lhs).flags.is_definitely_number() {
            self.emit_root_i64_across_gc(l_val);
        }
        self.emit_ir(arena, rhs, ValRepr::JsVal)?;
        self.body.local_set(r_val);

        self.body.local_get(fast_ok);
        self.body.if_void();
        self.wasm_depth += 1;

        if math_op == MATH_BINOP_IMUL {
            let num_to_i32 = self.mc.ensure_num_to_i32();
            self.body.local_get(l_val);
            self.body.local_get(r_val);
            self.body.i64_and();
            self.body.i64_const(V_INT_LO as i64);
            self.body.i64_ge_u();
            self.body.if_void();
            self.body.local_get(l_val);
            self.body.i32_wrap_i64();
            self.body.local_get(r_val);
            self.body.i32_wrap_i64();
            self.body.i32_mul();
            self.body.i64_extend_i32_s();
            self.body.i64_const(V_INT_BIAS as i64);
            self.body.i64_add();
            self.body.local_set(res_loc);
            self.body.else_op();
            self.body.local_get(l_val);
            self.body.call_defined(num_to_i32);
            self.body.local_tee(self.l_tmp_i64_a);
            self.body.local_get(r_val);
            self.body.call_defined(num_to_i32);
            self.body.local_tee(self.l_tmp_i64_b);
            self.body.i64_or();
            self.body.i64_const(0);
            self.body.i64_ge_s();
            self.body.if_void();
            self.body.local_get(self.l_tmp_i64_a);
            self.body.i32_wrap_i64();
            self.body.local_get(self.l_tmp_i64_b);
            self.body.i32_wrap_i64();
            self.body.i32_mul();
            self.body.i64_extend_i32_s();
            self.body.i64_const(V_INT_BIAS as i64);
            self.body.i64_add();
            self.body.local_set(res_loc);
            self.body.else_op();
            self.wasm_depth += 2;
            self.emit_math_binary_cold(math_op, l_val, r_val, res_loc);
            self.wasm_depth -= 2;
            self.body.end();
            self.body.end();
        } else {
            // `Math.min` / `Math.max`: fast Int50 compare+select, else numeric f64 min/max.
            self.body.local_get(l_val);
            self.body.local_get(r_val);
            self.body.i64_and();
            self.body.i64_const(V_INT_LO as i64);
            self.body.i64_ge_u();
            self.body.if_void();
            self.body.local_get(l_val);
            self.body.local_get(r_val);
            self.body.local_get(l_val);
            self.body.local_get(r_val);
            if math_op == MATH_BINOP_MIN {
                self.body.i64_lt_u();
            } else {
                self.body.i64_gt_u();
            }
            self.body.select();
            self.body.local_set(res_loc);
            self.body.else_op();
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
            emit_num_to_f64(&mut self.body, l_val);
            emit_num_to_f64(&mut self.body, r_val);
            if math_op == MATH_BINOP_MIN {
                self.body.f64_min();
            } else {
                self.body.f64_max();
            }
            self.body.i64_reinterpret_f64();
            self.body.local_set(res_loc);
            self.body.else_op();
            self.wasm_depth += 2;
            self.emit_math_binary_cold(math_op, l_val, r_val, res_loc);
            self.wasm_depth -= 2;
            self.body.end();
            self.body.end();
        }

        self.body.else_op();
        let mark_slow = self.save_temps();
        let args_base = self.alloc_temp_block(2);
        let d_slot = self.alloc_slot();
        self.body.local_get(self.l_faddr);
        self.body.local_get(l_val);
        self.body.i64_store(3, args_base * 8);
        self.body.local_get(self.l_faddr);
        self.body.local_get(r_val);
        self.body.i64_store(3, (args_base + 1) * 8);
        self.emit_call_helper(
            crate::rt_abi::RtFn::Call,
            callee_slot,
            this_slot,
            args_base,
            2,
            d_slot,
        );
        self.emit_check_throw();
        self.body.local_get(self.l_faddr);
        self.body.i64_load(3, d_slot * 8);
        self.body.local_set(res_loc);
        self.restore_temps(mark_slow);

        self.body.end();
        self.wasm_depth -= 1;
        self.emit_deliver_local(res_loc, want);
        self.free_i64_temp(res_loc);
        self.free_i64_temp(r_val);
        self.free_i64_temp(l_val);
        self.free_i32_temp(fast_ok);
        self.restore_temps(mark_outer);
        Ok(())
    }

    fn emit_math_binary_cold(&mut self, math_op: u32, l_val: u32, r_val: u32, res_loc: u32) {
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
        let f_math = self.mc.import_rt(crate::rt_abi::RtFn::MathBinary);
        self.body.local_get(P_RT);
        self.body.i32_const(math_op as i32);
        self.emit_abs_slot(l_slot);
        self.emit_abs_slot(r_slot);
        self.emit_abs_slot(d_slot);
        self.body.call(f_math);
        self.emit_check_throw();
        self.body.local_get(self.l_faddr);
        self.body.i64_load(3, d_slot * 8);
        self.body.local_set(res_loc);
        self.restore_temps(mark);
    }
}

pub(super) fn emit_math_unary_f64_op(body: &mut crate::wasm_emit::FuncBody, op: u32) {
    match op {
        MATH_UNOP_SQRT => body.f64_sqrt(),
        MATH_UNOP_ABS => body.f64_abs(),
        MATH_UNOP_FLOOR => body.f64_floor(),
        MATH_UNOP_CEIL => body.f64_ceil(),
        MATH_UNOP_TRUNC => body.f64_trunc(),
        MATH_UNOP_FROUND => {
            body.f32_demote_f64();
            body.f64_promote_f32();
        }
        _ => unreachable!("unknown inline Math unary f64 op"),
    }
}
