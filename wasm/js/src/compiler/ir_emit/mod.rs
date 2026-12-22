//! Unified `ValRepr`-polymorphic WebAssembly emitter for the flat-arena typed
//! expression IR (`ir.rs`).
//!
//! Selects the optimal WASM representation (`Int64`, `Float64`, `BoolI32`,
//! `JsVal`, `Discard`, or direct `ShadowStack` destination `Slot(u32)`) for
//! each [`IrNode`] and centralizes all representation coercions and slot
//! deliveries.

use crate::abi::{UNOP_BIT_NOT, UNOP_NEG, UNOP_POS, UNOP_TYPEOF};
use crate::ast::{BinOp, Expr, LogicOp, MemberProp, UnaryOp};
use crate::error::{CompileError, CompileResult};
use crate::value::{
    JsValue, TAG_OBJECT, TAG_UNDEFINED, V_BOOL_FALSE, V_INT_BIAS, V_INT_LO, V_TAG_BASE,
};

mod assign;
mod class;
mod cold;

use super::fast_ops::{
    emit_f64_arith_op, emit_f64_cmp_op, emit_i64_s_cmp_op, emit_num_to_f64, is_fast_binop,
};
use super::ir::{
    BuiltinFastCall, IrArena, IrEnv, IrId, IrKind, IrType, ValRepr, binop_code, const_truthy,
};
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
    fn is_suspendable(&self) -> bool {
        FuncCompiler::is_suspendable(self)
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

    /// Evaluates `expr` and stores its NaN-boxed 64-bit `JsValue` into
    /// `ShadowStack` slot `dst`.
    #[inline]
    pub(super) fn compile_expr(&mut self, expr: &Expr, dst: u32) -> CompileResult<()> {
        let mark = self.save_temps();
        let res = self.compile_expr_repr(expr, ValRepr::Slot(dst));
        self.restore_temps(mark);
        res
    }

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

    /// Maximum recursive expression compilation depth before rejecting with a
    /// catchable `RangeError` rather than risking WASM fiber stack overflow
    /// (above `MAX_PARSE_DEPTH = 128`, well within `DEFAULT_FIBER_STACK_BYTES`).
    const MAX_COMPILE_EXPR_DEPTH: u32 = 140;

    /// Lowers `expr` once into a heap-backed [`IrArena`] and emits WASM for `want`.
    fn compile_expr_repr(&mut self, expr: &Expr, want: ValRepr) -> CompileResult<()> {
        let mut arena = IrArena::new();
        let root = arena.lower_expr(self, expr);
        self.emit_ir(&arena, root, want)
    }

    // -----------------------------------------------------------------------
    // Central Representation Coercion & Destination Delivery
    // -----------------------------------------------------------------------

    /// Delivers a value currently on the top of the WASM stack (in `from`
    /// representation) to the requested destination `want`.
    pub(super) fn emit_deliver_stack(&mut self, from: ValRepr, want: ValRepr) {
        if let ValRepr::Slot(dst) = want {
            self.emit_coerce(from, ValRepr::JsVal);
            let tmp = self.alloc_i64_temp();
            self.body.local_set(tmp);
            self.emit_ensure_lazy_frame();
            self.body.local_get(self.l_faddr);
            self.body.local_get(tmp);
            self.body.i64_store(3, dst * 8);
            self.free_i64_temp(tmp);
        } else {
            self.emit_coerce(from, want);
        }
    }

    /// Delivers a NaN-boxed `JsValue` held in WASM `i64` local `loc` to `want`.
    pub(super) fn emit_deliver_local(&mut self, loc: u32, want: ValRepr) {
        match want {
            ValRepr::Discard => {}
            ValRepr::Slot(dst) => {
                self.emit_ensure_lazy_frame();
                self.body.local_get(self.l_faddr);
                self.body.local_get(loc);
                self.body.i64_store(3, dst * 8);
            }
            ValRepr::JsVal => {
                self.body.local_get(loc);
            }
            ValRepr::BoolI32 => {
                self.emit_to_bool_i32_local(loc);
            }
            ValRepr::Int64 | ValRepr::Float64 => {
                self.body.local_get(loc);
                self.emit_coerce(ValRepr::JsVal, want);
            }
        }
    }

    /// Delivers a NaN-boxed `JsValue` already stored in `ShadowStack` slot `slot`
    /// to `want`.
    pub(super) fn emit_deliver_slot(&mut self, slot: u32, want: ValRepr) {
        match want {
            ValRepr::Discard => {}
            ValRepr::Slot(dst) => {
                if slot != dst {
                    self.emit_copy_rel_to_rel(slot, dst);
                }
            }
            ValRepr::JsVal => {
                self.body.local_get(self.l_faddr);
                self.body.i64_load(3, slot * 8);
            }
            ValRepr::BoolI32 => {
                if self.is_suspendable() {
                    self.emit_to_bool_i32(slot);
                } else {
                    let val_loc = self.alloc_i64_temp();
                    self.body.local_get(self.l_faddr);
                    self.body.i64_load(3, slot * 8);
                    self.body.local_set(val_loc);
                    self.emit_to_bool_i32_local(val_loc);
                    self.free_i64_temp(val_loc);
                }
            }
            ValRepr::Int64 | ValRepr::Float64 => {
                self.body.local_get(self.l_faddr);
                self.body.i64_load(3, slot * 8);
                self.emit_coerce(ValRepr::JsVal, want);
            }
        }
    }

    /// Executes a slot-producing emitter `f(this, dst_slot)` and delivers the
    /// result to `want`. When `want` is `ValRepr::Slot(dst)`, writes directly
    /// into `dst` with zero temporary slot allocation and zero copy.
    pub(super) fn with_dst_slot<F>(&mut self, want: ValRepr, f: F) -> CompileResult<()>
    where
        F: FnOnce(&mut Self, u32) -> CompileResult<()>,
    {
        let mark = self.save_temps();
        let res = if let ValRepr::Slot(dst) = want {
            self.emit_ensure_lazy_frame();
            f(self, dst)
        } else {
            let tmp = self.alloc_slot();
            f(self, tmp).map(|()| self.emit_deliver_slot(tmp, want))
        };
        self.restore_temps(mark);
        res
    }

    /// Emits a compile-time constant `val` into `want`.
    fn emit_const(&mut self, val: JsValue, want: ValRepr) {
        match want {
            ValRepr::Discard => {}
            ValRepr::Slot(dst) => {
                self.emit_ensure_lazy_frame();
                self.body.local_get(self.l_faddr);
                self.body.i64_const(val.to_bits() as i64);
                self.body.i64_store(3, dst * 8);
            }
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
    }

    /// Converts the top-of-stack WASM value from `from` representation to `to`
    /// (for non-`Slot` targets).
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
            (ValRepr::Discard | ValRepr::Slot(_), _) | (_, ValRepr::Slot(_)) => {
                unreachable!("invalid stack coercion between {from:?} and {to:?}")
            }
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
        self.body.i32_const(UNOP_POS as i32);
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

    /// Applies any binary operator to two `ShadowStack` slots, storing into `dst`.
    pub(super) fn emit_binop_slot(&mut self, op: BinOp, lhs: u32, rhs: u32, dst: u32) {
        if is_fast_binop(op) {
            let l_val = self.alloc_i64_temp();
            let r_val = self.alloc_i64_temp();
            let res_val = self.alloc_i64_temp();
            self.body.local_get(self.l_faddr);
            self.body.i64_load(3, lhs * 8);
            self.body.local_set(l_val);
            self.body.local_get(self.l_faddr);
            self.body.i64_load(3, rhs * 8);
            self.body.local_set(r_val);
            self.emit_binop_val_with_slots(op, l_val, r_val, res_val, Some((lhs, rhs, dst)));
            self.body.local_get(self.l_faddr);
            self.body.local_get(res_val);
            self.body.i64_store(3, dst * 8);
            self.free_i64_temp(res_val);
            self.free_i64_temp(r_val);
            self.free_i64_temp(l_val);
        } else {
            self.emit_rt_binop(op, lhs, rhs, dst);
        }
    }

    fn emit_rt_binop(&mut self, op: BinOp, lhs: u32, rhs: u32, dst: u32) {
        let f = self.mc.import_rt(crate::rt_abi::RtFn::Binop);
        self.body.local_get(P_RT);
        self.body.i32_const(binop_code(op) as i32);
        self.emit_abs_slot(lhs);
        self.emit_abs_slot(rhs);
        self.emit_abs_slot(dst);
        self.body.call(f);
        self.emit_check_throw();
    }

    // -----------------------------------------------------------------------
    // Single Unified IR Emitter
    // -----------------------------------------------------------------------

    pub(super) fn emit_ir(
        &mut self,
        arena: &IrArena<'_>,
        id: IrId,
        want: ValRepr,
    ) -> CompileResult<()> {
        if self.expr_depth >= Self::MAX_COMPILE_EXPR_DEPTH {
            return Err(CompileError::range(
                "Maximum expression nesting depth exceeded",
            ));
        }
        self.expr_depth += 1;
        let res = self.emit_ir_inner(arena, id, want);
        self.expr_depth -= 1;
        res
    }

    fn emit_ir_inner(&mut self, arena: &IrArena<'_>, id: IrId, want: ValRepr) -> CompileResult<()> {
        let node = *arena.get(id);
        match node.kind {
            IrKind::Const(val) => {
                self.emit_const(val, want);
                Ok(())
            }

            IrKind::BigInt(raw) => self.emit_ir_bigint(raw, want),

            IrKind::Str(s) => self.emit_ir_str(s, want),

            IrKind::RegExp { pattern, flags } => self.emit_ir_regexp(pattern, flags, want),

            IrKind::This => self.emit_ir_this(want),

            IrKind::NewTarget => self.emit_ir_new_target(want),

            IrKind::ImportMeta => self.emit_ir_import_meta(want),

            IrKind::DynamicImport(spec) => self.emit_ir_dynamic_import(spec, want),

            IrKind::Ident { name, storage } => self.emit_ir_ident(name, storage, want),

            IrKind::Array(elems) => self.emit_ir_array(elems, want),

            IrKind::Object(props) => self.emit_ir_object(props, want),

            IrKind::Template { quasis, exprs } => self.emit_ir_template(quasis, exprs, want),

            IrKind::TaggedTemplate {
                tag,
                cooked,
                raw,
                exprs,
            } => self.emit_ir_tagged_template(tag, cooked, raw, exprs, want),

            IrKind::Function(func) => self.emit_ir_function(func, want),

            IrKind::Arrow(func) => self.emit_ir_arrow(func, want),

            IrKind::Class(class) => {
                self.with_dst_slot(want, |this, dst_slot| this.compile_class(class, dst_slot))
            }

            IrKind::TypeofUndeclared(name) => self.emit_ir_typeof_undeclared(name, want),

            IrKind::Delete(inner) => self.emit_ir_delete(inner, want),

            IrKind::Unary { op, arg } => self.emit_ir_unary(arena, op, arg, want),

            IrKind::Binary { op, lhs, rhs } => self.emit_ir_binary(arena, id, op, lhs, rhs, want),

            IrKind::PrivateIn { name, rhs } => self.emit_ir_private_in(name, rhs, want),

            IrKind::Logical { op, lhs, rhs } => self.emit_ir_logical(arena, op, lhs, rhs, want),

            IrKind::Conditional { test, cons, alt } => {
                self.emit_ir_conditional(arena, test, cons, alt, want)
            }

            IrKind::Sequence(list) => {
                if let Some((last, init)) = list.split_last() {
                    for e in init {
                        self.compile_expr_repr(e, ValRepr::Discard)?;
                    }
                    self.compile_expr_repr(last, want)?;
                }
                Ok(())
            }

            IrKind::MemberNamed {
                obj_ast,
                name,
                optional,
            } => self.emit_ir_member_named(obj_ast, name, optional, want),

            IrKind::MemberComputed { obj, key, optional } => {
                self.emit_ir_member_computed(arena, obj, key, optional, want)
            }

            IrKind::MemberPrivate {
                obj_ast,
                name,
                optional,
            } => self.emit_ir_member_private(obj_ast, name, optional, want),

            IrKind::MathUnary {
                math_op,
                obj_ast,
                prop,
                arg,
                args,
            } => self.emit_ir_math_unary(arena, math_op, obj_ast, prop, arg, args, want),

            IrKind::BuiltinCall { kind } => self.emit_ir_builtin_call(kind, want),

            IrKind::PostfixChain(expr) => self.emit_ir_postfix_chain(expr, want),

            IrKind::Call {
                callee,
                args,
                optional,
            } => self.emit_ir_call(callee, args, optional, want),

            IrKind::New { callee, args } => self.emit_ir_new(callee, args, want),

            IrKind::SuperCall(args) => self.emit_ir_super_call(args, want),

            IrKind::SuperMember(prop) => self.emit_ir_super_member(prop, want),

            IrKind::Yield { arg, delegate } => self.with_dst_slot(want, |this, dst_slot| {
                this.compile_yield(arg, delegate, dst_slot)
            }),

            IrKind::Await(inner) => {
                self.with_dst_slot(want, |this, dst_slot| this.compile_await(inner, dst_slot))
            }

            IrKind::Update {
                op,
                prefix,
                target,
                storage,
            } => self.emit_ir_update(op, prefix, target, storage, want),

            IrKind::AssignIdent {
                op,
                name,
                storage,
                right,
                right_ast,
            } => self.emit_ir_assign_ident(arena, op, name, storage, right, right_ast, want),

            IrKind::AssignMemberNamed {
                op,
                obj,
                obj_ast,
                name,
                right,
                right_ast,
            } => self
                .emit_ir_assign_member_named(arena, op, obj, obj_ast, name, right, right_ast, want),

            IrKind::AssignMemberComputed {
                op,
                obj,
                key,
                right,
                right_ast,
            } => self.emit_ir_assign_member_computed(arena, op, obj, key, right, right_ast, want),

            IrKind::AssignMemberPrivate {
                op,
                obj_ast,
                name,
                right_ast,
            } => self.emit_ir_assign_member_private(op, obj_ast, name, right_ast, want),

            IrKind::AssignPattern { op, pat, right_ast } => {
                self.emit_ir_assign_pattern(op, pat, right_ast, want)
            }
        }
    }

    // -----------------------------------------------------------------------
    // Per-Kind Emitters (each handles ALL ValReprs + suspendable in one place)
    // -----------------------------------------------------------------------

    fn emit_ir_this(&mut self, want: ValRepr) -> CompileResult<()> {
        if self.uses_captured_this {
            // `$this` may be in TDZ in a derived constructor before `super()`.
            self.with_dst_slot(want, |this, slot| this.emit_var_get("$this", slot))
        } else if want == ValRepr::Discard {
            Ok(())
        } else if self.is_fast_reg {
            self.body.local_get(P_FAST_THIS);
            self.emit_deliver_stack(ValRepr::JsVal, want);
            Ok(())
        } else if self.is_suspendable() {
            self.emit_deliver_slot(self.gen_this_slot, want);
            Ok(())
        } else {
            self.with_dst_slot(want, |this, slot| {
                this.emit_copy_this_to_rel(slot);
                Ok(())
            })
        }
    }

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
                        self.emit_deliver_stack(ValRepr::Int64, want);
                    }
                    return Ok(());
                }
                VarStorage::UnboxedF64 { wasm_local, .. } => {
                    if want != ValRepr::Discard {
                        self.body.local_get(wasm_local);
                        self.emit_deliver_stack(ValRepr::Float64, want);
                    }
                    return Ok(());
                }
                VarStorage::FastParam { wasm_local, .. } => {
                    if want != ValRepr::Discard {
                        self.body.local_get(wasm_local);
                        self.emit_deliver_stack(ValRepr::JsVal, want);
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
                        self.emit_deliver_stack(ValRepr::JsVal, want);
                    }
                    return Ok(());
                }
                VarStorage::Env { env_idx, slot, .. }
                    if self.env_hops(env_idx) == 0 && !self.is_suspendable() =>
                {
                    let res_loc = self.alloc_i64_temp();
                    self.emit_env_get_hop0_val(slot, res_loc);
                    self.emit_deliver_local(res_loc, want);
                    self.free_i64_temp(res_loc);
                    return Ok(());
                }
                VarStorage::GlobalLex {
                    sym,
                    cell_idx: Some(idx),
                    ..
                } if !self.is_suspendable() => {
                    let res_loc = self.alloc_i64_temp();
                    self.emit_global_lex_get_val(sym, idx, res_loc);
                    self.emit_deliver_local(res_loc, want);
                    self.free_i64_temp(res_loc);
                    return Ok(());
                }
                _ => {}
            }
        } else if !self.is_suspendable()
            && !self.has_direct_eval
            && !self.is_direct_eval
            && let Some((lex_sym, idx)) = self.mc.lookup_global_lex_cell(name)
        {
            let res_loc = self.alloc_i64_temp();
            self.emit_global_lex_get_val(lex_sym, idx, res_loc);
            self.emit_deliver_local(res_loc, want);
            self.free_i64_temp(res_loc);
            return Ok(());
        }
        self.with_dst_slot(want, |this, slot| this.emit_var_get(name, slot))
    }

    fn emit_ir_typeof_undeclared(&mut self, name: &str, want: ValRepr) -> CompileResult<()> {
        self.with_dst_slot(want, |this, dst_slot| {
            let sym = this.mc.intern_sym(name);
            if this.has_direct_eval || this.is_direct_eval {
                let f = this.mc.import_rt(crate::rt_abi::RtFn::EnvOrGlobalTypeof);
                this.body.local_get(P_RT);
                this.body.local_get(this.l_cur_env);
                this.emit_sym_ref(sym);
                this.emit_abs_slot(dst_slot);
                this.body.call(f);
                this.emit_check_throw();
            } else {
                let f = this.mc.import_rt(crate::rt_abi::RtFn::GlobalTypeof);
                this.body.local_get(P_RT);
                this.emit_sym_ref(sym);
                this.emit_abs_slot(dst_slot);
                this.body.call(f);
                this.emit_check_throw();
            }
            Ok(())
        })
    }

    fn emit_ir_delete(&mut self, inner: &Expr, want: ValRepr) -> CompileResult<()> {
        match inner {
            Expr::Member { obj, prop, .. } => self.with_dst_slot(want, |this, dst_slot| {
                let obj_slot = this.alloc_slot();
                let key_slot = this.alloc_slot();
                this.compile_expr(obj, obj_slot)?;
                match prop {
                    MemberProp::Named(s) => {
                        this.emit_const_str(s, key_slot);
                    }
                    MemberProp::Computed(e) => this.compile_expr(e, key_slot)?,
                    MemberProp::Private(_) => {
                        return Err(CompileError::syntax("Private fields can not be deleted"));
                    }
                }
                let f = this.mc.import_rt(crate::rt_abi::RtFn::DeleteElem);
                this.body.local_get(P_RT);
                this.emit_abs_slot(obj_slot);
                this.emit_abs_slot(key_slot);
                this.emit_abs_slot(dst_slot);
                this.body.i32_const(i32::from(this.is_strict));
                this.body.call(f);
                this.emit_check_throw();
                Ok(())
            }),
            Expr::Ident(_) => {
                self.emit_const(JsValue::FALSE, want);
                Ok(())
            }
            other => {
                self.compile_expr_repr(other, ValRepr::Discard)?;
                self.emit_const(JsValue::TRUE, want);
                Ok(())
            }
        }
    }

    fn emit_ir_unary(
        &mut self,
        arena: &IrArena<'_>,
        op: UnaryOp,
        arg: IrId,
        want: ValRepr,
    ) -> CompileResult<()> {
        match op {
            UnaryOp::Void => {
                self.emit_ir(arena, arg, ValRepr::Discard)?;
                self.emit_const(JsValue::UNDEFINED, want);
                Ok(())
            }
            UnaryOp::Not => {
                self.emit_ir(arena, arg, ValRepr::BoolI32)?;
                if want == ValRepr::Discard {
                    self.body.drop_op();
                } else {
                    self.body.i32_eqz();
                    self.emit_deliver_stack(ValRepr::BoolI32, want);
                }
                Ok(())
            }
            UnaryOp::Pos if want == ValRepr::Float64 => self.emit_ir(arena, arg, ValRepr::Float64),
            UnaryOp::Neg => {
                if self.is_suspendable() {
                    return self.with_dst_slot(want, |this, dst_slot| {
                        this.emit_ir(arena, arg, ValRepr::Slot(dst_slot))?;
                        let f = this.mc.import_rt(crate::rt_abi::RtFn::Unary);
                        this.body.local_get(P_RT);
                        this.body.i32_const(UNOP_NEG as i32);
                        this.emit_abs_slot(dst_slot);
                        this.emit_abs_slot(dst_slot);
                        this.body.call(f);
                        this.emit_check_throw();
                        Ok(())
                    });
                }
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
                self.body.i64_const(V_INT_LO as i64);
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
                self.body.i32_const(UNOP_NEG as i32);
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
                self.emit_deliver_local(res_loc, want);
                self.free_i64_temp(res_loc);
                self.free_i64_temp(arg_val);
                Ok(())
            }
            UnaryOp::Pos | UnaryOp::BitNot | UnaryOp::Typeof => {
                let code = match op {
                    UnaryOp::Pos => UNOP_POS,
                    UnaryOp::BitNot => UNOP_BIT_NOT,
                    UnaryOp::Typeof => UNOP_TYPEOF,
                    _ => unreachable!(),
                };
                self.with_dst_slot(want, |this, dst_slot| {
                    let src = this.alloc_slot();
                    this.emit_ir(arena, arg, ValRepr::Slot(src))?;
                    let f = this.mc.import_rt(crate::rt_abi::RtFn::Unary);
                    this.body.local_get(P_RT);
                    this.body.i32_const(code as i32);
                    this.emit_abs_slot(src);
                    this.emit_abs_slot(dst_slot);
                    this.body.call(f);
                    this.emit_check_throw();
                    Ok(())
                })
            }
            UnaryOp::Delete => unreachable!("Delete lowered to IrKind::Delete"),
        }
    }

    fn emit_ir_binary(
        &mut self,
        arena: &IrArena<'_>,
        id: IrId,
        op: BinOp,
        lhs: IrId,
        rhs: IrId,
        want: ValRepr,
    ) -> CompileResult<()> {
        if self.is_suspendable() {
            let mut steps = vec![(op, rhs)];
            let mut base = lhs;
            while let IrKind::Binary {
                op: lop,
                lhs: ll,
                rhs: lr,
            } = arena.get(base).kind
            {
                steps.push((lop, lr));
                base = ll;
            }
            steps.reverse();
            return self.with_dst_slot(want, |this, dst_slot| {
                let l = this.alloc_slot();
                let r = this.alloc_slot();
                this.emit_ir(arena, base, ValRepr::Slot(l))?;
                let last_idx = steps.len() - 1;
                for (idx, (step_op, step_rhs)) in steps.into_iter().enumerate() {
                    this.emit_ir(arena, step_rhs, ValRepr::Slot(r))?;
                    let out = if idx == last_idx { dst_slot } else { l };
                    this.emit_binop_slot(step_op, l, r, out);
                }
                Ok(())
            });
        }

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
            self.emit_deliver_stack(ValRepr::Int64, want);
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
                let mut steps = vec![(op, rhs)];
                let mut base = lhs;
                while let IrKind::Binary {
                    op: lop,
                    lhs: ll,
                    rhs: lr,
                } = arena.get(base).kind
                {
                    let bn = arena.get(base);
                    if !matches!(lop, BinOp::Add | BinOp::Sub | BinOp::Mul | BinOp::Div)
                        || !bn.flags.is_definitely_number()
                        || !(arena.get(ll).flags.is_definitely_number()
                            || arena.get(lr).flags.is_pure_number())
                    {
                        break;
                    }
                    steps.push((lop, lr));
                    base = ll;
                }
                steps.reverse();
                self.emit_ir(arena, base, ValRepr::Float64)?;
                for (step_op, step_rhs) in steps {
                    self.emit_ir(arena, step_rhs, ValRepr::Float64)?;
                    emit_f64_arith_op(&mut self.body, step_op);
                }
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
            self.emit_deliver_stack(ValRepr::Float64, want);
            return Ok(());
        }

        // 5. General fast register-backed NaN-boxed binop (iteratively flattens
        //    left-associative chains such as `0+b+b+...` and `""+b+"x"+...`).
        if is_fast_binop(op) {
            let mut steps = vec![(op, rhs)];
            let mut base = lhs;
            while let IrKind::Binary {
                op: lop,
                lhs: ll,
                rhs: lr,
            } = arena.get(base).kind
            {
                let bn = arena.get(base);
                if !is_fast_binop(lop)
                    || (bn.ty == IrType::Int64
                        && matches!(
                            lop,
                            BinOp::BitAnd
                                | BinOp::BitOr
                                | BinOp::BitXor
                                | BinOp::Shl
                                | BinOp::Shr
                                | BinOp::UShr
                        ))
                    || (bn.ty == IrType::Float64
                        && bn.flags.is_definitely_number()
                        && matches!(lop, BinOp::Add | BinOp::Sub | BinOp::Mul | BinOp::Div))
                {
                    break;
                }
                steps.push((lop, lr));
                base = ll;
            }
            steps.reverse();

            let mark = self.save_temps();
            let acc_loc = self.alloc_i64_temp();
            let r_val = self.alloc_i64_temp();
            let base_const = arena.get(base).flags.is_const_local();
            self.emit_ir(arena, base, ValRepr::JsVal)?;
            self.body.local_set(acc_loc);
            let mut root_slot: Option<u32> = None;
            for (idx, (step_op, step_rhs)) in steps.into_iter().enumerate() {
                let step_r_flags = arena.get(step_rhs).flags;
                if !step_r_flags.cannot_gc() && !(idx == 0 && base_const) {
                    let slot = *root_slot.get_or_insert_with(|| self.alloc_slot());
                    self.body.local_get(self.l_faddr);
                    self.body.local_get(acc_loc);
                    self.body.i64_store(3, slot * 8);
                }
                self.emit_ir(arena, step_rhs, ValRepr::JsVal)?;
                self.body.local_set(r_val);
                self.emit_binop_val(step_op, acc_loc, r_val, acc_loc);
            }
            self.emit_deliver_local(acc_loc, want);
            self.free_i64_temp(r_val);
            self.free_i64_temp(acc_loc);
            self.restore_temps(mark);
            return Ok(());
        }

        // 6. Cold binary operators (`**`, `in`, `instanceof`) via `RtFn::Binop`.
        self.with_dst_slot(want, |this, dst_slot| {
            let l = this.alloc_slot();
            let r = this.alloc_slot();
            this.emit_ir(arena, lhs, ValRepr::Slot(l))?;
            this.emit_ir(arena, rhs, ValRepr::Slot(r))?;
            this.emit_rt_binop(op, l, r, dst_slot);
            Ok(())
        })
    }

    fn emit_ir_logical(
        &mut self,
        arena: &IrArena<'_>,
        op: LogicOp,
        lhs: IrId,
        rhs: IrId,
        want: ValRepr,
    ) -> CompileResult<()> {
        let mut terms = vec![rhs];
        let mut cur = lhs;
        while let IrKind::Logical {
            op: lop,
            lhs: ll,
            rhs: lr,
        } = arena.get(cur).kind
        {
            if lop != op {
                break;
            }
            terms.push(lr);
            cur = ll;
        }
        terms.push(cur);
        terms.reverse();
        let (&last, init) = terms.split_last().expect("logical chain has >= 2 terms");

        if self.is_suspendable() {
            return self.with_dst_slot(want, |this, dst_slot| {
                let join_bb = this.new_gen_block();
                for &term in init {
                    this.emit_ir(arena, term, ValRepr::Slot(dst_slot))?;
                    let next_bb = this.new_gen_block();
                    match op {
                        LogicOp::And => this.emit_to_bool_i32(dst_slot),
                        LogicOp::Or => {
                            this.emit_to_bool_i32(dst_slot);
                            this.body.i32_eqz();
                        }
                        LogicOp::Nullish => this.emit_is_nullish_i32(dst_slot),
                    }
                    this.body.if_void();
                    this.wasm_depth += 1;
                    this.emit_gen_goto(next_bb);
                    this.body.else_op();
                    this.emit_gen_goto(join_bb);
                    this.body.end();
                    this.wasm_depth -= 1;
                    this.switch_gen_block(next_bb);
                }
                this.emit_ir(arena, last, ValRepr::Slot(dst_slot))?;
                this.emit_gen_goto(join_bb);
                this.switch_gen_block(join_bb);
                Ok(())
            });
        }

        if want == ValRepr::BoolI32 && matches!(op, LogicOp::And | LogicOp::Or) {
            let res_i32 = self.alloc_i32_temp();
            self.body.block_void();
            self.wasm_depth += 1;
            for &term in init {
                self.emit_ir(arena, term, ValRepr::BoolI32)?;
                self.body.local_tee(res_i32);
                if op == LogicOp::And {
                    self.body.i32_eqz();
                }
                self.body.br_if(0);
            }
            self.emit_ir(arena, last, ValRepr::BoolI32)?;
            self.body.local_set(res_i32);
            self.body.end();
            self.wasm_depth -= 1;
            self.body.local_get(res_i32);
            self.free_i32_temp(res_i32);
            return Ok(());
        }

        let res_loc = self.alloc_i64_temp();
        self.body.block_void();
        self.wasm_depth += 1;
        for &term in init {
            self.emit_ir(arena, term, ValRepr::JsVal)?;
            self.body.local_set(res_loc);
            match op {
                LogicOp::And => {
                    self.emit_to_bool_i32_local(res_loc);
                    self.body.i32_eqz();
                }
                LogicOp::Or => {
                    self.emit_to_bool_i32_local(res_loc);
                }
                LogicOp::Nullish => {
                    self.body.local_get(res_loc);
                    self.body.i64_const(32);
                    self.body.i64_shr_u();
                    self.body.i32_wrap_i64();
                    self.body.i32_const(TAG_UNDEFINED as i32);
                    self.body.i32_sub();
                    self.body.i32_const(1);
                    self.body.i32_gt_u();
                }
            }
            self.body.br_if(0);
        }
        if want == ValRepr::Discard {
            self.emit_ir(arena, last, ValRepr::Discard)?;
        } else {
            self.emit_ir(arena, last, ValRepr::JsVal)?;
            self.body.local_set(res_loc);
        }
        self.body.end();
        self.wasm_depth -= 1;
        self.emit_deliver_local(res_loc, want);
        self.free_i64_temp(res_loc);
        Ok(())
    }

    fn emit_ir_conditional(
        &mut self,
        arena: &IrArena<'_>,
        test: IrId,
        cons: IrId,
        alt: IrId,
        want: ValRepr,
    ) -> CompileResult<()> {
        if self.is_suspendable() {
            return self.with_dst_slot(want, |this, dst_slot| {
                let c = this.alloc_slot();
                this.emit_ir(arena, test, ValRepr::Slot(c))?;
                let then_bb = this.new_gen_block();
                let else_bb = this.new_gen_block();
                let join_bb = this.new_gen_block();
                this.emit_to_bool_i32(c);
                this.body.if_void();
                this.wasm_depth += 1;
                this.emit_gen_goto(then_bb);
                this.body.else_op();
                this.emit_gen_goto(else_bb);
                this.body.end();
                this.wasm_depth -= 1;

                this.switch_gen_block(then_bb);
                this.emit_ir(arena, cons, ValRepr::Slot(dst_slot))?;
                this.emit_gen_goto(join_bb);

                this.switch_gen_block(else_bb);
                this.emit_ir(arena, alt, ValRepr::Slot(dst_slot))?;
                this.emit_gen_goto(join_bb);

                this.switch_gen_block(join_bb);
                Ok(())
            });
        }

        match want {
            ValRepr::Discard => {
                self.emit_ir(arena, test, ValRepr::BoolI32)?;
                self.body.if_void();
                self.wasm_depth += 1;
                self.emit_ir(arena, cons, ValRepr::Discard)?;
                self.body.else_op();
                self.emit_ir(arena, alt, ValRepr::Discard)?;
                self.body.end();
                self.wasm_depth -= 1;
                Ok(())
            }
            ValRepr::Slot(dst) => {
                self.emit_ensure_lazy_frame();
                self.emit_ir(arena, test, ValRepr::BoolI32)?;
                self.body.if_void();
                self.wasm_depth += 1;
                self.emit_ir(arena, cons, ValRepr::Slot(dst))?;
                self.body.else_op();
                self.emit_ir(arena, alt, ValRepr::Slot(dst))?;
                self.body.end();
                self.wasm_depth -= 1;
                Ok(())
            }
            _ => {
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
                self.emit_deliver_local(res_loc, want);
                self.free_i64_temp(res_loc);
                Ok(())
            }
        }
    }

    pub(super) fn emit_optional_member_guard<F>(
        &mut self,
        obj_slot: u32,
        dst_slot: u32,
        emit_get: F,
    ) -> CompileResult<()>
    where
        F: FnOnce(&mut Self) -> CompileResult<()>,
    {
        if self.is_suspendable() {
            let non_null_bb = self.new_gen_block();
            let join_bb = self.new_gen_block();
            self.emit_is_nullish_i32(obj_slot);
            self.body.if_void();
            self.wasm_depth += 1;
            self.emit_store_undefined(dst_slot);
            self.emit_gen_goto(join_bb);
            self.body.else_op();
            self.emit_gen_goto(non_null_bb);
            self.body.end();
            self.wasm_depth -= 1;

            self.switch_gen_block(non_null_bb);
            emit_get(self)?;
            self.emit_gen_goto(join_bb);

            self.switch_gen_block(join_bb);
            Ok(())
        } else {
            self.emit_is_nullish_i32(obj_slot);
            self.body.if_void();
            self.wasm_depth += 1;
            self.emit_store_undefined(dst_slot);
            self.body.else_op();
            emit_get(self)?;
            self.body.end();
            self.wasm_depth -= 1;
            Ok(())
        }
    }

    fn emit_ir_member_named(
        &mut self,
        obj_ast: &Expr,
        name: &str,
        optional: bool,
        want: ValRepr,
    ) -> CompileResult<()> {
        if !optional && !self.is_suspendable() {
            let mut props = vec![name];
            let mut base = obj_ast;
            while let Expr::Member {
                obj,
                prop: MemberProp::Named(p),
                optional: false,
            } = base
            {
                props.push(p.as_str());
                base = obj;
            }
            props.reverse();
            let res_loc = self.alloc_i64_temp();
            self.emit_get_prop_ic_val_cse(base, props[0], res_loc)?;
            for &prop in &props[1..] {
                let sym = self.mc.intern_sym(prop);
                self.emit_get_prop_ic_val(res_loc, sym, res_loc);
            }
            self.emit_deliver_local(res_loc, want);
            self.free_i64_temp(res_loc);
            return Ok(());
        }

        self.with_dst_slot(want, |this, dst_slot| {
            let obj_slot = this.alloc_slot();
            this.compile_expr(obj_ast, obj_slot)?;
            let sym = this.mc.intern_sym(name);
            if optional {
                this.emit_optional_member_guard(obj_slot, dst_slot, |this| {
                    this.emit_get_prop_ic(obj_slot, sym, dst_slot);
                    Ok(())
                })
            } else {
                this.emit_get_prop_ic(obj_slot, sym, dst_slot);
                Ok(())
            }
        })
    }

    fn emit_ir_member_computed(
        &mut self,
        arena: &IrArena<'_>,
        obj: IrId,
        key: IrId,
        optional: bool,
        want: ValRepr,
    ) -> CompileResult<()> {
        if optional || self.is_suspendable() {
            return self.with_dst_slot(want, |this, dst_slot| {
                let obj_slot = this.alloc_slot();
                this.emit_ir(arena, obj, ValRepr::Slot(obj_slot))?;
                if optional {
                    this.emit_optional_member_guard(obj_slot, dst_slot, |this| {
                        let key_slot = this.alloc_slot();
                        this.emit_ir(arena, key, ValRepr::Slot(key_slot))?;
                        this.emit_get_elem_fast(obj_slot, key_slot, dst_slot);
                        Ok(())
                    })
                } else {
                    let key_slot = this.alloc_slot();
                    this.emit_ir(arena, key, ValRepr::Slot(key_slot))?;
                    this.emit_get_elem_fast(obj_slot, key_slot, dst_slot);
                    Ok(())
                }
            });
        }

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
        self.emit_deliver_local(res_loc, want);
        self.free_i64_temp(res_loc);
        self.free_i64_temp(key_val);
        self.free_i64_temp(obj_val);
        self.restore_temps(mark);
        Ok(())
    }

    fn emit_ir_member_private(
        &mut self,
        obj_ast: &Expr,
        name: &str,
        optional: bool,
        want: ValRepr,
    ) -> CompileResult<()> {
        self.with_dst_slot(want, |this, dst_slot| {
            let obj_slot = this.alloc_slot();
            this.compile_expr(obj_ast, obj_slot)?;
            let emit_get = |this: &mut Self| -> CompileResult<()> {
                let priv_slot = this.alloc_slot();
                this.emit_var_get(&format!("\0priv:{name}"), priv_slot)?;
                let f = this.mc.import_rt(crate::rt_abi::RtFn::PrivateGet);
                this.body.local_get(P_RT);
                this.emit_abs_slot(obj_slot);
                this.emit_abs_slot(priv_slot);
                this.emit_abs_slot(dst_slot);
                this.body.call(f);
                this.emit_check_throw();
                Ok(())
            };
            if optional {
                this.emit_optional_member_guard(obj_slot, dst_slot, emit_get)
            } else {
                emit_get(this)
            }
        })
    }

    #[allow(clippy::too_many_arguments)]
    fn emit_ir_math_unary(
        &mut self,
        arena: &IrArena<'_>,
        math_op: u32,
        obj_ast: &Expr,
        prop: &MemberProp,
        arg: IrId,
        _args: &[crate::ast::CallArg],
        want: ValRepr,
    ) -> CompileResult<()> {
        let mark_outer = self.save_temps();
        let fast_ok = self.alloc_i32_temp();
        // Reserve slow-path receiver/callee slots without forcing lazy-frame
        // materialization on the fast path.
        let this_slot = self.alloc_raw_slot();
        let callee_slot = self.alloc_raw_slot();

        // Snapshot `fast_math_valid` and resolve `Math.<op>` BEFORE evaluating
        // `arg` (ECMA-262 call order) so `arg` is always compiled once in O(N).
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

        if want == ValRepr::Float64 && arena.get(arg).flags.is_definitely_number() {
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

        self.body.local_get(arg_val);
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
            self.emit_deliver_local(res_loc, want);
            self.free_i64_temp(res_loc);
        }
        Ok(())
    }
}

#[inline]
pub(super) fn emit_i32_bitop(body: &mut crate::wasm_emit::FuncBody, op: BinOp) {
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

#[cfg(test)]
mod tests {
    use crate::compiler::compile_program_portable;
    use crate::parser::parse_program;

    fn compile_wasm_len(label: &str, src: &str) -> usize {
        let prog = parse_program(src, false).unwrap_or_else(|e| panic!("{label} parse: {e:?}"));
        compile_program_portable(0, &prog)
            .unwrap_or_else(|e| panic!("{label} compile: {e:?}"))
            .wasm
            .len()
    }

    #[test]
    fn nested_direct_calls_linear_size() {
        // Depth 24 (2^24 copies if exponential) for direct/arith/math and 20
        // for JSX-like `h("div", {c: ...})`; previously trapped at depth 15.
        let mut direct = String::from("0");
        let mut arith = String::from("0");
        let mut math = String::from("16");
        for _ in 0..24 {
            direct = format!("f({direct})");
            arith = format!("f(1 + {arith})");
            math = format!("Math.sqrt({math})");
        }
        let mut jsx = String::from("0");
        for _ in 0..20 {
            jsx = format!("h(\"div\", {{c: {jsx}}})");
        }
        let s_direct =
            format!("(function(){{ function f(x){{ return x + 1; }} return {direct}; }})();");
        let s_jsx = format!("(function(){{ function h(t, p){{ return p; }} return {jsx}; }})();");
        let s_arith =
            format!("(function(){{ function f(x){{ return x + 1; }} return {arith}; }})();");
        let s_math = format!("(function(){{ return {math}; }})();");

        for (label, src) in [
            ("direct", s_direct),
            ("jsx", s_jsx),
            ("arith", s_arith),
            ("math", s_math),
        ] {
            let len = compile_wasm_len(label, &src);
            assert!(
                len < 32_768,
                "{label} nested calls blew up WASM size to {len} bytes"
            );
        }
    }

    /// Reads `num_slots` from the `i32.const <num_slots>; local.set 16`
    /// prologue of the first suspendable function in `wasm`.
    fn first_gen_num_slots(wasm: &[u8]) -> u32 {
        // Scan code section (id = 10) function bodies for `0x41 <sleb128> 0x21 0x10`.
        let mut i = 8usize;
        while i < wasm.len() {
            let sec_id = wasm[i];
            i += 1;
            let (sec_len, shift) = read_uleb(&wasm[i..]);
            i += shift;
            let sec_end = i + sec_len as usize;
            if sec_id == 10 {
                let (fn_cnt, s) = read_uleb(&wasm[i..sec_end]);
                let mut p = i + s;
                for _ in 0..fn_cnt {
                    let (body_len, bs) = read_uleb(&wasm[p..sec_end]);
                    p += bs;
                    let body_end = p + body_len as usize;
                    // Skip local declarations.
                    let (decl_cnt, ds) = read_uleb(&wasm[p..body_end]);
                    let mut q = p + ds;
                    for _ in 0..decl_cnt {
                        let (_, cs) = read_uleb(&wasm[q..body_end]);
                        q += cs + 1; // count + valtype
                    }
                    if q < body_end && wasm[q] == 0x41 {
                        let (val, vs) = read_sleb(&wasm[q + 1..body_end]);
                        let after = q + 1 + vs;
                        if after + 1 < body_end && wasm[after] == 0x21 && wasm[after + 1] == 0x10 {
                            return val as u32;
                        }
                    }
                    p = body_end;
                }
            }
            i = sec_end;
        }
        panic!("no suspendable function prologue found in WASM module");
    }

    fn read_uleb(bytes: &[u8]) -> (u64, usize) {
        let mut res = 0u64;
        let mut shift = 0u32;
        for (idx, &b) in bytes.iter().enumerate() {
            res |= u64::from(b & 0x7F) << shift;
            if (b & 0x80) == 0 {
                return (res, idx + 1);
            }
            shift += 7;
        }
        panic!("truncated uleb128");
    }

    fn read_sleb(bytes: &[u8]) -> (i64, usize) {
        let mut res = 0i64;
        let mut shift = 0u32;
        for (idx, &b) in bytes.iter().enumerate() {
            res |= i64::from(b & 0x7F) << shift;
            shift += 7;
            if (b & 0x80) == 0 {
                if shift < 64 && (b & 0x40) != 0 {
                    res |= !0i64 << shift;
                }
                return (res, idx + 1);
            }
        }
        panic!("truncated sleb128");
    }

    #[test]
    fn suspendable_frame_compact() {
        // 1. Async function with 60 `s = s + c * 2 - c;` statements (captured `c`).
        let mut body = String::from("let s = 0;");
        for _ in 0..60 {
            body.push_str("s = s + c * 2 - c;");
        }
        body.push_str("return n > 0 ? await f(n - 1) : s;");
        let src_async =
            format!("(function(){{ let c = 3; async function f(n){{ {body} }} return f; }})();");
        let prog = parse_program(&src_async, false).expect("parse async");
        let slots_async =
            first_gen_num_slots(&compile_program_portable(0, &prog).expect("compile").wasm);
        assert!(
            slots_async <= 460,
            "async frame bloated to {slots_async} slots (expected <= 460)"
        );

        // 2. Generator with a 30-case switch (cold cmp must reuse existing slots;
        //    each `yield k` stmt uses 2 slots -> ~69 total vs ~159 with 3 leaked cmp slots/case).
        let mut cases = String::new();
        for k in 0..30 {
            cases.push_str(&format!("case {k}: yield {k}; break;"));
        }
        let src_switch = format!("function* g(x){{ switch(x){{ {cases} }} }}");
        let prog = parse_program(&src_switch, false).expect("parse switch");
        let slots_switch =
            first_gen_num_slots(&compile_program_portable(0, &prog).expect("compile").wasm);
        assert!(
            slots_switch <= 75,
            "generator switch frame bloated to {slots_switch} slots (expected <= 75)"
        );

        // 3. Generator with 40 unary negations of captured variable.
        let mut negs = String::from("let s = 0;");
        for _ in 0..40 {
            negs.push_str("s = -c;");
        }
        negs.push_str("yield s;");
        let src_neg =
            format!("(function(){{ let c = 5; function* g(){{ {negs} }} return g; }})();");
        let prog = parse_program(&src_neg, false).expect("parse neg");
        let slots_neg =
            first_gen_num_slots(&compile_program_portable(0, &prog).expect("compile").wasm);
        assert!(
            slots_neg <= 60,
            "generator unary neg frame bloated to {slots_neg} slots (expected <= 60)"
        );
    }

    #[test]
    fn long_expr_chains_and_depth_guard() {
        // 1. Fluent method chain `b.b(1).b(1)...` (800 calls).
        let mut method_chain = String::from("let b = { b(x) { return this; } }; return b");
        for _ in 0..800 {
            method_chain.push_str(".b(1)");
        }
        let s_method = format!("(function(){{ {method_chain}; }})();");

        // 2. Logical chain `b===2 || b===2 || ...` (1500 terms).
        let mut logic_chain = String::from("b===2");
        for _ in 1..1500 {
            logic_chain.push_str("||b===2");
        }
        let s_logic = format!("(function(b){{ return {logic_chain}; }})(0);");

        // 3. Arithmetic chain `0+b+b+...` (1500 terms).
        let mut add_chain = String::from("0");
        for _ in 0..1500 {
            add_chain.push_str("+b");
        }
        let s_add = format!("(function(b){{ return {add_chain}; }})(1);");

        // 4. String concat chain `""+b+"x"+b+"x"...` (800 pairs).
        let mut str_chain = String::from("\"\"");
        for _ in 0..800 {
            str_chain.push_str("+b+\"x\"");
        }
        let s_str = format!("(function(b){{ return {str_chain}; }})(\"a\");");

        for (label, src) in [
            ("method_chain", s_method),
            ("logic_chain", s_logic),
            ("add_chain", s_add),
            ("str_chain", s_str),
        ] {
            let len = compile_wasm_len(label, &src);
            assert!(len > 0, "{label} produced empty WASM");
        }

        // 5. All postfix chain shapes (Map.set, Set.add, Promise.then, String.slice,
        //    4+ args, spread args, computed a[0][0], optional ?., curried f()(),
        //    and async/generator method chains) compile in O(1) stack.
        let mut map_set = String::from("new Map()");
        let mut set_add = String::from("new Set()");
        let mut prom_then = String::from("Promise.resolve(0)");
        let mut str_slice = String::from("\"abcdefgh\"");
        let mut wide_args = String::from("b");
        let mut spread_args = String::from("b");
        let mut elem_chain = String::from("a");
        let mut opt_chain = String::from("a");
        let mut curried = String::from("f");
        let mut async_chain = String::from("b");
        for _ in 0..300 {
            map_set.push_str(".set(1,2)");
            set_add.push_str(".add(1)");
            prom_then.push_str(".then(x=>x)");
            str_slice.push_str(".slice(0,8)");
            wide_args.push_str(".m(1,2,3,4)");
            spread_args.push_str(".m(...xs)");
            elem_chain.push_str("[0]");
            opt_chain.push_str("?.p");
            curried.push_str("()");
            async_chain.push_str(".b(1)");
        }
        for (label, src) in [
            ("map_set", format!("(function(){{ return {map_set}; }})();")),
            ("set_add", format!("(function(){{ return {set_add}; }})();")),
            (
                "prom_then",
                format!("(function(){{ return {prom_then}; }})();"),
            ),
            (
                "str_slice",
                format!("(function(){{ return {str_slice}; }})();"),
            ),
            (
                "wide_args",
                format!("(function(b){{ return {wide_args}; }});"),
            ),
            (
                "spread_args",
                format!("(function(b,xs){{ return {spread_args}; }});"),
            ),
            (
                "elem_chain",
                format!("(function(a){{ return {elem_chain}; }});"),
            ),
            (
                "opt_chain",
                format!("(function(a){{ return {opt_chain}; }});"),
            ),
            ("curried", format!("(function(f){{ return {curried}; }});")),
            (
                "async_chain",
                format!("(async function(b){{ return {async_chain}; }});"),
            ),
        ] {
            let len = compile_wasm_len(label, &src);
            assert!(len > 0, "{label} produced empty WASM");
        }

        // 6. Genuine non-flattened deep binary recursion (`let n=0; n|0|0|...`, 200 deep)
        //    must still fail with a catchable RangeError rather than overflowing.
        let mut bit_chain = String::from("n");
        for _ in 0..200 {
            bit_chain.push_str("|0");
        }
        let s_bit = format!("(function(){{ let n = 0; return {bit_chain}; }});");
        let prog = parse_program(&s_bit, false).expect("parse bit chain");
        let err = compile_program_portable(0, &prog)
            .err()
            .expect("expected depth RangeError");
        assert_eq!(err.kind, crate::error::CompileErrorKind::Range);
    }
}
