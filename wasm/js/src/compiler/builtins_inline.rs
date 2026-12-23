//! Inline WASM fast paths for hot built-in methods (`Map.prototype.*`,
//! `Set.prototype.*`, `Promise.prototype.then`, `Array.prototype.push`,
//! `String.prototype.{charCodeAt,slice,indexOf}`).

use crate::ast::{Expr, MemberProp};
use crate::error::CompileResult;
use crate::value::{
    TAG_OBJECT, TAG_STRING, V_BOOL_FALSE, V_EMPTY, V_I32_LO, V_INT_BIAS, V_INT_LO, V_TAG_BASE,
    V_UNDEFINED,
};

use super::{FuncCompiler, P_RT};

impl<'a, 'b> FuncCompiler<'a, 'b> {
    // -----------------------------------------------------------------------
    // Inline `Map.prototype.*`, `Set.prototype.*`, and `Promise.prototype.then`
    // Fast Paths (single-evaluation arguments; no exponential AST duplication)
    // -----------------------------------------------------------------------

    /// Sets `out_flag` to `1` iff `obj_val` is a plain (`shape == 0`) object of
    /// `kind_tag` whose prototype matches `*(rt + fast_proto_off)`, else `0`.
    fn emit_check_plain_builtin_obj(
        &mut self,
        obj_val: u32,
        kind_tag: u32,
        fast_proto_off: u32,
        out_flag: u32,
    ) {
        self.body.i32_const(0);
        self.body.local_set(out_flag);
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
        self.body.i32_const(kind_tag as i32);
        self.body.i32_eq();
        self.body.local_get(self.l_tmp_i32_a);
        self.body.i32_load(2, crate::gc::OBJ_OFF_SHAPE);
        self.body.i32_eqz();
        self.body.i32_and();
        self.body.local_get(self.l_tmp_i32_a);
        self.body.i32_load(2, crate::gc::OBJ_OFF_PROTO_RAW);
        self.body.local_get(P_RT);
        self.body.i32_load(2, fast_proto_off);
        self.body.i32_eq();
        self.body.i32_and();
        self.body.local_set(out_flag);
        self.body.end();
    }

    /// When `fast_kind == 0`, resolves `obj[prop]` into `(this_slot, callee_slot)`
    /// BEFORE argument evaluation, preserving strict ECMA-262 evaluation order
    /// and keeping `(this_slot, callee_slot)` GC-rooted across argument expressions.
    fn emit_resolve_slow_method_if_zero(
        &mut self,
        fast_kind: u32,
        obj_val: u32,
        prop: &MemberProp,
        this_slot: u32,
        callee_slot: u32,
    ) -> CompileResult<()> {
        self.body.local_get(fast_kind);
        self.body.i32_eqz();
        self.body.if_void();
        self.wasm_depth += 1;
        self.emit_ensure_lazy_frame();
        self.body.local_get(self.l_faddr);
        self.body.local_get(obj_val);
        self.body.i64_store(3, this_slot * 8);
        self.emit_member_get(this_slot, prop, callee_slot)?;
        self.body.end();
        self.wasm_depth -= 1;
        Ok(())
    }

    /// Invokes a pre-resolved `(callee_slot, this_slot)` method with already-
    /// evaluated `i64` argument locals, avoiding duplicate argument compilation.
    fn emit_slow_method_call_with_vals(
        &mut self,
        callee_slot: u32,
        this_slot: u32,
        arg_vals: &[u32],
        res_loc: Option<u32>,
    ) {
        let mark_call = self.save_temps();
        let argc = arg_vals.len() as u32;
        let args_base = self.alloc_temp_block(argc.max(1));
        let d_slot = self.alloc_slot();
        for (i, &val_loc) in arg_vals.iter().enumerate() {
            self.body.local_get(self.l_faddr);
            self.body.local_get(val_loc);
            self.body.i64_store(3, (args_base + i as u32) * 8);
        }
        self.emit_call_fast(callee_slot, this_slot, args_base, argc, d_slot);
        if let Some(dst) = res_loc {
            self.body.local_get(self.l_faddr);
            self.body.i64_load(3, d_slot * 8);
            self.body.local_set(dst);
        }
        self.restore_temps(mark_call);
    }

    pub(super) fn emit_map_get_fast_val(
        &mut self,
        obj: &Expr,
        prop: &MemberProp,
        key_expr: &Expr,
        res_loc: Option<u32>,
    ) -> CompileResult<()> {
        let mark = self.save_temps();
        let obj_val = self.alloc_i64_temp();
        let key_val = self.alloc_i64_temp();
        let fast_kind = self.alloc_i32_temp();
        let this_slot = self.alloc_slot();
        let callee_slot = self.alloc_slot();

        self.compile_expr_i64(obj)?;
        self.body.local_set(obj_val);
        if !self.expr_cannot_gc(key_expr) && !self.expr_is_const_local(obj) {
            self.emit_root_i64_across_gc(obj_val);
        }
        self.emit_check_plain_builtin_obj(
            obj_val,
            crate::gc::OBJ_KIND_MAP,
            crate::gc::RT_OFF_FAST_MAP_PROTO,
            fast_kind,
        );
        self.emit_resolve_slow_method_if_zero(fast_kind, obj_val, prop, this_slot, callee_slot)?;

        self.compile_expr_i64(key_expr)?;
        self.body.local_set(key_val);

        self.body.local_get(fast_kind);
        self.body.if_void();
        self.wasm_depth += 1;
        let f_get = self.mc.import_rt(crate::rt_abi::RtFn::MapGetFast);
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
        self.body.else_op();
        self.emit_slow_method_call_with_vals(callee_slot, this_slot, &[key_val], res_loc);
        self.body.end();
        self.wasm_depth -= 1;

        self.free_i32_temp(fast_kind);
        self.free_i64_temp(key_val);
        self.free_i64_temp(obj_val);
        self.restore_temps(mark);
        Ok(())
    }

    pub(super) fn emit_map_set_fast_val(
        &mut self,
        obj: &Expr,
        prop: &MemberProp,
        key_expr: &Expr,
        val_expr: &Expr,
        res_loc: Option<u32>,
    ) -> CompileResult<()> {
        let mark = self.save_temps();
        let obj_val = self.alloc_i64_temp();
        let key_val = self.alloc_i64_temp();
        let val_loc = self.alloc_i64_temp();
        let fast_kind = self.alloc_i32_temp();
        let this_slot = self.alloc_slot();
        let callee_slot = self.alloc_slot();

        self.compile_expr_i64(obj)?;
        self.body.local_set(obj_val);
        let args_can_gc = !self.expr_cannot_gc(key_expr) || !self.expr_cannot_gc(val_expr);
        if args_can_gc && !self.expr_is_const_local(obj) {
            self.emit_root_i64_across_gc(obj_val);
        }
        self.emit_check_plain_builtin_obj(
            obj_val,
            crate::gc::OBJ_KIND_MAP,
            crate::gc::RT_OFF_FAST_MAP_PROTO,
            fast_kind,
        );
        self.emit_resolve_slow_method_if_zero(fast_kind, obj_val, prop, this_slot, callee_slot)?;

        self.compile_expr_i64(key_expr)?;
        self.body.local_set(key_val);
        if !self.expr_cannot_gc(val_expr) && !self.expr_is_const_local(key_expr) {
            self.emit_root_i64_across_gc(key_val);
        }
        self.compile_expr_i64(val_expr)?;
        self.body.local_set(val_loc);

        self.body.local_get(fast_kind);
        self.body.if_void();
        self.wasm_depth += 1;
        let f_set = self.mc.import_rt(crate::rt_abi::RtFn::MapSetFast);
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
        self.body.else_op();
        self.emit_slow_method_call_with_vals(callee_slot, this_slot, &[key_val, val_loc], res_loc);
        self.body.end();
        self.wasm_depth -= 1;

        self.free_i32_temp(fast_kind);
        self.free_i64_temp(val_loc);
        self.free_i64_temp(key_val);
        self.free_i64_temp(obj_val);
        self.restore_temps(mark);
        Ok(())
    }

    pub(super) fn emit_set_add_fast_val(
        &mut self,
        obj: &Expr,
        prop: &MemberProp,
        key_expr: &Expr,
        res_loc: Option<u32>,
    ) -> CompileResult<()> {
        let mark = self.save_temps();
        let obj_val = self.alloc_i64_temp();
        let key_val = self.alloc_i64_temp();
        let fast_kind = self.alloc_i32_temp();
        let this_slot = self.alloc_slot();
        let callee_slot = self.alloc_slot();

        self.compile_expr_i64(obj)?;
        self.body.local_set(obj_val);
        if !self.expr_cannot_gc(key_expr) && !self.expr_is_const_local(obj) {
            self.emit_root_i64_across_gc(obj_val);
        }
        self.emit_check_plain_builtin_obj(
            obj_val,
            crate::gc::OBJ_KIND_SET,
            crate::gc::RT_OFF_FAST_SET_PROTO,
            fast_kind,
        );
        self.emit_resolve_slow_method_if_zero(fast_kind, obj_val, prop, this_slot, callee_slot)?;

        self.compile_expr_i64(key_expr)?;
        self.body.local_set(key_val);

        self.body.local_get(fast_kind);
        self.body.if_void();
        self.wasm_depth += 1;
        let f_add = self.mc.import_rt(crate::rt_abi::RtFn::SetAddFast);
        self.body.local_get(P_RT);
        self.body.local_get(obj_val);
        self.body.i32_wrap_i64();
        self.body.local_get(key_val);
        self.body.call(f_add);
        if let Some(dst) = res_loc {
            self.body.local_get(obj_val);
            self.body.local_set(dst);
        }
        self.body.else_op();
        self.emit_slow_method_call_with_vals(callee_slot, this_slot, &[key_val], res_loc);
        self.body.end();
        self.wasm_depth -= 1;

        self.free_i32_temp(fast_kind);
        self.free_i64_temp(key_val);
        self.free_i64_temp(obj_val);
        self.restore_temps(mark);
        Ok(())
    }

    pub(super) fn emit_map_set_bool_fast_val(
        &mut self,
        obj: &Expr,
        prop: &MemberProp,
        key_expr: &Expr,
        is_delete: bool,
        res_loc: Option<u32>,
    ) -> CompileResult<()> {
        let mark = self.save_temps();
        let obj_val = self.alloc_i64_temp();
        let key_val = self.alloc_i64_temp();
        let kind_tmp = self.alloc_i32_temp();
        let this_slot = self.alloc_slot();
        let callee_slot = self.alloc_slot();

        self.compile_expr_i64(obj)?;
        self.body.local_set(obj_val);
        if !self.expr_cannot_gc(key_expr) && !self.expr_is_const_local(obj) {
            self.emit_root_i64_across_gc(obj_val);
        }

        // `kind_tmp = 1` if plain intact Map, `2` if plain intact Set, else `0`.
        self.body.i32_const(0);
        self.body.local_set(kind_tmp);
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
        self.body.i32_eqz();
        self.body.if_void();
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
        self.body.end();
        self.body.end();

        self.emit_resolve_slow_method_if_zero(kind_tmp, obj_val, prop, this_slot, callee_slot)?;

        self.compile_expr_i64(key_expr)?;
        self.body.local_set(key_val);

        self.body.local_get(kind_tmp);
        self.body.if_void();
        self.wasm_depth += 1;
        let map_fn = if is_delete {
            crate::rt_abi::RtFn::MapDeleteFast
        } else {
            crate::rt_abi::RtFn::MapHasFast
        };
        let set_fn = if is_delete {
            crate::rt_abi::RtFn::SetDeleteFast
        } else {
            crate::rt_abi::RtFn::SetHasFast
        };
        let f_map = self.mc.import_rt(map_fn);
        let f_set = self.mc.import_rt(set_fn);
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
        self.body.else_op();
        self.emit_slow_method_call_with_vals(callee_slot, this_slot, &[key_val], res_loc);
        self.body.end();
        self.wasm_depth -= 1;

        self.free_i32_temp(kind_tmp);
        self.free_i64_temp(key_val);
        self.free_i64_temp(obj_val);
        self.restore_temps(mark);
        Ok(())
    }

    pub(super) fn emit_promise_then_fast_val(
        &mut self,
        obj: &Expr,
        prop: &MemberProp,
        ful_expr: &Expr,
        rej_expr: Option<&Expr>,
        res_loc: Option<u32>,
    ) -> CompileResult<()> {
        let mark = self.save_temps();
        let obj_val = self.alloc_i64_temp();
        let ful_val = self.alloc_i64_temp();
        let rej_val = self.alloc_i64_temp();
        let out_tmp = self.alloc_i64_temp();
        let fast_kind = self.alloc_i32_temp();
        let this_slot = self.alloc_slot();
        let callee_slot = self.alloc_slot();

        self.compile_expr_i64(obj)?;
        self.body.local_set(obj_val);
        let args_can_gc =
            !self.expr_cannot_gc(ful_expr) || rej_expr.is_some_and(|e| !self.expr_cannot_gc(e));
        if args_can_gc && !self.expr_is_const_local(obj) {
            self.emit_root_i64_across_gc(obj_val);
        }
        self.emit_check_plain_builtin_obj(
            obj_val,
            crate::gc::OBJ_KIND_PROMISE,
            crate::gc::RT_OFF_FAST_PROMISE_PROTO,
            fast_kind,
        );
        self.emit_resolve_slow_method_if_zero(fast_kind, obj_val, prop, this_slot, callee_slot)?;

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

        self.body.local_get(fast_kind);
        self.body.if_void();
        self.wasm_depth += 1;
        let f_then = self.mc.import_rt(crate::rt_abi::RtFn::PromiseThenFast);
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
        self.body.else_op();
        if rej_expr.is_some() {
            self.emit_slow_method_call_with_vals(
                callee_slot,
                this_slot,
                &[ful_val, rej_val],
                res_loc,
            );
        } else {
            self.emit_slow_method_call_with_vals(callee_slot, this_slot, &[ful_val], res_loc);
        }
        self.body.end();
        self.wasm_depth -= 1;

        self.free_i32_temp(fast_kind);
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
    pub(super) fn emit_array_push_fast_val(
        &mut self,
        obj: &Expr,
        prop: &MemberProp,
        arg_expr: &Expr,
        res_loc: Option<u32>,
    ) -> CompileResult<()> {
        let mark = self.save_temps();
        let obj_val = self.alloc_i64_temp();
        let val_loc = self.alloc_i64_temp();
        let fast_kind = self.alloc_i32_temp();
        let this_slot = self.alloc_slot();
        let callee_slot = self.alloc_slot();

        self.compile_expr_i64(obj)?;
        self.body.local_set(obj_val);
        let need_root = !self.expr_cannot_gc(arg_expr);
        if need_root && !self.expr_is_const_local(obj) {
            self.emit_root_i64_across_gc(obj_val);
        }

        // 1. Check receiver is a plain writable Array inheriting intact `Array.prototype`
        //    BEFORE evaluating `arg_expr`.
        self.body.i32_const(0);
        self.body.local_set(fast_kind);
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
        self.body.local_set(fast_kind);
        self.body.end();

        self.emit_resolve_slow_method_if_zero(fast_kind, obj_val, prop, this_slot, callee_slot)?;

        // 2. Evaluate `arg_expr` exactly once.
        self.compile_expr_i64(arg_expr)?;
        self.body.local_set(val_loc);

        // 3. Dispatch inline fast path vs pre-resolved generic method call.
        self.body.local_get(fast_kind);
        self.body.if_void();
        self.wasm_depth += 1;

        self.body.block_void(); // $fast_done
        self.wasm_depth += 1;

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
        self.emit_obj_gc_barrier_ptr(self.l_tmp_i32_a, val_loc);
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
        self.body.br(2); // exits $fallback (0), len<cap if (1), $fast_done (2)
        self.body.end(); // $fallback
        self.body.end(); // len<cap if

        // Intrinsic fallback (capacity growth or post-arg freeze/seal).
        self.emit_ensure_lazy_frame();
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
        let f_push = self.mc.import_rt(crate::rt_abi::RtFn::ArrayPushIntrinsic);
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

        self.body.end(); // $fast_done
        self.wasm_depth -= 1;

        self.body.else_op();
        self.emit_slow_method_call_with_vals(callee_slot, this_slot, &[val_loc], res_loc);
        self.body.end(); // fast_kind if
        self.wasm_depth -= 1;

        self.free_i32_temp(fast_kind);
        self.free_i64_temp(val_loc);
        self.free_i64_temp(obj_val);
        self.restore_temps(mark);
        Ok(())
    }

    /// Inline `str.charCodeAt(idx)` fast path reading ASCII (`u8`) or WTF-16 (`u16`)
    /// code units directly from `StringArena`, guarded by `rt.fast_string_valid`.
    pub(super) fn emit_str_char_code_at_fast_val(
        &mut self,
        obj: &Expr,
        prop: &MemberProp,
        idx_expr: &Expr,
        res_loc: u32,
    ) -> CompileResult<()> {
        let mark = self.save_temps();
        let obj_val = self.alloc_i64_temp();
        let idx_val = self.alloc_i64_temp();
        let fast_kind = self.alloc_i32_temp();
        let this_slot = self.alloc_slot();
        let callee_slot = self.alloc_slot();

        self.compile_expr_i64(obj)?;
        self.body.local_set(obj_val);
        if !self.expr_cannot_gc(idx_expr) && !self.expr_is_const_local(obj) {
            self.emit_root_i64_across_gc(obj_val);
        }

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
        self.body.local_set(fast_kind);

        self.emit_resolve_slow_method_if_zero(fast_kind, obj_val, prop, this_slot, callee_slot)?;

        let unboxed_idx = self.expr_is_unboxed_int(idx_expr);
        if unboxed_idx {
            self.compile_expr_int64(idx_expr)?;
            self.body.local_set(idx_val);
        } else {
            self.compile_expr_i64(idx_expr)?;
            self.body.local_set(idx_val);
        }

        self.body.local_get(fast_kind);
        self.body.if_void();
        self.wasm_depth += 1;

        self.body.block_void(); // $fast_done
        self.wasm_depth += 1;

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
        self.body.br(1); // exits in-bounds if (0), $fast_done (1)
        self.body.end();

        // Intrinsic fallback (OOB -> NaN, non-int coercion).
        self.emit_ensure_lazy_frame();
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
        let f_cc = self.mc.import_rt(crate::rt_abi::RtFn::StrCharCodeAt);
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

        self.body.end(); // $fast_done
        self.wasm_depth -= 1;

        self.body.else_op();
        if unboxed_idx {
            self.body.local_get(idx_val);
            self.body.i64_const(V_INT_BIAS as i64);
            self.body.i64_add();
            self.body.local_set(idx_val);
        }
        self.emit_slow_method_call_with_vals(callee_slot, this_slot, &[idx_val], Some(res_loc));
        self.body.end(); // fast_kind if
        self.wasm_depth -= 1;

        self.free_i32_temp(fast_kind);
        self.free_i64_temp(idx_val);
        self.free_i64_temp(obj_val);
        self.restore_temps(mark);
        Ok(())
    }

    /// Direct `str.slice(start, end)` fast path guarded by `rt.fast_string_valid`.
    pub(super) fn emit_str_slice_fast_val(
        &mut self,
        obj: &Expr,
        prop: &MemberProp,
        start_expr: &Expr,
        end_expr: &Expr,
        res_loc: u32,
    ) -> CompileResult<()> {
        let mark = self.save_temps();
        let fast_kind = self.alloc_i32_temp();
        self.emit_ensure_lazy_frame();
        let s_slot = self.alloc_slot();
        let callee_slot = self.alloc_slot();
        let args_base = self.alloc_temp_block(2);
        let d_slot = self.alloc_slot();

        self.compile_expr_i64(obj)?;
        self.body.local_set(self.l_tmp_i64_a);
        self.body.local_get(self.l_faddr);
        self.body.local_get(self.l_tmp_i64_a);
        self.body.i64_store(3, s_slot * 8);

        self.body.local_get(self.l_faddr);
        self.body.i32_load(2, s_slot * 8 + 4);
        self.body.i32_const(TAG_STRING as i32);
        self.body.i32_eq();
        self.body.local_get(P_RT);
        self.body.i32_load(2, crate::gc::RT_OFF_FAST_STRING_VALID);
        self.body.i32_const(0);
        self.body.i32_ne();
        self.body.i32_and();
        self.body.local_set(fast_kind);

        self.body.local_get(fast_kind);
        self.body.i32_eqz();
        self.body.if_void();
        self.wasm_depth += 1;
        self.emit_member_get(s_slot, prop, callee_slot)?;
        self.body.end();
        self.wasm_depth -= 1;

        self.compile_expr(start_expr, args_base)?;
        self.compile_expr(end_expr, args_base + 1)?;

        self.body.local_get(fast_kind);
        self.body.if_void();
        self.wasm_depth += 1;
        let f_sl = self.mc.import_rt(crate::rt_abi::RtFn::StrSlice);
        self.body.local_get(P_RT);
        self.emit_abs_slot(s_slot);
        self.emit_abs_slot(args_base);
        self.emit_abs_slot(args_base + 1);
        self.emit_abs_slot(d_slot);
        self.body.call(f_sl);
        self.emit_check_throw();
        self.body.else_op();
        self.emit_call_fast(callee_slot, s_slot, args_base, 2, d_slot);
        self.body.end();
        self.wasm_depth -= 1;

        self.body.local_get(self.l_faddr);
        self.body.i64_load(3, d_slot * 8);
        self.body.local_set(res_loc);

        self.free_i32_temp(fast_kind);
        self.restore_temps(mark);
        Ok(())
    }

    /// Direct `str.indexOf(needle)` fast path guarded by `rt.fast_string_valid`.
    pub(super) fn emit_str_index_of_fast_val(
        &mut self,
        obj: &Expr,
        prop: &MemberProp,
        needle_expr: &Expr,
        res_loc: u32,
    ) -> CompileResult<()> {
        let mark = self.save_temps();
        let fast_kind = self.alloc_i32_temp();
        self.emit_ensure_lazy_frame();
        let s_slot = self.alloc_slot();
        let callee_slot = self.alloc_slot();
        let args_base = self.alloc_temp_block(1);
        let d_slot = self.alloc_slot();

        self.compile_expr_i64(obj)?;
        self.body.local_set(self.l_tmp_i64_a);
        self.body.local_get(self.l_faddr);
        self.body.local_get(self.l_tmp_i64_a);
        self.body.i64_store(3, s_slot * 8);

        self.body.local_get(self.l_faddr);
        self.body.i32_load(2, s_slot * 8 + 4);
        self.body.i32_const(TAG_STRING as i32);
        self.body.i32_eq();
        self.body.local_get(P_RT);
        self.body.i32_load(2, crate::gc::RT_OFF_FAST_STRING_VALID);
        self.body.i32_const(0);
        self.body.i32_ne();
        self.body.i32_and();
        self.body.local_set(fast_kind);

        self.body.local_get(fast_kind);
        self.body.i32_eqz();
        self.body.if_void();
        self.wasm_depth += 1;
        self.emit_member_get(s_slot, prop, callee_slot)?;
        self.body.end();
        self.wasm_depth -= 1;

        self.compile_expr(needle_expr, args_base)?;

        self.body.local_get(fast_kind);
        self.body.if_void();
        self.wasm_depth += 1;
        let f_io = self.mc.import_rt(crate::rt_abi::RtFn::StrIndexOf);
        self.body.local_get(P_RT);
        self.emit_abs_slot(s_slot);
        self.emit_abs_slot(args_base);
        self.emit_abs_slot(d_slot);
        self.body.call(f_io);
        self.emit_check_throw();
        self.body.else_op();
        self.emit_call_fast(callee_slot, s_slot, args_base, 1, d_slot);
        self.body.end();
        self.wasm_depth -= 1;

        self.body.local_get(self.l_faddr);
        self.body.i64_load(3, d_slot * 8);
        self.body.local_set(res_loc);

        self.free_i32_temp(fast_kind);
        self.restore_temps(mark);
        Ok(())
    }
}
