//! Register-backed WASM micro-emitters for `JsEnv` hop-0 access, same-script
//! fast register-ABI calls, property IC fast paths (with CSE), dense array
//! element fast paths, global lexical cells, and inline binary/comparison ops.

use crate::ast::{AssignOp, BinOp, CallArg, Expr, MemberProp};
use crate::value::{
    TAG_OBJECT, TAG_STRING, TAG_UNDEFINED, V_BOOL_FALSE, V_BOOL_TRUE, V_EMPTY, V_I32_LO,
    V_INT_BIAS, V_INT_LO, V_TAG_BASE, V_UNDEFINED,
};

use super::expr::binop_code;
use super::{ABRUPT_THROW, CompileResult, FuncCompiler, P_RT, SymRef};

impl<'a, 'b> FuncCompiler<'a, 'b> {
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
        let f = self.mc.import_rt(crate::rt_abi::RtFn::EnvGet);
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
        let f = self.mc.import_rt(crate::rt_abi::RtFn::EnvSet);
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
    pub(super) fn try_emit_fast_reg_call_val(
        &mut self,
        full_expr: &Expr,
        callee: &Expr,
        args: &[CallArg],
        res_loc: Option<u32>,
    ) -> CompileResult<bool> {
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
        self.emit_call_helper(
            crate::rt_abi::RtFn::Call,
            callee_slot,
            this_slot,
            args_base,
            argc,
            dst,
        );
        self.emit_check_throw();

        self.body.end(); // $done
        self.wasm_depth -= 1;
    }

    // -----------------------------------------------------------------------
    // Register-backed IC, Array, Binary, Comparison & Truthiness Emitters
    // -----------------------------------------------------------------------

    pub(super) fn emit_to_bool_i32_local(&mut self, val_loc: u32) {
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
        let f_to_bool = self.mc.import_rt(crate::rt_abi::RtFn::ToBool);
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

    pub(super) fn emit_get_prop_ic_val_cse(
        &mut self,
        obj: &Expr,
        name: &str,
        res_loc: u32,
    ) -> CompileResult<()> {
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
        let f = self.mc.import_rt(crate::rt_abi::RtFn::GetPropIc);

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

    pub(super) fn emit_set_prop_ic_val_cse(
        &mut self,
        obj_val: u32,
        cse: Option<(u32, u32, u32, Option<u32>)>,
        sym: SymRef,
        val_loc: u32,
    ) {
        let Some((var_loc, shape_loc, slots_base_loc, set_addr)) = cse else {
            self.emit_set_prop_ic_val(obj_val, sym, val_loc);
            return;
        };

        let ic = self.mc.alloc_prop_ic();
        self.used_prop_ic = true;
        let ic_off = ic * crate::gc::FAST_IC_STRIDE;

        self.body.block_void();
        self.wasm_depth += 1;

        // Guard CSE fast paths and cache population with `obj_val == var_loc`:
        // if RHS rebound `var_loc` (e.g. `a.x = (a = b, a.x + 1)`), `var_loc`'s
        // cached shape/slots belong to `b`, NOT `obj_val` (`old_a`), so we must
        // write to `obj_val` without touching `var_loc`'s CSE cache.
        self.body.local_get(obj_val);
        self.body.local_get(var_loc);
        self.body.i64_eq();
        self.body.if_void();
        self.wasm_depth += 1;

        // Fast path 0a: direct loop-invariant writable slot address.
        if let Some(addr_loc) = set_addr {
            self.body.local_get(addr_loc);
            self.body.if_void();
            self.body.local_get(addr_loc);
            self.body.local_get(val_loc);
            self.body.i64_store(3, 0);
            self.body.br(2);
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
        self.body.br(2);
        self.body.end();

        self.emit_set_prop_ic_val_inner(
            obj_val,
            sym,
            val_loc,
            ic,
            Some((shape_loc, slots_base_loc, set_addr)),
        );
        self.body.br(1);
        self.body.end();
        self.wasm_depth -= 1;

        // `var_loc` was rebound during RHS evaluation: write to captured `obj_val`
        // without consulting or populating `var_loc`'s CSE cache.
        self.emit_set_prop_ic_val_inner(obj_val, sym, val_loc, ic, None);

        self.body.end(); // $done
        self.wasm_depth -= 1;
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn emit_compound_member_assign_cse(
        &mut self,
        obj: &Expr,
        name: &str,
        bin_op: BinOp,
        right: &Expr,
        var_loc: u32,
        shape_loc: u32,
        slots_base_loc: u32,
        set_addr: Option<u32>,
    ) -> CompileResult<()> {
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
        // Register our private `slot_addr_tmp` for call/rebind invalidation so
        // ANY call, GC, freeze, delete, slot reallocation, or rebind during RHS
        // permanently zeroes `slot_addr_tmp` (unlike `shape_loc`, nothing inside
        // `right` can re-populate `slot_addr_tmp`).
        let inval_marks = self.body.save_inval_marks();
        self.body.register_call_inval(slot_addr_tmp);
        self.body.register_var_inval(var_loc, slot_addr_tmp);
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
        let rhs_res = if matches!(bin_op, BinOp::Add | BinOp::Sub | BinOp::Mul | BinOp::Div)
            && self.expr_prefers_f64(right)
        {
            let rhs_f = self.alloc_f64_temp();
            let r = self.compile_expr_f64(right);
            if r.is_ok() {
                self.body.local_set(rhs_f);
                self.emit_binop_any_f64(bin_op, cur_val, rhs_f, res_loc);
            }
            self.free_f64_temp(rhs_f);
            r
        } else {
            let r = self.compile_expr_i64(right);
            if r.is_ok() {
                self.body.local_set(rhs_val);
                self.emit_binop_val(bin_op, cur_val, rhs_val, res_loc);
            }
            r
        };
        self.body.restore_inval_marks(inval_marks);
        rhs_res?;

        // 4. Write directly only if `slot_addr_tmp` survived Step 3 un-invalidated.
        self.body.local_get(slot_addr_tmp);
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
        let f = self.mc.import_rt(crate::rt_abi::RtFn::SetPropIc);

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
                let fs = self.mc.import_rt(crate::rt_abi::RtFn::ScriptSym);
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
        let f = self.mc.import_rt(crate::rt_abi::RtFn::GetElem);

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
        let f = self.mc.import_rt(crate::rt_abi::RtFn::SetElem);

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
    pub(super) fn emit_binop_any_f64(&mut self, op: BinOp, l_val: u32, rhs_f: u32, res_loc: u32) {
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
        let f = self.mc.import_rt(crate::rt_abi::RtFn::GetElem);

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
        let f = self.mc.import_rt(crate::rt_abi::RtFn::SetElem);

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
        let f = self.mc.import_rt(crate::rt_abi::RtFn::GlobalGet);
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
        let f = self.mc.import_rt(crate::rt_abi::RtFn::GlobalSet);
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
        let f = self.mc.import_rt(crate::rt_abi::RtFn::Binop);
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
    pub(super) fn emit_cmp_i32_val(&mut self, op: BinOp, l_val: u32, r_val: u32) {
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
        let f = self.mc.import_rt(crate::rt_abi::RtFn::Binop);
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
pub(super) fn compound_fast_binop(op: AssignOp) -> Option<BinOp> {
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
pub(super) fn emit_i64_s_cmp_op(body: &mut crate::wasm_emit::FuncBody, op: BinOp) {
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
pub(super) fn emit_int50_cmp_op(body: &mut crate::wasm_emit::FuncBody, op: BinOp) {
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
pub(super) fn emit_f64_arith_op(body: &mut crate::wasm_emit::FuncBody, op: BinOp) {
    match op {
        BinOp::Add => body.f64_add(),
        BinOp::Sub => body.f64_sub(),
        BinOp::Mul => body.f64_mul(),
        BinOp::Div => body.f64_div(),
        _ => unreachable!(),
    }
}

#[inline]
pub(super) fn emit_f64_cmp_op(body: &mut crate::wasm_emit::FuncBody, op: BinOp) {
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
pub(super) fn emit_num_to_f64(body: &mut crate::wasm_emit::FuncBody, val_loc: u32) {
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
