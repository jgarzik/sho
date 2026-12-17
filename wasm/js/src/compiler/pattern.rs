//! ES6 NamedEvaluation, destructuring pattern binding, and property-key lowering.

use crate::ast::{AssignTarget, Expr, MemberProp, Pattern, PropKey};
use crate::value::TAG_UNDEFINED;

use super::capture::is_anonymous_fn_def;
use super::{ABRUPT_THROW, CtrlTarget, FuncCompiler, GenCtrlTarget, P_RT};

impl<'a, 'b> FuncCompiler<'a, 'b> {
    // -----------------------------------------------------------------------
    // ES6 NamedEvaluation & Destructuring Pattern Binding
    // -----------------------------------------------------------------------

    pub(super) fn compile_expr_named(
        &mut self,
        expr: &Expr,
        dst: u32,
        name: &str,
    ) -> Result<(), String> {
        if is_anonymous_fn_def(expr) {
            let sym = self.mc.intern_sym(name);
            self.compile_expr_named_sym(expr, dst, sym)
        } else {
            self.compile_expr(expr, dst)
        }
    }

    pub(super) fn compile_expr_named_sym(
        &mut self,
        expr: &Expr,
        dst: u32,
        sym: u32,
    ) -> Result<(), String> {
        self.compile_expr(expr, dst)?;
        if is_anonymous_fn_def(expr) {
            let f = self.mc.import_fn("js_rt_set_fn_name", 3, false);
            self.body.local_get(P_RT);
            self.emit_abs_slot(dst);
            self.body.i32_const(sym as i32);
            self.body.call(f);
        }
        Ok(())
    }

    pub(super) fn emit_default_if_undefined(
        &mut self,
        effective: u32,
        default: &Expr,
        name_hint: Option<&str>,
    ) -> Result<(), String> {
        if self.is_suspendable() {
            let eval_bb = self.new_gen_block();
            let join_bb = self.new_gen_block();
            self.body.local_get(self.l_faddr);
            self.body.i32_load(2, effective * 8 + 4);
            self.body.i32_const(TAG_UNDEFINED as i32);
            self.body.i32_eq();
            self.body.if_void();
            self.wasm_depth += 1;
            self.emit_gen_goto(eval_bb);
            self.body.else_op();
            self.emit_gen_goto(join_bb);
            self.body.end();
            self.wasm_depth -= 1;

            self.switch_gen_block(eval_bb);
            if let Some(name) = name_hint {
                self.compile_expr_named(default, effective, name)?;
            } else {
                self.compile_expr(default, effective)?;
            }
            self.emit_gen_goto(join_bb);

            self.switch_gen_block(join_bb);
        } else {
            self.body.local_get(self.l_faddr);
            self.body.i32_load(2, effective * 8 + 4);
            self.body.i32_const(TAG_UNDEFINED as i32);
            self.body.i32_eq();
            self.body.if_void();
            self.wasm_depth += 1;
            if let Some(name) = name_hint {
                self.compile_expr_named(default, effective, name)?;
            } else {
                self.compile_expr(default, effective)?;
            }
            self.body.end();
            self.wasm_depth -= 1;
        }
        Ok(())
    }

    pub(super) fn compile_pattern_bind(
        &mut self,
        pat: &Pattern,
        val_slot: u32,
        is_init: bool,
    ) -> Result<(), String> {
        match pat {
            Pattern::Ident(name) => {
                if is_init {
                    self.emit_var_init(name, val_slot)
                } else {
                    self.emit_var_set(name, val_slot)
                }
            }
            Pattern::Member { obj, prop } => self.compile_assign_target_store(
                &AssignTarget::Member {
                    obj: obj.clone(),
                    prop: prop.clone(),
                },
                val_slot,
            ),
            Pattern::Default { pat, default } => {
                // For `Pattern::Member`, evaluate target base/key BEFORE evaluating default.
                if let Pattern::Member { obj, prop } = pat.as_ref() {
                    let obj_slot = self.alloc_slot();
                    self.compile_expr(obj, obj_slot)?;
                    let key_or_priv = match prop {
                        MemberProp::Computed(key_expr) => {
                            let ks = self.alloc_slot();
                            self.compile_expr(key_expr, ks)?;
                            Some(ks)
                        }
                        MemberProp::Private(name) => {
                            let ps = self.alloc_slot();
                            self.emit_var_get(&format!("\0priv:{name}"), ps)?;
                            Some(ps)
                        }
                        MemberProp::Named(_) => None,
                    };
                    let effective = self.alloc_slot();
                    self.emit_copy_rel_to_rel(val_slot, effective);
                    self.emit_default_if_undefined(effective, default, None)?;
                    match prop {
                        MemberProp::Named(name) => {
                            let sym = self.mc.intern_sym(name);
                            let f = self.mc.import_fn("js_rt_set_prop", 5, true);
                            self.body.local_get(P_RT);
                            self.emit_abs_slot(obj_slot);
                            self.body.i32_const(sym as i32);
                            self.emit_abs_slot(effective);
                            self.body.i32_const(i32::from(self.is_strict));
                            self.body.call(f);
                            self.emit_check_throw();
                        }
                        MemberProp::Computed(_) => {
                            let ks = key_or_priv.unwrap();
                            let f = self.mc.import_fn("js_rt_set_elem", 5, true);
                            self.body.local_get(P_RT);
                            self.emit_abs_slot(obj_slot);
                            self.emit_abs_slot(ks);
                            self.emit_abs_slot(effective);
                            self.body.i32_const(i32::from(self.is_strict));
                            self.body.call(f);
                            self.emit_check_throw();
                        }
                        MemberProp::Private(_) => {
                            let ps = key_or_priv.unwrap();
                            let f = self.mc.import_fn("js_rt_private_set", 4, true);
                            self.body.local_get(P_RT);
                            self.emit_abs_slot(obj_slot);
                            self.emit_abs_slot(ps);
                            self.emit_abs_slot(effective);
                            self.body.call(f);
                            self.emit_check_throw();
                        }
                    }
                    return Ok(());
                }
                let effective = self.alloc_slot();
                self.emit_copy_rel_to_rel(val_slot, effective);
                let name_hint = match pat.as_ref() {
                    Pattern::Ident(name) => Some(name.as_str()),
                    _ => None,
                };
                self.emit_default_if_undefined(effective, default, name_hint)?;
                self.compile_pattern_bind(pat, effective, is_init)
            }
            Pattern::Array { elems, rest } => {
                let iter_slot = self.alloc_slot();
                let next_slot = self.alloc_slot();
                let elem_slot = self.alloc_slot();

                let f_open = self.mc.import_fn("js_rt_iter_open", 4, true);
                self.body.local_get(P_RT);
                self.emit_abs_slot(val_slot);
                self.emit_abs_slot(iter_slot);
                self.emit_abs_slot(next_slot);
                self.body.call(f_open);
                self.emit_check_throw();

                if self.is_suspendable() {
                    let open_slot = self.alloc_slot();
                    self.emit_slot_i32_set_const(open_slot, 1);
                    let unwind_bb = self.new_gen_block();
                    let after_bb = self.new_gen_block();
                    self.gen_targets.push(GenCtrlTarget::Unwind {
                        unwind_pc: unwind_bb,
                    });

                    let f_step = self.mc.import_fn("js_rt_iter_step", 4, true);
                    for opt_pat in elems {
                        self.emit_store_undefined(elem_slot);
                        self.emit_slot_i32_get(open_slot);
                        self.body.if_void();
                        self.wasm_depth += 1;
                        self.body.local_get(P_RT);
                        self.emit_abs_slot(iter_slot);
                        self.emit_abs_slot(next_slot);
                        self.emit_abs_slot(elem_slot);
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
                        self.emit_store_undefined(elem_slot);
                        self.body.end();
                        self.wasm_depth -= 1;
                        self.body.end();
                        self.wasm_depth -= 1;

                        if let Some(sub) = opt_pat {
                            self.compile_pattern_bind(sub, elem_slot, is_init)?;
                        }
                    }
                    if let Some(rest_pat) = rest {
                        let f_new_arr = self.mc.import_fn("js_rt_new_array", 2, false);
                        let f_drain = self.mc.import_fn("js_rt_iter_drain", 4, true);
                        self.emit_slot_i32_get(open_slot);
                        self.body.if_void();
                        self.wasm_depth += 1;
                        self.emit_slot_i32_set_const(open_slot, 0);
                        self.body.local_get(P_RT);
                        self.emit_abs_slot(iter_slot);
                        self.emit_abs_slot(next_slot);
                        self.emit_abs_slot(elem_slot);
                        self.body.call(f_drain);
                        self.emit_check_throw();
                        self.body.else_op();
                        self.body.local_get(P_RT);
                        self.emit_abs_slot(elem_slot);
                        self.body.call(f_new_arr);
                        self.body.end();
                        self.wasm_depth -= 1;
                        self.compile_pattern_bind(rest_pat, elem_slot, is_init)?;
                    }

                    self.gen_targets.pop();
                    self.emit_gen_goto(unwind_bb);
                    self.switch_gen_block(unwind_bb);
                    self.emit_gen_iter_close_if_open(iter_slot, open_slot);
                    self.emit_gen_propagate_abrupt();
                    self.emit_gen_goto(after_bb);
                    self.switch_gen_block(after_bb);
                    return Ok(());
                }

                let l_iter_open = self.add_i32_local();
                let l_step_status = self.add_i32_local();
                self.body.i32_const(1);
                self.body.local_set(l_iter_open);

                self.body.block_void();
                self.wasm_depth += 1;
                let unwind_depth = self.wasm_depth;
                self.targets.push(CtrlTarget::TryBody {
                    wasm_depth: unwind_depth,
                });

                let f_step = self.mc.import_fn("js_rt_iter_step", 4, true);
                for opt_pat in elems {
                    self.emit_store_undefined(elem_slot);
                    self.body.local_get(l_iter_open);
                    self.body.if_void();
                    self.wasm_depth += 1;
                    self.body.local_get(P_RT);
                    self.emit_abs_slot(iter_slot);
                    self.emit_abs_slot(next_slot);
                    self.emit_abs_slot(elem_slot);
                    self.body.call(f_step);
                    self.body.local_set(l_step_status);
                    self.body.local_get(l_step_status);
                    self.body.if_void();
                    self.wasm_depth += 1;
                    self.body.i32_const(0);
                    self.body.local_set(l_iter_open);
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
                    self.emit_store_undefined(elem_slot);
                    self.body.end();
                    self.wasm_depth -= 1;
                    self.body.end();
                    self.wasm_depth -= 1;

                    if let Some(sub) = opt_pat {
                        self.compile_pattern_bind(sub, elem_slot, is_init)?;
                    }
                }
                if let Some(rest_pat) = rest {
                    let f_new_arr = self.mc.import_fn("js_rt_new_array", 2, false);
                    let f_drain = self.mc.import_fn("js_rt_iter_drain", 4, true);
                    self.body.local_get(l_iter_open);
                    self.body.if_void();
                    self.wasm_depth += 1;
                    self.body.i32_const(0);
                    self.body.local_set(l_iter_open);
                    self.body.local_get(P_RT);
                    self.emit_abs_slot(iter_slot);
                    self.emit_abs_slot(next_slot);
                    self.emit_abs_slot(elem_slot);
                    self.body.call(f_drain);
                    self.emit_check_throw();
                    self.body.else_op();
                    self.body.local_get(P_RT);
                    self.emit_abs_slot(elem_slot);
                    self.body.call(f_new_arr);
                    self.body.end();
                    self.wasm_depth -= 1;
                    self.compile_pattern_bind(rest_pat, elem_slot, is_init)?;
                }

                self.targets.pop();
                self.body.end();
                self.wasm_depth -= 1;

                self.emit_iter_close_if_open(iter_slot, l_iter_open);
                self.emit_propagate_abrupt();
                Ok(())
            }
            Pattern::Object { props, rest } => {
                let f_req = self.mc.import_fn("js_rt_require_object_coercible", 2, true);
                self.body.local_get(P_RT);
                self.emit_abs_slot(val_slot);
                self.body.call(f_req);
                self.emit_check_throw();

                let excl_slot = if rest.is_some() {
                    let s = self.alloc_slot();
                    let f_new = self.mc.import_fn("js_rt_new_array", 2, false);
                    self.body.local_get(P_RT);
                    self.emit_abs_slot(s);
                    self.body.call(f_new);
                    Some(s)
                } else {
                    None
                };
                let prop_val = self.alloc_slot();
                let key_slot = self.alloc_slot();
                for (k, sub) in props {
                    self.compile_prop_key_to_slot(k, key_slot)?;
                    if let Some(es) = excl_slot {
                        let f_push = self.mc.import_fn("js_rt_array_push", 3, false);
                        self.body.local_get(P_RT);
                        self.emit_abs_slot(es);
                        self.emit_abs_slot(key_slot);
                        self.body.call(f_push);
                    }
                    let f_get = self.mc.import_fn("js_rt_get_elem", 4, true);
                    self.body.local_get(P_RT);
                    self.emit_abs_slot(val_slot);
                    self.emit_abs_slot(key_slot);
                    self.emit_abs_slot(prop_val);
                    self.body.call(f_get);
                    self.emit_check_throw();
                    self.compile_pattern_bind(sub, prop_val, is_init)?;
                }
                if let (Some(rest_pat), Some(es)) = (rest, excl_slot) {
                    let rest_slot = self.alloc_slot();
                    let f_rest = self.mc.import_fn("js_rt_object_rest", 4, true);
                    self.body.local_get(P_RT);
                    self.emit_abs_slot(val_slot);
                    self.emit_abs_slot(es);
                    self.emit_abs_slot(rest_slot);
                    self.body.call(f_rest);
                    self.emit_check_throw();
                    self.compile_pattern_bind(rest_pat, rest_slot, is_init)?;
                }
                Ok(())
            }
        }
    }

    pub(super) fn compile_prop_key_to_slot(
        &mut self,
        key: &PropKey,
        dst: u32,
    ) -> Result<(), String> {
        match key {
            PropKey::Ident(s) => {
                self.emit_const_str(s, dst);
                Ok(())
            }
            PropKey::Str(s) => {
                self.emit_const_js_str(s, dst);
                Ok(())
            }
            PropKey::Num(n) => {
                self.emit_store_number(dst, *n);
                Ok(())
            }
            PropKey::Computed(e) => {
                self.compile_expr(e, dst)?;
                let f = self.mc.import_fn("js_rt_to_property_key", 2, true);
                self.body.local_get(P_RT);
                self.emit_abs_slot(dst);
                self.body.call(f);
                self.emit_check_throw();
                Ok(())
            }
            PropKey::Private(s) => Err(format!("SyntaxError: unexpected private name `{s}`")),
        }
    }
}
