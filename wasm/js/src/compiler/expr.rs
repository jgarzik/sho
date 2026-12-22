//! Cold expression, literal, and call lowering to WebAssembly (being migrated
//! into `ir_emit/`).

use crate::ast::{ArrayElem, CallArg, Expr, MemberProp, ObjProp, PropKey};
use crate::error::{CompileError, CompileResult};
use crate::fxhash::FxHashSet as HashSet;
use crate::gc::{PropertyAttrs, ShapeTable};
use crate::value::{SymId, V_INT_BIAS, V_INT_LO, V_TAG_BASE};

use super::capture::is_anonymous_fn_def;
use super::ir::ValRepr;
use super::{FuncCompiler, P_RT};

#[derive(Clone, Copy)]
enum InvokeKind {
    Call,
    Construct,
    SuperCall,
}

impl<'a, 'b> FuncCompiler<'a, 'b> {
    // -----------------------------------------------------------------------
    // Expression Compilation
    // -----------------------------------------------------------------------

    pub(super) fn compile_expr(&mut self, expr: &Expr, dst: u32) -> CompileResult<()> {
        let mark = self.save_temps();
        let res = self.compile_expr_inner(expr, dst);
        self.restore_temps(mark);
        res
    }

    pub(super) fn compile_expr_inner(&mut self, expr: &Expr, dst: u32) -> CompileResult<()> {
        match expr {
            Expr::Null
            | Expr::Bool(_)
            | Expr::Number(_)
            | Expr::This
            | Expr::Ident(_)
            | Expr::Unary(..)
            | Expr::Update { .. }
            | Expr::Binary(..)
            | Expr::Logical(..)
            | Expr::Assign { .. }
            | Expr::Conditional { .. }
            | Expr::Sequence(_)
            | Expr::Member { .. } => self.compile_expr_repr(expr, ValRepr::Slot(dst)),
            Expr::BigInt(raw) => {
                let bi = crate::bigint::JsBigInt::parse_literal(raw).ok_or_else(|| {
                    CompileError::syntax(format!("invalid BigInt literal `{raw}n`"))
                })?;
                let idx = self.mc.intern_bigint_const(bi);
                let f = self.mc.import_rt(crate::rt_abi::RtFn::ConstBigint);
                self.body.local_get(P_RT);
                self.body.i32_const(self.mc.script_id as i32);
                self.body.i32_const(idx as i32);
                self.emit_abs_slot(dst);
                self.body.call(f);
                Ok(())
            }
            Expr::Str(s) => {
                self.emit_const_js_str(s, dst);
                Ok(())
            }
            Expr::RegExp { pattern, flags } => {
                let pat_idx = self.mc.intern_str_const(pattern);
                let flags_idx = self.mc.intern_str_const(flags);
                let f = self.mc.import_rt(crate::rt_abi::RtFn::NewRegexp);
                self.body.local_get(P_RT);
                self.body.i32_const(self.mc.script_id as i32);
                self.body.i32_const(pat_idx as i32);
                self.body.i32_const(flags_idx as i32);
                self.emit_abs_slot(dst);
                self.body.call(f);
                self.emit_check_throw();
                Ok(())
            }
            Expr::NewTarget => {
                if self.is_arrow && self.resolve_var("$new_target").is_some() {
                    self.emit_var_get("$new_target", dst)
                } else if self.is_suspendable() {
                    self.emit_store_undefined(dst);
                    Ok(())
                } else {
                    let f = self.mc.import_rt(crate::rt_abi::RtFn::GetNewTarget);
                    self.body.local_get(P_RT);
                    self.emit_abs_slot(dst);
                    self.body.call(f);
                    Ok(())
                }
            }
            Expr::ImportMeta => {
                let f = self.mc.import_rt(crate::rt_abi::RtFn::ModuleMeta);
                self.body.local_get(P_RT);
                self.body.i32_const(self.mc.script_id as i32);
                self.emit_abs_slot(dst);
                self.body.call(f);
                Ok(())
            }
            Expr::DynamicImport(spec_expr) => {
                let spec_slot = self.alloc_slot();
                self.compile_expr(spec_expr, spec_slot)?;
                let f = self.mc.import_rt(crate::rt_abi::RtFn::DynamicImport);
                self.body.local_get(P_RT);
                self.body.i32_const(self.mc.script_id as i32);
                self.emit_abs_slot(spec_slot);
                self.emit_abs_slot(dst);
                self.body.call(f);
                self.emit_check_throw();
                Ok(())
            }
            Expr::Array(elems) => {
                let f_new = self.mc.import_rt(crate::rt_abi::RtFn::NewArray);
                self.body.local_get(P_RT);
                self.emit_abs_slot(dst);
                self.body.call(f_new);
                let elem_tmp = self.alloc_slot();
                for el in elems {
                    match el {
                        ArrayElem::Hole => {
                            let f = self.mc.import_rt(crate::rt_abi::RtFn::ArrayPushHole);
                            self.body.local_get(P_RT);
                            self.emit_abs_slot(dst);
                            self.body.call(f);
                        }
                        ArrayElem::Expr(e) => {
                            self.compile_expr(e, elem_tmp)?;
                            let f = self.mc.import_rt(crate::rt_abi::RtFn::ArrayPush);
                            self.body.local_get(P_RT);
                            self.emit_abs_slot(dst);
                            self.emit_abs_slot(elem_tmp);
                            self.body.call(f);
                        }
                        ArrayElem::Spread(e) => {
                            self.compile_expr(e, elem_tmp)?;
                            let f = self.mc.import_rt(crate::rt_abi::RtFn::ArraySpread);
                            self.body.local_get(P_RT);
                            self.emit_abs_slot(dst);
                            self.emit_abs_slot(elem_tmp);
                            self.body.call(f);
                            self.emit_check_throw();
                        }
                    }
                }
                Ok(())
            }
            Expr::Object(props) => {
                // Fast path: when every property is a distinct static non-`__proto__`
                // key, pre-compute the exact final `ShapeId` at compile time and
                // allocate the object with pre-sized `slots` in one runtime call.
                let mut static_keys: Option<Vec<super::SymRef>> = if props.is_empty() {
                    None
                } else {
                    Some(Vec::with_capacity(props.len()))
                };
                if let Some(keys) = &mut static_keys {
                    let mut seen: HashSet<u32> =
                        HashSet::with_capacity_and_hasher(props.len(), Default::default());
                    for p in props {
                        match p {
                            ObjProp::Prop(PropKey::Ident(k), _) if k != "__proto__" => {
                                let sym = self.mc.intern_sym(k);
                                let raw = match sym {
                                    super::SymRef::Direct(id) | super::SymRef::Portable(id) => id,
                                };
                                if seen.insert(raw) {
                                    keys.push(sym);
                                } else {
                                    static_keys = None;
                                    break;
                                }
                            }
                            ObjProp::Prop(PropKey::Str(k), _)
                                if k.as_ascii_str() != Some("__proto__") =>
                            {
                                let sym = self.mc.intern_js_sym(k);
                                let raw = match sym {
                                    super::SymRef::Direct(id) | super::SymRef::Portable(id) => id,
                                };
                                if seen.insert(raw) {
                                    keys.push(sym);
                                } else {
                                    static_keys = None;
                                    break;
                                }
                            }
                            _ => {
                                static_keys = None;
                                break;
                            }
                        }
                    }
                }
                if let Some(keys) = static_keys {
                    let vals_base = self.alloc_temp_block(props.len() as u32);
                    for (idx, p) in props.iter().enumerate() {
                        if let ObjProp::Prop(_, v) = p {
                            self.compile_expr_named_sym(v, vals_base + idx as u32, keys[idx])?;
                        }
                    }
                    let shape_expr = if let Some(rt) = self.mc.rt.as_mut() {
                        let shape_id = crate::slab_alloc::with_scratch_paused(|| {
                            let mut shape_id = ShapeTable::EMPTY;
                            for &sym in &keys {
                                let super::SymRef::Direct(id) = sym else {
                                    unreachable!("direct mode always produces Direct SymRef");
                                };
                                shape_id = rt
                                    .shapes
                                    .transition_add(
                                        shape_id,
                                        SymId(id),
                                        PropertyAttrs::DATA_DEFAULT,
                                    )
                                    .0;
                            }
                            shape_id
                        });
                        Err(shape_id.0)
                    } else {
                        let sym_idxs: Vec<u32> = keys
                            .iter()
                            .map(|&s| match s {
                                super::SymRef::Portable(idx) => idx,
                                super::SymRef::Direct(_) => {
                                    unreachable!("portable mode always produces Portable SymRef")
                                }
                            })
                            .collect();
                        let shape_idx = self.mc.const_shapes.len() as u32;
                        self.mc.const_shapes.push(sym_idxs);
                        Ok(shape_idx)
                    };
                    let f_new = self.mc.import_rt(crate::rt_abi::RtFn::NewObjectShape);
                    self.body.local_get(P_RT);
                    match shape_expr {
                        Err(shape_id) => self.body.i32_const(shape_id as i32),
                        Ok(shape_idx) => {
                            let f_sh = self.mc.import_rt(crate::rt_abi::RtFn::ScriptShape);
                            self.body.local_get(P_RT);
                            self.body.i32_const(self.mc.script_id as i32);
                            self.body.i32_const(shape_idx as i32);
                            self.body.call(f_sh);
                        }
                    }
                    self.emit_abs_slot(vals_base);
                    self.body.i32_const(props.len() as i32);
                    self.emit_abs_slot(dst);
                    self.body.call(f_new);
                    return Ok(());
                }

                let f_new = self.mc.import_rt(crate::rt_abi::RtFn::NewObject);
                self.body.local_get(P_RT);
                self.emit_abs_slot(dst);
                self.body.call(f_new);
                let key_slot = self.alloc_slot();
                let val_slot = self.alloc_slot();
                for p in props {
                    match p {
                        ObjProp::Prop(PropKey::Ident(k), v) if k != "__proto__" => {
                            let sym = self.mc.intern_sym(k);
                            self.compile_expr_named_sym(v, val_slot, sym)?;
                            let f = self.mc.import_rt(crate::rt_abi::RtFn::DefinePropSym);
                            self.body.local_get(P_RT);
                            self.emit_abs_slot(dst);
                            self.emit_sym_ref(sym);
                            self.emit_abs_slot(val_slot);
                            self.body.call(f);
                        }
                        ObjProp::Prop(PropKey::Str(k), v)
                            if k.as_ascii_str() != Some("__proto__") =>
                        {
                            let sym = self.mc.intern_js_sym(k);
                            self.compile_expr_named_sym(v, val_slot, sym)?;
                            let f = self.mc.import_rt(crate::rt_abi::RtFn::DefinePropSym);
                            self.body.local_get(P_RT);
                            self.emit_abs_slot(dst);
                            self.emit_sym_ref(sym);
                            self.emit_abs_slot(val_slot);
                            self.body.call(f);
                        }
                        ObjProp::Prop(k, v) => {
                            let is_proto_lit = matches!(k, PropKey::Ident(s) if s == "__proto__")
                                || matches!(k, PropKey::Str(s) if s.as_ascii_str() == Some("__proto__"));
                            self.compile_prop_key_to_slot(k, key_slot)?;
                            self.compile_expr(v, val_slot)?;
                            if !is_proto_lit && is_anonymous_fn_def(v) {
                                let f_nm = self.mc.import_rt(crate::rt_abi::RtFn::SetFnNameVal);
                                self.body.local_get(P_RT);
                                self.emit_abs_slot(val_slot);
                                self.emit_abs_slot(key_slot);
                                self.body.call(f_nm);
                                self.emit_check_throw();
                            }
                            let f = self.mc.import_rt(crate::rt_abi::RtFn::SetElem);
                            self.body.local_get(P_RT);
                            self.emit_abs_slot(dst);
                            self.emit_abs_slot(key_slot);
                            self.emit_abs_slot(val_slot);
                            self.body.i32_const(0);
                            self.body.call(f);
                            self.emit_check_throw();
                        }
                        ObjProp::Method(k, func) => {
                            self.compile_prop_key_to_slot(k, key_slot)?;
                            let env_snap = self.all_envs_snapshot();
                            let child = self
                                .mc
                                .compile_nested_function(func, &env_snap, false, false)?;
                            let f_mk = self.mc.import_rt(crate::rt_abi::RtFn::MakeClosure);
                            self.body.local_get(P_RT);
                            self.body.i32_const(self.mc.script_id as i32);
                            self.body.i32_const(child as i32);
                            self.body.local_get(self.l_cur_env);
                            self.emit_abs_slot(val_slot);
                            self.body.call(f_mk);
                            let f = self.mc.import_rt(crate::rt_abi::RtFn::SetElem);
                            self.body.local_get(P_RT);
                            self.emit_abs_slot(dst);
                            self.emit_abs_slot(key_slot);
                            self.emit_abs_slot(val_slot);
                            self.body.i32_const(0);
                            self.body.call(f);
                            self.emit_check_throw();
                        }
                        ObjProp::Getter(k, func) | ObjProp::Setter(k, func) => {
                            let is_get = matches!(p, ObjProp::Getter(_, _));
                            self.compile_prop_key_to_slot(k, key_slot)?;
                            let env_snap = self.all_envs_snapshot();
                            let child = self
                                .mc
                                .compile_nested_function(func, &env_snap, false, false)?;
                            let f_mk = self.mc.import_rt(crate::rt_abi::RtFn::MakeClosure);
                            self.body.local_get(P_RT);
                            self.body.i32_const(self.mc.script_id as i32);
                            self.body.i32_const(child as i32);
                            self.body.local_get(self.l_cur_env);
                            self.emit_abs_slot(val_slot);
                            self.body.call(f_mk);
                            let f = self.mc.import_rt(crate::rt_abi::RtFn::DefineAccessor);
                            self.body.local_get(P_RT);
                            self.emit_abs_slot(dst);
                            self.emit_abs_slot(key_slot);
                            self.emit_abs_slot(val_slot);
                            self.body.i32_const(i32::from(is_get));
                            self.body.call(f);
                            self.emit_check_throw();
                        }
                        ObjProp::Spread(e) => {
                            self.compile_expr(e, val_slot)?;
                            let f = self.mc.import_rt(crate::rt_abi::RtFn::ObjectSpread);
                            self.body.local_get(P_RT);
                            self.emit_abs_slot(dst);
                            self.emit_abs_slot(val_slot);
                            self.body.call(f);
                            self.emit_check_throw();
                        }
                        ObjProp::CoverInit(..) => {
                            return Err(CompileError::syntax(
                                "invalid shorthand property initializer",
                            ));
                        }
                    }
                }
                Ok(())
            }
            Expr::Template { quasis, exprs } => {
                self.emit_const_js_str(&quasis[0], dst);
                let f_cat = self.mc.import_rt(crate::rt_abi::RtFn::ConcatStr);
                let tmp = self.alloc_slot();
                for (i, e) in exprs.iter().enumerate() {
                    self.compile_expr(e, tmp)?;
                    self.body.local_get(P_RT);
                    self.emit_abs_slot(dst);
                    self.emit_abs_slot(tmp);
                    self.emit_abs_slot(dst);
                    self.body.call(f_cat);
                    self.emit_check_throw();
                    if !quasis[i + 1].is_empty() {
                        self.emit_const_js_str(&quasis[i + 1], tmp);
                        self.body.local_get(P_RT);
                        self.emit_abs_slot(dst);
                        self.emit_abs_slot(tmp);
                        self.emit_abs_slot(dst);
                        self.body.call(f_cat);
                        self.emit_check_throw();
                    }
                }
                Ok(())
            }
            Expr::TaggedTemplate {
                tag,
                cooked,
                raw,
                exprs,
            } => {
                let callee_slot = self.alloc_slot();
                let this_slot = self.alloc_slot();
                match tag.as_ref() {
                    Expr::Member { obj, prop, .. } => {
                        self.compile_expr(obj, this_slot)?;
                        self.emit_member_get(this_slot, prop, callee_slot)?;
                    }
                    Expr::SuperMember(prop) => {
                        if self.uses_captured_this {
                            self.emit_var_get("$this", this_slot)?;
                        } else if self.is_suspendable() {
                            self.emit_copy_rel_to_rel(self.gen_this_slot, this_slot);
                        } else {
                            self.emit_copy_this_to_rel(this_slot);
                        }
                        self.compile_expr(&Expr::SuperMember(prop.clone()), callee_slot)?;
                    }
                    other => {
                        self.emit_store_undefined(this_slot);
                        self.compile_expr(other, callee_slot)?;
                    }
                }
                let site_idx = self.mc.intern_template_site(cooked.clone(), raw.clone());
                let arr_slot = self.alloc_slot();
                let elem_tmp = self.alloc_slot();
                let f_new = self.mc.import_rt(crate::rt_abi::RtFn::NewArray);
                self.body.local_get(P_RT);
                self.emit_abs_slot(arr_slot);
                self.body.call(f_new);

                let f_tpl = self.mc.import_rt(crate::rt_abi::RtFn::GetTemplateObj);
                self.body.local_get(P_RT);
                self.body.i32_const(self.mc.script_id as i32);
                self.body.i32_const(site_idx as i32);
                self.emit_abs_slot(elem_tmp);
                self.body.call(f_tpl);

                let f_push = self.mc.import_rt(crate::rt_abi::RtFn::ArrayPush);
                self.body.local_get(P_RT);
                self.emit_abs_slot(arr_slot);
                self.emit_abs_slot(elem_tmp);
                self.body.call(f_push);

                for e in exprs {
                    self.compile_expr(e, elem_tmp)?;
                    self.body.local_get(P_RT);
                    self.emit_abs_slot(arr_slot);
                    self.emit_abs_slot(elem_tmp);
                    self.body.call(f_push);
                }

                let f_call = self.mc.import_rt(crate::rt_abi::RtFn::CallSpread);
                self.body.local_get(P_RT);
                self.emit_abs_slot(callee_slot);
                self.emit_abs_slot(this_slot);
                self.emit_abs_slot(arr_slot);
                self.emit_abs_slot(dst);
                self.body.call(f_call);
                self.emit_check_throw();
                Ok(())
            }
            Expr::Function(func) => {
                let env_snap = self.all_envs_snapshot();
                let direct_snap = self.all_direct_fns_snapshot();
                let child = self.mc.compile_nested_function_full(
                    func,
                    &env_snap,
                    &direct_snap,
                    true,
                    true,
                    false,
                    false,
                    false,
                    None,
                )?;
                let f_mk = self.mc.import_rt(crate::rt_abi::RtFn::MakeClosure);
                self.body.local_get(P_RT);
                self.body.i32_const(self.mc.script_id as i32);
                self.body.i32_const(child as i32);
                self.body.local_get(self.l_cur_env);
                self.emit_abs_slot(dst);
                self.body.call(f_mk);
                Ok(())
            }
            Expr::Arrow(func) => {
                let env_snap = self.all_envs_snapshot();
                let direct_snap = self.all_direct_fns_snapshot();
                let child = self.mc.compile_nested_function_full(
                    func,
                    &env_snap,
                    &direct_snap,
                    false,
                    false,
                    self.in_static_class_member,
                    false,
                    false,
                    None,
                )?;
                let f_mk = self.mc.import_rt(crate::rt_abi::RtFn::MakeClosure);
                self.body.local_get(P_RT);
                self.body.i32_const(self.mc.script_id as i32);
                self.body.i32_const(child as i32);
                self.body.local_get(self.l_cur_env);
                self.emit_abs_slot(dst);
                self.body.call(f_mk);
                Ok(())
            }
            Expr::Class(class) => self.compile_class(class, dst),
            Expr::PrivateIn { name, rhs } => {
                let priv_slot = self.alloc_slot();
                let obj_slot = self.alloc_slot();
                let pvar = format!("\0priv:{name}");
                self.emit_var_get(&pvar, priv_slot)?;
                self.compile_expr(rhs, obj_slot)?;
                let f = self.mc.import_rt(crate::rt_abi::RtFn::PrivateHas);
                self.body.local_get(P_RT);
                self.emit_abs_slot(obj_slot);
                self.emit_abs_slot(priv_slot);
                self.emit_abs_slot(dst);
                self.body.call(f);
                self.emit_check_throw();
                Ok(())
            }
            Expr::Call {
                callee,
                args,
                optional,
            } => self.compile_call(callee, args, *optional, dst),
            Expr::New { callee, args } => self.compile_new(callee, args, dst),
            Expr::SuperCall(args) => {
                let sup_slot = self.alloc_slot();
                self.emit_var_get("$super", sup_slot)?;
                let nt_slot = self.alloc_slot();
                if self.is_arrow && self.resolve_var("$new_target").is_some() {
                    self.emit_var_get("$new_target", nt_slot)?;
                } else {
                    let f_nt = self.mc.import_rt(crate::rt_abi::RtFn::GetNewTarget);
                    self.body.local_get(P_RT);
                    self.emit_abs_slot(nt_slot);
                    self.body.call(f_nt);
                }
                self.emit_invoke_with_args(sup_slot, nt_slot, args, dst, InvokeKind::SuperCall)?;
                // Update active `this` binding from `super()` result.
                if self.is_suspendable() {
                    self.emit_copy_rel_to_rel(dst, self.gen_this_slot);
                } else {
                    self.emit_copy_rel_to_this(dst);
                }
                if self.uses_captured_this {
                    self.emit_var_set("$this", dst)?;
                }
                // Derived class: initialize instance fields & private brands right after `super(...)`.
                if self.resolve_var("\0init_fields").is_some() {
                    let init_fn_slot = self.alloc_slot();
                    let dummy_dst = self.alloc_slot();
                    self.emit_var_get("\0init_fields", init_fn_slot)?;
                    self.emit_is_nullish_i32(init_fn_slot);
                    self.body.i32_eqz();
                    self.body.if_void();
                    self.wasm_depth += 1;
                    self.emit_call_helper(
                        crate::rt_abi::RtFn::Call,
                        init_fn_slot,
                        dst,
                        dummy_dst,
                        0,
                        dummy_dst,
                    );
                    self.emit_check_throw();
                    self.body.end();
                    self.wasm_depth -= 1;
                }
                Ok(())
            }
            Expr::SuperMember(prop) => {
                let sup_slot = self.alloc_slot();
                self.emit_var_get("$super", sup_slot)?;
                let key_slot = self.alloc_slot();
                match prop {
                    MemberProp::Named(s) => {
                        self.emit_const_str(s, key_slot);
                    }
                    MemberProp::Computed(e) => self.compile_expr(e, key_slot)?,
                    MemberProp::Private(s) => {
                        return Err(CompileError::syntax(format!(
                            "Private field `{s}` cannot be accessed on `super`"
                        )));
                    }
                }
                let helper = if self.in_static_class_member {
                    crate::rt_abi::RtFn::GetSuperPropStatic
                } else {
                    crate::rt_abi::RtFn::GetSuperProp
                };
                let f = self.mc.import_rt(helper);
                let arrow_this_slot = if self.uses_captured_this {
                    let s = self.alloc_slot();
                    self.emit_var_get("$this", s)?;
                    Some(s)
                } else {
                    None
                };
                self.body.local_get(P_RT);
                self.emit_abs_slot(sup_slot);
                if let Some(s) = arrow_this_slot {
                    self.emit_abs_slot(s);
                } else if self.is_suspendable() {
                    self.emit_abs_slot(self.gen_this_slot);
                } else {
                    self.emit_p_this();
                }
                self.emit_abs_slot(key_slot);
                self.emit_abs_slot(dst);
                self.body.call(f);
                self.emit_check_throw();
                Ok(())
            }
            Expr::Yield { arg, delegate } => self.compile_yield(arg.as_deref(), *delegate, dst),
            Expr::Await(expr) => self.compile_await(expr, dst),
        }
    }

    pub(super) fn compile_call(
        &mut self,
        callee: &Expr,
        args: &[CallArg],
        optional: bool,
        dst: u32,
    ) -> CompileResult<()> {
        // Inline unary intrinsic `Math.{sqrt,abs,floor,ceil,trunc}(arg)` fast path
        // guarded by `rt.fast_math_valid` (cleared on any mutation of `Math` or
        // `globalThis.Math` and disabled inside `vm.runInContext`).
        if !optional
            && !self.is_suspendable()
            && !self.has_direct_eval
            && !self.is_direct_eval
            && self.resolve_var("Math").is_none()
            && let [CallArg::Expr(arg_expr)] = args
            && let Expr::Member {
                obj,
                prop: prop @ MemberProp::Named(method),
                optional: false,
            } = callee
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
            self.body.local_get(P_RT);
            self.body.i32_load(2, crate::gc::RT_OFF_FAST_MATH_VALID);
            self.body.if_void();
            self.wasm_depth += 1;

            let mark = self.save_temps();
            let arg_slot = self.alloc_slot();
            self.compile_expr(arg_expr, arg_slot)?;

            self.body.local_get(self.l_faddr);
            self.body.i64_load(3, arg_slot * 8);
            self.body.local_tee(self.l_tmp_i64_a);
            self.body.i64_const(V_TAG_BASE as i64);
            self.body.i64_lt_u();
            self.body.if_void();
            // Fast path 1: f64
            self.body.local_get(self.l_faddr);
            self.body.local_get(self.l_tmp_i64_a);
            self.body.f64_reinterpret_i64();
            super::ir_emit::emit_math_unary_f64_op(&mut self.body, math_op);
            self.body.i64_reinterpret_f64();
            self.body.i64_store(3, dst * 8);
            self.body.else_op();
            self.body.local_get(self.l_tmp_i64_a);
            self.body.i64_const(V_INT_LO as i64);
            self.body.i64_ge_u();
            self.body.if_void();
            // Fast path 2: Int50 -> f64
            self.body.local_get(self.l_faddr);
            self.body.local_get(self.l_tmp_i64_a);
            self.body.i64_const(V_INT_BIAS as i64);
            self.body.i64_sub();
            self.body.f64_convert_i64_s();
            super::ir_emit::emit_math_unary_f64_op(&mut self.body, math_op);
            self.body.i64_reinterpret_f64();
            self.body.i64_store(3, dst * 8);
            self.body.else_op();
            // Non-numeric arg: invoke original intrinsic Math.<op> (handles ToNumber / valueOf).
            self.wasm_depth += 2;
            let f_math = self.mc.import_rt(crate::rt_abi::RtFn::MathUnary);
            self.body.local_get(P_RT);
            self.body.i32_const(math_op as i32);
            self.emit_abs_slot(arg_slot);
            self.emit_abs_slot(dst);
            self.body.call(f_math);
            self.emit_check_throw();
            self.wasm_depth -= 2;
            self.body.end();
            self.body.end();
            self.restore_temps(mark);

            self.body.else_op();
            // Cold fallback when `Math` or `Math.<op>` was mutated.
            let mark_slow = self.save_temps();
            let callee_slot = self.alloc_slot();
            let this_slot = self.alloc_slot();
            self.compile_expr(obj, this_slot)?;
            self.emit_member_get(this_slot, prop, callee_slot)?;
            self.emit_invoke_maybe_optional(callee_slot, this_slot, args, optional, dst)?;
            self.restore_temps(mark_slow);

            self.body.end();
            self.wasm_depth -= 1;
            return Ok(());
        }

        let callee_slot = self.alloc_slot();
        let this_slot = self.alloc_slot();

        // Direct `eval(...)` call (ECMA-262 13.3.6.1): callee is bare identifier `eval`
        // and not optional-chained. Evaluates in the caller's lexical environment if
        // `eval` resolves to the intrinsic `eval` function.
        if !optional && matches!(callee, Expr::Ident(n) if n == "eval") {
            self.compile_expr(callee, callee_slot)?;
            if self.is_arrow && self.resolve_var("$this").is_some() {
                self.emit_var_get("$this", this_slot)?;
            } else if self.is_suspendable() {
                self.emit_copy_rel_to_rel(self.gen_this_slot, this_slot);
            } else {
                self.emit_copy_this_to_rel(this_slot);
            }
            let arr_slot = self.alloc_slot();
            let f_new = self.mc.import_rt(crate::rt_abi::RtFn::NewArray);
            self.body.local_get(P_RT);
            self.emit_abs_slot(arr_slot);
            self.body.call(f_new);
            let elem_tmp = self.alloc_slot();
            for a in args {
                match a {
                    CallArg::Expr(e) => {
                        self.compile_expr(e, elem_tmp)?;
                        let f = self.mc.import_rt(crate::rt_abi::RtFn::ArrayPush);
                        self.body.local_get(P_RT);
                        self.emit_abs_slot(arr_slot);
                        self.emit_abs_slot(elem_tmp);
                        self.body.call(f);
                    }
                    CallArg::Spread(e) => {
                        self.compile_expr(e, elem_tmp)?;
                        let f = self.mc.import_rt(crate::rt_abi::RtFn::ArraySpread);
                        self.body.local_get(P_RT);
                        self.emit_abs_slot(arr_slot);
                        self.emit_abs_slot(elem_tmp);
                        self.body.call(f);
                        self.emit_check_throw();
                    }
                }
            }
            let f_eval = self.mc.import_rt(crate::rt_abi::RtFn::DirectEval);
            self.body.local_get(P_RT);
            self.emit_abs_slot(callee_slot);
            self.emit_abs_slot(this_slot);
            self.emit_abs_slot(arr_slot);
            self.body.local_get(self.l_cur_env);
            self.body.i32_const(i32::from(self.is_strict));
            self.emit_abs_slot(dst);
            self.body.call(f_eval);
            self.emit_check_throw();
            return Ok(());
        }

        // Method call preserves receiver `this`!
        match callee {
            Expr::Member {
                obj,
                prop,
                optional: mem_opt,
            } => {
                self.compile_expr(obj, this_slot)?;
                if *mem_opt {
                    if self.is_suspendable() {
                        let non_null_bb = self.new_gen_block();
                        let join_bb = self.new_gen_block();
                        self.emit_is_nullish_i32(this_slot);
                        self.body.if_void();
                        self.wasm_depth += 1;
                        self.emit_store_undefined(dst);
                        self.emit_gen_goto(join_bb);
                        self.body.else_op();
                        self.emit_gen_goto(non_null_bb);
                        self.body.end();
                        self.wasm_depth -= 1;

                        self.switch_gen_block(non_null_bb);
                        self.emit_member_get(this_slot, prop, callee_slot)?;
                        self.emit_invoke_maybe_optional(
                            callee_slot,
                            this_slot,
                            args,
                            optional,
                            dst,
                        )?;
                        self.emit_gen_goto(join_bb);

                        self.switch_gen_block(join_bb);
                        return Ok(());
                    }
                    self.emit_is_nullish_i32(this_slot);
                    self.body.if_void();
                    self.wasm_depth += 1;
                    self.emit_store_undefined(dst);
                    self.body.else_op();
                    self.emit_member_get(this_slot, prop, callee_slot)?;
                    self.emit_invoke_maybe_optional(callee_slot, this_slot, args, optional, dst)?;
                    self.body.end();
                    self.wasm_depth -= 1;
                    return Ok(());
                }
                self.emit_member_get(this_slot, prop, callee_slot)?;
            }
            Expr::SuperMember(prop) => {
                if self.uses_captured_this {
                    self.emit_var_get("$this", this_slot)?;
                } else if self.is_suspendable() {
                    self.emit_copy_rel_to_rel(self.gen_this_slot, this_slot);
                } else {
                    self.emit_copy_this_to_rel(this_slot);
                }
                self.compile_expr(&Expr::SuperMember(prop.clone()), callee_slot)?;
            }
            other => {
                self.emit_store_undefined(this_slot);
                self.compile_expr(other, callee_slot)?;
            }
        }

        self.emit_invoke_maybe_optional(callee_slot, this_slot, args, optional, dst)
    }

    pub(super) fn emit_invoke_maybe_optional(
        &mut self,
        callee_slot: u32,
        this_slot: u32,
        args: &[CallArg],
        optional: bool,
        dst: u32,
    ) -> CompileResult<()> {
        if optional {
            if self.is_suspendable() {
                let call_bb = self.new_gen_block();
                let join_bb = self.new_gen_block();
                self.emit_is_nullish_i32(callee_slot);
                self.body.if_void();
                self.wasm_depth += 1;
                self.emit_store_undefined(dst);
                self.emit_gen_goto(join_bb);
                self.body.else_op();
                self.emit_gen_goto(call_bb);
                self.body.end();
                self.wasm_depth -= 1;

                self.switch_gen_block(call_bb);
                self.emit_invoke_with_args(callee_slot, this_slot, args, dst, InvokeKind::Call)?;
                self.emit_gen_goto(join_bb);

                self.switch_gen_block(join_bb);
                return Ok(());
            }
            self.emit_is_nullish_i32(callee_slot);
            self.body.if_void();
            self.wasm_depth += 1;
            self.emit_store_undefined(dst);
            self.body.else_op();
            self.emit_invoke_with_args(callee_slot, this_slot, args, dst, InvokeKind::Call)?;
            self.body.end();
            self.wasm_depth -= 1;
            Ok(())
        } else {
            self.emit_invoke_with_args(callee_slot, this_slot, args, dst, InvokeKind::Call)
        }
    }

    pub(super) fn compile_new(
        &mut self,
        callee: &Expr,
        args: &[CallArg],
        dst: u32,
    ) -> CompileResult<()> {
        let callee_slot = self.alloc_slot();
        self.compile_expr(callee, callee_slot)?;
        let dummy_this = self.alloc_slot();
        self.emit_invoke_with_args(callee_slot, dummy_this, args, dst, InvokeKind::Construct)
    }

    fn emit_invoke_with_args(
        &mut self,
        callee_slot: u32,
        this_slot: u32,
        args: &[CallArg],
        dst: u32,
        kind: InvokeKind,
    ) -> CompileResult<()> {
        let has_spread = args.iter().any(|a| matches!(a, CallArg::Spread(_)));
        if has_spread {
            let arr_slot = self.alloc_slot();
            let f_new = self.mc.import_rt(crate::rt_abi::RtFn::NewArray);
            self.body.local_get(P_RT);
            self.emit_abs_slot(arr_slot);
            self.body.call(f_new);
            let elem_tmp = self.alloc_slot();
            for a in args {
                match a {
                    CallArg::Expr(e) => {
                        self.compile_expr(e, elem_tmp)?;
                        let f = self.mc.import_rt(crate::rt_abi::RtFn::ArrayPush);
                        self.body.local_get(P_RT);
                        self.emit_abs_slot(arr_slot);
                        self.emit_abs_slot(elem_tmp);
                        self.body.call(f);
                    }
                    CallArg::Spread(e) => {
                        self.compile_expr(e, elem_tmp)?;
                        let f = self.mc.import_rt(crate::rt_abi::RtFn::ArraySpread);
                        self.body.local_get(P_RT);
                        self.emit_abs_slot(arr_slot);
                        self.emit_abs_slot(elem_tmp);
                        self.body.call(f);
                        self.emit_check_throw();
                    }
                }
            }
            match kind {
                InvokeKind::Construct => {
                    let f = self.mc.import_rt(crate::rt_abi::RtFn::ConstructSpread);
                    self.body.local_get(P_RT);
                    self.emit_abs_slot(callee_slot);
                    self.emit_abs_slot(arr_slot);
                    self.emit_abs_slot(dst);
                    self.body.call(f);
                }
                InvokeKind::Call | InvokeKind::SuperCall => {
                    let helper = if matches!(kind, InvokeKind::SuperCall) {
                        crate::rt_abi::RtFn::SuperCallSpread
                    } else {
                        crate::rt_abi::RtFn::CallSpread
                    };
                    let f = self.mc.import_rt(helper);
                    self.body.local_get(P_RT);
                    self.emit_abs_slot(callee_slot);
                    self.emit_abs_slot(this_slot);
                    self.emit_abs_slot(arr_slot);
                    self.emit_abs_slot(dst);
                    self.body.call(f);
                }
            }
            self.emit_check_throw();
            return Ok(());
        }

        let argc = args.len() as u32;
        let args_base = self.alloc_temp_block(argc.max(1));
        for (i, a) in args.iter().enumerate() {
            let CallArg::Expr(e) = a else { unreachable!() };
            self.compile_expr(e, args_base + i as u32)?;
        }
        match kind {
            InvokeKind::Construct => {
                let f = self.mc.import_rt(crate::rt_abi::RtFn::Construct);
                self.body.local_get(P_RT);
                self.emit_abs_slot(callee_slot);
                self.emit_abs_slot(args_base);
                self.body.i32_const(argc as i32);
                self.emit_abs_slot(dst);
                self.body.call(f);
                self.emit_check_throw();
            }
            InvokeKind::SuperCall => {
                self.emit_call_helper(
                    crate::rt_abi::RtFn::SuperCall,
                    callee_slot,
                    this_slot,
                    args_base,
                    argc,
                    dst,
                );
                self.emit_check_throw();
            }
            InvokeKind::Call => {
                if !self.is_suspendable() {
                    self.emit_call_fast(callee_slot, this_slot, args_base, argc, dst);
                } else {
                    self.emit_call_helper(
                        crate::rt_abi::RtFn::Call,
                        callee_slot,
                        this_slot,
                        args_base,
                        argc,
                        dst,
                    );
                    self.emit_check_throw();
                }
            }
        }
        Ok(())
    }
}
