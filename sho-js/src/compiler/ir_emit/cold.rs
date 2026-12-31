//! Unified IR emitters for literals, functions/arrows, private brand checks,
//! templates, super expressions, `new`, and generic/optional/direct-eval calls.

use crate::ast::{ArrayElem, CallArg, Expr, FuncNode, MemberProp, ObjProp, PropKey};
use crate::error::{CompileError, CompileResult};
use crate::fxhash::FxHashSet as HashSet;
use crate::gc::{PropertyAttrs, ShapeTable};
use crate::js_string::JsString;
use crate::value::SymId;

use super::super::capture::is_anonymous_fn_def;
use super::super::ir::ValRepr;
use super::super::{FuncCompiler, P_RT, SymRef};

#[derive(Clone, Copy)]
enum InvokeKind {
    Call,
    Construct,
    SuperCall,
}

impl<'a, 'b> FuncCompiler<'a, 'b> {
    pub(super) fn emit_ir_bigint(&mut self, raw: &str, want: ValRepr) -> CompileResult<()> {
        let bi = crate::bigint::JsBigInt::parse_literal(raw)
            .ok_or_else(|| CompileError::syntax(format!("invalid BigInt literal `{raw}n`")))?;
        if want == ValRepr::Discard {
            return Ok(());
        }
        let idx = self.mc.intern_bigint_const(bi);
        self.with_dst_slot(want, |this, dst_slot| {
            let f = this.mc.import_rt(crate::rt_abi::RtFn::ConstBigint);
            this.body.local_get(P_RT);
            this.body.i32_const(this.mc.script_id as i32);
            this.body.i32_const(idx as i32);
            this.emit_abs_slot(dst_slot);
            this.body.call(f);
            Ok(())
        })
    }

    pub(super) fn emit_ir_str(&mut self, s: &JsString, want: ValRepr) -> CompileResult<()> {
        if want == ValRepr::Discard {
            return Ok(());
        }
        self.with_dst_slot(want, |this, dst_slot| {
            this.emit_const_js_str(s, dst_slot);
            Ok(())
        })
    }

    pub(super) fn emit_ir_regexp(
        &mut self,
        pattern: &str,
        flags: &str,
        want: ValRepr,
    ) -> CompileResult<()> {
        let pat_idx = self.mc.intern_str_const(pattern);
        let flags_idx = self.mc.intern_str_const(flags);
        self.with_dst_slot(want, |this, dst_slot| {
            let f = this.mc.import_rt(crate::rt_abi::RtFn::NewRegexp);
            this.body.local_get(P_RT);
            this.body.i32_const(this.mc.script_id as i32);
            this.body.i32_const(pat_idx as i32);
            this.body.i32_const(flags_idx as i32);
            this.emit_abs_slot(dst_slot);
            this.body.call(f);
            this.emit_check_throw();
            Ok(())
        })
    }

    pub(super) fn emit_ir_new_target(&mut self, want: ValRepr) -> CompileResult<()> {
        if want == ValRepr::Discard {
            return Ok(());
        }
        self.with_dst_slot(want, |this, dst_slot| {
            if this.is_arrow && this.resolve_var("$new_target").is_some() {
                this.emit_var_get("$new_target", dst_slot)
            } else if this.is_suspendable() {
                this.emit_store_undefined(dst_slot);
                Ok(())
            } else {
                let f = this.mc.import_rt(crate::rt_abi::RtFn::GetNewTarget);
                this.body.local_get(P_RT);
                this.emit_abs_slot(dst_slot);
                this.body.call(f);
                Ok(())
            }
        })
    }

    pub(super) fn emit_ir_import_meta(&mut self, want: ValRepr) -> CompileResult<()> {
        self.with_dst_slot(want, |this, dst_slot| {
            let f = this.mc.import_rt(crate::rt_abi::RtFn::ModuleMeta);
            this.body.local_get(P_RT);
            this.body.i32_const(this.mc.script_id as i32);
            this.emit_abs_slot(dst_slot);
            this.body.call(f);
            Ok(())
        })
    }

    pub(super) fn emit_ir_dynamic_import(
        &mut self,
        spec_expr: &Expr,
        want: ValRepr,
    ) -> CompileResult<()> {
        self.with_dst_slot(want, |this, dst_slot| {
            let spec_slot = this.alloc_slot();
            this.compile_expr(spec_expr, spec_slot)?;
            let f = this.mc.import_rt(crate::rt_abi::RtFn::DynamicImport);
            this.body.local_get(P_RT);
            this.body.i32_const(this.mc.script_id as i32);
            this.emit_abs_slot(spec_slot);
            this.emit_abs_slot(dst_slot);
            this.body.call(f);
            this.emit_check_throw();
            Ok(())
        })
    }

    pub(super) fn emit_ir_array(
        &mut self,
        elems: &[ArrayElem],
        want: ValRepr,
    ) -> CompileResult<()> {
        self.with_dst_slot(want, |this, dst_slot| {
            let f_new = this.mc.import_rt(crate::rt_abi::RtFn::NewArray);
            this.body.local_get(P_RT);
            this.emit_abs_slot(dst_slot);
            this.body.call(f_new);
            let elem_tmp = this.alloc_slot();
            for el in elems {
                match el {
                    ArrayElem::Hole => {
                        let f = this.mc.import_rt(crate::rt_abi::RtFn::ArrayPushHole);
                        this.body.local_get(P_RT);
                        this.emit_abs_slot(dst_slot);
                        this.body.call(f);
                    }
                    ArrayElem::Expr(e) => {
                        this.compile_expr(e, elem_tmp)?;
                        let f = this.mc.import_rt(crate::rt_abi::RtFn::ArrayPush);
                        this.body.local_get(P_RT);
                        this.emit_abs_slot(dst_slot);
                        this.emit_abs_slot(elem_tmp);
                        this.body.call(f);
                    }
                    ArrayElem::Spread(e) => {
                        this.compile_expr(e, elem_tmp)?;
                        let f = this.mc.import_rt(crate::rt_abi::RtFn::ArraySpread);
                        this.body.local_get(P_RT);
                        this.emit_abs_slot(dst_slot);
                        this.emit_abs_slot(elem_tmp);
                        this.body.call(f);
                        this.emit_check_throw();
                    }
                }
            }
            Ok(())
        })
    }

    pub(super) fn emit_ir_object(&mut self, props: &[ObjProp], want: ValRepr) -> CompileResult<()> {
        self.with_dst_slot(want, |this, dst_slot| {
            this.emit_object_slot(props, dst_slot)
        })
    }

    fn emit_object_slot(&mut self, props: &[ObjProp], dst: u32) -> CompileResult<()> {
        // Fast path: when every property is a distinct static non-`__proto__`
        // key, pre-compute the exact final `ShapeId` at compile time and
        // allocate the object with pre-sized `slots` in one runtime call.
        let mut static_keys: Option<Vec<SymRef>> = if props.is_empty() {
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
                            SymRef::Direct(id) | SymRef::Portable(id) => id,
                        };
                        if seen.insert(raw) {
                            keys.push(sym);
                        } else {
                            static_keys = None;
                            break;
                        }
                    }
                    ObjProp::Prop(PropKey::Str(k), _) if k.as_ascii_str() != Some("__proto__") => {
                        let sym = self.mc.intern_js_sym(k);
                        let raw = match sym {
                            SymRef::Direct(id) | SymRef::Portable(id) => id,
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
                let mut shape_id = ShapeTable::EMPTY;
                for &sym in &keys {
                    let SymRef::Direct(id) = sym else {
                        unreachable!("direct mode always produces Direct SymRef");
                    };
                    shape_id = rt
                        .shapes
                        .transition_add(shape_id, SymId(id), PropertyAttrs::DATA_DEFAULT)
                        .0;
                }
                Err(shape_id.0)
            } else {
                let sym_idxs: Vec<u32> = keys
                    .iter()
                    .map(|&s| match s {
                        SymRef::Portable(idx) => idx,
                        SymRef::Direct(_) => {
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
                ObjProp::Prop(PropKey::Str(k), v) if k.as_ascii_str() != Some("__proto__") => {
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
                    self.emit_closure_env_for(child);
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
                    self.emit_closure_env_for(child);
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

    pub(super) fn emit_ir_template(
        &mut self,
        quasis: &[JsString],
        exprs: &[Expr],
        want: ValRepr,
    ) -> CompileResult<()> {
        self.with_dst_slot(want, |this, dst_slot| {
            this.emit_const_js_str(&quasis[0], dst_slot);
            let f_cat = this.mc.import_rt(crate::rt_abi::RtFn::ConcatStr);
            let tmp = this.alloc_slot();
            for (i, e) in exprs.iter().enumerate() {
                this.compile_expr(e, tmp)?;
                this.body.local_get(P_RT);
                this.emit_abs_slot(dst_slot);
                this.emit_abs_slot(tmp);
                this.emit_abs_slot(dst_slot);
                this.body.call(f_cat);
                this.emit_check_throw();
                if !quasis[i + 1].is_empty() {
                    this.emit_const_js_str(&quasis[i + 1], tmp);
                    this.body.local_get(P_RT);
                    this.emit_abs_slot(dst_slot);
                    this.emit_abs_slot(tmp);
                    this.emit_abs_slot(dst_slot);
                    this.body.call(f_cat);
                    this.emit_check_throw();
                }
            }
            Ok(())
        })
    }

    pub(super) fn emit_ir_tagged_template(
        &mut self,
        tag: &Expr,
        cooked: &[Option<JsString>],
        raw: &[JsString],
        exprs: &[Expr],
        want: ValRepr,
    ) -> CompileResult<()> {
        self.with_dst_slot(want, |this, dst_slot| {
            let callee_slot = this.alloc_slot();
            let this_slot = this.alloc_slot();
            match tag {
                Expr::Member { obj, prop, .. } => {
                    this.compile_expr(obj, this_slot)?;
                    this.emit_member_get(this_slot, prop, callee_slot)?;
                }
                Expr::SuperMember(prop) => {
                    if this.uses_captured_this {
                        this.emit_var_get("$this", this_slot)?;
                    } else if this.is_suspendable() {
                        this.emit_copy_rel_to_rel(this.gen_this_slot, this_slot);
                    } else {
                        this.emit_copy_this_to_rel(this_slot);
                    }
                    this.emit_super_member_slot(prop, callee_slot)?;
                }
                other => {
                    this.emit_store_undefined(this_slot);
                    this.compile_expr(other, callee_slot)?;
                }
            }
            let site_idx = this.mc.intern_template_site(cooked.to_vec(), raw.to_vec());
            let arr_slot = this.alloc_slot();
            let elem_tmp = this.alloc_slot();
            let f_new = this.mc.import_rt(crate::rt_abi::RtFn::NewArray);
            this.body.local_get(P_RT);
            this.emit_abs_slot(arr_slot);
            this.body.call(f_new);

            let f_tpl = this.mc.import_rt(crate::rt_abi::RtFn::GetTemplateObj);
            this.body.local_get(P_RT);
            this.body.i32_const(this.mc.script_id as i32);
            this.body.i32_const(site_idx as i32);
            this.emit_abs_slot(elem_tmp);
            this.body.call(f_tpl);

            let f_push = this.mc.import_rt(crate::rt_abi::RtFn::ArrayPush);
            this.body.local_get(P_RT);
            this.emit_abs_slot(arr_slot);
            this.emit_abs_slot(elem_tmp);
            this.body.call(f_push);

            for e in exprs {
                this.compile_expr(e, elem_tmp)?;
                this.body.local_get(P_RT);
                this.emit_abs_slot(arr_slot);
                this.emit_abs_slot(elem_tmp);
                this.body.call(f_push);
            }

            let f_call = this.mc.import_rt(crate::rt_abi::RtFn::CallSpread);
            this.body.local_get(P_RT);
            this.emit_abs_slot(callee_slot);
            this.emit_abs_slot(this_slot);
            this.emit_abs_slot(arr_slot);
            this.emit_abs_slot(dst_slot);
            this.body.call(f_call);
            this.emit_check_throw();
            Ok(())
        })
    }

    pub(super) fn emit_ir_function(&mut self, func: &FuncNode, want: ValRepr) -> CompileResult<()> {
        self.with_dst_slot(want, |this, dst_slot| {
            // Give each named expression its own immutable self binding.
            // Its identity and properties must survive recursive calls.
            let name = func.name.as_ref().filter(|_| !func.is_method);
            if let Some(name) = name {
                this.push_scope(vec![(name.clone(), true)]);
            }
            let env_snap = this.all_envs_snapshot();
            let direct_snap = this.all_direct_fns_snapshot();
            let child = this.mc.compile_nested_function_full(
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
            let f_mk = this.mc.import_rt(crate::rt_abi::RtFn::MakeClosure);
            this.body.local_get(P_RT);
            this.body.i32_const(this.mc.script_id as i32);
            this.body.i32_const(child as i32);
            this.emit_closure_env_for(child);
            this.emit_abs_slot(dst_slot);
            this.body.call(f_mk);
            if let Some(name) = name {
                this.emit_var_init(name, dst_slot)?;
                this.pop_scope();
            }
            Ok(())
        })
    }

    pub(super) fn emit_ir_arrow(&mut self, func: &FuncNode, want: ValRepr) -> CompileResult<()> {
        self.with_dst_slot(want, |this, dst_slot| {
            let env_snap = this.all_envs_snapshot();
            let direct_snap = this.all_direct_fns_snapshot();
            let child = this.mc.compile_nested_function_full(
                func,
                &env_snap,
                &direct_snap,
                false,
                false,
                this.in_static_class_member,
                false,
                false,
                None,
            )?;
            let f_mk = this.mc.import_rt(crate::rt_abi::RtFn::MakeClosure);
            this.body.local_get(P_RT);
            this.body.i32_const(this.mc.script_id as i32);
            this.body.i32_const(child as i32);
            this.emit_closure_env_for(child);
            this.emit_abs_slot(dst_slot);
            this.body.call(f_mk);
            Ok(())
        })
    }

    pub(super) fn emit_ir_private_in(
        &mut self,
        name: &str,
        rhs: &Expr,
        want: ValRepr,
    ) -> CompileResult<()> {
        self.with_dst_slot(want, |this, dst_slot| {
            let priv_slot = this.alloc_slot();
            let obj_slot = this.alloc_slot();
            let pvar = format!("\0priv:{name}");
            this.emit_var_get(&pvar, priv_slot)?;
            this.compile_expr(rhs, obj_slot)?;
            let f = this.mc.import_rt(crate::rt_abi::RtFn::PrivateHas);
            this.body.local_get(P_RT);
            this.emit_abs_slot(obj_slot);
            this.emit_abs_slot(priv_slot);
            this.emit_abs_slot(dst_slot);
            this.body.call(f);
            this.emit_check_throw();
            Ok(())
        })
    }

    pub(super) fn emit_ir_call(
        &mut self,
        callee: &Expr,
        args: &[CallArg],
        optional: bool,
        want: ValRepr,
    ) -> CompileResult<()> {
        if !optional && !self.is_suspendable() {
            if want == ValRepr::Discard {
                if self.try_emit_fast_reg_call_val(callee, args, None)? {
                    return Ok(());
                }
            } else {
                let res_loc = self.alloc_i64_temp();
                if self.try_emit_fast_reg_call_val(callee, args, Some(res_loc))? {
                    self.emit_deliver_local(res_loc, want);
                    self.free_i64_temp(res_loc);
                    return Ok(());
                }
                self.free_i64_temp(res_loc);
            }
        }
        self.with_dst_slot(want, |this, dst_slot| {
            this.emit_call_generic(callee, args, optional, dst_slot)
        })
    }

    /// Iteratively emits any multi-link postfix chain (`.prop`, `[key]`,
    /// `.#priv`, `.method(args)`, `callee(args)`, optional `?.`, 4+/spread
    /// args, and suspendable async/generator chains) in O(1) Rust stack space.
    pub(super) fn emit_ir_postfix_chain(
        &mut self,
        expr: &Expr,
        want: ValRepr,
    ) -> CompileResult<()> {
        enum PostfixStep<'a> {
            Prop {
                name: &'a str,
                optional: bool,
            },
            Elem {
                key: &'a Expr,
                optional: bool,
            },
            Private {
                name: &'a str,
                optional: bool,
            },
            MethodCall {
                prop: &'a MemberProp,
                mem_opt: bool,
                args: &'a [CallArg],
                call_opt: bool,
            },
            DirectCall {
                args: &'a [CallArg],
                call_opt: bool,
            },
        }

        let mut steps: Vec<PostfixStep<'_>> = Vec::new();
        let mut base = expr;
        loop {
            match base {
                Expr::Call {
                    callee,
                    args,
                    optional,
                } => {
                    if (!*optional && matches!(callee.as_ref(), Expr::Ident(id) if id == "eval"))
                        || matches!(callee.as_ref(), Expr::SuperMember(_))
                    {
                        break;
                    }
                    if let Expr::Member {
                        obj,
                        prop,
                        optional: mem_opt,
                    } = callee.as_ref()
                    {
                        steps.push(PostfixStep::MethodCall {
                            prop,
                            mem_opt: *mem_opt,
                            args,
                            call_opt: *optional,
                        });
                        base = obj;
                    } else {
                        steps.push(PostfixStep::DirectCall {
                            args,
                            call_opt: *optional,
                        });
                        base = callee;
                    }
                }
                Expr::Member {
                    obj,
                    prop,
                    optional,
                } => {
                    match prop {
                        MemberProp::Named(name) => steps.push(PostfixStep::Prop {
                            name: name.as_str(),
                            optional: *optional,
                        }),
                        MemberProp::Computed(key) => steps.push(PostfixStep::Elem {
                            key,
                            optional: *optional,
                        }),
                        MemberProp::Private(name) => steps.push(PostfixStep::Private {
                            name: name.as_str(),
                            optional: *optional,
                        }),
                    }
                    base = obj;
                }
                _ => break,
            }
        }
        steps.reverse();

        // Fast-register path for non-suspendable, non-optional chains of named
        // properties and <=3-arg non-spread method calls (including fluent
        // `new Map().set(...)...`, `p.then(...)...`, `s.slice(...)...`).
        let fast_reg_ok = !self.is_suspendable()
            && !self.has_direct_eval
            && !self.is_direct_eval
            && steps.iter().all(|s| match s {
                PostfixStep::Prop {
                    optional: false, ..
                } => true,
                PostfixStep::MethodCall {
                    prop: MemberProp::Named(_),
                    mem_opt: false,
                    args,
                    call_opt: false,
                } => args.len() <= 3 && args.iter().all(|a| matches!(a, CallArg::Expr(_))),
                _ => false,
            });

        if fast_reg_ok {
            let all_props = steps.iter().all(|s| matches!(s, PostfixStep::Prop { .. }));
            if all_props {
                let res_loc = self.alloc_i64_temp();
                let PostfixStep::Prop { name: first, .. } = steps[0] else {
                    unreachable!();
                };
                self.emit_get_prop_ic_val_cse(base, first, res_loc)?;
                for step in &steps[1..] {
                    let PostfixStep::Prop { name, .. } = step else {
                        unreachable!();
                    };
                    let sym = self.mc.intern_sym(name);
                    self.emit_get_prop_ic_val(res_loc, sym, res_loc);
                }
                self.emit_deliver_local(res_loc, want);
                self.free_i64_temp(res_loc);
                return Ok(());
            }

            let mark = self.save_temps();
            let recv_loc = self.alloc_i64_temp();
            self.compile_expr_i64(base)?;
            self.body.local_set(recv_loc);
            let base_is_const = self.expr_is_const_local(base);
            let last_idx = steps.len() - 1;
            for (idx, step) in steps.into_iter().enumerate() {
                match step {
                    PostfixStep::Prop { name, .. } => {
                        let sym = self.mc.intern_sym(name);
                        self.emit_get_prop_ic_val(recv_loc, sym, recv_loc);
                    }
                    PostfixStep::MethodCall {
                        prop: MemberProp::Named(prop_name),
                        args,
                        ..
                    } => {
                        let expr_args: Vec<&Expr> = args
                            .iter()
                            .map(|a| match a {
                                CallArg::Expr(e) => e,
                                CallArg::Spread(_) => unreachable!(),
                            })
                            .collect();
                        let out = if idx == last_idx && want == ValRepr::Discard {
                            None
                        } else {
                            Some(recv_loc)
                        };
                        self.emit_fast_reg_method_on_recv(
                            recv_loc,
                            prop_name.as_str(),
                            &expr_args,
                            out,
                            idx == 0 && base_is_const,
                        )?;
                    }
                    _ => unreachable!(),
                }
            }
            if want != ValRepr::Discard {
                self.emit_deliver_local(recv_loc, want);
            }
            self.free_i64_temp(recv_loc);
            self.restore_temps(mark);
            return Ok(());
        }

        // General iterative slot path: handles >=4 args, spread args, computed
        // members, private fields, optional chaining, curried calls, and all
        // suspendable (async/generator) chains in O(1) Rust stack and O(1)
        // receiver/callee shadow slots.
        self.with_dst_slot(want, |this, dst_slot| {
            let this_slot = this.alloc_slot();
            let callee_slot = this.alloc_slot();
            this.compile_expr(base, dst_slot)?;
            for step in steps {
                let step_mark = this.save_temps();
                match step {
                    PostfixStep::Prop { name, optional } => {
                        this.emit_copy_rel_to_rel(dst_slot, this_slot);
                        let sym = this.mc.intern_sym(name);
                        if optional {
                            this.emit_optional_member_guard(this_slot, dst_slot, |this| {
                                this.emit_get_prop_ic(this_slot, sym, dst_slot);
                                Ok(())
                            })?;
                        } else {
                            this.emit_get_prop_ic(this_slot, sym, dst_slot);
                        }
                    }
                    PostfixStep::Elem { key, optional } => {
                        this.emit_copy_rel_to_rel(dst_slot, this_slot);
                        let emit_elem = |this: &mut Self| -> CompileResult<()> {
                            this.compile_expr(key, callee_slot)?;
                            this.emit_get_elem_fast(this_slot, callee_slot, dst_slot);
                            Ok(())
                        };
                        if optional {
                            this.emit_optional_member_guard(this_slot, dst_slot, emit_elem)?;
                        } else {
                            emit_elem(this)?;
                        }
                    }
                    PostfixStep::Private { name, optional } => {
                        this.emit_copy_rel_to_rel(dst_slot, this_slot);
                        let emit_priv = |this: &mut Self| -> CompileResult<()> {
                            this.emit_var_get(&format!("\0priv:{name}"), callee_slot)?;
                            let f = this.mc.import_rt(crate::rt_abi::RtFn::PrivateGet);
                            this.body.local_get(P_RT);
                            this.emit_abs_slot(this_slot);
                            this.emit_abs_slot(callee_slot);
                            this.emit_abs_slot(dst_slot);
                            this.body.call(f);
                            this.emit_check_throw();
                            Ok(())
                        };
                        if optional {
                            this.emit_optional_member_guard(this_slot, dst_slot, emit_priv)?;
                        } else {
                            emit_priv(this)?;
                        }
                    }
                    PostfixStep::MethodCall {
                        prop,
                        mem_opt,
                        args,
                        call_opt,
                    } => {
                        this.emit_copy_rel_to_rel(dst_slot, this_slot);
                        if mem_opt {
                            this.emit_optional_member_guard(this_slot, dst_slot, |this| {
                                this.emit_member_get(this_slot, prop, callee_slot)?;
                                this.emit_invoke_maybe_optional(
                                    callee_slot,
                                    this_slot,
                                    args,
                                    call_opt,
                                    dst_slot,
                                )
                            })?;
                        } else {
                            this.emit_member_get(this_slot, prop, callee_slot)?;
                            this.emit_invoke_maybe_optional(
                                callee_slot,
                                this_slot,
                                args,
                                call_opt,
                                dst_slot,
                            )?;
                        }
                    }
                    PostfixStep::DirectCall { args, call_opt } => {
                        this.emit_copy_rel_to_rel(dst_slot, callee_slot);
                        this.emit_store_undefined(this_slot);
                        this.emit_invoke_maybe_optional(
                            callee_slot,
                            this_slot,
                            args,
                            call_opt,
                            dst_slot,
                        )?;
                    }
                }
                this.restore_temps(step_mark);
            }
            Ok(())
        })
    }

    /// Emits a general slot-marshaled call (direct `eval`, method call with
    /// receiver binding, optional chaining, spread args, or fallback from
    /// `try_emit_fast_reg_call_val` when `fast_call_disabled != 0`).
    pub(in super::super) fn emit_call_generic(
        &mut self,
        callee: &Expr,
        args: &[CallArg],
        optional: bool,
        dst: u32,
    ) -> CompileResult<()> {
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
                    return self.emit_optional_member_guard(this_slot, dst, |this| {
                        this.emit_member_get(this_slot, prop, callee_slot)?;
                        this.emit_invoke_maybe_optional(callee_slot, this_slot, args, optional, dst)
                    });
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
                self.emit_super_member_slot(prop, callee_slot)?;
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
            self.emit_optional_member_guard(callee_slot, dst, |this| {
                this.emit_invoke_with_args(callee_slot, this_slot, args, dst, InvokeKind::Call)
            })
        } else {
            self.emit_invoke_with_args(callee_slot, this_slot, args, dst, InvokeKind::Call)
        }
    }

    pub(super) fn emit_ir_new(
        &mut self,
        callee: &Expr,
        args: &[CallArg],
        want: ValRepr,
    ) -> CompileResult<()> {
        self.with_dst_slot(want, |this, dst_slot| {
            let callee_slot = this.alloc_slot();
            this.compile_expr(callee, callee_slot)?;
            let dummy_this = this.alloc_slot();
            this.emit_invoke_with_args(
                callee_slot,
                dummy_this,
                args,
                dst_slot,
                InvokeKind::Construct,
            )
        })
    }

    pub(super) fn emit_ir_super_call(
        &mut self,
        args: &[CallArg],
        want: ValRepr,
    ) -> CompileResult<()> {
        self.with_dst_slot(want, |this, dst_slot| {
            let sup_slot = this.alloc_slot();
            this.emit_var_get("$super", sup_slot)?;
            let nt_slot = this.alloc_slot();
            if this.is_arrow && this.resolve_var("$new_target").is_some() {
                this.emit_var_get("$new_target", nt_slot)?;
            } else {
                let f_nt = this.mc.import_rt(crate::rt_abi::RtFn::GetNewTarget);
                this.body.local_get(P_RT);
                this.emit_abs_slot(nt_slot);
                this.body.call(f_nt);
            }
            this.emit_invoke_with_args(sup_slot, nt_slot, args, dst_slot, InvokeKind::SuperCall)?;
            // Update active `this` binding from `super()` result.
            if this.is_suspendable() {
                this.emit_copy_rel_to_rel(dst_slot, this.gen_this_slot);
            } else {
                this.emit_copy_rel_to_this(dst_slot);
            }
            if this.uses_captured_this {
                this.emit_var_set("$this", dst_slot)?;
            }
            // Derived class: initialize instance fields & private brands right after `super(...)`.
            if this.resolve_var("\0init_fields").is_some() {
                let init_fn_slot = this.alloc_slot();
                let dummy_dst = this.alloc_slot();
                this.emit_var_get("\0init_fields", init_fn_slot)?;
                this.emit_is_nullish_i32(init_fn_slot);
                this.body.i32_eqz();
                this.body.if_void();
                this.wasm_depth += 1;
                this.emit_call_helper(
                    crate::rt_abi::RtFn::Call,
                    init_fn_slot,
                    dst_slot,
                    dummy_dst,
                    0,
                    dummy_dst,
                );
                this.emit_check_throw();
                this.body.end();
                this.wasm_depth -= 1;
            }
            Ok(())
        })
    }

    pub(super) fn emit_ir_super_member(
        &mut self,
        prop: &MemberProp,
        want: ValRepr,
    ) -> CompileResult<()> {
        self.with_dst_slot(want, |this, dst_slot| {
            this.emit_super_member_slot(prop, dst_slot)
        })
    }

    fn emit_super_member_slot(&mut self, prop: &MemberProp, dst: u32) -> CompileResult<()> {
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

    /// Emits `arg_locs` from `expr_args`, rooting each across any later
    /// potentially-GCing argument.
    pub(in super::super) fn eval_fast_call_args(
        &mut self,
        expr_args: &[&Expr],
    ) -> CompileResult<Vec<u32>> {
        let mut arg_locs = Vec::with_capacity(expr_args.len());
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
        Ok(arg_locs)
    }

    /// Checks a fast register-ABI call's return value (`V_EMPTY` sentinel) and
    /// unwinds on exception.
    pub(in super::super) fn emit_fast_call_check_throw(&mut self, res_loc: Option<u32>) {
        let out_loc = res_loc.unwrap_or(self.l_tmp_i64_a);
        self.body.local_tee(out_loc);
        self.body.i64_const(crate::value::V_EMPTY as i64);
        self.body.i64_eq();
        self.body.if_void();
        self.wasm_depth += 1;
        self.body.i32_const(super::super::ABRUPT_THROW);
        self.body.local_set(self.l_abrupt);
        let target = self.nearest_unwind_depth();
        self.body.br(self.wasm_depth - target);
        self.body.end();
        self.wasm_depth -= 1;
    }

    /// Stores register-evaluated `arg_locs` into a contiguous `ShadowStack`
    /// block, dispatches the slow call path, and loads the result into
    /// `res_loc` if requested.
    pub(in super::super) fn emit_fast_call_slow_invoke(
        &mut self,
        callee: Result<u32, &str>,
        this_loc: Option<u32>,
        arg_locs: &[u32],
        res_loc: Option<u32>,
        use_fast_indirect: bool,
    ) -> CompileResult<()> {
        let mark_slow = self.save_temps();
        let callee_slot = self.alloc_slot();
        let this_slot = self.alloc_slot();
        let argc = arg_locs.len() as u32;
        let args_base = self.alloc_temp_block(argc.max(1));
        let dst_slot = self.alloc_slot();
        for (j, &loc) in arg_locs.iter().enumerate() {
            self.body.local_get(self.l_faddr);
            self.body.local_get(loc);
            self.body.i64_store(3, (args_base + j as u32) * 8);
        }
        if let Some(tl) = this_loc {
            self.body.local_get(self.l_faddr);
            self.body.local_get(tl);
            self.body.i64_store(3, this_slot * 8);
        } else {
            self.emit_store_undefined(this_slot);
        }
        match callee {
            Ok(cl) => {
                self.body.local_get(self.l_faddr);
                self.body.local_get(cl);
                self.body.i64_store(3, callee_slot * 8);
            }
            Err(name) => self.emit_var_get(name, callee_slot)?,
        }
        if use_fast_indirect {
            self.emit_call_fast(callee_slot, this_slot, args_base, argc, dst_slot);
        } else {
            self.emit_call_helper(
                crate::rt_abi::RtFn::Call,
                callee_slot,
                this_slot,
                args_base,
                argc,
                dst_slot,
            );
            self.emit_check_throw();
        }
        if let Some(dst_loc) = res_loc {
            self.body.local_get(self.l_faddr);
            self.body.i64_load(3, dst_slot * 8);
            self.body.local_set(dst_loc);
        }
        self.restore_temps(mark_slow);
        Ok(())
    }
}
