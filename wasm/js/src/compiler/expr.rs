//! Expression, class, operator, assignment, and call lowering to WebAssembly.

use crate::abi::{UNOP_BIT_NOT, UNOP_NEG, UNOP_NOT, UNOP_POS, UNOP_TYPEOF, UNOP_VOID};
use crate::ast::{
    ArrayElem, AssignOp, AssignTarget, BinOp, CallArg, Expr, LogicOp, MemberProp, ObjProp, PropKey,
    UnaryOp, UpdateOp,
};
use crate::error::{CompileError, CompileResult};
use crate::fxhash::FxHashSet as HashSet;
use crate::gc::{PropertyAttrs, ShapeTable};
use crate::value::{
    JsValue, SymId, V_BOOL_FALSE, V_INT_BIAS, V_INT_LO, V_TAG_BASE, to_int32, to_uint32,
};

/// Maximum recursion depth for compile-time constant folding so deeply nested
/// left-leaning non-constant chains stay strictly `O(N)` instead of `O(N^2)`.
const MAX_CONST_EVAL_DEPTH: u32 = 32;

/// Evaluates pure side-effect-free constant literal expressions at compile time
/// according to exact IEEE-754 / ECMA-262 numeric and boolean semantics.
pub(super) fn const_eval_expr(expr: &Expr) -> Option<JsValue> {
    const_eval_expr_depth(expr, 0)
}

fn const_eval_expr_depth(expr: &Expr, depth: u32) -> Option<JsValue> {
    if depth >= MAX_CONST_EVAL_DEPTH {
        return None;
    }
    match expr {
        Expr::Number(n) => Some(JsValue::from_number(*n)),
        Expr::Bool(b) => Some(JsValue::from_bool(*b)),
        Expr::Null => Some(JsValue::NULL),
        Expr::Unary(op, inner) => {
            let v = const_eval_expr_depth(inner, depth + 1)?;
            match op {
                UnaryOp::Neg => v.as_number().map(|n| JsValue::from_number(-n)),
                UnaryOp::Pos => v.as_number().map(JsValue::from_number),
                UnaryOp::BitNot => v.as_number().map(|n| JsValue::from_i32(!to_int32(n))),
                UnaryOp::Not => {
                    let truthy = if let Some(n) = v.as_number() {
                        n != 0.0 && !n.is_nan()
                    } else {
                        v.as_bool().unwrap_or(false)
                    };
                    Some(JsValue::from_bool(!truthy))
                }
                UnaryOp::Void => Some(JsValue::UNDEFINED),
                _ => None,
            }
        }
        Expr::Binary(op, lhs, rhs) => {
            let x = const_eval_expr_depth(lhs, depth + 1)?.as_number()?;
            let y = const_eval_expr_depth(rhs, depth + 1)?.as_number()?;
            let out = match op {
                BinOp::Add => JsValue::from_number(x + y),
                BinOp::Sub => JsValue::from_number(x - y),
                BinOp::Mul => JsValue::from_number(x * y),
                BinOp::Div => JsValue::from_number(x / y),
                BinOp::Mod => JsValue::from_number(x % y),
                BinOp::BitAnd => JsValue::from_i32(to_int32(x) & to_int32(y)),
                BinOp::BitOr => JsValue::from_i32(to_int32(x) | to_int32(y)),
                BinOp::BitXor => JsValue::from_i32(to_int32(x) ^ to_int32(y)),
                BinOp::Shl => JsValue::from_i32(to_int32(x).wrapping_shl(to_uint32(y) & 31)),
                BinOp::Shr => JsValue::from_i32(to_int32(x).wrapping_shr(to_uint32(y) & 31)),
                BinOp::UShr => {
                    JsValue::from_number(f64::from(to_uint32(x).wrapping_shr(to_uint32(y) & 31)))
                }
                BinOp::Lt => JsValue::from_bool(x < y),
                BinOp::Le => JsValue::from_bool(x <= y),
                BinOp::Gt => JsValue::from_bool(x > y),
                BinOp::Ge => JsValue::from_bool(x >= y),
                BinOp::Eq | BinOp::StrictEq => JsValue::from_bool(x == y),
                BinOp::Neq | BinOp::StrictNeq => JsValue::from_bool(x != y),
                _ => return None,
            };
            Some(out)
        }
        _ => None,
    }
}

use super::capture::is_anonymous_fn_def;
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
        if let Some(val) = const_eval_expr(expr) {
            self.body.local_get(self.l_faddr);
            self.body.i64_const(val.to_bits() as i64);
            self.body.i64_store(3, dst * 8);
            return Ok(());
        }
        match expr {
            Expr::Null | Expr::Bool(_) | Expr::Number(_) => {
                unreachable!("handled by const_eval_expr")
            }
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
            Expr::This => {
                if self.uses_captured_this {
                    self.emit_var_get("$this", dst)
                } else if self.is_fast_reg {
                    self.body.local_get(self.l_faddr);
                    self.body.local_get(super::P_FAST_THIS);
                    self.body.i64_store(3, dst * 8);
                    Ok(())
                } else if self.is_suspendable() {
                    self.emit_copy_rel_to_rel(self.gen_this_slot, dst);
                    Ok(())
                } else {
                    self.emit_copy_this_to_rel(dst);
                    Ok(())
                }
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
            Expr::Ident(name) => self.emit_var_get(name, dst),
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
            Expr::Unary(op, arg) => self.compile_unary(*op, arg, dst),
            Expr::Update { op, prefix, target } => self.compile_update(*op, *prefix, target, dst),
            Expr::Binary(op, lhs, rhs) => {
                if !self.is_suspendable() && super::fast_ops::is_fast_binop(*op) {
                    self.compile_expr_i64(expr)?;
                    self.body.local_set(self.l_tmp_i64_a);
                    self.body.local_get(self.l_faddr);
                    self.body.local_get(self.l_tmp_i64_a);
                    self.body.i64_store(3, dst * 8);
                    return Ok(());
                }
                let l = self.alloc_slot();
                let r = self.alloc_slot();
                self.compile_expr(lhs, l)?;
                self.compile_expr(rhs, r)?;
                self.emit_binop(*op, l, r, dst)
            }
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
            Expr::Logical(op, lhs, rhs) => {
                self.compile_expr(lhs, dst)?;
                if self.is_suspendable() {
                    let rhs_bb = self.new_gen_block();
                    let join_bb = self.new_gen_block();
                    match op {
                        LogicOp::And => {
                            self.emit_to_bool_i32(dst);
                        }
                        LogicOp::Or => {
                            self.emit_to_bool_i32(dst);
                            self.body.i32_eqz();
                        }
                        LogicOp::Nullish => {
                            self.emit_is_nullish_i32(dst);
                        }
                    }
                    self.body.if_void();
                    self.wasm_depth += 1;
                    self.emit_gen_goto(rhs_bb);
                    self.body.else_op();
                    self.emit_gen_goto(join_bb);
                    self.body.end();
                    self.wasm_depth -= 1;

                    self.switch_gen_block(rhs_bb);
                    self.compile_expr(rhs, dst)?;
                    self.emit_gen_goto(join_bb);

                    self.switch_gen_block(join_bb);
                    return Ok(());
                }
                match op {
                    LogicOp::And => {
                        self.emit_to_bool_i32(dst);
                        self.body.if_void();
                        self.wasm_depth += 1;
                        self.compile_expr(rhs, dst)?;
                        self.body.end();
                        self.wasm_depth -= 1;
                    }
                    LogicOp::Or => {
                        self.emit_to_bool_i32(dst);
                        self.body.i32_eqz();
                        self.body.if_void();
                        self.wasm_depth += 1;
                        self.compile_expr(rhs, dst)?;
                        self.body.end();
                        self.wasm_depth -= 1;
                    }
                    LogicOp::Nullish => {
                        // Evaluate rhs iff dst is undefined or null.
                        self.emit_is_nullish_i32(dst);
                        self.body.if_void();
                        self.wasm_depth += 1;
                        self.compile_expr(rhs, dst)?;
                        self.body.end();
                        self.wasm_depth -= 1;
                    }
                }
                Ok(())
            }
            Expr::Assign { op, left, right } => self.compile_assign(*op, left, right, dst),
            Expr::Conditional { test, cons, alt } => {
                if self.is_suspendable() {
                    let c = self.alloc_slot();
                    self.compile_expr(test, c)?;
                    let then_bb = self.new_gen_block();
                    let else_bb = self.new_gen_block();
                    let join_bb = self.new_gen_block();
                    self.emit_to_bool_i32(c);
                    self.body.if_void();
                    self.wasm_depth += 1;
                    self.emit_gen_goto(then_bb);
                    self.body.else_op();
                    self.emit_gen_goto(else_bb);
                    self.body.end();
                    self.wasm_depth -= 1;

                    self.switch_gen_block(then_bb);
                    self.compile_expr(cons, dst)?;
                    self.emit_gen_goto(join_bb);

                    self.switch_gen_block(else_bb);
                    self.compile_expr(alt, dst)?;
                    self.emit_gen_goto(join_bb);

                    self.switch_gen_block(join_bb);
                    return Ok(());
                }
                self.compile_cond_i32(test)?;
                self.body.if_void();
                self.wasm_depth += 1;
                self.compile_expr(cons, dst)?;
                self.body.else_op();
                self.compile_expr(alt, dst)?;
                self.body.end();
                self.wasm_depth -= 1;
                Ok(())
            }
            Expr::Sequence(list) => {
                for e in list {
                    self.compile_expr(e, dst)?;
                }
                Ok(())
            }
            Expr::Member {
                obj,
                prop,
                optional,
            } => {
                if !*optional
                    && !self.is_suspendable()
                    && matches!(prop, MemberProp::Named(_) | MemberProp::Computed(_))
                {
                    self.compile_expr_i64(expr)?;
                    self.body.local_set(self.l_tmp_i64_a);
                    self.body.local_get(self.l_faddr);
                    self.body.local_get(self.l_tmp_i64_a);
                    self.body.i64_store(3, dst * 8);
                    return Ok(());
                }
                let obj_slot = self.alloc_slot();
                self.compile_expr(obj, obj_slot)?;
                if *optional {
                    if self.is_suspendable() {
                        let non_null_bb = self.new_gen_block();
                        let join_bb = self.new_gen_block();
                        self.emit_is_nullish_i32(obj_slot);
                        self.body.if_void();
                        self.wasm_depth += 1;
                        self.emit_store_undefined(dst);
                        self.emit_gen_goto(join_bb);
                        self.body.else_op();
                        self.emit_gen_goto(non_null_bb);
                        self.body.end();
                        self.wasm_depth -= 1;

                        self.switch_gen_block(non_null_bb);
                        self.emit_member_get(obj_slot, prop, dst)?;
                        self.emit_gen_goto(join_bb);

                        self.switch_gen_block(join_bb);
                        return Ok(());
                    }
                    self.emit_is_nullish_i32(obj_slot);
                    self.body.if_void();
                    self.wasm_depth += 1;
                    self.emit_store_undefined(dst);
                    self.body.else_op();
                    self.emit_member_get(obj_slot, prop, dst)?;
                    self.body.end();
                    self.wasm_depth -= 1;
                    Ok(())
                } else {
                    self.emit_member_get(obj_slot, prop, dst)
                }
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

    pub(super) fn emit_member_get(
        &mut self,
        obj_slot: u32,
        prop: &MemberProp,
        dst: u32,
    ) -> CompileResult<()> {
        match prop {
            MemberProp::Named(name) => {
                let sym = self.mc.intern_sym(name);
                self.emit_get_prop_ic(obj_slot, sym, dst);
                Ok(())
            }
            MemberProp::Computed(key_expr) => {
                let key_slot = self.alloc_slot();
                self.compile_expr(key_expr, key_slot)?;
                self.emit_get_elem_fast(obj_slot, key_slot, dst);
                Ok(())
            }
            MemberProp::Private(name) => {
                let priv_slot = self.alloc_slot();
                self.emit_var_get(&format!("\0priv:{name}"), priv_slot)?;
                let f = self.mc.import_rt(crate::rt_abi::RtFn::PrivateGet);
                self.body.local_get(P_RT);
                self.emit_abs_slot(obj_slot);
                self.emit_abs_slot(priv_slot);
                self.emit_abs_slot(dst);
                self.body.call(f);
                self.emit_check_throw();
                Ok(())
            }
        }
    }

    pub(super) fn compile_unary(&mut self, op: UnaryOp, arg: &Expr, dst: u32) -> CompileResult<()> {
        // Special cases: `typeof undeclaredIdent` never throws ReferenceError!
        if op == UnaryOp::Typeof
            && let Expr::Ident(name) = arg
            && self.resolve_var(name).is_none()
        {
            let sym = self.mc.intern_sym(name);
            if self.has_direct_eval || self.is_direct_eval {
                let f = self.mc.import_rt(crate::rt_abi::RtFn::EnvOrGlobalTypeof);
                self.body.local_get(P_RT);
                self.body.local_get(self.l_cur_env);
                self.emit_sym_ref(sym);
                self.emit_abs_slot(dst);
                self.body.call(f);
                self.emit_check_throw();
            } else {
                let f = self.mc.import_rt(crate::rt_abi::RtFn::GlobalTypeof);
                self.body.local_get(P_RT);
                self.emit_sym_ref(sym);
                self.emit_abs_slot(dst);
                self.body.call(f);
                self.emit_check_throw();
            }
            return Ok(());
        }
        if op == UnaryOp::Delete {
            match arg {
                Expr::Member { obj, prop, .. } => {
                    let obj_slot = self.alloc_slot();
                    let key_slot = self.alloc_slot();
                    self.compile_expr(obj, obj_slot)?;
                    match prop {
                        MemberProp::Named(s) => {
                            self.emit_const_str(s, key_slot);
                        }
                        MemberProp::Computed(e) => self.compile_expr(e, key_slot)?,
                        MemberProp::Private(_) => {
                            return Err(CompileError::syntax("Private fields can not be deleted"));
                        }
                    }
                    let f = self.mc.import_rt(crate::rt_abi::RtFn::DeleteElem);
                    self.body.local_get(P_RT);
                    self.emit_abs_slot(obj_slot);
                    self.emit_abs_slot(key_slot);
                    self.emit_abs_slot(dst);
                    self.body.i32_const(i32::from(self.is_strict));
                    self.body.call(f);
                    self.emit_check_throw();
                    return Ok(());
                }
                Expr::Ident(_) => {
                    self.emit_store_bool(dst, false);
                    return Ok(());
                }
                other => {
                    let tmp = self.alloc_slot();
                    self.compile_expr(other, tmp)?;
                    self.emit_store_bool(dst, true);
                    return Ok(());
                }
            }
        }
        if op == UnaryOp::Void {
            let tmp = self.alloc_slot();
            self.compile_expr(arg, tmp)?;
            self.emit_store_undefined(dst);
            return Ok(());
        }

        let src = self.alloc_slot();
        self.compile_expr(arg, src)?;
        match op {
            UnaryOp::Not => {
                let d_off = dst * 8;
                self.body.local_get(self.l_faddr);
                self.emit_to_bool_i32(src);
                self.body.i32_eqz();
                self.body.i64_extend_i32_u();
                self.body.i64_const(V_BOOL_FALSE as i64);
                self.body.i64_or();
                self.body.i64_store(3, d_off);
                Ok(())
            }
            UnaryOp::Neg => {
                let s_off = src * 8;
                let d_off = dst * 8;
                self.body.local_get(self.l_faddr);
                self.body.i64_load(3, s_off);
                self.body.local_tee(self.l_tmp_i64_a);
                // Fast path 1: Int50 with n != 0 and n != INT50_MIN
                self.body.i64_const(V_INT_LO as i64);
                self.body.i64_gt_u();
                self.body.local_get(self.l_tmp_i64_a);
                self.body.i64_const(V_INT_BIAS as i64);
                self.body.i64_ne();
                self.body.i32_and();
                self.body.if_void();
                self.wasm_depth += 1;
                // -n + BIAS = (2 * BIAS) - val = 0xFFFC_0000_0000_0000 - val
                self.body.local_get(self.l_faddr);
                self.body.i64_const(V_INT_LO as i64);
                self.body.local_get(self.l_tmp_i64_a);
                self.body.i64_sub();
                self.body.i64_store(3, d_off);
                self.body.else_op();
                // Fast path 2: unbiased f64
                self.body.local_get(self.l_tmp_i64_a);
                self.body.i64_const(V_TAG_BASE as i64);
                self.body.i64_lt_u();
                self.body.if_void();
                self.wasm_depth += 1;
                self.body.local_get(self.l_faddr);
                self.body.local_get(self.l_faddr);
                self.body.f64_load(3, s_off);
                self.body.f64_neg();
                self.body.f64_store(3, d_off);
                self.body.else_op();
                let f = self.mc.import_rt(crate::rt_abi::RtFn::Unary);
                self.body.local_get(P_RT);
                self.body.i32_const(UNOP_NEG as i32);
                self.emit_abs_slot(src);
                self.emit_abs_slot(dst);
                self.body.call(f);
                self.emit_check_throw();
                self.body.end();
                self.wasm_depth -= 1;
                self.body.end();
                self.wasm_depth -= 1;
                Ok(())
            }
            _ => {
                let code = match op {
                    UnaryOp::Pos => UNOP_POS,
                    UnaryOp::BitNot => UNOP_BIT_NOT,
                    UnaryOp::Typeof => UNOP_TYPEOF,
                    UnaryOp::Void => UNOP_VOID,
                    UnaryOp::Not => UNOP_NOT,
                    UnaryOp::Neg => UNOP_NEG,
                    UnaryOp::Delete => unreachable!(),
                };
                let f = self.mc.import_rt(crate::rt_abi::RtFn::Unary);
                self.body.local_get(P_RT);
                self.body.i32_const(code as i32);
                self.emit_abs_slot(src);
                self.emit_abs_slot(dst);
                self.body.call(f);
                self.emit_check_throw();
                Ok(())
            }
        }
    }

    /// Delegates binary operations on ShadowStack slots to the unified
    /// register-backed `emit_binop_val` (or `RtFn::Binop` for `**`, `in`, `instanceof`).
    pub(super) fn emit_binop(
        &mut self,
        op: BinOp,
        lhs: u32,
        rhs: u32,
        dst: u32,
    ) -> CompileResult<()> {
        if super::fast_ops::is_fast_binop(op) {
            let l_val = self.alloc_i64_temp();
            let r_val = self.alloc_i64_temp();
            let res_val = self.alloc_i64_temp();
            self.body.local_get(self.l_faddr);
            self.body.i64_load(3, lhs * 8);
            self.body.local_set(l_val);
            self.body.local_get(self.l_faddr);
            self.body.i64_load(3, rhs * 8);
            self.body.local_set(r_val);
            self.emit_binop_val(op, l_val, r_val, res_val);
            self.body.local_get(self.l_faddr);
            self.body.local_get(res_val);
            self.body.i64_store(3, dst * 8);
            self.free_i64_temp(res_val);
            self.free_i64_temp(r_val);
            self.free_i64_temp(l_val);
        } else {
            let f = self.mc.import_rt(crate::rt_abi::RtFn::Binop);
            self.body.local_get(P_RT);
            self.body.i32_const(super::ir::binop_code(op) as i32);
            self.emit_abs_slot(lhs);
            self.emit_abs_slot(rhs);
            self.emit_abs_slot(dst);
            self.body.call(f);
            self.emit_check_throw();
        }
        Ok(())
    }

    pub(super) fn compile_update(
        &mut self,
        op: UpdateOp,
        prefix: bool,
        target: &AssignTarget,
        dst: u32,
    ) -> CompileResult<()> {
        let delta = if op == UpdateOp::Inc { 1.0 } else { -1.0 };
        let old_num = self.alloc_slot();
        let new_num = self.alloc_slot();

        match target {
            AssignTarget::Ident(name) => {
                self.emit_var_get(name, old_num)?;
                self.emit_to_number_and_add(old_num, new_num, delta);
                self.emit_var_set(name, new_num)?;
                self.emit_copy_rel_to_rel(if prefix { new_num } else { old_num }, dst);
            }
            AssignTarget::Member { obj, prop } => {
                // Evaluate obj and key ONCE (single-eval LHS per ECMA-262).
                let obj_slot = self.alloc_slot();
                self.compile_expr(obj, obj_slot)?;
                match prop {
                    MemberProp::Named(name) => {
                        let sym = self.mc.intern_sym(name);
                        self.emit_get_prop_ic(obj_slot, sym, old_num);
                        self.emit_to_number_and_add(old_num, new_num, delta);
                        self.emit_set_prop_ic(obj_slot, sym, new_num);
                    }
                    MemberProp::Computed(key_expr) => {
                        let key_slot = self.alloc_slot();
                        self.compile_expr(key_expr, key_slot)?;

                        self.emit_get_elem_fast(obj_slot, key_slot, old_num);

                        self.emit_to_number_and_add(old_num, new_num, delta);

                        self.emit_set_elem_fast(obj_slot, key_slot, new_num);
                    }
                    MemberProp::Private(name) => {
                        let priv_slot = self.alloc_slot();
                        self.emit_var_get(&format!("\0priv:{name}"), priv_slot)?;
                        let f_get = self.mc.import_rt(crate::rt_abi::RtFn::PrivateGet);
                        self.body.local_get(P_RT);
                        self.emit_abs_slot(obj_slot);
                        self.emit_abs_slot(priv_slot);
                        self.emit_abs_slot(old_num);
                        self.body.call(f_get);
                        self.emit_check_throw();

                        self.emit_to_number_and_add(old_num, new_num, delta);

                        let f_set = self.mc.import_rt(crate::rt_abi::RtFn::PrivateSet);
                        self.body.local_get(P_RT);
                        self.emit_abs_slot(obj_slot);
                        self.emit_abs_slot(priv_slot);
                        self.emit_abs_slot(new_num);
                        self.body.call(f_set);
                        self.emit_check_throw();
                    }
                }
                self.emit_copy_rel_to_rel(if prefix { new_num } else { old_num }, dst);
            }
            AssignTarget::Pattern(_) => {
                return Err(CompileError::syntax("invalid update target"));
            }
        }
        Ok(())
    }

    pub(super) fn emit_to_number_and_add(&mut self, old_slot: u32, new_slot: u32, delta: f64) {
        let o_off = old_slot * 8;
        let n_off = new_slot * 8;
        let is_inc = delta > 0.0;
        let limit = if is_inc { u64::MAX } else { V_INT_LO };

        self.body.local_get(self.l_faddr);
        self.body.i64_load(3, o_off);
        self.body.local_tee(self.l_tmp_i64_a);
        // Fast path 1: Int50 not at boundary -> raw bits ± 1!
        self.body.i64_const(V_INT_LO as i64);
        self.body.i64_ge_u();
        self.body.local_get(self.l_tmp_i64_a);
        self.body.i64_const(limit as i64);
        self.body.i64_ne();
        self.body.i32_and();
        self.body.if_void();
        self.wasm_depth += 1;
        self.body.local_get(self.l_faddr);
        self.body.local_get(self.l_tmp_i64_a);
        self.body.i64_const(if is_inc { 1 } else { -1 });
        self.body.i64_add();
        self.body.i64_store(3, n_off);
        self.body.else_op();
        // Fast path 2: unbiased f64
        self.body.local_get(self.l_tmp_i64_a);
        self.body.i64_const(V_TAG_BASE as i64);
        self.body.i64_lt_u();
        self.body.if_void();
        self.wasm_depth += 1;
        self.body.local_get(self.l_faddr);
        self.body.local_get(self.l_faddr);
        self.body.f64_load(3, o_off);
        self.body.f64_const(delta);
        self.body.f64_add();
        self.body.f64_store(3, n_off);
        self.body.else_op();
        // Slow path: coerce non-number or handle Int50 boundary overflow
        let f_inc = self.mc.import_rt(crate::rt_abi::RtFn::IncDec);
        self.body.local_get(P_RT);
        self.emit_abs_slot(old_slot);
        self.emit_abs_slot(new_slot);
        self.body.i32_const(if is_inc { 1 } else { -1 });
        self.body.call(f_inc);
        self.emit_check_throw();
        self.body.end();
        self.wasm_depth -= 1;
        self.body.end();
        self.wasm_depth -= 1;
    }

    pub(super) fn compile_assign(
        &mut self,
        op: AssignOp,
        left: &AssignTarget,
        right: &Expr,
        dst: u32,
    ) -> CompileResult<()> {
        if op == AssignOp::Assign {
            match left {
                AssignTarget::Ident(name) => {
                    self.compile_expr_named(right, dst, name)?;
                    self.emit_var_set(name, dst)?;
                }
                AssignTarget::Pattern(pat) => {
                    self.compile_expr(right, dst)?;
                    self.compile_pattern_bind(pat, dst, false)?;
                }
                AssignTarget::Member { obj, prop } => {
                    let obj_slot = self.alloc_slot();
                    self.compile_expr(obj, obj_slot)?;
                    match prop {
                        MemberProp::Named(name) => {
                            self.compile_expr(right, dst)?;
                            let sym = self.mc.intern_sym(name);
                            self.emit_set_prop_ic(obj_slot, sym, dst);
                        }
                        MemberProp::Computed(key_expr) => {
                            let key_slot = self.alloc_slot();
                            self.compile_expr(key_expr, key_slot)?;
                            self.compile_expr(right, dst)?;
                            self.emit_set_elem_fast(obj_slot, key_slot, dst);
                        }
                        MemberProp::Private(name) => {
                            let priv_slot = self.alloc_slot();
                            self.emit_var_get(&format!("\0priv:{name}"), priv_slot)?;
                            self.compile_expr(right, dst)?;
                            let f = self.mc.import_rt(crate::rt_abi::RtFn::PrivateSet);
                            self.body.local_get(P_RT);
                            self.emit_abs_slot(obj_slot);
                            self.emit_abs_slot(priv_slot);
                            self.emit_abs_slot(dst);
                            self.body.call(f);
                            self.emit_check_throw();
                        }
                    }
                }
            }
            return Ok(());
        }

        // Compound or logical assignment: evaluate LHS once!
        let cur_slot = self.alloc_slot();
        let rhs_slot = self.alloc_slot();
        match left {
            AssignTarget::Ident(name) => {
                self.emit_var_get(name, cur_slot)?;
                self.emit_compound_rhs(op, cur_slot, right, rhs_slot, dst, |this, val_slot| {
                    this.emit_var_set(name, val_slot)
                })?;
            }
            AssignTarget::Member { obj, prop } => {
                let obj_slot = self.alloc_slot();
                self.compile_expr(obj, obj_slot)?;
                match prop {
                    MemberProp::Named(name) => {
                        let sym = self.mc.intern_sym(name);
                        self.emit_get_prop_ic(obj_slot, sym, cur_slot);

                        self.emit_compound_rhs(
                            op,
                            cur_slot,
                            right,
                            rhs_slot,
                            dst,
                            |this, val_slot| {
                                this.emit_set_prop_ic(obj_slot, sym, val_slot);
                                Ok(())
                            },
                        )?;
                    }
                    MemberProp::Computed(key_expr) => {
                        let key_slot = self.alloc_slot();
                        self.compile_expr(key_expr, key_slot)?;
                        self.emit_get_elem_fast(obj_slot, key_slot, cur_slot);

                        self.emit_compound_rhs(
                            op,
                            cur_slot,
                            right,
                            rhs_slot,
                            dst,
                            |this, val_slot| {
                                this.emit_set_elem_fast(obj_slot, key_slot, val_slot);
                                Ok(())
                            },
                        )?;
                    }
                    MemberProp::Private(name) => {
                        let priv_slot = self.alloc_slot();
                        self.emit_var_get(&format!("\0priv:{name}"), priv_slot)?;
                        let f_get = self.mc.import_rt(crate::rt_abi::RtFn::PrivateGet);
                        self.body.local_get(P_RT);
                        self.emit_abs_slot(obj_slot);
                        self.emit_abs_slot(priv_slot);
                        self.emit_abs_slot(cur_slot);
                        self.body.call(f_get);
                        self.emit_check_throw();

                        self.emit_compound_rhs(
                            op,
                            cur_slot,
                            right,
                            rhs_slot,
                            dst,
                            |this, val_slot| {
                                let f_set = this.mc.import_rt(crate::rt_abi::RtFn::PrivateSet);
                                this.body.local_get(P_RT);
                                this.emit_abs_slot(obj_slot);
                                this.emit_abs_slot(priv_slot);
                                this.emit_abs_slot(val_slot);
                                this.body.call(f_set);
                                this.emit_check_throw();
                                Ok(())
                            },
                        )?;
                    }
                }
            }
            AssignTarget::Pattern(_) => {
                return Err(CompileError::syntax("invalid compound assignment target"));
            }
        }
        Ok(())
    }

    pub(super) fn emit_compound_rhs<F>(
        &mut self,
        op: AssignOp,
        cur_slot: u32,
        right: &Expr,
        rhs_slot: u32,
        dst: u32,
        mut store: F,
    ) -> CompileResult<()>
    where
        F: FnMut(&mut Self, u32) -> CompileResult<()>,
    {
        match op {
            AssignOp::And | AssignOp::Or | AssignOp::Nullish => {
                self.emit_copy_rel_to_rel(cur_slot, dst);
                if self.is_suspendable() {
                    let rhs_bb = self.new_gen_block();
                    let join_bb = self.new_gen_block();
                    match op {
                        AssignOp::And => {
                            self.emit_to_bool_i32(dst);
                        }
                        AssignOp::Or => {
                            self.emit_to_bool_i32(dst);
                            self.body.i32_eqz();
                        }
                        AssignOp::Nullish => {
                            self.emit_is_nullish_i32(dst);
                        }
                        _ => unreachable!(),
                    }
                    self.body.if_void();
                    self.wasm_depth += 1;
                    self.emit_gen_goto(rhs_bb);
                    self.body.else_op();
                    self.emit_gen_goto(join_bb);
                    self.body.end();
                    self.wasm_depth -= 1;

                    self.switch_gen_block(rhs_bb);
                    self.compile_expr(right, dst)?;
                    store(self, dst)?;
                    self.emit_gen_goto(join_bb);

                    self.switch_gen_block(join_bb);
                } else {
                    match op {
                        AssignOp::And => {
                            self.emit_to_bool_i32(dst);
                        }
                        AssignOp::Or => {
                            self.emit_to_bool_i32(dst);
                            self.body.i32_eqz();
                        }
                        AssignOp::Nullish => {
                            self.emit_is_nullish_i32(dst);
                        }
                        _ => unreachable!(),
                    }
                    self.body.if_void();
                    self.wasm_depth += 1;
                    self.compile_expr(right, dst)?;
                    store(self, dst)?;
                    self.body.end();
                    self.wasm_depth -= 1;
                }
            }
            other => {
                let bin = match other {
                    AssignOp::Add => BinOp::Add,
                    AssignOp::Sub => BinOp::Sub,
                    AssignOp::Mul => BinOp::Mul,
                    AssignOp::Div => BinOp::Div,
                    AssignOp::Mod => BinOp::Mod,
                    AssignOp::Pow => BinOp::Pow,
                    AssignOp::BitAnd => BinOp::BitAnd,
                    AssignOp::BitOr => BinOp::BitOr,
                    AssignOp::BitXor => BinOp::BitXor,
                    AssignOp::Shl => BinOp::Shl,
                    AssignOp::Shr => BinOp::Shr,
                    AssignOp::UShr => BinOp::UShr,
                    _ => unreachable!(),
                };
                self.compile_expr(right, rhs_slot)?;
                self.emit_binop(bin, cur_slot, rhs_slot, dst)?;
                store(self, dst)?;
            }
        }
        Ok(())
    }

    pub(super) fn compile_assign_target_store(
        &mut self,
        target: &AssignTarget,
        src: u32,
    ) -> CompileResult<()> {
        match target {
            AssignTarget::Ident(name) => self.emit_var_set(name, src),
            AssignTarget::Pattern(pat) => self.compile_pattern_bind(pat, src, false),
            AssignTarget::Member { obj, prop } => {
                let obj_slot = self.alloc_slot();
                self.compile_expr(obj, obj_slot)?;
                match prop {
                    MemberProp::Named(name) => {
                        let sym = self.mc.intern_sym(name);
                        self.emit_set_prop_ic(obj_slot, sym, src);
                    }
                    MemberProp::Computed(key_expr) => {
                        let key_slot = self.alloc_slot();
                        self.compile_expr(key_expr, key_slot)?;
                        self.emit_set_elem_fast(obj_slot, key_slot, src);
                    }
                    MemberProp::Private(name) => {
                        let priv_slot = self.alloc_slot();
                        self.emit_var_get(&format!("\0priv:{name}"), priv_slot)?;
                        let f = self.mc.import_rt(crate::rt_abi::RtFn::PrivateSet);
                        self.body.local_get(P_RT);
                        self.emit_abs_slot(obj_slot);
                        self.emit_abs_slot(priv_slot);
                        self.emit_abs_slot(src);
                        self.body.call(f);
                        self.emit_check_throw();
                    }
                }
                Ok(())
            }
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
