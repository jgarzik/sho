//! Aggregate literal, `Math.*`, `Array.prototype.push`, direct self-call, and
//! speculative monomorphic callee inlining helpers for [`super::build::Builder`].

use crate::ast::{ArrayElem, Expr, MemberProp, ObjProp, Pattern};
use crate::feedback::{CallSiteFeedback, deopt_reason};
use crate::fxhash::FxHashSet as HashSet;
use crate::gc::{ARRAY_ELEM_BOXED, ARRAY_ELEM_F64, ARRAY_ELEM_I32};
use crate::jit_ssa::agg::{PolyPropKind, extract_plain_obj_keys};
use crate::jit_ssa::ast_scan::{
    arr_elem_ssa_type, ast_contains_this, collect_var_decls, count_ast_nodes, is_ssa_eligible,
    ta_elem_ssa_type, unify_ssa_types,
};
use crate::jit_ssa::build::{
    Builder, CalleeTarget, EvalMemberProp, InlineFrame, MonoPropHint, VarBinding,
};
use crate::jit_ssa::ir::{SsaOp, SsaTerm, SsaType};
use crate::value::{JsValue, ShapeId};

/// Maximum AST statement/expression budget for a single speculatively inlined callee.
const MAX_INLINE_NODES: usize = 200;
/// Maximum nested speculative inline depth.
const MAX_INLINE_DEPTH: usize = 4;

impl<'a> Builder<'a> {
    /// Clears cached heap layout facts (`ta_kind`, `arr_elem_kind`, `obj_shape`,
    /// `guarded_ref`, `elem_obj_shape`, `hint_shape`) on every live binding
    /// after an arbitrary JS call (`HeapAny`).
    pub(super) fn invalidate_heap_facts(&mut self) {
        let clear = |b: &mut VarBinding| {
            b.ta_kind = None;
            b.arr_elem_kind = None;
            b.obj_shape = None;
            b.guarded_ref = None;
            b.elem_obj_shape = None;
            b.hint_shape = None;
        };
        for b in self.vars.values_mut() {
            clear(b);
        }
        if let Some(tb) = &mut self.this_binding {
            clear(tb);
        }
        for frame in &mut self.inline_stack {
            for b in frame.saved_vars.values_mut() {
                clear(b);
            }
            if let Some(tb) = &mut frame.saved_this {
                clear(tb);
            }
        }
    }

    pub(super) fn merge_branch_heap_facts(
        vars: &mut crate::fxhash::FxHashMap<String, VarBinding>,
        then_live: bool,
        then_vars: &crate::fxhash::FxHashMap<String, VarBinding>,
        else_live: bool,
        else_vars: &crate::fxhash::FxHashMap<String, VarBinding>,
    ) {
        for (name, b) in vars.iter_mut() {
            match (
                then_live.then(|| then_vars.get(name)).flatten(),
                else_live.then(|| else_vars.get(name)).flatten(),
            ) {
                (Some(tb), Some(eb)) => {
                    b.ta_kind = (tb.ta_kind == eb.ta_kind).then_some(tb.ta_kind).flatten();
                    b.arr_elem_kind = (tb.arr_elem_kind == eb.arr_elem_kind)
                        .then_some(tb.arr_elem_kind)
                        .flatten();
                    b.obj_shape = (tb.obj_shape == eb.obj_shape)
                        .then_some(tb.obj_shape)
                        .flatten();
                    b.guarded_ref = (tb.guarded_ref == eb.guarded_ref
                        && (b.ta_kind.is_some()
                            || b.arr_elem_kind.is_some()
                            || b.obj_shape.is_some()))
                    .then_some(tb.guarded_ref)
                    .flatten();
                    b.elem_obj_shape = (tb.elem_obj_shape == eb.elem_obj_shape)
                        .then_some(tb.elem_obj_shape)
                        .flatten();
                    b.hint_shape = (tb.hint_shape == eb.hint_shape)
                        .then_some(tb.hint_shape)
                        .flatten();
                }
                (Some(ob), None) | (None, Some(ob)) => {
                    b.ta_kind = ob.ta_kind;
                    b.arr_elem_kind = ob.arr_elem_kind;
                    b.obj_shape = ob.obj_shape;
                    b.guarded_ref = ob.guarded_ref;
                    b.elem_obj_shape = ob.elem_obj_shape;
                    b.hint_shape = ob.hint_shape;
                }
                (None, None) => {}
            }
        }
    }

    pub(super) fn intersect_loop_heap_facts(
        snap_vars: &mut crate::fxhash::FxHashMap<String, VarBinding>,
        loop_vars: &[String],
        snapshots: &[crate::fxhash::FxHashMap<String, VarBinding>],
    ) -> bool {
        let mut changed = false;
        for (name, sb) in snap_vars.iter_mut() {
            if loop_vars.iter().any(|lv| lv == name) {
                continue;
            }
            for snap in snapshots {
                let Some(ob) = snap.get(name) else { continue };
                if sb.ta_kind != ob.ta_kind && sb.ta_kind.is_some() {
                    sb.ta_kind = None;
                    changed = true;
                }
                if sb.arr_elem_kind != ob.arr_elem_kind && sb.arr_elem_kind.is_some() {
                    sb.arr_elem_kind = None;
                    changed = true;
                }
                if sb.obj_shape != ob.obj_shape && sb.obj_shape.is_some() {
                    sb.obj_shape = None;
                    changed = true;
                }
                if sb.guarded_ref != ob.guarded_ref && sb.guarded_ref.is_some() {
                    sb.guarded_ref = None;
                    changed = true;
                }
                if sb.elem_obj_shape != ob.elem_obj_shape && sb.elem_obj_shape.is_some() {
                    sb.elem_obj_shape = None;
                    changed = true;
                }
                if sb.hint_shape != ob.hint_shape && sb.hint_shape.is_some() {
                    sb.hint_shape = None;
                    changed = true;
                }
                if sb.ta_kind.is_none()
                    && sb.arr_elem_kind.is_none()
                    && sb.obj_shape.is_none()
                    && sb.guarded_ref.is_some()
                {
                    sb.guarded_ref = None;
                    changed = true;
                }
            }
        }
        changed
    }

    pub(super) fn lower_object_lit(&mut self, props: &[ObjProp]) -> Option<VarBinding> {
        let keys = extract_plain_obj_keys(props)?;
        let info = self.ctx.shapes.literal_shapes.get(&keys)?;
        let mut slot_vals = Vec::with_capacity(props.len());
        for p in props {
            let ObjProp::Prop(_, val_expr) = p else {
                return None;
            };
            let vb = self.lower_expr_binding(val_expr)?;
            slot_vals.push(self.coerce_to(vb.val, vb.ty, SsaType::Any)?);
        }
        let obj_ref = self.emit(
            SsaType::ObjRef,
            SsaOp::AllocObj {
                shape: info.shape,
                slots: slot_vals,
            },
        );
        let boxed = self.emit(SsaType::Any, SsaOp::BoxObj(obj_ref));
        Some(VarBinding {
            val: boxed,
            ty: SsaType::Any,
            ta_kind: None,
            arr_elem_kind: None,
            obj_shape: Some(info.shape),
            guarded_ref: Some(obj_ref),
            elem_obj_shape: None,
            hint_shape: None,
        })
    }

    pub(super) fn lower_array_lit(&mut self, elems: &[ArrayElem]) -> Option<VarBinding> {
        let mut lowered = Vec::with_capacity(elems.len());
        for el in elems {
            let ArrayElem::Expr(e) = el else {
                return None;
            };
            lowered.push(self.lower_expr_binding(e)?);
        }
        let elem_kind = if lowered.is_empty() || lowered.iter().all(|v| v.ty == SsaType::Int32) {
            ARRAY_ELEM_I32
        } else if lowered
            .iter()
            .all(|v| matches!(v.ty, SsaType::Int32 | SsaType::Float64))
        {
            ARRAY_ELEM_F64
        } else {
            ARRAY_ELEM_BOXED
        };
        let uniform_obj_shape = if elem_kind == ARRAY_ELEM_BOXED && !lowered.is_empty() {
            let first = lowered[0].obj_shape;
            first.filter(|&s| lowered.iter().all(|v| v.obj_shape == Some(s)))
        } else {
            None
        };
        let target_ty = arr_elem_ssa_type(elem_kind)?;
        let mut vals = Vec::with_capacity(lowered.len());
        for vb in lowered {
            vals.push(self.coerce_to(vb.val, vb.ty, target_ty)?);
        }
        let arr_ref = self.emit(
            SsaType::ObjRef,
            SsaOp::AllocArr {
                elem_kind,
                elems: vals,
            },
        );
        let boxed = self.emit(SsaType::Any, SsaOp::BoxObj(arr_ref));
        Some(VarBinding {
            val: boxed,
            ty: SsaType::Any,
            ta_kind: None,
            arr_elem_kind: Some(elem_kind),
            obj_shape: None,
            guarded_ref: Some(arr_ref),
            elem_obj_shape: uniform_obj_shape,
            hint_shape: None,
        })
    }

    pub(super) fn lower_call(
        &mut self,
        callee: &Expr,
        args: &[crate::ast::CallArg],
    ) -> Option<VarBinding> {
        let mut arg_exprs = Vec::with_capacity(args.len());
        for a in args {
            match a {
                crate::ast::CallArg::Expr(e) => arg_exprs.push(e),
                crate::ast::CallArg::Spread(_) => return None,
            }
        }

        // 1. Intrinsic `Math.*` calls (`imul`, `sqrt`, `abs`, `floor`, `ceil`, `trunc`, `round`, `min`, `max`).
        if let Expr::Member {
            obj,
            prop: MemberProp::Named(mname),
            optional: false,
        } = callee
        {
            if let Expr::Ident(oname) = obj.as_ref()
                && oname == "Math"
                && !self.vars.contains_key("Math")
                && !self.outer_env_names.contains("Math")
            {
                return self.lower_math_call(mname, &arg_exprs);
            }
            let mut eval_ob: Option<VarBinding> = None;
            // Fast 1-argument `arr.push(x)` on a guarded dense `Array`.
            if mname == "push" && arg_exprs.len() == 1 {
                let ob = self.lower_expr_binding(obj)?;
                if let Some(elem_kind) = ob.arr_elem_kind
                    && let Some(arr_ref) = ob.guarded_ref
                {
                    let val_b = self.lower_expr_binding(arg_exprs[0])?;
                    let target_ty = arr_elem_ssa_type(elem_kind)?;
                    if elem_kind != ARRAY_ELEM_BOXED
                        && val_b.ty != target_ty
                        && !(elem_kind == ARRAY_ELEM_F64 && val_b.ty == SsaType::Int32)
                    {
                        return None;
                    }
                    self.ensure_fast_array_guard();
                    let coerced = self.coerce_to(val_b.val, val_b.ty, target_ty)?;
                    let d = self.make_deopt(deopt_reason::DENSE_ARRAY);
                    let new_len = self.emit(
                        SsaType::Int32,
                        SsaOp::ArrayPush {
                            arr_ref,
                            elem_kind,
                            val: coerced,
                            deopt: d,
                        },
                    );
                    return Some(VarBinding::plain(new_len, SsaType::Int32));
                }
                eval_ob = Some(ob);
            }
            // Speculative 1–4-way polymorphic prototype method inlining (`o.step(k)`).
            if self.inline_stack.len() < MAX_INLINE_DEPTH
                && (self.ctx.feedback.deopt_reasons & deopt_reason::SHAPE) == 0
                && let Some(entries) = self.ctx.poly_props.get(mname)
                && let Some(&PolyPropKind::ProtoData {
                    proto_ref,
                    proto_epoch,
                    callee: Some((sid, fidx, _)),
                    ..
                }) = entries.first()
                && entries.iter().all(|e| {
                    matches!(
                        *e,
                        PolyPropKind::ProtoData {
                            proto_ref: pr,
                            proto_epoch: pe,
                            callee: Some((s, f, _)),
                            ..
                        } if pr == proto_ref && pe == proto_epoch && s == sid && f == fidx
                    )
                })
                && let Some(target) = self.ctx.callees_by_id.get(&(sid, fidx)).cloned()
                && is_ssa_eligible(&target.ast)
                && count_ast_nodes(&target.ast.body) <= MAX_INLINE_NODES
            {
                let shapes: Vec<ShapeId> = entries
                    .iter()
                    .filter_map(|e| match *e {
                        PolyPropKind::ProtoData { shape, .. } => Some(shape),
                        _ => None,
                    })
                    .collect();
                let ob = match eval_ob.take() {
                    Some(ob) => ob,
                    None => self.lower_expr_binding(obj)?,
                };
                let d_ep = self.make_deopt(deopt_reason::SHAPE);
                self.emit(
                    SsaType::Bool,
                    SsaOp::GuardProtoEpoch {
                        proto_epoch,
                        deopt: d_ep,
                    },
                );
                let d_sh = self.make_deopt(deopt_reason::SHAPE);
                self.emit(
                    SsaType::ObjRef,
                    SsaOp::GuardPolyProto {
                        obj: ob.val,
                        proto_ref,
                        shapes,
                        deopt: d_sh,
                    },
                );
                return self.inline_method_or_getter(&target, ob, &arg_exprs);
            }
        }

        // 2. Direct self-recursion or feedback-guided speculative inlining of named callees.
        if let Expr::Ident(cname) = callee {
            // Self-recursive direct fast call (preserves O(depth) code size, avoids infinite inline).
            if self.self_name.as_deref() == Some(cname.as_str())
                && self.inline_stack.is_empty()
                && !self.vars.contains_key(cname)
                && arg_exprs.len() == self.ssa.param_count as usize
            {
                let target = self
                    .ctx
                    .callees_by_id
                    .get(&(self.ctx.script_id, self.ctx.func_idx))
                    .or_else(|| self.ctx.callees_by_name.get(cname))?;
                if !target.immutable_binding {
                    if self.outer_env_names.contains(cname) {
                        return None;
                    }
                    let (global_obj_ref, proto_epoch, slot) = target.global_slot?;
                    let d = self.make_deopt(deopt_reason::CALLEE);
                    self.emit(
                        SsaType::Bool,
                        SsaOp::GuardGlobalCallee {
                            global_obj_ref,
                            proto_epoch,
                            slot,
                            expected_table_slot: target.table_slot,
                            deopt: d,
                        },
                    );
                }
                let mut lowered = Vec::with_capacity(arg_exprs.len());
                for ae in arg_exprs {
                    let b = self.lower_expr_binding(ae)?;
                    lowered.push(self.coerce_to(b.val, b.ty, SsaType::Any)?);
                }
                let ret = self.emit(SsaType::Any, SsaOp::CallSelfFast { args: lowered });
                self.invalidate_heap_facts();
                return Some(VarBinding::plain(ret, SsaType::Any));
            }

            // Speculative inlining of a monomorphic sibling / feedback callee.
            if self.inline_stack.len() < MAX_INLINE_DEPTH
                && !self.vars.contains_key(cname)
                && !self.outer_env_names.contains(cname)
                && let Some(target) = self.resolve_inline_callee(cname)
                && target.outer_envs.is_empty()
                && is_ssa_eligible(&target.ast)
                && !ast_contains_this(&target.ast.body)
                && count_ast_nodes(&target.ast.body) <= MAX_INLINE_NODES
                && target.ast.name.as_deref() != self.self_name.as_deref()
            {
                return self.inline_callee(cname, &target, &arg_exprs);
            }

            // Local-variable closure call (`const f = mk(0); f(1)`): emit a
            // 2-way `IsCallee` fast-inline / cold-`CallJsVal` fallback so
            // closure calls inline even post-effect without deopt limitations.
            if self.vars.contains_key(cname) {
                if self.inline_stack.len() < MAX_INLINE_DEPTH
                    && let Some(target) = self.resolve_inline_closure(arg_exprs.len())
                {
                    return self.inline_closure_guarded(cname, &target, &arg_exprs);
                }
                let cb = self.vars.get(cname)?.clone();
                let callee_v = self.coerce_to(cb.val, cb.ty, SsaType::Any)?;
                let mut lowered = Vec::with_capacity(arg_exprs.len());
                for ae in arg_exprs {
                    let b = self.lower_expr_binding(ae)?;
                    lowered.push(self.coerce_to(b.val, b.ty, SsaType::Any)?);
                }
                let ret = self.emit(
                    SsaType::Any,
                    SsaOp::CallJsVal {
                        callee: callee_v,
                        args: lowered,
                    },
                );
                self.invalidate_heap_facts();
                return Some(VarBinding::plain(ret, SsaType::Any));
            }

            // Non-inlined global JS call (e.g. setup factory `const f = mk(0)`).
            if !self.outer_env_names.contains(cname)
                && (self.ctx.global_lex_slots.contains_key(cname)
                    || self.ctx.global_var_slots.contains_key(cname))
            {
                let cb = self.lower_expr_binding(callee)?;
                let callee_v = self.coerce_to(cb.val, cb.ty, SsaType::Any)?;
                let mut lowered = Vec::with_capacity(arg_exprs.len());
                for ae in arg_exprs {
                    let b = self.lower_expr_binding(ae)?;
                    lowered.push(self.coerce_to(b.val, b.ty, SsaType::Any)?);
                }
                let ret = self.emit(
                    SsaType::Any,
                    SsaOp::CallJsVal {
                        callee: callee_v,
                        args: lowered,
                    },
                );
                self.invalidate_heap_facts();
                return Some(VarBinding::plain(ret, SsaType::Any));
            }
        }
        None
    }

    fn resolve_inline_closure(&self, argc: usize) -> Option<CalleeTarget> {
        for t in self.ctx.hot_closures {
            if t.ast.params.len() == argc
                && t.outer_envs.iter().all(|e| e.depth == 0)
                && is_ssa_eligible(&t.ast)
                && !ast_contains_this(&t.ast.body)
                && count_ast_nodes(&t.ast.body) <= MAX_INLINE_NODES
            {
                return Some(t.clone());
            }
        }
        None
    }

    fn inline_closure_guarded(
        &mut self,
        cname: &str,
        target: &CalleeTarget,
        arg_exprs: &[&Expr],
    ) -> Option<VarBinding> {
        let cb = self.vars.get(cname)?.clone();
        let callee_val = self.coerce_to(cb.val, cb.ty, SsaType::Any)?;
        let mut evaluated_args = Vec::with_capacity(arg_exprs.len());
        for ae in arg_exprs {
            evaluated_args.push(self.lower_expr_binding(ae)?);
        }

        let is_ok = self.emit(
            SsaType::Bool,
            SsaOp::IsCallee {
                callee: callee_val,
                expected_table_slot: target.table_slot,
            },
        );
        let fast_bb = self.ssa.new_block(false);
        let slow_bb = self.ssa.new_block(false);
        let return_bb = self.ssa.new_block(false);
        self.terminate(SsaTerm::Branch {
            cond: is_ok,
            then_bb: fast_bb,
            then_args: Vec::new(),
            else_bb: slow_bb,
            else_args: Vec::new(),
        });

        // Slow fallback block: arbitrary JS call (`CallJsVal`) — zero deopt!
        self.switch_block(slow_bb);
        let mut boxed_args = Vec::with_capacity(evaluated_args.len());
        for a in &evaluated_args {
            boxed_args.push(self.coerce_to(a.val, a.ty, SsaType::Any)?);
        }
        let slow_ret = self.emit(
            SsaType::Any,
            SsaOp::CallJsVal {
                callee: callee_val,
                args: boxed_args,
            },
        );
        let slow_end_bb = self.cur_bb;
        self.terminate(SsaTerm::Jump {
            target: return_bb,
            args: vec![slow_ret],
        });

        // Fast inline block: load closure `JsEnv` and inline body directly.
        self.switch_block(fast_bb);
        let env_val = if target.outer_envs.is_empty() {
            None
        } else {
            Some(self.emit(SsaType::Any, SsaOp::LoadFnEnv { callee: callee_val }))
        };

        let saved_vars = std::mem::take(&mut self.vars);
        let saved_consts = std::mem::take(&mut self.const_vars);
        let saved_env_vars = std::mem::take(&mut self.env_vars);
        let saved_outer_env_names = std::mem::replace(
            &mut self.outer_env_names,
            target.outer_envs.iter().map(|e| e.name.clone()).collect(),
        );
        let saved_this = self.this_binding.take();
        self.inline_stack.push(InlineFrame {
            return_bb,
            return_incomings: vec![(slow_end_bb, slow_ret, SsaType::Any)],
            saved_vars,
            saved_consts,
            saved_env_vars,
            saved_outer_env_names,
            saved_this,
        });

        if let Some(ev) = env_val {
            for eb in &target.outer_envs {
                if eb.depth == 0 {
                    self.env_vars
                        .insert(eb.name.clone(), (ev, eb.slot, eb.is_const));
                }
            }
        }

        let undef = self.emit(SsaType::Any, SsaOp::ConstBits(JsValue::UNDEFINED.to_bits()));
        for (i, pat) in target.ast.params.iter().enumerate() {
            let Pattern::Ident(pname) = pat else {
                let frame = self.inline_stack.pop().unwrap();
                self.vars = frame.saved_vars;
                self.const_vars = frame.saved_consts;
                self.env_vars = frame.saved_env_vars;
                self.outer_env_names = frame.saved_outer_env_names;
                self.this_binding = frame.saved_this;
                return None;
            };
            let binding = evaluated_args
                .get(i)
                .cloned()
                .unwrap_or_else(|| VarBinding::plain(undef, SsaType::Any));
            self.vars.insert(pname.clone(), binding);
        }
        let mut hoisted = HashSet::default();
        collect_var_decls(&target.ast.body, &mut hoisted);
        for vn in hoisted {
            self.vars
                .entry(vn)
                .or_insert_with(|| VarBinding::plain(undef, SsaType::Any));
        }

        let res = self.lower_stmts(&target.ast.body);
        if res.is_none() {
            let frame = self.inline_stack.pop().unwrap();
            self.vars = frame.saved_vars;
            self.const_vars = frame.saved_consts;
            self.env_vars = frame.saved_env_vars;
            self.this_binding = frame.saved_this;
            return None;
        }
        if !self.terminated {
            let from_bb = self.cur_bb;
            self.inline_stack
                .last_mut()
                .unwrap()
                .return_incomings
                .push((from_bb, undef, SsaType::Any));
            self.terminate(SsaTerm::Jump {
                target: return_bb,
                args: vec![undef],
            });
        }

        let frame = self.inline_stack.pop().unwrap();
        self.vars = frame.saved_vars;
        self.const_vars = frame.saved_consts;
        self.env_vars = frame.saved_env_vars;
        self.outer_env_names = frame.saved_outer_env_names;
        self.this_binding = frame.saved_this;
        self.ssa.inlined_calls += 1;
        // `slow_bb` executed an arbitrary `CallJsVal` before merging into
        // `return_bb`, so any outer object/array layout facts may be stale.
        self.invalidate_heap_facts();

        for (from_bb, val, ty) in frame.return_incomings {
            if ty != SsaType::Any {
                self.switch_block(from_bb);
                let coerced = self.coerce_to(val, ty, SsaType::Any)?;
                self.ssa.set_term(
                    from_bb,
                    SsaTerm::Jump {
                        target: return_bb,
                        args: vec![coerced],
                    },
                );
            }
        }
        self.switch_block(return_bb);
        let ret_val = self.ssa.add_block_param(return_bb, SsaType::Any);
        Some(VarBinding::plain(ret_val, SsaType::Any))
    }

    fn resolve_inline_callee(&self, cname: &str) -> Option<CalleeTarget> {
        // When `cname` is a local variable/parameter, only resolve via monomorphic
        // `CallSiteFeedback` (and always guard via `GuardCallee` in `inline_callee`).
        if !self.vars.contains_key(cname)
            && let Some(t) = self.ctx.callees_by_name.get(cname)
        {
            return Some(t.clone());
        }
        // Fallback: check monomorphic `CallSiteFeedback` entries for a matching target.
        for fb in self.ctx.feedback.call_sites.values() {
            if let CallSiteFeedback::Mono {
                script_id,
                func_idx,
                ..
            } = *fb
                && let Some(t) = self.ctx.callees_by_id.get(&(script_id, func_idx))
                && t.ast.name.as_deref() == Some(cname)
            {
                return Some(t.clone());
            }
        }
        None
    }

    fn inline_callee(
        &mut self,
        cname: &str,
        target: &CalleeTarget,
        arg_exprs: &[&Expr],
    ) -> Option<VarBinding> {
        let mut evaluated_args = Vec::with_capacity(arg_exprs.len());
        for ae in arg_exprs {
            evaluated_args.push(self.lower_expr_binding(ae)?);
        }

        // Cross-function speculative inlining is ALWAYS guarded:
        // - If `cname` is a local binding, guard its boxed `Any` value with `GuardCallee`.
        // - Otherwise, guard the global slot with `GuardGlobalCallee` (or allow
        //   `target.immutable_binding` only for pure unit tests with synthetic immutable callees).
        if let Some(cb) = self.vars.get(cname).cloned() {
            let boxed = self.coerce_to(cb.val, cb.ty, SsaType::Any)?;
            let d = self.make_deopt(deopt_reason::CALLEE);
            self.emit(
                SsaType::Bool,
                SsaOp::GuardCallee {
                    callee: boxed,
                    expected_table_slot: target.table_slot,
                    deopt: d,
                },
            );
        } else if !target.immutable_binding {
            let (global_obj_ref, proto_epoch, slot) = target.global_slot?;
            let d = self.make_deopt(deopt_reason::CALLEE);
            self.emit(
                SsaType::Bool,
                SsaOp::GuardGlobalCallee {
                    global_obj_ref,
                    proto_epoch,
                    slot,
                    expected_table_slot: target.table_slot,
                    deopt: d,
                },
            );
        }

        let return_bb = self.ssa.new_block(false);
        let saved_vars = std::mem::take(&mut self.vars);
        let saved_consts = std::mem::take(&mut self.const_vars);
        let saved_env_vars = std::mem::take(&mut self.env_vars);
        let saved_outer_env_names = std::mem::replace(
            &mut self.outer_env_names,
            target.outer_envs.iter().map(|e| e.name.clone()).collect(),
        );
        let saved_this = self.this_binding.take();
        self.inline_stack.push(InlineFrame {
            return_bb,
            return_incomings: Vec::new(),
            saved_vars,
            saved_consts,
            saved_env_vars,
            saved_outer_env_names,
            saved_this,
        });

        // Bind callee parameters directly to caller's unboxed `VarBinding`s!
        let undef = self.emit(SsaType::Any, SsaOp::ConstBits(JsValue::UNDEFINED.to_bits()));
        for (i, pat) in target.ast.params.iter().enumerate() {
            let Pattern::Ident(pname) = pat else {
                let frame = self.inline_stack.pop().unwrap();
                self.vars = frame.saved_vars;
                self.const_vars = frame.saved_consts;
                self.env_vars = frame.saved_env_vars;
                self.outer_env_names = frame.saved_outer_env_names;
                self.this_binding = frame.saved_this;
                return None;
            };
            let binding = evaluated_args
                .get(i)
                .cloned()
                .unwrap_or_else(|| VarBinding::plain(undef, SsaType::Any));
            self.vars.insert(pname.clone(), binding);
        }

        let mut hoisted = HashSet::default();
        collect_var_decls(&target.ast.body, &mut hoisted);
        for vn in hoisted {
            self.vars
                .entry(vn)
                .or_insert_with(|| VarBinding::plain(undef, SsaType::Any));
        }

        let res = self.lower_stmts(&target.ast.body);
        if res.is_none() {
            let frame = self.inline_stack.pop().unwrap();
            self.vars = frame.saved_vars;
            self.const_vars = frame.saved_consts;
            self.env_vars = frame.saved_env_vars;
            self.this_binding = frame.saved_this;
            return None;
        }
        if !self.terminated {
            let from_bb = self.cur_bb;
            self.inline_stack
                .last_mut()
                .unwrap()
                .return_incomings
                .push((from_bb, undef, SsaType::Any));
            self.terminate(SsaTerm::Jump {
                target: return_bb,
                args: vec![undef],
            });
        }

        let frame = self.inline_stack.pop().unwrap();
        self.vars = frame.saved_vars;
        self.const_vars = frame.saved_consts;
        self.env_vars = frame.saved_env_vars;
        self.outer_env_names = frame.saved_outer_env_names;
        self.this_binding = frame.saved_this;
        self.ssa.inlined_calls += 1;

        let mut unified_ty: Option<SsaType> = None;
        for &(_, _, ty) in &frame.return_incomings {
            unified_ty = Some(unify_ssa_types(unified_ty, Some(ty)));
        }
        let ret_ty = unified_ty.unwrap_or(SsaType::Any);
        for (from_bb, val, ty) in frame.return_incomings {
            if ty != ret_ty {
                self.switch_block(from_bb);
                let coerced = self.coerce_to(val, ty, ret_ty)?;
                self.ssa.set_term(
                    from_bb,
                    SsaTerm::Jump {
                        target: return_bb,
                        args: vec![coerced],
                    },
                );
            }
        }

        self.switch_block(return_bb);
        let ret_val = self.ssa.add_block_param(return_bb, ret_ty);
        Some(VarBinding::plain(ret_val, ret_ty))
    }

    /// Speculatively inlines a guarded prototype method or getter body with
    /// `this` bound directly to `receiver`.
    pub(super) fn inline_method_or_getter(
        &mut self,
        target: &CalleeTarget,
        receiver: VarBinding,
        arg_exprs: &[&Expr],
    ) -> Option<VarBinding> {
        if self.inline_stack.len() >= MAX_INLINE_DEPTH
            || !is_ssa_eligible(&target.ast)
            || count_ast_nodes(&target.ast.body) > MAX_INLINE_NODES
            || (target.ast.is_arrow && ast_contains_this(&target.ast.body))
        {
            return None;
        }
        let mut evaluated_args = Vec::with_capacity(arg_exprs.len());
        for ae in arg_exprs {
            evaluated_args.push(self.lower_expr_binding(ae)?);
        }
        let return_bb = self.ssa.new_block(false);
        let saved_vars = std::mem::take(&mut self.vars);
        let saved_consts = std::mem::take(&mut self.const_vars);
        let saved_env_vars = std::mem::take(&mut self.env_vars);
        let saved_outer_env_names = std::mem::replace(
            &mut self.outer_env_names,
            target.outer_envs.iter().map(|e| e.name.clone()).collect(),
        );
        let saved_this = self.this_binding.replace(receiver);
        self.inline_stack.push(InlineFrame {
            return_bb,
            return_incomings: Vec::new(),
            saved_vars,
            saved_consts,
            saved_env_vars,
            saved_outer_env_names,
            saved_this,
        });

        let undef = self.emit(SsaType::Any, SsaOp::ConstBits(JsValue::UNDEFINED.to_bits()));
        for (i, pat) in target.ast.params.iter().enumerate() {
            let Pattern::Ident(pname) = pat else {
                let frame = self.inline_stack.pop().unwrap();
                self.vars = frame.saved_vars;
                self.const_vars = frame.saved_consts;
                self.env_vars = frame.saved_env_vars;
                self.outer_env_names = frame.saved_outer_env_names;
                self.this_binding = frame.saved_this;
                return None;
            };
            let binding = evaluated_args
                .get(i)
                .cloned()
                .unwrap_or_else(|| VarBinding::plain(undef, SsaType::Any));
            self.vars.insert(pname.clone(), binding);
        }
        let mut hoisted = HashSet::default();
        collect_var_decls(&target.ast.body, &mut hoisted);
        for vn in hoisted {
            self.vars
                .entry(vn)
                .or_insert_with(|| VarBinding::plain(undef, SsaType::Any));
        }

        let res = self.lower_stmts(&target.ast.body);
        if res.is_none() {
            let frame = self.inline_stack.pop().unwrap();
            self.vars = frame.saved_vars;
            self.const_vars = frame.saved_consts;
            self.env_vars = frame.saved_env_vars;
            self.this_binding = frame.saved_this;
            return None;
        }
        if !self.terminated {
            let from_bb = self.cur_bb;
            self.inline_stack
                .last_mut()
                .unwrap()
                .return_incomings
                .push((from_bb, undef, SsaType::Any));
            self.terminate(SsaTerm::Jump {
                target: return_bb,
                args: vec![undef],
            });
        }

        let frame = self.inline_stack.pop().unwrap();
        self.vars = frame.saved_vars;
        self.const_vars = frame.saved_consts;
        self.env_vars = frame.saved_env_vars;
        self.outer_env_names = frame.saved_outer_env_names;
        self.this_binding = frame.saved_this;
        self.ssa.inlined_calls += 1;

        let mut unified_ty: Option<SsaType> = None;
        for &(_, _, ty) in &frame.return_incomings {
            unified_ty = Some(unify_ssa_types(unified_ty, Some(ty)));
        }
        let ret_ty = unified_ty.unwrap_or(SsaType::Any);
        for (from_bb, val, ty) in frame.return_incomings {
            if ty != ret_ty {
                self.switch_block(from_bb);
                let coerced = self.coerce_to(val, ty, ret_ty)?;
                self.ssa.set_term(
                    from_bb,
                    SsaTerm::Jump {
                        target: return_bb,
                        args: vec![coerced],
                    },
                );
            }
        }
        self.switch_block(return_bb);
        let ret_val = self.ssa.add_block_param(return_bb, ret_ty);
        Some(VarBinding::plain(ret_val, ret_ty))
    }

    fn lower_math_call(&mut self, method: &str, args: &[&Expr]) -> Option<VarBinding> {
        self.ensure_fast_math_guard();
        match (method, args) {
            ("imul", [a, b]) => {
                let av = self.lower_expr_binding(a)?;
                let bv = self.lower_expr_binding(b)?;
                let ai = self.coerce_i32_bitwise(av.val, av.ty)?;
                let bi = self.coerce_i32_bitwise(bv.val, bv.ty)?;
                let r = self.emit(SsaType::Int32, SsaOp::I32Mul(ai, bi));
                Some(VarBinding::plain(r, SsaType::Int32))
            }
            ("sqrt", [a]) => {
                let av = self.lower_expr_binding(a)?;
                let af = self.coerce_to(av.val, av.ty, SsaType::Float64)?;
                let r = self.emit(SsaType::Float64, SsaOp::F64Sqrt(af));
                Some(VarBinding::plain(r, SsaType::Float64))
            }
            ("abs", [a]) => {
                let av = self.lower_expr_binding(a)?;
                let af = self.coerce_to(av.val, av.ty, SsaType::Float64)?;
                let r = self.emit(SsaType::Float64, SsaOp::F64Abs(af));
                Some(VarBinding::plain(r, SsaType::Float64))
            }
            ("floor", [a]) => {
                let av = self.lower_expr_binding(a)?;
                let af = self.coerce_to(av.val, av.ty, SsaType::Float64)?;
                let r = self.emit(SsaType::Float64, SsaOp::F64Floor(af));
                Some(VarBinding::plain(r, SsaType::Float64))
            }
            ("ceil", [a]) => {
                let av = self.lower_expr_binding(a)?;
                let af = self.coerce_to(av.val, av.ty, SsaType::Float64)?;
                let r = self.emit(SsaType::Float64, SsaOp::F64Ceil(af));
                Some(VarBinding::plain(r, SsaType::Float64))
            }
            ("trunc", [a]) => {
                let av = self.lower_expr_binding(a)?;
                let af = self.coerce_to(av.val, av.ty, SsaType::Float64)?;
                let r = self.emit(SsaType::Float64, SsaOp::F64Trunc(af));
                Some(VarBinding::plain(r, SsaType::Float64))
            }
            ("round", [a]) => {
                let av = self.lower_expr_binding(a)?;
                let af = self.coerce_to(av.val, av.ty, SsaType::Float64)?;
                let r = self.emit(SsaType::Float64, SsaOp::F64Round(af));
                Some(VarBinding::plain(r, SsaType::Float64))
            }
            ("min", [a, b]) => {
                let av = self.lower_expr_binding(a)?;
                let bv = self.lower_expr_binding(b)?;
                let af = self.coerce_to(av.val, av.ty, SsaType::Float64)?;
                let bf = self.coerce_to(bv.val, bv.ty, SsaType::Float64)?;
                let r = self.emit(SsaType::Float64, SsaOp::F64Min(af, bf));
                Some(VarBinding::plain(r, SsaType::Float64))
            }
            ("max", [a, b]) => {
                let av = self.lower_expr_binding(a)?;
                let bv = self.lower_expr_binding(b)?;
                let af = self.coerce_to(av.val, av.ty, SsaType::Float64)?;
                let bf = self.coerce_to(bv.val, bv.ty, SsaType::Float64)?;
                let r = self.emit(SsaType::Float64, SsaOp::F64Max(af, bf));
                Some(VarBinding::plain(r, SsaType::Float64))
            }
            _ => None,
        }
    }

    pub(super) fn lower_member_set_eval(
        &mut self,
        ob: &VarBinding,
        prop: &EvalMemberProp<'_>,
        rhs: &VarBinding,
    ) -> Option<Option<ShapeId>> {
        match prop {
            EvalMemberProp::Named(pname) => {
                // Shape-transition store (`obj.newProp = val`) on a known literal shape.
                if let Some(sid) = ob.obj_shape
                    && let Some(obj_ref) = ob.guarded_ref
                    && !self
                        .ctx
                        .shapes
                        .shape_props
                        .get(&sid)
                        .is_some_and(|m| m.contains_key(*pname))
                    && let Some(&(to_shape, slot, to_inline)) = self
                        .ctx
                        .shapes
                        .shape_transitions
                        .get(&(sid, (*pname).to_owned()))
                {
                    let boxed = self.coerce_to(rhs.val, rhs.ty, SsaType::Any)?;
                    self.ensure_obj_proto_epoch_guard();
                    let d = self.make_deopt(deopt_reason::SHAPE);
                    self.emit(
                        SsaType::Bool,
                        SsaOp::StoreObjPropTransition {
                            obj_ref,
                            from_shape: sid,
                            to_shape,
                            slot,
                            is_inline: to_inline,
                            prop_name: (*pname).to_owned(),
                            val: boxed,
                            deopt: d,
                        },
                    );
                    return Some(Some(to_shape));
                }
                let hint = ob
                    .obj_shape
                    .or(ob.hint_shape)
                    .and_then(|sid| {
                        self.ctx
                            .shapes
                            .shape_props
                            .get(&sid)
                            .and_then(|m| m.get(*pname))
                            .map(|&(slot, is_inline, writable)| MonoPropHint {
                                shape: sid,
                                slot,
                                is_inline,
                                writable,
                            })
                    })
                    .or_else(|| self.ctx.mono_props.get(*pname).copied())?;
                if !hint.writable
                    || ((self.ctx.feedback.deopt_reasons & deopt_reason::SHAPE) != 0
                        && ob.obj_shape != Some(hint.shape))
                {
                    return None;
                }
                let obj_ref = if ob.obj_shape == Some(hint.shape)
                    && let Some(r) = ob.guarded_ref
                {
                    r
                } else {
                    let d = self.make_deopt(deopt_reason::SHAPE);
                    self.emit(
                        SsaType::ObjRef,
                        SsaOp::GuardShape {
                            obj: ob.val,
                            shape: hint.shape,
                            deopt: d,
                        },
                    )
                };
                let boxed = self.coerce_to(rhs.val, rhs.ty, SsaType::Any)?;
                self.emit(
                    SsaType::Bool,
                    SsaOp::StoreObjProp {
                        obj_ref,
                        shape: hint.shape,
                        slot: hint.slot,
                        is_inline: hint.is_inline,
                        prop_name: (*pname).to_owned(),
                        val: boxed,
                    },
                );
                Some(None)
            }
            EvalMemberProp::Computed(ib) => {
                if let Some(kind) = ob.ta_kind
                    && let Some(ta_ref) = ob.guarded_ref
                {
                    let idx_u32 = self.coerce_to(ib.val, ib.ty, SsaType::U32)?;
                    let ptr = self.emit(SsaType::Ptr, SsaOp::LoadTaPtr { ta_ref });
                    let len = self.emit(SsaType::U32, SsaOp::LoadTaLen { ta_ref });
                    let d = self.make_deopt(deopt_reason::BOUNDS);
                    self.emit(
                        SsaType::Bool,
                        SsaOp::BoundsCheck {
                            idx: idx_u32,
                            len,
                            deopt: d,
                        },
                    );
                    let elem_ty = ta_elem_ssa_type(kind)?;
                    let store_val = if elem_ty == SsaType::Int32 {
                        self.coerce_i32_bitwise(rhs.val, rhs.ty)?
                    } else {
                        self.coerce_to(rhs.val, rhs.ty, elem_ty)?
                    };
                    self.emit(
                        SsaType::Bool,
                        SsaOp::StoreTaElem {
                            ta_ref,
                            ptr,
                            idx: idx_u32,
                            kind,
                            val: store_val,
                        },
                    );
                    return Some(None);
                }
                if let Some(elem_kind) = ob.arr_elem_kind
                    && let Some(arr_ref) = ob.guarded_ref
                {
                    let idx_u32 = self.coerce_to(ib.val, ib.ty, SsaType::U32)?;
                    let ptr = self.emit(SsaType::Ptr, SsaOp::LoadArrPtr { arr_ref });
                    let len = self.emit(SsaType::U32, SsaOp::LoadArrLen { arr_ref });
                    let d = self.make_deopt(deopt_reason::BOUNDS);
                    self.emit(
                        SsaType::Bool,
                        SsaOp::BoundsCheck {
                            idx: idx_u32,
                            len,
                            deopt: d,
                        },
                    );
                    let elem_ty = arr_elem_ssa_type(elem_kind)?;
                    if elem_kind == ARRAY_ELEM_BOXED {
                        // Guard existing slot is not a hole so `Array.prototype` setters cannot be skipped.
                        let cur = self.emit(
                            SsaType::Any,
                            SsaOp::LoadArrElem {
                                arr_ref,
                                ptr,
                                idx: idx_u32,
                                elem_kind,
                            },
                        );
                        let hd = self.make_deopt(deopt_reason::DENSE_ARRAY);
                        self.emit(
                            SsaType::Any,
                            SsaOp::GuardNotHole {
                                arr_ref,
                                idx: idx_u32,
                                val: cur,
                                deopt: hd,
                            },
                        );
                    }
                    let store_val = self.coerce_to(rhs.val, rhs.ty, elem_ty)?;
                    self.emit(
                        SsaType::Bool,
                        SsaOp::StoreArrElem {
                            arr_ref,
                            ptr,
                            idx: idx_u32,
                            elem_kind,
                            val: store_val,
                        },
                    );
                    return Some(None);
                }
                None
            }
        }
    }
}
