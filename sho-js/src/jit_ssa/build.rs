//! AST -> JS-semantic SSA IR builder (`jit_ssa::build`) with:
//! - Parameter, `var`, `let`, and `const` unboxing (driven by `FunctionFeedback`
//!   and asm.js-style `a = a | 0` / `a = +a` / `Math.imul` patterns).
//! - Loop-header block-parameter (phi) construction for `for`, `while`, and
//!   `do..while` loops.
//! - Feedback-guided speculative inlining of monomorphic helper functions
//!   (sibling/callee ASTs up to `MAX_INLINE_NODES` and depth `MAX_INLINE_DEPTH`).
//! - TypedArray, dense Array, and monomorphic object property lowering with
//!   explicit JS-alias classes and deopt snapshots.

use std::sync::Arc;

use crate::ast::{
    AssignOp, AssignTarget, BinOp, Expr, ForInit, FuncNode, MemberProp, Pattern, Stmt, UnaryOp,
    UpdateOp, VarKind,
};
use crate::feedback::{FunctionFeedback, TypeFeedback, deopt_reason};
use crate::fxhash::{FxHashMap as HashMap, FxHashSet as HashSet};
use crate::gc::{ARRAY_ELEM_BOXED, TypedArrayKind};
use crate::jit_ssa::agg::{LiteralShapeCatalog, PolyPropKind};
use crate::jit_ssa::ast_scan::{
    arr_elem_ssa_type, assign_to_binop, collect_mutated_in_expr, collect_mutated_in_stmt,
    collect_var_decls, is_ssa_eligible, stmt_may_assign_f64, ta_elem_ssa_type, unify_ssa_types,
};
use crate::jit_ssa::ir::{BlockId, CmpOp, DeoptId, SsaFunc, SsaOp, SsaTerm, SsaType, ValId};
use crate::value::{JsValue, ShapeId};

/// Context supplied by the Tier-2 driver when building an [`SsaFunc`].
pub struct BuildContext<'a> {
    pub script_id: u32,
    pub func_idx: u32,
    pub feedback: &'a FunctionFeedback,
    /// Available sibling/callee ASTs keyed by function name (for direct/mono inlining).
    pub callees_by_name: &'a HashMap<String, CalleeTarget>,
    /// Available callees keyed by `(script_id, func_idx)` (for feedback-guided inlining).
    pub callees_by_id: &'a HashMap<(u32, u32), CalleeTarget>,
    /// Optional known monomorphic property layout keyed by property name (from `PropIc` snapshot).
    pub mono_props: &'a HashMap<String, MonoPropHint>,
    /// Optional 1–4-way polymorphic property / prototype method / getter hints keyed by name.
    pub poly_props: &'a HashMap<String, Vec<PolyPropKind>>,
    /// Pre-built object literal shapes and shape transitions.
    pub shapes: &'a LiteralShapeCatalog,
    /// Non-shadowed `globalThis` own data property slots `(global_obj_ref, proto_epoch, slot)`.
    pub global_var_slots: &'a HashMap<String, (u32, u32, u16)>,
    /// Top-level global lexical (`let`/`const`) cell hints.
    pub global_lex_slots: &'a HashMap<String, GlobalLexHint>,
    /// Hot closure candidates (sorted by descending call count) for guarded 2-way inlining.
    pub hot_closures: &'a [CalleeTarget],
}

/// Snapshot metadata for a top-level global lexical (`let`/`const`) binding.
#[derive(Clone, Copy, Debug)]
pub struct GlobalLexHint {
    pub slot: u32,
    pub is_const: bool,
    pub arr_elem_kind: Option<u8>,
    pub ta_kind: Option<TypedArrayKind>,
}

/// Target metadata for a candidate inlineable JS function.
#[derive(Clone)]
pub struct CalleeTarget {
    pub script_id: u32,
    pub func_idx: u32,
    pub table_slot: u32,
    pub ast: Arc<FuncNode>,
    pub immutable_binding: bool,
    /// When `Some((global_obj_ref, proto_epoch, slot))`, this callee lives on
    /// `globalThis` at `slot` and is guarded via `GuardGlobalCallee` (100% sound
    /// under global reassignment, deletion, and `vm.runInContext` swaps, and
    /// hoisted out of loops by LICM).
    pub global_slot: Option<(u32, u32, u16)>,
    /// Captured outer `JsEnv` bindings for closure-call inlining.
    pub outer_envs: Vec<crate::feedback::EnvBindingInfo>,
}

/// Known monomorphic own-property slot layout for a property name.
#[derive(Clone, Copy, Debug)]
pub struct MonoPropHint {
    pub shape: ShapeId,
    pub slot: u16,
    pub is_inline: bool,
    pub writable: bool,
}

#[derive(Clone)]
pub(super) struct VarBinding {
    pub(super) val: ValId,
    pub(super) ty: SsaType,
    /// When `Some`, this variable is known to hold a guarded `TypedArray` of `kind`.
    pub(super) ta_kind: Option<TypedArrayKind>,
    /// When `Some`, this variable is known to hold a guarded dense `Array` of `elem_kind`.
    pub(super) arr_elem_kind: Option<u8>,
    /// When `Some`, this variable is known to hold an ordinary object of `ShapeId`.
    pub(super) obj_shape: Option<ShapeId>,
    /// Guarded `GcRef` `U32` value corresponding to `ta_kind` / `arr_elem_kind` / `obj_shape`.
    pub(super) guarded_ref: Option<ValId>,
    /// When `Some`, a dense boxed array whose elements were initialized with uniform `ShapeId`.
    pub(super) elem_obj_shape: Option<ShapeId>,
    /// Unchecked shape hint (e.g. from reading an element of a uniform-shape boxed array).
    pub(super) hint_shape: Option<ShapeId>,
}

impl VarBinding {
    pub(super) fn plain(val: ValId, ty: SsaType) -> Self {
        Self {
            val,
            ty,
            ta_kind: None,
            arr_elem_kind: None,
            obj_shape: None,
            guarded_ref: None,
            elem_obj_shape: None,
            hint_shape: None,
        }
    }
}

struct LoopTargets {
    break_bb: BlockId,
    continue_bb: BlockId,
    /// Variables threaded through loop header / exit phis.
    loop_vars: Vec<String>,
    /// Static SSA types expected by the loop header / continue / exit phis.
    phi_types: Vec<SsaType>,
    /// Observed wider types on any `break` / `continue` edge triggering retry.
    widened_types: Vec<Option<SsaType>>,
    break_incomings: Vec<(BlockId, Vec<ValId>)>,
    continue_incomings: Vec<(BlockId, Vec<ValId>)>,
}

pub(super) struct InlineFrame {
    pub(super) return_bb: BlockId,
    pub(super) return_incomings: Vec<(BlockId, ValId, SsaType)>,
    pub(super) saved_vars: HashMap<String, VarBinding>,
    pub(super) saved_consts: HashSet<String>,
    pub(super) saved_env_vars: HashMap<String, (ValId, u16, bool)>,
    pub(super) saved_this: Option<VarBinding>,
}

enum EvalMemberProp<'a> {
    Named(&'a str),
    Computed(VarBinding),
}

/// Attempts to build a JS-semantic [`SsaFunc`] from `func` + live feedback.
/// Returns `None` if `func` uses unsupported dynamic JS features (generators,
/// async, `try/catch`, `with`, `eval`, closures capturing locals, etc.),
/// allowing seamless fallback to the baseline Cranelift pipeline.
pub fn build_ssa_func(func: &FuncNode, ctx: &BuildContext<'_>) -> Option<SsaFunc> {
    if !is_ssa_eligible(func) {
        return None;
    }

    let name = func.name.clone().unwrap_or_default();
    let param_count = u16::try_from(func.params.len()).ok()?;
    let ssa = SsaFunc::new(name.clone(), ctx.script_id, ctx.func_idx, param_count);

    let mut b = Builder {
        ssa,
        ctx,
        cur_bb: BlockId(0),
        terminated: false,
        vars: HashMap::default(),
        const_vars: HashSet::default(),
        env_vars: HashMap::default(),
        this_binding: None,
        self_name: func.name.clone(),
        is_strict: func.is_strict,
        loops: Vec::new(),
        inline_stack: Vec::new(),
        stmt_counter: 0,
        has_fast_math_guard: false,
        has_fast_ta_guard: false,
        has_fast_array_guard: false,
    };

    // Bind formal parameters and speculatively unbox based on feedback.
    let deopt_reasons = ctx.feedback.deopt_reasons;
    for (idx, pat) in func.params.iter().enumerate() {
        let Pattern::Ident(pname) = pat else {
            return None;
        };
        let raw_param = b.emit(SsaType::Any, SsaOp::Param(idx as u16));
        let tf = ctx
            .feedback
            .param_types
            .get(idx)
            .copied()
            .unwrap_or(TypeFeedback::NONE);
        let ta_hint = ctx.feedback.param_ta_kinds.get(idx).copied().flatten();
        let arr_hint = ctx
            .feedback
            .param_arr_elem_kinds
            .get(idx)
            .copied()
            .flatten();

        let binding = if tf.is_always_int32()
            && (deopt_reasons & (deopt_reason::PARAM_TYPE | deopt_reason::INT32_OVERFLOW)) == 0
        {
            let d = b.make_deopt(deopt_reason::PARAM_TYPE);
            let v = b.emit(
                SsaType::Int32,
                SsaOp::GuardInt32 {
                    val: raw_param,
                    deopt: d,
                },
            );
            VarBinding::plain(v, SsaType::Int32)
        } else if tf.is_always_number() && (deopt_reasons & deopt_reason::PARAM_TYPE) == 0 {
            let d = b.make_deopt(deopt_reason::PARAM_TYPE);
            let v = b.emit(
                SsaType::Float64,
                SsaOp::GuardNumber {
                    val: raw_param,
                    deopt: d,
                },
            );
            VarBinding::plain(v, SsaType::Float64)
        } else if tf.is_always_typed_array()
            && let Some(kind) = ta_hint
            && (deopt_reasons & deopt_reason::TYPED_ARRAY) == 0
        {
            b.ensure_fast_ta_guard();
            let d = b.make_deopt(deopt_reason::TYPED_ARRAY);
            let ta_ref = b.emit(
                SsaType::ObjRef,
                SsaOp::GuardTypedArray {
                    obj: raw_param,
                    kind,
                    deopt: d,
                },
            );
            VarBinding {
                val: raw_param,
                ty: SsaType::Any,
                ta_kind: Some(kind),
                arr_elem_kind: None,
                obj_shape: None,
                guarded_ref: Some(ta_ref),
                elem_obj_shape: None,
                hint_shape: None,
            }
        } else if tf.is_always_dense_array()
            && let Some(elem_kind) = arr_hint
            && (deopt_reasons & deopt_reason::DENSE_ARRAY) == 0
        {
            let d = b.make_deopt(deopt_reason::DENSE_ARRAY);
            let arr_ref = b.emit(
                SsaType::ObjRef,
                SsaOp::GuardDenseArray {
                    obj: raw_param,
                    elem_kind,
                    deopt: d,
                },
            );
            VarBinding {
                val: raw_param,
                ty: SsaType::Any,
                ta_kind: None,
                arr_elem_kind: Some(elem_kind),
                obj_shape: None,
                guarded_ref: Some(arr_ref),
                elem_obj_shape: None,
                hint_shape: None,
            }
        } else {
            VarBinding::plain(raw_param, SsaType::Any)
        };
        b.vars.insert(pname.clone(), binding);
    }

    // Hoist `var` declarations to function entry as `undefined` (will be refined
    // to unboxed Int32/Float64 upon first numeric initialization!).
    let mut hoisted_vars = HashSet::default();
    collect_var_decls(&func.body, &mut hoisted_vars);
    let undef = b.emit(SsaType::Any, SsaOp::ConstBits(JsValue::UNDEFINED.to_bits()));
    for vn in hoisted_vars {
        b.vars
            .entry(vn)
            .or_insert_with(|| VarBinding::plain(undef, SsaType::Any));
    }

    b.lower_stmts(&func.body)?;
    if !b.terminated {
        let ret = b.emit(SsaType::Any, SsaOp::ConstBits(JsValue::UNDEFINED.to_bits()));
        b.terminate(SsaTerm::Return(ret));
    }

    Some(b.ssa)
}

pub(super) struct Builder<'a> {
    pub(super) ssa: SsaFunc,
    pub(super) ctx: &'a BuildContext<'a>,
    pub(super) cur_bb: BlockId,
    pub(super) terminated: bool,
    pub(super) vars: HashMap<String, VarBinding>,
    pub(super) const_vars: HashSet<String>,
    /// Captured `depth == 0` outer `JsEnv` bindings `(env_val, slot, is_const)`
    /// active while lowering an inlined closure body.
    pub(super) env_vars: HashMap<String, (ValId, u16, bool)>,
    /// Active receiver binding while lowering an inlined method or getter body.
    pub(super) this_binding: Option<VarBinding>,
    pub(super) self_name: Option<String>,
    is_strict: bool,
    loops: Vec<LoopTargets>,
    pub(super) inline_stack: Vec<InlineFrame>,
    stmt_counter: u32,
    has_fast_math_guard: bool,
    has_fast_ta_guard: bool,
    has_fast_array_guard: bool,
}

impl<'a> Builder<'a> {
    pub(super) fn emit(&mut self, ty: SsaType, op: SsaOp) -> ValId {
        self.ssa.emit(self.cur_bb, ty, op)
    }

    pub(super) fn terminate(&mut self, term: SsaTerm) {
        if !self.terminated {
            self.ssa.set_term(self.cur_bb, term);
            self.terminated = true;
        }
    }

    pub(super) fn switch_block(&mut self, bb: BlockId) {
        self.cur_bb = bb;
        self.terminated = false;
    }

    pub(super) fn make_deopt(&mut self, reason: u32) -> DeoptId {
        let mut locals: Vec<(String, ValId)> =
            self.vars.iter().map(|(k, v)| (k.clone(), v.val)).collect();
        locals.sort_by(|a, b| a.0.cmp(&b.0));
        self.ssa.add_deopt(reason, self.stmt_counter, locals)
    }

    pub(super) fn ensure_fast_math_guard(&mut self) {
        if !self.has_fast_math_guard {
            self.has_fast_math_guard = true;
            let d = self.ssa.add_deopt(deopt_reason::CALLEE, 0, Vec::new());
            self.ssa
                .emit_entry_guard(SsaOp::GuardFastMathValid { deopt: d });
        }
    }

    fn ensure_fast_ta_guard(&mut self) {
        if !self.has_fast_ta_guard {
            self.has_fast_ta_guard = true;
            let d = self.ssa.add_deopt(deopt_reason::TYPED_ARRAY, 0, Vec::new());
            self.ssa
                .emit_entry_guard(SsaOp::GuardFastTaValid { deopt: d });
        }
    }

    pub(super) fn ensure_fast_array_guard(&mut self) {
        if !self.has_fast_array_guard {
            self.has_fast_array_guard = true;
            let d = self.ssa.add_deopt(deopt_reason::DENSE_ARRAY, 0, Vec::new());
            self.ssa
                .emit_entry_guard(SsaOp::GuardFastArrayValid { deopt: d });
        }
    }

    pub(super) fn coerce_to(&mut self, val: ValId, from: SsaType, to: SsaType) -> Option<ValId> {
        if from == to {
            return Some(val);
        }
        match (from, to) {
            (SsaType::Int32, SsaType::Float64) => {
                Some(self.emit(SsaType::Float64, SsaOp::I32ToF64(val)))
            }
            (SsaType::Int32, SsaType::Any) => Some(self.emit(SsaType::Any, SsaOp::BoxI32(val))),
            (SsaType::Float64, SsaType::Any) => Some(self.emit(SsaType::Any, SsaOp::BoxF64(val))),
            (SsaType::Bool, SsaType::Any) => Some(self.emit(SsaType::Any, SsaOp::BoxBool(val))),
            (SsaType::Any, SsaType::Int32) => {
                let d = self.make_deopt(deopt_reason::PARAM_TYPE);
                Some(self.emit(SsaType::Int32, SsaOp::GuardInt32 { val, deopt: d }))
            }
            (SsaType::Any, SsaType::Float64) => {
                let d = self.make_deopt(deopt_reason::PARAM_TYPE);
                Some(self.emit(SsaType::Float64, SsaOp::GuardNumber { val, deopt: d }))
            }
            (SsaType::Int32, SsaType::U32) => {
                let d = self.make_deopt(deopt_reason::BOUNDS);
                self.emit(SsaType::Bool, SsaOp::GuardGeZeroI32 { val, deopt: d });
                Some(self.emit(SsaType::U32, SsaOp::I32ToU32(val)))
            }
            _ => None,
        }
    }

    fn coerce_bool(&mut self, val: ValId, ty: SsaType) -> Option<ValId> {
        match ty {
            SsaType::Bool => Some(val),
            SsaType::Int32 => {
                let z = self.emit(SsaType::Int32, SsaOp::ConstI32(0));
                Some(self.emit(
                    SsaType::Bool,
                    SsaOp::I32Cmp {
                        cc: CmpOp::Ne,
                        lhs: val,
                        rhs: z,
                    },
                ))
            }
            SsaType::Float64 => Some(self.emit(SsaType::Bool, SsaOp::F64IsTruthy(val))),
            _ => None,
        }
    }

    pub(super) fn coerce_i32_bitwise(&mut self, val: ValId, ty: SsaType) -> Option<ValId> {
        match ty {
            SsaType::Int32 => Some(val),
            SsaType::Float64 => Some(self.emit(SsaType::Int32, SsaOp::F64ToI32Trunc(val))),
            SsaType::Any => {
                let f = self.coerce_to(val, SsaType::Any, SsaType::Float64)?;
                Some(self.emit(SsaType::Int32, SsaOp::F64ToI32Trunc(f)))
            }
            _ => None,
        }
    }

    pub(super) fn lower_stmts(&mut self, stmts: &[Stmt]) -> Option<()> {
        for s in stmts {
            if self.terminated {
                break;
            }
            self.stmt_counter = self.stmt_counter.saturating_add(1);
            self.lower_stmt(s)?;
        }
        Some(())
    }

    fn lower_stmt(&mut self, stmt: &Stmt) -> Option<()> {
        match stmt {
            Stmt::Empty => Some(()),
            Stmt::Block(body) => {
                let outer_keys: HashSet<String> = self.vars.keys().cloned().collect();
                let outer_consts = self.const_vars.clone();
                self.lower_stmts(body)?;
                self.vars.retain(|k, _| outer_keys.contains(k));
                self.const_vars = outer_consts;
                Some(())
            }
            Stmt::VarDecl { kind, decls } => {
                for d in decls {
                    let Pattern::Ident(name) = &d.pat else {
                        return None;
                    };
                    // Bail cleanly if a block-scoped `let`/`const` shadows an outer binding.
                    if *kind != VarKind::Var && self.vars.contains_key(name) {
                        return None;
                    }
                    let binding = if let Some(init) = &d.init {
                        self.lower_expr_binding(init)?
                    } else {
                        let u =
                            self.emit(SsaType::Any, SsaOp::ConstBits(JsValue::UNDEFINED.to_bits()));
                        VarBinding::plain(u, SsaType::Any)
                    };
                    self.vars.insert(name.clone(), binding);
                    if *kind == VarKind::Const {
                        self.const_vars.insert(name.clone());
                    }
                }
                Some(())
            }
            Stmt::Expr(expr) => {
                let _ = self.lower_expr_binding(expr)?;
                Some(())
            }
            Stmt::Return(arg) => {
                let (v, ty) = if let Some(e) = arg {
                    let b = self.lower_expr_binding(e)?;
                    (b.val, b.ty)
                } else {
                    let u = self.emit(SsaType::Any, SsaOp::ConstBits(JsValue::UNDEFINED.to_bits()));
                    (u, SsaType::Any)
                };
                if let Some(frame) = self.inline_stack.last_mut() {
                    let ret_bb = frame.return_bb;
                    let from_bb = self.cur_bb;
                    frame.return_incomings.push((from_bb, v, ty));
                    self.terminate(SsaTerm::Jump {
                        target: ret_bb,
                        args: vec![v],
                    });
                } else {
                    let boxed = self.coerce_to(v, ty, SsaType::Any)?;
                    self.terminate(SsaTerm::Return(boxed));
                }
                Some(())
            }
            Stmt::If { test, cons, alt } => self.lower_if(test, cons, alt.as_deref()),
            Stmt::While { test, body } => self.lower_loop(None, Some(test), None, body, false),
            Stmt::DoWhile { body, test } => self.lower_loop(None, Some(test), None, body, true),
            Stmt::For {
                init,
                test,
                update,
                body,
            } => self.lower_loop(
                init.as_deref(),
                test.as_deref(),
                update.as_deref(),
                body,
                false,
            ),
            Stmt::Break(None) => {
                let lp = self.loops.last()?;
                let break_bb = lp.break_bb;
                let var_names = lp.loop_vars.clone();
                let phi_types = lp.phi_types.clone();
                let mut args = Vec::with_capacity(var_names.len());
                for (idx, (vn, &pty)) in var_names.iter().zip(&phi_types).enumerate() {
                    let vb = self.vars.get(vn)?.clone();
                    if let Some(coerced) = self.coerce_to(vb.val, vb.ty, pty) {
                        args.push(coerced);
                    } else {
                        let widened = unify_ssa_types(Some(pty), Some(vb.ty));
                        self.loops.last_mut()?.widened_types[idx] = Some(widened);
                        args.push(vb.val);
                    }
                }
                let from_bb = self.cur_bb;
                self.loops
                    .last_mut()?
                    .break_incomings
                    .push((from_bb, args.clone()));
                self.terminate(SsaTerm::Jump {
                    target: break_bb,
                    args,
                });
                Some(())
            }
            Stmt::Continue(None) => {
                let lp = self.loops.last()?;
                let cont_bb = lp.continue_bb;
                let var_names = lp.loop_vars.clone();
                let phi_types = lp.phi_types.clone();
                let mut args = Vec::with_capacity(var_names.len());
                for (idx, (vn, &pty)) in var_names.iter().zip(&phi_types).enumerate() {
                    let vb = self.vars.get(vn)?.clone();
                    if let Some(coerced) = self.coerce_to(vb.val, vb.ty, pty) {
                        args.push(coerced);
                    } else {
                        let widened = unify_ssa_types(Some(pty), Some(vb.ty));
                        self.loops.last_mut()?.widened_types[idx] = Some(widened);
                        args.push(vb.val);
                    }
                }
                let from_bb = self.cur_bb;
                self.loops
                    .last_mut()?
                    .continue_incomings
                    .push((from_bb, args.clone()));
                self.terminate(SsaTerm::Jump {
                    target: cont_bb,
                    args,
                });
                Some(())
            }
            // Nested function declarations are handled by sibling lookup / inlining.
            Stmt::FuncDecl(_) => Some(()),
            _ => None,
        }
    }

    fn lower_if(&mut self, test: &Expr, cons: &Stmt, alt: Option<&Stmt>) -> Option<()> {
        let tb = self.lower_expr_binding(test)?;
        let cond = self.coerce_bool(tb.val, tb.ty)?;

        let pre_vars = self.vars.clone();
        let then_bb = self.ssa.new_block(false);
        let else_bb = self.ssa.new_block(false);
        let merge_bb = self.ssa.new_block(false);

        self.terminate(SsaTerm::Branch {
            cond,
            then_bb,
            then_args: Vec::new(),
            else_bb,
            else_args: Vec::new(),
        });

        // Lower `then` branch.
        self.switch_block(then_bb);
        self.vars = pre_vars.clone();
        self.lower_stmt(cons)?;
        let then_end_bb = self.cur_bb;
        let then_live = !self.terminated;
        let then_vars = self.vars.clone();

        // Lower `else` branch.
        self.switch_block(else_bb);
        self.vars = pre_vars.clone();
        if let Some(a) = alt {
            self.lower_stmt(a)?;
        }
        let else_end_bb = self.cur_bb;
        let else_live = !self.terminated;
        let else_vars = self.vars.clone();

        if !then_live && !else_live {
            self.terminated = true;
            return Some(());
        }

        // Compute variables modified on either branch that exist in `pre_vars`.
        let mut merged_names: Vec<String> = pre_vars
            .keys()
            .filter(|k| {
                let tv = then_vars.get(*k).map(|b| b.val);
                let ev = else_vars.get(*k).map(|b| b.val);
                (then_live && tv != Some(pre_vars[*k].val))
                    || (else_live && ev != Some(pre_vars[*k].val))
            })
            .cloned()
            .collect();
        merged_names.sort();

        // Determine unified phi type per merged variable.
        let mut phi_types = Vec::with_capacity(merged_names.len());
        for name in &merged_names {
            let t_ty = if then_live {
                Some(then_vars[name].ty)
            } else {
                None
            };
            let e_ty = if else_live {
                Some(else_vars[name].ty)
            } else {
                None
            };
            let unified = unify_ssa_types(t_ty, e_ty);
            phi_types.push(unified);
        }

        // Emit jump from `then_end_bb` -> `merge_bb` with coerced args.
        if then_live {
            self.switch_block(then_end_bb);
            self.vars = then_vars.clone();
            let mut args = Vec::with_capacity(merged_names.len());
            for (name, &pty) in merged_names.iter().zip(&phi_types) {
                let b = &then_vars[name];
                let v = self.coerce_to(b.val, b.ty, pty)?;
                args.push(v);
            }
            self.terminate(SsaTerm::Jump {
                target: merge_bb,
                args,
            });
        }
        if else_live {
            self.switch_block(else_end_bb);
            self.vars = else_vars.clone();
            let mut args = Vec::with_capacity(merged_names.len());
            for (name, &pty) in merged_names.iter().zip(&phi_types) {
                let b = &else_vars[name];
                let v = self.coerce_to(b.val, b.ty, pty)?;
                args.push(v);
            }
            self.terminate(SsaTerm::Jump {
                target: merge_bb,
                args,
            });
        }

        // Populate `merge_bb` params and restore merged var map.
        self.switch_block(merge_bb);
        self.vars = pre_vars;
        for (name, pty) in merged_names.into_iter().zip(phi_types) {
            let pid = self.ssa.add_block_param(merge_bb, pty);
            self.vars.insert(name, VarBinding::plain(pid, pty));
        }
        Some(())
    }

    fn lower_loop(
        &mut self,
        init: Option<&ForInit>,
        test: Option<&Expr>,
        update: Option<&Expr>,
        body: &Stmt,
        is_do_while: bool,
    ) -> Option<()> {
        let outer_keys: HashSet<String> = self.vars.keys().cloned().collect();
        let outer_consts = self.const_vars.clone();
        let is_lex_for = matches!(init, Some(ForInit::Var(k, _)) if *k != VarKind::Var);
        if let Some(fi) = init {
            match fi {
                ForInit::Var(kind, decls) => {
                    self.lower_stmt(&Stmt::VarDecl {
                        kind: *kind,
                        decls: decls.clone(),
                    })?;
                }
                ForInit::Expr(e) => {
                    let _ = self.lower_expr_binding(e)?;
                }
            }
        }

        // Collect all outer variables mutated inside loop test, body, or update.
        let mut mutated = HashSet::default();
        if let Some(t) = test {
            collect_mutated_in_expr(t, &mut mutated);
        }
        collect_mutated_in_stmt(body, &mut mutated);
        if let Some(u) = update {
            collect_mutated_in_expr(u, &mut mutated);
        }
        let mut loop_vars: Vec<String> = mutated
            .into_iter()
            .filter(|k| self.vars.contains_key(k))
            .collect();
        loop_vars.sort();

        // Initial loop-carried phi types from pre-loop bindings (with exact
        // snapshot-and-retry widening if the body/update widens Int32->Float64->Any).
        let mut phi_types: Vec<SsaType> = loop_vars
            .iter()
            .map(|vn| {
                let ty = self.vars[vn].ty;
                if ty == SsaType::Int32 && stmt_may_assign_f64(body, update, vn) {
                    SsaType::Float64
                } else {
                    ty
                }
            })
            .collect();

        let snap_ssa = self.ssa.clone();
        let snap_cur_bb = self.cur_bb;
        let snap_terminated = self.terminated;
        let snap_vars = self.vars.clone();
        let snap_consts = self.const_vars.clone();
        let snap_stmt_counter = self.stmt_counter;

        for attempt in 0..3 {
            if attempt > 0 {
                self.ssa = snap_ssa.clone();
                self.cur_bb = snap_cur_bb;
                self.terminated = snap_terminated;
                self.vars = snap_vars.clone();
                self.const_vars = snap_consts.clone();
                self.stmt_counter = snap_stmt_counter;
            }

            let mut pre_args = Vec::with_capacity(loop_vars.len());
            for (vn, &pty) in loop_vars.iter().zip(&phi_types) {
                let vb = self.vars[vn].clone();
                pre_args.push(self.coerce_to(vb.val, vb.ty, pty)?);
            }

            let header_bb = self.ssa.new_block(true);
            let body_bb = self.ssa.new_block(false);
            let cont_bb = self.ssa.new_block(false);
            let exit_bb = self.ssa.new_block(false);

            // Preheader jumps into loop header with initial values.
            self.terminate(SsaTerm::Jump {
                target: header_bb,
                args: pre_args,
            });

            // Header block parameters (always plain bindings — never carry stale
            // pre-loop `ta_kind`/`obj_shape`/`guarded_ref` across a reassigned var!).
            self.switch_block(header_bb);
            for (vn, &pty) in loop_vars.iter().zip(&phi_types) {
                let pid = self.ssa.add_block_param(header_bb, pty);
                self.vars.insert(vn.clone(), VarBinding::plain(pid, pty));
            }

            let mut need_widen = false;
            if !is_do_while {
                if let Some(t) = test {
                    let tb = self.lower_expr_binding(t)?;
                    let cond = self.coerce_bool(tb.val, tb.ty)?;
                    let mut exit_args = Vec::with_capacity(loop_vars.len());
                    for (idx, (vn, &pty)) in loop_vars.iter().zip(&phi_types).enumerate() {
                        let vb = self.vars[vn].clone();
                        if let Some(coerced) = self.coerce_to(vb.val, vb.ty, pty) {
                            exit_args.push(coerced);
                        } else {
                            phi_types[idx] = unify_ssa_types(Some(pty), Some(vb.ty));
                            need_widen = true;
                            break;
                        }
                    }
                    if need_widen {
                        continue;
                    }
                    self.terminate(SsaTerm::Branch {
                        cond,
                        then_bb: body_bb,
                        then_args: Vec::new(),
                        else_bb: exit_bb,
                        else_args: exit_args,
                    });
                } else {
                    self.terminate(SsaTerm::Jump {
                        target: body_bb,
                        args: Vec::new(),
                    });
                }
            } else {
                self.terminate(SsaTerm::Jump {
                    target: body_bb,
                    args: Vec::new(),
                });
            }

            // Push loop targets for `break` / `continue`.
            self.loops.push(LoopTargets {
                break_bb: exit_bb,
                continue_bb: cont_bb,
                loop_vars: loop_vars.clone(),
                phi_types: phi_types.clone(),
                widened_types: vec![None; loop_vars.len()],
                break_incomings: Vec::new(),
                continue_incomings: Vec::new(),
            });

            // Lower loop body.
            self.switch_block(body_bb);
            self.lower_stmt(body)?;
            if !self.terminated {
                let mut cont_args = Vec::with_capacity(loop_vars.len());
                for (idx, (vn, &pty)) in loop_vars.iter().zip(&phi_types).enumerate() {
                    let vb = self.vars[vn].clone();
                    let wider = unify_ssa_types(Some(pty), Some(vb.ty));
                    if wider != pty {
                        self.loops.last_mut()?.widened_types[idx] = Some(wider);
                        need_widen = true;
                        break;
                    }
                    if let Some(coerced) = self.coerce_to(vb.val, vb.ty, pty) {
                        cont_args.push(coerced);
                    } else {
                        self.loops.last_mut()?.widened_types[idx] = Some(SsaType::Any);
                        need_widen = true;
                        break;
                    }
                }
                if !need_widen {
                    let from_bb = self.cur_bb;
                    self.loops
                        .last_mut()?
                        .continue_incomings
                        .push((from_bb, cont_args.clone()));
                    self.terminate(SsaTerm::Jump {
                        target: cont_bb,
                        args: cont_args,
                    });
                }
            }

            let lp = self.loops.pop()?;
            for (idx, w) in lp.widened_types.iter().enumerate() {
                if let Some(wt) = *w
                    && wt != phi_types[idx]
                {
                    phi_types[idx] = wt;
                    need_widen = true;
                }
            }
            if need_widen {
                continue;
            }

            // Build `cont_bb` parameters -> update -> cooperative tick check -> back-edge.
            self.switch_block(cont_bb);
            if !lp.continue_incomings.is_empty() {
                for (vn, &pty) in loop_vars.iter().zip(&phi_types) {
                    let pid = self.ssa.add_block_param(cont_bb, pty);
                    self.vars.insert(vn.clone(), VarBinding::plain(pid, pty));
                }
                if let Some(u) = update {
                    let _ = self.lower_expr_binding(u)?;
                }
                self.emit(SsaType::Bool, SsaOp::LoopTickCheck);
                if is_do_while && let Some(t) = test {
                    let tb = self.lower_expr_binding(t)?;
                    let cond = self.coerce_bool(tb.val, tb.ty)?;
                    let mut back_args = Vec::with_capacity(loop_vars.len());
                    for (idx, (vn, &pty)) in loop_vars.iter().zip(&phi_types).enumerate() {
                        let vb = self.vars[vn].clone();
                        if let Some(coerced) = self.coerce_to(vb.val, vb.ty, pty) {
                            back_args.push(coerced);
                        } else {
                            phi_types[idx] = unify_ssa_types(Some(pty), Some(vb.ty));
                            need_widen = true;
                            break;
                        }
                    }
                    if need_widen {
                        continue;
                    }
                    self.terminate(SsaTerm::Branch {
                        cond,
                        then_bb: header_bb,
                        then_args: back_args.clone(),
                        else_bb: exit_bb,
                        else_args: back_args,
                    });
                } else {
                    let mut back_args = Vec::with_capacity(loop_vars.len());
                    for (idx, (vn, &pty)) in loop_vars.iter().zip(&phi_types).enumerate() {
                        let vb = self.vars[vn].clone();
                        if let Some(coerced) = self.coerce_to(vb.val, vb.ty, pty) {
                            back_args.push(coerced);
                        } else {
                            phi_types[idx] = unify_ssa_types(Some(pty), Some(vb.ty));
                            need_widen = true;
                            break;
                        }
                    }
                    if need_widen {
                        continue;
                    }
                    self.terminate(SsaTerm::Jump {
                        target: header_bb,
                        args: back_args,
                    });
                }
            } else {
                // Unreachable continue block (body always broke/returned).
                let d = self.make_deopt(deopt_reason::LOOP_BOUND);
                self.terminate(SsaTerm::Deopt(d));
            }

            // Switch to `exit_bb` and bind loop-exit block parameters.
            self.switch_block(exit_bb);
            for (vn, &pty) in loop_vars.iter().zip(&phi_types) {
                let pid = self.ssa.add_block_param(exit_bb, pty);
                self.vars.insert(vn.clone(), VarBinding::plain(pid, pty));
            }
            if is_lex_for {
                self.vars.retain(|k, _| outer_keys.contains(k));
                self.const_vars = outer_consts;
            }
            return Some(());
        }
        None
    }

    pub(super) fn lower_expr_binding(&mut self, expr: &Expr) -> Option<VarBinding> {
        match expr {
            Expr::Number(n) => {
                let i = *n as i32;
                if f64::from(i) == *n && (n.is_sign_positive() || i != 0) {
                    let v = self.emit(SsaType::Int32, SsaOp::ConstI32(i));
                    Some(VarBinding::plain(v, SsaType::Int32))
                } else {
                    let v = self.emit(SsaType::Float64, SsaOp::ConstF64(n.to_bits()));
                    Some(VarBinding::plain(v, SsaType::Float64))
                }
            }
            Expr::Bool(b) => {
                let v = self.emit(SsaType::Bool, SsaOp::ConstBool(*b));
                Some(VarBinding::plain(v, SsaType::Bool))
            }
            Expr::Null => {
                let v = self.emit(SsaType::Any, SsaOp::ConstBits(JsValue::NULL.to_bits()));
                Some(VarBinding::plain(v, SsaType::Any))
            }
            Expr::This => {
                if let Some(tb) = &self.this_binding {
                    return Some(tb.clone());
                }
                let v = self.emit(SsaType::Any, SsaOp::ThisVal);
                let res = if !self.is_strict {
                    let d = self.make_deopt(deopt_reason::PARAM_TYPE);
                    self.emit(SsaType::Any, SsaOp::GuardThisObject { val: v, deopt: d })
                } else {
                    v
                };
                Some(VarBinding::plain(res, SsaType::Any))
            }
            Expr::Ident(name) => {
                if let Some(vb) = self.vars.get(name) {
                    return Some(vb.clone());
                }
                if let Some(&(env_ref, slot, _)) = self.env_vars.get(name) {
                    let d = self.make_deopt(deopt_reason::PARAM_TYPE);
                    let v = self.emit(
                        SsaType::Any,
                        SsaOp::LoadEnvSlot {
                            env_ref,
                            slot,
                            deopt: d,
                        },
                    );
                    return Some(VarBinding::plain(v, SsaType::Any));
                }
                if name == "undefined" {
                    let v = self.emit(SsaType::Any, SsaOp::ConstBits(JsValue::UNDEFINED.to_bits()));
                    return Some(VarBinding::plain(v, SsaType::Any));
                }
                if let Some(&hint) = self.ctx.global_lex_slots.get(name) {
                    let d = self.make_deopt(deopt_reason::CALLEE);
                    let v = self.emit(
                        SsaType::Any,
                        SsaOp::LoadGlobalLex {
                            slot: hint.slot,
                            is_const: hint.is_const,
                            name: name.clone(),
                            deopt: d,
                        },
                    );
                    if let Some(ek) = hint.arr_elem_kind
                        && (self.ctx.feedback.deopt_reasons & deopt_reason::DENSE_ARRAY) == 0
                    {
                        let ad = self.make_deopt(deopt_reason::DENSE_ARRAY);
                        let arr_ref = self.emit(
                            SsaType::ObjRef,
                            SsaOp::GuardDenseArray {
                                obj: v,
                                elem_kind: ek,
                                deopt: ad,
                            },
                        );
                        return Some(VarBinding {
                            val: v,
                            ty: SsaType::Any,
                            ta_kind: None,
                            arr_elem_kind: Some(ek),
                            obj_shape: None,
                            guarded_ref: Some(arr_ref),
                            elem_obj_shape: None,
                            hint_shape: None,
                        });
                    }
                    if let Some(tk) = hint.ta_kind
                        && (self.ctx.feedback.deopt_reasons & deopt_reason::TYPED_ARRAY) == 0
                    {
                        self.ensure_fast_ta_guard();
                        let td = self.make_deopt(deopt_reason::TYPED_ARRAY);
                        let ta_ref = self.emit(
                            SsaType::ObjRef,
                            SsaOp::GuardTypedArray {
                                obj: v,
                                kind: tk,
                                deopt: td,
                            },
                        );
                        return Some(VarBinding {
                            val: v,
                            ty: SsaType::Any,
                            ta_kind: Some(tk),
                            arr_elem_kind: None,
                            obj_shape: None,
                            guarded_ref: Some(ta_ref),
                            elem_obj_shape: None,
                            hint_shape: None,
                        });
                    }
                    return Some(VarBinding::plain(v, SsaType::Any));
                }
                if let Some(&(global_obj_ref, proto_epoch, slot)) =
                    self.ctx.global_var_slots.get(name)
                {
                    let d = self.make_deopt(deopt_reason::CALLEE);
                    let v = self.emit(
                        SsaType::Any,
                        SsaOp::LoadGlobalSlot {
                            global_obj_ref,
                            proto_epoch,
                            slot,
                            name: name.clone(),
                            deopt: d,
                        },
                    );
                    return Some(VarBinding::plain(v, SsaType::Any));
                }
                None
            }
            Expr::Unary(op, arg) => self.lower_unary(*op, arg),
            Expr::Binary(op, left, right) => self.lower_binary(*op, left, right),
            Expr::Assign { op, left, right } => self.lower_assign(*op, left, right),
            Expr::Update { op, prefix, target } => self.lower_update(*op, *prefix, target),
            Expr::Conditional { test, cons, alt } => self.lower_cond(test, cons, alt),
            Expr::Sequence(items) => {
                let mut last = None;
                for item in items {
                    last = Some(self.lower_expr_binding(item)?);
                }
                last
            }
            Expr::Object(props) => self.lower_object_lit(props),
            Expr::Array(elems) => self.lower_array_lit(elems),
            Expr::Member {
                obj,
                prop,
                optional: false,
            } => self.lower_member_get(obj, prop),
            Expr::Call {
                callee,
                args,
                optional: false,
            } => self.lower_call(callee, args),
            _ => None,
        }
    }

    fn lower_unary(&mut self, op: UnaryOp, arg: &Expr) -> Option<VarBinding> {
        let a = self.lower_expr_binding(arg)?;
        match op {
            // Asm.js unary `+a` -> unboxed f64!
            UnaryOp::Pos => {
                let f = self.coerce_to(a.val, a.ty, SsaType::Float64)?;
                Some(VarBinding::plain(f, SsaType::Float64))
            }
            UnaryOp::Neg => match a.ty {
                SsaType::Int32 => {
                    // Use f64 negation to preserve `-0` and `i32::MIN` exact semantics.
                    let f = self.emit(SsaType::Float64, SsaOp::I32ToF64(a.val));
                    let r = self.emit(SsaType::Float64, SsaOp::F64Neg(f));
                    Some(VarBinding::plain(r, SsaType::Float64))
                }
                SsaType::Float64 | SsaType::Any => {
                    let f = self.coerce_to(a.val, a.ty, SsaType::Float64)?;
                    let r = self.emit(SsaType::Float64, SsaOp::F64Neg(f));
                    Some(VarBinding::plain(r, SsaType::Float64))
                }
                _ => None,
            },
            UnaryOp::BitNot => {
                let i = self.coerce_i32_bitwise(a.val, a.ty)?;
                let r = self.emit(SsaType::Int32, SsaOp::I32BitNot(i));
                Some(VarBinding::plain(r, SsaType::Int32))
            }
            UnaryOp::Not => {
                let b = self.coerce_bool(a.val, a.ty)?;
                let r = self.emit(SsaType::Bool, SsaOp::BoolNot(b));
                Some(VarBinding::plain(r, SsaType::Bool))
            }
            _ => None,
        }
    }

    fn lower_binary(&mut self, op: BinOp, left: &Expr, right: &Expr) -> Option<VarBinding> {
        // Asm.js / wrapping i32 idiom: `(a + b) | 0` and `(a - b) | 0` on two
        // `Int32` operands are exact in IEEE-754 f64 (`|a ± b| <= 2^32 < 2^53`),
        // so `ToInt32(a ± b)` is bit-for-bit identical to wrapping `i32` add/sub
        // with ZERO overflow check and ZERO deopt!
        if op == BinOp::BitOr
            && matches!(right, Expr::Number(n) if *n == 0.0)
            && let Expr::Binary(inner_op @ (BinOp::Add | BinOp::Sub), a, b) = left
        {
            let av = self.lower_expr_binding(a)?;
            let bv = self.lower_expr_binding(b)?;
            if av.ty == SsaType::Int32 && bv.ty == SsaType::Int32 {
                let res = if *inner_op == BinOp::Add {
                    self.emit(SsaType::Int32, SsaOp::I32Add(av.val, bv.val))
                } else {
                    self.emit(SsaType::Int32, SsaOp::I32Sub(av.val, bv.val))
                };
                return Some(VarBinding::plain(res, SsaType::Int32));
            }
            // Fallback: fall through to f64 add/sub + ToInt32.
            let af = self.coerce_to(av.val, av.ty, SsaType::Float64)?;
            let bf = self.coerce_to(bv.val, bv.ty, SsaType::Float64)?;
            let f = if *inner_op == BinOp::Add {
                self.emit(SsaType::Float64, SsaOp::F64Add(af, bf))
            } else {
                self.emit(SsaType::Float64, SsaOp::F64Sub(af, bf))
            };
            let res = self.emit(SsaType::Int32, SsaOp::F64ToI32Trunc(f));
            return Some(VarBinding::plain(res, SsaType::Int32));
        }
        let l = self.lower_expr_binding(left)?;
        let r = self.lower_expr_binding(right)?;
        self.lower_binop_values(op, l, r, Some(right))
    }

    fn lower_binop_values(
        &mut self,
        op: BinOp,
        l: VarBinding,
        r: VarBinding,
        right_expr: Option<&Expr>,
    ) -> Option<VarBinding> {
        match op {
            BinOp::BitAnd
            | BinOp::BitOr
            | BinOp::BitXor
            | BinOp::Shl
            | BinOp::Shr
            | BinOp::UShr => {
                let li = self.coerce_i32_bitwise(l.val, l.ty)?;
                let ri = self.coerce_i32_bitwise(r.val, r.ty)?;
                let res = match op {
                    BinOp::BitAnd => self.emit(SsaType::Int32, SsaOp::I32BitAnd(li, ri)),
                    BinOp::BitOr => self.emit(SsaType::Int32, SsaOp::I32BitOr(li, ri)),
                    BinOp::BitXor => self.emit(SsaType::Int32, SsaOp::I32BitXor(li, ri)),
                    BinOp::Shl => self.emit(SsaType::Int32, SsaOp::I32Shl(li, ri)),
                    BinOp::Shr => self.emit(SsaType::Int32, SsaOp::I32Shr(li, ri)),
                    BinOp::UShr => {
                        let u = self.emit(SsaType::Int32, SsaOp::I32Ushr(li, ri));
                        // `>>> 0` can produce values in 2^31..2^32-1 (f64 if high bit set);
                        // only keep as Int32 if shift >= 1.
                        if matches!(right_expr, Some(Expr::Number(n)) if *n >= 1.0 && *n <= 31.0) {
                            u
                        } else {
                            let d = self.make_deopt(deopt_reason::INT32_OVERFLOW);
                            self.emit(SsaType::Bool, SsaOp::GuardGeZeroI32 { val: u, deopt: d });
                            u
                        }
                    }
                    _ => unreachable!(),
                };
                Some(VarBinding::plain(res, SsaType::Int32))
            }
            BinOp::Add | BinOp::Sub | BinOp::Mul => {
                let allow_i32_ovf =
                    (self.ctx.feedback.deopt_reasons & deopt_reason::INT32_OVERFLOW) == 0;
                if l.ty == SsaType::Int32 && r.ty == SsaType::Int32 && allow_i32_ovf {
                    let d = self.make_deopt(deopt_reason::INT32_OVERFLOW);
                    let sop = match op {
                        BinOp::Add => SsaOp::I32AddChecked {
                            lhs: l.val,
                            rhs: r.val,
                            deopt: d,
                        },
                        BinOp::Sub => SsaOp::I32SubChecked {
                            lhs: l.val,
                            rhs: r.val,
                            deopt: d,
                        },
                        BinOp::Mul => SsaOp::I32MulChecked {
                            lhs: l.val,
                            rhs: r.val,
                            deopt: d,
                        },
                        _ => unreachable!(),
                    };
                    let v = self.emit(SsaType::Int32, sop);
                    return Some(VarBinding::plain(v, SsaType::Int32));
                }
                let lf = self.coerce_to(l.val, l.ty, SsaType::Float64)?;
                let rf = self.coerce_to(r.val, r.ty, SsaType::Float64)?;
                let sop = match op {
                    BinOp::Add => SsaOp::F64Add(lf, rf),
                    BinOp::Sub => SsaOp::F64Sub(lf, rf),
                    BinOp::Mul => SsaOp::F64Mul(lf, rf),
                    _ => unreachable!(),
                };
                let v = self.emit(SsaType::Float64, sop);
                Some(VarBinding::plain(v, SsaType::Float64))
            }
            BinOp::Div => {
                let lf = self.coerce_to(l.val, l.ty, SsaType::Float64)?;
                let rf = self.coerce_to(r.val, r.ty, SsaType::Float64)?;
                let v = self.emit(SsaType::Float64, SsaOp::F64Div(lf, rf));
                Some(VarBinding::plain(v, SsaType::Float64))
            }
            BinOp::Lt
            | BinOp::Le
            | BinOp::Gt
            | BinOp::Ge
            | BinOp::StrictEq
            | BinOp::StrictNeq
            | BinOp::Eq
            | BinOp::Neq => {
                let cc = match op {
                    BinOp::Lt => CmpOp::Lt,
                    BinOp::Le => CmpOp::Le,
                    BinOp::Gt => CmpOp::Gt,
                    BinOp::Ge => CmpOp::Ge,
                    BinOp::StrictEq => CmpOp::StrictEq,
                    BinOp::Eq => CmpOp::Eq,
                    BinOp::StrictNeq => CmpOp::StrictNe,
                    BinOp::Neq => CmpOp::Ne,
                    _ => unreachable!(),
                };
                if l.ty == SsaType::Int32 && r.ty == SsaType::Int32 {
                    let v = self.emit(
                        SsaType::Bool,
                        SsaOp::I32Cmp {
                            cc,
                            lhs: l.val,
                            rhs: r.val,
                        },
                    );
                    return Some(VarBinding::plain(v, SsaType::Bool));
                }
                let lf = self.coerce_to(l.val, l.ty, SsaType::Float64)?;
                let rf = self.coerce_to(r.val, r.ty, SsaType::Float64)?;
                let v = self.emit(
                    SsaType::Bool,
                    SsaOp::F64Cmp {
                        cc,
                        lhs: lf,
                        rhs: rf,
                    },
                );
                Some(VarBinding::plain(v, SsaType::Bool))
            }
            _ => None,
        }
    }

    fn lower_assign(
        &mut self,
        op: AssignOp,
        target: &AssignTarget,
        value: &Expr,
    ) -> Option<VarBinding> {
        match target {
            AssignTarget::Ident(name) => {
                if !self.vars.contains_key(name) {
                    if let Some(&(env_ref, slot, is_const)) = self.env_vars.get(name) {
                        if is_const {
                            return None;
                        }
                        let new_binding = if op == AssignOp::Assign {
                            self.lower_expr_binding(value)?
                        } else {
                            let bin = assign_to_binop(op)?;
                            let d = self.make_deopt(deopt_reason::PARAM_TYPE);
                            let cur_v = self.emit(
                                SsaType::Any,
                                SsaOp::LoadEnvSlot {
                                    env_ref,
                                    slot,
                                    deopt: d,
                                },
                            );
                            let cur = VarBinding::plain(cur_v, SsaType::Any);
                            let rv = self.lower_expr_binding(value)?;
                            self.lower_binop_values(bin, cur, rv, None)?
                        };
                        let boxed =
                            self.coerce_to(new_binding.val, new_binding.ty, SsaType::Any)?;
                        let d = self.make_deopt(deopt_reason::PARAM_TYPE);
                        self.emit(
                            SsaType::Bool,
                            SsaOp::StoreEnvSlot {
                                env_ref,
                                slot,
                                val: boxed,
                                deopt: d,
                            },
                        );
                        return Some(new_binding);
                    }
                    return None;
                }
                if self.const_vars.contains(name) {
                    return None;
                }
                let new_binding = if op == AssignOp::Assign {
                    self.lower_expr_binding(value)?
                } else {
                    let bin = assign_to_binop(op)?;
                    let lhs_expr = Expr::Ident(name.clone());
                    self.lower_binary(bin, &lhs_expr, value)?
                };
                self.vars.insert(name.clone(), new_binding.clone());
                Some(new_binding)
            }
            AssignTarget::Member { obj, prop } => {
                // Evaluate LHS `obj` and computed index ONCE in strict ECMA-262
                // left-to-right order before evaluating `value`.
                let ob = self.lower_expr_binding(obj)?;
                let eval_prop = match prop {
                    MemberProp::Named(n) => EvalMemberProp::Named(n.as_str()),
                    MemberProp::Computed(idx_expr) => {
                        EvalMemberProp::Computed(self.lower_expr_binding(idx_expr)?)
                    }
                    MemberProp::Private(_) => return None,
                };
                let rhs = if op == AssignOp::Assign {
                    self.lower_expr_binding(value)?
                } else {
                    let bin = assign_to_binop(op)?;
                    let cur = self.lower_member_get_eval(&ob, &eval_prop)?;
                    let rv = self.lower_expr_binding(value)?;
                    self.lower_binop_values(bin, cur, rv, None)?
                };
                let new_shape = self.lower_member_set_eval(&ob, &eval_prop, &rhs)?;
                if let Some(ns) = new_shape
                    && let Expr::Ident(vname) = obj.as_ref()
                    && let Some(vb) = self.vars.get_mut(vname)
                {
                    vb.obj_shape = Some(ns);
                }
                Some(rhs)
            }
            _ => None,
        }
    }

    fn lower_update(
        &mut self,
        op: UpdateOp,
        prefix: bool,
        arg: &AssignTarget,
    ) -> Option<VarBinding> {
        let AssignTarget::Ident(name) = arg else {
            return None;
        };
        if self.const_vars.contains(name) {
            return None;
        }
        let cur = self.vars.get(name)?.clone();
        let delta = if op == UpdateOp::Inc { 1 } else { -1 };
        let (next_val, next_ty) = if cur.ty == SsaType::Int32 && self.ctx.feedback.deopt_count < 2 {
            let c1 = self.emit(SsaType::Int32, SsaOp::ConstI32(delta));
            let d = self.make_deopt(deopt_reason::INT32_OVERFLOW);
            let nv = self.emit(
                SsaType::Int32,
                SsaOp::I32AddChecked {
                    lhs: cur.val,
                    rhs: c1,
                    deopt: d,
                },
            );
            (nv, SsaType::Int32)
        } else {
            let f = self.coerce_to(cur.val, cur.ty, SsaType::Float64)?;
            let c1 = self.emit(
                SsaType::Float64,
                SsaOp::ConstF64(f64::from(delta).to_bits()),
            );
            let nv = self.emit(SsaType::Float64, SsaOp::F64Add(f, c1));
            (nv, SsaType::Float64)
        };
        self.vars
            .insert(name.clone(), VarBinding::plain(next_val, next_ty));
        if prefix {
            Some(VarBinding::plain(next_val, next_ty))
        } else {
            Some(cur)
        }
    }

    fn lower_cond(&mut self, test: &Expr, cons: &Expr, alt: &Expr) -> Option<VarBinding> {
        let tb = self.lower_expr_binding(test)?;
        let cond = self.coerce_bool(tb.val, tb.ty)?;
        let pre_vars = self.vars.clone();
        let then_bb = self.ssa.new_block(false);
        let else_bb = self.ssa.new_block(false);
        let merge_bb = self.ssa.new_block(false);

        self.terminate(SsaTerm::Branch {
            cond,
            then_bb,
            then_args: Vec::new(),
            else_bb,
            else_args: Vec::new(),
        });

        self.switch_block(then_bb);
        self.vars = pre_vars.clone();
        let tv = self.lower_expr_binding(cons)?;
        let then_end = self.cur_bb;
        let then_vars = self.vars.clone();

        self.switch_block(else_bb);
        self.vars = pre_vars.clone();
        let ev = self.lower_expr_binding(alt)?;
        let else_end = self.cur_bb;
        let else_vars = self.vars.clone();

        let unified = unify_ssa_types(Some(tv.ty), Some(ev.ty));

        // Merge any outer variables mutated inside `cons` or `alt` via block params.
        let mut modified: Vec<String> = pre_vars
            .keys()
            .filter(|k| {
                let p = pre_vars[*k].val;
                then_vars.get(*k).map(|v| v.val) != Some(p)
                    || else_vars.get(*k).map(|v| v.val) != Some(p)
            })
            .cloned()
            .collect();
        modified.sort();

        let mut merged_tys = Vec::with_capacity(modified.len());
        for k in &modified {
            let ty = unify_ssa_types(
                then_vars.get(k).map(|v| v.ty),
                else_vars.get(k).map(|v| v.ty),
            );
            merged_tys.push(ty);
        }

        self.switch_block(then_end);
        let mut t_args = Vec::with_capacity(1 + modified.len());
        t_args.push(self.coerce_to(tv.val, tv.ty, unified)?);
        for (k, &mty) in modified.iter().zip(&merged_tys) {
            let vb = &then_vars[k];
            t_args.push(self.coerce_to(vb.val, vb.ty, mty)?);
        }
        self.terminate(SsaTerm::Jump {
            target: merge_bb,
            args: t_args,
        });

        self.switch_block(else_end);
        let mut e_args = Vec::with_capacity(1 + modified.len());
        e_args.push(self.coerce_to(ev.val, ev.ty, unified)?);
        for (k, &mty) in modified.iter().zip(&merged_tys) {
            let vb = &else_vars[k];
            e_args.push(self.coerce_to(vb.val, vb.ty, mty)?);
        }
        self.terminate(SsaTerm::Jump {
            target: merge_bb,
            args: e_args,
        });

        self.switch_block(merge_bb);
        self.vars = pre_vars;
        let res = self.ssa.add_block_param(merge_bb, unified);
        for (k, &mty) in modified.iter().zip(&merged_tys) {
            let pid = self.ssa.add_block_param(merge_bb, mty);
            self.vars.insert(k.clone(), VarBinding::plain(pid, mty));
        }
        Some(VarBinding::plain(res, unified))
    }

    fn lower_member_get(&mut self, obj_expr: &Expr, prop: &MemberProp) -> Option<VarBinding> {
        let ob = self.lower_expr_binding(obj_expr)?;
        let eval_prop = match prop {
            MemberProp::Named(n) => EvalMemberProp::Named(n.as_str()),
            MemberProp::Computed(idx_expr) => {
                EvalMemberProp::Computed(self.lower_expr_binding(idx_expr)?)
            }
            MemberProp::Private(_) => return None,
        };
        self.lower_member_get_eval(&ob, &eval_prop)
    }

    fn lower_member_get_eval(
        &mut self,
        ob: &VarBinding,
        prop: &EvalMemberProp<'_>,
    ) -> Option<VarBinding> {
        match prop {
            EvalMemberProp::Named(pname) => {
                // Fast `.length` on guarded TypedArray or dense Array.
                if *pname == "length"
                    && let Some(obj_ref) = ob.guarded_ref
                {
                    if ob.ta_kind.is_some() {
                        let len_u32 = self.emit(SsaType::U32, SsaOp::LoadTaLen { ta_ref: obj_ref });
                        let len_i32 = self.emit(SsaType::Int32, SsaOp::U32ToI32(len_u32));
                        let d = self.make_deopt(deopt_reason::BOUNDS);
                        self.emit(
                            SsaType::Bool,
                            SsaOp::GuardGeZeroI32 {
                                val: len_i32,
                                deopt: d,
                            },
                        );
                        return Some(VarBinding::plain(len_i32, SsaType::Int32));
                    }
                    if ob.arr_elem_kind.is_some() {
                        let len_u32 =
                            self.emit(SsaType::U32, SsaOp::LoadArrLen { arr_ref: obj_ref });
                        let len_i32 = self.emit(SsaType::Int32, SsaOp::U32ToI32(len_u32));
                        let d = self.make_deopt(deopt_reason::BOUNDS);
                        self.emit(
                            SsaType::Bool,
                            SsaOp::GuardGeZeroI32 {
                                val: len_i32,
                                deopt: d,
                            },
                        );
                        return Some(VarBinding::plain(len_i32, SsaType::Int32));
                    }
                }
                // Own property load: prefer known/hinted `ShapeId` from literal
                // shape catalog, falling back to `PropSiteFeedback` `mono_props`,
                // then 1–4-way polymorphic `poly_props` (own data or prototype getter).
                let mono_info = ob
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
                    .or_else(|| self.ctx.mono_props.get(*pname).copied());
                let Some(prop_info) = mono_info else {
                    if (self.ctx.feedback.deopt_reasons & deopt_reason::SHAPE) != 0 {
                        return None;
                    }
                    let entries = self.ctx.poly_props.get(*pname)?;
                    if entries
                        .iter()
                        .all(|e| matches!(e, PolyPropKind::OwnData { .. }))
                    {
                        let own: Vec<(ShapeId, u16, bool)> = entries
                            .iter()
                            .filter_map(|e| match *e {
                                PolyPropKind::OwnData {
                                    shape,
                                    slot,
                                    is_inline,
                                } => Some((shape, slot, is_inline)),
                                _ => None,
                            })
                            .collect();
                        if own.is_empty() {
                            return None;
                        }
                        let d = self.make_deopt(deopt_reason::SHAPE);
                        let v = self.emit(
                            SsaType::Any,
                            SsaOp::LoadPolyOwnProp {
                                obj: ob.val,
                                entries: own,
                                prop_name: (*pname).to_owned(),
                                deopt: d,
                            },
                        );
                        return Some(VarBinding::plain(v, SsaType::Any));
                    }
                    if let Some(&PolyPropKind::ProtoGetter {
                        proto_ref,
                        proto_epoch,
                        callee: (sid, fidx, _),
                        ..
                    }) = entries.first()
                        && entries.iter().all(|e| {
                            matches!(
                                *e,
                                PolyPropKind::ProtoGetter {
                                    proto_ref: pr,
                                    proto_epoch: pe,
                                    callee: (s, f, _),
                                    ..
                                } if pr == proto_ref && pe == proto_epoch && s == sid && f == fidx
                            )
                        })
                    {
                        let shapes: Vec<ShapeId> = entries
                            .iter()
                            .filter_map(|e| match *e {
                                PolyPropKind::ProtoGetter { shape, .. } => Some(shape),
                                _ => None,
                            })
                            .collect();
                        let target = self.ctx.callees_by_id.get(&(sid, fidx))?.clone();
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
                        return self.inline_method_or_getter(&target, ob.clone(), &[]);
                    }
                    return None;
                };
                if (self.ctx.feedback.deopt_reasons & deopt_reason::SHAPE) != 0
                    && ob.obj_shape != Some(prop_info.shape)
                {
                    return None;
                }
                let obj_ref = if ob.obj_shape == Some(prop_info.shape)
                    && let Some(r) = ob.guarded_ref
                {
                    r
                } else {
                    let d = self.make_deopt(deopt_reason::SHAPE);
                    self.emit(
                        SsaType::ObjRef,
                        SsaOp::GuardShape {
                            obj: ob.val,
                            shape: prop_info.shape,
                            deopt: d,
                        },
                    )
                };
                let v = self.emit(
                    SsaType::Any,
                    SsaOp::LoadObjProp {
                        obj_ref,
                        shape: prop_info.shape,
                        slot: prop_info.slot,
                        is_inline: prop_info.is_inline,
                        prop_name: (*pname).to_owned(),
                    },
                );
                Some(VarBinding::plain(v, SsaType::Any))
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
                    let v = self.emit(
                        elem_ty,
                        SsaOp::LoadTaElem {
                            ta_ref,
                            ptr,
                            idx: idx_u32,
                            kind,
                        },
                    );
                    return Some(VarBinding::plain(v, elem_ty));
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
                    let v = self.emit(
                        elem_ty,
                        SsaOp::LoadArrElem {
                            arr_ref,
                            ptr,
                            idx: idx_u32,
                            elem_kind,
                        },
                    );
                    let out_v = if elem_kind == ARRAY_ELEM_BOXED {
                        let hd = self.make_deopt(deopt_reason::DENSE_ARRAY);
                        self.emit(
                            SsaType::Any,
                            SsaOp::GuardNotHole {
                                arr_ref,
                                idx: idx_u32,
                                val: v,
                                deopt: hd,
                            },
                        )
                    } else {
                        v
                    };
                    let mut res = VarBinding::plain(out_v, elem_ty);
                    res.hint_shape = ob.elem_obj_shape;
                    return Some(res);
                }
                None
            }
        }
    }

    fn lower_member_set_eval(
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
