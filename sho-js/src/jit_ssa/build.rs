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
use crate::feedback::{
    CallSiteFeedback, FunctionFeedback, PropSiteFeedback, TypeFeedback, deopt_reason,
};
use crate::fxhash::{FxHashMap as HashMap, FxHashSet as HashSet};
use crate::gc::{ARRAY_ELEM_BOXED, ARRAY_ELEM_F64, ARRAY_ELEM_I32, TypedArrayKind};
use crate::jit_ssa::ir::{BlockId, CmpOp, DeoptId, SsaFunc, SsaOp, SsaTerm, SsaType, ValId};
use crate::value::{JsValue, ShapeId};

/// Maximum AST statement/expression budget for a single speculatively inlined callee.
const MAX_INLINE_NODES: usize = 120;
/// Maximum nested speculative inline depth.
const MAX_INLINE_DEPTH: usize = 4;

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
}

/// Target metadata for a candidate inlineable JS function.
#[derive(Clone)]
pub struct CalleeTarget {
    pub script_id: u32,
    pub func_idx: u32,
    pub table_slot: u32,
    pub ast: Arc<FuncNode>,
    pub immutable_binding: bool,
}

/// Known monomorphic own-property slot layout for a property name.
#[derive(Clone, Copy, Debug)]
pub struct MonoPropHint {
    pub shape: ShapeId,
    pub slot: u16,
    pub is_inline: bool,
}

#[derive(Clone)]
struct VarBinding {
    val: ValId,
    ty: SsaType,
    /// When `Some`, this variable is known to hold a guarded `TypedArray` of `kind`.
    ta_kind: Option<TypedArrayKind>,
    /// When `Some`, this variable is known to hold a guarded dense `Array` of `elem_kind`.
    arr_elem_kind: Option<u8>,
    /// When `Some`, this variable is known to hold an ordinary object of `ShapeId`.
    obj_shape: Option<ShapeId>,
    /// Guarded `GcRef` `U32` value corresponding to `ta_kind` / `arr_elem_kind` / `obj_shape`.
    guarded_ref: Option<ValId>,
}

impl VarBinding {
    fn plain(val: ValId, ty: SsaType) -> Self {
        Self {
            val,
            ty,
            ta_kind: None,
            arr_elem_kind: None,
            obj_shape: None,
            guarded_ref: None,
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

struct InlineFrame {
    return_bb: BlockId,
    return_incomings: Vec<(BlockId, ValId, SsaType)>,
    saved_vars: HashMap<String, VarBinding>,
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
        self_name: func.name.clone(),
        loops: Vec::new(),
        inline_stack: Vec::new(),
        stmt_counter: 0,
        math_guarded: false,
        ta_guarded: false,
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
                SsaType::U32,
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
            }
        } else if tf.is_always_dense_array()
            && let Some(elem_kind) = arr_hint
            && (deopt_reasons & deopt_reason::DENSE_ARRAY) == 0
        {
            let d = b.make_deopt(deopt_reason::DENSE_ARRAY);
            let arr_ref = b.emit(
                SsaType::U32,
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

struct Builder<'a> {
    ssa: SsaFunc,
    ctx: &'a BuildContext<'a>,
    cur_bb: BlockId,
    terminated: bool,
    vars: HashMap<String, VarBinding>,
    self_name: Option<String>,
    loops: Vec<LoopTargets>,
    inline_stack: Vec<InlineFrame>,
    stmt_counter: u32,
    math_guarded: bool,
    ta_guarded: bool,
}

impl<'a> Builder<'a> {
    fn emit(&mut self, ty: SsaType, op: SsaOp) -> ValId {
        self.ssa.emit(self.cur_bb, ty, op)
    }

    fn terminate(&mut self, term: SsaTerm) {
        if !self.terminated {
            self.ssa.set_term(self.cur_bb, term);
            self.terminated = true;
        }
    }

    fn switch_block(&mut self, bb: BlockId) {
        self.cur_bb = bb;
        self.terminated = false;
    }

    fn make_deopt(&mut self, reason: u32) -> DeoptId {
        let mut locals: Vec<(String, ValId)> =
            self.vars.iter().map(|(k, v)| (k.clone(), v.val)).collect();
        locals.sort_by(|a, b| a.0.cmp(&b.0));
        self.ssa.add_deopt(reason, self.stmt_counter, locals)
    }

    fn ensure_fast_math_guard(&mut self) {
        if !self.math_guarded {
            let d = self.make_deopt(deopt_reason::CALLEE);
            self.emit(SsaType::Bool, SsaOp::GuardFastMathValid { deopt: d });
            self.math_guarded = true;
        }
    }

    fn ensure_fast_ta_guard(&mut self) {
        if !self.ta_guarded {
            let d = self.make_deopt(deopt_reason::TYPED_ARRAY);
            self.emit(SsaType::Bool, SsaOp::GuardFastTaValid { deopt: d });
            self.ta_guarded = true;
        }
    }

    fn coerce_to(&mut self, val: ValId, from: SsaType, to: SsaType) -> Option<ValId> {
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
            SsaType::Float64 => {
                let z = self.emit(SsaType::Float64, SsaOp::ConstF64(0.0f64.to_bits()));
                Some(self.emit(
                    SsaType::Bool,
                    SsaOp::F64Cmp {
                        cc: CmpOp::Ne,
                        lhs: val,
                        rhs: z,
                    },
                ))
            }
            _ => None,
        }
    }

    fn coerce_i32_bitwise(&mut self, val: ValId, ty: SsaType) -> Option<ValId> {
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

    fn lower_stmts(&mut self, stmts: &[Stmt]) -> Option<()> {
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
            Stmt::Block(body) => self.lower_stmts(body),
            Stmt::VarDecl { kind: _, decls } => {
                for d in decls {
                    let Pattern::Ident(name) = &d.pat else {
                        return None;
                    };
                    let binding = if let Some(init) = &d.init {
                        self.lower_expr_binding(init)?
                    } else {
                        let u =
                            self.emit(SsaType::Any, SsaOp::ConstBits(JsValue::UNDEFINED.to_bits()));
                        VarBinding::plain(u, SsaType::Any)
                    };
                    self.vars.insert(name.clone(), binding);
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

        // Collect all outer variables mutated inside loop body or update.
        let mut mutated = HashSet::default();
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
        let snap_stmt_counter = self.stmt_counter;
        let snap_math_guarded = self.math_guarded;
        let snap_ta_guarded = self.ta_guarded;

        for attempt in 0..3 {
            if attempt > 0 {
                self.ssa = snap_ssa.clone();
                self.cur_bb = snap_cur_bb;
                self.terminated = snap_terminated;
                self.vars = snap_vars.clone();
                self.stmt_counter = snap_stmt_counter;
                self.math_guarded = snap_math_guarded;
                self.ta_guarded = snap_ta_guarded;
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

            // Header block parameters.
            self.switch_block(header_bb);
            let mut header_vals = Vec::with_capacity(loop_vars.len());
            for (vn, &pty) in loop_vars.iter().zip(&phi_types) {
                let pid = self.ssa.add_block_param(header_bb, pty);
                header_vals.push(pid);
                let mut updated = self.vars[vn].clone();
                updated.val = pid;
                updated.ty = pty;
                if pty != SsaType::Any {
                    updated.ta_kind = None;
                    updated.arr_elem_kind = None;
                    updated.obj_shape = None;
                    updated.guarded_ref = None;
                }
                self.vars.insert(vn.clone(), updated);
            }

            if !is_do_while {
                if let Some(t) = test {
                    let tb = self.lower_expr_binding(t)?;
                    let cond = self.coerce_bool(tb.val, tb.ty)?;
                    self.terminate(SsaTerm::Branch {
                        cond,
                        then_bb: body_bb,
                        then_args: Vec::new(),
                        else_bb: exit_bb,
                        else_args: header_vals.clone(),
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
            let mut need_widen = false;
            if !self.terminated {
                let mut cont_args = Vec::with_capacity(loop_vars.len());
                for (idx, (vn, &pty)) in loop_vars.iter().zip(&phi_types).enumerate() {
                    let vb = self.vars[vn].clone();
                    if let Some(coerced) = self.coerce_to(vb.val, vb.ty, pty) {
                        cont_args.push(coerced);
                    } else {
                        let widened = unify_ssa_types(Some(pty), Some(vb.ty));
                        self.loops.last_mut()?.widened_types[idx] = Some(widened);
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
                    let mut updated = self.vars[vn].clone();
                    updated.val = pid;
                    updated.ty = pty;
                    self.vars.insert(vn.clone(), updated);
                }
                if let Some(u) = update {
                    let _ = self.lower_expr_binding(u)?;
                }
                self.emit(SsaType::Bool, SsaOp::LoopTickCheck);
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
                if is_do_while && let Some(t) = test {
                    let tb = self.lower_expr_binding(t)?;
                    let cond = self.coerce_bool(tb.val, tb.ty)?;
                    self.terminate(SsaTerm::Branch {
                        cond,
                        then_bb: header_bb,
                        then_args: back_args.clone(),
                        else_bb: exit_bb,
                        else_args: back_args,
                    });
                } else {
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
                let mut updated = self.vars[vn].clone();
                updated.val = pid;
                updated.ty = pty;
                self.vars.insert(vn.clone(), updated);
            }
            return Some(());
        }
        None
    }

    fn lower_expr_binding(&mut self, expr: &Expr) -> Option<VarBinding> {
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
                let v = self.emit(SsaType::Any, SsaOp::ThisVal);
                Some(VarBinding::plain(v, SsaType::Any))
            }
            Expr::Ident(name) => {
                if name == "undefined" && !self.vars.contains_key(name) {
                    let v = self.emit(SsaType::Any, SsaOp::ConstBits(JsValue::UNDEFINED.to_bits()));
                    return Some(VarBinding::plain(v, SsaType::Any));
                }
                self.vars.get(name).cloned()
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
        let l = self.lower_expr_binding(left)?;
        let r = self.lower_expr_binding(right)?;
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
                        if matches!(right, Expr::Number(n) if *n >= 1.0 && *n <= 31.0) {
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
                    BinOp::StrictEq | BinOp::Eq => CmpOp::Eq,
                    BinOp::StrictNeq | BinOp::Neq => CmpOp::Ne,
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
                let rhs = if op == AssignOp::Assign {
                    self.lower_expr_binding(value)?
                } else {
                    let bin = assign_to_binop(op)?;
                    let cur = Expr::Member {
                        obj: obj.clone(),
                        prop: prop.clone(),
                        optional: false,
                    };
                    self.lower_binary(bin, &cur, value)?
                };
                self.lower_member_set(obj, prop, &rhs)?;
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
        let cur = self.vars.get(name)?.clone();
        let delta = if op == UpdateOp::Inc { 1 } else { -1 };
        let (next_val, next_ty) = if cur.ty == SsaType::Int32
            && (self.ctx.feedback.deopt_reasons & deopt_reason::INT32_OVERFLOW) == 0
        {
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

        self.switch_block(else_bb);
        self.vars = pre_vars.clone();
        let ev = self.lower_expr_binding(alt)?;
        let else_end = self.cur_bb;

        let unified = unify_ssa_types(Some(tv.ty), Some(ev.ty));

        self.switch_block(then_end);
        let t_coerced = self.coerce_to(tv.val, tv.ty, unified)?;
        self.terminate(SsaTerm::Jump {
            target: merge_bb,
            args: vec![t_coerced],
        });

        self.switch_block(else_end);
        let e_coerced = self.coerce_to(ev.val, ev.ty, unified)?;
        self.terminate(SsaTerm::Jump {
            target: merge_bb,
            args: vec![e_coerced],
        });

        self.switch_block(merge_bb);
        self.vars = pre_vars;
        let res = self.ssa.add_block_param(merge_bb, unified);
        Some(VarBinding::plain(res, unified))
    }

    fn lower_member_get(&mut self, obj_expr: &Expr, prop: &MemberProp) -> Option<VarBinding> {
        let ob = self.lower_expr_binding(obj_expr)?;
        match prop {
            MemberProp::Named(pname) => {
                // Fast `.length` on guarded TypedArray or dense Array.
                if pname == "length"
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
                // Monomorphic own property load guided by `PropSiteFeedback`.
                let hint = self.ctx.mono_props.get(pname)?;
                if (self.ctx.feedback.deopt_reasons & deopt_reason::SHAPE) != 0 {
                    return None;
                }
                let obj_ref = if ob.obj_shape == Some(hint.shape)
                    && let Some(r) = ob.guarded_ref
                {
                    r
                } else {
                    let d = self.make_deopt(deopt_reason::SHAPE);
                    self.emit(
                        SsaType::U32,
                        SsaOp::GuardShape {
                            obj: ob.val,
                            shape: hint.shape,
                            deopt: d,
                        },
                    )
                };
                let v = self.emit(
                    SsaType::Any,
                    SsaOp::LoadObjProp {
                        obj_ref,
                        shape: hint.shape,
                        slot: hint.slot,
                        is_inline: hint.is_inline,
                    },
                );
                Some(VarBinding::plain(v, SsaType::Any))
            }
            MemberProp::Computed(idx_expr) => {
                if let Some(kind) = ob.ta_kind
                    && let Some(ta_ref) = ob.guarded_ref
                {
                    let ib = self.lower_expr_binding(idx_expr)?;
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
                    let ib = self.lower_expr_binding(idx_expr)?;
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
                            ptr,
                            idx: idx_u32,
                            elem_kind,
                        },
                    );
                    if elem_kind == ARRAY_ELEM_BOXED {
                        let hd = self.make_deopt(deopt_reason::DENSE_ARRAY);
                        self.emit(SsaType::Bool, SsaOp::GuardNotHole { val: v, deopt: hd });
                    }
                    return Some(VarBinding::plain(v, elem_ty));
                }
                None
            }
            MemberProp::Private(_) => None,
        }
    }

    fn lower_member_set(
        &mut self,
        obj_expr: &Expr,
        prop: &MemberProp,
        rhs: &VarBinding,
    ) -> Option<()> {
        let ob = self.lower_expr_binding(obj_expr)?;
        match prop {
            MemberProp::Named(pname) => {
                let hint = self.ctx.mono_props.get(pname)?;
                if (self.ctx.feedback.deopt_reasons & deopt_reason::SHAPE) != 0 {
                    return None;
                }
                let obj_ref = if ob.obj_shape == Some(hint.shape)
                    && let Some(r) = ob.guarded_ref
                {
                    r
                } else {
                    let d = self.make_deopt(deopt_reason::SHAPE);
                    self.emit(
                        SsaType::U32,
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
                        val: boxed,
                    },
                );
                Some(())
            }
            MemberProp::Computed(idx_expr) => {
                if let Some(kind) = ob.ta_kind
                    && let Some(ta_ref) = ob.guarded_ref
                {
                    let ib = self.lower_expr_binding(idx_expr)?;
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
                            ptr,
                            idx: idx_u32,
                            kind,
                            val: store_val,
                        },
                    );
                    return Some(());
                }
                if let Some(elem_kind) = ob.arr_elem_kind
                    && let Some(arr_ref) = ob.guarded_ref
                {
                    let ib = self.lower_expr_binding(idx_expr)?;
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
                    let store_val = self.coerce_to(rhs.val, rhs.ty, elem_ty)?;
                    self.emit(
                        SsaType::Bool,
                        SsaOp::StoreArrElem {
                            ptr,
                            idx: idx_u32,
                            elem_kind,
                            val: store_val,
                        },
                    );
                    return Some(());
                }
                None
            }
            MemberProp::Private(_) => None,
        }
    }

    fn lower_call(&mut self, callee: &Expr, args: &[crate::ast::CallArg]) -> Option<VarBinding> {
        let mut arg_exprs = Vec::with_capacity(args.len());
        for a in args {
            match a {
                crate::ast::CallArg::Expr(e) => arg_exprs.push(e),
                crate::ast::CallArg::Spread(_) => return None,
            }
        }

        // 1. Intrinsic `Math.*` calls (`imul`, `sqrt`, `abs`, `floor`, `ceil`, `trunc`, `min`, `max`).
        if let Expr::Member {
            obj,
            prop: MemberProp::Named(mname),
            optional: false,
        } = callee
            && let Expr::Ident(oname) = obj.as_ref()
            && oname == "Math"
            && !self.vars.contains_key("Math")
        {
            return self.lower_math_call(mname, &arg_exprs);
        }

        // 2. Direct self-recursion or feedback-guided speculative inlining of named callees.
        if let Expr::Ident(cname) = callee {
            // Self-recursive direct fast call (preserves O(depth) code size, avoids infinite inline).
            if self.self_name.as_deref() == Some(cname.as_str())
                && self.inline_stack.is_empty()
                && arg_exprs.len() == self.ssa.param_count as usize
            {
                let mut lowered = Vec::with_capacity(arg_exprs.len());
                for ae in arg_exprs {
                    let b = self.lower_expr_binding(ae)?;
                    lowered.push(self.coerce_to(b.val, b.ty, SsaType::Any)?);
                }
                let ret = self.emit(SsaType::Any, SsaOp::CallSelfFast { args: lowered });
                return Some(VarBinding::plain(ret, SsaType::Any));
            }

            // Speculative inlining of a monomorphic sibling / feedback callee.
            if self.inline_stack.len() < MAX_INLINE_DEPTH
                && let Some(target) = self.resolve_inline_callee(cname)
                && is_ssa_eligible(&target.ast)
                && count_ast_nodes(&target.ast.body) <= MAX_INLINE_NODES
                && target.ast.name.as_deref() != self.self_name.as_deref()
            {
                return self.inline_callee(&target, &arg_exprs);
            }
        }
        None
    }

    fn resolve_inline_callee(&self, cname: &str) -> Option<CalleeTarget> {
        if let Some(t) = self.ctx.callees_by_name.get(cname) {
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

    fn inline_callee(&mut self, target: &CalleeTarget, arg_exprs: &[&Expr]) -> Option<VarBinding> {
        let mut evaluated_args = Vec::with_capacity(arg_exprs.len());
        for ae in arg_exprs {
            evaluated_args.push(self.lower_expr_binding(ae)?);
        }

        // If the binding is not proven immutable, emit a speculative `GuardCallee`.
        if !target.immutable_binding
            && let Some(callee_val) = self
                .vars
                .get(target.ast.name.as_deref().unwrap_or(""))
                .map(|cb| cb.val)
        {
            let d = self.make_deopt(deopt_reason::CALLEE);
            self.emit(
                SsaType::Bool,
                SsaOp::GuardCallee {
                    callee: callee_val,
                    expected_table_slot: target.table_slot,
                    deopt: d,
                },
            );
        }

        let return_bb = self.ssa.new_block(false);
        let saved_vars = std::mem::take(&mut self.vars);
        self.inline_stack.push(InlineFrame {
            return_bb,
            return_incomings: Vec::new(),
            saved_vars,
        });

        // Bind callee parameters directly to caller's unboxed `VarBinding`s!
        let undef = self.emit(SsaType::Any, SsaOp::ConstBits(JsValue::UNDEFINED.to_bits()));
        for (i, pat) in target.ast.params.iter().enumerate() {
            let Pattern::Ident(pname) = pat else {
                let frame = self.inline_stack.pop().unwrap();
                self.vars = frame.saved_vars;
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
}

/// Builds a `MonoPropHint` lookup map from a script's `PropIc` snapshot and
/// interned symbol table (for property names with monomorphic own-data slots).
pub fn mono_prop_hints_from_feedback(
    prop_sites: &HashMap<String, PropSiteFeedback>,
) -> HashMap<String, MonoPropHint> {
    let mut out = HashMap::default();
    for (name, fb) in prop_sites {
        if let PropSiteFeedback::Mono {
            shape,
            slot,
            is_inline,
            is_proto: false,
            ..
        } = *fb
        {
            out.insert(
                name.clone(),
                MonoPropHint {
                    shape,
                    slot,
                    is_inline,
                },
            );
        }
    }
    out
}

fn is_ssa_eligible(func: &FuncNode) -> bool {
    if func.is_generator || func.is_async || func.rest.is_some() || func.lazy.is_some() {
        return false;
    }
    if func.params.len() > 8 {
        return false;
    }
    func.params.iter().all(|p| matches!(p, Pattern::Ident(_)))
}

fn ta_elem_ssa_type(kind: TypedArrayKind) -> Option<SsaType> {
    match kind {
        TypedArrayKind::Int8
        | TypedArrayKind::Uint8
        | TypedArrayKind::Uint8Clamped
        | TypedArrayKind::Int16
        | TypedArrayKind::Uint16
        | TypedArrayKind::Int32 => Some(SsaType::Int32),
        TypedArrayKind::Uint32 | TypedArrayKind::Float32 | TypedArrayKind::Float64 => {
            Some(SsaType::Float64)
        }
        _ => None,
    }
}

fn arr_elem_ssa_type(elem_kind: u8) -> Option<SsaType> {
    match elem_kind {
        ARRAY_ELEM_I32 => Some(SsaType::Int32),
        ARRAY_ELEM_F64 => Some(SsaType::Float64),
        ARRAY_ELEM_BOXED => Some(SsaType::Any),
        _ => None,
    }
}

fn unify_ssa_types(a: Option<SsaType>, b: Option<SsaType>) -> SsaType {
    match (a, b) {
        (Some(x), Some(y)) if x == y => x,
        (Some(SsaType::Int32), Some(SsaType::Float64))
        | (Some(SsaType::Float64), Some(SsaType::Int32)) => SsaType::Float64,
        (Some(x), None) | (None, Some(x)) => x,
        _ => SsaType::Any,
    }
}

fn assign_to_binop(op: AssignOp) -> Option<BinOp> {
    Some(match op {
        AssignOp::Add => BinOp::Add,
        AssignOp::Sub => BinOp::Sub,
        AssignOp::Mul => BinOp::Mul,
        AssignOp::Div => BinOp::Div,
        AssignOp::BitAnd => BinOp::BitAnd,
        AssignOp::BitOr => BinOp::BitOr,
        AssignOp::BitXor => BinOp::BitXor,
        AssignOp::Shl => BinOp::Shl,
        AssignOp::Shr => BinOp::Shr,
        AssignOp::UShr => BinOp::UShr,
        _ => return None,
    })
}

fn collect_var_decls(stmts: &[Stmt], out: &mut HashSet<String>) {
    for s in stmts {
        match s {
            Stmt::VarDecl {
                kind: VarKind::Var,
                decls,
            } => {
                for d in decls {
                    if let Pattern::Ident(n) = &d.pat {
                        out.insert(n.clone());
                    }
                }
            }
            Stmt::Block(b) => collect_var_decls(b, out),
            Stmt::If { cons, alt, .. } => {
                collect_var_decls(std::slice::from_ref(cons), out);
                if let Some(a) = alt {
                    collect_var_decls(std::slice::from_ref(a), out);
                }
            }
            Stmt::While { body, .. } | Stmt::DoWhile { body, .. } => {
                collect_var_decls(std::slice::from_ref(body), out);
            }
            Stmt::For { init, body, .. } => {
                if let Some(ForInit::Var(VarKind::Var, decls)) = init.as_deref() {
                    for d in decls {
                        if let Pattern::Ident(n) = &d.pat {
                            out.insert(n.clone());
                        }
                    }
                }
                collect_var_decls(std::slice::from_ref(body), out);
            }
            _ => {}
        }
    }
}

fn collect_mutated_in_stmt(stmt: &Stmt, out: &mut HashSet<String>) {
    match stmt {
        Stmt::Block(b) => {
            for s in b {
                collect_mutated_in_stmt(s, out);
            }
        }
        Stmt::VarDecl { decls, .. } => {
            for d in decls {
                if let Pattern::Ident(n) = &d.pat {
                    out.insert(n.clone());
                }
                if let Some(init) = &d.init {
                    collect_mutated_in_expr(init, out);
                }
            }
        }
        Stmt::Expr(e) => collect_mutated_in_expr(e, out),
        Stmt::Return(Some(e)) => collect_mutated_in_expr(e, out),
        Stmt::If { test, cons, alt } => {
            collect_mutated_in_expr(test, out);
            collect_mutated_in_stmt(cons, out);
            if let Some(a) = alt {
                collect_mutated_in_stmt(a, out);
            }
        }
        Stmt::While { test, body } | Stmt::DoWhile { body, test } => {
            collect_mutated_in_expr(test, out);
            collect_mutated_in_stmt(body, out);
        }
        Stmt::For {
            init,
            test,
            update,
            body,
        } => {
            if let Some(fi) = init.as_deref() {
                match fi {
                    ForInit::Var(_, decls) => {
                        for d in decls {
                            if let Pattern::Ident(n) = &d.pat {
                                out.insert(n.clone());
                            }
                            if let Some(i) = &d.init {
                                collect_mutated_in_expr(i, out);
                            }
                        }
                    }
                    ForInit::Expr(e) => collect_mutated_in_expr(e, out),
                }
            }
            if let Some(t) = test {
                collect_mutated_in_expr(t, out);
            }
            if let Some(u) = update {
                collect_mutated_in_expr(u, out);
            }
            collect_mutated_in_stmt(body, out);
        }
        _ => {}
    }
}

fn collect_mutated_in_expr(expr: &Expr, out: &mut HashSet<String>) {
    match expr {
        Expr::Assign { left, right, .. } => {
            if let AssignTarget::Ident(n) = left {
                out.insert(n.clone());
            }
            collect_mutated_in_expr(right, out);
        }
        Expr::Update {
            target: AssignTarget::Ident(n),
            ..
        } => {
            out.insert(n.clone());
        }
        Expr::Binary(_, left, right) => {
            collect_mutated_in_expr(left, out);
            collect_mutated_in_expr(right, out);
        }
        Expr::Unary(_, arg) => collect_mutated_in_expr(arg, out),
        Expr::Conditional { test, cons, alt } => {
            collect_mutated_in_expr(test, out);
            collect_mutated_in_expr(cons, out);
            collect_mutated_in_expr(alt, out);
        }
        Expr::Sequence(es) => {
            for e in es {
                collect_mutated_in_expr(e, out);
            }
        }
        Expr::Call { callee, args, .. } => {
            collect_mutated_in_expr(callee, out);
            for a in args {
                let (crate::ast::CallArg::Expr(e) | crate::ast::CallArg::Spread(e)) = a;
                collect_mutated_in_expr(e, out);
            }
        }
        Expr::Member { obj, prop, .. } => {
            collect_mutated_in_expr(obj, out);
            if let MemberProp::Computed(p) = prop {
                collect_mutated_in_expr(p, out);
            }
        }
        _ => {}
    }
}

fn stmt_may_assign_f64(stmt: &Stmt, update: Option<&Expr>, var_name: &str) -> bool {
    if let Some(u) = update
        && expr_may_assign_f64(u, var_name)
    {
        return true;
    }
    match stmt {
        Stmt::Block(b) => b.iter().any(|s| stmt_may_assign_f64(s, None, var_name)),
        Stmt::Expr(e) => expr_may_assign_f64(e, var_name),
        Stmt::If { cons, alt, .. } => {
            stmt_may_assign_f64(cons, None, var_name)
                || alt
                    .as_deref()
                    .is_some_and(|a| stmt_may_assign_f64(a, None, var_name))
        }
        Stmt::While { body, .. } | Stmt::DoWhile { body, .. } | Stmt::For { body, .. } => {
            stmt_may_assign_f64(body, None, var_name)
        }
        _ => false,
    }
}

fn expr_may_assign_f64(expr: &Expr, var_name: &str) -> bool {
    match expr {
        Expr::Assign { op, left, right } => {
            if let AssignTarget::Ident(n) = left
                && n == var_name
                && (*op == AssignOp::Div || expr_contains_f64(right))
            {
                return true;
            }
            expr_may_assign_f64(right, var_name)
        }
        Expr::Sequence(es) => es.iter().any(|e| expr_may_assign_f64(e, var_name)),
        _ => false,
    }
}

fn expr_contains_f64(expr: &Expr) -> bool {
    match expr {
        Expr::Number(n) => {
            let i = *n as i32;
            f64::from(i) != *n
        }
        Expr::Binary(BinOp::Div, _, _) => true,
        Expr::Binary(_, left, right) => expr_contains_f64(left) || expr_contains_f64(right),
        Expr::Unary(UnaryOp::Pos, _) => true,
        Expr::Unary(_, arg) => expr_contains_f64(arg),
        Expr::Call { callee, .. } => matches!(
            callee.as_ref(),
            Expr::Member {
                prop: MemberProp::Named(m),
                ..
            } if matches!(m.as_str(), "sqrt" | "abs" | "floor" | "ceil" | "trunc" | "min" | "max")
        ),
        _ => false,
    }
}

fn count_ast_nodes(stmts: &[Stmt]) -> usize {
    let mut n = 0usize;
    for s in stmts {
        n += 1;
        match s {
            Stmt::Block(b) => n += count_ast_nodes(b),
            Stmt::If { cons, alt, .. } => {
                n += count_ast_nodes(std::slice::from_ref(cons));
                if let Some(a) = alt {
                    n += count_ast_nodes(std::slice::from_ref(a));
                }
            }
            Stmt::While { body, .. } | Stmt::DoWhile { body, .. } | Stmt::For { body, .. } => {
                n += count_ast_nodes(std::slice::from_ref(body));
            }
            _ => {}
        }
    }
    n
}
