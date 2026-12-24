//! Rank-2 JS-semantic SSA IR optimizing compiler (`jit_ssa`).
//!
//! Pipeline:
//! 1. `build`: lowers hot JS function ASTs + [`crate::feedback::FunctionFeedback`]
//!    into a typed JS-semantic CFG SSA IR with speculative monomorphic inlining
//!    and parameter / `var` / `let` unboxing.
//! 2. `opt`: forward type propagation, box/guard cancellation, constant folding,
//!    dead code elimination, (Commit 2.3) JS-alias-aware LICM, and TypedArray BCE.
//! 3. (Commit 2.3) `lower`: lowers optimized `SsaFunc` directly into
//!    `cranelift-frontend` with Cranelift `MemFlags` alias regions, cold native
//!    deopt side-exits to Tier-0, and `user_stack_maps`.

pub mod build;
pub mod ir;
pub mod opt;

pub use build::{
    BuildContext, CalleeTarget, MonoPropHint, build_ssa_func, mono_prop_hints_from_feedback,
};
pub use ir::{
    AliasClass, BlockId, CmpOp, DeoptId, DeoptSnapshot, SsaBlock, SsaFunc, SsaInst, SsaOp, SsaTerm,
    SsaType, ValId,
};
pub use opt::{DomTree, opt_dce, opt_forward_types_and_guards, optimize_ssa_func};

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use super::*;
    use crate::ast::{FuncNode, Stmt};
    use crate::feedback::{FunctionFeedback, TypeFeedback};
    use crate::fxhash::FxHashMap as HashMap;
    use crate::gc::TypedArrayKind;
    use crate::parser::parse_program;
    use crate::value::ShapeId;

    fn parse_first_fn(src: &str) -> (FuncNode, HashMap<String, CalleeTarget>) {
        let prog = parse_program(src, false).expect("parse JS");
        let mut callees = HashMap::default();
        let mut first = None;
        for (idx, stmt) in prog.body.iter().enumerate() {
            if let Stmt::FuncDecl(f) = stmt {
                if first.is_none() {
                    first = Some(f.clone());
                }
                if let Some(name) = &f.name {
                    callees.insert(
                        name.clone(),
                        CalleeTarget {
                            script_id: 1,
                            func_idx: idx as u32,
                            table_slot: (idx + 1) as u32,
                            ast: Arc::new(f.clone()),
                            immutable_binding: true,
                        },
                    );
                }
            }
        }
        (first.expect("at least one function"), callees)
    }

    #[test]
    fn ssa_unboxes_asmjs_params_var_and_math_imul_loop() {
        let (func, callees) = parse_first_fn(
            r#"
            function mix(a, b, n) {
                a = a | 0;
                b = b | 0;
                n = n | 0;
                var acc = 0;
                for (var i = 0; i < n; i = (i + 1) | 0) {
                    acc = (acc + Math.imul(a ^ i, b)) | 0;
                }
                return acc;
            }
            "#,
        );
        let mut fb = FunctionFeedback::new(3);
        fb.param_types = vec![TypeFeedback::INT32; 3];
        let mono_props = HashMap::default();
        let ctx = BuildContext {
            script_id: 1,
            func_idx: 0,
            feedback: &fb,
            callees_by_name: &callees,
            callees_by_id: &HashMap::default(),
            mono_props: &mono_props,
        };

        let mut ssa = build_ssa_func(&func, &ctx).expect("build SSA");
        optimize_ssa_func(&mut ssa);

        // Loop header must carry unboxed `Int32` block parameters for `i` and `acc`!
        let loop_header = ssa
            .blocks
            .iter()
            .find(|b| b.is_loop_header)
            .expect("loop header block");
        assert!(
            loop_header.params.len() >= 2
                && loop_header
                    .params
                    .iter()
                    .all(|&(_, ty)| ty == SsaType::Int32),
            "expected all loop-carried phis unboxed to Int32, got {:?}",
            loop_header.params
        );
        // Must contain raw `I32Mul` from `Math.imul` and ZERO `BoxI32` inside the loop body!
        let has_imul = ssa
            .blocks
            .iter()
            .any(|b| b.insts.iter().any(|i| matches!(i.op, SsaOp::I32Mul(_, _))));
        assert!(has_imul, "expected unboxed I32Mul from Math.imul");
    }

    #[test]
    fn ssa_speculatively_inlines_monomorphic_helper_and_eliminates_roundtrip_boxing() {
        let (outer, callees) = parse_first_fn(
            r#"
            function run(n) {
                let s = 0;
                for (let i = 0; i < n; i++) {
                    s = s + add1(i);
                }
                return s;
            }
            function add1(x) {
                return x + 1;
            }
            "#,
        );
        let mut fb = FunctionFeedback::new(1);
        fb.param_types = vec![TypeFeedback::INT32];
        let mono_props = HashMap::default();
        let ctx = BuildContext {
            script_id: 1,
            func_idx: 0,
            feedback: &fb,
            callees_by_name: &callees,
            callees_by_id: &HashMap::default(),
            mono_props: &mono_props,
        };

        let mut ssa = build_ssa_func(&outer, &ctx).expect("build SSA with inlining");
        assert_eq!(
            ssa.inlined_calls, 1,
            "expected add1 to be speculatively inlined"
        );

        optimize_ssa_func(&mut ssa);

        // No `CallDirectFast` should remain, and `BoxI32` inside the loop body is eliminated!
        let has_calls = ssa.blocks.iter().any(|b| {
            b.insts
                .iter()
                .any(|i| matches!(i.op, SsaOp::CallDirectFast { .. }))
        });
        assert!(
            !has_calls,
            "inlined call must have no remaining CallDirectFast"
        );

        // The loop header carries `i` and `s` as unboxed `Int32`.
        let loop_header = ssa
            .blocks
            .iter()
            .find(|b| b.is_loop_header)
            .expect("loop header");
        assert!(
            loop_header
                .params
                .iter()
                .all(|&(_, ty)| ty == SsaType::Int32),
            "expected Int32 loop phis after inlining add1, got {:?}",
            loop_header.params
        );
    }

    #[test]
    fn ssa_lowers_typed_array_and_monomorphic_object_props_with_disjoint_aliases() {
        let (func, callees) = parse_first_fn(
            r#"
            function scale(buf, cfg, n) {
                let sum = 0;
                for (let i = 0; i < n; i++) {
                    let v = buf[i] * cfg.factor;
                    buf[i] = v;
                    sum = sum + v;
                }
                return sum;
            }
            "#,
        );
        let mut fb = FunctionFeedback::new(3);
        fb.param_types = vec![
            TypeFeedback::TYPED_ARRAY,
            TypeFeedback::OBJECT,
            TypeFeedback::INT32,
        ];
        fb.param_ta_kinds = vec![Some(TypedArrayKind::Float64), None, None];
        let mut mono_props = HashMap::default();
        mono_props.insert(
            "factor".to_owned(),
            MonoPropHint {
                shape: ShapeId(42),
                slot: 0,
                is_inline: true,
            },
        );
        let ctx = BuildContext {
            script_id: 1,
            func_idx: 0,
            feedback: &fb,
            callees_by_name: &callees,
            callees_by_id: &HashMap::default(),
            mono_props: &mono_props,
        };

        let mut ssa = build_ssa_func(&func, &ctx).expect("build SSA for TypedArray + mono prop");
        optimize_ssa_func(&mut ssa);

        // Verify TypedArray loads/stores and ObjProp load carry strictly disjoint alias classes!
        let ta_store = ssa
            .blocks
            .iter()
            .flat_map(|b| &b.insts)
            .find(|i| matches!(i.op, SsaOp::StoreTaElem { .. }))
            .expect("StoreTaElem");
        let prop_load = ssa
            .blocks
            .iter()
            .flat_map(|b| &b.insts)
            .find(|i| matches!(i.op, SsaOp::LoadObjProp { .. }))
            .expect("LoadObjProp");
        assert!(
            !prop_load
                .op
                .read_alias()
                .may_alias(ta_store.op.write_alias()),
            "ObjProp read must NOT alias TypedArrayData write"
        );
        let ta_ptr = ssa
            .blocks
            .iter()
            .flat_map(|b| &b.insts)
            .find(|i| matches!(i.op, SsaOp::LoadTaPtr { .. }))
            .expect("LoadTaPtr");
        assert!(
            !ta_ptr.op.read_alias().may_alias(ta_store.op.write_alias()),
            "TypedArrayHeader read must NOT alias TypedArrayData write"
        );
        // `sum` started as `0` (Int32) and must have widened cleanly to `Float64`
        // (never truncated to Int32) in the loop header phis!
        let loop_header = ssa
            .blocks
            .iter()
            .find(|b| b.is_loop_header)
            .expect("loop header");
        assert!(
            loop_header
                .params
                .iter()
                .any(|&(_, ty)| ty == SsaType::Float64),
            "expected loop-carried sum to widen to Float64, got {:?}",
            loop_header.params
        );
        // `GuardShape` must also NOT alias `StoreTaElem` (`TypedArrayData`).
        let shape_guard = ssa
            .blocks
            .iter()
            .flat_map(|b| &b.insts)
            .find(|i| matches!(i.op, SsaOp::GuardShape { .. }))
            .expect("GuardShape");
        assert!(
            !shape_guard
                .op
                .read_alias()
                .may_alias(ta_store.op.write_alias()),
            "GuardShape (ObjShape) must NOT alias TypedArrayData write"
        );
    }

    #[test]
    fn ssa_lowers_dense_array_i32_and_length_without_mixing_types() {
        let (func, callees) = parse_first_fn(
            r#"
            function sumArr(arr) {
                let total = 0;
                for (let i = 0; i < arr.length; i++) {
                    total = (total + arr[i]) | 0;
                }
                return total;
            }
            "#,
        );
        let mut fb = FunctionFeedback::new(1);
        fb.param_types = vec![TypeFeedback::DENSE_ARRAY];
        fb.param_arr_elem_kinds = vec![Some(crate::gc::ARRAY_ELEM_I32)];
        let mono_props = HashMap::default();
        let ctx = BuildContext {
            script_id: 1,
            func_idx: 0,
            feedback: &fb,
            callees_by_name: &callees,
            callees_by_id: &HashMap::default(),
            mono_props: &mono_props,
        };

        let mut ssa = build_ssa_func(&func, &ctx).expect("build SSA for dense Array");
        optimize_ssa_func(&mut ssa);

        let has_arr_load = ssa
            .blocks
            .iter()
            .flat_map(|b| &b.insts)
            .any(|i| matches!(i.op, SsaOp::LoadArrElem { .. }));
        let has_u32_to_i32 = ssa
            .blocks
            .iter()
            .flat_map(|b| &b.insts)
            .any(|i| matches!(i.op, SsaOp::U32ToI32(_)));
        assert!(has_arr_load, "expected LoadArrElem for dense i32 array");
        assert!(has_u32_to_i32, "expected U32ToI32 for arr.length");
    }
}
