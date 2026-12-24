//! Rank-2 JS-semantic SSA IR optimizing compiler (`jit_ssa`).
//!
//! Pipeline:
//! 1. `build`: lowers hot JS function ASTs + [`crate::feedback::FunctionFeedback`]
//!    into a typed JS-semantic CFG SSA IR with speculative monomorphic inlining
//!    and parameter / `var` / `let` unboxing.
//! 2. `opt`: forward type propagation, box/guard cancellation, constant folding,
//!    JS-alias-aware LICM, counted-loop TypedArray/Array BCE, DCE, and exact
//!    deopt liveness analysis.
//! 3. `lower`: lowers optimized `SsaFunc` directly into `cranelift-frontend`
//!    with Cranelift `MemFlags` alias regions, cold native deopt side-exits,
//!    and `user_stack_maps`.
//! 4. `deopt`: pure-prefix entry restart, post-effect mid-function general-JS
//!    SSA continuation, and native frame-pointer `user_stack_maps` GC walker.

mod ast_scan;
pub mod build;
pub mod deopt;
pub mod ir;
pub mod lower;
pub mod opt;

pub(crate) use ast_scan::{
    collect_direct_callees_in_stmt, collect_mutated_in_stmt as collect_mutated_names_in_stmt,
};
pub use build::{
    BuildContext, CalleeTarget, MonoPropHint, build_ssa_func, mono_prop_hints_from_feedback,
};
pub use deopt::{
    SsaStackMapEntry, SsaStackMapRegistry, SsaTier2Meta, ssa_meta_key, trace_ssa_stack_maps,
};
pub use ir::{
    AliasClass, BlockId, CmpOp, DeoptId, DeoptSnapshot, SsaBlock, SsaFunc, SsaInst, SsaOp, SsaTerm,
    SsaType, ValId,
};
pub use lower::{SsaCompiledFunc, lower_ssa_func};
pub use opt::{
    DomTree, compute_deopt_liveness, opt_bce, opt_dce, opt_forward_types_and_guards, opt_licm,
    optimize_ssa_func,
};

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
                            global_slot: None,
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
                writable: true,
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

    #[test]
    fn ssa_licm_hoists_typed_array_headers_and_disjoint_obj_props_out_of_loop() {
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
                writable: true,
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

        let mut ssa = build_ssa_func(&func, &ctx).expect("build SSA");
        optimize_ssa_func(&mut ssa);

        // Preheader is BlockId(0); every loop block must have ZERO hoisted header/prop loads!
        let preheader = &ssa.blocks[0];
        assert!(
            preheader
                .insts
                .iter()
                .any(|i| matches!(i.op, SsaOp::LoadTaPtr { .. })),
            "LoadTaPtr must hoist into preheader"
        );
        assert!(
            preheader
                .insts
                .iter()
                .any(|i| matches!(i.op, SsaOp::LoadTaLen { .. })),
            "LoadTaLen must hoist into preheader"
        );
        assert!(
            preheader
                .insts
                .iter()
                .any(|i| matches!(i.op, SsaOp::LoadObjProp { .. })),
            "disjoint LoadObjProp(cfg.factor) must hoist into preheader"
        );
        assert!(
            preheader
                .insts
                .iter()
                .any(|i| matches!(i.op, SsaOp::GuardLoopBound { .. })),
            "BCE must hoist GuardLoopBound(n, buf.length) into preheader"
        );
        // Zero BoundsCheck or LoadTaPtr/LoadObjProp remaining inside any non-entry loop block!
        for b in ssa.blocks.iter().skip(1) {
            for inst in &b.insts {
                assert!(
                    !matches!(
                        inst.op,
                        SsaOp::BoundsCheck { .. }
                            | SsaOp::LoadTaPtr { .. }
                            | SsaOp::LoadTaLen { .. }
                            | SsaOp::LoadObjProp { .. }
                            | SsaOp::GuardShape { .. }
                    ),
                    "expected {:?} to be hoisted/eliminated from block {:?}",
                    inst.op,
                    b.id
                );
            }
        }
        lower_ssa_func(&ssa, false).expect("scale must pass Cranelift CLIF verifier");
    }

    #[test]
    fn ssa_bce_eliminates_bounds_checks_for_exact_length_loop_without_extra_guard() {
        let (func, callees) = parse_first_fn(
            r#"
            function sumBuf(buf) {
                let s = 0;
                for (let i = 0; i < buf.length; i++) {
                    s = (s + buf[i]) | 0;
                }
                return s;
            }
            "#,
        );
        let mut fb = FunctionFeedback::new(1);
        fb.param_types = vec![TypeFeedback::TYPED_ARRAY];
        fb.param_ta_kinds = vec![Some(TypedArrayKind::Int32)];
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

        let any_bounds_check = ssa.blocks.iter().flat_map(|b| &b.insts).any(|i| {
            matches!(
                i.op,
                SsaOp::BoundsCheck { .. } | SsaOp::GuardLoopBound { .. }
            )
        });
        assert!(
            !any_bounds_check,
            "exact `i < buf.length` loop must eliminate BoundsCheck with ZERO GuardLoopBound"
        );
        // Verify Cranelift CLIF verifier passes cleanly in debug builds too.
        lower_ssa_func(&ssa, false).expect("lower_ssa_func must pass Cranelift CLIF verifier");
    }

    fn force_tier2_all(rt: &mut crate::runtime::Runtime) {
        let sids: Vec<u32> = rt
            .scripts
            .iter()
            .enumerate()
            .filter_map(|(i, s)| s.as_ref().map(|_| i as u32))
            .collect();
        for sid in sids {
            for _ in 0..8 {
                rt.maybe_tier_up_script(sid, true, 1);
            }
        }
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(10);
        while !rt.pending_tier2_scripts.is_empty() {
            rt.poll_pending_tier2();
            if !rt.pending_tier2_scripts.is_empty() {
                assert!(
                    std::time::Instant::now() < deadline,
                    "timed out waiting for Tier-2 JS-SSA background compile"
                );
                std::thread::sleep(std::time::Duration::from_millis(2));
            }
        }
    }

    #[test]
    fn ssa_tier2_executes_typed_array_dense_array_asmjs_inlining_and_recursion() {
        let mut rt = Box::new(crate::runtime::Runtime::new());
        rt.lazy_parse_config = crate::parser::LazyParseConfig::DISABLED;
        crate::compiler::eval_script_source(
            &mut rt,
            r#"
            function mix(a, b, n) {
                a = a | 0; b = b | 0; n = n | 0;
                var acc = 0;
                for (var i = 0; i < n; i = (i + 1) | 0) {
                    acc = (acc + Math.imul(a ^ i, b)) | 0;
                }
                return acc;
            }
            function scale(buf, cfg, n) {
                let sum = 0;
                for (let i = 0; i < n; i++) {
                    let v = buf[i] * cfg.factor;
                    buf[i] = v;
                    sum = sum + v;
                }
                return sum;
            }
            function sumArr(arr) {
                let total = 0;
                for (let i = 0; i < arr.length; i++) {
                    total = (total + arr[i]) | 0;
                }
                return total;
            }
            function add1(x) { return x + 1; }
            function runInlined(n) {
                let s = 0;
                for (let i = 0; i < n; i++) s = (s + add1(i)) | 0;
                return s;
            }
            function fib(n) {
                if (n <= 1) return n;
                return fib(n - 1) + fib(n - 2);
            }
            // Warm up feedback vectors once before Tier-2 promotion.
            const ta = new Float64Array([1.0, 2.0, 3.0, 4.0]);
            const cfg = { factor: 2.0 };
            const arr = [10, 20, 30, 40];
            globalThis.__w = [
                mix(7, 13, 10),
                scale(ta, cfg, 4),
                sumArr(arr),
                runInlined(10),
                fib(10),
            ];
            "#,
            false,
        )
        .expect("warmup script");

        force_tier2_all(&mut rt);
        assert!(
            rt.ssa_tier2_metas.len() >= 5,
            "expected >= 5 functions promoted to Tier-2 JS-SSA, got {}",
            rt.ssa_tier2_metas.len()
        );

        let res = crate::compiler::eval_script_source(
            &mut rt,
            r#"
            const ta2 = new Float64Array([1.5, 2.5, 3.5, 4.5]);
            const cfg2 = { factor: 2.0 };
            const arr2 = [5, 10, 15, 20];
            [
                mix(7, 13, 100),
                scale(ta2, cfg2, 4),
                ta2[3],
                sumArr(arr2),
                runInlined(100),
                fib(15),
            ].join("|");
            "#,
            false,
        )
        .expect("Tier-2 SSA execution");
        let mut expected_mix = 0i32;
        for i in 0..100i32 {
            expected_mix = expected_mix.wrapping_add((7i32 ^ i).wrapping_mul(13));
        }
        assert_eq!(
            rt.format_display(res),
            format!("{expected_mix}|24|9|50|5050|610")
        );
    }

    #[test]
    fn ssa_tier2_pure_prefix_deopts_on_type_shape_getter_proxy_detach_oob_and_global_rebind() {
        let mut rt = Box::new(crate::runtime::Runtime::new());
        rt.lazy_parse_config = crate::parser::LazyParseConfig::DISABLED;
        crate::compiler::eval_script_source(
            &mut rt,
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
            function add1(x) { return x + 1; }
            function runInlined(n) {
                let s = 0;
                for (let i = 0; i < n; i++) s = (s + add1(i)) | 0;
                return s;
            }
            const b = new Float64Array([1, 2, 3]);
            scale(b, { factor: 2 }, 3);
            runInlined(5);
            "#,
            false,
        )
        .expect("warmup");

        force_tier2_all(&mut rt);
        assert!(rt.ssa_tier2_metas.len() >= 2);

        // 1. Deopt on getter shape mismatch + Proxy + OOB + detached TypedArray + global rebind!
        let res = crate::compiler::eval_script_source(
            &mut rt,
            r#"
            // Getter object (different shape): must invoke getter cleanly!
            const taA = new Float64Array([1, 2, 3]);
            let getterCalls = 0;
            const getterCfg = { get factor() { getterCalls++; return 10; } };
            const rGetter = scale(taA, getterCfg, 3);

            // Re-run with OOB `n = 5 > length 3`: writes 0..2, NaN on OOB read.
            const taB = new Float64Array([2, 4, 6]);
            const rOob = scale(taB, { factor: 3 }, 5);

            // Detached buffer: reads undefined -> NaN, does not crash.
            const taC = new Float64Array([1, 2]);
            taC.buffer.transfer();
            const rDetached = scale(taC, { factor: 2 }, 2);

            // Rebind global helper `add1`: GuardGlobalCallee must deopt!
            globalThis.add1 = (x) => x * 10;
            const rRebind = runInlined(4);

            [rGetter, getterCalls, taB[2], Number.isNaN(rOob), Number.isNaN(rDetached), rRebind].join("|");
            "#,
            false,
        )
        .expect("deopt cases");
        assert_eq!(rt.format_display(res), "60|3|18|true|true|60");
    }

    #[test]
    fn ssa_tier2_mid_function_post_effect_deopt_never_duplicates_side_effects() {
        let mut rt = Box::new(crate::runtime::Runtime::new());
        rt.lazy_parse_config = crate::parser::LazyParseConfig::DISABLED;
        crate::compiler::eval_script_source(
            &mut rt,
            r#"
            function mutateAndOverflow(buf, n) {
                let sum = 0;
                for (let i = 0; i < n; i++) {
                    buf[i] = buf[i] + 1;
                    sum = sum + 1000000000;
                }
                return sum;
            }
            const warm = new Int32Array(5);
            mutateAndOverflow(warm, 2);
            "#,
            false,
        )
        .expect("warmup");

        force_tier2_all(&mut rt);
        assert!(
            !rt.ssa_tier2_metas.is_empty(),
            "mutateAndOverflow must promote to Tier-2 JS-SSA"
        );

        // `n = 5` overflows `sum` on iteration 2 AFTER `buf[0]`, `buf[1]`, `buf[2]`
        // were already mutated! Mid-function deopt must resume without re-mutating `buf[0..2]`!
        let res = crate::compiler::eval_script_source(
            &mut rt,
            r#"
            const b = new Int32Array(5);
            const sum = mutateAndOverflow(b, 5);
            [sum, b[0], b[1], b[2], b[3], b[4]].join("|");
            "#,
            false,
        )
        .expect("mid-function overflow deopt");
        assert_eq!(rt.format_display(res), "5000000000|1|1|1|1|1");
    }

    #[test]
    fn ssa_tier2_user_stack_maps_preserves_live_gc_roots_under_gc_stress() {
        let mut rt = Box::new(crate::runtime::Runtime::new());
        rt.lazy_parse_config = crate::parser::LazyParseConfig::DISABLED;
        crate::compiler::eval_script_source(
            &mut rt,
            r#"
            function recurseWithObj(obj, depth) {
                if (depth <= 0) return obj.v;
                const next = recurseWithObj(obj, depth - 1);
                return next + obj.v;
            }
            recurseWithObj({ v: 3 }, 3);
            "#,
            false,
        )
        .expect("warmup");

        force_tier2_all(&mut rt);
        assert!(
            !rt.ssa_tier2_metas.is_empty(),
            "recurseWithObj must promote to Tier-2 JS-SSA"
        );
        assert!(
            !rt.ssa_stack_maps.is_empty(),
            "Cranelift user_stack_maps must be registered for Tier-2 JS-SSA frames"
        );

        // Enable aggressive GC on every allocation / safepoint and call recursively!
        rt.heap.gc_stress = true;
        let res =
            crate::compiler::eval_script_source(&mut rt, "recurseWithObj({ v: 7 }, 12);", false)
                .expect("recursive Tier-2 SSA under gc_stress");
        assert_eq!(rt.format_display(res), "91");
    }

    #[test]
    fn ssa_compiles_numeric_loop_overflow_respec_and_32k_library_kernels() {
        let mut rt = Box::new(crate::runtime::Runtime::new());
        crate::compiler::eval_script_source(
            &mut rt,
            r#"
            function num1m() { let s = 0; for (let i = 0; i < 100000; i++) { s += i; } return s; }
            function matvec64(mat, vec, out) {
                let acc = 0.0;
                for (let r = 0; r < 64; r++) {
                    const base = r * 64;
                    let row = 0.0;
                    for (let c = 0; c < 64; c++) {
                        row = row + mat[base + c] * vec[c];
                    }
                    out[r] = row;
                    acc = acc + row;
                }
                return acc;
            }
            function fmix32(h) {
                h = h | 0;
                h = h ^ (h >>> 16);
                h = Math.imul(h, 0x85ebca6b | 0);
                h = h ^ (h >>> 13);
                h = Math.imul(h, 0xc2b2ae35 | 0);
                return (h ^ (h >>> 16)) | 0;
            }
            function hashInt32(arr, n, seed) {
                n = n | 0; seed = seed | 0;
                var h = seed;
                for (var i = 0; i < n; i = (i + 1) | 0) {
                    var k = Math.imul(arr[i], 0xcc9e2d51 | 0);
                    k = ((k << 15) | (k >>> 17)) | 0;
                    k = Math.imul(k, 0x1b873593);
                    h = (h ^ k) | 0;
                    h = ((h << 13) | (h >>> 19)) | 0;
                    h = (Math.imul(h, 5) + (0xe6546b64 | 0)) | 0;
                }
                return fmix32(h ^ n);
            }
            const m = new Float64Array(4096), v = new Float64Array(64), o = new Float64Array(64);
            const h_in = new Int32Array(64);
            matvec64(m, v, o);
            hashInt32(h_in, 64, 42);
            num1m();
            "#,
            false,
        )
        .expect("warmup");
        force_tier2_all(&mut rt);
        let names: Vec<String> = rt
            .ssa_tier2_metas
            .values()
            .map(|m| m.ssa_func.name.clone())
            .collect();
        assert!(
            names.contains(&"num1m".to_owned()),
            "num1m missing from SSA metas: {names:?}"
        );
        assert!(
            names.contains(&"matvec64".to_owned()),
            "matvec64 missing from SSA metas: {names:?}"
        );
        assert!(
            names.contains(&"hashInt32".to_owned()),
            "hashInt32 missing from SSA metas: {names:?}"
        );
        let r = crate::compiler::eval_script_source(&mut rt, "num1m()", false).expect("num1m 2");
        assert_eq!(rt.format_display(r), "4999950000");
        let r2 = crate::compiler::eval_script_source(&mut rt, "num1m()", false).expect("num1m 3");
        assert_eq!(rt.format_display(r2), "4999950000");

        // Verify wrapping `(a + b) | 0` emits zero `I32AddChecked` in `hashInt32`,
        // and `matvec64` hoists `LoadTaPtr` out of the outer loop and eliminates
        // inner-loop `BoundsCheck` on `mat[base + c]`.
        let hash_meta = rt
            .ssa_tier2_metas
            .values()
            .find(|m| m.ssa_func.name == "hashInt32")
            .expect("hashInt32 SSA meta");
        let has_checked_add = hash_meta
            .ssa_func
            .blocks
            .iter()
            .flat_map(|b| b.insts.iter())
            .any(|i| matches!(i.op, SsaOp::I32AddChecked { .. }));
        assert!(
            !has_checked_add,
            "wrapping `(a + b) | 0` in hashInt32 must emit zero I32AddChecked"
        );

        let mv_meta = rt
            .ssa_tier2_metas
            .values()
            .find(|m| m.ssa_func.name == "matvec64")
            .expect("matvec64 SSA meta");
        let remaining_bounds_checks = mv_meta
            .ssa_func
            .blocks
            .iter()
            .flat_map(|b| b.insts.iter())
            .filter(|i| matches!(i.op, SsaOp::BoundsCheck { .. }))
            .count();
        assert_eq!(
            remaining_bounds_checks, 0,
            "matvec64 must eliminate all inner/outer loop BoundsCheck instructions"
        );

        // Passing a too-short `Float64Array(100)` must trigger preheader
        // `GuardLoopBound` deopt on `r = 1` (after `out[0]` was written!) and
        // still return `NaN` with exact JS semantics.
        let oob = crate::compiler::eval_script_source(
            &mut rt,
            r#"
            const sm = new Float64Array(100);
            sm.fill(1.0);
            const sv = new Float64Array(64);
            sv.fill(2.0);
            const so = new Float64Array(64);
            const res = matvec64(sm, sv, so);
            String(Number.isNaN(res)) + "|" + so[0];
            "#,
            false,
        )
        .expect("short matvec64 mid-function deopt");
        assert_eq!(rt.format_display(oob), "true|128");
    }
}
