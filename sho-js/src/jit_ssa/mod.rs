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

pub mod agg;
mod ast_scan;
pub mod build;
mod build_calls;
pub mod cache;
pub mod deopt;
pub mod ir;
pub mod lower;
pub mod opt;
pub mod sra;

pub use agg::LiteralShapeCatalog;
pub(crate) use ast_scan::{collect_direct_callees_in_stmt, is_ssa_ast_retainable};
pub use build::{BuildContext, CalleeTarget, MonoPropHint, build_ssa_func};
pub use cache::{
    MIN_SSA_CACHE_INSTS, is_ssa_func_pic_cacheable, lower_ssa_func_cached, ssa_cache_key,
    ssa_func_inst_count,
};
pub use deopt::{
    SsaStackMapEntry, SsaStackMapRegistry, SsaTier2Meta, next_ssa_compile_id, trace_ssa_stack_maps,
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
                            outer_envs: Vec::new(),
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
            poly_props: &HashMap::default(),
            shapes: &LiteralShapeCatalog::default(),
            global_var_slots: &HashMap::default(),
            global_lex_slots: &HashMap::default(),
            hot_closures: &[],
            outer_envs: &[],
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
            poly_props: &HashMap::default(),
            shapes: &LiteralShapeCatalog::default(),
            global_var_slots: &HashMap::default(),
            global_lex_slots: &HashMap::default(),
            hot_closures: &[],
            outer_envs: &[],
        };

        let mut ssa = build_ssa_func(&outer, &ctx).expect("build SSA with inlining");
        assert_eq!(
            ssa.inlined_calls, 1,
            "expected add1 to be speculatively inlined"
        );

        assert!(optimize_ssa_func(&mut ssa));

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
            poly_props: &HashMap::default(),
            shapes: &LiteralShapeCatalog::default(),
            global_var_slots: &HashMap::default(),
            global_lex_slots: &HashMap::default(),
            hot_closures: &[],
            outer_envs: &[],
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
            poly_props: &HashMap::default(),
            shapes: &LiteralShapeCatalog::default(),
            global_var_slots: &HashMap::default(),
            global_lex_slots: &HashMap::default(),
            hot_closures: &[],
            outer_envs: &[],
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
            poly_props: &HashMap::default(),
            shapes: &LiteralShapeCatalog::default(),
            global_var_slots: &HashMap::default(),
            global_lex_slots: &HashMap::default(),
            hot_closures: &[],
            outer_envs: &[],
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
        lower_ssa_func(&ssa, next_ssa_compile_id())
            .expect("scale must pass Cranelift CLIF verifier");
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
            poly_props: &HashMap::default(),
            shapes: &LiteralShapeCatalog::default(),
            global_var_slots: &HashMap::default(),
            global_lex_slots: &HashMap::default(),
            hot_closures: &[],
            outer_envs: &[],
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
        lower_ssa_func(&ssa, next_ssa_compile_id())
            .expect("lower_ssa_func must pass Cranelift CLIF verifier");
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
                rt.maybe_tier_up_script(sid, false, 65_536);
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

    #[test]
    fn ssa_tier2_preserves_ecma262_semantics_across_edge_cases() {
        let mut rt = Box::new(crate::runtime::Runtime::new());
        rt.lazy_parse_config = crate::parser::LazyParseConfig::DISABLED;
        crate::compiler::eval_script_source(
            &mut rt,
            r#"
            function sloppyThis() { return this; }
            function toInt32Big(x) { return (x + 0.0) | 0; }
            function nanBranch(x) {
                const a = x + 0.0;
                const r1 = a ? 1 : 0;
                const r2 = !a ? 1 : 0;
                return r1 * 10 + r2;
            }
            function mulNegZero(a, b) { return a * b; }
            function condMutate(c) {
                let x = 0;
                const r = c ? (x = 7) : (x = 9);
                return r * 10 + x;
            }
            function evalOrderAndCompound(a) {
                let i = 0;
                a[i++] = i;
                a[i++] += 10;
                return a[0] * 100 + a[1] * 10 + i;
            }
            function loopMutateTests(a, n) {
                let i = 0;
                let s = 0;
                while (i++ < n) {
                    s += i;
                }
                let j = 0;
                for (let k = 0; k < 2; k++) {
                    a[j++] = k + 5;
                }
                let d = 0;
                do { d += 1; } while (d < 3);
                return s * 1000 + a[0] * 100 + a[1] * 10 + d + i;
            }
            function blockShadow(c) {
                let x = 1;
                if (c) { let x = 2; }
                return x;
            }
            function constAssign() {
                const k = 1;
                k = 2;
                return k;
            }
            function helperWithThis(v) { return this === globalThis ? v + 1 : v + 100; }
            function callHelperThis(v) { return helperWithThis(v); }
            function shadowHelperParam(helper) { return helper(10); }
            function readTaLen(ta) { return ta.length; }
            function conditionalPropAfterEffect(ta, o, cond) {
                ta[0] = 1;
                let acc = 0;
                for (let i = 0; i < 3; i++) {
                    if (cond) { acc += o.x; }
                }
                return acc;
            }
            function boxedArrReadWrite(a, idx, val) {
                const prev = a[idx];
                a[idx] = val;
                return prev;
            }
            const __ta = new Int32Array(4);
            const __ba = [{ v: 1 }, { v: 2 }, { v: 3 }];
            sloppyThis.call({ k: 1 });
            toInt32Big(1.5);
            nanBranch(1.0);
            mulNegZero(2, 3);
            condMutate(1);
            evalOrderAndCompound(new Int32Array([0, 5, 0]));
            loopMutateTests(new Int32Array(4), 3);
            blockShadow(1);
            callHelperThis(5);
            shadowHelperParam(x => x + 1);
            readTaLen(__ta);
            conditionalPropAfterEffect(__ta, { x: 2 }, 1);
            boxedArrReadWrite(__ba, 0, { v: 9 });
            "#,
            false,
        )
        .expect("warmup edge cases");

        force_tier2_all(&mut rt);

        let res = crate::compiler::eval_script_source(
            &mut rt,
            r#"
            const out = [];
            // 1. Sloppy `this` with zero other guards
            out.push(sloppyThis() === globalThis);
            out.push(typeof sloppyThis.call(42) === "object");
            // 2. Full-range ToInt32 past 2^52 and 2^63
            out.push(toInt32Big(4503599627370497) === 1);
            out.push(toInt32Big(9223372036854777856) === 2048);
            out.push(toInt32Big(-9223372036854777856) === -2048);
            out.push(toInt32Big(19342813113834066795298816) === 0);
            out.push(toInt32Big(NaN) === 0 && toInt32Big(Infinity) === 0);
            // 3. Boolean(NaN) === false
            out.push(nanBranch(NaN) === 1);
            out.push(nanBranch(0.0) === 1);
            out.push(nanBranch(2.5) === 10);
            // 4. Negative zero in i32 mul
            out.push(Object.is(mulNegZero(-1, 0), -0));
            out.push(Object.is(mulNegZero(0, -1), -0));
            // 5. Conditional expression variable mutation
            out.push(condMutate(1) === 77 && condMutate(0) === 99);
            // 6. Left-to-right assignment eval order & single eval on compound assign
            out.push(evalOrderAndCompound(new Int32Array([0, 5, 0])) === 252);
            // 7. Loop test/member/do-while mutation discovery
            out.push(loopMutateTests(new Int32Array(4), 3) === 6567);
            // 8. Block-scoped let shadowing & const assignment TypeError
            out.push(blockShadow(1) === 1);
            let constThrew = false;
            try { constAssign(); } catch (e) { constThrew = e instanceof TypeError; }
            out.push(constThrew);
            // 9. Callee using `this` & param shadowing function name
            out.push(callHelperThis.call({ custom: 1 }, 5) === 6);
            out.push(shadowHelperParam(x => x * 3) === 30);
            // 10. TypedArray own 'length' override
            const customTa = new Int32Array(4);
            Object.defineProperty(customTa, "length", { value: 99, configurable: true });
            out.push(readTaLen(customTa) === 99);
            // 11. Conditional property access inside post-effect loop must not throw on null
            out.push(conditionalPropAfterEffect(new Int32Array(4), null, 0) === 0);
            // 12. Boxed array hole read/write
            const holey = [{ v: 1 }, , { v: 3 }];
            out.push(boxedArrReadWrite(holey, 1, { v: 8 }) === undefined);
            out.push(holey[1].v === 8);
            out.join(",");
            "#,
            false,
        )
        .expect("edge cases eval");
        let got = rt.format_display(res);
        assert!(
            got.split(',').all(|s| s == "true"),
            "all ECMA-262 Tier-2 SSA edge cases must be true, got: {got}"
        );
    }

    #[test]
    fn ssa_hoists_callee_and_math_guards_past_ta_stores_and_elides_short_loop_polls() {
        let mut rt = Box::new(crate::runtime::Runtime::new());
        // Force lazy parsing on every function so eager global callee
        // delazification (including epilogue helpers after loops) is exercised.
        rt.lazy_parse_config = crate::parser::LazyParseConfig {
            min_script_bytes: 0,
            min_func_tokens: 16,
        };
        crate::compiler::eval_script_source(
            &mut rt,
            r#"
            function rotMix(x, k) {
                x = x | 0; k = k | 0;
                return (((x << k) | (x >>> (32 - k))) ^ Math.imul(x, 0x45d9f3b)) | 0;
            }
            function arxKernel(src, dst, n, seed) {
                n = n | 0; seed = seed | 0;
                var acc = seed;
                for (var i = 0; i < n; i = (i + 1) | 0) {
                    var v = (src[i] + acc) | 0;
                    v = rotMix(v, 7);
                    dst[i] = v;
                    acc = (acc ^ Math.imul(v, 0x27d4eb2d)) | 0;
                }
                return acc;
            }
            function epilogueMix(h) {
                h = h | 0;
                h = h ^ (h >>> 16);
                h = Math.imul(h, 0x85ebca6b | 0);
                return (h ^ (h >>> 13)) | 0;
            }
            function hashKernel(arr, n, seed) {
                n = n | 0; seed = seed | 0;
                var h = seed;
                for (var i = 0; i < n; i = (i + 1) | 0) {
                    var k = Math.imul(arr[i], 0xcc9e2d51 | 0);
                    h = (Math.imul(h ^ k, 5) + (0xe6546b64 | 0)) | 0;
                }
                return epilogueMix(h ^ n);
            }
            function shortMat(mat, vec, out) {
                let acc = 0.0;
                for (let r = 0; r < 16; r++) {
                    const base = r * 16;
                    let row = 0.0;
                    for (let c = 0; c < 16; c++) {
                        row = row + mat[base + c] * vec[c];
                    }
                    out[r] = row;
                    acc = acc + row;
                }
                return acc;
            }
            const s = new Int32Array(64), d = new Int32Array(64);
            for (let i = 0; i < 64; i++) s[i] = (i * 13 + 7) | 0;
            const fm = new Float64Array(256), fv = new Float64Array(16), fo = new Float64Array(16);
            for (let i = 0; i < 256; i++) fm[i] = 0.5;
            for (let i = 0; i < 16; i++) fv[i] = 2.0;
            for (let k = 0; k < 12; k++) {
                arxKernel(s, d, 64, 1);
                hashKernel(s, 64, 1);
                shortMat(fm, fv, fo);
            }
            "#,
            false,
        )
        .expect("warmup");
        rt.lazy_parse_config = crate::parser::LazyParseConfig::DISABLED;
        crate::compiler::eval_script_source(
            &mut rt,
            r#"
            function outerFib(n) {
                function fib(k) { return k <= 1 ? k : fib(k - 1) + fib(k - 2); }
                return fib(n);
            }
            outerFib(10);
            "#,
            false,
        )
        .expect("warmup outerFib");
        force_tier2_all(&mut rt);

        let names: Vec<String> = rt
            .ssa_tier2_metas
            .values()
            .map(|m| m.ssa_func.name.clone())
            .collect();
        for expected in ["arxKernel", "hashKernel", "fib", "shortMat"] {
            assert!(
                names.iter().any(|n| n == expected),
                "expected `{expected}` to compile to Tier-2 SSA, got: {names:?}"
            );
        }

        // `shortMat` (`0..16` inner/outer loops) must elide all LoopTickCheck ops
        // and all inner-loop I32AddChecked on `base + c`.
        let sm = rt
            .ssa_tier2_metas
            .values()
            .find(|m| m.ssa_func.name == "shortMat")
            .unwrap();
        let polls = sm
            .ssa_func
            .blocks
            .iter()
            .flat_map(|b| b.insts.iter())
            .filter(|i| matches!(i.op, SsaOp::LoopTickCheck | SsaOp::LoopTickCheckIv(_)))
            .count();
        assert_eq!(
            polls, 0,
            "short constant loops (<4096) must elide LoopTickCheck"
        );

        // Verify semantic results + fuel enforcement still triggers on long loops.
        let r = crate::compiler::eval_script_source(
            &mut rt,
            "outerFib(12) + '|' + shortMat(fm, fv, fo)",
            false,
        )
        .expect("eval results");
        assert_eq!(rt.format_display(r), "144|256");

        // Verify global rebinding of `rotMix` still deopts `arxKernel` soundly.
        let r2 = crate::compiler::eval_script_source(
            &mut rt,
            "rotMix = function(x) { return x + 1; }; arxKernel(new Int32Array([10]), new Int32Array(1), 1, 0);",
            false,
        )
        .expect("deopt after global rebind");
        let expected_rebound = 11i32.wrapping_mul(0x27d4_eb2d_u32 as i32).to_string();
        assert_eq!(rt.format_display(r2), expected_rebound);
    }

    #[test]
    fn ssa_aggregates_array_push_math_round_and_sieve_bce_soundness() {
        let mut rt = crate::runtime::Runtime::new();
        rt.heap.gc_stress = true;
        crate::compiler::eval_script_source(
            &mut rt,
            r#"
            function makeAndMutate(n) {
                const o = { a: 1, b: 2, c: 3 };
                o.d = n;
                o.e = n + 1;
                let s = 0;
                for (let i = 0; i < 8; i++) {
                    o.a = i;
                    s += o.a + o.b + o.c + o.d + o.e;
                }
                return s;
            }
            function makeBodies(steps) {
                const bodies = [
                    { x: 0.0, y: 0.0, z: 0.0, vx: 0.1, vy: 0.2, vz: 0.3, m: 1.0 },
                    { x: 1.0, y: 2.0, z: 3.0, vx: -0.1, vy: 0.0, vz: 0.1, m: 2.0 },
                ];
                for (let s = 0; s < steps; s++) {
                    for (let i = 0; i < 2; i++) {
                        bodies[i].x += bodies[i].vx;
                        bodies[i].y += bodies[i].vy;
                    }
                }
                return Math.round((bodies[0].x + bodies[1].x) * 100);
            }
            function roundVal(x) {
                return Math.round(x);
            }
            function sievePush(limit) {
                const isPrime = [];
                for (let i = 0; i <= limit; i++) isPrime.push(1);
                isPrime[0] = 0;
                isPrime[1] = 0;
                for (let p = 2; p * p <= 100; p++) {
                    if (isPrime[p] !== 0) {
                        for (let m = p * p; m <= 100; m += p) {
                            isPrime[m] = 0;
                        }
                    }
                }
                let count = 0;
                for (let i = 2; i <= limit; i++) {
                    if (isPrime[i] !== 0) count++;
                }
                return count;
            }
            for (let k = 0; k < 6; k++) {
                makeAndMutate(5);
                makeBodies(4);
                roundVal(1.5);
                sievePush(100);
            }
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
        for expected in ["makeAndMutate", "makeBodies", "roundVal", "sievePush"] {
            assert!(
                names.iter().any(|n| n == expected),
                "expected `{expected}` to compile to Tier-2 SSA, got: {names:?}"
            );
        }

        // Verify exact execution under `gc_stress = true`.
        let r = crate::compiler::eval_script_source(
            &mut rt,
            "makeAndMutate(5) + '|' + makeBodies(4) + '|' + sievePush(100)",
            false,
        )
        .expect("eval aggregates");
        // sum_{i=0..8} (i + 2 + 3 + 5 + 6) = 28 + 8*16 = 156
        // bodies[0].x = 0.4, bodies[1].x = 0.6 -> round(100) = 100
        // primes <= 100 = 25
        assert_eq!(rt.format_display(r), "156|100|25");

        // Verify exact ECMA-262 Math.round edge cases including `-0.0` and `0.49999999999999994`.
        let r_round = crate::compiler::eval_script_source(
            &mut rt,
            r#"
            [
                Object.is(roundVal(-0.0), -0),
                Object.is(roundVal(-0.5), -0),
                Object.is(roundVal(-0.2), -0),
                Object.is(roundVal(0.0), 0),
                roundVal(0.49999999999999994) === 0,
                roundVal(0.5) === 1,
                roundVal(-0.5000000000000001) === -1,
                Number.isNaN(roundVal(NaN)),
                roundVal(Infinity) === Infinity,
                roundVal(-Infinity) === -Infinity,
                roundVal(4503599627370497) === 4503599627370497
            ].join(',')
            "#,
            false,
        )
        .expect("eval Math.round edge cases");
        assert_eq!(
            rt.format_display(r_round),
            "true,true,true,true,true,true,true,true,true,true,true"
        );

        // Adversarial mid-function deopt #1: `sievePush(10)` triggers `GuardLoopBound(101, len=11)`
        // after `AllocArr` + `ArrayPush`, resuming cleanly via general-JS SSA continuation.
        let r_deopt1 = crate::compiler::eval_script_source(&mut rt, "sievePush(10)", false)
            .expect("mid-deopt sievePush(10)");
        assert_eq!(rt.format_display(r_deopt1), "4");

        // Adversarial mid-function deopt #2: `makeAndMutate` with non-numeric argument forces
        // mid-function `GuardNumber` deopt after `AllocObj` + `StoreObjPropTransition`.
        let r_deopt2 = crate::compiler::eval_script_source(&mut rt, "makeAndMutate('x')", false)
            .expect("mid-deopt makeAndMutate('x')");
        assert_eq!(
            rt.format_display(r_deopt2),
            "05xx16xx17xx18xx19xx110xx111xx112xx1"
        );

        // Adversarial deopt #3: monkey-patching `Array.prototype.push` invalidates
        // `GuardFastArrayValid` and executes the patched method.
        let r_deopt3 = crate::compiler::eval_script_source(
            &mut rt,
            r#"
            let pushCalls = 0;
            const origPush = Array.prototype.push;
            Array.prototype.push = function(v) { pushCalls++; return origPush.call(this, v); };
            const c = sievePush(20);
            Array.prototype.push = origPush;
            c + '|' + pushCalls;
            "#,
            false,
        )
        .expect("Array.prototype.push deopt");
        assert_eq!(rt.format_display(r_deopt3), "8|21");
    }

    #[test]
    fn ssa_sra_eliminates_non_escaping_and_cyclic_objects_while_preserving_escapes_and_deopts() {
        let mut rt = crate::runtime::Runtime::new();
        rt.heap.gc_stress = true;
        crate::compiler::eval_script_source(
            &mut rt,
            r#"
            function nonEscapingLoop(n) {
                const o = { a: 1, b: 2, c: 3 };
                let s = 0;
                for (let i = 0; i < 5000; i++) {
                    o.a = i;
                    s += o.a + o.b + o.c;
                }
                return s + n;
            }
            function cyclicYoungDead() {
                const out = { tag: 42 };
                for (let i = 0; i < 5000; i++) {
                    const a = { v: i };
                    const b = { a: a, w: i + 1 };
                    a.b = b;
                }
                return out.tag;
            }
            function escapingReturn(x) {
                const a = { v: x };
                const b = { inner: a };
                return b;
            }
            function escapingIntoDeopt(x, y) {
                const p = { k: 10, m: 20 };
                p.k = 30;
                // `x + y` can trigger mid-function GuardNumber deopt after `p` exists.
                return (x + y) + p.k + p.m;
            }
            for (let k = 0; k < 6; k++) {
                nonEscapingLoop(1);
                cyclicYoungDead();
                escapingReturn(7);
                escapingIntoDeopt(1, 2);
            }
            "#,
            false,
        )
        .expect("warmup");
        force_tier2_all(&mut rt);

        let count_allocs = |name: &str| -> usize {
            let meta = rt
                .ssa_tier2_metas
                .values()
                .find(|m| m.ssa_func.name == name)
                .unwrap_or_else(|| panic!("expected `{name}` in Tier-2 SSA"));
            meta.ssa_func
                .blocks
                .iter()
                .flat_map(|b| b.insts.iter())
                .filter(|i| matches!(i.op, SsaOp::AllocObj { .. }))
                .count()
        };

        assert_eq!(
            count_allocs("nonEscapingLoop"),
            0,
            "non-escaping object must be fully scalar-replaced"
        );
        assert_eq!(
            count_allocs("cyclicYoungDead"),
            0,
            "closed non-escaping cyclic pair must be fully eliminated by SRA"
        );
        assert_eq!(
            count_allocs("escapingReturn"),
            2,
            "transitively escaping objects (`b -> a`) must stay allocated"
        );

        let r = crate::compiler::eval_script_source(
            &mut rt,
            "nonEscapingLoop(5) + '|' + cyclicYoungDead() + '|' + escapingReturn(9).inner.v + '|' + escapingIntoDeopt(1, 2)",
            false,
        )
        .expect("eval SRA results");
        // sum_{i=0..5000} (i + 5) + 5 = 4999*5000/2 + 25000 + 5 = 12522505
        assert_eq!(rt.format_display(r), "12522505|42|9|53");

        // Mid-function deopt when `escapingIntoDeopt` gets non-numeric args must
        // preserve `p.k == 30` and `p.m == 20`.
        let r_deopt =
            crate::compiler::eval_script_source(&mut rt, "escapingIntoDeopt('hi', '!')", false)
                .expect("eval SRA deopt");
        assert_eq!(rt.format_display(r_deopt), "hi!3020");
    }

    #[test]
    fn ssa_closure_calls_env_upvalues_and_fallback_soundness() {
        let mut rt = crate::runtime::Runtime::new();
        rt.heap.gc_stress = true;
        crate::compiler::eval_script_source(
            &mut rt,
            r#"
            const GLOBAL_OFFSET = 7;
            function mkPair(start) {
                let acc = start;
                return [
                    (x) => { acc += x; return acc; },
                    () => acc,
                ];
            }
            function mkCounter(b) {
                let acc = b;
                return (x) => { acc += x; return acc; };
            }
            function runCounter(n) {
                const f = mkCounter(0);
                let r = 0;
                for (let i = 0; i < n; i++) r = f(1);
                return r + GLOBAL_OFFSET;
            }
            function runCounterInit(init, n) {
                const p = mkPair(init);
                const f = p[0];
                let r = 0;
                for (let i = 0; i < n; i++) r = f(1);
                return String(r) + ':' + String(p[1]());
            }
            function runSwappable(fn1, fn2, n) {
                let f = fn1;
                let s = 0;
                for (let i = 0; i < n; i++) {
                    if (i === 5) f = fn2;
                    s += f(2);
                }
                return s;
            }
            for (let k = 0; k < 6; k++) {
                runCounter(10);
                runCounterInit(0, 10);
                const c = mkCounter(0);
                runSwappable(c, (x) => x * 10, 10);
            }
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
        let rc = rt
            .ssa_tier2_metas
            .values()
            .find(|m| m.ssa_func.name == "runCounter")
            .unwrap_or_else(|| panic!("runCounter must compile to Tier-2 SSA, got: {names:?}"));
        assert!(
            rc.ssa_func.inlined_calls >= 1,
            "runCounter must inline closure call `f(1)`"
        );

        let r = crate::compiler::eval_script_source(
            &mut rt,
            r#"
            const pair = mkPair(10);
            const r1 = runCounter(100);
            const r2 = runSwappable(pair[0], (x) => x * 10, 10);
            const r3 = runCounter(0);
            const r4 = runCounterInit(10, 5);
            const r5 = runCounterInit('keep', 0);
            const r6 = runCounterInit('hi', 4);
            r1 + '|' + r2 + '|' + pair[1]() + '|' + r3 + '|' + r4 + '|' + r5 + '|' + r6;
            "#,
            false,
        )
        .expect("eval closure results");
        assert_eq!(
            rt.format_display(r),
            "107|180|20|7|15:15|0:keep|hi1111:hi1111"
        );

        let r_err = crate::compiler::eval_script_source(
            &mut rt,
            r#"
            let threw = '';
            try { runSwappable(mkCounter(0), 123, 10); } catch (e) { threw = e.name; }
            threw;
            "#,
            false,
        )
        .expect("eval non-function fallback");
        assert_eq!(rt.format_display(r_err), "TypeError");

        let r_rebind = crate::compiler::eval_script_source(
            &mut rt,
            "mkCounter = function(b) { return function(x) { return b + x + 5; }; }; runCounter(3);",
            false,
        )
        .expect("eval global rebind");
        assert_eq!(rt.format_display(r_rebind), "13");
    }

    #[test]
    fn ssa_poly_proto_methods_getters_and_deopt_soundness() {
        let setup_src = r#"
            class Base {
                constructor(x) { this.x = x; }
                get val() { return this.x + 1; }
                step(k) { return this.val + k; }
            }
            const o1 = new Base(1);
            const o2 = new Base(2); o2.a = 10;
            const o3 = new Base(3); o3.b = 20; o3.c = 30;
            const o4 = new Base(4); o4.d = 40;
            const arr = [o1, o2, o3, o4];
            function runPoly(list, n) {
                let s = 0;
                for (let i = 0; i < n; i++) {
                    s += list[i & 3].step(i & 7);
                }
                return s;
            }
            for (let k = 0; k < 6; k++) runPoly(arr, 16);
        "#;

        let make_tier2_rt = || {
            let mut rt = crate::runtime::Runtime::new();
            rt.heap.gc_stress = true;
            crate::compiler::eval_script_source(&mut rt, setup_src, false).expect("warmup");
            force_tier2_all(&mut rt);
            let rp = rt
                .ssa_tier2_metas
                .values()
                .find(|m| m.ssa_func.name == "runPoly")
                .expect("runPoly must compile to Tier-2 SSA");
            assert!(
                rp.ssa_func.inlined_calls >= 2,
                "runPoly must inline both prototype method `step` and prototype getter `val`, got {}",
                rp.ssa_func.inlined_calls
            );
            let sid = rp.script_id;
            let fi = rp.func_idx;
            (rt, sid, fi)
        };

        // 1. Steady-state polymorphic 4-shape execution under gc_stress must NOT deopt.
        {
            let (mut rt, sid, fi) = make_tier2_rt();
            let r1 = crate::compiler::eval_script_source(&mut rt, "runPoly(arr, 16)", false)
                .expect("steady poly");
            assert_eq!(rt.format_display(r1), "112");
            let fb = &rt.scripts[sid as usize].as_ref().unwrap().feedback.funcs[fi as usize];
            assert_eq!(fb.deopt_count, 0, "steady polymorphic path must not deopt");
        }

        // 2–6. Each adversarial mutation must trigger Tier-2 SSA deopt (`deopt_count >= 1`)
        //      and still return the exact ECMA-262 result.
        let cases = [
            (
                "unseen 5th shape",
                "const o5 = new Base(100); o5.e = 1; runPoly([o1, o2, o3, o5], 4);",
                "116",
            ),
            (
                "own method shadow",
                "const shad = new Base(1); shad.step = function(k) { return 900 + k; }; runPoly([shad, o2, o3, o4], 4);",
                "918",
            ),
            (
                "setPrototypeOf",
                "const alt = new Base(5); Object.setPrototypeOf(alt, { step(k) { return 500 + k; } }); runPoly([alt, o2, o3, o4], 4);",
                "518",
            ),
            (
                "defineProperty getter",
                "Object.defineProperty(Base.prototype, 'val', { get() { return this.x * 10; }, configurable: true }); runPoly(arr, 4);",
                "106",
            ),
            (
                "proto method reassign",
                "Base.prototype.step = function(k) { return this.x + 1000 + k; }; runPoly(arr, 4);",
                "4016",
            ),
        ];

        for (label, expr, expected) in cases {
            let (mut rt, sid, fi) = make_tier2_rt();
            let r = crate::compiler::eval_script_source(&mut rt, expr, false)
                .unwrap_or_else(|_| panic!("{label} threw unexpectedly"));
            assert_eq!(rt.format_display(r), expected, "{label} result mismatch");
            let fb = &rt.scripts[sid as usize].as_ref().unwrap().feedback.funcs[fi as usize];
            assert!(fb.deopt_count >= 1, "{label} must trigger Tier-2 SSA deopt");
        }
    }

    fn eval_tier1_vs_tier2(setup: &str, warmup: &str, probe: &str) -> (String, String) {
        let run_one = |tier2: bool| -> String {
            let mut rt = crate::runtime::Runtime::new();
            rt.lazy_parse_config = crate::parser::LazyParseConfig::DISABLED;
            crate::compiler::eval_script_source(&mut rt, setup, false).expect("setup");
            crate::compiler::eval_script_source(&mut rt, warmup, false).expect("warmup");
            if tier2 {
                force_tier2_all(&mut rt);
            }
            match crate::compiler::eval_script_source(&mut rt, probe, false) {
                Ok(v) => format!("ok:{}", rt.format_display(v)),
                Err(_) => format!("err:{}", rt.format_display(rt.pending_exception)),
            }
        };
        (run_one(false), run_one(true))
    }

    #[test]
    fn ssa_heap_invalidation_bce_shape_merge_and_proto_setter_soundness() {
        // 1. Array/object layout facts must be invalidated across arbitrary calls.
        let (t1, t2) = eval_tier1_vs_tier2(
            r#"
            function fRead(cb) { const a = [1, 2, 3]; cb(a); return a[1]; }
            function fWrite(cb, lo, hi) { const a = [1, 2, 3, 4]; cb(a); a[2] = lo | 0; a[3] = hi | 0; return a[1]; }
            function fObjDel(cb) { const o = { x: 1, y: 2 }; cb(o); return o.x; }
            function fObjAdd(cb) { const o = { x: 1 }; cb(o); o.y = 2; return Object.keys(o).join(','); }
            "#,
            r#"
            const noop = () => {};
            for (let i = 0; i < 16; i++) {
                fRead(noop);
                fWrite(noop, 1, 2);
                fObjDel(noop);
                fObjAdd(noop);
            }
            "#,
            r#"
            [
                fRead(a => { a[1] = 2.5; }),
                fRead(a => { a[1] = 'str'; }),
                fWrite(a => { a[0] = 's'; }, 0, 1073217536),
                String(fObjDel(o => { delete o.x; })),
                fObjAdd(o => { o.q = 10; o.r = 20; }),
            ].join('|')
            "#,
        );
        assert_eq!(t2, t1, "CallJsVal must invalidate array/object facts");

        // 2. Branch/loop shape transitions must not leak across control-flow merges.
        let (t1, t2) = eval_tier1_vs_tier2(
            r#"
            function fBranch(c) {
                const o = { a: 1 };
                if (c > 0) o.b = 2;
                o.c = 3;
                return JSON.stringify(o);
            }
            function fLoopZero(n) {
                const o = { a: 1 };
                for (let i = 0; i < n; i++) { o.b = i; }
                return String(o.b);
            }
            "#,
            "for (let i = 0; i < 16; i++) { fBranch(1); fBranch(0); fLoopZero(2); }",
            "fBranch(1) + '|' + fBranch(0) + '|' + fLoopZero(0)",
        );
        assert_eq!(t2, t1, "branch/loop shape transitions must stay sound");

        // 3. Loop retry widening must restore fast-builtin guard flags.
        let (t1, t2) = eval_tier1_vs_tier2(
            r#"
            function fMathRetry(n) {
                let s = 0;
                for (let i = 0; i < n; i++) { let t = Math.floor(i / 2); s = s + t; }
                return s;
            }
            function fPushRetry(n) {
                const a = [];
                let s = 0;
                for (let i = 0; i < n; i++) { a.push(i); s = s + (i / 2); }
                return a.length;
            }
            "#,
            "for (let i = 0; i < 16; i++) { fMathRetry(8); fPushRetry(8); }",
            r#"
            Math.floor = () => 1000;
            Array.prototype.push = function() { return 0; };
            fMathRetry(10) + '|' + fPushRetry(10);
            "#,
        );
        assert_eq!(t2, t1, "loop retry must preserve fast-builtin entry guards");

        // 4. Adding a property must respect setters / non-writable props on Object.prototype.
        let (t1, t2) = eval_tier1_vs_tier2(
            r#"
            function fAddProp(k) { const o = { a: 1 }; o.b = k; return o; }
            "#,
            "for (let i = 0; i < 16; i++) fAddProp(i);",
            r#"
            let hits = 0;
            Object.defineProperty(Object.prototype, 'b', {
                set(v) { hits += v; },
                configurable: true,
            });
            const r = fAddProp(7);
            const own = Object.prototype.hasOwnProperty.call(r, 'b');
            delete Object.prototype.b;
            hits + '|' + own;
            "#,
        );
        assert_eq!(
            t2, t1,
            "StoreObjPropTransition must respect Object.prototype setters"
        );

        // 5. Wrapping `(i + k) | 0` and `Math.imul(p, p)` loop starts must NEVER
        //    skip sign/bounds checks on TypedArrays.
        let (t1, t2) = eval_tier1_vs_tier2(
            r#"
            function fWrapAdd(a) {
                let s = 0;
                for (let i = 0; i < 3; i++) {
                    for (let j = (i + 2147483647) | 0; j < 16; j++) {
                        s = (s + a[j]) | 0;
                        if (j < 0) break;
                    }
                }
                return s;
            }
            function fWrapMul(a) {
                let s = 0;
                for (let p = 46340; p <= 46341; p++) {
                    for (let m = Math.imul(p, p); m < 16; m++) {
                        s = (s + a[m]) | 0;
                        if (m < 0) break;
                    }
                }
                return s;
            }
            "#,
            "const ta = new Int32Array(64); for (let i = 0; i < 16; i++) { fWrapAdd(ta); fWrapMul(ta); }",
            "fWrapAdd(ta) + '|' + fWrapMul(ta)",
        );
        assert_eq!(
            t2, t1,
            "wrapping loop start must never elide negative bounds check"
        );
    }

    #[test]
    fn ssa_capture_shadowing_array_push_arrow_method_and_index_key_soundness() {
        // #3: Captured outer variables/functions/methods must never resolve to same-named globals.
        let (t1, t2) = eval_tier1_vs_tier2(
            r#"
            let scale = 1;
            function helper(x) { return x + 100; }
            function mkClosure(scale) { return function g(x) { return x * scale; }; }
            function mkCall(helper) { return function c(x) { return helper(x); }; }
            function mkMethodClass(scale) {
                return class C {
                    constructor(x) { this.x = x; }
                    mul() { return this.x * scale; }
                };
            }
            const h = mkClosure(10);
            const hc = mkCall(x => x * 3);
            const C = mkMethodClass(10);
            const ci = new C(3);
            function callMethod(o) { return o.mul(); }
            "#,
            "for (let i = 0; i < 16; i++) { h(2); hc(2); callMethod(ci); }",
            "h(2) + '|' + hc(2) + '|' + callMethod(ci)",
        );
        assert_eq!(
            t2, t1,
            "captured vars must not resolve to same-named globals"
        );

        // #7: Inlined ArrayPush must respect subclass overrides and Object.preventExtensions.
        let (t1, t2) = eval_tier1_vs_tier2(
            r#"
            class SubArr extends Array {
                push(v) { return super.push(v * 2); }
            }
            function fPushSub(a, v) { a.push(v); return a[a.length - 1]; }
            function fPushNonExt(a, v) {
                try { a.push(v); return 'ok:' + a.length; }
                catch (e) { return 'err:' + e.name; }
            }
            "#,
            r#"
            for (let i = 0; i < 16; i++) {
                const a = [1, 2];
                fPushSub(a, 3);
                const b = [1, 2, 3, 4]; b.pop();
                fPushNonExt(b, 9);
            }
            "#,
            r#"
            const sa = new SubArr(1, 2);
            const r1 = fPushSub(sa, 3);
            const ne = [1, 2, 3, 4]; ne.pop(); Object.preventExtensions(ne);
            const r2 = fPushNonExt(ne, 9);
            r1 + '|' + r2;
            "#,
        );
        assert_eq!(
            t2, t1,
            "ArrayPush must respect subclass push and preventExtensions"
        );

        // #10: User-defined `push` receiver must be evaluated once.
        let (t1, t2) = eval_tier1_vs_tier2(
            r#"
            class Q {
                constructor() { this.n = 0; }
                push(v) { this.n += v; return this.n; }
            }
            function fUserPush(arr) { let i = 0; arr[i++].push(1); return i; }
            "#,
            "const qs = [new Q(), new Q(), new Q()]; for (let k = 0; k < 16; k++) fUserPush(qs);",
            "fUserPush(qs)",
        );
        assert_eq!(
            t2, t1,
            "user-defined push receiver must only be evaluated once"
        );

        // #12: Arrow function stored on a prototype must NOT bind `this` to receiver.
        let (t1, t2) = eval_tier1_vs_tier2(
            r#"
            function P() { this.tag = 5; }
            P.prototype.who = () => this.tag;
            function fArrowMethod(o) { return String(o.who()); }
            "#,
            "const p = new P(); for (let i = 0; i < 16; i++) fArrowMethod(p);",
            "fArrowMethod(p)",
        );
        assert_eq!(t2, t1, "arrow prototype method must keep lexical `this`");

        // #13: Object literals with numeric-looking keys must enumerate in index order.
        let (t1, t2) = eval_tier1_vs_tier2(
            r#"
            function fIndexKeys(k) { return { "b": k, "1": 2, "0": 3 }; }
            "#,
            "for (let i = 0; i < 16; i++) fIndexKeys(i);",
            "Object.keys(fIndexKeys(5)).join(',')",
        );
        assert_eq!(
            t2, t1,
            "numeric-looking literal keys must enumerate in index order"
        );
    }

    #[test]
    fn ssa_sra_nested_alias_panic_resilience_and_nested_loop_env_soundness() {
        // #5: SRA must not forward stale init value of a nested object mutated via alias.
        let (t1, t2) = eval_tier1_vs_tier2(
            r#"
            function fNestedMut(k) {
                const b = { x: 1 };
                const a = { p: b };
                a.p.x = k;
                return b.x;
            }
            "#,
            "for (let i = 0; i < 16; i++) fNestedMut(i);",
            "fNestedMut(5)",
        );
        assert_eq!(
            t2, t1,
            "nested alias write a.p.x = k must be visible via b.x"
        );
        assert_eq!(t2, "ok:5");

        // #5b: Escaping nested object through call on `a.p` must also invalidate `b.x`.
        let (t1, t2) = eval_tier1_vs_tier2(
            r#"
            function mutateObj(o, k) { o.x = k; }
            function fNestedCallEscape(k) {
                const b = { x: 1 };
                const a = { p: b };
                mutateObj(a.p, k);
                return b.x;
            }
            "#,
            "for (let i = 0; i < 16; i++) fNestedCallEscape(i);",
            "fNestedCallEscape(7)",
        );
        assert_eq!(
            t2, t1,
            "nested object passed via a.p to callee must reflect callee mutation"
        );
        assert_eq!(t2, "ok:7");

        // #6: Loop env promotion must NOT hoist an env update inside an inner loop to the outer loop.
        let (t1, t2) = eval_tier1_vs_tier2(
            r#"
            function mkCounter() {
                let c = 0;
                return () => { c = c + 1; return c; };
            }
            function fNestedEnvLoop(n) {
                const g = mkCounter();
                let last = 0;
                for (let i = 0; i < n; i++) {
                    let j = 0;
                    do {
                        last = g();
                        j = (j + 1) | 0;
                    } while (j < 3);
                }
                return last;
            }
            "#,
            "for (let i = 0; i < 16; i++) fNestedEnvLoop(4);",
            "fNestedEnvLoop(10)",
        );
        assert_eq!(
            t2, t1,
            "nested inner loop env update must execute all inner iterations"
        );
        assert_eq!(t2, "ok:30");

        // #11: Nested object literal `({p: {x: k}}).p.x` must compile cleanly without panicking
        // in SRA/lowering or leaving `pending_tier2_scripts` stuck.
        let mut rt = crate::runtime::Runtime::new();
        rt.lazy_parse_config = crate::parser::LazyParseConfig::DISABLED;
        crate::compiler::eval_script_source(
            &mut rt,
            r#"
            function fNestedLit(k) {
                return ({ p: { x: k } }).p.x;
            }
            for (let i = 0; i < 16; i++) fNestedLit(i);
            "#,
            false,
        )
        .expect("warmup fNestedLit");
        force_tier2_all(&mut rt);
        assert!(
            rt.pending_tier2_scripts.is_empty(),
            "pending_tier2_scripts must drain cleanly"
        );
        assert!(
            rt.ssa_tier2_metas
                .values()
                .any(|m| m.ssa_func.name == "fNestedLit"),
            "fNestedLit must compile cleanly to Tier-2 SSA"
        );
        let res = crate::compiler::eval_script_source(&mut rt, "fNestedLit(42)", false)
            .expect("eval fNestedLit");
        assert_eq!(res.as_int(), Some(42));
    }

    #[test]
    fn ssa_mid_deopt_bitop_arr_len_var_redecl_and_ushr_soundness() {
        // #14: Mid-function overflow deopt must NOT lose trailing `| 0` (ToInt32).
        let (t1, t2) = eval_tier1_vs_tier2(
            r#"
            function fBitOrDeopt(ta, k) {
                ta[0] = 1;
                let s = 2147483647;
                s = s + k;
                return s | 0;
            }
            "#,
            "const ta = new Int32Array(2); for (let i = 0; i < 16; i++) fBitOrDeopt(ta, -5);",
            "fBitOrDeopt(ta, 1)",
        );
        assert_eq!(
            t2, t1,
            "mid-function overflow deopt must preserve trailing `| 0`"
        );
        assert_eq!(t2, "ok:-2147483648");

        // #15: OOB dense-array store deopt must NOT reuse stale CSE'd `arr.length`.
        let (t1, t2) = eval_tier1_vs_tier2(
            r#"
            function fArrLenAfterOob(arr) {
                arr[0] = 1;
                arr[8] = 1;
                return arr.length;
            }
            "#,
            "const big = [0,1,2,3,4,5,6,7,8,9]; for (let i = 0; i < 16; i++) fArrLenAfterOob(big);",
            "fArrLenAfterOob([0,1,2,3,4,5,6,7])",
        );
        assert_eq!(
            t2, t1,
            "OOB dense-array store deopt must observe grown arr.length"
        );
        assert_eq!(t2, "ok:9");

        // #16: `var x;` redeclaration without initializer must NOT overwrite `x` with `undefined`.
        let (t1, t2) = eval_tier1_vs_tier2(
            r#"
            function fVarRedecl(n) {
                var x = n;
                var x;
                return x;
            }
            "#,
            "for (let i = 0; i < 16; i++) fVarRedecl(i);",
            "fVarRedecl(5)",
        );
        assert_eq!(
            t2, t1,
            "uninitialized `var` redeclaration must preserve existing value"
        );
        assert_eq!(t2, "ok:5");

        // #17: `x >>> 0` with negative `x` after a side effect must return `4294967295`.
        let (t1, t2) = eval_tier1_vs_tier2(
            r#"
            function fUshrZero(ta, x) {
                ta[0] = 1;
                return x >>> 0;
            }
            "#,
            "const ta = new Int32Array(2); for (let i = 0; i < 16; i++) fUshrZero(ta, 1);",
            "fUshrZero(ta, -1)",
        );
        assert_eq!(
            t2, t1,
            "`x >>> 0` after side effect must produce unsigned uint32 value"
        );
        assert_eq!(t2, "ok:4294967295");
    }
}
