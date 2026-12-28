//! JS-semantic SSA optimization passes:
//! 1. Dominator tree construction (`DomTree`).
//! 2. Forward type propagation, constant folding, CSE of header loads, and
//!    redundant guard/box elimination (`opt_forward_types_and_guards`).
//! 3. JS-alias-aware Loop-Invariant Code Motion (`opt_licm`).
//! 4. Counted-loop TypedArray & dense Array Bounds-Check Elimination (`opt_bce`).
//! 5. Dead code elimination (`opt_dce`) and exact deopt liveness (`compute_deopt_liveness`).

use crate::feedback::deopt_reason;
use crate::fxhash::{FxHashMap as HashMap, FxHashSet as HashSet};
use crate::gc::TypedArrayKind;
use crate::jit_ssa::ir::{
    AliasClass, BlockId, CmpOp, DeoptId, SsaFunc, SsaInst, SsaOp, SsaTerm, SsaType, ValId,
};
use crate::value::ShapeId;

/// Computes reachable basic blocks in Reverse Post-Order (RPO) from `BlockId(0)`,
/// guaranteeing every dominator is visited before every block it dominates.
pub fn compute_rpo(func: &SsaFunc) -> Vec<BlockId> {
    let n = func.blocks.len();
    let mut visited = vec![false; n];
    let mut postorder = Vec::with_capacity(n);
    fn dfs(bb: BlockId, func: &SsaFunc, visited: &mut [bool], postorder: &mut Vec<BlockId>) {
        let idx = bb.0 as usize;
        if visited[idx] {
            return;
        }
        visited[idx] = true;
        for succ in func.blocks[idx].term.successors() {
            dfs(succ, func, visited, postorder);
        }
        postorder.push(bb);
    }
    dfs(BlockId(0), func, &mut visited, &mut postorder);
    postorder.reverse();
    postorder
}

/// Dominator tree over [`SsaFunc::blocks`] computed via Cooper-Harvey-Kennedy
/// iterative dataflow.
pub struct DomTree {
    pub idom: Vec<Option<BlockId>>,
    pub preds: Vec<Vec<BlockId>>,
}

impl DomTree {
    pub fn compute(func: &SsaFunc) -> Self {
        let n = func.blocks.len();
        let mut preds = vec![Vec::new(); n];
        for b in &func.blocks {
            for succ in b.term.successors() {
                preds[succ.0 as usize].push(b.id);
            }
        }
        let rpo = compute_rpo(func);

        let mut rpo_idx = vec![usize::MAX; n];
        for (i, &bb) in rpo.iter().enumerate() {
            rpo_idx[bb.0 as usize] = i;
        }

        let mut idom: Vec<Option<BlockId>> = vec![None; n];
        idom[0] = Some(BlockId(0));

        let intersect = |mut b1: BlockId, mut b2: BlockId, idom: &[Option<BlockId>]| -> BlockId {
            while b1 != b2 {
                while rpo_idx[b1.0 as usize] > rpo_idx[b2.0 as usize] {
                    b1 = idom[b1.0 as usize].unwrap_or(BlockId(0));
                }
                while rpo_idx[b2.0 as usize] > rpo_idx[b1.0 as usize] {
                    b2 = idom[b2.0 as usize].unwrap_or(BlockId(0));
                }
            }
            b1
        };

        let mut changed = true;
        while changed {
            changed = false;
            for &bb in rpo.iter().skip(1) {
                let mut new_idom: Option<BlockId> = None;
                for &p in &preds[bb.0 as usize] {
                    if idom[p.0 as usize].is_some() {
                        new_idom = Some(match new_idom {
                            None => p,
                            Some(cur) => intersect(p, cur, &idom),
                        });
                    }
                }
                if new_idom != idom[bb.0 as usize] {
                    idom[bb.0 as usize] = new_idom;
                    changed = true;
                }
            }
        }

        Self { idom, preds }
    }

    /// Returns `true` iff `a` dominates `b`.
    pub fn dominates(&self, a: BlockId, mut b: BlockId) -> bool {
        loop {
            if b == a {
                return true;
            }
            let Some(parent) = self.idom[b.0 as usize] else {
                return false;
            };
            if parent == b {
                return false;
            }
            b = parent;
        }
    }
}

/// Runs forward type propagation, constant folding, redundant guard/box
/// elimination, JS-alias-aware LICM, counted-loop BCE, DCE, and deopt liveness
/// analysis on `func`.
///
/// Returns `false` (requesting fallback to baseline Cranelift) if any
/// speculative call/intrinsic guard (`GuardGlobalCallee`, `GuardCallee`,
/// `GuardFastMathValid`) remains post-effect, since mid-function continuation
/// cannot re-dispatch an already-inlined body or intrinsic after a heap effect.
pub fn optimize_ssa_func(func: &mut SsaFunc) -> bool {
    let mut unswitches = 0usize;
    for _ in 0..5 {
        let before_insts = func.inst_count();
        let before_params: usize = func.blocks.iter().map(|b| b.params.len()).sum();
        let before_blocks = func.blocks.len();
        opt_forward_types_and_guards(func);
        opt_licm(func);
        opt_bce(func);
        crate::jit_ssa::sra::opt_sra(func);
        let mut changed = false;
        if unswitches < 2 && crate::jit_ssa::sra::opt_unswitch(func) {
            unswitches += 1;
            changed = true;
        }
        if crate::jit_ssa::sra::opt_promote_loop_env(func) {
            changed = true;
        }
        opt_dce(func);
        let after_insts = func.inst_count();
        let after_params: usize = func.blocks.iter().map(|b| b.params.len()).sum();
        let after_blocks = func.blocks.len();
        if !changed
            && after_insts == before_insts
            && after_params == before_params
            && after_blocks == before_blocks
        {
            break;
        }
    }
    compute_deopt_liveness(func);

    // Reject if any speculative callee/intrinsic guard sits post-effect.
    for b in &func.blocks {
        for inst in &b.insts {
            if let SsaOp::GuardGlobalCallee { deopt, .. }
            | SsaOp::GuardCallee { deopt, .. }
            | SsaOp::GuardFastMathValid { deopt }
            | SsaOp::GuardFastArrayValid { deopt }
            | SsaOp::GuardProtoEpoch { deopt, .. }
            | SsaOp::GuardPolyProto { deopt, .. } = inst.op
                && let Some(snap) = func.deopts.get(deopt.0 as usize)
                && !snap.is_pure_prefix
            {
                return false;
            }
        }
    }
    true
}

#[derive(Clone, Copy, PartialEq, Eq, Hash)]
enum GuardKey {
    Int32(ValId),
    Number(ValId),
    Shape(ValId, ShapeId),
    TypedArray(ValId, TypedArrayKind),
    DenseArray(ValId, u8),
    TaPtr(ValId),
    TaLen(ValId),
    ArrPtr(ValId),
    ArrLen(ValId),
    ObjProp(ValId, ShapeId, u16),
    EnvSlot(ValId, u16),
    FastMath,
    FastTa,
    FastArray,
    ProtoEpoch(u32),
    PolyProto(ValId, u32),
    GlobalCallee(u32, u32, u16, u32),
}

impl GuardKey {
    const fn is_heap_dependent(self) -> bool {
        !matches!(self, Self::Int32(_) | Self::Number(_))
    }
}

/// Forward pass eliminating redundant `Guard*(Box*(x))`, deduplicating
/// dominating guards, folding constant `i32`/`f64` ops, and rewriting uses.
pub fn opt_forward_types_and_guards(func: &mut SsaFunc) {
    let dom = DomTree::compute(func);
    let mut func_has_heap_any_write = false;
    let mut func_has_obj_shape_write = false;
    let mut func_has_arr_mut_write = false;
    let mut func_has_bounds_check = false;
    let mut written_obj_props: HashSet<(ShapeId, u16)> = HashSet::default();
    for b in &func.blocks {
        for i in &b.insts {
            if matches!(i.op, SsaOp::BoundsCheck { .. }) {
                func_has_bounds_check = true;
            }
            match i.op.write_alias() {
                AliasClass::HeapAny => func_has_heap_any_write = true,
                AliasClass::ObjShape => func_has_obj_shape_write = true,
                AliasClass::ArrayMut => func_has_arr_mut_write = true,
                AliasClass::ObjProp { shape, slot } => {
                    written_obj_props.insert((shape, slot));
                }
                _ => {}
            }
        }
    }

    // Track defining op per ValId for box/unbox cancellation & constant folding.
    let mut defs: HashMap<ValId, (BlockId, SsaOp)> = HashMap::default();
    let mut replacements: HashMap<ValId, ValId> = HashMap::default();
    let mut seen_guards: HashMap<GuardKey, (BlockId, ValId)> = HashMap::default();

    let resolve = |mut v: ValId, reps: &HashMap<ValId, ValId>| -> ValId {
        while let Some(&r) = reps.get(&v) {
            if r == v {
                break;
            }
            v = r;
        }
        v
    };

    let rpo = compute_rpo(func);
    for bb in rpo {
        let bb_idx = bb.0 as usize;
        let mut new_insts: Vec<SsaInst> = Vec::with_capacity(func.blocks[bb_idx].insts.len());

        // Restrict heap-dependent deduplication across blocks when writes exist.
        if func_has_heap_any_write {
            seen_guards.retain(|k, _| !k.is_heap_dependent());
        } else {
            if func_has_obj_shape_write {
                seen_guards.retain(|k, _| {
                    !matches!(
                        k,
                        GuardKey::Shape(..) | GuardKey::ObjProp(..) | GuardKey::GlobalCallee(..)
                    )
                });
            }
            if func_has_arr_mut_write {
                seen_guards.retain(|k, _| !matches!(k, GuardKey::ArrPtr(_) | GuardKey::ArrLen(_)));
            }
            if !written_obj_props.is_empty() {
                seen_guards.retain(|k, _| {
                    !matches!(k, GuardKey::ObjProp(_, s, sl) if written_obj_props.contains(&(*s, *sl)))
                });
            }
        }

        let insts = std::mem::take(&mut func.blocks[bb_idx].insts);
        for mut inst in insts {
            inst.op.map_operands(|v| resolve(v, &replacements));

            // 1. Eliminate `Guard*(Box*(x))` round-trips (critical after speculative inlining!).
            match &inst.op {
                SsaOp::GuardInt32 { val, .. } => {
                    if let Some((_, SsaOp::BoxI32(inner))) = defs.get(val) {
                        let inner = resolve(*inner, &replacements);
                        replacements.insert(inst.id, inner);
                        continue;
                    }
                }
                SsaOp::GuardNumber { val, .. } => {
                    if let Some((_, SsaOp::BoxF64(inner))) = defs.get(val) {
                        let inner = resolve(*inner, &replacements);
                        replacements.insert(inst.id, inner);
                        continue;
                    }
                    if let Some((_, SsaOp::BoxI32(inner))) = defs.get(val) {
                        let inner = resolve(*inner, &replacements);
                        inst.op = SsaOp::I32ToF64(inner);
                    }
                }
                SsaOp::GuardShape { obj, shape, .. } => {
                    if !func_has_obj_shape_write
                        && !func_has_heap_any_write
                        && let Some((_, SsaOp::BoxObj(inner))) = defs.get(obj)
                        && let Some((_, SsaOp::AllocObj { shape: alloc_s, .. })) = defs.get(inner)
                        && alloc_s == shape
                    {
                        let inner = resolve(*inner, &replacements);
                        replacements.insert(inst.id, inner);
                        continue;
                    }
                }
                SsaOp::GuardDenseArray { obj, elem_kind, .. } => {
                    if !func_has_heap_any_write
                        && let Some((_, SsaOp::BoxObj(inner))) = defs.get(obj)
                        && let Some((_, SsaOp::AllocArr { elem_kind: ak, .. })) = defs.get(inner)
                        && ak == elem_kind
                    {
                        let inner = resolve(*inner, &replacements);
                        replacements.insert(inst.id, inner);
                        continue;
                    }
                }
                SsaOp::F64ToI32Trunc(val) => {
                    if let Some((_, SsaOp::I32ToF64(inner))) = defs.get(val) {
                        let inner = resolve(*inner, &replacements);
                        replacements.insert(inst.id, inner);
                        continue;
                    }
                }
                SsaOp::GuardGeZeroI32 { val, .. } => {
                    if let Some((_, SsaOp::ConstI32(c))) = defs.get(val)
                        && *c >= 0
                    {
                        continue;
                    }
                    if let Some((_, SsaOp::I32Ushr(_, sh))) = defs.get(val)
                        && let Some((_, SsaOp::ConstI32(s))) = defs.get(sh)
                        && (*s & 31) != 0
                    {
                        continue;
                    }
                }
                _ => {}
            }

            // 2. Deduplicate dominating identical guards and forward intra-block `ObjProp` loads.
            let guard_key = match inst.op {
                SsaOp::GuardInt32 { val, .. } => Some(GuardKey::Int32(val)),
                SsaOp::GuardNumber { val, .. } => Some(GuardKey::Number(val)),
                SsaOp::GuardShape { obj, shape, .. } => Some(GuardKey::Shape(obj, shape)),
                SsaOp::GuardTypedArray { obj, kind, .. } => Some(GuardKey::TypedArray(obj, kind)),
                SsaOp::GuardDenseArray { obj, elem_kind, .. } => {
                    Some(GuardKey::DenseArray(obj, elem_kind))
                }
                SsaOp::LoadTaPtr { ta_ref } => Some(GuardKey::TaPtr(ta_ref)),
                SsaOp::LoadTaLen { ta_ref } => Some(GuardKey::TaLen(ta_ref)),
                SsaOp::LoadArrPtr { arr_ref } => Some(GuardKey::ArrPtr(arr_ref)),
                SsaOp::LoadArrLen { arr_ref } => Some(GuardKey::ArrLen(arr_ref)),
                SsaOp::LoadObjProp {
                    obj_ref,
                    shape,
                    slot,
                    ..
                } => Some(GuardKey::ObjProp(obj_ref, shape, slot)),
                SsaOp::LoadEnvSlot { env_ref, slot, .. } => Some(GuardKey::EnvSlot(env_ref, slot)),
                SsaOp::GuardFastMathValid { .. } => Some(GuardKey::FastMath),
                SsaOp::GuardFastTaValid { .. } => Some(GuardKey::FastTa),
                SsaOp::GuardFastArrayValid { .. } => Some(GuardKey::FastArray),
                SsaOp::GuardProtoEpoch { proto_epoch, .. } => {
                    Some(GuardKey::ProtoEpoch(proto_epoch))
                }
                SsaOp::GuardPolyProto { obj, proto_ref, .. } => {
                    Some(GuardKey::PolyProto(obj, proto_ref))
                }
                SsaOp::GuardGlobalCallee {
                    global_obj_ref,
                    proto_epoch,
                    slot,
                    expected_table_slot,
                    ..
                } => Some(GuardKey::GlobalCallee(
                    global_obj_ref,
                    proto_epoch,
                    slot,
                    expected_table_slot,
                )),
                _ => None,
            };
            if let Some(gk) = guard_key {
                let block_only = match gk {
                    GuardKey::ObjProp(_, s, sl) => {
                        func_has_heap_any_write
                            || func_has_obj_shape_write
                            || written_obj_props.contains(&(s, sl))
                    }
                    GuardKey::EnvSlot(_, _) => true,
                    GuardKey::ArrPtr(_) | GuardKey::ArrLen(_) => {
                        func_has_heap_any_write || func_has_arr_mut_write || func_has_bounds_check
                    }
                    GuardKey::Shape(..) | GuardKey::PolyProto(..) => {
                        func_has_heap_any_write || func_has_obj_shape_write
                    }
                    _ => gk.is_heap_dependent() && func_has_heap_any_write,
                };
                let can_dedup = seen_guards.get(&gk).is_some_and(|&(def_bb, _)| {
                    if block_only {
                        def_bb == bb
                    } else {
                        dom.dominates(def_bb, bb)
                    }
                });
                if can_dedup {
                    let (_, def_val) = seen_guards[&gk];
                    replacements.insert(inst.id, def_val);
                    continue;
                }
                seen_guards.insert(gk, (bb, inst.id));
            }
            match &inst.op {
                SsaOp::StoreObjProp {
                    obj_ref,
                    shape,
                    slot,
                    val,
                    ..
                } => {
                    let (or, s, sl, v) = (*obj_ref, *shape, *slot, *val);
                    seen_guards.retain(|k, _| {
                        !matches!(k, GuardKey::GlobalCallee(..))
                            && !matches!(k, GuardKey::ObjProp(_, ks, ksl) if *ks == s && *ksl == sl)
                    });
                    // Store-to-load forwarding for immediate reloads of the same object & slot.
                    seen_guards.insert(GuardKey::ObjProp(or, s, sl), (bb, v));
                }
                SsaOp::StoreEnvSlot {
                    env_ref, slot, val, ..
                } => {
                    let (er, sl, v) = (*env_ref, *slot, *val);
                    seen_guards
                        .retain(|k, _| !matches!(k, GuardKey::EnvSlot(_, ksl) if *ksl == sl));
                    seen_guards.insert(GuardKey::EnvSlot(er, sl), (bb, v));
                }
                SsaOp::StoreObjPropTransition { .. } => {
                    seen_guards.retain(|k, _| {
                        !matches!(
                            k,
                            GuardKey::Shape(..)
                                | GuardKey::ObjProp(..)
                                | GuardKey::GlobalCallee(..)
                        )
                    });
                }
                SsaOp::ArrayPush { .. } | SsaOp::BoundsCheck { .. } => {
                    seen_guards
                        .retain(|k, _| !matches!(k, GuardKey::ArrPtr(_) | GuardKey::ArrLen(_)));
                }
                _ if inst.op.write_alias() == AliasClass::HeapAny => {
                    seen_guards.retain(|k, _| !k.is_heap_dependent());
                }
                _ => {}
            }

            // 3. Constant folding for unboxed i32 and f64 operations.
            if let Some(folded) = try_fold_const(&inst.op, &defs) {
                inst.op = folded;
            }

            // 4. Algebraic identities (`x | 0` -> `x`, `x + 0` -> `x` on i32)
            //    ONLY when `x` is guaranteed to be a JS signed 32-bit int even
            //    under mid-function deopt replay (never fold across `I32AddChecked`
            //    or `GuardInt32`, where deopt replay may hold an f64 or string).
            match inst.op {
                SsaOp::I32BitOr(a, b) | SsaOp::I32BitXor(a, b) | SsaOp::I32Add(a, b) => {
                    if matches!(defs.get(&b), Some((_, SsaOp::ConstI32(0))))
                        && is_guaranteed_js_int32(defs.get(&a).map(|(_, op)| op))
                    {
                        replacements.insert(inst.id, a);
                        continue;
                    }
                    if matches!(defs.get(&a), Some((_, SsaOp::ConstI32(0))))
                        && is_guaranteed_js_int32(defs.get(&b).map(|(_, op)| op))
                    {
                        replacements.insert(inst.id, b);
                        continue;
                    }
                }
                SsaOp::I32AddChecked { lhs, rhs, .. } => {
                    if matches!(defs.get(&rhs), Some((_, SsaOp::ConstI32(0))))
                        && is_guaranteed_js_int32(defs.get(&lhs).map(|(_, op)| op))
                    {
                        replacements.insert(inst.id, lhs);
                        continue;
                    }
                    if matches!(defs.get(&lhs), Some((_, SsaOp::ConstI32(0))))
                        && is_guaranteed_js_int32(defs.get(&rhs).map(|(_, op)| op))
                    {
                        replacements.insert(inst.id, rhs);
                        continue;
                    }
                }
                _ => {}
            }

            defs.insert(inst.id, (bb, inst.op.clone()));
            new_insts.push(inst);
        }

        func.blocks[bb_idx].insts = new_insts;
        func.blocks[bb_idx]
            .term
            .map_operands(|v| resolve(v, &replacements));
    }

    // Rewrite deopt snapshot locals so they never reference elided values.
    for d in &mut func.deopts {
        for (_, v) in &mut d.locals {
            *v = resolve(*v, &replacements);
        }
    }

    // Eliminate trivial block params (all incoming edges pass identical ValId).
    eliminate_trivial_block_params(func);
}

/// True iff `op` always produces an exact JS signed 32-bit integer even when
/// replayed under general-JS semantics in mid-function deopt (`deopt.rs`).
fn is_guaranteed_js_int32(op: Option<&SsaOp>) -> bool {
    matches!(
        op,
        Some(
            SsaOp::ConstI32(_)
                | SsaOp::I32Add(_, _)
                | SsaOp::I32Sub(_, _)
                | SsaOp::I32Mul(_, _)
                | SsaOp::I32BitAnd(_, _)
                | SsaOp::I32BitOr(_, _)
                | SsaOp::I32BitXor(_, _)
                | SsaOp::I32Shl(_, _)
                | SsaOp::I32Shr(_, _)
                | SsaOp::I32BitNot(_)
                | SsaOp::F64ToI32Trunc(_)
                | SsaOp::LoadTaElem {
                    kind: TypedArrayKind::Int8
                        | TypedArrayKind::Uint8
                        | TypedArrayKind::Uint8Clamped
                        | TypedArrayKind::Int16
                        | TypedArrayKind::Uint16
                        | TypedArrayKind::Int32,
                    ..
                }
        )
    )
}

fn try_fold_const(op: &SsaOp, defs: &HashMap<ValId, (BlockId, SsaOp)>) -> Option<SsaOp> {
    let get_i32 = |v: ValId| match defs.get(&v) {
        Some((_, SsaOp::ConstI32(c))) => Some(*c),
        _ => None,
    };
    let get_f64 = |v: ValId| match defs.get(&v) {
        Some((_, SsaOp::ConstF64(b))) => Some(f64::from_bits(*b)),
        _ => None,
    };
    match *op {
        SsaOp::I32Add(a, b) | SsaOp::I32AddNoOvf(a, b) => {
            Some(SsaOp::ConstI32(get_i32(a)?.wrapping_add(get_i32(b)?)))
        }
        SsaOp::I32Sub(a, b) => Some(SsaOp::ConstI32(get_i32(a)?.wrapping_sub(get_i32(b)?))),
        SsaOp::I32Mul(a, b) => Some(SsaOp::ConstI32(get_i32(a)?.wrapping_mul(get_i32(b)?))),
        SsaOp::I32AddChecked { lhs, rhs, .. } => {
            Some(SsaOp::ConstI32(get_i32(lhs)?.checked_add(get_i32(rhs)?)?))
        }
        SsaOp::I32SubChecked { lhs, rhs, .. } => {
            Some(SsaOp::ConstI32(get_i32(lhs)?.checked_sub(get_i32(rhs)?)?))
        }
        SsaOp::I32MulChecked { lhs, rhs, .. } => {
            let a = get_i32(lhs)?;
            let b = get_i32(rhs)?;
            let prod = a.checked_mul(b)?;
            // Preserve IEEE-754 `-0.0` when `prod == 0` and either operand is negative.
            if prod == 0 && (a < 0 || b < 0) {
                return None;
            }
            Some(SsaOp::ConstI32(prod))
        }
        SsaOp::I32BitAnd(a, b) => Some(SsaOp::ConstI32(get_i32(a)? & get_i32(b)?)),
        SsaOp::I32BitOr(a, b) => Some(SsaOp::ConstI32(get_i32(a)? | get_i32(b)?)),
        SsaOp::I32BitXor(a, b) => Some(SsaOp::ConstI32(get_i32(a)? ^ get_i32(b)?)),
        SsaOp::I32Shl(a, b) => Some(SsaOp::ConstI32(
            get_i32(a)?.wrapping_shl(get_i32(b)? as u32),
        )),
        SsaOp::I32Shr(a, b) => Some(SsaOp::ConstI32(
            get_i32(a)?.wrapping_shr(get_i32(b)? as u32),
        )),
        SsaOp::I32Ushr(a, b) => {
            let r = (get_i32(a)? as u32).wrapping_shr(get_i32(b)? as u32);
            (r <= i32::MAX as u32).then_some(SsaOp::ConstI32(r as i32))
        }
        SsaOp::I32ToF64(a) => Some(SsaOp::ConstF64(f64::from(get_i32(a)?).to_bits())),
        SsaOp::U32ToF64(a) => Some(SsaOp::ConstF64(f64::from(get_i32(a)? as u32).to_bits())),
        SsaOp::F64ToI32Trunc(a) => {
            let n = get_f64(a)?;
            let i = if !n.is_finite() || n == 0.0 {
                0i32
            } else {
                n.trunc().rem_euclid(4_294_967_296.0) as u32 as i32
            };
            Some(SsaOp::ConstI32(i))
        }
        SsaOp::F64Add(a, b) => Some(SsaOp::ConstF64((get_f64(a)? + get_f64(b)?).to_bits())),
        SsaOp::F64Sub(a, b) => Some(SsaOp::ConstF64((get_f64(a)? - get_f64(b)?).to_bits())),
        SsaOp::F64Mul(a, b) => Some(SsaOp::ConstF64((get_f64(a)? * get_f64(b)?).to_bits())),
        SsaOp::F64Div(a, b) => Some(SsaOp::ConstF64((get_f64(a)? / get_f64(b)?).to_bits())),
        SsaOp::I32Cmp { cc, lhs, rhs } => {
            let (x, y) = (get_i32(lhs)?, get_i32(rhs)?);
            let res = match cc {
                CmpOp::Eq | CmpOp::StrictEq => x == y,
                CmpOp::Ne | CmpOp::StrictNe => x != y,
                CmpOp::Lt => x < y,
                CmpOp::Le => x <= y,
                CmpOp::Gt => x > y,
                CmpOp::Ge => x >= y,
            };
            Some(SsaOp::ConstBool(res))
        }
        SsaOp::F64Cmp { cc, lhs, rhs } => {
            let (x, y) = (get_f64(lhs)?, get_f64(rhs)?);
            let res = match cc {
                CmpOp::Eq | CmpOp::StrictEq => x == y,
                CmpOp::Ne | CmpOp::StrictNe => x != y,
                CmpOp::Lt => x < y,
                CmpOp::Le => x <= y,
                CmpOp::Gt => x > y,
                CmpOp::Ge => x >= y,
            };
            Some(SsaOp::ConstBool(res))
        }
        SsaOp::F64IsTruthy(a) => {
            let x = get_f64(a)?;
            Some(SsaOp::ConstBool(!x.is_nan() && x != 0.0))
        }
        _ => None,
    }
}

/// Replaces any block parameter whose non-self incoming arguments are all the
/// same [`ValId`] (e.g. a single-return inlined function's return value!).
fn eliminate_trivial_block_params(func: &mut SsaFunc) {
    let mut incoming: Vec<Vec<Vec<ValId>>> = func
        .blocks
        .iter()
        .map(|b| vec![Vec::new(); b.params.len()])
        .collect();

    for b in &func.blocks {
        match &b.term {
            SsaTerm::Jump { target, args } => {
                for (i, &a) in args.iter().enumerate() {
                    if let Some(slot) = incoming[target.0 as usize].get_mut(i) {
                        slot.push(a);
                    }
                }
            }
            SsaTerm::Branch {
                then_bb,
                then_args,
                else_bb,
                else_args,
                ..
            } => {
                for (i, &a) in then_args.iter().enumerate() {
                    if let Some(slot) = incoming[then_bb.0 as usize].get_mut(i) {
                        slot.push(a);
                    }
                }
                for (i, &a) in else_args.iter().enumerate() {
                    if let Some(slot) = incoming[else_bb.0 as usize].get_mut(i) {
                        slot.push(a);
                    }
                }
            }
            SsaTerm::Return(_) | SsaTerm::Deopt(_) => {}
        }
    }

    let mut reps: HashMap<ValId, ValId> = HashMap::default();
    let mut removed_indices: Vec<HashSet<usize>> = vec![HashSet::default(); func.blocks.len()];
    for (bb_idx, b) in func.blocks.iter().enumerate() {
        for (p_idx, &(pid, _)) in b.params.iter().enumerate() {
            let mut unique: Option<ValId> = None;
            let mut trivial = true;
            for &arg in &incoming[bb_idx][p_idx] {
                if arg == pid {
                    continue;
                }
                match unique {
                    None => unique = Some(arg),
                    Some(u) if u == arg => {}
                    Some(_) => {
                        trivial = false;
                        break;
                    }
                }
            }
            if trivial && let Some(u) = unique {
                reps.insert(pid, u);
                removed_indices[bb_idx].insert(p_idx);
            }
        }
    }

    if reps.is_empty() {
        return;
    }

    let resolve = |mut v: ValId| -> ValId {
        while let Some(&r) = reps.get(&v) {
            if r == v {
                break;
            }
            v = r;
        }
        v
    };

    for (bb_idx, b) in func.blocks.iter_mut().enumerate() {
        let rm = &removed_indices[bb_idx];
        if !rm.is_empty() {
            let mut idx = 0usize;
            b.params.retain(|_| {
                let keep = !rm.contains(&idx);
                idx += 1;
                keep
            });
        }
        for inst in &mut b.insts {
            inst.op.map_operands(&resolve);
        }
        b.term.map_operands(&resolve);
        match &mut b.term {
            SsaTerm::Jump { target, args } => {
                let trm = &removed_indices[target.0 as usize];
                if !trm.is_empty() {
                    let mut idx = 0usize;
                    args.retain(|_| {
                        let keep = !trm.contains(&idx);
                        idx += 1;
                        keep
                    });
                }
            }
            SsaTerm::Branch {
                then_bb,
                then_args,
                else_bb,
                else_args,
                ..
            } => {
                let trm = &removed_indices[then_bb.0 as usize];
                if !trm.is_empty() {
                    let mut idx = 0usize;
                    then_args.retain(|_| {
                        let keep = !trm.contains(&idx);
                        idx += 1;
                        keep
                    });
                }
                let erm = &removed_indices[else_bb.0 as usize];
                if !erm.is_empty() {
                    let mut idx = 0usize;
                    else_args.retain(|_| {
                        let keep = !erm.contains(&idx);
                        idx += 1;
                        keep
                    });
                }
            }
            SsaTerm::Return(_) | SsaTerm::Deopt(_) => {}
        }
    }

    for d in &mut func.deopts {
        for (_, v) in &mut d.locals {
            *v = resolve(*v);
        }
    }
}

/// Removes dead pure SSA instructions not reachable from any effectful
/// instruction, terminator, or active deopt snapshot.
pub fn opt_dce(func: &mut SsaFunc) {
    let mut live_vals: HashSet<ValId> = HashSet::default();
    let mut live_deopts: HashSet<u32> = HashSet::default();

    // Seed worklist from terminators and effectful/guard instructions.
    let mut worklist: Vec<ValId> = Vec::new();
    let mark_val = |v: ValId, live: &mut HashSet<ValId>, wl: &mut Vec<ValId>| {
        if live.insert(v) {
            wl.push(v);
        }
    };

    for b in &func.blocks {
        b.term
            .visit_operands(|v| mark_val(v, &mut live_vals, &mut worklist));
        if let SsaTerm::Deopt(d) = b.term {
            live_deopts.insert(d.0);
        }
        for inst in &b.insts {
            if inst.op.is_guard_or_effect() {
                mark_val(inst.id, &mut live_vals, &mut worklist);
                if let Some(d) = inst_deopt_id(&inst.op) {
                    live_deopts.insert(d.0);
                }
            }
        }
    }
    for d in &func.deopts {
        if live_deopts.contains(&d.id.0) {
            for &(_, v) in &d.locals {
                mark_val(v, &mut live_vals, &mut worklist);
            }
        }
    }

    let mut def_map: HashMap<ValId, &SsaOp> = HashMap::default();
    for b in &func.blocks {
        for inst in &b.insts {
            def_map.insert(inst.id, &inst.op);
        }
    }

    while let Some(v) = worklist.pop() {
        if let Some(op) = def_map.get(&v) {
            op.visit_operands(|opnd| mark_val(opnd, &mut live_vals, &mut worklist));
        }
    }

    for b in &mut func.blocks {
        b.insts
            .retain(|inst| inst.op.is_guard_or_effect() || live_vals.contains(&inst.id));
    }
}

pub(crate) fn inst_deopt_id(op: &SsaOp) -> Option<crate::jit_ssa::ir::DeoptId> {
    match *op {
        SsaOp::GuardInt32 { deopt, .. }
        | SsaOp::GuardNumber { deopt, .. }
        | SsaOp::GuardShape { deopt, .. }
        | SsaOp::GuardTypedArray { deopt, .. }
        | SsaOp::GuardDenseArray { deopt, .. }
        | SsaOp::GuardCallee { deopt, .. }
        | SsaOp::GuardGlobalCallee { deopt, .. }
        | SsaOp::GuardThisObject { deopt, .. }
        | SsaOp::GuardGeZeroI32 { deopt, .. }
        | SsaOp::GuardLoopBound { deopt, .. }
        | SsaOp::GuardFastMathValid { deopt }
        | SsaOp::GuardFastTaValid { deopt }
        | SsaOp::GuardFastArrayValid { deopt }
        | SsaOp::GuardProtoEpoch { deopt, .. }
        | SsaOp::GuardPolyProto { deopt, .. }
        | SsaOp::LoadPolyOwnProp { deopt, .. }
        | SsaOp::GuardNotHole { deopt, .. }
        | SsaOp::I32AddChecked { deopt, .. }
        | SsaOp::I32SubChecked { deopt, .. }
        | SsaOp::I32MulChecked { deopt, .. }
        | SsaOp::BoundsCheck { deopt, .. }
        | SsaOp::LoadGlobalSlot { deopt, .. }
        | SsaOp::LoadGlobalLex { deopt, .. }
        | SsaOp::LoadEnvSlot { deopt, .. }
        | SsaOp::StoreEnvSlot { deopt, .. }
        | SsaOp::StoreObjPropTransition { deopt, .. }
        | SsaOp::ArrayPush { deopt, .. } => Some(deopt),
        _ => None,
    }
}

/// Discovered natural loop `(preheader, header, backedge_tails, body_blocks)`.
pub(crate) struct NaturalLoop {
    pub(crate) preheader: BlockId,
    pub(crate) header: BlockId,
    pub(crate) tails: Vec<BlockId>,
    pub(crate) blocks: HashSet<BlockId>,
}

pub(crate) fn find_natural_loops(func: &SsaFunc, dom: &DomTree) -> Vec<NaturalLoop> {
    let mut by_header: HashMap<BlockId, Vec<BlockId>> = HashMap::default();
    for b in &func.blocks {
        for succ in b.term.successors() {
            if dom.dominates(succ, b.id) {
                by_header.entry(succ).or_default().push(b.id);
            }
        }
    }
    let mut loops = Vec::new();
    let mut headers: Vec<BlockId> = by_header.keys().copied().collect();
    headers.sort();
    for header in headers {
        let tails = by_header[&header].clone();
        let mut blocks: HashSet<BlockId> = HashSet::default();
        blocks.insert(header);
        let mut wl = tails.clone();
        while let Some(bb) = wl.pop() {
            if blocks.insert(bb) {
                for &pred in &dom.preds[bb.0 as usize] {
                    if !blocks.contains(&pred) {
                        wl.push(pred);
                    }
                }
            }
        }
        // Require a unique preheader outside the loop ending in an unconditional Jump to header.
        let outside_preds: Vec<BlockId> = dom.preds[header.0 as usize]
            .iter()
            .copied()
            .filter(|p| !blocks.contains(p))
            .collect();
        if outside_preds.len() == 1 {
            let preheader = outside_preds[0];
            if matches!(
                func.blocks[preheader.0 as usize].term,
                SsaTerm::Jump { target, .. } if target == header
            ) {
                loops.push(NaturalLoop {
                    preheader,
                    header,
                    tails,
                    blocks,
                });
            }
        }
    }
    loops
}

/// JS-alias-aware Loop-Invariant Code Motion: hoists invariant pure ops,
/// guards, `LoadTaPtr`/`LoadTaLen`/`LoadArrPtr`/`LoadArrLen`, and `LoadObjProp`
/// whose `read_alias()` does not alias any write inside the loop into the loop
/// preheader.
pub fn opt_licm(func: &mut SsaFunc) {
    let dom = DomTree::compute(func);
    let mut loops = find_natural_loops(func, &dom);
    // Process innermost loops first so invariants hoist cleanly across nested loops.
    loops.sort_by_key(|lp| (lp.blocks.len(), lp.header.0));

    // Compute forward reachability of heap effects so we never hoist a trapping
    // guard out of a post-effect 0-trip loop into a post-effect preheader.
    let n = func.blocks.len();
    let mut block_has_effect = vec![false; n];
    for (idx, b) in func.blocks.iter().enumerate() {
        block_has_effect[idx] = b
            .insts
            .iter()
            .any(|i| i.op.write_alias() != AliasClass::None);
    }
    let mut effect_in = vec![false; n];
    let mut echanged = true;
    while echanged {
        echanged = false;
        for (idx, b) in func.blocks.iter().enumerate() {
            if effect_in[idx] || block_has_effect[idx] {
                for succ in b.term.successors() {
                    let s = succ.0 as usize;
                    if !effect_in[s] {
                        effect_in[s] = true;
                        echanged = true;
                    }
                }
            }
        }
    }

    // Collect defining ops once so `opt_licm` can detect provably non-empty
    // counted loops (`init_const < limit_const`), where hoisting an unconditional
    // body guard into a post-effect preheader is 100% sound (iteration 0 always runs).
    let mut licm_defs: HashMap<ValId, &SsaOp> = HashMap::default();
    for b in &func.blocks {
        for inst in &b.insts {
            licm_defs.insert(inst.id, &inst.op);
        }
    }
    let loop_guaranteed_non_empty = |lp: &NaturalLoop| -> bool {
        let header_blk = &func.blocks[lp.header.0 as usize];
        let SsaTerm::Branch {
            cond,
            then_bb,
            else_bb,
            ..
        } = header_blk.term
        else {
            return false;
        };
        if !lp.blocks.contains(&then_bb) || lp.blocks.contains(&else_bb) {
            return false;
        }
        let Some(SsaOp::I32Cmp {
            cc: CmpOp::Lt,
            lhs: iv_val,
            rhs: limit_val,
        }) = licm_defs.get(&cond).copied()
        else {
            return false;
        };
        let Some(p_idx) = header_blk
            .params
            .iter()
            .position(|&(pid, ty)| pid == *iv_val && ty == SsaType::Int32)
        else {
            return false;
        };
        let init_val = match &func.blocks[lp.preheader.0 as usize].term {
            SsaTerm::Jump { args, .. } => args.get(p_idx).copied(),
            _ => None,
        };
        let Some(init_val) = init_val else {
            return false;
        };
        matches!(
            (licm_defs.get(&init_val), licm_defs.get(limit_val)),
            (Some(SsaOp::ConstI32(init_c)), Some(SsaOp::ConstI32(lim_c))) if init_c < lim_c
        )
    };
    let non_empty_flags: Vec<bool> = loops.iter().map(loop_guaranteed_non_empty).collect();
    drop(licm_defs);

    for (lp, is_non_empty) in loops.into_iter().zip(non_empty_flags) {
        let mut loop_writes: Vec<AliasClass> = Vec::new();
        let mut defined_in_loop: HashSet<ValId> = HashSet::default();
        let mut sorted_blocks: Vec<BlockId> = lp.blocks.iter().copied().collect();
        sorted_blocks.sort();

        for &bb in &sorted_blocks {
            let blk = &func.blocks[bb.0 as usize];
            for &(pid, _) in &blk.params {
                defined_in_loop.insert(pid);
            }
            for inst in &blk.insts {
                defined_in_loop.insert(inst.id);
                let wa = inst.op.write_alias();
                if wa != AliasClass::None && !loop_writes.contains(&wa) {
                    loop_writes.push(wa);
                }
            }
        }

        let preheader_is_pure =
            !effect_in[lp.preheader.0 as usize] && !block_has_effect[lp.preheader.0 as usize];

        // Fixed-point hoist in block order so dependent chains (e.g.
        // `GuardShape -> LoadObjProp`, `LoadTaLen -> U32ToI32 -> GuardGeZeroI32`)
        // hoist together in exact program order.
        let mut changed = true;
        while changed {
            changed = false;
            for &bb in &sorted_blocks {
                // Only hoist guards/loads from blocks guaranteed to execute on every
                // loop iteration (dominating all back-edge tails, never inside `if (c)`).
                let always_execs_in_loop =
                    bb == lp.header || lp.tails.iter().all(|&t| dom.dominates(bb, t));
                let mut kept = Vec::with_capacity(func.blocks[bb.0 as usize].insts.len());
                let insts = std::mem::take(&mut func.blocks[bb.0 as usize].insts);
                let loop_has_arr_store = loop_writes.contains(&AliasClass::ArrayData);
                let mut seen_bounds_check_in_blk = false;
                for inst in insts {
                    if matches!(inst.op, SsaOp::BoundsCheck { .. }) {
                        seen_bounds_check_in_blk = true;
                    }
                    let mut all_invariant = inst.op.is_hoistable();
                    if all_invariant
                        && seen_bounds_check_in_blk
                        && loop_has_arr_store
                        && matches!(inst.op, SsaOp::LoadArrLen { .. } | SsaOp::LoadArrPtr { .. })
                    {
                        // Do not hoist `arr.length`/data-ptr loads past a `BoundsCheck`
                        // in a loop with `StoreArrElem` (an OOB store deopt may grow `arr`).
                        all_invariant = false;
                    }
                    if all_invariant {
                        let is_guard = inst_deopt_id(&inst.op).is_some();
                        let reads_mem = inst.op.read_alias() != AliasClass::None;
                        if (is_guard || reads_mem) && !always_execs_in_loop {
                            all_invariant = false;
                        } else if is_guard && bb != lp.header && !preheader_is_pure && !is_non_empty
                        {
                            // Do not speculatively hoist trapping guards out of a possibly
                            // 0-trip loop body into a post-effect preheader.
                            all_invariant = false;
                        }
                    }
                    if all_invariant {
                        let ra = inst.op.read_alias();
                        if loop_writes.iter().any(|&w| ra.may_alias(w)) {
                            all_invariant = false;
                        }
                    }
                    if all_invariant {
                        inst.op.visit_operands(|opnd| {
                            if defined_in_loop.contains(&opnd) {
                                all_invariant = false;
                            }
                        });
                    }
                    if all_invariant {
                        defined_in_loop.remove(&inst.id);
                        func.blocks[lp.preheader.0 as usize].insts.push(inst);
                        changed = true;
                    } else {
                        kept.push(inst);
                    }
                }
                func.blocks[bb.0 as usize].insts = kept;
            }
        }
    }
}

/// Counted-loop Bounds-Check Elimination (BCE): recognizes ascending `Int32`
/// induction variables `0 <= iv < limit` with `+1` step, removes redundant
/// `GuardGeZeroI32(iv)`, converts `I32AddChecked(iv, 1)` to unchecked
/// `I32Add(iv, 1)`, and eliminates dominated `BoundsCheck(I32ToU32(iv), len)`
/// inside the loop (directly when `limit == U32ToI32(len)`, or by hoisting a
/// single `GuardLoopBound` check into the preheader).
pub fn opt_bce(func: &mut SsaFunc) {
    let dom = DomTree::compute(func);
    let mut loops = find_natural_loops(func, &dom);
    // Process outermost loops first so outer induction variables populate
    // `proven_nonneg_ivs` / `proven_pos_ivs` for inner loops (`j = i + 1`, `m = p * p`).
    loops.sort_by_key(|lp| (std::cmp::Reverse(lp.blocks.len()), lp.header.0));

    // Map ValId -> SsaOp for quick structural inspection.
    let mut defs: HashMap<ValId, SsaOp> = HashMap::default();
    for b in &func.blocks {
        for inst in &b.insts {
            defs.insert(inst.id, inst.op.clone());
        }
    }

    let mut proven_nonneg_ivs: HashSet<ValId> = HashSet::default();
    let mut proven_pos_ivs: HashSet<ValId> = HashSet::default();
    let mut proven_max_bound: HashMap<ValId, i32> = HashMap::default();

    for lp in loops {
        let header_blk = &func.blocks[lp.header.0 as usize];
        let SsaTerm::Branch {
            cond,
            then_bb: body_bb,
            else_bb: exit_bb,
            ..
        } = header_blk.term
        else {
            continue;
        };
        if !lp.blocks.contains(&body_bb) || lp.blocks.contains(&exit_bb) {
            continue;
        }

        // Check header branch condition:
        // - Direct counted loop: `I32Cmp { cc: Lt | Le, lhs: iv_val, rhs: limit }`
        // - Quadratic-bound loop (`for (let p = 2; p * p <= N; p++)`):
        //   `I32Cmp { cc: Lt | Le, lhs: I32MulChecked { lhs: p, rhs: p }, rhs: ConstI32(lim >= 0) }`
        let (cmp_cc, iv_val, limit_val, is_square_bound) = match defs.get(&cond).cloned() {
            Some(SsaOp::I32Cmp {
                cc: cc @ (CmpOp::Lt | CmpOp::Le),
                lhs,
                rhs,
            }) => {
                if let Some(SsaOp::I32MulChecked { lhs: a, rhs: b, .. }) = defs.get(&lhs)
                    && a == b
                    && matches!(defs.get(&rhs), Some(SsaOp::ConstI32(lim)) if *lim >= 0)
                {
                    (cc, *a, rhs, true)
                } else {
                    (cc, lhs, rhs, false)
                }
            }
            _ => continue,
        };
        let is_le = cmp_cc == CmpOp::Le;

        // Locate `iv_val` among `header` block parameters (must be `Int32`).
        let Some(p_idx) = header_blk
            .params
            .iter()
            .position(|&(pid, ty)| pid == iv_val && ty == SsaType::Int32)
        else {
            continue;
        };

        // Verify initial value from preheader is provably `>= 0`:
        // - `ConstI32(c >= 0)`, OR
        // - `outer_iv + ConstI32(k >= 0)` (e.g. `j = i + 1`), OR
        // - `outer_iv * outer_iv` (e.g. `m = p * p`).
        let init_val = match &func.blocks[lp.preheader.0 as usize].term {
            SsaTerm::Jump { args, .. } => args.get(p_idx).copied(),
            _ => None,
        };
        let Some(init_val) = init_val else {
            continue;
        };
        let (init_const_opt, init_is_pos) = match defs.get(&init_val) {
            Some(&SsaOp::ConstI32(c)) if c >= 0 => (Some(c), c > 0),
            // Reject wrapping `I32Add` / `I32Mul` because overflow can produce a negative start.
            Some(SsaOp::I32AddNoOvf(a, b)) | Some(SsaOp::I32AddChecked { lhs: a, rhs: b, .. }) => {
                let ok_ab = proven_nonneg_ivs.contains(a)
                    && matches!(defs.get(b), Some(SsaOp::ConstI32(k)) if *k >= 0);
                let ok_ba = proven_nonneg_ivs.contains(b)
                    && matches!(defs.get(a), Some(SsaOp::ConstI32(k)) if *k >= 0);
                if ok_ab || ok_ba {
                    let k = if ok_ab {
                        match defs.get(b) {
                            Some(SsaOp::ConstI32(k)) => *k,
                            _ => 0,
                        }
                    } else {
                        match defs.get(a) {
                            Some(SsaOp::ConstI32(k)) => *k,
                            _ => 0,
                        }
                    };
                    (None, k > 0)
                } else {
                    continue;
                }
            }
            Some(SsaOp::I32MulChecked { lhs: a, rhs: b, .. })
                if a == b && proven_nonneg_ivs.contains(a) =>
            {
                (None, proven_pos_ivs.contains(a))
            }
            _ => continue,
        };

        // Collect all ValIds defined inside the loop.
        let mut defined_in_loop: HashSet<ValId> = HashSet::default();
        for &bb in &lp.blocks {
            for &(pid, _) in &func.blocks[bb.0 as usize].params {
                defined_in_loop.insert(pid);
            }
            for inst in &func.blocks[bb.0 as usize].insts {
                defined_in_loop.insert(inst.id);
            }
        }
        // Loop bound `limit_val` must be loop-invariant.
        if defined_in_loop.contains(&limit_val) {
            continue;
        }

        // Verify every back-edge into `header` passes `iv_val + step` where
        // `step` is `ConstI32(1)` or a loop-invariant proven-positive value.
        let mut checked_inc_id: Option<ValId> = None;
        let mut step_inc_id: Option<ValId> = None;
        let mut var_step_val: Option<ValId> = None;
        let mut is_unit_step = true;
        let mut step_ok = !lp.tails.is_empty();
        for &tail in &lp.tails {
            let back_val = match &func.blocks[tail.0 as usize].term {
                SsaTerm::Jump { target, args } if *target == lp.header => args.get(p_idx).copied(),
                SsaTerm::Branch {
                    then_bb,
                    then_args,
                    else_bb,
                    else_args,
                    ..
                } => {
                    if *then_bb == lp.header {
                        then_args.get(p_idx).copied()
                    } else if *else_bb == lp.header {
                        else_args.get(p_idx).copied()
                    } else {
                        None
                    }
                }
                _ => None,
            };
            let Some(bv) = back_val else {
                step_ok = false;
                break;
            };
            let is_iv_alias = |v: ValId| -> bool {
                if v == iv_val {
                    return true;
                }
                if let Some(tp_idx) = func.blocks[tail.0 as usize]
                    .params
                    .iter()
                    .position(|&(pid, _)| pid == v)
                {
                    let mut saw_any = false;
                    for &pred in &dom.preds[tail.0 as usize] {
                        let arg = match &func.blocks[pred.0 as usize].term {
                            SsaTerm::Jump { target, args } if *target == tail => {
                                args.get(tp_idx).copied()
                            }
                            SsaTerm::Branch {
                                then_bb,
                                then_args,
                                else_bb,
                                else_args,
                                ..
                            } => {
                                if *then_bb == tail {
                                    then_args.get(tp_idx).copied()
                                } else if *else_bb == tail {
                                    else_args.get(tp_idx).copied()
                                } else {
                                    None
                                }
                            }
                            _ => None,
                        };
                        if arg != Some(iv_val) {
                            return false;
                        }
                        saw_any = true;
                    }
                    return saw_any;
                }
                false
            };
            let is_one = |v: ValId| matches!(defs.get(&v), Some(SsaOp::ConstI32(1)));
            let is_pos_inv = |v: ValId| {
                !defined_in_loop.contains(&v)
                    && (proven_pos_ivs.contains(&v)
                        || matches!(defs.get(&v), Some(SsaOp::ConstI32(c)) if *c > 0))
            };
            match defs.get(&bv) {
                Some(SsaOp::I32Add(a, b)) | Some(SsaOp::I32AddNoOvf(a, b))
                    if (is_iv_alias(*a) && is_one(*b)) || (is_iv_alias(*b) && is_one(*a)) =>
                {
                    step_inc_id = Some(bv);
                }
                Some(SsaOp::I32AddChecked { lhs, rhs, .. })
                    if (is_iv_alias(*lhs) && is_one(*rhs))
                        || (is_iv_alias(*rhs) && is_one(*lhs)) =>
                {
                    checked_inc_id = Some(bv);
                    step_inc_id = Some(bv);
                }
                Some(SsaOp::I32AddChecked { lhs, rhs, .. })
                    if (is_iv_alias(*lhs) && is_pos_inv(*rhs))
                        || (is_iv_alias(*rhs) && is_pos_inv(*lhs)) =>
                {
                    checked_inc_id = Some(bv);
                    var_step_val = Some(if is_iv_alias(*lhs) { *rhs } else { *lhs });
                    is_unit_step = false;
                }
                _ => {
                    step_ok = false;
                    break;
                }
            }
        }
        if !step_ok {
            continue;
        }

        // Proved `0 <= iv_val < limit_val` (or `<= limit_val` when `is_le`, or
        // `iv_val <= isqrt(limit_val)` when `is_square_bound`)!
        proven_nonneg_ivs.insert(iv_val);
        if init_is_pos {
            proven_pos_ivs.insert(iv_val);
        }
        let max_iv_const = match defs.get(&limit_val) {
            Some(SsaOp::ConstI32(lim)) if *lim >= 0 => {
                if is_square_bound {
                    Some((*lim as f64).sqrt() as i32)
                } else if is_le {
                    Some(*lim)
                } else {
                    Some(lim.saturating_sub(1))
                }
            }
            _ => None,
        };
        if let Some(m) = max_iv_const {
            proven_max_bound.insert(iv_val, m);
        }

        // 1. Downgrade `I32AddChecked(iv, step)` to `I32AddNoOvf` whenever
        //    `iv + step` provably fits in `i32`, and upgrade/elide `LoopTickCheck`.
        let unit_inc_safe = is_unit_step
            && (is_square_bound
                || !is_le
                || matches!(defs.get(&limit_val), Some(SsaOp::ConstI32(c)) if *c < i32::MAX));
        let var_inc_safe = !is_unit_step
            && max_iv_const.is_some_and(|m| {
                let step_max = var_step_val.and_then(|sv| {
                    proven_max_bound
                        .get(&sv)
                        .copied()
                        .or_else(|| match defs.get(&sv) {
                            Some(SsaOp::ConstI32(c)) if *c > 0 => Some(*c),
                            _ => None,
                        })
                });
                step_max.is_some_and(|sm| i64::from(m) + i64::from(sm) <= i64::from(i32::MAX))
            });
        if (unit_inc_safe || var_inc_safe)
            && let Some(inc_id) = checked_inc_id
        {
            for &bb in &lp.blocks {
                for inst in &mut func.blocks[bb.0 as usize].insts {
                    if inst.id == inc_id
                        && let SsaOp::I32AddChecked { lhs, rhs, .. } = inst.op
                    {
                        inst.op = SsaOp::I32AddNoOvf(lhs, rhs);
                        defs.insert(inc_id, inst.op.clone());
                    }
                }
            }
        }
        let short_const_loop = unit_inc_safe && max_iv_const.is_some_and(|m| m < 4095);
        if unit_inc_safe {
            let check_iv = step_inc_id.unwrap_or(iv_val);
            for &tail in &lp.tails {
                if short_const_loop {
                    func.blocks[tail.0 as usize].insts.retain(|inst| {
                        !matches!(inst.op, SsaOp::LoopTickCheck | SsaOp::LoopTickCheckIv(_))
                    });
                } else {
                    for inst in &mut func.blocks[tail.0 as usize].insts {
                        if matches!(inst.op, SsaOp::LoopTickCheck) {
                            inst.op = SsaOp::LoopTickCheckIv(check_iv);
                        }
                    }
                }
            }
        }

        let excl_limit_opt = if is_square_bound {
            max_iv_const
                .filter(|&m| m < i32::MAX)
                .map(|m| func.emit(lp.preheader, SsaType::Int32, SsaOp::ConstI32(m + 1)))
        } else if !is_le {
            Some(limit_val)
        } else if let Some(SsaOp::ConstI32(lim)) = defs.get(&limit_val)
            && *lim >= 0
            && *lim < i32::MAX
        {
            Some(func.emit(lp.preheader, SsaType::Int32, SsaOp::ConstI32(*lim + 1)))
        } else {
            None
        };
        let limit_exact_len_u32 = if !is_le && !is_square_bound {
            match defs.get(&limit_val) {
                Some(SsaOp::U32ToI32(u)) => Some(*u),
                _ => None,
            }
        } else {
            None
        };
        let guaranteed_non_empty = !is_le
            && !is_square_bound
            && init_const_opt.is_some_and(
                |ic| matches!(defs.get(&limit_val), Some(SsaOp::ConstI32(c)) if *c > ic),
            );

        // 2. Eliminate `GuardGeZeroI32(iv_val)` and `BoundsCheck(I32ToU32(iv_val | base+iv_val), len)`
        //    in blocks of `lp` dominated by `body_bb` (only hoisting preheader guards from
        //    unconditional loop blocks dominating all loop tails, never inside `if (c)`).
        let mut hoisted_bounds: HashSet<ValId> = HashSet::default();
        let mut hoisted_mask_bounds: HashSet<(i32, ValId)> = HashSet::default();
        let mut hoisted_offset_bounds: HashSet<(ValId, ValId)> = HashSet::default();
        let mut proven_nonneg_sums: HashSet<ValId> = HashSet::default();
        let nonneg_mask_of = |v: ValId, defs: &HashMap<ValId, SsaOp>| -> Option<i32> {
            let SsaOp::I32BitAnd(a, b) = defs.get(&v)? else {
                return None;
            };
            match (defs.get(a), defs.get(b)) {
                (Some(SsaOp::ConstI32(m)), _) | (_, Some(SsaOp::ConstI32(m)))
                    if *m >= 0 && *m < i32::MAX =>
                {
                    Some(*m)
                }
                _ => None,
            }
        };
        let mut sorted_blocks: Vec<BlockId> = lp.blocks.iter().copied().collect();
        sorted_blocks.sort();

        // Pre-scan for unconditional `BoundsCheck(I32ToU32(base + iv), len)` where
        // `base` is loop-invariant and `init_const < limit_const` (non-empty loop).
        if guaranteed_non_empty {
            let mut to_hoist: Vec<(ValId, ValId)> = Vec::new();
            for &bb in &sorted_blocks {
                if !dom.dominates(body_bb, bb) || !lp.tails.iter().all(|&t| dom.dominates(bb, t)) {
                    continue;
                }
                for inst in &func.blocks[bb.0 as usize].insts {
                    if let SsaOp::BoundsCheck { idx, len, .. } = inst.op
                        && !defined_in_loop.contains(&len)
                        && let Some(&SsaOp::I32ToU32(sum_id)) = defs.get(&idx)
                    {
                        let base_opt = match defs.get(&sum_id) {
                            Some(SsaOp::I32Add(a, b))
                            | Some(SsaOp::I32AddChecked { lhs: a, rhs: b, .. }) => {
                                if *a == iv_val && !defined_in_loop.contains(b) {
                                    Some(*b)
                                } else if *b == iv_val && !defined_in_loop.contains(a) {
                                    Some(*a)
                                } else {
                                    None
                                }
                            }
                            _ => None,
                        };
                        if let Some(base) = base_opt {
                            if hoisted_offset_bounds.insert((base, len)) {
                                to_hoist.push((base, len));
                            }
                            proven_nonneg_sums.insert(sum_id);
                        }
                    }
                }
            }
            for (base, len) in to_hoist {
                let d1 = func.add_deopt(deopt_reason::BOUNDS, 0, Vec::new());
                func.emit(
                    lp.preheader,
                    SsaType::Bool,
                    SsaOp::GuardGeZeroI32 {
                        val: base,
                        deopt: d1,
                    },
                );
                let d2 = func.add_deopt(deopt_reason::BOUNDS, 0, Vec::new());
                let end = func.emit(
                    lp.preheader,
                    SsaType::Int32,
                    SsaOp::I32AddChecked {
                        lhs: base,
                        rhs: limit_val,
                        deopt: d2,
                    },
                );
                let d3 = func.add_deopt(deopt_reason::BOUNDS, 0, Vec::new());
                func.emit(
                    lp.preheader,
                    SsaType::Bool,
                    SsaOp::GuardLoopBound {
                        limit_i32: end,
                        len_u32: len,
                        deopt: d3,
                    },
                );
            }
        }

        for &bb in &sorted_blocks {
            if !dom.dominates(body_bb, bb) {
                continue;
            }
            let insts = std::mem::take(&mut func.blocks[bb.0 as usize].insts);
            let mut kept = Vec::with_capacity(insts.len());
            for mut inst in insts {
                if let SsaOp::I32AddChecked { lhs, rhs, .. } = inst.op {
                    let safe_iv_const = max_iv_const.is_some_and(|m| {
                        let c_opt = if lhs == iv_val {
                            match defs.get(&rhs) {
                                Some(SsaOp::ConstI32(c)) if *c >= 0 => Some(*c),
                                _ => None,
                            }
                        } else if rhs == iv_val {
                            match defs.get(&lhs) {
                                Some(SsaOp::ConstI32(c)) if *c >= 0 => Some(*c),
                                _ => None,
                            }
                        } else {
                            None
                        };
                        c_opt.is_some_and(|c| i64::from(m) + i64::from(c) <= i64::from(i32::MAX))
                    });
                    if proven_nonneg_sums.contains(&inst.id) || safe_iv_const {
                        // Provably fits in `i32` without overflow.
                        inst.op = SsaOp::I32AddNoOvf(lhs, rhs);
                        defs.insert(inst.id, inst.op.clone());
                    }
                }
                match inst.op {
                    SsaOp::GuardGeZeroI32 { val, .. }
                        if val == iv_val
                            || proven_nonneg_sums.contains(&val)
                            || nonneg_mask_of(val, &defs).is_some() =>
                    {
                        // Provably `>= 0`.
                        continue;
                    }
                    SsaOp::BoundsCheck { idx, len, .. }
                        if !defined_in_loop.contains(&len)
                            && guaranteed_non_empty
                            && lp.tails.iter().all(|&t| dom.dominates(bb, t))
                            && let Some(SsaOp::I32ToU32(v)) = defs.get(&idx)
                            && let Some(mask) = nonneg_mask_of(*v, &defs) =>
                    {
                        if hoisted_mask_bounds.insert((mask, len)) {
                            let lim =
                                func.emit(lp.preheader, SsaType::Int32, SsaOp::ConstI32(mask + 1));
                            let d = func.add_deopt(deopt_reason::BOUNDS, 0, Vec::new());
                            func.emit(
                                lp.preheader,
                                SsaType::Bool,
                                SsaOp::GuardLoopBound {
                                    limit_i32: lim,
                                    len_u32: len,
                                    deopt: d,
                                },
                            );
                        }
                        continue;
                    }
                    SsaOp::BoundsCheck { idx, len, .. }
                        if !defined_in_loop.contains(&len)
                            && matches!(
                                defs.get(&idx),
                                Some(SsaOp::I32ToU32(v)) if proven_nonneg_sums.contains(v)
                            ) =>
                    {
                        // Covered by preheader `GuardGeZeroI32(base) + GuardLoopBound(base + limit, len)`.
                        continue;
                    }
                    SsaOp::BoundsCheck { idx, len, .. }
                        if !defined_in_loop.contains(&len)
                            && matches!(defs.get(&idx), Some(SsaOp::I32ToU32(v)) if *v == iv_val) =>
                    {
                        if limit_exact_len_u32 == Some(len) {
                            // `0 <= iv < limit == len`: completely free elimination!
                            continue;
                        }
                        // Only hoist `GuardLoopBound` for unconditional accesses (dominating
                        // all tails) so conditional `if (i < len) a[i]` never spuriously deopts.
                        if lp.tails.iter().all(|&t| dom.dominates(bb, t))
                            && let Some(excl_lim) = excl_limit_opt
                        {
                            if hoisted_bounds.insert(len) {
                                let d = func.add_deopt(deopt_reason::BOUNDS, 0, Vec::new());
                                func.emit(
                                    lp.preheader,
                                    SsaType::Bool,
                                    SsaOp::GuardLoopBound {
                                        limit_i32: excl_lim,
                                        len_u32: len,
                                        deopt: d,
                                    },
                                );
                            }
                            continue;
                        }
                        kept.push(inst);
                    }
                    _ => kept.push(inst),
                }
            }
            func.blocks[bb.0 as usize].insts = kept;
        }
    }
}

/// Computes exact `(bb, inst_idx, is_pure_prefix, live_vals)` metadata for
/// every active `DeoptSnapshot` in `func` so Cranelift lowering can emit
/// zero-overhead entry restarts for pure-prefix guards and exact live-value
/// snapshots for post-effect mid-function deopt continuations.
pub fn compute_deopt_liveness(func: &mut SsaFunc) {
    let n = func.blocks.len();

    // 1. Forward reachability of heap effects (`Store*` or `Call*`) per block.
    let mut block_has_effect = vec![false; n];
    for (idx, b) in func.blocks.iter().enumerate() {
        block_has_effect[idx] = b
            .insts
            .iter()
            .any(|i| i.op.write_alias() != AliasClass::None);
    }
    let mut effect_in = vec![false; n];
    let mut changed = true;
    while changed {
        changed = false;
        for (idx, b) in func.blocks.iter().enumerate() {
            let out = effect_in[idx] || block_has_effect[idx];
            if out {
                for succ in b.term.successors() {
                    let s = succ.0 as usize;
                    if !effect_in[s] {
                        effect_in[s] = true;
                        changed = true;
                    }
                }
            }
        }
    }

    // 2. Map every ValId -> SsaType for serializing live values, and collect
    //    pure constant / boxed-constant definitions that `resume_ssa_deopt`
    //    rematerializes from `SsaFunc` directly (avoiding spilling constants
    //    in every cold deopt stub).
    let mut val_types: HashMap<ValId, SsaType> = HashMap::default();
    let mut const_vals: HashSet<ValId> = HashSet::default();
    for b in &func.blocks {
        for &(pid, ty) in &b.params {
            val_types.insert(pid, ty);
        }
        for inst in &b.insts {
            val_types.insert(inst.id, inst.ty);
            let is_const = match inst.op {
                SsaOp::ConstI32(_)
                | SsaOp::ConstF64(_)
                | SsaOp::ConstBool(_)
                | SsaOp::ConstBits(_) => true,
                SsaOp::BoxI32(v) | SsaOp::BoxF64(v) | SsaOp::BoxBool(v) | SsaOp::F64Neg(v) => {
                    const_vals.contains(&v)
                }
                _ => false,
            };
            if is_const {
                const_vals.insert(inst.id);
            }
        }
    }

    // 3. Standard backward liveness analysis per block (`live_in`, `live_out`).
    let mut live_in: Vec<HashSet<ValId>> = vec![HashSet::default(); n];
    let mut live_out: Vec<HashSet<ValId>> = vec![HashSet::default(); n];
    let mut lchanged = true;
    while lchanged {
        lchanged = false;
        for idx in (0..n).rev() {
            let mut out_set: HashSet<ValId> = HashSet::default();
            for succ in func.blocks[idx].term.successors() {
                let s = succ.0 as usize;
                let succ_params: HashSet<ValId> =
                    func.blocks[s].params.iter().map(|&(p, _)| p).collect();
                for &v in &live_in[s] {
                    if !succ_params.contains(&v) {
                        out_set.insert(v);
                    }
                }
            }
            let mut cur = out_set.clone();
            func.blocks[idx].term.visit_operands(|v| {
                cur.insert(v);
            });
            for inst in func.blocks[idx].insts.iter().rev() {
                cur.remove(&inst.id);
                inst.op.visit_operands(|v| {
                    cur.insert(v);
                });
            }
            if out_set != live_out[idx] || cur != live_in[idx] {
                live_out[idx] = out_set;
                live_in[idx] = cur;
                lchanged = true;
            }
        }
    }

    // 4. Populate each active DeoptId with `(bb, inst_idx, is_pure_prefix, live_vals)`.
    for (bb_idx, b) in func.blocks.iter().enumerate() {
        let mut seen_effect = effect_in[bb_idx];
        let mut live_before: Vec<HashSet<ValId>> = vec![HashSet::default(); b.insts.len() + 1];
        let mut cur = live_out[bb_idx].clone();
        b.term.visit_operands(|v| {
            cur.insert(v);
        });
        live_before[b.insts.len()] = cur.clone();
        for i in (0..b.insts.len()).rev() {
            cur.remove(&b.insts[i].id);
            b.insts[i].op.visit_operands(|v| {
                cur.insert(v);
            });
            live_before[i] = cur.clone();
        }

        for (inst_idx, inst) in b.insts.iter().enumerate() {
            if let Some(did) = inst_deopt_id(&inst.op)
                && let Some(snap) = func.deopts.get_mut(did.0 as usize)
            {
                snap.bb = b.id;
                snap.inst_idx = inst_idx as u32;
                snap.is_pure_prefix = !seen_effect;
                if !snap.is_pure_prefix {
                    let mut live: Vec<(ValId, SsaType)> = live_before[inst_idx]
                        .iter()
                        .filter_map(|&v| {
                            if const_vals.contains(&v) {
                                return None;
                            }
                            let ty = *val_types.get(&v)?;
                            if ty == SsaType::Ptr {
                                None
                            } else {
                                Some((v, ty))
                            }
                        })
                        .collect();
                    live.sort_by_key(|&(v, _)| v);
                    snap.live_vals = live;
                } else {
                    snap.live_vals.clear();
                }
            }
            if inst.op.write_alias() != AliasClass::None {
                seen_effect = true;
            }
        }
        if let SsaTerm::Deopt(did) = b.term
            && let Some(snap) = func.deopts.get_mut(did.0 as usize)
        {
            snap.bb = b.id;
            snap.inst_idx = b.insts.len() as u32;
            snap.is_pure_prefix = !seen_effect;
        }
    }
}

/// Returns `true` if `op` has a `DeoptId` attached (used by `lower` and tests).
pub fn op_deopt_id(op: &SsaOp) -> Option<DeoptId> {
    inst_deopt_id(op)
}
