//! JS-semantic SSA optimization passes:
//! 1. Dominator tree construction (`DomTree`).
//! 2. Forward type propagation, constant folding, and redundant guard/box
//!    elimination (`opt_forward_types_and_guards`).
//! 3. Dead code elimination (`opt_dce`).
//!
//! Commit 2.3 extends this module with JS-alias-aware LICM and TypedArray /
//! dense Array bounds-check elimination (BCE).

use crate::fxhash::{FxHashMap as HashMap, FxHashSet as HashSet};
use crate::gc::TypedArrayKind;
use crate::jit_ssa::ir::{AliasClass, BlockId, CmpOp, SsaFunc, SsaInst, SsaOp, SsaTerm, ValId};
use crate::value::ShapeId;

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
        // Compute reverse post-order from BlockId(0).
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
        let mut rpo = postorder;
        rpo.reverse();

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
/// elimination, and dead code elimination on `func`.
pub fn optimize_ssa_func(func: &mut SsaFunc) {
    for _ in 0..3 {
        let before_insts = func.inst_count();
        let before_params: usize = func.blocks.iter().map(|b| b.params.len()).sum();
        opt_forward_types_and_guards(func);
        opt_dce(func);
        let after_insts = func.inst_count();
        let after_params: usize = func.blocks.iter().map(|b| b.params.len()).sum();
        if after_insts == before_insts && after_params == before_params {
            break;
        }
    }
}

#[derive(Clone, Copy, PartialEq, Eq, Hash)]
enum GuardKey {
    Int32(ValId),
    Number(ValId),
    Shape(ValId, ShapeId),
    TypedArray(ValId, TypedArrayKind),
    DenseArray(ValId, u8),
    FastMath,
    FastTa,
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
    let func_has_heap_any_write = func.blocks.iter().any(|b| {
        b.insts
            .iter()
            .any(|i| i.op.write_alias() == AliasClass::HeapAny)
    });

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

    for bb_idx in 0..func.blocks.len() {
        let bb = BlockId(bb_idx as u32);
        let mut new_insts: Vec<SsaInst> = Vec::with_capacity(func.blocks[bb_idx].insts.len());

        // If the function contains any `HeapAny` write (e.g. a call), only
        // deduplicate heap-dependent guards within the same basic block before
        // any `HeapAny` write.
        if func_has_heap_any_write {
            seen_guards.retain(|k, _| !k.is_heap_dependent());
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
                SsaOp::F64ToI32Trunc(val) => {
                    if let Some((_, SsaOp::I32ToF64(inner))) = defs.get(val) {
                        let inner = resolve(*inner, &replacements);
                        replacements.insert(inst.id, inner);
                        continue;
                    }
                }
                _ => {}
            }

            // 2. Deduplicate dominating identical guards (respecting `HeapAny` writes).
            let guard_key = match inst.op {
                SsaOp::GuardInt32 { val, .. } => Some(GuardKey::Int32(val)),
                SsaOp::GuardNumber { val, .. } => Some(GuardKey::Number(val)),
                SsaOp::GuardShape { obj, shape, .. } => Some(GuardKey::Shape(obj, shape)),
                SsaOp::GuardTypedArray { obj, kind, .. } => Some(GuardKey::TypedArray(obj, kind)),
                SsaOp::GuardDenseArray { obj, elem_kind, .. } => {
                    Some(GuardKey::DenseArray(obj, elem_kind))
                }
                SsaOp::GuardFastMathValid { .. } => Some(GuardKey::FastMath),
                SsaOp::GuardFastTaValid { .. } => Some(GuardKey::FastTa),
                _ => None,
            };
            if let Some(gk) = guard_key {
                let can_dedup = seen_guards.get(&gk).is_some_and(|&(def_bb, _)| {
                    if gk.is_heap_dependent() && func_has_heap_any_write {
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
            if inst.op.write_alias() == AliasClass::HeapAny {
                seen_guards.retain(|k, _| !k.is_heap_dependent());
            }

            // 3. Constant folding for unboxed i32 and f64 operations.
            if let Some(folded) = try_fold_const(&inst.op, &defs) {
                inst.op = folded;
            }

            // 4. Algebraic identities (`x | 0` -> `x`, `x + 0` -> `x` on i32).
            match inst.op {
                SsaOp::I32BitOr(a, b) | SsaOp::I32BitXor(a, b) | SsaOp::I32Add(a, b) => {
                    if matches!(defs.get(&b), Some((_, SsaOp::ConstI32(0)))) {
                        replacements.insert(inst.id, a);
                        continue;
                    }
                    if matches!(defs.get(&a), Some((_, SsaOp::ConstI32(0)))) {
                        replacements.insert(inst.id, b);
                        continue;
                    }
                }
                SsaOp::I32AddChecked { lhs, rhs, .. } => {
                    if matches!(defs.get(&rhs), Some((_, SsaOp::ConstI32(0)))) {
                        replacements.insert(inst.id, lhs);
                        continue;
                    }
                    if matches!(defs.get(&lhs), Some((_, SsaOp::ConstI32(0)))) {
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
        SsaOp::I32Add(a, b) => Some(SsaOp::ConstI32(get_i32(a)?.wrapping_add(get_i32(b)?))),
        SsaOp::I32Sub(a, b) => Some(SsaOp::ConstI32(get_i32(a)?.wrapping_sub(get_i32(b)?))),
        SsaOp::I32Mul(a, b) => Some(SsaOp::ConstI32(get_i32(a)?.wrapping_mul(get_i32(b)?))),
        SsaOp::I32AddChecked { lhs, rhs, .. } => {
            Some(SsaOp::ConstI32(get_i32(lhs)?.checked_add(get_i32(rhs)?)?))
        }
        SsaOp::I32SubChecked { lhs, rhs, .. } => {
            Some(SsaOp::ConstI32(get_i32(lhs)?.checked_sub(get_i32(rhs)?)?))
        }
        SsaOp::I32MulChecked { lhs, rhs, .. } => {
            Some(SsaOp::ConstI32(get_i32(lhs)?.checked_mul(get_i32(rhs)?)?))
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
            Some(SsaOp::ConstI32(r as i32))
        }
        SsaOp::I32ToF64(a) => Some(SsaOp::ConstF64(f64::from(get_i32(a)?).to_bits())),
        SsaOp::F64Add(a, b) => Some(SsaOp::ConstF64((get_f64(a)? + get_f64(b)?).to_bits())),
        SsaOp::F64Sub(a, b) => Some(SsaOp::ConstF64((get_f64(a)? - get_f64(b)?).to_bits())),
        SsaOp::F64Mul(a, b) => Some(SsaOp::ConstF64((get_f64(a)? * get_f64(b)?).to_bits())),
        SsaOp::F64Div(a, b) => Some(SsaOp::ConstF64((get_f64(a)? / get_f64(b)?).to_bits())),
        SsaOp::I32Cmp { cc, lhs, rhs } => {
            let (x, y) = (get_i32(lhs)?, get_i32(rhs)?);
            let res = match cc {
                CmpOp::Eq => x == y,
                CmpOp::Ne => x != y,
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
                CmpOp::Eq => x == y,
                CmpOp::Ne => x != y,
                CmpOp::Lt => x < y,
                CmpOp::Le => x <= y,
                CmpOp::Gt => x > y,
                CmpOp::Ge => x >= y,
            };
            Some(SsaOp::ConstBool(res))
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

fn inst_deopt_id(op: &SsaOp) -> Option<crate::jit_ssa::ir::DeoptId> {
    match *op {
        SsaOp::GuardInt32 { deopt, .. }
        | SsaOp::GuardNumber { deopt, .. }
        | SsaOp::GuardShape { deopt, .. }
        | SsaOp::GuardTypedArray { deopt, .. }
        | SsaOp::GuardDenseArray { deopt, .. }
        | SsaOp::GuardCallee { deopt, .. }
        | SsaOp::GuardLeU32 { deopt, .. }
        | SsaOp::GuardLtU32 { deopt, .. }
        | SsaOp::GuardGeZeroI32 { deopt, .. }
        | SsaOp::GuardFastMathValid { deopt }
        | SsaOp::GuardFastTaValid { deopt }
        | SsaOp::GuardNotHole { deopt, .. }
        | SsaOp::I32AddChecked { deopt, .. }
        | SsaOp::I32SubChecked { deopt, .. }
        | SsaOp::I32MulChecked { deopt, .. }
        | SsaOp::BoundsCheck { deopt, .. } => Some(deopt),
        _ => None,
    }
}
