//! Escape analysis and Scalar Replacement of Aggregates (SRA) for `jit_ssa`.
//!
//! Runs inside `optimize_ssa_func`'s fixpoint loop in two sound phases:
//! 1. **Virtual slot load forwarding** for any `AllocObj` that does not escape
//!    at runtime (`Return`, block-param phi, call, array, escaping store, or
//!    opaque op): forwards `LoadObjProp` on never-mutated slots directly to the
//!    dominating `AllocObj` initializer and forwards intra-block stores to loads.
//!    This cancels downstream `GuardNumber(Box*(...))` guards and kills their
//!    deopt snapshots.
//! 2. **Dead non-escaping allocation & store elimination**: propagates escape
//!    through a fixed-point graph over mutually referencing `AllocObj`s (so
//!    closed young cycles such as `a.b = b; b.a = a` do not escape!) plus all
//!    live `DeoptSnapshot` locals. Any `AllocObj` that neither escapes nor has
//!    any remaining `LoadObjProp` has its `StoreObjProp`,
//!    `StoreObjPropTransition`, `BoxObj`, and `AllocObj` removed cleanly.

use crate::feedback::deopt_reason;
use crate::fxhash::{FxHashMap as HashMap, FxHashSet as HashSet};
use crate::jit_ssa::ir::{
    AliasClass, BlockId, CmpOp, DeoptId, SsaFunc, SsaInst, SsaOp, SsaTerm, SsaType, ValId,
};
use crate::jit_ssa::opt::{DomTree, compute_rpo, find_natural_loops, inst_deopt_id};

/// Runs escape analysis + virtual load forwarding + non-escaping allocation
/// elimination on `func`.
pub fn opt_sra(func: &mut SsaFunc) {
    // 1. Collect all `AllocObj` definitions and their direct `BoxObj` aliases.
    let mut alloc_slots: HashMap<ValId, Vec<ValId>> = HashMap::default();
    let mut alias_to_alloc: HashMap<ValId, ValId> = HashMap::default();
    for b in &func.blocks {
        for inst in &b.insts {
            match &inst.op {
                SsaOp::AllocObj { slots, .. } => {
                    alloc_slots.insert(inst.id, slots.clone());
                    alias_to_alloc.insert(inst.id, inst.id);
                }
                SsaOp::BoxObj(obj_ref) => {
                    if let Some(&alloc_id) = alias_to_alloc.get(obj_ref) {
                        alias_to_alloc.insert(inst.id, alloc_id);
                    }
                }
                _ => {}
            }
        }
    }
    if alloc_slots.is_empty() {
        return;
    }

    // 2. Build the escape graph (`container_alloc -> stored_alloc`), per-slot
    //    referenced allocations (`(container, slot) -> [stored_alloc]`), and
    //    initial `runtime_escaped` set (ignoring `DeoptSnapshot`s for Step 1
    //    load forwarding, because a deopt exits the SSA function and never
    //    returns).
    let mut runtime_escaped: HashSet<ValId> = HashSet::default();
    let mut ref_edges: HashMap<ValId, Vec<ValId>> = HashMap::default();
    let mut slot_refs: HashMap<(ValId, u16), Vec<ValId>> = HashMap::default();
    let mut loaded_slots: Vec<(ValId, u16)> = Vec::new();
    let mut mutated_slots: HashMap<ValId, HashSet<u16>> = HashMap::default();

    for b in &func.blocks {
        for inst in &b.insts {
            match &inst.op {
                SsaOp::AllocObj { slots, .. } => {
                    for (idx, &sv) in slots.iter().enumerate() {
                        if let Some(&src_alloc) = alias_to_alloc.get(&sv) {
                            ref_edges.entry(inst.id).or_default().push(src_alloc);
                            slot_refs
                                .entry((inst.id, idx as u16))
                                .or_default()
                                .push(src_alloc);
                        }
                    }
                }
                SsaOp::BoxObj(_) => {}
                SsaOp::LoadObjProp { obj_ref, slot, .. } => {
                    if let Some(&a) = alias_to_alloc.get(obj_ref) {
                        loaded_slots.push((a, *slot));
                    }
                }
                SsaOp::StoreObjProp {
                    obj_ref, slot, val, ..
                }
                | SsaOp::StoreObjPropTransition {
                    obj_ref, slot, val, ..
                } => {
                    if let Some(&dst_alloc) = alias_to_alloc.get(obj_ref) {
                        mutated_slots.entry(dst_alloc).or_default().insert(*slot);
                        if let Some(&src_alloc) = alias_to_alloc.get(val) {
                            ref_edges.entry(dst_alloc).or_default().push(src_alloc);
                            slot_refs
                                .entry((dst_alloc, *slot))
                                .or_default()
                                .push(src_alloc);
                        }
                    } else if let Some(&src_alloc) = alias_to_alloc.get(val) {
                        runtime_escaped.insert(src_alloc);
                    }
                }
                _ => {
                    inst.op.visit_operands(|opnd| {
                        if let Some(&a) = alias_to_alloc.get(&opnd) {
                            runtime_escaped.insert(a);
                        }
                    });
                }
            }
        }
        b.term.visit_operands(|opnd| {
            if let Some(&a) = alias_to_alloc.get(&opnd) {
                runtime_escaped.insert(a);
            }
        });
    }
    // Any nested `AllocObj` loaded out of a container slot (`a.p`) becomes
    // reachable through an alias (e.g. `GuardShape(a.p)` -> `a.p.x = k`, or
    // `foo(a.p)`), so mark it `runtime_escaped` for this iteration; once Step A
    // forwards `a.p` and guard-folding cancels `GuardShape(BoxObj(b))`, a
    // subsequent fixpoint pass can still scalar-replace `b` if it truly never
    // escapes.
    for (a, slot) in loaded_slots {
        if let Some(nested) = slot_refs.get(&(a, slot)) {
            for &b in nested {
                runtime_escaped.insert(b);
            }
        }
    }
    propagate_escape(&mut runtime_escaped, &ref_edges);

    // 3. Step A: Virtual slot load forwarding on non-runtime-escaping `AllocObj`s.
    let mut rewrites: HashMap<ValId, ValId> = HashMap::default();
    for b in &func.blocks {
        let mut block_slots: HashMap<(ValId, u16), ValId> = HashMap::default();
        for inst in &b.insts {
            match &inst.op {
                SsaOp::AllocObj { slots, .. } if !runtime_escaped.contains(&inst.id) => {
                    for (idx, &sv) in slots.iter().enumerate() {
                        block_slots.insert((inst.id, idx as u16), resolve_rw(&rewrites, sv));
                    }
                }
                SsaOp::StoreObjProp {
                    obj_ref, slot, val, ..
                }
                | SsaOp::StoreObjPropTransition {
                    obj_ref, slot, val, ..
                } => {
                    if let Some(&a) = alias_to_alloc.get(obj_ref)
                        && !runtime_escaped.contains(&a)
                    {
                        block_slots.insert((a, *slot), resolve_rw(&rewrites, *val));
                    }
                }
                SsaOp::LoadObjProp { obj_ref, slot, .. } => {
                    if let Some(&a) = alias_to_alloc.get(obj_ref)
                        && !runtime_escaped.contains(&a)
                    {
                        if let Some(&cur) = block_slots.get(&(a, *slot)) {
                            rewrites.insert(inst.id, cur);
                        } else if !mutated_slots.get(&a).is_some_and(|m| m.contains(slot))
                            && let Some(init_vals) = alloc_slots.get(&a)
                            && let Some(&init_v) = init_vals.get(*slot as usize)
                        {
                            rewrites.insert(inst.id, resolve_rw(&rewrites, init_v));
                        }
                    }
                }
                _ => {}
            }
        }
    }

    if !rewrites.is_empty() {
        apply_rewrites(func, &rewrites);
        for b in &mut func.blocks {
            b.insts.retain(|inst| !rewrites.contains_key(&inst.id));
        }
    }

    // 4. Step B: Compute the exact post-rewrite `kept_allocs` set (including
    //    every remaining SSA operand use created by Step A forwarding, all
    //    remaining `LoadObjProp` targets, and all live `DeoptSnapshot` locals
    //    excluding `StoreObjPropTransition` deopts on dead allocations).
    let mut kept_allocs = runtime_escaped;
    let mut non_trans_deopts: HashSet<u32> = HashSet::default();
    let mut trans_deopts: Vec<(ValId, u32)> = Vec::new();
    for b in &func.blocks {
        for inst in &b.insts {
            match &inst.op {
                SsaOp::AllocObj { slots, .. } => {
                    for &sv in slots {
                        if let Some(&src_alloc) = alias_to_alloc.get(&sv) {
                            ref_edges.entry(inst.id).or_default().push(src_alloc);
                        }
                    }
                }
                SsaOp::BoxObj(_) => {}
                SsaOp::LoadObjProp { obj_ref, .. } => {
                    if let Some(&a) = alias_to_alloc.get(obj_ref) {
                        kept_allocs.insert(a);
                    }
                }
                SsaOp::StoreObjProp { obj_ref, val, .. } => {
                    if let Some(&dst_a) = alias_to_alloc.get(obj_ref) {
                        if let Some(&src_a) = alias_to_alloc.get(val) {
                            ref_edges.entry(dst_a).or_default().push(src_a);
                        }
                    } else if let Some(&src_a) = alias_to_alloc.get(val) {
                        kept_allocs.insert(src_a);
                    }
                }
                SsaOp::StoreObjPropTransition {
                    obj_ref,
                    val,
                    deopt,
                    ..
                } => {
                    if let Some(&dst_a) = alias_to_alloc.get(obj_ref) {
                        if let Some(&src_a) = alias_to_alloc.get(val) {
                            ref_edges.entry(dst_a).or_default().push(src_a);
                        }
                        trans_deopts.push((dst_a, deopt.0));
                    } else {
                        if let Some(&src_a) = alias_to_alloc.get(val) {
                            kept_allocs.insert(src_a);
                        }
                        non_trans_deopts.insert(deopt.0);
                    }
                }
                other => {
                    other.visit_operands(|opnd| {
                        if let Some(&a) = alias_to_alloc.get(&opnd) {
                            kept_allocs.insert(a);
                        }
                    });
                    if let Some(d) = inst_deopt_id(other) {
                        non_trans_deopts.insert(d.0);
                    }
                }
            }
        }
        b.term.visit_operands(|opnd| {
            if let Some(&a) = alias_to_alloc.get(&opnd) {
                kept_allocs.insert(a);
            }
        });
    }

    for d in &func.deopts {
        if non_trans_deopts.contains(&d.id.0) {
            for &(_, v) in &d.locals {
                if let Some(&a) = alias_to_alloc.get(&v) {
                    kept_allocs.insert(a);
                }
            }
        }
    }
    propagate_escape(&mut kept_allocs, &ref_edges);

    // Fixpoint: if a `StoreObjPropTransition`'s target `a` stays alive, that
    // transition stays alive, so its deopt locals stay alive too.
    loop {
        let mut added = false;
        for &(target_a, did) in &trans_deopts {
            if kept_allocs.contains(&target_a)
                && non_trans_deopts.insert(did)
                && let Some(d) = func.deopts.get(did as usize)
            {
                for &(_, v) in &d.locals {
                    if let Some(&a) = alias_to_alloc.get(&v)
                        && kept_allocs.insert(a)
                    {
                        added = true;
                    }
                }
            }
        }
        if !added {
            break;
        }
        propagate_escape(&mut kept_allocs, &ref_edges);
    }

    let dead_allocs: HashSet<ValId> = alloc_slots
        .keys()
        .copied()
        .filter(|a| !kept_allocs.contains(a))
        .collect();
    if dead_allocs.is_empty() {
        return;
    }

    for b in &mut func.blocks {
        b.insts.retain(|inst| match inst.op {
            SsaOp::AllocObj { .. } => !dead_allocs.contains(&inst.id),
            SsaOp::BoxObj(obj_ref) => !alias_to_alloc
                .get(&obj_ref)
                .is_some_and(|a| dead_allocs.contains(a)),
            SsaOp::StoreObjProp { obj_ref, .. } | SsaOp::StoreObjPropTransition { obj_ref, .. } => {
                !alias_to_alloc
                    .get(&obj_ref)
                    .is_some_and(|a| dead_allocs.contains(a))
            }
            _ => true,
        });
    }
}

fn propagate_escape(escaped: &mut HashSet<ValId>, edges: &HashMap<ValId, Vec<ValId>>) {
    let mut wl: Vec<ValId> = escaped.iter().copied().collect();
    while let Some(a) = wl.pop() {
        if let Some(targets) = edges.get(&a) {
            for &t in targets {
                if escaped.insert(t) {
                    wl.push(t);
                }
            }
        }
    }
}

fn resolve_rw(rewrites: &HashMap<ValId, ValId>, mut v: ValId) -> ValId {
    while let Some(&next) = rewrites.get(&v) {
        if next == v {
            break;
        }
        v = next;
    }
    v
}

fn apply_rewrites(func: &mut SsaFunc, rewrites: &HashMap<ValId, ValId>) {
    let map = |v: ValId| resolve_rw(rewrites, v);
    for b in &mut func.blocks {
        for inst in &mut b.insts {
            inst.op.map_operands(map);
        }
        b.term.map_operands(map);
    }
    for d in &mut func.deopts {
        for (_, v) in &mut d.locals {
            *v = map(*v);
        }
    }
}

/// Removes blocks unreachable from `BlockId(0)` and compacts remaining
/// [`BlockId`]s densely (`0..blocks.len()`).
fn prune_unreachable_blocks(func: &mut SsaFunc) {
    let rpo = compute_rpo(func);
    if rpo.len() == func.blocks.len() {
        return;
    }
    let keep: HashSet<BlockId> = rpo.iter().copied().collect();
    let mut old_to_new: HashMap<BlockId, BlockId> = HashMap::default();
    let mut new_blocks = Vec::with_capacity(keep.len());
    for b in &func.blocks {
        if keep.contains(&b.id) {
            let nid = BlockId(new_blocks.len() as u32);
            old_to_new.insert(b.id, nid);
            let mut nb = b.clone();
            nb.id = nid;
            new_blocks.push(nb);
        }
    }
    for b in &mut new_blocks {
        match &mut b.term {
            SsaTerm::Jump { target, .. } => *target = old_to_new[target],
            SsaTerm::Branch {
                then_bb, else_bb, ..
            } => {
                *then_bb = old_to_new[then_bb];
                *else_bb = old_to_new[else_bb];
            }
            SsaTerm::Return(_) | SsaTerm::Deopt(_) => {}
        }
    }
    func.blocks = new_blocks;
}

fn remap_op_deopt(op: &mut SsaOp, map: &HashMap<DeoptId, DeoptId>) {
    let remap = |d: &mut DeoptId| {
        if let Some(&nd) = map.get(d) {
            *d = nd;
        }
    };
    match op {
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
        | SsaOp::ArrayPush { deopt, .. } => remap(deopt),
        _ => {}
    }
}

/// General Loop Unswitching: splits a small natural loop (`<= 16` blocks)
/// containing an internal branch on a loop-invariant condition (e.g. a hoisted
/// `IsCallee` check or feature flag) into two specialized loops (`then` vs
/// `else`), enabling LICM and register promotion on each branch independently.
pub fn opt_unswitch(func: &mut SsaFunc) -> bool {
    let dom = DomTree::compute(func);
    let mut loops = find_natural_loops(func, &dom);
    loops.sort_by_key(|lp| (lp.blocks.len(), lp.header.0));

    let mut const_vals: HashSet<ValId> = HashSet::default();
    for b in &func.blocks {
        for inst in &b.insts {
            if matches!(
                inst.op,
                SsaOp::ConstI32(_) | SsaOp::ConstF64(_) | SsaOp::ConstBool(_) | SsaOp::ConstBits(_)
            ) {
                const_vals.insert(inst.id);
            }
        }
    }

    for lp in loops {
        if lp.blocks.len() > 16 {
            continue;
        }
        let mut defined_in_loop: HashSet<ValId> = HashSet::default();
        for &bb in &lp.blocks {
            for &(p, _) in &func.blocks[bb.0 as usize].params {
                defined_in_loop.insert(p);
            }
            for inst in &func.blocks[bb.0 as usize].insts {
                defined_in_loop.insert(inst.id);
            }
        }

        // Find an internal loop branch whose condition is loop-invariant.
        let mut br_candidate: Option<(BlockId, ValId)> = None;
        let mut sorted_bbs: Vec<BlockId> = lp.blocks.iter().copied().collect();
        sorted_bbs.sort();
        for &bb in &sorted_bbs {
            if let SsaTerm::Branch {
                cond,
                then_bb,
                else_bb,
                ..
            } = func.blocks[bb.0 as usize].term
                && !defined_in_loop.contains(&cond)
                && !const_vals.contains(&cond)
                && lp.blocks.contains(&then_bb)
                && lp.blocks.contains(&else_bb)
            {
                br_candidate = Some((bb, cond));
                break;
            }
        }
        let Some((br_bb, cond)) = br_candidate else {
            continue;
        };

        // Require a single exit block reachable exclusively from `lp.header`.
        let mut exit_bb_opt: Option<BlockId> = None;
        let mut exits_ok = true;
        for &bb in &sorted_bbs {
            for succ in func.blocks[bb.0 as usize].term.successors() {
                if !lp.blocks.contains(&succ) {
                    if bb != lp.header {
                        exits_ok = false;
                        break;
                    }
                    match exit_bb_opt {
                        None => exit_bb_opt = Some(succ),
                        Some(prev) if prev == succ => {}
                        Some(_) => {
                            exits_ok = false;
                            break;
                        }
                    }
                }
            }
            if !exits_ok {
                break;
            }
        }
        let Some(exit_bb) = exit_bb_opt.filter(|_| exits_ok) else {
            continue;
        };
        if dom.preds[exit_bb.0 as usize] != vec![lp.header] {
            continue;
        }

        // Collect all loop-defined values used outside `lp`; require them to be
        // `lp.header` block params so we can cleanly phi-merge them at `exit_bb`.
        let header_param_types: HashMap<ValId, SsaType> = func.blocks[lp.header.0 as usize]
            .params
            .iter()
            .copied()
            .collect();
        let mut live_out: Vec<(ValId, SsaType)> = Vec::new();
        let mut live_out_seen: HashSet<ValId> = HashSet::default();
        let mut outside_uses_ok = true;
        for b in &func.blocks {
            if lp.blocks.contains(&b.id) {
                continue;
            }
            let mut check = |v: ValId| {
                if defined_in_loop.contains(&v) {
                    if let Some(&ty) = header_param_types.get(&v) {
                        if live_out_seen.insert(v) {
                            live_out.push((v, ty));
                        }
                    } else {
                        outside_uses_ok = false;
                    }
                }
            };
            for inst in &b.insts {
                inst.op.visit_operands(&mut check);
            }
            b.term.visit_operands(&mut check);
        }
        if !outside_uses_ok {
            continue;
        }

        // Convert live-out header params into explicit block params on `exit_bb`.
        if !live_out.is_empty() {
            let mut out_rw: HashMap<ValId, ValId> = HashMap::default();
            let mut extra_args: Vec<ValId> = Vec::with_capacity(live_out.len());
            for &(v, ty) in &live_out {
                let ep = func.add_block_param(exit_bb, ty);
                out_rw.insert(v, ep);
                extra_args.push(v);
            }
            for b in &mut func.blocks {
                if lp.blocks.contains(&b.id) {
                    continue;
                }
                let map = |v: ValId| out_rw.get(&v).copied().unwrap_or(v);
                for inst in &mut b.insts {
                    inst.op.map_operands(map);
                }
                b.term.map_operands(map);
            }
            if let SsaTerm::Branch {
                then_bb,
                then_args,
                else_bb,
                else_args,
                ..
            } = &mut func.blocks[lp.header.0 as usize].term
            {
                if *then_bb == exit_bb {
                    then_args.extend_from_slice(&extra_args);
                }
                if *else_bb == exit_bb {
                    else_args.extend_from_slice(&extra_args);
                }
            }
        }

        // Clone all blocks of `lp` into a dedicated `else` loop copy.
        let mut bb_map: HashMap<BlockId, BlockId> = HashMap::default();
        let mut val_map: HashMap<ValId, ValId> = HashMap::default();
        let mut deopt_map: HashMap<DeoptId, DeoptId> = HashMap::default();

        for &bb in &sorted_bbs {
            let is_hdr = func.blocks[bb.0 as usize].is_loop_header;
            let nbb = func.new_block(is_hdr);
            bb_map.insert(bb, nbb);
            let old_params = func.blocks[bb.0 as usize].params.clone();
            for (p, ty) in old_params {
                let np = func.add_block_param(nbb, ty);
                val_map.insert(p, np);
            }
            let old_ids: Vec<(ValId, Option<DeoptId>)> = func.blocks[bb.0 as usize]
                .insts
                .iter()
                .map(|i| (i.id, inst_deopt_id(&i.op)))
                .collect();
            for (vid, did) in old_ids {
                val_map.insert(vid, func.alloc_val());
                if let Some(d) = did
                    && let Some(snap) = func.deopts.get(d.0 as usize).cloned()
                {
                    let nd = func.add_deopt(snap.reason, snap.resume_site, snap.locals);
                    deopt_map.insert(d, nd);
                }
            }
        }

        let map_v = |v: ValId| val_map.get(&v).copied().unwrap_or(v);
        let map_b = |b: BlockId| bb_map.get(&b).copied().unwrap_or(b);

        for &nd in deopt_map.values() {
            if let Some(snap) = func.deopts.get_mut(nd.0 as usize) {
                for (_, v) in &mut snap.locals {
                    *v = map_v(*v);
                }
            }
        }

        for &bb in &sorted_bbs {
            let nbb = bb_map[&bb];
            let cloned_insts: Vec<SsaInst> = func.blocks[bb.0 as usize]
                .insts
                .iter()
                .map(|inst| {
                    let mut op = inst.op.clone();
                    op.map_operands(map_v);
                    remap_op_deopt(&mut op, &deopt_map);
                    SsaInst {
                        id: val_map[&inst.id],
                        ty: inst.ty,
                        op,
                    }
                })
                .collect();
            let mut cloned_term = func.blocks[bb.0 as usize].term.clone();
            cloned_term.map_operands(map_v);
            match &mut cloned_term {
                SsaTerm::Jump { target, .. } => *target = map_b(*target),
                SsaTerm::Branch {
                    then_bb, else_bb, ..
                } => {
                    *then_bb = map_b(*then_bb);
                    *else_bb = map_b(*else_bb);
                }
                SsaTerm::Deopt(d) => {
                    if let Some(&nd) = deopt_map.get(d) {
                        *d = nd;
                    }
                }
                SsaTerm::Return(_) => {}
            }
            func.blocks[nbb.0 as usize].insts = cloned_insts;
            func.blocks[nbb.0 as usize].term = cloned_term;
        }

        // Specialize original loop (`then`) and cloned loop (`else`).
        if let SsaTerm::Branch {
            then_bb, then_args, ..
        } = func.blocks[br_bb.0 as usize].term.clone()
        {
            func.blocks[br_bb.0 as usize].term = SsaTerm::Jump {
                target: then_bb,
                args: then_args,
            };
        }
        let cloned_br_bb = bb_map[&br_bb];
        if let SsaTerm::Branch {
            else_bb, else_args, ..
        } = func.blocks[cloned_br_bb.0 as usize].term.clone()
        {
            func.blocks[cloned_br_bb.0 as usize].term = SsaTerm::Jump {
                target: else_bb,
                args: else_args,
            };
        }

        // Split preheader with dedicated empty preheaders for both loops so
        // downstream `opt_licm` / `opt_bce` / `opt_promote_loop_env` see clean
        // unique-preheader natural loops.
        let init_args = match func.blocks[lp.preheader.0 as usize].term.clone() {
            SsaTerm::Jump { args, .. } => args,
            _ => unreachable!(),
        };
        let pre_then = func.new_block(false);
        let pre_else = func.new_block(false);
        func.blocks[pre_then.0 as usize].term = SsaTerm::Jump {
            target: lp.header,
            args: init_args.clone(),
        };
        func.blocks[pre_else.0 as usize].term = SsaTerm::Jump {
            target: bb_map[&lp.header],
            args: init_args,
        };
        func.blocks[lp.preheader.0 as usize].term = SsaTerm::Branch {
            cond,
            then_bb: pre_then,
            then_args: Vec::new(),
            else_bb: pre_else,
            else_args: Vec::new(),
        };

        prune_unreachable_blocks(func);
        return true;
    }

    false
}

/// Loop-carried `EnvSlot` scalar promotion: for a call-free, deopt-free
/// counted loop that loads and updates a single loop-invariant closure upvalue
/// (`LoadEnvSlot` -> `GuardNumber` -> arithmetic -> `BoxF64` -> `StoreEnvSlot`),
/// promotes the upvalue into an unboxed `Float64` loop phi and writes it back
/// once on loop exit (guarded against 0-trip execution so TDZ/type semantics
/// remain exact).
pub fn opt_promote_loop_env(func: &mut SsaFunc) -> bool {
    let dom = DomTree::compute(func);
    let mut loops = find_natural_loops(func, &dom);
    loops.sort_by_key(|lp| (lp.blocks.len(), lp.header.0));

    let mut defs: HashMap<ValId, SsaOp> = HashMap::default();
    for b in &func.blocks {
        for inst in &b.insts {
            defs.insert(inst.id, inst.op.clone());
        }
    }

    for lp in loops {
        let mut defined_in_loop: HashSet<ValId> = HashSet::default();
        for &bb in &lp.blocks {
            for &(p, _) in &func.blocks[bb.0 as usize].params {
                defined_in_loop.insert(p);
            }
            for inst in &func.blocks[bb.0 as usize].insts {
                defined_in_loop.insert(inst.id);
            }
        }

        // Require a call-free loop whose header branches `(body_bb, exit_bb)`
        // on `I32Cmp { cc: Lt, lhs: iv, rhs: limit }`.
        let mut has_call = false;
        let mut env_loads: Vec<(BlockId, usize, ValId, ValId, u16)> = Vec::new();
        let mut env_stores: Vec<(BlockId, usize, ValId, ValId, u16, ValId)> = Vec::new();
        for &bb in &lp.blocks {
            for (idx, inst) in func.blocks[bb.0 as usize].insts.iter().enumerate() {
                if inst.op.write_alias() == AliasClass::HeapAny
                    || inst.op.read_alias() == AliasClass::HeapAny
                {
                    has_call = true;
                    break;
                }
                match inst.op {
                    SsaOp::LoadEnvSlot { env_ref, slot, .. } => {
                        env_loads.push((bb, idx, inst.id, env_ref, slot));
                    }
                    SsaOp::StoreEnvSlot {
                        env_ref, slot, val, ..
                    } => {
                        env_stores.push((bb, idx, inst.id, env_ref, slot, val));
                    }
                    _ => {}
                }
            }
            if has_call {
                break;
            }
        }
        if has_call || env_loads.len() != 1 || env_stores.len() != 1 {
            continue;
        }

        let (ld_bb, ld_idx, ld_id, env_ref, slot) = env_loads[0];
        let (st_bb, st_idx, st_id, st_env_ref, st_slot, store_val) = env_stores[0];
        if env_ref != st_env_ref
            || slot != st_slot
            || defined_in_loop.contains(&env_ref)
            || ld_bb != st_bb
            || ld_idx >= st_idx
            || !lp.tails.iter().all(|&t| dom.dominates(ld_bb, t))
        {
            continue;
        }

        // Soundness: if `ld_bb` lies inside any inner backedge loop contained
        // in `lp` (even one without a unique preheader), the env update runs
        // multiple times per outer iteration and cannot be hoisted to `lp`.
        let mut in_inner_loop = false;
        for &bb in &lp.blocks {
            for succ in func.blocks[bb.0 as usize].term.successors() {
                if succ != lp.header && lp.blocks.contains(&succ) && dom.dominates(succ, bb) {
                    let mut inner: HashSet<BlockId> = HashSet::default();
                    inner.insert(succ);
                    let mut wl = vec![bb];
                    while let Some(cur) = wl.pop() {
                        if inner.insert(cur) {
                            for &pred in &dom.preds[cur.0 as usize] {
                                if !inner.contains(&pred) {
                                    wl.push(pred);
                                }
                            }
                        }
                    }
                    if inner.contains(&ld_bb) {
                        in_inner_loop = true;
                        break;
                    }
                }
            }
            if in_inner_loop {
                break;
            }
        }
        if in_inner_loop {
            continue;
        }

        // Verify `ld_id` feeds a single `GuardNumber` and `store_val` is `BoxF64(next_f64)`.
        let SsaOp::BoxF64(next_f64) = defs.get(&store_val).cloned().unwrap_or(SsaOp::ConstI32(0))
        else {
            continue;
        };
        let mut ld_uses: Vec<(BlockId, ValId, &SsaOp)> = Vec::new();
        let mut ld_used_in_term = false;
        for b in &func.blocks {
            for inst in &b.insts {
                let mut hits = 0usize;
                inst.op.visit_operands(|v| {
                    if v == ld_id {
                        hits += 1;
                    }
                });
                if hits > 0 {
                    ld_uses.push((b.id, inst.id, &inst.op));
                }
            }
            b.term.visit_operands(|v| {
                if v == ld_id {
                    ld_used_in_term = true;
                }
            });
        }
        if ld_used_in_term || ld_uses.len() != 1 {
            continue;
        }
        let (gn_bb, gn_id, gn_op) = ld_uses[0];
        if gn_bb != ld_bb || !matches!(gn_op, SsaOp::GuardNumber { val, .. } if *val == ld_id) {
            continue;
        }

        // Soundness: no other instruction inside `lp` may deopt (otherwise an
        // in-loop deopt could observe a stale `env[slot]` before writeback).
        let mut other_deopt = false;
        for &bb in &lp.blocks {
            for inst in &func.blocks[bb.0 as usize].insts {
                if inst.id != ld_id
                    && inst.id != gn_id
                    && inst.id != st_id
                    && inst_deopt_id(&inst.op).is_some()
                {
                    other_deopt = true;
                    break;
                }
            }
            if other_deopt {
                break;
            }
        }
        if other_deopt {
            continue;
        }

        // Inspect loop header exit branch: require single exit `exit_bb` with
        // `I32Cmp { cc: Lt, lhs: iv_val, rhs: limit_val }`.
        let SsaTerm::Branch {
            cond: hdr_cond,
            then_bb: hdr_then,
            then_args: hdr_then_args,
            else_bb: hdr_else,
            else_args: hdr_else_args,
        } = func.blocks[lp.header.0 as usize].term.clone()
        else {
            continue;
        };
        if !lp.blocks.contains(&hdr_then) || lp.blocks.contains(&hdr_else) {
            continue;
        }
        let exit_bb = hdr_else;
        let Some(SsaOp::I32Cmp {
            cc: CmpOp::Lt,
            lhs: iv_val,
            rhs: limit_val,
        }) = defs.get(&hdr_cond).cloned()
        else {
            continue;
        };
        if defined_in_loop.contains(&limit_val) {
            continue;
        }
        let Some(iv_pidx) = func.blocks[lp.header.0 as usize]
            .params
            .iter()
            .position(|&(p, _)| p == iv_val)
        else {
            continue;
        };
        let SsaTerm::Jump { args: pre_args, .. } =
            func.blocks[lp.preheader.0 as usize].term.clone()
        else {
            continue;
        };
        let Some(&init_iv) = pre_args.get(iv_pidx) else {
            continue;
        };

        // Determine if the loop is statically guaranteed non-empty (`init_c < lim_c`).
        let guaranteed_non_empty = matches!(
            (defs.get(&init_iv), defs.get(&limit_val)),
            (Some(SsaOp::ConstI32(a)), Some(SsaOp::ConstI32(b))) if a < b
        );
        if !guaranteed_non_empty {
            // For dynamic bounds we could guard with `init_iv < limit_val`; require
            // exit_bb to only take params (or no outside uses of header params) if
            // branching around the loop. Keep dynamic case simple and exact.
            let mut has_direct_hdr_use = false;
            let hdr_set: HashSet<ValId> = func.blocks[lp.header.0 as usize]
                .params
                .iter()
                .map(|&(p, _)| p)
                .collect();
            for b in &func.blocks {
                if lp.blocks.contains(&b.id) {
                    continue;
                }
                for inst in &b.insts {
                    inst.op.visit_operands(|v| {
                        if hdr_set.contains(&v) {
                            has_direct_hdr_use = true;
                        }
                    });
                }
                b.term.visit_operands(|v| {
                    if hdr_set.contains(&v) {
                        has_direct_hdr_use = true;
                    }
                });
            }
            if has_direct_hdr_use {
                continue;
            }
        }

        // Create `init_bb` if we need a dynamic non-empty guard, else emit
        // directly in `lp.preheader`.
        let init_bb = if guaranteed_non_empty {
            lp.preheader
        } else {
            let ib = func.new_block(false);
            let pre_cmp = func.emit(
                lp.preheader,
                SsaType::Bool,
                SsaOp::I32Cmp {
                    cc: CmpOp::Lt,
                    lhs: init_iv,
                    rhs: limit_val,
                },
            );
            // Map exit_args through `pre_args` for the 0-iteration bypass edge.
            let hdr_param_map: HashMap<ValId, ValId> = func.blocks[lp.header.0 as usize]
                .params
                .iter()
                .zip(pre_args.iter())
                .map(|(&(p, _), &a)| (p, a))
                .collect();
            let bypass_exit_args: Vec<ValId> = hdr_else_args
                .iter()
                .map(|&a| hdr_param_map.get(&a).copied().unwrap_or(a))
                .collect();
            func.blocks[lp.preheader.0 as usize].term = SsaTerm::Branch {
                cond: pre_cmp,
                then_bb: ib,
                then_args: Vec::new(),
                else_bb: exit_bb,
                else_args: bypass_exit_args,
            };
            func.blocks[ib.0 as usize].term = SsaTerm::Jump {
                target: lp.header,
                args: pre_args.clone(),
            };
            ib
        };

        // Hoist `LoadEnvSlot` + `GuardNumber` to `init_bb`.
        let d_ld = func.add_deopt(deopt_reason::PARAM_TYPE, 0, Vec::new());
        let v_init_any = func.emit(
            init_bb,
            SsaType::Any,
            SsaOp::LoadEnvSlot {
                env_ref,
                slot,
                deopt: d_ld,
            },
        );
        let d_gn = func.add_deopt(deopt_reason::PARAM_TYPE, 0, Vec::new());
        let v_init_f64 = func.emit(
            init_bb,
            SsaType::Float64,
            SsaOp::GuardNumber {
                val: v_init_any,
                deopt: d_gn,
            },
        );

        // Add unboxed `Float64` phi to `lp.header` and wire preheader + back-edges.
        let phi_f64 = func.add_block_param(lp.header, SsaType::Float64);
        if let SsaTerm::Jump { args, .. } = &mut func.blocks[init_bb.0 as usize].term {
            args.push(v_init_f64);
        }
        for &tail in &lp.tails {
            match &mut func.blocks[tail.0 as usize].term {
                SsaTerm::Jump { target, args } if *target == lp.header => args.push(next_f64),
                SsaTerm::Branch {
                    then_bb,
                    then_args,
                    else_bb,
                    else_args,
                    ..
                } => {
                    if *then_bb == lp.header {
                        then_args.push(next_f64);
                    }
                    if *else_bb == lp.header {
                        else_args.push(next_f64);
                    }
                }
                _ => {}
            }
        }

        // Rewrite all uses of `gn_id` to `phi_f64`, and remove `ld_id`, `gn_id`, `st_id`.
        let mut rw: HashMap<ValId, ValId> = HashMap::default();
        rw.insert(gn_id, phi_f64);
        apply_rewrites(func, &rw);
        func.blocks[ld_bb.0 as usize]
            .insts
            .retain(|i| i.id != ld_id && i.id != gn_id && i.id != st_id);

        // Emit writeback block `wb_bb` on `lp.header -> exit_bb` edge.
        let wb_bb = func.new_block(false);
        let wb_any = func.emit(wb_bb, SsaType::Any, SsaOp::BoxF64(phi_f64));
        let d_wb = func.add_deopt(deopt_reason::PARAM_TYPE, 0, Vec::new());
        func.emit(
            wb_bb,
            SsaType::Bool,
            SsaOp::StoreEnvSlot {
                env_ref,
                slot,
                val: wb_any,
                deopt: d_wb,
            },
        );

        // Also sink dead `BoxF64(next_f64)` loop-carried return phis: any
        // `lp.header` param that receives `store_val` on every back-edge and
        // has ZERO uses inside `lp` equals `wb_any` on loop exit!
        let mut sink_rw: HashMap<ValId, ValId> = HashMap::default();
        let mut dead_hdr_pidxs: HashSet<usize> = HashSet::default();
        let hdr_params_snapshot = func.blocks[lp.header.0 as usize].params.clone();
        for (p_idx, &(pid, pty)) in hdr_params_snapshot.iter().enumerate() {
            if pty != SsaType::Any || pid == phi_f64 {
                continue;
            }
            let all_back_match = lp
                .tails
                .iter()
                .all(|&t| match &func.blocks[t.0 as usize].term {
                    SsaTerm::Jump { target, args } if *target == lp.header => {
                        args.get(p_idx) == Some(&store_val)
                    }
                    SsaTerm::Branch {
                        then_bb,
                        then_args,
                        else_bb,
                        else_args,
                        ..
                    } => {
                        (*then_bb != lp.header || then_args.get(p_idx) == Some(&store_val))
                            && (*else_bb != lp.header || else_args.get(p_idx) == Some(&store_val))
                    }
                    _ => false,
                });
            if !all_back_match {
                continue;
            }
            let mut used_in_loop = false;
            for &bb in &lp.blocks {
                for inst in &func.blocks[bb.0 as usize].insts {
                    inst.op.visit_operands(|v| {
                        if v == pid {
                            used_in_loop = true;
                        }
                    });
                }
                if bb != lp.header {
                    func.blocks[bb.0 as usize].term.visit_operands(|v| {
                        if v == pid {
                            used_in_loop = true;
                        }
                    });
                }
            }
            if !used_in_loop {
                sink_rw.insert(pid, wb_any);
                if guaranteed_non_empty {
                    dead_hdr_pidxs.insert(p_idx);
                }
            }
        }

        let wb_exit_args: Vec<ValId> = hdr_else_args
            .iter()
            .map(|&a| sink_rw.get(&a).copied().unwrap_or(a))
            .collect();
        if !sink_rw.is_empty() && guaranteed_non_empty {
            for b in &mut func.blocks {
                if lp.blocks.contains(&b.id) || b.id == wb_bb {
                    continue;
                }
                let map = |v: ValId| sink_rw.get(&v).copied().unwrap_or(v);
                for inst in &mut b.insts {
                    inst.op.map_operands(map);
                }
                b.term.map_operands(map);
            }
        }
        if !dead_hdr_pidxs.is_empty() {
            let mut deopt_uses: HashSet<ValId> = HashSet::default();
            for d in &func.deopts {
                for &(_, v) in &d.locals {
                    deopt_uses.insert(v);
                }
            }
            dead_hdr_pidxs.retain(|&idx| !deopt_uses.contains(&hdr_params_snapshot[idx].0));
            if !dead_hdr_pidxs.is_empty() {
                let mut i = 0usize;
                func.blocks[lp.header.0 as usize].params.retain(|_| {
                    let keep = !dead_hdr_pidxs.contains(&i);
                    i += 1;
                    keep
                });
                if let SsaTerm::Jump { args, .. } = &mut func.blocks[init_bb.0 as usize].term {
                    let mut j = 0usize;
                    args.retain(|_| {
                        let keep = !dead_hdr_pidxs.contains(&j);
                        j += 1;
                        keep
                    });
                }
                for &tail in &lp.tails {
                    match &mut func.blocks[tail.0 as usize].term {
                        SsaTerm::Jump { target, args } if *target == lp.header => {
                            let mut j = 0usize;
                            args.retain(|_| {
                                let keep = !dead_hdr_pidxs.contains(&j);
                                j += 1;
                                keep
                            });
                        }
                        SsaTerm::Branch {
                            then_bb,
                            then_args,
                            else_bb,
                            else_args,
                            ..
                        } => {
                            if *then_bb == lp.header {
                                let mut j = 0usize;
                                then_args.retain(|_| {
                                    let keep = !dead_hdr_pidxs.contains(&j);
                                    j += 1;
                                    keep
                                });
                            }
                            if *else_bb == lp.header {
                                let mut j = 0usize;
                                else_args.retain(|_| {
                                    let keep = !dead_hdr_pidxs.contains(&j);
                                    j += 1;
                                    keep
                                });
                            }
                        }
                        _ => {}
                    }
                }
            }
        }
        func.blocks[wb_bb.0 as usize].term = SsaTerm::Jump {
            target: exit_bb,
            args: wb_exit_args,
        };
        func.blocks[lp.header.0 as usize].term = SsaTerm::Branch {
            cond: hdr_cond,
            then_bb: hdr_then,
            then_args: hdr_then_args,
            else_bb: wb_bb,
            else_args: Vec::new(),
        };

        return true;
    }

    false
}
