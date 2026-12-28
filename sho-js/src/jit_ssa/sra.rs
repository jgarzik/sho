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

use crate::fxhash::{FxHashMap as HashMap, FxHashSet as HashSet};
use crate::jit_ssa::ir::{SsaFunc, SsaOp, ValId};
use crate::jit_ssa::opt::inst_deopt_id;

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

    // 2. Build the escape graph (`container_alloc -> stored_alloc`) and initial
    //    `runtime_escaped` set (ignoring `DeoptSnapshot`s for Step 1 load
    //    forwarding, because a deopt exits the SSA function and never returns).
    let mut runtime_escaped: HashSet<ValId> = HashSet::default();
    let mut ref_edges: HashMap<ValId, Vec<ValId>> = HashMap::default();
    let mut mutated_slots: HashMap<ValId, HashSet<u16>> = HashMap::default();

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
                SsaOp::LoadObjProp { .. } => {}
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

    // 4. Step B: Compute full `deopt_escaped` set (including all currently live
    //    `DeoptSnapshot` locals) and remaining `LoadObjProp` targets.
    let mut live_deopts: HashSet<u32> = HashSet::default();
    let mut has_remaining_load: HashSet<ValId> = HashSet::default();
    for b in &func.blocks {
        for inst in &b.insts {
            if let Some(d) = inst_deopt_id(&inst.op) {
                live_deopts.insert(d.0);
            }
            if let SsaOp::LoadObjProp { obj_ref, .. } = inst.op
                && let Some(&a) = alias_to_alloc.get(&obj_ref)
            {
                has_remaining_load.insert(a);
            }
        }
    }

    let mut deopt_escaped = runtime_escaped;
    for d in &func.deopts {
        if live_deopts.contains(&d.id.0) {
            for &(_, v) in &d.locals {
                if let Some(&a) = alias_to_alloc.get(&v) {
                    deopt_escaped.insert(a);
                }
            }
        }
    }
    propagate_escape(&mut deopt_escaped, &ref_edges);

    let dead_allocs: HashSet<ValId> = alloc_slots
        .keys()
        .copied()
        .filter(|a| !deopt_escaped.contains(a) && !has_remaining_load.contains(a))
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
