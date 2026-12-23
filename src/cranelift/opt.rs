//! Module-wide static optimization analysis for Cranelift WebAssembly lowering:
//! - Immutable local `funcref` table analysis for constant-index `call_indirect`
//!   devirtualization.
//! - Small acyclic pure-leaf function detection for zero-fuel-change inlining.
//! - Remaining-call and indirect-table pre-scans to preserve SSA register-cached
//!   `fuel_var` whenever all calls in a function are devirtualized and inlined.

use std::collections::HashMap;

use crate::binary::{ElemItems, ElemMode, ExportKind, Instr, RefType};
use crate::validate::ValidatedModule;

/// Maximum instruction count of a pure leaf local function eligible for
/// compile-time inlining in Cranelift.
const MAX_INLINE_LEAF_INSTRS: usize = 48;
/// Maximum local variable count of a pure leaf local function eligible for inlining.
const MAX_INLINE_LEAF_LOCALS: usize = 16;
/// Maximum static table size tracked for immutable-table devirtualization.
const MAX_STATIC_TABLE_ELEMS: usize = 4096;

/// Pre-scans `body` to check whether the function makes any calls (requiring a
/// prologue fuel check to bound recursion; pure leaf acyclic functions need none).
pub(super) fn is_non_leaf(body: &[Instr]) -> bool {
    body.iter().any(|i| {
        matches!(
            i,
            Instr::Call(_)
                | Instr::CallIndirect { .. }
                | Instr::ReturnCall(_)
                | Instr::ReturnCallIndirect { .. }
        )
    })
}

/// Pre-scans `body` to check whether the function contains any `loop` header.
pub(super) fn has_loops(body: &[Instr]) -> bool {
    body.iter().any(|i| matches!(i, Instr::Loop(_)))
}

/// Module-wide static optimization facts computed once per Cranelift compile:
/// - `static_tables`: local non-exported, never-mutated `funcref` tables with
///   statically resolved initial function indices for `call_indirect` devirtualization.
/// - `inlineable_leaves`: local acyclic leaf functions (`!non_leaf && !has_loops`,
///   no runtime-helper bulk memory ops) safe to inline with exact 1:1 fuel parity.
pub(super) struct ModuleOptInfo {
    static_tables: HashMap<u32, Vec<Option<u32>>>,
    inlineable_leaves: Vec<bool>,
}

impl ModuleOptInfo {
    pub(super) fn empty() -> Self {
        Self {
            static_tables: HashMap::new(),
            inlineable_leaves: Vec::new(),
        }
    }

    pub(super) fn analyze(validated: &ValidatedModule) -> Self {
        let module = validated.module();
        let num_imported_tables = validated.num_imported_tables() as u32;

        // 1. Identify local pure-leaf functions eligible for zero-fuel-change inlining.
        let inlineable_leaves: Vec<bool> = module
            .codes
            .iter()
            .map(|body| {
                body.body.len() <= MAX_INLINE_LEAF_INSTRS
                    && body.locals.len() <= MAX_INLINE_LEAF_LOCALS
                    && !is_non_leaf(&body.body)
                    && !has_loops(&body.body)
                    && !body.body.iter().any(|i| {
                        matches!(
                            i,
                            Instr::MemoryGrow(_)
                                | Instr::MemoryCopy { .. }
                                | Instr::MemoryFill(_)
                                | Instr::MemoryInit { .. }
                                | Instr::DataDrop(_)
                        )
                    })
            })
            .collect();

        // 2. Identify local tables that are never exported and never mutated.
        let mut exported_tables: Vec<u32> = Vec::new();
        for exp in &module.exports {
            if exp.kind == ExportKind::Table {
                exported_tables.push(exp.index);
            }
        }
        let mut mutated_tables: Vec<u32> = Vec::new();
        for body in &module.codes {
            for instr in &body.body {
                match *instr {
                    Instr::TableSet(t) | Instr::TableGrow(t) | Instr::TableFill(t) => {
                        mutated_tables.push(t);
                    }
                    Instr::TableCopy { dst, .. } => mutated_tables.push(dst),
                    Instr::TableInit { table_idx, .. } => mutated_tables.push(table_idx),
                    _ => {}
                }
            }
        }

        let mut static_tables: HashMap<u32, Vec<Option<u32>>> = HashMap::new();
        for (local_t, tdef) in module.tables.iter().enumerate() {
            let tidx = num_imported_tables + local_t as u32;
            if tdef.ty.elem_type != RefType::FUNCREF
                || tdef.ty.limits.is_64
                || tdef.ty.limits.min > MAX_STATIC_TABLE_ELEMS as u64
                || tdef.init.is_some()
                || exported_tables.contains(&tidx)
                || mutated_tables.contains(&tidx)
            {
                continue;
            }
            static_tables.insert(tidx, vec![None; tdef.ty.limits.min as usize]);
        }

        if !static_tables.is_empty() {
            let mut disqualified: Vec<u32> = Vec::new();
            for seg in &module.elements {
                let ElemMode::Active { table_idx, offset } = &seg.mode else {
                    continue;
                };
                let Some(slots) = static_tables.get_mut(table_idx) else {
                    continue;
                };
                let off_i32 = match offset.as_slice() {
                    [Instr::I32Const(v)] | [Instr::I32Const(v), Instr::End] if *v >= 0 => {
                        *v as usize
                    }
                    _ => {
                        disqualified.push(*table_idx);
                        continue;
                    }
                };
                match &seg.items {
                    ElemItems::FuncIndices(funcs) => {
                        let Some(end) = off_i32.checked_add(funcs.len()) else {
                            disqualified.push(*table_idx);
                            continue;
                        };
                        if end > slots.len() {
                            disqualified.push(*table_idx);
                            continue;
                        }
                        for (i, &fidx) in funcs.iter().enumerate() {
                            slots[off_i32 + i] = Some(fidx);
                        }
                    }
                    ElemItems::Exprs(exprs) => {
                        let Some(end) = off_i32.checked_add(exprs.len()) else {
                            disqualified.push(*table_idx);
                            continue;
                        };
                        if end > slots.len() {
                            disqualified.push(*table_idx);
                            continue;
                        }
                        let mut ok = true;
                        for (i, expr) in exprs.iter().enumerate() {
                            match expr.as_slice() {
                                [Instr::RefFunc(fidx)] | [Instr::RefFunc(fidx), Instr::End] => {
                                    slots[off_i32 + i] = Some(*fidx);
                                }
                                [Instr::RefNull(_)] | [Instr::RefNull(_), Instr::End] => {
                                    slots[off_i32 + i] = None;
                                }
                                _ => {
                                    ok = false;
                                    break;
                                }
                            }
                        }
                        if !ok {
                            disqualified.push(*table_idx);
                        }
                    }
                }
            }
            for tidx in disqualified {
                static_tables.remove(&tidx);
            }
        }

        Self {
            static_tables,
            inlineable_leaves,
        }
    }

    #[inline]
    pub(super) fn is_inlineable_leaf(&self, validated: &ValidatedModule, func_idx: u32) -> bool {
        let Some(local_idx) = (func_idx as usize).checked_sub(validated.num_imported_funcs())
        else {
            return false;
        };
        self.inlineable_leaves
            .get(local_idx)
            .copied()
            .unwrap_or(false)
    }

    #[inline]
    pub(super) fn resolve_static_call_indirect(
        &self,
        table_idx: u32,
        elem_idx: u32,
        type_idx: u32,
        validated: &ValidatedModule,
    ) -> Option<u32> {
        let slots = self.static_tables.get(&table_idx)?;
        let callee_idx = (*slots.get(elem_idx as usize)?)?;
        let canon = validated.canon_types();
        let callee_ty_idx = *validated.func_types().get(callee_idx as usize)?;
        if canon.get(callee_ty_idx as usize)? == canon.get(type_idx as usize)? {
            Some(callee_idx)
        } else {
            None
        }
    }
}

/// Checks whether `body` still contains any non-inlined calls after static
/// table devirtualization and pure-leaf inlining, and collects any remaining
/// dynamic `call_indirect` table/type indices for entry-block hoisting.
pub(super) fn analyze_remaining_calls(
    body: &[Instr],
    opt: &ModuleOptInfo,
    validated: &ValidatedModule,
    allow_inline: bool,
) -> (bool, Vec<u32>, Vec<u32>) {
    let mut has_call = false;
    let mut tables_seen: Vec<u32> = Vec::new();
    let mut types_seen: Vec<u32> = Vec::new();
    let mut prev_i32_const: Option<u32> = None;

    for instr in body {
        match *instr {
            Instr::Call(fidx) | Instr::ReturnCall(fidx) => {
                if !(allow_inline && opt.is_inlineable_leaf(validated, fidx)) {
                    has_call = true;
                }
                prev_i32_const = None;
            }
            Instr::CallIndirect {
                type_idx,
                table_idx,
            }
            | Instr::ReturnCallIndirect {
                type_idx,
                table_idx,
            } => {
                let devirt = prev_i32_const.and_then(|k| {
                    opt.resolve_static_call_indirect(table_idx, k, type_idx, validated)
                });
                if let Some(callee) = devirt {
                    if !(allow_inline && opt.is_inlineable_leaf(validated, callee)) {
                        has_call = true;
                    }
                } else {
                    has_call = true;
                    if tables_seen.len() < 4 && !tables_seen.contains(&table_idx) {
                        tables_seen.push(table_idx);
                    }
                    if types_seen.len() < 4 && !types_seen.contains(&type_idx) {
                        types_seen.push(type_idx);
                    }
                }
                prev_i32_const = None;
            }
            Instr::I32Const(v) => prev_i32_const = Some(v as u32),
            _ => prev_i32_const = None,
        }
    }
    (has_call, tables_seen, types_seen)
}
