//! Native Tier-2 JS-SSA deoptimization runtime and Cranelift `user_stack_maps`
//! GC stack-frame walker (`jit_ssa::deopt`).
//!
//! Supports two 100%-sound deoptimization paths:
//! 1. **Pure-prefix entry/preheader deopt (`js_rt_ssa_deopt_entry`)**: when no
//!    heap mutation or JS call has occurred before the failed guard, records
//!    `deopt_reason` on `FunctionFeedback`, patches `func_table` slots back to
//!    the baseline Tier-1/Tier-2 Cranelift entry point (preventing deopt loops),
//!    and invokes the baseline entry point directly with the original `(this, args)`.
//! 2. **Post-effect mid-function deopt (`js_rt_ssa_deopt_mid`)**: when a guard
//!    fails AFTER a heap store or call (e.g. `i32` overflow mid-loop, detached
//!    `TypedArray`, shape change/getter, OOB access, or array hole), records
//!    `deopt_reason`, restores baseline `func_table` slots, and resumes exact
//!    ECMA-262 execution of the remaining [`SsaFunc`] CFG from `(bb, inst_idx)`
//!    with all live SSA values boxed and precisely GC-rooted on `Runtime::vm_stack`,
//!    without duplicating a single side effect.

use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};

use shoken::jit::CodeArena;

use crate::fxhash::FxHashMap as HashMap;
use crate::jit_ssa::ir::{BlockId, CmpOp, SsaFunc, SsaOp, SsaTerm, ValId};
use crate::runtime::Runtime;
use crate::value::{GcRef, GcRoot, JsResult, JsThrow, JsValue, V_EMPTY};

/// Single compiled PC -> SP-relative GC root offsets record derived from
/// Cranelift `CompiledCode::buffer.user_stack_maps()`.
#[derive(Clone, Debug)]
pub struct SsaStackMapEntry {
    /// Absolute return PC inside a live Tier-2 SSA `CodeArena`.
    pub pc: usize,
    /// SP-relative byte offsets holding 64-bit NaN-boxed `JsValue` roots (`SsaType::Any`).
    pub any_offsets: Vec<u32>,
    /// SP-relative byte offsets holding 32-bit `GcRef` object roots (`SsaType::ObjRef`).
    pub obj_offsets: Vec<u32>,
}

/// Active code address range `[start, end)` owned by a Tier-2 SSA `CodeArena`.
#[derive(Clone, Copy, Debug)]
pub struct SsaCodeRange {
    pub script_id: u32,
    pub start: usize,
    pub end: usize,
}

/// Runtime registry of live Tier-2 SSA `user_stack_maps` and code ranges for
/// precise native frame-pointer stack walking during GC.
#[derive(Default)]
pub struct SsaStackMapRegistry {
    ranges: Vec<SsaCodeRange>,
    /// Sorted ascending by `entry.pc` for `O(log N)` lookup during GC.
    entries: Vec<(u32, SsaStackMapEntry)>,
}

impl SsaStackMapRegistry {
    pub fn register(
        &mut self,
        script_id: u32,
        arena: &CodeArena,
        mut entries: Vec<SsaStackMapEntry>,
    ) {
        let start = arena.base() as usize;
        let end = arena.end();
        self.ranges.push(SsaCodeRange {
            script_id,
            start,
            end,
        });
        for e in entries.drain(..) {
            self.entries.push((script_id, e));
        }
        self.entries.sort_unstable_by_key(|(_, e)| e.pc);
    }

    pub fn unregister_script(&mut self, script_id: u32) {
        self.ranges.retain(|r| r.script_id != script_id);
        self.entries.retain(|(sid, _)| *sid != script_id);
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.ranges.is_empty()
    }

    #[inline]
    pub fn contains_pc(&self, pc: usize) -> bool {
        self.ranges.iter().any(|r| pc >= r.start && pc < r.end)
    }

    /// Traces all live GC roots at return address `pc` in a native Tier-2 SSA
    /// frame whose stack pointer at the call site is `caller_sp`.
    ///
    /// # Safety
    /// `caller_sp` must be the valid stack pointer of a suspended Tier-2 SSA
    /// frame whose return address is `pc`.
    pub unsafe fn trace_pc(&self, pc: usize, caller_sp: usize, roots: &mut Vec<GcRoot>) {
        let Ok(idx) = self.entries.binary_search_by_key(&pc, |(_, e)| e.pc) else {
            return;
        };
        let entry = &self.entries[idx].1;
        for &off in &entry.any_offsets {
            // SAFETY: Cranelift's `UserStackMap` guarantees `caller_sp + off`
            // holds an initialized 64-bit `JsValue` spilled across this safepoint.
            let raw = unsafe { *((caller_sp + off as usize) as *const u64) };
            if let Some(r) = JsValue::from_bits(raw).as_gc_root() {
                roots.push(r);
            }
        }
        for &off in &entry.obj_offsets {
            // SAFETY: Cranelift's `UserStackMap` guarantees `caller_sp + off`
            // holds an initialized 32-bit `GcRef` (`SsaType::ObjRef`) spilled across this safepoint.
            let raw = unsafe { *((caller_sp + off as usize) as *const u32) };
            roots.push(GcRoot::Object(GcRef(raw)));
        }
    }
}

/// Metadata stored on [`Runtime::ssa_tier2_metas`] for every active Tier-2
/// JS-SSA compiled function, keyed by a unique monotonic `compile_id` so
/// outer recursive frames executing an earlier specialization (before an
/// `INT32_OVERFLOW` re-specialization) always find their exact `SsaFunc` and
/// deopt snapshot layout until script unload.
#[derive(Clone)]
pub struct SsaTier2Meta {
    pub compile_id: u64,
    pub script_id: u32,
    pub func_idx: u32,
    pub table_slot: u32,
    pub fast_table_slot: Option<u32>,
    pub fast_arity: u8,
    pub baseline_std_ptr: *const u8,
    pub baseline_fast_ptr: Option<*const u8>,
    pub is_strict: bool,
    /// Optional retained AST for one-time re-specialization after an `INT32_OVERFLOW`
    /// deopt (widening `Int32` accumulators to unboxed `Float64`; dropped immediately
    /// after the single re-compile).
    pub respec_ast: Option<Arc<crate::ast::FuncNode>>,
    pub ssa_func: Arc<SsaFunc>,
    pub arena: Arc<CodeArena>,
}

/// Allocates a globally unique, monotonic compilation ID for keying
/// [`Runtime::ssa_tier2_metas`].
#[inline]
pub fn next_ssa_compile_id() -> u64 {
    static NEXT: AtomicU64 = AtomicU64::new(1);
    NEXT.fetch_add(1, Ordering::Relaxed)
}

/// Walks every active Tier-2 JS-SSA native frame chain linked via
/// `Runtime::ssa_exit_frame` (pushed by Cranelift `ssa_rt_trampoline`) and
/// appends all live `user_stack_maps` GC roots into `roots`.
pub fn trace_ssa_stack_maps(rt: &Runtime, roots: &mut Vec<GcRoot>) {
    if rt.ssa_exit_frame == 0 || rt.ssa_stack_maps.is_empty() {
        return;
    }
    let mut link = rt.ssa_exit_frame;
    while link != 0 {
        // SAFETY: `link` points to a live `[prev_link, tramp_fp]` 16-byte stack
        // slot pushed by our Cranelift `ssa_rt_trampoline` on the active thread stack.
        let (prev, mut fp) = unsafe {
            let p = link as *const usize;
            (*p, *p.add(1))
        };
        while fp != 0 {
            // SAFETY: Every frame in this chain was compiled by Cranelift with
            // `preserve_frame_pointers = true` (`push rbp; mov rbp, rsp`), so
            // `*(fp)` is saved caller `rbp`, `*(fp + 8)` is return PC, and
            // `fp + 16` is the caller's exact `rsp` at the `call` instruction.
            let (caller_fp, ret_pc, caller_sp) = unsafe {
                let p = fp as *const usize;
                (*p, *p.add(1), fp + 16)
            };
            if !rt.ssa_stack_maps.contains_pc(ret_pc) {
                break;
            }
            // SAFETY: `ret_pc` is a verified return address inside a live Tier-2 SSA
            // `CodeArena` and `caller_sp` is that frame's exact `rsp`.
            unsafe {
                rt.ssa_stack_maps.trace_pc(ret_pc, caller_sp, roots);
            }
            if caller_fp <= fp {
                break;
            }
            fp = caller_fp;
        }
        link = prev;
    }
}

/// Records `reason` on `FunctionFeedback` and immediately reverts the
/// function's `func_table` standard & fast slots back to the baseline Cranelift
/// pointers so future calls never deopt-loop. On the first `INT32_OVERFLOW`
/// deopt of a function carrying `respec_ast`, synchronously re-specializes it
/// once with `INT32_OVERFLOW` recorded so accumulators compile as unboxed `Float64`.
fn record_deopt_and_revert(rt: &mut Runtime, meta_key: u64, reason: u32) -> Option<SsaTier2Meta> {
    let meta = rt.ssa_tier2_metas.get(&meta_key)?.clone();
    let mut updated_fb = None;
    if let Some(Some(script)) = rt.scripts.get_mut(meta.script_id as usize)
        && let Some(fb) = script.feedback.funcs.get_mut(meta.func_idx as usize)
    {
        fb.record_deopt(reason);
        if fb.deopt_count == 1
            && (reason & crate::feedback::deopt_reason::INT32_OVERFLOW) != 0
            && meta.respec_ast.is_some()
        {
            updated_fb = Some(fb.clone());
        }
    }
    if !meta.baseline_std_ptr.is_null() {
        rt.patch_func_table_slot(meta.table_slot, meta.baseline_std_ptr);
    }
    if let (Some(fslot), Some(fptr)) = (meta.fast_table_slot, meta.baseline_fast_ptr)
        && !fptr.is_null()
    {
        rt.patch_func_table_slot(fslot, fptr);
    }
    if let (Some(fb), Some(ast)) = (updated_fb, meta.respec_ast.as_ref()) {
        let empty_callees = HashMap::default();
        let empty_by_id = HashMap::default();
        let empty_props = HashMap::default();
        let empty_poly_props = HashMap::default();
        let empty_gvars = HashMap::default();
        let empty_glex = HashMap::default();
        let shapes = rt.build_literal_shape_catalog(&[ast.as_ref()]);
        let outer_envs = rt
            .scripts
            .get(meta.script_id as usize)
            .and_then(|s| s.as_ref())
            .and_then(|s| s.feedback.func_outer_envs.get(meta.func_idx as usize))
            .map(Vec::as_slice)
            .unwrap_or(&[]);
        let ctx = crate::jit_ssa::BuildContext {
            script_id: meta.script_id,
            func_idx: meta.func_idx,
            feedback: &fb,
            callees_by_name: &empty_callees,
            callees_by_id: &empty_by_id,
            mono_props: &empty_props,
            poly_props: &empty_poly_props,
            shapes: &shapes,
            global_var_slots: &empty_gvars,
            global_lex_slots: &empty_glex,
            hot_closures: &[],
            outer_envs,
        };
        if let Some(mut new_ssa) = crate::jit_ssa::build_ssa_func(ast, &ctx)
            && crate::jit_ssa::optimize_ssa_func(&mut new_ssa)
        {
            let new_compile_id = next_ssa_compile_id();
            if let Ok(compiled) = crate::jit_ssa::lower_ssa_func(&new_ssa, new_compile_id) {
                let new_arena = compiled.arena.clone();
                if let Some(Some(script)) = rt.scripts.get_mut(meta.script_id as usize) {
                    // Retain prior SSA arena until script unload in case active frames remain.
                    script.retired_arenas.push(meta.arena.clone());
                }
                rt.ssa_stack_maps
                    .register(meta.script_id, &new_arena, compiled.stack_maps);
                // SAFETY: `std_offset` and `fast_offset` are valid offsets inside `new_arena`.
                let std_ptr = unsafe { new_arena.base().add(compiled.std_offset.0) };
                let fast_ptr = compiled.fast_offset.map(|fo| unsafe {
                    // SAFETY: `fo.0` is an in-bounds entry offset inside `new_arena`.
                    new_arena.base().add(fo.0)
                });
                let mut new_meta = meta.clone();
                new_meta.compile_id = new_compile_id;
                new_meta.respec_ast = None;
                new_meta.ssa_func = Arc::new(new_ssa);
                new_meta.arena = new_arena;
                // Insert under `new_compile_id` WITHOUT overwriting `meta_key` so any
                // outer recursive frames still executing V1 keep their exact `SsaFunc`
                // and deopt snapshot table until script unload!
                rt.ssa_tier2_metas.insert(new_compile_id, new_meta);
                rt.patch_func_table_slot(meta.table_slot, std_ptr);
                if let (Some(fs), Some(fp)) = (meta.fast_table_slot, fast_ptr) {
                    rt.patch_func_table_slot(fs, fp);
                }
            }
        }
    }
    Some(meta)
}

/// Pure-prefix Tier-2 SSA deoptimization helper invoked from cold deopt blocks
/// when zero side effects have executed before the failed guard.
///
/// Reverts `func_table` to baseline and executes the baseline entry point with
/// the original `(this_bits, args[0..argc])`, returning the boxed `JsValue`
/// bits (or `V_EMPTY` on pending exception).
#[unsafe(no_mangle)]
pub extern "C" fn js_rt_ssa_deopt_entry(
    rt_ptr: usize,
    meta_key: u64,
    reason: u32,
    env_ref: u32,
    this_bits: u64,
    args_ptr: usize,
    argc: u32,
) -> u64 {
    // SAFETY: `rt_ptr` is the valid address of the dormant active `Runtime`.
    let rt = unsafe { &mut *(rt_ptr as *mut Runtime) };
    let Some(meta) = record_deopt_and_revert(rt, meta_key, reason) else {
        rt.throw_type_error("Internal Tier-2 SSA deopt metadata missing");
        return V_EMPTY;
    };
    let n = argc as usize;
    let mut args = Vec::with_capacity(n);
    if n > 0 && args_ptr != 0 {
        // SAFETY: Cold deopt block spilled `argc` `u64` `JsValue` bits to `args_ptr`.
        let slice = unsafe { std::slice::from_raw_parts(args_ptr as *const u64, n) };
        for &bits in slice {
            args.push(JsValue::from_bits(bits));
        }
    }
    let this_val = JsValue::from_bits(this_bits);
    let saved_sp = rt.shadow.sp();
    let Ok(this_slot) = rt.root_push(this_val) else {
        return V_EMPTY;
    };
    let args_base = rt.shadow.sp() as u32;
    for v in args {
        if rt.root_push(v).is_err() {
            rt.shadow.pop_to(saved_sp);
            return V_EMPTY;
        }
    }
    let env = if env_ref == u32::MAX {
        None
    } else {
        Some(GcRef(env_ref))
    };
    let res = rt.invoke_compiled_rooted(
        meta.script_id,
        meta.table_slot,
        this_slot as u32,
        args_base,
        argc,
        env,
    );
    rt.shadow.pop_to(saved_sp);
    match res {
        Ok(v) => v.to_bits(),
        Err(JsThrow) => V_EMPTY,
    }
}

/// Post-effect mid-function Tier-2 SSA deoptimization helper invoked from cold
/// deopt blocks when a guard fails AFTER a heap mutation or call.
///
/// Reverts `func_table` to baseline and resumes exact ECMA-262 execution of
/// `meta.ssa_func` from `(snap.bb, snap.inst_idx)` with `live_ptr[0..live_len]`
/// boxed as `JsValue`s and GC-rooted on `Runtime::vm_stack`.
#[unsafe(no_mangle)]
pub extern "C" fn js_rt_ssa_deopt_mid(
    rt_ptr: usize,
    meta_key: u64,
    deopt_id: u32,
    env_ref: u32,
    this_bits: u64,
    live_ptr: usize,
    live_len: u32,
) -> u64 {
    // SAFETY: `rt_ptr` is the valid address of the dormant active `Runtime`.
    let rt = unsafe { &mut *(rt_ptr as *mut Runtime) };
    let Some(meta) = rt.ssa_tier2_metas.get(&meta_key).cloned() else {
        rt.throw_type_error("Internal Tier-2 SSA mid-deopt metadata missing");
        return V_EMPTY;
    };
    let Some(snap) = meta.ssa_func.deopts.get(deopt_id as usize) else {
        rt.throw_type_error("Internal Tier-2 SSA deopt snapshot missing");
        return V_EMPTY;
    };
    let reason = snap.reason;
    let start_bb = snap.bb;
    let start_inst = snap.inst_idx as usize;
    let live_ids: Vec<ValId> = snap.live_vals.iter().map(|&(v, _)| v).collect();
    let _ = record_deopt_and_revert(rt, meta_key, reason);

    let n = live_len as usize;
    let raw_live: Vec<JsValue> = if n > 0 && live_ptr != 0 {
        // SAFETY: Cold mid-deopt block spilled `live_len` boxed `JsValue` bit patterns.
        let slice = unsafe { std::slice::from_raw_parts(live_ptr as *const u64, n) };
        slice.iter().map(|&b| JsValue::from_bits(b)).collect()
    } else {
        Vec::new()
    };

    match resume_ssa_deopt(
        rt,
        &meta,
        env_ref,
        JsValue::from_bits(this_bits),
        start_bb,
        start_inst,
        &live_ids,
        &raw_live,
    ) {
        Ok(v) => v.to_bits(),
        Err(JsThrow) => V_EMPTY,
    }
}

/// Resumes general-JS execution of `meta.ssa_func` from `(start_bb, start_inst)`
/// with every active `ValId` stored in a GC-rooted slice of `rt.vm_stack`.
#[allow(clippy::too_many_arguments)]
fn resume_ssa_deopt(
    rt: &mut Runtime,
    meta: &SsaTier2Meta,
    env_ref: u32,
    this_val: JsValue,
    start_bb: BlockId,
    start_inst: usize,
    live_ids: &[ValId],
    live_vals: &[JsValue],
) -> JsResult<JsValue> {
    let func = &meta.ssa_func;
    let val_count = (func.next_val as usize).max(1);
    let stack_base = rt.vm_stack.len();
    // Slot 0 = `this_val`, slots 1..1+val_count = SSA ValId values (all GC-rooted!).
    rt.vm_stack.push(this_val);
    rt.vm_stack
        .resize(stack_base + 1 + val_count, JsValue::UNDEFINED);
    // Rematerialize pure SSA constants and boxed/negated constants directly from
    // `func` so cold mid-deopt stubs never spill constants onto the stack.
    let mut remat_const = vec![false; val_count];
    for b in &func.blocks {
        for inst in &b.insts {
            let cv = match inst.op {
                SsaOp::ConstI32(n) => Some(JsValue::from_i32(n)),
                SsaOp::ConstF64(bits) => Some(JsValue::from_number(f64::from_bits(bits))),
                SsaOp::ConstBool(flag) => Some(JsValue::from_bool(flag)),
                SsaOp::ConstBits(bits) => Some(JsValue::from_bits(bits)),
                SsaOp::BoxI32(v) | SsaOp::BoxF64(v) | SsaOp::BoxBool(v)
                    if remat_const[v.0 as usize] =>
                {
                    Some(rt.vm_stack[stack_base + 1 + v.0 as usize])
                }
                SsaOp::F64Neg(v) if remat_const[v.0 as usize] => {
                    let n = rt.vm_stack[stack_base + 1 + v.0 as usize]
                        .as_number()
                        .unwrap_or(f64::NAN);
                    Some(JsValue::from_number(-n))
                }
                _ => None,
            };
            if let Some(v) = cv {
                rt.vm_stack[stack_base + 1 + inst.id.0 as usize] = v;
                remat_const[inst.id.0 as usize] = true;
            }
        }
    }
    for (&vid, &val) in live_ids.iter().zip(live_vals.iter()) {
        rt.vm_stack[stack_base + 1 + vid.0 as usize] = val;
    }

    let get_v = |rt: &Runtime, v: ValId| -> JsValue { rt.vm_stack[stack_base + 1 + v.0 as usize] };
    let set_v = |rt: &mut Runtime, v: ValId, val: JsValue| {
        rt.vm_stack[stack_base + 1 + v.0 as usize] = val;
    };

    let res = (|| -> JsResult<JsValue> {
        let mut cur_bb = start_bb;
        let mut inst_idx = start_inst;
        loop {
            let blk = &func.blocks[cur_bb.0 as usize];
            while inst_idx < blk.insts.len() {
                let inst = &blk.insts[inst_idx];
                let out = eval_ssa_op_general(rt, meta, env_ref, stack_base, &inst.op, &get_v)?;
                set_v(rt, inst.id, out);
                inst_idx += 1;
            }
            match &blk.term {
                SsaTerm::Jump { target, args } => {
                    let arg_vals: Vec<JsValue> = args.iter().map(|&a| get_v(rt, a)).collect();
                    let next_blk = &func.blocks[target.0 as usize];
                    for (&(pid, _), val) in next_blk.params.iter().zip(arg_vals) {
                        set_v(rt, pid, val);
                    }
                    cur_bb = *target;
                    inst_idx = 0;
                }
                SsaTerm::Branch {
                    cond,
                    then_bb,
                    then_args,
                    else_bb,
                    else_args,
                } => {
                    let c = get_v(rt, *cond);
                    let take_then = rt.to_boolean(c);
                    let (target, args) = if take_then {
                        (*then_bb, then_args)
                    } else {
                        (*else_bb, else_args)
                    };
                    let arg_vals: Vec<JsValue> = args.iter().map(|&a| get_v(rt, a)).collect();
                    let next_blk = &func.blocks[target.0 as usize];
                    for (&(pid, _), val) in next_blk.params.iter().zip(arg_vals) {
                        set_v(rt, pid, val);
                    }
                    cur_bb = target;
                    inst_idx = 0;
                }
                SsaTerm::Return(v) => {
                    return Ok(get_v(rt, *v));
                }
                SsaTerm::Deopt(_) => {
                    return Ok(JsValue::UNDEFINED);
                }
            }
        }
    })();

    rt.vm_stack.truncate(stack_base);
    res
}

fn eval_ssa_op_general(
    rt: &mut Runtime,
    meta: &SsaTier2Meta,
    env_ref: u32,
    stack_base: usize,
    op: &SsaOp,
    get_v: &impl Fn(&Runtime, ValId) -> JsValue,
) -> JsResult<JsValue> {
    match op {
        SsaOp::ConstI32(c) => Ok(JsValue::from_i32(*c)),
        SsaOp::ConstF64(b) => Ok(JsValue::from_number(f64::from_bits(*b))),
        SsaOp::ConstBool(b) => Ok(JsValue::from_bool(*b)),
        SsaOp::ConstBits(b) => Ok(JsValue::from_bits(*b)),
        SsaOp::ThisVal => Ok(rt.vm_stack[stack_base]),
        SsaOp::Param(_) | SsaOp::BlockParam(_) => Ok(JsValue::UNDEFINED),

        SsaOp::GuardThisObject { val, .. } => {
            let v = get_v(rt, *val);
            if v.is_undefined() || v.is_null() {
                Ok(JsValue::from_object(rt.global_obj))
            } else if v.is_object() {
                Ok(v)
            } else {
                Ok(rt.box_primitive_object(v))
            }
        }
        SsaOp::GuardNotHole {
            arr_ref, idx, val, ..
        } => {
            let v = get_v(rt, *val);
            if v.to_bits() == V_EMPTY {
                rt.get_property_val(get_v(rt, *arr_ref), get_v(rt, *idx))
            } else {
                Ok(v)
            }
        }
        // Guards become identity / no-ops under full general-JS semantics.
        SsaOp::GuardInt32 { val, .. }
        | SsaOp::GuardNumber { val, .. }
        | SsaOp::BoxI32(val)
        | SsaOp::BoxF64(val)
        | SsaOp::BoxBool(val)
        | SsaOp::BoxObj(val)
        | SsaOp::I32ToU32(val)
        | SsaOp::U32ToI32(val) => Ok(get_v(rt, *val)),
        SsaOp::GuardShape { obj, .. }
        | SsaOp::GuardTypedArray { obj, .. }
        | SsaOp::GuardDenseArray { obj, .. } => Ok(get_v(rt, *obj)),
        SsaOp::GuardCallee { .. }
        | SsaOp::GuardGlobalCallee { .. }
        | SsaOp::GuardGeZeroI32 { .. }
        | SsaOp::GuardLoopBound { .. }
        | SsaOp::GuardFastMathValid { .. }
        | SsaOp::GuardFastTaValid { .. }
        | SsaOp::GuardFastArrayValid { .. }
        | SsaOp::BoundsCheck { .. } => Ok(JsValue::TRUE),
        SsaOp::I32ToF64(v) | SsaOp::U32ToF64(v) => {
            let n = rt.to_number(get_v(rt, *v))?;
            Ok(JsValue::from_number(n))
        }
        SsaOp::F64ToI32Trunc(v) => {
            let n = rt.to_number(get_v(rt, *v))?;
            Ok(JsValue::from_i32(f64_to_i32_js(n)))
        }

        // Bitwise / wrapping i32 ops (exact ECMA-262 ToInt32 semantics).
        SsaOp::I32Add(a, b) => {
            let x = f64_to_i32_js(rt.to_number(get_v(rt, *a))?);
            let y = f64_to_i32_js(rt.to_number(get_v(rt, *b))?);
            Ok(JsValue::from_i32(x.wrapping_add(y)))
        }
        SsaOp::I32AddNoOvf(a, b) => rt.op_add(get_v(rt, *a), get_v(rt, *b)),
        SsaOp::I32Sub(a, b) => {
            let x = f64_to_i32_js(rt.to_number(get_v(rt, *a))?);
            let y = f64_to_i32_js(rt.to_number(get_v(rt, *b))?);
            Ok(JsValue::from_i32(x.wrapping_sub(y)))
        }
        SsaOp::I32Mul(a, b) => {
            let x = f64_to_i32_js(rt.to_number(get_v(rt, *a))?);
            let y = f64_to_i32_js(rt.to_number(get_v(rt, *b))?);
            Ok(JsValue::from_i32(x.wrapping_mul(y)))
        }
        SsaOp::I32AddChecked { lhs, rhs, .. } => rt.op_add(get_v(rt, *lhs), get_v(rt, *rhs)),
        SsaOp::I32SubChecked { lhs, rhs, .. } => rt.op_sub(get_v(rt, *lhs), get_v(rt, *rhs)),
        SsaOp::I32MulChecked { lhs, rhs, .. } => rt.op_mul(get_v(rt, *lhs), get_v(rt, *rhs)),
        SsaOp::I32BitAnd(a, b) => rt.op_bit_and(get_v(rt, *a), get_v(rt, *b)),
        SsaOp::I32BitOr(a, b) => rt.op_bit_or(get_v(rt, *a), get_v(rt, *b)),
        SsaOp::I32BitXor(a, b) => rt.op_bit_xor(get_v(rt, *a), get_v(rt, *b)),
        SsaOp::I32Shl(a, b) => rt.op_shl(get_v(rt, *a), get_v(rt, *b)),
        SsaOp::I32Shr(a, b) => rt.op_shr(get_v(rt, *a), get_v(rt, *b)),
        SsaOp::I32Ushr(a, b) => rt.op_ushr(get_v(rt, *a), get_v(rt, *b)),
        SsaOp::F64Neg(a) => rt.op_neg(get_v(rt, *a)),
        SsaOp::I32BitNot(a) => rt.op_bit_not(get_v(rt, *a)),

        SsaOp::F64Add(a, b) => rt.op_add(get_v(rt, *a), get_v(rt, *b)),
        SsaOp::F64Sub(a, b) => rt.op_sub(get_v(rt, *a), get_v(rt, *b)),
        SsaOp::F64Mul(a, b) => rt.op_mul(get_v(rt, *a), get_v(rt, *b)),
        SsaOp::F64Div(a, b) => rt.op_div(get_v(rt, *a), get_v(rt, *b)),
        SsaOp::F64Min(a, b) => {
            let x = rt.to_number(get_v(rt, *a))?;
            let y = rt.to_number(get_v(rt, *b))?;
            let r = if x.is_nan() || y.is_nan() {
                f64::NAN
            } else if x == 0.0 && y == 0.0 {
                if x.is_sign_negative() || y.is_sign_negative() {
                    -0.0
                } else {
                    0.0
                }
            } else if x < y {
                x
            } else {
                y
            };
            Ok(JsValue::from_number(r))
        }
        SsaOp::F64Max(a, b) => {
            let x = rt.to_number(get_v(rt, *a))?;
            let y = rt.to_number(get_v(rt, *b))?;
            let r = if x.is_nan() || y.is_nan() {
                f64::NAN
            } else if x == 0.0 && y == 0.0 {
                if x.is_sign_positive() || y.is_sign_positive() {
                    0.0
                } else {
                    -0.0
                }
            } else if x > y {
                x
            } else {
                y
            };
            Ok(JsValue::from_number(r))
        }
        SsaOp::F64Abs(a) => Ok(JsValue::from_number(rt.to_number(get_v(rt, *a))?.abs())),
        SsaOp::F64Sqrt(a) => Ok(JsValue::from_number(rt.to_number(get_v(rt, *a))?.sqrt())),
        SsaOp::F64Floor(a) => Ok(JsValue::from_number(rt.to_number(get_v(rt, *a))?.floor())),
        SsaOp::F64Ceil(a) => Ok(JsValue::from_number(rt.to_number(get_v(rt, *a))?.ceil())),
        SsaOp::F64Trunc(a) => Ok(JsValue::from_number(rt.to_number(get_v(rt, *a))?.trunc())),
        SsaOp::F64Round(a) => {
            let x = rt.to_number(get_v(rt, *a))?;
            let f = x.floor();
            let r = if x - f >= 0.5 { f + 1.0 } else { f };
            let r = if r == 0.0 { 0.0f64.copysign(x) } else { r };
            Ok(JsValue::from_number(r))
        }

        SsaOp::I32Cmp { cc, lhs, rhs } | SsaOp::F64Cmp { cc, lhs, rhs } => {
            let a = get_v(rt, *lhs);
            let b = get_v(rt, *rhs);
            let r = match cc {
                CmpOp::Eq => rt.abstract_eq(a, b)?,
                CmpOp::Ne => !rt.abstract_eq(a, b)?,
                CmpOp::StrictEq => rt.strict_eq(a, b),
                CmpOp::StrictNe => !rt.strict_eq(a, b),
                CmpOp::Lt => rt.op_lt(a, b)?,
                CmpOp::Le => rt.op_le(a, b)?,
                CmpOp::Gt => rt.op_gt(a, b)?,
                CmpOp::Ge => rt.op_ge(a, b)?,
            };
            Ok(JsValue::from_bool(r))
        }
        SsaOp::F64IsTruthy(a) => Ok(JsValue::from_bool(rt.to_boolean(get_v(rt, *a)))),
        SsaOp::BoolNot(a) => Ok(JsValue::from_bool(!rt.to_boolean(get_v(rt, *a)))),

        SsaOp::LoadObjProp {
            obj_ref, prop_name, ..
        } => {
            let sym = rt.interner.intern(prop_name);
            rt.get_property_sym(get_v(rt, *obj_ref), sym)
        }
        SsaOp::StoreObjProp {
            obj_ref,
            prop_name,
            val,
            ..
        }
        | SsaOp::StoreObjPropTransition {
            obj_ref,
            prop_name,
            val,
            ..
        } => {
            let sym = rt.interner.intern(prop_name);
            let obj = get_v(rt, *obj_ref);
            let v = get_v(rt, *val);
            rt.set_property_sym(obj, sym, v, meta.is_strict)?;
            Ok(JsValue::TRUE)
        }
        SsaOp::AllocObj { shape, slots } => {
            let vals: Vec<JsValue> = slots.iter().map(|&s| get_v(rt, s)).collect();
            rt.maybe_gc_with_extra(&vals, &[]);
            let mut obj = crate::gc::JsObject::new_ordinary(Some(rt.intrinsics.object_proto));
            obj.shape = *shape;
            obj.slots = crate::gc::PropSlots::from_vec(vals);
            Ok(JsValue::from_object(rt.heap.alloc_object(obj)))
        }
        SsaOp::AllocArr { elems, .. } => {
            let vals: Vec<JsValue> = elems.iter().map(|&e| get_v(rt, e)).collect();
            rt.maybe_gc_with_extra(&vals, &[]);
            let mut obj = crate::gc::JsObject::new_ordinary(Some(rt.intrinsics.array_proto));
            let mut arr = crate::gc::JsArray::new();
            for v in vals {
                arr.push(v);
            }
            obj.kind = crate::gc::ObjectKind::Array(arr);
            Ok(JsValue::from_object(rt.heap.alloc_object(obj)))
        }
        SsaOp::ArrayPush { arr_ref, val, .. } => {
            let arr_v = get_v(rt, *arr_ref);
            let elem_v = get_v(rt, *val);
            let sym_push = rt.interner.intern("push");
            let push_fn = rt.get_property_sym(arr_v, sym_push)?;
            rt.call_value(push_fn, arr_v, &[elem_v])
        }
        SsaOp::LoadTaPtr { ta_ref } => Ok(get_v(rt, *ta_ref)),
        SsaOp::LoadArrPtr { arr_ref } => Ok(get_v(rt, *arr_ref)),
        SsaOp::LoadTaLen { ta_ref } => {
            rt.get_property_sym(get_v(rt, *ta_ref), crate::intern::SYM_LENGTH)
        }
        SsaOp::LoadArrLen { arr_ref } => {
            rt.get_property_sym(get_v(rt, *arr_ref), crate::intern::SYM_LENGTH)
        }
        SsaOp::LoadTaElem { ta_ref, idx, .. } => {
            rt.get_property_val(get_v(rt, *ta_ref), get_v(rt, *idx))
        }
        SsaOp::StoreTaElem {
            ta_ref, idx, val, ..
        } => {
            let o = get_v(rt, *ta_ref);
            let k = get_v(rt, *idx);
            let v = get_v(rt, *val);
            rt.set_property_val(o, k, v, meta.is_strict)?;
            Ok(JsValue::TRUE)
        }
        SsaOp::LoadArrElem { arr_ref, idx, .. } => {
            rt.get_property_val(get_v(rt, *arr_ref), get_v(rt, *idx))
        }
        SsaOp::StoreArrElem {
            arr_ref, idx, val, ..
        } => {
            let o = get_v(rt, *arr_ref);
            let k = get_v(rt, *idx);
            let v = get_v(rt, *val);
            rt.set_property_val(o, k, v, meta.is_strict)?;
            Ok(JsValue::TRUE)
        }
        SsaOp::LoadGlobalSlot { name, .. } => {
            let sym = rt.interner.intern(name);
            let g = JsValue::from_object(rt.global_obj);
            rt.get_property_sym(g, sym)
        }
        SsaOp::LoadGlobalLex { name, .. } => {
            let sym = rt.interner.intern(name);
            if let Some(ref vm_lex) = rt.vm_active_lex
                && let Some(&(v, _)) = vm_lex.get(&sym)
            {
                if v.is_empty() {
                    rt.throw_reference_error(&format!(
                        "Cannot access '{name}' before initialization"
                    ));
                    return Err(JsThrow);
                }
                return Ok(v);
            }
            if let Some(&idx) = rt.global_lex_idx.get(&sym)
                && let Some(cell) = rt.global_lex_cells.get(idx as usize)
                && cell.flags != crate::gc::GLOBAL_LEX_UNDECLARED
            {
                if cell.val.is_empty() {
                    rt.throw_reference_error(&format!(
                        "Cannot access '{name}' before initialization"
                    ));
                    return Err(JsThrow);
                }
                return Ok(cell.val);
            }
            let g = JsValue::from_object(rt.global_obj);
            rt.get_property_sym(g, sym)
        }
        SsaOp::IsCallee {
            callee,
            expected_table_slot,
        } => {
            let ok = get_v(rt, *callee).as_object_ref().is_some_and(|r| {
                match &rt.heap.get_object(r).kind {
                    crate::gc::ObjectKind::Function(crate::gc::JsFunction::Compiled(cf)) => {
                        cf.table_slot == *expected_table_slot
                    }
                    _ => false,
                }
            });
            Ok(JsValue::from_bool(ok))
        }
        SsaOp::LoadFnEnv { callee } => {
            let env_ref = get_v(rt, *callee)
                .as_object_ref()
                .and_then(|r| match &rt.heap.get_object(r).kind {
                    crate::gc::ObjectKind::Function(crate::gc::JsFunction::Compiled(cf)) => {
                        cf.env()
                    }
                    _ => None,
                })
                .ok_or_else(|| {
                    rt.throw_type_error("Internal Tier-2 SSA closure environment missing");
                    JsThrow
                })?;
            Ok(JsValue::from_env(env_ref))
        }
        SsaOp::LoadEnvSlot { env_ref, slot, .. } => {
            let ev = get_v(rt, *env_ref);
            let er = ev
                .as_env_ref()
                .or_else(|| ev.as_object_ref())
                .ok_or_else(|| {
                    rt.throw_type_error("Internal Tier-2 SSA env_ref invalid");
                    JsThrow
                })?;
            let val = rt
                .heap
                .get_env(er)
                .slots
                .get(*slot as usize)
                .copied()
                .unwrap_or(JsValue::EMPTY);
            if val.is_empty() {
                rt.throw_reference_error("Cannot access lexical variable before initialization");
                return Err(JsThrow);
            }
            Ok(val)
        }
        SsaOp::StoreEnvSlot {
            env_ref, slot, val, ..
        } => {
            let ev = get_v(rt, *env_ref);
            let er = ev
                .as_env_ref()
                .or_else(|| ev.as_object_ref())
                .ok_or_else(|| {
                    rt.throw_type_error("Internal Tier-2 SSA env_ref invalid");
                    JsThrow
                })?;
            let cur = rt
                .heap
                .get_env(er)
                .slots
                .get(*slot as usize)
                .copied()
                .unwrap_or(JsValue::EMPTY);
            if cur.is_empty() {
                rt.throw_reference_error("Cannot access lexical variable before initialization");
                return Err(JsThrow);
            }
            let new_val = get_v(rt, *val);
            rt.heap.get_env_mut(er).slots[*slot as usize] = new_val;
            Ok(JsValue::TRUE)
        }
        SsaOp::CallJsVal { callee, args } => {
            let fn_v = get_v(rt, *callee);
            let avals: Vec<JsValue> = args.iter().map(|&a| get_v(rt, a)).collect();
            rt.call_value(fn_v, JsValue::UNDEFINED, &avals)
        }
        SsaOp::GuardProtoEpoch { .. } => Ok(JsValue::TRUE),
        SsaOp::GuardPolyProto { obj, .. } => Ok(get_v(rt, *obj)),
        SsaOp::LoadPolyOwnProp { obj, prop_name, .. } => {
            let sym = rt.interner.intern(prop_name);
            rt.get_property_sym(get_v(rt, *obj), sym)
        }
        SsaOp::CallSelfFast { args } => {
            let arg_vals: Vec<JsValue> = args.iter().map(|&a| get_v(rt, a)).collect();
            let saved_sp = rt.shadow.sp();
            let this_slot = rt.root_push(JsValue::UNDEFINED)?;
            let args_base = rt.shadow.sp() as u32;
            let argc = arg_vals.len() as u32;
            for v in arg_vals {
                rt.root_push(v)?;
            }
            let env = (env_ref != u32::MAX).then_some(GcRef(env_ref));
            let r = rt.invoke_compiled_rooted(
                meta.script_id,
                meta.table_slot,
                this_slot as u32,
                args_base,
                argc,
                env,
            );
            rt.shadow.pop_to(saved_sp);
            r
        }
        SsaOp::LoopTickCheck | SsaOp::LoopTickCheckIv(_) => {
            rt.check_loop_interrupt(4096)?;
            Ok(JsValue::TRUE)
        }
    }
}

#[inline]
fn f64_to_i32_js(n: f64) -> i32 {
    if !n.is_finite() || n == 0.0 {
        return 0;
    }
    (n.trunc().rem_euclid(4_294_967_296.0) as u32) as i32
}
