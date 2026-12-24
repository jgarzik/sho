//! Direct JS-semantic SSA -> Cranelift CLIF -> x86-64-v3 machine code lowering
//! (`jit_ssa::lower`).
//!
//! Features:
//! - Distinct Cranelift `AliasRegion`s (`rt_vmctx`, `obj_header`, `ta_header`,
//!   `ta_data`, `arr_header`, `arr_data`, and per-slot `obj_prop`) attached to
//!   `MemFlagsData::trusted()` so Cranelift's optimizer eliminates redundant
//!   header/slot loads across disjoint TypedArray/Array/object stores.
//! - Zero `ShadowStack` prologues/epilogues in Tier-2 SSA fast-ABI frames;
//!   precise GC rooting via Cranelift `declare_value_needs_stack_map` +
//!   `CompiledCode::buffer.user_stack_maps()` and a 6-instruction Cranelift
//!   `ssa_rt_trampoline` linking `Runtime::ssa_exit_frame`.
//! - Cold native deopt side-exit blocks (`set_cold_block`) dispatching either
//!   zero-overhead pure-prefix entry restarts (`js_rt_ssa_deopt_entry`) or
//!   exact post-effect mid-function continuations (`js_rt_ssa_deopt_mid`).

use std::borrow::Cow;
use std::sync::Arc;

use shoken::jit::cranelift_codegen::Context;
use shoken::jit::cranelift_codegen::FinalizedRelocTarget;
use shoken::jit::cranelift_codegen::binemit::Reloc;
use shoken::jit::cranelift_codegen::control::ControlPlane;
use shoken::jit::cranelift_codegen::ir::condcodes::{FloatCC, IntCC};
use shoken::jit::cranelift_codegen::ir::immediates::Ieee64;
use shoken::jit::cranelift_codegen::ir::types::{F32, F64, I8, I16, I32, I64};
use shoken::jit::cranelift_codegen::ir::{
    AbiParam, AliasRegionData, Block, BlockArg, ExtFuncData, ExternalName, FuncRef, InstBuilder,
    MemFlagsData, Signature, StackSlot, StackSlotData, StackSlotKind, Type, UserExternalName,
    UserFuncName, Value,
};
use shoken::jit::cranelift_codegen::isa::CallConv;
use shoken::jit::cranelift_frontend::{FunctionBuilder, FunctionBuilderContext};
use shoken::jit::{CodeArena, CodeOffset, x86_64_v3_speed_isa};

use crate::fxhash::FxHashMap as HashMap;
use crate::gc::{
    ARRAY_ELEM_BOXED, ARRAY_ELEM_F64, ARRAY_ELEM_I32, OBJ_KIND_ARRAY, OBJ_KIND_TYPED_ARRAY,
    OBJ_OFF_ARRAY_ELEM_KIND, OBJ_OFF_ARRAY_LEN, OBJ_OFF_ARRAY_PTR, OBJ_OFF_FN_TABLE_SLOT,
    OBJ_OFF_FROZEN_ELEMENTS, OBJ_OFF_FUNC_TAG, OBJ_OFF_GC_BARRIER, OBJ_OFF_KIND_TAG, OBJ_OFF_SHAPE,
    OBJ_OFF_SLOTS_HEAP_PTR, OBJ_OFF_SLOTS_INLINE, OBJ_OFF_SLOTS_LEN, OBJ_OFF_TA_DATA_PTR,
    OBJ_OFF_TA_KIND, OBJ_OFF_TA_LIVE_LEN, OBJ_SLOT_SHIFT, RT_OFF_CALL_DEPTH,
    RT_OFF_FAST_MATH_VALID, RT_OFF_FAST_TA_VALID, RT_OFF_FUNC_TABLE_PTR, RT_OFF_GLOBAL_OBJ,
    RT_OFF_OBJECTS_PTR, RT_OFF_PROTO_EPOCH, RT_OFF_SHADOW_PTR, RT_OFF_SSA_EXIT_FRAME,
    TypedArrayKind,
};
use crate::jit_ssa::deopt::{SsaStackMapEntry, ssa_meta_key};
use crate::jit_ssa::ir::{CmpOp, DeoptId, SsaFunc, SsaOp, SsaTerm, SsaType, ValId};
use crate::rt_abi::RtFn;
use crate::value::{
    TAG_OBJECT, V_BOOL_FALSE, V_CANON_NAN, V_EMPTY, V_GC_LO, V_GC_RANGE, V_I32_LO, V_INT_BIAS,
    V_INT_LO, V_TAG_BASE, V_UNDEFINED,
};

/// Maximum recursion depth for direct Tier-2 SSA `CallSelfFast` calls.
const MAX_SSA_CALL_DEPTH: i32 = 1024;
/// Cooperative interruption polling stride inside Tier-2 SSA loops (`2^12`).
const LOOP_CHECK_STRIDE: i32 = 4096;

/// Compiled x86-64-v3 Tier-2 JS-SSA executable artifact.
#[derive(Clone, Debug)]
pub struct SsaCompiledFunc {
    pub arena: Arc<CodeArena>,
    /// Entry offset for `CompiledJsFn` (`(rt, ret_this, args_base, argc, env) -> i32`).
    pub std_offset: CodeOffset,
    /// Entry offset for `CompiledJsFastN` (`(rt, env, this, a0..aN) -> u64`) when `param_count <= 3`.
    pub fast_offset: Option<CodeOffset>,
    /// Absolute-PC `UserStackMap` entries ready to register on [`crate::runtime::Runtime`].
    pub stack_maps: Vec<SsaStackMapEntry>,
}

#[inline]
fn ssa_clif_ty(ty: SsaType) -> Type {
    match ty {
        SsaType::Any | SsaType::Ptr => I64,
        SsaType::Int32 | SsaType::U32 | SsaType::ObjRef => I32,
        SsaType::Float64 => F64,
        SsaType::Bool => I8,
    }
}

struct AliasFlags {
    rt_vmctx: MemFlagsData,
    obj_header: MemFlagsData,
    ta_header: MemFlagsData,
    ta_data: MemFlagsData,
    arr_header: MemFlagsData,
    arr_data: MemFlagsData,
    plain: MemFlagsData,
}

impl AliasFlags {
    fn new(fb: &mut FunctionBuilder<'_>) -> Self {
        let mut reg = |user_id: u32, desc: &'static str| {
            let ar = fb.func.dfg.alias_regions.insert(AliasRegionData {
                user_id,
                description: Cow::Borrowed(desc),
            });
            MemFlagsData::trusted().with_alias_region(Some(ar))
        };
        let rt_vmctx = reg(1, "rt_vmctx");
        let obj_header = reg(2, "obj_header");
        let ta_header = reg(3, "ta_header");
        let ta_data = reg(4, "ta_data");
        let arr_header = reg(5, "arr_header");
        let arr_data = reg(6, "arr_data");
        let plain = MemFlagsData::trusted();
        Self {
            rt_vmctx,
            obj_header,
            ta_header,
            ta_data,
            arr_header,
            arr_data,
            plain,
        }
    }

    fn obj_prop(fb: &mut FunctionBuilder<'_>, slot: u16) -> MemFlagsData {
        let ar = fb.func.dfg.alias_regions.insert(AliasRegionData {
            user_id: 1000 + u32::from(slot),
            description: Cow::Borrowed("obj_prop"),
        });
        MemFlagsData::trusted().with_alias_region(Some(ar))
    }
}

// Local defined function indices inside the single compiled SSA unit:
const FN_TRAMP_LOOP: u32 = 0;
const FN_TRAMP_DEOPT_ENTRY: u32 = 1;
const FN_TRAMP_DEOPT_MID: u32 = 2;
const FN_TRAMP_BARRIER: u32 = 3;
const FN_TRAMP_OVERFLOW: u32 = 4;
const FN_SSA_FAST: u32 = 5;
const FN_SSA_STD: u32 = 6;

struct PendingReloc {
    site_off: usize,
    addend: i64,
    target_fn: Option<u32>,
    local_off: Option<usize>,
}

fn align_code(code: &mut Vec<u8>) {
    let rem = code.len() & 15;
    if rem != 0 {
        code.resize(code.len() + (16 - rem), 0xCC);
    }
}

/// Compiles an optimized [`SsaFunc`] directly via Cranelift `opt_level=speed`
/// into an executable W^X [`CodeArena`] with `user_stack_maps` and native
/// standard + fast ABI entry points.
pub fn lower_ssa_func(func: &SsaFunc, is_strict: bool) -> Result<SsaCompiledFunc, String> {
    let isa = x86_64_v3_speed_isa().map_err(|e| format!("SSA speed ISA init failed: {e}"))?;
    let mut ctx = Context::new();
    let mut fb_ctx = FunctionBuilderContext::new();
    let mut ctrl = ControlPlane::default();

    let mut code = Vec::with_capacity(4096);
    let mut func_offsets = [0usize; 7];
    let mut relocs: Vec<PendingReloc> = Vec::new();
    let mut got_relocs: Vec<(usize, i64, u16)> = Vec::new();
    let mut got_rt_fns: Vec<u16> = Vec::new();
    let mut raw_stack_maps: Vec<(usize, Vec<u32>, Vec<u32>)> = Vec::new();

    // Helper to compile one function in `ctx` and collect relocs & user_stack_maps.
    let mut emit_compiled = |fn_idx: u32,
                             ctx: &mut Context,
                             collect_maps: bool|
     -> Result<(), String> {
        align_code(&mut code);
        let base_off = code.len();
        func_offsets[fn_idx as usize] = base_off;

        ctx.compile(isa, &mut ctrl)
            .map_err(|e| format!("SSA Cranelift compile failed (fn {fn_idx}): {e:?}"))?;
        let compiled = ctx
            .compiled_code()
            .expect("compiled_code populated after compile");
        code.extend_from_slice(compiled.code_buffer());

        if collect_maps {
            for (code_off, _span, map) in compiled.buffer.user_stack_maps() {
                let mut any_offsets = Vec::new();
                let mut obj_offsets = Vec::new();
                for (ty, sp_off) in map.entries() {
                    if ty == I64 {
                        any_offsets.push(sp_off);
                    } else if ty == I32 {
                        obj_offsets.push(sp_off);
                    }
                }
                if !any_offsets.is_empty() || !obj_offsets.is_empty() {
                    raw_stack_maps.push((
                        base_off + (*code_off as usize),
                        any_offsets,
                        obj_offsets,
                    ));
                }
            }
        }

        for r in compiled.buffer.relocs() {
            match r.kind {
                Reloc::X86CallPCRel4 | Reloc::X86PCRel4 => match &r.target {
                    FinalizedRelocTarget::ExternalName(ExternalName::User(nref)) => {
                        let uname = &ctx.func.params.user_named_funcs()[*nref];
                        relocs.push(PendingReloc {
                            site_off: base_off + (r.offset as usize),
                            addend: r.addend,
                            target_fn: Some(uname.index),
                            local_off: None,
                        });
                    }
                    FinalizedRelocTarget::Func(loff) => {
                        relocs.push(PendingReloc {
                            site_off: base_off + (r.offset as usize),
                            addend: r.addend,
                            target_fn: None,
                            local_off: Some(base_off + (*loff as usize)),
                        });
                    }
                    other => {
                        return Err(format!("unexpected SSA reloc target: {other:?}"));
                    }
                },
                Reloc::X86GOTPCRel4 => {
                    let FinalizedRelocTarget::ExternalName(ExternalName::User(nref)) = &r.target
                    else {
                        return Err(format!("unexpected SSA GOT target: {:?}", r.target));
                    };
                    let uname = &ctx.func.params.user_named_funcs()[*nref];
                    if uname.namespace != 1 {
                        return Err(format!("unexpected SSA GOT namespace={}", uname.namespace));
                    }
                    let rt_id = u16::try_from(uname.index)
                        .map_err(|_| "RtFn index exceeds u16".to_owned())?;
                    if !got_rt_fns.contains(&rt_id) {
                        got_rt_fns.push(rt_id);
                    }
                    got_relocs.push((base_off + (r.offset as usize), r.addend, rt_id));
                }
                other => {
                    return Err(format!("unsupported SSA Cranelift reloc: {other:?}"));
                }
            }
        }
        Ok(())
    };

    let fcfg = isa.frontend_config();
    // 0..4: Cranelift-compiled frame-pointer trampolines linking `Runtime::ssa_exit_frame`.
    build_rt_trampoline(
        &mut ctx,
        &mut fb_ctx,
        FN_TRAMP_LOOP,
        RtFn::LoopCheck,
        &[I64],
        Some(I32),
        fcfg,
    );
    emit_compiled(FN_TRAMP_LOOP, &mut ctx, false)?;

    build_rt_trampoline(
        &mut ctx,
        &mut fb_ctx,
        FN_TRAMP_DEOPT_ENTRY,
        RtFn::SsaDeoptEntry,
        &[I64, I64, I32, I32, I64, I64, I32],
        Some(I64),
        fcfg,
    );
    emit_compiled(FN_TRAMP_DEOPT_ENTRY, &mut ctx, false)?;

    build_rt_trampoline(
        &mut ctx,
        &mut fb_ctx,
        FN_TRAMP_DEOPT_MID,
        RtFn::SsaDeoptMid,
        &[I64, I64, I32, I64, I64, I32],
        Some(I64),
        fcfg,
    );
    emit_compiled(FN_TRAMP_DEOPT_MID, &mut ctx, false)?;

    build_rt_trampoline(
        &mut ctx,
        &mut fb_ctx,
        FN_TRAMP_BARRIER,
        RtFn::GcBarrierObj,
        &[I64, I32],
        None,
        fcfg,
    );
    emit_compiled(FN_TRAMP_BARRIER, &mut ctx, false)?;

    build_rt_trampoline(
        &mut ctx,
        &mut fb_ctx,
        FN_TRAMP_OVERFLOW,
        RtFn::StackOverflow,
        &[I64],
        None,
        fcfg,
    );
    emit_compiled(FN_TRAMP_OVERFLOW, &mut ctx, false)?;

    // 5: Inner fast-ABI JS-SSA function body (with `user_stack_maps`!).
    build_ssa_fast_body(func, is_strict, &mut ctx, &mut fb_ctx, fcfg)?;
    emit_compiled(FN_SSA_FAST, &mut ctx, true)?;

    // 6: Standard ABI (`CompiledJsFn`) wrapper calling `FN_SSA_FAST`.
    build_ssa_std_wrapper(func.param_count, &mut ctx, &mut fb_ctx, fcfg);
    emit_compiled(FN_SSA_STD, &mut ctx, false)?;

    // Patch PC-relative internal call relocations.
    for r in relocs {
        let target_off = if let Some(fidx) = r.target_fn {
            func_offsets[fidx as usize]
        } else {
            r.local_off.unwrap()
        };
        let disp = (target_off as i64)
            .wrapping_add(r.addend)
            .wrapping_sub(r.site_off as i64);
        let disp32 =
            i32::try_from(disp).map_err(|_| format!("SSA PC-relative reloc overflow: {disp}"))?;
        code[r.site_off..r.site_off + 4].copy_from_slice(&disp32.to_le_bytes());
    }

    // Append 8-byte-aligned local GOT for `RtFn` calls.
    if !got_rt_fns.is_empty() {
        let rem = code.len() & 7;
        if rem != 0 {
            code.resize(code.len() + (8 - rem), 0xCC);
        }
        let got_base = code.len();
        for &rt_id in &got_rt_fns {
            let rt_fn = RtFn::from_index(rt_id as usize)
                .ok_or_else(|| format!("invalid RtFn index {rt_id}"))?;
            let addr = rt_fn.native_ptr() as usize as u64;
            code.extend_from_slice(&addr.to_le_bytes());
        }
        for (site_off, addend, rt_id) in got_relocs {
            let entry_idx = got_rt_fns.iter().position(|&id| id == rt_id).unwrap();
            let got_slot_off = got_base + entry_idx * 8;
            let disp = (got_slot_off as i64)
                .wrapping_add(addend)
                .wrapping_sub(site_off as i64);
            let disp32 =
                i32::try_from(disp).map_err(|_| format!("SSA GOT reloc overflow: {disp}"))?;
            code[site_off..site_off + 4].copy_from_slice(&disp32.to_le_bytes());
        }
    }

    let arena = Arc::new(
        CodeArena::publish(&code).map_err(|e| format!("SSA CodeArena publish failed: {e}"))?,
    );
    let base_addr = arena.base() as usize;
    let mut stack_maps: Vec<SsaStackMapEntry> = raw_stack_maps
        .into_iter()
        .map(|(off, any_offsets, obj_offsets)| SsaStackMapEntry {
            pc: base_addr + off,
            any_offsets,
            obj_offsets,
        })
        .collect();
    stack_maps.sort_unstable_by_key(|e| e.pc);

    let fast_offset = if func.param_count <= 3 {
        Some(CodeOffset(func_offsets[FN_SSA_FAST as usize]))
    } else {
        None
    };

    Ok(SsaCompiledFunc {
        arena,
        std_offset: CodeOffset(func_offsets[FN_SSA_STD as usize]),
        fast_offset,
        stack_maps,
    })
}

/// Builds a tiny Cranelift frame-pointer trampoline (`preserve_frame_pointers = true`)
/// that links `[prev_link, get_frame_pointer()]` onto `rt.ssa_exit_frame`,
/// invokes `rt_fn`, restores `rt.ssa_exit_frame`, and returns.
fn build_rt_trampoline(
    ctx: &mut Context,
    fb_ctx: &mut FunctionBuilderContext,
    local_idx: u32,
    rt_fn: RtFn,
    param_tys: &[Type],
    ret_ty: Option<Type>,
    fcfg: shoken::jit::cranelift_codegen::isa::TargetFrontendConfig,
) {
    ctx.clear();
    let mut sig = Signature::new(CallConv::SystemV);
    for &t in param_tys {
        sig.params.push(AbiParam::new(t));
    }
    if let Some(r) = ret_ty {
        sig.returns.push(AbiParam::new(r));
    }
    ctx.func.signature = sig.clone();
    ctx.func.name = UserFuncName::user(0, local_idx);

    let mut fb = FunctionBuilder::new(&mut ctx.func, fb_ctx);
    let entry = fb.create_block();
    fb.append_block_params_for_function_params(entry);
    fb.switch_to_block(entry);
    fb.seal_block(entry);

    let params: Vec<Value> = fb.block_params(entry).to_vec();
    let rt_ptr = params[0];

    let link_slot =
        fb.create_sized_stack_slot(StackSlotData::new(StackSlotKind::ExplicitSlot, 16, 3));
    let link_addr = fb.ins().stack_addr(I64, link_slot, 0);
    let mf = MemFlagsData::trusted();

    let prev = fb.ins().load(I64, mf, rt_ptr, RT_OFF_SSA_EXIT_FRAME as i32);
    let my_fp = fb.ins().get_frame_pointer(I64);
    fb.ins().store(mf, prev, link_addr, 0);
    fb.ins().store(mf, my_fp, link_addr, 8);
    fb.ins()
        .store(mf, link_addr, rt_ptr, RT_OFF_SSA_EXIT_FRAME as i32);

    let callee_sig = fb.import_signature(sig);
    let uname = fb
        .func
        .declare_imported_user_function(UserExternalName::new(1, rt_fn as u32));
    let callee = fb.import_function(ExtFuncData {
        name: ExternalName::user(uname),
        signature: callee_sig,
        colocated: false,
        patchable: false,
    });
    let call = fb.ins().call(callee, &params);
    let results: Vec<Value> = fb.inst_results(call).to_vec();

    fb.ins()
        .store(mf, prev, rt_ptr, RT_OFF_SSA_EXIT_FRAME as i32);
    fb.ins().return_(&results);
    fb.finalize(fcfg);
}

/// Builds the `CompiledJsFn` (`(rt_ptr, ret_this, args_base, argc, env_ref) -> i32`)
/// standard wrapper around `FN_SSA_FAST`.
fn build_ssa_std_wrapper(
    param_count: u16,
    ctx: &mut Context,
    fb_ctx: &mut FunctionBuilderContext,
    fcfg: shoken::jit::cranelift_codegen::isa::TargetFrontendConfig,
) {
    ctx.clear();
    let mut sig = Signature::new(CallConv::SystemV);
    sig.params.push(AbiParam::new(I64)); // rt_ptr
    sig.params.push(AbiParam::new(I64)); // ret_this
    sig.params.push(AbiParam::new(I32)); // args_base
    sig.params.push(AbiParam::new(I32)); // argc
    sig.params.push(AbiParam::new(I32)); // env_ref
    sig.returns.push(AbiParam::new(I32)); // status (0 = ok, 1 = threw)
    ctx.func.signature = sig;
    ctx.func.name = UserFuncName::user(0, FN_SSA_STD);

    let mut fb = FunctionBuilder::new(&mut ctx.func, fb_ctx);
    let entry = fb.create_block();
    fb.append_block_params_for_function_params(entry);
    fb.switch_to_block(entry);
    fb.seal_block(entry);

    let rt_ptr = fb.block_params(entry)[0];
    let ret_this = fb.block_params(entry)[1];
    let args_base = fb.block_params(entry)[2];
    let argc = fb.block_params(entry)[3];
    let env_ref = fb.block_params(entry)[4];

    let mf = MemFlagsData::trusted();
    let shadow_ptr = fb.ins().load(I64, mf, rt_ptr, RT_OFF_SHADOW_PTR as i32);

    let ret_slot = fb.ins().band_imm_s(ret_this, 0xFFFF_FFFFi64);
    let this_slot = fb.ins().ushr_imm_s(ret_this, 32);
    let this_off = fb.ins().ishl_imm_s(this_slot, 3);
    let this_addr = fb.ins().iadd(shadow_ptr, this_off);
    let this_bits = fb.ins().load(I64, mf, this_addr, 0);

    let mut fast_sig = Signature::new(CallConv::SystemV);
    fast_sig.params.push(AbiParam::new(I64)); // rt_ptr
    fast_sig.params.push(AbiParam::new(I32)); // env_ref
    fast_sig.params.push(AbiParam::new(I64)); // this_bits
    for _ in 0..param_count {
        fast_sig.params.push(AbiParam::new(I64));
    }
    fast_sig.returns.push(AbiParam::new(I64));

    let mut call_args = Vec::with_capacity(3 + param_count as usize);
    call_args.push(rt_ptr);
    call_args.push(env_ref);
    call_args.push(this_bits);

    let undef = fb.ins().iconst(I64, V_UNDEFINED as i64);
    let args_base_64 = fb.ins().uextend(I64, args_base);
    for i in 0..param_count {
        let i_val = fb.ins().iconst(I32, i64::from(i));
        let in_bounds = fb.ins().icmp(IntCC::UnsignedLessThan, i_val, argc);
        let load_bb = fb.create_block();
        let miss_bb = fb.create_block();
        let join_bb = fb.create_block();
        fb.append_block_param(join_bb, I64);
        fb.ins().brif(in_bounds, load_bb, &[], miss_bb, &[]);

        fb.switch_to_block(load_bb);
        fb.seal_block(load_bb);
        let slot_idx = fb.ins().iadd_imm_s(args_base_64, i64::from(i));
        let off = fb.ins().ishl_imm_s(slot_idx, 3);
        let addr = fb.ins().iadd(shadow_ptr, off);
        let v = fb.ins().load(I64, mf, addr, 0);
        fb.ins().jump(join_bb, &[BlockArg::Value(v)]);

        fb.switch_to_block(miss_bb);
        fb.seal_block(miss_bb);
        fb.ins().jump(join_bb, &[BlockArg::Value(undef)]);

        fb.switch_to_block(join_bb);
        fb.seal_block(join_bb);
        call_args.push(fb.block_params(join_bb)[0]);
    }

    let sig_ref = fb.import_signature(fast_sig);
    let uname = fb
        .func
        .declare_imported_user_function(UserExternalName::new(0, FN_SSA_FAST));
    let fast_fn = fb.import_function(ExtFuncData {
        name: ExternalName::user(uname),
        signature: sig_ref,
        colocated: true,
        patchable: false,
    });
    let call = fb.ins().call(fast_fn, &call_args);
    let ret_val = fb.inst_results(call)[0];

    let empty = fb.ins().iconst(I64, V_EMPTY as i64);
    let is_exc = fb.ins().icmp(IntCC::Equal, ret_val, empty);
    let exc_bb = fb.create_block();
    let ok_bb = fb.create_block();
    fb.set_cold_block(exc_bb);
    fb.ins().brif(is_exc, exc_bb, &[], ok_bb, &[]);

    fb.switch_to_block(exc_bb);
    fb.seal_block(exc_bb);
    let one = fb.ins().iconst(I32, 1);
    fb.ins().return_(&[one]);

    fb.switch_to_block(ok_bb);
    fb.seal_block(ok_bb);
    // Reload `shadow_ptr` in case GC grew/relocated nothing (ShadowStack is fixed,
    // still cheap to use cached `shadow_ptr`).
    let ret_off = fb.ins().ishl_imm_s(ret_slot, 3);
    let ret_addr = fb.ins().iadd(shadow_ptr, ret_off);
    fb.ins().store(mf, ret_val, ret_addr, 0);
    let zero = fb.ins().iconst(I32, 0);
    fb.ins().return_(&[zero]);

    fb.finalize(fcfg);
}

fn import_local_fn(
    fb: &mut FunctionBuilder<'_>,
    local_idx: u32,
    params: &[Type],
    ret: Option<Type>,
) -> FuncRef {
    let mut sig = Signature::new(CallConv::SystemV);
    for &t in params {
        sig.params.push(AbiParam::new(t));
    }
    if let Some(r) = ret {
        sig.returns.push(AbiParam::new(r));
    }
    let sig_ref = fb.import_signature(sig);
    let uname = fb
        .func
        .declare_imported_user_function(UserExternalName::new(0, local_idx));
    fb.import_function(ExtFuncData {
        name: ExternalName::user(uname),
        signature: sig_ref,
        colocated: true,
        patchable: false,
    })
}

/// Lowers `func` into `FN_SSA_FAST` with Cranelift `user_stack_maps` enabled
/// on every `SsaType::Any` and `SsaType::ObjRef` value!
fn build_ssa_fast_body(
    func: &SsaFunc,
    is_strict: bool,
    ctx: &mut Context,
    fb_ctx: &mut FunctionBuilderContext,
    frontend_config: shoken::jit::cranelift_codegen::isa::TargetFrontendConfig,
) -> Result<(), String> {
    ctx.clear();
    let mut sig = Signature::new(CallConv::SystemV);
    sig.params.push(AbiParam::new(I64)); // rt_ptr
    sig.params.push(AbiParam::new(I32)); // env_ref
    sig.params.push(AbiParam::new(I64)); // this_bits
    for _ in 0..func.param_count {
        sig.params.push(AbiParam::new(I64));
    }
    sig.returns.push(AbiParam::new(I64));
    ctx.func.signature = sig;
    ctx.func.name = UserFuncName::user(0, FN_SSA_FAST);

    let mut fb = FunctionBuilder::new(&mut ctx.func, fb_ctx);
    let flags = AliasFlags::new(&mut fb);

    let tramp_loop = import_local_fn(&mut fb, FN_TRAMP_LOOP, &[I64], Some(I32));
    let tramp_deopt_entry = import_local_fn(
        &mut fb,
        FN_TRAMP_DEOPT_ENTRY,
        &[I64, I64, I32, I32, I64, I64, I32],
        Some(I64),
    );
    let tramp_deopt_mid = import_local_fn(
        &mut fb,
        FN_TRAMP_DEOPT_MID,
        &[I64, I64, I32, I64, I64, I32],
        Some(I64),
    );
    let tramp_barrier = import_local_fn(&mut fb, FN_TRAMP_BARRIER, &[I64, I32], None);
    let tramp_overflow = import_local_fn(&mut fb, FN_TRAMP_OVERFLOW, &[I64], None);

    let mut self_param_tys = Vec::with_capacity(3 + func.param_count as usize);
    self_param_tys.push(I64);
    self_param_tys.push(I32);
    self_param_tys.push(I64);
    self_param_tys.extend(std::iter::repeat_n(I64, func.param_count as usize));
    let self_fn_ref = import_local_fn(&mut fb, FN_SSA_FAST, &self_param_tys, Some(I64));

    // Create one Cranelift `Block` per reachable `SsaBlock` (in RPO) plus its block params.
    let rpo = crate::jit_ssa::opt::compute_rpo(func);
    let mut clif_blocks: Vec<Option<Block>> = vec![None; func.blocks.len()];
    let mut vals: HashMap<ValId, Value> = HashMap::default();
    for &bb_id in &rpo {
        let idx = bb_id.0 as usize;
        let sb = &func.blocks[idx];
        let bb = fb.create_block();
        if idx == 0 {
            fb.append_block_params_for_function_params(bb);
        } else {
            for &(pid, pty) in &sb.params {
                let cv = fb.append_block_param(bb, ssa_clif_ty(pty));
                if pty.needs_gc_root() {
                    fb.declare_value_needs_stack_map(cv);
                }
                vals.insert(pid, cv);
            }
        }
        clif_blocks[idx] = Some(bb);
    }

    let entry_bb = clif_blocks[0].ok_or_else(|| "missing SSA entry block".to_owned())?;
    let entry_params: Vec<Value> = fb.block_params(entry_bb).to_vec();
    let rt_ptr = entry_params[0];
    let env_ref = entry_params[1];
    let this_bits = entry_params[2];
    let formal_params: Vec<Value> = entry_params[3..].to_vec();

    // Mark incoming `this_bits` and formal params for Cranelift `user_stack_maps`
    // so GC always sees them across any safepoint call!
    fb.declare_value_needs_stack_map(this_bits);
    for &p in &formal_params {
        fb.declare_value_needs_stack_map(p);
    }

    // Reserve optional stack slots in entry:
    // 1. `entry_args_slot`: spills formal args only on cold pure-prefix deopt.
    let entry_args_slot: Option<StackSlot> = if func.param_count > 0 {
        Some(fb.create_sized_stack_slot(StackSlotData::new(
            StackSlotKind::ExplicitSlot,
            u32::from(func.param_count) * 8,
            3,
        )))
    } else {
        None
    };
    // 2. `mid_live_slot`: reusable spill buffer sized to max `live_vals.len()` across mid-deopts.
    let max_mid_live = func
        .deopts
        .iter()
        .filter(|d| !d.is_pure_prefix)
        .map(|d| d.live_vals.len())
        .max()
        .unwrap_or(0);
    let mid_live_slot: Option<StackSlot> = if max_mid_live > 0 {
        Some(fb.create_sized_stack_slot(StackSlotData::new(
            StackSlotKind::ExplicitSlot,
            (max_mid_live as u32) * 8,
            3,
        )))
    } else {
        None
    };
    // 3. `loop_tick_slot`: 4-byte local countdown initialized to `LOOP_CHECK_STRIDE`.
    let has_loop_tick = func
        .blocks
        .iter()
        .any(|b| b.insts.iter().any(|i| matches!(i.op, SsaOp::LoopTickCheck)));
    let loop_tick_slot = if has_loop_tick {
        Some(fb.create_sized_stack_slot(StackSlotData::new(StackSlotKind::ExplicitSlot, 4, 2)))
    } else {
        None
    };

    type PendingDeopt = (Block, DeoptId, Vec<(ValId, SsaType, Value)>);
    let meta_key = ssa_meta_key(func.script_id, func.func_idx);
    let mut pending_deopts: Vec<PendingDeopt> = Vec::new();

    // Helper: create a cold deopt target block for `deopt_id` capturing current live SSA values.
    let mut make_deopt_block =
        |fb: &mut FunctionBuilder<'_>, deopt_id: DeoptId, vals: &HashMap<ValId, Value>| -> Block {
            let dbb = fb.create_block();
            fb.set_cold_block(dbb);
            let snap = &func.deopts[deopt_id.0 as usize];
            let mut captured = Vec::new();
            if !snap.is_pure_prefix {
                for &(vid, vty) in &snap.live_vals {
                    if let Some(&cv) = vals.get(&vid) {
                        captured.push((vid, vty, cv));
                    }
                }
            }
            pending_deopts.push((dbb, deopt_id, captured));
            dbb
        };

    for bb_id in rpo {
        let bb_idx = bb_id.0 as usize;
        let sb = &func.blocks[bb_idx];
        fb.switch_to_block(clif_blocks[bb_idx].unwrap());
        if bb_idx == 0
            && let Some(slot) = loop_tick_slot
        {
            let init_tick = fb.ins().iconst(I32, i64::from(LOOP_CHECK_STRIDE));
            fb.ins().stack_store(I64, init_tick, slot, 0);
        }

        for inst in &sb.insts {
            let res: Value = match &inst.op {
                SsaOp::ConstI32(c) => fb.ins().iconst(I32, i64::from(*c)),
                SsaOp::ConstF64(bits) => fb.ins().f64const(Ieee64::with_bits(*bits)),
                SsaOp::ConstBool(b) => fb.ins().iconst(I8, i64::from(*b)),
                SsaOp::ConstBits(bits) => fb.ins().iconst(I64, *bits as i64),
                SsaOp::Param(idx) => formal_params[*idx as usize],
                SsaOp::ThisVal => {
                    if !is_strict {
                        // Sloppy-mode `this` coercion (nullish -> globalThis, primitive -> ToObject):
                        // deopt to baseline if `this` is not already an object.
                        let d = func.deopts.first().map(|x| x.id).unwrap_or(DeoptId(0));
                        let hi = fb.ins().ushr_imm_s(this_bits, 32);
                        let is_obj = fb.ins().icmp_imm_s(IntCC::Equal, hi, i64::from(TAG_OBJECT));
                        let ok_bb = fb.create_block();
                        let dbb = make_deopt_block(&mut fb, d, &vals);
                        fb.ins().brif(is_obj, ok_bb, &[], dbb, &[]);
                        fb.switch_to_block(ok_bb);
                    }
                    this_bits
                }
                SsaOp::BlockParam(_) => {
                    return Err("unexpected BlockParam in instruction stream".to_owned());
                }

                // --- Speculative guards ---
                SsaOp::GuardInt32 { val, deopt } => {
                    let v = vals[val];
                    let shifted = fb.ins().iadd_imm_s(v, (V_I32_LO.wrapping_neg()) as i64);
                    let ok =
                        fb.ins()
                            .icmp_imm_s(IntCC::UnsignedLessThan, shifted, 0x1_0000_0000i64);
                    let ok_bb = fb.create_block();
                    let dbb = make_deopt_block(&mut fb, *deopt, &vals);
                    fb.ins().brif(ok, ok_bb, &[], dbb, &[]);
                    fb.switch_to_block(ok_bb);
                    let unbiased = fb.ins().iadd_imm_s(v, (V_INT_BIAS.wrapping_neg()) as i64);
                    fb.ins().ireduce(I32, unbiased)
                }
                SsaOp::GuardNumber { val, deopt } => {
                    let v = vals[val];
                    let is_f64 = fb
                        .ins()
                        .icmp_imm_s(IntCC::UnsignedLessThan, v, V_TAG_BASE as i64);
                    let f64_bb = fb.create_block();
                    let check_int_bb = fb.create_block();
                    let int_bb = fb.create_block();
                    let join_bb = fb.create_block();
                    fb.append_block_param(join_bb, F64);
                    fb.ins().brif(is_f64, f64_bb, &[], check_int_bb, &[]);

                    fb.switch_to_block(f64_bb);
                    let f_raw = fb.ins().bitcast(F64, MemFlagsData::new(), v);
                    fb.ins().jump(join_bb, &[BlockArg::Value(f_raw)]);

                    fb.switch_to_block(check_int_bb);
                    let is_int =
                        fb.ins()
                            .icmp_imm_s(IntCC::UnsignedGreaterThanOrEqual, v, V_INT_LO as i64);
                    let dbb = make_deopt_block(&mut fb, *deopt, &vals);
                    fb.ins().brif(is_int, int_bb, &[], dbb, &[]);

                    fb.switch_to_block(int_bb);
                    let unbiased = fb.ins().iadd_imm_s(v, (V_INT_BIAS.wrapping_neg()) as i64);
                    let f_int = fb.ins().fcvt_from_sint(F64, unbiased);
                    fb.ins().jump(join_bb, &[BlockArg::Value(f_int)]);

                    fb.switch_to_block(join_bb);
                    fb.block_params(join_bb)[0]
                }
                SsaOp::GuardShape { obj, shape, deopt } => {
                    let v = vals[obj];
                    let hi = fb.ins().ushr_imm_s(v, 32);
                    let is_obj = fb.ins().icmp_imm_s(IntCC::Equal, hi, i64::from(TAG_OBJECT));
                    let chk_bb = fb.create_block();
                    let dbb = make_deopt_block(&mut fb, *deopt, &vals);
                    fb.ins().brif(is_obj, chk_bb, &[], dbb, &[]);

                    fb.switch_to_block(chk_bb);
                    let obj_ref = fb.ins().ireduce(I32, v);
                    let obj_ptr = emit_obj_ptr(&mut fb, rt_ptr, obj_ref, flags.rt_vmctx);
                    let got_shape =
                        fb.ins()
                            .load(I32, flags.obj_header, obj_ptr, OBJ_OFF_SHAPE as i32);
                    let shape_ok = fb
                        .ins()
                        .icmp_imm_s(IntCC::Equal, got_shape, i64::from(shape.0));
                    let got_kind =
                        fb.ins()
                            .uload8(I32, flags.obj_header, obj_ptr, OBJ_OFF_KIND_TAG as i32);
                    let kind_ok = fb.ins().icmp_imm_s(IntCC::Equal, got_kind, 0);
                    let both_ok = fb.ins().band(shape_ok, kind_ok);
                    let ok_bb = fb.create_block();
                    fb.ins().brif(both_ok, ok_bb, &[], dbb, &[]);

                    fb.switch_to_block(ok_bb);
                    obj_ref
                }
                SsaOp::GuardTypedArray { obj, kind, deopt } => {
                    let v = vals[obj];
                    let hi = fb.ins().ushr_imm_s(v, 32);
                    let is_obj = fb.ins().icmp_imm_s(IntCC::Equal, hi, i64::from(TAG_OBJECT));
                    let chk_bb = fb.create_block();
                    let dbb = make_deopt_block(&mut fb, *deopt, &vals);
                    fb.ins().brif(is_obj, chk_bb, &[], dbb, &[]);

                    fb.switch_to_block(chk_bb);
                    let ta_ref = fb.ins().ireduce(I32, v);
                    let obj_ptr = emit_obj_ptr(&mut fb, rt_ptr, ta_ref, flags.rt_vmctx);
                    let ktag =
                        fb.ins()
                            .uload8(I32, flags.obj_header, obj_ptr, OBJ_OFF_KIND_TAG as i32);
                    let is_ta =
                        fb.ins()
                            .icmp_imm_s(IntCC::Equal, ktag, i64::from(OBJ_KIND_TYPED_ARRAY));
                    let ta_kind =
                        fb.ins()
                            .uload8(I32, flags.ta_header, obj_ptr, OBJ_OFF_TA_KIND as i32);
                    let kind_ok =
                        fb.ins()
                            .icmp_imm_s(IntCC::Equal, ta_kind, i64::from(*kind as u8));
                    let both_ok = fb.ins().band(is_ta, kind_ok);
                    let ok_bb = fb.create_block();
                    fb.ins().brif(both_ok, ok_bb, &[], dbb, &[]);

                    fb.switch_to_block(ok_bb);
                    ta_ref
                }
                SsaOp::GuardDenseArray {
                    obj,
                    elem_kind,
                    deopt,
                } => {
                    let v = vals[obj];
                    let hi = fb.ins().ushr_imm_s(v, 32);
                    let is_obj = fb.ins().icmp_imm_s(IntCC::Equal, hi, i64::from(TAG_OBJECT));
                    let chk_bb = fb.create_block();
                    let dbb = make_deopt_block(&mut fb, *deopt, &vals);
                    fb.ins().brif(is_obj, chk_bb, &[], dbb, &[]);

                    fb.switch_to_block(chk_bb);
                    let arr_ref = fb.ins().ireduce(I32, v);
                    let obj_ptr = emit_obj_ptr(&mut fb, rt_ptr, arr_ref, flags.rt_vmctx);
                    let ktag =
                        fb.ins()
                            .uload8(I32, flags.obj_header, obj_ptr, OBJ_OFF_KIND_TAG as i32);
                    let is_arr = fb
                        .ins()
                        .icmp_imm_s(IntCC::Equal, ktag, i64::from(OBJ_KIND_ARRAY));
                    let ek = fb.ins().uload8(
                        I32,
                        flags.arr_header,
                        obj_ptr,
                        OBJ_OFF_ARRAY_ELEM_KIND as i32,
                    );
                    let ek_ok = fb.ins().icmp_imm_s(IntCC::Equal, ek, i64::from(*elem_kind));
                    let frozen = fb.ins().uload8(
                        I32,
                        flags.obj_header,
                        obj_ptr,
                        OBJ_OFF_FROZEN_ELEMENTS as i32,
                    );
                    let not_frozen = fb.ins().icmp_imm_s(IntCC::Equal, frozen, 0);
                    let a = fb.ins().band(is_arr, ek_ok);
                    let both_ok = fb.ins().band(a, not_frozen);
                    let ok_bb = fb.create_block();
                    fb.ins().brif(both_ok, ok_bb, &[], dbb, &[]);

                    fb.switch_to_block(ok_bb);
                    arr_ref
                }
                SsaOp::GuardGlobalCallee {
                    global_obj_ref,
                    proto_epoch,
                    slot,
                    expected_table_slot,
                    deopt,
                } => {
                    let g_ref =
                        fb.ins()
                            .load(I32, flags.rt_vmctx, rt_ptr, RT_OFF_GLOBAL_OBJ as i32);
                    let g_ok = fb
                        .ins()
                        .icmp_imm_s(IntCC::Equal, g_ref, i64::from(*global_obj_ref));
                    let pe = fb
                        .ins()
                        .load(I32, flags.rt_vmctx, rt_ptr, RT_OFF_PROTO_EPOCH as i32);
                    let pe_ok = fb
                        .ins()
                        .icmp_imm_s(IntCC::Equal, pe, i64::from(*proto_epoch));
                    let g_ptr = emit_obj_ptr(&mut fb, rt_ptr, g_ref, flags.rt_vmctx);
                    let slen =
                        fb.ins()
                            .load(I32, flags.obj_header, g_ptr, OBJ_OFF_SLOTS_LEN as i32);
                    let in_range =
                        fb.ins()
                            .icmp_imm_s(IntCC::UnsignedGreaterThan, slen, i64::from(*slot));
                    let ok1 = fb.ins().band(g_ok, pe_ok);
                    let ok2 = fb.ins().band(ok1, in_range);
                    let dbb = make_deopt_block(&mut fb, *deopt, &vals);
                    let load_bb = fb.create_block();
                    fb.ins().brif(ok2, load_bb, &[], dbb, &[]);

                    fb.switch_to_block(load_bb);
                    let heap_ptr =
                        fb.ins()
                            .load(I64, flags.obj_header, g_ptr, OBJ_OFF_SLOTS_HEAP_PTR as i32);
                    let inline_ptr = fb.ins().iadd_imm_s(g_ptr, i64::from(OBJ_OFF_SLOTS_INLINE));
                    let is_heap = fb.ins().icmp_imm_s(IntCC::NotEqual, heap_ptr, 0);
                    let base = fb.ins().select(is_heap, heap_ptr, inline_ptr);
                    let pmf = AliasFlags::obj_prop(&mut fb, *slot);
                    let val = fb.ins().load(I64, pmf, base, i32::from(*slot) * 8);
                    let hi = fb.ins().ushr_imm_s(val, 32);
                    let is_obj = fb.ins().icmp_imm_s(IntCC::Equal, hi, i64::from(TAG_OBJECT));
                    let chk_bb = fb.create_block();
                    fb.ins().brif(is_obj, chk_bb, &[], dbb, &[]);

                    fb.switch_to_block(chk_bb);
                    let fref = fb.ins().ireduce(I32, val);
                    let f_ptr = emit_obj_ptr(&mut fb, rt_ptr, fref, flags.rt_vmctx);
                    let ktag =
                        fb.ins()
                            .uload8(I32, flags.obj_header, f_ptr, OBJ_OFF_KIND_TAG as i32);
                    let is_fn = fb.ins().icmp_imm_s(
                        IntCC::Equal,
                        ktag,
                        i64::from(crate::gc::OBJ_KIND_FUNCTION),
                    );
                    let ftag =
                        fb.ins()
                            .uload8(I32, flags.obj_header, f_ptr, OBJ_OFF_FUNC_TAG as i32);
                    let is_compiled = fb.ins().icmp_imm_s(IntCC::Equal, ftag, 0);
                    let tslot =
                        fb.ins()
                            .load(I32, flags.obj_header, f_ptr, OBJ_OFF_FN_TABLE_SLOT as i32);
                    let slot_ok =
                        fb.ins()
                            .icmp_imm_s(IntCC::Equal, tslot, i64::from(*expected_table_slot));
                    let a = fb.ins().band(is_fn, is_compiled);
                    let all_ok = fb.ins().band(a, slot_ok);
                    let ok_bb = fb.create_block();
                    fb.ins().brif(all_ok, ok_bb, &[], dbb, &[]);

                    fb.switch_to_block(ok_bb);
                    fb.ins().iconst(I8, 1)
                }
                SsaOp::GuardCallee {
                    callee,
                    expected_table_slot,
                    deopt,
                } => {
                    let v = vals[callee];
                    let hi = fb.ins().ushr_imm_s(v, 32);
                    let is_obj = fb.ins().icmp_imm_s(IntCC::Equal, hi, i64::from(TAG_OBJECT));
                    let chk_bb = fb.create_block();
                    let dbb = make_deopt_block(&mut fb, *deopt, &vals);
                    fb.ins().brif(is_obj, chk_bb, &[], dbb, &[]);

                    fb.switch_to_block(chk_bb);
                    let fref = fb.ins().ireduce(I32, v);
                    let obj_ptr = emit_obj_ptr(&mut fb, rt_ptr, fref, flags.rt_vmctx);
                    let ktag =
                        fb.ins()
                            .uload8(I32, flags.obj_header, obj_ptr, OBJ_OFF_KIND_TAG as i32);
                    let is_fn = fb.ins().icmp_imm_s(
                        IntCC::Equal,
                        ktag,
                        i64::from(crate::gc::OBJ_KIND_FUNCTION),
                    );
                    let ftag =
                        fb.ins()
                            .uload8(I32, flags.obj_header, obj_ptr, OBJ_OFF_FUNC_TAG as i32);
                    let is_compiled = fb.ins().icmp_imm_s(IntCC::Equal, ftag, 0);
                    let tslot =
                        fb.ins()
                            .load(I32, flags.obj_header, obj_ptr, OBJ_OFF_FN_TABLE_SLOT as i32);
                    let slot_ok =
                        fb.ins()
                            .icmp_imm_s(IntCC::Equal, tslot, i64::from(*expected_table_slot));
                    let a = fb.ins().band(is_fn, is_compiled);
                    let all_ok = fb.ins().band(a, slot_ok);
                    let ok_bb = fb.create_block();
                    fb.ins().brif(all_ok, ok_bb, &[], dbb, &[]);

                    fb.switch_to_block(ok_bb);
                    fb.ins().iconst(I8, 1)
                }
                SsaOp::GuardLeU32 { lhs, rhs, deopt } => {
                    let ok = fb
                        .ins()
                        .icmp(IntCC::UnsignedLessThanOrEqual, vals[lhs], vals[rhs]);
                    let ok_bb = fb.create_block();
                    let dbb = make_deopt_block(&mut fb, *deopt, &vals);
                    fb.ins().brif(ok, ok_bb, &[], dbb, &[]);
                    fb.switch_to_block(ok_bb);
                    fb.ins().iconst(I8, 1)
                }
                SsaOp::GuardLtU32 { lhs, rhs, deopt } => {
                    let ok = fb.ins().icmp(IntCC::UnsignedLessThan, vals[lhs], vals[rhs]);
                    let ok_bb = fb.create_block();
                    let dbb = make_deopt_block(&mut fb, *deopt, &vals);
                    fb.ins().brif(ok, ok_bb, &[], dbb, &[]);
                    fb.switch_to_block(ok_bb);
                    fb.ins().iconst(I8, 1)
                }
                SsaOp::GuardGeZeroI32 { val, deopt } => {
                    let ok = fb
                        .ins()
                        .icmp_imm_s(IntCC::SignedGreaterThanOrEqual, vals[val], 0);
                    let ok_bb = fb.create_block();
                    let dbb = make_deopt_block(&mut fb, *deopt, &vals);
                    fb.ins().brif(ok, ok_bb, &[], dbb, &[]);
                    fb.switch_to_block(ok_bb);
                    fb.ins().iconst(I8, 1)
                }
                SsaOp::GuardLoopBound {
                    limit_i32,
                    len_u32,
                    deopt,
                } => {
                    let lim = vals[limit_i32];
                    let len = vals[len_u32];
                    let non_pos = fb.ins().icmp_imm_s(IntCC::SignedLessThanOrEqual, lim, 0);
                    let le_len = fb.ins().icmp(IntCC::UnsignedLessThanOrEqual, lim, len);
                    let ok = fb.ins().bor(non_pos, le_len);
                    let ok_bb = fb.create_block();
                    let dbb = make_deopt_block(&mut fb, *deopt, &vals);
                    fb.ins().brif(ok, ok_bb, &[], dbb, &[]);
                    fb.switch_to_block(ok_bb);
                    fb.ins().iconst(I8, 1)
                }
                SsaOp::GuardFastMathValid { deopt } => {
                    let flag =
                        fb.ins()
                            .uload8(I32, flags.rt_vmctx, rt_ptr, RT_OFF_FAST_MATH_VALID as i32);
                    let ok = fb.ins().icmp_imm_s(IntCC::NotEqual, flag, 0);
                    let ok_bb = fb.create_block();
                    let dbb = make_deopt_block(&mut fb, *deopt, &vals);
                    fb.ins().brif(ok, ok_bb, &[], dbb, &[]);
                    fb.switch_to_block(ok_bb);
                    fb.ins().iconst(I8, 1)
                }
                SsaOp::GuardFastTaValid { deopt } => {
                    let flag =
                        fb.ins()
                            .uload8(I32, flags.rt_vmctx, rt_ptr, RT_OFF_FAST_TA_VALID as i32);
                    let ok = fb.ins().icmp_imm_s(IntCC::NotEqual, flag, 0);
                    let ok_bb = fb.create_block();
                    let dbb = make_deopt_block(&mut fb, *deopt, &vals);
                    fb.ins().brif(ok, ok_bb, &[], dbb, &[]);
                    fb.switch_to_block(ok_bb);
                    fb.ins().iconst(I8, 1)
                }
                SsaOp::GuardNotHole { val, deopt } => {
                    let ok = fb
                        .ins()
                        .icmp_imm_s(IntCC::NotEqual, vals[val], V_EMPTY as i64);
                    let ok_bb = fb.create_block();
                    let dbb = make_deopt_block(&mut fb, *deopt, &vals);
                    fb.ins().brif(ok, ok_bb, &[], dbb, &[]);
                    fb.switch_to_block(ok_bb);
                    fb.ins().iconst(I8, 1)
                }

                // --- Boxing / unboxing / numeric conversions ---
                SsaOp::BoxI32(v) => {
                    let ext = fb.ins().sextend(I64, vals[v]);
                    fb.ins().iadd_imm_s(ext, V_INT_BIAS as i64)
                }
                SsaOp::BoxF64(v) => emit_box_f64(&mut fb, vals[v]),
                SsaOp::BoxBool(v) => {
                    let ext = fb.ins().uextend(I64, vals[v]);
                    fb.ins().bor_imm_s(ext, V_BOOL_FALSE as i64)
                }
                SsaOp::I32ToF64(v) => fb.ins().fcvt_from_sint(F64, vals[v]),
                SsaOp::F64ToI32Trunc(v) => emit_js_f64_to_i32(&mut fb, vals[v]),
                SsaOp::I32ToU32(v) | SsaOp::U32ToI32(v) => vals[v],

                // --- Unboxed i32 arithmetic & bitwise ---
                SsaOp::I32Add(a, b) => fb.ins().iadd(vals[a], vals[b]),
                SsaOp::I32Sub(a, b) => fb.ins().isub(vals[a], vals[b]),
                SsaOp::I32Mul(a, b) => fb.ins().imul(vals[a], vals[b]),
                SsaOp::I32AddChecked { lhs, rhs, deopt } => {
                    let (sum, ovf) = fb.ins().sadd_overflow(vals[lhs], vals[rhs]);
                    let ok_bb = fb.create_block();
                    let dbb = make_deopt_block(&mut fb, *deopt, &vals);
                    fb.ins().brif(ovf, dbb, &[], ok_bb, &[]);
                    fb.switch_to_block(ok_bb);
                    sum
                }
                SsaOp::I32SubChecked { lhs, rhs, deopt } => {
                    let (diff, ovf) = fb.ins().ssub_overflow(vals[lhs], vals[rhs]);
                    let ok_bb = fb.create_block();
                    let dbb = make_deopt_block(&mut fb, *deopt, &vals);
                    fb.ins().brif(ovf, dbb, &[], ok_bb, &[]);
                    fb.switch_to_block(ok_bb);
                    diff
                }
                SsaOp::I32MulChecked { lhs, rhs, deopt } => {
                    let (prod, ovf) = fb.ins().smul_overflow(vals[lhs], vals[rhs]);
                    let ok_bb = fb.create_block();
                    let dbb = make_deopt_block(&mut fb, *deopt, &vals);
                    fb.ins().brif(ovf, dbb, &[], ok_bb, &[]);
                    fb.switch_to_block(ok_bb);
                    prod
                }
                SsaOp::I32BitAnd(a, b) => fb.ins().band(vals[a], vals[b]),
                SsaOp::I32BitOr(a, b) => fb.ins().bor(vals[a], vals[b]),
                SsaOp::I32BitXor(a, b) => fb.ins().bxor(vals[a], vals[b]),
                SsaOp::I32Shl(a, b) => fb.ins().ishl(vals[a], vals[b]),
                SsaOp::I32Shr(a, b) => fb.ins().sshr(vals[a], vals[b]),
                SsaOp::I32Ushr(a, b) => fb.ins().ushr(vals[a], vals[b]),
                SsaOp::I32Neg(a) => fb.ins().ineg(vals[a]),
                SsaOp::I32BitNot(a) => fb.ins().bnot(vals[a]),

                // --- Unboxed f64 arithmetic & math intrinsics ---
                SsaOp::F64Add(a, b) => fb.ins().fadd(vals[a], vals[b]),
                SsaOp::F64Sub(a, b) => fb.ins().fsub(vals[a], vals[b]),
                SsaOp::F64Mul(a, b) => fb.ins().fmul(vals[a], vals[b]),
                SsaOp::F64Div(a, b) => fb.ins().fdiv(vals[a], vals[b]),
                SsaOp::F64Min(a, b) => fb.ins().fmin(vals[a], vals[b]),
                SsaOp::F64Max(a, b) => fb.ins().fmax(vals[a], vals[b]),
                SsaOp::F64Neg(a) => fb.ins().fneg(vals[a]),
                SsaOp::F64Abs(a) => fb.ins().fabs(vals[a]),
                SsaOp::F64Sqrt(a) => fb.ins().sqrt(vals[a]),
                SsaOp::F64Floor(a) => fb.ins().floor(vals[a]),
                SsaOp::F64Ceil(a) => fb.ins().ceil(vals[a]),
                SsaOp::F64Trunc(a) => fb.ins().trunc(vals[a]),

                // --- Comparisons & boolean logic ---
                SsaOp::I32Cmp { cc, lhs, rhs } => {
                    let icc = match cc {
                        CmpOp::Eq => IntCC::Equal,
                        CmpOp::Ne => IntCC::NotEqual,
                        CmpOp::Lt => IntCC::SignedLessThan,
                        CmpOp::Le => IntCC::SignedLessThanOrEqual,
                        CmpOp::Gt => IntCC::SignedGreaterThan,
                        CmpOp::Ge => IntCC::SignedGreaterThanOrEqual,
                    };
                    fb.ins().icmp(icc, vals[lhs], vals[rhs])
                }
                SsaOp::F64Cmp { cc, lhs, rhs } => {
                    let fcc = match cc {
                        CmpOp::Eq => FloatCC::Equal,
                        CmpOp::Ne => FloatCC::NotEqual,
                        CmpOp::Lt => FloatCC::LessThan,
                        CmpOp::Le => FloatCC::LessThanOrEqual,
                        CmpOp::Gt => FloatCC::GreaterThan,
                        CmpOp::Ge => FloatCC::GreaterThanOrEqual,
                    };
                    fb.ins().fcmp(fcc, vals[lhs], vals[rhs])
                }
                SsaOp::BoolNot(v) => fb.ins().icmp_imm_s(IntCC::Equal, vals[v], 0),

                // --- Alias-tagged object, TypedArray, and dense Array memory ops ---
                SsaOp::LoadObjProp { obj_ref, slot, .. } => {
                    let obj_ptr = emit_obj_ptr(&mut fb, rt_ptr, vals[obj_ref], flags.rt_vmctx);
                    let heap_ptr = fb.ins().load(
                        I64,
                        flags.obj_header,
                        obj_ptr,
                        OBJ_OFF_SLOTS_HEAP_PTR as i32,
                    );
                    let inline_ptr = fb
                        .ins()
                        .iadd_imm_s(obj_ptr, i64::from(OBJ_OFF_SLOTS_INLINE));
                    let is_heap = fb.ins().icmp_imm_s(IntCC::NotEqual, heap_ptr, 0);
                    let base = fb.ins().select(is_heap, heap_ptr, inline_ptr);
                    let pmf = AliasFlags::obj_prop(&mut fb, *slot);
                    fb.ins().load(I64, pmf, base, i32::from(*slot) * 8)
                }
                SsaOp::StoreObjProp {
                    obj_ref, slot, val, ..
                } => {
                    let obj_ptr = emit_obj_ptr(&mut fb, rt_ptr, vals[obj_ref], flags.rt_vmctx);
                    let heap_ptr = fb.ins().load(
                        I64,
                        flags.obj_header,
                        obj_ptr,
                        OBJ_OFF_SLOTS_HEAP_PTR as i32,
                    );
                    let inline_ptr = fb
                        .ins()
                        .iadd_imm_s(obj_ptr, i64::from(OBJ_OFF_SLOTS_INLINE));
                    let is_heap = fb.ins().icmp_imm_s(IntCC::NotEqual, heap_ptr, 0);
                    let base = fb.ins().select(is_heap, heap_ptr, inline_ptr);
                    let pmf = AliasFlags::obj_prop(&mut fb, *slot);
                    let stored = vals[val];
                    fb.ins().store(pmf, stored, base, i32::from(*slot) * 8);
                    emit_gc_write_barrier(
                        &mut fb,
                        rt_ptr,
                        vals[obj_ref],
                        obj_ptr,
                        stored,
                        flags.obj_header,
                        tramp_barrier,
                    );
                    fb.ins().iconst(I8, 1)
                }
                SsaOp::LoadTaPtr { ta_ref } => {
                    let obj_ptr = emit_obj_ptr(&mut fb, rt_ptr, vals[ta_ref], flags.rt_vmctx);
                    fb.ins()
                        .load(I64, flags.ta_header, obj_ptr, OBJ_OFF_TA_DATA_PTR as i32)
                }
                SsaOp::LoadTaLen { ta_ref } => {
                    let obj_ptr = emit_obj_ptr(&mut fb, rt_ptr, vals[ta_ref], flags.rt_vmctx);
                    fb.ins()
                        .load(I32, flags.ta_header, obj_ptr, OBJ_OFF_TA_LIVE_LEN as i32)
                }
                SsaOp::BoundsCheck { idx, len, deopt } => {
                    let ok = fb.ins().icmp(IntCC::UnsignedLessThan, vals[idx], vals[len]);
                    let ok_bb = fb.create_block();
                    let dbb = make_deopt_block(&mut fb, *deopt, &vals);
                    fb.ins().brif(ok, ok_bb, &[], dbb, &[]);
                    fb.switch_to_block(ok_bb);
                    fb.ins().iconst(I8, 1)
                }
                SsaOp::LoadTaElem { ptr, idx, kind, .. } => {
                    emit_load_ta_elem(&mut fb, vals[ptr], vals[idx], *kind, flags.ta_data)?
                }
                SsaOp::StoreTaElem {
                    ptr,
                    idx,
                    kind,
                    val,
                    ..
                } => {
                    emit_store_ta_elem(
                        &mut fb,
                        vals[ptr],
                        vals[idx],
                        *kind,
                        vals[val],
                        flags.ta_data,
                    )?;
                    fb.ins().iconst(I8, 1)
                }
                SsaOp::LoadArrPtr { arr_ref } => {
                    let obj_ptr = emit_obj_ptr(&mut fb, rt_ptr, vals[arr_ref], flags.rt_vmctx);
                    fb.ins()
                        .load(I64, flags.arr_header, obj_ptr, OBJ_OFF_ARRAY_PTR as i32)
                }
                SsaOp::LoadArrLen { arr_ref } => {
                    let obj_ptr = emit_obj_ptr(&mut fb, rt_ptr, vals[arr_ref], flags.rt_vmctx);
                    let len64 =
                        fb.ins()
                            .load(I64, flags.arr_header, obj_ptr, OBJ_OFF_ARRAY_LEN as i32);
                    fb.ins().ireduce(I32, len64)
                }
                SsaOp::LoadArrElem {
                    ptr,
                    idx,
                    elem_kind,
                    ..
                } => emit_load_arr_elem(&mut fb, vals[ptr], vals[idx], *elem_kind, flags.arr_data)?,
                SsaOp::StoreArrElem {
                    arr_ref,
                    ptr,
                    idx,
                    elem_kind,
                    val,
                } => {
                    emit_store_arr_elem(
                        &mut fb,
                        vals[ptr],
                        vals[idx],
                        *elem_kind,
                        vals[val],
                        flags.arr_data,
                    )?;
                    if *elem_kind == ARRAY_ELEM_BOXED {
                        let obj_ptr = emit_obj_ptr(&mut fb, rt_ptr, vals[arr_ref], flags.rt_vmctx);
                        emit_gc_write_barrier(
                            &mut fb,
                            rt_ptr,
                            vals[arr_ref],
                            obj_ptr,
                            vals[val],
                            flags.obj_header,
                            tramp_barrier,
                        );
                    }
                    fb.ins().iconst(I8, 1)
                }

                // --- Direct calls & cooperative loop safepoints ---
                SsaOp::CallSelfFast { args } => {
                    let depth =
                        fb.ins()
                            .load(I32, flags.rt_vmctx, rt_ptr, RT_OFF_CALL_DEPTH as i32);
                    let too_deep = fb.ins().icmp_imm_s(
                        IntCC::SignedGreaterThanOrEqual,
                        depth,
                        i64::from(MAX_SSA_CALL_DEPTH),
                    );
                    let ovf_bb = fb.create_block();
                    let ok_bb = fb.create_block();
                    fb.set_cold_block(ovf_bb);
                    fb.ins().brif(too_deep, ovf_bb, &[], ok_bb, &[]);

                    fb.switch_to_block(ovf_bb);
                    fb.ins().call(tramp_overflow, &[rt_ptr]);
                    let empty = fb.ins().iconst(I64, V_EMPTY as i64);
                    fb.ins().return_(&[empty]);

                    fb.switch_to_block(ok_bb);
                    let next_depth = fb.ins().iadd_imm_s(depth, 1);
                    fb.ins()
                        .store(flags.rt_vmctx, next_depth, rt_ptr, RT_OFF_CALL_DEPTH as i32);
                    let mut cargs = Vec::with_capacity(3 + args.len());
                    cargs.push(rt_ptr);
                    cargs.push(env_ref);
                    cargs.push(fb.ins().iconst(I64, V_UNDEFINED as i64));
                    for a in args {
                        cargs.push(vals[a]);
                    }
                    let call = fb.ins().call(self_fn_ref, &cargs);
                    let ret = fb.inst_results(call)[0];
                    fb.ins()
                        .store(flags.rt_vmctx, depth, rt_ptr, RT_OFF_CALL_DEPTH as i32);

                    let is_exc = fb.ins().icmp_imm_s(IntCC::Equal, ret, V_EMPTY as i64);
                    let exc_bb = fb.create_block();
                    let cont_bb = fb.create_block();
                    fb.set_cold_block(exc_bb);
                    fb.ins().brif(is_exc, exc_bb, &[], cont_bb, &[]);

                    fb.switch_to_block(exc_bb);
                    fb.ins().return_(&[ret]);

                    fb.switch_to_block(cont_bb);
                    ret
                }
                SsaOp::CallDirectFast {
                    target_slot,
                    env_raw,
                    this_val,
                    args,
                } => {
                    let ft_ptr =
                        fb.ins()
                            .load(I64, flags.rt_vmctx, rt_ptr, RT_OFF_FUNC_TABLE_PTR as i32);
                    let fn_ptr = fb
                        .ins()
                        .load(I64, flags.plain, ft_ptr, (*target_slot as i32) * 8);
                    let mut csig = Signature::new(CallConv::SystemV);
                    csig.params.push(AbiParam::new(I64));
                    csig.params.push(AbiParam::new(I32));
                    csig.params.push(AbiParam::new(I64));
                    for _ in args {
                        csig.params.push(AbiParam::new(I64));
                    }
                    csig.returns.push(AbiParam::new(I64));
                    let sig_ref = fb.import_signature(csig);
                    let mut cargs = Vec::with_capacity(3 + args.len());
                    cargs.push(rt_ptr);
                    cargs.push(fb.ins().iconst(I32, i64::from(*env_raw)));
                    cargs.push(vals[this_val]);
                    for a in args {
                        cargs.push(vals[a]);
                    }
                    let call = fb.ins().call_indirect(sig_ref, fn_ptr, &cargs);
                    let ret = fb.inst_results(call)[0];
                    let is_exc = fb.ins().icmp_imm_s(IntCC::Equal, ret, V_EMPTY as i64);
                    let exc_bb = fb.create_block();
                    let cont_bb = fb.create_block();
                    fb.set_cold_block(exc_bb);
                    fb.ins().brif(is_exc, exc_bb, &[], cont_bb, &[]);
                    fb.switch_to_block(exc_bb);
                    fb.ins().return_(&[ret]);
                    fb.switch_to_block(cont_bb);
                    ret
                }
                SsaOp::LoopTickCheck => {
                    if let Some(slot) = loop_tick_slot {
                        let cur = fb.ins().stack_load(I64, I32, slot, 0);
                        let dec = fb.ins().iadd_imm_s(cur, -1);
                        fb.ins().stack_store(I64, dec, slot, 0);
                        let expired = fb.ins().icmp_imm_s(IntCC::SignedLessThanOrEqual, dec, 0);
                        let poll_bb = fb.create_block();
                        let cont_bb = fb.create_block();
                        fb.set_cold_block(poll_bb);
                        fb.ins().brif(expired, poll_bb, &[], cont_bb, &[]);

                        fb.switch_to_block(poll_bb);
                        let reset = fb.ins().iconst(I32, i64::from(LOOP_CHECK_STRIDE));
                        fb.ins().stack_store(I64, reset, slot, 0);
                        let call = fb.ins().call(tramp_loop, &[rt_ptr]);
                        let threw = fb.inst_results(call)[0];
                        let is_err = fb.ins().icmp_imm_s(IntCC::NotEqual, threw, 0);
                        let err_bb = fb.create_block();
                        fb.set_cold_block(err_bb);
                        fb.ins().brif(is_err, err_bb, &[], cont_bb, &[]);

                        fb.switch_to_block(err_bb);
                        let empty = fb.ins().iconst(I64, V_EMPTY as i64);
                        fb.ins().return_(&[empty]);

                        fb.switch_to_block(cont_bb);
                    }
                    fb.ins().iconst(I8, 1)
                }
                SsaOp::LoopTickCheckIv(iv) => {
                    let masked = fb
                        .ins()
                        .band_imm_s(vals[iv], i64::from(LOOP_CHECK_STRIDE - 1));
                    let expired = fb.ins().icmp_imm_s(IntCC::Equal, masked, 0);
                    let poll_bb = fb.create_block();
                    let cont_bb = fb.create_block();
                    fb.set_cold_block(poll_bb);
                    fb.ins().brif(expired, poll_bb, &[], cont_bb, &[]);

                    fb.switch_to_block(poll_bb);
                    let call = fb.ins().call(tramp_loop, &[rt_ptr]);
                    let threw = fb.inst_results(call)[0];
                    let is_err = fb.ins().icmp_imm_s(IntCC::NotEqual, threw, 0);
                    let err_bb = fb.create_block();
                    fb.set_cold_block(err_bb);
                    fb.ins().brif(is_err, err_bb, &[], cont_bb, &[]);

                    fb.switch_to_block(err_bb);
                    let empty = fb.ins().iconst(I64, V_EMPTY as i64);
                    fb.ins().return_(&[empty]);

                    fb.switch_to_block(cont_bb);
                    fb.ins().iconst(I8, 1)
                }
            };

            if inst.ty.needs_gc_root() {
                fb.declare_value_needs_stack_map(res);
            }
            vals.insert(inst.id, res);
        }

        // Lower block terminator.
        match &sb.term {
            SsaTerm::Jump { target, args } => {
                let bargs: Vec<BlockArg> = args.iter().map(|a| BlockArg::Value(vals[a])).collect();
                fb.ins()
                    .jump(clif_blocks[target.0 as usize].unwrap(), &bargs);
            }
            SsaTerm::Branch {
                cond,
                then_bb,
                then_args,
                else_bb,
                else_args,
            } => {
                let targs: Vec<BlockArg> =
                    then_args.iter().map(|a| BlockArg::Value(vals[a])).collect();
                let eargs: Vec<BlockArg> =
                    else_args.iter().map(|a| BlockArg::Value(vals[a])).collect();
                fb.ins().brif(
                    vals[cond],
                    clif_blocks[then_bb.0 as usize].unwrap(),
                    &targs,
                    clif_blocks[else_bb.0 as usize].unwrap(),
                    &eargs,
                );
            }
            SsaTerm::Return(v) => {
                let rv = vals[v];
                fb.ins().return_(&[rv]);
            }
            SsaTerm::Deopt(did) => {
                let dbb = make_deopt_block(&mut fb, *did, &vals);
                fb.ins().jump(dbb, &[]);
            }
        }
    }

    // Emit cold deopt side-exit blocks!
    for (dbb, deopt_id, captured) in pending_deopts {
        fb.switch_to_block(dbb);
        let snap = &func.deopts[deopt_id.0 as usize];
        let mk = fb.ins().iconst(I64, meta_key as i64);
        if snap.is_pure_prefix {
            let reason = fb.ins().iconst(I32, i64::from(snap.reason));
            let args_ptr = if let Some(slot) = entry_args_slot {
                for (i, &p) in formal_params.iter().enumerate() {
                    fb.ins().stack_store(I64, p, slot, (i as i32) * 8);
                }
                fb.ins().stack_addr(I64, slot, 0)
            } else {
                fb.ins().iconst(I64, 0)
            };
            let argc = fb.ins().iconst(I32, i64::from(func.param_count));
            let call = fb.ins().call(
                tramp_deopt_entry,
                &[rt_ptr, mk, reason, env_ref, this_bits, args_ptr, argc],
            );
            let ret = fb.inst_results(call)[0];
            fb.ins().return_(&[ret]);
        } else {
            let did = fb.ins().iconst(I32, i64::from(deopt_id.0));
            let (live_ptr, live_len) = if let Some(slot) = mid_live_slot
                && !captured.is_empty()
            {
                for (i, &(_vid, vty, cv)) in captured.iter().enumerate() {
                    let boxed = box_for_deopt(&mut fb, cv, vty);
                    fb.ins().stack_store(I64, boxed, slot, (i as i32) * 8);
                }
                (
                    fb.ins().stack_addr(I64, slot, 0),
                    fb.ins().iconst(I32, captured.len() as i64),
                )
            } else {
                (fb.ins().iconst(I64, 0), fb.ins().iconst(I32, 0))
            };
            let call = fb.ins().call(
                tramp_deopt_mid,
                &[rt_ptr, mk, did, this_bits, live_ptr, live_len],
            );
            let ret = fb.inst_results(call)[0];
            fb.ins().return_(&[ret]);
        }
    }

    fb.seal_all_blocks();
    // `finalize()` runs `cranelift-frontend`'s safepoint spill + `UserStackMap` pass!
    fb.finalize(frontend_config);
    Ok(())
}

#[inline]
fn emit_obj_ptr(
    fb: &mut FunctionBuilder<'_>,
    rt_ptr: Value,
    obj_ref: Value,
    rt_flags: MemFlagsData,
) -> Value {
    let objs_base = fb
        .ins()
        .load(I64, rt_flags, rt_ptr, RT_OFF_OBJECTS_PTR as i32);
    let idx64 = fb.ins().uextend(I64, obj_ref);
    let off = fb.ins().ishl_imm_s(idx64, i64::from(OBJ_SLOT_SHIFT));
    fb.ins().iadd(objs_base, off)
}

#[inline]
fn emit_box_f64(fb: &mut FunctionBuilder<'_>, f: Value) -> Value {
    let bits = fb.ins().bitcast(I64, MemFlagsData::new(), f);
    let is_nan = fb.ins().fcmp(FloatCC::NotEqual, f, f);
    let canon = fb.ins().iconst(I64, V_CANON_NAN as i64);
    fb.ins().select(is_nan, canon, bits)
}

fn box_for_deopt(fb: &mut FunctionBuilder<'_>, v: Value, ty: SsaType) -> Value {
    match ty {
        SsaType::Any => v,
        SsaType::Int32 => {
            let ext = fb.ins().sextend(I64, v);
            fb.ins().iadd_imm_s(ext, V_INT_BIAS as i64)
        }
        SsaType::Float64 => emit_box_f64(fb, v),
        SsaType::Bool => {
            let ext = fb.ins().uextend(I64, v);
            fb.ins().bor_imm_s(ext, V_BOOL_FALSE as i64)
        }
        SsaType::U32 => {
            let ext = fb.ins().uextend(I64, v);
            fb.ins().iadd_imm_s(ext, V_INT_BIAS as i64)
        }
        SsaType::ObjRef => {
            let ext = fb.ins().uextend(I64, v);
            fb.ins().bor_imm_s(ext, ((TAG_OBJECT as u64) << 32) as i64)
        }
        SsaType::Ptr => fb.ins().iconst(I64, V_UNDEFINED as i64),
    }
}

/// Exact ECMA-262 `ToInt32(f64)` using fast range check (`-2^31 <= f < 2^31`)
/// with fallback to `f64 -> i64` modulo `2^32` for large finite numbers and `0`
/// for NaN/Inf.
fn emit_js_f64_to_i32(fb: &mut FunctionBuilder<'_>, f: Value) -> Value {
    let lo = fb
        .ins()
        .f64const(Ieee64::with_bits((-2147483648.0f64).to_bits()));
    let hi = fb
        .ins()
        .f64const(Ieee64::with_bits((2147483648.0f64).to_bits()));
    let ge_lo = fb.ins().fcmp(FloatCC::GreaterThanOrEqual, f, lo);
    let lt_hi = fb.ins().fcmp(FloatCC::LessThan, f, hi);
    let fast_ok = fb.ins().band(ge_lo, lt_hi);
    let fast_bb = fb.create_block();
    let slow_bb = fb.create_block();
    let join_bb = fb.create_block();
    fb.append_block_param(join_bb, I32);
    fb.set_cold_block(slow_bb);
    fb.ins().brif(fast_ok, fast_bb, &[], slow_bb, &[]);

    fb.switch_to_block(fast_bb);
    let i_fast = fb.ins().fcvt_to_sint_sat(I32, f);
    fb.ins().jump(join_bb, &[BlockArg::Value(i_fast)]);

    fb.switch_to_block(slow_bb);
    // Truncate finite values in `[-2^53, 2^53]` via `i64` then wrap to `i32`;
    // NaN / Inf / |f| >= 2^53 produce 0 (since multiples of 2^32 mod 2^32 == 0).
    let abs_f = fb.ins().fabs(f);
    let lim = fb
        .ins()
        .f64const(Ieee64::with_bits(4503599627370496.0f64.to_bits()));
    let in_53 = fb.ins().fcmp(FloatCC::LessThan, abs_f, lim);
    let i64_val = fb.ins().fcvt_to_sint_sat(I64, f);
    let i32_wrap = fb.ins().ireduce(I32, i64_val);
    let zero = fb.ins().iconst(I32, 0);
    let slow_res = fb.ins().select(in_53, i32_wrap, zero);
    fb.ins().jump(join_bb, &[BlockArg::Value(slow_res)]);

    fb.switch_to_block(join_bb);
    fb.block_params(join_bb)[0]
}

fn emit_gc_write_barrier(
    fb: &mut FunctionBuilder<'_>,
    rt_ptr: Value,
    obj_ref: Value,
    obj_ptr: Value,
    stored_val: Value,
    obj_header_flags: MemFlagsData,
    tramp_barrier: FuncRef,
) {
    let shifted = fb
        .ins()
        .iadd_imm_s(stored_val, (V_GC_LO.wrapping_neg()) as i64);
    let is_gc = fb
        .ins()
        .icmp_imm_s(IntCC::UnsignedLessThan, shifted, V_GC_RANGE as i64);
    let chk_bb = fb.create_block();
    let call_bb = fb.create_block();
    let done_bb = fb.create_block();
    fb.set_cold_block(chk_bb);
    fb.set_cold_block(call_bb);
    fb.ins().brif(is_gc, chk_bb, &[], done_bb, &[]);

    fb.switch_to_block(chk_bb);
    let bar = fb
        .ins()
        .uload8(I32, obj_header_flags, obj_ptr, OBJ_OFF_GC_BARRIER as i32);
    let armed = fb.ins().icmp_imm_s(IntCC::NotEqual, bar, 0);
    fb.ins().brif(armed, call_bb, &[], done_bb, &[]);

    fb.switch_to_block(call_bb);
    fb.ins().call(tramp_barrier, &[rt_ptr, obj_ref]);
    fb.ins().jump(done_bb, &[]);

    fb.switch_to_block(done_bb);
}

fn emit_load_ta_elem(
    fb: &mut FunctionBuilder<'_>,
    ptr: Value,
    idx: Value,
    kind: TypedArrayKind,
    flags: MemFlagsData,
) -> Result<Value, String> {
    let idx64 = fb.ins().uextend(I64, idx);
    let addr = |fb: &mut FunctionBuilder<'_>, shift: i64| {
        if shift == 0 {
            fb.ins().iadd(ptr, idx64)
        } else {
            let off = fb.ins().ishl_imm_s(idx64, shift);
            fb.ins().iadd(ptr, off)
        }
    };
    Ok(match kind {
        TypedArrayKind::Int8 => {
            let a = addr(fb, 0);
            fb.ins().sload8(I32, flags, a, 0)
        }
        TypedArrayKind::Uint8 | TypedArrayKind::Uint8Clamped => {
            let a = addr(fb, 0);
            fb.ins().uload8(I32, flags, a, 0)
        }
        TypedArrayKind::Int16 => {
            let a = addr(fb, 1);
            fb.ins().sload16(I32, flags, a, 0)
        }
        TypedArrayKind::Uint16 => {
            let a = addr(fb, 1);
            fb.ins().uload16(I32, flags, a, 0)
        }
        TypedArrayKind::Int32 => {
            let a = addr(fb, 2);
            fb.ins().load(I32, flags, a, 0)
        }
        TypedArrayKind::Uint32 => {
            let a = addr(fb, 2);
            let u = fb.ins().load(I32, flags, a, 0);
            fb.ins().fcvt_from_uint(F64, u)
        }
        TypedArrayKind::Float32 => {
            let a = addr(fb, 2);
            let f32v = fb.ins().load(F32, flags, a, 0);
            fb.ins().fpromote(F64, f32v)
        }
        TypedArrayKind::Float64 => {
            let a = addr(fb, 3);
            fb.ins().load(F64, flags, a, 0)
        }
        other => {
            return Err(format!(
                "unsupported TypedArrayKind in SSA lower: {other:?}"
            ));
        }
    })
}

fn emit_store_ta_elem(
    fb: &mut FunctionBuilder<'_>,
    ptr: Value,
    idx: Value,
    kind: TypedArrayKind,
    val: Value,
    flags: MemFlagsData,
) -> Result<(), String> {
    let idx64 = fb.ins().uextend(I64, idx);
    let addr = |fb: &mut FunctionBuilder<'_>, shift: i64| {
        if shift == 0 {
            fb.ins().iadd(ptr, idx64)
        } else {
            let off = fb.ins().ishl_imm_s(idx64, shift);
            fb.ins().iadd(ptr, off)
        }
    };
    match kind {
        TypedArrayKind::Int8 | TypedArrayKind::Uint8 => {
            let a = addr(fb, 0);
            let b = fb.ins().ireduce(I8, val);
            fb.ins().store(flags, b, a, 0);
        }
        TypedArrayKind::Uint8Clamped => {
            let a = addr(fb, 0);
            let zero = fb.ins().iconst(I32, 0);
            let max = fb.ins().iconst(I32, 255);
            let c1 = fb.ins().smax(val, zero);
            let c2 = fb.ins().smin(c1, max);
            let b = fb.ins().ireduce(I8, c2);
            fb.ins().store(flags, b, a, 0);
        }
        TypedArrayKind::Int16 | TypedArrayKind::Uint16 => {
            let a = addr(fb, 1);
            let h = fb.ins().ireduce(I16, val);
            fb.ins().store(flags, h, a, 0);
        }
        TypedArrayKind::Int32 => {
            let a = addr(fb, 2);
            fb.ins().store(flags, val, a, 0);
        }
        TypedArrayKind::Uint32 => {
            let a = addr(fb, 2);
            let i = emit_js_f64_to_i32(fb, val);
            fb.ins().store(flags, i, a, 0);
        }
        TypedArrayKind::Float32 => {
            let a = addr(fb, 2);
            let f32v = fb.ins().fdemote(F32, val);
            fb.ins().store(flags, f32v, a, 0);
        }
        TypedArrayKind::Float64 => {
            let a = addr(fb, 3);
            fb.ins().store(flags, val, a, 0);
        }
        other => {
            return Err(format!(
                "unsupported TypedArrayKind store in SSA lower: {other:?}"
            ));
        }
    }
    Ok(())
}

fn emit_load_arr_elem(
    fb: &mut FunctionBuilder<'_>,
    ptr: Value,
    idx: Value,
    elem_kind: u8,
    flags: MemFlagsData,
) -> Result<Value, String> {
    let idx64 = fb.ins().uextend(I64, idx);
    match elem_kind {
        ARRAY_ELEM_I32 => {
            let off = fb.ins().ishl_imm_s(idx64, 2);
            let a = fb.ins().iadd(ptr, off);
            Ok(fb.ins().load(I32, flags, a, 0))
        }
        ARRAY_ELEM_F64 => {
            let off = fb.ins().ishl_imm_s(idx64, 3);
            let a = fb.ins().iadd(ptr, off);
            Ok(fb.ins().load(F64, flags, a, 0))
        }
        ARRAY_ELEM_BOXED => {
            let off = fb.ins().ishl_imm_s(idx64, 3);
            let a = fb.ins().iadd(ptr, off);
            Ok(fb.ins().load(I64, flags, a, 0))
        }
        other => Err(format!("unsupported ARRAY_ELEM kind {other}")),
    }
}

fn emit_store_arr_elem(
    fb: &mut FunctionBuilder<'_>,
    ptr: Value,
    idx: Value,
    elem_kind: u8,
    val: Value,
    flags: MemFlagsData,
) -> Result<(), String> {
    let idx64 = fb.ins().uextend(I64, idx);
    match elem_kind {
        ARRAY_ELEM_I32 => {
            let off = fb.ins().ishl_imm_s(idx64, 2);
            let a = fb.ins().iadd(ptr, off);
            fb.ins().store(flags, val, a, 0);
            Ok(())
        }
        ARRAY_ELEM_F64 => {
            let off = fb.ins().ishl_imm_s(idx64, 3);
            let a = fb.ins().iadd(ptr, off);
            fb.ins().store(flags, val, a, 0);
            Ok(())
        }
        ARRAY_ELEM_BOXED => {
            let off = fb.ins().ishl_imm_s(idx64, 3);
            let a = fb.ins().iadd(ptr, off);
            fb.ins().store(flags, val, a, 0);
            Ok(())
        }
        other => Err(format!("unsupported ARRAY_ELEM store kind {other}")),
    }
}
