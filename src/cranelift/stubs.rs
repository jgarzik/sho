//! Standalone Cranelift IR stub and bridge builders for `shoken`'s
//! `CallConv::Tail` <-> `CallConv::SystemV` / T1 / Host / OSR transitions.

use std::mem::{offset_of, size_of};

use cranelift_codegen::ir::condcodes::IntCC;
use cranelift_codegen::ir::types::{F32, F64, I32, I64};
use cranelift_codegen::ir::{
    AbiParam, Block, BlockArg, ExternalName, FuncRef, Function, InstBuilder, SigRef, Signature,
    UserExternalName, UserFuncName, Value,
};
use cranelift_codegen::isa::{CallConv, TargetFrontendConfig};
use cranelift_frontend::{FunctionBuilder, FunctionBuilderContext};

use super::translate::{
    Mf, NS_CLIF_TO_T1, NS_OSR_ENTRY, NS_WASM_FUNC, attach_stack_limit, clif_to_t1_sig, clif_type,
    wasm_tail_sig,
};
use crate::binary::{FuncType, ValType};
use crate::runtime::{FuncTableEntry, ResolvedFunc, RuntimeHelpers, StoreRuntime, VmCtx};

const VAL_SLOT_BYTES: i32 = size_of::<crate::runtime::ValSlot>() as i32;
const _: () = assert!(size_of::<crate::runtime::ValSlot>() == 16);
const _: () = assert!(size_of::<crate::runtime::RawVal>() == 8);

/// Stores `val` into `base_ptr + idx * 16` in `ValSlot` layout (lo bits in `+0`).
pub(super) fn store_val_slot(
    builder: &mut FunctionBuilder<'_>,
    mf: Mf,
    base_ptr: Value,
    idx: usize,
    val: Value,
    ty: ValType,
) {
    let bits = match ty {
        ValType::I32 => builder.ins().uextend(I64, val),
        ValType::I64 => val,
        ValType::F32 => {
            let b32 = builder.ins().bitcast(I32, mf.plain, val);
            builder.ins().uextend(I64, b32)
        }
        ValType::F64 => builder.ins().bitcast(I64, mf.plain, val),
        _ => unreachable!(),
    };
    builder
        .ins()
        .store(mf.trusted, bits, base_ptr, (idx as i32) * VAL_SLOT_BYTES);
}

/// Loads `ty` from `base_ptr + idx * VAL_SLOT_BYTES` in `ValSlot` layout.
pub(super) fn load_val_slot(
    builder: &mut FunctionBuilder<'_>,
    mf: Mf,
    base_ptr: Value,
    idx: usize,
    ty: ValType,
) -> Value {
    let bits = builder
        .ins()
        .load(I64, mf.trusted, base_ptr, (idx as i32) * VAL_SLOT_BYTES);
    match ty {
        ValType::I32 => builder.ins().ireduce(I32, bits),
        ValType::I64 => bits,
        ValType::F32 => {
            let b32 = builder.ins().ireduce(I32, bits);
            builder.ins().bitcast(F32, mf.plain, b32)
        }
        ValType::F64 => builder.ins().bitcast(F64, mf.plain, bits),
        _ => unreachable!(),
    }
}

/// Shared Cranelift→T1/Host fallback dispatch used by both `build_import_stub_ir`
/// and `translate_call_indirect`. Spills `wasm_args` to `store_rt.call_args`,
/// branches on `callee_vmctx != 0` (T1 WASM vs Host callback), reloads
/// `store_rt.call_rets` after the call, and either returns or jumps to `merge_blk`.
#[allow(clippy::too_many_arguments)]
pub(super) fn emit_non_clif_dispatch(
    builder: &mut FunctionBuilder<'_>,
    mf: Mf,
    vmctx: Value,
    store_rt: Value,
    resolved_base: Value,
    resolved_off: i32,
    callee_vmctx: Value,
    wasm_args: &[Value],
    ft: &FuncType,
    clif_to_t1: FuncRef,
    host_sig_ref: SigRef,
    merge_blk: Option<Block>,
) {
    // Load `call_args` with `mf.trusted` (not `mf.readonly`) because re-entrant
    // calls/instantiations can reallocate `Store::call_args` and `Store::call_rets`.
    let call_args_ptr = builder.ins().load(
        I64,
        mf.trusted,
        store_rt,
        offset_of!(StoreRuntime, call_args) as i32,
    );
    for (i, (&val, &ty)) in wasm_args.iter().zip(ft.params.iter()).enumerate() {
        store_val_slot(builder, mf, call_args_ptr, i, val, ty);
    }

    let t1_blk = builder.create_block();
    let host_blk = builder.create_block();
    builder.set_cold_block(t1_blk);
    builder.set_cold_block(host_blk);
    let is_t1 = builder.ins().icmp_imm_s(IntCC::NotEqual, callee_vmctx, 0);
    builder.ins().brif(is_t1, t1_blk, &[], host_blk, &[]);

    let finish_rets = |builder: &mut FunctionBuilder<'_>| {
        let rets_ptr = builder.ins().load(
            I64,
            mf.trusted,
            store_rt,
            offset_of!(StoreRuntime, call_rets) as i32,
        );
        let rets: Vec<Value> = ft
            .results
            .iter()
            .enumerate()
            .map(|(i, &ty)| load_val_slot(builder, mf, rets_ptr, i, ty))
            .collect();
        if let Some(mb) = merge_blk {
            let bargs: Vec<BlockArg> = rets.into_iter().map(BlockArg::Value).collect();
            builder.ins().jump(mb, &bargs);
        } else {
            builder.ins().return_(&rets);
        }
    };

    // T1 WASM callee path.
    builder.switch_to_block(t1_blk);
    builder.seal_block(t1_blk);
    let callee_entry = builder.ins().load(
        I64,
        mf.trusted,
        resolved_base,
        resolved_off + offset_of!(ResolvedFunc, entry_ptr) as i32,
    );
    let callee_mem0 = builder.ins().load(
        I64,
        mf.trusted,
        resolved_base,
        resolved_off + offset_of!(ResolvedFunc, mem0_base) as i32,
    );
    builder
        .ins()
        .call(clif_to_t1, &[callee_vmctx, callee_entry, callee_mem0]);
    finish_rets(builder);

    // Host callback path.
    builder.switch_to_block(host_blk);
    builder.seal_block(host_blk);
    let func_addr = builder.ins().load(
        I32,
        mf.trusted,
        resolved_base,
        resolved_off + offset_of!(ResolvedFunc, func_addr) as i32,
    );
    let helpers = builder
        .ins()
        .load(I64, mf.readonly, vmctx, offset_of!(VmCtx, helpers) as i32);
    let call_host_fn = builder.ins().load(
        I64,
        mf.readonly,
        helpers,
        offset_of!(RuntimeHelpers, call_host) as i32,
    );
    let fp = builder.ins().get_frame_pointer(I64);
    let prev_fp = builder.ins().load(I64, mf.trusted, fp, 0);
    let ra = builder.ins().get_return_address(I64);
    let one = builder.ins().iconst(I32, 1);
    builder.ins().call_indirect(
        host_sig_ref,
        call_host_fn,
        &[vmctx, func_addr, prev_fp, ra, one],
    );
    finish_rets(builder);
}

/// Builds a Cranelift `CallConv::Tail` import dispatcher stub for `import_idx`:
/// - If `target.clif_entry_ptr != null`: `return_call_indirect` directly (zero thunk).
/// - Else if `target.vmctx != null`: spill args to `call_args`, call `clif_to_t1_tramp`, load `call_rets`.
/// - Else (host callback): spill args to `call_args`, call `helpers.call_host`, load `call_rets`.
pub(super) fn build_import_stub_ir(
    import_idx: u32,
    ft: &FuncType,
    fb_ctx: &mut FunctionBuilderContext,
    frontend_config: TargetFrontendConfig,
) -> Function {
    let mut sig = wasm_tail_sig(ft);
    sig.params[0].purpose = cranelift_codegen::ir::ArgumentPurpose::VMContext;
    let mut func = Function::with_name_signature(UserFuncName::user(NS_WASM_FUNC, import_idx), sig);
    let mf = Mf::new();
    attach_stack_limit(&mut func, mf);

    let clif_sig_ref = func.import_signature(wasm_tail_sig(ft));
    let clif_to_t1_name =
        func.declare_imported_user_function(UserExternalName::new(NS_CLIF_TO_T1, 0));
    let clif_to_t1_sig_ref = func.import_signature(clif_to_t1_sig());
    let clif_to_t1_ref = func.import_function(cranelift_codegen::ir::ExtFuncData {
        name: ExternalName::user(clif_to_t1_name),
        signature: clif_to_t1_sig_ref,
        colocated: true,
        patchable: false,
    });

    let mut host_sig = Signature::new(CallConv::SystemV);
    host_sig.params.push(AbiParam::new(I64)); // ctx
    host_sig.params.push(AbiParam::new(I32)); // func_addr
    host_sig.params.push(AbiParam::new(I64)); // caller_rbp
    host_sig.params.push(AbiParam::new(I64)); // caller_pc
    host_sig.params.push(AbiParam::new(I32)); // is_ret_addr
    host_sig.returns.push(AbiParam::new(I64));
    let host_sig_ref = func.import_signature(host_sig);

    let mut builder = FunctionBuilder::new(&mut func, fb_ctx);
    let entry = builder.create_block();
    builder.append_block_params_for_function_params(entry);
    builder.switch_to_block(entry);
    builder.seal_block(entry);

    let entry_params: Vec<Value> = builder.block_params(entry).to_vec();
    let vmctx = entry_params[0];
    let wasm_args = &entry_params[1..];

    let targets_ptr = builder.ins().load(
        I64,
        mf.readonly,
        vmctx,
        offset_of!(VmCtx, import_targets) as i32,
    );
    let base_off = (import_idx as i32) * (size_of::<ResolvedFunc>() as i32);
    let clif_ptr = builder.ins().load(
        I64,
        mf.trusted,
        targets_ptr,
        base_off + offset_of!(ResolvedFunc, clif_entry_ptr) as i32,
    );
    let callee_vmctx = builder.ins().load(
        I64,
        mf.trusted,
        targets_ptr,
        base_off + offset_of!(ResolvedFunc, vmctx) as i32,
    );

    let clif_blk = builder.create_block();
    let non_clif_blk = builder.create_block();
    builder.set_cold_block(non_clif_blk);

    let is_clif = builder.ins().icmp_imm_s(IntCC::NotEqual, clif_ptr, 0);
    builder
        .ins()
        .brif(is_clif, clif_blk, &[], non_clif_blk, &[]);

    // Fast path: Cranelift -> Cranelift direct tail jump!
    builder.switch_to_block(clif_blk);
    builder.seal_block(clif_blk);
    let mut call_args = Vec::with_capacity(wasm_args.len() + 1);
    call_args.push(callee_vmctx);
    call_args.extend_from_slice(wasm_args);
    builder
        .ins()
        .return_call_indirect(clif_sig_ref, clif_ptr, &call_args);

    // Non-Cranelift path: spill arguments to `store_rt.call_args`, then branch on T1 vs Host.
    builder.switch_to_block(non_clif_blk);
    builder.seal_block(non_clif_blk);
    let store_rt = builder
        .ins()
        .load(I64, mf.readonly, vmctx, offset_of!(VmCtx, store_rt) as i32);
    emit_non_clif_dispatch(
        &mut builder,
        mf,
        vmctx,
        store_rt,
        targets_ptr,
        base_off,
        callee_vmctx,
        wasm_args,
        ft,
        clif_to_t1_ref,
        host_sig_ref,
        None,
    );

    builder.finalize(frontend_config);
    func
}

/// Builds a `CallConv::SystemV` general bridge `extern "C" fn(vmctx, call_args)`
/// calling `target_func_idx` in Cranelift's native `CallConv::Tail` ABI, then
/// reloading `store_rt.call_rets` AFTER the call to store multi-value results.
pub(super) fn build_general_t1_bridge_ir(
    target_func_idx: u32,
    ft: &FuncType,
    fb_ctx: &mut FunctionBuilderContext,
    frontend_config: TargetFrontendConfig,
) -> Function {
    let mut bridge_sig = Signature::new(CallConv::SystemV);
    bridge_sig.params.push(AbiParam::special(
        I64,
        cranelift_codegen::ir::ArgumentPurpose::VMContext,
    )); // vmctx
    bridge_sig.params.push(AbiParam::new(I64)); // call_args
    let mut func = Function::with_name_signature(UserFuncName::default(), bridge_sig);
    let mf = Mf::new();
    attach_stack_limit(&mut func, mf);

    let target_name =
        func.declare_imported_user_function(UserExternalName::new(NS_WASM_FUNC, target_func_idx));
    let target_sig_ref = func.import_signature(wasm_tail_sig(ft));
    let target_ref = func.import_function(cranelift_codegen::ir::ExtFuncData {
        name: ExternalName::user(target_name),
        signature: target_sig_ref,
        colocated: true,
        patchable: false,
    });

    let mut builder = FunctionBuilder::new(&mut func, fb_ctx);
    let entry = builder.create_block();
    builder.append_block_params_for_function_params(entry);
    builder.switch_to_block(entry);
    builder.seal_block(entry);

    let vmctx = builder.block_params(entry)[0];
    let args_ptr = builder.block_params(entry)[1];

    let mut call_args = Vec::with_capacity(ft.params.len() + 1);
    call_args.push(vmctx);
    for (i, &ty) in ft.params.iter().enumerate() {
        call_args.push(load_val_slot(&mut builder, mf, args_ptr, i, ty));
    }
    let call_inst = builder.ins().call(target_ref, &call_args);
    let results: Vec<Value> = builder.inst_results(call_inst).to_vec();
    if !results.is_empty() {
        let store_rt =
            builder
                .ins()
                .load(I64, mf.readonly, vmctx, offset_of!(VmCtx, store_rt) as i32);
        let rets_ptr = builder.ins().load(
            I64,
            mf.trusted,
            store_rt,
            offset_of!(StoreRuntime, call_rets) as i32,
        );
        for (i, (&val, &ty)) in results.iter().zip(ft.results.iter()).enumerate() {
            store_val_slot(&mut builder, mf, rets_ptr, i, val, ty);
        }
    }
    builder.ins().return_(&[]);
    builder.finalize(frontend_config);
    func
}

/// Builds the Cranelift `CallConv::Tail` signature for a targeted OSR entry
/// function: `(vmctx: i64 [VMContext], state_ptr: i64) -> ft.results`.
pub(super) fn osr_tail_sig(ft: &FuncType) -> Signature {
    let mut sig = Signature::new(CallConv::Tail);
    sig.params.push(AbiParam::special(
        I64,
        cranelift_codegen::ir::ArgumentPurpose::VMContext,
    ));
    sig.params.push(AbiParam::new(I64));
    for &r in &ft.results {
        sig.returns.push(AbiParam::new(clif_type(r)));
    }
    sig
}

/// Builds a `CallConv::SystemV` bridge
/// `extern "C" fn(vmctx: *mut VmCtx, state_ptr: *const u64) -> u64`
/// that invokes `NS_OSR_ENTRY(vmctx, state_ptr)` (`CallConv::Tail`), stores any
/// multi-value results into `store_rt.call_rets[k]`, and returns result 0 as a
/// raw 64-bit bit pattern in `rax` (matching baseline T1's epilogue ABI).
pub(super) fn build_osr_bridge_ir(
    ft: &FuncType,
    fb_ctx: &mut FunctionBuilderContext,
    frontend_config: TargetFrontendConfig,
) -> Function {
    let mut bridge_sig = Signature::new(CallConv::SystemV);
    bridge_sig.params.push(AbiParam::special(
        I64,
        cranelift_codegen::ir::ArgumentPurpose::VMContext,
    ));
    bridge_sig.params.push(AbiParam::new(I64));
    bridge_sig.returns.push(AbiParam::new(I64));
    let mut func = Function::with_name_signature(UserFuncName::default(), bridge_sig);
    let mf = Mf::new();
    attach_stack_limit(&mut func, mf);

    let target_name = func.declare_imported_user_function(UserExternalName::new(NS_OSR_ENTRY, 0));
    let target_sig_ref = func.import_signature(osr_tail_sig(ft));
    let target_ref = func.import_function(cranelift_codegen::ir::ExtFuncData {
        name: ExternalName::user(target_name),
        signature: target_sig_ref,
        colocated: true,
        patchable: false,
    });

    let mut builder = FunctionBuilder::new(&mut func, fb_ctx);
    let entry = builder.create_block();
    builder.append_block_params_for_function_params(entry);
    builder.switch_to_block(entry);
    builder.seal_block(entry);

    let vmctx = builder.block_params(entry)[0];
    let state_ptr = builder.block_params(entry)[1];

    let call_inst = builder.ins().call(target_ref, &[vmctx, state_ptr]);
    let results: Vec<Value> = builder.inst_results(call_inst).to_vec();

    if results.len() > 1 {
        let store_rt =
            builder
                .ins()
                .load(I64, mf.readonly, vmctx, offset_of!(VmCtx, store_rt) as i32);
        let rets_ptr = builder.ins().load(
            I64,
            mf.trusted,
            store_rt,
            offset_of!(StoreRuntime, call_rets) as i32,
        );
        for (i, (&val, &ty)) in results.iter().zip(ft.results.iter()).enumerate() {
            store_val_slot(&mut builder, mf, rets_ptr, i, val, ty);
        }
    }

    let ret0 = if let Some((&val, &ty)) = results.first().zip(ft.results.first()) {
        match ty {
            ValType::I32 => builder.ins().uextend(I64, val),
            ValType::I64 => val,
            ValType::F32 => {
                let bits = builder.ins().bitcast(I32, mf.plain, val);
                builder.ins().uextend(I64, bits)
            }
            ValType::F64 => builder.ins().bitcast(I64, mf.plain, val),
            _ => unreachable!("non-scalar OSR return type"),
        }
    } else {
        builder.ins().iconst(I64, 0)
    };
    builder.ins().return_(&[ret0]);
    builder.finalize(frontend_config);
    func
}

/// Builds a standalone `CallConv::Tail` local-callee dispatcher for OSR entries
/// so `call`/`return_call` to sibling functions in the same module dispatches
/// dynamically through `vmctx.func_addrs[func_idx]` -> `store_rt.funcs_ptr`:
/// - If `clif_delta != 0`: `return_call_indirect` straight to Cranelift body.
/// - Else (still T1): spill args to `call_args`, call `clif_to_t1_tramp`, load `call_rets`.
pub(super) fn build_local_osr_callee_stub_ir(
    callee_func_idx: u32,
    ft: &FuncType,
    fb_ctx: &mut FunctionBuilderContext,
    frontend_config: TargetFrontendConfig,
) -> Function {
    let mut sig = wasm_tail_sig(ft);
    sig.params[0].purpose = cranelift_codegen::ir::ArgumentPurpose::VMContext;
    let mut func =
        Function::with_name_signature(UserFuncName::user(NS_WASM_FUNC, callee_func_idx), sig);
    let mf = Mf::new();
    attach_stack_limit(&mut func, mf);

    let clif_sig_ref = func.import_signature(wasm_tail_sig(ft));
    let clif_to_t1_name =
        func.declare_imported_user_function(UserExternalName::new(NS_CLIF_TO_T1, 0));
    let clif_to_t1_sig_ref = func.import_signature(clif_to_t1_sig());
    let clif_to_t1_ref = func.import_function(cranelift_codegen::ir::ExtFuncData {
        name: ExternalName::user(clif_to_t1_name),
        signature: clif_to_t1_sig_ref,
        colocated: true,
        patchable: false,
    });

    let mut builder = FunctionBuilder::new(&mut func, fb_ctx);
    let entry = builder.create_block();
    builder.append_block_params_for_function_params(entry);
    builder.switch_to_block(entry);
    builder.seal_block(entry);

    let entry_params: Vec<Value> = builder.block_params(entry).to_vec();
    let vmctx = entry_params[0];
    let wasm_args = &entry_params[1..];

    let func_addrs_ptr = builder.ins().load(
        I64,
        mf.readonly,
        vmctx,
        offset_of!(VmCtx, func_addrs) as i32,
    );
    let func_addr32 = builder.ins().load(
        I32,
        mf.readonly,
        func_addrs_ptr,
        (callee_func_idx as i32) * 4,
    );
    let func_addr64 = builder.ins().uextend(I64, func_addr32);

    let store_rt = builder
        .ins()
        .load(I64, mf.readonly, vmctx, offset_of!(VmCtx, store_rt) as i32);
    let funcs_ptr = builder.ins().load(
        I64,
        mf.trusted,
        store_rt,
        offset_of!(StoreRuntime, funcs_ptr) as i32,
    );
    let byte_off = builder
        .ins()
        .imul_imm_s(func_addr64, size_of::<FuncTableEntry>() as i64);
    let fe_ptr = builder.ins().iadd(funcs_ptr, byte_off);

    let entry_ptr = builder.ins().load(
        I64,
        mf.trusted,
        fe_ptr,
        offset_of!(FuncTableEntry, entry_ptr) as i32,
    );
    let clif_delta32 = builder.ins().load(
        I32,
        mf.trusted,
        fe_ptr,
        offset_of!(FuncTableEntry, clif_delta) as i32,
    );

    let clif_blk = builder.create_block();
    let t1_blk = builder.create_block();
    builder.set_cold_block(t1_blk);

    let is_clif = builder.ins().icmp_imm_s(IntCC::NotEqual, clif_delta32, 0);
    builder.ins().brif(is_clif, clif_blk, &[], t1_blk, &[]);

    // Fast path: Cranelift -> Cranelift direct tail jump.
    builder.switch_to_block(clif_blk);
    builder.seal_block(clif_blk);
    let clif_delta64 = builder.ins().sextend(I64, clif_delta32);
    let clif_target = builder.ins().iadd(entry_ptr, clif_delta64);
    let mut call_args = Vec::with_capacity(wasm_args.len() + 1);
    call_args.push(vmctx);
    call_args.extend_from_slice(wasm_args);
    builder
        .ins()
        .return_call_indirect(clif_sig_ref, clif_target, &call_args);

    // Fallback path: callee is still T1 baseline.
    builder.switch_to_block(t1_blk);
    builder.seal_block(t1_blk);
    let call_args_ptr = builder.ins().load(
        I64,
        mf.trusted,
        store_rt,
        offset_of!(StoreRuntime, call_args) as i32,
    );
    for (i, (&val, &ty)) in wasm_args.iter().zip(ft.params.iter()).enumerate() {
        store_val_slot(&mut builder, mf, call_args_ptr, i, val, ty);
    }
    let callee_mem0 = builder.ins().load(
        I64,
        mf.trusted,
        fe_ptr,
        offset_of!(FuncTableEntry, mem0_base) as i32,
    );
    builder
        .ins()
        .call(clif_to_t1_ref, &[vmctx, entry_ptr, callee_mem0]);
    let rets_ptr = builder.ins().load(
        I64,
        mf.trusted,
        store_rt,
        offset_of!(StoreRuntime, call_rets) as i32,
    );
    let rets: Vec<Value> = ft
        .results
        .iter()
        .enumerate()
        .map(|(i, &ty)| load_val_slot(&mut builder, mf, rets_ptr, i, ty))
        .collect();
    builder.ins().return_(&rets);

    builder.finalize(frontend_config);
    func
}
