//! WebAssembly Core 1.0 (+ sign-ext, bulk-memory, nontrapping-fptoint,
//! multi-value, tail-call) to Cranelift IR translator targeting `shoken`'s
//! `VmCtx` / 8 GiB guard-page / in-memory fuel ABI (`CallConv::Tail`).

use std::collections::{BTreeMap, HashMap};
use std::mem::{offset_of, size_of};

use cranelift_codegen::ir::condcodes::{FloatCC, IntCC};
use cranelift_codegen::ir::immediates::{Ieee32, Ieee64, Offset32};
use cranelift_codegen::ir::types::{F32, F64, I8, I16, I32, I64};
use cranelift_codegen::ir::{
    AbiParam, Block, BlockArg, BlockCall, ExternalName, FuncRef, Function, GlobalValueData,
    InstBuilder, InstructionData, JumpTableData, MemFlagsData, Opcode, SigRef, Signature,
    TrapCode as ClifTrap, Type, UserExternalName, UserFuncName, Value, ValueDef,
};
use cranelift_codegen::isa::{CallConv, TargetFrontendConfig};
use cranelift_frontend::{FunctionBuilder, FunctionBuilderContext, Variable};

use crate::binary::{
    BlockType, ElemItems, ElemMode, ExportKind, FuncType, Instr, MemArg, RefType, ValType,
};
use crate::runtime::{
    FuncTableEntry, IndirectDispatchEntry, MemoryView, ResolvedFunc, RuntimeHelpers, StoreRuntime,
    TableView, VmCtx,
};
use crate::trap::TrapCode;
use crate::validate::ValidatedModule;

/// Namespace tags for Cranelift [`UserExternalName`] intra-module call relocations.
pub(super) const NS_WASM_FUNC: u32 = 0;
pub(super) const NS_FUEL_TRAMP: u32 = 1;
pub(super) const NS_CLIF_TO_T1: u32 = 2;
pub(super) const NS_OSR_ENTRY: u32 = 3;
pub(super) const NS_EPOCH_TRAMP: u32 = 4;

/// Precomputed Cranelift [`MemFlagsData`] presets for memory ops.
#[derive(Clone, Copy)]
struct Mf {
    /// Trapping/default memory flags (guest linear memory loads/stores, bitcast).
    plain: MemFlagsData,
    /// Trusted aligned non-trapping flags (mutable runtime/table/global fields).
    trusted: MemFlagsData,
    /// Trusted aligned readonly flags (immutable `VmCtx` base pointers for LICM/GVN).
    readonly: MemFlagsData,
}

impl Mf {
    const fn new() -> Self {
        Self {
            plain: MemFlagsData::new(),
            trusted: MemFlagsData::trusted(),
            readonly: MemFlagsData::trusted().with_readonly(),
        }
    }
}

const VAL_SLOT_BYTES: i32 = std::mem::size_of::<crate::runtime::ValSlot>() as i32;
const _: () = assert!(std::mem::size_of::<crate::runtime::ValSlot>() == 16);
const _: () = assert!(std::mem::size_of::<crate::runtime::RawVal>() == 8);
const _: () = assert!(std::mem::size_of::<IndirectDispatchEntry>() == 32);

/// Converts a scalar WebAssembly [`ValType`] into its Cranelift [`Type`].
#[inline]
pub(super) fn clif_type(ty: ValType) -> Type {
    match ty {
        ValType::I32 => I32,
        ValType::I64 => I64,
        ValType::F32 => F32,
        ValType::F64 => F64,
        other => unreachable!("unsupported Cranelift ValType: {other:?}"),
    }
}

/// Builds the native `CallConv::Tail` Cranelift signature `(vmctx: i64, params...) -> results...`.
pub(super) fn wasm_tail_sig(ft: &FuncType) -> Signature {
    let mut sig = Signature::new(CallConv::Tail);
    sig.params.push(AbiParam::new(I64)); // vmctx
    for &p in &ft.params {
        sig.params.push(AbiParam::new(clif_type(p)));
    }
    for &r in &ft.results {
        sig.returns.push(AbiParam::new(clif_type(r)));
    }
    sig
}

/// Builds the `CallConv::PreserveAll` signature for `fuel_tramp_clif(vmctx: i64)`.
fn fuel_tramp_sig() -> Signature {
    let mut sig = Signature::new(CallConv::PreserveAll);
    sig.params.push(AbiParam::new(I64));
    sig
}

/// Builds the `CallConv::SystemV` signature for `clif_to_t1_tramp(vmctx, entry, mem0)`.
fn clif_to_t1_sig() -> Signature {
    let mut sig = Signature::new(CallConv::SystemV);
    sig.params.push(AbiParam::new(I64));
    sig.params.push(AbiParam::new(I64));
    sig.params.push(AbiParam::new(I64));
    sig
}

/// Maps a [`TrapCode`] to a Cranelift user [`ClifTrap`].
#[inline]
fn user_trap(code: TrapCode) -> ClifTrap {
    ClifTrap::unwrap_user(code as u8)
}

/// Maps a finalized Cranelift [`ClifTrap`] back to a [`TrapCode`] byte for `TrapSite`.
pub(super) fn map_clif_trap(code: ClifTrap) -> TrapCode {
    if code == ClifTrap::STACK_OVERFLOW {
        TrapCode::CallStackExhausted
    } else if code == ClifTrap::HEAP_OUT_OF_BOUNDS {
        TrapCode::MemoryOutOfBounds
    } else if code == ClifTrap::INTEGER_DIVISION_BY_ZERO {
        TrapCode::IntegerDivideByZero
    } else if code == ClifTrap::INTEGER_OVERFLOW {
        TrapCode::IntegerOverflow
    } else if code == ClifTrap::BAD_CONVERSION_TO_INTEGER {
        TrapCode::InvalidConversionToInteger
    } else {
        TrapCode::from_u64(u64::from(code.as_raw().get()))
    }
}

/// Configures `func.stack_limit` to load `vmctx -> store_rt -> stack_limit` so
/// Cranelift prologues enforce `HOST_STACK_HEADROOM_BYTES` without `probestack`.
fn attach_stack_limit(func: &mut Function, mf: Mf) {
    let ro_flag = func.dfg.mem_flags.insert_unchecked(mf.readonly);
    let tr_flag = func.dfg.mem_flags.insert_unchecked(mf.trusted);
    let vmctx_gv = func.create_global_value(GlobalValueData::VMContext);
    let store_rt_gv = func.create_global_value(GlobalValueData::Load {
        base: vmctx_gv,
        offset: Offset32::new(offset_of!(VmCtx, store_rt) as i32),
        global_type: I64,
        flags: ro_flag,
    });
    let limit_gv = func.create_global_value(GlobalValueData::Load {
        base: store_rt_gv,
        offset: Offset32::new(offset_of!(StoreRuntime, stack_limit) as i32),
        global_type: I64,
        flags: tr_flag,
    });
    func.stack_limit = Some(limit_gv);
}

/// Stores `val` into `base_ptr + idx * 16` in `ValSlot` layout (lo bits in `+0`).
fn store_val_slot(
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
fn load_val_slot(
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
fn emit_non_clif_dispatch(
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

#[inline]
fn load_osr_slot_clif(
    builder: &mut FunctionBuilder<'_>,
    mf: Mf,
    state_ptr: Value,
    slot_idx: usize,
    clif_ty: Type,
) -> Value {
    let off = (slot_idx as i32) * 8;
    builder.ins().load(clif_ty, mf.trusted, state_ptr, off)
}

#[inline]
fn load_osr_slot(
    builder: &mut FunctionBuilder<'_>,
    mf: Mf,
    state_ptr: Value,
    slot_idx: usize,
    ty: ValType,
) -> Value {
    load_osr_slot_clif(builder, mf, state_ptr, slot_idx, clif_type(ty))
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum CtrlKind {
    Func,
    Block,
    Loop,
    If,
}

struct CtrlFrame {
    kind: CtrlKind,
    base_height: usize,
    param_tys: Vec<ValType>,
    result_tys: Vec<ValType>,
    /// Branch target block: loop header for `Loop`, merge/end block for others.
    br_block: Block,
    /// Merge block after `End` (for `Loop`, distinct from `br_block`).
    end_block: Block,
    /// `Else` entry block for `If` (when not yet entered).
    else_block: Option<Block>,
    /// True if `Else` was seen for an `If`.
    has_else: bool,
    /// True if the code entering this frame was unreachable.
    entry_unreachable: bool,
    /// True if the current point inside this frame is unreachable.
    unreachable: bool,
    /// True if at least one live predecessor jumps to `end_block`.
    end_reachable: bool,
}

struct OsrState {
    target_loop_pc: u32,
    state_ptr: Value,
    load_block: Block,
    local_tys: Vec<ValType>,
    wired: bool,
    aborted: bool,
}

/// Maximum instruction count of a pure leaf local function eligible for
/// compile-time inlining in Cranelift.
const MAX_INLINE_LEAF_INSTRS: usize = 48;
/// Maximum local variable count of a pure leaf local function eligible for inlining.
const MAX_INLINE_LEAF_LOCALS: usize = 16;
/// Maximum static table size tracked for immutable-table devirtualization.
const MAX_STATIC_TABLE_ELEMS: usize = 4096;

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
    fn is_inlineable_leaf(&self, validated: &ValidatedModule, func_idx: u32) -> bool {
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
    fn resolve_static_call_indirect(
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

struct Translator<'a> {
    validated: &'a ValidatedModule,
    opt: &'a ModuleOptInfo,
    builder: FunctionBuilder<'a>,
    mf: Mf,
    vmctx: Value,
    store_rt: Value,
    mem0_base: Option<Value>,
    /// Register-cached fuel counter for pure leaf-loop functions (`has_loop && !non_leaf`),
    /// flushed to `store_rt.fuel_remaining` before trapping ops, runtime helpers, and
    /// returns so hot loops avoid a store-to-load stall per iteration.
    fuel_var: Option<Variable>,
    /// Hoisted readonly pointer to `store_rt.epoch_interrupt` when compiled in
    /// zero-write epoch-preemption mode (`CompileConfig::epoch_preemption == true`).
    epoch_ptr: Option<Value>,
    locals: Vec<Variable>,
    stack: Vec<Value>,
    ctrls: Vec<CtrlFrame>,
    /// Index in `ctrls` of the current function's root frame (`0` at top level,
    /// `> 0` while translating an inlined pure-leaf callee body).
    inline_ctrl_base: usize,
    fuel_tramp: FuncRef,
    clif_to_t1: FuncRef,
    func_refs: HashMap<u32, FuncRef>,
    tail_sigs: HashMap<u32, SigRef>,
    helper_sigs: HashMap<usize, SigRef>,
    /// Hoisted immutable `TableView` pointers (`vmctx->tables[table_idx]`) for
    /// functions containing `call_indirect`, eliminating redundant loop reloads.
    cached_table_views: HashMap<u32, Value>,
    /// Hoisted immutable canonical type IDs (`vmctx->type_ids[type_idx]`) for
    /// functions containing `call_indirect`.
    cached_type_ids: HashMap<u32, Value>,
    cur_pc: u32,
    osr: Option<OsrState>,
}

/// Pre-scans `body` to check whether the function makes any calls (requiring a
/// prologue fuel check to bound recursion; pure leaf acyclic functions need none).
fn is_non_leaf(body: &[Instr]) -> bool {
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

/// Checks whether `body` still contains any non-inlined calls after static
/// table devirtualization and pure-leaf inlining, and collects any remaining
/// dynamic `call_indirect` table/type indices for entry-block hoisting.
fn analyze_remaining_calls(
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

/// Pre-scans `body` to check whether the function contains any `loop` header.
fn has_loops(body: &[Instr]) -> bool {
    body.iter().any(|i| matches!(i, Instr::Loop(_)))
}

/// Translates local function `local_idx` (module index `num_imported + local_idx`)
/// into a finalized Cranelift [`Function`].
pub(super) fn translate_function(
    validated: &ValidatedModule,
    opt: &ModuleOptInfo,
    local_idx: usize,
    epoch_preemption: bool,
    fb_ctx: &mut FunctionBuilderContext,
    frontend_config: TargetFrontendConfig,
) -> Function {
    let module = validated.module();
    let num_imported = validated.num_imported_funcs();
    let func_idx = (num_imported + local_idx) as u32;
    let ft = validated.func_type(func_idx);
    let body = &module.codes[local_idx];

    let has_loop = has_loops(&body.body);
    let (non_leaf, tables_seen, types_seen) =
        analyze_remaining_calls(&body.body, opt, validated, true);
    let use_epoch_tramp = epoch_preemption && non_leaf;

    let mut sig = wasm_tail_sig(ft);
    sig.params[0].purpose = cranelift_codegen::ir::ArgumentPurpose::VMContext;
    let mut func = Function::with_name_signature(UserFuncName::user(NS_WASM_FUNC, func_idx), sig);
    let mf = Mf::new();
    attach_stack_limit(&mut func, mf);

    let fuel_name = func.declare_imported_user_function(UserExternalName::new(
        if use_epoch_tramp {
            NS_EPOCH_TRAMP
        } else {
            NS_FUEL_TRAMP
        },
        0,
    ));
    let fuel_sig_ref = func.import_signature(fuel_tramp_sig());
    let fuel_tramp = func.import_function(cranelift_codegen::ir::ExtFuncData {
        name: ExternalName::user(fuel_name),
        signature: fuel_sig_ref,
        colocated: true,
        patchable: false,
    });

    let c2t_name = func.declare_imported_user_function(UserExternalName::new(NS_CLIF_TO_T1, 0));
    let c2t_sig_ref = func.import_signature(clif_to_t1_sig());
    let clif_to_t1 = func.import_function(cranelift_codegen::ir::ExtFuncData {
        name: ExternalName::user(c2t_name),
        signature: c2t_sig_ref,
        colocated: true,
        patchable: false,
    });

    let mut builder = FunctionBuilder::new(&mut func, fb_ctx);
    let entry_block = builder.create_block();
    builder.append_block_params_for_function_params(entry_block);
    builder.switch_to_block(entry_block);
    builder.seal_block(entry_block);

    let entry_params: Vec<Value> = builder.block_params(entry_block).to_vec();
    let vmctx = entry_params[0];
    let store_rt = builder
        .ins()
        .load(I64, mf.readonly, vmctx, offset_of!(VmCtx, store_rt) as i32);
    let mem0_base = if !validated.memories().is_empty() {
        Some(
            builder
                .ins()
                .load(I64, mf.readonly, vmctx, offset_of!(VmCtx, mem0_base) as i32),
        )
    } else {
        None
    };
    // Use zero-write read-only epoch preemption on non-leaf functions (where
    // `fuel_var` cannot stay in a register across calls and exact fuel would
    // incur a memory load-modify-store stall per call/backedge). Pure leaf
    // loops (`has_loop && !non_leaf`) keep the zero-memory-op register `fuel_var`.
    let epoch_ptr = if use_epoch_tramp {
        Some(builder.ins().load(
            I64,
            mf.readonly,
            store_rt,
            offset_of!(StoreRuntime, epoch_interrupt) as i32,
        ))
    } else {
        None
    };
    // Keep fuel in an SSA register for pure leaf-loop functions (including
    // functions whose only calls were devirtualized and inlined pure leaves):
    // zero calls means zero flush/reload overhead and no callee-saved register
    // pressure across calls, while eliminating the 5-cycle store-to-load stall
    // on hot compute/memory loops.
    let fuel_var = if epoch_ptr.is_none() && has_loop && !non_leaf {
        let fv = builder.declare_var(I64);
        let init_fuel = builder.ins().load(
            I64,
            mf.trusted,
            store_rt,
            offset_of!(StoreRuntime, fuel_remaining) as i32,
        );
        builder.def_var(fv, init_fuel);
        Some(fv)
    } else {
        None
    };

    // Declare WASM parameters and zero-initialized local variables.
    let mut locals = Vec::new();
    for (i, &ty) in ft.params.iter().enumerate() {
        let var = builder.declare_var(clif_type(ty));
        builder.def_var(var, entry_params[i + 1]);
        locals.push(var);
    }
    for &ty in &body.locals {
        let var = builder.declare_var(clif_type(ty));
        let zero = match ty {
            ValType::I32 => builder.ins().iconst(I32, 0),
            ValType::I64 => builder.ins().iconst(I64, 0),
            ValType::F32 => builder.ins().f32const(Ieee32::with_bits(0)),
            ValType::F64 => builder.ins().f64const(Ieee64::with_bits(0)),
            _ => unreachable!(),
        };
        builder.def_var(var, zero);
        locals.push(var);
    }

    let ret_block = builder.create_block();
    for &r in &ft.results {
        builder.append_block_param(ret_block, clif_type(r));
    }

    // Pre-hoist up to 4 distinct `TableView` pointers and canonical `type_ids`
    // referenced by remaining dynamic `call_indirect`/`return_call_indirect`
    // sites into the entry block so inner loops avoid reloading immutable `VmCtx`
    // metadata across calls.
    let mut cached_table_views: HashMap<u32, Value> = HashMap::new();
    let mut cached_type_ids: HashMap<u32, Value> = HashMap::new();
    if non_leaf {
        if !tables_seen.is_empty() {
            let tables_ptr =
                builder
                    .ins()
                    .load(I64, mf.readonly, vmctx, offset_of!(VmCtx, tables) as i32);
            for tidx in tables_seen {
                let tv = builder
                    .ins()
                    .load(I64, mf.readonly, tables_ptr, (tidx as i32) * 8);
                cached_table_views.insert(tidx, tv);
            }
        }
        if !types_seen.is_empty() {
            let type_ids_ptr =
                builder
                    .ins()
                    .load(I64, mf.readonly, vmctx, offset_of!(VmCtx, type_ids) as i32);
            for ty_idx in types_seen {
                let tid = builder
                    .ins()
                    .load(I32, mf.readonly, type_ids_ptr, (ty_idx as i32) * 4);
                cached_type_ids.insert(ty_idx, tid);
            }
        }
    }

    let mut tr = Translator {
        validated,
        opt,
        builder,
        mf,
        vmctx,
        store_rt,
        mem0_base,
        fuel_var,
        epoch_ptr,
        locals,
        stack: Vec::with_capacity(32),
        ctrls: vec![CtrlFrame {
            kind: CtrlKind::Func,
            base_height: 0,
            param_tys: ft.params.clone(),
            result_tys: ft.results.clone(),
            br_block: ret_block,
            end_block: ret_block,
            else_block: None,
            has_else: false,
            entry_unreachable: false,
            unreachable: false,
            end_reachable: false,
        }],
        inline_ctrl_base: 0,
        fuel_tramp,
        clif_to_t1,
        func_refs: HashMap::new(),
        tail_sigs: HashMap::new(),
        helper_sigs: HashMap::new(),
        cached_table_views,
        cached_type_ids,
        cur_pc: 0,
        osr: None,
    };

    if non_leaf {
        tr.emit_fuel_check();
    }

    for (pc, instr) in body.body.iter().enumerate() {
        tr.cur_pc = pc as u32;
        tr.translate_instr(instr);
    }

    tr.builder.seal_all_blocks();
    tr.builder.finalize(frontend_config);
    func
}

/// Translates local function `local_idx` into a targeted On-Stack Replacement
/// (OSR) Cranelift `CallConv::Tail` function entering directly at the `Instr::Loop`
/// located at `target_loop_pc` and executing the remainder of the function to
/// completion.
///
/// Returns `None` if `target_loop_pc` is unreachable, does not point to an
/// `Instr::Loop`, or is enclosed inside an outer loop with non-empty operand
/// stack below it.
pub(super) fn translate_function_osr(
    validated: &ValidatedModule,
    opt: &ModuleOptInfo,
    local_idx: usize,
    target_loop_pc: u32,
    fb_ctx: &mut FunctionBuilderContext,
    frontend_config: TargetFrontendConfig,
) -> Option<Function> {
    let module = validated.module();
    let num_imported = validated.num_imported_funcs();
    let func_idx = (num_imported + local_idx) as u32;
    let ft = validated.func_type(func_idx);
    let body = &module.codes[local_idx];
    if !matches!(body.body.get(target_loop_pc as usize), Some(Instr::Loop(_))) {
        return None;
    }
    // Functions containing `return_call` / `return_call_indirect` must not OSR
    // through a SystemV bridge + non-tail T1 callee fallback, which would grow
    // the stack on tail recursion.
    if body
        .body
        .iter()
        .any(|i| matches!(i, Instr::ReturnCall(_) | Instr::ReturnCallIndirect { .. }))
    {
        return None;
    }

    let sig = osr_tail_sig(ft);
    let mut func = Function::with_name_signature(UserFuncName::user(NS_OSR_ENTRY, 0), sig);
    let mf = Mf::new();
    attach_stack_limit(&mut func, mf);

    let fuel_name = func.declare_imported_user_function(UserExternalName::new(NS_FUEL_TRAMP, 0));
    let fuel_sig_ref = func.import_signature(fuel_tramp_sig());
    let fuel_tramp = func.import_function(cranelift_codegen::ir::ExtFuncData {
        name: ExternalName::user(fuel_name),
        signature: fuel_sig_ref,
        colocated: true,
        patchable: false,
    });

    let c2t_name = func.declare_imported_user_function(UserExternalName::new(NS_CLIF_TO_T1, 0));
    let c2t_sig_ref = func.import_signature(clif_to_t1_sig());
    let clif_to_t1 = func.import_function(cranelift_codegen::ir::ExtFuncData {
        name: ExternalName::user(c2t_name),
        signature: c2t_sig_ref,
        colocated: true,
        patchable: false,
    });

    let mut builder = FunctionBuilder::new(&mut func, fb_ctx);
    let entry_block = builder.create_block();
    builder.append_block_params_for_function_params(entry_block);
    builder.switch_to_block(entry_block);
    builder.seal_block(entry_block);

    let entry_params: Vec<Value> = builder.block_params(entry_block).to_vec();
    let vmctx = entry_params[0];
    let state_ptr = entry_params[1];
    let store_rt = builder
        .ins()
        .load(I64, mf.readonly, vmctx, offset_of!(VmCtx, store_rt) as i32);
    let mem0_base = if !validated.memories().is_empty() {
        Some(
            builder
                .ins()
                .load(I64, mf.readonly, vmctx, offset_of!(VmCtx, mem0_base) as i32),
        )
    } else {
        None
    };
    let non_leaf = is_non_leaf(&body.body);
    let fuel_var = if !non_leaf {
        let fv = builder.declare_var(I64);
        let init_fuel = builder.ins().load(
            I64,
            mf.trusted,
            store_rt,
            offset_of!(StoreRuntime, fuel_remaining) as i32,
        );
        builder.def_var(fv, init_fuel);
        Some(fv)
    } else {
        None
    };

    let mut local_tys = Vec::with_capacity(ft.params.len() + body.locals.len());
    local_tys.extend_from_slice(&ft.params);
    local_tys.extend_from_slice(&body.locals);

    let mut locals = Vec::with_capacity(local_tys.len());
    for &ty in &local_tys {
        let var = builder.declare_var(clif_type(ty));
        let zero = match ty {
            ValType::I32 => builder.ins().iconst(I32, 0),
            ValType::I64 => builder.ins().iconst(I64, 0),
            ValType::F32 => builder.ins().f32const(Ieee32::with_bits(0)),
            ValType::F64 => builder.ins().f64const(Ieee64::with_bits(0)),
            _ => unreachable!(),
        };
        builder.def_var(var, zero);
        locals.push(var);
    }

    let ret_block = builder.create_block();
    for &r in &ft.results {
        builder.append_block_param(ret_block, clif_type(r));
    }

    let mut cached_table_views: HashMap<u32, Value> = HashMap::new();
    let mut cached_type_ids: HashMap<u32, Value> = HashMap::new();
    if non_leaf {
        let mut tables_seen: Vec<u32> = Vec::new();
        let mut types_seen: Vec<u32> = Vec::new();
        for instr in &body.body {
            if let Instr::CallIndirect {
                type_idx,
                table_idx,
            }
            | Instr::ReturnCallIndirect {
                type_idx,
                table_idx,
            } = *instr
            {
                if tables_seen.len() < 4 && !tables_seen.contains(&table_idx) {
                    tables_seen.push(table_idx);
                }
                if types_seen.len() < 4 && !types_seen.contains(&type_idx) {
                    types_seen.push(type_idx);
                }
            }
        }
        if !tables_seen.is_empty() {
            let tables_ptr =
                builder
                    .ins()
                    .load(I64, mf.readonly, vmctx, offset_of!(VmCtx, tables) as i32);
            for tidx in tables_seen {
                let tv = builder
                    .ins()
                    .load(I64, mf.readonly, tables_ptr, (tidx as i32) * 8);
                cached_table_views.insert(tidx, tv);
            }
        }
        if !types_seen.is_empty() {
            let type_ids_ptr =
                builder
                    .ins()
                    .load(I64, mf.readonly, vmctx, offset_of!(VmCtx, type_ids) as i32);
            for ty_idx in types_seen {
                let tid = builder
                    .ins()
                    .load(I32, mf.readonly, type_ids_ptr, (ty_idx as i32) * 4);
                cached_type_ids.insert(ty_idx, tid);
            }
        }
    }

    // Constant-false branch makes `dead_pre_block` dominated by `entry_block`
    // during SSA construction while Cranelift's CFG simplification removes all
    // unreachable pre-loop blocks cleanly, entering directly at `osr_load_block`.
    let dead_pre_block = builder.create_block();
    let osr_load_block = builder.create_block();
    let zero_cond = builder.ins().iconst(I32, 0);
    builder
        .ins()
        .brif(zero_cond, dead_pre_block, &[], osr_load_block, &[]);
    builder.seal_block(dead_pre_block);
    builder.seal_block(osr_load_block);
    builder.switch_to_block(dead_pre_block);

    let mut tr = Translator {
        validated,
        opt,
        builder,
        mf,
        vmctx,
        store_rt,
        mem0_base,
        fuel_var,
        epoch_ptr: None,
        locals,
        stack: Vec::with_capacity(32),
        ctrls: vec![CtrlFrame {
            kind: CtrlKind::Func,
            base_height: 0,
            param_tys: ft.params.clone(),
            result_tys: ft.results.clone(),
            br_block: ret_block,
            end_block: ret_block,
            else_block: None,
            has_else: false,
            entry_unreachable: false,
            unreachable: false,
            end_reachable: false,
        }],
        inline_ctrl_base: 0,
        fuel_tramp,
        clif_to_t1,
        func_refs: HashMap::new(),
        tail_sigs: HashMap::new(),
        helper_sigs: HashMap::new(),
        cached_table_views,
        cached_type_ids,
        cur_pc: 0,
        osr: Some(OsrState {
            target_loop_pc,
            state_ptr,
            load_block: osr_load_block,
            local_tys,
            wired: false,
            aborted: false,
        }),
    };

    for (pc, instr) in body.body.iter().enumerate() {
        tr.cur_pc = pc as u32;
        tr.translate_instr(instr);
        if tr.osr.as_ref().is_some_and(|o| o.aborted) {
            return None;
        }
    }

    if !tr.osr.as_ref().is_some_and(|o| o.wired && !o.aborted) {
        return None;
    }

    tr.builder.seal_all_blocks();
    tr.builder.finalize(frontend_config);
    Some(func)
}

impl<'a> Translator<'a> {
    #[inline]
    fn pop(&mut self) -> Value {
        self.stack.pop().expect("validated non-empty operand stack")
    }

    #[inline]
    fn push(&mut self, v: Value) {
        self.stack.push(v);
    }

    #[inline]
    fn is_unreachable(&self) -> bool {
        self.ctrls.last().is_some_and(|c| c.unreachable)
    }

    fn block_io(&self, bt: BlockType) -> (Vec<ValType>, Vec<ValType>) {
        match bt {
            BlockType::Empty => (Vec::new(), Vec::new()),
            BlockType::Val(vt) => (Vec::new(), vec![vt]),
            BlockType::TypeIdx(ti) => {
                let ft = self
                    .validated
                    .module()
                    .func_type(ti)
                    .expect("validated block type");
                (ft.params.clone(), ft.results.clone())
            }
        }
    }

    #[inline]
    fn flush_fuel(&mut self) {
        if let Some(fv) = self.fuel_var {
            let cur = self.builder.use_var(fv);
            self.builder.ins().store(
                self.mf.trusted,
                cur,
                self.store_rt,
                offset_of!(StoreRuntime, fuel_remaining) as i32,
            );
        }
    }

    #[inline]
    fn reload_fuel(&mut self) {
        if let Some(fv) = self.fuel_var {
            let cur = self.builder.ins().load(
                I64,
                self.mf.trusted,
                self.store_rt,
                offset_of!(StoreRuntime, fuel_remaining) as i32,
            );
            self.builder.def_var(fv, cur);
        }
    }

    fn emit_fuel_check(&mut self) {
        if let Some(ep_ptr) = self.epoch_ptr {
            // Zero-write read-only interrupt check (`cmp qword ptr [reg], 0; jne cold`):
            // eliminates per-check store-to-load forwarding stalls while preserving
            // instant cancellation, Tier-2 installation, and scheduler preemption.
            let flag = self.builder.ins().load(I64, self.mf.trusted, ep_ptr, 0);
            let hit = self.builder.ins().icmp_imm_s(IntCC::NotEqual, flag, 0);
            let cold_blk = self.builder.create_block();
            let cont_blk = self.builder.create_block();
            self.builder.set_cold_block(cold_blk);
            self.builder.ins().brif(hit, cold_blk, &[], cont_blk, &[]);
            self.builder.switch_to_block(cold_blk);
            self.builder.seal_block(cold_blk);
            self.builder.ins().call(self.fuel_tramp, &[self.vmctx]);
            self.builder.ins().jump(cont_blk, &[]);
            self.builder.switch_to_block(cont_blk);
            self.builder.seal_block(cont_blk);
            return;
        }
        let fuel_off = offset_of!(StoreRuntime, fuel_remaining) as i32;
        let next = if let Some(fv) = self.fuel_var {
            let cur = self.builder.use_var(fv);
            let next = self.builder.ins().iadd_imm_s(cur, -1);
            self.builder.def_var(fv, next);
            next
        } else {
            let fuel = self
                .builder
                .ins()
                .load(I64, self.mf.trusted, self.store_rt, fuel_off);
            let next = self.builder.ins().iadd_imm_s(fuel, -1);
            // Safe to write unconditionally: `rt_fuel_check` immediately resets
            // `fuel_remaining = 0` on the cold refill path before any trap/yield.
            self.builder
                .ins()
                .store(self.mf.trusted, next, self.store_rt, fuel_off);
            next
        };
        let neg = self
            .builder
            .ins()
            .icmp_imm_s(IntCC::SignedLessThan, next, 0);

        let cold_blk = self.builder.create_block();
        let cont_blk = self.builder.create_block();
        self.builder.set_cold_block(cold_blk);
        self.builder.ins().brif(neg, cold_blk, &[], cont_blk, &[]);

        self.builder.switch_to_block(cold_blk);
        self.builder.seal_block(cold_blk);
        self.builder.ins().call(self.fuel_tramp, &[self.vmctx]);
        if let Some(fv) = self.fuel_var {
            let refilled = self
                .builder
                .ins()
                .load(I64, self.mf.trusted, self.store_rt, fuel_off);
            self.builder.def_var(fv, refilled);
        }
        self.builder.ins().jump(cont_blk, &[]);

        self.builder.switch_to_block(cont_blk);
        self.builder.seal_block(cont_blk);
    }

    fn get_func_ref(&mut self, func_idx: u32) -> FuncRef {
        if let Some(&fref) = self.func_refs.get(&func_idx) {
            return fref;
        }
        let ft = self.validated.func_type(func_idx);
        let sig_ref = self.builder.import_signature(wasm_tail_sig(ft));
        let ext_name = self
            .builder
            .func
            .declare_imported_user_function(UserExternalName::new(NS_WASM_FUNC, func_idx));
        let fref = self
            .builder
            .import_function(cranelift_codegen::ir::ExtFuncData {
                name: ExternalName::user(ext_name),
                signature: sig_ref,
                colocated: true,
                patchable: false,
            });
        self.func_refs.insert(func_idx, fref);
        fref
    }

    fn get_tail_sig(&mut self, type_idx: u32) -> SigRef {
        if let Some(&sref) = self.tail_sigs.get(&type_idx) {
            return sref;
        }
        let ft = self
            .validated
            .module()
            .func_type(type_idx)
            .expect("validated func type");
        let sref = self.builder.import_signature(wasm_tail_sig(ft));
        self.tail_sigs.insert(type_idx, sref);
        sref
    }

    fn get_helper_sig(
        &mut self,
        helper_off: usize,
        param_tys: &[Type],
        ret_tys: &[Type],
    ) -> SigRef {
        *self.helper_sigs.entry(helper_off).or_insert_with(|| {
            let mut sig = Signature::new(CallConv::SystemV);
            for &t in param_tys {
                sig.params.push(AbiParam::new(t));
            }
            for &t in ret_tys {
                sig.returns.push(AbiParam::new(t));
            }
            self.builder.import_signature(sig)
        })
    }

    fn call_runtime_helper_raw(
        &mut self,
        helper_off: usize,
        param_tys: &[Type],
        ret_tys: &[Type],
        args: &[Value],
    ) -> Vec<Value> {
        let sig_ref = self.get_helper_sig(helper_off, param_tys, ret_tys);
        let helpers = self.builder.ins().load(
            I64,
            self.mf.readonly,
            self.vmctx,
            offset_of!(VmCtx, helpers) as i32,
        );
        let fn_ptr = self
            .builder
            .ins()
            .load(I64, self.mf.readonly, helpers, helper_off as i32);
        let inst = self.builder.ins().call_indirect(sig_ref, fn_ptr, args);
        self.builder.inst_results(inst).to_vec()
    }

    fn call_runtime_helper(
        &mut self,
        helper_off: usize,
        param_tys: &[Type],
        ret_tys: &[Type],
        args: &[Value],
    ) -> Vec<Value> {
        self.flush_fuel();
        let res = self.call_runtime_helper_raw(helper_off, param_tys, ret_tys, args);
        self.reload_fuel();
        res
    }

    fn mem_base(&mut self, mem_idx: u32) -> Value {
        if mem_idx == 0 {
            return self.mem0_base.expect("validated memory 0");
        }
        let mems_ptr = self.builder.ins().load(
            I64,
            self.mf.readonly,
            self.vmctx,
            offset_of!(VmCtx, memories) as i32,
        );
        let view_ptr =
            self.builder
                .ins()
                .load(I64, self.mf.readonly, mems_ptr, (mem_idx as i32) * 8);
        self.builder.ins().load(
            I64,
            self.mf.readonly,
            view_ptr,
            offset_of!(MemoryView, base) as i32,
        )
    }

    /// Computes `(effective_base_ptr, offset32)` for a 32-bit guard-page memory access.
    /// Guards `ma.offset >= 2 GiB` so signed `Offset32` can never wrap negative.
    fn mem_addr(&mut self, ma: MemArg) -> (Value, Offset32) {
        let idx32 = self.pop();
        let base = self.mem_base(ma.mem_idx);
        let idx64 = self.builder.ins().uextend(I64, idx32);
        let addr = self.builder.ins().iadd(base, idx64);
        if ma.offset <= i32::MAX as u64 {
            (addr, Offset32::new(ma.offset as i32))
        } else {
            let addr2 = self.builder.ins().iadd_imm_s(addr, ma.offset as i64);
            (addr2, Offset32::new(0))
        }
    }

    fn global_slot_ptr(&mut self, idx: u32) -> Value {
        let globals_ptr = self.builder.ins().load(
            I64,
            self.mf.readonly,
            self.vmctx,
            offset_of!(VmCtx, globals) as i32,
        );
        self.builder
            .ins()
            .load(I64, self.mf.readonly, globals_ptr, (idx as i32) * 8)
    }

    fn br_target_arity(&self, depth: u32) -> usize {
        let idx = self.ctrls.len() - 1 - (depth as usize);
        let frame = &self.ctrls[idx];
        if frame.kind == CtrlKind::Loop {
            frame.param_tys.len()
        } else {
            frame.result_tys.len()
        }
    }

    fn pop_n(&mut self, n: usize) -> Vec<Value> {
        let start = self.stack.len() - n;
        self.stack.split_off(start)
    }

    fn peek_n(&self, n: usize) -> Vec<Value> {
        let start = self.stack.len() - n;
        self.stack[start..].to_vec()
    }

    fn emit_branch_to(&mut self, depth: u32, args: &[Value]) {
        let target_idx = self.ctrls.len() - 1 - (depth as usize);
        let is_loop = self.ctrls[target_idx].kind == CtrlKind::Loop;
        let br_block = self.ctrls[target_idx].br_block;
        if !is_loop {
            self.ctrls[target_idx].end_reachable = true;
        } else {
            self.emit_fuel_check();
        }
        let bargs: Vec<BlockArg> = args.iter().copied().map(BlockArg::Value).collect();
        self.builder.ins().jump(br_block, &bargs);
    }

    #[inline]
    fn const_i32_value(&self, val: Value) -> Option<u32> {
        let ValueDef::Result(inst, 0) = self.builder.func.dfg.value_def(val) else {
            return None;
        };
        if let InstructionData::UnaryImm {
            opcode: Opcode::Iconst,
            imm,
        } = self.builder.func.dfg.insts[inst]
        {
            Some(imm.bits() as u32)
        } else {
            None
        }
    }

    fn translate_inline_leaf_call(&mut self, func_idx: u32, wasm_args: &[Value], is_tail: bool) {
        let num_imported = self.validated.num_imported_funcs();
        let local_idx = (func_idx as usize) - num_imported;
        let ft = self.validated.func_type(func_idx).clone();
        let body = &self.validated.module().codes[local_idx];

        let mut callee_locals = Vec::with_capacity(ft.params.len() + body.locals.len());
        for (&ty, &arg) in ft.params.iter().zip(wasm_args.iter()) {
            let var = self.builder.declare_var(clif_type(ty));
            self.builder.def_var(var, arg);
            callee_locals.push(var);
        }
        for &ty in &body.locals {
            let var = self.builder.declare_var(clif_type(ty));
            let zero = match ty {
                ValType::I32 => self.builder.ins().iconst(I32, 0),
                ValType::I64 => self.builder.ins().iconst(I64, 0),
                ValType::F32 => self.builder.ins().f32const(Ieee32::with_bits(0)),
                ValType::F64 => self.builder.ins().f64const(Ieee64::with_bits(0)),
                _ => unreachable!(),
            };
            self.builder.def_var(var, zero);
            callee_locals.push(var);
        }

        let end_block = self.builder.create_block();
        for &r in &ft.results {
            self.builder.append_block_param(end_block, clif_type(r));
        }

        let saved_locals = std::mem::replace(&mut self.locals, callee_locals);
        let saved_inline_base = self.inline_ctrl_base;
        let saved_pc = self.cur_pc;
        let base_height = self.stack.len();

        self.inline_ctrl_base = self.ctrls.len();
        self.ctrls.push(CtrlFrame {
            kind: CtrlKind::Block,
            base_height,
            param_tys: Vec::new(),
            result_tys: ft.results.clone(),
            br_block: end_block,
            end_block,
            else_block: None,
            has_else: false,
            entry_unreachable: false,
            unreachable: false,
            end_reachable: false,
        });

        for instr in &body.body {
            self.translate_instr(instr);
        }

        self.locals = saved_locals;
        self.inline_ctrl_base = saved_inline_base;
        self.cur_pc = saved_pc;

        if is_tail && !self.is_unreachable() {
            let res = self.pop_n(ft.results.len());
            self.flush_fuel();
            self.builder.ins().return_(&res);
            let base = self.ctrls.last().unwrap().base_height;
            self.stack.truncate(base);
            self.ctrls.last_mut().unwrap().unreachable = true;
        }
    }

    fn translate_direct_call_with_args(
        &mut self,
        func_idx: u32,
        wasm_args: Vec<Value>,
        is_tail: bool,
    ) {
        if self.inline_ctrl_base == 0
            && self.osr.is_none()
            && self.opt.is_inlineable_leaf(self.validated, func_idx)
        {
            self.translate_inline_leaf_call(func_idx, &wasm_args, is_tail);
            return;
        }
        debug_assert!(self.fuel_var.is_none());
        let fref = self.get_func_ref(func_idx);
        let mut call_args = Vec::with_capacity(wasm_args.len() + 1);
        call_args.push(self.vmctx);
        call_args.extend(wasm_args);
        if is_tail {
            self.builder.ins().return_call(fref, &call_args);
            let base = self.ctrls.last().unwrap().base_height;
            self.stack.truncate(base);
            self.ctrls.last_mut().unwrap().unreachable = true;
        } else {
            let inst = self.builder.ins().call(fref, &call_args);
            let rets: Vec<Value> = self.builder.inst_results(inst).to_vec();
            self.stack.extend(rets);
        }
    }

    fn translate_call_indirect(&mut self, type_idx: u32, table_idx: u32, is_tail: bool) {
        let ft = self
            .validated
            .module()
            .func_type(type_idx)
            .expect("validated indirect type")
            .clone();
        let elem_idx = self.pop();
        let wasm_args = self.pop_n(ft.params.len());

        if let Some(const_idx) = self.const_i32_value(elem_idx)
            && let Some(callee_func_idx) = self.opt.resolve_static_call_indirect(
                table_idx,
                const_idx,
                type_idx,
                self.validated,
            )
        {
            self.translate_direct_call_with_args(callee_func_idx, wasm_args, is_tail);
            return;
        }

        let tail_sig_ref = self.get_tail_sig(type_idx);

        // Inline fast path via per-table direct dispatch array (`TableView::dispatch_ptr`):
        // 1. Check `elem_idx < table_view.len` (`UndefinedElement` on OOB).
        // 2. Index 32-byte `IndirectDispatchEntry` (`shl 5`).
        // 3. Single compare `slot.clif_type_id == exp_tid` proves non-null, exact
        //    canonical type match, and non-null `clif_entry_ptr` simultaneously.
        let table_view = if let Some(&tv) = self.cached_table_views.get(&table_idx) {
            tv
        } else {
            let tables_ptr = self.builder.ins().load(
                I64,
                self.mf.readonly,
                self.vmctx,
                offset_of!(VmCtx, tables) as i32,
            );
            self.builder
                .ins()
                .load(I64, self.mf.readonly, tables_ptr, (table_idx as i32) * 8)
        };
        let table_len = self.builder.ins().load(
            I64,
            self.mf.trusted,
            table_view,
            offset_of!(TableView, len) as i32,
        );
        let elem_u64 = self.builder.ins().uextend(I64, elem_idx);
        let in_bounds = self
            .builder
            .ins()
            .icmp(IntCC::UnsignedLessThan, elem_u64, table_len);
        self.builder
            .ins()
            .trapz(in_bounds, user_trap(TrapCode::UndefinedElement));

        let dispatch_ptr = self.builder.ins().load(
            I64,
            self.mf.trusted,
            table_view,
            offset_of!(TableView, dispatch_ptr) as i32,
        );
        // `size_of::<IndirectDispatchEntry>() == 32` (`shl 5`).
        let slot_off = self.builder.ins().ishl_imm_u(elem_u64, 5);
        let slot_addr = self.builder.ins().iadd(dispatch_ptr, slot_off);

        let got_tid = self.builder.ins().load(
            I32,
            self.mf.trusted,
            slot_addr,
            offset_of!(IndirectDispatchEntry, clif_type_id) as i32,
        );
        let exp_tid = if let Some(&tid) = self.cached_type_ids.get(&type_idx) {
            tid
        } else {
            let type_ids_ptr = self.builder.ins().load(
                I64,
                self.mf.readonly,
                self.vmctx,
                offset_of!(VmCtx, type_ids) as i32,
            );
            self.builder
                .ins()
                .load(I32, self.mf.readonly, type_ids_ptr, (type_idx as i32) * 4)
        };
        let tid_eq = self.builder.ins().icmp(IntCC::Equal, got_tid, exp_tid);
        let fast_blk = self.builder.create_block();
        let slow_blk = self.builder.create_block();
        let merge_blk = self.builder.create_block();
        self.builder.set_cold_block(slow_blk);
        if !is_tail {
            for &r in &ft.results {
                self.builder.append_block_param(merge_blk, clif_type(r));
            }
        }
        debug_assert!(self.fuel_var.is_none());
        self.builder
            .ins()
            .brif(tid_eq, fast_blk, &[], slow_blk, &[]);

        // Fast path: Cranelift -> Cranelift direct `call_indirect` / `return_call_indirect`.
        self.builder.switch_to_block(fast_blk);
        self.builder.seal_block(fast_blk);
        let target_clif = self.builder.ins().load(
            I64,
            self.mf.trusted,
            slot_addr,
            offset_of!(IndirectDispatchEntry, clif_entry_ptr) as i32,
        );
        let callee_vmctx = self.builder.ins().load(
            I64,
            self.mf.trusted,
            slot_addr,
            offset_of!(IndirectDispatchEntry, vmctx) as i32,
        );
        let mut fast_args = Vec::with_capacity(wasm_args.len() + 1);
        fast_args.push(callee_vmctx);
        fast_args.extend_from_slice(&wasm_args);
        if is_tail {
            self.builder
                .ins()
                .return_call_indirect(tail_sig_ref, target_clif, &fast_args);
        } else {
            let inst = self
                .builder
                .ins()
                .call_indirect(tail_sig_ref, target_clif, &fast_args);
            let rets: Vec<BlockArg> = self
                .builder
                .inst_results(inst)
                .iter()
                .copied()
                .map(BlockArg::Value)
                .collect();
            self.builder.ins().jump(merge_blk, &rets);
        }

        // Slow path: call `rt_resolve_indirect` (handles subtype match, T1 callee, host callback, or traps).
        self.builder.switch_to_block(slow_blk);
        self.builder.seal_block(slow_blk);
        let tidx_val = self.builder.ins().iconst(I32, i64::from(table_idx));
        let exp_idx_val = self.builder.ins().iconst(I32, i64::from(type_idx));
        self.call_runtime_helper_raw(
            offset_of!(RuntimeHelpers, resolve_indirect),
            &[I64, I32, I64, I32],
            &[],
            &[self.vmctx, tidx_val, elem_u64, exp_idx_val],
        );

        let it_off = offset_of!(StoreRuntime, indirect_target) as i32;
        let res_clif = self.builder.ins().load(
            I64,
            self.mf.trusted,
            self.store_rt,
            it_off + offset_of!(ResolvedFunc, clif_entry_ptr) as i32,
        );
        let res_vmctx = self.builder.ins().load(
            I64,
            self.mf.trusted,
            self.store_rt,
            it_off + offset_of!(ResolvedFunc, vmctx) as i32,
        );

        let slow_clif_blk = self.builder.create_block();
        let slow_other_blk = self.builder.create_block();
        self.builder.set_cold_block(slow_clif_blk);
        self.builder.set_cold_block(slow_other_blk);
        let has_clif = self.builder.ins().icmp_imm_s(IntCC::NotEqual, res_clif, 0);
        self.builder
            .ins()
            .brif(has_clif, slow_clif_blk, &[], slow_other_blk, &[]);

        // Subtype-matched Cranelift target.
        self.builder.switch_to_block(slow_clif_blk);
        self.builder.seal_block(slow_clif_blk);
        let mut sc_args = Vec::with_capacity(wasm_args.len() + 1);
        sc_args.push(res_vmctx);
        sc_args.extend_from_slice(&wasm_args);
        if is_tail {
            self.builder
                .ins()
                .return_call_indirect(tail_sig_ref, res_clif, &sc_args);
        } else {
            let inst = self
                .builder
                .ins()
                .call_indirect(tail_sig_ref, res_clif, &sc_args);
            let rets: Vec<BlockArg> = self
                .builder
                .inst_results(inst)
                .iter()
                .copied()
                .map(BlockArg::Value)
                .collect();
            self.builder.ins().jump(merge_blk, &rets);
        }

        // T1 WASM or Host callback target.
        self.builder.switch_to_block(slow_other_blk);
        self.builder.seal_block(slow_other_blk);
        let host_sig_ref = self.get_helper_sig(
            offset_of!(RuntimeHelpers, call_host),
            &[I64, I32, I64, I64, I32],
            &[I64],
        );
        emit_non_clif_dispatch(
            &mut self.builder,
            self.mf,
            self.vmctx,
            self.store_rt,
            self.store_rt,
            it_off,
            res_vmctx,
            &wasm_args,
            &ft,
            self.clif_to_t1,
            host_sig_ref,
            if is_tail { None } else { Some(merge_blk) },
        );

        if is_tail {
            self.ctrls.last_mut().unwrap().unreachable = true;
            let base = self.ctrls.last().unwrap().base_height;
            self.stack.truncate(base);
        } else {
            self.builder.switch_to_block(merge_blk);
            self.builder.seal_block(merge_blk);
            let res_vals: Vec<Value> = self.builder.block_params(merge_blk).to_vec();
            for v in res_vals {
                self.push(v);
            }
        }
    }

    fn translate_instr(&mut self, instr: &Instr) {
        if self.is_unreachable() {
            match *instr {
                Instr::Block(bt) | Instr::Loop(bt) | Instr::If(bt) => {
                    let (param_tys, result_tys) = self.block_io(bt);
                    let dummy = self.builder.create_block();
                    let kind = match instr {
                        Instr::Block(_) => CtrlKind::Block,
                        Instr::Loop(_) => CtrlKind::Loop,
                        Instr::If(_) => CtrlKind::If,
                        _ => unreachable!(),
                    };
                    self.ctrls.push(CtrlFrame {
                        kind,
                        base_height: self.stack.len(),
                        param_tys,
                        result_tys,
                        br_block: dummy,
                        end_block: dummy,
                        else_block: None,
                        has_else: false,
                        entry_unreachable: true,
                        unreachable: true,
                        end_reachable: false,
                    });
                }
                Instr::Else => {
                    let frame = self.ctrls.last_mut().expect("matching if");
                    debug_assert_eq!(frame.kind, CtrlKind::If);
                    frame.has_else = true;
                    if !frame.entry_unreachable {
                        let else_blk = frame.else_block.take().expect("if else_block");
                        let base = frame.base_height;
                        frame.unreachable = false;
                        self.stack.truncate(base);
                        self.builder.switch_to_block(else_blk);
                        self.builder.seal_block(else_blk);
                        let params: Vec<Value> = self.builder.block_params(else_blk).to_vec();
                        self.stack.extend(params);
                    }
                }
                Instr::End => self.translate_end(),
                _ => {}
            }
            return;
        }

        match *instr {
            Instr::Unreachable => {
                self.flush_fuel();
                self.builder.ins().trap(user_trap(TrapCode::Unreachable));
                let base = self.ctrls.last().unwrap().base_height;
                self.stack.truncate(base);
                self.ctrls.last_mut().unwrap().unreachable = true;
            }
            Instr::Nop => {}
            Instr::Block(bt) => {
                let (param_tys, result_tys) = self.block_io(bt);
                let end_block = self.builder.create_block();
                for &r in &result_tys {
                    self.builder.append_block_param(end_block, clif_type(r));
                }
                let base_height = self.stack.len() - param_tys.len();
                self.ctrls.push(CtrlFrame {
                    kind: CtrlKind::Block,
                    base_height,
                    param_tys,
                    result_tys,
                    br_block: end_block,
                    end_block,
                    else_block: None,
                    has_else: false,
                    entry_unreachable: false,
                    unreachable: false,
                    end_reachable: false,
                });
            }
            Instr::Loop(bt) => {
                let (param_tys, result_tys) = self.block_io(bt);
                let header = self.builder.create_block();
                let end_block = self.builder.create_block();
                for &p in &param_tys {
                    self.builder.append_block_param(header, clif_type(p));
                }
                for &r in &result_tys {
                    self.builder.append_block_param(end_block, clif_type(r));
                }
                let args = self.pop_n(param_tys.len());
                let base_height = self.stack.len();

                let is_osr_target = self
                    .osr
                    .as_ref()
                    .is_some_and(|o| !o.wired && o.target_loop_pc == self.cur_pc);
                if is_osr_target {
                    // Require empty enclosing operand stack (`base_height == 0`) so
                    // paths that skip this loop never observe stale stack values.
                    if base_height != 0 {
                        if let Some(o) = self.osr.as_mut() {
                            o.aborted = true;
                        }
                        return;
                    }
                    let bargs: Vec<BlockArg> = args.into_iter().map(BlockArg::Value).collect();
                    self.builder.ins().jump(header, &bargs);

                    let osr = self.osr.as_mut().expect("osr state");
                    let state_ptr = osr.state_ptr;
                    let load_block = osr.load_block;
                    let num_locals = osr.local_tys.len();
                    self.builder.switch_to_block(load_block);
                    for (i, &lty) in osr.local_tys.iter().enumerate() {
                        let v = load_osr_slot(&mut self.builder, self.mf, state_ptr, i, lty);
                        self.builder.def_var(self.locals[i], v);
                    }
                    let mut osr_bargs = Vec::with_capacity(param_tys.len());
                    for (p, &pty) in param_tys.iter().enumerate() {
                        let v = load_osr_slot(
                            &mut self.builder,
                            self.mf,
                            state_ptr,
                            num_locals + p,
                            pty,
                        );
                        osr_bargs.push(BlockArg::Value(v));
                    }
                    self.builder.ins().jump(header, &osr_bargs);
                    osr.wired = true;

                    self.builder.switch_to_block(header);
                } else {
                    let bargs: Vec<BlockArg> = args.into_iter().map(BlockArg::Value).collect();
                    self.builder.ins().jump(header, &bargs);
                    self.builder.switch_to_block(header);
                }

                let hparams: Vec<Value> = self.builder.block_params(header).to_vec();
                self.stack.extend(hparams);
                self.ctrls.push(CtrlFrame {
                    kind: CtrlKind::Loop,
                    base_height,
                    param_tys,
                    result_tys,
                    br_block: header,
                    end_block,
                    else_block: None,
                    has_else: false,
                    entry_unreachable: false,
                    unreachable: false,
                    end_reachable: false,
                });
            }
            Instr::If(bt) => {
                let (param_tys, result_tys) = self.block_io(bt);
                let cond = self.pop();
                let args = self.pop_n(param_tys.len());
                let base_height = self.stack.len();

                let then_blk = self.builder.create_block();
                let else_blk = self.builder.create_block();
                let end_blk = self.builder.create_block();
                for &p in &param_tys {
                    let t = clif_type(p);
                    self.builder.append_block_param(then_blk, t);
                    self.builder.append_block_param(else_blk, t);
                }
                for &r in &result_tys {
                    self.builder.append_block_param(end_blk, clif_type(r));
                }

                let bargs: Vec<BlockArg> = args.into_iter().map(BlockArg::Value).collect();
                self.builder
                    .ins()
                    .brif(cond, then_blk, &bargs, else_blk, &bargs);
                self.builder.switch_to_block(then_blk);
                self.builder.seal_block(then_blk);
                let tparams: Vec<Value> = self.builder.block_params(then_blk).to_vec();
                self.stack.extend(tparams);

                self.ctrls.push(CtrlFrame {
                    kind: CtrlKind::If,
                    base_height,
                    param_tys,
                    result_tys,
                    br_block: end_blk,
                    end_block: end_blk,
                    else_block: Some(else_blk),
                    has_else: false,
                    entry_unreachable: false,
                    unreachable: false,
                    end_reachable: false,
                });
            }
            Instr::Else => {
                let frame = self.ctrls.last_mut().expect("matching if");
                debug_assert_eq!(frame.kind, CtrlKind::If);
                let nres = frame.result_tys.len();
                let end_blk = frame.end_block;
                let else_blk = frame.else_block.take().expect("if else_block");
                let base = frame.base_height;
                frame.has_else = true;
                frame.end_reachable = true;

                let res = self.pop_n(nres);
                let bargs: Vec<BlockArg> = res.into_iter().map(BlockArg::Value).collect();
                self.builder.ins().jump(end_blk, &bargs);

                self.stack.truncate(base);
                self.builder.switch_to_block(else_blk);
                self.builder.seal_block(else_blk);
                let eparams: Vec<Value> = self.builder.block_params(else_blk).to_vec();
                self.stack.extend(eparams);
            }
            Instr::End => self.translate_end(),
            Instr::Br(depth) => {
                let arity = self.br_target_arity(depth);
                let args = self.pop_n(arity);
                self.emit_branch_to(depth, &args);
                let base = self.ctrls.last().unwrap().base_height;
                self.stack.truncate(base);
                self.ctrls.last_mut().unwrap().unreachable = true;
            }
            Instr::BrIf(depth) => {
                let cond = self.pop();
                let arity = self.br_target_arity(depth);
                let args = self.peek_n(arity);
                let target_idx = self.ctrls.len() - 1 - (depth as usize);
                let is_loop = self.ctrls[target_idx].kind == CtrlKind::Loop;
                let br_block = self.ctrls[target_idx].br_block;
                let cont_blk = self.builder.create_block();

                if is_loop {
                    let taken_blk = self.builder.create_block();
                    self.builder.ins().brif(cond, taken_blk, &[], cont_blk, &[]);
                    self.builder.switch_to_block(taken_blk);
                    self.builder.seal_block(taken_blk);
                    self.emit_fuel_check();
                    let bargs: Vec<BlockArg> = args.into_iter().map(BlockArg::Value).collect();
                    self.builder.ins().jump(br_block, &bargs);
                } else {
                    self.ctrls[target_idx].end_reachable = true;
                    let bargs: Vec<BlockArg> = args.into_iter().map(BlockArg::Value).collect();
                    self.builder
                        .ins()
                        .brif(cond, br_block, &bargs, cont_blk, &[]);
                }
                self.builder.switch_to_block(cont_blk);
                self.builder.seal_block(cont_blk);
            }
            Instr::BrTable {
                ref targets,
                default,
            } => {
                let idx = self.pop();
                let arity = self.br_target_arity(default);
                let args = self.pop_n(arity);
                let bargs: Vec<BlockArg> = args.iter().copied().map(BlockArg::Value).collect();

                let mut depth_blocks: BTreeMap<u32, Block> = BTreeMap::new();
                let mut resolve_depth = |this: &mut Self, d: u32| -> BlockCall {
                    let target_idx = this.ctrls.len() - 1 - (d as usize);
                    let is_loop = this.ctrls[target_idx].kind == CtrlKind::Loop;
                    if !is_loop {
                        this.ctrls[target_idx].end_reachable = true;
                        let blk = this.ctrls[target_idx].br_block;
                        return BlockCall::new(
                            blk,
                            bargs.iter().copied(),
                            &mut this.builder.func.dfg.value_lists,
                        );
                    }
                    let tramp = *depth_blocks
                        .entry(d)
                        .or_insert_with(|| this.builder.create_block());
                    BlockCall::new(tramp, [], &mut this.builder.func.dfg.value_lists)
                };

                let def_call = resolve_depth(self, default);
                let mut jt_calls = Vec::with_capacity(targets.len());
                for &d in targets {
                    jt_calls.push(resolve_depth(self, d));
                }
                let jt = self
                    .builder
                    .create_jump_table(JumpTableData::new(def_call, &jt_calls));
                self.builder.ins().br_table(idx, jt);

                for (d, tramp) in depth_blocks {
                    let target_idx = self.ctrls.len() - 1 - (d as usize);
                    let loop_hdr = self.ctrls[target_idx].br_block;
                    self.builder.switch_to_block(tramp);
                    self.builder.seal_block(tramp);
                    self.emit_fuel_check();
                    self.builder.ins().jump(loop_hdr, &bargs);
                }

                let base = self.ctrls.last().unwrap().base_height;
                self.stack.truncate(base);
                self.ctrls.last_mut().unwrap().unreachable = true;
            }
            Instr::Return => {
                let nres = self.ctrls[self.inline_ctrl_base].result_tys.len();
                let res = self.pop_n(nres);
                if self.inline_ctrl_base == 0 {
                    self.flush_fuel();
                    self.builder.ins().return_(&res);
                } else {
                    let ret_blk = self.ctrls[self.inline_ctrl_base].end_block;
                    self.ctrls[self.inline_ctrl_base].end_reachable = true;
                    let bargs: Vec<BlockArg> = res.into_iter().map(BlockArg::Value).collect();
                    self.builder.ins().jump(ret_blk, &bargs);
                }
                let base = self.ctrls.last().unwrap().base_height;
                self.stack.truncate(base);
                self.ctrls.last_mut().unwrap().unreachable = true;
            }
            Instr::Call(func_idx) => {
                let nparams = self.validated.func_type(func_idx).params.len();
                let wasm_args = self.pop_n(nparams);
                self.translate_direct_call_with_args(func_idx, wasm_args, false);
            }
            Instr::ReturnCall(func_idx) => {
                let nparams = self.validated.func_type(func_idx).params.len();
                let wasm_args = self.pop_n(nparams);
                self.translate_direct_call_with_args(func_idx, wasm_args, true);
            }
            Instr::CallIndirect {
                type_idx,
                table_idx,
            } => self.translate_call_indirect(type_idx, table_idx, false),
            Instr::ReturnCallIndirect {
                type_idx,
                table_idx,
            } => self.translate_call_indirect(type_idx, table_idx, true),
            Instr::Drop => {
                let _ = self.pop();
            }
            Instr::Select(_) => {
                let c = self.pop();
                let v2 = self.pop();
                let v1 = self.pop();
                let res = self.builder.ins().select(c, v1, v2);
                self.push(res);
            }
            Instr::LocalGet(idx) => {
                let v = self.builder.use_var(self.locals[idx as usize]);
                self.push(v);
            }
            Instr::LocalSet(idx) => {
                let v = self.pop();
                self.builder.def_var(self.locals[idx as usize], v);
            }
            Instr::LocalTee(idx) => {
                let v = *self.stack.last().expect("validated local.tee");
                self.builder.def_var(self.locals[idx as usize], v);
            }
            Instr::GlobalGet(idx) => {
                let ty = self.validated.globals()[idx as usize].val_type;
                let ptr = self.global_slot_ptr(idx);
                let v = load_val_slot(&mut self.builder, self.mf, ptr, 0, ty);
                self.push(v);
            }
            Instr::GlobalSet(idx) => {
                let ty = self.validated.globals()[idx as usize].val_type;
                let v = self.pop();
                let ptr = self.global_slot_ptr(idx);
                store_val_slot(&mut self.builder, self.mf, ptr, 0, v, ty);
            }
            // ---- Memory loads (`self.mf.plain` preserves SIGSEGV trap semantics) ----
            Instr::I32Load(ma) => {
                let (addr, off) = self.mem_addr(ma);
                let v = self.builder.ins().load(I32, self.mf.plain, addr, off);
                self.push(v);
            }
            Instr::I64Load(ma) => {
                let (addr, off) = self.mem_addr(ma);
                let v = self.builder.ins().load(I64, self.mf.plain, addr, off);
                self.push(v);
            }
            Instr::F32Load(ma) => {
                let (addr, off) = self.mem_addr(ma);
                let v = self.builder.ins().load(F32, self.mf.plain, addr, off);
                self.push(v);
            }
            Instr::F64Load(ma) => {
                let (addr, off) = self.mem_addr(ma);
                let v = self.builder.ins().load(F64, self.mf.plain, addr, off);
                self.push(v);
            }
            Instr::I32Load8S(ma) => {
                let (addr, off) = self.mem_addr(ma);
                let v = self.builder.ins().sload8(I32, self.mf.plain, addr, off);
                self.push(v);
            }
            Instr::I32Load8U(ma) => {
                let (addr, off) = self.mem_addr(ma);
                let v = self.builder.ins().uload8(I32, self.mf.plain, addr, off);
                self.push(v);
            }
            Instr::I32Load16S(ma) => {
                let (addr, off) = self.mem_addr(ma);
                let v = self.builder.ins().sload16(I32, self.mf.plain, addr, off);
                self.push(v);
            }
            Instr::I32Load16U(ma) => {
                let (addr, off) = self.mem_addr(ma);
                let v = self.builder.ins().uload16(I32, self.mf.plain, addr, off);
                self.push(v);
            }
            Instr::I64Load8S(ma) => {
                let (addr, off) = self.mem_addr(ma);
                let v = self.builder.ins().sload8(I64, self.mf.plain, addr, off);
                self.push(v);
            }
            Instr::I64Load8U(ma) => {
                let (addr, off) = self.mem_addr(ma);
                let v = self.builder.ins().uload8(I64, self.mf.plain, addr, off);
                self.push(v);
            }
            Instr::I64Load16S(ma) => {
                let (addr, off) = self.mem_addr(ma);
                let v = self.builder.ins().sload16(I64, self.mf.plain, addr, off);
                self.push(v);
            }
            Instr::I64Load16U(ma) => {
                let (addr, off) = self.mem_addr(ma);
                let v = self.builder.ins().uload16(I64, self.mf.plain, addr, off);
                self.push(v);
            }
            Instr::I64Load32S(ma) => {
                let (addr, off) = self.mem_addr(ma);
                let v = self.builder.ins().sload32(self.mf.plain, addr, off);
                self.push(v);
            }
            Instr::I64Load32U(ma) => {
                let (addr, off) = self.mem_addr(ma);
                let v = self.builder.ins().uload32(self.mf.plain, addr, off);
                self.push(v);
            }
            // ---- Memory stores ----
            Instr::I32Store(ma)
            | Instr::I64Store(ma)
            | Instr::F32Store(ma)
            | Instr::F64Store(ma) => {
                let val = self.pop();
                let (addr, off) = self.mem_addr(ma);
                self.builder.ins().store(self.mf.plain, val, addr, off);
            }
            Instr::I32Store8(ma) | Instr::I64Store8(ma) => {
                let val = self.pop();
                let (addr, off) = self.mem_addr(ma);
                self.builder.ins().istore8(self.mf.plain, val, addr, off);
            }
            Instr::I32Store16(ma) | Instr::I64Store16(ma) => {
                let val = self.pop();
                let (addr, off) = self.mem_addr(ma);
                self.builder.ins().istore16(self.mf.plain, val, addr, off);
            }
            Instr::I64Store32(ma) => {
                let val = self.pop();
                let (addr, off) = self.mem_addr(ma);
                self.builder.ins().istore32(self.mf.plain, val, addr, off);
            }
            // ---- Memory management & bulk memory ----
            Instr::MemorySize(mem_idx) => {
                let midx = self.builder.ins().iconst(I32, i64::from(mem_idx));
                let res = self.call_runtime_helper(
                    offset_of!(RuntimeHelpers, memory_size),
                    &[I64, I32],
                    &[I64],
                    &[self.vmctx, midx],
                )[0];
                let r32 = self.builder.ins().ireduce(I32, res);
                self.push(r32);
            }
            Instr::MemoryGrow(mem_idx) => {
                let delta = self.pop();
                let delta64 = self.builder.ins().uextend(I64, delta);
                let midx = self.builder.ins().iconst(I32, i64::from(mem_idx));
                let res = self.call_runtime_helper(
                    offset_of!(RuntimeHelpers, memory_grow),
                    &[I64, I32, I64],
                    &[I64],
                    &[self.vmctx, midx, delta64],
                )[0];
                let r32 = self.builder.ins().ireduce(I32, res);
                self.push(r32);
            }
            Instr::MemoryCopy { dst, src } => {
                let len = self.pop();
                let src_off = self.pop();
                let dst_off = self.pop();
                let d64 = self.builder.ins().uextend(I64, dst_off);
                let s64 = self.builder.ins().uextend(I64, src_off);
                let l64 = self.builder.ins().uextend(I64, len);
                let dm = self.builder.ins().iconst(I32, i64::from(dst));
                let sm = self.builder.ins().iconst(I32, i64::from(src));
                self.call_runtime_helper(
                    offset_of!(RuntimeHelpers, memory_copy),
                    &[I64, I32, I32, I64, I64, I64],
                    &[],
                    &[self.vmctx, dm, sm, d64, s64, l64],
                );
            }
            Instr::MemoryFill(mem_idx) => {
                let len = self.pop();
                let val = self.pop();
                let dst = self.pop();
                let d64 = self.builder.ins().uextend(I64, dst);
                let l64 = self.builder.ins().uextend(I64, len);
                let mi = self.builder.ins().iconst(I32, i64::from(mem_idx));
                self.call_runtime_helper(
                    offset_of!(RuntimeHelpers, memory_fill),
                    &[I64, I32, I64, I32, I64],
                    &[],
                    &[self.vmctx, mi, d64, val, l64],
                );
            }
            Instr::MemoryInit { data_idx, mem_idx } => {
                let len = self.pop();
                let src = self.pop();
                let dst = self.pop();
                let d64 = self.builder.ins().uextend(I64, dst);
                let mi = self.builder.ins().iconst(I32, i64::from(mem_idx));
                let di = self.builder.ins().iconst(I32, i64::from(data_idx));
                self.call_runtime_helper(
                    offset_of!(RuntimeHelpers, memory_init),
                    &[I64, I32, I32, I64, I32, I32],
                    &[],
                    &[self.vmctx, di, mi, d64, src, len],
                );
            }
            Instr::DataDrop(data_idx) => {
                let di = self.builder.ins().iconst(I32, i64::from(data_idx));
                self.call_runtime_helper(
                    offset_of!(RuntimeHelpers, data_drop),
                    &[I64, I32],
                    &[],
                    &[self.vmctx, di],
                );
            }
            // ---- Constants ----
            Instr::I32Const(v) => {
                let c = self.builder.ins().iconst(I32, i64::from(v));
                self.push(c);
            }
            Instr::I64Const(v) => {
                let c = self.builder.ins().iconst(I64, v);
                self.push(c);
            }
            Instr::F32Const(val) => {
                let c = self
                    .builder
                    .ins()
                    .f32const(Ieee32::with_bits(val.to_bits()));
                self.push(c);
            }
            Instr::F64Const(val) => {
                let c = self
                    .builder
                    .ins()
                    .f64const(Ieee64::with_bits(val.to_bits()));
                self.push(c);
            }
            // ---- Comparisons ----
            Instr::I32Eqz | Instr::I64Eqz => {
                let a = self.pop();
                let b = self.builder.ins().icmp_imm_s(IntCC::Equal, a, 0);
                let r = self.builder.ins().uextend(I32, b);
                self.push(r);
            }
            Instr::I32Eq | Instr::I64Eq => self.emit_icmp(IntCC::Equal),
            Instr::I32Ne | Instr::I64Ne => self.emit_icmp(IntCC::NotEqual),
            Instr::I32LtS | Instr::I64LtS => self.emit_icmp(IntCC::SignedLessThan),
            Instr::I32LtU | Instr::I64LtU => self.emit_icmp(IntCC::UnsignedLessThan),
            Instr::I32GtS | Instr::I64GtS => self.emit_icmp(IntCC::SignedGreaterThan),
            Instr::I32GtU | Instr::I64GtU => self.emit_icmp(IntCC::UnsignedGreaterThan),
            Instr::I32LeS | Instr::I64LeS => self.emit_icmp(IntCC::SignedLessThanOrEqual),
            Instr::I32LeU | Instr::I64LeU => self.emit_icmp(IntCC::UnsignedLessThanOrEqual),
            Instr::I32GeS | Instr::I64GeS => self.emit_icmp(IntCC::SignedGreaterThanOrEqual),
            Instr::I32GeU | Instr::I64GeU => self.emit_icmp(IntCC::UnsignedGreaterThanOrEqual),
            Instr::F32Eq | Instr::F64Eq => self.emit_fcmp(FloatCC::Equal),
            Instr::F32Ne | Instr::F64Ne => self.emit_fcmp(FloatCC::NotEqual),
            Instr::F32Lt | Instr::F64Lt => self.emit_fcmp(FloatCC::LessThan),
            Instr::F32Gt | Instr::F64Gt => self.emit_fcmp(FloatCC::GreaterThan),
            Instr::F32Le | Instr::F64Le => self.emit_fcmp(FloatCC::LessThanOrEqual),
            Instr::F32Ge | Instr::F64Ge => self.emit_fcmp(FloatCC::GreaterThanOrEqual),
            // ---- Integer unary / binary ----
            Instr::I32Clz | Instr::I64Clz => {
                let a = self.pop();
                let r = self.builder.ins().clz(a);
                self.push(r);
            }
            Instr::I32Ctz | Instr::I64Ctz => {
                let a = self.pop();
                let r = self.builder.ins().ctz(a);
                self.push(r);
            }
            Instr::I32Popcnt | Instr::I64Popcnt => {
                let a = self.pop();
                let r = self.builder.ins().popcnt(a);
                self.push(r);
            }
            Instr::I32Add | Instr::I64Add => {
                let (a, b) = self.pop2();
                let r = self.builder.ins().iadd(a, b);
                self.push(r);
            }
            Instr::I32Sub | Instr::I64Sub => {
                let (a, b) = self.pop2();
                let r = self.builder.ins().isub(a, b);
                self.push(r);
            }
            Instr::I32Mul | Instr::I64Mul => {
                let (a, b) = self.pop2();
                let r = self.builder.ins().imul(a, b);
                self.push(r);
            }
            Instr::I32DivS | Instr::I64DivS => {
                self.flush_fuel();
                let (a, b) = self.pop2();
                let r = self.builder.ins().sdiv(a, b);
                self.push(r);
            }
            Instr::I32DivU | Instr::I64DivU => {
                self.flush_fuel();
                let (a, b) = self.pop2();
                let r = self.builder.ins().udiv(a, b);
                self.push(r);
            }
            Instr::I32RemS | Instr::I64RemS => {
                self.flush_fuel();
                let (a, b) = self.pop2();
                let r = self.builder.ins().srem(a, b);
                self.push(r);
            }
            Instr::I32RemU | Instr::I64RemU => {
                self.flush_fuel();
                let (a, b) = self.pop2();
                let r = self.builder.ins().urem(a, b);
                self.push(r);
            }
            Instr::I32And | Instr::I64And => {
                let (a, b) = self.pop2();
                let r = self.builder.ins().band(a, b);
                self.push(r);
            }
            Instr::I32Or | Instr::I64Or => {
                let (a, b) = self.pop2();
                let r = self.builder.ins().bor(a, b);
                self.push(r);
            }
            Instr::I32Xor | Instr::I64Xor => {
                let (a, b) = self.pop2();
                let r = self.builder.ins().bxor(a, b);
                self.push(r);
            }
            Instr::I32Shl | Instr::I64Shl => {
                let (a, b) = self.pop2();
                let r = self.builder.ins().ishl(a, b);
                self.push(r);
            }
            Instr::I32ShrS | Instr::I64ShrS => {
                let (a, b) = self.pop2();
                let r = self.builder.ins().sshr(a, b);
                self.push(r);
            }
            Instr::I32ShrU | Instr::I64ShrU => {
                let (a, b) = self.pop2();
                let r = self.builder.ins().ushr(a, b);
                self.push(r);
            }
            Instr::I32Rotl | Instr::I64Rotl => {
                let (a, b) = self.pop2();
                let r = self.builder.ins().rotl(a, b);
                self.push(r);
            }
            Instr::I32Rotr | Instr::I64Rotr => {
                let (a, b) = self.pop2();
                let r = self.builder.ins().rotr(a, b);
                self.push(r);
            }
            // ---- Floating-point unary / binary ----
            Instr::F32Abs | Instr::F64Abs => {
                let a = self.pop();
                let r = self.builder.ins().fabs(a);
                self.push(r);
            }
            Instr::F32Neg | Instr::F64Neg => {
                let a = self.pop();
                let r = self.builder.ins().fneg(a);
                self.push(r);
            }
            Instr::F32Ceil | Instr::F64Ceil => {
                let a = self.pop();
                let r = self.builder.ins().ceil(a);
                self.push(r);
            }
            Instr::F32Floor | Instr::F64Floor => {
                let a = self.pop();
                let r = self.builder.ins().floor(a);
                self.push(r);
            }
            Instr::F32Trunc | Instr::F64Trunc => {
                let a = self.pop();
                let r = self.builder.ins().trunc(a);
                self.push(r);
            }
            Instr::F32Nearest | Instr::F64Nearest => {
                let a = self.pop();
                let r = self.builder.ins().nearest(a);
                self.push(r);
            }
            Instr::F32Sqrt | Instr::F64Sqrt => {
                let a = self.pop();
                let r = self.builder.ins().sqrt(a);
                self.push(r);
            }
            Instr::F32Add | Instr::F64Add => {
                let (a, b) = self.pop2();
                let r = self.builder.ins().fadd(a, b);
                self.push(r);
            }
            Instr::F32Sub | Instr::F64Sub => {
                let (a, b) = self.pop2();
                let r = self.builder.ins().fsub(a, b);
                self.push(r);
            }
            Instr::F32Mul | Instr::F64Mul => {
                let (a, b) = self.pop2();
                let r = self.builder.ins().fmul(a, b);
                self.push(r);
            }
            Instr::F32Div | Instr::F64Div => {
                let (a, b) = self.pop2();
                let r = self.builder.ins().fdiv(a, b);
                self.push(r);
            }
            Instr::F32Min | Instr::F64Min => {
                let (a, b) = self.pop2();
                let r = self.builder.ins().fmin(a, b);
                self.push(r);
            }
            Instr::F32Max | Instr::F64Max => {
                let (a, b) = self.pop2();
                let r = self.builder.ins().fmax(a, b);
                self.push(r);
            }
            Instr::F32Copysign | Instr::F64Copysign => {
                let (a, b) = self.pop2();
                let r = self.builder.ins().fcopysign(a, b);
                self.push(r);
            }
            // ---- Conversions & sign-extension ----
            Instr::I32WrapI64 => {
                let a = self.pop();
                let r = self.builder.ins().ireduce(I32, a);
                self.push(r);
            }
            Instr::I32TruncF32S | Instr::I32TruncF64S => {
                let a = self.pop();
                self.flush_fuel();
                let r = self.builder.ins().fcvt_to_sint(I32, a);
                self.push(r);
            }
            Instr::I32TruncF32U | Instr::I32TruncF64U => {
                let a = self.pop();
                self.flush_fuel();
                let r = self.builder.ins().fcvt_to_uint(I32, a);
                self.push(r);
            }
            Instr::I64ExtendI32S => {
                let a = self.pop();
                let r = self.builder.ins().sextend(I64, a);
                self.push(r);
            }
            Instr::I64ExtendI32U => {
                let a = self.pop();
                let r = self.builder.ins().uextend(I64, a);
                self.push(r);
            }
            Instr::I64TruncF32S | Instr::I64TruncF64S => {
                let a = self.pop();
                self.flush_fuel();
                let r = self.builder.ins().fcvt_to_sint(I64, a);
                self.push(r);
            }
            Instr::I64TruncF32U | Instr::I64TruncF64U => {
                let a = self.pop();
                self.flush_fuel();
                let r = self.builder.ins().fcvt_to_uint(I64, a);
                self.push(r);
            }
            Instr::I32TruncSatF32S | Instr::I32TruncSatF64S => {
                let a = self.pop();
                let r = self.builder.ins().fcvt_to_sint_sat(I32, a);
                self.push(r);
            }
            Instr::I32TruncSatF32U | Instr::I32TruncSatF64U => {
                let a = self.pop();
                let r = self.builder.ins().fcvt_to_uint_sat(I32, a);
                self.push(r);
            }
            Instr::I64TruncSatF32S | Instr::I64TruncSatF64S => {
                let a = self.pop();
                let r = self.builder.ins().fcvt_to_sint_sat(I64, a);
                self.push(r);
            }
            Instr::I64TruncSatF32U | Instr::I64TruncSatF64U => {
                let a = self.pop();
                let r = self.builder.ins().fcvt_to_uint_sat(I64, a);
                self.push(r);
            }
            Instr::F32ConvertI32S | Instr::F32ConvertI64S => {
                let a = self.pop();
                let r = self.builder.ins().fcvt_from_sint(F32, a);
                self.push(r);
            }
            Instr::F32ConvertI32U | Instr::F32ConvertI64U => {
                let a = self.pop();
                let r = self.builder.ins().fcvt_from_uint(F32, a);
                self.push(r);
            }
            Instr::F32DemoteF64 => {
                let a = self.pop();
                let r = self.builder.ins().fdemote(F32, a);
                self.push(r);
            }
            Instr::F64ConvertI32S | Instr::F64ConvertI64S => {
                let a = self.pop();
                let r = self.builder.ins().fcvt_from_sint(F64, a);
                self.push(r);
            }
            Instr::F64ConvertI32U | Instr::F64ConvertI64U => {
                let a = self.pop();
                let r = self.builder.ins().fcvt_from_uint(F64, a);
                self.push(r);
            }
            Instr::F64PromoteF32 => {
                let a = self.pop();
                let r = self.builder.ins().fpromote(F64, a);
                self.push(r);
            }
            Instr::I32ReinterpretF32 => {
                let a = self.pop();
                let r = self.builder.ins().bitcast(I32, self.mf.plain, a);
                self.push(r);
            }
            Instr::I64ReinterpretF64 => {
                let a = self.pop();
                let r = self.builder.ins().bitcast(I64, self.mf.plain, a);
                self.push(r);
            }
            Instr::F32ReinterpretI32 => {
                let a = self.pop();
                let r = self.builder.ins().bitcast(F32, self.mf.plain, a);
                self.push(r);
            }
            Instr::F64ReinterpretI64 => {
                let a = self.pop();
                let r = self.builder.ins().bitcast(F64, self.mf.plain, a);
                self.push(r);
            }
            Instr::I32Extend8S => {
                let a = self.pop();
                let low = self.builder.ins().ireduce(I8, a);
                let r = self.builder.ins().sextend(I32, low);
                self.push(r);
            }
            Instr::I32Extend16S => {
                let a = self.pop();
                let low = self.builder.ins().ireduce(I16, a);
                let r = self.builder.ins().sextend(I32, low);
                self.push(r);
            }
            Instr::I64Extend8S => {
                let a = self.pop();
                let low = self.builder.ins().ireduce(I8, a);
                let r = self.builder.ins().sextend(I64, low);
                self.push(r);
            }
            Instr::I64Extend16S => {
                let a = self.pop();
                let low = self.builder.ins().ireduce(I16, a);
                let r = self.builder.ins().sextend(I64, low);
                self.push(r);
            }
            Instr::I64Extend32S => {
                let a = self.pop();
                let low = self.builder.ins().ireduce(I32, a);
                let r = self.builder.ins().sextend(I64, low);
                self.push(r);
            }
            ref other => {
                unreachable!("instruction filtered out by can_compile_with_cranelift: {other:?}")
            }
        }
    }

    fn translate_end(&mut self) {
        let mut frame = self.ctrls.pop().expect("balanced control stack");
        if frame.entry_unreachable {
            self.stack.truncate(frame.base_height);
            return;
        }

        if frame.kind == CtrlKind::Func {
            if !frame.unreachable {
                let res = self.pop_n(frame.result_tys.len());
                let bargs: Vec<BlockArg> = res.into_iter().map(BlockArg::Value).collect();
                self.builder.ins().jump(frame.end_block, &bargs);
                frame.end_reachable = true;
            }
            self.builder.seal_block(frame.end_block);
            if frame.end_reachable {
                self.builder.switch_to_block(frame.end_block);
                let rets: Vec<Value> = self.builder.block_params(frame.end_block).to_vec();
                self.flush_fuel();
                self.builder.ins().return_(&rets);
            }
            return;
        }

        if !frame.unreachable {
            let res = self.pop_n(frame.result_tys.len());
            let bargs: Vec<BlockArg> = res.into_iter().map(BlockArg::Value).collect();
            self.builder.ins().jump(frame.end_block, &bargs);
            frame.end_reachable = true;
        }

        if frame.kind == CtrlKind::If && !frame.has_else {
            let else_blk = frame.else_block.take().expect("if else_block");
            self.builder.switch_to_block(else_blk);
            self.builder.seal_block(else_blk);
            let eparams: Vec<BlockArg> = self
                .builder
                .block_params(else_blk)
                .iter()
                .copied()
                .map(BlockArg::Value)
                .collect();
            self.builder.ins().jump(frame.end_block, &eparams);
            frame.end_reachable = true;
        }

        if frame.kind == CtrlKind::Loop {
            self.builder.seal_block(frame.br_block);
        }
        self.builder.seal_block(frame.end_block);
        self.stack.truncate(frame.base_height);

        if frame.end_reachable {
            self.builder.switch_to_block(frame.end_block);
            let res: Vec<Value> = self.builder.block_params(frame.end_block).to_vec();
            self.stack.extend(res);
        } else if let Some(parent) = self.ctrls.last_mut() {
            parent.unreachable = true;
        }
    }

    #[inline]
    fn pop2(&mut self) -> (Value, Value) {
        let b = self.pop();
        let a = self.pop();
        (a, b)
    }

    #[inline]
    fn emit_icmp(&mut self, cc: IntCC) {
        let (a, b) = self.pop2();
        let c = self.builder.ins().icmp(cc, a, b);
        let r = self.builder.ins().uextend(I32, c);
        self.push(r);
    }

    #[inline]
    fn emit_fcmp(&mut self, cc: FloatCC) {
        let (a, b) = self.pop2();
        let c = self.builder.ins().fcmp(cc, a, b);
        let r = self.builder.ins().uextend(I32, c);
        self.push(r);
    }
}
