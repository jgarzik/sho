//! Direct x86-64-v3 Cranelift code generator for native `shomado-js`.
//!
//! Lowers [`ClifModule`] directly into W^X executable machine code inside a
//! [`shoken::jit::CodeArena`] using `CallConv::SystemV`, bypassing WebAssembly
//! binary encoding, decoding, and validation completely.

use std::sync::Arc;

use shoken::jit::cranelift_codegen::Context;
use shoken::jit::cranelift_codegen::FinalizedRelocTarget;
use shoken::jit::cranelift_codegen::binemit::Reloc;
use shoken::jit::cranelift_codegen::control::ControlPlane;
use shoken::jit::cranelift_codegen::ir::condcodes::{FloatCC, IntCC};
use shoken::jit::cranelift_codegen::ir::immediates::Ieee64;
use shoken::jit::cranelift_codegen::ir::types::{F32, F64, I32, I64};
use shoken::jit::cranelift_codegen::ir::{
    AbiParam, Block, BlockArg, BlockCall, ExtFuncData, ExternalName, FuncRef, GlobalValue,
    GlobalValueData, InstBuilder, JumpTableData, MemFlagsData, SigRef, Signature, Type,
    UserExternalName, UserFuncName, Value,
};
use shoken::jit::cranelift_codegen::isa::CallConv;
use shoken::jit::cranelift_frontend::{FunctionBuilder, FunctionBuilderContext, Variable};
use shoken::jit::{CodeArena, CodeOffset, x86_64_v3_fast_isa, x86_64_v3_speed_isa};
use shoken::{CodeCache, CodeCacheKey, CompileConfig};

use crate::clif_ir::{ClifFunc, ClifModule, ClifOp};
use crate::rt_abi::RtFn;
use crate::wasm_emit::{FuncSig, WasmType};

const CACHE_ARTIFACT_MAGIC: &[u8; 4] = b"SNAT";
const CACHE_ARTIFACT_VERSION: u32 = 1;

/// Functions above this instruction count stay on `opt_level=none` even during
/// Tier-2 optimization to avoid super-linear e-graph compilation latency.
const LARGE_FUNC_FAST_OPT_OPS: usize = 32_768;

/// Executable native x86-64-v3 machine code for one compiled JS module.
#[derive(Debug)]
pub struct NativeCompiledModule {
    pub arena: Arc<CodeArena>,
    /// Entry byte offsets inside `arena` for every exported function in export order.
    pub export_offsets: Vec<CodeOffset>,
}

#[inline]
fn clif_ty(ty: WasmType) -> Type {
    match ty {
        WasmType::I32 => I32,
        WasmType::I64 => I64,
        WasmType::F64 => F64,
    }
}

fn build_signature(fs: &FuncSig) -> Signature {
    let mut sig = Signature::new(CallConv::SystemV);
    for &p in &fs.params {
        sig.params.push(AbiParam::new(clif_ty(p)));
    }
    for &r in &fs.results {
        sig.returns.push(AbiParam::new(clif_ty(r)));
    }
    sig
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum CtrlKind {
    Func,
    Block,
    Loop,
    If,
}

struct CtrlFrame {
    kind: CtrlKind,
    header_block: Block,
    else_block: Option<Block>,
    end_block: Block,
    result_ty: Option<Type>,
    stack_height: usize,
    outer_unreachable: bool,
    end_reachable: bool,
    has_else: bool,
}

struct PendingReloc {
    site_off: usize,
    addend: i64,
    target: RelocTarget,
}

enum RelocTarget {
    DefinedFunc(u32),
    LocalOffset(usize),
}

fn align_code(code: &mut Vec<u8>) {
    let rem = code.len() & 15;
    if rem != 0 {
        code.resize(code.len() + (16 - rem), 0xCC);
    }
}

/// Compiles `module` directly to x86-64-v3 W^X machine code via Cranelift.
///
/// When `opt_speed` is `false`, compiles with Tier-1 baseline (`opt_level=none`).
/// When `opt_speed` is `true`, compiles with Tier-2 optimizing (`opt_level=speed`,
/// falling back to `none` for monolithic functions above [`LARGE_FUNC_FAST_OPT_OPS`]).
pub fn compile_clif_module(
    module: &ClifModule,
    opt_speed: bool,
) -> Result<NativeCompiledModule, String> {
    compile_clif_module_cached(module, opt_speed, None)
}

/// Compiles `module` to x86-64-v3 W^X machine code, consulting and populating
/// `cache` for Tier-2 (`opt_speed = true`) artifacts with ASLR-safe runtime
/// symbol relocations.
pub fn compile_clif_module_cached(
    module: &ClifModule,
    opt_speed: bool,
    cache: Option<&dyn CodeCache>,
) -> Result<NativeCompiledModule, String> {
    let empty = crate::fxhash::FxHashMap::default();
    compile_clif_module_with_slot_overrides(module, opt_speed, cache, &empty)
}

/// Compiles `module` to x86-64-v3 W^X machine code while routing any
/// intra-module `ClifOp::CallDefined(def_idx)` present in `slot_overrides`
/// through `Runtime::func_table[table_slot]`.
///
/// Used by Tier-2 compilation when sibling functions in the same script have
/// been promoted to Rank-2 JS-SSA native code so intra-script callers enter
/// the JS-SSA specialization (and seamlessly revert to baseline on deopt).
pub fn compile_clif_module_with_slot_overrides(
    module: &ClifModule,
    opt_speed: bool,
    cache: Option<&dyn CodeCache>,
    slot_overrides: &crate::fxhash::FxHashMap<u32, u32>,
) -> Result<NativeCompiledModule, String> {
    let has_active_override = !slot_overrides.is_empty()
        && module.funcs.iter().any(|f| {
            f.ops
                .iter()
                .any(|op| matches!(op, ClifOp::CallDefined(d) if slot_overrides.contains_key(d)))
        });
    /// Minimum CLIF op count before Tier-1 (`opt_speed = false`) consults the
    /// persistent `DiskCodeCache` (avoids disk overhead for tiny cold scripts
    /// while caching large built-in bundles and user libraries).
    const TIER1_DISK_CACHE_MIN_OPS: usize = 1024;
    let cache_key = if opt_speed || module.total_ops() >= TIER1_DISK_CACHE_MIN_OPS {
        cache.map(|c| {
            let mut fp = module.encode_fingerprint();
            if !opt_speed {
                fp.extend_from_slice(b"CLIF_T1");
            }
            if has_active_override {
                let mut pairs: Vec<(u32, u32)> =
                    slot_overrides.iter().map(|(&d, &s)| (d, s)).collect();
                pairs.sort_unstable();
                fp.extend_from_slice(b"SSAO");
                fp.extend_from_slice(&(pairs.len() as u32).to_le_bytes());
                for (d, s) in pairs {
                    fp.extend_from_slice(&d.to_le_bytes());
                    fp.extend_from_slice(&s.to_le_bytes());
                }
            }
            let hash = c.hash_wasm(&fp);
            CodeCacheKey::for_cranelift(hash, CompileConfig::default())
        })
    } else {
        None
    };

    let expected_exports = module
        .funcs
        .iter()
        .filter(|f| !f.export_name.is_empty())
        .count();

    if let (Some(c), Some(key)) = (cache, cache_key.as_ref())
        && let Some(bytes) = c.load(key)
        && let Some(loaded) = deserialize_cached_native(&bytes, expected_exports)
    {
        return Ok(loaded);
    }

    let fast_isa = x86_64_v3_fast_isa().map_err(|e| format!("fast ISA init failed: {e}"))?;
    let speed_isa = if opt_speed {
        x86_64_v3_speed_isa().map_err(|e| format!("speed ISA init failed: {e}"))?
    } else {
        fast_isa
    };

    let mut code = Vec::with_capacity(4096.max(module.total_ops() * 8));
    let mut func_offsets = vec![0usize; module.funcs.len()];
    let mut relocs = Vec::new();
    let mut got_relocs: Vec<(usize, i64, u16)> = Vec::new();
    let mut got_rt_fns: Vec<u16> = Vec::new();
    let mut ctx = Context::new();
    let mut fb_ctx = FunctionBuilderContext::new();
    let mut ctrl_plane = ControlPlane::default();

    for (def_idx, func) in module.funcs.iter().enumerate() {
        ctx.clear();
        let sig = &module.types[func.type_idx as usize];
        ctx.func.signature = build_signature(sig);
        ctx.func.name = UserFuncName::user(0, def_idx as u32);

        let isa = if opt_speed
            && func.ops.len() <= LARGE_FUNC_FAST_OPT_OPS
            && !slot_overrides.contains_key(&(def_idx as u32))
        {
            speed_isa
        } else {
            fast_isa
        };

        translate_func(
            module,
            func,
            sig,
            slot_overrides,
            &mut ctx,
            &mut fb_ctx,
            isa.frontend_config(),
        )?;

        align_code(&mut code);
        let base_off = code.len();
        func_offsets[def_idx] = base_off;

        ctx.compile(isa, &mut ctrl_plane)
            .map_err(|e| format!("cranelift compile failed for fn {def_idx}: {e:?}"))?;
        let compiled = ctx
            .compiled_code()
            .expect("compiled_code populated after compile");
        code.extend_from_slice(compiled.code_buffer());

        for r in compiled.buffer.relocs() {
            match r.kind {
                Reloc::X86CallPCRel4 | Reloc::X86PCRel4 => {
                    let target = match &r.target {
                        FinalizedRelocTarget::ExternalName(ExternalName::User(name_ref)) => {
                            let uname = &ctx.func.params.user_named_funcs()[*name_ref];
                            RelocTarget::DefinedFunc(uname.index)
                        }
                        FinalizedRelocTarget::Func(local_off) => {
                            RelocTarget::LocalOffset(base_off + (*local_off as usize))
                        }
                        other => {
                            return Err(format!("unexpected Cranelift reloc target: {other:?}"));
                        }
                    };
                    relocs.push(PendingReloc {
                        site_off: base_off + (r.offset as usize),
                        addend: r.addend,
                        target,
                    });
                }
                Reloc::X86GOTPCRel4 => {
                    let FinalizedRelocTarget::ExternalName(ExternalName::User(name_ref)) =
                        &r.target
                    else {
                        return Err(format!("unexpected GOT reloc target: {:?}", r.target));
                    };
                    let uname = &ctx.func.params.user_named_funcs()[*name_ref];
                    if uname.namespace != 1 {
                        return Err(format!("unexpected GOT namespace={}", uname.namespace));
                    }
                    let rt_id = u16::try_from(uname.index)
                        .map_err(|_| "RtFn index exceeds u16".to_owned())?;
                    if !got_rt_fns.contains(&rt_id) {
                        got_rt_fns.push(rt_id);
                    }
                    got_relocs.push((base_off + (r.offset as usize), r.addend, rt_id));
                }
                other => {
                    return Err(format!("unsupported Cranelift relocation: {other:?}"));
                }
            }
        }
    }

    for r in relocs {
        let target_off = match r.target {
            RelocTarget::DefinedFunc(idx) => func_offsets[idx as usize],
            RelocTarget::LocalOffset(off) => off,
        };
        let disp = (target_off as i64)
            .wrapping_add(r.addend)
            .wrapping_sub(r.site_off as i64);
        let disp32 = i32::try_from(disp)
            .map_err(|_| format!("PC-relative call relocation overflow: {disp}"))?;
        code[r.site_off..r.site_off + 4].copy_from_slice(&disp32.to_le_bytes());
    }

    if code.is_empty() {
        code.push(0xC3);
    }

    // Append an 8-byte-aligned local GOT table at the end of `code` for
    // `X86GOTPCRel4` runtime helper imports, then patch all PC-relative
    // GOT references once (position-independent across ASLR runs).
    let got_base = if !got_rt_fns.is_empty() {
        let rem = code.len() & 7;
        if rem != 0 {
            code.resize(code.len() + (8 - rem), 0xCC);
        }
        let base = code.len();
        code.resize(base + got_rt_fns.len() * 8, 0);
        for (site_off, addend, rt_id) in got_relocs {
            let slot_idx = got_rt_fns
                .iter()
                .position(|&id| id == rt_id)
                .expect("rt_id registered in got_rt_fns");
            let target_off = base + slot_idx * 8;
            let disp = (target_off as i64)
                .wrapping_add(addend)
                .wrapping_sub(site_off as i64);
            let disp32 = i32::try_from(disp)
                .map_err(|_| format!("PC-relative GOT relocation overflow: {disp}"))?;
            code[site_off..site_off + 4].copy_from_slice(&disp32.to_le_bytes());
        }
        base
    } else {
        code.len()
    };

    let mut export_offsets = Vec::new();
    for (def_idx, func) in module.funcs.iter().enumerate() {
        if !func.export_name.is_empty() {
            export_offsets.push(CodeOffset(func_offsets[def_idx]));
        }
    }

    // Store position-independent bytes (with zeroed GOT entries) into `cache`
    // before filling process-local ASLR `RtFn` addresses into the GOT.
    if let (Some(c), Some(key)) = (cache, cache_key.as_ref()) {
        let artifact =
            serialize_cached_native(&export_offsets, got_base as u32, &got_rt_fns, &code);
        c.store(key, &artifact);
    }

    fill_got_entries(&mut code, got_base, &got_rt_fns)?;

    let arena = Arc::new(
        CodeArena::publish(&code).map_err(|e| format!("CodeArena publish failed: {e:?}"))?,
    );

    Ok(NativeCompiledModule {
        arena,
        export_offsets,
    })
}

fn fill_got_entries(code: &mut [u8], got_base: usize, got_rt_fns: &[u16]) -> Result<(), String> {
    let needed = got_base
        .checked_add(got_rt_fns.len().saturating_mul(8))
        .ok_or_else(|| "GOT table size overflow".to_owned())?;
    if needed > code.len() {
        return Err("GOT table out of bounds".to_owned());
    }
    for (i, &rt_id) in got_rt_fns.iter().enumerate() {
        let rt_fn = RtFn::from_index(rt_id as usize)
            .ok_or_else(|| format!("unknown RtFn index {rt_id}"))?;
        let addr = rt_fn.native_ptr() as usize as u64;
        let off = got_base + i * 8;
        code[off..off + 8].copy_from_slice(&addr.to_le_bytes());
    }
    Ok(())
}

fn serialize_cached_native(
    exports: &[CodeOffset],
    got_base: u32,
    got_rt_fns: &[u16],
    code: &[u8],
) -> Vec<u8> {
    let mut out = Vec::with_capacity(24 + exports.len() * 4 + got_rt_fns.len() * 2 + code.len());
    out.extend_from_slice(CACHE_ARTIFACT_MAGIC);
    out.extend_from_slice(&CACHE_ARTIFACT_VERSION.to_le_bytes());
    out.extend_from_slice(&(exports.len() as u32).to_le_bytes());
    for e in exports {
        out.extend_from_slice(&(e.0 as u32).to_le_bytes());
    }
    out.extend_from_slice(&got_base.to_le_bytes());
    out.extend_from_slice(&(got_rt_fns.len() as u32).to_le_bytes());
    for &rt_id in got_rt_fns {
        out.extend_from_slice(&rt_id.to_le_bytes());
    }
    out.extend_from_slice(&(code.len() as u32).to_le_bytes());
    out.extend_from_slice(code);
    out
}

fn deserialize_cached_native(
    bytes: &[u8],
    expected_exports: usize,
) -> Option<NativeCompiledModule> {
    if bytes.len() < 20 || &bytes[0..4] != CACHE_ARTIFACT_MAGIC {
        return None;
    }
    let ver = u32::from_le_bytes(bytes[4..8].try_into().ok()?);
    if ver != CACHE_ARTIFACT_VERSION {
        return None;
    }
    let mut pos = 8usize;
    let read_u32 = |p: &mut usize| -> Option<u32> {
        let s = bytes.get(*p..*p + 4)?;
        *p += 4;
        Some(u32::from_le_bytes(s.try_into().ok()?))
    };
    let n_exports = read_u32(&mut pos)? as usize;
    if n_exports != expected_exports {
        return None;
    }
    let exports_bytes = n_exports.checked_mul(4)?;
    if bytes.len().saturating_sub(pos) < exports_bytes + 12 {
        return None;
    }
    let mut export_offsets = Vec::with_capacity(n_exports);
    for _ in 0..n_exports {
        export_offsets.push(CodeOffset(read_u32(&mut pos)? as usize));
    }
    let got_base = read_u32(&mut pos)? as usize;
    let n_got = read_u32(&mut pos)? as usize;
    let got_ids_bytes = n_got.checked_mul(2)?;
    if bytes.len().saturating_sub(pos) < got_ids_bytes + 4 {
        return None;
    }
    let mut got_rt_fns = Vec::with_capacity(n_got);
    for _ in 0..n_got {
        let id_bytes = bytes.get(pos..pos + 2)?;
        pos += 2;
        got_rt_fns.push(u16::from_le_bytes(id_bytes.try_into().ok()?));
    }
    let code_len = read_u32(&mut pos)? as usize;
    if bytes.len().checked_sub(pos) != Some(code_len) || code_len == 0 {
        return None;
    }
    // Validate GOT bounds, 8-byte alignment, and disjointness from executable entry points.
    if n_got > 0 && !got_base.is_multiple_of(8) {
        return None;
    }
    let got_bytes = n_got.checked_mul(8)?;
    let got_end = got_base.checked_add(got_bytes)?;
    if got_base > code_len || got_end > code_len {
        return None;
    }
    for e in &export_offsets {
        if e.0 >= got_base || e.0 >= code_len {
            return None;
        }
    }
    let mut code = bytes[pos..pos + code_len].to_vec();
    fill_got_entries(&mut code, got_base, &got_rt_fns).ok()?;
    let arena = Arc::new(CodeArena::publish(&code).ok()?);
    Some(NativeCompiledModule {
        arena,
        export_offsets,
    })
}

fn translate_func(
    module: &ClifModule,
    func: &ClifFunc,
    sig: &FuncSig,
    slot_overrides: &crate::fxhash::FxHashMap<u32, u32>,
    ctx: &mut Context,
    fb_ctx: &mut FunctionBuilderContext,
    frontend_config: shoken::jit::cranelift_codegen::isa::TargetFrontendConfig,
) -> Result<(), String> {
    let sig_refs: Vec<SigRef> = module
        .types
        .iter()
        .map(|t| ctx.func.import_signature(build_signature(t)))
        .collect();
    let mut defined_func_refs: Vec<Option<FuncRef>> = vec![None; module.funcs.len()];
    let mut import_gvs: Vec<Option<GlobalValue>> = vec![None; module.imports.len()];

    let mut builder = FunctionBuilder::new(&mut ctx.func, fb_ctx);
    let entry_block = builder.create_block();
    builder.append_block_params_for_function_params(entry_block);
    builder.switch_to_block(entry_block);
    builder.seal_block(entry_block);

    let total_locals = sig.params.len() + func.locals.len();
    let mut vars: Vec<Variable> = Vec::with_capacity(total_locals);
    for (i, &pt) in sig.params.iter().enumerate() {
        let var = builder.declare_var(clif_ty(pt));
        let pval = builder.block_params(entry_block)[i];
        builder.def_var(var, pval);
        vars.push(var);
    }
    for &lt in &func.locals {
        let cty = clif_ty(lt);
        let var = builder.declare_var(cty);
        let zero = match cty {
            I32 => builder.ins().iconst(I32, 0),
            I64 => builder.ins().iconst(I64, 0),
            F64 => builder.ins().f64const(Ieee64::with_bits(0)),
            _ => unreachable!(),
        };
        builder.def_var(var, zero);
        vars.push(var);
    }

    let func_ret_ty = sig.results.first().copied().map(clif_ty);
    let func_exit_block = builder.create_block();
    if let Some(rty) = func_ret_ty {
        builder.append_block_param(func_exit_block, rty);
    }

    let mut ctrls: Vec<CtrlFrame> = vec![CtrlFrame {
        kind: CtrlKind::Func,
        header_block: entry_block,
        else_block: None,
        end_block: func_exit_block,
        result_ty: func_ret_ty,
        stack_height: 0,
        outer_unreachable: false,
        end_reachable: false,
        has_else: false,
    }];
    let mut stack: Vec<Value> = Vec::with_capacity(32);
    let mut unreachable = false;
    let flags = MemFlagsData::new();

    for op in &func.ops {
        if unreachable {
            match op {
                ClifOp::BlockVoid => {
                    let b = builder.create_block();
                    ctrls.push(CtrlFrame {
                        kind: CtrlKind::Block,
                        header_block: b,
                        else_block: None,
                        end_block: b,
                        result_ty: None,
                        stack_height: stack.len(),
                        outer_unreachable: true,
                        end_reachable: false,
                        has_else: false,
                    });
                }
                ClifOp::LoopVoid => {
                    let b = builder.create_block();
                    ctrls.push(CtrlFrame {
                        kind: CtrlKind::Loop,
                        header_block: b,
                        else_block: None,
                        end_block: b,
                        result_ty: None,
                        stack_height: stack.len(),
                        outer_unreachable: true,
                        end_reachable: false,
                        has_else: false,
                    });
                }
                ClifOp::IfVoid | ClifOp::IfI32 | ClifOp::IfI64 | ClifOp::IfF64 => {
                    let b = builder.create_block();
                    let rty = match op {
                        ClifOp::IfI32 => Some(I32),
                        ClifOp::IfI64 => Some(I64),
                        ClifOp::IfF64 => Some(F64),
                        _ => None,
                    };
                    ctrls.push(CtrlFrame {
                        kind: CtrlKind::If,
                        header_block: b,
                        else_block: None,
                        end_block: b,
                        result_ty: rty,
                        stack_height: stack.len(),
                        outer_unreachable: true,
                        end_reachable: false,
                        has_else: false,
                    });
                }
                ClifOp::Else => {
                    let frame = ctrls.last_mut().expect("else without if");
                    if !frame.outer_unreachable {
                        frame.has_else = true;
                        let else_b = frame.else_block.take().expect("else block missing");
                        builder.switch_to_block(else_b);
                        builder.seal_block(else_b);
                        stack.truncate(frame.stack_height);
                        unreachable = false;
                    }
                }
                ClifOp::End => {
                    let frame = ctrls.pop().expect("end without block");
                    if !frame.outer_unreachable {
                        if frame.kind == CtrlKind::If
                            && !frame.has_else
                            && let Some(else_b) = frame.else_block
                        {
                            builder.switch_to_block(else_b);
                            builder.seal_block(else_b);
                            builder.ins().jump(frame.end_block, &[]);
                            builder.seal_block(frame.end_block);
                            builder.switch_to_block(frame.end_block);
                            stack.truncate(frame.stack_height);
                            unreachable = false;
                            continue;
                        }
                        if frame.kind == CtrlKind::Loop {
                            builder.seal_block(frame.header_block);
                        }
                        builder.seal_block(frame.end_block);
                        stack.truncate(frame.stack_height);
                        if frame.end_reachable {
                            builder.switch_to_block(frame.end_block);
                            if frame.result_ty.is_some() {
                                stack.push(builder.block_params(frame.end_block)[0]);
                            }
                            unreachable = false;
                        }
                    }
                }
                _ => {}
            }
            continue;
        }

        match op {
            ClifOp::BlockVoid => {
                let end_b = builder.create_block();
                ctrls.push(CtrlFrame {
                    kind: CtrlKind::Block,
                    header_block: end_b,
                    else_block: None,
                    end_block: end_b,
                    result_ty: None,
                    stack_height: stack.len(),
                    outer_unreachable: false,
                    end_reachable: false,
                    has_else: false,
                });
            }
            ClifOp::LoopVoid => {
                let header_b = builder.create_block();
                let end_b = builder.create_block();
                builder.ins().jump(header_b, &[]);
                builder.switch_to_block(header_b);
                ctrls.push(CtrlFrame {
                    kind: CtrlKind::Loop,
                    header_block: header_b,
                    else_block: None,
                    end_block: end_b,
                    result_ty: None,
                    stack_height: stack.len(),
                    outer_unreachable: false,
                    end_reachable: false,
                    has_else: false,
                });
            }
            ClifOp::IfVoid | ClifOp::IfI32 | ClifOp::IfI64 | ClifOp::IfF64 => {
                let cond = stack.pop().expect("if cond");
                let then_b = builder.create_block();
                let else_b = builder.create_block();
                let end_b = builder.create_block();
                let rty = match op {
                    ClifOp::IfI32 => Some(I32),
                    ClifOp::IfI64 => Some(I64),
                    ClifOp::IfF64 => Some(F64),
                    _ => None,
                };
                if let Some(ty) = rty {
                    builder.append_block_param(end_b, ty);
                }
                builder.ins().brif(cond, then_b, &[], else_b, &[]);
                builder.switch_to_block(then_b);
                builder.seal_block(then_b);
                ctrls.push(CtrlFrame {
                    kind: CtrlKind::If,
                    header_block: then_b,
                    else_block: Some(else_b),
                    end_block: end_b,
                    result_ty: rty,
                    stack_height: stack.len(),
                    outer_unreachable: false,
                    end_reachable: false,
                    has_else: false,
                });
            }
            ClifOp::Else => {
                let frame = ctrls.last_mut().expect("else without if");
                frame.has_else = true;
                if frame.result_ty.is_some() {
                    let v = stack.pop().expect("then result");
                    builder.ins().jump(frame.end_block, &[BlockArg::Value(v)]);
                } else {
                    builder.ins().jump(frame.end_block, &[]);
                }
                frame.end_reachable = true;
                let else_b = frame.else_block.take().expect("else block");
                builder.switch_to_block(else_b);
                builder.seal_block(else_b);
                stack.truncate(frame.stack_height);
            }
            ClifOp::End => {
                let mut frame = ctrls.pop().expect("end without block");
                if frame.result_ty.is_some() {
                    let v = stack.pop().expect("block result");
                    builder.ins().jump(frame.end_block, &[BlockArg::Value(v)]);
                } else {
                    builder.ins().jump(frame.end_block, &[]);
                }
                frame.end_reachable = true;
                if frame.kind == CtrlKind::If
                    && !frame.has_else
                    && let Some(else_b) = frame.else_block
                {
                    builder.switch_to_block(else_b);
                    builder.seal_block(else_b);
                    builder.ins().jump(frame.end_block, &[]);
                }
                if frame.kind == CtrlKind::Loop {
                    builder.seal_block(frame.header_block);
                }
                builder.seal_block(frame.end_block);
                builder.switch_to_block(frame.end_block);
                stack.truncate(frame.stack_height);
                if frame.result_ty.is_some() {
                    stack.push(builder.block_params(frame.end_block)[0]);
                }
            }
            ClifOp::Br(depth) => {
                let idx = ctrls.len() - 1 - (*depth as usize);
                let (target_b, takes_val) = if ctrls[idx].kind == CtrlKind::Loop {
                    (ctrls[idx].header_block, false)
                } else {
                    ctrls[idx].end_reachable = true;
                    (ctrls[idx].end_block, ctrls[idx].result_ty.is_some())
                };
                if takes_val {
                    let v = stack.pop().expect("br value");
                    builder.ins().jump(target_b, &[BlockArg::Value(v)]);
                } else {
                    builder.ins().jump(target_b, &[]);
                }
                unreachable = true;
            }
            ClifOp::BrIf(depth) => {
                let cond = stack.pop().expect("br_if cond");
                let idx = ctrls.len() - 1 - (*depth as usize);
                let (target_b, takes_val) = if ctrls[idx].kind == CtrlKind::Loop {
                    (ctrls[idx].header_block, false)
                } else {
                    ctrls[idx].end_reachable = true;
                    (ctrls[idx].end_block, ctrls[idx].result_ty.is_some())
                };
                let cont_b = builder.create_block();
                if takes_val {
                    let v = *stack.last().expect("br_if value");
                    builder
                        .ins()
                        .brif(cond, target_b, &[BlockArg::Value(v)], cont_b, &[]);
                } else {
                    builder.ins().brif(cond, target_b, &[], cont_b, &[]);
                }
                builder.switch_to_block(cont_b);
                builder.seal_block(cont_b);
            }
            ClifOp::BrTable(targets, default) => {
                let idx_val = stack.pop().expect("br_table index");
                let resolve = |d: u32, ctrls: &mut [CtrlFrame]| -> Block {
                    let ti = ctrls.len() - 1 - (d as usize);
                    if ctrls[ti].kind == CtrlKind::Loop {
                        ctrls[ti].header_block
                    } else {
                        ctrls[ti].end_reachable = true;
                        ctrls[ti].end_block
                    }
                };
                let def_b = resolve(*default, &mut ctrls);
                let def_call = builder.func.dfg.block_call(def_b, &[]);
                let jt_calls: Vec<BlockCall> = targets
                    .iter()
                    .map(|&d| {
                        let tb = resolve(d, &mut ctrls);
                        builder.func.dfg.block_call(tb, &[])
                    })
                    .collect();
                let jt = builder.create_jump_table(JumpTableData::new(def_call, &jt_calls));
                builder.ins().br_table(idx_val, jt);
                unreachable = true;
            }
            ClifOp::Return => {
                if func_ret_ty.is_some() {
                    let v = stack.pop().expect("return value");
                    builder.ins().return_(&[v]);
                } else {
                    builder.ins().return_(&[]);
                }
                unreachable = true;
            }
            ClifOp::CallImport(imp_idx) => {
                let ii = *imp_idx as usize;
                let (rt_fn, type_idx) = module.imports[ii];
                let param_cnt = module.types[type_idx as usize].params.len();
                let split = stack.len() - param_cnt;
                let args: Vec<Value> = stack.drain(split..).collect();
                let gv = if let Some(g) = import_gvs[ii] {
                    g
                } else {
                    let uref = builder
                        .func
                        .declare_imported_user_function(UserExternalName::new(1, rt_fn as u32));
                    let g = builder.func.create_global_value(GlobalValueData::Symbol {
                        name: ExternalName::User(uref),
                        offset: 0.into(),
                        colocated: false,
                        tls: false,
                    });
                    import_gvs[ii] = Some(g);
                    g
                };
                let fn_ptr = builder.ins().symbol_value(I64, gv);
                let call = builder
                    .ins()
                    .call_indirect(sig_refs[type_idx as usize], fn_ptr, &args);
                stack.extend_from_slice(builder.inst_results(call));
            }
            ClifOp::CallDefined(def_idx) => {
                let def_i = *def_idx as usize;
                let type_idx = module.funcs[def_i].type_idx as usize;
                let param_cnt = module.types[type_idx].params.len();
                let split = stack.len() - param_cnt;
                let args: Vec<Value> = stack.drain(split..).collect();
                let call = if let Some(&table_slot) = slot_overrides.get(def_idx) {
                    let rt_ptr = builder.use_var(vars[0]);
                    let table_ptr = builder.ins().load(
                        I64,
                        flags,
                        rt_ptr,
                        crate::gc::RT_OFF_FUNC_TABLE_PTR as i32,
                    );
                    let entry_addr = builder
                        .ins()
                        .iadd_imm_u(table_ptr, i64::from(table_slot) * 8);
                    let fn_ptr = builder.ins().load(I64, flags, entry_addr, 0);
                    builder
                        .ins()
                        .call_indirect(sig_refs[type_idx], fn_ptr, &args)
                } else {
                    let fref = if let Some(fr) = defined_func_refs[def_i] {
                        fr
                    } else {
                        let uref = builder
                            .func
                            .declare_imported_user_function(UserExternalName::new(0, *def_idx));
                        let fr = builder.func.import_function(ExtFuncData {
                            name: ExternalName::User(uref),
                            signature: sig_refs[type_idx],
                            colocated: true,
                            patchable: false,
                        });
                        defined_func_refs[def_i] = Some(fr);
                        fr
                    };
                    builder.ins().call(fref, &args)
                };
                stack.extend_from_slice(builder.inst_results(call));
            }
            ClifOp::CallIndirect(type_idx) => {
                let slot_i32 = stack.pop().expect("call_indirect slot");
                let ti = *type_idx as usize;
                let param_cnt = module.types[ti].params.len();
                let split = stack.len() - param_cnt;
                let args: Vec<Value> = stack.drain(split..).collect();
                let rt_ptr = builder.use_var(vars[0]);
                let table_ptr =
                    builder
                        .ins()
                        .load(I64, flags, rt_ptr, crate::gc::RT_OFF_FUNC_TABLE_PTR as i32);
                let slot_u64 = builder.ins().uextend(I64, slot_i32);
                let byte_off = builder.ins().ishl_imm_u(slot_u64, 3);
                let entry_addr = builder.ins().iadd(table_ptr, byte_off);
                let fn_ptr = builder.ins().load(I64, flags, entry_addr, 0);
                let call = builder.ins().call_indirect(sig_refs[ti], fn_ptr, &args);
                stack.extend_from_slice(builder.inst_results(call));
            }
            ClifOp::Drop => {
                stack.pop().expect("drop");
            }
            ClifOp::Select => {
                let cond = stack.pop().expect("select cond");
                let val_false = stack.pop().expect("select false");
                let val_true = stack.pop().expect("select true");
                let r = builder.ins().select(cond, val_true, val_false);
                stack.push(r);
            }
            ClifOp::LocalGet(idx) => {
                let v = builder.use_var(vars[*idx as usize]);
                stack.push(v);
            }
            ClifOp::LocalSet(idx) => {
                let v = stack.pop().expect("local_set");
                builder.def_var(vars[*idx as usize], v);
            }
            ClifOp::LocalTee(idx) => {
                let v = *stack.last().expect("local_tee");
                builder.def_var(vars[*idx as usize], v);
            }
            ClifOp::I32Load(off) => {
                emit_load(&mut builder, &mut stack, flags, *off, |b, f, a, o| {
                    b.ins().load(I32, f, a, o)
                })
            }
            ClifOp::I32Load8S(off) => {
                emit_load(&mut builder, &mut stack, flags, *off, |b, f, a, o| {
                    b.ins().sload8(I32, f, a, o)
                })
            }
            ClifOp::I32Load8U(off) => {
                emit_load(&mut builder, &mut stack, flags, *off, |b, f, a, o| {
                    b.ins().uload8(I32, f, a, o)
                })
            }
            ClifOp::I32Load16S(off) => {
                emit_load(&mut builder, &mut stack, flags, *off, |b, f, a, o| {
                    b.ins().sload16(I32, f, a, o)
                })
            }
            ClifOp::I32Load16U(off) => {
                emit_load(&mut builder, &mut stack, flags, *off, |b, f, a, o| {
                    b.ins().uload16(I32, f, a, o)
                })
            }
            ClifOp::I64Load(off) => {
                emit_load(&mut builder, &mut stack, flags, *off, |b, f, a, o| {
                    b.ins().load(I64, f, a, o)
                })
            }
            ClifOp::F32Load(off) => {
                emit_load(&mut builder, &mut stack, flags, *off, |b, f, a, o| {
                    b.ins().load(F32, f, a, o)
                })
            }
            ClifOp::F64Load(off) => {
                emit_load(&mut builder, &mut stack, flags, *off, |b, f, a, o| {
                    b.ins().load(F64, f, a, o)
                })
            }
            ClifOp::I32Store(off)
            | ClifOp::I64Store(off)
            | ClifOp::F32Store(off)
            | ClifOp::F64Store(off) => {
                emit_store(&mut builder, &mut stack, flags, *off, |b, f, v, a, o| {
                    b.ins().store(f, v, a, o);
                })
            }
            ClifOp::I32Store8(off) => {
                emit_store(&mut builder, &mut stack, flags, *off, |b, f, v, a, o| {
                    b.ins().istore8(f, v, a, o);
                })
            }
            ClifOp::I32Store16(off) => {
                emit_store(&mut builder, &mut stack, flags, *off, |b, f, v, a, o| {
                    b.ins().istore16(f, v, a, o);
                })
            }
            ClifOp::I32Const(v) => {
                let r = builder.ins().iconst(I32, i64::from(*v));
                stack.push(r);
            }
            ClifOp::I64Const(v) => {
                let r = builder.ins().iconst(I64, *v);
                stack.push(r);
            }
            ClifOp::F64Const(bits) => {
                let r = builder.ins().f64const(Ieee64::with_bits(*bits));
                stack.push(r);
            }
            ClifOp::I32Eqz => {
                let a = stack.pop().expect("i32.eqz");
                let c = builder.ins().icmp_imm_s(IntCC::Equal, a, 0);
                let r = builder.ins().uextend(I32, c);
                stack.push(r);
            }
            ClifOp::I32Eq => emit_icmp(&mut builder, &mut stack, IntCC::Equal),
            ClifOp::I32Ne => emit_icmp(&mut builder, &mut stack, IntCC::NotEqual),
            ClifOp::I32LtU => emit_icmp(&mut builder, &mut stack, IntCC::UnsignedLessThan),
            ClifOp::I32GtU => emit_icmp(&mut builder, &mut stack, IntCC::UnsignedGreaterThan),
            ClifOp::I32LeU => emit_icmp(&mut builder, &mut stack, IntCC::UnsignedLessThanOrEqual),
            ClifOp::I32GeU => {
                emit_icmp(&mut builder, &mut stack, IntCC::UnsignedGreaterThanOrEqual)
            }
            ClifOp::I32Clz => {
                let a = stack.pop().expect("i32.clz");
                let r = builder.ins().clz(a);
                stack.push(r);
            }
            ClifOp::I32Add | ClifOp::I64Add => {
                let (a, b) = pop2(&mut stack);
                let r = builder.ins().iadd(a, b);
                stack.push(r);
            }
            ClifOp::I32Sub | ClifOp::I64Sub => {
                let (a, b) = pop2(&mut stack);
                let r = builder.ins().isub(a, b);
                stack.push(r);
            }
            ClifOp::I32Mul | ClifOp::I64Mul => {
                let (a, b) = pop2(&mut stack);
                let r = builder.ins().imul(a, b);
                stack.push(r);
            }
            ClifOp::I32DivU => {
                let (a, b) = pop2(&mut stack);
                let r = builder.ins().udiv(a, b);
                stack.push(r);
            }
            ClifOp::I64RemS => {
                let (a, b) = pop2(&mut stack);
                let r = builder.ins().srem(a, b);
                stack.push(r);
            }
            ClifOp::I32And | ClifOp::I64And => {
                let (a, b) = pop2(&mut stack);
                let r = builder.ins().band(a, b);
                stack.push(r);
            }
            ClifOp::I32Or | ClifOp::I64Or => {
                let (a, b) = pop2(&mut stack);
                let r = builder.ins().bor(a, b);
                stack.push(r);
            }
            ClifOp::I32Xor => {
                let (a, b) = pop2(&mut stack);
                let r = builder.ins().bxor(a, b);
                stack.push(r);
            }
            ClifOp::I32Shl | ClifOp::I64Shl => {
                let (a, b) = pop2(&mut stack);
                let r = builder.ins().ishl(a, b);
                stack.push(r);
            }
            ClifOp::I32ShrS => {
                let (a, b) = pop2(&mut stack);
                let r = builder.ins().sshr(a, b);
                stack.push(r);
            }
            ClifOp::I32ShrU | ClifOp::I64ShrU => {
                let (a, b) = pop2(&mut stack);
                let r = builder.ins().ushr(a, b);
                stack.push(r);
            }
            ClifOp::I64Eq => emit_icmp(&mut builder, &mut stack, IntCC::Equal),
            ClifOp::I64Ne => emit_icmp(&mut builder, &mut stack, IntCC::NotEqual),
            ClifOp::I64LtS => emit_icmp(&mut builder, &mut stack, IntCC::SignedLessThan),
            ClifOp::I64LtU => emit_icmp(&mut builder, &mut stack, IntCC::UnsignedLessThan),
            ClifOp::I64GtS => emit_icmp(&mut builder, &mut stack, IntCC::SignedGreaterThan),
            ClifOp::I64GtU => emit_icmp(&mut builder, &mut stack, IntCC::UnsignedGreaterThan),
            ClifOp::I64LeS => emit_icmp(&mut builder, &mut stack, IntCC::SignedLessThanOrEqual),
            ClifOp::I64LeU => emit_icmp(&mut builder, &mut stack, IntCC::UnsignedLessThanOrEqual),
            ClifOp::I64GeS => emit_icmp(&mut builder, &mut stack, IntCC::SignedGreaterThanOrEqual),
            ClifOp::I64GeU => {
                emit_icmp(&mut builder, &mut stack, IntCC::UnsignedGreaterThanOrEqual)
            }
            ClifOp::F64Eq => emit_fcmp(&mut builder, &mut stack, FloatCC::Equal),
            ClifOp::F64Ne => emit_fcmp(&mut builder, &mut stack, FloatCC::NotEqual),
            ClifOp::F64Lt => emit_fcmp(&mut builder, &mut stack, FloatCC::LessThan),
            ClifOp::F64Gt => emit_fcmp(&mut builder, &mut stack, FloatCC::GreaterThan),
            ClifOp::F64Le => emit_fcmp(&mut builder, &mut stack, FloatCC::LessThanOrEqual),
            ClifOp::F64Ge => emit_fcmp(&mut builder, &mut stack, FloatCC::GreaterThanOrEqual),
            ClifOp::F64Abs => {
                let a = stack.pop().expect("f64.abs");
                let r = builder.ins().fabs(a);
                stack.push(r);
            }
            ClifOp::F64Neg => {
                let a = stack.pop().expect("f64.neg");
                let r = builder.ins().fneg(a);
                stack.push(r);
            }
            ClifOp::F64Ceil => {
                let a = stack.pop().expect("f64.ceil");
                let r = builder.ins().ceil(a);
                stack.push(r);
            }
            ClifOp::F64Floor => {
                let a = stack.pop().expect("f64.floor");
                let r = builder.ins().floor(a);
                stack.push(r);
            }
            ClifOp::F64Trunc => {
                let a = stack.pop().expect("f64.trunc");
                let r = builder.ins().trunc(a);
                stack.push(r);
            }
            ClifOp::F64Sqrt => {
                let a = stack.pop().expect("f64.sqrt");
                let r = builder.ins().sqrt(a);
                stack.push(r);
            }
            ClifOp::F64Add => {
                let (a, b) = pop2(&mut stack);
                let r = builder.ins().fadd(a, b);
                stack.push(r);
            }
            ClifOp::F64Sub => {
                let (a, b) = pop2(&mut stack);
                let r = builder.ins().fsub(a, b);
                stack.push(r);
            }
            ClifOp::F64Mul => {
                let (a, b) = pop2(&mut stack);
                let r = builder.ins().fmul(a, b);
                stack.push(r);
            }
            ClifOp::F64Div => {
                let (a, b) = pop2(&mut stack);
                let r = builder.ins().fdiv(a, b);
                stack.push(r);
            }
            ClifOp::F64Min => {
                let (a, b) = pop2(&mut stack);
                let r = builder.ins().fmin(a, b);
                stack.push(r);
            }
            ClifOp::F64Max => {
                let (a, b) = pop2(&mut stack);
                let r = builder.ins().fmax(a, b);
                stack.push(r);
            }
            ClifOp::I32WrapI64 => {
                let a = stack.pop().expect("i32.wrap_i64");
                let r = builder.ins().ireduce(I32, a);
                stack.push(r);
            }
            ClifOp::I64ExtendI32S => {
                let a = stack.pop().expect("i64.extend_i32_s");
                let r = builder.ins().sextend(I64, a);
                stack.push(r);
            }
            ClifOp::I64ExtendI32U => {
                let a = stack.pop().expect("i64.extend_i32_u");
                let r = builder.ins().uextend(I64, a);
                stack.push(r);
            }
            ClifOp::F64ConvertI64S => {
                let a = stack.pop().expect("f64.convert_i64_s");
                let r = builder.ins().fcvt_from_sint(F64, a);
                stack.push(r);
            }
            ClifOp::I64TruncF64S => {
                let a = stack.pop().expect("i64.trunc_f64_s");
                let r = builder.ins().fcvt_to_sint_sat(I64, a);
                stack.push(r);
            }
            ClifOp::F32DemoteF64 => {
                let a = stack.pop().expect("f32.demote_f64");
                let r = builder.ins().fdemote(F32, a);
                stack.push(r);
            }
            ClifOp::F64PromoteF32 => {
                let a = stack.pop().expect("f64.promote_f32");
                let r = builder.ins().fpromote(F64, a);
                stack.push(r);
            }
            ClifOp::I64ReinterpretF64 => {
                let a = stack.pop().expect("i64.reinterpret_f64");
                let r = builder.ins().bitcast(I64, flags, a);
                stack.push(r);
            }
            ClifOp::F64ReinterpretI64 => {
                let a = stack.pop().expect("f64.reinterpret_i64");
                let r = builder.ins().bitcast(F64, flags, a);
                stack.push(r);
            }
        }
    }

    let root_frame = ctrls.pop().expect("func root frame");
    if !unreachable {
        if func_ret_ty.is_some() {
            let v = stack.pop().expect("func return value");
            builder.ins().return_(&[v]);
        } else {
            builder.ins().return_(&[]);
        }
    }
    builder.seal_block(root_frame.end_block);
    if root_frame.end_reachable {
        builder.switch_to_block(root_frame.end_block);
        if func_ret_ty.is_some() {
            let v = builder.block_params(root_frame.end_block)[0];
            builder.ins().return_(&[v]);
        } else {
            builder.ins().return_(&[]);
        }
    }
    builder.finalize(frontend_config);
    Ok(())
}

#[inline]
fn pop2(stack: &mut Vec<Value>) -> (Value, Value) {
    let b = stack.pop().expect("rhs");
    let a = stack.pop().expect("lhs");
    (a, b)
}

#[inline]
fn emit_icmp(builder: &mut FunctionBuilder<'_>, stack: &mut Vec<Value>, cc: IntCC) {
    let (a, b) = pop2(stack);
    let c = builder.ins().icmp(cc, a, b);
    let r = builder.ins().uextend(I32, c);
    stack.push(r);
}

#[inline]
fn emit_fcmp(builder: &mut FunctionBuilder<'_>, stack: &mut Vec<Value>, cc: FloatCC) {
    let (a, b) = pop2(stack);
    let c = builder.ins().fcmp(cc, a, b);
    let r = builder.ins().uextend(I32, c);
    stack.push(r);
}

#[inline]
fn emit_load(
    builder: &mut FunctionBuilder<'_>,
    stack: &mut Vec<Value>,
    flags: MemFlagsData,
    offset: u32,
    f: impl FnOnce(&mut FunctionBuilder<'_>, MemFlagsData, Value, i32) -> Value,
) {
    let addr = stack.pop().expect("load addr");
    let r = if offset <= i32::MAX as u32 {
        f(builder, flags, addr, offset as i32)
    } else {
        let a = builder.ins().iadd_imm_u(addr, i64::from(offset));
        f(builder, flags, a, 0)
    };
    stack.push(r);
}

#[inline]
fn emit_store(
    builder: &mut FunctionBuilder<'_>,
    stack: &mut Vec<Value>,
    flags: MemFlagsData,
    offset: u32,
    f: impl FnOnce(&mut FunctionBuilder<'_>, MemFlagsData, Value, Value, i32),
) {
    let val = stack.pop().expect("store val");
    let addr = stack.pop().expect("store addr");
    if offset <= i32::MAX as u32 {
        f(builder, flags, val, addr, offset as i32);
    } else {
        let a = builder.ins().iadd_imm_u(addr, i64::from(offset));
        f(builder, flags, val, a, 0);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn snat_cache_deserializer_rejects_corrupt_counts_alignment_and_overlap() {
        // 1. Huge `n_exports` on a truncated buffer must return None (no OOM).
        let mut huge_exports = Vec::new();
        huge_exports.extend_from_slice(CACHE_ARTIFACT_MAGIC);
        huge_exports.extend_from_slice(&CACHE_ARTIFACT_VERSION.to_le_bytes());
        huge_exports.extend_from_slice(&u32::MAX.to_le_bytes());
        huge_exports.extend_from_slice(&[0u8; 16]);
        assert!(deserialize_cached_native(&huge_exports, 1).is_none());

        // 2. Huge `n_got` on a truncated buffer must return None (no OOM).
        let mut huge_got = Vec::new();
        huge_got.extend_from_slice(CACHE_ARTIFACT_MAGIC);
        huge_got.extend_from_slice(&CACHE_ARTIFACT_VERSION.to_le_bytes());
        huge_got.extend_from_slice(&1u32.to_le_bytes()); // n_exports = 1
        huge_got.extend_from_slice(&0u32.to_le_bytes()); // export[0] = 0
        huge_got.extend_from_slice(&8u32.to_le_bytes()); // got_base = 8
        huge_got.extend_from_slice(&u32::MAX.to_le_bytes()); // n_got = MAX
        huge_got.extend_from_slice(&[0u8; 16]);
        assert!(deserialize_cached_native(&huge_got, 1).is_none());

        // 3. Misaligned `got_base` must be rejected.
        let mut misaligned_got = serialize_cached_native(&[CodeOffset(0)], 5, &[0], &[0xC3; 16]);
        assert!(deserialize_cached_native(&misaligned_got, 1).is_none());

        // 4. `export_offset >= got_base` (entry overlapping GOT) must be rejected.
        misaligned_got = serialize_cached_native(&[CodeOffset(8)], 8, &[0], &[0xC3; 16]);
        assert!(deserialize_cached_native(&misaligned_got, 1).is_none());

        // 5. Mismatched `expected_exports` must be rejected.
        let valid = serialize_cached_native(&[CodeOffset(0)], 8, &[0], &[0xC3; 16]);
        assert!(deserialize_cached_native(&valid, 2).is_none());
        assert!(deserialize_cached_native(&valid, 1).is_some());
    }

    #[test]
    fn tier1_code_cache_skips_tiny_modules_and_caches_large_modules_separately() {
        use crate::clif_ir::ClifFunc;
        use crate::wasm_emit::{FuncSig, WasmType};
        use std::sync::Mutex;

        #[derive(Default)]
        struct MemCache {
            entries: Mutex<crate::fxhash::FxHashMap<[u8; 32], Vec<u8>>>,
            loads: Mutex<usize>,
            stores: Mutex<usize>,
        }
        impl CodeCache for MemCache {
            fn hash_wasm(&self, bytes: &[u8]) -> [u8; 32] {
                let mut h = [0u8; 32];
                for (i, &b) in bytes.iter().enumerate() {
                    let slot = i & 31;
                    h[slot] = h[slot].wrapping_mul(31).wrapping_add(b);
                }
                h
            }
            fn load(&self, key: &CodeCacheKey) -> Option<Vec<u8>> {
                *self.loads.lock().unwrap() += 1;
                self.entries.lock().unwrap().get(&key.wasm_hash).cloned()
            }
            fn store(&self, key: &CodeCacheKey, bytes: &[u8]) {
                *self.stores.lock().unwrap() += 1;
                self.entries
                    .lock()
                    .unwrap()
                    .insert(key.wasm_hash, bytes.to_vec());
            }
        }

        let make_mod = |n_nops: usize| -> ClifModule {
            let mut ops = vec![ClifOp::I32Const(1)];
            for _ in 0..n_nops {
                ops.push(ClifOp::I32Const(0));
                ops.push(ClifOp::I32Add);
            }
            ClifModule {
                types: vec![FuncSig {
                    params: vec![],
                    results: vec![WasmType::I32],
                }],
                imports: vec![],
                funcs: vec![ClifFunc {
                    export_name: "f0".to_owned(),
                    type_idx: 0,
                    locals: vec![],
                    ops,
                }],
            }
        };

        let cache = MemCache::default();
        // Tiny Tier-1 module (< 1024 ops) must bypass disk cache completely.
        let tiny = make_mod(4);
        compile_clif_module_cached(&tiny, false, Some(&cache)).expect("tiny T1");
        assert_eq!(*cache.loads.lock().unwrap(), 0);
        assert_eq!(*cache.stores.lock().unwrap(), 0);

        // Large Tier-1 module (>= 1024 ops) populates cache on first compile and hits on second.
        let large = make_mod(600);
        compile_clif_module_cached(&large, false, Some(&cache)).expect("large T1 miss");
        assert_eq!(*cache.stores.lock().unwrap(), 1);
        compile_clif_module_cached(&large, false, Some(&cache)).expect("large T1 hit");
        assert_eq!(*cache.stores.lock().unwrap(), 1);
        assert_eq!(*cache.loads.lock().unwrap(), 2);

        // Tier-2 (`opt_speed = true`) uses a distinct fingerprint key from Tier-1.
        compile_clif_module_cached(&large, true, Some(&cache)).expect("large T2 miss");
        assert_eq!(*cache.stores.lock().unwrap(), 2);
    }
}
