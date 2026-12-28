//! Optimizing WebAssembly to 100% PIC x86-64-v3 compiler backend powered by
//! Cranelift (`opt_level = speed`, `x86-64-v3`, `CallConv::Tail`).
//!
//! Used for build-time AOT compilation (`shoken::aot::emit_builtin`) and
//! Tier-2 optimizing JIT compilation while interoperating seamlessly with the
//! fast baseline T1 emitter and `enter_jit`.

mod bg;
mod mem_bulk;
mod opt;
mod stubs;
mod thunks;
mod translate;

pub(crate) use self::bg::{run_on_compiler_stack, submit_bg_compile_prioritized};

use std::collections::HashMap;
use std::sync::Arc;

use cranelift_codegen::binemit::Reloc;
use cranelift_codegen::control::ControlPlane;
use cranelift_codegen::ir::ExternalName;
use cranelift_codegen::isa::{self, OwnedTargetIsa};
use cranelift_codegen::settings::{self, Configurable};
use cranelift_codegen::{Context, FinalizedRelocTarget};
use cranelift_frontend::FunctionBuilderContext;

use crate::binary::{BlockType, CompositeType, Instr, ValType};
use crate::cache::{
    CodeCache, CodeCacheKey, decode_and_verify_shared_pic_memfd, decode_cached_pic,
    encode_cached_pic,
};
use crate::compile::{
    CompileConfig, CompileError, CompiledBacking, CompiledModule, DynamicCompiledData,
    PicCompilation,
};
use crate::memory::{CodeArena, CodeOffset};
use crate::trap::TrapSite;
use crate::validate::ValidatedModule;

use self::opt::ModuleOptInfo;
use self::stubs::{
    build_general_t1_bridge_ir, build_import_stub_ir, build_local_osr_callee_stub_ir,
    build_osr_bridge_ir,
};
use self::thunks::{
    emit_clif_import_stub, emit_clif_to_t1_tramp, emit_epoch_tramp_clif, emit_fuel_tramp_clif,
    emit_t1_import_stub_bytes, emit_t1_to_clif_fast_thunk, emit_t1_to_clif_general_thunk,
    uses_fast_t1_to_clif_thunk,
};
use self::translate::{
    NS_CLIF_TO_T1, NS_EPOCH_TRAMP, NS_FUEL_TRAMP, NS_OSR_ENTRY, NS_WASM_FUNC, map_clif_trap,
    translate_function, translate_function_osr,
};

#[inline]
fn val_type_supported(ty: ValType) -> bool {
    matches!(
        ty,
        ValType::I32 | ValType::I64 | ValType::F32 | ValType::F64
    )
}

#[inline]
fn instr_supported(instr: &Instr) -> bool {
    match instr {
        Instr::TryTable { .. }
        | Instr::Throw(_)
        | Instr::ThrowRef
        | Instr::CallRef(_)
        | Instr::ReturnCallRef(_)
        | Instr::RefNull(_)
        | Instr::RefIsNull
        | Instr::RefFunc(_)
        | Instr::RefEq
        | Instr::RefAsNonNull
        | Instr::BrOnNull(_)
        | Instr::BrOnNonNull(_)
        | Instr::TableGet(_)
        | Instr::TableSet(_)
        | Instr::TableSize(_)
        | Instr::TableGrow(_)
        | Instr::TableFill(_)
        | Instr::TableCopy { .. }
        | Instr::TableInit { .. }
        | Instr::ElemDrop(_)
        | Instr::Simd(_)
        | Instr::Gc(_) => false,
        Instr::Block(bt) | Instr::Loop(bt) | Instr::If(bt) => {
            !matches!(bt, BlockType::Val(vt) if !val_type_supported(*vt))
        }
        Instr::Select(opt_ty) => opt_ty.is_none_or(val_type_supported),
        _ => true,
    }
}

/// Returns `true` when `validated` uses only WebAssembly features supported by
/// the Cranelift optimizing backend (Core 1.0 + sign-ext + bulk-memory +
/// nontrapping-fptoint + multi-value + tail-call, 32-bit memories/tables).
///
/// Modules using WasmGC, Exception Handling, SIMD128, Memory64/Table64, or
/// reference/table opcodes return `false` and fall back cleanly to baseline T1.
pub(crate) fn can_compile_with_cranelift(validated: &ValidatedModule) -> bool {
    let m = validated.module();
    if !validated.tags().is_empty() {
        return false;
    }
    if validated.memories().iter().any(|mt| mt.limits.is_64) {
        return false;
    }
    if validated.tables().iter().any(|tt| tt.limits.is_64) {
        return false;
    }
    for sub in &m.types {
        match &sub.composite {
            CompositeType::Func(ft) => {
                if !ft.params.iter().all(|&t| val_type_supported(t))
                    || !ft.results.iter().all(|&t| val_type_supported(t))
                {
                    return false;
                }
            }
            CompositeType::Struct(_) | CompositeType::Array(_) => return false,
        }
    }
    for g in validated.globals() {
        if !val_type_supported(g.val_type) {
            return false;
        }
    }
    for body in &m.codes {
        if !body.locals.iter().all(|&t| val_type_supported(t)) {
            return false;
        }
        if !body.body.iter().all(instr_supported) {
            return false;
        }
    }
    true
}

/// Functions above this WASM instruction count use Cranelift `opt_level=none`
/// (still full SSA + x86-64-v3 selection + regalloc2, 100% PIC) to avoid
/// multi-second super-linear e-graph compilation on giant unrolled kernels
/// (e.g. 600K+ instruction Keccak / BLAKE2b functions) starving worker threads.
const LARGE_FUNC_FAST_OPT_INSTRS: usize = 32_768;

fn build_x86_64_v3_isa(opt_level: &str) -> Result<OwnedTargetIsa, CompileError> {
    let mut flag_builder = settings::builder();
    for (k, v) in [
        ("opt_level", opt_level),
        ("is_pic", "true"),
        ("preserve_frame_pointers", "true"),
        ("enable_probestack", "false"),
        ("machine_code_cfg_info", "false"),
        (
            "enable_verifier",
            if cfg!(debug_assertions) {
                "true"
            } else {
                "false"
            },
        ),
    ] {
        flag_builder
            .set(k, v)
            .map_err(|_| CompileError::LimitExceeded("cranelift flag setup"))?;
    }
    let flags = settings::Flags::new(flag_builder);
    let mut isa_builder = isa::lookup_by_name("x86_64-unknown-linux-gnu")
        .map_err(|_| CompileError::LimitExceeded("cranelift x86_64 target"))?;
    // Enable the full x86-64-v3 baseline ISA guaranteed on our Linux 6.6+ host.
    isa_builder
        .enable("x86-64-v3")
        .map_err(|_| CompileError::LimitExceeded("cranelift x86-64-v3 preset"))?;
    isa_builder
        .finish(flags)
        .map_err(|_| CompileError::LimitExceeded("cranelift isa finish"))
}

/// Returns the process-wide cached x86-64-v3 Cranelift ISA configured for
/// 100% PIC `opt_level=speed` emission with preserved frame pointers and no
/// `probestack` (`SIGILL`/`SIGFPE` traps recover via sorted `TrapSite` tables).
pub(crate) fn cached_isa() -> Result<&'static dyn isa::TargetIsa, CompileError> {
    static ISA: std::sync::OnceLock<OwnedTargetIsa> = std::sync::OnceLock::new();
    if let Some(isa) = ISA.get() {
        return Ok(isa.as_ref());
    }
    let built = build_x86_64_v3_isa("speed")?;
    Ok(ISA.get_or_init(|| built).as_ref())
}

/// Returns the process-wide cached x86-64-v3 Cranelift ISA configured for
/// 100% PIC `opt_level=none` emission for monolithic functions above
/// [`LARGE_FUNC_FAST_OPT_INSTRS`].
pub(crate) fn cached_fast_isa() -> Result<&'static dyn isa::TargetIsa, CompileError> {
    static FAST_ISA: std::sync::OnceLock<OwnedTargetIsa> = std::sync::OnceLock::new();
    if let Some(isa) = FAST_ISA.get() {
        return Ok(isa.as_ref());
    }
    let built = build_x86_64_v3_isa("none")?;
    Ok(FAST_ISA.get_or_init(|| built).as_ref())
}

enum RelocTargetId {
    WasmFunc(u32),
    FuelTramp,
    EpochTramp,
    ClifToT1,
    OsrEntry,
    DirectOffset(usize),
}

struct PendingReloc {
    site_off: usize,
    addend: i64,
    target: RelocTargetId,
}

#[inline]
fn align_code(code: &mut Vec<u8>, align: usize) {
    let rem = code.len() % align;
    if rem != 0 {
        code.resize(code.len() + (align - rem), 0xcc);
    }
}

struct PicBuilder<'a> {
    code: Vec<u8>,
    traps: Vec<TrapSite>,
    relocs: Vec<PendingReloc>,
    ctx: Context,
    ctrl_plane: ControlPlane,
    isa: &'a dyn isa::TargetIsa,
    max_code_bytes: usize,
}

impl<'a> PicBuilder<'a> {
    fn new(isa: &'a dyn isa::TargetIsa, capacity: usize, max_code_bytes: usize) -> Self {
        Self {
            code: Vec::with_capacity(capacity),
            traps: Vec::new(),
            relocs: Vec::new(),
            ctx: Context::new(),
            ctrl_plane: ControlPlane::default(),
            isa,
            max_code_bytes: max_code_bytes.min(i32::MAX as usize),
        }
    }

    fn emit_raw(&mut self, bytes: &[u8]) -> Result<usize, CompileError> {
        align_code(&mut self.code, 16);
        let base_off = self.code.len();
        if base_off + bytes.len() > self.max_code_bytes {
            return Err(CompileError::LimitExceeded("emitted code size"));
        }
        self.code.extend_from_slice(bytes);
        Ok(base_off)
    }

    fn emit_clif_func(&mut self) -> Result<usize, CompileError> {
        self.emit_clif_func_with_isa(self.isa)
    }

    fn emit_clif_func_with_isa(&mut self, isa: &dyn isa::TargetIsa) -> Result<usize, CompileError> {
        align_code(&mut self.code, 16);
        let base_off = self.code.len();
        let _ = self
            .ctx
            .compile(isa, &mut self.ctrl_plane)
            .map_err(|_| CompileError::LimitExceeded("cranelift function compilation failed"))?;
        let compiled = self
            .ctx
            .compiled_code()
            .expect("compiled_code populated after compile");
        let bytes = compiled.code_buffer();
        if base_off + bytes.len() > self.max_code_bytes {
            return Err(CompileError::LimitExceeded("emitted code size"));
        }
        self.code.extend_from_slice(bytes);

        for t in compiled.buffer.traps() {
            let pc_off = u32::try_from(base_off + (t.offset as usize))
                .map_err(|_| CompileError::LimitExceeded("trap pc offset"))?;
            self.traps
                .push(TrapSite::new(pc_off, map_clif_trap(t.code) as u8));
        }

        for r in compiled.buffer.relocs() {
            if !matches!(r.kind, Reloc::X86CallPCRel4 | Reloc::X86PCRel4) {
                return Err(CompileError::LimitExceeded(
                    "unsupported non-PIC Cranelift relocation",
                ));
            }
            let target = match &r.target {
                FinalizedRelocTarget::ExternalName(ExternalName::User(name_ref)) => {
                    let uname = &self.ctx.func.params.user_named_funcs()[*name_ref];
                    match uname.namespace {
                        NS_WASM_FUNC => RelocTargetId::WasmFunc(uname.index),
                        NS_FUEL_TRAMP => RelocTargetId::FuelTramp,
                        NS_EPOCH_TRAMP => RelocTargetId::EpochTramp,
                        NS_CLIF_TO_T1 => RelocTargetId::ClifToT1,
                        NS_OSR_ENTRY => RelocTargetId::OsrEntry,
                        _ => {
                            return Err(CompileError::LimitExceeded(
                                "unknown Cranelift user reloc namespace",
                            ));
                        }
                    }
                }
                FinalizedRelocTarget::Func(local_off) => {
                    RelocTargetId::DirectOffset(base_off + (*local_off as usize))
                }
                _ => {
                    return Err(CompileError::LimitExceeded(
                        "unexpected external/libcall Cranelift relocation",
                    ));
                }
            };
            self.relocs.push(PendingReloc {
                site_off: base_off + (r.offset as usize),
                addend: r.addend,
                target,
            });
        }
        self.ctx.clear();
        Ok(base_off)
    }
}

/// Compiles `validated` with Cranelift (`opt_level=speed`, x86-64-v3, 100% PIC)
/// into a flat [`PicCompilation`] artifact consumable by both `shoken::aot` and
/// runtime W^X [`CodeArena::publish`].
///
/// Caller must have already verified `can_compile_with_cranelift(validated)`.
pub(crate) fn compile_to_pic_cranelift_unchecked(
    validated: &ValidatedModule,
    config: CompileConfig,
) -> Result<PicCompilation, CompileError> {
    let isa = cached_isa()?;
    let frontend_config = isa.frontend_config();
    let module = validated.module();
    let num_imported = validated.num_imported_funcs();
    let num_local = module.codes.len();
    let total_funcs = num_imported + num_local;

    let mut pb = PicBuilder::new(isa, 4096.max(num_local * 128), config.max_code_bytes);

    // 1. Emit shared per-module PIC trampolines at the start of `code`.
    let fuel_tramp_off = pb.emit_raw(&emit_fuel_tramp_clif())?;
    let epoch_tramp_off = if config.epoch_preemption {
        pb.emit_raw(&emit_epoch_tramp_clif())?
    } else {
        fuel_tramp_off
    };
    let clif_to_t1_off = pb.emit_raw(&emit_clif_to_t1_tramp())?;

    // 2. Compile Cranelift `CallConv::Tail` bodies for all functions:
    //    - `0..num_imported`: Cranelift import dispatchers
    //    - `num_imported..total_funcs`: local WASM function bodies
    let mut clif_body_offsets: Vec<usize> = vec![0; total_funcs];
    let mut fb_ctx = FunctionBuilderContext::new();

    for (import_idx, slot) in clif_body_offsets.iter_mut().enumerate().take(num_imported) {
        let ft = validated.func_type(import_idx as u32);
        if let Some((stub_bytes, patch_rel)) = emit_clif_import_stub(import_idx as u32, ft) {
            let stub_off = pb.emit_raw(&stub_bytes)?;
            pb.relocs.push(PendingReloc {
                site_off: stub_off + patch_rel,
                addend: -4,
                target: RelocTargetId::ClifToT1,
            });
            *slot = stub_off;
        } else {
            pb.ctx.func = build_import_stub_ir(import_idx as u32, ft, &mut fb_ctx, frontend_config);
            *slot = pb.emit_clif_func()?;
        }
    }

    let opt_info = ModuleOptInfo::analyze(validated);
    for (local_idx, code_body) in module.codes.iter().enumerate() {
        let func_idx = num_imported + local_idx;
        let body_instrs = code_body.body.len();
        pb.ctx.func = translate_function(
            validated,
            &opt_info,
            local_idx,
            config.epoch_preemption,
            &mut fb_ctx,
            frontend_config,
        );
        let fn_isa = if body_instrs > LARGE_FUNC_FAST_OPT_INSTRS {
            cached_fast_isa()?
        } else {
            isa
        };
        clif_body_offsets[func_idx] = pb.emit_clif_func_with_isa(fn_isa)?;
    }

    // 3. Emit T1-ABI entry points (`func_offsets`) and `clif_deltas`:
    //    - Imports: standard T1 import stubs (`clif_delta = 0`).
    //    - Locals: fast register-only thunk or Cranelift SystemV bridge + thunk,
    //      with `clif_delta = clif_body_off - thunk_off` (always non-zero).
    let mut func_offsets: Vec<CodeOffset> = Vec::with_capacity(total_funcs);
    let mut clif_deltas: Vec<i32> = Vec::with_capacity(total_funcs);

    for import_idx in 0..num_imported {
        let ft = validated.func_type(import_idx as u32);
        let stub_off = pb.emit_raw(&emit_t1_import_stub_bytes(import_idx as u32, &ft.params))?;
        func_offsets.push(CodeOffset(stub_off));
        clif_deltas.push(0);
    }

    for local_idx in 0..num_local {
        let func_idx = num_imported + local_idx;
        let ft = validated.func_type(func_idx as u32);
        let (thunk_bytes, patch_rel, reloc_target) = if uses_fast_t1_to_clif_thunk(ft) {
            let (bytes, patch) = emit_t1_to_clif_fast_thunk(ft);
            (bytes, patch, RelocTargetId::WasmFunc(func_idx as u32))
        } else {
            pb.ctx.func =
                build_general_t1_bridge_ir(func_idx as u32, ft, &mut fb_ctx, frontend_config);
            let bridge_off = pb.emit_clif_func()?;
            let (bytes, patch) = emit_t1_to_clif_general_thunk(ft);
            (bytes, patch, RelocTargetId::DirectOffset(bridge_off))
        };
        let thunk_off = pb.emit_raw(&thunk_bytes)?;
        pb.relocs.push(PendingReloc {
            site_off: thunk_off + patch_rel,
            addend: -4,
            target: reloc_target,
        });
        let delta = i32::try_from(clif_body_offsets[func_idx] as isize - thunk_off as isize)
            .map_err(|_| CompileError::LimitExceeded("clif_delta out of i32 range"))?;
        debug_assert_ne!(delta, 0);
        func_offsets.push(CodeOffset(thunk_off));
        clif_deltas.push(delta);
    }

    // 4. Patch all intra-module PC-relative call relocations in place.
    for r in pb.relocs {
        let target_off = match r.target {
            RelocTargetId::WasmFunc(idx) => clif_body_offsets[idx as usize],
            RelocTargetId::FuelTramp => fuel_tramp_off,
            RelocTargetId::EpochTramp => epoch_tramp_off,
            RelocTargetId::ClifToT1 => clif_to_t1_off,
            RelocTargetId::OsrEntry => {
                return Err(CompileError::LimitExceeded(
                    "unexpected OSR reloc in whole-module compile",
                ));
            }
            RelocTargetId::DirectOffset(off) => off,
        };
        let disp = (target_off as i64) - (r.site_off as i64) + r.addend;
        let rel32 = i32::try_from(disp)
            .map_err(|_| CompileError::LimitExceeded("PIC rel32 branch displacement overflow"))?;
        pb.code[r.site_off..r.site_off + 4].copy_from_slice(&rel32.to_le_bytes());
    }

    pb.traps.sort_unstable_by_key(|t| t.pc_off);

    Ok(PicCompilation {
        code: pb.code,
        func_offsets,
        clif_deltas,
        traps: pb.traps,
        fuel_in_r13: false,
        epoch_preemption: config.epoch_preemption,
        try_tables: Vec::new(),
        try_spans: Vec::new(),
        catch_clauses: Vec::new(),
        stack_maps: Vec::new(),
        stack_map_offsets: Vec::new(),
        osr_sites: Vec::new(),
    })
}

impl CompiledModule {
    /// Decodes, validates, and compiles raw WebAssembly binary bytes with
    /// Cranelift (`opt_level=speed`, x86-64-v3) when eligible, falling back to
    /// baseline T1 otherwise.
    pub fn from_bytes_optimized_with_config(
        bytes: &[u8],
        config: CompileConfig,
    ) -> Result<Arc<Self>, CompileError> {
        Self::from_bytes_optimized_with_cache(bytes, config, None)
    }

    /// Decodes, validates, and compiles raw WebAssembly binary bytes with
    /// Cranelift (`opt_level=speed`, x86-64-v3), consulting an optional
    /// authenticated [`CodeCache`] fail-open before running Cranelift.
    pub fn from_bytes_optimized_with_cache(
        bytes: &[u8],
        config: CompileConfig,
        cache: Option<&dyn CodeCache>,
    ) -> Result<Arc<Self>, CompileError> {
        let decoded = crate::binary::decode_module_with_config(bytes, config.decode)
            .map_err(CompileError::Decode)?;
        let validated = crate::validate::validate_module_with_config(decoded, config.decode)
            .map_err(CompileError::Validate)?;
        if !can_compile_with_cranelift(&validated) {
            return Self::compile_with_config(validated, config);
        }
        let wasm_hash = cache.map(|c| c.hash_wasm(bytes));
        Self::publish_cranelift_validated_with_cache(validated, config, cache, wasm_hash)
    }

    /// Compiles an already-validated module strictly with Cranelift
    /// (`opt_level=speed`, x86-64-v3), consulting an optional [`CodeCache`]
    /// when `wasm_hash` is provided, and returning `Ok(None)` when ineligible.
    pub(crate) fn compile_cranelift_only_with_cache(
        validated: ValidatedModule,
        config: CompileConfig,
        cache: Option<&dyn CodeCache>,
        wasm_hash: Option<[u8; 32]>,
    ) -> Result<Option<Arc<Self>>, CompileError> {
        if !can_compile_with_cranelift(&validated) {
            return Ok(None);
        }
        Self::publish_cranelift_validated_with_cache(validated, config, cache, wasm_hash).map(Some)
    }

    fn publish_cranelift_validated(
        validated: ValidatedModule,
        config: CompileConfig,
    ) -> Result<Arc<Self>, CompileError> {
        Self::publish_cranelift_validated_with_cache(validated, config, None, None)
    }

    fn publish_cranelift_validated_with_cache(
        validated: ValidatedModule,
        config: CompileConfig,
        cache: Option<&dyn CodeCache>,
        wasm_hash: Option<[u8; 32]>,
    ) -> Result<Arc<Self>, CompileError> {
        let num_imported = validated.num_imported_funcs();
        let total_funcs = num_imported + validated.module().codes.len();
        let cache_key = match (cache, wasm_hash) {
            (Some(_), Some(hash)) => Some(CodeCacheKey::for_cranelift(hash, config)),
            _ => None,
        };
        if let (Some(c), Some(key)) = (cache, cache_key.as_ref())
            && let Some((memfd, meta)) = c.load_shared_memfd(key)
            && let Some(shared) = decode_and_verify_shared_pic_memfd(
                &memfd,
                &meta,
                key,
                total_funcs,
                num_imported,
                config.max_code_bytes,
            )
        {
            return Ok(Self::from_parts(
                shared.arena,
                CompiledBacking::Dynamic(Box::new(DynamicCompiledData {
                    validated,
                    func_offsets: shared.func_offsets,
                    clif_deltas: shared.clif_deltas,
                    traps: shared.traps,
                    fuel_in_r13: shared.fuel_in_r13,
                    epoch_preemption: shared.epoch_preemption,
                    try_tables: Vec::new(),
                    try_spans: Vec::new(),
                    catch_clauses: Vec::new(),
                    stack_maps: Vec::new(),
                    stack_map_offsets: Vec::new(),
                    osr_sites: Vec::new(),
                })),
            ));
        }
        let pic = if let (Some(c), Some(key)) = (cache, cache_key.as_ref())
            && let Some(raw) = c.load(key)
            && let Some(decoded) =
                decode_cached_pic(&raw, key, total_funcs, num_imported, config.max_code_bytes)
        {
            decoded
        } else {
            let compiled = compile_to_pic_cranelift_unchecked(&validated, config)?;
            if let (Some(c), Some(key)) = (cache, cache_key.as_ref())
                && let Some(encoded) = encode_cached_pic(key, &compiled)
            {
                c.store(key, &encoded);
            }
            compiled
        };
        pic.verify(num_imported).map_err(CompileError::Verify)?;
        let arena = CodeArena::publish(&pic.code).map_err(CompileError::Memory)?;

        Ok(Self::from_parts(
            arena,
            CompiledBacking::Dynamic(Box::new(DynamicCompiledData {
                validated,
                func_offsets: pic.func_offsets,
                clif_deltas: pic.clif_deltas,
                traps: pic.traps,
                fuel_in_r13: pic.fuel_in_r13,
                epoch_preemption: pic.epoch_preemption,
                try_tables: pic.try_tables,
                try_spans: pic.try_spans,
                catch_clauses: pic.catch_clauses,
                stack_maps: pic.stack_maps,
                stack_map_offsets: pic.stack_map_offsets,
                osr_sites: Vec::new(),
            })),
        ))
    }

    /// Compiles an already-validated module with Cranelift (`opt_level=speed`,
    /// x86-64-v3) when eligible, falling back to baseline T1 otherwise.
    pub fn compile_optimized_with_config(
        validated: ValidatedModule,
        config: CompileConfig,
    ) -> Result<Arc<Self>, CompileError> {
        if !can_compile_with_cranelift(&validated) {
            return Self::compile_with_config(validated, config);
        }
        Self::publish_cranelift_validated(validated, config)
    }
}

/// Standalone immutable PIC Cranelift artifact for a single targeted loop OSR
/// entry point `(func_idx, loop_pc)`.
pub(crate) struct OsrEntry {
    arena: CodeArena,
    traps: Vec<TrapSite>,
    bridge_off: CodeOffset,
}

// SAFETY: `arena` is immutable RX (`Mmap`) and `bridge_off` points inside `arena`.
unsafe impl Send for OsrEntry {}
// SAFETY: `OsrEntry` holds an immutable W^X code arena and entry metadata.
unsafe impl Sync for OsrEntry {}

impl OsrEntry {
    #[inline]
    pub(crate) fn arena(&self) -> &CodeArena {
        &self.arena
    }

    #[inline]
    pub(crate) fn traps(&self) -> &[TrapSite] {
        &self.traps
    }

    #[inline]
    pub(crate) fn code_len(&self) -> usize {
        self.arena.code_len()
    }

    #[inline]
    pub(crate) fn bridge_fn(
        &self,
    ) -> unsafe extern "C" fn(*mut crate::runtime::VmCtx, *const u64) -> u64 {
        // SAFETY: `bridge_off` was emitted by `build_osr_bridge_ir` with
        // `CallConv::SystemV` signature `(vmctx: *mut VmCtx, state_ptr: *const u64) -> u64`.
        unsafe { std::mem::transmute(self.arena.ptr_at(self.bridge_off)) }
    }
}

/// Compiles a standalone PIC Cranelift OSR entry for local function `func_idx`
/// entering at `Instr::Loop` index `loop_pc`.
///
/// Returns `Ok(None)` if the module or specific loop is ineligible for OSR.
pub(crate) fn compile_osr_entry(
    validated: &ValidatedModule,
    func_idx: u32,
    loop_pc: u32,
    max_code_bytes: usize,
) -> Result<Option<Arc<OsrEntry>>, CompileError> {
    if !can_compile_with_cranelift(validated) {
        return Ok(None);
    }
    let num_imported = validated.num_imported_funcs();
    let Some(local_idx) = (func_idx as usize).checked_sub(num_imported) else {
        return Ok(None);
    };
    let module = validated.module();
    let Some(body) = module.codes.get(local_idx) else {
        return Ok(None);
    };

    let isa = cached_isa()?;
    let frontend_config = isa.frontend_config();
    let mut fb_ctx = FunctionBuilderContext::new();
    let empty_opt = ModuleOptInfo::empty();
    let Some(osr_func) = translate_function_osr(
        validated,
        &empty_opt,
        local_idx,
        loop_pc,
        &mut fb_ctx,
        frontend_config,
    ) else {
        return Ok(None);
    };

    let mut callees: Vec<u32> = Vec::new();
    for instr in &body.body {
        if let Instr::Call(idx) | Instr::ReturnCall(idx) = *instr
            && !callees.contains(&idx)
        {
            callees.push(idx);
        }
    }
    let needs_clif_to_t1 = body.body.iter().any(|i| {
        matches!(
            i,
            Instr::Call(_)
                | Instr::CallIndirect { .. }
                | Instr::ReturnCall(_)
                | Instr::ReturnCallIndirect { .. }
        )
    });

    let mut pb = PicBuilder::new(isa, 4096, max_code_bytes);
    let fuel_tramp_off = pb.emit_raw(&emit_fuel_tramp_clif())?;
    let clif_to_t1_off = if needs_clif_to_t1 {
        pb.emit_raw(&emit_clif_to_t1_tramp())?
    } else {
        0
    };

    let mut callee_offsets: HashMap<u32, usize> = HashMap::with_capacity(callees.len());
    for &callee_idx in &callees {
        let ft = validated.func_type(callee_idx);
        let off = if (callee_idx as usize) < num_imported {
            if let Some((stub_bytes, patch_rel)) = emit_clif_import_stub(callee_idx, ft) {
                let stub_off = pb.emit_raw(&stub_bytes)?;
                pb.relocs.push(PendingReloc {
                    site_off: stub_off + patch_rel,
                    addend: -4,
                    target: RelocTargetId::ClifToT1,
                });
                stub_off
            } else {
                pb.ctx.func = build_import_stub_ir(callee_idx, ft, &mut fb_ctx, frontend_config);
                pb.emit_clif_func()?
            }
        } else {
            pb.ctx.func =
                build_local_osr_callee_stub_ir(callee_idx, ft, &mut fb_ctx, frontend_config);
            pb.emit_clif_func()?
        };
        callee_offsets.insert(callee_idx, off);
    }

    pb.ctx.func = osr_func;
    let body_instrs = (func_idx as usize)
        .checked_sub(num_imported)
        .and_then(|li| validated.module().codes.get(li))
        .map_or(0, |b| b.body.len());
    let osr_isa = if body_instrs > LARGE_FUNC_FAST_OPT_INSTRS {
        cached_fast_isa()?
    } else {
        isa
    };
    let osr_entry_off = pb.emit_clif_func_with_isa(osr_isa)?;

    let ft = validated.func_type(func_idx);
    pb.ctx.func = build_osr_bridge_ir(ft, &mut fb_ctx, frontend_config);
    let bridge_off = pb.emit_clif_func()?;

    for r in pb.relocs {
        let target_off = match r.target {
            RelocTargetId::WasmFunc(idx) => *callee_offsets
                .get(&idx)
                .ok_or(CompileError::LimitExceeded("missing OSR callee stub"))?,
            RelocTargetId::FuelTramp | RelocTargetId::EpochTramp => fuel_tramp_off,
            RelocTargetId::ClifToT1 => clif_to_t1_off,
            RelocTargetId::OsrEntry => osr_entry_off,
            RelocTargetId::DirectOffset(off) => off,
        };
        let disp = (target_off as i64) - (r.site_off as i64) + r.addend;
        let rel32 = i32::try_from(disp)
            .map_err(|_| CompileError::LimitExceeded("PIC rel32 branch displacement overflow"))?;
        pb.code[r.site_off..r.site_off + 4].copy_from_slice(&rel32.to_le_bytes());
    }

    pb.traps.sort_unstable_by_key(|t| t.pc_off);
    let osr_entries = [bridge_off, osr_entry_off];
    let osr_traps: Vec<u32> = pb.traps.iter().map(|t| t.pc_off).collect();
    let osr_meta = crate::verify::VerifyMetadata {
        mode: crate::verify::VerifyMode::Universal,
        entry_offsets: &osr_entries,
        trap_pcs: &osr_traps,
        stack_map_pcs: &[],
        handler_pcs: &[],
        trusted_trampoline_end: 0,
    };
    crate::verify::verify_x64_v3(&pb.code, &osr_meta).map_err(CompileError::Verify)?;
    let arena = CodeArena::publish(&pb.code).map_err(CompileError::Memory)?;
    Ok(Some(Arc::new(OsrEntry {
        arena,
        traps: pb.traps,
        bridge_off: CodeOffset(bridge_off),
    })))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::binary::decode_module;
    use crate::runtime::{ExternVal, Imports, Instance, InstanceConfig, LinkError, Store, Val};
    use crate::trap::Trap;
    use crate::validate::{ValidateError, ValidatedModule, validate_module_with_config};

    fn validate_module(m: crate::binary::Module) -> Result<ValidatedModule, ValidateError> {
        validate_module_with_config(m, crate::binary::DecodeConfig::default())
    }

    fn compile_both(wat: &str) -> (Arc<CompiledModule>, Arc<CompiledModule>) {
        let wasm = wat_bytes(wat);
        let m1 = validate_module(decode_module(&wasm).unwrap()).unwrap();
        let m2 = validate_module(decode_module(&wasm).unwrap()).unwrap();
        assert!(can_compile_with_cranelift(&m1));
        let t1 = CompiledModule::compile(m1).unwrap();
        let clif = CompiledModule::compile_optimized_with_config(m2, CompileConfig::default())
            .expect("cranelift compile");
        assert!(!clif.fuel_in_r13());
        (t1, clif)
    }

    fn wat_bytes(wat: &str) -> Vec<u8> {
        let buf = wast::parser::ParseBuffer::new(wat).unwrap();
        let mut parsed = wast::parser::parse::<wast::Wat>(&buf).unwrap();
        parsed.encode().unwrap()
    }

    #[test]
    fn cranelift_differential_arithmetic_floats_loops_and_traps() {
        let (t1, clif) = compile_both(
            r#"
            (module
              (memory 1)
              (global $g (mut i32) (i32.const 10))
              (func (export "fib") (param $n i32) (result i32)
                (if (result i32) (i32.lt_s (local.get $n) (i32.const 2))
                  (then (local.get $n))
                  (else
                    (i32.add
                      (call 0 (i32.sub (local.get $n) (i32.const 1)))
                      (call 0 (i32.sub (local.get $n) (i32.const 2)))))))
              (func (export "loop_sum") (param $n i32) (result i64)
                (local $i i32)
                (local $acc i64)
                (loop $l
                  (if (i32.lt_s (local.get $i) (local.get $n))
                    (then
                      (local.set $acc (i64.add (local.get $acc) (i64.extend_i32_s (local.get $i))))
                      (local.set $i (i32.add (local.get $i) (i32.const 1)))
                      (br $l))))
                (local.get $acc))
              (func (export "div_s") (param i32 i32) (result i32)
                (i32.div_s (local.get 0) (local.get 1)))
              (func (export "oob") (param i32) (result i32)
                (i32.load (local.get 0)))
              (func (export "unreach") (unreachable))
              (func (export "many_params")
                (param i32 i32 i32 i32 i32 i32 i32 i32 f64 i64) (result i64 f64)
                (i64.add
                  (i64.extend_i32_s
                    (i32.add
                      (i32.add (local.get 0) (local.get 1))
                      (i32.add
                        (i32.add (local.get 2) (local.get 3))
                        (i32.add
                          (i32.add (local.get 4) (local.get 5))
                          (i32.add (local.get 6) (local.get 7))))))
                  (local.get 9))
                (f64.add (local.get 8) (f64.const 1.5)))
              (func (export "fmin_neg0") (param f64 f64) (result f64)
                (f64.min (local.get 0) (local.get 1)))
              (func (export "trunc_sat") (param f64) (result i32)
                (i32.trunc_sat_f64_s (local.get 0)))
              (func (export "bump_global") (param i32) (result i32)
                (global.set $g (i32.add (global.get $g) (local.get 0)))
                (global.get $g))
            )
            "#,
        );

        let mut i1 = Instance::instantiate(t1, &Imports::new(), InstanceConfig::default()).unwrap();
        let mut i2 =
            Instance::instantiate(clif, &Imports::new(), InstanceConfig::default()).unwrap();

        assert_eq!(
            i1.call("fib", &[Val::I32(15)]),
            i2.call("fib", &[Val::I32(15)])
        );
        assert_eq!(i2.call("fib", &[Val::I32(15)]), Ok(vec![Val::I32(610)]));
        assert_eq!(
            i1.call("loop_sum", &[Val::I32(1000)]),
            i2.call("loop_sum", &[Val::I32(1000)])
        );
        assert_eq!(
            i2.call("div_s", &[Val::I32(10), Val::I32(0)]),
            Err(LinkError::Trap(Trap::IntegerDivideByZero))
        );
        assert_eq!(
            i2.call("div_s", &[Val::I32(i32::MIN), Val::I32(-1)]),
            Err(LinkError::Trap(Trap::IntegerOverflow))
        );
        assert_eq!(
            i2.call("oob", &[Val::I32(65536)]),
            Err(LinkError::Trap(Trap::MemoryOutOfBounds))
        );
        assert_eq!(
            i2.call("unreach", &[]),
            Err(LinkError::Trap(Trap::Unreachable))
        );

        let many = [
            Val::I32(1),
            Val::I32(2),
            Val::I32(3),
            Val::I32(4),
            Val::I32(5),
            Val::I32(6),
            Val::I32(7),
            Val::I32(8),
            Val::F64(2.25),
            Val::I64(100),
        ];
        assert_eq!(i1.call("many_params", &many), i2.call("many_params", &many));
        assert_eq!(
            i2.call("many_params", &many),
            Ok(vec![Val::I64(136), Val::F64(3.75)])
        );

        let r = i2
            .call("fmin_neg0", &[Val::F64(0.0), Val::F64(-0.0)])
            .unwrap();
        assert_eq!(r[0], Val::F64(-0.0));
        if let Val::F64(v) = r[0] {
            assert!(
                v.is_sign_negative(),
                "f64.min(+0.0, -0.0) must preserve -0.0"
            );
        }
        assert_eq!(
            i2.call("trunc_sat", &[Val::F64(1e30)]),
            Ok(vec![Val::I32(i32::MAX)])
        );
        assert_eq!(
            i2.call("bump_global", &[Val::I32(5)]),
            Ok(vec![Val::I32(15)])
        );
    }

    #[test]
    fn cranelift_cross_tier_linking_indirect_calls_host_callbacks_and_fuel() {
        // Module A (Cranelift): exports `add_one` and calls imported `host_mul` + `t1_sub`.
        // Module B (T1): exports `t1_sub` and calls imported Cranelift `add_one` + indirect table.
        let mod_b_wat = r#"
        (module
          (import "a" "add_one" (func $add_one (param i32) (result i32)))
          (func (export "t1_sub") (param i32 i32) (result i32)
            (i32.sub (call $add_one (local.get 0)) (local.get 1)))
        )
        "#;
        let mod_a_wat = r#"
        (module
          (import "env" "host_mul" (func $hmul (param i32 i32) (result i32)))
          (type $bin (func (param i32 i32) (result i32)))
          (table 2 funcref)
          (elem (i32.const 0) $local_add $hmul)
          (func $local_add (type $bin) (i32.add (local.get 0) (local.get 1)))
          (func (export "add_one") (param i32) (result i32)
            (i32.add (local.get 0) (i32.const 1)))
          (func (export "call_ind") (param i32 i32 i32) (result i32)
            (call_indirect (type $bin) (local.get 0) (local.get 1) (local.get 2)))
          (func (export "spin")
            (loop $l (br $l)))
        )
        "#;

        let mod_a_val = validate_module(decode_module(&wat_bytes(mod_a_wat)).unwrap()).unwrap();
        let mod_a =
            CompiledModule::compile_optimized_with_config(mod_a_val, CompileConfig::default())
                .unwrap();
        let mod_b_val = validate_module(decode_module(&wat_bytes(mod_b_wat)).unwrap()).unwrap();
        let mod_b = CompiledModule::compile(mod_b_val).unwrap();

        let mut store = Store::new(InstanceConfig {
            fuel_budget: 1000,
            ..InstanceConfig::default()
        });
        let mut imp_a = Imports::new();
        imp_a.add_func(
            "env",
            "host_mul",
            vec![ValType::I32, ValType::I32],
            vec![ValType::I32],
            |_caller, args, rets| {
                let (Val::I32(a), Val::I32(b)) = (args[0], args[1]) else {
                    unreachable!();
                };
                rets[0] = Val::I32(a * b);
                Ok(())
            },
        );
        let inst_a = store.instantiate(mod_a, &imp_a).unwrap();
        let add_one = store.export(inst_a, "add_one").unwrap();

        let mut imp_b = Imports::new();
        imp_b.add_extern("a", "add_one", add_one);
        let inst_b = store.instantiate(mod_b, &imp_b).unwrap();

        // Cranelift -> Cranelift indirect call (slot 0) and Cranelift -> Host indirect call (slot 1).
        assert_eq!(
            store.call(
                inst_a,
                "call_ind",
                &[Val::I32(10), Val::I32(20), Val::I32(0)]
            ),
            Ok(vec![Val::I32(30)])
        );
        assert_eq!(
            store.call(inst_a, "call_ind", &[Val::I32(6), Val::I32(7), Val::I32(1)]),
            Ok(vec![Val::I32(42)])
        );
        assert_eq!(
            store.call(inst_a, "call_ind", &[Val::I32(1), Val::I32(2), Val::I32(9)]),
            Err(LinkError::Trap(Trap::UndefinedElement))
        );
        // T1 -> Cranelift direct cross-module call.
        assert_eq!(
            store.call(inst_b, "t1_sub", &[Val::I32(40), Val::I32(5)]),
            Ok(vec![Val::I32(36)])
        );
        // Infinite loop in Cranelift must trap OutOfFuel cleanly.
        assert_eq!(
            store.call(inst_a, "spin", &[]),
            Err(LinkError::Trap(Trap::OutOfFuel))
        );
        assert!(matches!(add_one, ExternVal::Func(_)));
    }

    #[test]
    fn cranelift_reloads_reallocated_call_buffers_and_rejects_non_scalar_block_types() {
        // 1. Non-scalar `BlockType::Val(funcref)` must cleanly fall back to T1 (no panic).
        let ref_block_wat = r#"
        (module
          (func (export "f") (block (result funcref) (unreachable)) (drop)))
        "#;
        let v_ref = validate_module(decode_module(&wat_bytes(ref_block_wat)).unwrap()).unwrap();
        assert!(!can_compile_with_cranelift(&v_ref));
        let compiled_ref =
            CompiledModule::compile_optimized_with_config(v_ref, CompileConfig::default()).unwrap();
        assert!(compiled_ref.fuel_in_r13());

        // 2. Host callback that instantiates a wider module (growing `Store::call_args`
        //    and `Store::call_rets` on the heap) must NOT cause a stale-pointer read/write
        //    in either `build_import_stub_ir` or `build_general_t1_bridge_ir`.
        let wide_wat = r#"
        (module
          (func (export "wide")
            (param i32 i32 i32 i32 i32 i32 i32 i32 i32 i32 i32 i32 i32 i32 i32 i32)
            (result i32 i32 i32 i32 i32 i32 i32 i32 i32 i32 i32 i32 i32 i32 i32 i32)
            (local.get 0) (local.get 1) (local.get 2) (local.get 3)
            (local.get 4) (local.get 5) (local.get 6) (local.get 7)
            (local.get 8) (local.get 9) (local.get 10) (local.get 11)
            (local.get 12) (local.get 13) (local.get 14) (local.get 15)))
        "#;
        let wide_mod = CompiledModule::compile(
            validate_module(decode_module(&wat_bytes(wide_wat)).unwrap()).unwrap(),
        )
        .unwrap();

        let caller_wat = r#"
        (module
          (import "env" "grow" (func $grow (param i32) (result i32 i32)))
          (func (export "run_wide_bridge")
            (param i32 i32 i32 i32 i32 i32) (result i32 i32)
            (local $a i32)
            (local $b i32)
            (call $grow (local.get 0))
            (local.set $b)
            (local.set $a)
            (i32.add (local.get $a) (local.get 5))
            (i32.add (local.get $b) (local.get 1))))
        "#;
        let caller_val = validate_module(decode_module(&wat_bytes(caller_wat)).unwrap()).unwrap();
        let caller_mod =
            CompiledModule::compile_optimized_with_config(caller_val, CompileConfig::default())
                .unwrap();

        let mut store = Store::new(InstanceConfig::default());
        let mut imps = Imports::new();
        let wide_clone = Arc::clone(&wide_mod);
        imps.add_func(
            "env",
            "grow",
            vec![ValType::I32],
            vec![ValType::I32, ValType::I32],
            move |caller, args, rets| {
                // Force `Store::call_args` and `Store::call_rets` reallocation to 16+ slots!
                let _ = caller
                    .store_mut()
                    .instantiate(Arc::clone(&wide_clone), &Imports::new());
                let Val::I32(x) = args[0] else { unreachable!() };
                rets[0] = Val::I32(x + 100);
                rets[1] = Val::I32(x + 200);
                Ok(())
            },
        );
        let inst = store.instantiate(caller_mod, &imps).unwrap();
        let res = store
            .call(
                inst,
                "run_wide_bridge",
                &[
                    Val::I32(1),
                    Val::I32(2),
                    Val::I32(3),
                    Val::I32(4),
                    Val::I32(5),
                    Val::I32(6),
                ],
            )
            .unwrap();
        assert_eq!(res, vec![Val::I32(107), Val::I32(203)]);
    }

    #[test]
    fn cranelift_cross_tier_eh_preserves_r14_r15_and_leaf_trunc_charges_fuel() {
        // 1. Cross-tier EH: Cranelift outer (live r14/r15) -> T1 try_table ->
        //    Cranelift inner (clobbers r14/r15) -> T1 throw.
        let inner_wat = r#"
        (module
          (import "env" "do_throw" (func $do_throw (param i64) (result i64)))
          (func (export "clif_inner") (param $a i64) (param $b i64) (result i64)
            (local $v1 i64) (local $v2 i64) (local $v3 i64) (local $v4 i64)
            (local $v5 i64) (local $v6 i64) (local $v7 i64) (local $v8 i64)
            (local.set $v1 (i64.add (local.get $a) (i64.const 11)))
            (local.set $v2 (i64.add (local.get $b) (i64.const 22)))
            (local.set $v3 (i64.mul (local.get $v1) (i64.const 3)))
            (local.set $v4 (i64.mul (local.get $v2) (i64.const 5)))
            (local.set $v5 (i64.xor (local.get $v3) (local.get $v4)))
            (local.set $v6 (i64.add (local.get $v5) (i64.const 77)))
            (local.set $v7 (i64.sub (local.get $v6) (local.get $a)))
            (local.set $v8 (i64.add (local.get $v7) (local.get $b)))
            (i64.add
              (call $do_throw (local.get $v8))
              (i64.add (i64.add (local.get $v1) (local.get $v2))
                (i64.add (i64.add (local.get $v3) (local.get $v4))
                  (i64.add (i64.add (local.get $v5) (local.get $v6))
                    (i64.add (local.get $v7) (local.get $v8))))))))
        "#;
        let thrower_wat = r#"
        (module
          (tag $e (export "e") (param i64))
          (func (export "do_throw") (param i64) (result i64)
            (throw $e (local.get 0))))
        "#;
        let catcher_wat = r#"
        (module
          (import "thrower" "e" (tag $e (param i64)))
          (import "inner" "clif_inner" (func $clif_inner (param i64 i64) (result i64)))
          (func (export "t1_catch") (param $x i64) (result i64)
            (block $caught (result i64)
              (try_table (catch $e $caught)
                (return (call $clif_inner (local.get $x) (i64.const 99999))))
              (unreachable))))
        "#;
        let outer_wat = r#"
        (module
          (import "mid" "t1_catch" (func $t1_catch (param i64) (result i64)))
          (func (export "clif_outer") (param $x i64) (result i64)
            (local $a i64) (local $b i64) (local $c i64) (local $d i64)
            (local $e i64) (local $f i64) (local $g i64) (local $h i64)
            (local.set $a (i64.add (local.get $x) (i64.const 1000)))
            (local.set $b (i64.add (local.get $x) (i64.const 2000)))
            (local.set $c (i64.add (local.get $x) (i64.const 3000)))
            (local.set $d (i64.add (local.get $x) (i64.const 4000)))
            (local.set $e (i64.add (local.get $x) (i64.const 5000)))
            (local.set $f (i64.add (local.get $x) (i64.const 6000)))
            (local.set $g (i64.add (local.get $x) (i64.const 7000)))
            (local.set $h (i64.add (local.get $x) (i64.const 8000)))
            (i64.add
              (call $t1_catch (local.get $x))
              (i64.add
                (i64.add (i64.add (local.get $a) (local.get $b))
                  (i64.add (local.get $c) (local.get $d)))
                (i64.add (i64.add (local.get $e) (local.get $f))
                  (i64.add (local.get $g) (local.get $h)))))))
        "#;
        let inner_mod = CompiledModule::compile_optimized_with_config(
            validate_module(decode_module(&wat_bytes(inner_wat)).unwrap()).unwrap(),
            CompileConfig::default(),
        )
        .unwrap();
        let thrower_mod = CompiledModule::compile(
            validate_module(decode_module(&wat_bytes(thrower_wat)).unwrap()).unwrap(),
        )
        .unwrap();
        let catcher_mod = CompiledModule::compile(
            validate_module(decode_module(&wat_bytes(catcher_wat)).unwrap()).unwrap(),
        )
        .unwrap();
        let outer_mod = CompiledModule::compile_optimized_with_config(
            validate_module(decode_module(&wat_bytes(outer_wat)).unwrap()).unwrap(),
            CompileConfig::default(),
        )
        .unwrap();

        let mut store = Store::new(InstanceConfig::default());
        let thrower_id = store.instantiate(thrower_mod, &Imports::new()).unwrap();
        let mut inner_imps = Imports::new();
        inner_imps.add_instance("env", &store, thrower_id);
        let inner_id = store.instantiate(inner_mod, &inner_imps).unwrap();
        let mut catcher_imps = Imports::new();
        catcher_imps.add_instance("thrower", &store, thrower_id);
        catcher_imps.add_instance("inner", &store, inner_id);
        let catcher_id = store.instantiate(catcher_mod, &catcher_imps).unwrap();
        let mut outer_imps = Imports::new();
        outer_imps.add_instance("mid", &store, catcher_id);
        let outer_id = store.instantiate(outer_mod, &outer_imps).unwrap();

        let x = 7i64;
        let v1 = x + 11;
        let v2 = 99999i64 + 22;
        let v3 = v1 * 3;
        let v4 = v2 * 5;
        let v5 = v3 ^ v4;
        let v6 = v5 + 77;
        let v7 = v6 - x;
        let v8 = v7 + 99999;
        let expected_outer = v8 + (1..=8).map(|k| x + k * 1000).sum::<i64>();
        let got = store.call(outer_id, "clif_outer", &[Val::I64(x)]).unwrap();
        assert_eq!(got, vec![Val::I64(expected_outer)]);

        // 2. Pure leaf-loop Cranelift function trapping on `i32.trunc_f64_s(NaN)`
        //    must charge fuel for the completed loop iterations (no 0-fuel bypass).
        let trunc_wat = r#"
        (module
          (func (export "loop_trunc") (param $n i32) (param $f f64) (result i32)
            (local $i i32)
            (loop $lp
              (local.set $i (i32.add (local.get $i) (i32.const 1)))
              (br_if $lp (i32.lt_u (local.get $i) (local.get $n))))
            (i32.trunc_f64_s (local.get $f))))
        "#;
        let trunc_mod = CompiledModule::compile_optimized_with_config(
            validate_module(decode_module(&wat_bytes(trunc_wat)).unwrap()).unwrap(),
            CompileConfig::default(),
        )
        .unwrap();
        let cfg = InstanceConfig {
            fuel_budget: 10_000,
            ..InstanceConfig::default()
        };
        let mut fstore = Store::new(cfg);
        let tid = fstore.instantiate(trunc_mod, &Imports::new()).unwrap();
        let err = fstore
            .call(tid, "loop_trunc", &[Val::I32(500), Val::F64(f64::NAN)])
            .unwrap_err();
        assert_eq!(
            err,
            crate::runtime::LinkError::Trap(Trap::InvalidConversionToInteger)
        );
        assert!(
            (499..=505).contains(&fstore.fuel_consumed()),
            "leaf loop trapping on fcvt must charge exact loop fuel (~499 back-edges) without forfeiting budget, consumed={}",
            fstore.fuel_consumed()
        );
    }

    #[test]
    fn hand_emitted_clif_import_stubs_dispatch_clif_t1_host_and_fallback() {
        // Exercises all 3 dispatch paths in `emit_clif_import_stub` (Cranelift fast
        // tail-jump, T1 slow path, Host slow path including trap + mixed scalar args)
        // plus the >5-int fallback to `build_import_stub_ir`.
        let callee_wat = r#"
        (module
          (func (export "mix_f64") (param i32 i64 f32 f64 i32) (result f64)
            (f64.add
              (f64.add (f64.convert_i32_u (local.get 0)) (f64.convert_i64_s (local.get 1)))
              (f64.add
                (f64.promote_f32 (local.get 2))
                (f64.add (local.get 3) (f64.convert_i32_u (local.get 4))))))
          (func (export "ret_f32") (param i32 f32) (result f32)
            (f32.add (f32.convert_i32_s (local.get 0)) (local.get 1)))
          (func (export "ret_void") (param i32))
          (func (export "six_ints") (param i32 i32 i32 i32 i32 i32) (result i32)
            (i32.add
              (i32.add (i32.add (local.get 0) (local.get 1)) (i32.add (local.get 2) (local.get 3)))
              (i32.add (local.get 4) (local.get 5)))))
        "#;
        let caller_wat = r#"
        (module
          (import "clif" "mix_f64" (func $c_mix (param i32 i64 f32 f64 i32) (result f64)))
          (import "t1" "mix_f64" (func $t_mix (param i32 i64 f32 f64 i32) (result f64)))
          (import "t1" "ret_f32" (func $t_f32 (param i32 f32) (result f32)))
          (import "t1" "ret_void" (func $t_void (param i32)))
          (import "host" "mix_f64" (func $h_mix (param i32 i64 f32 f64 i32) (result f64)))
          (import "host" "ret_i64" (func $h_i64 (param i32 f64) (result i64)))
          (import "host" "trap_fn" (func $h_trap (param i32) (result i32)))
          (import "clif" "six_ints" (func $c_six (param i32 i32 i32 i32 i32 i32) (result i32)))
          (func (export "call_clif") (param i32 i64 f32 f64 i32) (result f64)
            (call $c_mix (local.get 0) (local.get 1) (local.get 2) (local.get 3) (local.get 4)))
          (func (export "tail_clif") (param i32 i64 f32 f64 i32) (result f64)
            (return_call $c_mix (local.get 0) (local.get 1) (local.get 2) (local.get 3) (local.get 4)))
          (func (export "call_t1") (param i32 i64 f32 f64 i32) (result f64)
            (call $t_void (local.get 0))
            (f64.add
              (call $t_mix (local.get 0) (local.get 1) (local.get 2) (local.get 3) (local.get 4))
              (f64.promote_f32 (call $t_f32 (local.get 0) (local.get 2)))))
          (func (export "call_host") (param i32 i64 f32 f64 i32) (result f64)
            (f64.add
              (call $h_mix (local.get 0) (local.get 1) (local.get 2) (local.get 3) (local.get 4))
              (f64.convert_i64_s (call $h_i64 (local.get 0) (local.get 3)))))
          (func (export "call_host_trap") (param i32) (result i32)
            (call $h_trap (local.get 0)))
          (func (export "call_six") (param i32) (result i32)
            (call $c_six (local.get 0) (i32.const 2) (i32.const 3) (i32.const 4) (i32.const 5) (i32.const 6))))
        "#;
        let callee_clif = CompiledModule::compile_optimized_with_config(
            validate_module(decode_module(&wat_bytes(callee_wat)).unwrap()).unwrap(),
            CompileConfig::default(),
        )
        .unwrap();
        let callee_t1 = CompiledModule::compile(
            validate_module(decode_module(&wat_bytes(callee_wat)).unwrap()).unwrap(),
        )
        .unwrap();
        let caller_clif = CompiledModule::compile_optimized_with_config(
            validate_module(decode_module(&wat_bytes(caller_wat)).unwrap()).unwrap(),
            CompileConfig::default(),
        )
        .unwrap();

        let mut store = Store::new(InstanceConfig::default());
        let clif_id = store.instantiate(callee_clif, &Imports::new()).unwrap();
        let t1_id = store.instantiate(callee_t1, &Imports::new()).unwrap();

        let mut imps = Imports::new();
        imps.add_instance("clif", &store, clif_id);
        imps.add_instance("t1", &store, t1_id);
        imps.add_func(
            "host",
            "mix_f64",
            vec![
                ValType::I32,
                ValType::I64,
                ValType::F32,
                ValType::F64,
                ValType::I32,
            ],
            vec![ValType::F64],
            |_ctx, args, rets| {
                let sum = f64::from(args[0].as_i32().unwrap() as u32)
                    + (args[1].as_i64().unwrap() as f64)
                    + f64::from(args[2].as_f32().unwrap())
                    + args[3].as_f64().unwrap()
                    + f64::from(args[4].as_i32().unwrap() as u32);
                rets[0] = Val::F64(sum);
                Ok(())
            },
        );
        imps.add_func(
            "host",
            "ret_i64",
            vec![ValType::I32, ValType::F64],
            vec![ValType::I64],
            |_ctx, args, rets| {
                let v = i64::from(args[0].as_i32().unwrap()) + (args[1].as_f64().unwrap() as i64);
                rets[0] = Val::I64(v);
                Ok(())
            },
        );
        imps.add_func(
            "host",
            "trap_fn",
            vec![ValType::I32],
            vec![ValType::I32],
            |_ctx, _args, _rets| Err(crate::runtime::HostError::new("boom")),
        );

        let caller_id = store.instantiate(caller_clif, &imps).unwrap();
        // Use a negative i32 (`-1i32` = `u32::MAX`) to prove `i32` zero-extension
        // in the hand-emitted slow path (`u32::MAX` instead of sign-extended garbage).
        let args = [
            Val::I32(-1),
            Val::I64(100),
            Val::F32(1.5),
            Val::F64(2.25),
            Val::I32(7),
        ];
        let expected_mix = f64::from(u32::MAX) + 100.0 + 1.5 + 2.25 + 7.0;
        assert_eq!(
            store.call(caller_id, "call_clif", &args).unwrap(),
            vec![Val::F64(expected_mix)]
        );
        assert_eq!(
            store.call(caller_id, "tail_clif", &args).unwrap(),
            vec![Val::F64(expected_mix)]
        );
        assert_eq!(
            store.call(caller_id, "call_t1", &args).unwrap(),
            vec![Val::F64(expected_mix + f64::from(-1.0f32 + 1.5f32))]
        );
        assert_eq!(
            store.call(caller_id, "call_host", &args).unwrap(),
            vec![Val::F64(expected_mix + (-1 + 2) as f64)]
        );
        assert!(matches!(
            store.call(caller_id, "call_host_trap", &[Val::I32(0)]),
            Err(crate::runtime::LinkError::Trap(Trap::HostError(_)))
        ));
        assert_eq!(
            store.call(caller_id, "call_six", &[Val::I32(10)]).unwrap(),
            vec![Val::I32(30)]
        );
    }

    #[test]
    fn indirect_dispatch_table_syncs_across_table_ops_and_tier_up() {
        let mod_wat = r#"
        (module
          (type $f (func (param i32) (result i32)))
          (import "t1" "inc" (func $t1_inc (type $f)))
          (import "host" "mul3" (func $host_mul3 (type $f)))
          (table $t1 4 funcref)
          (table $t2 4 funcref)
          (func $clif_add10 (type $f) (i32.add (local.get 0) (i32.const 10)))
          (func $clif_add20 (type $f) (i32.add (local.get 0) (i32.const 20)))
          (elem (table $t1) (i32.const 0) func $clif_add10 $t1_inc $host_mul3)
          (elem $passive func $clif_add20 $clif_add10)
          (func (export "call1") (param i32 i32) (result i32)
            (call_indirect $t1 (type $f) (local.get 1) (local.get 0)))
          (func (export "call2") (param i32 i32) (result i32)
            (call_indirect $t2 (type $f) (local.get 1) (local.get 0)))
          (func (export "set_null") (param i32)
            (table.set $t1 (local.get 0) (ref.null func)))
          (func (export "copy_to_t2")
            (table.copy $t2 $t1 (i32.const 0) (i32.const 0) (i32.const 4)))
          (func (export "copy_within_t1")
            (table.copy $t1 $t1 (i32.const 1) (i32.const 0) (i32.const 2)))
          (func (export "init_t2")
            (table.init $t2 $passive (i32.const 2) (i32.const 0) (i32.const 2)))
          (func (export "fill_t1") (param i32)
            (table.fill $t1 (i32.const 0) (table.get $t2 (local.get 0)) (i32.const 2)))
          (func (export "grow_t1") (result i32)
            (table.grow $t1 (table.get $t2 (i32.const 2)) (i32.const 2))))
        "#;
        let t1_wat = r#"
        (module
          (func (export "inc") (param i32) (result i32)
            (i32.add (local.get 0) (i32.const 1))))
        "#;
        let t1_bytes = wat_bytes(t1_wat);
        let t1_mod =
            CompiledModule::compile(validate_module(decode_module(&t1_bytes).unwrap()).unwrap())
                .unwrap();
        let t1_opt = CompiledModule::compile_optimized_with_config(
            validate_module(decode_module(&t1_bytes).unwrap()).unwrap(),
            CompileConfig::default(),
        )
        .unwrap();
        let main_mod = CompiledModule::compile_optimized_with_config(
            validate_module(decode_module(&wat_bytes(mod_wat)).unwrap()).unwrap(),
            CompileConfig::default(),
        )
        .unwrap();

        let mut store = Store::new(InstanceConfig::default());
        let t1_id = store.instantiate(t1_mod, &Imports::new()).unwrap();
        let mut imps = Imports::new();
        imps.add_instance("t1", &store, t1_id);
        imps.add_func(
            "host",
            "mul3",
            vec![ValType::I32],
            vec![ValType::I32],
            |_ctx, args, rets| {
                rets[0] = Val::I32(args[0].as_i32().unwrap() * 3);
                Ok(())
            },
        );
        let id = store.instantiate(main_mod, &imps).unwrap();

        // Active elem: slot 0 = clif_add10, slot 1 = t1_inc, slot 2 = host_mul3, slot 3 = null.
        assert_eq!(
            store
                .call(id, "call1", &[Val::I32(0), Val::I32(5)])
                .unwrap(),
            vec![Val::I32(15)]
        );
        assert_eq!(
            store
                .call(id, "call1", &[Val::I32(1), Val::I32(5)])
                .unwrap(),
            vec![Val::I32(6)]
        );
        assert_eq!(
            store
                .call(id, "call1", &[Val::I32(2), Val::I32(5)])
                .unwrap(),
            vec![Val::I32(15)]
        );
        assert_eq!(
            store.call(id, "call1", &[Val::I32(3), Val::I32(5)]),
            Err(crate::runtime::LinkError::Trap(Trap::UninitializedElement))
        );

        // Tier-2 upgrade of `t1_id` must refresh `Table::dispatch` so slot 1 dispatches cleanly.
        store.upgrade_instance_code(t1_id, t1_opt).unwrap();
        assert_eq!(
            store
                .call(id, "call1", &[Val::I32(1), Val::I32(41)])
                .unwrap(),
            vec![Val::I32(42)]
        );

        // Cross-table copy, table.init, overlapping copy_within, table.fill, table.grow, table.set null.
        store.call(id, "copy_to_t2", &[]).unwrap();
        assert_eq!(
            store
                .call(id, "call2", &[Val::I32(0), Val::I32(7)])
                .unwrap(),
            vec![Val::I32(17)]
        );
        assert_eq!(
            store
                .call(id, "call2", &[Val::I32(2), Val::I32(7)])
                .unwrap(),
            vec![Val::I32(21)]
        );

        store.call(id, "init_t2", &[]).unwrap();
        assert_eq!(
            store
                .call(id, "call2", &[Val::I32(2), Val::I32(7)])
                .unwrap(),
            vec![Val::I32(27)]
        );
        assert_eq!(
            store
                .call(id, "call2", &[Val::I32(3), Val::I32(7)])
                .unwrap(),
            vec![Val::I32(17)]
        );

        store.call(id, "copy_within_t1", &[]).unwrap();
        assert_eq!(
            store
                .call(id, "call1", &[Val::I32(1), Val::I32(5)])
                .unwrap(),
            vec![Val::I32(15)]
        );
        assert_eq!(
            store
                .call(id, "call1", &[Val::I32(2), Val::I32(5)])
                .unwrap(),
            vec![Val::I32(6)]
        );

        store.call(id, "fill_t1", &[Val::I32(2)]).unwrap();
        assert_eq!(
            store
                .call(id, "call1", &[Val::I32(0), Val::I32(5)])
                .unwrap(),
            vec![Val::I32(25)]
        );
        assert_eq!(
            store
                .call(id, "call1", &[Val::I32(1), Val::I32(5)])
                .unwrap(),
            vec![Val::I32(25)]
        );

        assert_eq!(store.call(id, "grow_t1", &[]).unwrap(), vec![Val::I32(4)]);
        assert_eq!(
            store
                .call(id, "call1", &[Val::I32(5), Val::I32(5)])
                .unwrap(),
            vec![Val::I32(25)]
        );

        store.call(id, "set_null", &[Val::I32(5)]).unwrap();
        assert_eq!(
            store.call(id, "call1", &[Val::I32(5), Val::I32(5)]),
            Err(crate::runtime::LinkError::Trap(Trap::UninitializedElement))
        );
    }

    #[test]
    fn table_try_reserve_syncs_view_before_reentrant_call_indirect() {
        // Regression for UAF finding: `Table::try_reserve_elems` can reallocate
        // `elems`/`dispatch` without changing `len`. Calling `call_indirect` after
        // a failed or in-flight reserve (e.g., during `WASM_CTL_INSTANTIATE`'s
        // `start` function or error return) must never read freed memory.
        let wat = r#"
        (module
          (type $f (func (param i32) (result i32)))
          (table $t (export "t") 2 funcref)
          (func $f0 (type $f) (i32.add (local.get 0) (i32.const 7)))
          (elem (table $t) (i32.const 0) func $f0 $f0)
          (func (export "call0") (param i32) (result i32)
            (call_indirect $t (type $f) (local.get 0) (i32.const 0))))
        "#;
        let m = CompiledModule::compile_optimized_with_config(
            validate_module(decode_module(&wat_bytes(wat)).unwrap()).unwrap(),
            CompileConfig::default(),
        )
        .unwrap();
        let mut store = Store::new(InstanceConfig::default());
        let id = store.instantiate(m, &Imports::new()).unwrap();
        assert_eq!(
            store.call(id, "call0", &[Val::I32(35)]).unwrap(),
            vec![Val::I32(42)]
        );
        // Force table backing reallocation via `try_reserve_elems` without growing len,
        // then invoke `call_indirect` directly (verifies `TableView` pointers synced).
        let crate::runtime::ExternVal::Table(th) = store.export(id, "t").unwrap() else {
            panic!("expected table export");
        };
        store.test_reserve_table_capacity(th, 1024).unwrap();
        assert_eq!(
            store.call(id, "call0", &[Val::I32(100)]).unwrap(),
            vec![Val::I32(107)]
        );
    }

    #[test]
    fn osr_ir_verifies_and_compiles_for_nested_loops_if_else_stack_and_calls() {
        let wat = r#"
        (module
          (func $helper (param i32) (result i32)
            (i32.add (local.get 0) (i32.const 3))
          )
          ;; func 1: nested loops (outer + inner), sibling call, floats
          (func (export "nested") (param $n i32) (result f64)
            (local $i i32) (local $j i32) (local $acc f64)
            (loop $outer
              (local.set $j (i32.const 0))
              (loop $inner
                (local.set $acc (f64.add (local.get $acc) (f64.convert_i32_s (call $helper (local.get $j)))))
                (local.set $j (i32.add (local.get $j) (i32.const 1)))
                (br_if $inner (i32.lt_s (local.get $j) (local.get $n)))
              )
              (local.set $i (i32.add (local.get $i) (i32.const 1)))
              (br_if $outer (i32.lt_s (local.get $i) (local.get $n)))
            )
            (local.get $acc)
          )
          ;; func 2: loop inside if/else with base_height=0 + loop block param + multi-value return
          (func (export "if_param_mv") (param $cond i32) (param $n i32) (result i32 i64)
            (local $acc i64)
            (if (result i32) (local.get $cond)
              (then
                (i32.const 0)
                (loop $lp (param i32) (result i32)
                  (if (i32.and (local.get $n) (i32.const 1))
                    (then (local.set $acc (i64.add (local.get $acc) (i64.const 1))))
                    (else (local.set $acc (i64.add (local.get $acc) (i64.extend_i32_s (local.get $n)))))
                  )
                  (i32.add (i32.const 1))
                  (local.tee $n)
                  (br_if $lp (i32.lt_s (local.get $n) (i32.const 10)))
                )
                (if (i32.eq (local.get $n) (i32.const 10))
                  (then (local.set $acc (i64.add (local.get $acc) (i64.const 5))))
                  (else (local.set $acc (i64.add (local.get $acc) (i64.const 9))))
                )
              )
              (else
                (i32.const 7)
              )
            )
            (i32.add (i32.const 100))
            (local.get $acc)
          )
          ;; func 3: loop with base_height > 0 must be rejected (returns None)
          (func (export "nonzero_base_rejected") (param $n i32) (result i32)
            (local $i i32)
            (i32.const 100)
            (loop $lp
              (local.set $i (i32.add (local.get $i) (i32.const 1)))
              (br_if $lp (i32.lt_s (local.get $i) (local.get $n)))
            )
            (i32.add (local.get $i))
          )
        )"#;
        let validated = validate_module(decode_module(&wat_bytes(wat)).unwrap()).unwrap();
        let isa = cached_isa().unwrap();
        let mut fb_ctx = FunctionBuilderContext::new();
        let mut verified_loops = 0usize;
        let mut rejected_loops = 0usize;

        let empty_opt = ModuleOptInfo::empty();
        for (local_idx, body) in validated.module().codes.iter().enumerate() {
            let func_idx = (validated.num_imported_funcs() + local_idx) as u32;
            for (pc, instr) in body.body.iter().enumerate() {
                if matches!(instr, Instr::Loop(_)) {
                    match translate_function_osr(
                        &validated,
                        &empty_opt,
                        local_idx,
                        pc as u32,
                        &mut fb_ctx,
                        isa.frontend_config(),
                    ) {
                        Some(func) => {
                            cranelift_codegen::verifier::verify_function(&func, isa)
                                .expect("OSR Cranelift IR must pass verifier");
                            let entry =
                                compile_osr_entry(&validated, func_idx, pc as u32, 1024 * 1024)
                                    .expect("compile_osr_entry ok")
                                    .expect("compile_osr_entry Some");
                            assert!(entry.code_len() > 0);
                            verified_loops += 1;
                        }
                        None => rejected_loops += 1,
                    }
                }
            }
        }
        assert_eq!(verified_loops, 3);
        assert_eq!(rejected_loops, 1);
    }

    #[test]
    fn static_table_devirtualization_and_leaf_inlining_preserve_semantics_and_traps() {
        let wat = r#"(module
          (type $un (func (param i32) (result i32)))
          (type $bin (func (param i32 i32) (result i32)))
          (table $priv 4 funcref)
          ;; Overlapping active segments: slot 1 overwritten from $add1 to $early_ret
          (elem (i32.const 0) $add1 $add1 $div)
          (elem (i32.const 1) $early_ret)
          (func $add1 (type $un) (param $x i32) (result i32)
            (i32.add (local.get $x) (i32.const 1)))
          (func $early_ret (type $un) (param $x i32) (result i32)
            (if (i32.lt_s (local.get $x) (i32.const 0))
              (then (return (i32.const -1))))
            (i32.mul (local.get $x) (i32.const 3)))
          (func $div (type $bin) (param $a i32) (param $b i32) (result i32)
            (i32.div_s (local.get $a) (local.get $b)))
          (func (export "call_slot0") (param $x i32) (result i32)
            (call_indirect (type $un) (local.get $x) (i32.const 0)))
          (func (export "call_slot1") (param $x i32) (result i32)
            (call_indirect (type $un) (local.get $x) (i32.const 1)))
          (func (export "call_null") (param $x i32) (result i32)
            (call_indirect (type $un) (local.get $x) (i32.const 3)))
          (func (export "call_bad_sig") (param $x i32) (result i32)
            (call_indirect (type $un) (local.get $x) (i32.const 2)))
          (func (export "call_div") (param $a i32) (param $b i32) (result i32)
            (call_indirect (type $bin) (local.get $a) (local.get $b) (i32.const 2)))
          (func (export "tail_early") (param $x i32) (result i32)
            (return_call_indirect (type $un) (local.get $x) (i32.const 1)))
        )"#;
        let (_t1, module) = compile_both(wat);
        let mut store = Store::new(InstanceConfig::default());
        let inst = store.instantiate(module, &Imports::new()).unwrap();

        assert_eq!(
            store.call(inst, "call_slot0", &[Val::I32(10)]).unwrap(),
            vec![Val::I32(11)]
        );
        // Overlapping element segment must resolve slot 1 to $early_ret, not $add1.
        assert_eq!(
            store.call(inst, "call_slot1", &[Val::I32(-5)]).unwrap(),
            vec![Val::I32(-1)]
        );
        assert_eq!(
            store.call(inst, "call_slot1", &[Val::I32(7)]).unwrap(),
            vec![Val::I32(21)]
        );
        assert_eq!(
            store.call(inst, "tail_early", &[Val::I32(-2)]).unwrap(),
            vec![Val::I32(-1)]
        );
        assert_eq!(
            store.call(inst, "tail_early", &[Val::I32(4)]).unwrap(),
            vec![Val::I32(12)]
        );
        assert_eq!(
            store
                .call(inst, "call_div", &[Val::I32(20), Val::I32(4)])
                .unwrap(),
            vec![Val::I32(5)]
        );
        assert_eq!(
            store.call(inst, "call_div", &[Val::I32(20), Val::I32(0)]),
            Err(crate::runtime::LinkError::Trap(Trap::IntegerDivideByZero))
        );
        assert_eq!(
            store.call(inst, "call_null", &[Val::I32(1)]),
            Err(crate::runtime::LinkError::Trap(Trap::UninitializedElement))
        );
        assert_eq!(
            store.call(inst, "call_bad_sig", &[Val::I32(1)]),
            Err(crate::runtime::LinkError::Trap(
                Trap::IndirectCallTypeMismatch
            ))
        );
    }

    #[test]
    fn exported_table_does_not_devirtualize_past_runtime_mutation() {
        let wat = r#"(module
          (type $un (func (param i32) (result i32)))
          (table (export "t") 2 funcref)
          (elem (i32.const 0) $f0 $f1)
          (func $f0 (type $un) (param $x i32) (result i32)
            (i32.add (local.get $x) (i32.const 10)))
          (func $f1 (type $un) (param $x i32) (result i32)
            (i32.add (local.get $x) (i32.const 100)))
          (func (export "run") (param $x i32) (result i32)
            (call_indirect (type $un) (local.get $x) (i32.const 0)))
        )"#;
        let mutator_wat = r#"(module
          (import "m" "t" (table $t 2 funcref))
          (func (export "swap")
            (table.set $t (i32.const 0) (table.get $t (i32.const 1))))
        )"#;
        let (_t1, module) = compile_both(wat);
        let mutator = CompiledModule::compile(
            validate_module(decode_module(&wat_bytes(mutator_wat)).unwrap()).unwrap(),
        )
        .unwrap();
        let mut store = Store::new(InstanceConfig::default());
        let inst = store.instantiate(module, &Imports::new()).unwrap();
        assert_eq!(
            store.call(inst, "run", &[Val::I32(5)]).unwrap(),
            vec![Val::I32(15)]
        );
        let Some(ExternVal::Table(tab)) = store.export(inst, "t") else {
            panic!("exported table");
        };
        let mut imps = Imports::new();
        imps.add_table("m", "t", tab);
        let mut_inst = store.instantiate(mutator, &imps).unwrap();
        store.call(mut_inst, "swap", &[]).unwrap();
        assert_eq!(
            store.call(inst, "run", &[Val::I32(5)]).unwrap(),
            vec![Val::I32(105)]
        );
    }

    #[test]
    fn epoch_preemption_executes_accurately_and_cancels_infinite_loops() {
        let wat = r#"(module
          (func $fib (export "fib") (param $n i32) (result i32)
            (if (result i32) (i32.le_s (local.get $n) (i32.const 1))
              (then (local.get $n))
              (else
                (i32.add
                  (call $fib (i32.sub (local.get $n) (i32.const 1)))
                  (call $fib (i32.sub (local.get $n) (i32.const 2)))))))
          (func $spin (export "spin") (result i32)
            (loop $l (drop (call $fib (i32.const 0))) (br $l))
            (i32.const 0))
        )"#;
        let wasm = wat_bytes(wat);
        let validated = validate_module(decode_module(&wasm).unwrap()).unwrap();
        let cfg = CompileConfig {
            epoch_preemption: true,
            ..CompileConfig::default()
        };
        assert_ne!(
            CodeCacheKey::for_cranelift([0u8; 32], CompileConfig::default()),
            CodeCacheKey::for_cranelift([0u8; 32], cfg),
        );
        let module = CompiledModule::compile_optimized_with_config(validated, cfg).unwrap();
        assert!(module.epoch_preemption());

        // Instantiating an epoch_preemption module in a finite-fuel store must fail explicitly.
        let mut finite_store = Store::new(InstanceConfig {
            fuel_budget: 10_000,
            ..InstanceConfig::default()
        });
        assert_eq!(
            finite_store.instantiate(Arc::clone(&module), &Imports::new()),
            Err(crate::runtime::LinkError::IncompatibleFuelMode)
        );

        let mut store = Store::new(InstanceConfig::default());
        let inst = store
            .instantiate(Arc::clone(&module), &Imports::new())
            .unwrap();
        assert_eq!(
            store.call(inst, "fib", &[Val::I32(20)]).unwrap(),
            vec![Val::I32(6765)]
        );

        // Pre-setting EPOCH_CANCELLED traps an infinite loop cleanly on the first check.
        store.epoch_interrupt_handle().fetch_or(
            crate::runtime::EPOCH_CANCELLED,
            std::sync::atomic::Ordering::SeqCst,
        );
        assert_eq!(
            store.call(inst, "spin", &[]),
            Err(crate::runtime::LinkError::Trap(Trap::Cancelled))
        );
    }

    #[test]
    fn cached_isa_disables_verifier_only_in_release_builds() {
        let isa = cached_isa().expect("cached isa");
        assert_eq!(isa.flags().enable_verifier(), cfg!(debug_assertions));
    }
}
