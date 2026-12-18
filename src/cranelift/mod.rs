//! Optimizing WebAssembly to 100% PIC x86-64-v3 compiler backend powered by
//! Cranelift (`opt_level = speed`, `x86-64-v3`, `CallConv::Tail`).
//!
//! Used for build-time AOT compilation (`shoken::aot::emit_builtin`) and
//! Tier-2 optimizing JIT compilation while interoperating seamlessly with the
//! fast baseline T1 emitter and `enter_jit`.

mod thunks;
mod translate;

use std::sync::Arc;

use cranelift_codegen::binemit::Reloc;
use cranelift_codegen::control::ControlPlane;
use cranelift_codegen::ir::ExternalName;
use cranelift_codegen::isa::{self, OwnedTargetIsa};
use cranelift_codegen::settings::{self, Configurable};
use cranelift_codegen::{Context, FinalizedRelocTarget};
use cranelift_frontend::FunctionBuilderContext;

use crate::binary::{BlockType, CompositeType, Instr, ValType};
use crate::compile::{
    CompileConfig, CompileError, CompiledBacking, CompiledModule, DynamicCompiledData,
    PicCompilation,
};
use crate::memory::{CodeArena, CodeOffset};
use crate::trap::TrapSite;
use crate::validate::ValidatedModule;

use self::thunks::{
    emit_clif_to_t1_tramp, emit_fuel_tramp_clif, emit_t1_import_stub_bytes,
    emit_t1_to_clif_fast_thunk, emit_t1_to_clif_general_thunk, uses_fast_t1_to_clif_thunk,
};
use self::translate::{
    NS_CLIF_TO_T1, NS_FUEL_TRAMP, NS_WASM_FUNC, build_general_t1_bridge_ir, build_import_stub_ir,
    map_clif_trap, translate_function,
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

/// Returns the process-wide cached x86-64-v3 Cranelift ISA configured for
/// 100% PIC `opt_level=speed` emission with preserved frame pointers and no
/// `probestack` (`SIGILL`/`SIGFPE` traps recover via sorted `TrapSite` tables).
fn cached_isa() -> Result<&'static dyn isa::TargetIsa, CompileError> {
    static ISA: std::sync::OnceLock<OwnedTargetIsa> = std::sync::OnceLock::new();
    if let Some(isa) = ISA.get() {
        return Ok(isa.as_ref());
    }
    let mut flag_builder = settings::builder();
    for (k, v) in [
        ("opt_level", "speed"),
        ("is_pic", "true"),
        ("preserve_frame_pointers", "true"),
        ("enable_probestack", "false"),
        ("machine_code_cfg_info", "false"),
    ] {
        flag_builder
            .set(k, v)
            .map_err(|_| CompileError::LimitExceeded("cranelift flag setup"))?;
    }
    let flags = settings::Flags::new(flag_builder);
    let mut isa_builder = isa::lookup_by_name("x86_64-unknown-linux-gnu")
        .map_err(|_| CompileError::LimitExceeded("cranelift x86_64 target"))?;
    // Enable the full x86-64-v3 baseline ISA guaranteed on our Linux 6.1+ host.
    isa_builder
        .enable("x86-64-v3")
        .map_err(|_| CompileError::LimitExceeded("cranelift x86-64-v3 preset"))?;
    let built = isa_builder
        .finish(flags)
        .map_err(|_| CompileError::LimitExceeded("cranelift isa finish"))?;
    Ok(ISA.get_or_init(|| built).as_ref())
}

enum RelocTargetId {
    WasmFunc(u32),
    FuelTramp,
    ClifToT1,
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

/// Compiles `validated` with Cranelift (`opt_level=speed`, x86-64-v3, 100% PIC)
/// into a flat [`PicCompilation`] artifact consumable by both `shoken::aot` and
/// runtime W^X [`CodeArena::publish`].
pub(crate) fn compile_to_pic_cranelift(
    validated: &ValidatedModule,
    config: CompileConfig,
) -> Result<PicCompilation, CompileError> {
    if !can_compile_with_cranelift(validated) {
        return Err(CompileError::LimitExceeded(
            "module uses features not supported by Cranelift Phase-1 backend",
        ));
    }
    let isa = cached_isa()?;
    let frontend_config = isa.frontend_config();
    let module = validated.module();
    let num_imported = validated.num_imported_funcs();
    let num_local = module.codes.len();
    let total_funcs = num_imported + num_local;

    let mut code = Vec::with_capacity(4096.max(num_local * 128));
    let mut traps: Vec<TrapSite> = Vec::new();
    let mut relocs: Vec<PendingReloc> = Vec::new();

    // 1. Emit shared per-module PIC trampolines at the start of `code`.
    let fuel_tramp_off = code.len();
    code.extend_from_slice(&emit_fuel_tramp_clif());
    align_code(&mut code, 16);

    let clif_to_t1_off = code.len();
    code.extend_from_slice(&emit_clif_to_t1_tramp());
    align_code(&mut code, 16);
    if code.len() > config.max_code_bytes {
        return Err(CompileError::LimitExceeded("emitted code size"));
    }

    // 2. Compile Cranelift `CallConv::Tail` bodies for all functions:
    //    - `0..num_imported`: Cranelift import dispatchers
    //    - `num_imported..total_funcs`: local WASM function bodies
    let mut clif_body_offsets: Vec<usize> = vec![0; total_funcs];
    let mut fb_ctx = FunctionBuilderContext::new();
    let mut ctx = Context::new();
    let mut ctrl_plane = ControlPlane::default();

    let emit_clif_func = |code: &mut Vec<u8>,
                          traps: &mut Vec<TrapSite>,
                          relocs: &mut Vec<PendingReloc>,
                          ctx: &mut Context,
                          ctrl_plane: &mut ControlPlane,
                          isa: &dyn isa::TargetIsa,
                          max_code_bytes: usize|
     -> Result<usize, CompileError> {
        align_code(code, 16);
        let base_off = code.len();
        let _ = ctx
            .compile(isa, ctrl_plane)
            .map_err(|_| CompileError::LimitExceeded("cranelift function compilation failed"))?;
        let compiled = ctx
            .compiled_code()
            .expect("compiled_code populated after compile");
        let bytes = compiled.code_buffer();
        if base_off + bytes.len() > max_code_bytes {
            return Err(CompileError::LimitExceeded("emitted code size"));
        }
        code.extend_from_slice(bytes);

        for t in compiled.buffer.traps() {
            let pc_off = u32::try_from(base_off + (t.offset as usize))
                .map_err(|_| CompileError::LimitExceeded("trap pc offset"))?;
            traps.push(TrapSite::new(pc_off, map_clif_trap(t.code) as u8));
        }

        for r in compiled.buffer.relocs() {
            if !matches!(r.kind, Reloc::X86CallPCRel4 | Reloc::X86PCRel4) {
                return Err(CompileError::LimitExceeded(
                    "unsupported non-PIC Cranelift relocation",
                ));
            }
            let target = match &r.target {
                FinalizedRelocTarget::ExternalName(ExternalName::User(name_ref)) => {
                    let uname = &ctx.func.params.user_named_funcs()[*name_ref];
                    match uname.namespace {
                        NS_WASM_FUNC => RelocTargetId::WasmFunc(uname.index),
                        NS_FUEL_TRAMP => RelocTargetId::FuelTramp,
                        NS_CLIF_TO_T1 => RelocTargetId::ClifToT1,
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
            relocs.push(PendingReloc {
                site_off: base_off + (r.offset as usize),
                addend: r.addend,
                target,
            });
        }
        ctx.clear();
        Ok(base_off)
    };

    for (import_idx, slot) in clif_body_offsets.iter_mut().enumerate().take(num_imported) {
        let ft = validated.func_type(import_idx as u32);
        ctx.func = build_import_stub_ir(import_idx as u32, ft, &mut fb_ctx, frontend_config);
        *slot = emit_clif_func(
            &mut code,
            &mut traps,
            &mut relocs,
            &mut ctx,
            &mut ctrl_plane,
            isa,
            config.max_code_bytes,
        )?;
    }

    for local_idx in 0..num_local {
        let func_idx = num_imported + local_idx;
        ctx.func = translate_function(validated, local_idx, &mut fb_ctx, frontend_config);
        clif_body_offsets[func_idx] = emit_clif_func(
            &mut code,
            &mut traps,
            &mut relocs,
            &mut ctx,
            &mut ctrl_plane,
            isa,
            config.max_code_bytes,
        )?;
    }

    // 3. Emit T1-ABI entry points (`func_offsets`) and `clif_deltas`:
    //    - Imports: standard T1 import stubs (`clif_delta = 0`).
    //    - Locals: fast register-only thunk or Cranelift SystemV bridge + thunk,
    //      with `clif_delta = clif_body_off - thunk_off` (always non-zero).
    let mut func_offsets: Vec<CodeOffset> = Vec::with_capacity(total_funcs);
    let mut clif_deltas: Vec<i32> = Vec::with_capacity(total_funcs);

    for import_idx in 0..num_imported {
        align_code(&mut code, 16);
        let stub_off = code.len();
        let ft = validated.func_type(import_idx as u32);
        let stub_bytes = emit_t1_import_stub_bytes(import_idx as u32, &ft.params);
        if stub_off + stub_bytes.len() > config.max_code_bytes {
            return Err(CompileError::LimitExceeded("emitted code size"));
        }
        code.extend_from_slice(&stub_bytes);
        func_offsets.push(CodeOffset(stub_off));
        clif_deltas.push(0);
    }

    for local_idx in 0..num_local {
        let func_idx = num_imported + local_idx;
        let ft = validated.func_type(func_idx as u32);
        if uses_fast_t1_to_clif_thunk(ft) {
            align_code(&mut code, 16);
            let thunk_off = code.len();
            let (thunk_bytes, patch_rel) = emit_t1_to_clif_fast_thunk(ft);
            if thunk_off + thunk_bytes.len() > config.max_code_bytes {
                return Err(CompileError::LimitExceeded("emitted code size"));
            }
            code.extend_from_slice(&thunk_bytes);
            relocs.push(PendingReloc {
                site_off: thunk_off + patch_rel,
                addend: -4,
                target: RelocTargetId::WasmFunc(func_idx as u32),
            });
            let delta = i32::try_from(clif_body_offsets[func_idx] as isize - thunk_off as isize)
                .map_err(|_| CompileError::LimitExceeded("clif_delta out of i32 range"))?;
            debug_assert_ne!(delta, 0);
            func_offsets.push(CodeOffset(thunk_off));
            clif_deltas.push(delta);
        } else {
            ctx.func =
                build_general_t1_bridge_ir(func_idx as u32, ft, &mut fb_ctx, frontend_config);
            let bridge_off = emit_clif_func(
                &mut code,
                &mut traps,
                &mut relocs,
                &mut ctx,
                &mut ctrl_plane,
                isa,
                config.max_code_bytes,
            )?;
            align_code(&mut code, 16);
            let thunk_off = code.len();
            let (thunk_bytes, patch_rel) = emit_t1_to_clif_general_thunk(ft);
            if thunk_off + thunk_bytes.len() > config.max_code_bytes {
                return Err(CompileError::LimitExceeded("emitted code size"));
            }
            code.extend_from_slice(&thunk_bytes);
            relocs.push(PendingReloc {
                site_off: thunk_off + patch_rel,
                addend: -4,
                target: RelocTargetId::DirectOffset(bridge_off),
            });
            let delta = i32::try_from(clif_body_offsets[func_idx] as isize - thunk_off as isize)
                .map_err(|_| CompileError::LimitExceeded("clif_delta out of i32 range"))?;
            debug_assert_ne!(delta, 0);
            func_offsets.push(CodeOffset(thunk_off));
            clif_deltas.push(delta);
        }
    }

    // 4. Patch all intra-module PC-relative call relocations in place.
    for r in relocs {
        let target_off = match r.target {
            RelocTargetId::WasmFunc(idx) => clif_body_offsets[idx as usize],
            RelocTargetId::FuelTramp => fuel_tramp_off,
            RelocTargetId::ClifToT1 => clif_to_t1_off,
            RelocTargetId::DirectOffset(off) => off,
        };
        let disp = (target_off as i64) - (r.site_off as i64) + r.addend;
        let rel32 = i32::try_from(disp)
            .map_err(|_| CompileError::LimitExceeded("PIC rel32 branch displacement overflow"))?;
        code[r.site_off..r.site_off + 4].copy_from_slice(&rel32.to_le_bytes());
    }

    traps.sort_unstable_by_key(|t| t.pc_off);

    Ok(PicCompilation {
        code,
        func_offsets,
        clif_deltas,
        traps,
        fuel_in_r13: false,
        try_tables: Vec::new(),
        try_spans: Vec::new(),
        catch_clauses: Vec::new(),
        stack_maps: Vec::new(),
        stack_map_offsets: Vec::new(),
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
        let decoded = crate::binary::decode_module_with_config(bytes, config.decode)
            .map_err(CompileError::Decode)?;
        let validated = crate::validate::validate_module_with_config(decoded, config.decode)
            .map_err(CompileError::Validate)?;
        Self::compile_optimized_with_config(validated, config)
    }

    /// Compiles an already-validated module strictly with Cranelift
    /// (`opt_level=speed`, x86-64-v3), returning `Ok(None)` when the module
    /// uses instructions/proposals outside the Cranelift backend.
    pub(crate) fn compile_cranelift_only_with_config(
        validated: ValidatedModule,
        config: CompileConfig,
    ) -> Result<Option<Arc<Self>>, CompileError> {
        if !can_compile_with_cranelift(&validated) {
            return Ok(None);
        }
        let pic = compile_to_pic_cranelift(&validated, config)?;
        let arena = CodeArena::publish(&pic.code).map_err(CompileError::Memory)?;
        let func_ptrs: Box<[*const u8]> = pic
            .func_offsets
            .iter()
            .map(|&off| arena.ptr_at(off))
            .collect();

        Ok(Some(Self::from_parts(
            arena,
            CompiledBacking::Dynamic(Box::new(DynamicCompiledData {
                validated,
                func_offsets: pic.func_offsets,
                func_ptrs,
                clif_deltas: pic.clif_deltas,
                traps: pic.traps,
                fuel_in_r13: pic.fuel_in_r13,
                try_tables: pic.try_tables,
                try_spans: pic.try_spans,
                catch_clauses: pic.catch_clauses,
                stack_maps: pic.stack_maps,
                stack_map_offsets: pic.stack_map_offsets,
            })),
        )))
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
        match Self::compile_cranelift_only_with_config(validated, config)? {
            Some(m) => Ok(m),
            None => unreachable!("checked can_compile_with_cranelift above"),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::binary::decode_module;
    use crate::runtime::{ExternVal, Imports, Instance, InstanceConfig, LinkError, Store, Val};
    use crate::trap::Trap;
    use crate::validate::validate_module;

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
}
