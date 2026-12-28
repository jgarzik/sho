//! Single-pass WebAssembly Core 3.0 to x86-64-v3 baseline JIT compiler.
//!
//! Translates a [`ValidatedModule`] directly into native x86-64-v3 machine
//! code using [`crate::x64::Asm`] and publishes it into an immutable W^X
//! [`CodeArena`]. There is no bytecode interpreter layer.

use std::mem::{offset_of, size_of};
use std::sync::Arc;

use crate::aot::{AOT_ABI_VERSION, StaticModuleData};
use crate::binary::{
    BlockType, DecodeConfig, ExportKind, FuncType, Instr, ValType, decode_module_with_config,
};
use crate::memory::{CodeArena, CodeOffset, MemoryError};
use crate::runtime::{FuncTableEntry, ResolvedFunc, RuntimeHelpers, StoreRuntime, ValSlot, VmCtx};
use crate::trap::TrapSite;
use crate::validate::{FuncLayout, ValidatedModule, validate_module_with_config};
use crate::x64::{Asm, AsmError, Cc, Label, Reg, Xmm};

pub(crate) use perfmap::debug_tierup;
use perfmap::emit_perfmap_for_module;
#[cfg(test)]
use perfmap::{DebugFlags, format_perfmap_line, parse_debug_flags};

// Compile-time guards for hardcoded stride shifts and immediate offsets in T1 codegen.
const _: () = assert!(size_of::<FuncTableEntry>() == 32);
const _: () = assert!(size_of::<ValSlot>() == 16);

/// SysV argument registers used for the first 6 WASM call parameters.
const ARG_REGS: [Reg; 6] = [Reg::Rdi, Reg::Rsi, Reg::Rdx, Reg::Rcx, Reg::R8, Reg::R9];

/// Pinned VM context register (callee-saved).
const VMCTX: Reg = Reg::Rbx;
/// Pinned memory 0 base register (callee-saved).
const MEM0: Reg = Reg::R12;
/// Pinned remaining slice-fuel register (callee-saved).
const FUEL: Reg = Reg::R13;

/// Fixed frame save offsets below `rbp` in T1 baseline frames.
const FRAME_OFF_VMCTX: i32 = -8;
const FRAME_OFF_MEM0: i32 = -16;
const FRAME_OFF_R14: i32 = -24;
const FRAME_OFF_R15: i32 = -32;

/// Default hard cap on emitted x86-64 machine code per compiled module (64 MiB).
pub const DEFAULT_MAX_CODE_BYTES: usize = 64 * 1024 * 1024;

/// Default hard cap on pending branch/table fixups per compiled module.
pub const DEFAULT_MAX_FIXUPS: usize = 1_000_000;

/// Resource limits and codegen options applied across decoding, validation,
/// and x86-64 emission.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CompileConfig {
    pub decode: DecodeConfig,
    pub max_code_bytes: usize,
    pub max_fixups: usize,
    /// When true, Cranelift emits zero-write atomic epoch-interrupt checks
    /// (`*store_rt.epoch_interrupt != 0`) instead of per-check `fuel_remaining`
    /// decrements. Requires an unlimited `fuel_budget` (`u64::MAX`) at
    /// instantiation (enforced by [`crate::LinkError::IncompatibleFuelMode`]);
    /// preserves instant `DomainHandle::cancel()`, background Tier-2
    /// installation, and multi-domain scheduler yield preemption (`EPOCH_YIELD`)
    /// with zero store-to-load stalls.
    pub epoch_preemption: bool,
}

impl Default for CompileConfig {
    fn default() -> Self {
        Self {
            decode: DecodeConfig::default(),
            max_code_bytes: DEFAULT_MAX_CODE_BYTES,
            max_fixups: DEFAULT_MAX_FIXUPS,
            epoch_preemption: false,
        }
    }
}

/// Errors returned while compiling raw WASM bytes into native x86-64-v3 code.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum CompileError {
    Decode(crate::binary::DecodeError),
    Validate(crate::validate::ValidateError),
    Assemble(AsmError),
    LimitExceeded(&'static str),
    Memory(MemoryError),
    Verify(crate::verify::VerifyError),
    AbiVersionMismatch { expected: u64, found: u64 },
}

impl std::fmt::Display for CompileError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Decode(e) => write!(f, "decode error: {e}"),
            Self::Validate(e) => write!(f, "validation error: {e}"),
            Self::Assemble(e) => write!(f, "assembly error: {e}"),
            Self::LimitExceeded(what) => write!(f, "compile resource limit exceeded: {what}"),
            Self::Memory(e) => write!(f, "code memory error: {e}"),
            Self::Verify(e) => write!(f, "native code verification error: {e}"),
            Self::AbiVersionMismatch { expected, found } => write!(
                f,
                "AOT ABI version mismatch: runtime expects {expected:#x}, artifact has {found:#x}"
            ),
        }
    }
}

impl std::error::Error for CompileError {}

/// Compiled `try_table` catch clause kind stored in PC-indexed catch tables.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum CatchKind {
    Catch = 0,
    CatchRef = 1,
    CatchAll = 2,
    CatchAllRef = 3,
}

impl CatchKind {
    /// Returns `true` if this clause pushes the caught exception's payload fields.
    #[inline]
    pub const fn pushes_payload(self) -> bool {
        matches!(self, Self::Catch | Self::CatchRef)
    }

    /// Returns `true` if this clause pushes the caught `exnref` handle.
    #[inline]
    pub const fn pushes_exnref(self) -> bool {
        matches!(self, Self::CatchRef | Self::CatchAllRef)
    }
}

/// One resolved catch clause belonging to a [`TryTableEntry`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CompiledCatchClause {
    pub kind: CatchKind,
    /// Module-local tag index (unused for `CatchAll` / `CatchAllRef`).
    pub tag_idx: u32,
    /// Byte offset from module `code_base` of the target handler label.
    pub handler_pc: u32,
    /// Negative byte offset from `rbp` for the first caught operand slot.
    pub dst_base_off: i32,
    /// Stack slot stride in bytes (`8` for scalar frames, `16` for `v128` frames).
    pub slot_stride: u8,
}

/// Zero-cost PC-indexed exception handler range emitted in post-order (innermost first).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TryTableEntry {
    /// Inclusive start byte offset from module `code_base` of the `try_table` body.
    pub start_pc: u32,
    /// Exclusive end byte offset from module `code_base` of the `try_table` body.
    pub end_pc: u32,
    /// Stack frame size in bytes (`rbp - rsp`) of the owning function.
    pub frame_bytes: u32,
    /// Start index into the module's `catch_clauses` slice.
    pub clause_start: u32,
    /// Number of catch clauses belonging to this `try_table`.
    pub clause_len: u32,
    /// Index of the immediate enclosing `TryTableEntry` (`u32::MAX` if top-level).
    pub parent: u32,
}

/// Disjoint, sorted PC interval mapping `[start_pc, end_pc)` directly to its
/// innermost [`TryTableEntry`] for O(log N) catch lookup without scanning siblings.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TrySpan {
    /// Inclusive start byte offset from module `code_base`.
    pub start_pc: u32,
    /// Exclusive end byte offset from module `code_base`.
    pub end_pc: u32,
    /// Index of the innermost enclosing [`TryTableEntry`].
    pub entry_idx: u32,
}

/// Precise PC-indexed WasmGC safepoint record for a single `call` return site.
///
/// Entries are sorted by `ret_pc` so precise GC stack walking resolves any
/// frame's live GC-traceable `rbp`-relative slot offsets in O(log N) time with
/// zero overhead on non-GC paths and 100% PIC/AOT compatibility.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(C)]
pub struct StackMapEntry {
    /// Return address byte offset from module `code_base` immediately following
    /// the safepoint `call` instruction.
    pub ret_pc: u32,
    /// Start index in the module's flat `stack_map_offsets` slice.
    pub off_start: u32,
    /// Number of live GC-traceable `rbp`-relative slots at this safepoint.
    pub off_len: u32,
}

/// Baseline T1 frame metadata for a single OSR-eligible `Instr::Loop` header,
/// enabling zero-hot-overhead mid-loop promotion into a targeted Cranelift OSR
/// entry point when the loop executes long enough to cross the OSR fuel threshold.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct OsrLoopSite {
    pub func_idx: u32,
    pub loop_pc: u32,
    pub num_locals: u32,
    pub stack_height: u32,
    /// Negative `rbp`-relative byte offset of local 0 (`slot_bytes == 8`).
    pub local_base_off: i32,
    /// Local index pinned in `r14` (`u32::MAX` if none).
    pub pinned_r14: u32,
    /// Local index pinned in `r15` (`u32::MAX` if none).
    pub pinned_r15: u32,
}

pub(crate) struct DynamicCompiledData {
    pub validated: ValidatedModule,
    pub func_offsets: Vec<CodeOffset>,
    pub clif_deltas: Vec<i32>,
    pub traps: Vec<TrapSite>,
    pub fuel_in_r13: bool,
    pub epoch_preemption: bool,
    pub try_tables: Vec<TryTableEntry>,
    pub try_spans: Vec<TrySpan>,
    pub catch_clauses: Vec<CompiledCatchClause>,
    pub stack_maps: Vec<StackMapEntry>,
    pub stack_map_offsets: Vec<i32>,
    pub osr_sites: Vec<OsrLoopSite>,
}

/// Borrowed unified view over compiled code metadata shared by both
/// runtime-JIT (`Dynamic`) and compiled-in AOT (`Static`) module backings,
/// collapsing repeated `CompiledBacking` branches into a single projection.
#[derive(Clone, Copy)]
pub(crate) struct ModuleCodeMeta<'a> {
    pub func_offsets: &'a [CodeOffset],
    pub clif_deltas: &'a [i32],
    pub traps: &'a [TrapSite],
    pub osr_sites: &'a [OsrLoopSite],
    pub fuel_in_r13: bool,
    pub epoch_preemption: bool,
    pub try_tables: &'a [TryTableEntry],
    pub try_spans: &'a [TrySpan],
    pub catch_clauses: &'a [CompiledCatchClause],
    pub stack_maps: &'a [StackMapEntry],
    pub stack_map_offsets: &'a [i32],
}

pub(crate) enum CompiledBacking {
    Dynamic(Box<DynamicCompiledData>),
    Static(&'static StaticModuleData),
}

impl CompiledBacking {
    #[inline]
    pub(crate) fn code_meta(&self) -> ModuleCodeMeta<'_> {
        match self {
            CompiledBacking::Dynamic(d) => ModuleCodeMeta {
                func_offsets: &d.func_offsets,
                clif_deltas: &d.clif_deltas,
                traps: &d.traps,
                osr_sites: &d.osr_sites,
                fuel_in_r13: d.fuel_in_r13,
                epoch_preemption: d.epoch_preemption,
                try_tables: &d.try_tables,
                try_spans: &d.try_spans,
                catch_clauses: &d.catch_clauses,
                stack_maps: &d.stack_maps,
                stack_map_offsets: &d.stack_map_offsets,
            },
            CompiledBacking::Static(s) => ModuleCodeMeta {
                func_offsets: &[],
                clif_deltas: s.clif_deltas,
                traps: s.traps,
                osr_sites: &[],
                fuel_in_r13: s.fuel_in_r13,
                epoch_preemption: s.epoch_preemption,
                try_tables: s.try_tables,
                try_spans: s.try_spans,
                catch_clauses: s.catch_clauses,
                stack_maps: s.stack_maps,
                stack_map_offsets: s.stack_map_offsets,
            },
        }
    }
}

/// Immutable compiled WebAssembly module shareable across domains and SMP cores.
///
/// Backed either by a runtime-compiled W^X [`CodeArena`] (`from_bytes` / `compile`)
/// or a zero-cold-start compiled-in ELF `.text`/`.rodata` artifact (`from_static`).
///
/// All fields are private so safe callers cannot mutate published code metadata
/// or offsets after compilation:
///
/// ```compile_fail
/// use shoken::Engine;
/// let wasm: &[u8] = &[0x00, 0x61, 0x73, 0x6d, 0x01, 0x00, 0x00, 0x00];
/// let compiled = Engine::new().compile(wasm).unwrap();
/// let _ = compiled.func_offsets;
/// ```
pub struct CompiledModule {
    arena: CodeArena,
    backing: CompiledBacking,
}

// SAFETY: `arena` is immutable RX (`Mmap` or `'static` ELF `.text`) and all
// resolved function entry pointers lie inside `arena`.
unsafe impl Send for CompiledModule {}
// SAFETY: `CompiledModule` is immutable after construction and its backing code is read-only.
unsafe impl Sync for CompiledModule {}

impl CompiledModule {
    #[inline]
    pub(crate) fn from_parts(arena: CodeArena, backing: CompiledBacking) -> Arc<Self> {
        let module = Arc::new(Self { arena, backing });
        emit_perfmap_for_module(&module);
        module
    }

    /// Returns the validated module metadata for dynamically compiled modules,
    /// or `None` for compiled-in static AOT modules.
    #[inline]
    pub fn validated(&self) -> Option<&ValidatedModule> {
        match &self.backing {
            CompiledBacking::Dynamic(d) => Some(&d.validated),
            CompiledBacking::Static(_) => None,
        }
    }

    /// Returns the number of declared imports in this module.
    #[inline]
    pub fn import_count(&self) -> usize {
        self.validated().map_or(0, |v| v.module().imports.len())
    }

    /// Returns `(module, name)` for declared import `imp_idx`.
    #[inline]
    pub fn import_name(&self, imp_idx: usize) -> Option<(&str, &str)> {
        let imp = self.validated()?.module().imports.get(imp_idx)?;
        Some((imp.module.as_str(), imp.name.as_str()))
    }

    /// Returns `(params, results)` for declared function import `imp_idx`.
    #[inline]
    pub fn import_func_sig(&self, imp_idx: usize) -> Option<(Vec<ValType>, Vec<ValType>)> {
        let m = self.validated()?.module();
        let imp = m.imports.get(imp_idx)?;
        let crate::binary::ImportDesc::Func(tidx) = imp.desc else {
            return None;
        };
        let ft = m.func_type(tidx)?;
        Some((ft.params.clone(), ft.results.clone()))
    }

    /// Returns `true` if this module is backed by a compile-time static ELF
    /// `.text`/`.rodata` artifact rather than a runtime JIT `mmap`.
    #[inline]
    pub fn is_static(&self) -> bool {
        matches!(self.backing, CompiledBacking::Static(_))
    }

    #[inline]
    pub(crate) fn backing(&self) -> &CompiledBacking {
        &self.backing
    }

    /// Returns the immutable executable code arena by shared reference.
    #[inline]
    pub fn arena(&self) -> &CodeArena {
        &self.arena
    }

    /// Returns a unified borrowed view over compiled code tables for both
    /// dynamic JIT and static AOT backings.
    #[inline]
    pub(crate) fn code_meta(&self) -> ModuleCodeMeta<'_> {
        self.backing.code_meta()
    }

    /// Returns byte offsets inside [`Self::arena`] for dynamically compiled modules.
    #[inline]
    pub fn func_offsets(&self) -> &[CodeOffset] {
        self.code_meta().func_offsets
    }

    /// Returns the executable entry pointer for `func_idx`
    /// (imports followed by locals).
    #[inline]
    pub fn func_ptr(&self, func_idx: usize) -> Option<*const u8> {
        match &self.backing {
            CompiledBacking::Dynamic(d) => d
                .func_offsets
                .get(func_idx)
                .map(|&off| self.arena.ptr_at(off)),
            CompiledBacking::Static(s) => s.func_ptr(func_idx),
        }
    }

    /// Returns signed byte deltas from each function's T1-ABI entry point to its
    /// native Cranelift `CallConv::Tail` body (`0` for T1 / imports).
    #[inline]
    pub(crate) fn clif_deltas(&self) -> &[i32] {
        self.code_meta().clif_deltas
    }

    /// Returns the sorted PC-indexed `ud2` trap table for Cranelift code.
    #[inline]
    pub(crate) fn traps(&self) -> &[TrapSite] {
        self.code_meta().traps
    }

    /// Returns baseline T1 loop OSR site descriptors (empty for Cranelift/AOT
    /// and non-Cranelift-eligible modules).
    #[inline]
    pub(crate) fn osr_sites(&self) -> &[OsrLoopSite] {
        self.code_meta().osr_sites
    }

    /// Returns `true` if this module pins live fuel in `r13` (baseline T1),
    /// or `false` if fuel lives authoritatively in `StoreRuntime.fuel_remaining` (Cranelift).
    #[inline]
    pub(crate) fn fuel_in_r13(&self) -> bool {
        self.code_meta().fuel_in_r13
    }

    #[inline]
    pub(crate) fn epoch_preemption(&self) -> bool {
        self.code_meta().epoch_preemption
    }

    /// Returns the total emitted x86-64 machine-code length in bytes.
    #[inline]
    pub fn code_len(&self) -> usize {
        self.arena.code_len()
    }

    /// Returns the total number of functions (imported stubs plus locals).
    #[inline]
    pub fn func_count(&self) -> usize {
        match &self.backing {
            CompiledBacking::Dynamic(d) => d.func_offsets.len(),
            CompiledBacking::Static(s) => s.func_count(),
        }
    }

    /// Returns the emitted x86-64 machine code bytes for function `func_idx`.
    pub fn func_machine_code(&self, func_idx: usize) -> Option<&[u8]> {
        let entry = self.func_ptr(func_idx)?;
        let deltas = self.clif_deltas();
        let delta = deltas.get(func_idx).copied().unwrap_or(0);
        let base = self.arena.base() as usize;
        let arena_end = self.arena.end();
        let start = if delta != 0 {
            entry.wrapping_offset(delta as isize) as usize
        } else {
            entry as usize
        };
        let mut end = arena_end;
        for i in 0..self.func_count() {
            let Some(p) = self.func_ptr(i) else {
                continue;
            };
            let p_addr = p as usize;
            if p_addr > start && p_addr < end {
                end = p_addr;
            }
            let d = deltas.get(i).copied().unwrap_or(0);
            if d != 0 {
                let b_addr = p.wrapping_offset(d as isize) as usize;
                if b_addr > start && b_addr < end {
                    end = b_addr;
                }
            }
        }
        if start < base || end > arena_end || end < start {
            return None;
        }
        // SAFETY: `self.arena` keeps `[base, self.arena.end())` mapped readable
        // and immutable (`PROT_READ | PROT_EXEC`) for the lifetime of `&self`,
        // and deriving the pointer via `self.arena.base().add(...)` preserves
        // strict provenance.
        Some(unsafe {
            std::slice::from_raw_parts(self.arena.base().add(start - base), end - start)
        })
    }

    /// Resolves an export by name (O(1) hash lookup for dynamic, binary search for static).
    #[inline]
    pub fn export(&self, name: &str) -> Option<(ExportKind, u32)> {
        match &self.backing {
            CompiledBacking::Dynamic(d) => d.validated.export(name),
            CompiledBacking::Static(s) => s.export(name),
        }
    }

    /// Returns total number of exports declared by this module (dynamic or static).
    #[inline]
    pub(crate) fn export_count(&self) -> usize {
        match &self.backing {
            CompiledBacking::Dynamic(d) => d.validated.module().exports.len(),
            CompiledBacking::Static(s) => s.exports.len(),
        }
    }

    /// Iterates over all declared export names in module order (dynamic or static).
    pub(crate) fn export_names(&self) -> impl Iterator<Item = &str> {
        enum ExportNamesIter<'a> {
            Dynamic(std::slice::Iter<'a, crate::binary::Export>),
            Static(std::slice::Iter<'static, crate::aot::StaticExport>),
        }
        impl<'a> Iterator for ExportNamesIter<'a> {
            type Item = &'a str;
            #[inline]
            fn next(&mut self) -> Option<Self::Item> {
                match self {
                    Self::Dynamic(it) => it.next().map(|e| e.name.as_str()),
                    Self::Static(it) => it.next().map(|e| e.name),
                }
            }
        }
        match &self.backing {
            CompiledBacking::Dynamic(d) => {
                ExportNamesIter::Dynamic(d.validated.module().exports.iter())
            }
            CompiledBacking::Static(s) => ExportNamesIter::Static(s.exports.iter()),
        }
    }

    /// Returns the number of exported memories, tables, and globals (upper bound
    /// on newly allocated dynamic resource IDs during instantiation).
    #[inline]
    pub(crate) fn resource_export_count(&self) -> usize {
        match &self.backing {
            CompiledBacking::Dynamic(d) => d
                .validated
                .module()
                .exports
                .iter()
                .filter(|e| {
                    matches!(
                        e.kind,
                        ExportKind::Memory | ExportKind::Table | ExportKind::Global
                    )
                })
                .count(),
            CompiledBacking::Static(s) => s
                .exports
                .iter()
                .filter(|e| {
                    matches!(
                        e.kind,
                        ExportKind::Memory | ExportKind::Table | ExportKind::Global
                    )
                })
                .count(),
        }
    }

    /// Returns borrowed `(params, results)` slices for `func_idx` if in range.
    #[inline]
    pub fn func_type_slices(&self, func_idx: u32) -> Option<(&[ValType], &[ValType])> {
        match &self.backing {
            CompiledBacking::Dynamic(d) => d
                .validated
                .func_type_opt(func_idx)
                .map(|ft| (ft.params.as_slice(), ft.results.as_slice())),
            CompiledBacking::Static(s) => s.func_type_slices(func_idx),
        }
    }

    /// Returns the number of declared module function types.
    #[inline]
    pub fn type_count(&self) -> usize {
        match &self.backing {
            CompiledBacking::Dynamic(d) => d.validated.module().types.len(),
            CompiledBacking::Static(s) => s.types.len(),
        }
    }

    /// Returns borrowed `(params, results)` slices for declared `type_idx` if in range.
    #[inline]
    pub fn type_slices(&self, type_idx: u32) -> Option<(&[ValType], &[ValType])> {
        match &self.backing {
            CompiledBacking::Dynamic(d) => d
                .validated
                .module()
                .func_type(type_idx)
                .map(|ft| (ft.params.as_slice(), ft.results.as_slice())),
            CompiledBacking::Static(s) => s
                .types
                .get(type_idx as usize)
                .map(|ft| (ft.params, ft.results)),
        }
    }

    /// Returns the `start` function index if declared by the module.
    #[inline]
    pub fn start(&self) -> Option<u32> {
        match &self.backing {
            CompiledBacking::Dynamic(d) => d.validated.module().start,
            CompiledBacking::Static(s) => s.start,
        }
    }

    /// Returns the number of exported functions declared by this module.
    #[inline]
    pub(crate) fn exported_func_count(&self) -> usize {
        match &self.backing {
            CompiledBacking::Dynamic(d) => d
                .validated
                .module()
                .exports
                .iter()
                .filter(|e| e.kind == ExportKind::Func)
                .count(),
            CompiledBacking::Static(s) => s
                .exports
                .iter()
                .filter(|e| e.kind == ExportKind::Func)
                .count(),
        }
    }

    /// Estimates per-instantiation heap footprint (cloned data segments plus
    /// entity metadata) for bounded dynamic instantiation accounting and fuel.
    #[inline]
    pub(crate) fn instantiation_footprint_bytes(&self) -> usize {
        match &self.backing {
            CompiledBacking::Dynamic(d) => {
                let m = d.validated.module();
                let data_bytes: usize = m.data.iter().map(|seg| seg.data.len()).sum();
                let entities = m.functions.len()
                    + m.globals.len()
                    + m.tables.len()
                    + m.memories.len()
                    + m.tags.len();
                data_bytes
                    .saturating_add(entities.saturating_mul(64))
                    .max(64)
            }
            CompiledBacking::Static(s) => s.func_count().saturating_mul(64).max(64),
        }
    }

    /// Returns the PC-indexed `try_table` entries (ordered innermost first).
    #[inline]
    pub(crate) fn try_tables(&self) -> &[TryTableEntry] {
        self.code_meta().try_tables
    }

    /// Returns the sorted disjoint PC spans pointing to innermost `try_table` entries.
    #[inline]
    pub(crate) fn try_spans(&self) -> &[TrySpan] {
        self.code_meta().try_spans
    }

    /// Returns the flat catch clause table indexed by [`TryTableEntry`].
    #[inline]
    pub(crate) fn catch_clauses(&self) -> &[CompiledCatchClause] {
        self.code_meta().catch_clauses
    }

    /// Returns the sorted PC-indexed WasmGC stack map table.
    #[inline]
    pub(crate) fn stack_maps(&self) -> &[StackMapEntry] {
        self.code_meta().stack_maps
    }

    /// Returns the flat `rbp`-relative slot offset table indexed by [`StackMapEntry`].
    #[inline]
    pub(crate) fn stack_map_offsets(&self) -> &[i32] {
        self.code_meta().stack_map_offsets
    }

    /// Looks up the live GC-traceable `rbp`-relative frame slot offsets for a
    /// safepoint return PC offset `rel_ret_pc` in O(log N) time.
    #[inline]
    pub(crate) fn find_stack_map(&self, rel_ret_pc: u32) -> Option<&[i32]> {
        let entries = self.stack_maps();
        let idx = entries
            .binary_search_by_key(&rel_ret_pc, |e| e.ret_pc)
            .ok()?;
        let entry = entries[idx];
        let start = entry.off_start as usize;
        let end = start + entry.off_len as usize;
        self.stack_map_offsets().get(start..end)
    }

    /// Finds the innermost matching catch clause for `rel_pc` and thrown store
    /// tag address `exn_tag_addr` in O(log N + nesting_depth) time via binary
    /// search on sorted disjoint [`TrySpan`]s and `parent` links.
    ///
    /// Also returns proportional fuel work units so exception unwinding meters
    /// every unwound frame, enclosing `try_table`, and checked catch clause.
    #[inline]
    pub(crate) fn find_catch(
        &self,
        rel_pc: u32,
        inst_tag_ids: &[u32],
        exn_tag_addr: u32,
    ) -> (Option<(TryTableEntry, CompiledCatchClause)>, u64) {
        let spans = self.try_spans();
        let idx = spans.partition_point(|s| s.start_pc <= rel_pc);
        if idx == 0 {
            return (None, 1);
        }
        let span = spans[idx - 1];
        if rel_pc >= span.end_pc {
            return (None, 1);
        }
        let entries = self.try_tables();
        let clauses = self.catch_clauses();
        let mut entry_idx = span.entry_idx;
        let mut work_units: u64 = 1;
        while entry_idx != u32::MAX {
            let entry = entries[entry_idx as usize];
            work_units += 1;
            let start = entry.clause_start as usize;
            let end = start + entry.clause_len as usize;
            let mut checked: u64 = 0;
            for &clause in &clauses[start..end] {
                checked += 1;
                let matched = match clause.kind {
                    CatchKind::Catch | CatchKind::CatchRef => {
                        inst_tag_ids[clause.tag_idx as usize] == exn_tag_addr
                    }
                    CatchKind::CatchAll | CatchKind::CatchAllRef => true,
                };
                if matched {
                    work_units += checked / 8;
                    return (Some((entry, clause)), work_units);
                }
            }
            work_units += checked / 8;
            entry_idx = entry.parent;
        }
        (None, work_units)
    }

    /// Wraps a compile-time static AOT module artifact generated by [`crate::aot::emit_builtin`]
    /// with zero decoding, validation, compilation, or `mmap`.
    ///
    /// # Safety
    /// `data` must have been generated by [`crate::aot::emit_builtin`] for this
    /// target, with `code_start..code_start + code_len` mapped immutable RX and
    /// `func_offsets` containing valid function entry offsets inside it.
    pub unsafe fn from_static(data: &'static StaticModuleData) -> Result<Arc<Self>, CompileError> {
        if data.abi_version != AOT_ABI_VERSION {
            return Err(CompileError::AbiVersionMismatch {
                expected: AOT_ABI_VERSION,
                found: data.abi_version,
            });
        }
        if data.func_offsets.len() != data.func_types.len() {
            return Err(CompileError::LimitExceeded(
                "static module metadata mismatch",
            ));
        }
        if data
            .func_offsets
            .iter()
            .any(|&off| (off as usize) >= data.code_len)
        {
            return Err(CompileError::LimitExceeded(
                "static module function offset out of bounds",
            ));
        }
        // SAFETY: Guaranteed by caller contract.
        let arena = unsafe { CodeArena::from_static_text(data.code_start, data.code_len) };
        let module = Arc::new(Self {
            arena,
            backing: CompiledBacking::Static(data),
        });
        emit_perfmap_for_module(&module);
        Ok(module)
    }

    /// Decodes, validates, and compiles raw WebAssembly binary bytes to x86-64-v3
    /// using [`CompileConfig::default`].
    pub fn from_bytes(bytes: &[u8]) -> Result<Arc<Self>, CompileError> {
        Self::from_bytes_with_config(bytes, CompileConfig::default())
    }

    /// Decodes, validates, and compiles raw WebAssembly binary bytes under `config`.
    pub fn from_bytes_with_config(
        bytes: &[u8],
        config: CompileConfig,
    ) -> Result<Arc<Self>, CompileError> {
        let decoded =
            decode_module_with_config(bytes, config.decode).map_err(CompileError::Decode)?;
        let validated =
            validate_module_with_config(decoded, config.decode).map_err(CompileError::Validate)?;
        Self::compile_with_config(validated, config)
    }

    /// Compiles an already-validated module into an immutable W^X [`CodeArena`]
    /// using [`CompileConfig::default`].
    pub fn compile(validated: ValidatedModule) -> Result<Arc<Self>, CompileError> {
        Self::compile_with_config(validated, CompileConfig::default())
    }

    /// Compiles an already-validated module into an immutable W^X [`CodeArena`]
    /// while enforcing `config` code-size and fixup budgets.
    pub fn compile_with_config(
        validated: ValidatedModule,
        config: CompileConfig,
    ) -> Result<Arc<Self>, CompileError> {
        let pic = compile_to_pic(&validated, config)?;
        pic.verify(validated.num_imported_funcs())
            .map_err(CompileError::Verify)?;
        let arena = CodeArena::publish(&pic.code).map_err(CompileError::Memory)?;

        let module = Arc::new(Self {
            arena,
            backing: CompiledBacking::Dynamic(Box::new(DynamicCompiledData {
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
                osr_sites: pic.osr_sites,
            })),
        });
        emit_perfmap_for_module(&module);
        Ok(module)
    }
}

/// Position-independent x86-64-v3 compilation artifact shared by both runtime
/// JIT ([`CompiledModule::compile_with_config`]) and build-time AOT (`shoken::aot`).
pub(crate) struct PicCompilation {
    pub code: Vec<u8>,
    pub func_offsets: Vec<CodeOffset>,
    pub clif_deltas: Vec<i32>,
    pub traps: Vec<TrapSite>,
    pub fuel_in_r13: bool,
    pub epoch_preemption: bool,
    pub try_tables: Vec<TryTableEntry>,
    pub try_spans: Vec<TrySpan>,
    pub catch_clauses: Vec<CompiledCatchClause>,
    pub stack_maps: Vec<StackMapEntry>,
    pub stack_map_offsets: Vec<i32>,
    pub osr_sites: Vec<OsrLoopSite>,
}

impl PicCompilation {
    /// Runs the structural x86-64-v3 native-code verifier over this PIC artifact
    /// before executable publication, caching, or AOT ELF emission.
    pub(crate) fn verify(
        &self,
        num_imported_funcs: usize,
    ) -> Result<crate::verify::VerifyStats, crate::verify::VerifyError> {
        if self.code.is_empty() && self.func_offsets.is_empty() {
            return Ok(crate::verify::VerifyStats::default());
        }
        let mut entries = Vec::with_capacity(self.func_offsets.len() * 2);
        for (i, off) in self.func_offsets.iter().enumerate() {
            entries.push(off.0);
            if let Some(&delta) = self.clif_deltas.get(i)
                && delta != 0
            {
                let clif_off = (off.0 as i64) + i64::from(delta);
                if clif_off < 0 || (clif_off as usize) >= self.code.len() {
                    return Err(crate::verify::VerifyError::MetadataOutOfBounds {
                        kind: "clif_entry",
                        offset: clif_off.max(0) as usize,
                    });
                }
                entries.push(clif_off as usize);
            }
        }
        let trap_pcs: Vec<u32> = self.traps.iter().map(|t| t.pc_off).collect();
        let stack_map_pcs: Vec<u32> = self.stack_maps.iter().map(|s| s.ret_pc).collect();
        let handler_pcs: Vec<u32> = self.catch_clauses.iter().map(|c| c.handler_pc).collect();
        let (mode, trusted_trampoline_end) = if self.fuel_in_r13 {
            let end = self
                .func_offsets
                .get(num_imported_funcs)
                .map_or(self.code.len(), |o| o.0);
            (crate::verify::VerifyMode::T1Strict, end)
        } else {
            (crate::verify::VerifyMode::Universal, 0)
        };
        let meta = crate::verify::VerifyMetadata {
            mode,
            entry_offsets: &entries,
            trap_pcs: &trap_pcs,
            stack_map_pcs: &stack_map_pcs,
            handler_pcs: &handler_pcs,
            trusted_trampoline_end,
        };
        crate::verify::verify_x64_v3(&self.code, &meta)
    }
}

struct PendingCatchClause {
    kind: CatchKind,
    tag_idx: u32,
    handler_label: Label,
    dst_base_off: i32,
    slot_stride: u8,
}

struct PendingTryTable {
    start_pc: u32,
    end_pc: u32,
    frame_bytes: u32,
    clauses: Vec<PendingCatchClause>,
}

struct PendingStackMap {
    ret_label: Label,
    offsets: Vec<i32>,
}

/// Compiles `validated` into 100% position-independent x86-64-v3 machine code
/// containing zero process-specific absolute addresses.
pub(crate) fn compile_to_pic(
    validated: &ValidatedModule,
    config: CompileConfig,
) -> Result<PicCompilation, CompileError> {
    let total_funcs = validated.func_types().len();
    let init_cap = total_funcs
        .saturating_mul(128)
        .saturating_add(256)
        .min(config.max_code_bytes.max(256));
    let mut asm = Asm::with_capacity(init_cap);
    let fuel_tramp_lbl = asm.label();
    let trap_tramp_lbl = asm.label();
    let osr_fuel_tramp_lbl = asm.label();
    let emit_osr_loops = crate::cranelift::can_compile_with_cranelift(validated);
    if total_funcs > 0 {
        emit_shared_module_trampolines(
            &mut asm,
            fuel_tramp_lbl,
            trap_tramp_lbl,
            emit_osr_loops.then_some(osr_fuel_tramp_lbl),
        );
        check_compile_budget(&asm, config)?;
    }
    let func_labels: Vec<Label> = (0..total_funcs).map(|_| asm.label()).collect();

    // 1. Emit host-import dispatch stubs (`0..num_imported_funcs`).
    for (import_idx, &label) in func_labels
        .iter()
        .enumerate()
        .take(validated.num_imported_funcs())
    {
        let params = &validated.func_type(import_idx as u32).params;
        emit_import_stub(&mut asm, label, import_idx as u32, params);
        check_compile_budget(&asm, config)?;
    }

    // 2. Emit every local function (`num_imported_funcs..total_funcs`).
    let mut pending_try_tables = Vec::new();
    let mut pending_stack_maps = Vec::new();
    let mut osr_sites = Vec::new();
    for (local_i, body) in validated.module().codes.iter().enumerate() {
        let func_idx = validated.num_imported_funcs() + local_i;
        let sig = validated.func_type(func_idx as u32);
        let layout = validated.func_layouts()[local_i];
        let mut fc = FuncCompiler {
            asm: &mut asm,
            validated,
            func_labels: &func_labels,
            fuel_tramp_lbl,
            osr_fuel_tramp_lbl,
            trap_tramp_lbl,
            func_idx: func_idx as u32,
            cur_pc: 0,
            emit_osr_loops,
            has_tail_call: body
                .body
                .iter()
                .any(|i| matches!(i, Instr::ReturnCall(_) | Instr::ReturnCallIndirect { .. })),
            sig,
            declared_locals: &body.locals,
            layout,
            frame_bytes: 0,
            vstack: OperandStack::with_capacity(layout.max_stack().min(64), layout.uses_gc()),
            gc_local_offsets: Vec::new(),
            reg_in_use: 0,
            pinned_r14: None,
            pinned_r15: None,
            save_callee_regs: false,
            ctrls: Vec::new(),
            pending_try_tables: &mut pending_try_tables,
            pending_stack_maps: &mut pending_stack_maps,
            osr_sites: &mut osr_sites,
            cold_fuel_stubs: Vec::new(),
            cold_osr_fuel_stubs: Vec::new(),
            oob_trap_lbl: None,
            config,
        };
        fc.compile_function(func_labels[func_idx], &body.body)?;
    }

    check_compile_budget(&asm, config)?;
    let mut func_offsets = Vec::with_capacity(func_labels.len());
    for &l in &func_labels {
        let off = asm
            .label_offset(l)
            .ok_or(CompileError::Assemble(AsmError::UnboundLabel))?;
        func_offsets.push(CodeOffset(off));
    }
    let mut try_tables = Vec::with_capacity(pending_try_tables.len());
    let mut catch_clauses = Vec::new();
    for pt in pending_try_tables {
        let clause_start = catch_clauses.len() as u32;
        for pc in pt.clauses {
            let handler_pc =
                asm.label_offset(pc.handler_label)
                    .ok_or(CompileError::Assemble(AsmError::UnboundLabel))? as u32;
            catch_clauses.push(CompiledCatchClause {
                kind: pc.kind,
                tag_idx: pc.tag_idx,
                handler_pc,
                dst_base_off: pc.dst_base_off,
                slot_stride: pc.slot_stride,
            });
        }
        try_tables.push(TryTableEntry {
            start_pc: pt.start_pc,
            end_pc: pt.end_pc,
            frame_bytes: pt.frame_bytes,
            clause_start,
            clause_len: (catch_clauses.len() as u32) - clause_start,
            parent: u32::MAX,
        });
    }
    let try_spans = build_try_index(&mut try_tables);

    let mut resolved_maps: Vec<(u32, Vec<i32>)> = Vec::with_capacity(pending_stack_maps.len());
    for pm in pending_stack_maps {
        let ret_pc = asm
            .label_offset(pm.ret_label)
            .ok_or(CompileError::Assemble(AsmError::UnboundLabel))? as u32;
        resolved_maps.push((ret_pc, pm.offsets));
    }
    resolved_maps.sort_unstable_by_key(|&(pc, _)| pc);
    let mut stack_maps = Vec::with_capacity(resolved_maps.len());
    let mut stack_map_offsets = Vec::new();
    for (ret_pc, offsets) in resolved_maps {
        let off_start = stack_map_offsets.len() as u32;
        let off_len = offsets.len() as u32;
        stack_map_offsets.extend_from_slice(&offsets);
        stack_maps.push(StackMapEntry {
            ret_pc,
            off_start,
            off_len,
        });
    }

    let code = asm.try_into_bytes().map_err(CompileError::Assemble)?;
    Ok(PicCompilation {
        code,
        func_offsets,
        clif_deltas: Vec::new(),
        traps: Vec::new(),
        fuel_in_r13: true,
        epoch_preemption: false,
        try_tables,
        try_spans,
        catch_clauses,
        stack_maps,
        stack_map_offsets,
        osr_sites,
    })
}

/// Populates immediate enclosing `parent` indices on `try_tables` and builds
/// the sorted, non-overlapping [`TrySpan`] index for O(log N) catch lookup.
///
/// `try_tables` must be in post-order (innermost closed before outer), so when
/// two nested `try_table`s share identical `[start_pc, end_pc)`, the outer has
/// the larger index.
fn build_try_index(try_tables: &mut [TryTableEntry]) -> Vec<TrySpan> {
    let mut order: Vec<u32> = try_tables
        .iter()
        .enumerate()
        .filter_map(|(i, e)| (e.start_pc < e.end_pc).then_some(i as u32))
        .collect();
    // Sort outer-before-inner: start_pc ASC, end_pc DESC, post-order idx DESC.
    order.sort_unstable_by(|&a, &b| {
        let ea = try_tables[a as usize];
        let eb = try_tables[b as usize];
        ea.start_pc
            .cmp(&eb.start_pc)
            .then_with(|| eb.end_pc.cmp(&ea.end_pc))
            .then_with(|| b.cmp(&a))
    });

    let mut spans = Vec::with_capacity(order.len() * 2);
    let mut active: Vec<u32> = Vec::new();
    let mut cursor: u32 = 0;

    for idx in order {
        let s = try_tables[idx as usize].start_pc;
        while let Some(&top) = active.last() {
            let top_end = try_tables[top as usize].end_pc;
            if top_end <= s {
                if cursor < top_end {
                    spans.push(TrySpan {
                        start_pc: cursor,
                        end_pc: top_end,
                        entry_idx: top,
                    });
                    cursor = top_end;
                }
                active.pop();
            } else {
                break;
            }
        }
        if let Some(&top) = active.last() {
            if cursor < s {
                spans.push(TrySpan {
                    start_pc: cursor,
                    end_pc: s,
                    entry_idx: top,
                });
            }
            try_tables[idx as usize].parent = top;
        } else {
            try_tables[idx as usize].parent = u32::MAX;
        }
        cursor = s;
        active.push(idx);
    }

    while let Some(top) = active.pop() {
        let top_end = try_tables[top as usize].end_pc;
        if cursor < top_end {
            spans.push(TrySpan {
                start_pc: cursor,
                end_pc: top_end,
                entry_idx: top,
            });
            cursor = top_end;
        }
    }
    spans
}

fn check_compile_budget(asm: &Asm, config: CompileConfig) -> Result<(), CompileError> {
    let max_code = config.max_code_bytes.min(i32::MAX as usize);
    if asm.pos() > max_code {
        return Err(CompileError::LimitExceeded("emitted code size"));
    }
    if asm.fixup_count() > config.max_fixups {
        return Err(CompileError::LimitExceeded("branch fixups"));
    }
    Ok(())
}

/// Emits a 100% position-independent indirect call to a runtime helper stored
/// in `VmCtx.helpers` at byte offset `helper_offset`.
#[inline]
fn emit_call_helper(asm: &mut Asm, helper_offset: usize) {
    asm.load64(Reg::Rax, VMCTX, offset_of!(VmCtx, helpers) as i32);
    asm.load64(Reg::Rax, Reg::Rax, helper_offset as i32);
    asm.call_r(Reg::Rax);
}

pub(crate) fn emit_import_stub(
    asm: &mut Asm,
    label: Label,
    import_idx: u32,
    param_tys: &[ValType],
) {
    asm.bind(label);
    let host_lbl = asm.label();

    // Load ResolvedFunc entry for `import_idx` (32 bytes per entry).
    asm.load64(Reg::R10, VMCTX, offset_of!(VmCtx, import_targets) as i32);
    let base_off = (import_idx as i32) * (size_of::<ResolvedFunc>() as i32);
    asm.load64(
        Reg::Rax,
        Reg::R10,
        base_off + offset_of!(ResolvedFunc, vmctx) as i32,
    );
    asm.test_rr64(Reg::Rax, Reg::Rax);
    asm.jcc(Cc::E, host_lbl);

    // Imported WASM function: switch VmCtx + MEM0 and tail-jump directly (O(1) stack).
    asm.load64(
        Reg::R11,
        Reg::R10,
        base_off + offset_of!(ResolvedFunc, entry_ptr) as i32,
    );
    asm.load64(
        MEM0,
        Reg::R10,
        base_off + offset_of!(ResolvedFunc, mem0_base) as i32,
    );
    asm.mov_rr64(VMCTX, Reg::Rax);
    asm.jmp_r(Reg::R11);

    // Imported Host function: align stack, spill scalar reg args (v128 args are already in call_args), sync fuel, call `rt_call_host`.
    asm.bind(host_lbl);
    asm.push(Reg::Rbp);
    asm.mov_rr64(Reg::Rbp, Reg::Rsp);

    asm.load32(
        Reg::Rax,
        Reg::R10,
        base_off + offset_of!(ResolvedFunc, func_addr) as i32,
    );
    asm.load64(Reg::R10, VMCTX, offset_of!(VmCtx, store_rt) as i32);
    asm.load64(
        Reg::R11,
        Reg::R10,
        offset_of!(StoreRuntime, call_args) as i32,
    );
    for (i, (&ty, &reg)) in param_tys.iter().zip(ARG_REGS.iter()).enumerate() {
        if ty != ValType::V128 {
            asm.store64(Reg::R11, (i as i32) * 16, reg);
        }
    }

    asm.store64(
        Reg::R10,
        offset_of!(StoreRuntime, fuel_remaining) as i32,
        FUEL,
    );

    // Call `rt_call_host(vmctx, func_addr, caller_rbp, caller_ret_pc, is_ret=1) -> primary_ret_in_rax`.
    asm.mov_rr64(Reg::Rdi, VMCTX);
    asm.mov_rr64(Reg::Rsi, Reg::Rax);
    asm.load64(Reg::Rdx, Reg::Rbp, 0);
    asm.load64(Reg::Rcx, Reg::Rbp, 8);
    asm.mov_ri32(Reg::R8, 1);
    emit_call_helper(asm, offset_of!(RuntimeHelpers, call_host));

    asm.load64(Reg::R10, VMCTX, offset_of!(VmCtx, store_rt) as i32);
    asm.load64(
        FUEL,
        Reg::R10,
        offset_of!(StoreRuntime, fuel_remaining) as i32,
    );

    asm.pop(Reg::Rbp);
    asm.ret();
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum CtrlKind {
    Func,
    Block,
    Loop,
    If,
    Else,
    TryTable,
}

struct TryTableState {
    start_pc: u32,
    clauses: Vec<PendingCatchClause>,
}

struct CtrlEntry {
    kind: CtrlKind,
    block_type: BlockType,
    param_arity: usize,
    result_arity: usize,
    base_height: usize,
    entry_label: Label,
    end_label: Label,
    else_label: Option<Label>,
    try_state: Option<TryTableState>,
    unreachable: bool,
    branched_to: bool,
}

/// Allocatable volatile GPR pool for T1 virtual operand stack caching.
const ALLOC_REGS: [Reg; 9] = [
    Reg::Rax,
    Reg::Rcx,
    Reg::Rdx,
    Reg::Rsi,
    Reg::Rdi,
    Reg::R8,
    Reg::R9,
    Reg::R10,
    Reg::R11,
];

#[inline]
const fn reg_bit(r: Reg) -> u16 {
    1u16 << (r as u8)
}

/// Location of one virtual operand stack entry in the T1 register cache.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum VSlot {
    /// Materialized in its canonical stack frame slot `[rbp + stack_off(idx)]`.
    Slot,
    /// Cached in a volatile GPR from `ALLOC_REGS`.
    Reg(Reg),
    /// Lazy unmaterialized 32-bit integer constant (or f32 bits).
    Imm32(i32),
    /// Lazy unmaterialized 64-bit integer constant (or f64 bits / null ref).
    Imm64(i64),
    /// Lazy reference to a scalar local (pinned in `r14`/`r15` or `[rbp + local_off]`).
    Local(u32),
}

impl CtrlEntry {
    fn branch_target(&self) -> (Label, usize) {
        match self.kind {
            CtrlKind::Loop => (self.entry_label, self.param_arity),
            _ => (self.end_label, self.result_arity),
        }
    }
}

/// Emits two shared per-module PIC trampolines at the base of the code arena:
///
/// 1. `fuel_tramp_lbl` (`PreserveAll` for all 9 volatile GPRs + `xmm0..xmm7`):
///    invoked via 5-byte `call rel32` from out-of-line cold fuel stubs so hot
///    prologues and loop headers stay compact (10 bytes) and loop-resident
///    registers survive slice refills without hot-path spills.
/// 2. `trap_tramp_lbl`: expects `TrapCode` in `esi`, reconciles live `FUEL`
///    into `store_rt.fuel_remaining`, sets `rdi = VMCTX`, and calls `rt_trap`.
fn emit_shared_module_trampolines(
    asm: &mut Asm,
    fuel_tramp_lbl: Label,
    trap_tramp_lbl: Label,
    osr_fuel_tramp_lbl: Option<Label>,
) {
    // 1. PreserveAll fuel refill trampoline.
    // Entered via `call` from a 16-byte-aligned function frame (`rsp % 16 == 8`).
    // Pushing 9 volatile GPRs (72 bytes) restores 16-byte alignment (`8 + 72 = 80`).
    const VOLATILE_XMMS: [Xmm; 8] = [
        Xmm::Xmm0,
        Xmm::Xmm1,
        Xmm::Xmm2,
        Xmm::Xmm3,
        Xmm::Xmm4,
        Xmm::Xmm5,
        Xmm::Xmm6,
        Xmm::Xmm7,
    ];

    asm.bind(fuel_tramp_lbl);
    for &r in &ALLOC_REGS {
        asm.push(r);
    }
    asm.sub_ri64(Reg::Rsp, 128);
    for (i, &x) in VOLATILE_XMMS.iter().enumerate() {
        asm.movdqu_mx(Reg::Rsp, (i as i32) * 16, x);
    }
    asm.mov_rr64(Reg::Rdi, VMCTX);
    emit_call_helper(asm, offset_of!(RuntimeHelpers, fuel_check));
    asm.mov_rr64(FUEL, Reg::Rax);
    for (i, &x) in VOLATILE_XMMS.iter().enumerate() {
        asm.movdqu_xm(x, Reg::Rsp, (i as i32) * 16);
    }
    asm.add_ri64(Reg::Rsp, 128);
    for &r in ALLOC_REGS.iter().rev() {
        asm.pop(r);
    }
    asm.ret();

    // 2. Shared trap trampoline (`esi` holds `TrapCode as u32`, `rsp % 16 == 0`).
    asm.bind(trap_tramp_lbl);
    asm.load64(Reg::R10, VMCTX, offset_of!(VmCtx, store_rt) as i32);
    asm.store64(
        Reg::R10,
        offset_of!(StoreRuntime, fuel_remaining) as i32,
        FUEL,
    );
    asm.mov_rr64(Reg::Rdi, VMCTX);
    emit_call_helper(asm, offset_of!(RuntimeHelpers, trap));

    // 3. Optional OSR loop-fuel tail-dispatch trampoline (entered via `call`
    //    from a 16-byte-aligned T1 cold loop stub with all volatile regs dead).
    if let Some(osr_lbl) = osr_fuel_tramp_lbl {
        asm.bind(osr_lbl);
        asm.load64(Reg::R11, VMCTX, offset_of!(VmCtx, helpers) as i32);
        asm.load64(
            Reg::R11,
            Reg::R11,
            offset_of!(RuntimeHelpers, loop_fuel_check) as i32,
        );
        asm.jmp_r(Reg::R11);
    }
}

#[derive(Clone, Copy)]
enum MemLoadKind {
    U8,
    U16,
    U32,
    U64,
    S8_32,
    S16_32,
    S8_64,
    S16_64,
    S32_64,
}

impl MemLoadKind {
    #[inline]
    const fn width(self) -> u32 {
        match self {
            MemLoadKind::U8 | MemLoadKind::S8_32 | MemLoadKind::S8_64 => 1,
            MemLoadKind::U16 | MemLoadKind::S16_32 | MemLoadKind::S16_64 => 2,
            MemLoadKind::U32 | MemLoadKind::S32_64 => 4,
            MemLoadKind::U64 => 8,
        }
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum IntBinOp {
    Add,
    Sub,
    Mul,
    And,
    Or,
    Xor,
    Shl,
    ShrS,
    ShrU,
    Rotl,
    Rotr,
}

impl IntBinOp {
    #[inline]
    const fn is_commutative(self) -> bool {
        matches!(
            self,
            IntBinOp::Add | IntBinOp::Mul | IntBinOp::And | IntBinOp::Or | IntBinOp::Xor
        )
    }

    #[inline]
    const fn is_shift(self) -> bool {
        matches!(
            self,
            IntBinOp::Shl | IntBinOp::ShrS | IntBinOp::ShrU | IntBinOp::Rotl | IntBinOp::Rotr
        )
    }

    #[inline]
    fn fold32(self, a: i32, b: i32) -> i32 {
        match self {
            IntBinOp::Add => a.wrapping_add(b),
            IntBinOp::Sub => a.wrapping_sub(b),
            IntBinOp::Mul => a.wrapping_mul(b),
            IntBinOp::And => a & b,
            IntBinOp::Or => a | b,
            IntBinOp::Xor => a ^ b,
            IntBinOp::Shl => a.wrapping_shl(b as u32),
            IntBinOp::ShrS => a.wrapping_shr(b as u32),
            IntBinOp::ShrU => ((a as u32).wrapping_shr(b as u32)) as i32,
            IntBinOp::Rotl => (a as u32).rotate_left((b as u32) & 31) as i32,
            IntBinOp::Rotr => (a as u32).rotate_right((b as u32) & 31) as i32,
        }
    }

    #[inline]
    fn fold64(self, a: i64, b: i64) -> i64 {
        match self {
            IntBinOp::Add => a.wrapping_add(b),
            IntBinOp::Sub => a.wrapping_sub(b),
            IntBinOp::Mul => a.wrapping_mul(b),
            IntBinOp::And => a & b,
            IntBinOp::Or => a | b,
            IntBinOp::Xor => a ^ b,
            IntBinOp::Shl => a.wrapping_shl(b as u32),
            IntBinOp::ShrS => a.wrapping_shr(b as u32),
            IntBinOp::ShrU => ((a as u64).wrapping_shr(b as u32)) as i64,
            IntBinOp::Rotl => (a as u64).rotate_left((b as u32) & 63) as i64,
            IntBinOp::Rotr => (a as u64).rotate_right((b as u32) & 63) as i64,
        }
    }
}

enum FusedBranch {
    BrIf(Label),
    If {
        block_type: BlockType,
        else_lbl: Label,
        end_lbl: Label,
        param_arity: usize,
        result_arity: usize,
    },
}

/// Virtual operand stack keeping per-slot register locations and WasmGC
/// traceability flags strictly synchronized.
struct OperandStack {
    slots: Vec<VSlot>,
    gc: Vec<bool>,
    track_gc: bool,
}

impl OperandStack {
    fn with_capacity(cap: usize, track_gc: bool) -> Self {
        Self {
            slots: Vec::with_capacity(cap),
            gc: Vec::with_capacity(if track_gc { cap } else { 0 }),
            track_gc,
        }
    }

    #[inline]
    fn len(&self) -> usize {
        self.slots.len()
    }

    #[inline]
    fn first(&self) -> Option<&VSlot> {
        self.slots.first()
    }

    #[cfg(debug_assertions)]
    #[inline]
    fn slots(&self) -> &[VSlot] {
        &self.slots
    }

    #[inline]
    fn get(&self, idx: usize) -> VSlot {
        self.slots[idx]
    }

    #[inline]
    fn set(&mut self, idx: usize, slot: VSlot) {
        self.slots[idx] = slot;
    }

    #[inline]
    fn contains(&self, slot: &VSlot) -> bool {
        self.slots.contains(slot)
    }

    #[inline]
    fn is_gc(&self, idx: usize) -> bool {
        self.track_gc && self.gc[idx]
    }

    #[inline]
    fn set_gc(&mut self, idx: usize, is_gc: bool) {
        if self.track_gc {
            self.gc[idx] = is_gc;
        }
    }

    #[inline]
    fn top_gc(&self) -> bool {
        self.track_gc && self.gc.last().copied().unwrap_or(false)
    }

    #[inline]
    fn set_top_gc(&mut self, is_gc: bool) {
        if self.track_gc
            && let Some(top) = self.gc.last_mut()
        {
            *top = is_gc;
        }
    }

    #[inline]
    fn push(&mut self, slot: VSlot, is_gc: bool) {
        self.slots.push(slot);
        if self.track_gc {
            self.gc.push(is_gc);
        }
    }

    #[inline]
    fn pop(&mut self) -> (VSlot, usize, bool) {
        let idx = self.slots.len() - 1;
        let slot = self.slots.pop().expect("validated non-empty stack");
        let is_gc = if self.track_gc {
            self.gc.pop().expect("synced operand stack GC flags")
        } else {
            false
        };
        (slot, idx, is_gc)
    }

    #[inline]
    fn truncate(&mut self, len: usize) {
        self.slots.truncate(len);
        if self.track_gc {
            self.gc.truncate(len);
        }
    }

    /// Clears slots on unreachable entry while retaining outer GC prefix flags
    /// up to `base_height` so the enclosing `else`/`end` restores them cleanly.
    #[inline]
    fn enter_unreachable(&mut self, base_height: usize) {
        self.slots.clear();
        if self.track_gc {
            self.gc.truncate(base_height);
        }
    }

    /// Resets the stack to `base_height` outer slots followed by `arity`
    /// canonical `VSlot::Slot` entries with the provided GC flags.
    fn reset_block(
        &mut self,
        base_height: usize,
        arity: usize,
        new_gc: impl Iterator<Item = bool>,
    ) {
        self.slots.clear();
        self.slots.resize(base_height + arity, VSlot::Slot);
        if self.track_gc {
            self.gc.truncate(base_height);
            self.gc.extend(new_gc);
            debug_assert_eq!(self.gc.len(), self.slots.len());
        }
    }

    #[cfg(debug_assertions)]
    fn is_synced(&self) -> bool {
        !self.track_gc || self.gc.len() == self.slots.len()
    }
}

struct FuncCompiler<'a> {
    asm: &'a mut Asm,
    validated: &'a ValidatedModule,
    func_labels: &'a [Label],
    fuel_tramp_lbl: Label,
    osr_fuel_tramp_lbl: Label,
    trap_tramp_lbl: Label,
    func_idx: u32,
    cur_pc: u32,
    emit_osr_loops: bool,
    has_tail_call: bool,
    sig: &'a FuncType,
    declared_locals: &'a [ValType],
    layout: FuncLayout,
    frame_bytes: u32,
    vstack: OperandStack,
    gc_local_offsets: Vec<i32>,
    reg_in_use: u16,
    pinned_r14: Option<u32>,
    pinned_r15: Option<u32>,
    save_callee_regs: bool,
    ctrls: Vec<CtrlEntry>,
    pending_try_tables: &'a mut Vec<PendingTryTable>,
    pending_stack_maps: &'a mut Vec<PendingStackMap>,
    osr_sites: &'a mut Vec<OsrLoopSite>,
    cold_fuel_stubs: Vec<(Label, Label)>,
    cold_osr_fuel_stubs: Vec<(Label, Label, u32)>,
    oob_trap_lbl: Option<Label>,
    config: CompileConfig,
}

mod calls;
mod func;
mod gc;
#[cfg(test)]
mod ops_tests;
mod perfmap;
mod scalar;
mod simd;
#[cfg(test)]
mod tests;
