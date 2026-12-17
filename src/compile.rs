//! Single-pass WebAssembly Core 3.0 to x86-64-v3 baseline JIT compiler.
//!
//! Translates a [`ValidatedModule`] directly into native x86-64-v3 machine
//! code using [`crate::x64::Asm`] and publishes it into an immutable W^X
//! [`CodeArena`]. There is no bytecode interpreter layer.

use std::collections::{HashMap, HashSet};
use std::fs::{File, OpenOptions};
use std::io::Write as _;
use std::mem::{offset_of, size_of};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, OnceLock};

use crate::aot::{AOT_ABI_VERSION, StaticModuleData};
use crate::binary::{
    BlockType, CatchClause, DecodeConfig, ExportKind, FuncType, GcInstr, ImportDesc, Instr, MemArg,
    RefType, SimdInstr, StorageType, ValType, decode_module_with_config,
};
use crate::gc::{TAG_I31, storage_may_hold_gc_ref};
use crate::memory::{CodeArena, CodeOffset, MemoryError};
use crate::runtime::{
    FuncTableEntry, MemoryView, NULL_REF, ResolvedFunc, RuntimeHelpers, StoreRuntime, TableView,
    VmCtx, encode_heap_type_imm,
};
use crate::simd::{SimdBinOp, SimdShiftOp, SimdUnOp};
use crate::trap::TrapCode;
use crate::types::CanonStorageType;
use crate::validate::{FuncLayout, ValidatedModule, validate_module_with_config};
use crate::x64::{Asm, AsmError, Cc, Label, Reg, RoundMode, Xmm};

/// SysV argument registers used for the first 6 WASM call parameters.
const ARG_REGS: [Reg; 6] = [Reg::Rdi, Reg::Rsi, Reg::Rdx, Reg::Rcx, Reg::R8, Reg::R9];

/// Pinned VM context register (callee-saved).
const VMCTX: Reg = Reg::Rbx;
/// Pinned memory 0 base register (callee-saved).
const MEM0: Reg = Reg::R12;
/// Pinned remaining slice-fuel register (callee-saved).
const FUEL: Reg = Reg::R13;

/// Runtime debug flags parsed once from `SHO_DEBUG` (comma-separated).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct DebugFlags {
    /// Write Linux `perf` JIT symbol map entries to `/tmp/perf-<pid>.map`.
    perfmap: bool,
}

fn parse_debug_flags(raw: &str) -> Result<DebugFlags, String> {
    let mut flags = DebugFlags::default();
    for token in raw.split(',').map(str::trim).filter(|s| !s.is_empty()) {
        match token {
            "perfmap" => flags.perfmap = true,
            other => {
                return Err(format!(
                    "unknown SHO_DEBUG flag {other:?} (expected: perfmap)"
                ));
            }
        }
    }
    Ok(flags)
}

fn debug_flags() -> &'static DebugFlags {
    static FLAGS: OnceLock<DebugFlags> = OnceLock::new();
    FLAGS.get_or_init(|| match std::env::var("SHO_DEBUG") {
        Ok(raw) => match parse_debug_flags(&raw) {
            Ok(f) => f,
            Err(msg) => panic!("{msg}"),
        },
        Err(_) => DebugFlags::default(),
    })
}

struct PerfMapWriter {
    file: File,
    emitted_static_bases: HashSet<usize>,
}

fn perfmap_writer() -> Option<&'static Mutex<PerfMapWriter>> {
    static WRITER: OnceLock<Option<Mutex<PerfMapWriter>>> = OnceLock::new();
    WRITER
        .get_or_init(|| {
            if !debug_flags().perfmap {
                return None;
            }
            let path = format!("/tmp/perf-{}.map", std::process::id());
            let file = OpenOptions::new()
                .create(true)
                .append(true)
                .open(&path)
                .ok()?;
            Some(Mutex::new(PerfMapWriter {
                file,
                emitted_static_bases: HashSet::new(),
            }))
        })
        .as_ref()
}

fn sanitize_perfmap_symbol(sym: &str) -> String {
    sym.chars()
        .map(|c| {
            if c.is_ascii_whitespace() || c.is_control() {
                '_'
            } else {
                c
            }
        })
        .collect()
}

fn format_perfmap_line(addr: usize, len: usize, symbol: &str) -> String {
    format!("{addr:x} {len:x} {}\n", sanitize_perfmap_symbol(symbol))
}

fn next_perfmap_mod_seq() -> u64 {
    static SEQ: AtomicU64 = AtomicU64::new(1);
    SEQ.fetch_add(1, Ordering::Relaxed)
}

fn emit_perfmap_for_module(module: &CompiledModule) {
    let Some(writer_lock) = perfmap_writer() else {
        return;
    };
    let Ok(mut writer) = writer_lock.lock() else {
        return;
    };
    let is_static = matches!(module.backing, CompiledBacking::Static(_));
    let base = module.arena.base() as usize;
    if is_static && !writer.emitted_static_bases.insert(base) {
        return;
    }

    let seq = next_perfmap_mod_seq();
    let prefix = if is_static { "sho_aot" } else { "sho_jit" };
    let ptrs = module.func_ptrs();
    let code_end = module.arena.end();

    // Build per-function display names: prefer export name, then WASM `"name"`
    // custom section name, then import `mod.name`, else `fn_<idx>`.
    let mut names: HashMap<u32, String> = HashMap::new();
    match &module.backing {
        CompiledBacking::Dynamic(d) => {
            let m = d.validated.module();
            let mut imp_func_idx = 0u32;
            for imp in &m.imports {
                if matches!(imp.desc, ImportDesc::Func(_)) {
                    names.insert(imp_func_idx, format!("imp_{}.{}", imp.module, imp.name));
                    imp_func_idx += 1;
                }
            }
            for (idx, name) in &m.func_names {
                names.insert(*idx, name.clone());
            }
            for exp in &m.exports {
                if exp.kind == ExportKind::Func {
                    names.insert(exp.index, exp.name.clone());
                }
            }
        }
        CompiledBacking::Static(s) => {
            for (imp_func_idx, imp) in s.imports.iter().enumerate() {
                names.insert(
                    imp_func_idx as u32,
                    format!("imp_{}.{}", imp.module, imp.name),
                );
            }
            for exp in s.exports {
                if exp.kind == ExportKind::Func {
                    names.insert(exp.index, exp.name.to_owned());
                }
            }
        }
    }

    for (i, &ptr) in ptrs.iter().enumerate() {
        let start = ptr as usize;
        let end = ptrs
            .get(i + 1)
            .map_or(code_end, |&next_ptr| next_ptr as usize);
        let len = end.saturating_sub(start);
        if len == 0 {
            continue;
        }
        let label = match names.get(&(i as u32)) {
            Some(n) => format!("{prefix}#{seq}::{n}"),
            None => format!("{prefix}#{seq}::fn_{i}"),
        };
        let line = format_perfmap_line(start, len, &label);
        let _ = writer.file.write_all(line.as_bytes());
    }
    let _ = writer.file.flush();
}

/// Default hard cap on emitted x86-64 machine code per compiled module (64 MiB).
pub const DEFAULT_MAX_CODE_BYTES: usize = 64 * 1024 * 1024;

/// Default hard cap on pending branch/table fixups per compiled module.
pub const DEFAULT_MAX_FIXUPS: usize = 1_000_000;

/// Resource limits applied across decoding, validation, and x86-64 emission.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CompileConfig {
    pub decode: DecodeConfig,
    pub max_code_bytes: usize,
    pub max_fixups: usize,
}

impl Default for CompileConfig {
    fn default() -> Self {
        Self {
            decode: DecodeConfig::default(),
            max_code_bytes: DEFAULT_MAX_CODE_BYTES,
            max_fixups: DEFAULT_MAX_FIXUPS,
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

pub(crate) struct DynamicCompiledData {
    pub validated: ValidatedModule,
    pub func_offsets: Vec<CodeOffset>,
    pub func_ptrs: Box<[*const u8]>,
    pub type_canon_ids: Vec<u32>,
    pub func_canon_types: Vec<u32>,
    pub try_tables: Vec<TryTableEntry>,
    pub try_spans: Vec<TrySpan>,
    pub catch_clauses: Vec<CompiledCatchClause>,
    pub stack_maps: Vec<StackMapEntry>,
    pub stack_map_offsets: Vec<i32>,
}

pub(crate) enum CompiledBacking {
    Dynamic(Box<DynamicCompiledData>),
    Static(&'static StaticModuleData),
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
/// use shoken::binary::Module as AstModule;
/// use shoken::validate::validate_module;
/// use shoken::Module;
/// let compiled = Module::compile(validate_module(AstModule::default()).unwrap()).unwrap();
/// let _ = compiled.func_offsets;
/// ```
pub struct CompiledModule {
    arena: CodeArena,
    backing: CompiledBacking,
}

// SAFETY: `arena` is immutable RX (`Mmap` or `'static` ELF `.text`) and
// `func_ptrs` points exclusively into `arena`.
unsafe impl Send for CompiledModule {}
unsafe impl Sync for CompiledModule {}

impl CompiledModule {
    /// Returns the validated module metadata for dynamically compiled modules,
    /// or `None` for compiled-in static AOT modules.
    #[inline]
    pub fn validated(&self) -> Option<&ValidatedModule> {
        match &self.backing {
            CompiledBacking::Dynamic(d) => Some(&d.validated),
            CompiledBacking::Static(_) => None,
        }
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

    /// Returns byte offsets inside [`Self::arena`] for dynamically compiled modules.
    #[inline]
    pub fn func_offsets(&self) -> &[CodeOffset] {
        match &self.backing {
            CompiledBacking::Dynamic(d) => &d.func_offsets,
            CompiledBacking::Static(_) => &[],
        }
    }

    /// Returns canonical structural type IDs per declared module type (dynamic modules).
    #[inline]
    pub fn type_canon_ids(&self) -> &[u32] {
        match &self.backing {
            CompiledBacking::Dynamic(d) => &d.type_canon_ids,
            CompiledBacking::Static(_) => &[],
        }
    }

    /// Returns canonical structural type IDs per function (imported + local).
    #[inline]
    pub fn func_canon_types(&self) -> &[u32] {
        match &self.backing {
            CompiledBacking::Dynamic(d) => &d.func_canon_types,
            CompiledBacking::Static(s) => s.func_canon_types,
        }
    }

    /// Returns precomputed executable entry pointers for all functions
    /// (imports followed by locals).
    #[inline]
    pub fn func_ptrs(&self) -> &[*const u8] {
        match &self.backing {
            CompiledBacking::Dynamic(d) => &d.func_ptrs,
            CompiledBacking::Static(s) => s.func_ptrs(),
        }
    }

    /// Returns the total emitted x86-64 machine-code length in bytes.
    #[inline]
    pub fn code_len(&self) -> usize {
        self.arena.code_len()
    }

    /// Returns the total number of functions (imported stubs plus locals).
    #[inline]
    pub fn func_count(&self) -> usize {
        self.func_ptrs().len()
    }

    /// Returns the emitted x86-64 machine code bytes for function `func_idx`.
    pub fn func_machine_code(&self, func_idx: usize) -> Option<&[u8]> {
        let ptrs = self.func_ptrs();
        let start = *ptrs.get(func_idx)? as usize;
        let end = ptrs
            .get(func_idx + 1)
            .map_or(self.arena.end(), |&p| p as usize);
        let base = self.arena.base() as usize;
        if start < base || end > self.arena.end() || end < start {
            return None;
        }
        // SAFETY: `self.arena` keeps `[base, self.arena.end())` mapped readable
        // and immutable (`PROT_READ | PROT_EXEC`) for the lifetime of `&self`.
        Some(unsafe { std::slice::from_raw_parts(start as *const u8, end - start) })
    }

    /// Resolves an export by name (O(1) hash lookup for dynamic, binary search for static).
    #[inline]
    pub fn export(&self, name: &str) -> Option<(ExportKind, u32)> {
        match &self.backing {
            CompiledBacking::Dynamic(d) => d.validated.export(name),
            CompiledBacking::Static(s) => s.export(name),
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
            CompiledBacking::Static(s) => s.func_count.saturating_mul(64).max(64),
        }
    }

    /// Returns the PC-indexed `try_table` entries (ordered innermost first).
    #[inline]
    pub(crate) fn try_tables(&self) -> &[TryTableEntry] {
        match &self.backing {
            CompiledBacking::Dynamic(d) => &d.try_tables,
            CompiledBacking::Static(s) => s.try_tables,
        }
    }

    /// Returns the sorted disjoint PC spans pointing to innermost `try_table` entries.
    #[inline]
    pub(crate) fn try_spans(&self) -> &[TrySpan] {
        match &self.backing {
            CompiledBacking::Dynamic(d) => &d.try_spans,
            CompiledBacking::Static(s) => s.try_spans,
        }
    }

    /// Returns the flat catch clause table indexed by [`TryTableEntry`].
    #[inline]
    pub(crate) fn catch_clauses(&self) -> &[CompiledCatchClause] {
        match &self.backing {
            CompiledBacking::Dynamic(d) => &d.catch_clauses,
            CompiledBacking::Static(s) => s.catch_clauses,
        }
    }

    /// Returns the sorted PC-indexed WasmGC stack map table.
    #[inline]
    pub(crate) fn stack_maps(&self) -> &[StackMapEntry] {
        match &self.backing {
            CompiledBacking::Dynamic(d) => &d.stack_maps,
            CompiledBacking::Static(s) => s.stack_maps,
        }
    }

    /// Returns the flat `rbp`-relative slot offset table indexed by [`StackMapEntry`].
    #[inline]
    pub(crate) fn stack_map_offsets(&self) -> &[i32] {
        match &self.backing {
            CompiledBacking::Dynamic(d) => &d.stack_map_offsets,
            CompiledBacking::Static(s) => s.stack_map_offsets,
        }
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
    /// `func_ptrs_ptr` containing `func_count` valid entry pointers into it.
    pub unsafe fn from_static(data: &'static StaticModuleData) -> Result<Arc<Self>, CompileError> {
        if data.abi_version != AOT_ABI_VERSION {
            return Err(CompileError::AbiVersionMismatch {
                expected: AOT_ABI_VERSION,
                found: data.abi_version,
            });
        }
        if data.func_count != data.func_types.len()
            || data.func_count != data.func_canon_types.len()
        {
            return Err(CompileError::LimitExceeded(
                "static module metadata mismatch",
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
        let arena = CodeArena::publish(&pic.code).map_err(CompileError::Memory)?;
        let func_ptrs: Box<[*const u8]> = pic
            .func_offsets
            .iter()
            .map(|&off| arena.ptr_at(off))
            .collect();

        let module = Arc::new(Self {
            arena,
            backing: CompiledBacking::Dynamic(Box::new(DynamicCompiledData {
                validated,
                func_offsets: pic.func_offsets,
                func_ptrs,
                type_canon_ids: pic.type_canon_ids,
                func_canon_types: pic.func_canon_types,
                try_tables: pic.try_tables,
                try_spans: pic.try_spans,
                catch_clauses: pic.catch_clauses,
                stack_maps: pic.stack_maps,
                stack_map_offsets: pic.stack_map_offsets,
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
    pub type_canon_ids: Vec<u32>,
    pub func_canon_types: Vec<u32>,
    pub try_tables: Vec<TryTableEntry>,
    pub try_spans: Vec<TrySpan>,
    pub catch_clauses: Vec<CompiledCatchClause>,
    pub stack_maps: Vec<StackMapEntry>,
    pub stack_map_offsets: Vec<i32>,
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
    let type_canon_ids: Vec<u32> = validated
        .canon_types()
        .iter()
        .map(|cid| cid.as_u32())
        .collect();
    let func_canon_types: Vec<u32> = validated
        .func_types()
        .iter()
        .map(|&ti| type_canon_ids[ti as usize])
        .collect();

    let total_funcs = validated.func_types().len();
    let init_cap = total_funcs
        .saturating_mul(128)
        .saturating_add(256)
        .min(config.max_code_bytes.max(256));
    let mut asm = Asm::with_capacity(init_cap);
    let fuel_tramp_lbl = asm.label();
    let trap_tramp_lbl = asm.label();
    if total_funcs > 0 {
        emit_shared_module_trampolines(&mut asm, fuel_tramp_lbl, trap_tramp_lbl);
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
    for (local_i, body) in validated.module().codes.iter().enumerate() {
        let func_idx = validated.num_imported_funcs() + local_i;
        let sig = validated.func_type(func_idx as u32);
        let layout = validated.func_layouts()[local_i];
        let mut fc = FuncCompiler {
            asm: &mut asm,
            validated,
            func_labels: &func_labels,
            fuel_tramp_lbl,
            trap_tramp_lbl,
            sig,
            declared_locals: &body.locals,
            layout,
            frame_bytes: 0,
            vstack: Vec::with_capacity(layout.max_stack().min(64)),
            vstack_gc: Vec::with_capacity(if layout.uses_gc() {
                layout.max_stack().min(64)
            } else {
                0
            }),
            reg_in_use: 0,
            pinned_r14: None,
            pinned_r15: None,
            save_callee_regs: false,
            ctrls: Vec::new(),
            pending_try_tables: &mut pending_try_tables,
            pending_stack_maps: &mut pending_stack_maps,
            cold_fuel_stubs: Vec::new(),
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

    let code = asm.try_finish().map_err(CompileError::Assemble)?.to_vec();
    Ok(PicCompilation {
        code,
        func_offsets,
        type_canon_ids,
        func_canon_types,
        try_tables,
        try_spans,
        catch_clauses,
        stack_maps,
        stack_map_offsets,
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
    if asm.pos() > config.max_code_bytes {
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

fn emit_import_stub(asm: &mut Asm, label: Label, import_idx: u32, param_tys: &[ValType]) {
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
fn emit_shared_module_trampolines(asm: &mut Asm, fuel_tramp_lbl: Label, trap_tramp_lbl: Label) {
    // 1. PreserveAll fuel refill trampoline.
    // Entered via `call` from a 16-byte-aligned function frame (`rsp % 16 == 8`).
    // Pushing 9 volatile GPRs (72 bytes) restores 16-byte alignment (`8 + 72 = 80`).
    const VOLATILE_GPRS: [Reg; 9] = [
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
    for &r in &VOLATILE_GPRS {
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
    for &r in VOLATILE_GPRS.iter().rev() {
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

struct FuncCompiler<'a> {
    asm: &'a mut Asm,
    validated: &'a ValidatedModule,
    func_labels: &'a [Label],
    fuel_tramp_lbl: Label,
    trap_tramp_lbl: Label,
    sig: &'a FuncType,
    declared_locals: &'a [ValType],
    layout: FuncLayout,
    frame_bytes: u32,
    vstack: Vec<VSlot>,
    vstack_gc: Vec<bool>,
    reg_in_use: u16,
    pinned_r14: Option<u32>,
    pinned_r15: Option<u32>,
    save_callee_regs: bool,
    ctrls: Vec<CtrlEntry>,
    pending_try_tables: &'a mut Vec<PendingTryTable>,
    pending_stack_maps: &'a mut Vec<PendingStackMap>,
    cold_fuel_stubs: Vec<(Label, Label)>,
    oob_trap_lbl: Option<Label>,
    config: CompileConfig,
}

impl<'a> FuncCompiler<'a> {
    #[inline]
    fn mem_is_64(&self, mem_idx: u32) -> bool {
        self.validated.memories()[mem_idx as usize].limits.is_64
    }

    #[inline]
    fn table_is_64(&self, table_idx: u32) -> bool {
        self.validated.tables()[table_idx as usize].limits.is_64
    }

    #[inline]
    fn pop_slot_addr(&mut self, is_64: bool, reg: Reg) {
        if is_64 {
            self.pop_slot64(reg);
        } else {
            self.pop_slot32(reg);
        }
    }

    #[inline]
    fn oob_trap_label(&mut self) -> Label {
        match self.oob_trap_lbl {
            Some(lbl) => lbl,
            None => {
                let lbl = self.asm.label();
                self.oob_trap_lbl = Some(lbl);
                lbl
            }
        }
    }

    /// Reserved header bytes below `rbp`:
    /// - `[rbp - 8]`: `VMCTX`
    /// - `[rbp - 16]`: `MEM0`
    /// - `[rbp - 24]`: caller `r14` (when `save_callee_regs`)
    /// - `[rbp - 32]`: caller `r15` (when `save_callee_regs`)
    #[inline]
    fn saved_ctx_bytes(&self) -> usize {
        if self.save_callee_regs { 32 } else { 16 }
    }

    /// Per-function operand/local slot size: 8 bytes for scalar functions (0% overhead),
    /// 16 bytes (16-byte aligned) for functions that use `v128`.
    #[inline]
    fn slot_bytes(&self) -> usize {
        if self.layout.uses_v128() { 16 } else { 8 }
    }

    #[inline]
    fn local_ty(&self, idx: u32) -> ValType {
        let i = idx as usize;
        if i < self.sig.params.len() {
            self.sig.params[i]
        } else {
            self.declared_locals[i - self.sig.params.len()]
        }
    }

    #[inline]
    fn val_is_gc(&self, ty: ValType) -> bool {
        if !self.layout.uses_gc() {
            return false;
        }
        let Some(cvt) = self
            .validated
            .type_registry()
            .resolve_val_type(ty, self.validated.canon_types())
        else {
            return false;
        };
        storage_may_hold_gc_ref(self.validated.type_registry(), CanonStorageType::Val(cvt))
    }

    #[inline]
    fn storage_is_gc(&self, storage: StorageType) -> bool {
        match storage {
            StorageType::Val(vt) => self.val_is_gc(vt),
            StorageType::Packed(_) => false,
        }
    }

    #[inline]
    fn local_is_gc(&self, idx: u32) -> bool {
        self.val_is_gc(self.local_ty(idx))
    }

    fn record_safepoint(&mut self, ret_label: Label, live_stack_len: usize) {
        if !self.layout.uses_gc() {
            return;
        }
        let mut offsets = Vec::new();
        for idx in 0..self.layout.num_locals() {
            if self.local_is_gc(idx as u32) {
                offsets.push(self.local_off(idx as u32));
            }
        }
        for s in 0..live_stack_len {
            if self.vstack_gc[s] {
                offsets.push(self.stack_off(s));
            }
        }
        if !offsets.is_empty() {
            self.pending_stack_maps
                .push(PendingStackMap { ret_label, offsets });
        }
    }

    /// Emits a GC-safepointed call to an allocating WasmGC runtime helper
    /// (saving `rbp`, PIC `after_call` PC, and `FUEL` into `StoreRuntime`,
    /// recording the precise stack map at `after_call`, and reloading `FUEL`).
    ///
    /// Preserves SysV argument registers `rdi..r9` across setup and `rax`
    /// across fuel reload.
    fn emit_call_gc_alloc_helper(&mut self, helper_off: usize, live_stack_len: usize) {
        let after_call = self.asm.label();
        self.asm
            .load64(Reg::R10, VMCTX, offset_of!(VmCtx, store_rt) as i32);
        self.asm.store64(
            Reg::R10,
            offset_of!(StoreRuntime, fuel_remaining) as i32,
            FUEL,
        );
        self.asm.store64(
            Reg::R10,
            offset_of!(StoreRuntime, gc_safepoint_rbp) as i32,
            Reg::Rbp,
        );
        self.asm.lea_rip(Reg::R11, after_call);
        self.asm.store64(
            Reg::R10,
            offset_of!(StoreRuntime, gc_safepoint_pc) as i32,
            Reg::R11,
        );
        emit_call_helper(self.asm, helper_off);
        self.asm.bind(after_call);
        self.record_safepoint(after_call, live_stack_len);
        self.emit_reload_fuel_from_ctx();
    }

    fn set_block_param_gc(&mut self, base_height: usize, bt: BlockType) {
        if !self.layout.uses_gc() {
            return;
        }
        if let BlockType::TypeIdx(ti) = bt {
            let ft = self
                .validated
                .module()
                .func_type(ti)
                .expect("validated block type is func");
            for (k, &ty) in ft.params.iter().enumerate() {
                self.vstack_gc[base_height + k] = self.val_is_gc(ty);
            }
        }
    }

    fn restore_block_gc(
        &mut self,
        base_height: usize,
        kind: CtrlKind,
        bt: BlockType,
        is_else: bool,
    ) {
        if !self.layout.uses_gc() {
            return;
        }
        self.vstack_gc.truncate(base_height);
        if kind == CtrlKind::Func {
            let tys = if is_else {
                self.sig.params.as_slice()
            } else {
                self.sig.results.as_slice()
            };
            for &ty in tys {
                self.vstack_gc.push(self.val_is_gc(ty));
            }
            return;
        }
        match bt {
            BlockType::Empty => {}
            BlockType::Val(vt) => {
                if !is_else {
                    self.vstack_gc.push(self.val_is_gc(vt));
                }
            }
            BlockType::TypeIdx(ti) => {
                let ft = self
                    .validated
                    .module()
                    .func_type(ti)
                    .expect("validated block type is func");
                let tys = if is_else {
                    ft.params.as_slice()
                } else {
                    ft.results.as_slice()
                };
                for &ty in tys {
                    self.vstack_gc.push(self.val_is_gc(ty));
                }
            }
        }
    }

    #[inline]
    fn enter_unreachable(&mut self) {
        self.vstack.clear();
        self.reg_in_use = 0;
        let base_height = self.ctrls.last().unwrap().base_height;
        if self.layout.uses_gc() {
            self.vstack_gc.truncate(base_height);
        }
        self.ctrls.last_mut().unwrap().unreachable = true;
    }

    #[inline]
    fn truncate_stack(&mut self, len: usize) {
        self.vstack.truncate(len);
        if self.layout.uses_gc() {
            self.vstack_gc.truncate(len);
        }
    }

    #[inline]
    fn pinned_reg(&self, idx: u32) -> Option<Reg> {
        if self.pinned_r14 == Some(idx) {
            Some(Reg::R14)
        } else if self.pinned_r15 == Some(idx) {
            Some(Reg::R15)
        } else {
            None
        }
    }

    #[inline]
    fn local_off(&self, idx: u32) -> i32 {
        let sb = self.slot_bytes() as i32;
        -(self.saved_ctx_bytes() as i32) - sb * ((idx as i32) + 1)
    }

    #[inline]
    fn stack_off(&self, slot: usize) -> i32 {
        let sb = self.slot_bytes() as i32;
        -(self.saved_ctx_bytes() as i32) - sb * ((self.layout.num_locals() + slot) as i32 + 1)
    }

    #[inline]
    fn is_unreachable(&self) -> bool {
        self.ctrls.last().is_some_and(|c| c.unreachable)
    }

    /// Restores caller's `r14`/`r15` (when saved in prologue) and tears down `rsp`/`rbp`.
    #[inline]
    fn emit_restore_frame(&mut self) {
        if self.save_callee_regs {
            self.asm.load64(Reg::R14, Reg::Rbp, -24);
            self.asm.load64(Reg::R15, Reg::Rbp, -32);
        }
        self.asm.mov_rr64(Reg::Rsp, Reg::Rbp);
        self.asm.pop(Reg::Rbp);
    }

    /// O(N) pre-scan: detects `try_table` and ranks scalar locals by loop-weighted
    /// access frequency to pick up to two hot locals to pin in callee-saved `r14`/`r15`.
    fn analyze_locals(&self, body: &[Instr]) -> (bool, Option<u32>, Option<u32>) {
        let num_locals = self.layout.num_locals();
        let mut weights = vec![0u32; num_locals];
        let mut has_try_table = false;
        let mut loop_depth: u32 = 0;
        let mut block_is_loop: Vec<bool> = Vec::new();

        for instr in body {
            match *instr {
                Instr::Loop(_) => {
                    loop_depth += 1;
                    block_is_loop.push(true);
                }
                Instr::Block(_) | Instr::If(_) => {
                    block_is_loop.push(false);
                }
                Instr::TryTable { .. } => {
                    has_try_table = true;
                    block_is_loop.push(false);
                }
                Instr::End => {
                    if block_is_loop.pop() == Some(true) {
                        loop_depth -= 1;
                    }
                }
                Instr::LocalGet(idx) | Instr::LocalSet(idx) | Instr::LocalTee(idx) => {
                    let w = 1u32 << loop_depth.min(4);
                    weights[idx as usize] = weights[idx as usize].saturating_add(w);
                }
                _ => {}
            }
        }

        // Functions containing `try_table` save caller's `r14`/`r15` in their frame
        // so exception unwinding restores ancestors' pinned locals on return, and
        // refrain from pinning their own locals in `r14`/`r15` across catch handlers.
        if has_try_table {
            return (true, None, None);
        }

        let mut best1: Option<(u32, u32)> = None; // (weight, local_idx)
        let mut best2: Option<(u32, u32)> = None;
        for (i, &w) in weights.iter().enumerate() {
            let idx = i as u32;
            if w < 2 || self.local_ty(idx) == ValType::V128 || self.local_is_gc(idx) {
                continue;
            }
            if best1.is_none_or(|(bw, _)| w > bw) {
                best2 = best1;
                best1 = Some((w, idx));
            } else if best2.is_none_or(|(bw, _)| w > bw) {
                best2 = Some((w, idx));
            }
        }
        (false, best1.map(|(_, i)| i), best2.map(|(_, i)| i))
    }

    #[cfg(debug_assertions)]
    fn check_reg_invariants(&self) -> bool {
        if self.is_unreachable() {
            return true;
        }
        if self.layout.uses_gc() && self.vstack_gc.len() != self.vstack.len() {
            return false;
        }
        let mut seen = 0u16;
        for &slot in &self.vstack {
            if let VSlot::Reg(r) = slot {
                let bit = reg_bit(r);
                if (seen & bit) != 0 {
                    return false;
                }
                seen |= bit;
            }
        }
        seen == self.reg_in_use
    }

    #[inline]
    fn free_reg(&mut self, r: Reg) {
        self.reg_in_use &= !reg_bit(r);
    }

    #[inline]
    fn free_vslot(&mut self, slot: VSlot) {
        if let VSlot::Reg(r) = slot {
            self.free_reg(r);
        }
    }

    #[inline]
    fn pop_vslot_gc(&mut self) -> (VSlot, usize, bool) {
        let idx = self.vstack.len() - 1;
        let slot = self.vstack.pop().expect("validated non-empty stack");
        let is_gc = if self.layout.uses_gc() {
            self.vstack_gc.pop().expect("synced vstack_gc")
        } else {
            false
        };
        (slot, idx, is_gc)
    }

    #[inline]
    fn pop_vslot(&mut self) -> (VSlot, usize) {
        let (slot, idx, _) = self.pop_vslot_gc();
        (slot, idx)
    }

    #[inline]
    fn push_reg_gc(&mut self, r: Reg, is_gc: bool) {
        debug_assert!((self.reg_in_use & reg_bit(r)) != 0);
        self.vstack.push(VSlot::Reg(r));
        if self.layout.uses_gc() {
            self.vstack_gc.push(is_gc);
        }
    }

    #[inline]
    fn push_reg(&mut self, r: Reg) {
        self.push_reg_gc(r, false);
    }

    #[inline]
    fn push_vslot_gc(&mut self, slot: VSlot, is_gc: bool) {
        if let VSlot::Reg(r) = slot {
            debug_assert!((self.reg_in_use & reg_bit(r)) != 0);
        }
        self.vstack.push(slot);
        if self.layout.uses_gc() {
            self.vstack_gc.push(is_gc);
        }
    }

    #[inline]
    fn push_vslot(&mut self, slot: VSlot) {
        self.push_vslot_gc(slot, false);
    }

    fn alloc_reg_avoiding(&mut self, avoid_mask: u16) -> Reg {
        for &r in &ALLOC_REGS {
            let bit = reg_bit(r);
            if ((self.reg_in_use | avoid_mask) & bit) == 0 {
                self.reg_in_use |= bit;
                return r;
            }
        }
        // Spill the deepest `VSlot::Reg` not in `avoid_mask` to its canonical stack slot.
        for i in 0..self.vstack.len() {
            if let VSlot::Reg(r) = self.vstack[i]
                && (avoid_mask & reg_bit(r)) == 0
            {
                self.asm.store64(Reg::Rbp, self.stack_off(i), r);
                self.vstack[i] = VSlot::Slot;
                return r;
            }
        }
        unreachable!("no allocatable volatile register outside avoid_mask")
    }

    #[inline]
    fn alloc_reg(&mut self) -> Reg {
        self.alloc_reg_avoiding(0)
    }

    fn evict_reg(&mut self, reg: Reg) {
        let bit = reg_bit(reg);
        if (self.reg_in_use & bit) == 0 {
            return;
        }
        for i in 0..self.vstack.len() {
            if self.vstack[i] == VSlot::Reg(reg) {
                self.asm.store64(Reg::Rbp, self.stack_off(i), reg);
                self.vstack[i] = VSlot::Slot;
                self.reg_in_use &= !bit;
                return;
            }
        }
        unreachable!("reg_in_use bit set without matching VSlot::Reg")
    }

    /// Loads `slot` (located at `stack_idx` if `VSlot::Slot`) into `dst`.
    /// When `is_64` is false, loads the low 32 bits (zero-extending for mem/imm/local).
    fn load_vslot_into(&mut self, dst: Reg, slot: VSlot, stack_idx: usize, is_64: bool) {
        match slot {
            VSlot::Reg(r) => {
                if is_64 {
                    if r != dst {
                        self.asm.mov_rr64(dst, r);
                    }
                } else {
                    // Always emit 32-bit mov (even when `r == dst`) to guarantee
                    // zero-extension into 64-bit `dst` for table/memory/extend consumers.
                    self.asm.mov_rr32(dst, r);
                }
            }
            VSlot::Imm32(v) => {
                if v == 0 {
                    self.asm.xor_rr32(dst, dst);
                } else {
                    self.asm.mov_ri32(dst, v as u32);
                }
            }
            VSlot::Imm64(v) => {
                if !is_64 {
                    let lo = v as u32;
                    if lo == 0 {
                        self.asm.xor_rr32(dst, dst);
                    } else {
                        self.asm.mov_ri32(dst, lo);
                    }
                } else if v == 0 {
                    self.asm.xor_rr32(dst, dst);
                } else if (v as u64) <= u32::MAX as u64 {
                    self.asm.mov_ri32(dst, v as u32);
                } else {
                    self.asm.mov_ri64(dst, v as u64);
                }
            }
            VSlot::Local(idx) => {
                if let Some(preg) = self.pinned_reg(idx) {
                    if is_64 {
                        self.asm.mov_rr64(dst, preg);
                    } else {
                        self.asm.mov_rr32(dst, preg);
                    }
                } else if is_64 {
                    self.asm.load64(dst, Reg::Rbp, self.local_off(idx));
                } else {
                    self.asm.load32(dst, Reg::Rbp, self.local_off(idx));
                }
            }
            VSlot::Slot => {
                if is_64 {
                    self.asm.load64(dst, Reg::Rbp, self.stack_off(stack_idx));
                } else {
                    self.asm.load32(dst, Reg::Rbp, self.stack_off(stack_idx));
                }
            }
        }
    }

    fn materialize_to_reg_avoiding(
        &mut self,
        slot: VSlot,
        stack_idx: usize,
        is_64: bool,
        avoid_mask: u16,
    ) -> Reg {
        if let VSlot::Reg(r) = slot
            && (avoid_mask & reg_bit(r)) == 0
        {
            return r;
        }
        let dst = self.alloc_reg_avoiding(avoid_mask);
        self.load_vslot_into(dst, slot, stack_idx, is_64);
        if let VSlot::Reg(r) = slot {
            self.free_reg(r);
        }
        dst
    }

    #[inline]
    fn materialize_to_reg(&mut self, slot: VSlot, stack_idx: usize, is_64: bool) -> Reg {
        self.materialize_to_reg_avoiding(slot, stack_idx, is_64, 0)
    }

    /// Materializes any `VSlot::Local(idx)` entries currently sitting on `vstack`
    /// before `local.set` / `local.tee` overwrites local `idx`.
    fn spill_local_refs(&mut self, idx: u32) {
        for i in 0..self.vstack.len() {
            if self.vstack[i] == VSlot::Local(idx) {
                if let Some(preg) = self.pinned_reg(idx) {
                    // Prefer a free volatile reg if available; otherwise store directly to stack slot.
                    if let Some(&r) = ALLOC_REGS
                        .iter()
                        .find(|&&r| (self.reg_in_use & reg_bit(r)) == 0)
                    {
                        self.reg_in_use |= reg_bit(r);
                        self.asm.mov_rr64(r, preg);
                        self.vstack[i] = VSlot::Reg(r);
                    } else {
                        self.asm.store64(Reg::Rbp, self.stack_off(i), preg);
                        self.vstack[i] = VSlot::Slot;
                    }
                } else {
                    let r = self.alloc_reg();
                    self.asm.load64(r, Reg::Rbp, self.local_off(idx));
                    self.vstack[i] = VSlot::Reg(r);
                }
            }
        }
    }

    /// Materializes `vstack[0..count]` to their canonical `[rbp + stack_off(i)]` slots.
    fn flush_prefix(&mut self, count: usize) {
        // Pass 1: flush cached GPRs in `0..count` first to free scratch registers.
        for i in 0..count {
            if let VSlot::Reg(r) = self.vstack[i] {
                self.asm.store64(Reg::Rbp, self.stack_off(i), r);
                self.vstack[i] = VSlot::Slot;
                self.reg_in_use &= !reg_bit(r);
            }
        }
        // Pass 2: flush lazy constants and local references in `0..count`.
        for i in 0..count {
            match self.vstack[i] {
                VSlot::Slot => {}
                VSlot::Reg(_) => unreachable!("flushed in pass 1"),
                VSlot::Local(idx) => {
                    if let Some(preg) = self.pinned_reg(idx) {
                        self.asm.store64(Reg::Rbp, self.stack_off(i), preg);
                    } else {
                        let tmp = self.alloc_reg();
                        self.asm.load64(tmp, Reg::Rbp, self.local_off(idx));
                        self.asm.store64(Reg::Rbp, self.stack_off(i), tmp);
                        self.free_reg(tmp);
                    }
                    self.vstack[i] = VSlot::Slot;
                }
                VSlot::Imm32(v) => {
                    let tmp = self.alloc_reg();
                    if v == 0 {
                        self.asm.xor_rr32(tmp, tmp);
                    } else {
                        self.asm.mov_ri32(tmp, v as u32);
                    }
                    self.asm.store64(Reg::Rbp, self.stack_off(i), tmp);
                    self.free_reg(tmp);
                    self.vstack[i] = VSlot::Slot;
                }
                VSlot::Imm64(v) => {
                    let tmp = self.alloc_reg();
                    if v == 0 {
                        self.asm.xor_rr32(tmp, tmp);
                    } else if (v as u64) <= u32::MAX as u64 {
                        self.asm.mov_ri32(tmp, v as u32);
                    } else {
                        self.asm.mov_ri64(tmp, v as u64);
                    }
                    self.asm.store64(Reg::Rbp, self.stack_off(i), tmp);
                    self.free_reg(tmp);
                    self.vstack[i] = VSlot::Slot;
                }
            }
        }
    }

    /// Materializes every entry on `vstack` to its canonical stack frame slot (`reg_in_use = 0`).
    #[inline]
    fn flush_all(&mut self) {
        let len = self.vstack.len();
        if len > 0 {
            self.flush_prefix(len);
        }
        debug_assert_eq!(self.reg_in_use, 0);
    }

    #[inline]
    fn push_slot_gc(&mut self, reg: Reg, is_gc: bool) {
        let off = self.stack_off(self.vstack.len());
        self.asm.store64(Reg::Rbp, off, reg);
        self.vstack.push(VSlot::Slot);
        if self.layout.uses_gc() {
            self.vstack_gc.push(is_gc);
        }
    }

    #[inline]
    fn push_slot(&mut self, reg: Reg) {
        self.push_slot_gc(reg, false);
    }

    /// Pushes a scalar return value currently in `rax` into `vstack` without spilling to memory
    /// when `rax` is free (used after calls / helpers / legacy ops that flushed regs).
    #[inline]
    fn push_rax_result_gc(&mut self, is_gc: bool) {
        if (self.reg_in_use & reg_bit(Reg::Rax)) == 0 {
            self.reg_in_use |= reg_bit(Reg::Rax);
            self.vstack.push(VSlot::Reg(Reg::Rax));
            if self.layout.uses_gc() {
                self.vstack_gc.push(is_gc);
            }
        } else {
            self.push_slot_gc(Reg::Rax, is_gc);
        }
    }

    #[inline]
    fn push_rax_result(&mut self) {
        self.push_rax_result_gc(false);
    }

    #[inline]
    fn push_slot128(&mut self, xmm: Xmm) {
        let off = self.stack_off(self.vstack.len());
        self.asm.movdqu_mx(Reg::Rbp, off, xmm);
        self.vstack.push(VSlot::Slot);
        if self.layout.uses_gc() {
            self.vstack_gc.push(false);
        }
    }

    #[inline]
    fn pop_slot128(&mut self, xmm: Xmm) {
        let (slot, idx) = self.pop_vslot();
        debug_assert_eq!(slot, VSlot::Slot);
        let off = self.stack_off(idx);
        self.asm.movdqu_xm(xmm, Reg::Rbp, off);
    }

    /// Loads a 128-bit compile-time constant into `dst` (clobbering `rax`).
    fn load_v128_const(&mut self, dst: Xmm, v: u128) {
        if v == 0 {
            self.asm.pxor(dst, dst);
            return;
        }
        if v == u128::MAX {
            self.asm.pcmpeqd(dst, dst);
            return;
        }
        let lo = v as u64;
        let hi = (v >> 64) as u64;
        if lo == 0 {
            self.asm.pxor(dst, dst);
        } else {
            self.asm.mov_ri64(Reg::Rax, lo);
            self.asm.movq_xr(dst, Reg::Rax);
        }
        if hi != 0 {
            if hi == lo {
                self.asm.punpcklqdq(dst, dst);
            } else {
                self.asm.mov_ri64(Reg::Rax, hi);
                self.asm.pinsrq(dst, Reg::Rax, 1);
            }
        }
    }

    #[inline]
    fn pop_slot64(&mut self, reg: Reg) {
        let (slot, idx) = self.pop_vslot();
        self.load_vslot_into(reg, slot, idx, true);
        self.free_vslot(slot);
    }

    #[inline]
    fn pop_slot32(&mut self, reg: Reg) {
        let (slot, idx) = self.pop_vslot();
        self.load_vslot_into(reg, slot, idx, false);
        self.free_vslot(slot);
    }

    #[inline]
    fn emit_sync_fuel_to_ctx(&mut self) {
        self.asm
            .load64(Reg::R10, VMCTX, offset_of!(VmCtx, store_rt) as i32);
        self.asm.store64(
            Reg::R10,
            offset_of!(StoreRuntime, fuel_remaining) as i32,
            FUEL,
        );
    }

    #[inline]
    fn emit_reload_fuel_from_ctx(&mut self) {
        self.asm
            .load64(Reg::R10, VMCTX, offset_of!(VmCtx, store_rt) as i32);
        self.asm.load64(
            FUEL,
            Reg::R10,
            offset_of!(StoreRuntime, fuel_remaining) as i32,
        );
    }

    fn emit_trap(&mut self, code: TrapCode) {
        self.asm.mov_ri32(Reg::Rsi, code as u32);
        self.asm.jmp(self.trap_tramp_lbl);
    }

    fn emit_fuel_check(&mut self) {
        // Exact slice-invariant metering: 1 fuel unit pays for 1 check.
        // `r13` is always in `0..=i64::MAX`, so `sub r13, 1` stays >= 0 iff
        // at least 1 unit was available in the current slice.
        // Hot path falls straight through (10 bytes); cold refill lives after `ret`.
        let stub = self.asm.label();
        let resume = self.asm.label();
        self.asm.sub_ri64(FUEL, 1);
        self.asm.jcc(Cc::L, stub);
        self.asm.bind(resume);
        self.cold_fuel_stubs.push((stub, resume));
    }

    fn resolve_block_arity(&self, bt: BlockType) -> (usize, usize) {
        match bt {
            BlockType::Empty => (0, 0),
            BlockType::Val(_) => (0, 1),
            BlockType::TypeIdx(idx) => {
                let ft = self
                    .validated
                    .module()
                    .func_type(idx)
                    .expect("validated block type is func");
                (ft.params.len(), ft.results.len())
            }
        }
    }

    /// Moves `arity` top values down to `dst_base` (safe in ascending order since `dst_base <= src_base`).
    fn copy_stack_values(&mut self, src_base: usize, dst_base: usize, arity: usize) {
        if src_base == dst_base || arity == 0 {
            return;
        }
        debug_assert!(dst_base < src_base);
        let wide = self.layout.uses_v128();
        for k in 0..arity {
            let src_off = self.stack_off(src_base + k);
            let dst_off = self.stack_off(dst_base + k);
            if wide {
                self.asm.movdqu_xm(Xmm::Xmm0, Reg::Rbp, src_off);
                self.asm.movdqu_mx(Reg::Rbp, dst_off, Xmm::Xmm0);
            } else {
                self.asm.load64(Reg::Rax, Reg::Rbp, src_off);
                self.asm.store64(Reg::Rbp, dst_off, Reg::Rax);
            }
        }
    }

    fn emit_branch(&mut self, depth: u32) {
        let idx = self.ctrls.len() - 1 - (depth as usize);
        self.ctrls[idx].branched_to = true;
        let (target_label, arity) = self.ctrls[idx].branch_target();
        let dst_base = self.ctrls[idx].base_height;
        if arity > 0 {
            let src_base = self.vstack.len() - arity;
            // Values below `dst_base` were already flushed when the target block opened.
            // Store the `arity` carried values directly into `[rbp + stack_off(dst_base + k)]`.
            if src_base == dst_base {
                // Only flush the top `arity` entries in place.
                self.flush_all();
            } else {
                // Flush `src_base..` if any `v128` or if `dst_base..` overlaps; otherwise store directly.
                if self.layout.uses_v128() {
                    self.flush_all();
                    self.copy_stack_values(src_base, dst_base, arity);
                } else {
                    // Copy in ascending order (safe since `dst_base < src_base`):
                    // store non-Slot directly and copy Slot via a free scratch reg.
                    for k in 0..arity {
                        let slot = self.vstack[src_base + k];
                        let dst_off = self.stack_off(dst_base + k);
                        match slot {
                            VSlot::Reg(r) => {
                                self.asm.store64(Reg::Rbp, dst_off, r);
                                // Release `r` immediately so a later `alloc_reg()` cannot spill
                                // this already-copied entry onto overlapping `stack_off(src_base + k)`.
                                self.vstack[src_base + k] = VSlot::Slot;
                                self.free_reg(r);
                            }
                            VSlot::Local(l) => {
                                if let Some(preg) = self.pinned_reg(l) {
                                    self.asm.store64(Reg::Rbp, dst_off, preg);
                                } else {
                                    let tmp = self.alloc_reg();
                                    self.asm.load64(tmp, Reg::Rbp, self.local_off(l));
                                    self.asm.store64(Reg::Rbp, dst_off, tmp);
                                    self.free_reg(tmp);
                                }
                            }
                            VSlot::Imm32(v) => {
                                let tmp = self.alloc_reg();
                                if v == 0 {
                                    self.asm.xor_rr32(tmp, tmp);
                                } else {
                                    self.asm.mov_ri32(tmp, v as u32);
                                }
                                self.asm.store64(Reg::Rbp, dst_off, tmp);
                                self.free_reg(tmp);
                            }
                            VSlot::Imm64(v) => {
                                let tmp = self.alloc_reg();
                                if v == 0 {
                                    self.asm.xor_rr32(tmp, tmp);
                                } else if (v as u64) <= u32::MAX as u64 {
                                    self.asm.mov_ri32(tmp, v as u32);
                                } else {
                                    self.asm.mov_ri64(tmp, v as u64);
                                }
                                self.asm.store64(Reg::Rbp, dst_off, tmp);
                                self.free_reg(tmp);
                            }
                            VSlot::Slot => {
                                let tmp = self.alloc_reg();
                                self.asm.load64(tmp, Reg::Rbp, self.stack_off(src_base + k));
                                self.asm.store64(Reg::Rbp, dst_off, tmp);
                                self.free_reg(tmp);
                            }
                        }
                    }
                }
            }
        }
        self.asm.jmp(target_label);
    }

    fn compile_function(&mut self, entry: Label, body: &[Instr]) -> Result<(), CompileError> {
        self.asm.bind(entry);

        // Pre-scan body to pick up to two loop-weighted scalar locals to pin in `r14`/`r15`.
        let (has_try_table, p14, p15) = self.analyze_locals(body);
        self.pinned_r14 = p14;
        self.pinned_r15 = p15;
        self.save_callee_regs = has_try_table || p14.is_some() || p15.is_some();

        // Fixed 16-byte-aligned stack frame with explicit stack-limit check.
        // Comparing `rsp` against `vmctx.stack_limit + frame_bytes` before
        // adjusting `rsp` prevents both skipping over the `PROT_NONE` guard slab
        // on large frames and overflowing into the guard inside Rust host calls.
        self.asm.push(Reg::Rbp);
        self.asm.mov_rr64(Reg::Rbp, Reg::Rsp);
        let sb = self.slot_bytes();
        let data_slots = self.layout.num_locals() + self.layout.max_stack();
        let frame_bytes = data_slots
            .checked_mul(sb)
            .and_then(|b| b.checked_add(self.saved_ctx_bytes()))
            .and_then(|b| b.checked_add(15))
            .map(|b| b & !15)
            .ok_or(CompileError::LimitExceeded("stack frame size"))?;
        if frame_bytes > 64 * 1024 * 1024 {
            return Err(CompileError::LimitExceeded("stack frame size"));
        }
        self.frame_bytes = frame_bytes as u32;

        let stack_overflow_lbl = self.asm.label();
        self.asm
            .load64(Reg::R10, VMCTX, offset_of!(VmCtx, store_rt) as i32);
        self.asm.load64(
            Reg::R10,
            Reg::R10,
            offset_of!(StoreRuntime, stack_limit) as i32,
        );
        if frame_bytes > 0 {
            self.asm.add_ri64(Reg::R10, frame_bytes as i32);
        }
        self.asm.cmp_rr64(Reg::Rsp, Reg::R10);
        self.asm.jcc(Cc::B, stack_overflow_lbl);
        if frame_bytes > 0 {
            self.asm.sub_ri64(Reg::Rsp, frame_bytes as i32);
        }
        // Save this function's own `VMCTX` and `MEM0` in fixed frame slots so
        // any callee that tail-calls across instances restores our context on return.
        self.asm.store64(Reg::Rbp, -8, VMCTX);
        self.asm.store64(Reg::Rbp, -16, MEM0);
        if self.save_callee_regs {
            self.asm.store64(Reg::Rbp, -24, Reg::R14);
            self.asm.store64(Reg::Rbp, -32, Reg::R15);
        }

        // Save incoming parameters into pinned registers or local frame slots.
        let needs_call_args =
            self.layout.num_params() > ARG_REGS.len() || self.sig.params.contains(&ValType::V128);
        for (i, (&ty, &reg)) in self.sig.params.iter().zip(ARG_REGS.iter()).enumerate() {
            if ty != ValType::V128 {
                if let Some(preg) = self.pinned_reg(i as u32) {
                    self.asm.mov_rr64(preg, reg);
                } else {
                    self.asm.store64(Reg::Rbp, self.local_off(i as u32), reg);
                }
            }
        }
        if needs_call_args {
            self.asm
                .load64(Reg::R10, VMCTX, offset_of!(VmCtx, store_rt) as i32);
            self.asm.load64(
                Reg::R10,
                Reg::R10,
                offset_of!(StoreRuntime, call_args) as i32,
            );
            for (i, &ty) in self.sig.params.iter().enumerate() {
                if ty == ValType::V128 {
                    self.asm.movdqu_xm(Xmm::Xmm0, Reg::R10, (i as i32) * 16);
                    self.asm
                        .movdqu_mx(Reg::Rbp, self.local_off(i as u32), Xmm::Xmm0);
                } else if i >= ARG_REGS.len() {
                    if let Some(preg) = self.pinned_reg(i as u32) {
                        self.asm.load64(preg, Reg::R10, (i as i32) * 16);
                    } else {
                        self.asm.load64(Reg::Rax, Reg::R10, (i as i32) * 16);
                        self.asm
                            .store64(Reg::Rbp, self.local_off(i as u32), Reg::Rax);
                    }
                }
            }
        }

        // Initialize declared locals: 0 for numeric/v128, NULL_REF for reference types.
        // Emit a compact loop for runs of >= 4 identical initializers so large
        // local declarations cannot amplify emitted machine code size.
        if !self.declared_locals.is_empty() {
            let stride = self.slot_bytes() as i32;
            let mut k = 0usize;
            while k < self.declared_locals.len() {
                let is_ref = self.declared_locals[k].as_ref_type().is_some();
                let start = k;
                while k < self.declared_locals.len()
                    && (self.declared_locals[k].as_ref_type().is_some() == is_ref)
                {
                    k += 1;
                }
                let run_len = k - start;
                if is_ref {
                    self.asm.mov_ri64(Reg::Rax, NULL_REF);
                } else if stride == 16 {
                    self.asm.pxor(Xmm::Xmm0, Xmm::Xmm0);
                } else {
                    self.asm.xor_rr32(Reg::Rax, Reg::Rax);
                }
                if run_len >= 4 {
                    let last_idx = (self.layout.num_params() + k - 1) as u32;
                    let low_bytes = -self.local_off(last_idx);
                    self.asm.mov_rr64(Reg::R10, Reg::Rbp);
                    self.asm.sub_ri64(Reg::R10, low_bytes);
                    self.asm.mov_ri32(Reg::R11, run_len as u32);
                    let loop_lbl = self.asm.label();
                    self.asm.bind(loop_lbl);
                    if !is_ref && stride == 16 {
                        self.asm.movdqu_mx(Reg::R10, 0, Xmm::Xmm0);
                    } else {
                        self.asm.store64(Reg::R10, 0, Reg::Rax);
                    }
                    self.asm.add_ri64(Reg::R10, stride);
                    self.asm.sub_ri64(Reg::R11, 1);
                    self.asm.jcc(Cc::Ne, loop_lbl);
                } else {
                    for idx in start..k {
                        let local_idx = (self.layout.num_params() + idx) as u32;
                        if self.pinned_reg(local_idx).is_some() {
                            continue;
                        }
                        let off = self.local_off(local_idx);
                        if !is_ref && stride == 16 {
                            self.asm.movdqu_mx(Reg::Rbp, off, Xmm::Xmm0);
                        } else {
                            self.asm.store64(Reg::Rbp, off, Reg::Rax);
                        }
                    }
                }
            }
            for &(pinned, preg) in &[(self.pinned_r14, Reg::R14), (self.pinned_r15, Reg::R15)] {
                if let Some(local_idx) = pinned
                    && (local_idx as usize) >= self.layout.num_params()
                {
                    if self.local_ty(local_idx).as_ref_type().is_some() {
                        self.asm.mov_ri64(preg, NULL_REF);
                    } else {
                        self.asm.xor_rr32(preg, preg);
                    }
                }
            }
        }
        check_compile_budget(self.asm, self.config)?;

        // Preemption / budget check on function entry.
        self.emit_fuel_check();

        let fn_end = self.asm.label();
        self.ctrls.push(CtrlEntry {
            kind: CtrlKind::Func,
            block_type: BlockType::Empty,
            param_arity: self.sig.params.len(),
            result_arity: self.sig.results.len(),
            base_height: 0,
            entry_label: entry,
            end_label: fn_end,
            else_label: None,
            try_state: None,
            unreachable: false,
            branched_to: false,
        });

        let mut pc = 0usize;
        while pc < body.len() {
            let next = body.get(pc + 1);
            let consumed_next = self.emit_instr(&body[pc], next);
            #[cfg(debug_assertions)]
            debug_assert!(
                self.check_reg_invariants(),
                "register cache invariant violated after {:?} (vstack={:?}, reg_in_use={:#x})",
                body[pc],
                self.vstack,
                self.reg_in_use
            );
            check_compile_budget(self.asm, self.config)?;
            pc += if consumed_next { 2 } else { 1 };
        }

        // Function epilogue: return primary scalar result in `rax`, `v128` and
        // extra results in `store_rt.call_rets[k * 16]`.
        let num_results = self.sig.results.len();
        let needs_call_rets = num_results > 1 || self.sig.results.first() == Some(&ValType::V128);
        if needs_call_rets {
            self.asm
                .load64(Reg::R10, VMCTX, offset_of!(VmCtx, store_rt) as i32);
            self.asm.load64(
                Reg::R10,
                Reg::R10,
                offset_of!(StoreRuntime, call_rets) as i32,
            );
            for (k, &ty) in self.sig.results.iter().enumerate() {
                if ty == ValType::V128 {
                    self.asm.movdqu_xm(Xmm::Xmm0, Reg::Rbp, self.stack_off(k));
                    self.asm.movdqu_mx(Reg::R10, (k as i32) * 16, Xmm::Xmm0);
                    if k == 0 {
                        // Keep low 64 bits in `rax` so `enter_jit`'s `store64 [call_rets], rax` is lossless.
                        self.asm.movq_rx(Reg::Rax, Xmm::Xmm0);
                    }
                } else if k == 0 {
                    self.asm.load64(Reg::Rax, Reg::Rbp, self.stack_off(0));
                } else {
                    self.asm.load64(Reg::Rcx, Reg::Rbp, self.stack_off(k));
                    self.asm.store64(Reg::R10, (k as i32) * 16, Reg::Rcx);
                }
            }
        } else if num_results == 1 {
            if let Some(&res_slot) = self.vstack.first() {
                self.load_vslot_into(Reg::Rax, res_slot, 0, true);
            } else {
                self.asm.load64(Reg::Rax, Reg::Rbp, self.stack_off(0));
            }
        }
        self.emit_restore_frame();
        self.asm.ret();

        // Cold out-of-line fuel-refill stubs (never touched on the hot fall-through path).
        let fuel_tramp = self.fuel_tramp_lbl;
        for (stub, resume) in std::mem::take(&mut self.cold_fuel_stubs) {
            self.asm.bind(stub);
            self.asm.call_label(fuel_tramp);
            self.asm.jmp(resume);
        }
        // Cold stack-overflow trap path (`rsp` is 16-byte aligned and above host headroom).
        self.asm.bind(stack_overflow_lbl);
        self.emit_trap(TrapCode::CallStackExhausted);
        // Shared cold out-of-bounds memory trap path for Memory64 loads/stores.
        if let Some(oob_lbl) = self.oob_trap_lbl {
            self.asm.bind(oob_lbl);
            self.emit_trap(TrapCode::MemoryOutOfBounds);
        }
        Ok(())
    }

    fn emit_instr(&mut self, instr: &Instr, next: Option<&Instr>) -> bool {
        // Control structure boundaries must always be tracked even inside unreachable code.
        match *instr {
            Instr::Block(bt) => {
                let (p, r) = self.resolve_block_arity(bt);
                let end = self.asm.label();
                let dead = self.is_unreachable();
                let base_height = if dead {
                    0
                } else {
                    self.flush_all();
                    let base = self.vstack.len() - p;
                    self.set_block_param_gc(base, bt);
                    base
                };
                self.ctrls.push(CtrlEntry {
                    kind: CtrlKind::Block,
                    block_type: bt,
                    param_arity: p,
                    result_arity: r,
                    base_height,
                    entry_label: end,
                    end_label: end,
                    else_label: None,
                    try_state: None,
                    unreachable: dead,
                    branched_to: false,
                });
                return false;
            }
            Instr::Loop(bt) => {
                let (p, r) = self.resolve_block_arity(bt);
                let loop_head = self.asm.label();
                let end = self.asm.label();
                let dead = self.is_unreachable();
                let base_height = if dead {
                    0
                } else {
                    self.flush_all();
                    self.asm.bind(loop_head);
                    self.emit_fuel_check();
                    let base = self.vstack.len() - p;
                    self.set_block_param_gc(base, bt);
                    base
                };
                self.ctrls.push(CtrlEntry {
                    kind: CtrlKind::Loop,
                    block_type: bt,
                    param_arity: p,
                    result_arity: r,
                    base_height,
                    entry_label: loop_head,
                    end_label: end,
                    else_label: None,
                    try_state: None,
                    unreachable: dead,
                    branched_to: false,
                });
                return false;
            }
            Instr::If(bt) => {
                let (p, r) = self.resolve_block_arity(bt);
                let else_lbl = self.asm.label();
                let end = self.asm.label();
                let dead = self.is_unreachable();
                let base_height = if dead {
                    0
                } else {
                    // Flush everything below the condition so both branches start canonical.
                    self.flush_prefix(self.vstack.len() - 1);
                    let (cond, cond_idx) = self.pop_vslot();
                    let creg = self.materialize_to_reg(cond, cond_idx, false);
                    self.asm.test_rr32(creg, creg);
                    self.free_reg(creg);
                    self.asm.jcc(Cc::E, else_lbl);
                    let base = self.vstack.len() - p;
                    self.set_block_param_gc(base, bt);
                    base
                };
                self.ctrls.push(CtrlEntry {
                    kind: CtrlKind::If,
                    block_type: bt,
                    param_arity: p,
                    result_arity: r,
                    base_height,
                    entry_label: end,
                    end_label: end,
                    else_label: Some(else_lbl),
                    try_state: None,
                    unreachable: dead,
                    branched_to: false,
                });
                return false;
            }
            Instr::TryTable {
                block_type,
                ref catches,
            } => {
                let (p, r) = self.resolve_block_arity(block_type);
                let end = self.asm.label();
                let dead = self.is_unreachable();
                let base_height = if dead {
                    0
                } else {
                    self.flush_all();
                    let base = self.vstack.len() - p;
                    self.set_block_param_gc(base, block_type);
                    base
                };
                let try_state = if dead || catches.is_empty() {
                    None
                } else {
                    let mut pending = Vec::with_capacity(catches.len());
                    for &clause in catches {
                        let (kind, tag_idx, label_idx) = match clause {
                            CatchClause::Catch { tag_idx, label_idx } => {
                                (CatchKind::Catch, tag_idx, label_idx)
                            }
                            CatchClause::CatchRef { tag_idx, label_idx } => {
                                (CatchKind::CatchRef, tag_idx, label_idx)
                            }
                            CatchClause::CatchAll { label_idx } => {
                                (CatchKind::CatchAll, 0, label_idx)
                            }
                            CatchClause::CatchAllRef { label_idx } => {
                                (CatchKind::CatchAllRef, 0, label_idx)
                            }
                        };
                        let target_idx = self.ctrls.len() - 1 - (label_idx as usize);
                        self.ctrls[target_idx].branched_to = true;
                        let target = &self.ctrls[target_idx];
                        let (handler_label, _) = target.branch_target();
                        let dst_base_off = self.stack_off(target.base_height);
                        pending.push(PendingCatchClause {
                            kind,
                            tag_idx,
                            handler_label,
                            dst_base_off,
                            slot_stride: self.slot_bytes() as u8,
                        });
                    }
                    Some(TryTableState {
                        start_pc: self.asm.pos() as u32,
                        clauses: pending,
                    })
                };
                self.ctrls.push(CtrlEntry {
                    kind: CtrlKind::TryTable,
                    block_type,
                    param_arity: p,
                    result_arity: r,
                    base_height,
                    entry_label: end,
                    end_label: end,
                    else_label: None,
                    try_state,
                    unreachable: dead,
                    branched_to: false,
                });
                return false;
            }
            Instr::Else => {
                let parent_dead =
                    self.ctrls.len() >= 2 && self.ctrls[self.ctrls.len() - 2].unreachable;
                let frame_dead = self.ctrls.last().expect("matching if frame").unreachable;
                if !frame_dead {
                    self.flush_all();
                }
                let frame = self.ctrls.last_mut().expect("matching if frame");
                let else_lbl = frame.else_label.take().expect("if has else label");
                if !frame.unreachable {
                    self.asm.jmp(frame.end_label);
                }
                frame.kind = CtrlKind::Else;
                frame.unreachable = parent_dead;
                let restored_height = frame.base_height + frame.param_arity;
                let base_height = frame.base_height;
                let bt = frame.block_type;
                if !parent_dead {
                    self.asm.bind(else_lbl);
                    self.vstack.clear();
                    self.vstack.resize(restored_height, VSlot::Slot);
                    self.restore_block_gc(base_height, CtrlKind::Else, bt, true);
                    self.reg_in_use = 0;
                }
                return false;
            }
            Instr::End => {
                let frame = self.ctrls.pop().expect("matching control frame");
                let parent_dead = self.ctrls.last().is_some_and(|c| c.unreachable);
                if !parent_dead {
                    let is_direct_scalar_func_end = frame.kind == CtrlKind::Func
                        && !frame.branched_to
                        && !frame.unreachable
                        && self.sig.results.len() <= 1
                        && self.sig.results.first() != Some(&ValType::V128);
                    if !frame.unreachable && !is_direct_scalar_func_end {
                        self.flush_all();
                    }
                    if let Some(ts) = frame.try_state {
                        let end_pc = self.asm.pos() as u32;
                        if end_pc > ts.start_pc {
                            self.pending_try_tables.push(PendingTryTable {
                                start_pc: ts.start_pc,
                                end_pc,
                                frame_bytes: self.frame_bytes,
                                clauses: ts.clauses,
                            });
                        }
                    }
                    if let Some(else_lbl) = frame.else_label {
                        self.asm.bind(else_lbl);
                    }
                    self.asm.bind(frame.end_label);
                    if !is_direct_scalar_func_end {
                        self.vstack.clear();
                        self.vstack
                            .resize(frame.base_height + frame.result_arity, VSlot::Slot);
                        self.restore_block_gc(
                            frame.base_height,
                            frame.kind,
                            frame.block_type,
                            false,
                        );
                        self.reg_in_use = 0;
                    }
                }
                return false;
            }
            _ => {}
        }

        if self.is_unreachable() {
            return false;
        }

        match *instr {
            Instr::Unreachable => {
                self.emit_trap(TrapCode::Unreachable);
                self.enter_unreachable();
            }
            Instr::Nop => {}
            Instr::Br(depth) => {
                self.emit_branch(depth);
                self.enter_unreachable();
            }
            Instr::BrIf(depth) => {
                let idx = self.ctrls.len() - 1 - (depth as usize);
                self.ctrls[idx].branched_to = true;
                let (target_label, arity) = self.ctrls[idx].branch_target();
                if arity == 0 {
                    // Values below `dst_base` were already flushed when the target block opened;
                    // values above `dst_base` stay live in registers on fall-through.
                    let (cond, cond_idx) = self.pop_vslot();
                    if let VSlot::Imm32(c) = cond {
                        if c != 0 {
                            self.asm.jmp(target_label);
                        }
                    } else {
                        let creg = self.materialize_to_reg(cond, cond_idx, false);
                        self.asm.test_rr32(creg, creg);
                        self.free_reg(creg);
                        self.asm.jcc(Cc::Ne, target_label);
                    }
                } else {
                    self.flush_prefix(self.vstack.len() - 1);
                    let (cond, cond_idx) = self.pop_vslot();
                    let creg = self.materialize_to_reg(cond, cond_idx, false);
                    let skip = self.asm.label();
                    self.asm.test_rr32(creg, creg);
                    self.free_reg(creg);
                    self.asm.jcc(Cc::E, skip);
                    self.emit_branch(depth);
                    self.asm.bind(skip);
                }
            }
            Instr::BrTable {
                ref targets,
                default,
            } => {
                self.emit_br_table(targets, default);
                self.enter_unreachable();
            }
            Instr::Return => {
                let num_results = self.sig.results.len();
                let needs_call_rets =
                    num_results > 1 || self.sig.results.first() == Some(&ValType::V128);
                if !needs_call_rets {
                    if num_results == 1 {
                        let (val, idx) = self.pop_vslot();
                        self.load_vslot_into(Reg::Rax, val, idx, true);
                        self.free_vslot(val);
                    }
                    self.emit_restore_frame();
                    self.asm.ret();
                } else {
                    let depth = (self.ctrls.len() - 1) as u32;
                    self.emit_branch(depth);
                }
                self.enter_unreachable();
            }
            Instr::Call(func_idx) => self.emit_call(func_idx),
            Instr::CallIndirect {
                type_idx,
                table_idx,
            } => self.emit_call_indirect(type_idx, table_idx),
            Instr::ReturnCall(func_idx) => {
                self.emit_return_call(func_idx);
                self.enter_unreachable();
            }
            Instr::ReturnCallIndirect {
                type_idx,
                table_idx,
            } => {
                self.emit_return_call_indirect(type_idx, table_idx);
                self.enter_unreachable();
            }
            Instr::Throw(tag_idx) => {
                self.emit_throw(tag_idx);
                self.enter_unreachable();
            }
            Instr::ThrowRef => {
                self.emit_throw_ref();
                self.enter_unreachable();
            }

            // References
            Instr::RefNull(ht) => {
                let is_gc = self.val_is_gc(ValType::Ref(RefType::new(true, ht)));
                self.push_vslot_gc(VSlot::Imm64(NULL_REF as i64), is_gc);
            }
            Instr::RefIsNull => {
                let (val, idx) = self.pop_vslot();
                let r = self.materialize_to_reg(val, idx, true);
                let tmp = self.alloc_reg();
                self.asm.mov_ri64(tmp, NULL_REF);
                self.asm.cmp_rr64(r, tmp);
                self.free_reg(tmp);
                self.asm.setcc(Cc::E, r);
                self.asm.movzx_r8_32(r, r);
                self.push_reg(r);
            }
            Instr::RefFunc(idx) => {
                let dst = self.alloc_reg();
                self.asm
                    .load64(dst, VMCTX, offset_of!(VmCtx, func_addrs) as i32);
                self.asm.load32(dst, dst, (idx as i32) * 4);
                self.push_reg(dst);
            }
            Instr::CallRef(type_idx) => self.emit_call_ref(type_idx),
            Instr::ReturnCallRef(type_idx) => {
                self.emit_return_call_ref(type_idx);
                self.enter_unreachable();
            }
            Instr::RefEq => {
                let (rhs, ri) = self.pop_vslot();
                let (lhs, li) = self.pop_vslot();
                let rl = self.materialize_to_reg(lhs, li, true);
                let rr = self.materialize_to_reg(rhs, ri, true);
                self.asm.cmp_rr64(rl, rr);
                self.free_reg(rr);
                self.asm.setcc(Cc::E, rl);
                self.asm.movzx_r8_32(rl, rl);
                self.push_reg(rl);
            }
            Instr::RefAsNonNull => {
                let (val, idx, is_gc) = self.pop_vslot_gc();
                let r = self.materialize_to_reg(val, idx, true);
                let tmp = self.alloc_reg();
                self.asm.mov_ri64(tmp, NULL_REF);
                self.asm.cmp_rr64(r, tmp);
                self.free_reg(tmp);
                let ok = self.asm.label();
                self.asm.jcc(Cc::Ne, ok);
                self.emit_trap(TrapCode::NullReference);
                self.asm.bind(ok);
                self.push_reg_gc(r, is_gc);
            }
            Instr::BrOnNull(depth) => {
                self.flush_all();
                let ref_idx = self.vstack.len() - 1;
                self.asm.load64(Reg::Rax, Reg::Rbp, self.stack_off(ref_idx));
                self.asm.mov_ri64(Reg::Rcx, NULL_REF);
                self.asm.cmp_rr64(Reg::Rax, Reg::Rcx);
                let skip = self.asm.label();
                self.asm.jcc(Cc::Ne, skip);
                let (slot, _, is_gc) = self.pop_vslot_gc();
                self.emit_branch(depth);
                self.push_vslot_gc(slot, is_gc);
                self.asm.bind(skip);
            }
            Instr::BrOnNonNull(depth) => {
                self.flush_all();
                let ref_idx = self.vstack.len() - 1;
                self.asm.load64(Reg::Rax, Reg::Rbp, self.stack_off(ref_idx));
                self.asm.mov_ri64(Reg::Rcx, NULL_REF);
                self.asm.cmp_rr64(Reg::Rax, Reg::Rcx);
                let skip = self.asm.label();
                self.asm.jcc(Cc::E, skip);
                self.emit_branch(depth);
                self.asm.bind(skip);
                let _ = self.pop_vslot();
            }
            Instr::Gc(gc) => self.emit_gc(gc),

            // Parametric
            Instr::Drop => {
                let (slot, _) = self.pop_vslot();
                self.free_vslot(slot);
            }
            Instr::Select(_) => {
                if self.layout.uses_v128() {
                    self.flush_all();
                    self.pop_slot32(Reg::Rcx); // cond
                    let gc2 = self.layout.uses_gc() && *self.vstack_gc.last().unwrap();
                    self.pop_slot128(Xmm::Xmm1); // val2 (false)
                    let gc1 = self.layout.uses_gc() && *self.vstack_gc.last().unwrap();
                    self.pop_slot128(Xmm::Xmm0); // val1 (true)
                    let keep_true = self.asm.label();
                    self.asm.test_rr32(Reg::Rcx, Reg::Rcx);
                    self.asm.jcc(Cc::Ne, keep_true);
                    self.asm.movdqa_xx(Xmm::Xmm0, Xmm::Xmm1);
                    self.asm.bind(keep_true);
                    self.push_slot128(Xmm::Xmm0);
                    if self.layout.uses_gc() {
                        *self.vstack_gc.last_mut().unwrap() = gc1 || gc2;
                    }
                } else {
                    let (cond, cond_idx) = self.pop_vslot();
                    let (val2, idx2, gc2) = self.pop_vslot_gc();
                    let (val1, idx1, gc1) = self.pop_vslot_gc();
                    let res_gc = gc1 || gc2;
                    if let VSlot::Imm32(c) = cond {
                        if c != 0 {
                            self.free_vslot(val2);
                            self.push_vslot_gc(val1, res_gc);
                        } else {
                            self.free_vslot(val1);
                            self.push_vslot_gc(val2, res_gc);
                        }
                    } else {
                        let r1 = self.materialize_to_reg(val1, idx1, true);
                        let r2 = self.materialize_to_reg(val2, idx2, true);
                        let rc = self.materialize_to_reg(cond, cond_idx, false);
                        self.asm.test_rr32(rc, rc);
                        self.asm.cmovcc64(Cc::E, r1, r2);
                        self.free_reg(rc);
                        self.free_reg(r2);
                        self.push_reg_gc(r1, res_gc);
                    }
                }
            }

            // Variables
            Instr::LocalGet(idx) => {
                if self.local_ty(idx) == ValType::V128 {
                    self.flush_all();
                    self.asm.movdqu_xm(Xmm::Xmm0, Reg::Rbp, self.local_off(idx));
                    self.push_slot128(Xmm::Xmm0);
                } else {
                    let is_gc = self.local_is_gc(idx);
                    self.push_vslot_gc(VSlot::Local(idx), is_gc);
                }
            }
            Instr::LocalSet(idx) => {
                if self.local_ty(idx) == ValType::V128 {
                    self.flush_all();
                    self.pop_slot128(Xmm::Xmm0);
                    self.asm.movdqu_mx(Reg::Rbp, self.local_off(idx), Xmm::Xmm0);
                } else {
                    let (val, slot_idx) = self.pop_vslot();
                    if val != VSlot::Local(idx) {
                        self.spill_local_refs(idx);
                        if let Some(preg) = self.pinned_reg(idx) {
                            self.load_vslot_into(preg, val, slot_idx, true);
                            self.free_vslot(val);
                        } else if let VSlot::Local(src_idx) = val
                            && let Some(src_preg) = self.pinned_reg(src_idx)
                        {
                            self.asm.store64(Reg::Rbp, self.local_off(idx), src_preg);
                        } else {
                            let r = self.materialize_to_reg(val, slot_idx, true);
                            self.asm.store64(Reg::Rbp, self.local_off(idx), r);
                            self.free_reg(r);
                        }
                    }
                }
            }
            Instr::LocalTee(idx) => {
                if self.local_ty(idx) == ValType::V128 {
                    self.flush_all();
                    let top_off = self.stack_off(self.vstack.len() - 1);
                    self.asm.movdqu_xm(Xmm::Xmm0, Reg::Rbp, top_off);
                    self.asm.movdqu_mx(Reg::Rbp, self.local_off(idx), Xmm::Xmm0);
                } else {
                    let (val, slot_idx, val_gc) = self.pop_vslot_gc();
                    let is_gc = val_gc || self.local_is_gc(idx);
                    if val == VSlot::Local(idx) {
                        self.push_vslot_gc(val, is_gc);
                    } else {
                        self.spill_local_refs(idx);
                        if let Some(preg) = self.pinned_reg(idx) {
                            self.load_vslot_into(preg, val, slot_idx, true);
                            self.free_vslot(val);
                            self.push_vslot_gc(VSlot::Local(idx), is_gc);
                        } else {
                            let r = self.materialize_to_reg(val, slot_idx, true);
                            self.asm.store64(Reg::Rbp, self.local_off(idx), r);
                            self.push_reg_gc(r, is_gc);
                        }
                    }
                }
            }
            Instr::GlobalGet(idx) => {
                let ty = self.validated.globals()[idx as usize].val_type;
                if ty == ValType::V128 {
                    self.flush_all();
                    self.asm
                        .load64(Reg::R10, VMCTX, offset_of!(VmCtx, globals) as i32);
                    self.asm.load64(Reg::R10, Reg::R10, (idx as i32) * 8);
                    self.asm.movdqu_xm(Xmm::Xmm0, Reg::R10, 0);
                    self.push_slot128(Xmm::Xmm0);
                } else {
                    let is_gc = self.val_is_gc(ty);
                    let dst = self.alloc_reg();
                    self.asm
                        .load64(dst, VMCTX, offset_of!(VmCtx, globals) as i32);
                    self.asm.load64(dst, dst, (idx as i32) * 8);
                    self.asm.load64(dst, dst, 0);
                    self.push_reg_gc(dst, is_gc);
                }
            }
            Instr::GlobalSet(idx) => {
                let ty = self.validated.globals()[idx as usize].val_type;
                if ty == ValType::V128 {
                    self.flush_all();
                    self.pop_slot128(Xmm::Xmm0);
                    self.asm
                        .load64(Reg::R10, VMCTX, offset_of!(VmCtx, globals) as i32);
                    self.asm.load64(Reg::R10, Reg::R10, (idx as i32) * 8);
                    self.asm.movdqu_mx(Reg::R10, 0, Xmm::Xmm0);
                } else {
                    let (val, slot_idx) = self.pop_vslot();
                    let vreg = self.materialize_to_reg(val, slot_idx, true);
                    let ptr = self.alloc_reg();
                    self.asm
                        .load64(ptr, VMCTX, offset_of!(VmCtx, globals) as i32);
                    self.asm.load64(ptr, ptr, (idx as i32) * 8);
                    self.asm.store64(ptr, 0, vreg);
                    self.free_reg(ptr);
                    self.free_reg(vreg);
                }
            }

            // Tables
            Instr::TableGet(table_idx) => {
                let is_64 = self.table_is_64(table_idx);
                let is_gc = self.val_is_gc(ValType::Ref(
                    self.validated.tables()[table_idx as usize].elem_type,
                ));
                self.flush_all();
                self.emit_sync_fuel_to_ctx();
                self.pop_slot_addr(is_64, Reg::Rdx);
                self.asm.mov_rr64(Reg::Rdi, VMCTX);
                self.asm.mov_ri32(Reg::Rsi, table_idx);
                emit_call_helper(self.asm, offset_of!(RuntimeHelpers, table_get));
                self.push_rax_result_gc(is_gc);
            }
            Instr::TableSet(table_idx) => {
                let is_64 = self.table_is_64(table_idx);
                self.flush_all();
                self.emit_sync_fuel_to_ctx();
                self.pop_slot64(Reg::Rcx); // val
                self.pop_slot_addr(is_64, Reg::Rdx); // idx
                self.asm.mov_rr64(Reg::Rdi, VMCTX);
                self.asm.mov_ri32(Reg::Rsi, table_idx);
                emit_call_helper(self.asm, offset_of!(RuntimeHelpers, table_set));
            }
            Instr::TableSize(table_idx) => {
                self.flush_all();
                self.asm.mov_rr64(Reg::Rdi, VMCTX);
                self.asm.mov_ri32(Reg::Rsi, table_idx);
                emit_call_helper(self.asm, offset_of!(RuntimeHelpers, table_size));
                self.push_rax_result();
            }
            Instr::TableGrow(table_idx) => {
                let is_64 = self.table_is_64(table_idx);
                self.flush_all();
                self.emit_sync_fuel_to_ctx();
                self.pop_slot_addr(is_64, Reg::Rcx); // delta
                self.pop_slot64(Reg::Rdx); // init_val
                self.asm.mov_rr64(Reg::Rdi, VMCTX);
                self.asm.mov_ri32(Reg::Rsi, table_idx);
                emit_call_helper(self.asm, offset_of!(RuntimeHelpers, table_grow));
                self.emit_reload_fuel_from_ctx();
                self.push_rax_result();
            }
            Instr::TableFill(table_idx) => {
                let is_64 = self.table_is_64(table_idx);
                self.flush_all();
                self.emit_sync_fuel_to_ctx();
                self.pop_slot_addr(is_64, Reg::R8); // len
                self.pop_slot64(Reg::Rcx); // val
                self.pop_slot_addr(is_64, Reg::Rdx); // dst
                self.asm.mov_rr64(Reg::Rdi, VMCTX);
                self.asm.mov_ri32(Reg::Rsi, table_idx);
                emit_call_helper(self.asm, offset_of!(RuntimeHelpers, table_fill));
                self.emit_reload_fuel_from_ctx();
            }
            Instr::TableCopy { dst, src } => {
                let dst64 = self.table_is_64(dst);
                let src64 = self.table_is_64(src);
                self.flush_all();
                self.emit_sync_fuel_to_ctx();
                self.pop_slot_addr(dst64 && src64, Reg::R9); // len
                self.pop_slot_addr(src64, Reg::R8); // src_off
                self.pop_slot_addr(dst64, Reg::Rcx); // dst_off
                self.asm.mov_rr64(Reg::Rdi, VMCTX);
                self.asm.mov_ri32(Reg::Rsi, dst);
                self.asm.mov_ri32(Reg::Rdx, src);
                emit_call_helper(self.asm, offset_of!(RuntimeHelpers, table_copy));
                self.emit_reload_fuel_from_ctx();
            }
            Instr::TableInit {
                elem_idx,
                table_idx,
            } => {
                let is_64 = self.table_is_64(table_idx);
                self.flush_all();
                self.emit_sync_fuel_to_ctx();
                self.pop_slot32(Reg::R9); // len (always i32)
                self.pop_slot32(Reg::R8); // src_off (always i32)
                self.pop_slot_addr(is_64, Reg::Rcx); // dst_off
                self.asm.mov_rr64(Reg::Rdi, VMCTX);
                self.asm.mov_ri32(Reg::Rsi, elem_idx);
                self.asm.mov_ri32(Reg::Rdx, table_idx);
                emit_call_helper(self.asm, offset_of!(RuntimeHelpers, table_init));
                self.emit_reload_fuel_from_ctx();
            }
            Instr::ElemDrop(elem_idx) => {
                self.flush_all();
                self.asm.mov_rr64(Reg::Rdi, VMCTX);
                self.asm.mov_ri32(Reg::Rsi, elem_idx);
                emit_call_helper(self.asm, offset_of!(RuntimeHelpers, elem_drop));
            }

            // Memory loads (32-bit: zero-branch guard-page SFI; 64-bit: Spectre-clamped bounds check)
            Instr::I32Load(ma) | Instr::F32Load(ma) | Instr::I64Load32U(ma) => {
                self.emit_mem_load(ma, MemLoadKind::U32);
            }
            Instr::I64Load(ma) | Instr::F64Load(ma) => {
                self.emit_mem_load(ma, MemLoadKind::U64);
            }
            Instr::I32Load8U(ma) | Instr::I64Load8U(ma) => {
                self.emit_mem_load(ma, MemLoadKind::U8);
            }
            Instr::I32Load16U(ma) | Instr::I64Load16U(ma) => {
                self.emit_mem_load(ma, MemLoadKind::U16);
            }
            Instr::I32Load8S(ma) => {
                self.emit_mem_load(ma, MemLoadKind::S8_32);
            }
            Instr::I32Load16S(ma) => {
                self.emit_mem_load(ma, MemLoadKind::S16_32);
            }
            Instr::I64Load8S(ma) => {
                self.emit_mem_load(ma, MemLoadKind::S8_64);
            }
            Instr::I64Load16S(ma) => {
                self.emit_mem_load(ma, MemLoadKind::S16_64);
            }
            Instr::I64Load32S(ma) => {
                self.emit_mem_load(ma, MemLoadKind::S32_64);
            }

            // Memory stores
            Instr::I32Store(ma) | Instr::F32Store(ma) | Instr::I64Store32(ma) => {
                self.emit_mem_store(ma, 4);
            }
            Instr::I64Store(ma) | Instr::F64Store(ma) => {
                self.emit_mem_store(ma, 8);
            }
            Instr::I32Store8(ma) | Instr::I64Store8(ma) => {
                self.emit_mem_store(ma, 1);
            }
            Instr::I32Store16(ma) | Instr::I64Store16(ma) => {
                self.emit_mem_store(ma, 2);
            }

            Instr::MemorySize(mem_idx) => {
                self.flush_all();
                self.asm.mov_rr64(Reg::Rdi, VMCTX);
                self.asm.mov_ri32(Reg::Rsi, mem_idx);
                emit_call_helper(self.asm, offset_of!(RuntimeHelpers, memory_size));
                self.push_rax_result();
            }
            Instr::MemoryGrow(mem_idx) => {
                let is_64 = self.mem_is_64(mem_idx);
                self.flush_all();
                self.pop_slot_addr(is_64, Reg::Rdx);
                self.asm.mov_rr64(Reg::Rdi, VMCTX);
                self.asm.mov_ri32(Reg::Rsi, mem_idx);
                emit_call_helper(self.asm, offset_of!(RuntimeHelpers, memory_grow));
                self.push_rax_result();
            }
            Instr::MemoryCopy { dst, src } => {
                let dst64 = self.mem_is_64(dst);
                let src64 = self.mem_is_64(src);
                self.flush_all();
                self.emit_sync_fuel_to_ctx();
                self.pop_slot_addr(dst64 && src64, Reg::R9); // len
                self.pop_slot_addr(src64, Reg::R8); // src_off
                self.pop_slot_addr(dst64, Reg::Rcx); // dst_off
                self.asm.mov_rr64(Reg::Rdi, VMCTX);
                self.asm.mov_ri32(Reg::Rsi, dst);
                self.asm.mov_ri32(Reg::Rdx, src);
                emit_call_helper(self.asm, offset_of!(RuntimeHelpers, memory_copy));
                self.emit_reload_fuel_from_ctx();
            }
            Instr::MemoryFill(mem_idx) => {
                let is_64 = self.mem_is_64(mem_idx);
                self.flush_all();
                self.emit_sync_fuel_to_ctx();
                self.pop_slot_addr(is_64, Reg::R8); // len
                self.pop_slot32(Reg::Rcx); // val (always i32)
                self.pop_slot_addr(is_64, Reg::Rdx); // dst_off
                self.asm.mov_rr64(Reg::Rdi, VMCTX);
                self.asm.mov_ri32(Reg::Rsi, mem_idx);
                emit_call_helper(self.asm, offset_of!(RuntimeHelpers, memory_fill));
                self.emit_reload_fuel_from_ctx();
            }
            Instr::MemoryInit { data_idx, mem_idx } => {
                let is_64 = self.mem_is_64(mem_idx);
                self.flush_all();
                self.emit_sync_fuel_to_ctx();
                self.pop_slot32(Reg::R9); // len (always i32)
                self.pop_slot32(Reg::R8); // src_off (always i32)
                self.pop_slot_addr(is_64, Reg::Rcx); // dst_off
                self.asm.mov_rr64(Reg::Rdi, VMCTX);
                self.asm.mov_ri32(Reg::Rsi, data_idx);
                self.asm.mov_ri32(Reg::Rdx, mem_idx);
                emit_call_helper(self.asm, offset_of!(RuntimeHelpers, memory_init));
                self.emit_reload_fuel_from_ctx();
            }
            Instr::DataDrop(data_idx) => {
                self.flush_all();
                self.asm.mov_rr64(Reg::Rdi, VMCTX);
                self.asm.mov_ri32(Reg::Rsi, data_idx);
                emit_call_helper(self.asm, offset_of!(RuntimeHelpers, data_drop));
            }

            // Constants (lazy — zero x86-64 instructions emitted until consumed)
            Instr::I32Const(v) => self.push_vslot(VSlot::Imm32(v)),
            Instr::I64Const(v) => self.push_vslot(VSlot::Imm64(v)),
            Instr::F32Const(v) => self.push_vslot(VSlot::Imm32(v.to_bits() as i32)),
            Instr::F64Const(v) => self.push_vslot(VSlot::Imm64(v.to_bits() as i64)),

            // i32 comparisons (with compare+branch lookahead fusion)
            Instr::I32Eqz => return self.emit_eqz(false, next),
            Instr::I32Eq => return self.emit_cmp32(Cc::E, next),
            Instr::I32Ne => return self.emit_cmp32(Cc::Ne, next),
            Instr::I32LtS => return self.emit_cmp32(Cc::L, next),
            Instr::I32LtU => return self.emit_cmp32(Cc::B, next),
            Instr::I32GtS => return self.emit_cmp32(Cc::G, next),
            Instr::I32GtU => return self.emit_cmp32(Cc::A, next),
            Instr::I32LeS => return self.emit_cmp32(Cc::Le, next),
            Instr::I32LeU => return self.emit_cmp32(Cc::Be, next),
            Instr::I32GeS => return self.emit_cmp32(Cc::Ge, next),
            Instr::I32GeU => return self.emit_cmp32(Cc::Ae, next),

            // i64 comparisons (with compare+branch lookahead fusion)
            Instr::I64Eqz => return self.emit_eqz(true, next),
            Instr::I64Eq => return self.emit_cmp64(Cc::E, next),
            Instr::I64Ne => return self.emit_cmp64(Cc::Ne, next),
            Instr::I64LtS => return self.emit_cmp64(Cc::L, next),
            Instr::I64LtU => return self.emit_cmp64(Cc::B, next),
            Instr::I64GtS => return self.emit_cmp64(Cc::G, next),
            Instr::I64GtU => return self.emit_cmp64(Cc::A, next),
            Instr::I64LeS => return self.emit_cmp64(Cc::Le, next),
            Instr::I64LeU => return self.emit_cmp64(Cc::Be, next),
            Instr::I64GeS => return self.emit_cmp64(Cc::Ge, next),
            Instr::I64GeU => return self.emit_cmp64(Cc::Ae, next),

            // f32 comparisons
            Instr::F32Eq => self.emit_fcmp32_eq(false),
            Instr::F32Ne => self.emit_fcmp32_eq(true),
            Instr::F32Lt => return self.emit_fcmp32_ord(Cc::A, true, next),
            Instr::F32Gt => return self.emit_fcmp32_ord(Cc::A, false, next),
            Instr::F32Le => return self.emit_fcmp32_ord(Cc::Ae, true, next),
            Instr::F32Ge => return self.emit_fcmp32_ord(Cc::Ae, false, next),

            // f64 comparisons
            Instr::F64Eq => self.emit_fcmp64_eq(false),
            Instr::F64Ne => self.emit_fcmp64_eq(true),
            Instr::F64Lt => return self.emit_fcmp64_ord(Cc::A, true, next),
            Instr::F64Gt => return self.emit_fcmp64_ord(Cc::A, false, next),
            Instr::F64Le => return self.emit_fcmp64_ord(Cc::Ae, true, next),
            Instr::F64Ge => return self.emit_fcmp64_ord(Cc::Ae, false, next),

            // i32 numeric
            Instr::I32Clz => {
                let (v, i) = self.pop_vslot();
                let r = self.materialize_to_reg(v, i, false);
                self.asm.lzcnt32(r, r);
                self.push_reg(r);
            }
            Instr::I32Ctz => {
                let (v, i) = self.pop_vslot();
                let r = self.materialize_to_reg(v, i, false);
                self.asm.tzcnt32(r, r);
                self.push_reg(r);
            }
            Instr::I32Popcnt => {
                let (v, i) = self.pop_vslot();
                let r = self.materialize_to_reg(v, i, false);
                self.asm.popcnt32(r, r);
                self.push_reg(r);
            }
            Instr::I32Add => return self.emit_int_bin32(IntBinOp::Add, next),
            Instr::I32Sub => return self.emit_int_bin32(IntBinOp::Sub, next),
            Instr::I32Mul => return self.emit_int_bin32(IntBinOp::Mul, next),
            Instr::I32And => return self.emit_int_bin32(IntBinOp::And, next),
            Instr::I32Or => return self.emit_int_bin32(IntBinOp::Or, next),
            Instr::I32Xor => return self.emit_int_bin32(IntBinOp::Xor, next),
            Instr::I32Shl => return self.emit_int_bin32(IntBinOp::Shl, next),
            Instr::I32ShrS => return self.emit_int_bin32(IntBinOp::ShrS, next),
            Instr::I32ShrU => return self.emit_int_bin32(IntBinOp::ShrU, next),
            Instr::I32Rotl => return self.emit_int_bin32(IntBinOp::Rotl, next),
            Instr::I32Rotr => return self.emit_int_bin32(IntBinOp::Rotr, next),
            Instr::I32DivS => self.emit_div_rem_32(true, false),
            Instr::I32DivU => self.emit_div_rem_32(false, false),
            Instr::I32RemS => self.emit_div_rem_32(true, true),
            Instr::I32RemU => self.emit_div_rem_32(false, true),

            // i64 numeric
            Instr::I64Clz => {
                let (v, i) = self.pop_vslot();
                let r = self.materialize_to_reg(v, i, true);
                self.asm.lzcnt64(r, r);
                self.push_reg(r);
            }
            Instr::I64Ctz => {
                let (v, i) = self.pop_vslot();
                let r = self.materialize_to_reg(v, i, true);
                self.asm.tzcnt64(r, r);
                self.push_reg(r);
            }
            Instr::I64Popcnt => {
                let (v, i) = self.pop_vslot();
                let r = self.materialize_to_reg(v, i, true);
                self.asm.popcnt64(r, r);
                self.push_reg(r);
            }
            Instr::I64Add => return self.emit_int_bin64(IntBinOp::Add, next),
            Instr::I64Sub => return self.emit_int_bin64(IntBinOp::Sub, next),
            Instr::I64Mul => return self.emit_int_bin64(IntBinOp::Mul, next),
            Instr::I64And => return self.emit_int_bin64(IntBinOp::And, next),
            Instr::I64Or => return self.emit_int_bin64(IntBinOp::Or, next),
            Instr::I64Xor => return self.emit_int_bin64(IntBinOp::Xor, next),
            Instr::I64Shl => return self.emit_int_bin64(IntBinOp::Shl, next),
            Instr::I64ShrS => return self.emit_int_bin64(IntBinOp::ShrS, next),
            Instr::I64ShrU => return self.emit_int_bin64(IntBinOp::ShrU, next),
            Instr::I64Rotl => return self.emit_int_bin64(IntBinOp::Rotl, next),
            Instr::I64Rotr => return self.emit_int_bin64(IntBinOp::Rotr, next),
            Instr::I64DivS => self.emit_div_rem_64(true, false),
            Instr::I64DivU => self.emit_div_rem_64(false, false),
            Instr::I64RemS => self.emit_div_rem_64(true, true),
            Instr::I64RemU => self.emit_div_rem_64(false, true),

            // f32 numeric
            Instr::F32Abs => {
                let (v, i) = self.pop_vslot();
                let r = self.materialize_to_reg(v, i, false);
                self.asm.and_ri32(r, 0x7fff_ffff);
                self.push_reg(r);
            }
            Instr::F32Neg => {
                let (v, i) = self.pop_vslot();
                let r = self.materialize_to_reg(v, i, false);
                self.asm.xor_ri32(r, 0x8000_0000u32 as i32);
                self.push_reg(r);
            }
            Instr::F32Ceil => {
                self.emit_f32_unop(|a| a.roundss(Xmm::Xmm0, Xmm::Xmm0, RoundMode::Ceil))
            }
            Instr::F32Floor => {
                self.emit_f32_unop(|a| a.roundss(Xmm::Xmm0, Xmm::Xmm0, RoundMode::Floor));
            }
            Instr::F32Trunc => {
                self.emit_f32_unop(|a| a.roundss(Xmm::Xmm0, Xmm::Xmm0, RoundMode::Trunc));
            }
            Instr::F32Nearest => {
                self.emit_f32_unop(|a| a.roundss(Xmm::Xmm0, Xmm::Xmm0, RoundMode::NearestEven));
            }
            Instr::F32Sqrt => self.emit_f32_unop(|a| a.sqrtss(Xmm::Xmm0, Xmm::Xmm0)),
            Instr::F32Add => self.emit_f32_binop(|a| a.addss(Xmm::Xmm0, Xmm::Xmm1)),
            Instr::F32Sub => self.emit_f32_binop(|a| a.subss(Xmm::Xmm0, Xmm::Xmm1)),
            Instr::F32Mul => self.emit_f32_binop(|a| a.mulss(Xmm::Xmm0, Xmm::Xmm1)),
            Instr::F32Div => self.emit_f32_binop(|a| a.divss(Xmm::Xmm0, Xmm::Xmm1)),
            Instr::F32Min => self.emit_helper_bin32(offset_of!(RuntimeHelpers, f32_min)),
            Instr::F32Max => self.emit_helper_bin32(offset_of!(RuntimeHelpers, f32_max)),
            Instr::F32Copysign => {
                let (rhs, ri) = self.pop_vslot();
                let (lhs, li) = self.pop_vslot();
                let rl = self.materialize_to_reg(lhs, li, false);
                let rr = self.materialize_to_reg(rhs, ri, false);
                self.asm.and_ri32(rl, 0x7fff_ffff);
                self.asm.and_ri32(rr, 0x8000_0000u32 as i32);
                self.asm.or_rr32(rl, rr);
                self.free_reg(rr);
                self.push_reg(rl);
            }

            // f64 numeric
            Instr::F64Abs => {
                let (v, i) = self.pop_vslot();
                let r = self.materialize_to_reg(v, i, true);
                let tmp = self.alloc_reg();
                self.asm.mov_ri64(tmp, 0x7fff_ffff_ffff_ffff);
                self.asm.and_rr64(r, tmp);
                self.free_reg(tmp);
                self.push_reg(r);
            }
            Instr::F64Neg => {
                let (v, i) = self.pop_vslot();
                let r = self.materialize_to_reg(v, i, true);
                let tmp = self.alloc_reg();
                self.asm.mov_ri64(tmp, 0x8000_0000_0000_0000);
                self.asm.xor_rr64(r, tmp);
                self.free_reg(tmp);
                self.push_reg(r);
            }
            Instr::F64Ceil => {
                self.emit_f64_unop(|a| a.roundsd(Xmm::Xmm0, Xmm::Xmm0, RoundMode::Ceil))
            }
            Instr::F64Floor => {
                self.emit_f64_unop(|a| a.roundsd(Xmm::Xmm0, Xmm::Xmm0, RoundMode::Floor));
            }
            Instr::F64Trunc => {
                self.emit_f64_unop(|a| a.roundsd(Xmm::Xmm0, Xmm::Xmm0, RoundMode::Trunc));
            }
            Instr::F64Nearest => {
                self.emit_f64_unop(|a| a.roundsd(Xmm::Xmm0, Xmm::Xmm0, RoundMode::NearestEven));
            }
            Instr::F64Sqrt => self.emit_f64_unop(|a| a.sqrtsd(Xmm::Xmm0, Xmm::Xmm0)),
            Instr::F64Add => self.emit_f64_binop(|a| a.addsd(Xmm::Xmm0, Xmm::Xmm1)),
            Instr::F64Sub => self.emit_f64_binop(|a| a.subsd(Xmm::Xmm0, Xmm::Xmm1)),
            Instr::F64Mul => self.emit_f64_binop(|a| a.mulsd(Xmm::Xmm0, Xmm::Xmm1)),
            Instr::F64Div => self.emit_f64_binop(|a| a.divsd(Xmm::Xmm0, Xmm::Xmm1)),
            Instr::F64Min => self.emit_helper_bin64(offset_of!(RuntimeHelpers, f64_min)),
            Instr::F64Max => self.emit_helper_bin64(offset_of!(RuntimeHelpers, f64_max)),
            Instr::F64Copysign => {
                let (rhs, ri) = self.pop_vslot();
                let (lhs, li) = self.pop_vslot();
                let rl = self.materialize_to_reg(lhs, li, true);
                let rr = self.materialize_to_reg(rhs, ri, true);
                let tmp = self.alloc_reg();
                self.asm.mov_ri64(tmp, 0x7fff_ffff_ffff_ffff);
                self.asm.and_rr64(rl, tmp);
                self.asm.mov_ri64(tmp, 0x8000_0000_0000_0000);
                self.asm.and_rr64(rr, tmp);
                self.asm.or_rr64(rl, rr);
                self.free_reg(tmp);
                self.free_reg(rr);
                self.push_reg(rl);
            }

            // Conversions & reinterpretations
            Instr::I32WrapI64 => {
                let (v, i) = self.pop_vslot();
                if let VSlot::Imm64(c) = v {
                    self.push_vslot(VSlot::Imm32(c as i32));
                } else {
                    let r = self.materialize_to_reg(v, i, false);
                    self.asm.mov_rr32(r, r);
                    self.push_reg(r);
                }
            }
            Instr::I64ExtendI32S => {
                let (v, i) = self.pop_vslot();
                if let VSlot::Imm32(c) = v {
                    self.push_vslot(VSlot::Imm64(i64::from(c)));
                } else {
                    let r = self.materialize_to_reg(v, i, false);
                    self.asm.movsxd_r32_64(r, r);
                    self.push_reg(r);
                }
            }
            Instr::I64ExtendI32U => {
                let (v, i) = self.pop_vslot();
                if let VSlot::Imm32(c) = v {
                    self.push_vslot(VSlot::Imm64(u64::from(c as u32) as i64));
                } else {
                    let was_reg = matches!(v, VSlot::Reg(_));
                    let r = self.materialize_to_reg(v, i, false);
                    if was_reg {
                        self.asm.mov_rr32(r, r);
                    }
                    self.push_reg(r);
                }
            }
            Instr::I32TruncF32S => {
                self.emit_helper_ctx_u32(offset_of!(RuntimeHelpers, i32_trunc_f32_s));
            }
            Instr::I32TruncF32U => {
                self.emit_helper_ctx_u32(offset_of!(RuntimeHelpers, i32_trunc_f32_u));
            }
            Instr::I32TruncF64S => {
                self.emit_helper_ctx_u64(offset_of!(RuntimeHelpers, i32_trunc_f64_s));
            }
            Instr::I32TruncF64U => {
                self.emit_helper_ctx_u64(offset_of!(RuntimeHelpers, i32_trunc_f64_u));
            }
            Instr::I64TruncF32S => {
                self.emit_helper_ctx_u32(offset_of!(RuntimeHelpers, i64_trunc_f32_s));
            }
            Instr::I64TruncF32U => {
                self.emit_helper_ctx_u32(offset_of!(RuntimeHelpers, i64_trunc_f32_u));
            }
            Instr::I64TruncF64S => {
                self.emit_helper_ctx_u64(offset_of!(RuntimeHelpers, i64_trunc_f64_s));
            }
            Instr::I64TruncF64U => {
                self.emit_helper_ctx_u64(offset_of!(RuntimeHelpers, i64_trunc_f64_u));
            }
            Instr::F32ConvertI32S => {
                let (v, i) = self.pop_vslot();
                let r = self.materialize_to_reg(v, i, false);
                self.asm.cvtsi2ss32(Xmm::Xmm0, r);
                self.asm.movd_rx(r, Xmm::Xmm0);
                self.push_reg(r);
            }
            Instr::F32ConvertI32U => {
                let (v, i) = self.pop_vslot();
                let was_reg = matches!(v, VSlot::Reg(_));
                let r = self.materialize_to_reg(v, i, false);
                if was_reg {
                    self.asm.mov_rr32(r, r);
                }
                self.asm.cvtsi2ss64(Xmm::Xmm0, r);
                self.asm.movd_rx(r, Xmm::Xmm0);
                self.push_reg(r);
            }
            Instr::F32ConvertI64S => {
                let (v, i) = self.pop_vslot();
                let r = self.materialize_to_reg(v, i, true);
                self.asm.cvtsi2ss64(Xmm::Xmm0, r);
                self.asm.movd_rx(r, Xmm::Xmm0);
                self.push_reg(r);
            }
            Instr::F32ConvertI64U => {
                self.emit_helper_un64(offset_of!(RuntimeHelpers, f32_convert_i64_u));
            }
            Instr::F32DemoteF64 => {
                let (v, i) = self.pop_vslot();
                let r = self.materialize_to_reg(v, i, true);
                self.asm.movq_xr(Xmm::Xmm0, r);
                self.asm.cvtsd2ss(Xmm::Xmm0, Xmm::Xmm0);
                self.asm.movd_rx(r, Xmm::Xmm0);
                self.push_reg(r);
            }
            Instr::F64ConvertI32S => {
                let (v, i) = self.pop_vslot();
                let r = self.materialize_to_reg(v, i, false);
                self.asm.cvtsi2sd32(Xmm::Xmm0, r);
                self.asm.movq_rx(r, Xmm::Xmm0);
                self.push_reg(r);
            }
            Instr::F64ConvertI32U => {
                let (v, i) = self.pop_vslot();
                let was_reg = matches!(v, VSlot::Reg(_));
                let r = self.materialize_to_reg(v, i, false);
                if was_reg {
                    self.asm.mov_rr32(r, r);
                }
                self.asm.cvtsi2sd64(Xmm::Xmm0, r);
                self.asm.movq_rx(r, Xmm::Xmm0);
                self.push_reg(r);
            }
            Instr::F64ConvertI64S => {
                let (v, i) = self.pop_vslot();
                let r = self.materialize_to_reg(v, i, true);
                self.asm.cvtsi2sd64(Xmm::Xmm0, r);
                self.asm.movq_rx(r, Xmm::Xmm0);
                self.push_reg(r);
            }
            Instr::F64ConvertI64U => {
                self.emit_helper_un64(offset_of!(RuntimeHelpers, f64_convert_i64_u));
            }
            Instr::F64PromoteF32 => {
                let (v, i) = self.pop_vslot();
                let r = self.materialize_to_reg(v, i, false);
                self.asm.movd_xr(Xmm::Xmm0, r);
                self.asm.cvtss2sd(Xmm::Xmm0, Xmm::Xmm0);
                self.asm.movq_rx(r, Xmm::Xmm0);
                self.push_reg(r);
            }
            Instr::I32ReinterpretF32
            | Instr::I64ReinterpretF64
            | Instr::F32ReinterpretI32
            | Instr::F64ReinterpretI64 => {
                // Bit-preserving no-op in uniform 64-bit slots.
            }

            // Sign extension
            Instr::I32Extend8S => {
                let (v, i) = self.pop_vslot();
                let r = self.materialize_to_reg(v, i, false);
                self.asm.movsx_r8_32(r, r);
                self.push_reg(r);
            }
            Instr::I32Extend16S => {
                let (v, i) = self.pop_vslot();
                let r = self.materialize_to_reg(v, i, false);
                self.asm.movsx_r16_32(r, r);
                self.push_reg(r);
            }
            Instr::I64Extend8S => {
                let (v, i) = self.pop_vslot();
                let r = self.materialize_to_reg(v, i, true);
                self.asm.movsx_r8_64(r, r);
                self.push_reg(r);
            }
            Instr::I64Extend16S => {
                let (v, i) = self.pop_vslot();
                let r = self.materialize_to_reg(v, i, true);
                self.asm.movsx_r16_64(r, r);
                self.push_reg(r);
            }
            Instr::I64Extend32S => {
                let (v, i) = self.pop_vslot();
                let r = self.materialize_to_reg(v, i, false);
                self.asm.movsxd_r32_64(r, r);
                self.push_reg(r);
            }

            // Saturating float-to-int truncations
            Instr::I32TruncSatF32S => {
                self.emit_helper_un32(offset_of!(RuntimeHelpers, i32_trunc_sat_f32_s));
            }
            Instr::I32TruncSatF32U => {
                self.emit_helper_un32(offset_of!(RuntimeHelpers, i32_trunc_sat_f32_u));
            }
            Instr::I32TruncSatF64S => {
                self.emit_helper_un64(offset_of!(RuntimeHelpers, i32_trunc_sat_f64_s));
            }
            Instr::I32TruncSatF64U => {
                self.emit_helper_un64(offset_of!(RuntimeHelpers, i32_trunc_sat_f64_u));
            }
            Instr::I64TruncSatF32S => {
                self.emit_helper_un32(offset_of!(RuntimeHelpers, i64_trunc_sat_f32_s));
            }
            Instr::I64TruncSatF32U => {
                self.emit_helper_un32(offset_of!(RuntimeHelpers, i64_trunc_sat_f32_u));
            }
            Instr::I64TruncSatF64S => {
                self.emit_helper_un64(offset_of!(RuntimeHelpers, i64_trunc_sat_f64_s));
            }
            Instr::I64TruncSatF64U => {
                self.emit_helper_un64(offset_of!(RuntimeHelpers, i64_trunc_sat_f64_u));
            }
            Instr::Simd(s) => self.emit_simd(s),

            Instr::Block(_)
            | Instr::Loop(_)
            | Instr::If(_)
            | Instr::Else
            | Instr::TryTable { .. }
            | Instr::End => {
                unreachable!("handled above")
            }
        }
        false
    }

    /// Prepares a 32-bit linear-memory address for zero-branch guard-page SFI.
    ///
    /// Returns `(base_reg, base_is_owned, opt_index_reg, disp)` where:
    /// - If `opt_index_reg` is `None`, the effective address is `[base_reg + disp]` (`0 <= disp <= i32::MAX`).
    /// - If `opt_index_reg` is `Some(idx)`, `idx` is strictly zero-extended to `0..=u32::MAX` (or
    ///   `u32 + u32 < 8 GiB` when `ma.offset > i32::MAX`), and `0 <= disp <= i32::MAX`.
    fn prep_mem32_addr(
        &mut self,
        ma: MemArg,
        addr: VSlot,
        addr_idx: usize,
        allow_direct_disp: bool,
    ) -> (Reg, bool, Option<Reg>, i32) {
        let (base, base_owned) = if ma.mem_idx == 0 {
            (MEM0, false)
        } else {
            let b = self.alloc_reg();
            self.asm
                .load64(b, VMCTX, offset_of!(VmCtx, memories) as i32);
            self.asm.load64(b, b, (ma.mem_idx as i32) * 8);
            self.asm.load64(b, b, offset_of!(MemoryView, base) as i32);
            (b, true)
        };

        if let VSlot::Imm32(c) = addr {
            let eff = u64::from(c as u32) + ma.offset;
            if allow_direct_disp && eff <= i32::MAX as u64 {
                return (base, base_owned, None, eff as i32);
            }
            let idx = self.alloc_reg();
            if eff == 0 {
                self.asm.xor_rr32(idx, idx);
            } else if eff <= u32::MAX as u64 {
                self.asm.mov_ri32(idx, eff as u32);
            } else {
                self.asm.mov_ri64(idx, eff);
            }
            return (base, base_owned, Some(idx), 0);
        }

        // Materialize guest u32 index strictly zero-extended into 64-bit `idx`.
        let was_reg = matches!(addr, VSlot::Reg(_));
        let idx = self.materialize_to_reg(addr, addr_idx, false);
        if was_reg {
            // Guarantee upper 32 bits are 0 for ironclad guard-page SFI.
            self.asm.mov_rr32(idx, idx);
        }

        // Only fold `ma.offset` into x86-64 signed `disp32` when `0 <= ma.offset <= i32::MAX`.
        // Offsets >= 0x8000_0000 MUST be zero-extended and added in 64-bit to prevent negative disp!
        if ma.offset <= i32::MAX as u64 {
            (base, base_owned, Some(idx), ma.offset as i32)
        } else {
            let off_reg = self.alloc_reg();
            self.asm.mov_ri32(off_reg, ma.offset as u32);
            self.asm.add_rr64(idx, off_reg);
            self.free_reg(off_reg);
            (base, base_owned, Some(idx), 0)
        }
    }

    fn emit_mem_load(&mut self, ma: MemArg, kind: MemLoadKind) {
        if self.mem_is_64(ma.mem_idx) {
            self.flush_all();
            let base = self.prep_mem_addr(ma, kind.width());
            match kind {
                MemLoadKind::U8 => self.asm.load_u8_idx(Reg::Rax, base, Reg::Rax, 0),
                MemLoadKind::U16 => self.asm.load_u16_idx(Reg::Rax, base, Reg::Rax, 0),
                MemLoadKind::U32 => self.asm.load32_idx(Reg::Rax, base, Reg::Rax, 0),
                MemLoadKind::U64 => self.asm.load64_idx(Reg::Rax, base, Reg::Rax, 0),
                MemLoadKind::S8_32 => self.asm.load_s8_32_idx(Reg::Rax, base, Reg::Rax, 0),
                MemLoadKind::S16_32 => self.asm.load_s16_32_idx(Reg::Rax, base, Reg::Rax, 0),
                MemLoadKind::S8_64 => self.asm.load_s8_64_idx(Reg::Rax, base, Reg::Rax, 0),
                MemLoadKind::S16_64 => self.asm.load_s16_64_idx(Reg::Rax, base, Reg::Rax, 0),
                MemLoadKind::S32_64 => self.asm.load_s32_64_idx(Reg::Rax, base, Reg::Rax, 0),
            }
            self.push_rax_result();
            return;
        }

        let (addr, addr_idx) = self.pop_vslot();
        let allow_direct = matches!(kind, MemLoadKind::U32 | MemLoadKind::U64);
        let (base, base_owned, opt_idx, disp) =
            self.prep_mem32_addr(ma, addr, addr_idx, allow_direct);
        let dst = match opt_idx {
            Some(idx) => {
                match kind {
                    MemLoadKind::U8 => self.asm.load_u8_idx(idx, base, idx, disp),
                    MemLoadKind::U16 => self.asm.load_u16_idx(idx, base, idx, disp),
                    MemLoadKind::U32 => self.asm.load32_idx(idx, base, idx, disp),
                    MemLoadKind::U64 => self.asm.load64_idx(idx, base, idx, disp),
                    MemLoadKind::S8_32 => self.asm.load_s8_32_idx(idx, base, idx, disp),
                    MemLoadKind::S16_32 => self.asm.load_s16_32_idx(idx, base, idx, disp),
                    MemLoadKind::S8_64 => self.asm.load_s8_64_idx(idx, base, idx, disp),
                    MemLoadKind::S16_64 => self.asm.load_s16_64_idx(idx, base, idx, disp),
                    MemLoadKind::S32_64 => self.asm.load_s32_64_idx(idx, base, idx, disp),
                }
                if base_owned {
                    self.free_reg(base);
                }
                idx
            }
            None => {
                let dst = if base_owned { base } else { self.alloc_reg() };
                match kind {
                    MemLoadKind::U32 => self.asm.load32(dst, base, disp),
                    MemLoadKind::U64 => self.asm.load64(dst, base, disp),
                    _ => unreachable!("direct disp only enabled for U32/U64"),
                }
                dst
            }
        };
        self.push_reg(dst);
    }

    fn emit_mem_store(&mut self, ma: MemArg, width: u32) {
        if self.mem_is_64(ma.mem_idx) {
            self.flush_all();
            self.pop_slot64(Reg::Rdx);
            let base = self.prep_mem_addr(ma, width);
            match width {
                1 => self.asm.store8_idx(base, Reg::Rax, 0, Reg::Rdx),
                2 => self.asm.store16_idx(base, Reg::Rax, 0, Reg::Rdx),
                4 => self.asm.store32_idx(base, Reg::Rax, 0, Reg::Rdx),
                8 => self.asm.store64_idx(base, Reg::Rax, 0, Reg::Rdx),
                _ => unreachable!("invalid store width"),
            }
            return;
        }

        let (val, val_idx) = self.pop_vslot();
        let (addr, addr_idx) = self.pop_vslot();
        // If `val` is a pinned local (`r14`/`r15`), store directly from `preg` without allocating a scratch reg!
        let (vreg, vreg_owned) = if let VSlot::Local(l) = val
            && let Some(preg) = self.pinned_reg(l)
        {
            (preg, false)
        } else {
            (self.materialize_to_reg(val, val_idx, width == 8), true)
        };
        let allow_direct = width == 4 || width == 8;
        let (base, base_owned, opt_idx, disp) =
            self.prep_mem32_addr(ma, addr, addr_idx, allow_direct);
        match opt_idx {
            Some(idx) => {
                match width {
                    1 => self.asm.store8_idx(base, idx, disp, vreg),
                    2 => self.asm.store16_idx(base, idx, disp, vreg),
                    4 => self.asm.store32_idx(base, idx, disp, vreg),
                    8 => self.asm.store64_idx(base, idx, disp, vreg),
                    _ => unreachable!("invalid store width"),
                }
                self.free_reg(idx);
            }
            None => match width {
                4 => self.asm.store32(base, disp, vreg),
                8 => self.asm.store64(base, disp, vreg),
                _ => unreachable!("direct disp only enabled for 4/8-byte stores"),
            },
        }
        if base_owned {
            self.free_reg(base);
        }
        if vreg_owned {
            self.free_reg(vreg);
        }
    }

    /// Pops the dynamic guest offset into `rax`, adds `memarg.offset`, and
    /// returns the register holding the target linear memory's base pointer.
    ///
    /// - 32-bit memories: zero-branch guard-page SFI (`u32 + u32 < 8 GiB`).
    /// - 64-bit memories (`Memory64`): overflow-safe software bounds check plus
    ///   Spectre v1 `cmov` index clamping confining speculative accesses strictly
    ///   to `[base, base + max(byte_len, width))` (where `base + byte_len..` is `PROT_NONE`).
    ///
    /// Preserves `rdx` (used by store instructions to hold the store value).
    fn prep_mem_addr(&mut self, ma: MemArg, width: u32) -> Reg {
        if !self.mem_is_64(ma.mem_idx) {
            self.pop_slot32(Reg::Rax);
            if ma.offset != 0 {
                self.asm.mov_ri32(Reg::Rcx, ma.offset as u32);
                self.asm.add_rr64(Reg::Rax, Reg::Rcx);
            }
            if ma.mem_idx == 0 {
                return MEM0;
            }
            self.asm
                .load64(Reg::R10, VMCTX, offset_of!(VmCtx, memories) as i32);
            self.asm.load64(Reg::R10, Reg::R10, (ma.mem_idx as i32) * 8);
            self.asm
                .load64(Reg::R10, Reg::R10, offset_of!(MemoryView, base) as i32);
            return Reg::R10;
        }

        // Memory64 path: full 64-bit address + overflow check + Spectre v1 `cmov` clamp.
        let oob_lbl = self.oob_trap_label();
        self.pop_slot64(Reg::Rax);
        if ma.offset != 0 {
            self.asm.mov_ri64(Reg::Rcx, ma.offset);
            self.asm.add_rr64(Reg::Rax, Reg::Rcx);
            self.asm.jcc(Cc::B, oob_lbl); // CF=1 on u64 wrap-around
        }

        // Load `MemoryView*` into `r10`, `byte_len` into `r11`.
        self.asm
            .load64(Reg::R10, VMCTX, offset_of!(VmCtx, memories) as i32);
        self.asm.load64(Reg::R10, Reg::R10, (ma.mem_idx as i32) * 8);
        self.asm
            .load64(Reg::R11, Reg::R10, offset_of!(MemoryView, byte_len) as i32);

        // Compute `r11 = byte_len - width`, clamping underflow to 0 without altering flags.
        self.asm.xor_rr32(Reg::Rcx, Reg::Rcx);
        self.asm.sub_ri64(Reg::R11, width as i32);
        self.asm.cmovcc64(Cc::B, Reg::R11, Reg::Rcx);
        self.asm.jcc(Cc::B, oob_lbl);

        // Check `ea <= byte_len - width`, clamping speculative OOB `ea` to 0 (`cmova` preserves flags).
        self.asm.cmp_rr64(Reg::Rax, Reg::R11);
        self.asm.cmovcc64(Cc::A, Reg::Rax, Reg::Rcx);
        self.asm.jcc(Cc::A, oob_lbl);

        if ma.mem_idx == 0 {
            MEM0
        } else {
            self.asm
                .load64(Reg::R10, Reg::R10, offset_of!(MemoryView, base) as i32);
            Reg::R10
        }
    }

    fn emit_br_table(&mut self, targets: &[u32], default: u32) {
        self.flush_all();
        self.pop_slot32(Reg::Rax);
        if targets.is_empty() {
            self.emit_branch(default);
            return;
        }

        // Deduplicate branch depths so each distinct target gets one tiny forwarding stub.
        let mut depth_stubs: HashMap<u32, Label> = HashMap::new();
        let default_stub = *depth_stubs
            .entry(default)
            .or_insert_with(|| self.asm.label());
        for &d in targets {
            depth_stubs.entry(d).or_insert_with(|| self.asm.label());
        }

        let len = targets.len() as u32;
        self.asm.mov_ri32(Reg::Rcx, len);
        self.asm.cmp_rr32(Reg::Rax, Reg::Rcx);
        self.asm.jcc(Cc::Ae, default_stub);

        let table_base = self.asm.label();
        self.asm.lea_rip(Reg::R10, table_base);
        self.asm.load_s32_scaled4(Reg::R11, Reg::R10, Reg::Rax);
        self.asm.add_rr64(Reg::R10, Reg::R11);
        self.asm.jmp_r(Reg::R10);

        self.asm.bind(table_base);
        for &d in targets {
            let stub = depth_stubs[&d];
            self.asm.emit_jump_table_entry(table_base, stub);
        }

        let mut ordered: Vec<(u32, Label)> = depth_stubs.into_iter().collect();
        ordered.sort_by_key(|&(d, _)| d);
        for (depth, stub) in ordered {
            self.asm.bind(stub);
            self.emit_branch(depth);
        }
    }

    fn load_call_args_from(&mut self, base: usize, param_tys: &[ValType]) {
        let needs_call_args =
            param_tys.len() > ARG_REGS.len() || param_tys.contains(&ValType::V128);
        if needs_call_args {
            self.asm
                .load64(Reg::R10, VMCTX, offset_of!(VmCtx, store_rt) as i32);
            self.asm.load64(
                Reg::R10,
                Reg::R10,
                offset_of!(StoreRuntime, call_args) as i32,
            );
            for (i, &ty) in param_tys.iter().enumerate() {
                if ty == ValType::V128 {
                    self.asm
                        .movdqu_xm(Xmm::Xmm0, Reg::Rbp, self.stack_off(base + i));
                    self.asm.movdqu_mx(Reg::R10, (i as i32) * 16, Xmm::Xmm0);
                } else if i >= ARG_REGS.len() {
                    self.asm
                        .load64(Reg::Rax, Reg::Rbp, self.stack_off(base + i));
                    self.asm.store64(Reg::R10, (i as i32) * 16, Reg::Rax);
                }
            }
        }
        for (i, (&ty, &reg)) in param_tys.iter().zip(ARG_REGS.iter()).enumerate() {
            if ty != ValType::V128 {
                self.asm.load64(reg, Reg::Rbp, self.stack_off(base + i));
            }
        }
    }

    /// Moves `param_tys.len()` call arguments from the top of `vstack` directly into
    /// `ARG_REGS` (resolving any register permutation/cycles with zero stack spills for
    /// `<= 6` scalar params), flushing any live values below the arguments first.
    fn load_call_args(&mut self, param_tys: &[ValType], flush_below: bool) {
        let num_params = param_tys.len();
        let base = self.vstack.len() - num_params;
        let needs_call_args = num_params > ARG_REGS.len() || param_tys.contains(&ValType::V128);
        if needs_call_args {
            self.flush_all();
            self.load_call_args_from(base, param_tys);
            self.truncate_stack(base);
            self.reg_in_use = 0;
            return;
        }
        if flush_below && base > 0 {
            self.flush_prefix(base);
        }
        let mut srcs = [VSlot::Slot; 6];
        for (i, dst) in srcs.iter_mut().take(num_params).enumerate() {
            *dst = self.vstack[base + i];
        }
        self.truncate_stack(base);
        self.reg_in_use = 0;

        // Parallel move of `VSlot::Reg` arguments into `ARG_REGS[0..num_params]`.
        let mut done = [false; 6];
        for i in 0..num_params {
            if srcs[i] == VSlot::Reg(ARG_REGS[i]) {
                done[i] = true;
            }
        }
        loop {
            let mut moved = false;
            let mut any_reg = false;
            for i in 0..num_params {
                if done[i] {
                    continue;
                }
                if let VSlot::Reg(src_r) = srcs[i] {
                    any_reg = true;
                    let dst_r = ARG_REGS[i];
                    let dst_blocked =
                        (0..num_params).any(|j| !done[j] && j != i && srcs[j] == VSlot::Reg(dst_r));
                    if !dst_blocked {
                        if src_r != dst_r {
                            self.asm.mov_rr64(dst_r, src_r);
                        }
                        done[i] = true;
                        moved = true;
                    }
                }
            }
            if !any_reg {
                break;
            }
            if !moved {
                // Break a register cycle using a volatile reg not currently held by any undone arg.
                let mut used = 0u16;
                for i in 0..num_params {
                    if !done[i]
                        && let VSlot::Reg(r) = srcs[i]
                    {
                        used |= reg_bit(r);
                    }
                }
                let tmp = *ALLOC_REGS
                    .iter()
                    .find(|&&r| (used & reg_bit(r)) == 0)
                    .expect("at least 3 volatile regs free for <= 6 call args");
                for i in 0..num_params {
                    if !done[i]
                        && let VSlot::Reg(src_r) = srcs[i]
                    {
                        self.asm.mov_rr64(tmp, src_r);
                        srcs[i] = VSlot::Reg(tmp);
                        break;
                    }
                }
            }
        }
        // Load remaining non-register arguments (`Imm32`, `Imm64`, `Local`, `Slot`) into `ARG_REGS`.
        for i in 0..num_params {
            if !done[i] {
                self.load_vslot_into(ARG_REGS[i], srcs[i], base + i, true);
            }
        }
    }

    fn push_call_results(&mut self, result_tys: &[ValType]) {
        let needs_call_rets = result_tys.len() > 1 || result_tys.first() == Some(&ValType::V128);
        if needs_call_rets {
            self.asm
                .load64(Reg::R10, VMCTX, offset_of!(VmCtx, store_rt) as i32);
            self.asm.load64(
                Reg::R10,
                Reg::R10,
                offset_of!(StoreRuntime, call_rets) as i32,
            );
            for (k, &ty) in result_tys.iter().enumerate() {
                if ty == ValType::V128 {
                    self.asm.movdqu_xm(Xmm::Xmm0, Reg::R10, (k as i32) * 16);
                    self.push_slot128(Xmm::Xmm0);
                } else {
                    let is_gc = self.val_is_gc(ty);
                    if k == 0 {
                        self.push_slot_gc(Reg::Rax, is_gc);
                    } else {
                        self.asm.load64(Reg::Rax, Reg::R10, (k as i32) * 16);
                        self.push_slot_gc(Reg::Rax, is_gc);
                    }
                }
            }
        } else if result_tys.len() == 1 {
            let is_gc = self.val_is_gc(result_tys[0]);
            self.push_rax_result_gc(is_gc);
        }
    }

    fn emit_call(&mut self, func_idx: u32) {
        let callee = self.validated.func_type(func_idx);
        let param_tys = callee.params.as_slice();
        let result_tys = callee.results.as_slice();
        self.load_call_args(param_tys, true);
        let live_after_args = self.vstack.len();
        let after_call = self.asm.label();
        self.asm.call_label(self.func_labels[func_idx as usize]);
        self.asm.bind(after_call);
        self.record_safepoint(after_call, live_after_args);
        // Restore this function's own `VMCTX` and `MEM0` in case the callee
        // (or a tail-callee) executed in another instance.
        self.asm.load64(VMCTX, Reg::Rbp, -8);
        self.asm.load64(MEM0, Reg::Rbp, -16);
        self.push_call_results(result_tys);
    }

    fn emit_call_indirect(&mut self, type_idx: u32, table_idx: u32) {
        let callee = self
            .validated
            .module()
            .func_type(type_idx)
            .expect("validated call_indirect type is func");
        let param_tys = callee.params.as_slice();
        let result_tys = callee.results.as_slice();
        let num_params = param_tys.len();
        let needs_call_args =
            param_tys.len() > ARG_REGS.len() || param_tys.contains(&ValType::V128);

        let tab64 = self.table_is_64(table_idx);
        let slow_lbl = self.asm.label();
        let host_lbl = self.asm.label();
        let done_lbl = self.asm.label();

        // Flush arguments and outer stack slots; pop `elem_idx` directly into `rsi`.
        self.flush_prefix(self.vstack.len() - 1);
        self.pop_slot_addr(tab64, Reg::Rsi);
        let base = self.vstack.len() - num_params;

        // Fast inline bounds + null + canonical type + WASM target check:
        // 1. tab_view = VmCtx.tables[table_idx]; if elem_idx >= tab_view.len -> slow_lbl
        self.asm
            .load64(Reg::R10, VMCTX, offset_of!(VmCtx, tables) as i32);
        self.asm.load64(Reg::R10, Reg::R10, (table_idx as i32) * 8);
        self.asm
            .load64(Reg::Rcx, Reg::R10, offset_of!(TableView, len) as i32);
        self.asm.cmp_rr64(Reg::Rsi, Reg::Rcx);
        self.asm.jcc(Cc::Ae, slow_lbl);
        // 2. func_addr = tab_view.ptr[elem_idx]
        self.asm
            .load64(Reg::R10, Reg::R10, offset_of!(TableView, ptr) as i32);
        self.asm.load64_scaled8(Reg::Rax, Reg::R10, Reg::Rsi);
        // 3. Check `func_addr < store_rt.funcs_len` (catches NULL_REF = u64::MAX too!)
        self.asm
            .load64(Reg::R10, VMCTX, offset_of!(VmCtx, store_rt) as i32);
        self.asm.load64(
            Reg::Rcx,
            Reg::R10,
            offset_of!(StoreRuntime, funcs_len) as i32,
        );
        self.asm.cmp_rr64(Reg::Rax, Reg::Rcx);
        self.asm.jcc(Cc::Ae, slow_lbl);
        // 4. entry = &store_rt.funcs_ptr[func_addr] (32-byte FuncTableEntry -> shl 5)
        self.asm.shl_ri64(Reg::Rax, 5);
        self.asm.load64(
            Reg::Rcx,
            Reg::R10,
            offset_of!(StoreRuntime, funcs_ptr) as i32,
        );
        self.asm.add_rr64(Reg::Rax, Reg::Rcx);
        // 5. Verify canonical store_type_id == VmCtx.type_ids[type_idx]
        self.asm
            .load64(Reg::R11, VMCTX, offset_of!(VmCtx, type_ids) as i32);
        self.asm.load32(Reg::Rdx, Reg::R11, (type_idx as i32) * 4);
        self.asm.load32(
            Reg::Rcx,
            Reg::Rax,
            offset_of!(FuncTableEntry, store_type_id) as i32,
        );
        self.asm.cmp_rr32(Reg::Rcx, Reg::Rdx);
        self.asm.jcc(Cc::Ne, slow_lbl);
        // 6. Check WASM target (`entry.vmctx != null`); host targets route to `slow_lbl`
        self.asm
            .load64(Reg::R11, Reg::Rax, offset_of!(FuncTableEntry, vmctx) as i32);
        self.asm.test_rr64(Reg::R11, Reg::R11);
        self.asm.jcc(Cc::E, slow_lbl);

        // Fast-path WASM indirect call (zero Rust host exit!).
        let it_off = offset_of!(StoreRuntime, indirect_target) as i32;
        if needs_call_args {
            // `load_call_args_from` clobbers `r10`, so stage target into `store_rt.indirect_target`.
            self.asm.store64(
                Reg::R10,
                it_off + offset_of!(ResolvedFunc, vmctx) as i32,
                Reg::R11,
            );
            self.asm.load64(
                Reg::Rcx,
                Reg::Rax,
                offset_of!(FuncTableEntry, entry_ptr) as i32,
            );
            self.asm.store64(
                Reg::R10,
                it_off + offset_of!(ResolvedFunc, entry_ptr) as i32,
                Reg::Rcx,
            );
            self.asm.load64(
                Reg::Rcx,
                Reg::Rax,
                offset_of!(FuncTableEntry, mem0_base) as i32,
            );
            self.asm.store64(
                Reg::R10,
                it_off + offset_of!(ResolvedFunc, mem0_base) as i32,
                Reg::Rcx,
            );
            self.load_call_args_from(base, param_tys);
            self.asm
                .load64(Reg::R10, VMCTX, offset_of!(VmCtx, store_rt) as i32);
            self.asm.load64(
                Reg::R11,
                Reg::R10,
                it_off + offset_of!(ResolvedFunc, entry_ptr) as i32,
            );
            self.asm.load64(
                MEM0,
                Reg::R10,
                it_off + offset_of!(ResolvedFunc, mem0_base) as i32,
            );
            self.asm.load64(
                VMCTX,
                Reg::R10,
                it_off + offset_of!(ResolvedFunc, vmctx) as i32,
            );
        } else {
            // `load_call_args_from` only touches ARG_REGS (`rdi..r9`); `r10` survives intact.
            self.asm.mov_rr64(Reg::R10, Reg::Rax);
            self.load_call_args_from(base, param_tys);
            self.asm.load64(
                Reg::R11,
                Reg::R10,
                offset_of!(FuncTableEntry, entry_ptr) as i32,
            );
            self.asm
                .load64(MEM0, Reg::R10, offset_of!(FuncTableEntry, mem0_base) as i32);
            self.asm
                .load64(VMCTX, Reg::R10, offset_of!(FuncTableEntry, vmctx) as i32);
        }
        let after_fast = self.asm.label();
        self.asm.call_r(Reg::R11);
        self.asm.bind(after_fast);
        self.record_safepoint(after_fast, base);
        self.asm.load64(VMCTX, Reg::Rbp, -8);
        self.asm.load64(MEM0, Reg::Rbp, -16);
        self.asm.jmp(done_lbl);

        // Cold fallback: traps (OOB / null / type mismatch) and host-function table targets.
        self.asm.bind(slow_lbl);
        self.emit_sync_fuel_to_ctx();
        self.asm.mov_rr64(Reg::Rdx, Reg::Rsi); // elem_idx
        self.asm.mov_rr64(Reg::Rdi, VMCTX);
        self.asm.mov_ri32(Reg::Rsi, table_idx);
        self.asm.mov_ri32(Reg::Rcx, type_idx);
        emit_call_helper(self.asm, offset_of!(RuntimeHelpers, resolve_indirect));

        self.asm
            .load64(Reg::R10, VMCTX, offset_of!(VmCtx, store_rt) as i32);
        self.asm.load64(
            Reg::Rax,
            Reg::R10,
            it_off + offset_of!(ResolvedFunc, vmctx) as i32,
        );
        self.asm.test_rr64(Reg::Rax, Reg::Rax);
        self.asm.jcc(Cc::E, host_lbl);

        // Fallback WASM dispatch (subtype matches and cross-type indirect calls).
        self.load_call_args_from(base, param_tys);
        self.asm
            .load64(Reg::R10, VMCTX, offset_of!(VmCtx, store_rt) as i32);
        self.asm.load64(
            Reg::R11,
            Reg::R10,
            it_off + offset_of!(ResolvedFunc, entry_ptr) as i32,
        );
        self.asm.load64(
            MEM0,
            Reg::R10,
            it_off + offset_of!(ResolvedFunc, mem0_base) as i32,
        );
        self.asm.load64(
            VMCTX,
            Reg::R10,
            it_off + offset_of!(ResolvedFunc, vmctx) as i32,
        );
        let after_slow = self.asm.label();
        self.asm.call_r(Reg::R11);
        self.asm.bind(after_slow);
        self.record_safepoint(after_slow, base);
        self.asm.load64(VMCTX, Reg::Rbp, -8);
        self.asm.load64(MEM0, Reg::Rbp, -16);
        self.asm.jmp(done_lbl);

        // Host target stored in table: spill all args to `store_rt.call_args`, call `rt_call_host`.
        self.asm.bind(host_lbl);
        self.asm
            .load64(Reg::R10, VMCTX, offset_of!(VmCtx, store_rt) as i32);
        self.asm.load64(
            Reg::R11,
            Reg::R10,
            offset_of!(StoreRuntime, call_args) as i32,
        );
        for (i, &ty) in param_tys.iter().enumerate() {
            if ty == ValType::V128 {
                self.asm
                    .movdqu_xm(Xmm::Xmm0, Reg::Rbp, self.stack_off(base + i));
                self.asm.movdqu_mx(Reg::R11, (i as i32) * 16, Xmm::Xmm0);
            } else {
                self.asm
                    .load64(Reg::Rax, Reg::Rbp, self.stack_off(base + i));
                self.asm.store64(Reg::R11, (i as i32) * 16, Reg::Rax);
            }
        }
        self.asm.store64(
            Reg::R10,
            offset_of!(StoreRuntime, fuel_remaining) as i32,
            FUEL,
        );
        let site_lbl = self.asm.label();
        self.asm.bind(site_lbl);
        self.record_safepoint(site_lbl, base);
        self.asm.mov_rr64(Reg::Rdi, VMCTX);
        self.asm.load32(
            Reg::Rsi,
            Reg::R10,
            it_off + offset_of!(ResolvedFunc, func_addr) as i32,
        );
        self.asm.mov_rr64(Reg::Rdx, Reg::Rbp);
        self.asm.lea_rip(Reg::Rcx, site_lbl);
        self.asm.xor_rr32(Reg::R8, Reg::R8);
        emit_call_helper(self.asm, offset_of!(RuntimeHelpers, call_host));
        self.emit_reload_fuel_from_ctx();

        self.asm.bind(done_lbl);
        self.truncate_stack(base);
        self.reg_in_use = 0;
        self.push_call_results(result_tys);
    }

    fn emit_call_ref(&mut self, type_idx: u32) {
        let callee = self
            .validated
            .module()
            .func_type(type_idx)
            .expect("validated call_ref type is func");
        let param_tys = callee.params.as_slice();
        let result_tys = callee.results.as_slice();
        let num_params = param_tys.len();
        let needs_call_args =
            param_tys.len() > ARG_REGS.len() || param_tys.contains(&ValType::V128);

        let slow_lbl = self.asm.label();
        let host_lbl = self.asm.label();
        let done_lbl = self.asm.label();

        self.flush_prefix(self.vstack.len() - 1);
        self.pop_slot64(Reg::Rax); // funcref
        let base = self.vstack.len() - num_params;

        // Preserve raw funcref in `rsi` for `slow_lbl` (`rt_resolve_call_ref`).
        self.asm.mov_rr64(Reg::Rsi, Reg::Rax);
        self.asm
            .load64(Reg::R10, VMCTX, offset_of!(VmCtx, store_rt) as i32);
        self.asm.load64(
            Reg::Rcx,
            Reg::R10,
            offset_of!(StoreRuntime, funcs_len) as i32,
        );
        self.asm.cmp_rr64(Reg::Rax, Reg::Rcx);
        self.asm.jcc(Cc::Ae, slow_lbl);
        self.asm.shl_ri64(Reg::Rax, 5);
        self.asm.load64(
            Reg::Rcx,
            Reg::R10,
            offset_of!(StoreRuntime, funcs_ptr) as i32,
        );
        self.asm.add_rr64(Reg::Rax, Reg::Rcx);
        self.asm
            .load64(Reg::R11, Reg::Rax, offset_of!(FuncTableEntry, vmctx) as i32);
        self.asm.test_rr64(Reg::R11, Reg::R11);
        self.asm.jcc(Cc::E, slow_lbl);

        // Fast-path WASM typed-funcref call.
        let it_off = offset_of!(StoreRuntime, indirect_target) as i32;
        if needs_call_args {
            self.asm.store64(
                Reg::R10,
                it_off + offset_of!(ResolvedFunc, vmctx) as i32,
                Reg::R11,
            );
            self.asm.load64(
                Reg::Rcx,
                Reg::Rax,
                offset_of!(FuncTableEntry, entry_ptr) as i32,
            );
            self.asm.store64(
                Reg::R10,
                it_off + offset_of!(ResolvedFunc, entry_ptr) as i32,
                Reg::Rcx,
            );
            self.asm.load64(
                Reg::Rcx,
                Reg::Rax,
                offset_of!(FuncTableEntry, mem0_base) as i32,
            );
            self.asm.store64(
                Reg::R10,
                it_off + offset_of!(ResolvedFunc, mem0_base) as i32,
                Reg::Rcx,
            );
            self.load_call_args_from(base, param_tys);
            self.asm
                .load64(Reg::R10, VMCTX, offset_of!(VmCtx, store_rt) as i32);
            self.asm.load64(
                Reg::R11,
                Reg::R10,
                it_off + offset_of!(ResolvedFunc, entry_ptr) as i32,
            );
            self.asm.load64(
                MEM0,
                Reg::R10,
                it_off + offset_of!(ResolvedFunc, mem0_base) as i32,
            );
            self.asm.load64(
                VMCTX,
                Reg::R10,
                it_off + offset_of!(ResolvedFunc, vmctx) as i32,
            );
        } else {
            self.asm.mov_rr64(Reg::R10, Reg::Rax);
            self.load_call_args_from(base, param_tys);
            self.asm.load64(
                Reg::R11,
                Reg::R10,
                offset_of!(FuncTableEntry, entry_ptr) as i32,
            );
            self.asm
                .load64(MEM0, Reg::R10, offset_of!(FuncTableEntry, mem0_base) as i32);
            self.asm
                .load64(VMCTX, Reg::R10, offset_of!(FuncTableEntry, vmctx) as i32);
        }
        let after_fast = self.asm.label();
        self.asm.call_r(Reg::R11);
        self.asm.bind(after_fast);
        self.record_safepoint(after_fast, base);
        self.asm.load64(VMCTX, Reg::Rbp, -8);
        self.asm.load64(MEM0, Reg::Rbp, -16);
        self.asm.jmp(done_lbl);

        // Cold fallback: null trap (`NullFuncReference`) and host targets.
        self.asm.bind(slow_lbl);
        self.emit_sync_fuel_to_ctx();
        self.asm.mov_rr64(Reg::Rdi, VMCTX);
        // `rsi` already holds `raw_ref`.
        emit_call_helper(self.asm, offset_of!(RuntimeHelpers, resolve_call_ref));

        self.asm
            .load64(Reg::R10, VMCTX, offset_of!(VmCtx, store_rt) as i32);
        self.asm.load64(
            Reg::Rax,
            Reg::R10,
            it_off + offset_of!(ResolvedFunc, vmctx) as i32,
        );
        self.asm.test_rr64(Reg::Rax, Reg::Rax);
        self.asm.jcc(Cc::E, host_lbl);

        self.load_call_args_from(base, param_tys);
        self.asm
            .load64(Reg::R10, VMCTX, offset_of!(VmCtx, store_rt) as i32);
        self.asm.load64(
            Reg::R11,
            Reg::R10,
            it_off + offset_of!(ResolvedFunc, entry_ptr) as i32,
        );
        self.asm.load64(
            MEM0,
            Reg::R10,
            it_off + offset_of!(ResolvedFunc, mem0_base) as i32,
        );
        self.asm.load64(
            VMCTX,
            Reg::R10,
            it_off + offset_of!(ResolvedFunc, vmctx) as i32,
        );
        let after_slow = self.asm.label();
        self.asm.call_r(Reg::R11);
        self.asm.bind(after_slow);
        self.record_safepoint(after_slow, base);
        self.asm.load64(VMCTX, Reg::Rbp, -8);
        self.asm.load64(MEM0, Reg::Rbp, -16);
        self.asm.jmp(done_lbl);

        self.asm.bind(host_lbl);
        self.asm
            .load64(Reg::R10, VMCTX, offset_of!(VmCtx, store_rt) as i32);
        self.asm.load64(
            Reg::R11,
            Reg::R10,
            offset_of!(StoreRuntime, call_args) as i32,
        );
        for (i, &ty) in param_tys.iter().enumerate() {
            if ty == ValType::V128 {
                self.asm
                    .movdqu_xm(Xmm::Xmm0, Reg::Rbp, self.stack_off(base + i));
                self.asm.movdqu_mx(Reg::R11, (i as i32) * 16, Xmm::Xmm0);
            } else {
                self.asm
                    .load64(Reg::Rax, Reg::Rbp, self.stack_off(base + i));
                self.asm.store64(Reg::R11, (i as i32) * 16, Reg::Rax);
            }
        }
        self.asm.store64(
            Reg::R10,
            offset_of!(StoreRuntime, fuel_remaining) as i32,
            FUEL,
        );
        let site_lbl = self.asm.label();
        self.asm.bind(site_lbl);
        self.record_safepoint(site_lbl, base);
        self.asm.mov_rr64(Reg::Rdi, VMCTX);
        self.asm.load32(
            Reg::Rsi,
            Reg::R10,
            it_off + offset_of!(ResolvedFunc, func_addr) as i32,
        );
        self.asm.mov_rr64(Reg::Rdx, Reg::Rbp);
        self.asm.lea_rip(Reg::Rcx, site_lbl);
        self.asm.xor_rr32(Reg::R8, Reg::R8);
        emit_call_helper(self.asm, offset_of!(RuntimeHelpers, call_host));
        self.emit_reload_fuel_from_ctx();

        self.asm.bind(done_lbl);
        self.truncate_stack(base);
        self.reg_in_use = 0;
        self.push_call_results(result_tys);
    }

    fn emit_return_call_ref(&mut self, type_idx: u32) {
        let param_tys = self
            .validated
            .module()
            .func_type(type_idx)
            .expect("validated return_call_ref type is func")
            .params
            .as_slice();
        let num_params = param_tys.len();
        let needs_call_args =
            param_tys.len() > ARG_REGS.len() || param_tys.contains(&ValType::V128);

        let slow_lbl = self.asm.label();
        let host_lbl = self.asm.label();

        self.flush_prefix(self.vstack.len() - 1);
        self.pop_slot64(Reg::Rax); // funcref
        let base = self.vstack.len() - num_params;

        self.asm.mov_rr64(Reg::Rsi, Reg::Rax);
        self.asm
            .load64(Reg::R10, VMCTX, offset_of!(VmCtx, store_rt) as i32);
        self.asm.load64(
            Reg::Rcx,
            Reg::R10,
            offset_of!(StoreRuntime, funcs_len) as i32,
        );
        self.asm.cmp_rr64(Reg::Rax, Reg::Rcx);
        self.asm.jcc(Cc::Ae, slow_lbl);
        self.asm.shl_ri64(Reg::Rax, 5);
        self.asm.load64(
            Reg::Rcx,
            Reg::R10,
            offset_of!(StoreRuntime, funcs_ptr) as i32,
        );
        self.asm.add_rr64(Reg::Rax, Reg::Rcx);
        self.asm
            .load64(Reg::R11, Reg::Rax, offset_of!(FuncTableEntry, vmctx) as i32);
        self.asm.test_rr64(Reg::R11, Reg::R11);
        self.asm.jcc(Cc::E, slow_lbl);

        let it_off = offset_of!(StoreRuntime, indirect_target) as i32;
        if needs_call_args {
            self.asm.store64(
                Reg::R10,
                it_off + offset_of!(ResolvedFunc, vmctx) as i32,
                Reg::R11,
            );
            self.asm.load64(
                Reg::Rcx,
                Reg::Rax,
                offset_of!(FuncTableEntry, entry_ptr) as i32,
            );
            self.asm.store64(
                Reg::R10,
                it_off + offset_of!(ResolvedFunc, entry_ptr) as i32,
                Reg::Rcx,
            );
            self.asm.load64(
                Reg::Rcx,
                Reg::Rax,
                offset_of!(FuncTableEntry, mem0_base) as i32,
            );
            self.asm.store64(
                Reg::R10,
                it_off + offset_of!(ResolvedFunc, mem0_base) as i32,
                Reg::Rcx,
            );
            self.load_call_args_from(base, param_tys);
            self.asm
                .load64(Reg::R10, VMCTX, offset_of!(VmCtx, store_rt) as i32);
            self.asm.load64(
                Reg::R11,
                Reg::R10,
                it_off + offset_of!(ResolvedFunc, entry_ptr) as i32,
            );
            self.asm.load64(
                MEM0,
                Reg::R10,
                it_off + offset_of!(ResolvedFunc, mem0_base) as i32,
            );
            self.asm.load64(
                VMCTX,
                Reg::R10,
                it_off + offset_of!(ResolvedFunc, vmctx) as i32,
            );
        } else {
            self.asm.mov_rr64(Reg::R10, Reg::Rax);
            self.load_call_args_from(base, param_tys);
            self.asm.load64(
                Reg::R11,
                Reg::R10,
                offset_of!(FuncTableEntry, entry_ptr) as i32,
            );
            self.asm
                .load64(MEM0, Reg::R10, offset_of!(FuncTableEntry, mem0_base) as i32);
            self.asm
                .load64(VMCTX, Reg::R10, offset_of!(FuncTableEntry, vmctx) as i32);
        }
        self.emit_restore_frame();
        self.asm.jmp_r(Reg::R11);

        self.asm.bind(slow_lbl);
        self.emit_sync_fuel_to_ctx();
        self.asm.mov_rr64(Reg::Rdi, VMCTX);
        emit_call_helper(self.asm, offset_of!(RuntimeHelpers, resolve_call_ref));

        self.asm
            .load64(Reg::R10, VMCTX, offset_of!(VmCtx, store_rt) as i32);
        self.asm.load64(
            Reg::Rax,
            Reg::R10,
            it_off + offset_of!(ResolvedFunc, vmctx) as i32,
        );
        self.asm.test_rr64(Reg::Rax, Reg::Rax);
        self.asm.jcc(Cc::E, host_lbl);

        self.load_call_args_from(base, param_tys);
        self.asm
            .load64(Reg::R10, VMCTX, offset_of!(VmCtx, store_rt) as i32);
        self.asm.load64(
            Reg::R11,
            Reg::R10,
            it_off + offset_of!(ResolvedFunc, entry_ptr) as i32,
        );
        self.asm.load64(
            MEM0,
            Reg::R10,
            it_off + offset_of!(ResolvedFunc, mem0_base) as i32,
        );
        self.asm.load64(
            VMCTX,
            Reg::R10,
            it_off + offset_of!(ResolvedFunc, vmctx) as i32,
        );
        self.emit_restore_frame();
        self.asm.jmp_r(Reg::R11);

        self.asm.bind(host_lbl);
        self.asm
            .load64(Reg::R10, VMCTX, offset_of!(VmCtx, store_rt) as i32);
        self.asm.load64(
            Reg::R11,
            Reg::R10,
            offset_of!(StoreRuntime, call_args) as i32,
        );
        for (i, &ty) in param_tys.iter().enumerate() {
            if ty == ValType::V128 {
                self.asm
                    .movdqu_xm(Xmm::Xmm0, Reg::Rbp, self.stack_off(base + i));
                self.asm.movdqu_mx(Reg::R11, (i as i32) * 16, Xmm::Xmm0);
            } else {
                self.asm
                    .load64(Reg::Rax, Reg::Rbp, self.stack_off(base + i));
                self.asm.store64(Reg::R11, (i as i32) * 16, Reg::Rax);
            }
        }
        self.asm.store64(
            Reg::R10,
            offset_of!(StoreRuntime, fuel_remaining) as i32,
            FUEL,
        );
        self.asm.mov_rr64(Reg::Rdi, VMCTX);
        self.asm.load32(
            Reg::Rsi,
            Reg::R10,
            it_off + offset_of!(ResolvedFunc, func_addr) as i32,
        );
        self.asm.load64(Reg::Rdx, Reg::Rbp, 0);
        self.asm.load64(Reg::Rcx, Reg::Rbp, 8);
        self.asm.mov_ri32(Reg::R8, 1);
        emit_call_helper(self.asm, offset_of!(RuntimeHelpers, call_host));
        self.emit_reload_fuel_from_ctx();
        self.emit_restore_frame();
        self.asm.ret();

        self.truncate_stack(base);
    }

    fn emit_gc(&mut self, gc: GcInstr) {
        match gc {
            GcInstr::StructNew(type_idx) => {
                let fields = self
                    .validated
                    .module()
                    .struct_type(type_idx)
                    .expect("validated struct type")
                    .fields
                    .as_slice();
                let n = fields.len();
                self.flush_all();
                let base = self.vstack.len() - n;
                if n > 0 {
                    self.asm
                        .load64(Reg::R10, VMCTX, offset_of!(VmCtx, store_rt) as i32);
                    self.asm.load64(
                        Reg::R10,
                        Reg::R10,
                        offset_of!(StoreRuntime, call_args) as i32,
                    );
                    for (i, f) in fields.iter().enumerate() {
                        if f.storage == StorageType::Val(ValType::V128) {
                            self.asm
                                .movdqu_xm(Xmm::Xmm0, Reg::Rbp, self.stack_off(base + i));
                            self.asm.movdqu_mx(Reg::R10, (i as i32) * 16, Xmm::Xmm0);
                        } else {
                            self.asm
                                .load64(Reg::Rax, Reg::Rbp, self.stack_off(base + i));
                            self.asm.store64(Reg::R10, (i as i32) * 16, Reg::Rax);
                        }
                    }
                }
                self.truncate_stack(base);
                self.reg_in_use = 0;
                self.asm.mov_rr64(Reg::Rdi, VMCTX);
                self.asm.mov_ri32(Reg::Rsi, type_idx);
                self.emit_call_gc_alloc_helper(offset_of!(RuntimeHelpers, gc_struct_new), base);
                self.push_rax_result_gc(true);
            }
            GcInstr::StructNewDefault(type_idx) => {
                self.flush_all();
                let live = self.vstack.len();
                self.asm.mov_rr64(Reg::Rdi, VMCTX);
                self.asm.mov_ri32(Reg::Rsi, type_idx);
                self.emit_call_gc_alloc_helper(
                    offset_of!(RuntimeHelpers, gc_struct_new_default),
                    live,
                );
                self.push_rax_result_gc(true);
            }
            GcInstr::StructGet {
                type_idx,
                field_idx,
            } => {
                let storage = self
                    .validated
                    .module()
                    .struct_type(type_idx)
                    .expect("validated struct type")
                    .fields[field_idx as usize]
                    .storage;
                self.flush_all();
                self.emit_sync_fuel_to_ctx();
                self.pop_slot64(Reg::Rsi);
                self.asm.mov_rr64(Reg::Rdi, VMCTX);
                self.asm.mov_ri32(Reg::Rdx, type_idx);
                self.asm.mov_ri32(Reg::Rcx, field_idx);
                emit_call_helper(self.asm, offset_of!(RuntimeHelpers, gc_struct_get));
                if storage == StorageType::Val(ValType::V128) {
                    self.asm
                        .load64(Reg::R10, VMCTX, offset_of!(VmCtx, store_rt) as i32);
                    self.asm.load64(
                        Reg::R10,
                        Reg::R10,
                        offset_of!(StoreRuntime, call_rets) as i32,
                    );
                    self.asm.movdqu_xm(Xmm::Xmm0, Reg::R10, 0);
                    self.push_slot128(Xmm::Xmm0);
                } else {
                    let is_gc = self.storage_is_gc(storage);
                    self.push_rax_result_gc(is_gc);
                }
            }
            GcInstr::StructGetS {
                type_idx,
                field_idx,
            } => {
                self.flush_all();
                self.emit_sync_fuel_to_ctx();
                self.pop_slot64(Reg::Rsi);
                self.asm.mov_rr64(Reg::Rdi, VMCTX);
                self.asm.mov_ri32(Reg::Rdx, type_idx);
                self.asm.mov_ri32(Reg::Rcx, field_idx);
                emit_call_helper(self.asm, offset_of!(RuntimeHelpers, gc_struct_get_s));
                self.push_rax_result();
            }
            GcInstr::StructGetU {
                type_idx,
                field_idx,
            } => {
                self.flush_all();
                self.emit_sync_fuel_to_ctx();
                self.pop_slot64(Reg::Rsi);
                self.asm.mov_rr64(Reg::Rdi, VMCTX);
                self.asm.mov_ri32(Reg::Rdx, type_idx);
                self.asm.mov_ri32(Reg::Rcx, field_idx);
                emit_call_helper(self.asm, offset_of!(RuntimeHelpers, gc_struct_get_u));
                self.push_rax_result();
            }
            GcInstr::StructSet {
                type_idx,
                field_idx,
            } => {
                let storage = self
                    .validated
                    .module()
                    .struct_type(type_idx)
                    .expect("validated struct type")
                    .fields[field_idx as usize]
                    .storage;
                self.flush_all();
                self.emit_sync_fuel_to_ctx();
                if storage == StorageType::Val(ValType::V128) {
                    self.pop_slot128(Xmm::Xmm0);
                    self.asm
                        .load64(Reg::R10, VMCTX, offset_of!(VmCtx, store_rt) as i32);
                    self.asm.load64(
                        Reg::R10,
                        Reg::R10,
                        offset_of!(StoreRuntime, call_args) as i32,
                    );
                    self.asm.movdqu_mx(Reg::R10, 0, Xmm::Xmm0);
                    self.asm.xor_rr32(Reg::R8, Reg::R8);
                } else {
                    self.pop_slot64(Reg::R8);
                }
                self.pop_slot64(Reg::Rsi);
                self.asm.mov_rr64(Reg::Rdi, VMCTX);
                self.asm.mov_ri32(Reg::Rdx, type_idx);
                self.asm.mov_ri32(Reg::Rcx, field_idx);
                emit_call_helper(self.asm, offset_of!(RuntimeHelpers, gc_struct_set));
            }
            GcInstr::ArrayNew(type_idx) => {
                let storage = self
                    .validated
                    .module()
                    .array_type(type_idx)
                    .expect("validated array type")
                    .element
                    .storage;
                self.flush_all();
                self.pop_slot32(Reg::Rdx); // len
                self.asm
                    .load64(Reg::R10, VMCTX, offset_of!(VmCtx, store_rt) as i32);
                self.asm.load64(
                    Reg::R10,
                    Reg::R10,
                    offset_of!(StoreRuntime, call_args) as i32,
                );
                if storage == StorageType::Val(ValType::V128) {
                    self.pop_slot128(Xmm::Xmm0);
                    self.asm.movdqu_mx(Reg::R10, 0, Xmm::Xmm0);
                } else {
                    self.pop_slot64(Reg::Rax);
                    self.asm.store64(Reg::R10, 0, Reg::Rax);
                }
                let live = self.vstack.len();
                self.asm.mov_rr64(Reg::Rdi, VMCTX);
                self.asm.mov_ri32(Reg::Rsi, type_idx);
                self.emit_call_gc_alloc_helper(offset_of!(RuntimeHelpers, gc_array_new), live);
                self.push_rax_result_gc(true);
            }
            GcInstr::ArrayNewDefault(type_idx) => {
                self.flush_all();
                self.pop_slot32(Reg::Rdx); // len
                let live = self.vstack.len();
                self.asm.mov_rr64(Reg::Rdi, VMCTX);
                self.asm.mov_ri32(Reg::Rsi, type_idx);
                self.emit_call_gc_alloc_helper(
                    offset_of!(RuntimeHelpers, gc_array_new_default),
                    live,
                );
                self.push_rax_result_gc(true);
            }
            GcInstr::ArrayNewFixed { type_idx, len } => {
                let storage = self
                    .validated
                    .module()
                    .array_type(type_idx)
                    .expect("validated array type")
                    .element
                    .storage;
                let n = len as usize;
                self.flush_all();
                let base = self.vstack.len() - n;
                if n > 0 {
                    self.asm
                        .load64(Reg::R10, VMCTX, offset_of!(VmCtx, store_rt) as i32);
                    self.asm.load64(
                        Reg::R10,
                        Reg::R10,
                        offset_of!(StoreRuntime, call_args) as i32,
                    );
                    let is_v128 = storage == StorageType::Val(ValType::V128);
                    for i in 0..n {
                        if is_v128 {
                            self.asm
                                .movdqu_xm(Xmm::Xmm0, Reg::Rbp, self.stack_off(base + i));
                            self.asm.movdqu_mx(Reg::R10, (i as i32) * 16, Xmm::Xmm0);
                        } else {
                            self.asm
                                .load64(Reg::Rax, Reg::Rbp, self.stack_off(base + i));
                            self.asm.store64(Reg::R10, (i as i32) * 16, Reg::Rax);
                        }
                    }
                }
                self.truncate_stack(base);
                self.reg_in_use = 0;
                self.asm.mov_rr64(Reg::Rdi, VMCTX);
                self.asm.mov_ri32(Reg::Rsi, type_idx);
                self.asm.mov_ri32(Reg::Rdx, len);
                self.emit_call_gc_alloc_helper(
                    offset_of!(RuntimeHelpers, gc_array_new_fixed),
                    base,
                );
                self.push_rax_result_gc(true);
            }
            GcInstr::ArrayNewData { type_idx, data_idx } => {
                self.flush_all();
                self.pop_slot32(Reg::R8); // len
                self.pop_slot32(Reg::Rcx); // data_off
                let live = self.vstack.len();
                self.asm.mov_rr64(Reg::Rdi, VMCTX);
                self.asm.mov_ri32(Reg::Rsi, type_idx);
                self.asm.mov_ri32(Reg::Rdx, data_idx);
                self.emit_call_gc_alloc_helper(offset_of!(RuntimeHelpers, gc_array_new_data), live);
                self.push_rax_result_gc(true);
            }
            GcInstr::ArrayNewElem { type_idx, elem_idx } => {
                self.flush_all();
                self.pop_slot32(Reg::R8); // len
                self.pop_slot32(Reg::Rcx); // elem_off
                let live = self.vstack.len();
                self.asm.mov_rr64(Reg::Rdi, VMCTX);
                self.asm.mov_ri32(Reg::Rsi, type_idx);
                self.asm.mov_ri32(Reg::Rdx, elem_idx);
                self.emit_call_gc_alloc_helper(offset_of!(RuntimeHelpers, gc_array_new_elem), live);
                self.push_rax_result_gc(true);
            }
            GcInstr::ArrayGet(type_idx) => {
                let storage = self
                    .validated
                    .module()
                    .array_type(type_idx)
                    .expect("validated array type")
                    .element
                    .storage;
                self.flush_all();
                self.emit_sync_fuel_to_ctx();
                self.pop_slot32(Reg::Rcx); // idx
                self.pop_slot64(Reg::Rsi); // ref
                self.asm.mov_rr64(Reg::Rdi, VMCTX);
                self.asm.mov_ri32(Reg::Rdx, type_idx);
                emit_call_helper(self.asm, offset_of!(RuntimeHelpers, gc_array_get));
                if storage == StorageType::Val(ValType::V128) {
                    self.asm
                        .load64(Reg::R10, VMCTX, offset_of!(VmCtx, store_rt) as i32);
                    self.asm.load64(
                        Reg::R10,
                        Reg::R10,
                        offset_of!(StoreRuntime, call_rets) as i32,
                    );
                    self.asm.movdqu_xm(Xmm::Xmm0, Reg::R10, 0);
                    self.push_slot128(Xmm::Xmm0);
                } else {
                    let is_gc = self.storage_is_gc(storage);
                    self.push_rax_result_gc(is_gc);
                }
            }
            GcInstr::ArrayGetS(type_idx) => {
                self.flush_all();
                self.emit_sync_fuel_to_ctx();
                self.pop_slot32(Reg::Rcx); // idx
                self.pop_slot64(Reg::Rsi); // ref
                self.asm.mov_rr64(Reg::Rdi, VMCTX);
                self.asm.mov_ri32(Reg::Rdx, type_idx);
                emit_call_helper(self.asm, offset_of!(RuntimeHelpers, gc_array_get_s));
                self.push_rax_result();
            }
            GcInstr::ArrayGetU(type_idx) => {
                self.flush_all();
                self.emit_sync_fuel_to_ctx();
                self.pop_slot32(Reg::Rcx); // idx
                self.pop_slot64(Reg::Rsi); // ref
                self.asm.mov_rr64(Reg::Rdi, VMCTX);
                self.asm.mov_ri32(Reg::Rdx, type_idx);
                emit_call_helper(self.asm, offset_of!(RuntimeHelpers, gc_array_get_u));
                self.push_rax_result();
            }
            GcInstr::ArraySet(type_idx) => {
                let storage = self
                    .validated
                    .module()
                    .array_type(type_idx)
                    .expect("validated array type")
                    .element
                    .storage;
                self.flush_all();
                self.emit_sync_fuel_to_ctx();
                if storage == StorageType::Val(ValType::V128) {
                    self.pop_slot128(Xmm::Xmm0);
                    self.asm
                        .load64(Reg::R10, VMCTX, offset_of!(VmCtx, store_rt) as i32);
                    self.asm.load64(
                        Reg::R10,
                        Reg::R10,
                        offset_of!(StoreRuntime, call_args) as i32,
                    );
                    self.asm.movdqu_mx(Reg::R10, 0, Xmm::Xmm0);
                    self.asm.xor_rr32(Reg::R8, Reg::R8);
                } else {
                    self.pop_slot64(Reg::R8);
                }
                self.pop_slot32(Reg::Rcx); // idx
                self.pop_slot64(Reg::Rsi); // ref
                self.asm.mov_rr64(Reg::Rdi, VMCTX);
                self.asm.mov_ri32(Reg::Rdx, type_idx);
                emit_call_helper(self.asm, offset_of!(RuntimeHelpers, gc_array_set));
            }
            GcInstr::ArrayLen => {
                self.flush_all();
                self.emit_sync_fuel_to_ctx();
                self.pop_slot64(Reg::Rsi);
                self.asm.mov_rr64(Reg::Rdi, VMCTX);
                emit_call_helper(self.asm, offset_of!(RuntimeHelpers, gc_array_len));
                self.push_rax_result();
            }
            GcInstr::ArrayFill(type_idx) => {
                let storage = self
                    .validated
                    .module()
                    .array_type(type_idx)
                    .expect("validated array type")
                    .element
                    .storage;
                self.flush_all();
                self.emit_sync_fuel_to_ctx();
                self.pop_slot32(Reg::R8); // len
                self.asm
                    .load64(Reg::R10, VMCTX, offset_of!(VmCtx, store_rt) as i32);
                self.asm.load64(
                    Reg::R10,
                    Reg::R10,
                    offset_of!(StoreRuntime, call_args) as i32,
                );
                if storage == StorageType::Val(ValType::V128) {
                    self.pop_slot128(Xmm::Xmm0);
                    self.asm.movdqu_mx(Reg::R10, 0, Xmm::Xmm0);
                } else {
                    self.pop_slot64(Reg::Rax);
                    self.asm.store64(Reg::R10, 0, Reg::Rax);
                }
                self.pop_slot32(Reg::Rcx); // dst_off
                self.pop_slot64(Reg::Rsi); // ref
                self.asm.mov_rr64(Reg::Rdi, VMCTX);
                self.asm.mov_ri32(Reg::Rdx, type_idx);
                emit_call_helper(self.asm, offset_of!(RuntimeHelpers, gc_array_fill));
                self.emit_reload_fuel_from_ctx();
            }
            GcInstr::ArrayCopy { .. } => {
                self.flush_all();
                self.emit_sync_fuel_to_ctx();
                self.pop_slot32(Reg::R9); // len
                self.pop_slot32(Reg::R8); // src_off
                self.pop_slot64(Reg::Rcx); // src_ref
                self.pop_slot32(Reg::Rdx); // dst_off
                self.pop_slot64(Reg::Rsi); // dst_ref
                self.asm.mov_rr64(Reg::Rdi, VMCTX);
                emit_call_helper(self.asm, offset_of!(RuntimeHelpers, gc_array_copy));
                self.emit_reload_fuel_from_ctx();
            }
            GcInstr::ArrayInitData { data_idx, .. } => {
                self.flush_all();
                self.emit_sync_fuel_to_ctx();
                self.pop_slot32(Reg::R9); // len
                self.pop_slot32(Reg::R8); // src_off
                self.pop_slot32(Reg::Rcx); // dst_off
                self.pop_slot64(Reg::Rsi); // dst_ref
                self.asm.mov_rr64(Reg::Rdi, VMCTX);
                self.asm.mov_ri32(Reg::Rdx, data_idx);
                emit_call_helper(self.asm, offset_of!(RuntimeHelpers, gc_array_init_data));
                self.emit_reload_fuel_from_ctx();
            }
            GcInstr::ArrayInitElem { elem_idx, .. } => {
                self.flush_all();
                self.emit_sync_fuel_to_ctx();
                self.pop_slot32(Reg::R9); // len
                self.pop_slot32(Reg::R8); // src_off
                self.pop_slot32(Reg::Rcx); // dst_off
                self.pop_slot64(Reg::Rsi); // dst_ref
                self.asm.mov_rr64(Reg::Rdi, VMCTX);
                self.asm.mov_ri32(Reg::Rdx, elem_idx);
                emit_call_helper(self.asm, offset_of!(RuntimeHelpers, gc_array_init_elem));
                self.emit_reload_fuel_from_ctx();
            }
            GcInstr::RefTest(rt) => {
                self.flush_all();
                self.pop_slot64(Reg::Rsi);
                self.asm.mov_rr64(Reg::Rdi, VMCTX);
                self.asm.mov_ri32(Reg::Rdx, u32::from(rt.nullable));
                self.asm.mov_ri32(Reg::Rcx, encode_heap_type_imm(rt.heap));
                emit_call_helper(self.asm, offset_of!(RuntimeHelpers, gc_ref_test));
                self.push_rax_result();
            }
            GcInstr::RefCast(rt) => {
                self.flush_all();
                let top_idx = self.vstack.len() - 1;
                self.asm.mov_rr64(Reg::Rdi, VMCTX);
                self.asm.load64(Reg::Rsi, Reg::Rbp, self.stack_off(top_idx));
                self.asm.mov_ri32(Reg::Rdx, u32::from(rt.nullable));
                self.asm.mov_ri32(Reg::Rcx, encode_heap_type_imm(rt.heap));
                emit_call_helper(self.asm, offset_of!(RuntimeHelpers, gc_ref_test));
                let ok = self.asm.label();
                self.asm.test_rr32(Reg::Rax, Reg::Rax);
                self.asm.jcc(Cc::Ne, ok);
                self.emit_trap(TrapCode::CastFailure);
                self.asm.bind(ok);
                if self.layout.uses_gc() {
                    *self.vstack_gc.last_mut().unwrap() = self.val_is_gc(ValType::Ref(rt));
                }
            }
            GcInstr::BrOnCast { label_idx, to, .. } => {
                self.flush_all();
                let top_idx = self.vstack.len() - 1;
                self.asm.mov_rr64(Reg::Rdi, VMCTX);
                self.asm.load64(Reg::Rsi, Reg::Rbp, self.stack_off(top_idx));
                self.asm.mov_ri32(Reg::Rdx, u32::from(to.nullable));
                self.asm.mov_ri32(Reg::Rcx, encode_heap_type_imm(to.heap));
                emit_call_helper(self.asm, offset_of!(RuntimeHelpers, gc_ref_test));
                let skip = self.asm.label();
                self.asm.test_rr32(Reg::Rax, Reg::Rax);
                self.asm.jcc(Cc::E, skip);
                self.emit_branch(label_idx);
                self.asm.bind(skip);
            }
            GcInstr::BrOnCastFail { label_idx, to, .. } => {
                self.flush_all();
                let top_idx = self.vstack.len() - 1;
                self.asm.mov_rr64(Reg::Rdi, VMCTX);
                self.asm.load64(Reg::Rsi, Reg::Rbp, self.stack_off(top_idx));
                self.asm.mov_ri32(Reg::Rdx, u32::from(to.nullable));
                self.asm.mov_ri32(Reg::Rcx, encode_heap_type_imm(to.heap));
                emit_call_helper(self.asm, offset_of!(RuntimeHelpers, gc_ref_test));
                let skip = self.asm.label();
                self.asm.test_rr32(Reg::Rax, Reg::Rax);
                self.asm.jcc(Cc::Ne, skip);
                self.emit_branch(label_idx);
                self.asm.bind(skip);
            }
            GcInstr::AnyConvertExtern | GcInstr::ExternConvertAny => {
                // Disjoint self-identifying RawVal tags make any <-> extern a zero-instruction no-op.
                if self.layout.uses_gc() {
                    *self.vstack_gc.last_mut().unwrap() = true;
                }
            }
            GcInstr::RefI31 => {
                let (val, idx) = self.pop_vslot();
                let r = self.materialize_to_reg(val, idx, false);
                self.asm.and_ri32(r, 0x7fff_ffff);
                let tmp = self.alloc_reg();
                self.asm.mov_ri64(tmp, TAG_I31);
                self.asm.or_rr64(r, tmp);
                self.free_reg(tmp);
                self.push_reg_gc(r, true);
            }
            GcInstr::I31GetS => {
                let (val, idx) = self.pop_vslot();
                let r = self.materialize_to_reg(val, idx, true);
                let tmp = self.alloc_reg();
                self.asm.mov_ri64(tmp, NULL_REF);
                self.asm.cmp_rr64(r, tmp);
                self.free_reg(tmp);
                let ok = self.asm.label();
                self.asm.jcc(Cc::Ne, ok);
                self.emit_trap(TrapCode::NullI31Reference);
                self.asm.bind(ok);
                self.asm.shl_ri32(r, 1);
                self.asm.sar_ri32(r, 1);
                self.push_reg(r);
            }
            GcInstr::I31GetU => {
                let (val, idx) = self.pop_vslot();
                let r = self.materialize_to_reg(val, idx, true);
                let tmp = self.alloc_reg();
                self.asm.mov_ri64(tmp, NULL_REF);
                self.asm.cmp_rr64(r, tmp);
                self.free_reg(tmp);
                let ok = self.asm.label();
                self.asm.jcc(Cc::Ne, ok);
                self.emit_trap(TrapCode::NullI31Reference);
                self.asm.bind(ok);
                self.asm.and_ri32(r, 0x7fff_ffff);
                self.push_reg(r);
            }
        }
    }

    fn emit_throw(&mut self, tag_idx: u32) {
        self.flush_all();
        let param_tys = self.validated.tag_params(tag_idx);
        let arity = param_tys.len();
        if arity > 0 {
            let base = self.vstack.len() - arity;
            self.asm
                .load64(Reg::R10, VMCTX, offset_of!(VmCtx, store_rt) as i32);
            self.asm.load64(
                Reg::R11,
                Reg::R10,
                offset_of!(StoreRuntime, call_args) as i32,
            );
            for (i, &ty) in param_tys.iter().enumerate() {
                if ty == ValType::V128 {
                    self.asm
                        .movdqu_xm(Xmm::Xmm0, Reg::Rbp, self.stack_off(base + i));
                    self.asm.movdqu_mx(Reg::R11, (i as i32) * 16, Xmm::Xmm0);
                } else {
                    self.asm
                        .load64(Reg::Rax, Reg::Rbp, self.stack_off(base + i));
                    self.asm.store64(Reg::R11, (i as i32) * 16, Reg::Rax);
                }
            }
            self.truncate_stack(base);
        }
        self.emit_sync_fuel_to_ctx();
        let site_lbl = self.asm.label();
        self.asm.bind(site_lbl);
        self.asm.mov_rr64(Reg::Rdi, VMCTX);
        self.asm.mov_ri32(Reg::Rsi, tag_idx);
        self.asm.mov_rr64(Reg::Rdx, Reg::Rbp);
        self.asm.lea_rip(Reg::Rcx, site_lbl);
        emit_call_helper(self.asm, offset_of!(RuntimeHelpers, throw));
    }

    fn emit_throw_ref(&mut self) {
        self.flush_prefix(self.vstack.len() - 1);
        self.pop_slot64(Reg::Rsi);
        self.emit_sync_fuel_to_ctx();
        let site_lbl = self.asm.label();
        self.asm.bind(site_lbl);
        self.asm.mov_rr64(Reg::Rdi, VMCTX);
        self.asm.mov_rr64(Reg::Rdx, Reg::Rbp);
        self.asm.lea_rip(Reg::Rcx, site_lbl);
        emit_call_helper(self.asm, offset_of!(RuntimeHelpers, throw_ref));
    }

    fn emit_return_call(&mut self, func_idx: u32) {
        let param_tys = self.validated.func_type(func_idx).params.as_slice();
        // Values below the tail-call arguments are dead; restore `r14`/`r15` after loading args.
        self.load_call_args(param_tys, false);
        self.emit_restore_frame();
        self.asm.jmp(self.func_labels[func_idx as usize]);
    }

    fn emit_return_call_indirect(&mut self, type_idx: u32, table_idx: u32) {
        let param_tys = self
            .validated
            .module()
            .func_type(type_idx)
            .expect("validated return_call_indirect type is func")
            .params
            .as_slice();
        let num_params = param_tys.len();
        let needs_call_args =
            param_tys.len() > ARG_REGS.len() || param_tys.contains(&ValType::V128);

        let tab64 = self.table_is_64(table_idx);
        let slow_lbl = self.asm.label();
        let host_lbl = self.asm.label();

        self.flush_prefix(self.vstack.len() - 1);
        self.pop_slot_addr(tab64, Reg::Rsi); // elem_idx
        let base = self.vstack.len() - num_params;

        // Inline fast path identical to `emit_call_indirect`.
        self.asm
            .load64(Reg::R10, VMCTX, offset_of!(VmCtx, tables) as i32);
        self.asm.load64(Reg::R10, Reg::R10, (table_idx as i32) * 8);
        self.asm
            .load64(Reg::Rcx, Reg::R10, offset_of!(TableView, len) as i32);
        self.asm.cmp_rr64(Reg::Rsi, Reg::Rcx);
        self.asm.jcc(Cc::Ae, slow_lbl);
        self.asm
            .load64(Reg::R10, Reg::R10, offset_of!(TableView, ptr) as i32);
        self.asm.load64_scaled8(Reg::Rax, Reg::R10, Reg::Rsi);
        self.asm
            .load64(Reg::R10, VMCTX, offset_of!(VmCtx, store_rt) as i32);
        self.asm.load64(
            Reg::Rcx,
            Reg::R10,
            offset_of!(StoreRuntime, funcs_len) as i32,
        );
        self.asm.cmp_rr64(Reg::Rax, Reg::Rcx);
        self.asm.jcc(Cc::Ae, slow_lbl);
        self.asm.shl_ri64(Reg::Rax, 5);
        self.asm.load64(
            Reg::Rcx,
            Reg::R10,
            offset_of!(StoreRuntime, funcs_ptr) as i32,
        );
        self.asm.add_rr64(Reg::Rax, Reg::Rcx);
        self.asm
            .load64(Reg::R11, VMCTX, offset_of!(VmCtx, type_ids) as i32);
        self.asm.load32(Reg::Rdx, Reg::R11, (type_idx as i32) * 4);
        self.asm.load32(
            Reg::Rcx,
            Reg::Rax,
            offset_of!(FuncTableEntry, store_type_id) as i32,
        );
        self.asm.cmp_rr32(Reg::Rcx, Reg::Rdx);
        self.asm.jcc(Cc::Ne, slow_lbl);
        self.asm
            .load64(Reg::R11, Reg::Rax, offset_of!(FuncTableEntry, vmctx) as i32);
        self.asm.test_rr64(Reg::R11, Reg::R11);
        self.asm.jcc(Cc::E, slow_lbl);

        let it_off = offset_of!(StoreRuntime, indirect_target) as i32;
        if needs_call_args {
            self.asm.store64(
                Reg::R10,
                it_off + offset_of!(ResolvedFunc, vmctx) as i32,
                Reg::R11,
            );
            self.asm.load64(
                Reg::Rcx,
                Reg::Rax,
                offset_of!(FuncTableEntry, entry_ptr) as i32,
            );
            self.asm.store64(
                Reg::R10,
                it_off + offset_of!(ResolvedFunc, entry_ptr) as i32,
                Reg::Rcx,
            );
            self.asm.load64(
                Reg::Rcx,
                Reg::Rax,
                offset_of!(FuncTableEntry, mem0_base) as i32,
            );
            self.asm.store64(
                Reg::R10,
                it_off + offset_of!(ResolvedFunc, mem0_base) as i32,
                Reg::Rcx,
            );
            self.load_call_args_from(base, param_tys);
            self.asm
                .load64(Reg::R10, VMCTX, offset_of!(VmCtx, store_rt) as i32);
            self.asm.load64(
                Reg::R11,
                Reg::R10,
                it_off + offset_of!(ResolvedFunc, entry_ptr) as i32,
            );
            self.asm.load64(
                MEM0,
                Reg::R10,
                it_off + offset_of!(ResolvedFunc, mem0_base) as i32,
            );
            self.asm.load64(
                VMCTX,
                Reg::R10,
                it_off + offset_of!(ResolvedFunc, vmctx) as i32,
            );
        } else {
            self.asm.mov_rr64(Reg::R10, Reg::Rax);
            self.load_call_args_from(base, param_tys);
            self.asm.load64(
                Reg::R11,
                Reg::R10,
                offset_of!(FuncTableEntry, entry_ptr) as i32,
            );
            self.asm
                .load64(MEM0, Reg::R10, offset_of!(FuncTableEntry, mem0_base) as i32);
            self.asm
                .load64(VMCTX, Reg::R10, offset_of!(FuncTableEntry, vmctx) as i32);
        }
        self.emit_restore_frame();
        self.asm.jmp_r(Reg::R11);

        // Cold fallback: traps and host targets.
        self.asm.bind(slow_lbl);
        self.emit_sync_fuel_to_ctx();
        self.asm.mov_rr64(Reg::Rdx, Reg::Rsi); // elem_idx
        self.asm.mov_rr64(Reg::Rdi, VMCTX);
        self.asm.mov_ri32(Reg::Rsi, table_idx);
        self.asm.mov_ri32(Reg::Rcx, type_idx);
        emit_call_helper(self.asm, offset_of!(RuntimeHelpers, resolve_indirect));

        self.asm
            .load64(Reg::R10, VMCTX, offset_of!(VmCtx, store_rt) as i32);
        self.asm.load64(
            Reg::Rax,
            Reg::R10,
            it_off + offset_of!(ResolvedFunc, vmctx) as i32,
        );
        self.asm.test_rr64(Reg::Rax, Reg::Rax);
        self.asm.jcc(Cc::E, host_lbl);

        self.load_call_args_from(base, param_tys);
        self.asm
            .load64(Reg::R10, VMCTX, offset_of!(VmCtx, store_rt) as i32);
        self.asm.load64(
            Reg::R11,
            Reg::R10,
            it_off + offset_of!(ResolvedFunc, entry_ptr) as i32,
        );
        self.asm.load64(
            MEM0,
            Reg::R10,
            it_off + offset_of!(ResolvedFunc, mem0_base) as i32,
        );
        self.asm.load64(
            VMCTX,
            Reg::R10,
            it_off + offset_of!(ResolvedFunc, vmctx) as i32,
        );
        self.emit_restore_frame();
        self.asm.jmp_r(Reg::R11);

        // Host target: spill all args, invoke host, then return directly to caller.
        self.asm.bind(host_lbl);
        self.asm
            .load64(Reg::R10, VMCTX, offset_of!(VmCtx, store_rt) as i32);
        self.asm.load64(
            Reg::R11,
            Reg::R10,
            offset_of!(StoreRuntime, call_args) as i32,
        );
        for (i, &ty) in param_tys.iter().enumerate() {
            if ty == ValType::V128 {
                self.asm
                    .movdqu_xm(Xmm::Xmm0, Reg::Rbp, self.stack_off(base + i));
                self.asm.movdqu_mx(Reg::R11, (i as i32) * 16, Xmm::Xmm0);
            } else {
                self.asm
                    .load64(Reg::Rax, Reg::Rbp, self.stack_off(base + i));
                self.asm.store64(Reg::R11, (i as i32) * 16, Reg::Rax);
            }
        }
        self.asm.store64(
            Reg::R10,
            offset_of!(StoreRuntime, fuel_remaining) as i32,
            FUEL,
        );
        self.asm.mov_rr64(Reg::Rdi, VMCTX);
        self.asm.load32(
            Reg::Rsi,
            Reg::R10,
            it_off + offset_of!(ResolvedFunc, func_addr) as i32,
        );
        self.asm.load64(Reg::Rdx, Reg::Rbp, 0);
        self.asm.load64(Reg::Rcx, Reg::Rbp, 8);
        self.asm.mov_ri32(Reg::R8, 1);
        emit_call_helper(self.asm, offset_of!(RuntimeHelpers, call_host));
        self.emit_reload_fuel_from_ctx();
        self.emit_restore_frame();
        self.asm.ret();

        self.truncate_stack(base);
    }

    /// Checks whether the next instruction is a fusible `BrIf` (arity 0) or `If`.
    /// When fusing with `If`, flushes everything below the `arity_in` comparison operands
    /// BEFORE flags are generated so both `then` and `else` start with canonical slots.
    fn try_prep_fused_branch(
        &mut self,
        arity_in: usize,
        next: Option<&Instr>,
    ) -> Option<FusedBranch> {
        match next {
            Some(&Instr::BrIf(depth)) => {
                let idx = self.ctrls.len() - 1 - (depth as usize);
                let (target_label, arity) = self.ctrls[idx].branch_target();
                if arity == 0 {
                    self.ctrls[idx].branched_to = true;
                    Some(FusedBranch::BrIf(target_label))
                } else {
                    None
                }
            }
            Some(&Instr::If(bt)) => {
                let (p, r) = self.resolve_block_arity(bt);
                self.flush_prefix(self.vstack.len() - arity_in);
                Some(FusedBranch::If {
                    block_type: bt,
                    else_lbl: self.asm.label(),
                    end_lbl: self.asm.label(),
                    param_arity: p,
                    result_arity: r,
                })
            }
            _ => None,
        }
    }

    fn finish_fused_branch(&mut self, cc: Cc, fused: FusedBranch) -> bool {
        match fused {
            FusedBranch::BrIf(target_label) => {
                self.asm.jcc(cc, target_label);
            }
            FusedBranch::If {
                block_type,
                else_lbl,
                end_lbl,
                param_arity,
                result_arity,
            } => {
                self.asm.jcc(cc.invert(), else_lbl);
                let base_height = self.vstack.len() - param_arity;
                self.set_block_param_gc(base_height, block_type);
                self.ctrls.push(CtrlEntry {
                    kind: CtrlKind::If,
                    block_type,
                    param_arity,
                    result_arity,
                    base_height,
                    entry_label: end_lbl,
                    end_label: end_lbl,
                    else_label: Some(else_lbl),
                    try_state: None,
                    unreachable: false,
                    branched_to: false,
                });
            }
        }
        true
    }

    fn emit_eqz(&mut self, is_64: bool, next: Option<&Instr>) -> bool {
        let fused = self.try_prep_fused_branch(1, next);
        let (val, idx) = self.pop_vslot();
        if let VSlot::Local(l) = val
            && let Some(preg) = self.pinned_reg(l)
        {
            if is_64 {
                self.asm.test_rr64(preg, preg);
            } else {
                self.asm.test_rr32(preg, preg);
            }
            if let Some(f) = fused {
                return self.finish_fused_branch(Cc::E, f);
            }
            let dst = self.alloc_reg();
            self.asm.setcc(Cc::E, dst);
            self.asm.movzx_r8_32(dst, dst);
            self.push_reg(dst);
            return false;
        }
        let r = self.materialize_to_reg(val, idx, is_64);
        if is_64 {
            self.asm.test_rr64(r, r);
        } else {
            self.asm.test_rr32(r, r);
        }
        if let Some(f) = fused {
            self.free_reg(r);
            return self.finish_fused_branch(Cc::E, f);
        }
        self.asm.setcc(Cc::E, r);
        self.asm.movzx_r8_32(r, r);
        self.push_reg(r);
        false
    }

    fn emit_cmp32(&mut self, cc: Cc, next: Option<&Instr>) -> bool {
        let fused = self.try_prep_fused_branch(2, next);
        let (rhs, ri) = self.pop_vslot();
        let (lhs, li) = self.pop_vslot();
        // Fast path: `lhs` is pinned in `r14`/`r15` — compare directly with zero moves!
        if let VSlot::Local(l) = lhs
            && let Some(lpreg) = self.pinned_reg(l)
        {
            match rhs {
                VSlot::Imm32(imm) => self.asm.cmp_ri32(lpreg, imm),
                VSlot::Local(rl) if self.pinned_reg(rl).is_some() => {
                    self.asm.cmp_rr32(lpreg, self.pinned_reg(rl).unwrap());
                }
                _ => {
                    let rr = self.materialize_to_reg(rhs, ri, false);
                    self.asm.cmp_rr32(lpreg, rr);
                    self.free_reg(rr);
                }
            }
            if let Some(f) = fused {
                return self.finish_fused_branch(cc, f);
            }
            let dst = self.alloc_reg();
            self.asm.setcc(cc, dst);
            self.asm.movzx_r8_32(dst, dst);
            self.push_reg(dst);
            return false;
        }
        let rl = self.materialize_to_reg(lhs, li, false);
        match rhs {
            VSlot::Imm32(imm) => self.asm.cmp_ri32(rl, imm),
            VSlot::Local(rl_idx) if self.pinned_reg(rl_idx).is_some() => {
                self.asm.cmp_rr32(rl, self.pinned_reg(rl_idx).unwrap());
            }
            _ => {
                let rr = self.materialize_to_reg(rhs, ri, false);
                self.asm.cmp_rr32(rl, rr);
                self.free_reg(rr);
            }
        }
        if let Some(f) = fused {
            self.free_reg(rl);
            return self.finish_fused_branch(cc, f);
        }
        self.asm.setcc(cc, rl);
        self.asm.movzx_r8_32(rl, rl);
        self.push_reg(rl);
        false
    }

    fn emit_cmp64(&mut self, cc: Cc, next: Option<&Instr>) -> bool {
        let fused = self.try_prep_fused_branch(2, next);
        let (rhs, ri) = self.pop_vslot();
        let (lhs, li) = self.pop_vslot();
        if let VSlot::Local(l) = lhs
            && let Some(lpreg) = self.pinned_reg(l)
        {
            match rhs {
                VSlot::Imm64(imm) if i32::try_from(imm).is_ok() => {
                    self.asm.cmp_ri64(lpreg, imm as i32);
                }
                VSlot::Local(rl) if self.pinned_reg(rl).is_some() => {
                    self.asm.cmp_rr64(lpreg, self.pinned_reg(rl).unwrap());
                }
                _ => {
                    let rr = self.materialize_to_reg(rhs, ri, true);
                    self.asm.cmp_rr64(lpreg, rr);
                    self.free_reg(rr);
                }
            }
            if let Some(f) = fused {
                return self.finish_fused_branch(cc, f);
            }
            let dst = self.alloc_reg();
            self.asm.setcc(cc, dst);
            self.asm.movzx_r8_32(dst, dst);
            self.push_reg(dst);
            return false;
        }
        let rl = self.materialize_to_reg(lhs, li, true);
        match rhs {
            VSlot::Imm64(imm) if i32::try_from(imm).is_ok() => {
                self.asm.cmp_ri64(rl, imm as i32);
            }
            VSlot::Local(rl_idx) if self.pinned_reg(rl_idx).is_some() => {
                self.asm.cmp_rr64(rl, self.pinned_reg(rl_idx).unwrap());
            }
            _ => {
                let rr = self.materialize_to_reg(rhs, ri, true);
                self.asm.cmp_rr64(rl, rr);
                self.free_reg(rr);
            }
        }
        if let Some(f) = fused {
            self.free_reg(rl);
            return self.finish_fused_branch(cc, f);
        }
        self.asm.setcc(cc, rl);
        self.asm.movzx_r8_32(rl, rl);
        self.push_reg(rl);
        false
    }

    fn emit_fcmp32_eq(&mut self, negate: bool) {
        let (rhs, ri) = self.pop_vslot();
        let (lhs, li) = self.pop_vslot();
        let rl = self.materialize_to_reg(lhs, li, false);
        let rr = self.materialize_to_reg(rhs, ri, false);
        self.asm.movd_xr(Xmm::Xmm0, rl);
        self.asm.movd_xr(Xmm::Xmm1, rr);
        self.asm.ucomiss(Xmm::Xmm0, Xmm::Xmm1);
        if negate {
            self.asm.setcc(Cc::Ne, rl);
            self.asm.setcc(Cc::P, rr);
            self.asm.or_rr32(rl, rr);
        } else {
            self.asm.setcc(Cc::E, rl);
            self.asm.setcc(Cc::Np, rr);
            self.asm.and_rr32(rl, rr);
        }
        self.free_reg(rr);
        self.asm.movzx_r8_32(rl, rl);
        self.push_reg(rl);
    }

    fn emit_fcmp32_ord(&mut self, cc: Cc, swap: bool, next: Option<&Instr>) -> bool {
        let fused = self.try_prep_fused_branch(2, next);
        let (rhs, ri) = self.pop_vslot();
        let (lhs, li) = self.pop_vslot();
        let rl = self.materialize_to_reg(lhs, li, false);
        let rr = self.materialize_to_reg(rhs, ri, false);
        self.asm.movd_xr(Xmm::Xmm0, rl);
        self.asm.movd_xr(Xmm::Xmm1, rr);
        self.free_reg(rr);
        if swap {
            self.asm.ucomiss(Xmm::Xmm1, Xmm::Xmm0);
        } else {
            self.asm.ucomiss(Xmm::Xmm0, Xmm::Xmm1);
        }
        if let Some(f) = fused {
            self.free_reg(rl);
            return self.finish_fused_branch(cc, f);
        }
        self.asm.setcc(cc, rl);
        self.asm.movzx_r8_32(rl, rl);
        self.push_reg(rl);
        false
    }

    fn emit_fcmp64_eq(&mut self, negate: bool) {
        let (rhs, ri) = self.pop_vslot();
        let (lhs, li) = self.pop_vslot();
        let rl = self.materialize_to_reg(lhs, li, true);
        let rr = self.materialize_to_reg(rhs, ri, true);
        self.asm.movq_xr(Xmm::Xmm0, rl);
        self.asm.movq_xr(Xmm::Xmm1, rr);
        self.asm.ucomisd(Xmm::Xmm0, Xmm::Xmm1);
        if negate {
            self.asm.setcc(Cc::Ne, rl);
            self.asm.setcc(Cc::P, rr);
            self.asm.or_rr32(rl, rr);
        } else {
            self.asm.setcc(Cc::E, rl);
            self.asm.setcc(Cc::Np, rr);
            self.asm.and_rr32(rl, rr);
        }
        self.free_reg(rr);
        self.asm.movzx_r8_32(rl, rl);
        self.push_reg(rl);
    }

    fn emit_fcmp64_ord(&mut self, cc: Cc, swap: bool, next: Option<&Instr>) -> bool {
        let fused = self.try_prep_fused_branch(2, next);
        let (rhs, ri) = self.pop_vslot();
        let (lhs, li) = self.pop_vslot();
        let rl = self.materialize_to_reg(lhs, li, true);
        let rr = self.materialize_to_reg(rhs, ri, true);
        self.asm.movq_xr(Xmm::Xmm0, rl);
        self.asm.movq_xr(Xmm::Xmm1, rr);
        self.free_reg(rr);
        if swap {
            self.asm.ucomisd(Xmm::Xmm1, Xmm::Xmm0);
        } else {
            self.asm.ucomisd(Xmm::Xmm0, Xmm::Xmm1);
        }
        if let Some(f) = fused {
            self.free_reg(rl);
            return self.finish_fused_branch(cc, f);
        }
        self.asm.setcc(cc, rl);
        self.asm.movzx_r8_32(rl, rl);
        self.push_reg(rl);
        false
    }

    fn emit_alu_rr32(&mut self, op: IntBinOp, dst: Reg, src: Reg) {
        match op {
            IntBinOp::Add => self.asm.add_rr32(dst, src),
            IntBinOp::Sub => self.asm.sub_rr32(dst, src),
            IntBinOp::Mul => self.asm.imul_rr32(dst, src),
            IntBinOp::And => self.asm.and_rr32(dst, src),
            IntBinOp::Or => self.asm.or_rr32(dst, src),
            IntBinOp::Xor => self.asm.xor_rr32(dst, src),
            _ => unreachable!("shift handled separately"),
        }
    }

    fn emit_alu_ri32(&mut self, op: IntBinOp, dst: Reg, imm: i32) {
        match op {
            IntBinOp::Add => {
                if imm != 0 {
                    self.asm.add_ri32(dst, imm);
                }
            }
            IntBinOp::Sub => {
                if imm != 0 {
                    self.asm.sub_ri32(dst, imm);
                }
            }
            IntBinOp::Mul => {
                if imm == 0 {
                    self.asm.xor_rr32(dst, dst);
                } else if imm == 1 {
                    // identity
                } else if (imm as u32).is_power_of_two() {
                    self.asm.shl_ri32(dst, (imm as u32).trailing_zeros() as u8);
                } else {
                    self.asm.imul_ri32(dst, dst, imm);
                }
            }
            IntBinOp::And => self.asm.and_ri32(dst, imm),
            IntBinOp::Or => {
                if imm != 0 {
                    self.asm.or_ri32(dst, imm);
                }
            }
            IntBinOp::Xor => {
                if imm != 0 {
                    self.asm.xor_ri32(dst, imm);
                }
            }
            IntBinOp::Shl => {
                let s = (imm as u8) & 31;
                if s != 0 {
                    self.asm.shl_ri32(dst, s);
                }
            }
            IntBinOp::ShrS => {
                let s = (imm as u8) & 31;
                if s != 0 {
                    self.asm.sar_ri32(dst, s);
                }
            }
            IntBinOp::ShrU => {
                let s = (imm as u8) & 31;
                if s != 0 {
                    self.asm.shr_ri32(dst, s);
                }
            }
            IntBinOp::Rotl => {
                let s = (imm as u8) & 31;
                if s != 0 {
                    self.asm.rol_ri32(dst, s);
                }
            }
            IntBinOp::Rotr => {
                let s = (imm as u8) & 31;
                if s != 0 {
                    self.asm.ror_ri32(dst, s);
                }
            }
        }
    }

    fn emit_shift_cl32(&mut self, op: IntBinOp, dst: Reg) {
        match op {
            IntBinOp::Shl => self.asm.shl_cl32(dst),
            IntBinOp::ShrS => self.asm.sar_cl32(dst),
            IntBinOp::ShrU => self.asm.shr_cl32(dst),
            IntBinOp::Rotl => self.asm.rol_cl32(dst),
            IntBinOp::Rotr => self.asm.ror_cl32(dst),
            _ => unreachable!("non-shift op"),
        }
    }

    fn emit_alu_rr64(&mut self, op: IntBinOp, dst: Reg, src: Reg) {
        match op {
            IntBinOp::Add => self.asm.add_rr64(dst, src),
            IntBinOp::Sub => self.asm.sub_rr64(dst, src),
            IntBinOp::Mul => self.asm.imul_rr64(dst, src),
            IntBinOp::And => self.asm.and_rr64(dst, src),
            IntBinOp::Or => self.asm.or_rr64(dst, src),
            IntBinOp::Xor => self.asm.xor_rr64(dst, src),
            _ => unreachable!("shift handled separately"),
        }
    }

    fn emit_alu_ri64(&mut self, op: IntBinOp, dst: Reg, imm: i32) {
        match op {
            IntBinOp::Add => {
                if imm != 0 {
                    self.asm.add_ri64(dst, imm);
                }
            }
            IntBinOp::Sub => {
                if imm != 0 {
                    self.asm.sub_ri64(dst, imm);
                }
            }
            IntBinOp::Mul => {
                if imm == 0 {
                    self.asm.xor_rr32(dst, dst);
                } else if imm == 1 {
                    // identity
                } else if imm > 0 && (imm as u32).is_power_of_two() {
                    self.asm.shl_ri64(dst, (imm as u32).trailing_zeros() as u8);
                } else {
                    self.asm.imul_ri64(dst, dst, imm);
                }
            }
            IntBinOp::And => self.asm.and_ri64(dst, imm),
            IntBinOp::Or => {
                if imm != 0 {
                    self.asm.or_ri64(dst, imm);
                }
            }
            IntBinOp::Xor => {
                if imm != 0 {
                    self.asm.xor_ri64(dst, imm);
                }
            }
            IntBinOp::Shl => {
                let s = (imm as u8) & 63;
                if s != 0 {
                    self.asm.shl_ri64(dst, s);
                }
            }
            IntBinOp::ShrS => {
                let s = (imm as u8) & 63;
                if s != 0 {
                    self.asm.sar_ri64(dst, s);
                }
            }
            IntBinOp::ShrU => {
                let s = (imm as u8) & 63;
                if s != 0 {
                    self.asm.shr_ri64(dst, s);
                }
            }
            IntBinOp::Rotl => {
                let s = (imm as u8) & 63;
                if s != 0 {
                    self.asm.rol_ri64(dst, s);
                }
            }
            IntBinOp::Rotr => {
                let s = (imm as u8) & 63;
                if s != 0 {
                    self.asm.ror_ri64(dst, s);
                }
            }
        }
    }

    fn emit_shift_cl64(&mut self, op: IntBinOp, dst: Reg) {
        match op {
            IntBinOp::Shl => self.asm.shl_cl64(dst),
            IntBinOp::ShrS => self.asm.sar_cl64(dst),
            IntBinOp::ShrU => self.asm.shr_cl64(dst),
            IntBinOp::Rotl => self.asm.rol_cl64(dst),
            IntBinOp::Rotr => self.asm.ror_cl64(dst),
            _ => unreachable!("non-shift op"),
        }
    }

    fn emit_int_bin32(&mut self, op: IntBinOp, next: Option<&Instr>) -> bool {
        let (mut rhs, mut ri) = self.pop_vslot();
        let (mut lhs, mut li) = self.pop_vslot();

        // Constant fold pure immediate expressions.
        if let (VSlot::Imm32(a), VSlot::Imm32(b)) = (lhs, rhs) {
            self.push_vslot(VSlot::Imm32(op.fold32(a, b)));
            return false;
        }

        // In-place update of pinned local: `local.get x; <rhs>; op; local.set/tee x` -> 1 insn!
        if let Some(&Instr::LocalSet(dst_idx) | &Instr::LocalTee(dst_idx)) = next
            && lhs == VSlot::Local(dst_idx)
            && let Some(preg) = self.pinned_reg(dst_idx)
            && !self.vstack.contains(&VSlot::Local(dst_idx))
        {
            let is_tee = matches!(next, Some(Instr::LocalTee(_)));
            if op.is_shift() {
                if let VSlot::Imm32(imm) = rhs {
                    self.emit_alu_ri32(op, preg, imm);
                } else {
                    if rhs != VSlot::Reg(Reg::Rcx) {
                        self.evict_reg(Reg::Rcx);
                    }
                    self.load_vslot_into(Reg::Rcx, rhs, ri, false);
                    self.free_vslot(rhs);
                    self.emit_shift_cl32(op, preg);
                }
            } else if let VSlot::Imm32(imm) = rhs {
                self.emit_alu_ri32(op, preg, imm);
            } else if let VSlot::Local(rl) = rhs
                && let Some(rpreg) = self.pinned_reg(rl)
            {
                self.emit_alu_rr32(op, preg, rpreg);
            } else {
                let rr = self.materialize_to_reg(rhs, ri, false);
                self.emit_alu_rr32(op, preg, rr);
                self.free_reg(rr);
            }
            if is_tee {
                self.push_vslot(VSlot::Local(dst_idx));
            }
            return true;
        }

        // Canonicalize commutative ops: prefer immediate on RHS, else reuse a Reg on LHS.
        if op.is_commutative()
            && (matches!(lhs, VSlot::Imm32(_))
                || (!matches!(lhs, VSlot::Reg(_)) && matches!(rhs, VSlot::Reg(_))))
        {
            std::mem::swap(&mut lhs, &mut rhs);
            std::mem::swap(&mut li, &mut ri);
        }

        if op.is_shift() {
            if let VSlot::Imm32(imm) = rhs {
                let dst = self.materialize_to_reg(lhs, li, false);
                self.emit_alu_ri32(op, dst, imm);
                self.push_reg(dst);
            } else {
                let dst = self.materialize_to_reg_avoiding(lhs, li, false, reg_bit(Reg::Rcx));
                if rhs != VSlot::Reg(Reg::Rcx) {
                    self.evict_reg(Reg::Rcx);
                }
                self.load_vslot_into(Reg::Rcx, rhs, ri, false);
                self.free_vslot(rhs);
                self.emit_shift_cl32(op, dst);
                self.push_reg(dst);
            }
            return false;
        }

        let dst = self.materialize_to_reg(lhs, li, false);
        match rhs {
            VSlot::Imm32(imm) => self.emit_alu_ri32(op, dst, imm),
            VSlot::Local(rl) if self.pinned_reg(rl).is_some() => {
                self.emit_alu_rr32(op, dst, self.pinned_reg(rl).unwrap());
            }
            _ => {
                let rr = self.materialize_to_reg(rhs, ri, false);
                self.emit_alu_rr32(op, dst, rr);
                self.free_reg(rr);
            }
        }
        self.push_reg(dst);
        false
    }

    fn emit_int_bin64(&mut self, op: IntBinOp, next: Option<&Instr>) -> bool {
        let (mut rhs, mut ri) = self.pop_vslot();
        let (mut lhs, mut li) = self.pop_vslot();

        if let (VSlot::Imm64(a), VSlot::Imm64(b)) = (lhs, rhs) {
            self.push_vslot(VSlot::Imm64(op.fold64(a, b)));
            return false;
        }

        // In-place update of pinned local: `local.get x; <rhs>; op; local.set/tee x` -> 1 insn!
        if let Some(&Instr::LocalSet(dst_idx) | &Instr::LocalTee(dst_idx)) = next
            && lhs == VSlot::Local(dst_idx)
            && let Some(preg) = self.pinned_reg(dst_idx)
            && !self.vstack.contains(&VSlot::Local(dst_idx))
        {
            let is_tee = matches!(next, Some(Instr::LocalTee(_)));
            if op.is_shift() {
                if let VSlot::Imm64(imm) = rhs {
                    self.emit_alu_ri64(op, preg, imm as i32);
                } else {
                    if rhs != VSlot::Reg(Reg::Rcx) {
                        self.evict_reg(Reg::Rcx);
                    }
                    self.load_vslot_into(Reg::Rcx, rhs, ri, false);
                    self.free_vslot(rhs);
                    self.emit_shift_cl64(op, preg);
                }
            } else if let VSlot::Imm64(imm) = rhs
                && op == IntBinOp::Mul
                && (imm as u64).is_power_of_two()
            {
                let s = (imm as u64).trailing_zeros() as u8;
                if s != 0 {
                    self.asm.shl_ri64(preg, s);
                }
            } else if let VSlot::Imm64(imm) = rhs
                && i32::try_from(imm).is_ok()
            {
                self.emit_alu_ri64(op, preg, imm as i32);
            } else if let VSlot::Local(rl) = rhs
                && let Some(rpreg) = self.pinned_reg(rl)
            {
                self.emit_alu_rr64(op, preg, rpreg);
            } else {
                let rr = self.materialize_to_reg(rhs, ri, true);
                self.emit_alu_rr64(op, preg, rr);
                self.free_reg(rr);
            }
            if is_tee {
                self.push_vslot(VSlot::Local(dst_idx));
            }
            return true;
        }

        if op.is_commutative()
            && (matches!(lhs, VSlot::Imm64(_))
                || (!matches!(lhs, VSlot::Reg(_)) && matches!(rhs, VSlot::Reg(_))))
        {
            std::mem::swap(&mut lhs, &mut rhs);
            std::mem::swap(&mut li, &mut ri);
        }

        if op.is_shift() {
            if let VSlot::Imm64(imm) = rhs {
                let dst = self.materialize_to_reg(lhs, li, true);
                self.emit_alu_ri64(op, dst, imm as i32);
                self.push_reg(dst);
            } else {
                let dst = self.materialize_to_reg_avoiding(lhs, li, true, reg_bit(Reg::Rcx));
                if rhs != VSlot::Reg(Reg::Rcx) {
                    self.evict_reg(Reg::Rcx);
                }
                self.load_vslot_into(Reg::Rcx, rhs, ri, false);
                self.free_vslot(rhs);
                self.emit_shift_cl64(op, dst);
                self.push_reg(dst);
            }
            return false;
        }

        let dst = self.materialize_to_reg(lhs, li, true);
        match rhs {
            VSlot::Imm64(imm) if op == IntBinOp::Mul && (imm as u64).is_power_of_two() => {
                let s = (imm as u64).trailing_zeros() as u8;
                if s != 0 {
                    self.asm.shl_ri64(dst, s);
                }
            }
            VSlot::Imm64(imm) if i32::try_from(imm).is_ok() => {
                self.emit_alu_ri64(op, dst, imm as i32);
            }
            VSlot::Local(rl) if self.pinned_reg(rl).is_some() => {
                self.emit_alu_rr64(op, dst, self.pinned_reg(rl).unwrap());
            }
            _ => {
                let rr = self.materialize_to_reg(rhs, ri, true);
                self.emit_alu_rr64(op, dst, rr);
                self.free_reg(rr);
            }
        }
        self.push_reg(dst);
        false
    }

    fn emit_div_rem_32(&mut self, signed: bool, is_rem: bool) {
        self.flush_all();
        self.pop_slot32(Reg::Rcx); // rhs
        self.pop_slot32(Reg::Rax); // lhs

        let ok_zero = self.asm.label();
        self.asm.test_rr32(Reg::Rcx, Reg::Rcx);
        self.asm.jcc(Cc::Ne, ok_zero);
        self.emit_trap(TrapCode::IntegerDivideByZero);
        self.asm.bind(ok_zero);

        if signed {
            let do_div = self.asm.label();
            let done = self.asm.label();
            self.asm.cmp_ri32(Reg::Rcx, -1);
            self.asm.jcc(Cc::Ne, do_div);
            self.asm.cmp_ri32(Reg::Rax, i32::MIN);
            self.asm.jcc(Cc::Ne, do_div);
            if is_rem {
                self.asm.xor_rr32(Reg::Rax, Reg::Rax);
                self.asm.jmp(done);
            } else {
                self.emit_trap(TrapCode::IntegerOverflow);
            }
            self.asm.bind(do_div);
            self.asm.cdq();
            self.asm.idiv_r32(Reg::Rcx);
            if is_rem {
                self.asm.mov_rr32(Reg::Rax, Reg::Rdx);
            }
            self.asm.bind(done);
        } else {
            self.asm.xor_rr32(Reg::Rdx, Reg::Rdx);
            self.asm.div_r32(Reg::Rcx);
            if is_rem {
                self.asm.mov_rr32(Reg::Rax, Reg::Rdx);
            }
        }
        self.push_rax_result();
    }

    fn emit_div_rem_64(&mut self, signed: bool, is_rem: bool) {
        self.flush_all();
        self.pop_slot64(Reg::Rcx); // rhs
        self.pop_slot64(Reg::Rax); // lhs

        let ok_zero = self.asm.label();
        self.asm.test_rr64(Reg::Rcx, Reg::Rcx);
        self.asm.jcc(Cc::Ne, ok_zero);
        self.emit_trap(TrapCode::IntegerDivideByZero);
        self.asm.bind(ok_zero);

        if signed {
            let do_div = self.asm.label();
            let done = self.asm.label();
            self.asm.cmp_ri64(Reg::Rcx, -1);
            self.asm.jcc(Cc::Ne, do_div);
            self.asm.mov_ri64(Reg::Rdx, i64::MIN as u64);
            self.asm.cmp_rr64(Reg::Rax, Reg::Rdx);
            self.asm.jcc(Cc::Ne, do_div);
            if is_rem {
                self.asm.xor_rr32(Reg::Rax, Reg::Rax);
                self.asm.jmp(done);
            } else {
                self.emit_trap(TrapCode::IntegerOverflow);
            }
            self.asm.bind(do_div);
            self.asm.cqo();
            self.asm.idiv_r64(Reg::Rcx);
            if is_rem {
                self.asm.mov_rr64(Reg::Rax, Reg::Rdx);
            }
            self.asm.bind(done);
        } else {
            self.asm.xor_rr32(Reg::Rdx, Reg::Rdx);
            self.asm.div_r64(Reg::Rcx);
            if is_rem {
                self.asm.mov_rr64(Reg::Rax, Reg::Rdx);
            }
        }
        self.push_rax_result();
    }

    fn emit_f32_unop(&mut self, op: impl FnOnce(&mut Asm)) {
        let (v, i) = self.pop_vslot();
        let r = self.materialize_to_reg(v, i, false);
        self.asm.movd_xr(Xmm::Xmm0, r);
        op(self.asm);
        self.asm.movd_rx(r, Xmm::Xmm0);
        self.push_reg(r);
    }

    fn emit_f32_binop(&mut self, op: impl FnOnce(&mut Asm)) {
        let (rhs, ri) = self.pop_vslot();
        let (lhs, li) = self.pop_vslot();
        let rl = self.materialize_to_reg(lhs, li, false);
        let rr = self.materialize_to_reg(rhs, ri, false);
        self.asm.movd_xr(Xmm::Xmm0, rl);
        self.asm.movd_xr(Xmm::Xmm1, rr);
        self.free_reg(rr);
        op(self.asm);
        self.asm.movd_rx(rl, Xmm::Xmm0);
        self.push_reg(rl);
    }

    fn emit_f64_unop(&mut self, op: impl FnOnce(&mut Asm)) {
        let (v, i) = self.pop_vslot();
        let r = self.materialize_to_reg(v, i, true);
        self.asm.movq_xr(Xmm::Xmm0, r);
        op(self.asm);
        self.asm.movq_rx(r, Xmm::Xmm0);
        self.push_reg(r);
    }

    fn emit_f64_binop(&mut self, op: impl FnOnce(&mut Asm)) {
        let (rhs, ri) = self.pop_vslot();
        let (lhs, li) = self.pop_vslot();
        let rl = self.materialize_to_reg(lhs, li, true);
        let rr = self.materialize_to_reg(rhs, ri, true);
        self.asm.movq_xr(Xmm::Xmm0, rl);
        self.asm.movq_xr(Xmm::Xmm1, rr);
        self.free_reg(rr);
        op(self.asm);
        self.asm.movq_rx(rl, Xmm::Xmm0);
        self.push_reg(rl);
    }

    fn emit_helper_un32(&mut self, helper_offset: usize) {
        self.flush_all();
        self.pop_slot32(Reg::Rdi);
        emit_call_helper(self.asm, helper_offset);
        self.push_rax_result();
    }

    fn emit_helper_un64(&mut self, helper_offset: usize) {
        self.flush_all();
        self.pop_slot64(Reg::Rdi);
        emit_call_helper(self.asm, helper_offset);
        self.push_rax_result();
    }

    fn emit_helper_bin32(&mut self, helper_offset: usize) {
        self.flush_all();
        self.pop_slot32(Reg::Rsi);
        self.pop_slot32(Reg::Rdi);
        emit_call_helper(self.asm, helper_offset);
        self.push_rax_result();
    }

    fn emit_helper_bin64(&mut self, helper_offset: usize) {
        self.flush_all();
        self.pop_slot64(Reg::Rsi);
        self.pop_slot64(Reg::Rdi);
        emit_call_helper(self.asm, helper_offset);
        self.push_rax_result();
    }

    fn emit_helper_ctx_u32(&mut self, helper_offset: usize) {
        self.flush_all();
        self.emit_sync_fuel_to_ctx();
        self.pop_slot32(Reg::Rsi);
        self.asm.mov_rr64(Reg::Rdi, VMCTX);
        emit_call_helper(self.asm, helper_offset);
        self.push_rax_result();
    }

    fn emit_helper_ctx_u64(&mut self, helper_offset: usize) {
        self.flush_all();
        self.emit_sync_fuel_to_ctx();
        self.pop_slot64(Reg::Rsi);
        self.asm.mov_rr64(Reg::Rdi, VMCTX);
        emit_call_helper(self.asm, helper_offset);
        self.push_rax_result();
    }

    // -----------------------------------------------------------------------
    // Core 3.0 Fixed-Width SIMD & Relaxed SIMD (0xFD) native x86-64-v3 lowering
    // -----------------------------------------------------------------------

    #[inline]
    fn emit_simd_un(&mut self, f: impl FnOnce(&mut Asm, Xmm, Xmm)) {
        self.pop_slot128(Xmm::Xmm0);
        f(self.asm, Xmm::Xmm0, Xmm::Xmm0);
        self.push_slot128(Xmm::Xmm0);
    }

    #[inline]
    fn emit_simd_bin(&mut self, f: impl FnOnce(&mut Asm, Xmm, Xmm)) {
        self.pop_slot128(Xmm::Xmm1);
        self.pop_slot128(Xmm::Xmm0);
        f(self.asm, Xmm::Xmm0, Xmm::Xmm1);
        self.push_slot128(Xmm::Xmm0);
    }

    #[inline]
    fn emit_simd_bin_swap(&mut self, f: impl FnOnce(&mut Asm, Xmm, Xmm)) {
        self.pop_slot128(Xmm::Xmm1);
        self.pop_slot128(Xmm::Xmm0);
        f(self.asm, Xmm::Xmm1, Xmm::Xmm0);
        self.push_slot128(Xmm::Xmm1);
    }

    #[inline]
    fn emit_simd_bin_inv(&mut self, f: impl FnOnce(&mut Asm, Xmm, Xmm)) {
        self.pop_slot128(Xmm::Xmm1);
        self.pop_slot128(Xmm::Xmm0);
        f(self.asm, Xmm::Xmm0, Xmm::Xmm1);
        self.asm.pcmpeqd(Xmm::Xmm2, Xmm::Xmm2);
        self.asm.pxor(Xmm::Xmm0, Xmm::Xmm2);
        self.push_slot128(Xmm::Xmm0);
    }

    #[inline]
    fn emit_simd_shift_imm_mask(&mut self, mask: i32, f: impl FnOnce(&mut Asm, Xmm, Xmm)) {
        self.pop_slot32(Reg::Rax);
        self.pop_slot128(Xmm::Xmm0);
        self.asm.and_ri32(Reg::Rax, mask);
        self.asm.movd_xr(Xmm::Xmm1, Reg::Rax);
        f(self.asm, Xmm::Xmm0, Xmm::Xmm1);
        self.push_slot128(Xmm::Xmm0);
    }

    fn emit_simd_un_helper(&mut self, op: SimdUnOp) {
        let off = self.stack_off(self.vstack.len() - 1);
        self.asm.mov_ri32(Reg::Rdi, op as u32);
        self.asm.lea_mem(Reg::Rsi, Reg::Rbp, off);
        self.asm.lea_mem(Reg::Rdx, Reg::Rbp, off);
        emit_call_helper(self.asm, offset_of!(RuntimeHelpers, simd_unary));
    }

    fn emit_simd_bin_helper(&mut self, op: SimdBinOp) {
        let off_b = self.stack_off(self.vstack.len() - 1);
        let off_a = self.stack_off(self.vstack.len() - 2);
        self.asm.mov_ri32(Reg::Rdi, op as u32);
        self.asm.lea_mem(Reg::Rsi, Reg::Rbp, off_a);
        self.asm.lea_mem(Reg::Rdx, Reg::Rbp, off_b);
        self.asm.lea_mem(Reg::Rcx, Reg::Rbp, off_a);
        emit_call_helper(self.asm, offset_of!(RuntimeHelpers, simd_binary));
        let _ = self.pop_vslot();
    }

    fn emit_simd_shift_helper(&mut self, op: SimdShiftOp) {
        self.pop_slot32(Reg::Rdx);
        let off_a = self.stack_off(self.vstack.len() - 1);
        self.asm.mov_ri32(Reg::Rdi, op as u32);
        self.asm.lea_mem(Reg::Rsi, Reg::Rbp, off_a);
        self.asm.lea_mem(Reg::Rcx, Reg::Rbp, off_a);
        emit_call_helper(self.asm, offset_of!(RuntimeHelpers, simd_shift));
    }

    fn emit_simd(&mut self, s: SimdInstr) {
        self.flush_all();
        match s {
            // ---------------------------------------------------------------
            // Loads & stores
            // ---------------------------------------------------------------
            SimdInstr::V128Load(ma) => {
                let base = self.prep_mem_addr(ma, 16);
                self.asm.movdqu_xm_idx(Xmm::Xmm0, base, Reg::Rax);
                self.push_slot128(Xmm::Xmm0);
            }
            SimdInstr::V128Load8x8S(ma) => {
                let base = self.prep_mem_addr(ma, 8);
                self.asm.movq_xm_idx(Xmm::Xmm0, base, Reg::Rax);
                self.asm.pmovsxbw(Xmm::Xmm0, Xmm::Xmm0);
                self.push_slot128(Xmm::Xmm0);
            }
            SimdInstr::V128Load8x8U(ma) => {
                let base = self.prep_mem_addr(ma, 8);
                self.asm.movq_xm_idx(Xmm::Xmm0, base, Reg::Rax);
                self.asm.pmovzxbw(Xmm::Xmm0, Xmm::Xmm0);
                self.push_slot128(Xmm::Xmm0);
            }
            SimdInstr::V128Load16x4S(ma) => {
                let base = self.prep_mem_addr(ma, 8);
                self.asm.movq_xm_idx(Xmm::Xmm0, base, Reg::Rax);
                self.asm.pmovsxwd(Xmm::Xmm0, Xmm::Xmm0);
                self.push_slot128(Xmm::Xmm0);
            }
            SimdInstr::V128Load16x4U(ma) => {
                let base = self.prep_mem_addr(ma, 8);
                self.asm.movq_xm_idx(Xmm::Xmm0, base, Reg::Rax);
                self.asm.pmovzxwd(Xmm::Xmm0, Xmm::Xmm0);
                self.push_slot128(Xmm::Xmm0);
            }
            SimdInstr::V128Load32x2S(ma) => {
                let base = self.prep_mem_addr(ma, 8);
                self.asm.movq_xm_idx(Xmm::Xmm0, base, Reg::Rax);
                self.asm.pmovsxdq(Xmm::Xmm0, Xmm::Xmm0);
                self.push_slot128(Xmm::Xmm0);
            }
            SimdInstr::V128Load32x2U(ma) => {
                let base = self.prep_mem_addr(ma, 8);
                self.asm.movq_xm_idx(Xmm::Xmm0, base, Reg::Rax);
                self.asm.pmovzxdq(Xmm::Xmm0, Xmm::Xmm0);
                self.push_slot128(Xmm::Xmm0);
            }
            SimdInstr::V128Load8Splat(ma) => {
                let base = self.prep_mem_addr(ma, 1);
                self.asm.load_u8_idx(Reg::Rax, base, Reg::Rax, 0);
                self.asm.movd_xr(Xmm::Xmm0, Reg::Rax);
                self.asm.vpbroadcastb(Xmm::Xmm0, Xmm::Xmm0);
                self.push_slot128(Xmm::Xmm0);
            }
            SimdInstr::V128Load16Splat(ma) => {
                let base = self.prep_mem_addr(ma, 2);
                self.asm.load_u16_idx(Reg::Rax, base, Reg::Rax, 0);
                self.asm.movd_xr(Xmm::Xmm0, Reg::Rax);
                self.asm.vpbroadcastw(Xmm::Xmm0, Xmm::Xmm0);
                self.push_slot128(Xmm::Xmm0);
            }
            SimdInstr::V128Load32Splat(ma) => {
                let base = self.prep_mem_addr(ma, 4);
                self.asm.movd_xm_idx(Xmm::Xmm0, base, Reg::Rax);
                self.asm.vpbroadcastd(Xmm::Xmm0, Xmm::Xmm0);
                self.push_slot128(Xmm::Xmm0);
            }
            SimdInstr::V128Load64Splat(ma) => {
                let base = self.prep_mem_addr(ma, 8);
                self.asm.movq_xm_idx(Xmm::Xmm0, base, Reg::Rax);
                self.asm.vpbroadcastq(Xmm::Xmm0, Xmm::Xmm0);
                self.push_slot128(Xmm::Xmm0);
            }
            SimdInstr::V128Load32Zero(ma) => {
                let base = self.prep_mem_addr(ma, 4);
                self.asm.movd_xm_idx(Xmm::Xmm0, base, Reg::Rax);
                self.push_slot128(Xmm::Xmm0);
            }
            SimdInstr::V128Load64Zero(ma) => {
                let base = self.prep_mem_addr(ma, 8);
                self.asm.movq_xm_idx(Xmm::Xmm0, base, Reg::Rax);
                self.push_slot128(Xmm::Xmm0);
            }
            SimdInstr::V128Store(ma) => {
                self.pop_slot128(Xmm::Xmm0);
                let base = self.prep_mem_addr(ma, 16);
                self.asm.movdqu_mx_idx(base, Reg::Rax, Xmm::Xmm0);
            }
            SimdInstr::V128Load8Lane { memarg, lane } => {
                self.pop_slot128(Xmm::Xmm0);
                let base = self.prep_mem_addr(memarg, 1);
                self.asm.load_u8_idx(Reg::Rcx, base, Reg::Rax, 0);
                self.asm.pinsrb(Xmm::Xmm0, Reg::Rcx, lane);
                self.push_slot128(Xmm::Xmm0);
            }
            SimdInstr::V128Load16Lane { memarg, lane } => {
                self.pop_slot128(Xmm::Xmm0);
                let base = self.prep_mem_addr(memarg, 2);
                self.asm.load_u16_idx(Reg::Rcx, base, Reg::Rax, 0);
                self.asm.pinsrw(Xmm::Xmm0, Reg::Rcx, lane);
                self.push_slot128(Xmm::Xmm0);
            }
            SimdInstr::V128Load32Lane { memarg, lane } => {
                self.pop_slot128(Xmm::Xmm0);
                let base = self.prep_mem_addr(memarg, 4);
                self.asm.load32_idx(Reg::Rcx, base, Reg::Rax, 0);
                self.asm.pinsrd(Xmm::Xmm0, Reg::Rcx, lane);
                self.push_slot128(Xmm::Xmm0);
            }
            SimdInstr::V128Load64Lane { memarg, lane } => {
                self.pop_slot128(Xmm::Xmm0);
                let base = self.prep_mem_addr(memarg, 8);
                self.asm.load64_idx(Reg::Rcx, base, Reg::Rax, 0);
                self.asm.pinsrq(Xmm::Xmm0, Reg::Rcx, lane);
                self.push_slot128(Xmm::Xmm0);
            }
            SimdInstr::V128Store8Lane { memarg, lane } => {
                self.pop_slot128(Xmm::Xmm0);
                self.asm.pextrb(Reg::Rdx, Xmm::Xmm0, lane);
                let base = self.prep_mem_addr(memarg, 1);
                self.asm.store8_idx(base, Reg::Rax, 0, Reg::Rdx);
            }
            SimdInstr::V128Store16Lane { memarg, lane } => {
                self.pop_slot128(Xmm::Xmm0);
                self.asm.pextrw(Reg::Rdx, Xmm::Xmm0, lane);
                let base = self.prep_mem_addr(memarg, 2);
                self.asm.store16_idx(base, Reg::Rax, 0, Reg::Rdx);
            }
            SimdInstr::V128Store32Lane { memarg, lane } => {
                self.pop_slot128(Xmm::Xmm0);
                self.asm.pextrd(Reg::Rdx, Xmm::Xmm0, lane);
                let base = self.prep_mem_addr(memarg, 4);
                self.asm.store32_idx(base, Reg::Rax, 0, Reg::Rdx);
            }
            SimdInstr::V128Store64Lane { memarg, lane } => {
                self.pop_slot128(Xmm::Xmm0);
                self.asm.pextrq(Reg::Rdx, Xmm::Xmm0, lane);
                let base = self.prep_mem_addr(memarg, 8);
                self.asm.store64_idx(base, Reg::Rax, 0, Reg::Rdx);
            }

            // ---------------------------------------------------------------
            // Const, shuffle, swizzle, splats
            // ---------------------------------------------------------------
            SimdInstr::V128Const(v) => {
                self.load_v128_const(Xmm::Xmm0, v);
                self.push_slot128(Xmm::Xmm0);
            }
            SimdInstr::I8x16Shuffle(lanes) => {
                self.pop_slot128(Xmm::Xmm1); // b
                self.pop_slot128(Xmm::Xmm0); // a
                let mut mask_a = [0x80u8; 16];
                let mut mask_b = [0x80u8; 16];
                let mut uses_a = false;
                let mut uses_b = false;
                for i in 0..16 {
                    if lanes[i] < 16 {
                        mask_a[i] = lanes[i];
                        uses_a = true;
                    } else {
                        mask_b[i] = lanes[i] - 16;
                        uses_b = true;
                    }
                }
                if uses_a && uses_b {
                    self.load_v128_const(Xmm::Xmm2, u128::from_le_bytes(mask_a));
                    self.asm.pshufb(Xmm::Xmm0, Xmm::Xmm2);
                    self.load_v128_const(Xmm::Xmm2, u128::from_le_bytes(mask_b));
                    self.asm.pshufb(Xmm::Xmm1, Xmm::Xmm2);
                    self.asm.por(Xmm::Xmm0, Xmm::Xmm1);
                    self.push_slot128(Xmm::Xmm0);
                } else if uses_a {
                    self.load_v128_const(Xmm::Xmm2, u128::from_le_bytes(mask_a));
                    self.asm.pshufb(Xmm::Xmm0, Xmm::Xmm2);
                    self.push_slot128(Xmm::Xmm0);
                } else {
                    self.load_v128_const(Xmm::Xmm2, u128::from_le_bytes(mask_b));
                    self.asm.pshufb(Xmm::Xmm1, Xmm::Xmm2);
                    self.push_slot128(Xmm::Xmm1);
                }
            }
            SimdInstr::I8x16Swizzle => {
                // Clamp indices >= 16 to >= 128 via unsigned saturating add of 0x70 (7 * 16):
                // 0..15 -> 0x70..0x7f (bit 7 = 0, mod 16 preserved); 16..255 -> 0x80..0xff (bit 7 = 1 -> 0).
                self.pop_slot128(Xmm::Xmm1); // indices
                self.pop_slot128(Xmm::Xmm0); // table
                self.load_v128_const(Xmm::Xmm2, u128::from_le_bytes([0x70; 16]));
                self.asm.paddusb(Xmm::Xmm1, Xmm::Xmm2);
                self.asm.pshufb(Xmm::Xmm0, Xmm::Xmm1);
                self.push_slot128(Xmm::Xmm0);
            }
            SimdInstr::I8x16RelaxedSwizzle => {
                self.emit_simd_bin(Asm::pshufb);
            }
            SimdInstr::I8x16Splat => {
                self.pop_slot32(Reg::Rax);
                self.asm.movd_xr(Xmm::Xmm0, Reg::Rax);
                self.asm.vpbroadcastb(Xmm::Xmm0, Xmm::Xmm0);
                self.push_slot128(Xmm::Xmm0);
            }
            SimdInstr::I16x8Splat => {
                self.pop_slot32(Reg::Rax);
                self.asm.movd_xr(Xmm::Xmm0, Reg::Rax);
                self.asm.vpbroadcastw(Xmm::Xmm0, Xmm::Xmm0);
                self.push_slot128(Xmm::Xmm0);
            }
            SimdInstr::I32x4Splat | SimdInstr::F32x4Splat => {
                self.pop_slot32(Reg::Rax);
                self.asm.movd_xr(Xmm::Xmm0, Reg::Rax);
                self.asm.vpbroadcastd(Xmm::Xmm0, Xmm::Xmm0);
                self.push_slot128(Xmm::Xmm0);
            }
            SimdInstr::I64x2Splat | SimdInstr::F64x2Splat => {
                self.pop_slot64(Reg::Rax);
                self.asm.movq_xr(Xmm::Xmm0, Reg::Rax);
                self.asm.vpbroadcastq(Xmm::Xmm0, Xmm::Xmm0);
                self.push_slot128(Xmm::Xmm0);
            }

            // ---------------------------------------------------------------
            // Lane extract / replace
            // ---------------------------------------------------------------
            SimdInstr::I8x16ExtractLaneS(lane) => {
                self.pop_slot128(Xmm::Xmm0);
                self.asm.pextrb(Reg::Rax, Xmm::Xmm0, lane);
                self.asm.movsx_r8_32(Reg::Rax, Reg::Rax);
                self.push_slot(Reg::Rax);
            }
            SimdInstr::I8x16ExtractLaneU(lane) => {
                self.pop_slot128(Xmm::Xmm0);
                self.asm.pextrb(Reg::Rax, Xmm::Xmm0, lane);
                self.push_slot(Reg::Rax);
            }
            SimdInstr::I8x16ReplaceLane(lane) => {
                self.pop_slot32(Reg::Rax);
                self.pop_slot128(Xmm::Xmm0);
                self.asm.pinsrb(Xmm::Xmm0, Reg::Rax, lane);
                self.push_slot128(Xmm::Xmm0);
            }
            SimdInstr::I16x8ExtractLaneS(lane) => {
                self.pop_slot128(Xmm::Xmm0);
                self.asm.pextrw(Reg::Rax, Xmm::Xmm0, lane);
                self.asm.movsx_r16_32(Reg::Rax, Reg::Rax);
                self.push_slot(Reg::Rax);
            }
            SimdInstr::I16x8ExtractLaneU(lane) => {
                self.pop_slot128(Xmm::Xmm0);
                self.asm.pextrw(Reg::Rax, Xmm::Xmm0, lane);
                self.push_slot(Reg::Rax);
            }
            SimdInstr::I16x8ReplaceLane(lane) => {
                self.pop_slot32(Reg::Rax);
                self.pop_slot128(Xmm::Xmm0);
                self.asm.pinsrw(Xmm::Xmm0, Reg::Rax, lane);
                self.push_slot128(Xmm::Xmm0);
            }
            SimdInstr::I32x4ExtractLane(lane) | SimdInstr::F32x4ExtractLane(lane) => {
                self.pop_slot128(Xmm::Xmm0);
                self.asm.pextrd(Reg::Rax, Xmm::Xmm0, lane);
                self.push_slot(Reg::Rax);
            }
            SimdInstr::I32x4ReplaceLane(lane) | SimdInstr::F32x4ReplaceLane(lane) => {
                self.pop_slot32(Reg::Rax);
                self.pop_slot128(Xmm::Xmm0);
                self.asm.pinsrd(Xmm::Xmm0, Reg::Rax, lane);
                self.push_slot128(Xmm::Xmm0);
            }
            SimdInstr::I64x2ExtractLane(lane) | SimdInstr::F64x2ExtractLane(lane) => {
                self.pop_slot128(Xmm::Xmm0);
                self.asm.pextrq(Reg::Rax, Xmm::Xmm0, lane);
                self.push_slot(Reg::Rax);
            }
            SimdInstr::I64x2ReplaceLane(lane) | SimdInstr::F64x2ReplaceLane(lane) => {
                self.pop_slot64(Reg::Rax);
                self.pop_slot128(Xmm::Xmm0);
                self.asm.pinsrq(Xmm::Xmm0, Reg::Rax, lane);
                self.push_slot128(Xmm::Xmm0);
            }

            // ---------------------------------------------------------------
            // Bitwise & boolean
            // ---------------------------------------------------------------
            SimdInstr::V128Not => {
                self.pop_slot128(Xmm::Xmm0);
                self.asm.pcmpeqd(Xmm::Xmm1, Xmm::Xmm1);
                self.asm.pxor(Xmm::Xmm0, Xmm::Xmm1);
                self.push_slot128(Xmm::Xmm0);
            }
            SimdInstr::V128And => self.emit_simd_bin(Asm::pand),
            SimdInstr::V128AndNot => self.emit_simd_bin_swap(Asm::pandn),
            SimdInstr::V128Or => self.emit_simd_bin(Asm::por),
            SimdInstr::V128Xor => self.emit_simd_bin(Asm::pxor),
            SimdInstr::V128Bitselect
            | SimdInstr::I8x16RelaxedLaneselect
            | SimdInstr::I16x8RelaxedLaneselect
            | SimdInstr::I32x4RelaxedLaneselect
            | SimdInstr::I64x2RelaxedLaneselect => {
                self.pop_slot128(Xmm::Xmm2); // mask
                self.pop_slot128(Xmm::Xmm1); // b
                self.pop_slot128(Xmm::Xmm0); // a
                self.asm.pand(Xmm::Xmm0, Xmm::Xmm2);
                self.asm.pandn(Xmm::Xmm2, Xmm::Xmm1);
                self.asm.por(Xmm::Xmm0, Xmm::Xmm2);
                self.push_slot128(Xmm::Xmm0);
            }
            SimdInstr::V128AnyTrue => {
                self.pop_slot128(Xmm::Xmm0);
                self.asm.ptest(Xmm::Xmm0, Xmm::Xmm0);
                self.asm.setcc(Cc::Ne, Reg::Rax);
                self.asm.movzx_r8_32(Reg::Rax, Reg::Rax);
                self.push_slot(Reg::Rax);
            }

            // ---------------------------------------------------------------
            // Comparisons: i8x16, i16x8, i32x4, i64x2, f32x4, f64x2
            // ---------------------------------------------------------------
            SimdInstr::I8x16Eq => self.emit_simd_bin(Asm::pcmpeqb),
            SimdInstr::I8x16Ne => self.emit_simd_bin_inv(Asm::pcmpeqb),
            SimdInstr::I8x16LtS => self.emit_simd_bin_swap(Asm::pcmpgtb),
            SimdInstr::I8x16GtS => self.emit_simd_bin(Asm::pcmpgtb),
            SimdInstr::I8x16LeS => self.emit_simd_bin_inv(Asm::pcmpgtb),
            SimdInstr::I8x16GeS => {
                self.pop_slot128(Xmm::Xmm1);
                self.pop_slot128(Xmm::Xmm0);
                self.asm.pcmpgtb(Xmm::Xmm1, Xmm::Xmm0);
                self.asm.pcmpeqd(Xmm::Xmm2, Xmm::Xmm2);
                self.asm.pxor(Xmm::Xmm1, Xmm::Xmm2);
                self.push_slot128(Xmm::Xmm1);
            }
            SimdInstr::I8x16LeU => {
                self.pop_slot128(Xmm::Xmm1);
                self.pop_slot128(Xmm::Xmm0);
                self.asm.movdqa_xx(Xmm::Xmm2, Xmm::Xmm0);
                self.asm.pminub(Xmm::Xmm2, Xmm::Xmm1);
                self.asm.pcmpeqb(Xmm::Xmm2, Xmm::Xmm0);
                self.push_slot128(Xmm::Xmm2);
            }
            SimdInstr::I8x16GeU => {
                self.pop_slot128(Xmm::Xmm1);
                self.pop_slot128(Xmm::Xmm0);
                self.asm.movdqa_xx(Xmm::Xmm2, Xmm::Xmm0);
                self.asm.pmaxub(Xmm::Xmm2, Xmm::Xmm1);
                self.asm.pcmpeqb(Xmm::Xmm2, Xmm::Xmm0);
                self.push_slot128(Xmm::Xmm2);
            }
            SimdInstr::I8x16LtU => {
                self.pop_slot128(Xmm::Xmm1);
                self.pop_slot128(Xmm::Xmm0);
                self.asm.movdqa_xx(Xmm::Xmm2, Xmm::Xmm0);
                self.asm.pmaxub(Xmm::Xmm2, Xmm::Xmm1);
                self.asm.pcmpeqb(Xmm::Xmm2, Xmm::Xmm0);
                self.asm.pcmpeqd(Xmm::Xmm3, Xmm::Xmm3);
                self.asm.pxor(Xmm::Xmm2, Xmm::Xmm3);
                self.push_slot128(Xmm::Xmm2);
            }
            SimdInstr::I8x16GtU => {
                self.pop_slot128(Xmm::Xmm1);
                self.pop_slot128(Xmm::Xmm0);
                self.asm.movdqa_xx(Xmm::Xmm2, Xmm::Xmm0);
                self.asm.pminub(Xmm::Xmm2, Xmm::Xmm1);
                self.asm.pcmpeqb(Xmm::Xmm2, Xmm::Xmm0);
                self.asm.pcmpeqd(Xmm::Xmm3, Xmm::Xmm3);
                self.asm.pxor(Xmm::Xmm2, Xmm::Xmm3);
                self.push_slot128(Xmm::Xmm2);
            }

            SimdInstr::I16x8Eq => self.emit_simd_bin(Asm::pcmpeqw),
            SimdInstr::I16x8Ne => self.emit_simd_bin_inv(Asm::pcmpeqw),
            SimdInstr::I16x8LtS => self.emit_simd_bin_swap(Asm::pcmpgtw),
            SimdInstr::I16x8GtS => self.emit_simd_bin(Asm::pcmpgtw),
            SimdInstr::I16x8LeS => self.emit_simd_bin_inv(Asm::pcmpgtw),
            SimdInstr::I16x8GeS => {
                self.pop_slot128(Xmm::Xmm1);
                self.pop_slot128(Xmm::Xmm0);
                self.asm.pcmpgtw(Xmm::Xmm1, Xmm::Xmm0);
                self.asm.pcmpeqd(Xmm::Xmm2, Xmm::Xmm2);
                self.asm.pxor(Xmm::Xmm1, Xmm::Xmm2);
                self.push_slot128(Xmm::Xmm1);
            }
            SimdInstr::I16x8LeU => {
                self.pop_slot128(Xmm::Xmm1);
                self.pop_slot128(Xmm::Xmm0);
                self.asm.movdqa_xx(Xmm::Xmm2, Xmm::Xmm0);
                self.asm.pminuw(Xmm::Xmm2, Xmm::Xmm1);
                self.asm.pcmpeqw(Xmm::Xmm2, Xmm::Xmm0);
                self.push_slot128(Xmm::Xmm2);
            }
            SimdInstr::I16x8GeU => {
                self.pop_slot128(Xmm::Xmm1);
                self.pop_slot128(Xmm::Xmm0);
                self.asm.movdqa_xx(Xmm::Xmm2, Xmm::Xmm0);
                self.asm.pmaxuw(Xmm::Xmm2, Xmm::Xmm1);
                self.asm.pcmpeqw(Xmm::Xmm2, Xmm::Xmm0);
                self.push_slot128(Xmm::Xmm2);
            }
            SimdInstr::I16x8LtU => {
                self.pop_slot128(Xmm::Xmm1);
                self.pop_slot128(Xmm::Xmm0);
                self.asm.movdqa_xx(Xmm::Xmm2, Xmm::Xmm0);
                self.asm.pmaxuw(Xmm::Xmm2, Xmm::Xmm1);
                self.asm.pcmpeqw(Xmm::Xmm2, Xmm::Xmm0);
                self.asm.pcmpeqd(Xmm::Xmm3, Xmm::Xmm3);
                self.asm.pxor(Xmm::Xmm2, Xmm::Xmm3);
                self.push_slot128(Xmm::Xmm2);
            }
            SimdInstr::I16x8GtU => {
                self.pop_slot128(Xmm::Xmm1);
                self.pop_slot128(Xmm::Xmm0);
                self.asm.movdqa_xx(Xmm::Xmm2, Xmm::Xmm0);
                self.asm.pminuw(Xmm::Xmm2, Xmm::Xmm1);
                self.asm.pcmpeqw(Xmm::Xmm2, Xmm::Xmm0);
                self.asm.pcmpeqd(Xmm::Xmm3, Xmm::Xmm3);
                self.asm.pxor(Xmm::Xmm2, Xmm::Xmm3);
                self.push_slot128(Xmm::Xmm2);
            }

            SimdInstr::I32x4Eq => self.emit_simd_bin(Asm::pcmpeqd),
            SimdInstr::I32x4Ne => self.emit_simd_bin_inv(Asm::pcmpeqd),
            SimdInstr::I32x4LtS => self.emit_simd_bin_swap(Asm::pcmpgtd),
            SimdInstr::I32x4GtS => self.emit_simd_bin(Asm::pcmpgtd),
            SimdInstr::I32x4LeS => self.emit_simd_bin_inv(Asm::pcmpgtd),
            SimdInstr::I32x4GeS => {
                self.pop_slot128(Xmm::Xmm1);
                self.pop_slot128(Xmm::Xmm0);
                self.asm.pcmpgtd(Xmm::Xmm1, Xmm::Xmm0);
                self.asm.pcmpeqd(Xmm::Xmm2, Xmm::Xmm2);
                self.asm.pxor(Xmm::Xmm1, Xmm::Xmm2);
                self.push_slot128(Xmm::Xmm1);
            }
            SimdInstr::I32x4LeU => {
                self.pop_slot128(Xmm::Xmm1);
                self.pop_slot128(Xmm::Xmm0);
                self.asm.movdqa_xx(Xmm::Xmm2, Xmm::Xmm0);
                self.asm.pminud(Xmm::Xmm2, Xmm::Xmm1);
                self.asm.pcmpeqd(Xmm::Xmm2, Xmm::Xmm0);
                self.push_slot128(Xmm::Xmm2);
            }
            SimdInstr::I32x4GeU => {
                self.pop_slot128(Xmm::Xmm1);
                self.pop_slot128(Xmm::Xmm0);
                self.asm.movdqa_xx(Xmm::Xmm2, Xmm::Xmm0);
                self.asm.pmaxud(Xmm::Xmm2, Xmm::Xmm1);
                self.asm.pcmpeqd(Xmm::Xmm2, Xmm::Xmm0);
                self.push_slot128(Xmm::Xmm2);
            }
            SimdInstr::I32x4LtU => {
                self.pop_slot128(Xmm::Xmm1);
                self.pop_slot128(Xmm::Xmm0);
                self.asm.movdqa_xx(Xmm::Xmm2, Xmm::Xmm0);
                self.asm.pmaxud(Xmm::Xmm2, Xmm::Xmm1);
                self.asm.pcmpeqd(Xmm::Xmm2, Xmm::Xmm0);
                self.asm.pcmpeqd(Xmm::Xmm3, Xmm::Xmm3);
                self.asm.pxor(Xmm::Xmm2, Xmm::Xmm3);
                self.push_slot128(Xmm::Xmm2);
            }
            SimdInstr::I32x4GtU => {
                self.pop_slot128(Xmm::Xmm1);
                self.pop_slot128(Xmm::Xmm0);
                self.asm.movdqa_xx(Xmm::Xmm2, Xmm::Xmm0);
                self.asm.pminud(Xmm::Xmm2, Xmm::Xmm1);
                self.asm.pcmpeqd(Xmm::Xmm2, Xmm::Xmm0);
                self.asm.pcmpeqd(Xmm::Xmm3, Xmm::Xmm3);
                self.asm.pxor(Xmm::Xmm2, Xmm::Xmm3);
                self.push_slot128(Xmm::Xmm2);
            }

            SimdInstr::I64x2Eq => self.emit_simd_bin(Asm::pcmpeqq),
            SimdInstr::I64x2Ne => self.emit_simd_bin_inv(Asm::pcmpeqq),
            SimdInstr::I64x2LtS => self.emit_simd_bin_swap(Asm::pcmpgtq),
            SimdInstr::I64x2GtS => self.emit_simd_bin(Asm::pcmpgtq),
            SimdInstr::I64x2LeS => self.emit_simd_bin_inv(Asm::pcmpgtq),
            SimdInstr::I64x2GeS => {
                self.pop_slot128(Xmm::Xmm1);
                self.pop_slot128(Xmm::Xmm0);
                self.asm.pcmpgtq(Xmm::Xmm1, Xmm::Xmm0);
                self.asm.pcmpeqd(Xmm::Xmm2, Xmm::Xmm2);
                self.asm.pxor(Xmm::Xmm1, Xmm::Xmm2);
                self.push_slot128(Xmm::Xmm1);
            }

            SimdInstr::F32x4Eq => self.emit_simd_bin(|a, d, s| a.cmpps(d, s, 0)),
            SimdInstr::F32x4Ne => self.emit_simd_bin(|a, d, s| a.cmpps(d, s, 4)),
            SimdInstr::F32x4Lt => self.emit_simd_bin(|a, d, s| a.cmpps(d, s, 1)),
            SimdInstr::F32x4Le => self.emit_simd_bin(|a, d, s| a.cmpps(d, s, 2)),
            SimdInstr::F32x4Gt => self.emit_simd_bin_swap(|a, d, s| a.cmpps(d, s, 1)),
            SimdInstr::F32x4Ge => self.emit_simd_bin_swap(|a, d, s| a.cmpps(d, s, 2)),

            SimdInstr::F64x2Eq => self.emit_simd_bin(|a, d, s| a.cmppd(d, s, 0)),
            SimdInstr::F64x2Ne => self.emit_simd_bin(|a, d, s| a.cmppd(d, s, 4)),
            SimdInstr::F64x2Lt => self.emit_simd_bin(|a, d, s| a.cmppd(d, s, 1)),
            SimdInstr::F64x2Le => self.emit_simd_bin(|a, d, s| a.cmppd(d, s, 2)),
            SimdInstr::F64x2Gt => self.emit_simd_bin_swap(|a, d, s| a.cmppd(d, s, 1)),
            SimdInstr::F64x2Ge => self.emit_simd_bin_swap(|a, d, s| a.cmppd(d, s, 2)),

            // ---------------------------------------------------------------
            // i8x16 ops
            // ---------------------------------------------------------------
            SimdInstr::I8x16Abs => self.emit_simd_un(Asm::pabsb),
            SimdInstr::I8x16Neg => {
                self.pop_slot128(Xmm::Xmm1);
                self.asm.pxor(Xmm::Xmm0, Xmm::Xmm0);
                self.asm.psubb(Xmm::Xmm0, Xmm::Xmm1);
                self.push_slot128(Xmm::Xmm0);
            }
            SimdInstr::I8x16Popcnt => self.emit_simd_un_helper(SimdUnOp::I8x16Popcnt),
            SimdInstr::I8x16AllTrue => {
                self.pop_slot128(Xmm::Xmm0);
                self.asm.pxor(Xmm::Xmm1, Xmm::Xmm1);
                self.asm.pcmpeqb(Xmm::Xmm1, Xmm::Xmm0);
                self.asm.ptest(Xmm::Xmm1, Xmm::Xmm1);
                self.asm.setcc(Cc::E, Reg::Rax);
                self.asm.movzx_r8_32(Reg::Rax, Reg::Rax);
                self.push_slot(Reg::Rax);
            }
            SimdInstr::I8x16Bitmask => {
                self.pop_slot128(Xmm::Xmm0);
                self.asm.pmovmskb(Reg::Rax, Xmm::Xmm0);
                self.push_slot(Reg::Rax);
            }
            SimdInstr::I8x16NarrowI16x8S => self.emit_simd_bin(Asm::packsswb),
            SimdInstr::I8x16NarrowI16x8U => self.emit_simd_bin(Asm::packuswb),
            SimdInstr::I8x16Shl => self.emit_simd_shift_helper(SimdShiftOp::I8x16Shl),
            SimdInstr::I8x16ShrS => self.emit_simd_shift_helper(SimdShiftOp::I8x16ShrS),
            SimdInstr::I8x16ShrU => self.emit_simd_shift_helper(SimdShiftOp::I8x16ShrU),
            SimdInstr::I8x16Add => self.emit_simd_bin(Asm::paddb),
            SimdInstr::I8x16AddSatS => self.emit_simd_bin(Asm::paddsb),
            SimdInstr::I8x16AddSatU => self.emit_simd_bin(Asm::paddusb),
            SimdInstr::I8x16Sub => self.emit_simd_bin(Asm::psubb),
            SimdInstr::I8x16SubSatS => self.emit_simd_bin(Asm::psubsb),
            SimdInstr::I8x16SubSatU => self.emit_simd_bin(Asm::psubusb),
            SimdInstr::I8x16MinS => self.emit_simd_bin(Asm::pminsb),
            SimdInstr::I8x16MinU => self.emit_simd_bin(Asm::pminub),
            SimdInstr::I8x16MaxS => self.emit_simd_bin(Asm::pmaxsb),
            SimdInstr::I8x16MaxU => self.emit_simd_bin(Asm::pmaxub),
            SimdInstr::I8x16AvgrU => self.emit_simd_bin(Asm::pavgb),

            // ---------------------------------------------------------------
            // i16x8 ops
            // ---------------------------------------------------------------
            SimdInstr::I16x8ExtAddPairwiseI8x16S => {
                self.pop_slot128(Xmm::Xmm0);
                self.load_v128_const(Xmm::Xmm1, u128::from_le_bytes([1u8; 16]));
                self.asm.pmaddubsw(Xmm::Xmm1, Xmm::Xmm0);
                self.push_slot128(Xmm::Xmm1);
            }
            SimdInstr::I16x8ExtAddPairwiseI8x16U => {
                self.pop_slot128(Xmm::Xmm0);
                self.load_v128_const(Xmm::Xmm1, u128::from_le_bytes([1u8; 16]));
                self.asm.pmaddubsw(Xmm::Xmm0, Xmm::Xmm1);
                self.push_slot128(Xmm::Xmm0);
            }
            SimdInstr::I16x8Abs => self.emit_simd_un(Asm::pabsw),
            SimdInstr::I16x8Neg => {
                self.pop_slot128(Xmm::Xmm1);
                self.asm.pxor(Xmm::Xmm0, Xmm::Xmm0);
                self.asm.psubw(Xmm::Xmm0, Xmm::Xmm1);
                self.push_slot128(Xmm::Xmm0);
            }
            SimdInstr::I16x8Q15MulrSatS => {
                self.pop_slot128(Xmm::Xmm1);
                self.pop_slot128(Xmm::Xmm0);
                self.asm.pmulhrsw(Xmm::Xmm0, Xmm::Xmm1);
                // Clamp the sole wrapping case (-32768 * -32768 -> 0x8000) to 0x7fff via XOR 0xffff.
                self.load_v128_const(Xmm::Xmm2, 0x8000_8000_8000_8000_8000_8000_8000_8000u128);
                self.asm.pcmpeqw(Xmm::Xmm2, Xmm::Xmm0);
                self.asm.pxor(Xmm::Xmm0, Xmm::Xmm2);
                self.push_slot128(Xmm::Xmm0);
            }
            SimdInstr::I16x8RelaxedQ15MulrS => self.emit_simd_bin(Asm::pmulhrsw),
            SimdInstr::I16x8AllTrue => {
                self.pop_slot128(Xmm::Xmm0);
                self.asm.pxor(Xmm::Xmm1, Xmm::Xmm1);
                self.asm.pcmpeqw(Xmm::Xmm1, Xmm::Xmm0);
                self.asm.ptest(Xmm::Xmm1, Xmm::Xmm1);
                self.asm.setcc(Cc::E, Reg::Rax);
                self.asm.movzx_r8_32(Reg::Rax, Reg::Rax);
                self.push_slot(Reg::Rax);
            }
            SimdInstr::I16x8Bitmask => {
                self.pop_slot128(Xmm::Xmm0);
                self.asm.packsswb(Xmm::Xmm0, Xmm::Xmm0);
                self.asm.pmovmskb(Reg::Rax, Xmm::Xmm0);
                self.asm.and_ri32(Reg::Rax, 0xff);
                self.push_slot(Reg::Rax);
            }
            SimdInstr::I16x8NarrowI32x4S => self.emit_simd_bin(Asm::packssdw),
            SimdInstr::I16x8NarrowI32x4U => self.emit_simd_bin(Asm::packusdw),
            SimdInstr::I16x8ExtendLowI8x16S => self.emit_simd_un(Asm::pmovsxbw),
            SimdInstr::I16x8ExtendHighI8x16S => {
                self.pop_slot128(Xmm::Xmm0);
                self.asm.psrldq_i(Xmm::Xmm0, 8);
                self.asm.pmovsxbw(Xmm::Xmm0, Xmm::Xmm0);
                self.push_slot128(Xmm::Xmm0);
            }
            SimdInstr::I16x8ExtendLowI8x16U => self.emit_simd_un(Asm::pmovzxbw),
            SimdInstr::I16x8ExtendHighI8x16U => {
                self.pop_slot128(Xmm::Xmm0);
                self.asm.psrldq_i(Xmm::Xmm0, 8);
                self.asm.pmovzxbw(Xmm::Xmm0, Xmm::Xmm0);
                self.push_slot128(Xmm::Xmm0);
            }
            SimdInstr::I16x8Shl => self.emit_simd_shift_imm_mask(15, Asm::psllw),
            SimdInstr::I16x8ShrS => self.emit_simd_shift_imm_mask(15, Asm::psraw),
            SimdInstr::I16x8ShrU => self.emit_simd_shift_imm_mask(15, Asm::psrlw),
            SimdInstr::I16x8Add => self.emit_simd_bin(Asm::paddw),
            SimdInstr::I16x8AddSatS => self.emit_simd_bin(Asm::paddsw),
            SimdInstr::I16x8AddSatU => self.emit_simd_bin(Asm::paddusw),
            SimdInstr::I16x8Sub => self.emit_simd_bin(Asm::psubw),
            SimdInstr::I16x8SubSatS => self.emit_simd_bin(Asm::psubsw),
            SimdInstr::I16x8SubSatU => self.emit_simd_bin(Asm::psubusw),
            SimdInstr::I16x8Mul => self.emit_simd_bin(Asm::pmullw),
            SimdInstr::I16x8MinS => self.emit_simd_bin(Asm::pminsw),
            SimdInstr::I16x8MinU => self.emit_simd_bin(Asm::pminuw),
            SimdInstr::I16x8MaxS => self.emit_simd_bin(Asm::pmaxsw),
            SimdInstr::I16x8MaxU => self.emit_simd_bin(Asm::pmaxuw),
            SimdInstr::I16x8AvgrU => self.emit_simd_bin(Asm::pavgw),
            SimdInstr::I16x8ExtMulLowI8x16S => {
                self.pop_slot128(Xmm::Xmm1);
                self.pop_slot128(Xmm::Xmm0);
                self.asm.pmovsxbw(Xmm::Xmm0, Xmm::Xmm0);
                self.asm.pmovsxbw(Xmm::Xmm1, Xmm::Xmm1);
                self.asm.pmullw(Xmm::Xmm0, Xmm::Xmm1);
                self.push_slot128(Xmm::Xmm0);
            }
            SimdInstr::I16x8ExtMulHighI8x16S => {
                self.pop_slot128(Xmm::Xmm1);
                self.pop_slot128(Xmm::Xmm0);
                self.asm.psrldq_i(Xmm::Xmm0, 8);
                self.asm.psrldq_i(Xmm::Xmm1, 8);
                self.asm.pmovsxbw(Xmm::Xmm0, Xmm::Xmm0);
                self.asm.pmovsxbw(Xmm::Xmm1, Xmm::Xmm1);
                self.asm.pmullw(Xmm::Xmm0, Xmm::Xmm1);
                self.push_slot128(Xmm::Xmm0);
            }
            SimdInstr::I16x8ExtMulLowI8x16U => {
                self.pop_slot128(Xmm::Xmm1);
                self.pop_slot128(Xmm::Xmm0);
                self.asm.pmovzxbw(Xmm::Xmm0, Xmm::Xmm0);
                self.asm.pmovzxbw(Xmm::Xmm1, Xmm::Xmm1);
                self.asm.pmullw(Xmm::Xmm0, Xmm::Xmm1);
                self.push_slot128(Xmm::Xmm0);
            }
            SimdInstr::I16x8ExtMulHighI8x16U => {
                self.pop_slot128(Xmm::Xmm1);
                self.pop_slot128(Xmm::Xmm0);
                self.asm.psrldq_i(Xmm::Xmm0, 8);
                self.asm.psrldq_i(Xmm::Xmm1, 8);
                self.asm.pmovzxbw(Xmm::Xmm0, Xmm::Xmm0);
                self.asm.pmovzxbw(Xmm::Xmm1, Xmm::Xmm1);
                self.asm.pmullw(Xmm::Xmm0, Xmm::Xmm1);
                self.push_slot128(Xmm::Xmm0);
            }

            // ---------------------------------------------------------------
            // i32x4 ops
            // ---------------------------------------------------------------
            SimdInstr::I32x4ExtAddPairwiseI16x8S => {
                self.pop_slot128(Xmm::Xmm0);
                self.load_v128_const(Xmm::Xmm1, 0x0001_0001_0001_0001_0001_0001_0001_0001u128);
                self.asm.pmaddwd(Xmm::Xmm0, Xmm::Xmm1);
                self.push_slot128(Xmm::Xmm0);
            }
            SimdInstr::I32x4ExtAddPairwiseI16x8U => {
                self.pop_slot128(Xmm::Xmm0);
                self.asm.movdqa_xx(Xmm::Xmm1, Xmm::Xmm0);
                self.asm.psrld_i(Xmm::Xmm1, 16);
                self.asm.pslld_i(Xmm::Xmm0, 16);
                self.asm.psrld_i(Xmm::Xmm0, 16);
                self.asm.paddd(Xmm::Xmm0, Xmm::Xmm1);
                self.push_slot128(Xmm::Xmm0);
            }
            SimdInstr::I32x4Abs => self.emit_simd_un(Asm::pabsd),
            SimdInstr::I32x4Neg => {
                self.pop_slot128(Xmm::Xmm1);
                self.asm.pxor(Xmm::Xmm0, Xmm::Xmm0);
                self.asm.psubd(Xmm::Xmm0, Xmm::Xmm1);
                self.push_slot128(Xmm::Xmm0);
            }
            SimdInstr::I32x4AllTrue => {
                self.pop_slot128(Xmm::Xmm0);
                self.asm.pxor(Xmm::Xmm1, Xmm::Xmm1);
                self.asm.pcmpeqd(Xmm::Xmm1, Xmm::Xmm0);
                self.asm.ptest(Xmm::Xmm1, Xmm::Xmm1);
                self.asm.setcc(Cc::E, Reg::Rax);
                self.asm.movzx_r8_32(Reg::Rax, Reg::Rax);
                self.push_slot(Reg::Rax);
            }
            SimdInstr::I32x4Bitmask => {
                self.pop_slot128(Xmm::Xmm0);
                self.asm.movmskps(Reg::Rax, Xmm::Xmm0);
                self.push_slot(Reg::Rax);
            }
            SimdInstr::I32x4ExtendLowI16x8S => self.emit_simd_un(Asm::pmovsxwd),
            SimdInstr::I32x4ExtendHighI16x8S => {
                self.pop_slot128(Xmm::Xmm0);
                self.asm.psrldq_i(Xmm::Xmm0, 8);
                self.asm.pmovsxwd(Xmm::Xmm0, Xmm::Xmm0);
                self.push_slot128(Xmm::Xmm0);
            }
            SimdInstr::I32x4ExtendLowI16x8U => self.emit_simd_un(Asm::pmovzxwd),
            SimdInstr::I32x4ExtendHighI16x8U => {
                self.pop_slot128(Xmm::Xmm0);
                self.asm.psrldq_i(Xmm::Xmm0, 8);
                self.asm.pmovzxwd(Xmm::Xmm0, Xmm::Xmm0);
                self.push_slot128(Xmm::Xmm0);
            }
            SimdInstr::I32x4Shl => self.emit_simd_shift_imm_mask(31, Asm::pslld),
            SimdInstr::I32x4ShrS => self.emit_simd_shift_imm_mask(31, Asm::psrad),
            SimdInstr::I32x4ShrU => self.emit_simd_shift_imm_mask(31, Asm::psrld),
            SimdInstr::I32x4Add => self.emit_simd_bin(Asm::paddd),
            SimdInstr::I32x4Sub => self.emit_simd_bin(Asm::psubd),
            SimdInstr::I32x4Mul => self.emit_simd_bin(Asm::pmulld),
            SimdInstr::I32x4MinS => self.emit_simd_bin(Asm::pminsd),
            SimdInstr::I32x4MinU => self.emit_simd_bin(Asm::pminud),
            SimdInstr::I32x4MaxS => self.emit_simd_bin(Asm::pmaxsd),
            SimdInstr::I32x4MaxU => self.emit_simd_bin(Asm::pmaxud),
            SimdInstr::I32x4DotI16x8S => self.emit_simd_bin(Asm::pmaddwd),
            SimdInstr::I32x4ExtMulLowI16x8S => {
                self.pop_slot128(Xmm::Xmm1);
                self.pop_slot128(Xmm::Xmm0);
                self.asm.pmovsxwd(Xmm::Xmm0, Xmm::Xmm0);
                self.asm.pmovsxwd(Xmm::Xmm1, Xmm::Xmm1);
                self.asm.pmulld(Xmm::Xmm0, Xmm::Xmm1);
                self.push_slot128(Xmm::Xmm0);
            }
            SimdInstr::I32x4ExtMulHighI16x8S => {
                self.pop_slot128(Xmm::Xmm1);
                self.pop_slot128(Xmm::Xmm0);
                self.asm.psrldq_i(Xmm::Xmm0, 8);
                self.asm.psrldq_i(Xmm::Xmm1, 8);
                self.asm.pmovsxwd(Xmm::Xmm0, Xmm::Xmm0);
                self.asm.pmovsxwd(Xmm::Xmm1, Xmm::Xmm1);
                self.asm.pmulld(Xmm::Xmm0, Xmm::Xmm1);
                self.push_slot128(Xmm::Xmm0);
            }
            SimdInstr::I32x4ExtMulLowI16x8U => {
                self.pop_slot128(Xmm::Xmm1);
                self.pop_slot128(Xmm::Xmm0);
                self.asm.pmovzxwd(Xmm::Xmm0, Xmm::Xmm0);
                self.asm.pmovzxwd(Xmm::Xmm1, Xmm::Xmm1);
                self.asm.pmulld(Xmm::Xmm0, Xmm::Xmm1);
                self.push_slot128(Xmm::Xmm0);
            }
            SimdInstr::I32x4ExtMulHighI16x8U => {
                self.pop_slot128(Xmm::Xmm1);
                self.pop_slot128(Xmm::Xmm0);
                self.asm.psrldq_i(Xmm::Xmm0, 8);
                self.asm.psrldq_i(Xmm::Xmm1, 8);
                self.asm.pmovzxwd(Xmm::Xmm0, Xmm::Xmm0);
                self.asm.pmovzxwd(Xmm::Xmm1, Xmm::Xmm1);
                self.asm.pmulld(Xmm::Xmm0, Xmm::Xmm1);
                self.push_slot128(Xmm::Xmm0);
            }

            // ---------------------------------------------------------------
            // i64x2 ops
            // ---------------------------------------------------------------
            SimdInstr::I64x2Abs => {
                self.pop_slot128(Xmm::Xmm0);
                self.asm.pxor(Xmm::Xmm1, Xmm::Xmm1);
                self.asm.pcmpgtq(Xmm::Xmm1, Xmm::Xmm0);
                self.asm.pxor(Xmm::Xmm0, Xmm::Xmm1);
                self.asm.psubq(Xmm::Xmm0, Xmm::Xmm1);
                self.push_slot128(Xmm::Xmm0);
            }
            SimdInstr::I64x2Neg => {
                self.pop_slot128(Xmm::Xmm1);
                self.asm.pxor(Xmm::Xmm0, Xmm::Xmm0);
                self.asm.psubq(Xmm::Xmm0, Xmm::Xmm1);
                self.push_slot128(Xmm::Xmm0);
            }
            SimdInstr::I64x2AllTrue => {
                self.pop_slot128(Xmm::Xmm0);
                self.asm.pxor(Xmm::Xmm1, Xmm::Xmm1);
                self.asm.pcmpeqq(Xmm::Xmm1, Xmm::Xmm0);
                self.asm.ptest(Xmm::Xmm1, Xmm::Xmm1);
                self.asm.setcc(Cc::E, Reg::Rax);
                self.asm.movzx_r8_32(Reg::Rax, Reg::Rax);
                self.push_slot(Reg::Rax);
            }
            SimdInstr::I64x2Bitmask => {
                self.pop_slot128(Xmm::Xmm0);
                self.asm.movmskpd(Reg::Rax, Xmm::Xmm0);
                self.push_slot(Reg::Rax);
            }
            SimdInstr::I64x2ExtendLowI32x4S => self.emit_simd_un(Asm::pmovsxdq),
            SimdInstr::I64x2ExtendHighI32x4S => {
                self.pop_slot128(Xmm::Xmm0);
                self.asm.psrldq_i(Xmm::Xmm0, 8);
                self.asm.pmovsxdq(Xmm::Xmm0, Xmm::Xmm0);
                self.push_slot128(Xmm::Xmm0);
            }
            SimdInstr::I64x2ExtendLowI32x4U => self.emit_simd_un(Asm::pmovzxdq),
            SimdInstr::I64x2ExtendHighI32x4U => {
                self.pop_slot128(Xmm::Xmm0);
                self.asm.psrldq_i(Xmm::Xmm0, 8);
                self.asm.pmovzxdq(Xmm::Xmm0, Xmm::Xmm0);
                self.push_slot128(Xmm::Xmm0);
            }
            SimdInstr::I64x2Shl => self.emit_simd_shift_imm_mask(63, Asm::psllq),
            SimdInstr::I64x2ShrS => self.emit_simd_shift_helper(SimdShiftOp::I64x2ShrS),
            SimdInstr::I64x2ShrU => self.emit_simd_shift_imm_mask(63, Asm::psrlq),
            SimdInstr::I64x2Add => self.emit_simd_bin(Asm::paddq),
            SimdInstr::I64x2Sub => self.emit_simd_bin(Asm::psubq),
            SimdInstr::I64x2Mul => {
                self.pop_slot128(Xmm::Xmm1); // b
                self.pop_slot128(Xmm::Xmm0); // a
                self.asm.movdqa_xx(Xmm::Xmm2, Xmm::Xmm0);
                self.asm.psrlq_i(Xmm::Xmm2, 32); // hi(a)
                self.asm.movdqa_xx(Xmm::Xmm3, Xmm::Xmm1);
                self.asm.psrlq_i(Xmm::Xmm3, 32); // hi(b)
                self.asm.pmuludq(Xmm::Xmm2, Xmm::Xmm1); // hi(a) * lo(b)
                self.asm.pmuludq(Xmm::Xmm3, Xmm::Xmm0); // hi(b) * lo(a)
                self.asm.paddq(Xmm::Xmm2, Xmm::Xmm3);
                self.asm.psllq_i(Xmm::Xmm2, 32);
                self.asm.pmuludq(Xmm::Xmm0, Xmm::Xmm1); // lo(a) * lo(b)
                self.asm.paddq(Xmm::Xmm0, Xmm::Xmm2);
                self.push_slot128(Xmm::Xmm0);
            }
            SimdInstr::I64x2ExtMulLowI32x4S => {
                self.pop_slot128(Xmm::Xmm1);
                self.pop_slot128(Xmm::Xmm0);
                self.asm.pshufd(Xmm::Xmm0, Xmm::Xmm0, 0x50);
                self.asm.pshufd(Xmm::Xmm1, Xmm::Xmm1, 0x50);
                self.asm.pmuldq(Xmm::Xmm0, Xmm::Xmm1);
                self.push_slot128(Xmm::Xmm0);
            }
            SimdInstr::I64x2ExtMulHighI32x4S => {
                self.pop_slot128(Xmm::Xmm1);
                self.pop_slot128(Xmm::Xmm0);
                self.asm.pshufd(Xmm::Xmm0, Xmm::Xmm0, 0xfa);
                self.asm.pshufd(Xmm::Xmm1, Xmm::Xmm1, 0xfa);
                self.asm.pmuldq(Xmm::Xmm0, Xmm::Xmm1);
                self.push_slot128(Xmm::Xmm0);
            }
            SimdInstr::I64x2ExtMulLowI32x4U => {
                self.pop_slot128(Xmm::Xmm1);
                self.pop_slot128(Xmm::Xmm0);
                self.asm.pshufd(Xmm::Xmm0, Xmm::Xmm0, 0x50);
                self.asm.pshufd(Xmm::Xmm1, Xmm::Xmm1, 0x50);
                self.asm.pmuludq(Xmm::Xmm0, Xmm::Xmm1);
                self.push_slot128(Xmm::Xmm0);
            }
            SimdInstr::I64x2ExtMulHighI32x4U => {
                self.pop_slot128(Xmm::Xmm1);
                self.pop_slot128(Xmm::Xmm0);
                self.asm.pshufd(Xmm::Xmm0, Xmm::Xmm0, 0xfa);
                self.asm.pshufd(Xmm::Xmm1, Xmm::Xmm1, 0xfa);
                self.asm.pmuludq(Xmm::Xmm0, Xmm::Xmm1);
                self.push_slot128(Xmm::Xmm0);
            }

            // ---------------------------------------------------------------
            // f32x4 & f64x2 ops
            // ---------------------------------------------------------------
            SimdInstr::F32x4Ceil => self.emit_simd_un(|a, d, s| a.roundps(d, s, RoundMode::Ceil)),
            SimdInstr::F32x4Floor => self.emit_simd_un(|a, d, s| a.roundps(d, s, RoundMode::Floor)),
            SimdInstr::F32x4Trunc => self.emit_simd_un(|a, d, s| a.roundps(d, s, RoundMode::Trunc)),
            SimdInstr::F32x4Nearest => {
                self.emit_simd_un(|a, d, s| a.roundps(d, s, RoundMode::NearestEven));
            }
            SimdInstr::F32x4Abs => {
                self.pop_slot128(Xmm::Xmm0);
                self.load_v128_const(Xmm::Xmm1, 0x7fff_ffff_7fff_ffff_7fff_ffff_7fff_ffffu128);
                self.asm.pand(Xmm::Xmm0, Xmm::Xmm1);
                self.push_slot128(Xmm::Xmm0);
            }
            SimdInstr::F32x4Neg => {
                self.pop_slot128(Xmm::Xmm0);
                self.load_v128_const(Xmm::Xmm1, 0x8000_0000_8000_0000_8000_0000_8000_0000u128);
                self.asm.pxor(Xmm::Xmm0, Xmm::Xmm1);
                self.push_slot128(Xmm::Xmm0);
            }
            SimdInstr::F32x4Sqrt => self.emit_simd_un(Asm::sqrtps),
            SimdInstr::F32x4Add => self.emit_simd_bin(Asm::addps),
            SimdInstr::F32x4Sub => self.emit_simd_bin(Asm::subps),
            SimdInstr::F32x4Mul => self.emit_simd_bin(Asm::mulps),
            SimdInstr::F32x4Div => self.emit_simd_bin(Asm::divps),
            SimdInstr::F32x4Min => self.emit_simd_bin_helper(SimdBinOp::F32x4Min),
            SimdInstr::F32x4Max => self.emit_simd_bin_helper(SimdBinOp::F32x4Max),
            SimdInstr::F32x4PMin | SimdInstr::F32x4RelaxedMin => {
                self.emit_simd_bin_swap(Asm::minps)
            }
            SimdInstr::F32x4PMax | SimdInstr::F32x4RelaxedMax => {
                self.emit_simd_bin_swap(Asm::maxps)
            }

            SimdInstr::F64x2Ceil => self.emit_simd_un(|a, d, s| a.roundpd(d, s, RoundMode::Ceil)),
            SimdInstr::F64x2Floor => self.emit_simd_un(|a, d, s| a.roundpd(d, s, RoundMode::Floor)),
            SimdInstr::F64x2Trunc => self.emit_simd_un(|a, d, s| a.roundpd(d, s, RoundMode::Trunc)),
            SimdInstr::F64x2Nearest => {
                self.emit_simd_un(|a, d, s| a.roundpd(d, s, RoundMode::NearestEven));
            }
            SimdInstr::F64x2Abs => {
                self.pop_slot128(Xmm::Xmm0);
                self.load_v128_const(Xmm::Xmm1, 0x7fff_ffff_ffff_ffff_7fff_ffff_ffff_ffffu128);
                self.asm.pand(Xmm::Xmm0, Xmm::Xmm1);
                self.push_slot128(Xmm::Xmm0);
            }
            SimdInstr::F64x2Neg => {
                self.pop_slot128(Xmm::Xmm0);
                self.load_v128_const(Xmm::Xmm1, 0x8000_0000_0000_0000_8000_0000_0000_0000u128);
                self.asm.pxor(Xmm::Xmm0, Xmm::Xmm1);
                self.push_slot128(Xmm::Xmm0);
            }
            SimdInstr::F64x2Sqrt => self.emit_simd_un(Asm::sqrtpd),
            SimdInstr::F64x2Add => self.emit_simd_bin(Asm::addpd),
            SimdInstr::F64x2Sub => self.emit_simd_bin(Asm::subpd),
            SimdInstr::F64x2Mul => self.emit_simd_bin(Asm::mulpd),
            SimdInstr::F64x2Div => self.emit_simd_bin(Asm::divpd),
            SimdInstr::F64x2Min => self.emit_simd_bin_helper(SimdBinOp::F64x2Min),
            SimdInstr::F64x2Max => self.emit_simd_bin_helper(SimdBinOp::F64x2Max),
            SimdInstr::F64x2PMin | SimdInstr::F64x2RelaxedMin => {
                self.emit_simd_bin_swap(Asm::minpd)
            }
            SimdInstr::F64x2PMax | SimdInstr::F64x2RelaxedMax => {
                self.emit_simd_bin_swap(Asm::maxpd)
            }

            // ---------------------------------------------------------------
            // Conversions & Relaxed SIMD FMA / Dot
            // ---------------------------------------------------------------
            SimdInstr::I32x4TruncSatF32x4S | SimdInstr::I32x4RelaxedTruncF32x4S => {
                self.emit_simd_un_helper(SimdUnOp::I32x4TruncSatF32x4S);
            }
            SimdInstr::I32x4TruncSatF32x4U | SimdInstr::I32x4RelaxedTruncF32x4U => {
                self.emit_simd_un_helper(SimdUnOp::I32x4TruncSatF32x4U);
            }
            SimdInstr::I32x4TruncSatF64x2SZero | SimdInstr::I32x4RelaxedTruncF64x2SZero => {
                self.emit_simd_un_helper(SimdUnOp::I32x4TruncSatF64x2SZero);
            }
            SimdInstr::I32x4TruncSatF64x2UZero | SimdInstr::I32x4RelaxedTruncF64x2UZero => {
                self.emit_simd_un_helper(SimdUnOp::I32x4TruncSatF64x2UZero);
            }
            SimdInstr::F32x4ConvertI32x4S => self.emit_simd_un(Asm::cvtdq2ps),
            SimdInstr::F32x4ConvertI32x4U => self.emit_simd_un_helper(SimdUnOp::F32x4ConvertI32x4U),
            SimdInstr::F64x2ConvertLowI32x4S => self.emit_simd_un(Asm::cvtdq2pd),
            SimdInstr::F64x2ConvertLowI32x4U => {
                self.emit_simd_un_helper(SimdUnOp::F64x2ConvertLowI32x4U);
            }
            SimdInstr::F32x4DemoteF64x2Zero => self.emit_simd_un(Asm::cvtpd2ps),
            SimdInstr::F64x2PromoteLowF32x4 => self.emit_simd_un(Asm::cvtps2pd),

            // Native x86-64-v3 FMA3 relaxed madd / nmadd (`a * b + c` / `-(a * b) + c`)
            SimdInstr::F32x4RelaxedMadd => {
                self.pop_slot128(Xmm::Xmm2); // c
                self.pop_slot128(Xmm::Xmm1); // b
                self.pop_slot128(Xmm::Xmm0); // a
                self.asm.vfmadd231ps(Xmm::Xmm2, Xmm::Xmm0, Xmm::Xmm1);
                self.push_slot128(Xmm::Xmm2);
            }
            SimdInstr::F32x4RelaxedNmadd => {
                self.pop_slot128(Xmm::Xmm2); // c
                self.pop_slot128(Xmm::Xmm1); // b
                self.pop_slot128(Xmm::Xmm0); // a
                self.asm.vfnmadd231ps(Xmm::Xmm2, Xmm::Xmm0, Xmm::Xmm1);
                self.push_slot128(Xmm::Xmm2);
            }
            SimdInstr::F64x2RelaxedMadd => {
                self.pop_slot128(Xmm::Xmm2); // c
                self.pop_slot128(Xmm::Xmm1); // b
                self.pop_slot128(Xmm::Xmm0); // a
                self.asm.vfmadd231pd(Xmm::Xmm2, Xmm::Xmm0, Xmm::Xmm1);
                self.push_slot128(Xmm::Xmm2);
            }
            SimdInstr::F64x2RelaxedNmadd => {
                self.pop_slot128(Xmm::Xmm2); // c
                self.pop_slot128(Xmm::Xmm1); // b
                self.pop_slot128(Xmm::Xmm0); // a
                self.asm.vfnmadd231pd(Xmm::Xmm2, Xmm::Xmm0, Xmm::Xmm1);
                self.push_slot128(Xmm::Xmm2);
            }

            // Native x86 SSSE3 relaxed dot products (`pmaddubsw` takes unsigned in dst = b, signed in src = a)
            SimdInstr::I16x8RelaxedDotI8x16I7x16S => self.emit_simd_bin_swap(Asm::pmaddubsw),
            SimdInstr::I32x4RelaxedDotI8x16I7x16AddS => {
                self.pop_slot128(Xmm::Xmm2); // c (i32x4 accumulator)
                self.pop_slot128(Xmm::Xmm1); // b (i7x16)
                self.pop_slot128(Xmm::Xmm0); // a (i8x16)
                self.asm.pmaddubsw(Xmm::Xmm1, Xmm::Xmm0);
                self.load_v128_const(Xmm::Xmm3, 0x0001_0001_0001_0001_0001_0001_0001_0001u128);
                self.asm.pmaddwd(Xmm::Xmm1, Xmm::Xmm3);
                self.asm.paddd(Xmm::Xmm1, Xmm::Xmm2);
                self.push_slot128(Xmm::Xmm1);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::binary::{
        DataMode, DataSegment, ElemItems, ElemMode, ElemSegment, Export, ExportKind, FuncBody,
        GlobalDef, GlobalType, Import, ImportDesc, Limits, MemType, Module, RefType, TableType,
    };
    use crate::runtime::{Imports, Instance, InstanceConfig, LinkError, Val};
    use crate::trap::Trap;
    use crate::validate::validate_module;

    fn run_module(module: Module, imports: &Imports, cfg: InstanceConfig) -> Box<Instance> {
        let vm = validate_module(module).expect("valid module");
        let compiled = CompiledModule::compile(vm).expect("compile module");
        Instance::instantiate(compiled, imports, cfg).expect("instantiate module")
    }

    #[test]
    fn jit_execute_minimal_add_binary() {
        let wasm: &[u8] = &[
            0x00, 0x61, 0x73, 0x6d, 0x01, 0x00, 0x00, 0x00, // header
            0x01, 0x07, 0x01, 0x60, 0x02, 0x7f, 0x7f, 0x01, 0x7f, // type
            0x03, 0x02, 0x01, 0x00, // func
            0x07, 0x07, 0x01, 0x03, b'a', b'd', b'd', 0x00, 0x00, // export
            0x0a, 0x09, 0x01, 0x07, 0x00, 0x20, 0x00, 0x20, 0x01, 0x6a, 0x0b, // code
        ];
        let compiled = CompiledModule::from_bytes(wasm).unwrap();
        let mut inst =
            Instance::instantiate(compiled, &Imports::new(), InstanceConfig::default()).unwrap();
        let out = inst.call("add", &[Val::I32(17), Val::I32(25)]).unwrap();
        assert_eq!(out, vec![Val::I32(42)]);
    }

    #[test]
    fn jit_guard_page_memory_and_oob_sigsegv_trap() {
        let mut m = Module::default();
        m.types.push(crate::binary::SubType::func(FuncType {
            params: vec![ValType::I32],
            results: vec![ValType::I32],
        }));
        m.memories.push(MemType {
            limits: Limits {
                is_64: false,
                min: 1,
                max: Some(2),
            },
        });
        m.functions.push(0);
        m.exports.push(Export {
            name: "load".to_owned(),
            kind: ExportKind::Func,
            index: 0,
        });
        m.data.push(DataSegment {
            mode: DataMode::Active {
                mem_idx: 0,
                offset: vec![Instr::I32Const(16), Instr::End],
            },
            data: 0x1234_5678u32.to_le_bytes().to_vec(),
        });
        m.codes.push(FuncBody {
            locals: vec![],
            body: vec![
                Instr::LocalGet(0),
                Instr::I32Load(MemArg {
                    align: 2,
                    offset: 0,
                    mem_idx: 0,
                }),
                Instr::End,
            ],
        });

        let mut inst = run_module(m, &Imports::new(), InstanceConfig::default());
        assert_eq!(
            inst.call("load", &[Val::I32(16)]).unwrap(),
            vec![Val::I32(0x1234_5678)]
        );
        // Out-of-bounds into PROT_NONE guard slab must trap cleanly via SIGSEGV!
        assert_eq!(
            inst.call("load", &[Val::I32(65_536)]),
            Err(LinkError::Trap(Trap::MemoryOutOfBounds))
        );
        // Instance remains usable after recovering from SIGSEGV trap.
        assert_eq!(
            inst.call("load", &[Val::I32(16)]).unwrap(),
            vec![Val::I32(0x1234_5678)]
        );
    }

    #[test]
    fn jit_div_rem_edge_cases_and_bitops() {
        let mut m = Module::default();
        let bin32 = FuncType {
            params: vec![ValType::I32, ValType::I32],
            results: vec![ValType::I32],
        };
        let un32 = FuncType {
            params: vec![ValType::I32],
            results: vec![ValType::I32],
        };
        m.types
            .extend([bin32, un32].into_iter().map(crate::binary::SubType::func));
        m.functions.extend([0, 0, 1, 1, 1]);
        for (i, name) in ["div_s", "rem_s", "clz", "ctz", "popcnt"]
            .into_iter()
            .enumerate()
        {
            m.exports.push(Export {
                name: name.to_owned(),
                kind: ExportKind::Func,
                index: i as u32,
            });
        }
        m.codes.push(FuncBody {
            locals: vec![],
            body: vec![
                Instr::LocalGet(0),
                Instr::LocalGet(1),
                Instr::I32DivS,
                Instr::End,
            ],
        });
        m.codes.push(FuncBody {
            locals: vec![],
            body: vec![
                Instr::LocalGet(0),
                Instr::LocalGet(1),
                Instr::I32RemS,
                Instr::End,
            ],
        });
        m.codes.push(FuncBody {
            locals: vec![],
            body: vec![Instr::LocalGet(0), Instr::I32Clz, Instr::End],
        });
        m.codes.push(FuncBody {
            locals: vec![],
            body: vec![Instr::LocalGet(0), Instr::I32Ctz, Instr::End],
        });
        m.codes.push(FuncBody {
            locals: vec![],
            body: vec![Instr::LocalGet(0), Instr::I32Popcnt, Instr::End],
        });

        let mut inst = run_module(m, &Imports::new(), InstanceConfig::default());
        assert_eq!(
            inst.call("div_s", &[Val::I32(-20), Val::I32(3)]).unwrap(),
            vec![Val::I32(-6)]
        );
        assert_eq!(
            inst.call("div_s", &[Val::I32(10), Val::I32(0)]),
            Err(LinkError::Trap(Trap::IntegerDivideByZero))
        );
        assert_eq!(
            inst.call("div_s", &[Val::I32(i32::MIN), Val::I32(-1)]),
            Err(LinkError::Trap(Trap::IntegerOverflow))
        );
        // Signed MIN % -1 must return 0 without trapping!
        assert_eq!(
            inst.call("rem_s", &[Val::I32(i32::MIN), Val::I32(-1)])
                .unwrap(),
            vec![Val::I32(0)]
        );
        assert_eq!(
            inst.call("clz", &[Val::I32(0)]).unwrap(),
            vec![Val::I32(32)]
        );
        assert_eq!(
            inst.call("ctz", &[Val::I32(0)]).unwrap(),
            vec![Val::I32(32)]
        );
        assert_eq!(
            inst.call("popcnt", &[Val::I32(0b1011_0100)]).unwrap(),
            vec![Val::I32(4)]
        );
    }

    #[test]
    fn jit_floating_point_nan_and_rounding_semantics() {
        let mut m = Module::default();
        let bin64 = FuncType {
            params: vec![ValType::F64, ValType::F64],
            results: vec![ValType::F64],
        };
        let cmp64 = FuncType {
            params: vec![ValType::F64, ValType::F64],
            results: vec![ValType::I32],
        };
        let un64 = FuncType {
            params: vec![ValType::F64],
            results: vec![ValType::F64],
        };
        m.types.extend(
            [bin64, cmp64, un64]
                .into_iter()
                .map(crate::binary::SubType::func),
        );
        m.functions.extend([0, 0, 1, 1, 2]);
        for (i, name) in ["min", "max", "lt", "ne", "nearest"]
            .into_iter()
            .enumerate()
        {
            m.exports.push(Export {
                name: name.to_owned(),
                kind: ExportKind::Func,
                index: i as u32,
            });
        }
        m.codes.push(FuncBody {
            locals: vec![],
            body: vec![
                Instr::LocalGet(0),
                Instr::LocalGet(1),
                Instr::F64Min,
                Instr::End,
            ],
        });
        m.codes.push(FuncBody {
            locals: vec![],
            body: vec![
                Instr::LocalGet(0),
                Instr::LocalGet(1),
                Instr::F64Max,
                Instr::End,
            ],
        });
        m.codes.push(FuncBody {
            locals: vec![],
            body: vec![
                Instr::LocalGet(0),
                Instr::LocalGet(1),
                Instr::F64Lt,
                Instr::End,
            ],
        });
        m.codes.push(FuncBody {
            locals: vec![],
            body: vec![
                Instr::LocalGet(0),
                Instr::LocalGet(1),
                Instr::F64Ne,
                Instr::End,
            ],
        });
        m.codes.push(FuncBody {
            locals: vec![],
            body: vec![Instr::LocalGet(0), Instr::F64Nearest, Instr::End],
        });

        let mut inst = run_module(m, &Imports::new(), InstanceConfig::default());
        let min_zero = inst.call("min", &[Val::F64(0.0), Val::F64(-0.0)]).unwrap()[0]
            .as_f64()
            .unwrap();
        assert!(min_zero == 0.0 && min_zero.is_sign_negative());
        let max_zero = inst.call("max", &[Val::F64(-0.0), Val::F64(0.0)]).unwrap()[0]
            .as_f64()
            .unwrap();
        assert!(max_zero == 0.0 && max_zero.is_sign_positive());
        assert_eq!(
            inst.call("lt", &[Val::F64(f64::NAN), Val::F64(1.0)])
                .unwrap(),
            vec![Val::I32(0)]
        );
        assert_eq!(
            inst.call("ne", &[Val::F64(f64::NAN), Val::F64(f64::NAN)])
                .unwrap(),
            vec![Val::I32(1)]
        );
        // Banker's rounding (round-to-even).
        assert_eq!(
            inst.call("nearest", &[Val::F64(2.5)]).unwrap(),
            vec![Val::F64(2.0)]
        );
        assert_eq!(
            inst.call("nearest", &[Val::F64(3.5)]).unwrap(),
            vec![Val::F64(4.0)]
        );
    }

    #[test]
    fn jit_br_table_multi_value_tail_call_and_indirect_call() {
        let mut m = Module::default();
        // type 0: (i32, i32) -> i32 (tail-recursive sum_to(n, acc))
        m.types.push(crate::binary::SubType::func(FuncType {
            params: vec![ValType::I32, ValType::I32],
            results: vec![ValType::I32],
        }));
        // type 1: (i32) -> (i32, i32) (multi-value return via br_table)
        m.types.push(crate::binary::SubType::func(FuncType {
            params: vec![ValType::I32],
            results: vec![ValType::I32, ValType::I32],
        }));
        m.tables.push(
            TableType {
                elem_type: RefType::FUNCREF,
                limits: Limits {
                    is_64: false,
                    min: 2,
                    max: Some(4),
                },
            }
            .into(),
        );
        m.elements.push(ElemSegment {
            elem_type: RefType::FUNCREF,
            mode: ElemMode::Active {
                table_idx: 0,
                offset: vec![Instr::I32Const(0), Instr::End],
            },
            items: ElemItems::FuncIndices(vec![0, 1]),
        });
        m.functions.extend([0, 1, 0]);
        m.exports.push(Export {
            name: "sum_tail".to_owned(),
            kind: ExportKind::Func,
            index: 0,
        });
        m.exports.push(Export {
            name: "dispatch".to_owned(),
            kind: ExportKind::Func,
            index: 1,
        });
        m.exports.push(Export {
            name: "call_ind".to_owned(),
            kind: ExportKind::Func,
            index: 2,
        });

        // func 0: if n == 0 return acc else return_call 0 (n - 1, acc + n)
        m.codes.push(FuncBody {
            locals: vec![],
            body: vec![
                Instr::LocalGet(0),
                Instr::I32Eqz,
                Instr::If(BlockType::Val(ValType::I32)),
                Instr::LocalGet(1),
                Instr::Else,
                Instr::LocalGet(0),
                Instr::I32Const(1),
                Instr::I32Sub,
                Instr::LocalGet(1),
                Instr::LocalGet(0),
                Instr::I32Add,
                Instr::ReturnCall(0),
                Instr::End,
                Instr::End,
            ],
        });

        // func 1: br_table returning two i32s
        m.codes.push(FuncBody {
            locals: vec![],
            body: vec![
                Instr::Block(BlockType::Empty),
                Instr::Block(BlockType::Empty),
                Instr::LocalGet(0),
                Instr::BrTable {
                    targets: vec![0, 1],
                    default: 1,
                },
                Instr::End,
                Instr::I32Const(10),
                Instr::I32Const(20),
                Instr::Return,
                Instr::End,
                Instr::I32Const(30),
                Instr::I32Const(40),
                Instr::End,
            ],
        });

        // func 2: call_indirect(slot = arg0, value = arg1) using type 0
        m.codes.push(FuncBody {
            locals: vec![],
            body: vec![
                Instr::LocalGet(1),
                Instr::I32Const(0),
                Instr::LocalGet(0),
                Instr::CallIndirect {
                    type_idx: 0,
                    table_idx: 0,
                },
                Instr::End,
            ],
        });

        let mut inst = run_module(m, &Imports::new(), InstanceConfig::default());
        // 10,000-deep tail recursion proves O(1) stack frame reuse!
        let sum = inst
            .call("sum_tail", &[Val::I32(10_000), Val::I32(0)])
            .unwrap();
        assert_eq!(sum, vec![Val::I32(50_005_000)]);

        assert_eq!(
            inst.call("dispatch", &[Val::I32(0)]).unwrap(),
            vec![Val::I32(10), Val::I32(20)]
        );
        assert_eq!(
            inst.call("dispatch", &[Val::I32(5)]).unwrap(),
            vec![Val::I32(30), Val::I32(40)]
        );

        // Valid indirect call to slot 0 (sum_tail)
        assert_eq!(
            inst.call("call_ind", &[Val::I32(0), Val::I32(10)]).unwrap(),
            vec![Val::I32(55)]
        );
        // Indirect call to slot 1 (wrong type!) traps with IndirectCallTypeMismatch.
        assert_eq!(
            inst.call("call_ind", &[Val::I32(1), Val::I32(10)]),
            Err(LinkError::Trap(Trap::IndirectCallTypeMismatch))
        );
    }

    #[test]
    fn jit_host_import_default_deny_and_fuel_exhaustion() {
        let mut m = Module::default();
        m.types.push(crate::binary::SubType::func(FuncType {
            params: vec![ValType::I32],
            results: vec![ValType::I32],
        }));
        m.imports.push(Import {
            module: "env".to_owned(),
            name: "double".to_owned(),
            desc: ImportDesc::Func(0),
        });
        m.globals.push(GlobalDef {
            ty: GlobalType {
                val_type: ValType::I32,
                mutable: true,
            },
            init: vec![Instr::I32Const(0), Instr::End],
        });
        m.functions.extend([0, 0]);
        m.exports.push(Export {
            name: "call_host".to_owned(),
            kind: ExportKind::Func,
            index: 1,
        });
        m.exports.push(Export {
            name: "spin".to_owned(),
            kind: ExportKind::Func,
            index: 2,
        });
        m.codes.push(FuncBody {
            locals: vec![],
            body: vec![Instr::LocalGet(0), Instr::Call(0), Instr::End],
        });
        m.codes.push(FuncBody {
            locals: vec![],
            body: vec![
                Instr::Loop(BlockType::Empty),
                Instr::Br(0),
                Instr::End,
                Instr::I32Const(0),
                Instr::End,
            ],
        });

        let compiled = CompiledModule::compile(validate_module(m).unwrap()).unwrap();
        // Default-deny: missing import rejected.
        assert!(matches!(
            Instance::instantiate(
                Arc::clone(&compiled),
                &Imports::new(),
                InstanceConfig::default()
            ),
            Err(LinkError::MissingImport { .. })
        ));

        let mut imports = Imports::new();
        imports.add_func(
            "env",
            "double",
            vec![ValType::I32],
            vec![ValType::I32],
            |_caller, args, rets| {
                rets[0] = Val::I32(args[0].as_i32().unwrap() * 2);
                Ok(())
            },
        );
        let cfg = InstanceConfig {
            fuel_budget: 200,
            fuel_slice: 50,
            ..InstanceConfig::default()
        };
        let mut inst = Instance::instantiate(compiled, &imports, cfg).unwrap();
        assert_eq!(
            inst.call("call_host", &[Val::I32(21)]).unwrap(),
            vec![Val::I32(42)]
        );
        // Infinite loop must trap cleanly with OutOfFuel!
        assert_eq!(
            inst.call("spin", &[Val::I32(0)]),
            Err(LinkError::Trap(Trap::OutOfFuel))
        );
    }

    #[test]
    fn jit_multi_memory_bulk_memory_and_passive_data_drop() {
        let mut m = Module::default();
        m.types.push(crate::binary::SubType::func(FuncType {
            params: vec![],
            results: vec![ValType::I32],
        }));
        m.memories.push(MemType {
            limits: Limits {
                is_64: false,
                min: 1,
                max: Some(2),
            },
        });
        m.memories.push(MemType {
            limits: Limits {
                is_64: false,
                min: 1,
                max: Some(2),
            },
        });
        m.data_count = Some(1);
        m.data.push(DataSegment {
            mode: DataMode::Passive,
            data: b"ABCD".to_vec(),
        });
        m.functions.push(0);
        m.exports.push(Export {
            name: "run".to_owned(),
            kind: ExportKind::Func,
            index: 0,
        });
        // Initialize mem 0 from passive data 0, copy mem 0 -> mem 1, fill mem 0
        // with 0xFF, drop data 0, then load little-endian u32 from mem 1!
        m.codes.push(FuncBody {
            locals: vec![],
            body: vec![
                Instr::I32Const(0),
                Instr::I32Const(0),
                Instr::I32Const(4),
                Instr::MemoryInit {
                    data_idx: 0,
                    mem_idx: 0,
                },
                Instr::I32Const(8),
                Instr::I32Const(0),
                Instr::I32Const(4),
                Instr::MemoryCopy { dst: 1, src: 0 },
                Instr::I32Const(0),
                Instr::I32Const(0xff),
                Instr::I32Const(4),
                Instr::MemoryFill(0),
                Instr::DataDrop(0),
                Instr::I32Const(8),
                Instr::I32Load(MemArg {
                    align: 2,
                    offset: 0,
                    mem_idx: 1,
                }),
                Instr::End,
            ],
        });

        let mut inst = run_module(m, &Imports::new(), InstanceConfig::default());
        let expected = i32::from_le_bytes(*b"ABCD");
        assert_eq!(inst.call("run", &[]).unwrap(), vec![Val::I32(expected)]);
        assert_eq!(&inst.memory(0).unwrap()[0..4], &[0xff; 4]);
    }

    #[test]
    fn jit_reference_types_tables_and_trunc_sat_conversions() {
        let mut m = Module::default();
        m.types.push(crate::binary::SubType::func(FuncType {
            params: vec![ValType::F64],
            results: vec![ValType::I32],
        }));
        m.types.push(crate::binary::SubType::func(FuncType {
            params: vec![],
            results: vec![ValType::I32],
        }));
        m.tables.push(
            TableType {
                elem_type: RefType::FUNCREF,
                limits: Limits {
                    is_64: false,
                    min: 1,
                    max: Some(4),
                },
            }
            .into(),
        );
        m.functions.extend([0, 0, 1]);
        for (i, name) in ["trunc_s", "trunc_sat_s", "table_ops"]
            .into_iter()
            .enumerate()
        {
            m.exports.push(Export {
                name: name.to_owned(),
                kind: ExportKind::Func,
                index: i as u32,
            });
        }
        m.codes.push(FuncBody {
            locals: vec![],
            body: vec![Instr::LocalGet(0), Instr::I32TruncF64S, Instr::End],
        });
        m.codes.push(FuncBody {
            locals: vec![],
            body: vec![Instr::LocalGet(0), Instr::I32TruncSatF64S, Instr::End],
        });
        // Grow table by 2 with ref.func 2, check ref.is_null on slot 0 (true=1) and slot 1 (false=0).
        m.codes.push(FuncBody {
            locals: vec![],
            body: vec![
                Instr::RefFunc(2),
                Instr::I32Const(2),
                Instr::TableGrow(0),
                Instr::Drop,
                Instr::I32Const(0),
                Instr::TableGet(0),
                Instr::RefIsNull,
                Instr::I32Const(1),
                Instr::TableGet(0),
                Instr::RefIsNull,
                Instr::I32Sub, // 1 - 0 == 1
                Instr::TableSize(0),
                Instr::I32Add, // 1 + 3 == 4
                Instr::End,
            ],
        });

        let mut inst = run_module(m, &Imports::new(), InstanceConfig::default());
        assert_eq!(
            inst.call("trunc_s", &[Val::F64(f64::NAN)]),
            Err(LinkError::Trap(Trap::InvalidConversionToInteger))
        );
        assert_eq!(
            inst.call("trunc_s", &[Val::F64(1e20)]),
            Err(LinkError::Trap(Trap::IntegerOverflow))
        );
        assert_eq!(
            inst.call("trunc_sat_s", &[Val::F64(f64::NAN)]).unwrap(),
            vec![Val::I32(0)]
        );
        assert_eq!(
            inst.call("trunc_sat_s", &[Val::F64(1e20)]).unwrap(),
            vec![Val::I32(i32::MAX)]
        );
        assert_eq!(inst.call("table_ops", &[]).unwrap(), vec![Val::I32(4)]);
    }

    #[test]
    fn compact_local_zeroing_and_compile_code_size_limit() {
        // Function with 500 numeric + 500 funcref locals must zero-init accurately
        // and emit compact loop code rather than 7+ KB of linear stores.
        let mut m = Module::default();
        m.types.push(crate::binary::SubType::func(FuncType {
            params: vec![ValType::I32],
            results: vec![ValType::I32],
        }));
        m.functions.push(0);
        m.exports.push(Export {
            name: "check_locals".to_owned(),
            kind: ExportKind::Func,
            index: 0,
        });
        let mut locals = vec![ValType::I32; 500];
        locals.extend(std::iter::repeat_n(ValType::FUNCREF, 500));
        m.codes.push(FuncBody {
            locals,
            body: vec![
                // param 0 + local 1 (0) + local 500 (0) + ref.is_null(local 501) (1) + ref.is_null(local 1000) (1)
                Instr::LocalGet(0),
                Instr::LocalGet(1),
                Instr::I32Add,
                Instr::LocalGet(500),
                Instr::I32Add,
                Instr::LocalGet(501),
                Instr::RefIsNull,
                Instr::I32Add,
                Instr::LocalGet(1000),
                Instr::RefIsNull,
                Instr::I32Add,
                Instr::End,
            ],
        });

        let compiled = CompiledModule::compile(validate_module(m.clone()).unwrap()).unwrap();
        assert!(
            compiled.arena().code_len() < 1024,
            "expected compact loop local init, got {} bytes",
            compiled.arena().code_len()
        );
        let mut inst = Instance::instantiate(compiled, &Imports::new(), InstanceConfig::default())
            .expect("instantiate");
        assert_eq!(
            inst.call("check_locals", &[Val::I32(40)]).unwrap(),
            vec![Val::I32(42)]
        );

        // Enforcing a tiny code-size cap must fail cleanly with LimitExceeded.
        let tiny_cfg = CompileConfig {
            max_code_bytes: 32,
            ..CompileConfig::default()
        };
        let res = CompiledModule::compile_with_config(validate_module(m).unwrap(), tiny_cfg);
        assert!(matches!(
            res,
            Err(CompileError::LimitExceeded("emitted code size"))
        ));
    }

    #[test]
    fn emitted_machine_code_is_pic_and_deterministic() {
        let mut m = Module::default();
        m.types.push(crate::binary::SubType::func(FuncType {
            params: vec![ValType::I32],
            results: vec![ValType::I32],
        }));
        m.imports.push(Import {
            module: "env".to_owned(),
            name: "cb".to_owned(),
            desc: ImportDesc::Func(0),
        });
        m.memories.push(MemType {
            limits: Limits {
                is_64: false,
                min: 1,
                max: None,
            },
        });
        m.functions.push(0);
        m.exports.push(Export {
            name: "run".to_owned(),
            kind: ExportKind::Func,
            index: 1,
        });
        m.codes.push(FuncBody {
            locals: vec![],
            body: vec![
                Instr::LocalGet(0),
                Instr::Call(0),
                Instr::MemorySize(0),
                Instr::I32Add,
                Instr::End,
            ],
        });
        let vm = validate_module(m).unwrap();
        let a = compile_to_pic(&vm, CompileConfig::default()).unwrap();
        let b = compile_to_pic(&vm, CompileConfig::default()).unwrap();
        assert_eq!(a.code, b.code);
        assert_eq!(a.func_offsets, b.func_offsets);

        // Verify none of the live process helper addresses appear verbatim in PIC bytes.
        for addr in [
            crate::runtime::rt_trap as *const () as usize as u64,
            crate::runtime::rt_fuel_check as *const () as usize as u64,
            crate::runtime::rt_call_host as *const () as usize as u64,
            crate::runtime::rt_memory_size as *const () as usize as u64,
        ] {
            let needle = addr.to_le_bytes();
            assert!(
                !a.code.windows(8).any(|w| w == needle),
                "found non-PIC absolute helper address {addr:#x} in emitted code"
            );
        }
    }

    #[test]
    fn build_try_index_nested_identical_and_sibling_spans() {
        let mk = |start_pc, end_pc| TryTableEntry {
            start_pc,
            end_pc,
            frame_bytes: 0,
            clause_start: 0,
            clause_len: 0,
            parent: u32::MAX,
        };
        // Post-order: inner closed before outer!
        // 0: inner1 [20, 30) inside 3
        // 1: inner2 [40, 50) inside 3
        // 2: inner_same [40, 50) (strictly inside 1? No, 1 closed before 2 so 2 encloses 1!)
        // 3: outer [10, 60)
        // 4: sibling [70, 80)
        let mut entries = vec![
            mk(20, 30), // 0: inner1
            mk(40, 50), // 1: innermost at [40, 50)
            mk(40, 50), // 2: enclosing [40, 50)
            mk(10, 60), // 3: outer
            mk(70, 80), // 4: disjoint sibling
        ];
        let spans = build_try_index(&mut entries);
        assert_eq!(entries[0].parent, 3);
        assert_eq!(entries[1].parent, 2);
        assert_eq!(entries[2].parent, 3);
        assert_eq!(entries[3].parent, u32::MAX);
        assert_eq!(entries[4].parent, u32::MAX);
        assert_eq!(
            spans,
            vec![
                TrySpan {
                    start_pc: 10,
                    end_pc: 20,
                    entry_idx: 3
                },
                TrySpan {
                    start_pc: 20,
                    end_pc: 30,
                    entry_idx: 0
                },
                TrySpan {
                    start_pc: 30,
                    end_pc: 40,
                    entry_idx: 3
                },
                TrySpan {
                    start_pc: 40,
                    end_pc: 50,
                    entry_idx: 1
                },
                TrySpan {
                    start_pc: 50,
                    end_pc: 60,
                    entry_idx: 3
                },
                TrySpan {
                    start_pc: 70,
                    end_pc: 80,
                    entry_idx: 4
                },
            ]
        );
    }

    #[test]
    fn sho_debug_flag_parsing_and_perfmap_formatting() {
        assert_eq!(parse_debug_flags(""), Ok(DebugFlags { perfmap: false }));
        assert_eq!(
            parse_debug_flags(" perfmap , "),
            Ok(DebugFlags { perfmap: true })
        );
        assert!(parse_debug_flags("bogus").is_err());

        assert_eq!(
            format_perfmap_line(0x7f12_3400_1000, 0x1a0, "sho_jit#1::js_rt get\nprop"),
            "7f1234001000 1a0 sho_jit#1::js_rt_get_prop\n"
        );
    }

    #[test]
    fn compiled_module_exposes_code_len_and_func_machine_code() {
        let wasm: &[u8] = &[
            0x00, 0x61, 0x73, 0x6d, 0x01, 0x00, 0x00, 0x00, // magic + version
            0x01, 0x07, 0x01, 0x60, 0x02, 0x7f, 0x7f, 0x01, 0x7f, // (i32, i32) -> i32
            0x03, 0x02, 0x01, 0x00, // func 0
            0x07, 0x07, 0x01, 0x03, b'a', b'd', b'd', 0x00, 0x00, // export "add"
            0x0a, 0x09, 0x01, 0x07, 0x00, 0x20, 0x00, 0x20, 0x01, 0x6a, 0x0b,
        ];
        let m = CompiledModule::from_bytes(wasm).expect("compile add");
        assert_eq!(m.func_count(), 1);
        assert!(m.code_len() > 0);
        let code = m.func_machine_code(0).expect("func 0 machine code");
        assert!(!code.is_empty() && code.len() < m.code_len());
        assert!(m.func_machine_code(1).is_none());
    }

    #[test]
    fn t1_register_cache_spills_aliasing_eh_and_fused_nan_branches() {
        use crate::binary::TagType;

        let mut m = Module::default();
        // Type 0: (i32, i32) -> i32
        m.types.push(crate::binary::SubType::func(FuncType {
            params: vec![ValType::I32, ValType::I32],
            results: vec![ValType::I32],
        }));
        // Type 1: (i32) -> i32
        m.types.push(crate::binary::SubType::func(FuncType {
            params: vec![ValType::I32],
            results: vec![ValType::I32],
        }));
        // Type 2: () -> () (tag type)
        m.types.push(crate::binary::SubType::func(FuncType {
            params: vec![],
            results: vec![],
        }));
        // Type 3: (f64, f64) -> i32
        m.types.push(crate::binary::SubType::func(FuncType {
            params: vec![ValType::F64, ValType::F64],
            results: vec![ValType::I32],
        }));
        m.tags.push(TagType { type_idx: 2 });
        m.memories.push(MemType {
            limits: Limits {
                is_64: false,
                min: 1,
                max: Some(1),
            },
        });

        // Func 0: deep_spill(a, b) -> sum of 12 simultaneously live computed values (> 9 volatile GPRs).
        m.functions.push(0);
        let mut deep_body = Vec::new();
        for k in 1..=12i32 {
            deep_body.push(Instr::LocalGet(0));
            deep_body.push(Instr::I32Const(k));
            deep_body.push(Instr::I32Add);
        }
        for _ in 0..11 {
            deep_body.push(Instr::I32Add);
        }
        deep_body.push(Instr::LocalGet(1));
        deep_body.push(Instr::I32Add);
        deep_body.push(Instr::End);
        m.codes.push(FuncBody {
            locals: vec![],
            body: deep_body,
        });

        // Func 1: alias_and_shift(a, b) -> exercises VSlot::Local aliasing across local.set/tee
        // for pinned locals (r14/r15) and variable shift when lhs/rhs collide on rcx.
        m.functions.push(0);
        m.codes.push(FuncBody {
            locals: vec![ValType::I32],
            body: vec![
                // Push old `a` (Local(0), pinned) twice, overwrite `a` via local.tee & local.set,
                // then compute `(old_a1 + old_a2) + (new_a << (b & 7))`
                Instr::LocalGet(0),
                Instr::LocalGet(0),
                Instr::LocalGet(0),
                Instr::I32Const(10),
                Instr::I32Add,
                Instr::LocalTee(0),
                Instr::I32Const(5),
                Instr::I32Add,
                Instr::LocalSet(0),
                // Stack now has [old_a, old_a]; compute old_a + old_a
                Instr::I32Add,
                // Add (new_a << (b & 7)) with extra live values to stress rcx eviction
                Instr::LocalGet(0),
                Instr::LocalGet(1),
                Instr::I32Const(7),
                Instr::I32And,
                Instr::I32Shl,
                Instr::I32Add,
                // Touch local 2 once (unpinned)
                Instr::LocalTee(2),
                Instr::LocalGet(2),
                Instr::I32Add,
                Instr::End,
            ],
        });

        // Func 2: swap_sub(a, b) -> a - b (used to verify parallel-move cycle breaking)
        m.functions.push(0);
        m.codes.push(FuncBody {
            locals: vec![],
            body: vec![
                Instr::LocalGet(0),
                Instr::LocalGet(1),
                Instr::I32Sub,
                Instr::End,
            ],
        });

        // Func 3: call_swap(a, b) -> swap_sub(b + 1, a + 2) + swap_sub(a, b)
        m.functions.push(0);
        m.codes.push(FuncBody {
            locals: vec![],
            body: vec![
                Instr::LocalGet(1),
                Instr::I32Const(1),
                Instr::I32Add,
                Instr::LocalGet(0),
                Instr::I32Const(2),
                Instr::I32Add,
                Instr::Call(2),
                Instr::LocalGet(0),
                Instr::LocalGet(1),
                Instr::Call(2),
                Instr::I32Add,
                Instr::End,
            ],
        });

        // Func 4: thrower_pinned(x) -> pins x in r14, mutates r14/r15, then throws tag 0.
        m.functions.push(1);
        m.codes.push(FuncBody {
            locals: vec![ValType::I32],
            body: vec![
                Instr::LocalGet(0),
                Instr::I32Const(999),
                Instr::I32Add,
                Instr::LocalTee(0),
                Instr::LocalSet(1),
                Instr::LocalGet(1),
                Instr::LocalGet(0),
                Instr::I32Add,
                Instr::LocalSet(1),
                Instr::Throw(0),
                Instr::End,
            ],
        });

        // Func 5: catcher(x) -> has try_table, calls thrower_pinned(x), catches and returns 77.
        m.functions.push(1);
        m.codes.push(FuncBody {
            locals: vec![],
            body: vec![
                Instr::Block(BlockType::Empty),
                Instr::TryTable {
                    block_type: BlockType::Empty,
                    catches: vec![CatchClause::Catch {
                        tag_idx: 0,
                        label_idx: 0,
                    }],
                },
                Instr::LocalGet(0),
                Instr::Call(4),
                Instr::Drop,
                Instr::End,
                Instr::I32Const(0),
                Instr::Return,
                Instr::End,
                Instr::I32Const(77),
                Instr::End,
            ],
        });

        // Func 6: eh_preserve_pinned(a, b) -> pins a & b in r14/r15, calls catcher(a),
        // then returns `a * 1000 + b * 10 + catch_ret` proving caller's r14/r15 survived EH unwind!
        m.functions.push(0);
        m.codes.push(FuncBody {
            locals: vec![],
            body: vec![
                Instr::LocalGet(0),
                Instr::I32Const(1),
                Instr::I32Add,
                Instr::LocalSet(0),
                Instr::LocalGet(1),
                Instr::I32Const(2),
                Instr::I32Add,
                Instr::LocalSet(1),
                Instr::LocalGet(0),
                Instr::Call(5), // catches throw from pinned callee
                Instr::LocalGet(0),
                Instr::I32Const(1000),
                Instr::I32Mul,
                Instr::I32Add,
                Instr::LocalGet(1),
                Instr::I32Const(10),
                Instr::I32Mul,
                Instr::I32Add,
                Instr::End,
            ],
        });

        // Func 7: f64_fused_nan(a, b) -> tests fused f64.lt + br_if AND f64.le + if with NaN!
        // Returns bitmask: bit 0 = (a < b via br_if), bit 1 = (a <= b via if).
        m.functions.push(3);
        m.codes.push(FuncBody {
            locals: vec![ValType::I32],
            body: vec![
                Instr::Block(BlockType::Empty),
                Instr::LocalGet(0),
                Instr::LocalGet(1),
                Instr::F64Lt,
                Instr::BrIf(0), // MUST NOT jump on NaN
                Instr::I32Const(0),
                Instr::LocalSet(2),
                Instr::Br(0),
                Instr::End,
                // Check via separate block so bit 0 is 1 iff a < b:
                Instr::Block(BlockType::Empty),
                Instr::LocalGet(0),
                Instr::LocalGet(1),
                Instr::F64Lt,
                Instr::If(BlockType::Empty),
                Instr::I32Const(1),
                Instr::LocalSet(2),
                Instr::End,
                Instr::LocalGet(0),
                Instr::LocalGet(1),
                Instr::F64Le,
                Instr::If(BlockType::Empty),
                Instr::LocalGet(2),
                Instr::I32Const(2),
                Instr::I32Or,
                Instr::LocalSet(2),
                Instr::End,
                Instr::End,
                Instr::LocalGet(2),
                Instr::End,
            ],
        });

        // Func 8: high_offset_oob(addr) -> i32.load offset=0x8000_0000 MUST NOT sign-extend negatively!
        m.functions.push(1);
        m.codes.push(FuncBody {
            locals: vec![],
            body: vec![
                Instr::LocalGet(0),
                Instr::I32Load(MemArg {
                    align: 2,
                    offset: 0x8000_0000,
                    mem_idx: 0,
                }),
                Instr::End,
            ],
        });

        // Func 9: fuel_loop(n) -> tight loop with pinned locals + live operand across fuel refills.
        m.functions.push(1);
        m.codes.push(FuncBody {
            locals: vec![ValType::I32, ValType::I32],
            body: vec![
                Instr::Loop(BlockType::Empty),
                Instr::LocalGet(2),
                Instr::LocalGet(1),
                Instr::I32Add,
                Instr::LocalSet(2),
                Instr::LocalGet(1),
                Instr::I32Const(1),
                Instr::I32Add,
                Instr::LocalTee(1),
                Instr::LocalGet(0),
                Instr::I32LtS,
                Instr::BrIf(0),
                Instr::End,
                Instr::LocalGet(2),
                Instr::End,
            ],
        });

        for (i, name) in [
            "deep_spill",
            "alias_and_shift",
            "swap_sub",
            "call_swap",
            "thrower_pinned",
            "catcher",
            "eh_preserve_pinned",
            "f64_fused_nan",
            "high_offset_oob",
            "fuel_loop",
        ]
        .iter()
        .enumerate()
        {
            m.exports.push(Export {
                name: (*name).to_owned(),
                kind: ExportKind::Func,
                index: i as u32,
            });
        }

        let mut inst = run_module(m, &Imports::new(), InstanceConfig::default());
        // 1. Deep spill (> 9 live GPRs): sum_{k=1..=12}(10 + k) + 5 = 120 + 78 + 5 = 203
        assert_eq!(
            inst.call("deep_spill", &[Val::I32(10), Val::I32(5)])
                .unwrap(),
            vec![Val::I32(203)]
        );
        // 2. Local aliasing + shift: old_a=3, new_a=18, b=2 -> ((3+3) + (18<<2)) * 2 = (6 + 72) * 2 = 156
        assert_eq!(
            inst.call("alias_and_shift", &[Val::I32(3), Val::I32(2)])
                .unwrap(),
            vec![Val::I32(156)]
        );
        // 3. Call arg permutation: swap_sub(20+1, 10+2) + swap_sub(10, 20) = (21-12) + (10-20) = -1
        assert_eq!(
            inst.call("call_swap", &[Val::I32(10), Val::I32(20)])
                .unwrap(),
            vec![Val::I32(-1)]
        );
        // 4. EH unwind preserves ancestor's pinned r14/r15: a'=4, b'=9 -> 4000 + 90 + 77 = 4167
        assert_eq!(
            inst.call("eh_preserve_pinned", &[Val::I32(3), Val::I32(7)])
                .unwrap(),
            vec![Val::I32(4167)]
        );
        // 5. Fused f64 cmp + branch NaN unordered semantics:
        assert_eq!(
            inst.call("f64_fused_nan", &[Val::F64(f64::NAN), Val::F64(1.0)])
                .unwrap(),
            vec![Val::I32(0)]
        );
        assert_eq!(
            inst.call("f64_fused_nan", &[Val::F64(1.0), Val::F64(f64::NAN)])
                .unwrap(),
            vec![Val::I32(0)]
        );
        assert_eq!(
            inst.call("f64_fused_nan", &[Val::F64(1.0), Val::F64(1.0)])
                .unwrap(),
            vec![Val::I32(2)]
        );
        assert_eq!(
            inst.call("f64_fused_nan", &[Val::F64(1.0), Val::F64(2.0)])
                .unwrap(),
            vec![Val::I32(3)]
        );
        // 6. High memory32 offset (>= 0x8000_0000) MUST trap OOB (never wrap negatively!).
        assert_eq!(
            inst.call("high_offset_oob", &[Val::I32(0)]),
            Err(LinkError::Trap(Trap::MemoryOutOfBounds))
        );
        // 7. Tight loop across multiple fuel-slice refills preserves r14/r15 cleanly.
        assert_eq!(
            inst.call("fuel_loop", &[Val::I32(5000)]).unwrap(),
            vec![Val::I32(5000 * 4999 / 2)]
        );
    }

    #[test]
    fn t1_overlapping_multi_value_branch_under_register_pressure() {
        // Tests `emit_branch` when `dst_base = 0`, `src_base = 1`, `arity = 10` (overlapping!)
        // while all 9 volatile GPRs are occupied by live `VSlot::Reg` values.
        let mut m = Module::default();
        let ten_i32 = vec![ValType::I32; 10];
        // Type 0: () -> (i32 x 10)
        m.types.push(crate::binary::SubType::func(FuncType {
            params: vec![],
            results: ten_i32.clone(),
        }));
        // Type 1: (i32) -> i32
        m.types.push(crate::binary::SubType::func(FuncType {
            params: vec![ValType::I32],
            results: vec![ValType::I32],
        }));
        m.functions.push(1);
        let mut body = vec![
            Instr::Block(BlockType::TypeIdx(0)),
            // Extra dead slot at stack[0] so `src_base = 1`, `dst_base = 0` overlap!
            Instr::I32Const(999),
        ];
        // Push 10 distinct non-constant computed values (`x + 1 .. x + 10`) to saturate all 9 GPRs.
        for k in 1..=10i32 {
            body.push(Instr::LocalGet(0));
            body.push(Instr::I32Const(k));
            body.push(Instr::I32Add);
        }
        body.push(Instr::Br(0));
        body.push(Instr::End);
        // Combine all 10 results with weighted coefficients so any overwrite/permutation fails!
        // Stack has [v1, v2, ..., v10]; fold from top: sum_{k=1..=10} k * (x + k).
        body.push(Instr::I32Const(10));
        body.push(Instr::I32Mul);
        for k in (1..=9i32).rev() {
            body.push(Instr::LocalSet(1)); // acc
            body.push(Instr::I32Const(k));
            body.push(Instr::I32Mul);
            body.push(Instr::LocalGet(1));
            body.push(Instr::I32Add);
        }
        body.push(Instr::End);
        m.codes.push(FuncBody {
            locals: vec![ValType::I32],
            body,
        });
        m.exports.push(Export {
            name: "mv_br".to_owned(),
            kind: ExportKind::Func,
            index: 0,
        });

        let mut inst = run_module(m, &Imports::new(), InstanceConfig::default());
        let x = 100i32;
        let expected: i32 = (1..=10).map(|k| k * (x + k)).sum();
        assert_eq!(
            inst.call("mv_br", &[Val::I32(x)]).unwrap(),
            vec![Val::I32(expected)]
        );
    }
}
