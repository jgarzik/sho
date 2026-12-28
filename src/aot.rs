//! Build-time AOT compilation of WebAssembly modules directly into ELF
//! `.text` and `.rodata` sections.
//!
//! Downstream Rust binaries (such as `shojs`) add `shoken` to both
//! `[dependencies]` and `[build-dependencies]`, invoke [`emit_builtin`] inside
//! `build.rs`, and include the generated static module with
//! [`crate::include_builtin!`]. At runtime the compiled module starts in O(1)
//! with zero decode, validation, JIT compilation, `mmap`, or `HashMap`
//! construction.

use std::fmt::{self, Write as _};
use std::fs;
use std::mem::{offset_of, size_of};
use std::path::{Path, PathBuf};

use crate::binary::{
    DataMode, ElemItems, ElemMode, ExportKind, ImportDesc, MemType, TableType, ValType,
    decode_module_with_config,
};
pub use crate::compile::{CatchKind, CompiledCatchClause, StackMapEntry, TrySpan, TryTableEntry};
use crate::compile::{CompileConfig, CompileError, PicCompilation, compile_to_pic};
use crate::cranelift::can_compile_with_cranelift;
use crate::gc::{TAG_GC_OBJ, TAG_HOST_EXTERN, TAG_I31, TAG_MASK};
use crate::runtime::{
    FuncTableEntry, IndirectDispatchEntry, MemoryView, ResolvedFunc, RuntimeHelpers, StoreRuntime,
    TableView, VmCtx, eval_const_expr_slot,
};
use crate::trap::TrapCode;
pub use crate::trap::TrapSite;
use crate::validate::{ValidatedModule, validate_module_with_config};
pub use crate::vm_abi::{RawVal, ValSlot};

/// Compile-time ABI fingerprint verified when constructing a [`crate::compile::CompiledModule`]
/// from [`StaticModuleData`], ensuring build-time PIC codegen matches the exact
/// runtime `VmCtx` and `RuntimeHelpers` layout.
pub const AOT_ABI_VERSION: u64 = compute_abi_version();

const fn fnv_mix(mut h: u64, v: u64) -> u64 {
    h ^= v;
    h.wrapping_mul(0x0000_0100_0000_01b3)
}

const fn compute_abi_version() -> u64 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    h = fnv_mix(h, 14); // format version
    h = fnv_mix(h, crate::memory::GUARD_SLAB_BYTES as u64);
    h = fnv_mix(h, size_of::<ValSlot>() as u64);
    h = fnv_mix(h, offset_of!(ValSlot, lo) as u64);
    h = fnv_mix(h, offset_of!(ValSlot, hi) as u64);
    h = fnv_mix(h, size_of::<TrapSite>() as u64);
    h = fnv_mix(h, offset_of!(TrapSite, pc_off) as u64);
    h = fnv_mix(h, offset_of!(TrapSite, trap_code) as u64);
    h = fnv_mix(h, size_of::<TryTableEntry>() as u64);
    h = fnv_mix(h, size_of::<TrySpan>() as u64);
    h = fnv_mix(h, size_of::<StackMapEntry>() as u64);
    h = fnv_mix(h, size_of::<MemoryView>() as u64);
    h = fnv_mix(h, offset_of!(MemoryView, base) as u64);
    h = fnv_mix(h, offset_of!(MemoryView, byte_len) as u64);
    h = fnv_mix(h, size_of::<ResolvedFunc>() as u64);
    h = fnv_mix(h, offset_of!(ResolvedFunc, entry_ptr) as u64);
    h = fnv_mix(h, offset_of!(ResolvedFunc, vmctx) as u64);
    h = fnv_mix(h, offset_of!(ResolvedFunc, mem0_base) as u64);
    h = fnv_mix(h, offset_of!(ResolvedFunc, func_addr) as u64);
    h = fnv_mix(h, offset_of!(ResolvedFunc, clif_entry_ptr) as u64);
    h = fnv_mix(h, size_of::<StoreRuntime>() as u64);
    h = fnv_mix(h, offset_of!(StoreRuntime, call_args) as u64);
    h = fnv_mix(h, offset_of!(StoreRuntime, call_rets) as u64);
    h = fnv_mix(h, offset_of!(StoreRuntime, fuel_remaining) as u64);
    h = fnv_mix(h, offset_of!(StoreRuntime, stack_limit) as u64);
    h = fnv_mix(h, offset_of!(StoreRuntime, indirect_target) as u64);
    h = fnv_mix(h, offset_of!(StoreRuntime, funcs_ptr) as u64);
    h = fnv_mix(h, offset_of!(StoreRuntime, funcs_len) as u64);
    h = fnv_mix(h, offset_of!(StoreRuntime, gc_safepoint_rbp) as u64);
    h = fnv_mix(h, offset_of!(StoreRuntime, gc_safepoint_pc) as u64);
    h = fnv_mix(h, offset_of!(StoreRuntime, epoch_interrupt) as u64);
    h = fnv_mix(h, offset_of!(RuntimeHelpers, epoch_check) as u64);
    h = fnv_mix(h, size_of::<TableView>() as u64);
    h = fnv_mix(h, offset_of!(TableView, ptr) as u64);
    h = fnv_mix(h, offset_of!(TableView, len) as u64);
    h = fnv_mix(h, offset_of!(TableView, dispatch_ptr) as u64);
    h = fnv_mix(h, size_of::<IndirectDispatchEntry>() as u64);
    h = fnv_mix(h, offset_of!(IndirectDispatchEntry, clif_entry_ptr) as u64);
    h = fnv_mix(h, offset_of!(IndirectDispatchEntry, vmctx) as u64);
    h = fnv_mix(h, offset_of!(IndirectDispatchEntry, clif_type_id) as u64);
    h = fnv_mix(h, offset_of!(IndirectDispatchEntry, t1_type_id) as u64);
    h = fnv_mix(h, offset_of!(IndirectDispatchEntry, entry_ptr) as u64);
    h = fnv_mix(h, size_of::<FuncTableEntry>() as u64);
    h = fnv_mix(h, offset_of!(FuncTableEntry, entry_ptr) as u64);
    h = fnv_mix(h, offset_of!(FuncTableEntry, vmctx) as u64);
    h = fnv_mix(h, offset_of!(FuncTableEntry, mem0_base) as u64);
    h = fnv_mix(h, offset_of!(FuncTableEntry, store_type_id) as u64);
    h = fnv_mix(h, offset_of!(FuncTableEntry, clif_delta) as u64);
    h = fnv_mix(h, size_of::<VmCtx>() as u64);
    h = fnv_mix(h, offset_of!(VmCtx, store_rt) as u64);
    h = fnv_mix(h, offset_of!(VmCtx, helpers) as u64);
    h = fnv_mix(h, offset_of!(VmCtx, memories) as u64);
    h = fnv_mix(h, offset_of!(VmCtx, globals) as u64);
    h = fnv_mix(h, offset_of!(VmCtx, func_addrs) as u64);
    h = fnv_mix(h, offset_of!(VmCtx, import_targets) as u64);
    h = fnv_mix(h, offset_of!(VmCtx, mem0_base) as u64);
    h = fnv_mix(h, offset_of!(VmCtx, instance_id) as u64);
    h = fnv_mix(h, offset_of!(VmCtx, tables) as u64);
    h = fnv_mix(h, offset_of!(VmCtx, type_ids) as u64);
    h = fnv_mix(h, RawVal::NULL_REF.as_u64());
    h = fnv_mix(h, TAG_MASK);
    h = fnv_mix(h, TAG_I31);
    h = fnv_mix(h, TAG_GC_OBJ);
    h = fnv_mix(h, TAG_HOST_EXTERN);
    h = fnv_mix(h, CatchKind::Catch as u64);
    h = fnv_mix(h, CatchKind::CatchRef as u64);
    h = fnv_mix(h, CatchKind::CatchAll as u64);
    h = fnv_mix(h, CatchKind::CatchAllRef as u64);
    h = fnv_mix(h, TrapCode::Unreachable as u64);
    h = fnv_mix(h, TrapCode::MemoryOutOfBounds as u64);
    h = fnv_mix(h, TrapCode::IntegerDivideByZero as u64);
    h = fnv_mix(h, TrapCode::IntegerOverflow as u64);
    h = fnv_mix(h, TrapCode::InvalidConversionToInteger as u64);
    h = fnv_mix(h, TrapCode::UndefinedElement as u64);
    h = fnv_mix(h, TrapCode::UninitializedElement as u64);
    h = fnv_mix(h, TrapCode::IndirectCallTypeMismatch as u64);
    h = fnv_mix(h, TrapCode::CallStackExhausted as u64);
    h = fnv_mix(h, TrapCode::OutOfFuel as u64);
    h = fnv_mix(h, TrapCode::Cancelled as u64);
    h = fnv_mix(h, TrapCode::NullExnReference as u64);
    h = fnv_mix(h, TrapCode::NullReference as u64);
    h = fnv_mix(h, TrapCode::NullFuncReference as u64);
    h = fnv_mix(h, TrapCode::NullStructReference as u64);
    h = fnv_mix(h, TrapCode::NullArrayReference as u64);
    h = fnv_mix(h, TrapCode::NullI31Reference as u64);
    h = fnv_mix(h, TrapCode::CastFailure as u64);
    h = fnv_mix(h, TrapCode::ArrayOutOfBounds as u64);
    h = fnv_mix(h, TrapCode::UncaughtException as u64);
    h = fnv_mix(h, TrapCode::HostError as u64);
    h = fnv_mix(h, size_of::<RuntimeHelpers>() as u64);
    h = fnv_mix(h, offset_of!(RuntimeHelpers, trap) as u64);
    h = fnv_mix(h, offset_of!(RuntimeHelpers, fuel_check) as u64);
    h = fnv_mix(h, offset_of!(RuntimeHelpers, call_host) as u64);
    h = fnv_mix(h, offset_of!(RuntimeHelpers, throw) as u64);
    h = fnv_mix(h, offset_of!(RuntimeHelpers, throw_ref) as u64);
    h = fnv_mix(h, offset_of!(RuntimeHelpers, resolve_indirect) as u64);
    h = fnv_mix(h, offset_of!(RuntimeHelpers, memory_size) as u64);
    h = fnv_mix(h, offset_of!(RuntimeHelpers, memory_grow) as u64);
    h = fnv_mix(h, offset_of!(RuntimeHelpers, memory_copy) as u64);
    h = fnv_mix(h, offset_of!(RuntimeHelpers, memory_fill) as u64);
    h = fnv_mix(h, offset_of!(RuntimeHelpers, memory_init) as u64);
    h = fnv_mix(h, offset_of!(RuntimeHelpers, data_drop) as u64);
    h = fnv_mix(h, offset_of!(RuntimeHelpers, table_get) as u64);
    h = fnv_mix(h, offset_of!(RuntimeHelpers, table_set) as u64);
    h = fnv_mix(h, offset_of!(RuntimeHelpers, table_size) as u64);
    h = fnv_mix(h, offset_of!(RuntimeHelpers, table_grow) as u64);
    h = fnv_mix(h, offset_of!(RuntimeHelpers, table_fill) as u64);
    h = fnv_mix(h, offset_of!(RuntimeHelpers, table_copy) as u64);
    h = fnv_mix(h, offset_of!(RuntimeHelpers, table_init) as u64);
    h = fnv_mix(h, offset_of!(RuntimeHelpers, elem_drop) as u64);
    h = fnv_mix(h, offset_of!(RuntimeHelpers, f32_min) as u64);
    h = fnv_mix(h, offset_of!(RuntimeHelpers, f32_max) as u64);
    h = fnv_mix(h, offset_of!(RuntimeHelpers, f64_min) as u64);
    h = fnv_mix(h, offset_of!(RuntimeHelpers, f64_max) as u64);
    h = fnv_mix(h, offset_of!(RuntimeHelpers, i32_trunc_f32_s) as u64);
    h = fnv_mix(h, offset_of!(RuntimeHelpers, i32_trunc_f32_u) as u64);
    h = fnv_mix(h, offset_of!(RuntimeHelpers, i32_trunc_f64_s) as u64);
    h = fnv_mix(h, offset_of!(RuntimeHelpers, i32_trunc_f64_u) as u64);
    h = fnv_mix(h, offset_of!(RuntimeHelpers, i64_trunc_f32_s) as u64);
    h = fnv_mix(h, offset_of!(RuntimeHelpers, i64_trunc_f32_u) as u64);
    h = fnv_mix(h, offset_of!(RuntimeHelpers, i64_trunc_f64_s) as u64);
    h = fnv_mix(h, offset_of!(RuntimeHelpers, i64_trunc_f64_u) as u64);
    h = fnv_mix(h, offset_of!(RuntimeHelpers, i32_trunc_sat_f32_s) as u64);
    h = fnv_mix(h, offset_of!(RuntimeHelpers, i32_trunc_sat_f32_u) as u64);
    h = fnv_mix(h, offset_of!(RuntimeHelpers, i32_trunc_sat_f64_s) as u64);
    h = fnv_mix(h, offset_of!(RuntimeHelpers, i32_trunc_sat_f64_u) as u64);
    h = fnv_mix(h, offset_of!(RuntimeHelpers, i64_trunc_sat_f32_s) as u64);
    h = fnv_mix(h, offset_of!(RuntimeHelpers, i64_trunc_sat_f32_u) as u64);
    h = fnv_mix(h, offset_of!(RuntimeHelpers, i64_trunc_sat_f64_s) as u64);
    h = fnv_mix(h, offset_of!(RuntimeHelpers, i64_trunc_sat_f64_u) as u64);
    h = fnv_mix(h, offset_of!(RuntimeHelpers, f32_convert_i64_u) as u64);
    h = fnv_mix(h, offset_of!(RuntimeHelpers, f64_convert_i64_u) as u64);
    h = fnv_mix(h, offset_of!(RuntimeHelpers, simd_unary) as u64);
    h = fnv_mix(h, offset_of!(RuntimeHelpers, simd_binary) as u64);
    h = fnv_mix(h, offset_of!(RuntimeHelpers, simd_shift) as u64);
    h = fnv_mix(h, offset_of!(RuntimeHelpers, resolve_call_ref) as u64);
    h = fnv_mix(h, offset_of!(RuntimeHelpers, gc_struct_new) as u64);
    h = fnv_mix(h, offset_of!(RuntimeHelpers, gc_struct_new_default) as u64);
    h = fnv_mix(h, offset_of!(RuntimeHelpers, gc_struct_get) as u64);
    h = fnv_mix(h, offset_of!(RuntimeHelpers, gc_struct_get_s) as u64);
    h = fnv_mix(h, offset_of!(RuntimeHelpers, gc_struct_get_u) as u64);
    h = fnv_mix(h, offset_of!(RuntimeHelpers, gc_struct_set) as u64);
    h = fnv_mix(h, offset_of!(RuntimeHelpers, gc_array_new) as u64);
    h = fnv_mix(h, offset_of!(RuntimeHelpers, gc_array_new_default) as u64);
    h = fnv_mix(h, offset_of!(RuntimeHelpers, gc_array_new_fixed) as u64);
    h = fnv_mix(h, offset_of!(RuntimeHelpers, gc_array_new_data) as u64);
    h = fnv_mix(h, offset_of!(RuntimeHelpers, gc_array_new_elem) as u64);
    h = fnv_mix(h, offset_of!(RuntimeHelpers, gc_array_get) as u64);
    h = fnv_mix(h, offset_of!(RuntimeHelpers, gc_array_get_s) as u64);
    h = fnv_mix(h, offset_of!(RuntimeHelpers, gc_array_get_u) as u64);
    h = fnv_mix(h, offset_of!(RuntimeHelpers, gc_array_set) as u64);
    h = fnv_mix(h, offset_of!(RuntimeHelpers, gc_array_len) as u64);
    h = fnv_mix(h, offset_of!(RuntimeHelpers, gc_array_fill) as u64);
    h = fnv_mix(h, offset_of!(RuntimeHelpers, gc_array_copy) as u64);
    h = fnv_mix(h, offset_of!(RuntimeHelpers, gc_array_init_data) as u64);
    h = fnv_mix(h, offset_of!(RuntimeHelpers, gc_array_init_elem) as u64);
    h = fnv_mix(h, offset_of!(RuntimeHelpers, gc_ref_test) as u64);
    h
}

/// Errors returned by build-time AOT artifact generation.
#[derive(Debug)]
pub enum AotError {
    InvalidName(String),
    Io(std::io::Error),
    Compile(CompileError),
    UnsupportedImportKind { module: String, name: String },
    UnsupportedFeature(&'static str),
}

impl fmt::Display for AotError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidName(n) => {
                write!(f, "invalid AOT module identifier `{n}` (use [a-zA-Z0-9_]+)")
            }
            Self::Io(e) => write!(f, "AOT I/O error: {e}"),
            Self::Compile(e) => write!(f, "AOT compile error: {e}"),
            Self::UnsupportedImportKind { module, name } => {
                write!(
                    f,
                    "unsupported non-function import `{module}.{name}` in AOT"
                )
            }
            Self::UnsupportedFeature(feat) => {
                write!(f, "unsupported WebAssembly feature in AOT: {feat}")
            }
        }
    }
}

impl std::error::Error for AotError {}

impl From<std::io::Error> for AotError {
    fn from(e: std::io::Error) -> Self {
        Self::Io(e)
    }
}

impl From<CompileError> for AotError {
    fn from(e: CompileError) -> Self {
        Self::Compile(e)
    }
}

/// Static `.rodata` representation of a WebAssembly function signature.
#[derive(Clone, Copy, Debug)]
pub struct StaticFuncType {
    pub params: &'static [ValType],
    pub results: &'static [ValType],
}

/// Static `.rodata` representation of a WebAssembly import descriptor.
#[derive(Clone, Copy, Debug)]
pub enum StaticImportDesc {
    Func(u32),
    Memory(MemType),
    Table(TableType),
}

/// Static `.rodata` representation of a WebAssembly import.
#[derive(Clone, Copy, Debug)]
pub struct StaticImport {
    pub module: &'static str,
    pub name: &'static str,
    pub desc: StaticImportDesc,
}

/// Static `.rodata` representation of a WebAssembly export entry.
#[derive(Clone, Copy, Debug)]
pub struct StaticExport {
    pub name: &'static str,
    pub kind: ExportKind,
    pub index: u32,
}

/// Static `.rodata` representation of a WebAssembly global with its
/// compile-time constant-folded initial value.
#[derive(Clone, Copy, Debug)]
pub struct StaticGlobal {
    pub val_type: ValType,
    pub mutable: bool,
    pub init: ValSlot,
}

/// Static `.rodata` representation of a WebAssembly table with its
/// compile-time constant-folded element initializer value.
#[derive(Clone, Copy, Debug)]
pub struct StaticTable {
    pub ty: TableType,
    pub init: RawVal,
}

/// Static `.rodata` representation of an active element segment with its
/// compile-time constant-folded table offset and values.
#[derive(Clone, Copy, Debug)]
pub struct StaticActiveElem {
    pub table_idx: u32,
    pub offset: u64,
    pub values: &'static [RawVal],
}

/// Byte slice range `(offset, len)` inside [`StaticModuleData::data_blob`].
#[derive(Clone, Copy, Debug)]
pub struct StaticDataRange {
    pub start: usize,
    pub len: usize,
}

/// Static `.rodata` representation of an active data segment.
#[derive(Clone, Copy, Debug)]
pub struct StaticActiveData {
    pub mem_idx: u32,
    pub offset: u64,
    pub range: StaticDataRange,
}

/// Complete compile- and link-time precomputed metadata and executable pointers
/// for a compiled-in WebAssembly module.
///
/// Generated by [`emit_builtin`] and consumed by [`crate::compile::CompiledModule::from_static`].
pub struct StaticModuleData {
    pub abi_version: u64,
    pub code_start: *const u8,
    pub code_len: usize,
    pub func_offsets: &'static [u32],
    pub clif_deltas: &'static [i32],
    pub traps: &'static [TrapSite],
    pub fuel_in_r13: bool,
    pub epoch_preemption: bool,
    pub types: &'static [StaticFuncType],
    pub func_types: &'static [u32],
    pub imports: &'static [StaticImport],
    /// Exports in exact module declaration order (matching `CompiledBacking::Dynamic`).
    pub exports: &'static [StaticExport],
    /// Indices into `exports` strictly sorted by `name` for zero-alloc binary search.
    pub export_name_order: &'static [u32],
    pub memories: &'static [MemType],
    pub tables: &'static [StaticTable],
    pub tags: &'static [u32],
    pub globals: &'static [StaticGlobal],
    pub try_tables: &'static [TryTableEntry],
    pub try_spans: &'static [TrySpan],
    pub catch_clauses: &'static [CompiledCatchClause],
    pub stack_maps: &'static [StackMapEntry],
    pub stack_map_offsets: &'static [i32],
    pub active_elems: &'static [StaticActiveElem],
    pub passive_elems: &'static [Option<&'static [RawVal]>],
    pub data_blob: &'static [u8],
    pub active_data: &'static [StaticActiveData],
    pub passive_data: &'static [Option<StaticDataRange>],
    pub start: Option<u32>,
    pub max_params: usize,
    pub max_results: usize,
}

// SAFETY: `code_start` points to an immutable `'static` ELF `.text` section
// and all remaining fields are immutable `'static` slices or plain values.
unsafe impl Send for StaticModuleData {}
// SAFETY: `StaticModuleData` contains only immutable `'static` slices and a read-only code pointer.
unsafe impl Sync for StaticModuleData {}

impl StaticModuleData {
    /// Returns the number of compiled functions (imports followed by locals).
    #[inline]
    pub fn func_count(&self) -> usize {
        self.func_offsets.len()
    }

    /// Resolves the executable entry pointer for `idx` relative to [`Self::code_start`].
    #[inline]
    pub fn func_ptr(&self, idx: usize) -> Option<*const u8> {
        let &off = self.func_offsets.get(idx)?;
        Some(self.code_start.wrapping_add(off as usize))
    }

    /// Resolves an export by name using binary search on compile-time sorted `.rodata`.
    #[inline]
    pub fn export(&self, name: &str) -> Option<(ExportKind, u32)> {
        let pos = self
            .export_name_order
            .binary_search_by_key(&name, |&idx| self.exports[idx as usize].name)
            .ok()?;
        let exp = self.exports[self.export_name_order[pos] as usize];
        Some((exp.kind, exp.index))
    }

    /// Returns borrowed `(params, results)` slices for `func_idx`.
    #[inline]
    pub fn func_type_slices(
        &self,
        func_idx: u32,
    ) -> Option<(&'static [ValType], &'static [ValType])> {
        let &ty_idx = self.func_types.get(func_idx as usize)?;
        let ft = self.types.get(ty_idx as usize)?;
        Some((ft.params, ft.results))
    }

    /// Returns the byte slice inside `data_blob` for `range`.
    #[inline]
    pub fn data_slice(&self, range: StaticDataRange) -> &'static [u8] {
        &self.data_blob[range.start..range.start + range.len]
    }
}

/// Includes a build-time AOT module generated by [`emit_builtin`] in `build.rs`.
///
/// Expands to a module `$name` exposing `pub fn compiled_module() -> Arc<CompiledModule>`.
#[macro_export]
macro_rules! include_builtin {
    ($vis:vis $name:ident) => {
        $vis mod $name {
            include!(concat!(
                env!("OUT_DIR"),
                "/shoken_builtin_",
                stringify!($name),
                ".rs"
            ));
        }
    };
}

/// Compiles `wasm_path` ahead of time into `out_dir`, generating:
/// - `shoken_builtin_<name>_code.bin` (100% PIC x86-64-v3 machine code for `.text`)
/// - `shoken_builtin_<name>_data.bin` (concatenated segment bytes for `.rodata`)
/// - `shoken_builtin_<name>.rs` (`global_asm!` + `const` `.rodata` metadata)
///
/// Intended to be called from a downstream crate's `build.rs`.
pub fn emit_builtin(
    name: &str,
    wasm_path: impl AsRef<Path>,
    out_dir: impl AsRef<Path>,
) -> Result<PathBuf, AotError> {
    let wasm_bytes = fs::read(wasm_path.as_ref())?;
    emit_builtin_from_bytes(name, &wasm_bytes, out_dir)
}

/// Same as [`emit_builtin`], taking raw WebAssembly binary bytes directly.
pub fn emit_builtin_from_bytes(
    name: &str,
    wasm_bytes: &[u8],
    out_dir: impl AsRef<Path>,
) -> Result<PathBuf, AotError> {
    emit_builtin_from_bytes_with_config(name, wasm_bytes, out_dir, CompileConfig::default())
}

/// Constant-folded static metadata prepared for AOT Rust/assembly emission.
struct FoldedAotModule<'a> {
    static_imports: Vec<(&'a str, &'a str, StaticImportDesc)>,
    folded_globals: Vec<ValSlot>,
    folded_tables: Vec<RawVal>,
    exports: Vec<(&'a str, ExportKind, u32)>,
    export_name_order: Vec<u32>,
    active_elems: Vec<(u32, u64, Vec<RawVal>)>,
    passive_elems: Vec<Option<Vec<RawVal>>>,
    data_blob: Vec<u8>,
    active_data: Vec<(u32, u64, usize, usize)>,
    passive_data: Vec<Option<(usize, usize)>>,
    max_params: usize,
    max_results: usize,
}

fn fold_aot_module(validated: &ValidatedModule) -> Result<FoldedAotModule<'_>, AotError> {
    let module = validated.module();
    let mut static_imports = Vec::with_capacity(module.imports.len());
    for imp in &module.imports {
        match imp.desc {
            ImportDesc::Func(ty_idx) => {
                static_imports.push((
                    imp.module.as_str(),
                    imp.name.as_str(),
                    StaticImportDesc::Func(ty_idx),
                ));
            }
            ImportDesc::Memory(mt) => {
                static_imports.push((
                    imp.module.as_str(),
                    imp.name.as_str(),
                    StaticImportDesc::Memory(mt),
                ));
            }
            ImportDesc::Table(tt) => {
                static_imports.push((
                    imp.module.as_str(),
                    imp.name.as_str(),
                    StaticImportDesc::Table(tt),
                ));
            }
            _ => {
                return Err(AotError::UnsupportedImportKind {
                    module: imp.module.clone(),
                    name: imp.name.clone(),
                });
            }
        }
    }

    let identity_funcs: Vec<u32> = (0..validated.func_types().len() as u32).collect();
    let mut folded_globals: Vec<ValSlot> = Vec::with_capacity(module.globals.len());
    for g in &module.globals {
        let init = eval_const_expr_slot(&g.init, &folded_globals, &identity_funcs);
        folded_globals.push(init);
    }

    let folded_tables: Vec<RawVal> = module
        .tables
        .iter()
        .map(|td| match &td.init {
            Some(expr) => eval_const_expr_slot(expr, &folded_globals, &identity_funcs).as_raw(),
            None => RawVal::NULL_REF,
        })
        .collect();

    let exports: Vec<(&str, ExportKind, u32)> = module
        .exports
        .iter()
        .map(|e| (e.name.as_str(), e.kind, e.index))
        .collect();
    let mut export_name_order: Vec<u32> = (0..exports.len() as u32).collect();
    export_name_order.sort_unstable_by_key(|&idx| exports[idx as usize].0);

    let mut active_elems: Vec<(u32, u64, Vec<RawVal>)> = Vec::new();
    let mut passive_elems: Vec<Option<Vec<RawVal>>> = Vec::with_capacity(module.elements.len());
    for seg in &module.elements {
        let values: Vec<RawVal> = match &seg.items {
            ElemItems::FuncIndices(idxs) => idxs.iter().map(|&i| RawVal(u64::from(i))).collect(),
            ElemItems::Exprs(exprs) => exprs
                .iter()
                .map(|e| eval_const_expr_slot(e, &folded_globals, &identity_funcs).as_raw())
                .collect(),
        };
        match &seg.mode {
            ElemMode::Active { table_idx, offset } => {
                let raw_off =
                    eval_const_expr_slot(offset, &folded_globals, &identity_funcs).as_u64();
                let off = if validated.tables()[*table_idx as usize].limits.is_64 {
                    raw_off
                } else {
                    u64::from(raw_off as u32)
                };
                active_elems.push((*table_idx, off, values));
                passive_elems.push(None);
            }
            ElemMode::Passive => passive_elems.push(Some(values)),
            ElemMode::Declarative => passive_elems.push(None),
        }
    }

    let mut data_blob: Vec<u8> = Vec::new();
    let mut active_data: Vec<(u32, u64, usize, usize)> = Vec::new();
    let mut passive_data: Vec<Option<(usize, usize)>> = Vec::with_capacity(module.data.len());
    for seg in &module.data {
        let start = data_blob.len();
        let len = seg.data.len();
        data_blob.extend_from_slice(&seg.data);
        match &seg.mode {
            DataMode::Active { mem_idx, offset } => {
                let raw_off =
                    eval_const_expr_slot(offset, &folded_globals, &identity_funcs).as_u64();
                let off = if validated.memories()[*mem_idx as usize].limits.is_64 {
                    raw_off
                } else {
                    u64::from(raw_off as u32)
                };
                active_data.push((*mem_idx, off, start, len));
                passive_data.push(None);
            }
            DataMode::Passive => passive_data.push(Some((start, len))),
        }
    }

    let max_params = module
        .types
        .iter()
        .filter_map(|t| t.as_func().map(|ft| ft.params.len()))
        .max()
        .unwrap_or(0)
        .max(crate::runtime::MIN_CALL_ARGS_SLOTS);
    let max_results = module
        .types
        .iter()
        .filter_map(|t| t.as_func().map(|ft| ft.results.len()))
        .max()
        .unwrap_or(0)
        .max(crate::runtime::MIN_CALL_RETS_SLOTS);

    Ok(FoldedAotModule {
        static_imports,
        folded_globals,
        folded_tables,
        exports,
        export_name_order,
        active_elems,
        passive_elems,
        data_blob,
        active_data,
        passive_data,
        max_params,
        max_results,
    })
}

fn emit_asm_sections(
    src: &mut String,
    name: &str,
    pic: &PicCompilation,
    code_bin_str: &str,
    data_bin_str: &str,
) -> Result<String, AotError> {
    let code_sym = format!("__shoken_builtin_{name}_code");
    let code_bin_escaped = escape_asm_string(code_bin_str)?;
    writeln!(src, "::core::arch::global_asm!(").unwrap();
    writeln!(
        src,
        "    \".pushsection .text.shoken_builtin_{name},\\\"ax\\\",@progbits\","
    )
    .unwrap();
    writeln!(src, "    \".balign 16\",").unwrap();
    writeln!(src, "    \".globl {code_sym}\",").unwrap();
    writeln!(src, "    \".hidden {code_sym}\",").unwrap();
    writeln!(src, "    \"{code_sym}:\",").unwrap();
    if pic.code.is_empty() {
        writeln!(src, "    \".byte 0xcc\",").unwrap();
    } else {
        writeln!(src, "    \".incbin \\\"{code_bin_escaped}\\\"\",").unwrap();
    }
    writeln!(src, "    \".size {code_sym}, . - {code_sym}\",").unwrap();
    writeln!(src, "    \".popsection\",").unwrap();
    writeln!(src, ");").unwrap();

    let code_arr_len = pic.code.len().max(1);
    writeln!(src, "unsafe extern \"C\" {{").unwrap();
    writeln!(src, "    static {code_sym}: [u8; {code_arr_len}];").unwrap();
    writeln!(src, "}}").unwrap();
    writeln!(
        src,
        "static DATA_BLOB: &[u8] = include_bytes!({data_bin_str:?});"
    )
    .unwrap();
    Ok(code_sym)
}

fn emit_metadata_tables(
    src: &mut String,
    validated: &ValidatedModule,
    pic: &PicCompilation,
    folded: &FoldedAotModule<'_>,
) -> Result<(), AotError> {
    writeln!(src, "static FUNC_OFFSETS: &[u32] = &[").unwrap();
    for chunk in pic.func_offsets.chunks(16) {
        write!(src, "    ").unwrap();
        for off in chunk {
            let off_u32 = u32::try_from(off.as_usize())
                .map_err(|_| CompileError::LimitExceeded("AOT code offset exceeds u32::MAX"))?;
            write!(src, "{off_u32},").unwrap();
        }
        writeln!(src).unwrap();
    }
    writeln!(src, "];").unwrap();

    let module = validated.module();
    writeln!(src, "static TYPES: &[::shoken::aot::StaticFuncType] = &[").unwrap();
    for st in &module.types {
        let ft = st
            .as_func()
            .expect("check_aot_support ensures function-only types");
        write!(src, "    ::shoken::aot::StaticFuncType {{ params: &[").unwrap();
        for p in &ft.params {
            write!(src, "{}, ", fmt_val_type(*p)).unwrap();
        }
        write!(src, "], results: &[").unwrap();
        for r in &ft.results {
            write!(src, "{}, ", fmt_val_type(*r)).unwrap();
        }
        writeln!(src, "] }},").unwrap();
    }
    writeln!(src, "];").unwrap();

    writeln!(src, "static FUNC_TYPES: &[u32] = &[").unwrap();
    for &ti in validated.func_types() {
        write!(src, "{ti}, ").unwrap();
    }
    writeln!(src, "];").unwrap();

    writeln!(src, "static IMPORTS: &[::shoken::aot::StaticImport] = &[").unwrap();
    for (m, n, desc) in &folded.static_imports {
        match desc {
            StaticImportDesc::Func(ty_idx) => {
                writeln!(
                    src,
                    "    ::shoken::aot::StaticImport {{ module: {m:?}, name: {n:?}, desc: ::shoken::aot::StaticImportDesc::Func({ty_idx}) }},"
                )
                .unwrap();
            }
            StaticImportDesc::Memory(mt) => {
                writeln!(
                    src,
                    "    ::shoken::aot::StaticImport {{ module: {m:?}, name: {n:?}, desc: ::shoken::aot::StaticImportDesc::Memory(::shoken::binary::MemType {{ limits: ::shoken::binary::Limits {{ is_64: {}, min: {}u64, max: {:?} }} }}) }},",
                    mt.limits.is_64, mt.limits.min, mt.limits.max
                )
                .unwrap();
            }
            StaticImportDesc::Table(tt) => {
                writeln!(
                    src,
                    "    ::shoken::aot::StaticImport {{ module: {m:?}, name: {n:?}, desc: ::shoken::aot::StaticImportDesc::Table(::shoken::binary::TableType {{ elem_type: {}, limits: ::shoken::binary::Limits {{ is_64: {}, min: {}u64, max: {:?} }} }}) }},",
                    fmt_ref_type(tt.elem_type),
                    tt.limits.is_64,
                    tt.limits.min,
                    tt.limits.max
                )
                .unwrap();
            }
        }
    }
    writeln!(src, "];").unwrap();

    writeln!(src, "static EXPORTS: &[::shoken::aot::StaticExport] = &[").unwrap();
    for (n, kind, idx) in &folded.exports {
        writeln!(
            src,
            "    ::shoken::aot::StaticExport {{ name: {n:?}, kind: {}, index: {idx} }},",
            fmt_export_kind(*kind)
        )
        .unwrap();
    }
    writeln!(src, "];").unwrap();

    writeln!(src, "static EXPORT_NAME_ORDER: &[u32] = &[").unwrap();
    for &idx in &folded.export_name_order {
        write!(src, "{idx}, ").unwrap();
    }
    writeln!(src, "];").unwrap();

    writeln!(src, "static MEMORIES: &[::shoken::binary::MemType] = &[").unwrap();
    for mt in &module.memories {
        writeln!(
            src,
            "    ::shoken::binary::MemType {{ limits: ::shoken::binary::Limits {{ is_64: {}, min: {}u64, max: {:?} }} }},",
            mt.limits.is_64, mt.limits.min, mt.limits.max
        )
        .unwrap();
    }
    writeln!(src, "];").unwrap();

    writeln!(src, "static TABLES: &[::shoken::aot::StaticTable] = &[").unwrap();
    for (td, init) in module.tables.iter().zip(folded.folded_tables.iter()) {
        writeln!(
            src,
            "    ::shoken::aot::StaticTable {{ ty: ::shoken::binary::TableType {{ elem_type: {}, limits: ::shoken::binary::Limits {{ is_64: {}, min: {}u64, max: {:?} }} }}, init: ::shoken::aot::RawVal({:#x}u64) }},",
            fmt_ref_type(td.ty.elem_type),
            td.ty.limits.is_64,
            td.ty.limits.min,
            td.ty.limits.max,
            init.as_u64()
        )
        .unwrap();
    }
    writeln!(src, "];").unwrap();

    writeln!(src, "static TAGS: &[u32] = &[").unwrap();
    for tt in &module.tags {
        write!(src, "{}, ", tt.type_idx).unwrap();
    }
    writeln!(src, "];").unwrap();

    writeln!(
        src,
        "static TRY_TABLES: &[::shoken::aot::TryTableEntry] = &["
    )
    .unwrap();
    for entry in &pic.try_tables {
        writeln!(
            src,
            "    ::shoken::aot::TryTableEntry {{ start_pc: {}, end_pc: {}, frame_bytes: {}, clause_start: {}, clause_len: {}, parent: {} }},",
            entry.start_pc,
            entry.end_pc,
            entry.frame_bytes,
            entry.clause_start,
            entry.clause_len,
            entry.parent
        )
        .unwrap();
    }
    writeln!(src, "];").unwrap();

    writeln!(src, "static TRY_SPANS: &[::shoken::aot::TrySpan] = &[").unwrap();
    for span in &pic.try_spans {
        writeln!(
            src,
            "    ::shoken::aot::TrySpan {{ start_pc: {}, end_pc: {}, entry_idx: {} }},",
            span.start_pc, span.end_pc, span.entry_idx
        )
        .unwrap();
    }
    writeln!(src, "];").unwrap();

    writeln!(
        src,
        "static CATCH_CLAUSES: &[::shoken::aot::CompiledCatchClause] = &["
    )
    .unwrap();
    for clause in &pic.catch_clauses {
        writeln!(
            src,
            "    ::shoken::aot::CompiledCatchClause {{ kind: {}, tag_idx: {}, handler_pc: {}, dst_base_off: {}, slot_stride: {} }},",
            fmt_catch_kind(clause.kind),
            clause.tag_idx,
            clause.handler_pc,
            clause.dst_base_off,
            clause.slot_stride
        )
        .unwrap();
    }
    writeln!(src, "];").unwrap();

    writeln!(src, "static CLIF_DELTAS: &[i32] = &[").unwrap();
    for &d in &pic.clif_deltas {
        write!(src, "{d},").unwrap();
    }
    writeln!(src, "];").unwrap();

    if pic.traps.is_empty() {
        writeln!(src, "static TRAPS: &[::shoken::aot::TrapSite] = &[];").unwrap();
    } else {
        writeln!(
            src,
            "const fn _ts(p: u32, c: u8) -> ::shoken::aot::TrapSite {{ ::shoken::aot::TrapSite::new(p, c) }}"
        )
        .unwrap();
        writeln!(src, "static TRAPS: &[::shoken::aot::TrapSite] = &[").unwrap();
        for chunk in pic.traps.chunks(16) {
            write!(src, "    ").unwrap();
            for t in chunk {
                write!(src, "_ts({},{}),", t.pc_off, t.trap_code).unwrap();
            }
            writeln!(src).unwrap();
        }
        writeln!(src, "];").unwrap();
    }

    writeln!(
        src,
        "static STACK_MAPS: &[::shoken::aot::StackMapEntry] = &["
    )
    .unwrap();
    for sm in &pic.stack_maps {
        writeln!(
            src,
            "    ::shoken::aot::StackMapEntry {{ ret_pc: {}, off_start: {}, off_len: {} }},",
            sm.ret_pc, sm.off_start, sm.off_len
        )
        .unwrap();
    }
    writeln!(src, "];").unwrap();

    writeln!(src, "static STACK_MAP_OFFSETS: &[i32] = &[").unwrap();
    for &off in &pic.stack_map_offsets {
        write!(src, "{off}, ").unwrap();
    }
    writeln!(src, "];").unwrap();

    writeln!(src, "static GLOBALS: &[::shoken::aot::StaticGlobal] = &[").unwrap();
    for (g, init) in module.globals.iter().zip(folded.folded_globals.iter()) {
        writeln!(
            src,
            "    ::shoken::aot::StaticGlobal {{ val_type: {}, mutable: {}, init: ::shoken::aot::ValSlot::new({:#x}u64, {:#x}u64) }},",
            fmt_val_type(g.ty.val_type),
            g.ty.mutable,
            init.lo,
            init.hi
        )
        .unwrap();
    }
    writeln!(src, "];").unwrap();

    writeln!(
        src,
        "static ACTIVE_ELEMS: &[::shoken::aot::StaticActiveElem] = &["
    )
    .unwrap();
    for (tidx, off, vals) in &folded.active_elems {
        write!(
            src,
            "    ::shoken::aot::StaticActiveElem {{ table_idx: {tidx}, offset: {off}, values: &["
        )
        .unwrap();
        for v in vals {
            write!(src, "::shoken::aot::RawVal({:#x}u64), ", v.as_u64()).unwrap();
        }
        writeln!(src, "] }},").unwrap();
    }
    writeln!(src, "];").unwrap();

    writeln!(
        src,
        "static PASSIVE_ELEMS: &[Option<&'static [::shoken::aot::RawVal]>] = &["
    )
    .unwrap();
    for opt in &folded.passive_elems {
        match opt {
            None => writeln!(src, "    None,").unwrap(),
            Some(vals) => {
                write!(src, "    Some(&[").unwrap();
                for v in vals {
                    write!(src, "::shoken::aot::RawVal({:#x}u64), ", v.as_u64()).unwrap();
                }
                writeln!(src, "]),").unwrap();
            }
        }
    }
    writeln!(src, "];").unwrap();

    writeln!(
        src,
        "static ACTIVE_DATA: &[::shoken::aot::StaticActiveData] = &["
    )
    .unwrap();
    for (midx, off, start, len) in &folded.active_data {
        writeln!(
            src,
            "    ::shoken::aot::StaticActiveData {{ mem_idx: {midx}, offset: {off}, range: ::shoken::aot::StaticDataRange {{ start: {start}, len: {len} }} }},"
        )
        .unwrap();
    }
    writeln!(src, "];").unwrap();

    writeln!(
        src,
        "static PASSIVE_DATA: &[Option<::shoken::aot::StaticDataRange>] = &["
    )
    .unwrap();
    for opt in &folded.passive_data {
        match opt {
            None => writeln!(src, "    None,").unwrap(),
            Some((start, len)) => writeln!(
                src,
                "    Some(::shoken::aot::StaticDataRange {{ start: {start}, len: {len} }}),"
            )
            .unwrap(),
        }
    }
    writeln!(src, "];").unwrap();
    Ok(())
}

fn emit_static_module_descriptor(
    src: &mut String,
    code_sym: &str,
    pic: &PicCompilation,
    start: Option<u32>,
    max_params: usize,
    max_results: usize,
) {
    writeln!(
        src,
        "pub static STATIC_MODULE: ::shoken::aot::StaticModuleData = ::shoken::aot::StaticModuleData {{"
    )
    .unwrap();
    writeln!(src, "    abi_version: {:#x}u64,", AOT_ABI_VERSION).unwrap();
    writeln!(src, "    code_start: (&raw const {code_sym}).cast::<u8>(),").unwrap();
    writeln!(src, "    code_len: {},", pic.code.len()).unwrap();
    writeln!(src, "    func_offsets: FUNC_OFFSETS,").unwrap();
    writeln!(src, "    clif_deltas: CLIF_DELTAS,").unwrap();
    writeln!(src, "    traps: TRAPS,").unwrap();
    writeln!(src, "    fuel_in_r13: {},", pic.fuel_in_r13).unwrap();
    writeln!(src, "    epoch_preemption: {},", pic.epoch_preemption).unwrap();
    writeln!(src, "    types: TYPES,").unwrap();
    writeln!(src, "    func_types: FUNC_TYPES,").unwrap();
    writeln!(src, "    imports: IMPORTS,").unwrap();
    writeln!(src, "    exports: EXPORTS,").unwrap();
    writeln!(src, "    export_name_order: EXPORT_NAME_ORDER,").unwrap();
    writeln!(src, "    memories: MEMORIES,").unwrap();
    writeln!(src, "    tables: TABLES,").unwrap();
    writeln!(src, "    tags: TAGS,").unwrap();
    writeln!(src, "    globals: GLOBALS,").unwrap();
    writeln!(src, "    try_tables: TRY_TABLES,").unwrap();
    writeln!(src, "    try_spans: TRY_SPANS,").unwrap();
    writeln!(src, "    catch_clauses: CATCH_CLAUSES,").unwrap();
    writeln!(src, "    stack_maps: STACK_MAPS,").unwrap();
    writeln!(src, "    stack_map_offsets: STACK_MAP_OFFSETS,").unwrap();
    writeln!(src, "    active_elems: ACTIVE_ELEMS,").unwrap();
    writeln!(src, "    passive_elems: PASSIVE_ELEMS,").unwrap();
    writeln!(src, "    data_blob: DATA_BLOB,").unwrap();
    writeln!(src, "    active_data: ACTIVE_DATA,").unwrap();
    writeln!(src, "    passive_data: PASSIVE_DATA,").unwrap();
    writeln!(src, "    start: {start:?},").unwrap();
    writeln!(src, "    max_params: {max_params},").unwrap();
    writeln!(src, "    max_results: {max_results},").unwrap();
    writeln!(src, "}};").unwrap();

    writeln!(
        src,
        "/// Returns the compiled-in [`::shoken::Module`] with zero cold-start compilation."
    )
    .unwrap();
    writeln!(
        src,
        "pub fn compiled_module() -> ::std::sync::Arc<::shoken::Module> {{"
    )
    .unwrap();
    writeln!(
        src,
        "    static CACHED: ::std::sync::OnceLock<::std::sync::Arc<::shoken::Module>> = ::std::sync::OnceLock::new();"
    )
    .unwrap();
    writeln!(src, "    ::std::sync::Arc::clone(CACHED.get_or_init(|| {{").unwrap();
    writeln!(
        src,
        "        // SAFETY: Generated `.text` and `.rodata` symbols are linked into this binary."
    )
    .unwrap();
    writeln!(
        src,
        "        // SAFETY: `STATIC_MODULE` was emitted by `shoken::aot::emit_builtin` with matching ABI."
    )
    .unwrap();
    writeln!(
        src,
        "        unsafe {{ ::shoken::Module::from_static(&STATIC_MODULE) }}"
    )
    .unwrap();
    writeln!(
        src,
        "            .expect(\"compiled-in shoken AOT module matches runtime ABI\")"
    )
    .unwrap();
    writeln!(src, "    }}))").unwrap();
    writeln!(src, "}}").unwrap();
}

/// Same as [`emit_builtin_from_bytes`] with explicit [`CompileConfig`] budgets.
pub fn emit_builtin_from_bytes_with_config(
    name: &str,
    wasm_bytes: &[u8],
    out_dir: impl AsRef<Path>,
    config: CompileConfig,
) -> Result<PathBuf, AotError> {
    validate_name(name)?;
    let decoded =
        decode_module_with_config(wasm_bytes, config.decode).map_err(CompileError::Decode)?;
    let validated =
        validate_module_with_config(decoded, config.decode).map_err(CompileError::Validate)?;
    check_aot_support(&validated)?;
    let pic = if can_compile_with_cranelift(&validated) {
        crate::cranelift::compile_to_pic_cranelift_unchecked(&validated, config)?
    } else {
        compile_to_pic(&validated, config)?
    };
    pic.verify(validated.num_imported_funcs())
        .map_err(CompileError::Verify)?;
    let folded = fold_aot_module(&validated)?;

    let out_dir = out_dir.as_ref();
    fs::create_dir_all(out_dir)?;
    let code_bin_path = out_dir.join(format!("shoken_builtin_{name}_code.bin"));
    let data_bin_path = out_dir.join(format!("shoken_builtin_{name}_data.bin"));
    let rs_path = out_dir.join(format!("shoken_builtin_{name}.rs"));

    fs::write(&code_bin_path, &pic.code)?;
    fs::write(&data_bin_path, &folded.data_blob)?;

    let code_bin_str = code_bin_path.to_str().ok_or_else(|| {
        AotError::Io(std::io::Error::new(
            std::io::ErrorKind::InvalidInput,
            "non-UTF-8 out_dir path",
        ))
    })?;
    let data_bin_str = data_bin_path.to_str().ok_or_else(|| {
        AotError::Io(std::io::Error::new(
            std::io::ErrorKind::InvalidInput,
            "non-UTF-8 out_dir path",
        ))
    })?;

    let mut src = String::with_capacity(8192);
    writeln!(
        src,
        "// Auto-generated by shoken::aot::emit_builtin — do not edit."
    )
    .unwrap();
    // Embed a content hash of the `.incbin` code blob so `rustc`'s incremental
    // compilation invalidates this generated Rust source whenever code bytes change.
    let code_hash = pic.code.iter().fold(0xcbf2_9ce4_8422_2325u64, |acc, &b| {
        fnv_mix(acc, u64::from(b))
    });
    writeln!(src, "#[allow(dead_code)]").unwrap();
    writeln!(src, "const _AOT_NAME: &str = {name:?};").unwrap();
    writeln!(src, "#[allow(dead_code)]").unwrap();
    writeln!(src, "const _AOT_CODE_HASH: u64 = {code_hash:#018x}u64;").unwrap();

    let code_sym = emit_asm_sections(&mut src, name, &pic, code_bin_str, data_bin_str)?;
    emit_metadata_tables(&mut src, &validated, &pic, &folded)?;
    emit_static_module_descriptor(
        &mut src,
        &code_sym,
        &pic,
        validated.module().start,
        folded.max_params,
        folded.max_results,
    );

    fs::write(&rs_path, src)?;
    Ok(rs_path)
}

fn validate_name(name: &str) -> Result<(), AotError> {
    if name.is_empty()
        || !name.bytes().all(|b| b.is_ascii_alphanumeric() || b == b'_')
        || name.as_bytes()[0].is_ascii_digit()
    {
        return Err(AotError::InvalidName(name.to_owned()));
    }
    Ok(())
}

/// Rejects WasmGC, rec-group/subtyping, and typed-funcref modules in static
/// AOT artifacts (which only serialize flat final function signatures).
fn check_aot_support(validated: &crate::validate::ValidatedModule) -> Result<(), AotError> {
    use crate::binary::{HeapType, Instr, RefType};

    let is_legacy_ref =
        |rt: RefType| rt == RefType::FUNCREF || rt == RefType::EXTERNREF || rt == RefType::EXNREF;
    let is_legacy_val = |vt: ValType| match vt {
        ValType::Ref(rt) => is_legacy_ref(rt),
        _ => true,
    };
    let has_gc_instr = |instrs: &[Instr]| {
        instrs.iter().any(|i| {
            matches!(
                i,
                Instr::CallRef(_)
                    | Instr::ReturnCallRef(_)
                    | Instr::RefEq
                    | Instr::RefAsNonNull
                    | Instr::BrOnNull(_)
                    | Instr::BrOnNonNull(_)
                    | Instr::Gc(_)
            ) || matches!(
                i,
                Instr::RefNull(ht) if !matches!(ht, HeapType::Func | HeapType::Extern | HeapType::Exn)
            ) || matches!(
                i,
                Instr::Block(crate::binary::BlockType::Val(vt))
                    | Instr::Loop(crate::binary::BlockType::Val(vt))
                    | Instr::If(crate::binary::BlockType::Val(vt))
                    | Instr::Select(Some(vt))
                    if !is_legacy_val(*vt)
            )
        })
    };

    let module = validated.module();
    if module.rec_groups.iter().any(|rg| rg.types.len() != 1) {
        return Err(AotError::UnsupportedFeature("WasmGC / typed references"));
    }
    for st in &module.types {
        if !st.is_final || !st.supers.is_empty() {
            return Err(AotError::UnsupportedFeature("WasmGC / typed references"));
        }
        let Some(ft) = st.as_func() else {
            return Err(AotError::UnsupportedFeature("WasmGC / typed references"));
        };
        if !ft
            .params
            .iter()
            .chain(ft.results.iter())
            .all(|&t| is_legacy_val(t))
        {
            return Err(AotError::UnsupportedFeature("WasmGC / typed references"));
        }
    }
    for tt in validated.tables() {
        if !is_legacy_ref(tt.elem_type) {
            return Err(AotError::UnsupportedFeature("WasmGC / typed references"));
        }
    }
    for gt in validated.globals() {
        if !is_legacy_val(gt.val_type) {
            return Err(AotError::UnsupportedFeature("WasmGC / typed references"));
        }
    }
    for elem in &module.elements {
        if !is_legacy_ref(elem.elem_type) && elem.elem_type != RefType::new(false, HeapType::Func) {
            return Err(AotError::UnsupportedFeature("WasmGC / typed references"));
        }
        if let ElemItems::Exprs(exprs) = &elem.items
            && exprs.iter().any(|e| has_gc_instr(e))
        {
            return Err(AotError::UnsupportedFeature("WasmGC / typed references"));
        }
    }
    for g in &module.globals {
        if has_gc_instr(&g.init) {
            return Err(AotError::UnsupportedFeature("WasmGC / typed references"));
        }
    }
    for td in &module.tables {
        if let Some(init) = &td.init
            && has_gc_instr(init)
        {
            return Err(AotError::UnsupportedFeature("WasmGC / typed references"));
        }
    }
    for body in &module.codes {
        if !body.locals.iter().all(|&t| is_legacy_val(t)) || has_gc_instr(&body.body) {
            return Err(AotError::UnsupportedFeature("WasmGC / typed references"));
        }
    }
    Ok(())
}

fn escape_asm_string(s: &str) -> Result<String, AotError> {
    let mut out = String::with_capacity(s.len());
    for ch in s.chars() {
        if ch.is_control() {
            return Err(AotError::Io(std::io::Error::new(
                std::io::ErrorKind::InvalidInput,
                "control character in AOT out_dir path",
            )));
        }
        match ch {
            // Double-escape backslashes (Rust string literal -> GAS string literal)
            // and escape braces (parsed by `global_asm!` template formatting).
            '\\' => out.push_str("\\\\\\\\"),
            '"' => out.push_str("\\\\\\\""),
            '{' => out.push_str("{{"),
            '}' => out.push_str("}}"),
            c => out.push(c),
        }
    }
    Ok(out)
}

fn fmt_heap_type(ht: crate::binary::HeapType) -> String {
    use crate::binary::HeapType;
    match ht {
        HeapType::Func => "::shoken::binary::HeapType::Func".to_owned(),
        HeapType::Extern => "::shoken::binary::HeapType::Extern".to_owned(),
        HeapType::Exn => "::shoken::binary::HeapType::Exn".to_owned(),
        HeapType::Any => "::shoken::binary::HeapType::Any".to_owned(),
        HeapType::Eq => "::shoken::binary::HeapType::Eq".to_owned(),
        HeapType::I31 => "::shoken::binary::HeapType::I31".to_owned(),
        HeapType::Struct => "::shoken::binary::HeapType::Struct".to_owned(),
        HeapType::Array => "::shoken::binary::HeapType::Array".to_owned(),
        HeapType::None => "::shoken::binary::HeapType::None".to_owned(),
        HeapType::NoFunc => "::shoken::binary::HeapType::NoFunc".to_owned(),
        HeapType::NoExtern => "::shoken::binary::HeapType::NoExtern".to_owned(),
        HeapType::NoExn => "::shoken::binary::HeapType::NoExn".to_owned(),
        HeapType::Concrete(idx) => format!("::shoken::binary::HeapType::Concrete({idx}u32)"),
    }
}

fn fmt_ref_type(rt: crate::binary::RefType) -> String {
    format!(
        "::shoken::binary::RefType::new({}, {})",
        rt.nullable,
        fmt_heap_type(rt.heap)
    )
}

fn fmt_val_type(ty: ValType) -> String {
    match ty {
        ValType::I32 => "::shoken::binary::ValType::I32".to_owned(),
        ValType::I64 => "::shoken::binary::ValType::I64".to_owned(),
        ValType::F32 => "::shoken::binary::ValType::F32".to_owned(),
        ValType::F64 => "::shoken::binary::ValType::F64".to_owned(),
        ValType::V128 => "::shoken::binary::ValType::V128".to_owned(),
        ValType::Ref(rt) => format!("::shoken::binary::ValType::Ref({})", fmt_ref_type(rt)),
    }
}

fn fmt_export_kind(k: ExportKind) -> &'static str {
    match k {
        ExportKind::Func => "::shoken::binary::ExportKind::Func",
        ExportKind::Table => "::shoken::binary::ExportKind::Table",
        ExportKind::Memory => "::shoken::binary::ExportKind::Memory",
        ExportKind::Global => "::shoken::binary::ExportKind::Global",
        ExportKind::Tag => "::shoken::binary::ExportKind::Tag",
    }
}

fn fmt_catch_kind(k: CatchKind) -> &'static str {
    match k {
        CatchKind::Catch => "::shoken::aot::CatchKind::Catch",
        CatchKind::CatchRef => "::shoken::aot::CatchKind::CatchRef",
        CatchKind::CatchAll => "::shoken::aot::CatchKind::CatchAll",
        CatchKind::CatchAllRef => "::shoken::aot::CatchKind::CatchAllRef",
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::binary::DecodeConfig;
    use crate::compile::CompiledModule;
    use crate::memory::CodeArena;
    use crate::runtime::{Imports, Instance, InstanceConfig, Val};

    #[test]
    fn emit_builtin_generates_pic_code_data_and_sorted_exports() {
        // Minimal valid WASM binary exporting `add(i32, i32) -> i32`.
        let wasm: &[u8] = &[
            0x00, 0x61, 0x73, 0x6d, 0x01, 0x00, 0x00, 0x00, // magic + version
            0x01, 0x07, 0x01, 0x60, 0x02, 0x7f, 0x7f, 0x01, 0x7f, // type 0: (i32,i32)->i32
            0x03, 0x02, 0x01, 0x00, // func 0 -> type 0
            0x07, 0x07, 0x01, 0x03, b'a', b'd', b'd', 0x00, 0x00, // export "add" -> func 0
            0x0a, 0x09, 0x01, 0x07, 0x00, 0x20, 0x00, 0x20, 0x01, 0x6a, 0x0b, // local.get 0+1
        ];
        let tmp = std::env::temp_dir().join(format!("shoken-aot-test-{}", std::process::id()));
        let _ = fs::remove_dir_all(&tmp);
        let rs_path = emit_builtin_from_bytes("sample_add", wasm, &tmp).expect("emit_builtin");
        let rs = fs::read_to_string(&rs_path).expect("read generated rs");
        assert!(rs.contains(".pushsection .text.shoken_builtin_sample_add"));
        assert!(!rs.contains(".data.rel.ro"));
        assert!(rs.contains("static FUNC_OFFSETS: &[u32]"));
        assert!(rs.contains("STATIC_MODULE"));
        assert!(rs.contains("name: \"add\""));
        assert!(tmp.join("shoken_builtin_sample_add_code.bin").exists());
        assert!(tmp.join("shoken_builtin_sample_add_data.bin").exists());
        let _ = fs::remove_dir_all(&tmp);

        // Invalid module names are rejected cleanly.
        assert!(matches!(
            emit_builtin_from_bytes("bad-name", wasm, std::env::temp_dir()),
            Err(AotError::InvalidName(_))
        ));
        assert!(matches!(
            emit_builtin_from_bytes("1digit", wasm, std::env::temp_dir()),
            Err(AotError::InvalidName(_))
        ));
    }

    #[test]
    fn static_module_executes_identically_to_dynamic_and_checks_abi_version() {
        let wasm: &[u8] = &[
            0x00, 0x61, 0x73, 0x6d, 0x01, 0x00, 0x00, 0x00, // magic + version
            0x01, 0x07, 0x01, 0x60, 0x02, 0x7f, 0x7f, 0x01, 0x7f, // (i32, i32) -> i32
            0x03, 0x02, 0x01, 0x00, // func 0
            0x07, 0x07, 0x01, 0x03, b'a', b'd', b'd', 0x00, 0x00, // export "add"
            0x0a, 0x09, 0x01, 0x07, 0x00, 0x20, 0x00, 0x20, 0x01, 0x6a, 0x0b,
        ];
        let vm = validate_module_with_config(
            decode_module_with_config(wasm, DecodeConfig::default()).unwrap(),
            DecodeConfig::default(),
        )
        .unwrap();
        let pic = compile_to_pic(&vm, CompileConfig::default()).unwrap();
        // Publish PIC bytes once into a leaked `'static` RX arena to simulate ELF `.text`.
        let arena: &'static CodeArena = Box::leak(Box::new(CodeArena::publish(&pic.code).unwrap()));
        let offsets: &'static [u32] = Box::leak(
            pic.func_offsets
                .iter()
                .map(|off| u32::try_from(off.as_usize()).unwrap())
                .collect::<Vec<_>>()
                .into_boxed_slice(),
        );
        static TYPES: &[StaticFuncType] = &[StaticFuncType {
            params: &[ValType::I32, ValType::I32],
            results: &[ValType::I32],
        }];
        static FUNC_TYPES: &[u32] = &[0];
        static EXPORTS: &[StaticExport] = &[StaticExport {
            name: "add",
            kind: ExportKind::Func,
            index: 0,
        }];

        let static_data: &'static StaticModuleData = Box::leak(Box::new(StaticModuleData {
            abi_version: AOT_ABI_VERSION,
            code_start: arena.base(),
            code_len: arena.code_len(),
            func_offsets: offsets,
            clif_deltas: &[],
            traps: &[],
            fuel_in_r13: true,
            epoch_preemption: false,
            types: TYPES,
            func_types: FUNC_TYPES,
            imports: &[],
            exports: EXPORTS,
            export_name_order: &[0],
            memories: &[],
            tables: &[],
            tags: &[],
            globals: &[],
            try_tables: &[],
            try_spans: &[],
            catch_clauses: &[],
            stack_maps: &[],
            stack_map_offsets: &[],
            active_elems: &[],
            passive_elems: &[],
            data_blob: &[],
            active_data: &[],
            passive_data: &[],
            start: None,
            max_params: 6,
            max_results: 4,
        }));

        // SAFETY: `static_data` is a freshly constructed valid `StaticModuleData` fixture.
        let compiled =
            unsafe { CompiledModule::from_static(static_data) }.expect("valid static module");
        assert!(compiled.is_static());
        let mut inst =
            Instance::instantiate(compiled, &Imports::new(), InstanceConfig::default()).unwrap();
        assert_eq!(
            inst.call("add", &[Val::I32(19), Val::I32(23)]),
            Ok(vec![Val::I32(42)])
        );

        // Corrupted ABI version must fail explicitly.
        let bad_data: &'static StaticModuleData = Box::leak(Box::new(StaticModuleData {
            abi_version: AOT_ABI_VERSION ^ 1,
            code_start: arena.base(),
            code_len: arena.code_len(),
            func_offsets: offsets,
            clif_deltas: &[],
            traps: &[],
            fuel_in_r13: true,
            epoch_preemption: false,
            types: TYPES,
            func_types: FUNC_TYPES,
            imports: &[],
            exports: EXPORTS,
            export_name_order: &[0],
            memories: &[],
            tables: &[],
            tags: &[],
            globals: &[],
            try_tables: &[],
            try_spans: &[],
            catch_clauses: &[],
            stack_maps: &[],
            stack_map_offsets: &[],
            active_elems: &[],
            passive_elems: &[],
            data_blob: &[],
            active_data: &[],
            passive_data: &[],
            start: None,
            max_params: 6,
            max_results: 4,
        }));
        assert!(matches!(
            // SAFETY: `bad_data` is a valid `'static` descriptor intentionally testing ABI mismatch.
            unsafe { CompiledModule::from_static(bad_data) },
            Err(CompileError::AbiVersionMismatch { .. })
        ));

        // Out-of-bounds function offset must fail explicitly.
        let oob_offsets: &'static [u32] = Box::leak(Box::new([arena.code_len() as u32]));
        let oob_data: &'static StaticModuleData = Box::leak(Box::new(StaticModuleData {
            abi_version: AOT_ABI_VERSION,
            code_start: arena.base(),
            code_len: arena.code_len(),
            func_offsets: oob_offsets,
            clif_deltas: &[],
            traps: &[],
            fuel_in_r13: true,
            epoch_preemption: false,
            types: TYPES,
            func_types: FUNC_TYPES,
            imports: &[],
            exports: EXPORTS,
            export_name_order: &[0],
            memories: &[],
            tables: &[],
            tags: &[],
            globals: &[],
            try_tables: &[],
            try_spans: &[],
            catch_clauses: &[],
            stack_maps: &[],
            stack_map_offsets: &[],
            active_elems: &[],
            passive_elems: &[],
            data_blob: &[],
            active_data: &[],
            passive_data: &[],
            start: None,
            max_params: 6,
            max_results: 4,
        }));
        assert!(matches!(
            // SAFETY: `oob_data` is a valid `'static` descriptor intentionally testing offset bounds.
            unsafe { CompiledModule::from_static(oob_data) },
            Err(CompileError::LimitExceeded(_))
        ));
    }
}
