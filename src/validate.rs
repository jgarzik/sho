//! WebAssembly module validator.
//!
//! Enforces static type safety, index bounds, alignment limits, mutability,
//! stack-polymorphic unreachable control flow, and multi-value block rules
//! before any machine code is emitted. Produces [`ValidatedModule`] metadata
//! including each function's maximum operand stack depth for fixed-frame JIT
//! compilation.

use std::collections::{HashMap, HashSet};
use std::fmt;

use crate::binary::{
    BlockType, CatchClause, DataMode, DecodeConfig, ElemItems, ElemMode, ExportKind, FuncType,
    GlobalType, ImportDesc, Instr, Limits, MAX_MEM32_PAGES, MAX_MEM64_PAGES, MemArg, MemType,
    Module, RefType, SimdInstr, SubType, TableType, ValType,
};

#[inline]
const fn addr_ty(is_64: bool) -> ValType {
    if is_64 { ValType::I64 } else { ValType::I32 }
}

/// Errors returned while validating a decoded WebAssembly [`Module`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ValidateError {
    TypeIndexOutOfBounds(u32),
    FuncIndexOutOfBounds(u32),
    TableIndexOutOfBounds(u32),
    MemoryIndexOutOfBounds(u32),
    GlobalIndexOutOfBounds(u32),
    TagIndexOutOfBounds(u32),
    NonEmptyTagResult,
    LocalIndexOutOfBounds(u32),
    ElemIndexOutOfBounds(u32),
    DataIndexOutOfBounds(u32),
    LabelIndexOutOfBounds(u32),
    InvalidLimits { min: u64, max: u64 },
    MemorySizeExceedsLimit(u64),
    DuplicateExport(String),
    InvalidStartSignature,
    DataCountMismatch { declared: u32, actual: usize },
    DataCountRequired,
    ImmutableGlobalSet(u32),
    InvalidConstExpr(&'static str),
    AlignmentTooLarge { align: u32, natural: u32 },
    TypeMismatch { expected: String, found: String },
    StackUnderflow,
    UnexpectedElse,
    IfWithoutElseTypeMismatch,
    TableTypeMismatch { expected: RefType, found: RefType },
    InvalidSelectType,
    UndeclaredFuncRef(u32),
    InvalidMemOffset,
    InvalidLaneIndex { lane: u8, max: u8 },
    FunctionBodyCountMismatch { functions: usize, codes: usize },
    TrailingInstructions,
    LimitExceeded(&'static str),
    UnsupportedFeature(&'static str),
}

impl fmt::Display for ValidateError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::TypeIndexOutOfBounds(i) => write!(f, "type index {i} out of bounds"),
            Self::FuncIndexOutOfBounds(i) => write!(f, "function index {i} out of bounds"),
            Self::TableIndexOutOfBounds(i) => write!(f, "table index {i} out of bounds"),
            Self::MemoryIndexOutOfBounds(i) => write!(f, "memory index {i} out of bounds"),
            Self::GlobalIndexOutOfBounds(i) => write!(f, "global index {i} out of bounds"),
            Self::TagIndexOutOfBounds(i) => write!(f, "tag index {i} out of bounds"),
            Self::NonEmptyTagResult => write!(f, "non-empty tag result type"),
            Self::LocalIndexOutOfBounds(i) => write!(f, "local index {i} out of bounds"),
            Self::ElemIndexOutOfBounds(i) => write!(f, "element segment index {i} out of bounds"),
            Self::DataIndexOutOfBounds(i) => write!(f, "data segment index {i} out of bounds"),
            Self::LabelIndexOutOfBounds(i) => write!(f, "branch label depth {i} out of bounds"),
            Self::InvalidLimits { min, max } => write!(f, "limits min ({min}) > max ({max})"),
            Self::MemorySizeExceedsLimit(p) => {
                write!(f, "memory size {p} pages exceeds address-space limit")
            }
            Self::DuplicateExport(name) => write!(f, "duplicate export name `{name}`"),
            Self::InvalidStartSignature => write!(f, "start function must have type [] -> []"),
            Self::DataCountMismatch { declared, actual } => {
                write!(
                    f,
                    "data count section ({declared}) != data segments ({actual})"
                )
            }
            Self::DataCountRequired => {
                write!(f, "data count section required for memory.init / data.drop")
            }
            Self::ImmutableGlobalSet(i) => write!(f, "cannot mutate immutable global {i}"),
            Self::InvalidConstExpr(msg) => write!(f, "invalid constant expression: {msg}"),
            Self::AlignmentTooLarge { align, natural } => write!(
                f,
                "alignment 2^{align} exceeds natural alignment 2^{natural}"
            ),
            Self::TypeMismatch { expected, found } => {
                write!(f, "type mismatch: expected {expected}, found {found}")
            }
            Self::StackUnderflow => write!(f, "operand stack underflow"),
            Self::UnexpectedElse => write!(f, "unexpected else without matching if"),
            Self::IfWithoutElseTypeMismatch => {
                write!(
                    f,
                    "if without else must have identical param and result types"
                )
            }
            Self::TableTypeMismatch { expected, found } => {
                write!(
                    f,
                    "table element type mismatch: expected {expected:?}, found {found:?}"
                )
            }
            Self::InvalidSelectType => write!(f, "untyped select only permits numeric value types"),
            Self::UndeclaredFuncRef(i) => {
                write!(f, "ref.func {i} references an undeclared function")
            }
            Self::InvalidMemOffset => write!(f, "memory32 offset exceeds u32::MAX"),
            Self::InvalidLaneIndex { lane, max } => {
                write!(f, "invalid lane index {lane} (must be < {max})")
            }
            Self::FunctionBodyCountMismatch { functions, codes } => {
                write!(
                    f,
                    "function section count ({functions}) != code section count ({codes})"
                )
            }
            Self::TrailingInstructions => {
                write!(f, "trailing instructions after function body end")
            }
            Self::LimitExceeded(what) => write!(f, "validation resource limit exceeded: {what}"),
            Self::UnsupportedFeature(feat) => {
                write!(
                    f,
                    "unsupported WebAssembly feature during validation: {feat}"
                )
            }
        }
    }
}

impl std::error::Error for ValidateError {}

/// Precomputed stack frame metadata for a validated local function.
///
/// Fields are private so callers cannot mutate validated layout invariants
/// before compilation:
///
/// ```compile_fail
/// use sho::binary::Module;
/// use sho::validate::validate_module;
/// let mut vm = validate_module(Module::default()).unwrap();
/// vm.func_layouts[0].max_stack = 0;
/// ```
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct FuncLayout {
    num_params: usize,
    num_locals: usize,
    max_stack: usize,
    uses_v128: bool,
}

impl FuncLayout {
    #[inline]
    pub const fn num_params(&self) -> usize {
        self.num_params
    }

    #[inline]
    pub const fn num_locals(&self) -> usize {
        self.num_locals
    }

    #[inline]
    pub const fn max_stack(&self) -> usize {
        self.max_stack
    }

    #[inline]
    pub const fn uses_v128(&self) -> bool {
        self.uses_v128
    }
}

/// Complete type index spaces and validated layouts for a module.
///
/// All fields are private so [`validate_module`] is the sole constructor and
/// safe callers cannot break compiler invariants:
///
/// ```compile_fail
/// use sho::binary::Module;
/// use sho::validate::validate_module;
/// let mut vm = validate_module(Module::default()).unwrap();
/// vm.module.functions.push(0);
/// ```
#[derive(Clone, Debug, PartialEq)]
pub struct ValidatedModule {
    module: Module,
    /// Function type index for every function (imported followed by local).
    func_types: Vec<u32>,
    /// Number of imported functions.
    num_imported_funcs: usize,
    /// Table types (imported followed by local).
    tables: Vec<TableType>,
    /// Number of imported tables.
    num_imported_tables: usize,
    /// Memory types (imported followed by local).
    memories: Vec<MemType>,
    /// Number of imported memories.
    num_imported_memories: usize,
    /// Global types (imported followed by local).
    globals: Vec<GlobalType>,
    /// Number of imported globals.
    num_imported_globals: usize,
    /// Tag type indices (imported followed by local).
    tags: Vec<u32>,
    /// Number of imported tags.
    num_imported_tags: usize,
    /// Validated stack layouts for each local function (aligned with `module.codes`).
    func_layouts: Vec<FuncLayout>,
    /// Pre-indexed export lookup table (`name -> (kind, index)`) for O(1) resolution.
    exports: HashMap<String, (ExportKind, u32)>,
}

impl ValidatedModule {
    /// Returns the validated [`Module`] IR by shared reference.
    #[inline]
    pub fn module(&self) -> &Module {
        &self.module
    }

    /// Returns the function type index list (imported followed by local).
    #[inline]
    pub fn func_types(&self) -> &[u32] {
        &self.func_types
    }

    /// Returns the number of imported functions.
    #[inline]
    pub const fn num_imported_funcs(&self) -> usize {
        self.num_imported_funcs
    }

    /// Returns all table types (imported followed by local).
    #[inline]
    pub fn tables(&self) -> &[TableType] {
        &self.tables
    }

    /// Returns the number of imported tables.
    #[inline]
    pub const fn num_imported_tables(&self) -> usize {
        self.num_imported_tables
    }

    /// Returns all memory types (imported followed by local).
    #[inline]
    pub fn memories(&self) -> &[MemType] {
        &self.memories
    }

    /// Returns the number of imported memories.
    #[inline]
    pub const fn num_imported_memories(&self) -> usize {
        self.num_imported_memories
    }

    /// Returns all global types (imported followed by local).
    #[inline]
    pub fn globals(&self) -> &[GlobalType] {
        &self.globals
    }

    /// Returns the number of imported globals.
    #[inline]
    pub const fn num_imported_globals(&self) -> usize {
        self.num_imported_globals
    }

    /// Returns all tag type indices (imported followed by local).
    #[inline]
    pub fn tags(&self) -> &[u32] {
        &self.tags
    }

    /// Returns the number of imported tags.
    #[inline]
    pub const fn num_imported_tags(&self) -> usize {
        self.num_imported_tags
    }

    /// Returns the parameter types of validated tag `tag_idx`.
    #[inline]
    pub fn tag_params(&self, tag_idx: u32) -> &[ValType] {
        let ty_idx = self.tags[tag_idx as usize];
        &self
            .module
            .func_type(ty_idx)
            .expect("validated tag type is a func type")
            .params
    }

    /// Returns precomputed frame layouts for each local function.
    #[inline]
    pub fn func_layouts(&self) -> &[FuncLayout] {
        &self.func_layouts
    }

    /// Returns the [`FuncType`] of `func_idx` (imported or local) if in range.
    #[inline]
    pub fn func_type_opt(&self, func_idx: u32) -> Option<&FuncType> {
        let &ty_idx = self.func_types.get(func_idx as usize)?;
        self.module.func_type(ty_idx)
    }

    /// Returns the [`FuncType`] of any validated function index (imported or local).
    pub(crate) fn func_type(&self, func_idx: u32) -> &FuncType {
        let ty_idx = self.func_types[func_idx as usize];
        self.module
            .func_type(ty_idx)
            .expect("validated func type is a func type")
    }

    /// Resolves an export by name in O(1) time.
    #[inline]
    pub fn export(&self, name: &str) -> Option<(ExportKind, u32)> {
        self.exports.get(name).copied()
    }
}

/// Validates a decoded [`Module`] using [`DecodeConfig::default`] resource bounds.
pub fn validate_module(module: Module) -> Result<ValidatedModule, ValidateError> {
    validate_module_with_config(module, DecodeConfig::default())
}

/// Validates a decoded [`Module`] under explicit resource `config` bounds and
/// computes per-function frame metadata.
pub fn validate_module_with_config(
    module: Module,
    config: DecodeConfig,
) -> Result<ValidatedModule, ValidateError> {
    if module.functions.len() != module.codes.len() {
        return Err(ValidateError::FunctionBodyCountMismatch {
            functions: module.functions.len(),
            codes: module.codes.len(),
        });
    }

    if module.rec_groups.iter().any(|rg| rg.types.len() != 1) {
        return Err(ValidateError::UnsupportedFeature(
            "WasmGC / typed references",
        ));
    }

    for st in &module.types {
        if !st.is_final || !st.supers.is_empty() {
            return Err(ValidateError::UnsupportedFeature(
                "WasmGC / typed references",
            ));
        }
        let Some(ft) = st.as_func() else {
            return Err(ValidateError::UnsupportedFeature(
                "WasmGC / typed references",
            ));
        };
        if ft.params.len() > config.max_params {
            return Err(ValidateError::LimitExceeded("function params"));
        }
        if ft.results.len() > config.max_results {
            return Err(ValidateError::LimitExceeded("function results"));
        }
        for &ty in ft.params.iter().chain(ft.results.iter()) {
            check_phase1_val_type(ty)?;
        }
    }

    let mut func_types = Vec::new();
    let mut tables = Vec::new();
    let mut memories = Vec::new();
    let mut globals = Vec::new();
    let mut tags = Vec::new();

    for imp in &module.imports {
        match imp.desc {
            ImportDesc::Func(ty_idx) => {
                check_type_idx(&module, ty_idx)?;
                func_types.push(ty_idx);
            }
            ImportDesc::Table(tt) => {
                check_phase1_ref_type(tt.elem_type)?;
                check_limits(tt.limits)?;
                tables.push(tt);
            }
            ImportDesc::Memory(mt) => {
                check_mem_limits(mt.limits)?;
                memories.push(mt);
            }
            ImportDesc::Global(gt) => {
                check_phase1_val_type(gt.val_type)?;
                globals.push(gt);
            }
            ImportDesc::Tag(tt) => {
                check_tag_type(&module, tt.type_idx)?;
                tags.push(tt.type_idx);
            }
        }
    }

    let num_imported_funcs = func_types.len();
    let num_imported_tables = tables.len();
    let num_imported_memories = memories.len();
    let num_imported_globals = globals.len();
    let num_imported_tags = tags.len();

    for &ty_idx in &module.functions {
        check_type_idx(&module, ty_idx)?;
        func_types.push(ty_idx);
    }
    for td in &module.tables {
        check_phase1_ref_type(td.ty.elem_type)?;
        check_limits(td.ty.limits)?;
        tables.push(td.ty);
    }
    for &mt in &module.memories {
        check_mem_limits(mt.limits)?;
        memories.push(mt);
    }
    for &tt in &module.tags {
        check_tag_type(&module, tt.type_idx)?;
        tags.push(tt.type_idx);
    }
    if memories.len() > config.max_memories {
        return Err(ValidateError::LimitExceeded("memories"));
    }
    if tables.len() > config.max_tables {
        return Err(ValidateError::LimitExceeded("tables"));
    }
    if tags.len() > config.max_tags {
        return Err(ValidateError::LimitExceeded("tags"));
    }

    // Collect functions declared in globals, elements, and exports for `ref.func` checks.
    let mut declared_funcs = HashSet::new();
    for exp in &module.exports {
        if exp.kind == ExportKind::Func {
            declared_funcs.insert(exp.index);
        }
    }
    for elem in &module.elements {
        match &elem.items {
            ElemItems::FuncIndices(idxs) => {
                for &idx in idxs {
                    declared_funcs.insert(idx);
                }
            }
            ElemItems::Exprs(exprs) => {
                for expr in exprs {
                    for instr in expr {
                        if let Instr::RefFunc(idx) = *instr {
                            declared_funcs.insert(idx);
                        }
                    }
                }
            }
        }
    }
    for g in &module.globals {
        for instr in &g.init {
            if let Instr::RefFunc(idx) = *instr {
                declared_funcs.insert(idx);
            }
        }
    }
    for td in &module.tables {
        if let Some(init) = &td.init {
            for instr in init {
                if let Instr::RefFunc(idx) = *instr {
                    declared_funcs.insert(idx);
                }
            }
        }
    }

    // Validate local table initializer expressions (Core 3.0: only imported
    // immutable globals are in scope when tables are validated).
    for td in &module.tables {
        if let Some(init) = &td.init {
            validate_const_expr(
                init,
                ValType::from_ref_type(td.ty.elem_type),
                &globals[..num_imported_globals],
                func_types.len(),
            )?;
        }
    }

    // Validate local global initializers against globals declared so far
    // (WebAssembly Core 3.0 allows referencing any prior immutable global).
    for g in &module.globals {
        check_phase1_val_type(g.ty.val_type)?;
        validate_const_expr(&g.init, g.ty.val_type, &globals, func_types.len())?;
        globals.push(g.ty);
    }

    // Validate exports, uniqueness, and pre-index for O(1) runtime lookup.
    let mut exports = HashMap::with_capacity(module.exports.len());
    for exp in &module.exports {
        if exports
            .insert(exp.name.clone(), (exp.kind, exp.index))
            .is_some()
        {
            return Err(ValidateError::DuplicateExport(exp.name.clone()));
        }
        match exp.kind {
            ExportKind::Func => check_func_idx(func_types.len(), exp.index)?,
            ExportKind::Table => check_table_idx(tables.len(), exp.index)?,
            ExportKind::Memory => check_mem_idx(memories.len(), exp.index)?,
            ExportKind::Global => check_global_idx(globals.len(), exp.index)?,
            ExportKind::Tag => check_tag_idx(tags.len(), exp.index)?,
        }
    }

    // Validate start function.
    if let Some(start_idx) = module.start {
        check_func_idx(func_types.len(), start_idx)?;
        let sig = module
            .func_type(func_types[start_idx as usize])
            .ok_or(ValidateError::InvalidStartSignature)?;
        if !sig.params.is_empty() || !sig.results.is_empty() {
            return Err(ValidateError::InvalidStartSignature);
        }
    }

    // Validate element segments.
    for elem in &module.elements {
        check_phase1_ref_type(elem.elem_type)?;
        if let ElemMode::Active { table_idx, offset } = &elem.mode {
            check_table_idx(tables.len(), *table_idx)?;
            let expected_ty = tables[*table_idx as usize].elem_type;
            if elem.elem_type != expected_ty {
                return Err(ValidateError::TableTypeMismatch {
                    expected: expected_ty,
                    found: elem.elem_type,
                });
            }
            let off_ty = addr_ty(tables[*table_idx as usize].limits.is_64);
            validate_const_expr(offset, off_ty, &globals, func_types.len())?;
        }
        match &elem.items {
            ElemItems::FuncIndices(idxs) => {
                if elem.elem_type != RefType::FUNCREF {
                    return Err(ValidateError::TableTypeMismatch {
                        expected: RefType::FUNCREF,
                        found: elem.elem_type,
                    });
                }
                for &idx in idxs {
                    check_func_idx(func_types.len(), idx)?;
                }
            }
            ElemItems::Exprs(exprs) => {
                let target_ty = ValType::from_ref_type(elem.elem_type);
                for expr in exprs {
                    validate_const_expr(expr, target_ty, &globals, func_types.len())?;
                }
            }
        }
    }

    // Validate data count and data segments.
    if let Some(declared) = module.data_count
        && declared as usize != module.data.len()
    {
        return Err(ValidateError::DataCountMismatch {
            declared,
            actual: module.data.len(),
        });
    }
    for seg in &module.data {
        if let DataMode::Active { mem_idx, offset } = &seg.mode {
            check_mem_idx(memories.len(), *mem_idx)?;
            let off_ty = addr_ty(memories[*mem_idx as usize].limits.is_64);
            validate_const_expr(offset, off_ty, &globals, func_types.len())?;
        }
    }

    // Validate all local function bodies.
    let ctx = ModuleContext {
        types: &module.types,
        func_types: &func_types,
        tables: &tables,
        memories: &memories,
        globals: &globals,
        tags: &tags,
        elements: &module.elements,
        data_count: module.data_count,
        num_data: module.data.len(),
        declared_funcs: &declared_funcs,
        config,
    };

    let mut total_module_locals: usize = 0;
    let mut func_layouts = Vec::with_capacity(module.codes.len());
    let mut validator = FuncValidator::new(&ctx);
    for (i, body) in module.codes.iter().enumerate() {
        if body.locals.len() > config.max_func_locals {
            return Err(ValidateError::LimitExceeded("function locals"));
        }
        for &ty in &body.locals {
            check_phase1_val_type(ty)?;
        }
        total_module_locals = total_module_locals
            .checked_add(body.locals.len())
            .ok_or(ValidateError::LimitExceeded("module locals"))?;
        if total_module_locals > config.max_total_locals {
            return Err(ValidateError::LimitExceeded("module locals"));
        }
        let ty_idx = module.functions[i];
        let sig = module
            .func_type(ty_idx)
            .ok_or(ValidateError::UnsupportedFeature(
                "WasmGC / typed references",
            ))?;
        let layout = validator.validate_body(sig, &body.locals, &body.body)?;
        func_layouts.push(layout);
    }

    Ok(ValidatedModule {
        module,
        func_types,
        num_imported_funcs,
        tables,
        num_imported_tables,
        memories,
        num_imported_memories,
        globals,
        num_imported_globals,
        tags,
        num_imported_tags,
        func_layouts,
        exports,
    })
}

fn check_phase1_ref_type(rt: RefType) -> Result<(), ValidateError> {
    if rt == RefType::FUNCREF || rt == RefType::EXTERNREF || rt == RefType::EXNREF {
        Ok(())
    } else {
        Err(ValidateError::UnsupportedFeature(
            "WasmGC / typed references",
        ))
    }
}

fn check_phase1_val_type(ty: ValType) -> Result<(), ValidateError> {
    match ty {
        ValType::Ref(rt) => check_phase1_ref_type(rt),
        _ => Ok(()),
    }
}

fn check_type_idx(module: &Module, idx: u32) -> Result<(), ValidateError> {
    if (idx as usize) >= module.types.len() {
        return Err(ValidateError::TypeIndexOutOfBounds(idx));
    }
    Ok(())
}

fn check_tag_type(module: &Module, type_idx: u32) -> Result<(), ValidateError> {
    check_type_idx(module, type_idx)?;
    let ft = module
        .func_type(type_idx)
        .ok_or(ValidateError::UnsupportedFeature(
            "WasmGC / typed references",
        ))?;
    if !ft.results.is_empty() {
        return Err(ValidateError::NonEmptyTagResult);
    }
    Ok(())
}

fn check_tag_idx(len: usize, idx: u32) -> Result<(), ValidateError> {
    if (idx as usize) >= len {
        return Err(ValidateError::TagIndexOutOfBounds(idx));
    }
    Ok(())
}

fn check_func_idx(len: usize, idx: u32) -> Result<(), ValidateError> {
    if (idx as usize) >= len {
        return Err(ValidateError::FuncIndexOutOfBounds(idx));
    }
    Ok(())
}

fn check_table_idx(len: usize, idx: u32) -> Result<(), ValidateError> {
    if (idx as usize) >= len {
        return Err(ValidateError::TableIndexOutOfBounds(idx));
    }
    Ok(())
}

fn check_mem_idx(len: usize, idx: u32) -> Result<(), ValidateError> {
    if (idx as usize) >= len {
        return Err(ValidateError::MemoryIndexOutOfBounds(idx));
    }
    Ok(())
}

fn check_global_idx(len: usize, idx: u32) -> Result<(), ValidateError> {
    if (idx as usize) >= len {
        return Err(ValidateError::GlobalIndexOutOfBounds(idx));
    }
    Ok(())
}

fn check_limits(limits: Limits) -> Result<(), ValidateError> {
    if !limits.is_64 {
        let cap = u64::from(u32::MAX);
        if limits.min > cap {
            return Err(ValidateError::InvalidLimits {
                min: limits.min,
                max: cap,
            });
        }
        if let Some(max) = limits.max
            && max > cap
        {
            return Err(ValidateError::InvalidLimits { min: max, max: cap });
        }
    }
    if let Some(max) = limits.max
        && limits.min > max
    {
        return Err(ValidateError::InvalidLimits {
            min: limits.min,
            max,
        });
    }
    Ok(())
}

fn check_mem_limits(limits: Limits) -> Result<(), ValidateError> {
    check_limits(limits)?;
    let cap = if limits.is_64 {
        MAX_MEM64_PAGES
    } else {
        u64::from(MAX_MEM32_PAGES)
    };
    if limits.min > cap {
        return Err(ValidateError::MemorySizeExceedsLimit(limits.min));
    }
    if let Some(max) = limits.max
        && max > cap
    {
        return Err(ValidateError::MemorySizeExceedsLimit(max));
    }
    Ok(())
}

fn validate_const_expr(
    instrs: &[Instr],
    expected: ValType,
    globals: &[GlobalType],
    num_funcs: usize,
) -> Result<(), ValidateError> {
    let mut stack: Vec<ValType> = Vec::new();
    let mut saw_end = false;
    for instr in instrs {
        if saw_end {
            return Err(ValidateError::InvalidConstExpr(
                "trailing instructions after end",
            ));
        }
        match instr {
            Instr::I32Const(_) => stack.push(ValType::I32),
            Instr::I64Const(_) => stack.push(ValType::I64),
            Instr::F32Const(_) => stack.push(ValType::F32),
            Instr::F64Const(_) => stack.push(ValType::F64),
            Instr::Simd(SimdInstr::V128Const(_)) => stack.push(ValType::V128),
            Instr::RefNull(ht) => {
                let rt = RefType::new(true, *ht);
                check_phase1_ref_type(rt)?;
                stack.push(ValType::from_ref_type(rt));
            }
            Instr::RefFunc(idx) => {
                check_func_idx(num_funcs, *idx)?;
                stack.push(ValType::FUNCREF);
            }
            Instr::GlobalGet(idx) => {
                let g = globals
                    .get(*idx as usize)
                    .ok_or(ValidateError::GlobalIndexOutOfBounds(*idx))?;
                if g.mutable {
                    return Err(ValidateError::InvalidConstExpr(
                        "global.get in const expr must reference an immutable global",
                    ));
                }
                stack.push(g.val_type);
            }
            // Core 3.0 extended constant expressions.
            Instr::I32Add | Instr::I32Sub | Instr::I32Mul => {
                pop_const(&mut stack, ValType::I32)?;
                pop_const(&mut stack, ValType::I32)?;
                stack.push(ValType::I32);
            }
            Instr::I64Add | Instr::I64Sub | Instr::I64Mul => {
                pop_const(&mut stack, ValType::I64)?;
                pop_const(&mut stack, ValType::I64)?;
                stack.push(ValType::I64);
            }
            Instr::End => {
                saw_end = true;
            }
            _ => {
                return Err(ValidateError::InvalidConstExpr(
                    "non-constant instruction in initializer",
                ));
            }
        }
    }
    if !saw_end {
        return Err(ValidateError::InvalidConstExpr("missing end"));
    }
    if stack != [expected] {
        return Err(ValidateError::TypeMismatch {
            expected: format!("[{expected:?}]"),
            found: format!("{stack:?}"),
        });
    }
    Ok(())
}

fn pop_const(stack: &mut Vec<ValType>, expected: ValType) -> Result<(), ValidateError> {
    let found = stack.pop().ok_or(ValidateError::StackUnderflow)?;
    if found != expected {
        return Err(ValidateError::TypeMismatch {
            expected: format!("{expected:?}"),
            found: format!("{found:?}"),
        });
    }
    Ok(())
}

struct ModuleContext<'a> {
    types: &'a [SubType],
    func_types: &'a [u32],
    tables: &'a [TableType],
    memories: &'a [MemType],
    globals: &'a [GlobalType],
    tags: &'a [u32],
    elements: &'a [crate::binary::ElemSegment],
    data_count: Option<u32>,
    num_data: usize,
    declared_funcs: &'a HashSet<u32>,
    config: DecodeConfig,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum TypeList<'a> {
    Slice(&'a [ValType]),
    Single(ValType),
}

impl<'a> TypeList<'a> {
    #[inline]
    fn as_slice(&self) -> &[ValType] {
        match self {
            Self::Slice(s) => s,
            Self::Single(t) => std::slice::from_ref(t),
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum StackVal {
    Known(ValType),
    Unknown,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum FrameKind {
    Func,
    Block,
    Loop,
    If,
    Else,
    TryTable,
}

#[derive(Clone, Copy, Debug)]
struct CtrlFrame<'a> {
    kind: FrameKind,
    params: TypeList<'a>,
    results: TypeList<'a>,
    height: usize,
    unreachable: bool,
}

impl<'a> CtrlFrame<'a> {
    #[inline]
    fn label_types(self) -> TypeList<'a> {
        match self.kind {
            FrameKind::Loop => self.params,
            _ => self.results,
        }
    }
}

struct FuncValidator<'a> {
    ctx: &'a ModuleContext<'a>,
    locals: Vec<ValType>,
    vals: Vec<StackVal>,
    ctrls: Vec<CtrlFrame<'a>>,
    br_table_seen: HashSet<u32>,
    max_stack: usize,
    uses_v128: bool,
}

impl<'a> FuncValidator<'a> {
    fn new(ctx: &'a ModuleContext<'a>) -> Self {
        Self {
            ctx,
            locals: Vec::new(),
            vals: Vec::new(),
            ctrls: Vec::new(),
            br_table_seen: HashSet::new(),
            max_stack: 0,
            uses_v128: false,
        }
    }

    fn validate_body(
        &mut self,
        sig: &'a FuncType,
        declared_locals: &[ValType],
        body: &[Instr],
    ) -> Result<FuncLayout, ValidateError> {
        self.locals.clear();
        self.locals
            .reserve(sig.params.len() + declared_locals.len());
        self.locals.extend_from_slice(&sig.params);
        self.locals.extend_from_slice(declared_locals);
        self.uses_v128 =
            self.locals.contains(&ValType::V128) || sig.results.contains(&ValType::V128);
        self.vals.clear();
        self.ctrls.clear();
        self.ctrls.push(CtrlFrame {
            kind: FrameKind::Func,
            params: TypeList::Slice(&sig.params),
            results: TypeList::Slice(&sig.results),
            height: 0,
            unreachable: false,
        });
        self.max_stack = 0;

        for instr in body {
            if self.ctrls.is_empty() {
                return Err(ValidateError::TrailingInstructions);
            }
            self.step(instr)?;
        }
        if !self.ctrls.is_empty() {
            return Err(ValidateError::StackUnderflow);
        }
        Ok(FuncLayout {
            num_params: sig.params.len(),
            num_locals: self.locals.len(),
            max_stack: self.max_stack,
            uses_v128: self.uses_v128,
        })
    }

    #[inline]
    fn current_ctrl(&self) -> &CtrlFrame<'a> {
        self.ctrls.last().expect("non-empty control stack")
    }

    #[inline]
    fn current_ctrl_mut(&mut self) -> &mut CtrlFrame<'a> {
        self.ctrls.last_mut().expect("non-empty control stack")
    }

    #[inline]
    fn push_val(&mut self, ty: ValType) {
        if ty == ValType::V128 {
            self.uses_v128 = true;
        }
        self.vals.push(StackVal::Known(ty));
        if self.vals.len() > self.max_stack {
            self.max_stack = self.vals.len();
        }
    }

    #[inline]
    fn push_stack_val(&mut self, v: StackVal) {
        self.vals.push(v);
        if self.vals.len() > self.max_stack {
            self.max_stack = self.vals.len();
        }
    }

    #[inline]
    fn push_vals(&mut self, tys: &[ValType]) {
        for &t in tys {
            self.push_val(t);
        }
    }

    #[inline]
    fn pop_any(&mut self) -> Result<StackVal, ValidateError> {
        let ctrl = self.current_ctrl();
        if self.vals.len() == ctrl.height {
            if ctrl.unreachable {
                return Ok(StackVal::Unknown);
            }
            return Err(ValidateError::StackUnderflow);
        }
        Ok(self.vals.pop().expect("len > height"))
    }

    #[inline]
    fn pop_expect(&mut self, expected: ValType) -> Result<ValType, ValidateError> {
        if expected == ValType::V128 {
            self.uses_v128 = true;
        }
        let found = self.pop_any()?;
        match found {
            StackVal::Unknown => Ok(expected),
            StackVal::Known(t) if t == expected => Ok(t),
            StackVal::Known(t) => Err(ValidateError::TypeMismatch {
                expected: format!("{expected:?}"),
                found: format!("{t:?}"),
            }),
        }
    }

    #[inline]
    fn pop_expect_many(&mut self, expected: &[ValType]) -> Result<(), ValidateError> {
        for &ty in expected.iter().rev() {
            self.pop_expect(ty)?;
        }
        Ok(())
    }

    #[inline]
    fn mark_unreachable(&mut self) {
        let height = self.current_ctrl().height;
        self.vals.truncate(height);
        self.current_ctrl_mut().unreachable = true;
    }

    #[inline]
    fn push_ctrl(
        &mut self,
        kind: FrameKind,
        params: TypeList<'a>,
        results: TypeList<'a>,
    ) -> Result<(), ValidateError> {
        if self.ctrls.len() >= self.ctx.config.max_nesting {
            return Err(ValidateError::LimitExceeded("control nesting depth"));
        }
        self.pop_expect_many(params.as_slice())?;
        let height = self.vals.len();
        self.ctrls.push(CtrlFrame {
            kind,
            params,
            results,
            height,
            unreachable: false,
        });
        self.push_vals(params.as_slice());
        Ok(())
    }

    #[inline]
    fn pop_ctrl(&mut self) -> Result<CtrlFrame<'a>, ValidateError> {
        let results = self.current_ctrl().results;
        self.pop_expect_many(results.as_slice())?;
        let height = self.current_ctrl().height;
        if self.vals.len() != height {
            return Err(ValidateError::TypeMismatch {
                expected: format!("stack height {height}"),
                found: format!("stack height {}", self.vals.len()),
            });
        }
        Ok(self.ctrls.pop().expect("non-empty control stack"))
    }

    #[inline]
    fn resolve_block_type(
        &self,
        bt: BlockType,
    ) -> Result<(TypeList<'a>, TypeList<'a>), ValidateError> {
        match bt {
            BlockType::Empty => Ok((TypeList::Slice(&[]), TypeList::Slice(&[]))),
            BlockType::Val(t) => {
                check_phase1_val_type(t)?;
                Ok((TypeList::Slice(&[]), TypeList::Single(t)))
            }
            BlockType::TypeIdx(idx) => {
                let st = self
                    .ctx
                    .types
                    .get(idx as usize)
                    .ok_or(ValidateError::TypeIndexOutOfBounds(idx))?;
                let ft = st.as_func().ok_or(ValidateError::UnsupportedFeature(
                    "WasmGC / typed references",
                ))?;
                Ok((TypeList::Slice(&ft.params), TypeList::Slice(&ft.results)))
            }
        }
    }

    #[inline]
    fn label_info(&self, depth: u32) -> Result<(TypeList<'a>, usize), ValidateError> {
        let idx = self
            .ctrls
            .len()
            .checked_sub(1 + depth as usize)
            .ok_or(ValidateError::LabelIndexOutOfBounds(depth))?;
        let frame = self.ctrls[idx];
        Ok((frame.label_types(), frame.height))
    }

    #[inline]
    fn label_types(&self, depth: u32) -> Result<TypeList<'a>, ValidateError> {
        Ok(self.label_info(depth)?.0)
    }

    /// Validates that the top of the operand stack matches `expected` without
    /// mutating or cloning `self.vals`, respecting frame floor and unreachable polymorphism.
    fn check_stack_top_matches(&self, expected: &[ValType]) -> Result<(), ValidateError> {
        let ctrl = self.current_ctrl();
        let avail = self.vals.len() - ctrl.height;
        for (offset, &exp_ty) in expected.iter().rev().enumerate() {
            if offset < avail {
                match self.vals[self.vals.len() - 1 - offset] {
                    StackVal::Unknown => {}
                    StackVal::Known(t) if t == exp_ty => {}
                    StackVal::Known(t) => {
                        return Err(ValidateError::TypeMismatch {
                            expected: format!("{exp_ty:?}"),
                            found: format!("{t:?}"),
                        });
                    }
                }
            } else if !ctrl.unreachable {
                return Err(ValidateError::StackUnderflow);
            }
        }
        Ok(())
    }

    fn check_memarg(&self, ma: MemArg, natural_align: u32) -> Result<ValType, ValidateError> {
        check_mem_idx(self.ctx.memories.len(), ma.mem_idx)?;
        if ma.align > natural_align {
            return Err(ValidateError::AlignmentTooLarge {
                align: ma.align,
                natural: natural_align,
            });
        }
        let is_64 = self.ctx.memories[ma.mem_idx as usize].limits.is_64;
        if !is_64 && ma.offset > u64::from(u32::MAX) {
            return Err(ValidateError::InvalidMemOffset);
        }
        Ok(addr_ty(is_64))
    }

    fn check_load(
        &mut self,
        ma: MemArg,
        natural_align: u32,
        res: ValType,
    ) -> Result<(), ValidateError> {
        let idx_ty = self.check_memarg(ma, natural_align)?;
        self.pop_expect(idx_ty)?;
        self.push_val(res);
        Ok(())
    }

    fn check_store(
        &mut self,
        ma: MemArg,
        natural_align: u32,
        val: ValType,
    ) -> Result<(), ValidateError> {
        let idx_ty = self.check_memarg(ma, natural_align)?;
        self.pop_expect(val)?;
        self.pop_expect(idx_ty)?;
        Ok(())
    }

    fn check_unop(&mut self, ty: ValType) -> Result<(), ValidateError> {
        self.pop_expect(ty)?;
        self.push_val(ty);
        Ok(())
    }

    fn check_binop(&mut self, ty: ValType) -> Result<(), ValidateError> {
        self.pop_expect(ty)?;
        self.pop_expect(ty)?;
        self.push_val(ty);
        Ok(())
    }

    fn check_relop(&mut self, ty: ValType) -> Result<(), ValidateError> {
        self.pop_expect(ty)?;
        self.pop_expect(ty)?;
        self.push_val(ValType::I32);
        Ok(())
    }

    fn check_cvtop(&mut self, from: ValType, to: ValType) -> Result<(), ValidateError> {
        self.pop_expect(from)?;
        self.push_val(to);
        Ok(())
    }

    fn step(&mut self, instr: &Instr) -> Result<(), ValidateError> {
        match *instr {
            Instr::Unreachable => self.mark_unreachable(),
            Instr::Nop => {}
            Instr::Block(bt) => {
                let (p, r) = self.resolve_block_type(bt)?;
                self.push_ctrl(FrameKind::Block, p, r)?;
            }
            Instr::Loop(bt) => {
                let (p, r) = self.resolve_block_type(bt)?;
                self.push_ctrl(FrameKind::Loop, p, r)?;
            }
            Instr::If(bt) => {
                self.pop_expect(ValType::I32)?;
                let (p, r) = self.resolve_block_type(bt)?;
                self.push_ctrl(FrameKind::If, p, r)?;
            }
            Instr::Else => {
                if self.current_ctrl().kind != FrameKind::If {
                    return Err(ValidateError::UnexpectedElse);
                }
                let frame = self.pop_ctrl()?;
                self.push_vals(frame.params.as_slice());
                self.push_ctrl(FrameKind::Else, frame.params, frame.results)?;
            }
            Instr::TryTable {
                block_type,
                ref catches,
            } => {
                for &clause in catches {
                    match clause {
                        CatchClause::Catch { tag_idx, label_idx } => {
                            check_tag_idx(self.ctx.tags.len(), tag_idx)?;
                            let tag_params = &self.ctx.types
                                [self.ctx.tags[tag_idx as usize] as usize]
                                .as_func()
                                .expect("validated tag is func")
                                .params;
                            let (target_tys, target_height) = self.label_info(label_idx)?;
                            let target_slice = target_tys.as_slice();
                            if target_slice != tag_params.as_slice() {
                                return Err(ValidateError::TypeMismatch {
                                    expected: format!("{target_slice:?}"),
                                    found: format!("{tag_params:?}"),
                                });
                            }
                            self.max_stack = self.max_stack.max(target_height + target_slice.len());
                        }
                        CatchClause::CatchRef { tag_idx, label_idx } => {
                            check_tag_idx(self.ctx.tags.len(), tag_idx)?;
                            let tag_params = &self.ctx.types
                                [self.ctx.tags[tag_idx as usize] as usize]
                                .as_func()
                                .expect("validated tag is func")
                                .params;
                            let (target_tys, target_height) = self.label_info(label_idx)?;
                            let target_slice = target_tys.as_slice();
                            if target_slice.len() != tag_params.len() + 1
                                || &target_slice[..tag_params.len()] != tag_params.as_slice()
                                || target_slice[tag_params.len()] != ValType::EXNREF
                            {
                                return Err(ValidateError::TypeMismatch {
                                    expected: format!("{target_slice:?}"),
                                    found: format!("{tag_params:?} + [ExnRef]"),
                                });
                            }
                            self.max_stack = self.max_stack.max(target_height + target_slice.len());
                        }
                        CatchClause::CatchAll { label_idx } => {
                            let (target_tys, target_height) = self.label_info(label_idx)?;
                            let target_slice = target_tys.as_slice();
                            if !target_slice.is_empty() {
                                return Err(ValidateError::TypeMismatch {
                                    expected: format!("{target_slice:?}"),
                                    found: "[]".to_owned(),
                                });
                            }
                            self.max_stack = self.max_stack.max(target_height);
                        }
                        CatchClause::CatchAllRef { label_idx } => {
                            let (target_tys, target_height) = self.label_info(label_idx)?;
                            let target_slice = target_tys.as_slice();
                            if target_slice != [ValType::EXNREF] {
                                return Err(ValidateError::TypeMismatch {
                                    expected: format!("{target_slice:?}"),
                                    found: "[ExnRef]".to_owned(),
                                });
                            }
                            self.max_stack = self.max_stack.max(target_height + 1);
                        }
                    }
                }
                let (p, r) = self.resolve_block_type(block_type)?;
                self.push_ctrl(FrameKind::TryTable, p, r)?;
            }
            Instr::Throw(tag_idx) => {
                check_tag_idx(self.ctx.tags.len(), tag_idx)?;
                let tag_params = &self.ctx.types[self.ctx.tags[tag_idx as usize] as usize]
                    .as_func()
                    .expect("validated tag is func")
                    .params;
                self.pop_expect_many(tag_params)?;
                self.mark_unreachable();
            }
            Instr::ThrowRef => {
                self.pop_expect(ValType::EXNREF)?;
                self.mark_unreachable();
            }
            Instr::End => {
                let frame = self.pop_ctrl()?;
                if frame.kind == FrameKind::If
                    && frame.params.as_slice() != frame.results.as_slice()
                {
                    return Err(ValidateError::IfWithoutElseTypeMismatch);
                }
                if !self.ctrls.is_empty() {
                    self.push_vals(frame.results.as_slice());
                }
            }
            Instr::Br(depth) => {
                let tys = self.label_types(depth)?;
                self.pop_expect_many(tys.as_slice())?;
                self.mark_unreachable();
            }
            Instr::BrIf(depth) => {
                self.pop_expect(ValType::I32)?;
                let tys = self.label_types(depth)?;
                self.pop_expect_many(tys.as_slice())?;
                self.push_vals(tys.as_slice());
            }
            Instr::BrTable {
                ref targets,
                default,
            } => {
                if targets.len() > self.ctx.config.max_br_table_targets {
                    return Err(ValidateError::LimitExceeded("br_table targets"));
                }
                self.pop_expect(ValType::I32)?;
                let default_tys = self.label_types(default)?;
                let default_slice = default_tys.as_slice();
                let arity = default_slice.len();

                self.br_table_seen.clear();
                for &t in targets {
                    if !self.br_table_seen.insert(t) {
                        continue;
                    }
                    let target_tys = self.label_types(t)?;
                    let target_slice = target_tys.as_slice();
                    if target_slice.len() != arity {
                        return Err(ValidateError::TypeMismatch {
                            expected: format!("{default_slice:?}"),
                            found: format!("{target_slice:?}"),
                        });
                    }
                    self.check_stack_top_matches(target_slice)?;
                }
                self.check_stack_top_matches(default_slice)?;
                self.mark_unreachable();
            }
            Instr::Return => {
                let ret_tys = self.ctrls[0].results;
                self.pop_expect_many(ret_tys.as_slice())?;
                self.mark_unreachable();
            }
            Instr::Call(idx) => {
                check_func_idx(self.ctx.func_types.len(), idx)?;
                let sig = self.ctx.types[self.ctx.func_types[idx as usize] as usize]
                    .as_func()
                    .expect("validated func is func");
                self.pop_expect_many(&sig.params)?;
                self.push_vals(&sig.results);
            }
            Instr::CallIndirect {
                type_idx,
                table_idx,
            } => {
                check_table_idx(self.ctx.tables.len(), table_idx)?;
                let tab = self.ctx.tables[table_idx as usize];
                if tab.elem_type != RefType::FUNCREF {
                    return Err(ValidateError::TableTypeMismatch {
                        expected: RefType::FUNCREF,
                        found: tab.elem_type,
                    });
                }
                let sig = self
                    .ctx
                    .types
                    .get(type_idx as usize)
                    .ok_or(ValidateError::TypeIndexOutOfBounds(type_idx))?
                    .as_func()
                    .ok_or(ValidateError::UnsupportedFeature(
                        "WasmGC / typed references",
                    ))?;
                self.pop_expect(addr_ty(tab.limits.is_64))?;
                self.pop_expect_many(&sig.params)?;
                self.push_vals(&sig.results);
            }
            Instr::ReturnCall(idx) => {
                check_func_idx(self.ctx.func_types.len(), idx)?;
                let sig = self.ctx.types[self.ctx.func_types[idx as usize] as usize]
                    .as_func()
                    .expect("validated func is func");
                let fn_results = self.ctrls[0].results;
                if sig.results.as_slice() != fn_results.as_slice() {
                    return Err(ValidateError::TypeMismatch {
                        expected: format!("{:?}", fn_results.as_slice()),
                        found: format!("{:?}", sig.results),
                    });
                }
                self.pop_expect_many(&sig.params)?;
                self.mark_unreachable();
            }
            Instr::ReturnCallIndirect {
                type_idx,
                table_idx,
            } => {
                check_table_idx(self.ctx.tables.len(), table_idx)?;
                let tab = self.ctx.tables[table_idx as usize];
                if tab.elem_type != RefType::FUNCREF {
                    return Err(ValidateError::TableTypeMismatch {
                        expected: RefType::FUNCREF,
                        found: tab.elem_type,
                    });
                }
                let sig = self
                    .ctx
                    .types
                    .get(type_idx as usize)
                    .ok_or(ValidateError::TypeIndexOutOfBounds(type_idx))?
                    .as_func()
                    .ok_or(ValidateError::UnsupportedFeature(
                        "WasmGC / typed references",
                    ))?;
                let fn_results = self.ctrls[0].results;
                if sig.results.as_slice() != fn_results.as_slice() {
                    return Err(ValidateError::TypeMismatch {
                        expected: format!("{:?}", fn_results.as_slice()),
                        found: format!("{:?}", sig.results),
                    });
                }
                self.pop_expect(addr_ty(tab.limits.is_64))?;
                self.pop_expect_many(&sig.params)?;
                self.mark_unreachable();
            }
            Instr::CallRef(_)
            | Instr::ReturnCallRef(_)
            | Instr::RefEq
            | Instr::RefAsNonNull
            | Instr::BrOnNull(_)
            | Instr::BrOnNonNull(_)
            | Instr::Gc(_) => {
                return Err(ValidateError::UnsupportedFeature(
                    "WasmGC / typed references",
                ));
            }

            // References
            Instr::RefNull(ht) => {
                let rt = RefType::new(true, ht);
                check_phase1_ref_type(rt)?;
                self.push_val(ValType::from_ref_type(rt));
            }
            Instr::RefIsNull => {
                let v = self.pop_any()?;
                if let StackVal::Known(t) = v
                    && t.as_ref_type().is_none()
                {
                    return Err(ValidateError::TypeMismatch {
                        expected: "reference type".to_owned(),
                        found: format!("{t:?}"),
                    });
                }
                self.push_val(ValType::I32);
            }
            Instr::RefFunc(idx) => {
                check_func_idx(self.ctx.func_types.len(), idx)?;
                if !self.ctx.declared_funcs.contains(&idx) {
                    return Err(ValidateError::UndeclaredFuncRef(idx));
                }
                self.push_val(ValType::FUNCREF);
            }

            // Parametric
            Instr::Drop => {
                let _ = self.pop_any()?;
            }
            Instr::Select(None) => {
                self.pop_expect(ValType::I32)?;
                let t2 = self.pop_any()?;
                let t1 = self.pop_any()?;
                let res = match (t1, t2) {
                    (StackVal::Known(a), StackVal::Known(b)) => {
                        if a != b {
                            return Err(ValidateError::TypeMismatch {
                                expected: format!("{a:?}"),
                                found: format!("{b:?}"),
                            });
                        }
                        if a.as_ref_type().is_some() {
                            return Err(ValidateError::InvalidSelectType);
                        }
                        StackVal::Known(a)
                    }
                    (StackVal::Known(a), StackVal::Unknown)
                    | (StackVal::Unknown, StackVal::Known(a)) => {
                        if a.as_ref_type().is_some() {
                            return Err(ValidateError::InvalidSelectType);
                        }
                        StackVal::Known(a)
                    }
                    (StackVal::Unknown, StackVal::Unknown) => StackVal::Unknown,
                };
                self.push_stack_val(res);
            }
            Instr::Select(Some(ty)) => {
                check_phase1_val_type(ty)?;
                self.pop_expect(ValType::I32)?;
                self.pop_expect(ty)?;
                self.pop_expect(ty)?;
                self.push_val(ty);
            }

            // Variables
            Instr::LocalGet(idx) => {
                let ty = *self
                    .locals
                    .get(idx as usize)
                    .ok_or(ValidateError::LocalIndexOutOfBounds(idx))?;
                self.push_val(ty);
            }
            Instr::LocalSet(idx) => {
                let ty = *self
                    .locals
                    .get(idx as usize)
                    .ok_or(ValidateError::LocalIndexOutOfBounds(idx))?;
                self.pop_expect(ty)?;
            }
            Instr::LocalTee(idx) => {
                let ty = *self
                    .locals
                    .get(idx as usize)
                    .ok_or(ValidateError::LocalIndexOutOfBounds(idx))?;
                self.pop_expect(ty)?;
                self.push_val(ty);
            }
            Instr::GlobalGet(idx) => {
                let g = self
                    .ctx
                    .globals
                    .get(idx as usize)
                    .ok_or(ValidateError::GlobalIndexOutOfBounds(idx))?;
                self.push_val(g.val_type);
            }
            Instr::GlobalSet(idx) => {
                let g = self
                    .ctx
                    .globals
                    .get(idx as usize)
                    .ok_or(ValidateError::GlobalIndexOutOfBounds(idx))?;
                if !g.mutable {
                    return Err(ValidateError::ImmutableGlobalSet(idx));
                }
                self.pop_expect(g.val_type)?;
            }

            // Tables
            Instr::TableGet(idx) => {
                check_table_idx(self.ctx.tables.len(), idx)?;
                let tab = self.ctx.tables[idx as usize];
                let ty = ValType::from_ref_type(tab.elem_type);
                self.pop_expect(addr_ty(tab.limits.is_64))?;
                self.push_val(ty);
            }
            Instr::TableSet(idx) => {
                check_table_idx(self.ctx.tables.len(), idx)?;
                let tab = self.ctx.tables[idx as usize];
                let ty = ValType::from_ref_type(tab.elem_type);
                self.pop_expect(ty)?;
                self.pop_expect(addr_ty(tab.limits.is_64))?;
            }
            Instr::TableInit {
                elem_idx,
                table_idx,
            } => {
                check_table_idx(self.ctx.tables.len(), table_idx)?;
                let elem = self
                    .ctx
                    .elements
                    .get(elem_idx as usize)
                    .ok_or(ValidateError::ElemIndexOutOfBounds(elem_idx))?;
                let tab = self.ctx.tables[table_idx as usize];
                if elem.elem_type != tab.elem_type {
                    return Err(ValidateError::TableTypeMismatch {
                        expected: tab.elem_type,
                        found: elem.elem_type,
                    });
                }
                self.pop_expect(ValType::I32)?; // len (always i32)
                self.pop_expect(ValType::I32)?; // src in elem segment (always i32)
                self.pop_expect(addr_ty(tab.limits.is_64))?; // dst in table
            }
            Instr::ElemDrop(elem_idx) => {
                if (elem_idx as usize) >= self.ctx.elements.len() {
                    return Err(ValidateError::ElemIndexOutOfBounds(elem_idx));
                }
            }
            Instr::TableCopy { dst, src } => {
                check_table_idx(self.ctx.tables.len(), dst)?;
                check_table_idx(self.ctx.tables.len(), src)?;
                let dst_tab = self.ctx.tables[dst as usize];
                let src_tab = self.ctx.tables[src as usize];
                if dst_tab.elem_type != src_tab.elem_type {
                    return Err(ValidateError::TableTypeMismatch {
                        expected: dst_tab.elem_type,
                        found: src_tab.elem_type,
                    });
                }
                // Core 3.0: copy length is i64 only if BOTH tables are 64-bit.
                let len_ty = addr_ty(dst_tab.limits.is_64 && src_tab.limits.is_64);
                self.pop_expect(len_ty)?;
                self.pop_expect(addr_ty(src_tab.limits.is_64))?;
                self.pop_expect(addr_ty(dst_tab.limits.is_64))?;
            }
            Instr::TableGrow(idx) => {
                check_table_idx(self.ctx.tables.len(), idx)?;
                let tab = self.ctx.tables[idx as usize];
                let ty = ValType::from_ref_type(tab.elem_type);
                let idx_ty = addr_ty(tab.limits.is_64);
                self.pop_expect(idx_ty)?;
                self.pop_expect(ty)?;
                self.push_val(idx_ty);
            }
            Instr::TableSize(idx) => {
                check_table_idx(self.ctx.tables.len(), idx)?;
                self.push_val(addr_ty(self.ctx.tables[idx as usize].limits.is_64));
            }
            Instr::TableFill(idx) => {
                check_table_idx(self.ctx.tables.len(), idx)?;
                let tab = self.ctx.tables[idx as usize];
                let ty = ValType::from_ref_type(tab.elem_type);
                let idx_ty = addr_ty(tab.limits.is_64);
                self.pop_expect(idx_ty)?;
                self.pop_expect(ty)?;
                self.pop_expect(idx_ty)?;
            }

            // Memory loads & stores
            Instr::I32Load(ma) => self.check_load(ma, 2, ValType::I32)?,
            Instr::I64Load(ma) => self.check_load(ma, 3, ValType::I64)?,
            Instr::F32Load(ma) => self.check_load(ma, 2, ValType::F32)?,
            Instr::F64Load(ma) => self.check_load(ma, 3, ValType::F64)?,
            Instr::I32Load8S(ma) | Instr::I32Load8U(ma) => self.check_load(ma, 0, ValType::I32)?,
            Instr::I32Load16S(ma) | Instr::I32Load16U(ma) => {
                self.check_load(ma, 1, ValType::I32)?;
            }
            Instr::I64Load8S(ma) | Instr::I64Load8U(ma) => self.check_load(ma, 0, ValType::I64)?,
            Instr::I64Load16S(ma) | Instr::I64Load16U(ma) => {
                self.check_load(ma, 1, ValType::I64)?;
            }
            Instr::I64Load32S(ma) | Instr::I64Load32U(ma) => {
                self.check_load(ma, 2, ValType::I64)?;
            }
            Instr::I32Store(ma) => self.check_store(ma, 2, ValType::I32)?,
            Instr::I64Store(ma) => self.check_store(ma, 3, ValType::I64)?,
            Instr::F32Store(ma) => self.check_store(ma, 2, ValType::F32)?,
            Instr::F64Store(ma) => self.check_store(ma, 3, ValType::F64)?,
            Instr::I32Store8(ma) => self.check_store(ma, 0, ValType::I32)?,
            Instr::I32Store16(ma) => self.check_store(ma, 1, ValType::I32)?,
            Instr::I64Store8(ma) => self.check_store(ma, 0, ValType::I64)?,
            Instr::I64Store16(ma) => self.check_store(ma, 1, ValType::I64)?,
            Instr::I64Store32(ma) => self.check_store(ma, 2, ValType::I64)?,

            Instr::MemorySize(m) => {
                check_mem_idx(self.ctx.memories.len(), m)?;
                self.push_val(addr_ty(self.ctx.memories[m as usize].limits.is_64));
            }
            Instr::MemoryGrow(m) => {
                check_mem_idx(self.ctx.memories.len(), m)?;
                let idx_ty = addr_ty(self.ctx.memories[m as usize].limits.is_64);
                self.pop_expect(idx_ty)?;
                self.push_val(idx_ty);
            }
            Instr::MemoryInit { data_idx, mem_idx } => {
                if self.ctx.data_count.is_none() {
                    return Err(ValidateError::DataCountRequired);
                }
                check_mem_idx(self.ctx.memories.len(), mem_idx)?;
                if (data_idx as usize) >= self.ctx.num_data {
                    return Err(ValidateError::DataIndexOutOfBounds(data_idx));
                }
                self.pop_expect(ValType::I32)?; // len (always i32)
                self.pop_expect(ValType::I32)?; // src in data segment (always i32)
                self.pop_expect(addr_ty(self.ctx.memories[mem_idx as usize].limits.is_64))?;
            }
            Instr::DataDrop(data_idx) => {
                if self.ctx.data_count.is_none() {
                    return Err(ValidateError::DataCountRequired);
                }
                if (data_idx as usize) >= self.ctx.num_data {
                    return Err(ValidateError::DataIndexOutOfBounds(data_idx));
                }
            }
            Instr::MemoryCopy { dst, src } => {
                check_mem_idx(self.ctx.memories.len(), dst)?;
                check_mem_idx(self.ctx.memories.len(), src)?;
                let dst64 = self.ctx.memories[dst as usize].limits.is_64;
                let src64 = self.ctx.memories[src as usize].limits.is_64;
                // Core 3.0: copy length is i64 only if BOTH memories are 64-bit.
                self.pop_expect(addr_ty(dst64 && src64))?;
                self.pop_expect(addr_ty(src64))?;
                self.pop_expect(addr_ty(dst64))?;
            }
            Instr::MemoryFill(m) => {
                check_mem_idx(self.ctx.memories.len(), m)?;
                let idx_ty = addr_ty(self.ctx.memories[m as usize].limits.is_64);
                self.pop_expect(idx_ty)?; // len
                self.pop_expect(ValType::I32)?; // val (always i32)
                self.pop_expect(idx_ty)?; // dst
            }

            // Constants
            Instr::I32Const(_) => self.push_val(ValType::I32),
            Instr::I64Const(_) => self.push_val(ValType::I64),
            Instr::F32Const(_) => self.push_val(ValType::F32),
            Instr::F64Const(_) => self.push_val(ValType::F64),

            // Comparisons
            Instr::I32Eqz => self.check_unop(ValType::I32)?,
            Instr::I32Eq
            | Instr::I32Ne
            | Instr::I32LtS
            | Instr::I32LtU
            | Instr::I32GtS
            | Instr::I32GtU
            | Instr::I32LeS
            | Instr::I32LeU
            | Instr::I32GeS
            | Instr::I32GeU => self.check_relop(ValType::I32)?,

            Instr::I64Eqz => self.check_cvtop(ValType::I64, ValType::I32)?,
            Instr::I64Eq
            | Instr::I64Ne
            | Instr::I64LtS
            | Instr::I64LtU
            | Instr::I64GtS
            | Instr::I64GtU
            | Instr::I64LeS
            | Instr::I64LeU
            | Instr::I64GeS
            | Instr::I64GeU => self.check_relop(ValType::I64)?,

            Instr::F32Eq
            | Instr::F32Ne
            | Instr::F32Lt
            | Instr::F32Gt
            | Instr::F32Le
            | Instr::F32Ge => self.check_relop(ValType::F32)?,

            Instr::F64Eq
            | Instr::F64Ne
            | Instr::F64Lt
            | Instr::F64Gt
            | Instr::F64Le
            | Instr::F64Ge => self.check_relop(ValType::F64)?,

            // Numeric unary / binary
            Instr::I32Clz
            | Instr::I32Ctz
            | Instr::I32Popcnt
            | Instr::I32Extend8S
            | Instr::I32Extend16S => self.check_unop(ValType::I32)?,

            Instr::I32Add
            | Instr::I32Sub
            | Instr::I32Mul
            | Instr::I32DivS
            | Instr::I32DivU
            | Instr::I32RemS
            | Instr::I32RemU
            | Instr::I32And
            | Instr::I32Or
            | Instr::I32Xor
            | Instr::I32Shl
            | Instr::I32ShrS
            | Instr::I32ShrU
            | Instr::I32Rotl
            | Instr::I32Rotr => self.check_binop(ValType::I32)?,

            Instr::I64Clz
            | Instr::I64Ctz
            | Instr::I64Popcnt
            | Instr::I64Extend8S
            | Instr::I64Extend16S
            | Instr::I64Extend32S => self.check_unop(ValType::I64)?,

            Instr::I64Add
            | Instr::I64Sub
            | Instr::I64Mul
            | Instr::I64DivS
            | Instr::I64DivU
            | Instr::I64RemS
            | Instr::I64RemU
            | Instr::I64And
            | Instr::I64Or
            | Instr::I64Xor
            | Instr::I64Shl
            | Instr::I64ShrS
            | Instr::I64ShrU
            | Instr::I64Rotl
            | Instr::I64Rotr => self.check_binop(ValType::I64)?,

            Instr::F32Abs
            | Instr::F32Neg
            | Instr::F32Ceil
            | Instr::F32Floor
            | Instr::F32Trunc
            | Instr::F32Nearest
            | Instr::F32Sqrt => self.check_unop(ValType::F32)?,

            Instr::F32Add
            | Instr::F32Sub
            | Instr::F32Mul
            | Instr::F32Div
            | Instr::F32Min
            | Instr::F32Max
            | Instr::F32Copysign => self.check_binop(ValType::F32)?,

            Instr::F64Abs
            | Instr::F64Neg
            | Instr::F64Ceil
            | Instr::F64Floor
            | Instr::F64Trunc
            | Instr::F64Nearest
            | Instr::F64Sqrt => self.check_unop(ValType::F64)?,

            Instr::F64Add
            | Instr::F64Sub
            | Instr::F64Mul
            | Instr::F64Div
            | Instr::F64Min
            | Instr::F64Max
            | Instr::F64Copysign => self.check_binop(ValType::F64)?,

            // Conversions
            Instr::I32WrapI64 => self.check_cvtop(ValType::I64, ValType::I32)?,
            Instr::I32TruncF32S
            | Instr::I32TruncF32U
            | Instr::I32ReinterpretF32
            | Instr::I32TruncSatF32S
            | Instr::I32TruncSatF32U => self.check_cvtop(ValType::F32, ValType::I32)?,
            Instr::I32TruncF64S
            | Instr::I32TruncF64U
            | Instr::I32TruncSatF64S
            | Instr::I32TruncSatF64U => self.check_cvtop(ValType::F64, ValType::I32)?,
            Instr::I64ExtendI32S | Instr::I64ExtendI32U => {
                self.check_cvtop(ValType::I32, ValType::I64)?;
            }
            Instr::I64TruncF32S
            | Instr::I64TruncF32U
            | Instr::I64TruncSatF32S
            | Instr::I64TruncSatF32U => self.check_cvtop(ValType::F32, ValType::I64)?,
            Instr::I64TruncF64S
            | Instr::I64TruncF64U
            | Instr::I64ReinterpretF64
            | Instr::I64TruncSatF64S
            | Instr::I64TruncSatF64U => self.check_cvtop(ValType::F64, ValType::I64)?,
            Instr::F32ConvertI32S | Instr::F32ConvertI32U | Instr::F32ReinterpretI32 => {
                self.check_cvtop(ValType::I32, ValType::F32)?;
            }
            Instr::F32ConvertI64S | Instr::F32ConvertI64U => {
                self.check_cvtop(ValType::I64, ValType::F32)?;
            }
            Instr::F32DemoteF64 => self.check_cvtop(ValType::F64, ValType::F32)?,
            Instr::F64ConvertI32S | Instr::F64ConvertI32U => {
                self.check_cvtop(ValType::I32, ValType::F64)?;
            }
            Instr::F64ConvertI64S | Instr::F64ConvertI64U | Instr::F64ReinterpretI64 => {
                self.check_cvtop(ValType::I64, ValType::F64)?;
            }
            Instr::F64PromoteF32 => self.check_cvtop(ValType::F32, ValType::F64)?,

            Instr::Simd(s) => {
                self.uses_v128 = true;
                self.step_simd(s)?;
            }
        }
        Ok(())
    }

    fn check_lane(lane: u8, max: u8) -> Result<(), ValidateError> {
        if lane >= max {
            return Err(ValidateError::InvalidLaneIndex { lane, max });
        }
        Ok(())
    }

    fn check_load_lane(
        &mut self,
        memarg: MemArg,
        natural_align: u32,
        lane: u8,
        max_lanes: u8,
    ) -> Result<(), ValidateError> {
        Self::check_lane(lane, max_lanes)?;
        let idx_ty = self.check_memarg(memarg, natural_align)?;
        self.pop_expect(ValType::V128)?;
        self.pop_expect(idx_ty)?;
        self.push_val(ValType::V128);
        Ok(())
    }

    fn check_store_lane(
        &mut self,
        memarg: MemArg,
        natural_align: u32,
        lane: u8,
        max_lanes: u8,
    ) -> Result<(), ValidateError> {
        Self::check_lane(lane, max_lanes)?;
        let idx_ty = self.check_memarg(memarg, natural_align)?;
        self.pop_expect(ValType::V128)?;
        self.pop_expect(idx_ty)?;
        Ok(())
    }

    fn check_simd_ternop(&mut self) -> Result<(), ValidateError> {
        self.pop_expect(ValType::V128)?;
        self.pop_expect(ValType::V128)?;
        self.pop_expect(ValType::V128)?;
        self.push_val(ValType::V128);
        Ok(())
    }

    fn check_simd_shift(&mut self) -> Result<(), ValidateError> {
        self.pop_expect(ValType::I32)?;
        self.pop_expect(ValType::V128)?;
        self.push_val(ValType::V128);
        Ok(())
    }

    fn step_simd(&mut self, s: SimdInstr) -> Result<(), ValidateError> {
        match s {
            // Loads & stores
            SimdInstr::V128Load(ma) => self.check_load(ma, 4, ValType::V128)?,
            SimdInstr::V128Load8x8S(ma)
            | SimdInstr::V128Load8x8U(ma)
            | SimdInstr::V128Load16x4S(ma)
            | SimdInstr::V128Load16x4U(ma)
            | SimdInstr::V128Load32x2S(ma)
            | SimdInstr::V128Load32x2U(ma)
            | SimdInstr::V128Load64Splat(ma)
            | SimdInstr::V128Load64Zero(ma) => self.check_load(ma, 3, ValType::V128)?,
            SimdInstr::V128Load8Splat(ma) => self.check_load(ma, 0, ValType::V128)?,
            SimdInstr::V128Load16Splat(ma) => self.check_load(ma, 1, ValType::V128)?,
            SimdInstr::V128Load32Splat(ma) | SimdInstr::V128Load32Zero(ma) => {
                self.check_load(ma, 2, ValType::V128)?;
            }
            SimdInstr::V128Store(ma) => self.check_store(ma, 4, ValType::V128)?,
            SimdInstr::V128Load8Lane { memarg, lane } => {
                self.check_load_lane(memarg, 0, lane, 16)?
            }
            SimdInstr::V128Load16Lane { memarg, lane } => {
                self.check_load_lane(memarg, 1, lane, 8)?
            }
            SimdInstr::V128Load32Lane { memarg, lane } => {
                self.check_load_lane(memarg, 2, lane, 4)?
            }
            SimdInstr::V128Load64Lane { memarg, lane } => {
                self.check_load_lane(memarg, 3, lane, 2)?
            }
            SimdInstr::V128Store8Lane { memarg, lane } => {
                self.check_store_lane(memarg, 0, lane, 16)?;
            }
            SimdInstr::V128Store16Lane { memarg, lane } => {
                self.check_store_lane(memarg, 1, lane, 8)?;
            }
            SimdInstr::V128Store32Lane { memarg, lane } => {
                self.check_store_lane(memarg, 2, lane, 4)?;
            }
            SimdInstr::V128Store64Lane { memarg, lane } => {
                self.check_store_lane(memarg, 3, lane, 2)?;
            }

            // Const & shuffle
            SimdInstr::V128Const(_) => self.push_val(ValType::V128),
            SimdInstr::I8x16Shuffle(lanes) => {
                for l in lanes {
                    Self::check_lane(l, 32)?;
                }
                self.check_binop(ValType::V128)?;
            }

            // Splats
            SimdInstr::I8x16Splat | SimdInstr::I16x8Splat | SimdInstr::I32x4Splat => {
                self.check_cvtop(ValType::I32, ValType::V128)?;
            }
            SimdInstr::I64x2Splat => self.check_cvtop(ValType::I64, ValType::V128)?,
            SimdInstr::F32x4Splat => self.check_cvtop(ValType::F32, ValType::V128)?,
            SimdInstr::F64x2Splat => self.check_cvtop(ValType::F64, ValType::V128)?,

            // Lane extract
            SimdInstr::I8x16ExtractLaneS(lane) | SimdInstr::I8x16ExtractLaneU(lane) => {
                Self::check_lane(lane, 16)?;
                self.check_cvtop(ValType::V128, ValType::I32)?;
            }
            SimdInstr::I16x8ExtractLaneS(lane) | SimdInstr::I16x8ExtractLaneU(lane) => {
                Self::check_lane(lane, 8)?;
                self.check_cvtop(ValType::V128, ValType::I32)?;
            }
            SimdInstr::I32x4ExtractLane(lane) => {
                Self::check_lane(lane, 4)?;
                self.check_cvtop(ValType::V128, ValType::I32)?;
            }
            SimdInstr::I64x2ExtractLane(lane) => {
                Self::check_lane(lane, 2)?;
                self.check_cvtop(ValType::V128, ValType::I64)?;
            }
            SimdInstr::F32x4ExtractLane(lane) => {
                Self::check_lane(lane, 4)?;
                self.check_cvtop(ValType::V128, ValType::F32)?;
            }
            SimdInstr::F64x2ExtractLane(lane) => {
                Self::check_lane(lane, 2)?;
                self.check_cvtop(ValType::V128, ValType::F64)?;
            }

            // Lane replace
            SimdInstr::I8x16ReplaceLane(lane) => {
                Self::check_lane(lane, 16)?;
                self.pop_expect(ValType::I32)?;
                self.pop_expect(ValType::V128)?;
                self.push_val(ValType::V128);
            }
            SimdInstr::I16x8ReplaceLane(lane) => {
                Self::check_lane(lane, 8)?;
                self.pop_expect(ValType::I32)?;
                self.pop_expect(ValType::V128)?;
                self.push_val(ValType::V128);
            }
            SimdInstr::I32x4ReplaceLane(lane) => {
                Self::check_lane(lane, 4)?;
                self.pop_expect(ValType::I32)?;
                self.pop_expect(ValType::V128)?;
                self.push_val(ValType::V128);
            }
            SimdInstr::I64x2ReplaceLane(lane) => {
                Self::check_lane(lane, 2)?;
                self.pop_expect(ValType::I64)?;
                self.pop_expect(ValType::V128)?;
                self.push_val(ValType::V128);
            }
            SimdInstr::F32x4ReplaceLane(lane) => {
                Self::check_lane(lane, 4)?;
                self.pop_expect(ValType::F32)?;
                self.pop_expect(ValType::V128)?;
                self.push_val(ValType::V128);
            }
            SimdInstr::F64x2ReplaceLane(lane) => {
                Self::check_lane(lane, 2)?;
                self.pop_expect(ValType::F64)?;
                self.pop_expect(ValType::V128)?;
                self.push_val(ValType::V128);
            }

            // v128 -> i32 reductions
            SimdInstr::V128AnyTrue
            | SimdInstr::I8x16AllTrue
            | SimdInstr::I8x16Bitmask
            | SimdInstr::I16x8AllTrue
            | SimdInstr::I16x8Bitmask
            | SimdInstr::I32x4AllTrue
            | SimdInstr::I32x4Bitmask
            | SimdInstr::I64x2AllTrue
            | SimdInstr::I64x2Bitmask => self.check_cvtop(ValType::V128, ValType::I32)?,

            // Shifts (v128, i32) -> v128
            SimdInstr::I8x16Shl
            | SimdInstr::I8x16ShrS
            | SimdInstr::I8x16ShrU
            | SimdInstr::I16x8Shl
            | SimdInstr::I16x8ShrS
            | SimdInstr::I16x8ShrU
            | SimdInstr::I32x4Shl
            | SimdInstr::I32x4ShrS
            | SimdInstr::I32x4ShrU
            | SimdInstr::I64x2Shl
            | SimdInstr::I64x2ShrS
            | SimdInstr::I64x2ShrU => self.check_simd_shift()?,

            // Ternary ops (v128, v128, v128) -> v128
            SimdInstr::V128Bitselect
            | SimdInstr::F32x4RelaxedMadd
            | SimdInstr::F32x4RelaxedNmadd
            | SimdInstr::F64x2RelaxedMadd
            | SimdInstr::F64x2RelaxedNmadd
            | SimdInstr::I8x16RelaxedLaneselect
            | SimdInstr::I16x8RelaxedLaneselect
            | SimdInstr::I32x4RelaxedLaneselect
            | SimdInstr::I64x2RelaxedLaneselect
            | SimdInstr::I32x4RelaxedDotI8x16I7x16AddS => self.check_simd_ternop()?,

            // Unary ops (v128) -> v128
            SimdInstr::V128Not
            | SimdInstr::I8x16Abs
            | SimdInstr::I8x16Neg
            | SimdInstr::I8x16Popcnt
            | SimdInstr::I16x8ExtAddPairwiseI8x16S
            | SimdInstr::I16x8ExtAddPairwiseI8x16U
            | SimdInstr::I16x8Abs
            | SimdInstr::I16x8Neg
            | SimdInstr::I16x8ExtendLowI8x16S
            | SimdInstr::I16x8ExtendHighI8x16S
            | SimdInstr::I16x8ExtendLowI8x16U
            | SimdInstr::I16x8ExtendHighI8x16U
            | SimdInstr::I32x4ExtAddPairwiseI16x8S
            | SimdInstr::I32x4ExtAddPairwiseI16x8U
            | SimdInstr::I32x4Abs
            | SimdInstr::I32x4Neg
            | SimdInstr::I32x4ExtendLowI16x8S
            | SimdInstr::I32x4ExtendHighI16x8S
            | SimdInstr::I32x4ExtendLowI16x8U
            | SimdInstr::I32x4ExtendHighI16x8U
            | SimdInstr::I64x2Abs
            | SimdInstr::I64x2Neg
            | SimdInstr::I64x2ExtendLowI32x4S
            | SimdInstr::I64x2ExtendHighI32x4S
            | SimdInstr::I64x2ExtendLowI32x4U
            | SimdInstr::I64x2ExtendHighI32x4U
            | SimdInstr::F32x4Ceil
            | SimdInstr::F32x4Floor
            | SimdInstr::F32x4Trunc
            | SimdInstr::F32x4Nearest
            | SimdInstr::F32x4Abs
            | SimdInstr::F32x4Neg
            | SimdInstr::F32x4Sqrt
            | SimdInstr::F64x2Ceil
            | SimdInstr::F64x2Floor
            | SimdInstr::F64x2Trunc
            | SimdInstr::F64x2Nearest
            | SimdInstr::F64x2Abs
            | SimdInstr::F64x2Neg
            | SimdInstr::F64x2Sqrt
            | SimdInstr::I32x4TruncSatF32x4S
            | SimdInstr::I32x4TruncSatF32x4U
            | SimdInstr::F32x4ConvertI32x4S
            | SimdInstr::F32x4ConvertI32x4U
            | SimdInstr::I32x4TruncSatF64x2SZero
            | SimdInstr::I32x4TruncSatF64x2UZero
            | SimdInstr::F64x2ConvertLowI32x4S
            | SimdInstr::F64x2ConvertLowI32x4U
            | SimdInstr::F32x4DemoteF64x2Zero
            | SimdInstr::F64x2PromoteLowF32x4
            | SimdInstr::I32x4RelaxedTruncF32x4S
            | SimdInstr::I32x4RelaxedTruncF32x4U
            | SimdInstr::I32x4RelaxedTruncF64x2SZero
            | SimdInstr::I32x4RelaxedTruncF64x2UZero => self.check_unop(ValType::V128)?,

            // Binary ops (v128, v128) -> v128
            SimdInstr::I8x16Swizzle
            | SimdInstr::I8x16RelaxedSwizzle
            | SimdInstr::I8x16Eq
            | SimdInstr::I8x16Ne
            | SimdInstr::I8x16LtS
            | SimdInstr::I8x16LtU
            | SimdInstr::I8x16GtS
            | SimdInstr::I8x16GtU
            | SimdInstr::I8x16LeS
            | SimdInstr::I8x16LeU
            | SimdInstr::I8x16GeS
            | SimdInstr::I8x16GeU
            | SimdInstr::I16x8Eq
            | SimdInstr::I16x8Ne
            | SimdInstr::I16x8LtS
            | SimdInstr::I16x8LtU
            | SimdInstr::I16x8GtS
            | SimdInstr::I16x8GtU
            | SimdInstr::I16x8LeS
            | SimdInstr::I16x8LeU
            | SimdInstr::I16x8GeS
            | SimdInstr::I16x8GeU
            | SimdInstr::I32x4Eq
            | SimdInstr::I32x4Ne
            | SimdInstr::I32x4LtS
            | SimdInstr::I32x4LtU
            | SimdInstr::I32x4GtS
            | SimdInstr::I32x4GtU
            | SimdInstr::I32x4LeS
            | SimdInstr::I32x4LeU
            | SimdInstr::I32x4GeS
            | SimdInstr::I32x4GeU
            | SimdInstr::I64x2Eq
            | SimdInstr::I64x2Ne
            | SimdInstr::I64x2LtS
            | SimdInstr::I64x2GtS
            | SimdInstr::I64x2LeS
            | SimdInstr::I64x2GeS
            | SimdInstr::F32x4Eq
            | SimdInstr::F32x4Ne
            | SimdInstr::F32x4Lt
            | SimdInstr::F32x4Gt
            | SimdInstr::F32x4Le
            | SimdInstr::F32x4Ge
            | SimdInstr::F64x2Eq
            | SimdInstr::F64x2Ne
            | SimdInstr::F64x2Lt
            | SimdInstr::F64x2Gt
            | SimdInstr::F64x2Le
            | SimdInstr::F64x2Ge
            | SimdInstr::V128And
            | SimdInstr::V128AndNot
            | SimdInstr::V128Or
            | SimdInstr::V128Xor
            | SimdInstr::I8x16NarrowI16x8S
            | SimdInstr::I8x16NarrowI16x8U
            | SimdInstr::I8x16Add
            | SimdInstr::I8x16AddSatS
            | SimdInstr::I8x16AddSatU
            | SimdInstr::I8x16Sub
            | SimdInstr::I8x16SubSatS
            | SimdInstr::I8x16SubSatU
            | SimdInstr::I8x16MinS
            | SimdInstr::I8x16MinU
            | SimdInstr::I8x16MaxS
            | SimdInstr::I8x16MaxU
            | SimdInstr::I8x16AvgrU
            | SimdInstr::I16x8Q15MulrSatS
            | SimdInstr::I16x8NarrowI32x4S
            | SimdInstr::I16x8NarrowI32x4U
            | SimdInstr::I16x8Add
            | SimdInstr::I16x8AddSatS
            | SimdInstr::I16x8AddSatU
            | SimdInstr::I16x8Sub
            | SimdInstr::I16x8SubSatS
            | SimdInstr::I16x8SubSatU
            | SimdInstr::I16x8Mul
            | SimdInstr::I16x8MinS
            | SimdInstr::I16x8MinU
            | SimdInstr::I16x8MaxS
            | SimdInstr::I16x8MaxU
            | SimdInstr::I16x8AvgrU
            | SimdInstr::I16x8ExtMulLowI8x16S
            | SimdInstr::I16x8ExtMulHighI8x16S
            | SimdInstr::I16x8ExtMulLowI8x16U
            | SimdInstr::I16x8ExtMulHighI8x16U
            | SimdInstr::I32x4Add
            | SimdInstr::I32x4Sub
            | SimdInstr::I32x4Mul
            | SimdInstr::I32x4MinS
            | SimdInstr::I32x4MinU
            | SimdInstr::I32x4MaxS
            | SimdInstr::I32x4MaxU
            | SimdInstr::I32x4DotI16x8S
            | SimdInstr::I32x4ExtMulLowI16x8S
            | SimdInstr::I32x4ExtMulHighI16x8S
            | SimdInstr::I32x4ExtMulLowI16x8U
            | SimdInstr::I32x4ExtMulHighI16x8U
            | SimdInstr::I64x2Add
            | SimdInstr::I64x2Sub
            | SimdInstr::I64x2Mul
            | SimdInstr::I64x2ExtMulLowI32x4S
            | SimdInstr::I64x2ExtMulHighI32x4S
            | SimdInstr::I64x2ExtMulLowI32x4U
            | SimdInstr::I64x2ExtMulHighI32x4U
            | SimdInstr::F32x4Add
            | SimdInstr::F32x4Sub
            | SimdInstr::F32x4Mul
            | SimdInstr::F32x4Div
            | SimdInstr::F32x4Min
            | SimdInstr::F32x4Max
            | SimdInstr::F32x4PMin
            | SimdInstr::F32x4PMax
            | SimdInstr::F64x2Add
            | SimdInstr::F64x2Sub
            | SimdInstr::F64x2Mul
            | SimdInstr::F64x2Div
            | SimdInstr::F64x2Min
            | SimdInstr::F64x2Max
            | SimdInstr::F64x2PMin
            | SimdInstr::F64x2PMax
            | SimdInstr::F32x4RelaxedMin
            | SimdInstr::F32x4RelaxedMax
            | SimdInstr::F64x2RelaxedMin
            | SimdInstr::F64x2RelaxedMax
            | SimdInstr::I16x8RelaxedQ15MulrS
            | SimdInstr::I16x8RelaxedDotI8x16I7x16S => self.check_binop(ValType::V128)?,
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::binary::{FuncBody, GlobalDef, decode_module};

    fn simple_module(sig: FuncType, body: Vec<Instr>) -> Module {
        Module {
            types: vec![SubType::func(sig)],
            functions: vec![0],
            codes: vec![FuncBody {
                locals: Vec::new(),
                body,
            }],
            ..Module::default()
        }
    }

    #[test]
    fn validate_minimal_add_binary() {
        let wasm: &[u8] = &[
            0x00, 0x61, 0x73, 0x6d, 0x01, 0x00, 0x00, 0x00, // header
            0x01, 0x07, 0x01, 0x60, 0x02, 0x7f, 0x7f, 0x01, 0x7f, // type
            0x03, 0x02, 0x01, 0x00, // func
            0x07, 0x07, 0x01, 0x03, b'a', b'd', b'd', 0x00, 0x00, // export
            0x0a, 0x09, 0x01, 0x07, 0x00, 0x20, 0x00, 0x20, 0x01, 0x6a, 0x0b, // code
        ];
        let vm = validate_module(decode_module(wasm).unwrap()).unwrap();
        assert_eq!(
            vm.func_layouts[0],
            FuncLayout {
                num_params: 2,
                num_locals: 2,
                max_stack: 2,
                uses_v128: false,
            }
        );
        assert_eq!(vm.export("add"), Some((ExportKind::Func, 0)));
        assert_eq!(vm.export("missing"), None);
    }

    #[test]
    fn stack_polymorphic_unreachable_is_valid() {
        let m = simple_module(
            FuncType {
                params: vec![],
                results: vec![ValType::I64],
            },
            vec![
                Instr::Unreachable,
                Instr::I32Add, // consumes two polymorphic values, produces i32
                Instr::Drop,
                Instr::End, // polymorphic satisfies i64 return
            ],
        );
        validate_module(m).expect("unreachable makes subsequent dead stack ops polymorphic");
    }

    #[test]
    fn type_mismatch_in_unreachable_still_fails() {
        let m = simple_module(
            FuncType {
                params: vec![],
                results: vec![],
            },
            vec![
                Instr::Unreachable,
                Instr::I32Const(1),
                Instr::I64Add, // concrete i32 cannot satisfy i64 operand
                Instr::Drop,
                Instr::End,
            ],
        );
        assert!(matches!(
            validate_module(m),
            Err(ValidateError::TypeMismatch { .. })
        ));
    }

    #[test]
    fn multi_value_block_and_if_else_validation() {
        let mut m = Module::default();
        m.types.push(SubType::func(FuncType {
            params: vec![ValType::I32],
            results: vec![ValType::I32, ValType::I64],
        }));
        m.types.push(SubType::func(FuncType {
            params: vec![ValType::I32],
            results: vec![ValType::I32, ValType::I64],
        }));
        m.functions.push(0);
        m.codes.push(FuncBody {
            locals: vec![],
            body: vec![
                Instr::LocalGet(0),
                Instr::LocalGet(0),
                Instr::If(BlockType::TypeIdx(1)),
                Instr::I64Const(10),
                Instr::Else,
                Instr::I64Const(20),
                Instr::End,
                Instr::End,
            ],
        });
        let vm = validate_module(m).unwrap();
        assert_eq!(vm.func_layouts[0].max_stack, 2);
    }

    #[test]
    fn reject_excessive_alignment_and_immutable_global_set() {
        let mut m = simple_module(
            FuncType {
                params: vec![ValType::I32],
                results: vec![ValType::I32],
            },
            vec![
                Instr::LocalGet(0),
                Instr::I32Load(MemArg {
                    align: 3, // 8 bytes > natural 4 bytes for i32.load
                    offset: 0,
                    mem_idx: 0,
                }),
                Instr::End,
            ],
        );
        m.memories.push(MemType {
            limits: Limits {
                is_64: false,
                min: 1,
                max: None,
            },
        });
        assert_eq!(
            validate_module(m),
            Err(ValidateError::AlignmentTooLarge {
                align: 3,
                natural: 2
            })
        );

        let mut m2 = simple_module(
            FuncType {
                params: vec![],
                results: vec![],
            },
            vec![Instr::I32Const(1), Instr::GlobalSet(0), Instr::End],
        );
        m2.globals.push(GlobalDef {
            ty: GlobalType {
                val_type: ValType::I32,
                mutable: false,
            },
            init: vec![Instr::I32Const(0), Instr::End],
        });
        assert_eq!(
            validate_module(m2),
            Err(ValidateError::ImmutableGlobalSet(0))
        );
    }

    #[test]
    fn reject_if_without_else_mismatched_signature() {
        let m = simple_module(
            FuncType {
                params: vec![ValType::I32],
                results: vec![ValType::I32],
            },
            vec![
                Instr::LocalGet(0),
                Instr::If(BlockType::Val(ValType::I32)),
                Instr::I32Const(7),
                Instr::End,
                Instr::End,
            ],
        );
        assert_eq!(
            validate_module(m),
            Err(ValidateError::IfWithoutElseTypeMismatch)
        );
    }

    #[test]
    fn reject_tail_call_result_mismatch() {
        let mut m = Module::default();
        m.types.push(SubType::func(FuncType {
            params: vec![],
            results: vec![ValType::I32],
        }));
        m.types.push(SubType::func(FuncType {
            params: vec![],
            results: vec![ValType::I64],
        }));
        m.functions.extend([0, 1]);
        m.codes.push(FuncBody {
            locals: vec![],
            body: vec![Instr::ReturnCall(1), Instr::End],
        });
        m.codes.push(FuncBody {
            locals: vec![],
            body: vec![Instr::I64Const(0), Instr::End],
        });
        assert!(matches!(
            validate_module(m),
            Err(ValidateError::TypeMismatch { .. })
        ));
    }

    #[test]
    fn validator_enforces_data_count_limits_exports_start_and_ref_rules() {
        // 1. memory.init without DataCount section must fail.
        let mut m = simple_module(
            FuncType {
                params: vec![],
                results: vec![],
            },
            vec![
                Instr::I32Const(0),
                Instr::I32Const(0),
                Instr::I32Const(0),
                Instr::MemoryInit {
                    data_idx: 0,
                    mem_idx: 0,
                },
                Instr::End,
            ],
        );
        m.memories.push(MemType {
            limits: Limits {
                is_64: false,
                min: 1,
                max: None,
            },
        });
        m.data.push(crate::binary::DataSegment {
            mode: DataMode::Passive,
            data: vec![1, 2, 3],
        });
        assert_eq!(validate_module(m), Err(ValidateError::DataCountRequired));

        // 2. DataCount mismatch must fail.
        let m = Module {
            data_count: Some(2),
            ..Module::default()
        };
        assert_eq!(
            validate_module(m),
            Err(ValidateError::DataCountMismatch {
                declared: 2,
                actual: 0
            })
        );

        // 3. Duplicate export names must fail.
        let mut m = simple_module(
            FuncType {
                params: vec![],
                results: vec![],
            },
            vec![Instr::End],
        );
        m.exports.push(crate::binary::Export {
            name: "dup".to_owned(),
            kind: ExportKind::Func,
            index: 0,
        });
        m.exports.push(crate::binary::Export {
            name: "dup".to_owned(),
            kind: ExportKind::Func,
            index: 0,
        });
        assert_eq!(
            validate_module(m),
            Err(ValidateError::DuplicateExport("dup".to_owned()))
        );

        // 4. Start function with non-empty signature must fail.
        let mut m = simple_module(
            FuncType {
                params: vec![ValType::I32],
                results: vec![],
            },
            vec![Instr::End],
        );
        m.start = Some(0);
        assert_eq!(
            validate_module(m),
            Err(ValidateError::InvalidStartSignature)
        );

        // 5. Limits min > max and memory > MAX_MEM32_PAGES must fail.
        let mut m = Module::default();
        m.memories.push(MemType {
            limits: Limits {
                is_64: false,
                min: 4,
                max: Some(2),
            },
        });
        assert_eq!(
            validate_module(m),
            Err(ValidateError::InvalidLimits { min: 4, max: 2 })
        );
        let mut m = Module::default();
        m.memories.push(MemType {
            limits: Limits {
                is_64: false,
                min: u64::from(MAX_MEM32_PAGES) + 1,
                max: None,
            },
        });
        assert_eq!(
            validate_module(m),
            Err(ValidateError::MemorySizeExceedsLimit(
                u64::from(MAX_MEM32_PAGES) + 1
            ))
        );

        // 6. Undeclared ref.func must fail; untyped select on funcref must fail.
        let m = simple_module(
            FuncType {
                params: vec![],
                results: vec![ValType::FUNCREF],
            },
            vec![Instr::RefFunc(0), Instr::End],
        );
        assert_eq!(validate_module(m), Err(ValidateError::UndeclaredFuncRef(0)));

        let m = simple_module(
            FuncType {
                params: vec![],
                results: vec![ValType::FUNCREF],
            },
            vec![
                Instr::RefNull(crate::binary::HeapType::Func),
                Instr::RefNull(crate::binary::HeapType::Func),
                Instr::I32Const(1),
                Instr::Select(None),
                Instr::End,
            ],
        );
        assert_eq!(validate_module(m), Err(ValidateError::InvalidSelectType));

        // 7. Table element type mismatch in table.copy must fail.
        let mut m = simple_module(
            FuncType {
                params: vec![],
                results: vec![],
            },
            vec![
                Instr::I32Const(0),
                Instr::I32Const(0),
                Instr::I32Const(1),
                Instr::TableCopy { dst: 0, src: 1 },
                Instr::End,
            ],
        );
        m.tables.push(
            TableType {
                elem_type: RefType::FUNCREF,
                limits: Limits {
                    is_64: false,
                    min: 1,
                    max: None,
                },
            }
            .into(),
        );
        m.tables.push(
            TableType {
                elem_type: RefType::EXTERNREF,
                limits: Limits {
                    is_64: false,
                    min: 1,
                    max: None,
                },
            }
            .into(),
        );
        assert_eq!(
            validate_module(m),
            Err(ValidateError::TableTypeMismatch {
                expected: RefType::FUNCREF,
                found: RefType::EXTERNREF
            })
        );

        // 8. br_table with mismatched target arities must fail.
        let m = simple_module(
            FuncType {
                params: vec![],
                results: vec![ValType::I32],
            },
            vec![
                Instr::Block(BlockType::Empty),
                Instr::I32Const(0),
                Instr::BrTable {
                    targets: vec![0],
                    default: 1, // func expects i32, inner block expects empty
                },
                Instr::End,
                Instr::I32Const(0),
                Instr::End,
            ],
        );
        assert!(matches!(
            validate_module(m),
            Err(ValidateError::TypeMismatch { .. })
        ));

        // 9. Extended const exprs (i32.add/sub/mul) are valid, mutable global.get is invalid.
        let mut m = Module::default();
        m.globals.push(GlobalDef {
            ty: GlobalType {
                val_type: ValType::I32,
                mutable: false,
            },
            init: vec![
                Instr::I32Const(6),
                Instr::I32Const(7),
                Instr::I32Mul,
                Instr::End,
            ],
        });
        validate_module(m).expect("extended const expr valid");

        // Core 3.0 allows referencing a prior immutable local global in a constant expression.
        let mut m = Module::default();
        m.globals.push(GlobalDef {
            ty: GlobalType {
                val_type: ValType::I32,
                mutable: false,
            },
            init: vec![Instr::I32Const(1), Instr::End],
        });
        m.globals.push(GlobalDef {
            ty: GlobalType {
                val_type: ValType::I32,
                mutable: false,
            },
            init: vec![Instr::GlobalGet(0), Instr::End],
        });
        validate_module(m).expect("Core 3.0 prior immutable global in const expr is valid");

        // Mutable global (local or imported) cannot be read in a constant expression.
        let mut m = Module::default();
        m.globals.push(GlobalDef {
            ty: GlobalType {
                val_type: ValType::I32,
                mutable: true,
            },
            init: vec![Instr::I32Const(1), Instr::End],
        });
        m.globals.push(GlobalDef {
            ty: GlobalType {
                val_type: ValType::I32,
                mutable: false,
            },
            init: vec![Instr::GlobalGet(0), Instr::End],
        });
        assert!(matches!(
            validate_module(m),
            Err(ValidateError::InvalidConstExpr(_))
        ));

        // Forward reference to a later local global is out of bounds.
        let mut m = Module::default();
        m.globals.push(GlobalDef {
            ty: GlobalType {
                val_type: ValType::I32,
                mutable: false,
            },
            init: vec![Instr::GlobalGet(1), Instr::End],
        });
        m.globals.push(GlobalDef {
            ty: GlobalType {
                val_type: ValType::I32,
                mutable: false,
            },
            init: vec![Instr::I32Const(1), Instr::End],
        });
        assert_eq!(
            validate_module(m),
            Err(ValidateError::GlobalIndexOutOfBounds(1))
        );
    }

    #[test]
    fn reject_malformed_programmatic_modules_and_allow_readonly_inspection() {
        // 1. Extra body without function declaration.
        let mut extra_body = Module::default();
        extra_body.codes.push(FuncBody {
            locals: vec![],
            body: vec![Instr::End],
        });
        assert_eq!(
            validate_module(extra_body),
            Err(ValidateError::FunctionBodyCountMismatch {
                functions: 0,
                codes: 1,
            })
        );

        // 2. Missing body for declared function.
        let mut missing_body = Module::default();
        missing_body.types.push(SubType::func(FuncType {
            params: vec![],
            results: vec![],
        }));
        missing_body.functions.push(0);
        assert_eq!(
            validate_module(missing_body),
            Err(ValidateError::FunctionBodyCountMismatch {
                functions: 1,
                codes: 0,
            })
        );

        // 3. Trailing instructions after final function End must not panic.
        let trailing = simple_module(
            FuncType {
                params: vec![],
                results: vec![],
            },
            vec![Instr::End, Instr::Nop],
        );
        assert_eq!(
            validate_module(trailing),
            Err(ValidateError::TrailingInstructions)
        );

        // 4. Positive read-only metadata inspection via accessors.
        let valid = simple_module(
            FuncType {
                params: vec![ValType::I32],
                results: vec![ValType::I32],
            },
            vec![Instr::LocalGet(0), Instr::End],
        );
        let vm = validate_module(valid).unwrap();
        assert_eq!(vm.module().functions.len(), 1);
        assert_eq!(vm.func_types(), &[0]);
        assert_eq!(vm.num_imported_funcs(), 0);
        assert_eq!(vm.func_layouts().len(), 1);
        assert_eq!(vm.func_layouts()[0].num_params(), 1);
        assert_eq!(vm.func_layouts()[0].num_locals(), 1);
        assert_eq!(vm.func_layouts()[0].max_stack(), 1);
        assert!(vm.func_type_opt(0).is_some());
        assert!(vm.func_type_opt(99).is_none());
    }

    #[test]
    fn br_table_large_stack_validates_linearly_and_enforces_limits() {
        // 10,000 stack entries + 10,000 br_table targets validates quickly without O(T*H) cloning.
        let mut body = Vec::with_capacity(10_010);
        for _ in 0..10_000 {
            body.push(Instr::I32Const(1));
        }
        body.push(Instr::I32Const(0)); // selector
        body.push(Instr::BrTable {
            targets: vec![0; 10_000],
            default: 0,
        });
        body.push(Instr::End);
        let m = simple_module(
            FuncType {
                params: vec![],
                results: vec![ValType::I32],
            },
            body,
        );
        let vm = validate_module(m).expect("10k stack + 10k br_table must validate fast");
        assert_eq!(vm.func_layouts()[0].max_stack(), 10_001);

        // Exceeding br_table target limit fails explicitly.
        let m_too_big = simple_module(
            FuncType {
                params: vec![],
                results: vec![],
            },
            vec![
                Instr::I32Const(0),
                Instr::BrTable {
                    targets: vec![0; 10_001],
                    default: 0,
                },
                Instr::End,
            ],
        );
        assert_eq!(
            validate_module(m_too_big),
            Err(ValidateError::LimitExceeded("br_table targets"))
        );

        // Cumulative local limit across multiple functions enforced.
        let small_cfg = DecodeConfig {
            max_total_locals: 5,
            ..DecodeConfig::default()
        };
        let mut m_locals = Module::default();
        m_locals.types.push(SubType::func(FuncType {
            params: vec![],
            results: vec![],
        }));
        m_locals.functions.extend([0, 0]);
        m_locals.codes.extend([
            FuncBody {
                locals: vec![ValType::I32; 3],
                body: vec![Instr::End],
            },
            FuncBody {
                locals: vec![ValType::I32; 3],
                body: vec![Instr::End],
            },
        ]);
        assert_eq!(
            validate_module_with_config(m_locals, small_cfg),
            Err(ValidateError::LimitExceeded("module locals"))
        );
    }

    #[test]
    fn br_table_rejects_mismatched_target_types_even_when_unreachable_and_enforces_max_nesting() {
        // Concrete value on unreachable stack cannot match both [f32] and [i32].
        let m_concrete = simple_module(
            FuncType {
                params: vec![],
                results: vec![ValType::I32],
            },
            vec![
                Instr::Block(BlockType::Val(ValType::I32)),
                Instr::Block(BlockType::Val(ValType::F32)),
                Instr::Unreachable,
                Instr::I32Const(0),
                Instr::I32Const(0),
                Instr::BrTable {
                    targets: vec![0],
                    default: 1,
                },
                Instr::End,
                Instr::Drop,
                Instr::I32Const(0),
                Instr::End,
                Instr::End,
            ],
        );
        assert!(matches!(
            validate_module(m_concrete),
            Err(ValidateError::TypeMismatch { .. })
        ));

        // Pure polymorphic bottom (`unreachable` with no concrete operand) meets both [f32] and [f64]
        // per WebAssembly spec `unreached-valid.wast` ("meet-bottom").
        let m_bottom = simple_module(
            FuncType {
                params: vec![],
                results: vec![ValType::F64],
            },
            vec![
                Instr::Block(BlockType::Val(ValType::F64)),
                Instr::Block(BlockType::Val(ValType::F32)),
                Instr::Unreachable,
                Instr::I32Const(1),
                Instr::BrTable {
                    targets: vec![0, 1],
                    default: 1,
                },
                Instr::End,
                Instr::Drop,
                Instr::F64Const(0.0),
                Instr::End,
                Instr::End,
            ],
        );
        assert!(validate_module(m_bottom).is_ok());

        // Mismatched arity still fails even with pure polymorphic bottom stack.
        let m_arity = simple_module(
            FuncType {
                params: vec![],
                results: vec![ValType::I32],
            },
            vec![
                Instr::Block(BlockType::Val(ValType::I32)),
                Instr::Block(BlockType::Empty),
                Instr::Unreachable,
                Instr::BrTable {
                    targets: vec![0],
                    default: 1,
                },
                Instr::End,
                Instr::I32Const(0),
                Instr::End,
                Instr::End,
            ],
        );
        assert!(matches!(
            validate_module(m_arity),
            Err(ValidateError::TypeMismatch { .. })
        ));

        // Programmatically constructed module exceeding `max_nesting` fails validation.
        let mut body = Vec::new();
        for _ in 0..5 {
            body.push(Instr::Block(BlockType::Empty));
        }
        for _ in 0..5 {
            body.push(Instr::End);
        }
        body.push(Instr::End);
        let nested = simple_module(
            FuncType {
                params: vec![],
                results: vec![],
            },
            body,
        );
        let cfg = DecodeConfig {
            max_nesting: 4,
            ..DecodeConfig::default()
        };
        assert_eq!(
            validate_module_with_config(nested, cfg),
            Err(ValidateError::LimitExceeded("control nesting depth"))
        );
    }
}
