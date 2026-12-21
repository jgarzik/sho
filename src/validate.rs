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
    GcInstr, GlobalType, HeapType, ImportDesc, Instr, Limits, MAX_MEM32_PAGES, MAX_MEM64_PAGES,
    MemArg, MemType, Module, RefType, SimdInstr, TableType, ValType,
};
use crate::types::{
    CanonArrayType, CanonFuncType, CanonHeapType, CanonRefType, CanonStorageType, CanonStructType,
    CanonValType, CanonicalTypeId, TypeRegistry,
};

#[inline]
const fn addr_ty(is_64: bool) -> CanonValType {
    if is_64 {
        CanonValType::I64
    } else {
        CanonValType::I32
    }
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
    InvalidTypeDefinition(String),
    NotAFuncType(u32),
    NotAStructType(u32),
    NotAnArrayType(u32),
    FieldIndexOutOfBounds { type_idx: u32, field_idx: u32 },
    ImmutableField { type_idx: u32, field_idx: u32 },
    PackedFieldRequired,
    UnpackedFieldRequired,
    NonDefaultableType,
    UninitializedLocal(u32),
    InvalidCastType,
    NonNullableTableRequiresInit,
    NonNumericArrayData,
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
            Self::InvalidTypeDefinition(msg) => write!(f, "invalid type definition: {msg}"),
            Self::NotAFuncType(i) => write!(f, "type index {i} is not a function type"),
            Self::NotAStructType(i) => write!(f, "type index {i} is not a struct type"),
            Self::NotAnArrayType(i) => write!(f, "type index {i} is not an array type"),
            Self::FieldIndexOutOfBounds {
                type_idx,
                field_idx,
            } => write!(
                f,
                "field index {field_idx} out of bounds for struct type {type_idx}"
            ),
            Self::ImmutableField {
                type_idx,
                field_idx,
            } => write!(
                f,
                "cannot mutate immutable field {field_idx} of type {type_idx}"
            ),
            Self::PackedFieldRequired => {
                write!(
                    f,
                    "packed storage field required for sign/zero-extended get"
                )
            }
            Self::UnpackedFieldRequired => {
                write!(f, "unpacked storage field required for plain get")
            }
            Self::NonDefaultableType => write!(f, "type is not defaultable"),
            Self::UninitializedLocal(i) => write!(f, "uninitialized local {i}"),
            Self::InvalidCastType => write!(f, "invalid reference cast target type"),
            Self::NonNullableTableRequiresInit => {
                write!(f, "non-nullable table requires an initializer expression")
            }
            Self::NonNumericArrayData => {
                write!(
                    f,
                    "array.new_data / array.init_data requires numeric, vector, or packed array"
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
/// use shoken::binary::{DecodeConfig, Module};
/// use shoken::validate::validate_module_with_config;
/// let mut vm = validate_module_with_config(Module::default(), DecodeConfig::default()).unwrap();
/// vm.func_layouts[0].max_stack = 0;
/// ```
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct FuncLayout {
    num_params: usize,
    num_locals: usize,
    max_stack: usize,
    uses_v128: bool,
    uses_gc: bool,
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

    #[inline]
    pub const fn uses_gc(&self) -> bool {
        self.uses_gc
    }
}

/// Complete type index spaces and validated layouts for a module.
///
/// All fields are private so [`validate_module_with_config`] is the sole constructor and
/// safe callers cannot break compiler invariants:
///
/// ```compile_fail
/// use shoken::binary::{DecodeConfig, Module};
/// use shoken::validate::validate_module_with_config;
/// let mut vm = validate_module_with_config(Module::default(), DecodeConfig::default()).unwrap();
/// vm.module.functions.push(0);
/// ```
#[derive(Clone, Debug, PartialEq)]
pub struct ValidatedModule {
    module: Module,
    /// Canonicalized iso-recursive type registry for this module.
    type_registry: TypeRegistry,
    /// Mapping from module-local `typeidx` to [`CanonicalTypeId`] in `type_registry`.
    canon_types: Vec<CanonicalTypeId>,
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

    /// Returns the module's canonicalized Core 3.0 [`TypeRegistry`].
    #[inline]
    pub fn type_registry(&self) -> &TypeRegistry {
        &self.type_registry
    }

    /// Returns the flat `typeidx -> CanonicalTypeId` map for this module.
    #[inline]
    pub fn canon_types(&self) -> &[CanonicalTypeId] {
        &self.canon_types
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
        self.tag_params_opt(tag_idx)
            .expect("validated tag index is in range")
    }

    /// Returns the parameter types of tag `tag_idx`, or `None` if out of range.
    #[inline]
    pub fn tag_params_opt(&self, tag_idx: u32) -> Option<&[ValType]> {
        let &ty_idx = self.tags.get(tag_idx as usize)?;
        self.module.func_type(ty_idx).map(|ft| ft.params.as_slice())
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

    // Reject hand-built modules whose `rec_groups` and flat `types` disagree.
    if !module.rec_groups.is_empty()
        && !module
            .rec_groups
            .iter()
            .flat_map(|g| g.types.iter())
            .eq(module.types.iter())
    {
        return Err(ValidateError::InvalidTypeDefinition(
            "Module::rec_groups does not match Module::types".to_owned(),
        ));
    }

    // Canonicalize iso-recursive type groups and validate all Core 3.0 subtype declarations.
    let rec_groups = module.ensure_rec_groups();
    let mut type_registry = TypeRegistry::new();
    let canon_types = type_registry
        .register_rec_groups(&rec_groups)
        .map_err(|e| ValidateError::InvalidTypeDefinition(e.to_string()))?;
    for &cid in &canon_types {
        type_registry
            .validate_subtype_entry(cid)
            .map_err(|msg| ValidateError::InvalidTypeDefinition(msg.to_owned()))?;
    }

    for st in &module.types {
        if let Some(ft) = st.as_func() {
            if ft.params.len() > config.max_params {
                return Err(ValidateError::LimitExceeded("function params"));
            }
            if ft.results.len() > config.max_results {
                return Err(ValidateError::LimitExceeded("function results"));
            }
        } else if let Some(struct_ty) = st.as_struct()
            && struct_ty.fields.len() > config.max_struct_fields
        {
            return Err(ValidateError::LimitExceeded("struct fields"));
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
                check_func_type_idx(&type_registry, &canon_types, ty_idx)?;
                func_types.push(ty_idx);
            }
            ImportDesc::Table(tt) => {
                resolve_ref_type(&type_registry, &canon_types, tt.elem_type)?;
                check_limits(tt.limits)?;
                tables.push(tt);
            }
            ImportDesc::Memory(mt) => {
                check_mem_limits(mt.limits)?;
                memories.push(mt);
            }
            ImportDesc::Global(gt) => {
                resolve_val_type(&type_registry, &canon_types, gt.val_type)?;
                globals.push(gt);
            }
            ImportDesc::Tag(tt) => {
                check_tag_type(&type_registry, &canon_types, tt.type_idx)?;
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
        check_func_type_idx(&type_registry, &canon_types, ty_idx)?;
        func_types.push(ty_idx);
    }
    for td in &module.tables {
        resolve_ref_type(&type_registry, &canon_types, td.ty.elem_type)?;
        check_limits(td.ty.limits)?;
        if !td.ty.elem_type.nullable && td.init.is_none() {
            return Err(ValidateError::NonNullableTableRequiresInit);
        }
        tables.push(td.ty);
    }
    for &mt in &module.memories {
        check_mem_limits(mt.limits)?;
        memories.push(mt);
    }
    for &tt in &module.tags {
        check_tag_type(&type_registry, &canon_types, tt.type_idx)?;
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

    // Collect functions declared in globals, elements, tables, and exports for `ref.func` checks.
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
            let expected = CanonValType::Ref(resolve_ref_type(
                &type_registry,
                &canon_types,
                td.ty.elem_type,
            )?);
            validate_const_expr(
                init,
                expected,
                &type_registry,
                &canon_types,
                &globals[..num_imported_globals],
                &func_types,
            )?;
        }
    }

    // Validate local global initializers against globals declared so far
    // (WebAssembly Core 3.0 allows referencing any prior immutable global).
    for g in &module.globals {
        let expected = resolve_val_type(&type_registry, &canon_types, g.ty.val_type)?;
        validate_const_expr(
            &g.init,
            expected,
            &type_registry,
            &canon_types,
            &globals,
            &func_types,
        )?;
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
        let elem_crt = resolve_ref_type(&type_registry, &canon_types, elem.elem_type)?;
        if let ElemMode::Active { table_idx, offset } = &elem.mode {
            check_table_idx(tables.len(), *table_idx)?;
            let expected_ty = tables[*table_idx as usize].elem_type;
            let expected_crt = resolve_ref_type(&type_registry, &canon_types, expected_ty)?;
            if !type_registry.is_subtype_ref(elem_crt, expected_crt) {
                return Err(ValidateError::TableTypeMismatch {
                    expected: expected_ty,
                    found: elem.elem_type,
                });
            }
            let off_ty = addr_ty(tables[*table_idx as usize].limits.is_64);
            validate_const_expr(
                offset,
                off_ty,
                &type_registry,
                &canon_types,
                &globals,
                &func_types,
            )?;
        }
        match &elem.items {
            ElemItems::FuncIndices(idxs) => {
                for &idx in idxs {
                    check_func_idx(func_types.len(), idx)?;
                    let func_cid = canon_types[func_types[idx as usize] as usize];
                    let func_rt = CanonRefType::new(false, CanonHeapType::Canonical(func_cid));
                    if !type_registry.is_subtype_ref(func_rt, elem_crt) {
                        return Err(ValidateError::TableTypeMismatch {
                            expected: elem.elem_type,
                            found: RefType::new(
                                false,
                                HeapType::Concrete(func_types[idx as usize]),
                            ),
                        });
                    }
                }
            }
            ElemItems::Exprs(exprs) => {
                let target_ty = CanonValType::Ref(elem_crt);
                for expr in exprs {
                    validate_const_expr(
                        expr,
                        target_ty,
                        &type_registry,
                        &canon_types,
                        &globals,
                        &func_types,
                    )?;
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
            validate_const_expr(
                offset,
                off_ty,
                &type_registry,
                &canon_types,
                &globals,
                &func_types,
            )?;
        }
    }

    // Pre-resolve canonical types for tables, globals, and element segments once
    // so function-body validation avoids repeating type resolution per opcode.
    let canon_table_elems: Vec<CanonRefType> = tables
        .iter()
        .map(|t| resolve_ref_type(&type_registry, &canon_types, t.elem_type))
        .collect::<Result<_, _>>()?;
    let canon_globals: Vec<CanonValType> = globals
        .iter()
        .map(|g| resolve_val_type(&type_registry, &canon_types, g.val_type))
        .collect::<Result<_, _>>()?;
    let canon_elem_types: Vec<CanonRefType> = module
        .elements
        .iter()
        .map(|e| resolve_ref_type(&type_registry, &canon_types, e.elem_type))
        .collect::<Result<_, _>>()?;

    // Validate all local function bodies.
    let ctx = ModuleContext {
        registry: &type_registry,
        canon_types: &canon_types,
        func_types: &func_types,
        tables: &tables,
        canon_table_elems: &canon_table_elems,
        memories: &memories,
        globals: &globals,
        canon_globals: &canon_globals,
        tags: &tags,
        elements: &module.elements,
        canon_elem_types: &canon_elem_types,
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
        total_module_locals = total_module_locals
            .checked_add(body.locals.len())
            .ok_or(ValidateError::LimitExceeded("module locals"))?;
        if total_module_locals > config.max_total_locals {
            return Err(ValidateError::LimitExceeded("module locals"));
        }
        let ty_idx = module.functions[i];
        let sig = check_func_type_idx(&type_registry, &canon_types, ty_idx)?;
        let layout = validator.validate_body(sig, &body.locals, &body.body)?;
        func_layouts.push(layout);
    }

    Ok(ValidatedModule {
        module,
        type_registry,
        canon_types,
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

fn resolve_heap_type(
    registry: &TypeRegistry,
    canon_types: &[CanonicalTypeId],
    ht: HeapType,
) -> Result<CanonHeapType, ValidateError> {
    registry
        .resolve_heap_type(ht, canon_types)
        .ok_or_else(|| match ht {
            HeapType::Concrete(idx) => ValidateError::TypeIndexOutOfBounds(idx),
            _ => unreachable!("abstract heap type always resolves"),
        })
}

fn resolve_ref_type(
    registry: &TypeRegistry,
    canon_types: &[CanonicalTypeId],
    rt: RefType,
) -> Result<CanonRefType, ValidateError> {
    Ok(CanonRefType::new(
        rt.nullable,
        resolve_heap_type(registry, canon_types, rt.heap)?,
    ))
}

fn resolve_val_type(
    registry: &TypeRegistry,
    canon_types: &[CanonicalTypeId],
    vt: ValType,
) -> Result<CanonValType, ValidateError> {
    Ok(match vt {
        ValType::I32 => CanonValType::I32,
        ValType::I64 => CanonValType::I64,
        ValType::F32 => CanonValType::F32,
        ValType::F64 => CanonValType::F64,
        ValType::V128 => CanonValType::V128,
        ValType::Ref(rt) => CanonValType::Ref(resolve_ref_type(registry, canon_types, rt)?),
    })
}

fn check_func_type_idx<'a>(
    registry: &'a TypeRegistry,
    canon_types: &[CanonicalTypeId],
    idx: u32,
) -> Result<&'a CanonFuncType, ValidateError> {
    let cid = *canon_types
        .get(idx as usize)
        .ok_or(ValidateError::TypeIndexOutOfBounds(idx))?;
    registry
        .get(cid)
        .and_then(|e| e.as_func())
        .ok_or(ValidateError::NotAFuncType(idx))
}

fn check_struct_type_idx<'a>(
    registry: &'a TypeRegistry,
    canon_types: &[CanonicalTypeId],
    idx: u32,
) -> Result<(CanonicalTypeId, &'a CanonStructType), ValidateError> {
    let cid = *canon_types
        .get(idx as usize)
        .ok_or(ValidateError::TypeIndexOutOfBounds(idx))?;
    let st = registry
        .get(cid)
        .and_then(|e| e.as_struct())
        .ok_or(ValidateError::NotAStructType(idx))?;
    Ok((cid, st))
}

fn check_array_type_idx<'a>(
    registry: &'a TypeRegistry,
    canon_types: &[CanonicalTypeId],
    idx: u32,
) -> Result<(CanonicalTypeId, &'a CanonArrayType), ValidateError> {
    let cid = *canon_types
        .get(idx as usize)
        .ok_or(ValidateError::TypeIndexOutOfBounds(idx))?;
    let at = registry
        .get(cid)
        .and_then(|e| e.as_array())
        .ok_or(ValidateError::NotAnArrayType(idx))?;
    Ok((cid, at))
}

fn check_tag_type(
    registry: &TypeRegistry,
    canon_types: &[CanonicalTypeId],
    type_idx: u32,
) -> Result<(), ValidateError> {
    let ft = check_func_type_idx(registry, canon_types, type_idx)?;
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
    expected: CanonValType,
    registry: &TypeRegistry,
    canon_types: &[CanonicalTypeId],
    globals: &[GlobalType],
    func_types: &[u32],
) -> Result<(), ValidateError> {
    let mut stack: Vec<CanonValType> = Vec::new();
    let mut saw_end = false;
    for instr in instrs {
        if saw_end {
            return Err(ValidateError::InvalidConstExpr(
                "trailing instructions after end",
            ));
        }
        match instr {
            Instr::I32Const(_) => stack.push(CanonValType::I32),
            Instr::I64Const(_) => stack.push(CanonValType::I64),
            Instr::F32Const(_) => stack.push(CanonValType::F32),
            Instr::F64Const(_) => stack.push(CanonValType::F64),
            Instr::Simd(SimdInstr::V128Const(_)) => stack.push(CanonValType::V128),
            Instr::RefNull(ht) => {
                let cht = resolve_heap_type(registry, canon_types, *ht)?;
                stack.push(CanonValType::Ref(CanonRefType::new(true, cht)));
            }
            Instr::RefFunc(idx) => {
                check_func_idx(func_types.len(), *idx)?;
                let func_cid = canon_types[func_types[*idx as usize] as usize];
                stack.push(CanonValType::Ref(CanonRefType::new(
                    false,
                    CanonHeapType::Canonical(func_cid),
                )));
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
                stack.push(resolve_val_type(registry, canon_types, g.val_type)?);
            }
            // Core 3.0 extended constant expressions.
            Instr::I32Add | Instr::I32Sub | Instr::I32Mul => {
                pop_const(&mut stack, CanonValType::I32, registry)?;
                pop_const(&mut stack, CanonValType::I32, registry)?;
                stack.push(CanonValType::I32);
            }
            Instr::I64Add | Instr::I64Sub | Instr::I64Mul => {
                pop_const(&mut stack, CanonValType::I64, registry)?;
                pop_const(&mut stack, CanonValType::I64, registry)?;
                stack.push(CanonValType::I64);
            }
            // Core 3.0 WasmGC constant expressions.
            Instr::Gc(GcInstr::RefI31) => {
                pop_const(&mut stack, CanonValType::I32, registry)?;
                stack.push(CanonValType::Ref(CanonRefType::new(
                    false,
                    CanonHeapType::I31,
                )));
            }
            Instr::Gc(GcInstr::StructNew(type_idx)) => {
                let (cid, st) = check_struct_type_idx(registry, canon_types, *type_idx)?;
                for field in st.fields.iter().rev() {
                    pop_const(&mut stack, field.storage.unpack(), registry)?;
                }
                stack.push(CanonValType::Ref(CanonRefType::new(
                    false,
                    CanonHeapType::Canonical(cid),
                )));
            }
            Instr::Gc(GcInstr::StructNewDefault(type_idx)) => {
                let (cid, st) = check_struct_type_idx(registry, canon_types, *type_idx)?;
                if !st.fields.iter().all(|f| f.storage.is_defaultable()) {
                    return Err(ValidateError::NonDefaultableType);
                }
                stack.push(CanonValType::Ref(CanonRefType::new(
                    false,
                    CanonHeapType::Canonical(cid),
                )));
            }
            Instr::Gc(GcInstr::ArrayNew(type_idx)) => {
                let (cid, at) = check_array_type_idx(registry, canon_types, *type_idx)?;
                pop_const(&mut stack, CanonValType::I32, registry)?;
                pop_const(&mut stack, at.element.storage.unpack(), registry)?;
                stack.push(CanonValType::Ref(CanonRefType::new(
                    false,
                    CanonHeapType::Canonical(cid),
                )));
            }
            Instr::Gc(GcInstr::ArrayNewDefault(type_idx)) => {
                let (cid, at) = check_array_type_idx(registry, canon_types, *type_idx)?;
                if !at.element.storage.is_defaultable() {
                    return Err(ValidateError::NonDefaultableType);
                }
                pop_const(&mut stack, CanonValType::I32, registry)?;
                stack.push(CanonValType::Ref(CanonRefType::new(
                    false,
                    CanonHeapType::Canonical(cid),
                )));
            }
            Instr::Gc(GcInstr::ArrayNewFixed { type_idx, len }) => {
                let (cid, at) = check_array_type_idx(registry, canon_types, *type_idx)?;
                let elem_ty = at.element.storage.unpack();
                for _ in 0..*len {
                    pop_const(&mut stack, elem_ty, registry)?;
                }
                stack.push(CanonValType::Ref(CanonRefType::new(
                    false,
                    CanonHeapType::Canonical(cid),
                )));
            }
            Instr::Gc(GcInstr::AnyConvertExtern) => {
                let found = pop_const(&mut stack, CanonValType::EXTERNREF, registry)?;
                let nullable = found.as_ref().is_none_or(|rt| rt.nullable);
                stack.push(CanonValType::Ref(CanonRefType::new(
                    nullable,
                    CanonHeapType::Any,
                )));
            }
            Instr::Gc(GcInstr::ExternConvertAny) => {
                let found = pop_const(&mut stack, CanonValType::ANYREF, registry)?;
                let nullable = found.as_ref().is_none_or(|rt| rt.nullable);
                stack.push(CanonValType::Ref(CanonRefType::new(
                    nullable,
                    CanonHeapType::Extern,
                )));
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
    if stack.len() != 1 || !registry.is_subtype_val(stack[0], expected) {
        return Err(ValidateError::TypeMismatch {
            expected: format!("[{expected:?}]"),
            found: format!("{stack:?}"),
        });
    }
    Ok(())
}

fn pop_const(
    stack: &mut Vec<CanonValType>,
    expected: CanonValType,
    registry: &TypeRegistry,
) -> Result<CanonValType, ValidateError> {
    let found = stack.pop().ok_or(ValidateError::StackUnderflow)?;
    if !registry.is_subtype_val(found, expected) {
        return Err(ValidateError::TypeMismatch {
            expected: format!("{expected:?}"),
            found: format!("{found:?}"),
        });
    }
    Ok(found)
}

struct ModuleContext<'a> {
    registry: &'a TypeRegistry,
    canon_types: &'a [CanonicalTypeId],
    func_types: &'a [u32],
    tables: &'a [TableType],
    canon_table_elems: &'a [CanonRefType],
    memories: &'a [MemType],
    globals: &'a [GlobalType],
    canon_globals: &'a [CanonValType],
    tags: &'a [u32],
    elements: &'a [crate::binary::ElemSegment],
    canon_elem_types: &'a [CanonRefType],
    data_count: Option<u32>,
    num_data: usize,
    declared_funcs: &'a HashSet<u32>,
    config: DecodeConfig,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum TypeList<'a> {
    Slice(&'a [CanonValType]),
    Single(CanonValType),
}

impl<'a> TypeList<'a> {
    #[inline]
    fn as_slice(&self) -> &[CanonValType] {
        match self {
            Self::Slice(s) => s,
            Self::Single(t) => std::slice::from_ref(t),
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum StackVal {
    Known(CanonValType),
    /// Polymorphic bottom reference type (satisfies any reference type, rejects numerics/v128).
    BotRef,
    /// Unconstrained polymorphic bottom type from unreachable control flow.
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
    init_undo_height: usize,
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

#[inline]
fn may_hold_gc_ref(registry: &TypeRegistry, ty: CanonValType) -> bool {
    crate::gc::storage_may_hold_gc_ref(registry, crate::types::CanonStorageType::Val(ty))
}

struct FuncValidator<'a> {
    ctx: &'a ModuleContext<'a>,
    locals: Vec<CanonValType>,
    local_init: Vec<bool>,
    init_undo: Vec<u32>,
    vals: Vec<StackVal>,
    ctrls: Vec<CtrlFrame<'a>>,
    br_table_seen: HashSet<u32>,
    max_stack: usize,
    uses_v128: bool,
    uses_gc: bool,
}

impl<'a> FuncValidator<'a> {
    fn new(ctx: &'a ModuleContext<'a>) -> Self {
        Self {
            ctx,
            locals: Vec::new(),
            local_init: Vec::new(),
            init_undo: Vec::new(),
            vals: Vec::new(),
            ctrls: Vec::new(),
            br_table_seen: HashSet::new(),
            max_stack: 0,
            uses_v128: false,
            uses_gc: false,
        }
    }

    fn validate_body(
        &mut self,
        sig: &'a CanonFuncType,
        declared_locals: &[ValType],
        body: &[Instr],
    ) -> Result<FuncLayout, ValidateError> {
        self.locals.clear();
        self.local_init.clear();
        self.init_undo.clear();
        let total_locals = sig.params.len() + declared_locals.len();
        self.locals.reserve(total_locals);
        self.local_init.reserve(total_locals);
        self.locals.extend_from_slice(&sig.params);
        self.local_init.resize(sig.params.len(), true);
        for &vt in declared_locals {
            let cvt = resolve_val_type(self.ctx.registry, self.ctx.canon_types, vt)?;
            self.locals.push(cvt);
            self.local_init.push(cvt.is_defaultable());
        }
        self.uses_v128 =
            self.locals.contains(&CanonValType::V128) || sig.results.contains(&CanonValType::V128);
        self.uses_gc = self
            .locals
            .iter()
            .chain(sig.results.iter())
            .any(|&t| may_hold_gc_ref(self.ctx.registry, t));
        self.vals.clear();
        self.ctrls.clear();
        self.ctrls.push(CtrlFrame {
            kind: FrameKind::Func,
            params: TypeList::Slice(&sig.params),
            results: TypeList::Slice(&sig.results),
            height: 0,
            init_undo_height: 0,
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
            uses_gc: self.uses_gc,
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
    fn push_val(&mut self, ty: CanonValType) {
        if ty == CanonValType::V128 {
            self.uses_v128 = true;
        }
        if may_hold_gc_ref(self.ctx.registry, ty) {
            self.uses_gc = true;
        }
        self.vals.push(StackVal::Known(ty));
        if self.vals.len() > self.max_stack {
            self.max_stack = self.vals.len();
        }
    }

    #[inline]
    fn push_stack_val(&mut self, v: StackVal) {
        if let StackVal::Known(ty) = v {
            if ty == CanonValType::V128 {
                self.uses_v128 = true;
            }
            if may_hold_gc_ref(self.ctx.registry, ty) {
                self.uses_gc = true;
            }
        }
        self.vals.push(v);
        if self.vals.len() > self.max_stack {
            self.max_stack = self.vals.len();
        }
    }

    #[inline]
    fn push_vals(&mut self, tys: &[CanonValType]) {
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
    fn pop_ref(&mut self) -> Result<Option<CanonRefType>, ValidateError> {
        match self.pop_any()? {
            StackVal::Unknown | StackVal::BotRef => Ok(None),
            StackVal::Known(CanonValType::Ref(rt)) => Ok(Some(rt)),
            StackVal::Known(other) => Err(ValidateError::TypeMismatch {
                expected: "reference type".to_owned(),
                found: format!("{other:?}"),
            }),
        }
    }

    #[inline]
    fn pop_expect(&mut self, expected: CanonValType) -> Result<StackVal, ValidateError> {
        if expected == CanonValType::V128 {
            self.uses_v128 = true;
        }
        let found = self.pop_any()?;
        match found {
            StackVal::Unknown => Ok(StackVal::Unknown),
            StackVal::BotRef => {
                if expected.as_ref().is_some() {
                    Ok(StackVal::BotRef)
                } else {
                    Err(ValidateError::TypeMismatch {
                        expected: format!("{expected:?}"),
                        found: "reference type".to_owned(),
                    })
                }
            }
            StackVal::Known(t) if self.ctx.registry.is_subtype_val(t, expected) => {
                Ok(StackVal::Known(t))
            }
            StackVal::Known(t) => Err(ValidateError::TypeMismatch {
                expected: format!("{expected:?}"),
                found: format!("{t:?}"),
            }),
        }
    }

    #[inline]
    fn pop_expect_many(&mut self, expected: &[CanonValType]) -> Result<(), ValidateError> {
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
        let init_undo_height = self.init_undo.len();
        self.ctrls.push(CtrlFrame {
            kind,
            params,
            results,
            height,
            init_undo_height,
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
        let frame = self.ctrls.pop().expect("non-empty control stack");
        while self.init_undo.len() > frame.init_undo_height {
            let idx = self.init_undo.pop().expect("undo non-empty");
            self.local_init[idx as usize] = false;
        }
        Ok(frame)
    }

    #[inline]
    fn resolve_block_type(
        &self,
        bt: BlockType,
    ) -> Result<(TypeList<'a>, TypeList<'a>), ValidateError> {
        match bt {
            BlockType::Empty => Ok((TypeList::Slice(&[]), TypeList::Slice(&[]))),
            BlockType::Val(t) => {
                let cvt = resolve_val_type(self.ctx.registry, self.ctx.canon_types, t)?;
                Ok((TypeList::Slice(&[]), TypeList::Single(cvt)))
            }
            BlockType::TypeIdx(idx) => {
                let ft = check_func_type_idx(self.ctx.registry, self.ctx.canon_types, idx)?;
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

    /// Validates that the top of the operand stack matches `expected` (under
    /// Core 3.0 subtyping) without mutating or cloning `self.vals`, respecting
    /// frame floor and unreachable polymorphism.
    fn check_stack_top_matches(&self, expected: &[CanonValType]) -> Result<(), ValidateError> {
        let ctrl = self.current_ctrl();
        let avail = self.vals.len() - ctrl.height;
        for (offset, &exp_ty) in expected.iter().rev().enumerate() {
            if offset < avail {
                match self.vals[self.vals.len() - 1 - offset] {
                    StackVal::Unknown => {}
                    StackVal::BotRef => {
                        if exp_ty.as_ref().is_none() {
                            return Err(ValidateError::TypeMismatch {
                                expected: format!("{exp_ty:?}"),
                                found: "reference type".to_owned(),
                            });
                        }
                    }
                    StackVal::Known(t) if self.ctx.registry.is_subtype_val(t, exp_ty) => {}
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

    #[inline]
    fn check_subtype_slice(
        &self,
        sub: &[CanonValType],
        sup: &[CanonValType],
    ) -> Result<(), ValidateError> {
        if sub.len() != sup.len()
            || !sub
                .iter()
                .zip(sup.iter())
                .all(|(&a, &b)| self.ctx.registry.is_subtype_val(a, b))
        {
            return Err(ValidateError::TypeMismatch {
                expected: format!("{sup:?}"),
                found: format!("{sub:?}"),
            });
        }
        Ok(())
    }

    fn check_memarg(&self, ma: MemArg, natural_align: u32) -> Result<CanonValType, ValidateError> {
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
        res: CanonValType,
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
        val: CanonValType,
    ) -> Result<(), ValidateError> {
        let idx_ty = self.check_memarg(ma, natural_align)?;
        self.pop_expect(val)?;
        self.pop_expect(idx_ty)?;
        Ok(())
    }

    fn check_unop(&mut self, ty: CanonValType) -> Result<(), ValidateError> {
        self.pop_expect(ty)?;
        self.push_val(ty);
        Ok(())
    }

    fn check_binop(&mut self, ty: CanonValType) -> Result<(), ValidateError> {
        self.pop_expect(ty)?;
        self.pop_expect(ty)?;
        self.push_val(ty);
        Ok(())
    }

    fn check_relop(&mut self, ty: CanonValType) -> Result<(), ValidateError> {
        self.pop_expect(ty)?;
        self.pop_expect(ty)?;
        self.push_val(CanonValType::I32);
        Ok(())
    }

    fn check_cvtop(&mut self, from: CanonValType, to: CanonValType) -> Result<(), ValidateError> {
        self.pop_expect(from)?;
        self.push_val(to);
        Ok(())
    }

    fn step_gc(&mut self, gc: GcInstr) -> Result<(), ValidateError> {
        self.uses_gc = true;
        match gc {
            GcInstr::StructNew(type_idx) => {
                let (cid, st) =
                    check_struct_type_idx(self.ctx.registry, self.ctx.canon_types, type_idx)?;
                for field in st.fields.iter().rev() {
                    self.pop_expect(field.storage.unpack())?;
                }
                self.push_val(CanonValType::Ref(CanonRefType::new(
                    false,
                    CanonHeapType::Canonical(cid),
                )));
            }
            GcInstr::StructNewDefault(type_idx) => {
                let (cid, st) =
                    check_struct_type_idx(self.ctx.registry, self.ctx.canon_types, type_idx)?;
                if !st.fields.iter().all(|f| f.storage.is_defaultable()) {
                    return Err(ValidateError::NonDefaultableType);
                }
                self.push_val(CanonValType::Ref(CanonRefType::new(
                    false,
                    CanonHeapType::Canonical(cid),
                )));
            }
            GcInstr::StructGet {
                type_idx,
                field_idx,
            } => {
                let (cid, st) =
                    check_struct_type_idx(self.ctx.registry, self.ctx.canon_types, type_idx)?;
                let field = st.fields.get(field_idx as usize).ok_or(
                    ValidateError::FieldIndexOutOfBounds {
                        type_idx,
                        field_idx,
                    },
                )?;
                let CanonStorageType::Val(vt) = field.storage else {
                    return Err(ValidateError::UnpackedFieldRequired);
                };
                self.pop_expect(CanonValType::Ref(CanonRefType::new(
                    true,
                    CanonHeapType::Canonical(cid),
                )))?;
                self.push_val(vt);
            }
            GcInstr::StructGetS {
                type_idx,
                field_idx,
            }
            | GcInstr::StructGetU {
                type_idx,
                field_idx,
            } => {
                let (cid, st) =
                    check_struct_type_idx(self.ctx.registry, self.ctx.canon_types, type_idx)?;
                let field = st.fields.get(field_idx as usize).ok_or(
                    ValidateError::FieldIndexOutOfBounds {
                        type_idx,
                        field_idx,
                    },
                )?;
                let CanonStorageType::Packed(_) = field.storage else {
                    return Err(ValidateError::PackedFieldRequired);
                };
                self.pop_expect(CanonValType::Ref(CanonRefType::new(
                    true,
                    CanonHeapType::Canonical(cid),
                )))?;
                self.push_val(CanonValType::I32);
            }
            GcInstr::StructSet {
                type_idx,
                field_idx,
            } => {
                let (cid, st) =
                    check_struct_type_idx(self.ctx.registry, self.ctx.canon_types, type_idx)?;
                let field = st.fields.get(field_idx as usize).ok_or(
                    ValidateError::FieldIndexOutOfBounds {
                        type_idx,
                        field_idx,
                    },
                )?;
                if !field.mutable {
                    return Err(ValidateError::ImmutableField {
                        type_idx,
                        field_idx,
                    });
                }
                self.pop_expect(field.storage.unpack())?;
                self.pop_expect(CanonValType::Ref(CanonRefType::new(
                    true,
                    CanonHeapType::Canonical(cid),
                )))?;
            }
            GcInstr::ArrayNew(type_idx) => {
                let (cid, at) =
                    check_array_type_idx(self.ctx.registry, self.ctx.canon_types, type_idx)?;
                self.pop_expect(CanonValType::I32)?;
                self.pop_expect(at.element.storage.unpack())?;
                self.push_val(CanonValType::Ref(CanonRefType::new(
                    false,
                    CanonHeapType::Canonical(cid),
                )));
            }
            GcInstr::ArrayNewDefault(type_idx) => {
                let (cid, at) =
                    check_array_type_idx(self.ctx.registry, self.ctx.canon_types, type_idx)?;
                if !at.element.storage.is_defaultable() {
                    return Err(ValidateError::NonDefaultableType);
                }
                self.pop_expect(CanonValType::I32)?;
                self.push_val(CanonValType::Ref(CanonRefType::new(
                    false,
                    CanonHeapType::Canonical(cid),
                )));
            }
            GcInstr::ArrayNewFixed { type_idx, len } => {
                let (cid, at) =
                    check_array_type_idx(self.ctx.registry, self.ctx.canon_types, type_idx)?;
                let elem_ty = at.element.storage.unpack();
                // In unreachable code once `vals.len() <= ctrl.height`, `pop_any`
                // yields `StackVal::Unknown` with no state change; bound pops to
                // the live operand count above `height` so `len = u32::MAX` validates
                // in O(height) time instead of 2^32 iterations.
                let to_pop = if self.current_ctrl().unreachable {
                    (len as usize).min(self.vals.len().saturating_sub(self.current_ctrl().height))
                } else {
                    len as usize
                };
                for _ in 0..to_pop {
                    self.pop_expect(elem_ty)?;
                }
                self.push_val(CanonValType::Ref(CanonRefType::new(
                    false,
                    CanonHeapType::Canonical(cid),
                )));
            }
            GcInstr::ArrayNewData { type_idx, data_idx } => {
                if self.ctx.data_count.is_none() {
                    return Err(ValidateError::DataCountRequired);
                }
                if (data_idx as usize) >= self.ctx.num_data {
                    return Err(ValidateError::DataIndexOutOfBounds(data_idx));
                }
                let (cid, at) =
                    check_array_type_idx(self.ctx.registry, self.ctx.canon_types, type_idx)?;
                if matches!(
                    at.element.storage,
                    CanonStorageType::Val(CanonValType::Ref(_))
                ) {
                    return Err(ValidateError::NonNumericArrayData);
                }
                self.pop_expect(CanonValType::I32)?; // len
                self.pop_expect(CanonValType::I32)?; // data offset
                self.push_val(CanonValType::Ref(CanonRefType::new(
                    false,
                    CanonHeapType::Canonical(cid),
                )));
            }
            GcInstr::ArrayNewElem { type_idx, elem_idx } => {
                let elem_rt = *self
                    .ctx
                    .canon_elem_types
                    .get(elem_idx as usize)
                    .ok_or(ValidateError::ElemIndexOutOfBounds(elem_idx))?;
                let (cid, at) =
                    check_array_type_idx(self.ctx.registry, self.ctx.canon_types, type_idx)?;
                let CanonStorageType::Val(CanonValType::Ref(arr_rt)) = at.element.storage else {
                    return Err(ValidateError::TypeMismatch {
                        expected: "reference array type".to_owned(),
                        found: format!("{:?}", at.element.storage),
                    });
                };
                if !self.ctx.registry.is_subtype_ref(elem_rt, arr_rt) {
                    return Err(ValidateError::TypeMismatch {
                        expected: format!("{arr_rt:?}"),
                        found: format!("{elem_rt:?}"),
                    });
                }
                self.pop_expect(CanonValType::I32)?; // len
                self.pop_expect(CanonValType::I32)?; // elem offset
                self.push_val(CanonValType::Ref(CanonRefType::new(
                    false,
                    CanonHeapType::Canonical(cid),
                )));
            }
            GcInstr::ArrayGet(type_idx) => {
                let (cid, at) =
                    check_array_type_idx(self.ctx.registry, self.ctx.canon_types, type_idx)?;
                let CanonStorageType::Val(vt) = at.element.storage else {
                    return Err(ValidateError::UnpackedFieldRequired);
                };
                self.pop_expect(CanonValType::I32)?;
                self.pop_expect(CanonValType::Ref(CanonRefType::new(
                    true,
                    CanonHeapType::Canonical(cid),
                )))?;
                self.push_val(vt);
            }
            GcInstr::ArrayGetS(type_idx) | GcInstr::ArrayGetU(type_idx) => {
                let (cid, at) =
                    check_array_type_idx(self.ctx.registry, self.ctx.canon_types, type_idx)?;
                let CanonStorageType::Packed(_) = at.element.storage else {
                    return Err(ValidateError::PackedFieldRequired);
                };
                self.pop_expect(CanonValType::I32)?;
                self.pop_expect(CanonValType::Ref(CanonRefType::new(
                    true,
                    CanonHeapType::Canonical(cid),
                )))?;
                self.push_val(CanonValType::I32);
            }
            GcInstr::ArraySet(type_idx) => {
                let (cid, at) =
                    check_array_type_idx(self.ctx.registry, self.ctx.canon_types, type_idx)?;
                if !at.element.mutable {
                    return Err(ValidateError::ImmutableField {
                        type_idx,
                        field_idx: 0,
                    });
                }
                self.pop_expect(at.element.storage.unpack())?;
                self.pop_expect(CanonValType::I32)?;
                self.pop_expect(CanonValType::Ref(CanonRefType::new(
                    true,
                    CanonHeapType::Canonical(cid),
                )))?;
            }
            GcInstr::ArrayLen => {
                self.pop_expect(CanonValType::ARRAYREF)?;
                self.push_val(CanonValType::I32);
            }
            GcInstr::ArrayFill(type_idx) => {
                let (cid, at) =
                    check_array_type_idx(self.ctx.registry, self.ctx.canon_types, type_idx)?;
                if !at.element.mutable {
                    return Err(ValidateError::ImmutableField {
                        type_idx,
                        field_idx: 0,
                    });
                }
                self.pop_expect(CanonValType::I32)?; // len
                self.pop_expect(at.element.storage.unpack())?; // val
                self.pop_expect(CanonValType::I32)?; // offset
                self.pop_expect(CanonValType::Ref(CanonRefType::new(
                    true,
                    CanonHeapType::Canonical(cid),
                )))?;
            }
            GcInstr::ArrayCopy {
                dst_type_idx,
                src_type_idx,
            } => {
                let (dst_cid, dst_at) =
                    check_array_type_idx(self.ctx.registry, self.ctx.canon_types, dst_type_idx)?;
                let (src_cid, src_at) =
                    check_array_type_idx(self.ctx.registry, self.ctx.canon_types, src_type_idx)?;
                if !dst_at.element.mutable {
                    return Err(ValidateError::ImmutableField {
                        type_idx: dst_type_idx,
                        field_idx: 0,
                    });
                }
                if !self
                    .ctx
                    .registry
                    .is_subtype_storage(src_at.element.storage, dst_at.element.storage)
                {
                    return Err(ValidateError::TypeMismatch {
                        expected: format!("{:?}", dst_at.element.storage),
                        found: format!("{:?}", src_at.element.storage),
                    });
                }
                self.pop_expect(CanonValType::I32)?; // len
                self.pop_expect(CanonValType::I32)?; // src offset
                self.pop_expect(CanonValType::Ref(CanonRefType::new(
                    true,
                    CanonHeapType::Canonical(src_cid),
                )))?;
                self.pop_expect(CanonValType::I32)?; // dst offset
                self.pop_expect(CanonValType::Ref(CanonRefType::new(
                    true,
                    CanonHeapType::Canonical(dst_cid),
                )))?;
            }
            GcInstr::ArrayInitData { type_idx, data_idx } => {
                if self.ctx.data_count.is_none() {
                    return Err(ValidateError::DataCountRequired);
                }
                if (data_idx as usize) >= self.ctx.num_data {
                    return Err(ValidateError::DataIndexOutOfBounds(data_idx));
                }
                let (cid, at) =
                    check_array_type_idx(self.ctx.registry, self.ctx.canon_types, type_idx)?;
                if !at.element.mutable {
                    return Err(ValidateError::ImmutableField {
                        type_idx,
                        field_idx: 0,
                    });
                }
                if matches!(
                    at.element.storage,
                    CanonStorageType::Val(CanonValType::Ref(_))
                ) {
                    return Err(ValidateError::NonNumericArrayData);
                }
                self.pop_expect(CanonValType::I32)?; // len
                self.pop_expect(CanonValType::I32)?; // src offset
                self.pop_expect(CanonValType::I32)?; // dst offset
                self.pop_expect(CanonValType::Ref(CanonRefType::new(
                    true,
                    CanonHeapType::Canonical(cid),
                )))?;
            }
            GcInstr::ArrayInitElem { type_idx, elem_idx } => {
                let elem_rt = *self
                    .ctx
                    .canon_elem_types
                    .get(elem_idx as usize)
                    .ok_or(ValidateError::ElemIndexOutOfBounds(elem_idx))?;
                let (cid, at) =
                    check_array_type_idx(self.ctx.registry, self.ctx.canon_types, type_idx)?;
                if !at.element.mutable {
                    return Err(ValidateError::ImmutableField {
                        type_idx,
                        field_idx: 0,
                    });
                }
                let CanonStorageType::Val(CanonValType::Ref(arr_rt)) = at.element.storage else {
                    return Err(ValidateError::TypeMismatch {
                        expected: "reference array type".to_owned(),
                        found: format!("{:?}", at.element.storage),
                    });
                };
                if !self.ctx.registry.is_subtype_ref(elem_rt, arr_rt) {
                    return Err(ValidateError::TypeMismatch {
                        expected: format!("{arr_rt:?}"),
                        found: format!("{elem_rt:?}"),
                    });
                }
                self.pop_expect(CanonValType::I32)?; // len
                self.pop_expect(CanonValType::I32)?; // src offset
                self.pop_expect(CanonValType::I32)?; // dst offset
                self.pop_expect(CanonValType::Ref(CanonRefType::new(
                    true,
                    CanonHeapType::Canonical(cid),
                )))?;
            }
            GcInstr::RefTest(rt) => {
                let crt = resolve_ref_type(self.ctx.registry, self.ctx.canon_types, rt)?;
                let top = self
                    .ctx
                    .registry
                    .top_heap_type(crt.heap)
                    .ok_or(ValidateError::InvalidCastType)?;
                self.pop_expect(CanonValType::Ref(CanonRefType::new(true, top)))?;
                self.push_val(CanonValType::I32);
            }
            GcInstr::RefCast(rt) => {
                let crt = resolve_ref_type(self.ctx.registry, self.ctx.canon_types, rt)?;
                let top = self
                    .ctx
                    .registry
                    .top_heap_type(crt.heap)
                    .ok_or(ValidateError::InvalidCastType)?;
                self.pop_expect(CanonValType::Ref(CanonRefType::new(true, top)))?;
                self.push_val(CanonValType::Ref(crt));
            }
            GcInstr::BrOnCast {
                label_idx,
                from,
                to,
            } => {
                let cfrom = resolve_ref_type(self.ctx.registry, self.ctx.canon_types, from)?;
                let cto = resolve_ref_type(self.ctx.registry, self.ctx.canon_types, to)?;
                if !self.ctx.registry.is_subtype_ref(cto, cfrom) {
                    return Err(ValidateError::TypeMismatch {
                        expected: format!("{cfrom:?}"),
                        found: format!("{cto:?}"),
                    });
                }
                let label_tys = self.label_types(label_idx)?;
                let slice = label_tys.as_slice();
                let Some((&last_ty, prefix)) = slice.split_last() else {
                    return Err(ValidateError::TypeMismatch {
                        expected: format!("[..., {cto:?}]"),
                        found: "[]".to_owned(),
                    });
                };
                if !self
                    .ctx
                    .registry
                    .is_subtype_val(CanonValType::Ref(cto), last_ty)
                {
                    return Err(ValidateError::TypeMismatch {
                        expected: format!("{last_ty:?}"),
                        found: format!("{cto:?}"),
                    });
                }
                self.pop_expect(CanonValType::Ref(cfrom))?;
                self.pop_expect_many(prefix)?;
                self.push_vals(prefix);
                self.push_val(CanonValType::Ref(CanonRefType::diff(cfrom, cto)));
            }
            GcInstr::BrOnCastFail {
                label_idx,
                from,
                to,
            } => {
                let cfrom = resolve_ref_type(self.ctx.registry, self.ctx.canon_types, from)?;
                let cto = resolve_ref_type(self.ctx.registry, self.ctx.canon_types, to)?;
                if !self.ctx.registry.is_subtype_ref(cto, cfrom) {
                    return Err(ValidateError::TypeMismatch {
                        expected: format!("{cfrom:?}"),
                        found: format!("{cto:?}"),
                    });
                }
                let label_tys = self.label_types(label_idx)?;
                let slice = label_tys.as_slice();
                let Some((&last_ty, prefix)) = slice.split_last() else {
                    return Err(ValidateError::TypeMismatch {
                        expected: format!("[..., {cfrom:?}]"),
                        found: "[]".to_owned(),
                    });
                };
                let diff_rt = CanonRefType::diff(cfrom, cto);
                if !self
                    .ctx
                    .registry
                    .is_subtype_val(CanonValType::Ref(diff_rt), last_ty)
                {
                    return Err(ValidateError::TypeMismatch {
                        expected: format!("{last_ty:?}"),
                        found: format!("{diff_rt:?}"),
                    });
                }
                self.pop_expect(CanonValType::Ref(cfrom))?;
                self.pop_expect_many(prefix)?;
                self.push_vals(prefix);
                self.push_val(CanonValType::Ref(cto));
            }
            GcInstr::AnyConvertExtern => {
                let found = self.pop_expect(CanonValType::EXTERNREF)?;
                let nullable = match found {
                    StackVal::Known(CanonValType::Ref(rt)) => rt.nullable,
                    StackVal::Unknown | StackVal::BotRef => false,
                    StackVal::Known(_) => unreachable!("pop_expect validated ref"),
                };
                self.push_val(CanonValType::Ref(CanonRefType::new(
                    nullable,
                    CanonHeapType::Any,
                )));
            }
            GcInstr::ExternConvertAny => {
                let found = self.pop_expect(CanonValType::ANYREF)?;
                let nullable = match found {
                    StackVal::Known(CanonValType::Ref(rt)) => rt.nullable,
                    StackVal::Unknown | StackVal::BotRef => false,
                    StackVal::Known(_) => unreachable!("pop_expect validated ref"),
                };
                self.push_val(CanonValType::Ref(CanonRefType::new(
                    nullable,
                    CanonHeapType::Extern,
                )));
            }
            GcInstr::RefI31 => {
                self.pop_expect(CanonValType::I32)?;
                self.push_val(CanonValType::Ref(CanonRefType::new(
                    false,
                    CanonHeapType::I31,
                )));
            }
            GcInstr::I31GetS | GcInstr::I31GetU => {
                self.pop_expect(CanonValType::I31REF)?;
                self.push_val(CanonValType::I32);
            }
        }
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
                self.pop_expect(CanonValType::I32)?;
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
                let non_null_exn = CanonValType::Ref(CanonRefType::new(false, CanonHeapType::Exn));
                for &clause in catches {
                    match clause {
                        CatchClause::Catch { tag_idx, label_idx } => {
                            check_tag_idx(self.ctx.tags.len(), tag_idx)?;
                            let tag_ft = check_func_type_idx(
                                self.ctx.registry,
                                self.ctx.canon_types,
                                self.ctx.tags[tag_idx as usize],
                            )?;
                            let (target_tys, target_height) = self.label_info(label_idx)?;
                            let target_slice = target_tys.as_slice();
                            self.check_subtype_slice(&tag_ft.params, target_slice)?;
                            self.max_stack = self.max_stack.max(target_height + target_slice.len());
                        }
                        CatchClause::CatchRef { tag_idx, label_idx } => {
                            check_tag_idx(self.ctx.tags.len(), tag_idx)?;
                            let tag_ft = check_func_type_idx(
                                self.ctx.registry,
                                self.ctx.canon_types,
                                self.ctx.tags[tag_idx as usize],
                            )?;
                            let (target_tys, target_height) = self.label_info(label_idx)?;
                            let target_slice = target_tys.as_slice();
                            if target_slice.len() != tag_ft.params.len() + 1
                                || !tag_ft
                                    .params
                                    .iter()
                                    .zip(target_slice.iter())
                                    .all(|(&a, &b)| self.ctx.registry.is_subtype_val(a, b))
                                || !self
                                    .ctx
                                    .registry
                                    .is_subtype_val(non_null_exn, target_slice[tag_ft.params.len()])
                            {
                                return Err(ValidateError::TypeMismatch {
                                    expected: format!("{target_slice:?}"),
                                    found: format!("{:?} + [(ref exn)]", tag_ft.params),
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
                            if target_slice.len() != 1
                                || !self
                                    .ctx
                                    .registry
                                    .is_subtype_val(non_null_exn, target_slice[0])
                            {
                                return Err(ValidateError::TypeMismatch {
                                    expected: format!("{target_slice:?}"),
                                    found: "[(ref exn)]".to_owned(),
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
                let tag_ft = check_func_type_idx(
                    self.ctx.registry,
                    self.ctx.canon_types,
                    self.ctx.tags[tag_idx as usize],
                )?;
                self.pop_expect_many(&tag_ft.params)?;
                self.mark_unreachable();
            }
            Instr::ThrowRef => {
                self.pop_expect(CanonValType::EXNREF)?;
                self.mark_unreachable();
            }
            Instr::End => {
                let frame = self.pop_ctrl()?;
                if frame.kind == FrameKind::If {
                    let ps = frame.params.as_slice();
                    let rs = frame.results.as_slice();
                    if ps.len() != rs.len()
                        || !ps
                            .iter()
                            .zip(rs.iter())
                            .all(|(&p, &r)| self.ctx.registry.is_subtype_val(p, r))
                    {
                        return Err(ValidateError::IfWithoutElseTypeMismatch);
                    }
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
                self.pop_expect(CanonValType::I32)?;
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
                self.pop_expect(CanonValType::I32)?;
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
                let sig = check_func_type_idx(
                    self.ctx.registry,
                    self.ctx.canon_types,
                    self.ctx.func_types[idx as usize],
                )?;
                self.pop_expect_many(&sig.params)?;
                self.push_vals(&sig.results);
            }
            Instr::CallIndirect {
                type_idx,
                table_idx,
            } => {
                check_table_idx(self.ctx.tables.len(), table_idx)?;
                let tab = self.ctx.tables[table_idx as usize];
                let tab_crt = self.ctx.canon_table_elems[table_idx as usize];
                if !self
                    .ctx
                    .registry
                    .is_subtype_ref(tab_crt, CanonRefType::FUNCREF)
                {
                    return Err(ValidateError::TableTypeMismatch {
                        expected: RefType::FUNCREF,
                        found: tab.elem_type,
                    });
                }
                let sig = check_func_type_idx(self.ctx.registry, self.ctx.canon_types, type_idx)?;
                self.pop_expect(addr_ty(tab.limits.is_64))?;
                self.pop_expect_many(&sig.params)?;
                self.push_vals(&sig.results);
            }
            Instr::ReturnCall(idx) => {
                check_func_idx(self.ctx.func_types.len(), idx)?;
                let sig = check_func_type_idx(
                    self.ctx.registry,
                    self.ctx.canon_types,
                    self.ctx.func_types[idx as usize],
                )?;
                let fn_results = self.ctrls[0].results;
                self.check_subtype_slice(&sig.results, fn_results.as_slice())?;
                self.pop_expect_many(&sig.params)?;
                self.mark_unreachable();
            }
            Instr::ReturnCallIndirect {
                type_idx,
                table_idx,
            } => {
                check_table_idx(self.ctx.tables.len(), table_idx)?;
                let tab = self.ctx.tables[table_idx as usize];
                let tab_crt = self.ctx.canon_table_elems[table_idx as usize];
                if !self
                    .ctx
                    .registry
                    .is_subtype_ref(tab_crt, CanonRefType::FUNCREF)
                {
                    return Err(ValidateError::TableTypeMismatch {
                        expected: RefType::FUNCREF,
                        found: tab.elem_type,
                    });
                }
                let sig = check_func_type_idx(self.ctx.registry, self.ctx.canon_types, type_idx)?;
                let fn_results = self.ctrls[0].results;
                self.check_subtype_slice(&sig.results, fn_results.as_slice())?;
                self.pop_expect(addr_ty(tab.limits.is_64))?;
                self.pop_expect_many(&sig.params)?;
                self.mark_unreachable();
            }
            Instr::CallRef(type_idx) => {
                let sig = check_func_type_idx(self.ctx.registry, self.ctx.canon_types, type_idx)?;
                let cid = self.ctx.canon_types[type_idx as usize];
                self.pop_expect(CanonValType::Ref(CanonRefType::new(
                    true,
                    CanonHeapType::Canonical(cid),
                )))?;
                self.pop_expect_many(&sig.params)?;
                self.push_vals(&sig.results);
            }
            Instr::ReturnCallRef(type_idx) => {
                let sig = check_func_type_idx(self.ctx.registry, self.ctx.canon_types, type_idx)?;
                let cid = self.ctx.canon_types[type_idx as usize];
                let fn_results = self.ctrls[0].results;
                self.check_subtype_slice(&sig.results, fn_results.as_slice())?;
                self.pop_expect(CanonValType::Ref(CanonRefType::new(
                    true,
                    CanonHeapType::Canonical(cid),
                )))?;
                self.pop_expect_many(&sig.params)?;
                self.mark_unreachable();
            }

            // References
            Instr::RefNull(ht) => {
                let cht = resolve_heap_type(self.ctx.registry, self.ctx.canon_types, ht)?;
                self.push_val(CanonValType::Ref(CanonRefType::new(true, cht)));
            }
            Instr::RefIsNull => {
                let _ = self.pop_ref()?;
                self.push_val(CanonValType::I32);
            }
            Instr::RefFunc(idx) => {
                check_func_idx(self.ctx.func_types.len(), idx)?;
                if !self.ctx.declared_funcs.contains(&idx) {
                    return Err(ValidateError::UndeclaredFuncRef(idx));
                }
                let func_cid = self.ctx.canon_types[self.ctx.func_types[idx as usize] as usize];
                self.push_val(CanonValType::Ref(CanonRefType::new(
                    false,
                    CanonHeapType::Canonical(func_cid),
                )));
            }
            Instr::RefEq => {
                self.uses_gc = true;
                self.pop_expect(CanonValType::EQREF)?;
                self.pop_expect(CanonValType::EQREF)?;
                self.push_val(CanonValType::I32);
            }
            Instr::RefAsNonNull => match self.pop_ref()? {
                Some(rt) => self.push_val(CanonValType::Ref(rt.non_null())),
                None => self.push_stack_val(StackVal::BotRef),
            },
            Instr::BrOnNull(depth) => {
                let label_tys = self.label_types(depth)?;
                let r = self.pop_ref()?;
                self.pop_expect_many(label_tys.as_slice())?;
                self.push_vals(label_tys.as_slice());
                match r {
                    Some(rt) => self.push_val(CanonValType::Ref(rt.non_null())),
                    None => self.push_stack_val(StackVal::BotRef),
                }
            }
            Instr::BrOnNonNull(depth) => {
                let label_tys = self.label_types(depth)?;
                let slice = label_tys.as_slice();
                let Some((&last_ty, prefix)) = slice.split_last() else {
                    return Err(ValidateError::TypeMismatch {
                        expected: "non-empty label types for br_on_non_null".to_owned(),
                        found: "[]".to_owned(),
                    });
                };
                let Some(last_rt) = last_ty.as_ref() else {
                    return Err(ValidateError::TypeMismatch {
                        expected: "reference type".to_owned(),
                        found: format!("{last_ty:?}"),
                    });
                };
                if let Some(rt) = self.pop_ref()?
                    && !self.ctx.registry.is_subtype_ref(rt.non_null(), last_rt)
                {
                    return Err(ValidateError::TypeMismatch {
                        expected: format!("{last_rt:?}"),
                        found: format!("{:?}", rt.non_null()),
                    });
                }
                self.pop_expect_many(prefix)?;
                self.push_vals(prefix);
            }
            Instr::Gc(gc) => self.step_gc(gc)?,

            // Parametric
            Instr::Drop => {
                let _ = self.pop_any()?;
            }
            Instr::Select(None) => {
                self.pop_expect(CanonValType::I32)?;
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
                        if a.as_ref().is_some() {
                            return Err(ValidateError::InvalidSelectType);
                        }
                        StackVal::Known(a)
                    }
                    (StackVal::Known(a), StackVal::Unknown)
                    | (StackVal::Unknown, StackVal::Known(a)) => {
                        if a.as_ref().is_some() {
                            return Err(ValidateError::InvalidSelectType);
                        }
                        StackVal::Known(a)
                    }
                    (StackVal::BotRef, _) | (_, StackVal::BotRef) => {
                        return Err(ValidateError::InvalidSelectType);
                    }
                    (StackVal::Unknown, StackVal::Unknown) => StackVal::Unknown,
                };
                self.push_stack_val(res);
            }
            Instr::Select(Some(ty)) => {
                let cty = resolve_val_type(self.ctx.registry, self.ctx.canon_types, ty)?;
                self.pop_expect(CanonValType::I32)?;
                self.pop_expect(cty)?;
                self.pop_expect(cty)?;
                self.push_val(cty);
            }

            // Variables
            Instr::LocalGet(idx) => {
                let ty = *self
                    .locals
                    .get(idx as usize)
                    .ok_or(ValidateError::LocalIndexOutOfBounds(idx))?;
                if !self.local_init[idx as usize] {
                    return Err(ValidateError::UninitializedLocal(idx));
                }
                self.push_val(ty);
            }
            Instr::LocalSet(idx) => {
                let ty = *self
                    .locals
                    .get(idx as usize)
                    .ok_or(ValidateError::LocalIndexOutOfBounds(idx))?;
                self.pop_expect(ty)?;
                if !self.local_init[idx as usize] {
                    self.local_init[idx as usize] = true;
                    self.init_undo.push(idx);
                }
            }
            Instr::LocalTee(idx) => {
                let ty = *self
                    .locals
                    .get(idx as usize)
                    .ok_or(ValidateError::LocalIndexOutOfBounds(idx))?;
                self.pop_expect(ty)?;
                if !self.local_init[idx as usize] {
                    self.local_init[idx as usize] = true;
                    self.init_undo.push(idx);
                }
                self.push_val(ty);
            }
            Instr::GlobalGet(idx) => {
                let cty = *self
                    .ctx
                    .canon_globals
                    .get(idx as usize)
                    .ok_or(ValidateError::GlobalIndexOutOfBounds(idx))?;
                self.push_val(cty);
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
                self.pop_expect(self.ctx.canon_globals[idx as usize])?;
            }

            // Tables
            Instr::TableGet(idx) => {
                check_table_idx(self.ctx.tables.len(), idx)?;
                let tab = self.ctx.tables[idx as usize];
                let crt = self.ctx.canon_table_elems[idx as usize];
                self.pop_expect(addr_ty(tab.limits.is_64))?;
                self.push_val(CanonValType::Ref(crt));
            }
            Instr::TableSet(idx) => {
                check_table_idx(self.ctx.tables.len(), idx)?;
                let tab = self.ctx.tables[idx as usize];
                let crt = self.ctx.canon_table_elems[idx as usize];
                self.pop_expect(CanonValType::Ref(crt))?;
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
                let elem_crt = self.ctx.canon_elem_types[elem_idx as usize];
                let tab_crt = self.ctx.canon_table_elems[table_idx as usize];
                if !self.ctx.registry.is_subtype_ref(elem_crt, tab_crt) {
                    return Err(ValidateError::TableTypeMismatch {
                        expected: tab.elem_type,
                        found: elem.elem_type,
                    });
                }
                self.pop_expect(CanonValType::I32)?; // len (always i32)
                self.pop_expect(CanonValType::I32)?; // src in elem segment (always i32)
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
                let dst_crt = self.ctx.canon_table_elems[dst as usize];
                let src_crt = self.ctx.canon_table_elems[src as usize];
                if !self.ctx.registry.is_subtype_ref(src_crt, dst_crt) {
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
                let crt = self.ctx.canon_table_elems[idx as usize];
                let idx_ty = addr_ty(tab.limits.is_64);
                self.pop_expect(idx_ty)?;
                self.pop_expect(CanonValType::Ref(crt))?;
                self.push_val(idx_ty);
            }
            Instr::TableSize(idx) => {
                check_table_idx(self.ctx.tables.len(), idx)?;
                self.push_val(addr_ty(self.ctx.tables[idx as usize].limits.is_64));
            }
            Instr::TableFill(idx) => {
                check_table_idx(self.ctx.tables.len(), idx)?;
                let tab = self.ctx.tables[idx as usize];
                let crt = self.ctx.canon_table_elems[idx as usize];
                let idx_ty = addr_ty(tab.limits.is_64);
                self.pop_expect(idx_ty)?;
                self.pop_expect(CanonValType::Ref(crt))?;
                self.pop_expect(idx_ty)?;
            }

            // Memory loads & stores
            Instr::I32Load(ma) => self.check_load(ma, 2, CanonValType::I32)?,
            Instr::I64Load(ma) => self.check_load(ma, 3, CanonValType::I64)?,
            Instr::F32Load(ma) => self.check_load(ma, 2, CanonValType::F32)?,
            Instr::F64Load(ma) => self.check_load(ma, 3, CanonValType::F64)?,
            Instr::I32Load8S(ma) | Instr::I32Load8U(ma) => {
                self.check_load(ma, 0, CanonValType::I32)?
            }
            Instr::I32Load16S(ma) | Instr::I32Load16U(ma) => {
                self.check_load(ma, 1, CanonValType::I32)?;
            }
            Instr::I64Load8S(ma) | Instr::I64Load8U(ma) => {
                self.check_load(ma, 0, CanonValType::I64)?
            }
            Instr::I64Load16S(ma) | Instr::I64Load16U(ma) => {
                self.check_load(ma, 1, CanonValType::I64)?;
            }
            Instr::I64Load32S(ma) | Instr::I64Load32U(ma) => {
                self.check_load(ma, 2, CanonValType::I64)?;
            }
            Instr::I32Store(ma) => self.check_store(ma, 2, CanonValType::I32)?,
            Instr::I64Store(ma) => self.check_store(ma, 3, CanonValType::I64)?,
            Instr::F32Store(ma) => self.check_store(ma, 2, CanonValType::F32)?,
            Instr::F64Store(ma) => self.check_store(ma, 3, CanonValType::F64)?,
            Instr::I32Store8(ma) => self.check_store(ma, 0, CanonValType::I32)?,
            Instr::I32Store16(ma) => self.check_store(ma, 1, CanonValType::I32)?,
            Instr::I64Store8(ma) => self.check_store(ma, 0, CanonValType::I64)?,
            Instr::I64Store16(ma) => self.check_store(ma, 1, CanonValType::I64)?,
            Instr::I64Store32(ma) => self.check_store(ma, 2, CanonValType::I64)?,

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
                self.pop_expect(CanonValType::I32)?; // len (always i32)
                self.pop_expect(CanonValType::I32)?; // src in data segment (always i32)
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
                self.pop_expect(CanonValType::I32)?; // val (always i32)
                self.pop_expect(idx_ty)?; // dst
            }

            // Constants
            Instr::I32Const(_) => self.push_val(CanonValType::I32),
            Instr::I64Const(_) => self.push_val(CanonValType::I64),
            Instr::F32Const(_) => self.push_val(CanonValType::F32),
            Instr::F64Const(_) => self.push_val(CanonValType::F64),

            // Comparisons
            Instr::I32Eqz => self.check_unop(CanonValType::I32)?,
            Instr::I32Eq
            | Instr::I32Ne
            | Instr::I32LtS
            | Instr::I32LtU
            | Instr::I32GtS
            | Instr::I32GtU
            | Instr::I32LeS
            | Instr::I32LeU
            | Instr::I32GeS
            | Instr::I32GeU => self.check_relop(CanonValType::I32)?,

            Instr::I64Eqz => self.check_cvtop(CanonValType::I64, CanonValType::I32)?,
            Instr::I64Eq
            | Instr::I64Ne
            | Instr::I64LtS
            | Instr::I64LtU
            | Instr::I64GtS
            | Instr::I64GtU
            | Instr::I64LeS
            | Instr::I64LeU
            | Instr::I64GeS
            | Instr::I64GeU => self.check_relop(CanonValType::I64)?,

            Instr::F32Eq
            | Instr::F32Ne
            | Instr::F32Lt
            | Instr::F32Gt
            | Instr::F32Le
            | Instr::F32Ge => self.check_relop(CanonValType::F32)?,

            Instr::F64Eq
            | Instr::F64Ne
            | Instr::F64Lt
            | Instr::F64Gt
            | Instr::F64Le
            | Instr::F64Ge => self.check_relop(CanonValType::F64)?,

            // Numeric unary / binary
            Instr::I32Clz
            | Instr::I32Ctz
            | Instr::I32Popcnt
            | Instr::I32Extend8S
            | Instr::I32Extend16S => self.check_unop(CanonValType::I32)?,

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
            | Instr::I32Rotr => self.check_binop(CanonValType::I32)?,

            Instr::I64Clz
            | Instr::I64Ctz
            | Instr::I64Popcnt
            | Instr::I64Extend8S
            | Instr::I64Extend16S
            | Instr::I64Extend32S => self.check_unop(CanonValType::I64)?,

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
            | Instr::I64Rotr => self.check_binop(CanonValType::I64)?,

            Instr::F32Abs
            | Instr::F32Neg
            | Instr::F32Ceil
            | Instr::F32Floor
            | Instr::F32Trunc
            | Instr::F32Nearest
            | Instr::F32Sqrt => self.check_unop(CanonValType::F32)?,

            Instr::F32Add
            | Instr::F32Sub
            | Instr::F32Mul
            | Instr::F32Div
            | Instr::F32Min
            | Instr::F32Max
            | Instr::F32Copysign => self.check_binop(CanonValType::F32)?,

            Instr::F64Abs
            | Instr::F64Neg
            | Instr::F64Ceil
            | Instr::F64Floor
            | Instr::F64Trunc
            | Instr::F64Nearest
            | Instr::F64Sqrt => self.check_unop(CanonValType::F64)?,

            Instr::F64Add
            | Instr::F64Sub
            | Instr::F64Mul
            | Instr::F64Div
            | Instr::F64Min
            | Instr::F64Max
            | Instr::F64Copysign => self.check_binop(CanonValType::F64)?,

            // Conversions
            Instr::I32WrapI64 => self.check_cvtop(CanonValType::I64, CanonValType::I32)?,
            Instr::I32TruncF32S
            | Instr::I32TruncF32U
            | Instr::I32ReinterpretF32
            | Instr::I32TruncSatF32S
            | Instr::I32TruncSatF32U => self.check_cvtop(CanonValType::F32, CanonValType::I32)?,
            Instr::I32TruncF64S
            | Instr::I32TruncF64U
            | Instr::I32TruncSatF64S
            | Instr::I32TruncSatF64U => self.check_cvtop(CanonValType::F64, CanonValType::I32)?,
            Instr::I64ExtendI32S | Instr::I64ExtendI32U => {
                self.check_cvtop(CanonValType::I32, CanonValType::I64)?;
            }
            Instr::I64TruncF32S
            | Instr::I64TruncF32U
            | Instr::I64TruncSatF32S
            | Instr::I64TruncSatF32U => self.check_cvtop(CanonValType::F32, CanonValType::I64)?,
            Instr::I64TruncF64S
            | Instr::I64TruncF64U
            | Instr::I64ReinterpretF64
            | Instr::I64TruncSatF64S
            | Instr::I64TruncSatF64U => self.check_cvtop(CanonValType::F64, CanonValType::I64)?,
            Instr::F32ConvertI32S | Instr::F32ConvertI32U | Instr::F32ReinterpretI32 => {
                self.check_cvtop(CanonValType::I32, CanonValType::F32)?;
            }
            Instr::F32ConvertI64S | Instr::F32ConvertI64U => {
                self.check_cvtop(CanonValType::I64, CanonValType::F32)?;
            }
            Instr::F32DemoteF64 => self.check_cvtop(CanonValType::F64, CanonValType::F32)?,
            Instr::F64ConvertI32S | Instr::F64ConvertI32U => {
                self.check_cvtop(CanonValType::I32, CanonValType::F64)?;
            }
            Instr::F64ConvertI64S | Instr::F64ConvertI64U | Instr::F64ReinterpretI64 => {
                self.check_cvtop(CanonValType::I64, CanonValType::F64)?;
            }
            Instr::F64PromoteF32 => self.check_cvtop(CanonValType::F32, CanonValType::F64)?,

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
        self.pop_expect(CanonValType::V128)?;
        self.pop_expect(idx_ty)?;
        self.push_val(CanonValType::V128);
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
        self.pop_expect(CanonValType::V128)?;
        self.pop_expect(idx_ty)?;
        Ok(())
    }

    fn check_simd_ternop(&mut self) -> Result<(), ValidateError> {
        self.pop_expect(CanonValType::V128)?;
        self.pop_expect(CanonValType::V128)?;
        self.pop_expect(CanonValType::V128)?;
        self.push_val(CanonValType::V128);
        Ok(())
    }

    fn check_simd_shift(&mut self) -> Result<(), ValidateError> {
        self.pop_expect(CanonValType::I32)?;
        self.pop_expect(CanonValType::V128)?;
        self.push_val(CanonValType::V128);
        Ok(())
    }

    fn step_simd(&mut self, s: SimdInstr) -> Result<(), ValidateError> {
        match s {
            // Loads & stores
            SimdInstr::V128Load(ma) => self.check_load(ma, 4, CanonValType::V128)?,
            SimdInstr::V128Load8x8S(ma)
            | SimdInstr::V128Load8x8U(ma)
            | SimdInstr::V128Load16x4S(ma)
            | SimdInstr::V128Load16x4U(ma)
            | SimdInstr::V128Load32x2S(ma)
            | SimdInstr::V128Load32x2U(ma)
            | SimdInstr::V128Load64Splat(ma)
            | SimdInstr::V128Load64Zero(ma) => self.check_load(ma, 3, CanonValType::V128)?,
            SimdInstr::V128Load8Splat(ma) => self.check_load(ma, 0, CanonValType::V128)?,
            SimdInstr::V128Load16Splat(ma) => self.check_load(ma, 1, CanonValType::V128)?,
            SimdInstr::V128Load32Splat(ma) | SimdInstr::V128Load32Zero(ma) => {
                self.check_load(ma, 2, CanonValType::V128)?;
            }
            SimdInstr::V128Store(ma) => self.check_store(ma, 4, CanonValType::V128)?,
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
            SimdInstr::V128Const(_) => self.push_val(CanonValType::V128),
            SimdInstr::I8x16Shuffle(lanes) => {
                for l in lanes {
                    Self::check_lane(l, 32)?;
                }
                self.check_binop(CanonValType::V128)?;
            }

            // Splats
            SimdInstr::I8x16Splat | SimdInstr::I16x8Splat | SimdInstr::I32x4Splat => {
                self.check_cvtop(CanonValType::I32, CanonValType::V128)?;
            }
            SimdInstr::I64x2Splat => self.check_cvtop(CanonValType::I64, CanonValType::V128)?,
            SimdInstr::F32x4Splat => self.check_cvtop(CanonValType::F32, CanonValType::V128)?,
            SimdInstr::F64x2Splat => self.check_cvtop(CanonValType::F64, CanonValType::V128)?,

            // Lane extract
            SimdInstr::I8x16ExtractLaneS(lane) | SimdInstr::I8x16ExtractLaneU(lane) => {
                Self::check_lane(lane, 16)?;
                self.check_cvtop(CanonValType::V128, CanonValType::I32)?;
            }
            SimdInstr::I16x8ExtractLaneS(lane) | SimdInstr::I16x8ExtractLaneU(lane) => {
                Self::check_lane(lane, 8)?;
                self.check_cvtop(CanonValType::V128, CanonValType::I32)?;
            }
            SimdInstr::I32x4ExtractLane(lane) => {
                Self::check_lane(lane, 4)?;
                self.check_cvtop(CanonValType::V128, CanonValType::I32)?;
            }
            SimdInstr::I64x2ExtractLane(lane) => {
                Self::check_lane(lane, 2)?;
                self.check_cvtop(CanonValType::V128, CanonValType::I64)?;
            }
            SimdInstr::F32x4ExtractLane(lane) => {
                Self::check_lane(lane, 4)?;
                self.check_cvtop(CanonValType::V128, CanonValType::F32)?;
            }
            SimdInstr::F64x2ExtractLane(lane) => {
                Self::check_lane(lane, 2)?;
                self.check_cvtop(CanonValType::V128, CanonValType::F64)?;
            }

            // Lane replace
            SimdInstr::I8x16ReplaceLane(lane) => {
                Self::check_lane(lane, 16)?;
                self.pop_expect(CanonValType::I32)?;
                self.pop_expect(CanonValType::V128)?;
                self.push_val(CanonValType::V128);
            }
            SimdInstr::I16x8ReplaceLane(lane) => {
                Self::check_lane(lane, 8)?;
                self.pop_expect(CanonValType::I32)?;
                self.pop_expect(CanonValType::V128)?;
                self.push_val(CanonValType::V128);
            }
            SimdInstr::I32x4ReplaceLane(lane) => {
                Self::check_lane(lane, 4)?;
                self.pop_expect(CanonValType::I32)?;
                self.pop_expect(CanonValType::V128)?;
                self.push_val(CanonValType::V128);
            }
            SimdInstr::I64x2ReplaceLane(lane) => {
                Self::check_lane(lane, 2)?;
                self.pop_expect(CanonValType::I64)?;
                self.pop_expect(CanonValType::V128)?;
                self.push_val(CanonValType::V128);
            }
            SimdInstr::F32x4ReplaceLane(lane) => {
                Self::check_lane(lane, 4)?;
                self.pop_expect(CanonValType::F32)?;
                self.pop_expect(CanonValType::V128)?;
                self.push_val(CanonValType::V128);
            }
            SimdInstr::F64x2ReplaceLane(lane) => {
                Self::check_lane(lane, 2)?;
                self.pop_expect(CanonValType::F64)?;
                self.pop_expect(CanonValType::V128)?;
                self.push_val(CanonValType::V128);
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
            | SimdInstr::I64x2Bitmask => self.check_cvtop(CanonValType::V128, CanonValType::I32)?,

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
            | SimdInstr::I32x4RelaxedTruncF64x2UZero => self.check_unop(CanonValType::V128)?,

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
            | SimdInstr::I16x8RelaxedDotI8x16I7x16S => self.check_binop(CanonValType::V128)?,
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::binary::{FuncBody, GlobalDef, SubType, decode_module};

    fn validate_module(module: Module) -> Result<ValidatedModule, ValidateError> {
        validate_module_with_config(module, DecodeConfig::default())
    }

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
                uses_gc: false,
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

    #[test]
    fn core3_gc_subtyping_local_init_and_field_rules() {
        use crate::binary::{
            ArrayType, CompositeType, FieldType, GcInstr, PackedType, RecGroup, StorageType,
            StructType, TableDef,
        };

        // 1. Non-nullable local without initialization must fail.
        let mut m = Module::default();
        m.types.push(SubType::func(FuncType {
            params: vec![],
            results: vec![],
        }));
        m.functions.push(0);
        m.codes.push(FuncBody {
            locals: vec![ValType::Ref(RefType::new(false, HeapType::Extern))],
            body: vec![Instr::LocalGet(0), Instr::Drop, Instr::End],
        });
        assert_eq!(
            validate_module(m),
            Err(ValidateError::UninitializedLocal(0))
        );

        // 2. Non-nullable table without initializer must fail.
        let mut m = Module::default();
        m.tables.push(TableDef {
            ty: TableType {
                elem_type: RefType::new(false, HeapType::Func),
                limits: Limits::new(1, None),
            },
            init: None,
        });
        assert_eq!(
            validate_module(m),
            Err(ValidateError::NonNullableTableRequiresInit)
        );

        // 3. Valid subtyping hierarchy: struct sub extends base, struct.get_s on packed i8,
        //    struct.set on immutable field rejected.
        let base_struct = SubType {
            is_final: false,
            supers: vec![],
            composite: CompositeType::Struct(StructType {
                fields: vec![FieldType {
                    storage: StorageType::Packed(PackedType::I8),
                    mutable: false,
                }],
            }),
        };
        let sub_struct = SubType {
            is_final: true,
            supers: vec![0],
            composite: CompositeType::Struct(StructType {
                fields: vec![
                    FieldType {
                        storage: StorageType::Packed(PackedType::I8),
                        mutable: false,
                    },
                    FieldType {
                        storage: StorageType::Val(ValType::I32),
                        mutable: true,
                    },
                ],
            }),
        };
        let fn_ty = SubType::func(FuncType {
            params: vec![ValType::Ref(RefType::new(false, HeapType::Concrete(1)))],
            results: vec![ValType::I32],
        });
        let mut ok_mod = Module {
            rec_groups: vec![
                RecGroup {
                    types: vec![base_struct.clone()],
                },
                RecGroup {
                    types: vec![sub_struct.clone()],
                },
                RecGroup {
                    types: vec![fn_ty.clone()],
                },
            ],
            types: vec![base_struct, sub_struct, fn_ty],
            functions: vec![2],
            codes: vec![FuncBody {
                locals: vec![],
                body: vec![
                    // Subtype (ref 1) passed to struct.get_s on supertype 0!
                    Instr::LocalGet(0),
                    Instr::Gc(GcInstr::StructGetS {
                        type_idx: 0,
                        field_idx: 0,
                    }),
                    Instr::End,
                ],
            }],
            ..Module::default()
        };
        let vm = validate_module(ok_mod.clone()).expect("valid struct subtyping");
        assert!(vm.func_layouts()[0].uses_gc());

        // Writing immutable field 0 must fail.
        ok_mod.codes[0].body = vec![
            Instr::LocalGet(0),
            Instr::I32Const(1),
            Instr::Gc(GcInstr::StructSet {
                type_idx: 0,
                field_idx: 0,
            }),
            Instr::I32Const(0),
            Instr::End,
        ];
        assert_eq!(
            validate_module(ok_mod),
            Err(ValidateError::ImmutableField {
                type_idx: 0,
                field_idx: 0,
            })
        );

        // 4. Plain array.get on packed i16 array fails; array.get_u succeeds.
        let arr_ty = SubType {
            is_final: true,
            supers: vec![],
            composite: CompositeType::Array(ArrayType {
                element: FieldType {
                    storage: StorageType::Packed(PackedType::I16),
                    mutable: true,
                },
            }),
        };
        let arr_fn = SubType::func(FuncType {
            params: vec![ValType::Ref(RefType::new(true, HeapType::Concrete(0)))],
            results: vec![ValType::I32],
        });
        let mut arr_mod = Module {
            types: vec![arr_ty, arr_fn],
            functions: vec![1],
            codes: vec![FuncBody {
                locals: vec![],
                body: vec![
                    Instr::LocalGet(0),
                    Instr::I32Const(0),
                    Instr::Gc(GcInstr::ArrayGet(0)),
                    Instr::End,
                ],
            }],
            ..Module::default()
        };
        assert_eq!(
            validate_module(arr_mod.clone()),
            Err(ValidateError::UnpackedFieldRequired)
        );
        arr_mod.codes[0].body[2] = Instr::Gc(GcInstr::ArrayGetU(0));
        validate_module(arr_mod).expect("array.get_u on packed i16 succeeds");
    }

    #[test]
    fn unreachable_array_new_fixed_u32_max_validates_quickly() {
        use crate::binary::{ArrayType, CompositeType, FieldType, StorageType};
        let mut m = Module::default();
        m.types.push(SubType {
            is_final: true,
            supers: vec![],
            composite: CompositeType::Array(ArrayType {
                element: FieldType {
                    storage: StorageType::Val(ValType::I32),
                    mutable: false,
                },
            }),
        });
        m.types.push(SubType::func(FuncType {
            params: vec![],
            results: vec![],
        }));
        m.functions.push(1);
        let mut body = vec![Instr::Unreachable];
        for _ in 0..16 {
            body.push(Instr::Gc(GcInstr::ArrayNewFixed {
                type_idx: 0,
                len: u32::MAX,
            }));
            body.push(Instr::Drop);
        }
        body.push(Instr::End);
        m.codes.push(FuncBody {
            locals: vec![],
            body,
        });

        let start = std::time::Instant::now();
        validate_module(m).expect("valid unreachable array.new_fixed");
        assert!(
            start.elapsed() < std::time::Duration::from_millis(200),
            "unreachable array.new_fixed took too long: {:?}",
            start.elapsed()
        );
    }

    #[test]
    fn validator_rejects_inconsistent_rec_groups_and_types() {
        use crate::binary::{CompositeType, FieldType, RecGroup, StorageType, StructType};
        let f_i32 = FieldType {
            storage: StorageType::Val(ValType::I32),
            mutable: false,
        };
        let s1 = SubType {
            is_final: true,
            supers: vec![],
            composite: CompositeType::Struct(StructType {
                fields: vec![f_i32],
            }),
        };
        let s8 = SubType {
            is_final: true,
            supers: vec![],
            composite: CompositeType::Struct(StructType {
                fields: vec![f_i32; 8],
            }),
        };
        let m = Module {
            rec_groups: vec![RecGroup { types: vec![s1] }],
            types: vec![s8],
            ..Module::default()
        };
        assert!(matches!(
            validate_module(m),
            Err(ValidateError::InvalidTypeDefinition(_))
        ));
    }
}
