//! Bounded WebAssembly Core 3.0 (December 2026) binary decoder.
//!
//! Parses standard binary modules without external WebAssembly crates.
//! Enforces section ordering, exact section lengths, LEB128 bit-width rules,
//! and allocation caps. Unimplemented proposals (threads, component model)
//! fail explicitly with [`DecodeError::UnsupportedFeature`].

use std::fmt;

/// Magic bytes `\0asm` at the start of every WebAssembly binary module.
pub const WASM_MAGIC: [u8; 4] = [0x00, 0x61, 0x73, 0x6d];

/// Binary wire format version (always 1 for Core 1.0–3.0).
pub const WASM_VERSION: [u8; 4] = [0x01, 0x00, 0x00, 0x00];

/// WebAssembly linear memory page size in bytes (64 KiB).
pub const PAGE_SIZE: u32 = 65_536;

/// Maximum 32-bit linear memory pages (4 GiB / 64 KiB).
pub const MAX_MEM32_PAGES: u32 = 65_536;

/// Maximum 64-bit linear memory pages (2^64 / 64 KiB = 2^48).
pub const MAX_MEM64_PAGES: u64 = 1u64 << 48;

/// Default defensive cap on raw module binary size (32 MiB).
pub const DEFAULT_MAX_MODULE_BYTES: usize = 32 * 1024 * 1024;

/// Default defensive cap on elements in a decoded vector.
pub const DEFAULT_MAX_VEC_LEN: usize = 1_000_000;

/// Default defensive cap on total locals per function.
pub const DEFAULT_MAX_FUNC_LOCALS: usize = 50_000;

/// Default cumulative cap on expanded locals across an entire module.
pub const DEFAULT_MAX_TOTAL_LOCALS: usize = 100_000;

/// Default cap on parameters per function signature.
pub const DEFAULT_MAX_PARAMS: usize = 1_000;

/// Default cap on results per function signature.
pub const DEFAULT_MAX_RESULTS: usize = 1_000;

/// Default cap on fields per WasmGC struct type.
pub const DEFAULT_MAX_STRUCT_FIELDS: usize = 10_000;

/// Default cap on target entries per `br_table` instruction.
pub const DEFAULT_MAX_BR_TABLE_TARGETS: usize = 10_000;

/// Default cap on linear memories per module (each reserves an 8 GiB virtual slab).
pub const DEFAULT_MAX_MEMORIES: usize = 16;

/// Default cap on tables per module.
pub const DEFAULT_MAX_TABLES: usize = 16;

/// Default cap on exception tags per module (imported + defined).
pub const DEFAULT_MAX_TAGS: usize = 10_000;

/// Default cap on structured control nesting depth.
pub const DEFAULT_MAX_NESTING: usize = 1_024;

/// Configurable resource limits enforced during decoding and validation.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DecodeConfig {
    pub max_module_bytes: usize,
    pub max_vec_len: usize,
    pub max_func_locals: usize,
    pub max_total_locals: usize,
    pub max_params: usize,
    pub max_results: usize,
    pub max_struct_fields: usize,
    pub max_br_table_targets: usize,
    pub max_memories: usize,
    pub max_tables: usize,
    pub max_tags: usize,
    pub max_nesting: usize,
}

impl Default for DecodeConfig {
    fn default() -> Self {
        Self {
            max_module_bytes: DEFAULT_MAX_MODULE_BYTES,
            max_vec_len: DEFAULT_MAX_VEC_LEN,
            max_func_locals: DEFAULT_MAX_FUNC_LOCALS,
            max_total_locals: DEFAULT_MAX_TOTAL_LOCALS,
            max_params: DEFAULT_MAX_PARAMS,
            max_results: DEFAULT_MAX_RESULTS,
            max_struct_fields: DEFAULT_MAX_STRUCT_FIELDS,
            max_br_table_targets: DEFAULT_MAX_BR_TABLE_TARGETS,
            max_memories: DEFAULT_MAX_MEMORIES,
            max_tables: DEFAULT_MAX_TABLES,
            max_tags: DEFAULT_MAX_TAGS,
            max_nesting: DEFAULT_MAX_NESTING,
        }
    }
}

/// Errors returned while decoding a WebAssembly binary module.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum DecodeError {
    UnexpectedEof,
    InvalidMagic,
    UnsupportedVersion([u8; 4]),
    InvalidLeb128(&'static str),
    InvalidUtf8,
    InvalidSectionId(u8),
    SectionOutOfOrder(u8),
    DuplicateSection(u8),
    SectionLengthMismatch {
        section: u8,
        expected: usize,
        actual: usize,
    },
    TrailingBytes(usize),
    InvalidValType(u8),
    InvalidRefType(u8),
    InvalidBlockType(i64),
    InvalidLimitsFlags(u8),
    InvalidMutability(u8),
    InvalidImportKind(u8),
    InvalidExportKind(u8),
    InvalidElemFlags(u32),
    InvalidDataFlags(u32),
    InvalidOpcode(u8),
    InvalidPrefixOpcode(u8, u32),
    InvalidMemArgAlign(u32),
    InvalidReservedByte(u8),
    FunctionCodeCountMismatch {
        functions: usize,
        bodies: usize,
    },
    MissingEndOpcode,
    LimitExceeded(&'static str),
    UnsupportedFeature(&'static str),
}

impl fmt::Display for DecodeError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::UnexpectedEof => write!(f, "unexpected end of wasm binary"),
            Self::InvalidMagic => write!(f, "invalid wasm magic header"),
            Self::UnsupportedVersion(v) => write!(f, "unsupported wasm version {v:?}"),
            Self::InvalidLeb128(kind) => write!(f, "invalid {kind} LEB128 encoding"),
            Self::InvalidUtf8 => write!(f, "invalid UTF-8 string in wasm binary"),
            Self::InvalidSectionId(id) => write!(f, "unknown wasm section id {id}"),
            Self::SectionOutOfOrder(id) => write!(f, "section {id} out of canonical order"),
            Self::DuplicateSection(id) => write!(f, "duplicate standard section {id}"),
            Self::SectionLengthMismatch {
                section,
                expected,
                actual,
            } => write!(
                f,
                "section {section} payload length mismatch: expected {expected}, consumed {actual}"
            ),
            Self::TrailingBytes(n) => write!(f, "{n} trailing bytes after section or body"),
            Self::InvalidValType(b) => write!(f, "invalid value type 0x{b:02x}"),
            Self::InvalidRefType(b) => write!(f, "invalid reference type 0x{b:02x}"),
            Self::InvalidBlockType(v) => write!(f, "invalid block type {v}"),
            Self::InvalidLimitsFlags(b) => write!(f, "invalid limits flags 0x{b:02x}"),
            Self::InvalidMutability(b) => write!(f, "invalid global mutability 0x{b:02x}"),
            Self::InvalidImportKind(b) => write!(f, "invalid import descriptor kind 0x{b:02x}"),
            Self::InvalidExportKind(b) => write!(f, "invalid export descriptor kind 0x{b:02x}"),
            Self::InvalidElemFlags(v) => write!(f, "invalid element segment flags {v}"),
            Self::InvalidDataFlags(v) => write!(f, "invalid data segment flags {v}"),
            Self::InvalidOpcode(op) => write!(f, "invalid opcode 0x{op:02x}"),
            Self::InvalidPrefixOpcode(p, s) => {
                write!(f, "invalid prefixed opcode 0x{p:02x} 0x{s:x}")
            }
            Self::InvalidMemArgAlign(a) => write!(f, "invalid memarg alignment flags 0x{a:x}"),
            Self::InvalidReservedByte(b) => write!(f, "expected reserved zero byte, got 0x{b:02x}"),
            Self::FunctionCodeCountMismatch { functions, bodies } => write!(
                f,
                "function section count ({functions}) != code section count ({bodies})"
            ),
            Self::MissingEndOpcode => write!(f, "expression missing terminating 0x0b end opcode"),
            Self::LimitExceeded(what) => write!(f, "decoder safety limit exceeded: {what}"),
            Self::UnsupportedFeature(feat) => {
                write!(f, "unsupported WebAssembly Core 3.0 feature: {feat}")
            }
        }
    }
}

impl std::error::Error for DecodeError {}

/// Core 3.0 WebAssembly heap type (abstract hierarchy or module-local concrete
/// type index).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum HeapType {
    /// Function hierarchy top (`func`, `0x70`).
    Func,
    /// External host hierarchy top (`extern`, `0x6f`).
    Extern,
    /// Exception hierarchy top (`exn`, `0x69`).
    Exn,
    /// Internal GC hierarchy top (`any`, `0x6e`).
    Any,
    /// Comparable internal references (`eq`, `0x6d`).
    Eq,
    /// Unboxed 31-bit integer reference (`i31`, `0x6c`).
    I31,
    /// Abstract struct supertype (`struct`, `0x6b`).
    Struct,
    /// Abstract array supertype (`array`, `0x6a`).
    Array,
    /// Function bottom type (`nofunc`, `0x73`).
    NoFunc,
    /// External bottom type (`noextern`, `0x72`).
    NoExtern,
    /// Exception bottom type (`noexn`, `0x74`).
    NoExn,
    /// Internal bottom type (`none`, `0x71`).
    None,
    /// Module-local concrete defined type index (`typeidx`).
    Concrete(u32),
}

/// Core 3.0 WebAssembly reference type (`(ref ht)` or `(ref null ht)`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct RefType {
    pub nullable: bool,
    pub heap: HeapType,
}

impl RefType {
    pub const FUNCREF: Self = Self::nullable(HeapType::Func);
    pub const EXTERNREF: Self = Self::nullable(HeapType::Extern);
    pub const EXNREF: Self = Self::nullable(HeapType::Exn);
    pub const ANYREF: Self = Self::nullable(HeapType::Any);
    pub const EQREF: Self = Self::nullable(HeapType::Eq);
    pub const I31REF: Self = Self::nullable(HeapType::I31);
    pub const STRUCTREF: Self = Self::nullable(HeapType::Struct);
    pub const ARRAYREF: Self = Self::nullable(HeapType::Array);
    pub const NULLREF: Self = Self::nullable(HeapType::None);
    pub const NULLFUNCREF: Self = Self::nullable(HeapType::NoFunc);
    pub const NULLEXTERNREF: Self = Self::nullable(HeapType::NoExtern);
    pub const NULLEXNREF: Self = Self::nullable(HeapType::NoExn);

    #[inline]
    pub const fn new(nullable: bool, heap: HeapType) -> Self {
        Self { nullable, heap }
    }

    #[inline]
    pub const fn nullable(heap: HeapType) -> Self {
        Self {
            nullable: true,
            heap,
        }
    }

    #[inline]
    pub const fn non_null(heap: HeapType) -> Self {
        Self {
            nullable: false,
            heap,
        }
    }
}

/// Core 3.0 WebAssembly value type.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum ValType {
    I32,
    I64,
    F32,
    F64,
    V128,
    Ref(RefType),
}

impl ValType {
    pub const FUNCREF: Self = Self::Ref(RefType::FUNCREF);
    pub const EXTERNREF: Self = Self::Ref(RefType::EXTERNREF);
    pub const EXNREF: Self = Self::Ref(RefType::EXNREF);
    pub const ANYREF: Self = Self::Ref(RefType::ANYREF);
    pub const EQREF: Self = Self::Ref(RefType::EQREF);
    pub const I31REF: Self = Self::Ref(RefType::I31REF);
    pub const STRUCTREF: Self = Self::Ref(RefType::STRUCTREF);
    pub const ARRAYREF: Self = Self::Ref(RefType::ARRAYREF);
    pub const NULLREF: Self = Self::Ref(RefType::NULLREF);
    pub const NULLFUNCREF: Self = Self::Ref(RefType::NULLFUNCREF);
    pub const NULLEXTERNREF: Self = Self::Ref(RefType::NULLEXTERNREF);
    pub const NULLEXNREF: Self = Self::Ref(RefType::NULLEXNREF);

    #[inline]
    pub const fn ref_null(heap: HeapType) -> Self {
        Self::Ref(RefType::nullable(heap))
    }

    #[inline]
    pub const fn ref_non_null(heap: HeapType) -> Self {
        Self::Ref(RefType::non_null(heap))
    }

    /// Returns the reference type if this value type is a reference.
    #[inline]
    pub const fn as_ref_type(self) -> Option<RefType> {
        match self {
            Self::Ref(rt) => Some(rt),
            _ => None,
        }
    }

    /// Converts a [`RefType`] into its corresponding [`ValType`].
    #[inline]
    pub const fn from_ref_type(rt: RefType) -> Self {
        Self::Ref(rt)
    }

    /// Returns `true` if values of this type have a default zero/null value
    /// (numeric/vector types and nullable reference types).
    #[inline]
    pub const fn is_defaultable(self) -> bool {
        match self {
            Self::I32 | Self::I64 | Self::F32 | Self::F64 | Self::V128 => true,
            Self::Ref(rt) => rt.nullable,
        }
    }
}

/// Core 3.0 packed storage types for GC struct fields and array elements.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum PackedType {
    /// 8-bit integer storage (`0x78`).
    I8,
    /// 16-bit integer storage (`0x77`).
    I16,
}

/// Core 3.0 GC field/element storage type.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum StorageType {
    Val(ValType),
    Packed(PackedType),
}

impl StorageType {
    /// Unpacks packed storage types (`i8`/`i16`) to `i32`, leaving value types unchanged.
    #[inline]
    pub const fn unpack(self) -> ValType {
        match self {
            Self::Val(vt) => vt,
            Self::Packed(_) => ValType::I32,
        }
    }

    #[inline]
    pub const fn is_defaultable(self) -> bool {
        match self {
            Self::Val(vt) => vt.is_defaultable(),
            Self::Packed(_) => true,
        }
    }
}

/// Core 3.0 GC struct field or array element type descriptor.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct FieldType {
    pub storage: StorageType,
    pub mutable: bool,
}

/// Function type signature (`params -> results`).
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct FuncType {
    pub params: Vec<ValType>,
    pub results: Vec<ValType>,
}

/// GC struct type definition.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct StructType {
    pub fields: Vec<FieldType>,
}

/// GC array type definition.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct ArrayType {
    pub element: FieldType,
}

/// Core 3.0 composite type (`func`, `struct`, or `array`).
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub enum CompositeType {
    Func(FuncType),
    Struct(StructType),
    Array(ArrayType),
}

/// Core 3.0 `sub` / `sub final` defined type.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct SubType {
    pub is_final: bool,
    pub supers: Vec<u32>,
    pub composite: CompositeType,
}

impl SubType {
    /// Convenience constructor for a final standalone function type.
    pub fn func(ft: FuncType) -> Self {
        Self {
            is_final: true,
            supers: Vec::new(),
            composite: CompositeType::Func(ft),
        }
    }

    #[inline]
    pub fn as_func(&self) -> Option<&FuncType> {
        match &self.composite {
            CompositeType::Func(ft) => Some(ft),
            _ => None,
        }
    }

    #[inline]
    pub fn as_struct(&self) -> Option<&StructType> {
        match &self.composite {
            CompositeType::Struct(st) => Some(st),
            _ => None,
        }
    }

    #[inline]
    pub fn as_array(&self) -> Option<&ArrayType> {
        match &self.composite {
            CompositeType::Array(at) => Some(at),
            _ => None,
        }
    }
}

/// Core 3.0 iso-recursive type group (`rec`).
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct RecGroup {
    pub types: Vec<SubType>,
}

/// Structured block type immediate.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BlockType {
    Empty,
    Val(ValType),
    TypeIdx(u32),
}

/// Memory or table size limits (32-bit or Core 3.0 64-bit `memory64`/`table64`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Limits {
    pub is_64: bool,
    pub min: u64,
    pub max: Option<u64>,
}

impl Limits {
    /// Constructs 32-bit limits (`is_64 = false`).
    #[inline]
    pub const fn new(min: u32, max: Option<u32>) -> Self {
        Self {
            is_64: false,
            min: min as u64,
            max: match max {
                Some(m) => Some(m as u64),
                None => None,
            },
        }
    }

    /// Constructs 64-bit limits (`is_64 = true`) for Memory64 / Table64.
    #[inline]
    pub const fn new64(min: u64, max: Option<u64>) -> Self {
        Self {
            is_64: true,
            min,
            max,
        }
    }
}

/// Linear memory descriptor.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MemType {
    pub limits: Limits,
}

/// Table descriptor.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TableType {
    pub elem_type: RefType,
    pub limits: Limits,
}

/// Locally defined table (type + optional Core 3.0 initializer expression).
#[derive(Clone, Debug, PartialEq)]
pub struct TableDef {
    pub ty: TableType,
    pub init: Option<Vec<Instr>>,
}

impl From<TableType> for TableDef {
    fn from(ty: TableType) -> Self {
        Self { ty, init: None }
    }
}

/// Global variable type.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct GlobalType {
    pub val_type: ValType,
    pub mutable: bool,
}

/// Exception tag type descriptor (attribute `0x00` + `type_idx`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TagType {
    pub type_idx: u32,
}

/// Import descriptor.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ImportDesc {
    Func(u32),
    Table(TableType),
    Memory(MemType),
    Global(GlobalType),
    Tag(TagType),
}

/// Module import entry.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Import {
    pub module: String,
    pub name: String,
    pub desc: ImportDesc,
}

/// Export kind.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ExportKind {
    Func,
    Table,
    Memory,
    Global,
    Tag,
}

/// Module export entry.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Export {
    pub name: String,
    pub kind: ExportKind,
    pub index: u32,
}

/// Global definition (type + constant initializer expression).
#[derive(Clone, Debug, PartialEq)]
pub struct GlobalDef {
    pub ty: GlobalType,
    pub init: Vec<Instr>,
}

/// Element segment mode.
#[derive(Clone, Debug, PartialEq)]
pub enum ElemMode {
    Passive,
    Active { table_idx: u32, offset: Vec<Instr> },
    Declarative,
}

/// Element segment items.
#[derive(Clone, Debug, PartialEq)]
pub enum ElemItems {
    FuncIndices(Vec<u32>),
    Exprs(Vec<Vec<Instr>>),
}

/// Element segment definition.
#[derive(Clone, Debug, PartialEq)]
pub struct ElemSegment {
    pub elem_type: RefType,
    pub mode: ElemMode,
    pub items: ElemItems,
}

/// Data segment mode.
#[derive(Clone, Debug, PartialEq)]
pub enum DataMode {
    Passive,
    Active { mem_idx: u32, offset: Vec<Instr> },
}

/// Data segment definition.
#[derive(Clone, Debug, PartialEq)]
pub struct DataSegment {
    pub mode: DataMode,
    pub data: Vec<u8>,
}

/// Memory load/store immediate (`align`, `offset`, Core 3.0 `mem_idx`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MemArg {
    /// Alignment exponent (`align_bytes = 1 << align`).
    pub align: u32,
    /// Byte offset added to the dynamic address.
    pub offset: u64,
    /// Target memory index (Core 3.0 multi-memory).
    pub mem_idx: u32,
}

/// Decoded function body.
#[derive(Clone, Debug, PartialEq)]
pub struct FuncBody {
    /// Declared local value types (excluding function parameters).
    pub locals: Vec<ValType>,
    /// Flat instruction stream ending with the function's closing [`Instr::End`].
    pub body: Vec<Instr>,
}

/// Decoded WebAssembly module.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Module {
    /// Recursive type groups as declared in the Type section.
    pub rec_groups: Vec<RecGroup>,
    /// Flat view of all defined types indexed by module-local `typeidx`.
    pub types: Vec<SubType>,
    pub imports: Vec<Import>,
    /// Type indices of locally defined functions (aligned with `codes`).
    pub functions: Vec<u32>,
    pub tables: Vec<TableDef>,
    pub memories: Vec<MemType>,
    pub tags: Vec<TagType>,
    pub globals: Vec<GlobalDef>,
    pub exports: Vec<Export>,
    pub start: Option<u32>,
    pub elements: Vec<ElemSegment>,
    pub data_count: Option<u32>,
    pub codes: Vec<FuncBody>,
    pub data: Vec<DataSegment>,
    /// Optional function names decoded from a `"name"` custom section
    /// (subsection 1), sorted by function index when present.
    pub func_names: Vec<(u32, String)>,
}

impl Module {
    /// Returns the [`FuncType`] at module-local `type_idx`, if it exists and is
    /// a function composite type.
    #[inline]
    pub fn func_type(&self, type_idx: u32) -> Option<&FuncType> {
        self.types.get(type_idx as usize).and_then(SubType::as_func)
    }

    pub fn struct_type(&self, type_idx: u32) -> Option<&StructType> {
        self.types
            .get(type_idx as usize)
            .and_then(SubType::as_struct)
    }

    pub fn array_type(&self, type_idx: u32) -> Option<&ArrayType> {
        self.types
            .get(type_idx as usize)
            .and_then(SubType::as_array)
    }

    /// Populates `rec_groups` with one singleton group per entry in `types` if
    /// `rec_groups` is empty (helper for programmatically constructed modules).
    pub fn ensure_rec_groups(&self) -> std::borrow::Cow<'_, [RecGroup]> {
        if !self.rec_groups.is_empty() || self.types.is_empty() {
            std::borrow::Cow::Borrowed(&self.rec_groups)
        } else {
            std::borrow::Cow::Owned(
                self.types
                    .iter()
                    .cloned()
                    .map(|t| RecGroup { types: vec![t] })
                    .collect(),
            )
        }
    }
}

/// Catch clause inside a Core 3.0 `try_table` instruction.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CatchClause {
    Catch { tag_idx: u32, label_idx: u32 },
    CatchRef { tag_idx: u32, label_idx: u32 },
    CatchAll { label_idx: u32 },
    CatchAllRef { label_idx: u32 },
}

/// Decoded WebAssembly instructions for the Core 3.0 execution subset.
#[derive(Clone, Debug, PartialEq)]
pub enum Instr {
    // Control flow
    Unreachable,
    Nop,
    Block(BlockType),
    Loop(BlockType),
    If(BlockType),
    Else,
    Throw(u32),
    ThrowRef,
    TryTable {
        block_type: BlockType,
        catches: Vec<CatchClause>,
    },
    End,
    Br(u32),
    BrIf(u32),
    BrTable {
        targets: Vec<u32>,
        default: u32,
    },
    Return,
    Call(u32),
    CallIndirect {
        type_idx: u32,
        table_idx: u32,
    },
    ReturnCall(u32),
    ReturnCallIndirect {
        type_idx: u32,
        table_idx: u32,
    },
    CallRef(u32),
    ReturnCallRef(u32),

    // Reference instructions
    RefNull(HeapType),
    RefIsNull,
    RefFunc(u32),
    RefEq,
    RefAsNonNull,
    BrOnNull(u32),
    BrOnNonNull(u32),

    // WasmGC (0xFB prefix)
    Gc(GcInstr),

    // Parametric
    Drop,
    Select(Option<ValType>),

    // Variables
    LocalGet(u32),
    LocalSet(u32),
    LocalTee(u32),
    GlobalGet(u32),
    GlobalSet(u32),

    // Table operations
    TableGet(u32),
    TableSet(u32),
    TableInit {
        elem_idx: u32,
        table_idx: u32,
    },
    ElemDrop(u32),
    TableCopy {
        dst: u32,
        src: u32,
    },
    TableGrow(u32),
    TableSize(u32),
    TableFill(u32),

    // Memory loads & stores
    I32Load(MemArg),
    I64Load(MemArg),
    F32Load(MemArg),
    F64Load(MemArg),
    I32Load8S(MemArg),
    I32Load8U(MemArg),
    I32Load16S(MemArg),
    I32Load16U(MemArg),
    I64Load8S(MemArg),
    I64Load8U(MemArg),
    I64Load16S(MemArg),
    I64Load16U(MemArg),
    I64Load32S(MemArg),
    I64Load32U(MemArg),
    I32Store(MemArg),
    I64Store(MemArg),
    F32Store(MemArg),
    F64Store(MemArg),
    I32Store8(MemArg),
    I32Store16(MemArg),
    I64Store8(MemArg),
    I64Store16(MemArg),
    I64Store32(MemArg),
    MemorySize(u32),
    MemoryGrow(u32),
    MemoryInit {
        data_idx: u32,
        mem_idx: u32,
    },
    DataDrop(u32),
    MemoryCopy {
        dst: u32,
        src: u32,
    },
    MemoryFill(u32),

    // Constants
    I32Const(i32),
    I64Const(i64),
    F32Const(f32),
    F64Const(f64),

    // i32 comparisons
    I32Eqz,
    I32Eq,
    I32Ne,
    I32LtS,
    I32LtU,
    I32GtS,
    I32GtU,
    I32LeS,
    I32LeU,
    I32GeS,
    I32GeU,

    // i64 comparisons
    I64Eqz,
    I64Eq,
    I64Ne,
    I64LtS,
    I64LtU,
    I64GtS,
    I64GtU,
    I64LeS,
    I64LeU,
    I64GeS,
    I64GeU,

    // f32 comparisons
    F32Eq,
    F32Ne,
    F32Lt,
    F32Gt,
    F32Le,
    F32Ge,

    // f64 comparisons
    F64Eq,
    F64Ne,
    F64Lt,
    F64Gt,
    F64Le,
    F64Ge,

    // i32 numeric
    I32Clz,
    I32Ctz,
    I32Popcnt,
    I32Add,
    I32Sub,
    I32Mul,
    I32DivS,
    I32DivU,
    I32RemS,
    I32RemU,
    I32And,
    I32Or,
    I32Xor,
    I32Shl,
    I32ShrS,
    I32ShrU,
    I32Rotl,
    I32Rotr,

    // i64 numeric
    I64Clz,
    I64Ctz,
    I64Popcnt,
    I64Add,
    I64Sub,
    I64Mul,
    I64DivS,
    I64DivU,
    I64RemS,
    I64RemU,
    I64And,
    I64Or,
    I64Xor,
    I64Shl,
    I64ShrS,
    I64ShrU,
    I64Rotl,
    I64Rotr,

    // f32 numeric
    F32Abs,
    F32Neg,
    F32Ceil,
    F32Floor,
    F32Trunc,
    F32Nearest,
    F32Sqrt,
    F32Add,
    F32Sub,
    F32Mul,
    F32Div,
    F32Min,
    F32Max,
    F32Copysign,

    // f64 numeric
    F64Abs,
    F64Neg,
    F64Ceil,
    F64Floor,
    F64Trunc,
    F64Nearest,
    F64Sqrt,
    F64Add,
    F64Sub,
    F64Mul,
    F64Div,
    F64Min,
    F64Max,
    F64Copysign,

    // Conversions
    I32WrapI64,
    I32TruncF32S,
    I32TruncF32U,
    I32TruncF64S,
    I32TruncF64U,
    I64ExtendI32S,
    I64ExtendI32U,
    I64TruncF32S,
    I64TruncF32U,
    I64TruncF64S,
    I64TruncF64U,
    F32ConvertI32S,
    F32ConvertI32U,
    F32ConvertI64S,
    F32ConvertI64U,
    F32DemoteF64,
    F64ConvertI32S,
    F64ConvertI32U,
    F64ConvertI64S,
    F64ConvertI64U,
    F64PromoteF32,
    I32ReinterpretF32,
    I64ReinterpretF64,
    F32ReinterpretI32,
    F64ReinterpretI64,

    // Sign extension
    I32Extend8S,
    I32Extend16S,
    I64Extend8S,
    I64Extend16S,
    I64Extend32S,

    // Saturating float-to-int truncations (0xFC 0x00..=0x07)
    I32TruncSatF32S,
    I32TruncSatF32U,
    I32TruncSatF64S,
    I32TruncSatF64U,
    I64TruncSatF32S,
    I64TruncSatF32U,
    I64TruncSatF64S,
    I64TruncSatF64U,

    // Core 3.0 Fixed-Width SIMD & Relaxed SIMD (0xFD prefix)
    Simd(SimdInstr),
}

/// Decoded WebAssembly Core 3.0 Fixed-Width SIMD and Relaxed SIMD instructions (`0xFD`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SimdInstr {
    // Loads & stores (0x00..=0x0b, 0x54..=0x5d)
    V128Load(MemArg),
    V128Load8x8S(MemArg),
    V128Load8x8U(MemArg),
    V128Load16x4S(MemArg),
    V128Load16x4U(MemArg),
    V128Load32x2S(MemArg),
    V128Load32x2U(MemArg),
    V128Load8Splat(MemArg),
    V128Load16Splat(MemArg),
    V128Load32Splat(MemArg),
    V128Load64Splat(MemArg),
    V128Store(MemArg),
    V128Load8Lane { memarg: MemArg, lane: u8 },
    V128Load16Lane { memarg: MemArg, lane: u8 },
    V128Load32Lane { memarg: MemArg, lane: u8 },
    V128Load64Lane { memarg: MemArg, lane: u8 },
    V128Store8Lane { memarg: MemArg, lane: u8 },
    V128Store16Lane { memarg: MemArg, lane: u8 },
    V128Store32Lane { memarg: MemArg, lane: u8 },
    V128Store64Lane { memarg: MemArg, lane: u8 },
    V128Load32Zero(MemArg),
    V128Load64Zero(MemArg),

    // Const, shuffle, swizzle, splats (0x0c..=0x14)
    V128Const(u128),
    I8x16Shuffle([u8; 16]),
    I8x16Swizzle,
    I8x16Splat,
    I16x8Splat,
    I32x4Splat,
    I64x2Splat,
    F32x4Splat,
    F64x2Splat,

    // Lane extract / replace (0x15..=0x22)
    I8x16ExtractLaneS(u8),
    I8x16ExtractLaneU(u8),
    I8x16ReplaceLane(u8),
    I16x8ExtractLaneS(u8),
    I16x8ExtractLaneU(u8),
    I16x8ReplaceLane(u8),
    I32x4ExtractLane(u8),
    I32x4ReplaceLane(u8),
    I64x2ExtractLane(u8),
    I64x2ReplaceLane(u8),
    F32x4ExtractLane(u8),
    F32x4ReplaceLane(u8),
    F64x2ExtractLane(u8),
    F64x2ReplaceLane(u8),

    // Comparisons (0x23..=0x4c, 0xd6..=0xdb)
    I8x16Eq,
    I8x16Ne,
    I8x16LtS,
    I8x16LtU,
    I8x16GtS,
    I8x16GtU,
    I8x16LeS,
    I8x16LeU,
    I8x16GeS,
    I8x16GeU,
    I16x8Eq,
    I16x8Ne,
    I16x8LtS,
    I16x8LtU,
    I16x8GtS,
    I16x8GtU,
    I16x8LeS,
    I16x8LeU,
    I16x8GeS,
    I16x8GeU,
    I32x4Eq,
    I32x4Ne,
    I32x4LtS,
    I32x4LtU,
    I32x4GtS,
    I32x4GtU,
    I32x4LeS,
    I32x4LeU,
    I32x4GeS,
    I32x4GeU,
    I64x2Eq,
    I64x2Ne,
    I64x2LtS,
    I64x2GtS,
    I64x2LeS,
    I64x2GeS,
    F32x4Eq,
    F32x4Ne,
    F32x4Lt,
    F32x4Gt,
    F32x4Le,
    F32x4Ge,
    F64x2Eq,
    F64x2Ne,
    F64x2Lt,
    F64x2Gt,
    F64x2Le,
    F64x2Ge,

    // Bitwise (0x4d..=0x53)
    V128Not,
    V128And,
    V128AndNot,
    V128Or,
    V128Xor,
    V128Bitselect,
    V128AnyTrue,

    // i8x16 ops (0x60..=0x7b)
    I8x16Abs,
    I8x16Neg,
    I8x16Popcnt,
    I8x16AllTrue,
    I8x16Bitmask,
    I8x16NarrowI16x8S,
    I8x16NarrowI16x8U,
    I8x16Shl,
    I8x16ShrS,
    I8x16ShrU,
    I8x16Add,
    I8x16AddSatS,
    I8x16AddSatU,
    I8x16Sub,
    I8x16SubSatS,
    I8x16SubSatU,
    I8x16MinS,
    I8x16MinU,
    I8x16MaxS,
    I8x16MaxU,
    I8x16AvgrU,

    // i16x8 ops (0x7c..=0x9f)
    I16x8ExtAddPairwiseI8x16S,
    I16x8ExtAddPairwiseI8x16U,
    I16x8Abs,
    I16x8Neg,
    I16x8Q15MulrSatS,
    I16x8AllTrue,
    I16x8Bitmask,
    I16x8NarrowI32x4S,
    I16x8NarrowI32x4U,
    I16x8ExtendLowI8x16S,
    I16x8ExtendHighI8x16S,
    I16x8ExtendLowI8x16U,
    I16x8ExtendHighI8x16U,
    I16x8Shl,
    I16x8ShrS,
    I16x8ShrU,
    I16x8Add,
    I16x8AddSatS,
    I16x8AddSatU,
    I16x8Sub,
    I16x8SubSatS,
    I16x8SubSatU,
    I16x8Mul,
    I16x8MinS,
    I16x8MinU,
    I16x8MaxS,
    I16x8MaxU,
    I16x8AvgrU,
    I16x8ExtMulLowI8x16S,
    I16x8ExtMulHighI8x16S,
    I16x8ExtMulLowI8x16U,
    I16x8ExtMulHighI8x16U,

    // i32x4 ops (0x7e..=0xbf)
    I32x4ExtAddPairwiseI16x8S,
    I32x4ExtAddPairwiseI16x8U,
    I32x4Abs,
    I32x4Neg,
    I32x4AllTrue,
    I32x4Bitmask,
    I32x4ExtendLowI16x8S,
    I32x4ExtendHighI16x8S,
    I32x4ExtendLowI16x8U,
    I32x4ExtendHighI16x8U,
    I32x4Shl,
    I32x4ShrS,
    I32x4ShrU,
    I32x4Add,
    I32x4Sub,
    I32x4Mul,
    I32x4MinS,
    I32x4MinU,
    I32x4MaxS,
    I32x4MaxU,
    I32x4DotI16x8S,
    I32x4ExtMulLowI16x8S,
    I32x4ExtMulHighI16x8S,
    I32x4ExtMulLowI16x8U,
    I32x4ExtMulHighI16x8U,

    // i64x2 ops (0xc0..=0xdf)
    I64x2Abs,
    I64x2Neg,
    I64x2AllTrue,
    I64x2Bitmask,
    I64x2ExtendLowI32x4S,
    I64x2ExtendHighI32x4S,
    I64x2ExtendLowI32x4U,
    I64x2ExtendHighI32x4U,
    I64x2Shl,
    I64x2ShrS,
    I64x2ShrU,
    I64x2Add,
    I64x2Sub,
    I64x2Mul,
    I64x2ExtMulLowI32x4S,
    I64x2ExtMulHighI32x4S,
    I64x2ExtMulLowI32x4U,
    I64x2ExtMulHighI32x4U,

    // f32x4 ops
    F32x4Ceil,
    F32x4Floor,
    F32x4Trunc,
    F32x4Nearest,
    F32x4Abs,
    F32x4Neg,
    F32x4Sqrt,
    F32x4Add,
    F32x4Sub,
    F32x4Mul,
    F32x4Div,
    F32x4Min,
    F32x4Max,
    F32x4PMin,
    F32x4PMax,

    // f64x2 ops
    F64x2Ceil,
    F64x2Floor,
    F64x2Trunc,
    F64x2Nearest,
    F64x2Abs,
    F64x2Neg,
    F64x2Sqrt,
    F64x2Add,
    F64x2Sub,
    F64x2Mul,
    F64x2Div,
    F64x2Min,
    F64x2Max,
    F64x2PMin,
    F64x2PMax,

    // Conversions (0x5e..=0x5f, 0xf8..=0xff)
    I32x4TruncSatF32x4S,
    I32x4TruncSatF32x4U,
    F32x4ConvertI32x4S,
    F32x4ConvertI32x4U,
    I32x4TruncSatF64x2SZero,
    I32x4TruncSatF64x2UZero,
    F64x2ConvertLowI32x4S,
    F64x2ConvertLowI32x4U,
    F32x4DemoteF64x2Zero,
    F64x2PromoteLowF32x4,

    // Relaxed SIMD (0x100..=0x113)
    I8x16RelaxedSwizzle,
    I32x4RelaxedTruncF32x4S,
    I32x4RelaxedTruncF32x4U,
    I32x4RelaxedTruncF64x2SZero,
    I32x4RelaxedTruncF64x2UZero,
    F32x4RelaxedMadd,
    F32x4RelaxedNmadd,
    F64x2RelaxedMadd,
    F64x2RelaxedNmadd,
    I8x16RelaxedLaneselect,
    I16x8RelaxedLaneselect,
    I32x4RelaxedLaneselect,
    I64x2RelaxedLaneselect,
    F32x4RelaxedMin,
    F32x4RelaxedMax,
    F64x2RelaxedMin,
    F64x2RelaxedMax,
    I16x8RelaxedQ15MulrS,
    I16x8RelaxedDotI8x16I7x16S,
    I32x4RelaxedDotI8x16I7x16AddS,
}

/// WebAssembly Core 3.0 GC instructions (`0xFB` prefix).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GcInstr {
    StructNew(u32),
    StructNewDefault(u32),
    StructGet {
        type_idx: u32,
        field_idx: u32,
    },
    StructGetS {
        type_idx: u32,
        field_idx: u32,
    },
    StructGetU {
        type_idx: u32,
        field_idx: u32,
    },
    StructSet {
        type_idx: u32,
        field_idx: u32,
    },
    ArrayNew(u32),
    ArrayNewDefault(u32),
    ArrayNewFixed {
        type_idx: u32,
        len: u32,
    },
    ArrayNewData {
        type_idx: u32,
        data_idx: u32,
    },
    ArrayNewElem {
        type_idx: u32,
        elem_idx: u32,
    },
    ArrayGet(u32),
    ArrayGetS(u32),
    ArrayGetU(u32),
    ArraySet(u32),
    ArrayLen,
    ArrayFill(u32),
    ArrayCopy {
        dst_type_idx: u32,
        src_type_idx: u32,
    },
    ArrayInitData {
        type_idx: u32,
        data_idx: u32,
    },
    ArrayInitElem {
        type_idx: u32,
        elem_idx: u32,
    },
    RefTest(RefType),
    RefCast(RefType),
    BrOnCast {
        label_idx: u32,
        from: RefType,
        to: RefType,
    },
    BrOnCastFail {
        label_idx: u32,
        from: RefType,
        to: RefType,
    },
    AnyConvertExtern,
    ExternConvertAny,
    RefI31,
    I31GetS,
    I31GetU,
}

/// Bounded binary slice reader with checked arithmetic and strict LEB128 decoding.
pub struct Reader<'a> {
    bytes: &'a [u8],
    pos: usize,
    config: DecodeConfig,
}

impl<'a> Reader<'a> {
    pub const fn new(bytes: &'a [u8]) -> Self {
        Self::with_config(
            bytes,
            DecodeConfig {
                max_module_bytes: DEFAULT_MAX_MODULE_BYTES,
                max_vec_len: DEFAULT_MAX_VEC_LEN,
                max_func_locals: DEFAULT_MAX_FUNC_LOCALS,
                max_total_locals: DEFAULT_MAX_TOTAL_LOCALS,
                max_params: DEFAULT_MAX_PARAMS,
                max_results: DEFAULT_MAX_RESULTS,
                max_struct_fields: DEFAULT_MAX_STRUCT_FIELDS,
                max_br_table_targets: DEFAULT_MAX_BR_TABLE_TARGETS,
                max_memories: DEFAULT_MAX_MEMORIES,
                max_tables: DEFAULT_MAX_TABLES,
                max_tags: DEFAULT_MAX_TAGS,
                max_nesting: DEFAULT_MAX_NESTING,
            },
        )
    }

    pub const fn with_config(bytes: &'a [u8], config: DecodeConfig) -> Self {
        Self {
            bytes,
            pos: 0,
            config,
        }
    }

    #[inline]
    pub const fn pos(&self) -> usize {
        self.pos
    }

    #[inline]
    pub const fn remaining(&self) -> usize {
        self.bytes.len() - self.pos
    }

    #[inline]
    pub const fn is_empty(&self) -> bool {
        self.pos == self.bytes.len()
    }

    #[inline]
    pub fn read_u8(&mut self) -> Result<u8, DecodeError> {
        let b = *self.bytes.get(self.pos).ok_or(DecodeError::UnexpectedEof)?;
        self.pos += 1;
        Ok(b)
    }

    pub fn read_bytes(&mut self, len: usize) -> Result<&'a [u8], DecodeError> {
        let end = self
            .pos
            .checked_add(len)
            .ok_or(DecodeError::UnexpectedEof)?;
        let slice = self
            .bytes
            .get(self.pos..end)
            .ok_or(DecodeError::UnexpectedEof)?;
        self.pos = end;
        Ok(slice)
    }

    /// Reads an unsigned 32-bit LEB128 integer (max 5 bytes, unused terminal bits zero).
    pub fn read_u32(&mut self) -> Result<u32, DecodeError> {
        let mut result: u32 = 0;
        let mut shift: u32 = 0;
        for _ in 0..5 {
            let byte = self.read_u8()?;
            if shift == 28 && byte > 0x0f {
                return Err(DecodeError::InvalidLeb128("u32"));
            }
            result |= u32::from(byte & 0x7f) << shift;
            if (byte & 0x80) == 0 {
                return Ok(result);
            }
            shift += 7;
        }
        Err(DecodeError::InvalidLeb128("u32"))
    }

    /// Reads an unsigned 64-bit LEB128 integer (max 10 bytes, unused terminal bits zero).
    pub fn read_u64(&mut self) -> Result<u64, DecodeError> {
        let mut result: u64 = 0;
        let mut shift: u32 = 0;
        for _ in 0..10 {
            let byte = self.read_u8()?;
            if shift == 63 && byte > 0x01 {
                return Err(DecodeError::InvalidLeb128("u64"));
            }
            result |= u64::from(byte & 0x7f) << shift;
            if (byte & 0x80) == 0 {
                return Ok(result);
            }
            shift += 7;
        }
        Err(DecodeError::InvalidLeb128("u64"))
    }

    /// Reads a signed 32-bit LEB128 integer (max 5 bytes, sign-extension bits validated).
    pub fn read_s32(&mut self) -> Result<i32, DecodeError> {
        let mut result: u32 = 0;
        let mut shift: u32 = 0;
        for _ in 0..5 {
            let byte = self.read_u8()?;
            if shift == 28 {
                if (byte & 0x80) != 0 {
                    return Err(DecodeError::InvalidLeb128("s32"));
                }
                let sign = (byte & 0x08) != 0;
                let upper = byte & 0x70;
                if (!sign && upper != 0x00) || (sign && upper != 0x70) {
                    return Err(DecodeError::InvalidLeb128("s32"));
                }
            }
            result |= u32::from(byte & 0x7f) << shift;
            shift += 7;
            if (byte & 0x80) == 0 {
                if shift < 32 && (byte & 0x40) != 0 {
                    result |= !0u32 << shift;
                }
                return Ok(result as i32);
            }
        }
        Err(DecodeError::InvalidLeb128("s32"))
    }

    /// Reads a signed 33-bit LEB128 integer (max 5 bytes, used for `blocktype`).
    pub fn read_s33(&mut self) -> Result<i64, DecodeError> {
        let mut result: u64 = 0;
        let mut shift: u32 = 0;
        for _ in 0..5 {
            let byte = self.read_u8()?;
            if shift == 28 {
                if (byte & 0x80) != 0 {
                    return Err(DecodeError::InvalidLeb128("s33"));
                }
                let sign = (byte & 0x10) != 0;
                let upper = byte & 0x60;
                if (!sign && upper != 0x00) || (sign && upper != 0x60) {
                    return Err(DecodeError::InvalidLeb128("s33"));
                }
            }
            result |= u64::from(byte & 0x7f) << shift;
            shift += 7;
            if (byte & 0x80) == 0 {
                if shift < 64 && (byte & 0x40) != 0 {
                    result |= !0u64 << shift;
                }
                return Ok(result as i64);
            }
        }
        Err(DecodeError::InvalidLeb128("s33"))
    }

    /// Reads a signed 64-bit LEB128 integer (max 10 bytes, sign-extension bits validated).
    pub fn read_s64(&mut self) -> Result<i64, DecodeError> {
        let mut result: u64 = 0;
        let mut shift: u32 = 0;
        for _ in 0..10 {
            let byte = self.read_u8()?;
            if shift == 63 {
                if (byte & 0x80) != 0 {
                    return Err(DecodeError::InvalidLeb128("s64"));
                }
                if byte != 0x00 && byte != 0x7f {
                    return Err(DecodeError::InvalidLeb128("s64"));
                }
            }
            result |= u64::from(byte & 0x7f) << shift;
            shift += 7;
            if (byte & 0x80) == 0 {
                if shift < 64 && (byte & 0x40) != 0 {
                    result |= !0u64 << shift;
                }
                return Ok(result as i64);
            }
        }
        Err(DecodeError::InvalidLeb128("s64"))
    }

    pub fn read_f32(&mut self) -> Result<f32, DecodeError> {
        let b = self.read_bytes(4)?;
        Ok(f32::from_le_bytes([b[0], b[1], b[2], b[3]]))
    }

    pub fn read_f64(&mut self) -> Result<f64, DecodeError> {
        let b = self.read_bytes(8)?;
        Ok(f64::from_le_bytes([
            b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7],
        ]))
    }

    pub fn read_name(&mut self) -> Result<String, DecodeError> {
        let len = self.read_vec_len()?;
        let bytes = self.read_bytes(len)?;
        std::str::from_utf8(bytes)
            .map(str::to_owned)
            .map_err(|_| DecodeError::InvalidUtf8)
    }

    fn read_vec_len(&mut self) -> Result<usize, DecodeError> {
        let len = self.read_u32()? as usize;
        if len > self.config.max_vec_len {
            return Err(DecodeError::LimitExceeded("vector length"));
        }
        Ok(len)
    }

    fn read_vec_bounded<T>(
        &mut self,
        limit: usize,
        limit_name: &'static str,
        mut f: impl FnMut(&mut Self) -> Result<T, DecodeError>,
    ) -> Result<Vec<T>, DecodeError> {
        let len = self.read_vec_len()?;
        if len > limit {
            return Err(DecodeError::LimitExceeded(limit_name));
        }
        let mut out = Vec::with_capacity(len.min(self.remaining()));
        for _ in 0..len {
            out.push(f(self)?);
        }
        Ok(out)
    }

    fn read_vec<T>(
        &mut self,
        mut f: impl FnMut(&mut Self) -> Result<T, DecodeError>,
    ) -> Result<Vec<T>, DecodeError> {
        let len = self.read_vec_len()?;
        // Avoid over-allocating before verifying remaining bytes.
        let mut out = Vec::with_capacity(len.min(self.remaining()));
        for _ in 0..len {
            out.push(f(self)?);
        }
        Ok(out)
    }

    fn read_val_type(&mut self) -> Result<ValType, DecodeError> {
        let b = self.read_u8()?;
        match b {
            0x7f => Ok(ValType::I32),
            0x7e => Ok(ValType::I64),
            0x7d => Ok(ValType::F32),
            0x7c => Ok(ValType::F64),
            0x7b => Ok(ValType::V128),
            0x63 => Ok(ValType::Ref(RefType::nullable(self.read_heap_type()?))),
            0x64 => Ok(ValType::Ref(RefType::non_null(self.read_heap_type()?))),
            0x69..=0x74 => Ok(ValType::Ref(RefType::nullable(decode_abs_heap_type(b)?))),
            0x68 | 0x75 => Err(DecodeError::UnsupportedFeature("stack switching")),
            _ => Err(DecodeError::InvalidValType(b)),
        }
    }

    fn read_ref_type(&mut self) -> Result<RefType, DecodeError> {
        let b = self.read_u8()?;
        match b {
            0x63 => Ok(RefType::nullable(self.read_heap_type()?)),
            0x64 => Ok(RefType::non_null(self.read_heap_type()?)),
            0x69..=0x74 => Ok(RefType::nullable(decode_abs_heap_type(b)?)),
            0x68 | 0x75 => Err(DecodeError::UnsupportedFeature("stack switching")),
            _ => Err(DecodeError::InvalidRefType(b)),
        }
    }

    fn read_heap_type(&mut self) -> Result<HeapType, DecodeError> {
        let first = *self.bytes.get(self.pos).ok_or(DecodeError::UnexpectedEof)?;
        if (first & 0x80) == 0 && (first & 0x40) != 0 {
            self.pos += 1;
            return decode_abs_heap_type(first);
        }
        let raw = self.read_s33()?;
        if raw >= 0 {
            let idx = u32::try_from(raw).map_err(|_| DecodeError::InvalidRefType(first))?;
            return Ok(HeapType::Concrete(idx));
        }
        Err(DecodeError::InvalidRefType(first))
    }

    fn read_storage_type(&mut self) -> Result<StorageType, DecodeError> {
        let peek = *self.bytes.get(self.pos).ok_or(DecodeError::UnexpectedEof)?;
        match peek {
            0x78 => {
                self.pos += 1;
                Ok(StorageType::Packed(PackedType::I8))
            }
            0x77 => {
                self.pos += 1;
                Ok(StorageType::Packed(PackedType::I16))
            }
            _ => Ok(StorageType::Val(self.read_val_type()?)),
        }
    }

    fn read_field_type(&mut self) -> Result<FieldType, DecodeError> {
        let storage = self.read_storage_type()?;
        let mutable = match self.read_u8()? {
            0x00 => false,
            0x01 => true,
            b => return Err(DecodeError::InvalidMutability(b)),
        };
        Ok(FieldType { storage, mutable })
    }

    fn read_composite_type(&mut self) -> Result<CompositeType, DecodeError> {
        let max_params = self.config.max_params;
        let max_results = self.config.max_results;
        match self.read_u8()? {
            0x60 => {
                let params =
                    self.read_vec_bounded(max_params, "function params", Self::read_val_type)?;
                let results =
                    self.read_vec_bounded(max_results, "function results", Self::read_val_type)?;
                Ok(CompositeType::Func(FuncType { params, results }))
            }
            0x5f => {
                let max_fields = self.config.max_struct_fields;
                let fields =
                    self.read_vec_bounded(max_fields, "struct fields", Self::read_field_type)?;
                Ok(CompositeType::Struct(StructType { fields }))
            }
            0x5e => {
                let element = self.read_field_type()?;
                Ok(CompositeType::Array(ArrayType { element }))
            }
            b => Err(DecodeError::InvalidValType(b)),
        }
    }

    fn read_sub_type(&mut self) -> Result<SubType, DecodeError> {
        let peek = *self.bytes.get(self.pos).ok_or(DecodeError::UnexpectedEof)?;
        match peek {
            0x50 => {
                self.pos += 1;
                let supers = self.read_vec_bounded(1, "sub type supertypes", Self::read_u32)?;
                let composite = self.read_composite_type()?;
                Ok(SubType {
                    is_final: false,
                    supers,
                    composite,
                })
            }
            0x4f => {
                self.pos += 1;
                let supers = self.read_vec_bounded(1, "sub type supertypes", Self::read_u32)?;
                let composite = self.read_composite_type()?;
                Ok(SubType {
                    is_final: true,
                    supers,
                    composite,
                })
            }
            _ => {
                let composite = self.read_composite_type()?;
                Ok(SubType {
                    is_final: true,
                    supers: Vec::new(),
                    composite,
                })
            }
        }
    }

    fn read_block_type(&mut self) -> Result<BlockType, DecodeError> {
        let first = *self.bytes.get(self.pos).ok_or(DecodeError::UnexpectedEof)?;
        if first == 0x40 {
            self.pos += 1;
            return Ok(BlockType::Empty);
        }
        if (first & 0x80) == 0 && (first & 0x40) != 0 {
            // Single-byte negative s33 or `0x63`/`0x64` concrete ref type: must be a value type.
            return Ok(BlockType::Val(self.read_val_type()?));
        }
        let raw = self.read_s33()?;
        if raw < 0 {
            return Err(DecodeError::InvalidBlockType(raw));
        }
        let idx = u32::try_from(raw).map_err(|_| DecodeError::InvalidBlockType(raw))?;
        Ok(BlockType::TypeIdx(idx))
    }

    fn read_limits_inner(&mut self, allow_shared: bool) -> Result<Limits, DecodeError> {
        let flags = self.read_u8()?;
        let (has_max, is_64) = match flags {
            0x00 => (false, false),
            0x01 => (true, false),
            0x04 => (false, true),
            0x05 => (true, true),
            0x03 | 0x07 if allow_shared => {
                return Err(DecodeError::UnsupportedFeature("threads / shared memory"));
            }
            _ => return Err(DecodeError::InvalidLimitsFlags(flags)),
        };
        let (min, max) = if is_64 {
            let min = self.read_u64()?;
            let max = if has_max {
                Some(self.read_u64()?)
            } else {
                None
            };
            (min, max)
        } else {
            let min = u64::from(self.read_u32()?);
            let max = if has_max {
                Some(u64::from(self.read_u32()?))
            } else {
                None
            };
            (min, max)
        };
        Ok(Limits { is_64, min, max })
    }

    fn read_table_type(&mut self) -> Result<TableType, DecodeError> {
        let elem_type = self.read_ref_type()?;
        let limits = self.read_limits_inner(false)?;
        Ok(TableType { elem_type, limits })
    }

    fn read_table_def(&mut self) -> Result<TableDef, DecodeError> {
        // Core 3.0 allows `0x40 0x00 <tabletype> <expr>` for tables with an explicit initializer.
        let peek = *self.bytes.get(self.pos).ok_or(DecodeError::UnexpectedEof)?;
        if peek == 0x40 {
            self.pos += 1;
            let reserved = self.read_u8()?;
            if reserved != 0x00 {
                return Err(DecodeError::InvalidReservedByte(reserved));
            }
            let ty = self.read_table_type()?;
            let init = self.read_expr()?;
            Ok(TableDef {
                ty,
                init: Some(init),
            })
        } else {
            let ty = self.read_table_type()?;
            Ok(TableDef { ty, init: None })
        }
    }

    fn read_mem_type(&mut self) -> Result<MemType, DecodeError> {
        let limits = self.read_limits_inner(true)?;
        Ok(MemType { limits })
    }

    fn read_global_type(&mut self) -> Result<GlobalType, DecodeError> {
        let val_type = self.read_val_type()?;
        let mutability = match self.read_u8()? {
            0x00 => false,
            0x01 => true,
            b => return Err(DecodeError::InvalidMutability(b)),
        };
        Ok(GlobalType {
            val_type,
            mutable: mutability,
        })
    }

    fn read_tag_type(&mut self) -> Result<TagType, DecodeError> {
        let attr = self.read_u8()?;
        if attr != 0x00 {
            return Err(DecodeError::InvalidReservedByte(attr));
        }
        let type_idx = self.read_u32()?;
        Ok(TagType { type_idx })
    }

    fn read_catch_clause(&mut self) -> Result<CatchClause, DecodeError> {
        match self.read_u8()? {
            0x00 => {
                let tag_idx = self.read_u32()?;
                let label_idx = self.read_u32()?;
                Ok(CatchClause::Catch { tag_idx, label_idx })
            }
            0x01 => {
                let tag_idx = self.read_u32()?;
                let label_idx = self.read_u32()?;
                Ok(CatchClause::CatchRef { tag_idx, label_idx })
            }
            0x02 => {
                let label_idx = self.read_u32()?;
                Ok(CatchClause::CatchAll { label_idx })
            }
            0x03 => {
                let label_idx = self.read_u32()?;
                Ok(CatchClause::CatchAllRef { label_idx })
            }
            b => Err(DecodeError::InvalidOpcode(b)),
        }
    }

    fn read_memarg(&mut self) -> Result<MemArg, DecodeError> {
        let raw_align = self.read_u32()?;
        // Core 3.0 grammar: alignment flags must be < 128; bit 6 indicates an explicit memidx.
        if raw_align >= 128 {
            return Err(DecodeError::InvalidMemArgAlign(raw_align));
        }
        let (align, mem_idx) = if (raw_align & 0x40) != 0 {
            (raw_align & 0x3f, self.read_u32()?)
        } else {
            (raw_align, 0)
        };
        let offset = self.read_u64()?;
        Ok(MemArg {
            align,
            offset,
            mem_idx,
        })
    }

    fn read_expr(&mut self) -> Result<Vec<Instr>, DecodeError> {
        let mut instrs = Vec::new();
        let mut depth: usize = 1;
        while depth > 0 {
            if self.is_empty() {
                return Err(DecodeError::MissingEndOpcode);
            }
            let instr = self.read_instr()?;
            match instr {
                Instr::Block(_) | Instr::Loop(_) | Instr::If(_) | Instr::TryTable { .. } => {
                    depth = depth
                        .checked_add(1)
                        .ok_or(DecodeError::LimitExceeded("control nesting depth"))?;
                    if depth > self.config.max_nesting {
                        return Err(DecodeError::LimitExceeded("control nesting depth"));
                    }
                }
                Instr::End => {
                    depth -= 1;
                }
                _ => {}
            }
            instrs.push(instr);
        }
        Ok(instrs)
    }

    fn read_instr(&mut self) -> Result<Instr, DecodeError> {
        let op = self.read_u8()?;
        let instr = match op {
            0x00 => Instr::Unreachable,
            0x01 => Instr::Nop,
            0x02 => Instr::Block(self.read_block_type()?),
            0x03 => Instr::Loop(self.read_block_type()?),
            0x04 => Instr::If(self.read_block_type()?),
            0x05 => Instr::Else,
            0x08 => Instr::Throw(self.read_u32()?),
            0x0a => Instr::ThrowRef,
            0x1f => {
                let block_type = self.read_block_type()?;
                let catches = self.read_vec(Self::read_catch_clause)?;
                Instr::TryTable {
                    block_type,
                    catches,
                }
            }
            0x0b => Instr::End,
            0x0c => Instr::Br(self.read_u32()?),
            0x0d => Instr::BrIf(self.read_u32()?),
            0x0e => {
                let targets = self.read_vec_bounded(
                    self.config.max_br_table_targets,
                    "br_table targets",
                    Self::read_u32,
                )?;
                let default = self.read_u32()?;
                Instr::BrTable { targets, default }
            }
            0x0f => Instr::Return,
            0x10 => Instr::Call(self.read_u32()?),
            0x11 => {
                let type_idx = self.read_u32()?;
                let table_idx = self.read_u32()?;
                Instr::CallIndirect {
                    type_idx,
                    table_idx,
                }
            }
            0x12 => Instr::ReturnCall(self.read_u32()?),
            0x13 => {
                let type_idx = self.read_u32()?;
                let table_idx = self.read_u32()?;
                Instr::ReturnCallIndirect {
                    type_idx,
                    table_idx,
                }
            }
            0x14 => Instr::CallRef(self.read_u32()?),
            0x15 => Instr::ReturnCallRef(self.read_u32()?),
            0x1a => Instr::Drop,
            0x1b => Instr::Select(None),
            0x1c => {
                let types = self.read_vec(Self::read_val_type)?;
                if types.len() != 1 {
                    return Err(DecodeError::InvalidOpcode(op));
                }
                Instr::Select(Some(types[0]))
            }
            0x20 => Instr::LocalGet(self.read_u32()?),
            0x21 => Instr::LocalSet(self.read_u32()?),
            0x22 => Instr::LocalTee(self.read_u32()?),
            0x23 => Instr::GlobalGet(self.read_u32()?),
            0x24 => Instr::GlobalSet(self.read_u32()?),
            0x25 => Instr::TableGet(self.read_u32()?),
            0x26 => Instr::TableSet(self.read_u32()?),

            0x28 => Instr::I32Load(self.read_memarg()?),
            0x29 => Instr::I64Load(self.read_memarg()?),
            0x2a => Instr::F32Load(self.read_memarg()?),
            0x2b => Instr::F64Load(self.read_memarg()?),
            0x2c => Instr::I32Load8S(self.read_memarg()?),
            0x2d => Instr::I32Load8U(self.read_memarg()?),
            0x2e => Instr::I32Load16S(self.read_memarg()?),
            0x2f => Instr::I32Load16U(self.read_memarg()?),
            0x30 => Instr::I64Load8S(self.read_memarg()?),
            0x31 => Instr::I64Load8U(self.read_memarg()?),
            0x32 => Instr::I64Load16S(self.read_memarg()?),
            0x33 => Instr::I64Load16U(self.read_memarg()?),
            0x34 => Instr::I64Load32S(self.read_memarg()?),
            0x35 => Instr::I64Load32U(self.read_memarg()?),
            0x36 => Instr::I32Store(self.read_memarg()?),
            0x37 => Instr::I64Store(self.read_memarg()?),
            0x38 => Instr::F32Store(self.read_memarg()?),
            0x39 => Instr::F64Store(self.read_memarg()?),
            0x3a => Instr::I32Store8(self.read_memarg()?),
            0x3b => Instr::I32Store16(self.read_memarg()?),
            0x3c => Instr::I64Store8(self.read_memarg()?),
            0x3d => Instr::I64Store16(self.read_memarg()?),
            0x3e => Instr::I64Store32(self.read_memarg()?),
            0x3f => Instr::MemorySize(self.read_u32()?),
            0x40 => Instr::MemoryGrow(self.read_u32()?),

            0x41 => Instr::I32Const(self.read_s32()?),
            0x42 => Instr::I64Const(self.read_s64()?),
            0x43 => Instr::F32Const(self.read_f32()?),
            0x44 => Instr::F64Const(self.read_f64()?),

            0x45 => Instr::I32Eqz,
            0x46 => Instr::I32Eq,
            0x47 => Instr::I32Ne,
            0x48 => Instr::I32LtS,
            0x49 => Instr::I32LtU,
            0x4a => Instr::I32GtS,
            0x4b => Instr::I32GtU,
            0x4c => Instr::I32LeS,
            0x4d => Instr::I32LeU,
            0x4e => Instr::I32GeS,
            0x4f => Instr::I32GeU,

            0x50 => Instr::I64Eqz,
            0x51 => Instr::I64Eq,
            0x52 => Instr::I64Ne,
            0x53 => Instr::I64LtS,
            0x54 => Instr::I64LtU,
            0x55 => Instr::I64GtS,
            0x56 => Instr::I64GtU,
            0x57 => Instr::I64LeS,
            0x58 => Instr::I64LeU,
            0x59 => Instr::I64GeS,
            0x5a => Instr::I64GeU,

            0x5b => Instr::F32Eq,
            0x5c => Instr::F32Ne,
            0x5d => Instr::F32Lt,
            0x5e => Instr::F32Gt,
            0x5f => Instr::F32Le,
            0x60 => Instr::F32Ge,

            0x61 => Instr::F64Eq,
            0x62 => Instr::F64Ne,
            0x63 => Instr::F64Lt,
            0x64 => Instr::F64Gt,
            0x65 => Instr::F64Le,
            0x66 => Instr::F64Ge,

            0x67 => Instr::I32Clz,
            0x68 => Instr::I32Ctz,
            0x69 => Instr::I32Popcnt,
            0x6a => Instr::I32Add,
            0x6b => Instr::I32Sub,
            0x6c => Instr::I32Mul,
            0x6d => Instr::I32DivS,
            0x6e => Instr::I32DivU,
            0x6f => Instr::I32RemS,
            0x70 => Instr::I32RemU,
            0x71 => Instr::I32And,
            0x72 => Instr::I32Or,
            0x73 => Instr::I32Xor,
            0x74 => Instr::I32Shl,
            0x75 => Instr::I32ShrS,
            0x76 => Instr::I32ShrU,
            0x77 => Instr::I32Rotl,
            0x78 => Instr::I32Rotr,

            0x79 => Instr::I64Clz,
            0x7a => Instr::I64Ctz,
            0x7b => Instr::I64Popcnt,
            0x7c => Instr::I64Add,
            0x7d => Instr::I64Sub,
            0x7e => Instr::I64Mul,
            0x7f => Instr::I64DivS,
            0x80 => Instr::I64DivU,
            0x81 => Instr::I64RemS,
            0x82 => Instr::I64RemU,
            0x83 => Instr::I64And,
            0x84 => Instr::I64Or,
            0x85 => Instr::I64Xor,
            0x86 => Instr::I64Shl,
            0x87 => Instr::I64ShrS,
            0x88 => Instr::I64ShrU,
            0x89 => Instr::I64Rotl,
            0x8a => Instr::I64Rotr,

            0x8b => Instr::F32Abs,
            0x8c => Instr::F32Neg,
            0x8d => Instr::F32Ceil,
            0x8e => Instr::F32Floor,
            0x8f => Instr::F32Trunc,
            0x90 => Instr::F32Nearest,
            0x91 => Instr::F32Sqrt,
            0x92 => Instr::F32Add,
            0x93 => Instr::F32Sub,
            0x94 => Instr::F32Mul,
            0x95 => Instr::F32Div,
            0x96 => Instr::F32Min,
            0x97 => Instr::F32Max,
            0x98 => Instr::F32Copysign,

            0x99 => Instr::F64Abs,
            0x9a => Instr::F64Neg,
            0x9b => Instr::F64Ceil,
            0x9c => Instr::F64Floor,
            0x9d => Instr::F64Trunc,
            0x9e => Instr::F64Nearest,
            0x9f => Instr::F64Sqrt,
            0xa0 => Instr::F64Add,
            0xa1 => Instr::F64Sub,
            0xa2 => Instr::F64Mul,
            0xa3 => Instr::F64Div,
            0xa4 => Instr::F64Min,
            0xa5 => Instr::F64Max,
            0xa6 => Instr::F64Copysign,

            0xa7 => Instr::I32WrapI64,
            0xa8 => Instr::I32TruncF32S,
            0xa9 => Instr::I32TruncF32U,
            0xaa => Instr::I32TruncF64S,
            0xab => Instr::I32TruncF64U,
            0xac => Instr::I64ExtendI32S,
            0xad => Instr::I64ExtendI32U,
            0xae => Instr::I64TruncF32S,
            0xaf => Instr::I64TruncF32U,
            0xb0 => Instr::I64TruncF64S,
            0xb1 => Instr::I64TruncF64U,
            0xb2 => Instr::F32ConvertI32S,
            0xb3 => Instr::F32ConvertI32U,
            0xb4 => Instr::F32ConvertI64S,
            0xb5 => Instr::F32ConvertI64U,
            0xb6 => Instr::F32DemoteF64,
            0xb7 => Instr::F64ConvertI32S,
            0xb8 => Instr::F64ConvertI32U,
            0xb9 => Instr::F64ConvertI64S,
            0xba => Instr::F64ConvertI64U,
            0xbb => Instr::F64PromoteF32,
            0xbc => Instr::I32ReinterpretF32,
            0xbd => Instr::I64ReinterpretF64,
            0xbe => Instr::F32ReinterpretI32,
            0xbf => Instr::F64ReinterpretI64,

            0xc0 => Instr::I32Extend8S,
            0xc1 => Instr::I32Extend16S,
            0xc2 => Instr::I64Extend8S,
            0xc3 => Instr::I64Extend16S,
            0xc4 => Instr::I64Extend32S,

            0xd0 => Instr::RefNull(self.read_heap_type()?),
            0xd1 => Instr::RefIsNull,
            0xd2 => Instr::RefFunc(self.read_u32()?),
            0xd3 => Instr::RefEq,
            0xd4 => Instr::RefAsNonNull,
            0xd5 => Instr::BrOnNull(self.read_u32()?),
            0xd6 => Instr::BrOnNonNull(self.read_u32()?),

            0xfb => Instr::Gc(self.read_fb_instr()?),
            0xfc => self.read_fc_instr()?,
            0xfd => Instr::Simd(self.read_fd_instr()?),
            0xfe => return Err(DecodeError::UnsupportedFeature("threads (0xFE prefix)")),

            _ => return Err(DecodeError::InvalidOpcode(op)),
        };
        Ok(instr)
    }

    fn read_fb_instr(&mut self) -> Result<GcInstr, DecodeError> {
        let sub = self.read_u32()?;
        let instr = match sub {
            0x00 => GcInstr::StructNew(self.read_u32()?),
            0x01 => GcInstr::StructNewDefault(self.read_u32()?),
            0x02 => GcInstr::StructGet {
                type_idx: self.read_u32()?,
                field_idx: self.read_u32()?,
            },
            0x03 => GcInstr::StructGetS {
                type_idx: self.read_u32()?,
                field_idx: self.read_u32()?,
            },
            0x04 => GcInstr::StructGetU {
                type_idx: self.read_u32()?,
                field_idx: self.read_u32()?,
            },
            0x05 => GcInstr::StructSet {
                type_idx: self.read_u32()?,
                field_idx: self.read_u32()?,
            },
            0x06 => GcInstr::ArrayNew(self.read_u32()?),
            0x07 => GcInstr::ArrayNewDefault(self.read_u32()?),
            0x08 => GcInstr::ArrayNewFixed {
                type_idx: self.read_u32()?,
                len: self.read_u32()?,
            },
            0x09 => GcInstr::ArrayNewData {
                type_idx: self.read_u32()?,
                data_idx: self.read_u32()?,
            },
            0x0a => GcInstr::ArrayNewElem {
                type_idx: self.read_u32()?,
                elem_idx: self.read_u32()?,
            },
            0x0b => GcInstr::ArrayGet(self.read_u32()?),
            0x0c => GcInstr::ArrayGetS(self.read_u32()?),
            0x0d => GcInstr::ArrayGetU(self.read_u32()?),
            0x0e => GcInstr::ArraySet(self.read_u32()?),
            0x0f => GcInstr::ArrayLen,
            0x10 => GcInstr::ArrayFill(self.read_u32()?),
            0x11 => GcInstr::ArrayCopy {
                dst_type_idx: self.read_u32()?,
                src_type_idx: self.read_u32()?,
            },
            0x12 => GcInstr::ArrayInitData {
                type_idx: self.read_u32()?,
                data_idx: self.read_u32()?,
            },
            0x13 => GcInstr::ArrayInitElem {
                type_idx: self.read_u32()?,
                elem_idx: self.read_u32()?,
            },
            0x14 => GcInstr::RefTest(RefType::non_null(self.read_heap_type()?)),
            0x15 => GcInstr::RefTest(RefType::nullable(self.read_heap_type()?)),
            0x16 => GcInstr::RefCast(RefType::non_null(self.read_heap_type()?)),
            0x17 => GcInstr::RefCast(RefType::nullable(self.read_heap_type()?)),
            0x18 | 0x19 => {
                let flags = self.read_u8()?;
                if (flags & !0x03) != 0 {
                    return Err(DecodeError::InvalidReservedByte(flags));
                }
                let label_idx = self.read_u32()?;
                let from_ht = self.read_heap_type()?;
                let to_ht = self.read_heap_type()?;
                let from = RefType::new((flags & 0x01) != 0, from_ht);
                let to = RefType::new((flags & 0x02) != 0, to_ht);
                if sub == 0x18 {
                    GcInstr::BrOnCast {
                        label_idx,
                        from,
                        to,
                    }
                } else {
                    GcInstr::BrOnCastFail {
                        label_idx,
                        from,
                        to,
                    }
                }
            }
            0x1a => GcInstr::AnyConvertExtern,
            0x1b => GcInstr::ExternConvertAny,
            0x1c => GcInstr::RefI31,
            0x1d => GcInstr::I31GetS,
            0x1e => GcInstr::I31GetU,
            _ => return Err(DecodeError::InvalidPrefixOpcode(0xfb, sub)),
        };
        Ok(instr)
    }

    fn read_fc_instr(&mut self) -> Result<Instr, DecodeError> {
        let sub = self.read_u32()?;
        let instr = match sub {
            0x00 => Instr::I32TruncSatF32S,
            0x01 => Instr::I32TruncSatF32U,
            0x02 => Instr::I32TruncSatF64S,
            0x03 => Instr::I32TruncSatF64U,
            0x04 => Instr::I64TruncSatF32S,
            0x05 => Instr::I64TruncSatF32U,
            0x06 => Instr::I64TruncSatF64S,
            0x07 => Instr::I64TruncSatF64U,
            0x08 => {
                let data_idx = self.read_u32()?;
                let mem_idx = self.read_u32()?;
                Instr::MemoryInit { data_idx, mem_idx }
            }
            0x09 => Instr::DataDrop(self.read_u32()?),
            0x0a => {
                let dst = self.read_u32()?;
                let src = self.read_u32()?;
                Instr::MemoryCopy { dst, src }
            }
            0x0b => Instr::MemoryFill(self.read_u32()?),
            0x0c => {
                let elem_idx = self.read_u32()?;
                let table_idx = self.read_u32()?;
                Instr::TableInit {
                    elem_idx,
                    table_idx,
                }
            }
            0x0d => Instr::ElemDrop(self.read_u32()?),
            0x0e => {
                let dst = self.read_u32()?;
                let src = self.read_u32()?;
                Instr::TableCopy { dst, src }
            }
            0x0f => Instr::TableGrow(self.read_u32()?),
            0x10 => Instr::TableSize(self.read_u32()?),
            0x11 => Instr::TableFill(self.read_u32()?),
            _ => return Err(DecodeError::InvalidPrefixOpcode(0xfc, sub)),
        };
        Ok(instr)
    }

    fn read_fd_instr(&mut self) -> Result<SimdInstr, DecodeError> {
        let sub = self.read_u32()?;
        let instr = match sub {
            0x00 => SimdInstr::V128Load(self.read_memarg()?),
            0x01 => SimdInstr::V128Load8x8S(self.read_memarg()?),
            0x02 => SimdInstr::V128Load8x8U(self.read_memarg()?),
            0x03 => SimdInstr::V128Load16x4S(self.read_memarg()?),
            0x04 => SimdInstr::V128Load16x4U(self.read_memarg()?),
            0x05 => SimdInstr::V128Load32x2S(self.read_memarg()?),
            0x06 => SimdInstr::V128Load32x2U(self.read_memarg()?),
            0x07 => SimdInstr::V128Load8Splat(self.read_memarg()?),
            0x08 => SimdInstr::V128Load16Splat(self.read_memarg()?),
            0x09 => SimdInstr::V128Load32Splat(self.read_memarg()?),
            0x0a => SimdInstr::V128Load64Splat(self.read_memarg()?),
            0x0b => SimdInstr::V128Store(self.read_memarg()?),
            0x0c => {
                let b = self.read_bytes(16)?;
                let arr: [u8; 16] = b.try_into().expect("16 bytes");
                SimdInstr::V128Const(u128::from_le_bytes(arr))
            }
            0x0d => {
                let b = self.read_bytes(16)?;
                let arr: [u8; 16] = b.try_into().expect("16 bytes");
                SimdInstr::I8x16Shuffle(arr)
            }
            0x0e => SimdInstr::I8x16Swizzle,
            0x0f => SimdInstr::I8x16Splat,
            0x10 => SimdInstr::I16x8Splat,
            0x11 => SimdInstr::I32x4Splat,
            0x12 => SimdInstr::I64x2Splat,
            0x13 => SimdInstr::F32x4Splat,
            0x14 => SimdInstr::F64x2Splat,
            0x15 => SimdInstr::I8x16ExtractLaneS(self.read_u8()?),
            0x16 => SimdInstr::I8x16ExtractLaneU(self.read_u8()?),
            0x17 => SimdInstr::I8x16ReplaceLane(self.read_u8()?),
            0x18 => SimdInstr::I16x8ExtractLaneS(self.read_u8()?),
            0x19 => SimdInstr::I16x8ExtractLaneU(self.read_u8()?),
            0x1a => SimdInstr::I16x8ReplaceLane(self.read_u8()?),
            0x1b => SimdInstr::I32x4ExtractLane(self.read_u8()?),
            0x1c => SimdInstr::I32x4ReplaceLane(self.read_u8()?),
            0x1d => SimdInstr::I64x2ExtractLane(self.read_u8()?),
            0x1e => SimdInstr::I64x2ReplaceLane(self.read_u8()?),
            0x1f => SimdInstr::F32x4ExtractLane(self.read_u8()?),
            0x20 => SimdInstr::F32x4ReplaceLane(self.read_u8()?),
            0x21 => SimdInstr::F64x2ExtractLane(self.read_u8()?),
            0x22 => SimdInstr::F64x2ReplaceLane(self.read_u8()?),
            0x23 => SimdInstr::I8x16Eq,
            0x24 => SimdInstr::I8x16Ne,
            0x25 => SimdInstr::I8x16LtS,
            0x26 => SimdInstr::I8x16LtU,
            0x27 => SimdInstr::I8x16GtS,
            0x28 => SimdInstr::I8x16GtU,
            0x29 => SimdInstr::I8x16LeS,
            0x2a => SimdInstr::I8x16LeU,
            0x2b => SimdInstr::I8x16GeS,
            0x2c => SimdInstr::I8x16GeU,
            0x2d => SimdInstr::I16x8Eq,
            0x2e => SimdInstr::I16x8Ne,
            0x2f => SimdInstr::I16x8LtS,
            0x30 => SimdInstr::I16x8LtU,
            0x31 => SimdInstr::I16x8GtS,
            0x32 => SimdInstr::I16x8GtU,
            0x33 => SimdInstr::I16x8LeS,
            0x34 => SimdInstr::I16x8LeU,
            0x35 => SimdInstr::I16x8GeS,
            0x36 => SimdInstr::I16x8GeU,
            0x37 => SimdInstr::I32x4Eq,
            0x38 => SimdInstr::I32x4Ne,
            0x39 => SimdInstr::I32x4LtS,
            0x3a => SimdInstr::I32x4LtU,
            0x3b => SimdInstr::I32x4GtS,
            0x3c => SimdInstr::I32x4GtU,
            0x3d => SimdInstr::I32x4LeS,
            0x3e => SimdInstr::I32x4LeU,
            0x3f => SimdInstr::I32x4GeS,
            0x40 => SimdInstr::I32x4GeU,
            0x41 => SimdInstr::F32x4Eq,
            0x42 => SimdInstr::F32x4Ne,
            0x43 => SimdInstr::F32x4Lt,
            0x44 => SimdInstr::F32x4Gt,
            0x45 => SimdInstr::F32x4Le,
            0x46 => SimdInstr::F32x4Ge,
            0x47 => SimdInstr::F64x2Eq,
            0x48 => SimdInstr::F64x2Ne,
            0x49 => SimdInstr::F64x2Lt,
            0x4a => SimdInstr::F64x2Gt,
            0x4b => SimdInstr::F64x2Le,
            0x4c => SimdInstr::F64x2Ge,
            0x4d => SimdInstr::V128Not,
            0x4e => SimdInstr::V128And,
            0x4f => SimdInstr::V128AndNot,
            0x50 => SimdInstr::V128Or,
            0x51 => SimdInstr::V128Xor,
            0x52 => SimdInstr::V128Bitselect,
            0x53 => SimdInstr::V128AnyTrue,
            0x54 => SimdInstr::V128Load8Lane {
                memarg: self.read_memarg()?,
                lane: self.read_u8()?,
            },
            0x55 => SimdInstr::V128Load16Lane {
                memarg: self.read_memarg()?,
                lane: self.read_u8()?,
            },
            0x56 => SimdInstr::V128Load32Lane {
                memarg: self.read_memarg()?,
                lane: self.read_u8()?,
            },
            0x57 => SimdInstr::V128Load64Lane {
                memarg: self.read_memarg()?,
                lane: self.read_u8()?,
            },
            0x58 => SimdInstr::V128Store8Lane {
                memarg: self.read_memarg()?,
                lane: self.read_u8()?,
            },
            0x59 => SimdInstr::V128Store16Lane {
                memarg: self.read_memarg()?,
                lane: self.read_u8()?,
            },
            0x5a => SimdInstr::V128Store32Lane {
                memarg: self.read_memarg()?,
                lane: self.read_u8()?,
            },
            0x5b => SimdInstr::V128Store64Lane {
                memarg: self.read_memarg()?,
                lane: self.read_u8()?,
            },
            0x5c => SimdInstr::V128Load32Zero(self.read_memarg()?),
            0x5d => SimdInstr::V128Load64Zero(self.read_memarg()?),
            0x5e => SimdInstr::F32x4DemoteF64x2Zero,
            0x5f => SimdInstr::F64x2PromoteLowF32x4,
            0x60 => SimdInstr::I8x16Abs,
            0x61 => SimdInstr::I8x16Neg,
            0x62 => SimdInstr::I8x16Popcnt,
            0x63 => SimdInstr::I8x16AllTrue,
            0x64 => SimdInstr::I8x16Bitmask,
            0x65 => SimdInstr::I8x16NarrowI16x8S,
            0x66 => SimdInstr::I8x16NarrowI16x8U,
            0x67 => SimdInstr::F32x4Ceil,
            0x68 => SimdInstr::F32x4Floor,
            0x69 => SimdInstr::F32x4Trunc,
            0x6a => SimdInstr::F32x4Nearest,
            0x6b => SimdInstr::I8x16Shl,
            0x6c => SimdInstr::I8x16ShrS,
            0x6d => SimdInstr::I8x16ShrU,
            0x6e => SimdInstr::I8x16Add,
            0x6f => SimdInstr::I8x16AddSatS,
            0x70 => SimdInstr::I8x16AddSatU,
            0x71 => SimdInstr::I8x16Sub,
            0x72 => SimdInstr::I8x16SubSatS,
            0x73 => SimdInstr::I8x16SubSatU,
            0x74 => SimdInstr::F64x2Ceil,
            0x75 => SimdInstr::F64x2Floor,
            0x76 => SimdInstr::I8x16MinS,
            0x77 => SimdInstr::I8x16MinU,
            0x78 => SimdInstr::I8x16MaxS,
            0x79 => SimdInstr::I8x16MaxU,
            0x7a => SimdInstr::F64x2Trunc,
            0x7b => SimdInstr::I8x16AvgrU,
            0x7c => SimdInstr::I16x8ExtAddPairwiseI8x16S,
            0x7d => SimdInstr::I16x8ExtAddPairwiseI8x16U,
            0x7e => SimdInstr::I32x4ExtAddPairwiseI16x8S,
            0x7f => SimdInstr::I32x4ExtAddPairwiseI16x8U,
            0x80 => SimdInstr::I16x8Abs,
            0x81 => SimdInstr::I16x8Neg,
            0x82 => SimdInstr::I16x8Q15MulrSatS,
            0x83 => SimdInstr::I16x8AllTrue,
            0x84 => SimdInstr::I16x8Bitmask,
            0x85 => SimdInstr::I16x8NarrowI32x4S,
            0x86 => SimdInstr::I16x8NarrowI32x4U,
            0x87 => SimdInstr::I16x8ExtendLowI8x16S,
            0x88 => SimdInstr::I16x8ExtendHighI8x16S,
            0x89 => SimdInstr::I16x8ExtendLowI8x16U,
            0x8a => SimdInstr::I16x8ExtendHighI8x16U,
            0x8b => SimdInstr::I16x8Shl,
            0x8c => SimdInstr::I16x8ShrS,
            0x8d => SimdInstr::I16x8ShrU,
            0x8e => SimdInstr::I16x8Add,
            0x8f => SimdInstr::I16x8AddSatS,
            0x90 => SimdInstr::I16x8AddSatU,
            0x91 => SimdInstr::I16x8Sub,
            0x92 => SimdInstr::I16x8SubSatS,
            0x93 => SimdInstr::I16x8SubSatU,
            0x94 => SimdInstr::F64x2Nearest,
            0x95 => SimdInstr::I16x8Mul,
            0x96 => SimdInstr::I16x8MinS,
            0x97 => SimdInstr::I16x8MinU,
            0x98 => SimdInstr::I16x8MaxS,
            0x99 => SimdInstr::I16x8MaxU,
            0x9b => SimdInstr::I16x8AvgrU,
            0x9c => SimdInstr::I16x8ExtMulLowI8x16S,
            0x9d => SimdInstr::I16x8ExtMulHighI8x16S,
            0x9e => SimdInstr::I16x8ExtMulLowI8x16U,
            0x9f => SimdInstr::I16x8ExtMulHighI8x16U,
            0xa0 => SimdInstr::I32x4Abs,
            0xa1 => SimdInstr::I32x4Neg,
            0xa3 => SimdInstr::I32x4AllTrue,
            0xa4 => SimdInstr::I32x4Bitmask,
            0xa7 => SimdInstr::I32x4ExtendLowI16x8S,
            0xa8 => SimdInstr::I32x4ExtendHighI16x8S,
            0xa9 => SimdInstr::I32x4ExtendLowI16x8U,
            0xaa => SimdInstr::I32x4ExtendHighI16x8U,
            0xab => SimdInstr::I32x4Shl,
            0xac => SimdInstr::I32x4ShrS,
            0xad => SimdInstr::I32x4ShrU,
            0xae => SimdInstr::I32x4Add,
            0xb1 => SimdInstr::I32x4Sub,
            0xb5 => SimdInstr::I32x4Mul,
            0xb6 => SimdInstr::I32x4MinS,
            0xb7 => SimdInstr::I32x4MinU,
            0xb8 => SimdInstr::I32x4MaxS,
            0xb9 => SimdInstr::I32x4MaxU,
            0xba => SimdInstr::I32x4DotI16x8S,
            0xbc => SimdInstr::I32x4ExtMulLowI16x8S,
            0xbd => SimdInstr::I32x4ExtMulHighI16x8S,
            0xbe => SimdInstr::I32x4ExtMulLowI16x8U,
            0xbf => SimdInstr::I32x4ExtMulHighI16x8U,
            0xc0 => SimdInstr::I64x2Abs,
            0xc1 => SimdInstr::I64x2Neg,
            0xc3 => SimdInstr::I64x2AllTrue,
            0xc4 => SimdInstr::I64x2Bitmask,
            0xc7 => SimdInstr::I64x2ExtendLowI32x4S,
            0xc8 => SimdInstr::I64x2ExtendHighI32x4S,
            0xc9 => SimdInstr::I64x2ExtendLowI32x4U,
            0xca => SimdInstr::I64x2ExtendHighI32x4U,
            0xcb => SimdInstr::I64x2Shl,
            0xcc => SimdInstr::I64x2ShrS,
            0xcd => SimdInstr::I64x2ShrU,
            0xce => SimdInstr::I64x2Add,
            0xd1 => SimdInstr::I64x2Sub,
            0xd5 => SimdInstr::I64x2Mul,
            0xd6 => SimdInstr::I64x2Eq,
            0xd7 => SimdInstr::I64x2Ne,
            0xd8 => SimdInstr::I64x2LtS,
            0xd9 => SimdInstr::I64x2GtS,
            0xda => SimdInstr::I64x2LeS,
            0xdb => SimdInstr::I64x2GeS,
            0xdc => SimdInstr::I64x2ExtMulLowI32x4S,
            0xdd => SimdInstr::I64x2ExtMulHighI32x4S,
            0xde => SimdInstr::I64x2ExtMulLowI32x4U,
            0xdf => SimdInstr::I64x2ExtMulHighI32x4U,
            0xe0 => SimdInstr::F32x4Abs,
            0xe1 => SimdInstr::F32x4Neg,
            0xe3 => SimdInstr::F32x4Sqrt,
            0xe4 => SimdInstr::F32x4Add,
            0xe5 => SimdInstr::F32x4Sub,
            0xe6 => SimdInstr::F32x4Mul,
            0xe7 => SimdInstr::F32x4Div,
            0xe8 => SimdInstr::F32x4Min,
            0xe9 => SimdInstr::F32x4Max,
            0xea => SimdInstr::F32x4PMin,
            0xeb => SimdInstr::F32x4PMax,
            0xec => SimdInstr::F64x2Abs,
            0xed => SimdInstr::F64x2Neg,
            0xef => SimdInstr::F64x2Sqrt,
            0xf0 => SimdInstr::F64x2Add,
            0xf1 => SimdInstr::F64x2Sub,
            0xf2 => SimdInstr::F64x2Mul,
            0xf3 => SimdInstr::F64x2Div,
            0xf4 => SimdInstr::F64x2Min,
            0xf5 => SimdInstr::F64x2Max,
            0xf6 => SimdInstr::F64x2PMin,
            0xf7 => SimdInstr::F64x2PMax,
            0xf8 => SimdInstr::I32x4TruncSatF32x4S,
            0xf9 => SimdInstr::I32x4TruncSatF32x4U,
            0xfa => SimdInstr::F32x4ConvertI32x4S,
            0xfb => SimdInstr::F32x4ConvertI32x4U,
            0xfc => SimdInstr::I32x4TruncSatF64x2SZero,
            0xfd => SimdInstr::I32x4TruncSatF64x2UZero,
            0xfe => SimdInstr::F64x2ConvertLowI32x4S,
            0xff => SimdInstr::F64x2ConvertLowI32x4U,
            0x100 => SimdInstr::I8x16RelaxedSwizzle,
            0x101 => SimdInstr::I32x4RelaxedTruncF32x4S,
            0x102 => SimdInstr::I32x4RelaxedTruncF32x4U,
            0x103 => SimdInstr::I32x4RelaxedTruncF64x2SZero,
            0x104 => SimdInstr::I32x4RelaxedTruncF64x2UZero,
            0x105 => SimdInstr::F32x4RelaxedMadd,
            0x106 => SimdInstr::F32x4RelaxedNmadd,
            0x107 => SimdInstr::F64x2RelaxedMadd,
            0x108 => SimdInstr::F64x2RelaxedNmadd,
            0x109 => SimdInstr::I8x16RelaxedLaneselect,
            0x10a => SimdInstr::I16x8RelaxedLaneselect,
            0x10b => SimdInstr::I32x4RelaxedLaneselect,
            0x10c => SimdInstr::I64x2RelaxedLaneselect,
            0x10d => SimdInstr::F32x4RelaxedMin,
            0x10e => SimdInstr::F32x4RelaxedMax,
            0x10f => SimdInstr::F64x2RelaxedMin,
            0x110 => SimdInstr::F64x2RelaxedMax,
            0x111 => SimdInstr::I16x8RelaxedQ15MulrS,
            0x112 => SimdInstr::I16x8RelaxedDotI8x16I7x16S,
            0x113 => SimdInstr::I32x4RelaxedDotI8x16I7x16AddS,
            _ => return Err(DecodeError::InvalidPrefixOpcode(0xfd, sub)),
        };
        Ok(instr)
    }
}

/// Decodes a single-byte Core 3.0 abstract heap type.
pub fn decode_abs_heap_type(b: u8) -> Result<HeapType, DecodeError> {
    match b {
        0x70 => Ok(HeapType::Func),
        0x6f => Ok(HeapType::Extern),
        0x69 => Ok(HeapType::Exn),
        0x6e => Ok(HeapType::Any),
        0x6d => Ok(HeapType::Eq),
        0x6c => Ok(HeapType::I31),
        0x6b => Ok(HeapType::Struct),
        0x6a => Ok(HeapType::Array),
        0x71 => Ok(HeapType::None),
        0x72 => Ok(HeapType::NoExtern),
        0x73 => Ok(HeapType::NoFunc),
        0x74 => Ok(HeapType::NoExn),
        0x68 | 0x75 => Err(DecodeError::UnsupportedFeature("stack switching")),
        _ => Err(DecodeError::InvalidRefType(b)),
    }
}

/// Decodes a single-byte value type according to WebAssembly Core 3.0.
pub fn decode_val_type(b: u8) -> Result<ValType, DecodeError> {
    match b {
        0x7f => Ok(ValType::I32),
        0x7e => Ok(ValType::I64),
        0x7d => Ok(ValType::F32),
        0x7c => Ok(ValType::F64),
        0x7b => Ok(ValType::V128),
        0x69..=0x74 => Ok(ValType::Ref(RefType::nullable(decode_abs_heap_type(b)?))),
        0x68 | 0x75 => Err(DecodeError::UnsupportedFeature("stack switching")),
        _ => Err(DecodeError::InvalidValType(b)),
    }
}

/// Decodes a single-byte abstract reference type shorthand.
pub fn decode_ref_type(b: u8) -> Result<RefType, DecodeError> {
    Ok(RefType::nullable(decode_abs_heap_type(b)?))
}

/// Canonical WebAssembly Core 3.0 ordering rank for standard sections.
pub const fn section_order_rank(id: u8) -> Option<u8> {
    match id {
        1 => Some(1),   // Type
        2 => Some(2),   // Import
        3 => Some(3),   // Function
        4 => Some(4),   // Table
        5 => Some(5),   // Memory
        13 => Some(6),  // Tag (Core 3.0)
        6 => Some(7),   // Global
        7 => Some(8),   // Export
        8 => Some(9),   // Start
        9 => Some(10),  // Element
        12 => Some(11), // DataCount
        10 => Some(12), // Code
        11 => Some(13), // Data
        _ => None,
    }
}

/// Decodes a complete WebAssembly binary module using [`DecodeConfig::default`].
pub fn decode_module(bytes: &[u8]) -> Result<Module, DecodeError> {
    decode_module_with_config(bytes, DecodeConfig::default())
}

/// Best-effort parser for the standard WebAssembly `"name"` custom section's
/// function-name subsection (id = 1). Malformed subsections are ignored per
/// spec so custom-section issues never reject a valid module.
fn decode_name_section_funcs(
    r: &mut Reader<'_>,
    out: &mut Vec<(u32, String)>,
    max_functions: usize,
) {
    while !r.is_empty() {
        let Ok(sub_id) = r.read_u8() else {
            return;
        };
        let Ok(sub_len) = r.read_u32() else {
            return;
        };
        let Ok(sub_bytes) = r.read_bytes(sub_len as usize) else {
            return;
        };
        if sub_id != 1 {
            continue;
        }
        let mut sr = Reader::with_config(sub_bytes, r.config);
        let Ok(count) = sr.read_u32() else {
            return;
        };
        if (count as usize) > max_functions {
            return;
        }
        let mut parsed = Vec::with_capacity((count as usize).min(1024));
        for _ in 0..count {
            let Ok(idx) = sr.read_u32() else {
                return;
            };
            let Ok(name) = sr.read_name() else {
                return;
            };
            parsed.push((idx, name));
        }
        if sr.pos() == sub_bytes.len() {
            parsed.sort_unstable_by_key(|(idx, _)| *idx);
            parsed.dedup_by_key(|(idx, _)| *idx);
            *out = parsed;
        }
        return;
    }
}

/// Decodes a complete WebAssembly binary module under explicit resource `config`.
pub fn decode_module_with_config(
    bytes: &[u8],
    config: DecodeConfig,
) -> Result<Module, DecodeError> {
    if bytes.len() > config.max_module_bytes {
        return Err(DecodeError::LimitExceeded("module size"));
    }
    let mut r = Reader::with_config(bytes, config);

    let magic = r.read_bytes(4)?;
    if magic != WASM_MAGIC {
        return Err(DecodeError::InvalidMagic);
    }
    let version_slice = r.read_bytes(4)?;
    let version = [
        version_slice[0],
        version_slice[1],
        version_slice[2],
        version_slice[3],
    ];
    if version != WASM_VERSION {
        return Err(DecodeError::UnsupportedVersion(version));
    }

    let mut module = Module::default();
    let mut last_rank: u8 = 0;

    while !r.is_empty() {
        let id = r.read_u8()?;
        let payload_len = r.read_u32()? as usize;
        let payload = r.read_bytes(payload_len)?;

        if id == 0 {
            // Custom section: validate its leading UTF-8 name; best-effort
            // parse the standard `"name"` section's function-name map without
            // ever failing module decode on malformed custom payloads.
            let mut sr = Reader::with_config(payload, config);
            let name = sr.read_name()?;
            if name == "name" && module.func_names.is_empty() {
                decode_name_section_funcs(&mut sr, &mut module.func_names, config.max_vec_len);
            }
            continue;
        }

        let rank = section_order_rank(id).ok_or(DecodeError::InvalidSectionId(id))?;
        if rank == last_rank {
            return Err(DecodeError::DuplicateSection(id));
        }
        if rank < last_rank {
            return Err(DecodeError::SectionOutOfOrder(id));
        }
        last_rank = rank;

        let mut sr = Reader::with_config(payload, config);
        match id {
            1 => {
                let (rec_groups, types) = decode_type_section(&mut sr)?;
                module.rec_groups = rec_groups;
                module.types = types;
            }
            2 => module.imports = decode_import_section(&mut sr)?,
            3 => module.functions = sr.read_vec(Reader::read_u32)?,
            4 => {
                module.tables =
                    sr.read_vec_bounded(config.max_tables, "tables", Reader::read_table_def)?;
            }
            5 => {
                module.memories =
                    sr.read_vec_bounded(config.max_memories, "memories", Reader::read_mem_type)?;
            }
            13 => {
                module.tags =
                    sr.read_vec_bounded(config.max_tags, "tags", Reader::read_tag_type)?;
            }
            6 => module.globals = decode_global_section(&mut sr)?,
            7 => module.exports = decode_export_section(&mut sr)?,
            8 => module.start = Some(sr.read_u32()?),
            9 => module.elements = decode_element_section(&mut sr)?,
            12 => module.data_count = Some(sr.read_u32()?),
            10 => module.codes = decode_code_section(&mut sr)?,
            11 => module.data = decode_data_section(&mut sr)?,
            _ => unreachable!("ranked section id"),
        }

        if sr.pos() != payload.len() {
            return Err(DecodeError::SectionLengthMismatch {
                section: id,
                expected: payload.len(),
                actual: sr.pos(),
            });
        }
    }

    let imported_memories = module
        .imports
        .iter()
        .filter(|i| matches!(i.desc, ImportDesc::Memory(_)))
        .count();
    if imported_memories + module.memories.len() > config.max_memories {
        return Err(DecodeError::LimitExceeded("memories"));
    }
    let imported_tables = module
        .imports
        .iter()
        .filter(|i| matches!(i.desc, ImportDesc::Table(_)))
        .count();
    if imported_tables + module.tables.len() > config.max_tables {
        return Err(DecodeError::LimitExceeded("tables"));
    }
    let imported_tags = module
        .imports
        .iter()
        .filter(|i| matches!(i.desc, ImportDesc::Tag(_)))
        .count();
    if imported_tags + module.tags.len() > config.max_tags {
        return Err(DecodeError::LimitExceeded("tags"));
    }

    if module.functions.len() != module.codes.len() {
        return Err(DecodeError::FunctionCodeCountMismatch {
            functions: module.functions.len(),
            bodies: module.codes.len(),
        });
    }

    Ok(module)
}

fn decode_type_section(r: &mut Reader<'_>) -> Result<(Vec<RecGroup>, Vec<SubType>), DecodeError> {
    let group_count = r.read_vec_len()?;
    let mut rec_groups = Vec::with_capacity(group_count.min(r.remaining()));
    let mut flat_types = Vec::new();
    let max_types = r.config.max_vec_len;

    for _ in 0..group_count {
        let peek = *r.bytes.get(r.pos).ok_or(DecodeError::UnexpectedEof)?;
        let group = if peek == 0x4e {
            r.pos += 1;
            let types = r.read_vec(Reader::read_sub_type)?;
            RecGroup { types }
        } else {
            RecGroup {
                types: vec![r.read_sub_type()?],
            }
        };
        if flat_types
            .len()
            .checked_add(group.types.len())
            .is_none_or(|n| n > max_types)
        {
            return Err(DecodeError::LimitExceeded("types"));
        }
        flat_types.extend(group.types.iter().cloned());
        rec_groups.push(group);
    }
    Ok((rec_groups, flat_types))
}

fn decode_import_section(r: &mut Reader<'_>) -> Result<Vec<Import>, DecodeError> {
    r.read_vec(|r| {
        let module = r.read_name()?;
        let name = r.read_name()?;
        let desc = match r.read_u8()? {
            0x00 => ImportDesc::Func(r.read_u32()?),
            0x01 => ImportDesc::Table(r.read_table_type()?),
            0x02 => ImportDesc::Memory(r.read_mem_type()?),
            0x03 => ImportDesc::Global(r.read_global_type()?),
            0x04 => ImportDesc::Tag(r.read_tag_type()?),
            b => return Err(DecodeError::InvalidImportKind(b)),
        };
        Ok(Import { module, name, desc })
    })
}

fn decode_global_section(r: &mut Reader<'_>) -> Result<Vec<GlobalDef>, DecodeError> {
    r.read_vec(|r| {
        let ty = r.read_global_type()?;
        let init = r.read_expr()?;
        Ok(GlobalDef { ty, init })
    })
}

fn decode_export_section(r: &mut Reader<'_>) -> Result<Vec<Export>, DecodeError> {
    r.read_vec(|r| {
        let name = r.read_name()?;
        let kind = match r.read_u8()? {
            0x00 => ExportKind::Func,
            0x01 => ExportKind::Table,
            0x02 => ExportKind::Memory,
            0x03 => ExportKind::Global,
            0x04 => ExportKind::Tag,
            b => return Err(DecodeError::InvalidExportKind(b)),
        };
        let index = r.read_u32()?;
        Ok(Export { name, kind, index })
    })
}

fn decode_element_section(r: &mut Reader<'_>) -> Result<Vec<ElemSegment>, DecodeError> {
    const NON_NULL_FUNC: RefType = RefType::new(false, HeapType::Func);
    r.read_vec(|r| {
        let flags = r.read_u32()?;
        match flags {
            0 => {
                let offset = r.read_expr()?;
                let funcs = r.read_vec(Reader::read_u32)?;
                Ok(ElemSegment {
                    elem_type: NON_NULL_FUNC,
                    mode: ElemMode::Active {
                        table_idx: 0,
                        offset,
                    },
                    items: ElemItems::FuncIndices(funcs),
                })
            }
            1 => {
                let kind = r.read_u8()?;
                if kind != 0x00 {
                    return Err(DecodeError::InvalidReservedByte(kind));
                }
                let funcs = r.read_vec(Reader::read_u32)?;
                Ok(ElemSegment {
                    elem_type: NON_NULL_FUNC,
                    mode: ElemMode::Passive,
                    items: ElemItems::FuncIndices(funcs),
                })
            }
            2 => {
                let table_idx = r.read_u32()?;
                let offset = r.read_expr()?;
                let kind = r.read_u8()?;
                if kind != 0x00 {
                    return Err(DecodeError::InvalidReservedByte(kind));
                }
                let funcs = r.read_vec(Reader::read_u32)?;
                Ok(ElemSegment {
                    elem_type: NON_NULL_FUNC,
                    mode: ElemMode::Active { table_idx, offset },
                    items: ElemItems::FuncIndices(funcs),
                })
            }
            3 => {
                let kind = r.read_u8()?;
                if kind != 0x00 {
                    return Err(DecodeError::InvalidReservedByte(kind));
                }
                let funcs = r.read_vec(Reader::read_u32)?;
                Ok(ElemSegment {
                    elem_type: NON_NULL_FUNC,
                    mode: ElemMode::Declarative,
                    items: ElemItems::FuncIndices(funcs),
                })
            }
            4 => {
                let offset = r.read_expr()?;
                let exprs = r.read_vec(Reader::read_expr)?;
                Ok(ElemSegment {
                    elem_type: RefType::FUNCREF,
                    mode: ElemMode::Active {
                        table_idx: 0,
                        offset,
                    },
                    items: ElemItems::Exprs(exprs),
                })
            }
            5 => {
                let elem_type = r.read_ref_type()?;
                let exprs = r.read_vec(Reader::read_expr)?;
                Ok(ElemSegment {
                    elem_type,
                    mode: ElemMode::Passive,
                    items: ElemItems::Exprs(exprs),
                })
            }
            6 => {
                let table_idx = r.read_u32()?;
                let offset = r.read_expr()?;
                let elem_type = r.read_ref_type()?;
                let exprs = r.read_vec(Reader::read_expr)?;
                Ok(ElemSegment {
                    elem_type,
                    mode: ElemMode::Active { table_idx, offset },
                    items: ElemItems::Exprs(exprs),
                })
            }
            7 => {
                let elem_type = r.read_ref_type()?;
                let exprs = r.read_vec(Reader::read_expr)?;
                Ok(ElemSegment {
                    elem_type,
                    mode: ElemMode::Declarative,
                    items: ElemItems::Exprs(exprs),
                })
            }
            _ => Err(DecodeError::InvalidElemFlags(flags)),
        }
    })
}

fn decode_code_section(r: &mut Reader<'_>) -> Result<Vec<FuncBody>, DecodeError> {
    let config = r.config;
    let mut total_module_locals: usize = 0;
    r.read_vec(|r| {
        let body_len = r.read_u32()? as usize;
        let body_bytes = r.read_bytes(body_len)?;
        let mut br = Reader::with_config(body_bytes, config);

        let group_count = br.read_vec_len()?;
        let mut locals = Vec::new();
        for _ in 0..group_count {
            let count = br.read_u32()? as usize;
            let ty = br.read_val_type()?;
            if locals
                .len()
                .checked_add(count)
                .is_none_or(|total| total > config.max_func_locals)
            {
                return Err(DecodeError::LimitExceeded("function locals"));
            }
            let new_module_locals = total_module_locals
                .checked_add(count)
                .ok_or(DecodeError::LimitExceeded("module locals"))?;
            if new_module_locals > config.max_total_locals {
                return Err(DecodeError::LimitExceeded("module locals"));
            }
            total_module_locals = new_module_locals;
            locals.resize(locals.len() + count, ty);
        }

        let body = br.read_expr()?;
        if !br.is_empty() {
            return Err(DecodeError::TrailingBytes(br.remaining()));
        }
        Ok(FuncBody { locals, body })
    })
}

fn decode_data_section(r: &mut Reader<'_>) -> Result<Vec<DataSegment>, DecodeError> {
    r.read_vec(|r| {
        let flags = r.read_u32()?;
        let mode = match flags {
            0 => {
                let offset = r.read_expr()?;
                DataMode::Active { mem_idx: 0, offset }
            }
            1 => DataMode::Passive,
            2 => {
                let mem_idx = r.read_u32()?;
                let offset = r.read_expr()?;
                DataMode::Active { mem_idx, offset }
            }
            _ => return Err(DecodeError::InvalidDataFlags(flags)),
        };
        let len = r.read_vec_len()?;
        let data = r.read_bytes(len)?.to_vec();
        Ok(DataSegment { mode, data })
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn leb128_u32_valid_and_edge_cases() {
        // Minimal and legal non-minimal encodings.
        assert_eq!(Reader::new(&[0x00]).read_u32(), Ok(0));
        assert_eq!(Reader::new(&[0x80, 0x00]).read_u32(), Ok(0));
        assert_eq!(
            Reader::new(&[0x80, 0x80, 0x80, 0x80, 0x00]).read_u32(),
            Ok(0)
        );
        assert_eq!(Reader::new(&[0xe5, 0x8e, 0x26]).read_u32(), Ok(624_485));
        assert_eq!(
            Reader::new(&[0xff, 0xff, 0xff, 0xff, 0x0f]).read_u32(),
            Ok(u32::MAX)
        );
        // Overflow terminal bits (> 0x0f on 5th byte) and 6-byte overlong.
        assert_eq!(
            Reader::new(&[0xff, 0xff, 0xff, 0xff, 0x10]).read_u32(),
            Err(DecodeError::InvalidLeb128("u32"))
        );
        assert_eq!(
            Reader::new(&[0x80, 0x80, 0x80, 0x80, 0x80, 0x00]).read_u32(),
            Err(DecodeError::InvalidLeb128("u32"))
        );
        assert_eq!(
            Reader::new(&[0x80]).read_u32(),
            Err(DecodeError::UnexpectedEof)
        );
    }

    #[test]
    fn leb128_s32_and_s33_and_s64_bounds() {
        assert_eq!(Reader::new(&[0x7f]).read_s32(), Ok(-1));
        assert_eq!(Reader::new(&[0x40]).read_s32(), Ok(-64));
        assert_eq!(Reader::new(&[0xc0, 0x00]).read_s32(), Ok(64));
        assert_eq!(
            Reader::new(&[0xff, 0xff, 0xff, 0xff, 0x07]).read_s32(),
            Ok(i32::MAX)
        );
        assert_eq!(
            Reader::new(&[0x80, 0x80, 0x80, 0x80, 0x78]).read_s32(),
            Ok(i32::MIN)
        );
        // Bad sign extension bits in 5th byte.
        assert_eq!(
            Reader::new(&[0x80, 0x80, 0x80, 0x80, 0x08]).read_s32(),
            Err(DecodeError::InvalidLeb128("s32"))
        );
        assert_eq!(
            Reader::new(&[0x80, 0x80, 0x80, 0x80, 0x70]).read_s32(),
            Err(DecodeError::InvalidLeb128("s32"))
        );
        // s33 can represent u32::MAX as positive (bit 32 = 0, byte 5 = 0x0f).
        assert_eq!(
            Reader::new(&[0xff, 0xff, 0xff, 0xff, 0x0f]).read_s33(),
            Ok(i64::from(u32::MAX))
        );
        assert_eq!(
            Reader::new(&[0x80, 0x80, 0x80, 0x80, 0x70]).read_s33(),
            Ok(-(1i64 << 32))
        );
        assert_eq!(
            Reader::new(&[0xff, 0xff, 0xff, 0xff, 0x10]).read_s33(),
            Err(DecodeError::InvalidLeb128("s33"))
        );
        // s64 extremes.
        assert_eq!(
            Reader::new(&[0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0x00]).read_s64(),
            Ok(i64::MAX)
        );
        assert_eq!(
            Reader::new(&[0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0x7f]).read_s64(),
            Ok(i64::MIN)
        );
        assert_eq!(
            Reader::new(&[0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0x01]).read_s64(),
            Err(DecodeError::InvalidLeb128("s64"))
        );
    }

    #[test]
    fn decode_minimal_add_module() {
        // 41-byte add(i32, i32) -> i32 module.
        let wasm: &[u8] = &[
            0x00, 0x61, 0x73, 0x6d, 0x01, 0x00, 0x00, 0x00, // header
            0x01, 0x07, 0x01, 0x60, 0x02, 0x7f, 0x7f, 0x01, 0x7f, // type
            0x03, 0x02, 0x01, 0x00, // function
            0x07, 0x07, 0x01, 0x03, b'a', b'd', b'd', 0x00, 0x00, // export
            0x0a, 0x09, 0x01, 0x07, 0x00, 0x20, 0x00, 0x20, 0x01, 0x6a, 0x0b, // code
        ];
        let m = decode_module(wasm).expect("valid add module");
        assert_eq!(m.types.len(), 1);
        assert_eq!(m.rec_groups.len(), 1);
        let ft = m.func_type(0).expect("type 0 is func");
        assert_eq!(ft.params, vec![ValType::I32, ValType::I32]);
        assert_eq!(ft.results, vec![ValType::I32]);
        assert_eq!(m.exports[0].name, "add");
        assert_eq!(
            m.codes[0].body,
            vec![
                Instr::LocalGet(0),
                Instr::LocalGet(1),
                Instr::I32Add,
                Instr::End,
            ]
        );
    }

    #[test]
    fn reject_bad_magic_version_and_section_order() {
        assert_eq!(
            decode_module(&[0, 1, 2, 3, 1, 0, 0, 0]),
            Err(DecodeError::InvalidMagic)
        );
        assert_eq!(
            decode_module(&[0x00, 0x61, 0x73, 0x6d, 0x02, 0x00, 0x00, 0x00]),
            Err(DecodeError::UnsupportedVersion([2, 0, 0, 0]))
        );
        // Export (7) before Type (1) must fail.
        let bad_order = &[
            0x00, 0x61, 0x73, 0x6d, 0x01, 0x00, 0x00, 0x00, // header
            0x07, 0x01, 0x00, // empty export section
            0x01, 0x01, 0x00, // empty type section
        ];
        assert_eq!(
            decode_module(bad_order),
            Err(DecodeError::SectionOutOfOrder(1))
        );
        // Duplicate Type section must fail.
        let dup = &[
            0x00, 0x61, 0x73, 0x6d, 0x01, 0x00, 0x00, 0x00, // header
            0x01, 0x01, 0x00, // type
            0x01, 0x01, 0x00, // duplicate type
        ];
        assert_eq!(decode_module(dup), Err(DecodeError::DuplicateSection(1)));
    }

    #[test]
    fn reject_unsupported_core3_proposals_explicitly() {
        // Tag section (13) decodes Core 3.0 exception tags.
        let tag_sec = &[
            0x00, 0x61, 0x73, 0x6d, 0x01, 0x00, 0x00, 0x00, // header
            0x01, 0x04, 0x01, 0x60, 0x00, 0x00, // type () -> ()
            13, 0x03, 0x01, 0x00, 0x00, // 1 tag: attr=0x00, type_idx=0
        ];
        let decoded_tag = decode_module(tag_sec).expect("tag section decodes");
        assert_eq!(decoded_tag.tags, vec![TagType { type_idx: 0 }]);

        // Memory64 flag (bit 2 = 0x04) decodes as 64-bit limits.
        let mem64 = &[
            0x00, 0x61, 0x73, 0x6d, 0x01, 0x00, 0x00, 0x00, // header
            0x05, 0x03, 0x01, 0x04, 0x01, // memory section with flag 0x04, min=1
        ];
        let decoded64 = decode_module(mem64).expect("memory64 decodes");
        assert_eq!(decoded64.memories.len(), 1);
        assert_eq!(decoded64.memories[0].limits, Limits::new64(1, None));

        // SIMD prefix (0xFD) decodes Core 3.0 v128 instructions, while invalid sub-opcodes fail.
        let simd_fn = &[
            0x00, 0x61, 0x73, 0x6d, 0x01, 0x00, 0x00, 0x00, // header
            0x01, 0x04, 0x01, 0x60, 0x00, 0x00, // () -> ()
            0x03, 0x02, 0x01, 0x00, // func 0
            0x0a, 0x07, 0x01, 0x05, 0x00, 0xfd, 0x99, 0x05, 0x0b, // invalid 0xFD sub-opcode
        ];
        assert!(matches!(
            decode_module(simd_fn),
            Err(DecodeError::InvalidPrefixOpcode(0xfd, _))
        ));
    }

    #[test]
    fn multi_memory_memarg_decoding() {
        // i32.load with bit 6 set (align=2 | 0x40 = 0x42), mem_idx=3, offset=16.
        let mut r = Reader::new(&[0x28, 0x42, 0x03, 0x10]);
        assert_eq!(
            r.read_instr(),
            Ok(Instr::I32Load(MemArg {
                align: 2,
                offset: 16,
                mem_idx: 3
            }))
        );
    }

    #[test]
    fn decode_custom_sections_all_elem_and_data_modes_and_typed_select() {
        // Hand-assembled module with custom sections, DataCount, passive/active data,
        // active/passive/declarative elem flags 0..=7, and typed select (0x1C).
        let mut w = Vec::new();
        w.extend_from_slice(&WASM_MAGIC);
        w.extend_from_slice(&WASM_VERSION);
        // Custom section (0) before Type: name "hi", payload [1, 2]
        w.extend_from_slice(&[0x00, 0x05, 0x02, b'h', b'i', 0x01, 0x02]);
        // Type section (1): 1 type () -> ()
        w.extend_from_slice(&[0x01, 0x04, 0x01, 0x60, 0x00, 0x00]);
        // Function section (3): 1 func of type 0
        w.extend_from_slice(&[0x03, 0x02, 0x01, 0x00]);
        // Table section (4): 1 funcref table min=2, 1 externref table min=1
        w.extend_from_slice(&[0x04, 0x07, 0x02, 0x70, 0x00, 0x02, 0x6f, 0x00, 0x01]);
        // Memory section (5): 2 memories (multi-memory)
        w.extend_from_slice(&[0x05, 0x05, 0x02, 0x00, 0x01, 0x00, 0x01]);
        // Element section (9): flags 0, 1, 2, 3, 4, 5, 6, 7
        let elem_payload: &[u8] = &[
            0x08, // 8 segments
            0x00, 0x41, 0x00, 0x0b, 0x01, 0x00, // flag 0: active table 0, [func 0]
            0x01, 0x00, 0x01, 0x00, // flag 1: passive, [func 0]
            0x02, 0x00, 0x41, 0x00, 0x0b, 0x00, 0x01, 0x00, // flag 2: active explicit table 0
            0x03, 0x00, 0x01, 0x00, // flag 3: declarative
            0x04, 0x41, 0x00, 0x0b, 0x01, 0xd2, 0x00, 0x0b, // flag 4: active exprs
            0x05, 0x6f, 0x01, 0xd0, 0x6f, 0x0b, // flag 5: passive externref expr
            0x06, 0x01, 0x41, 0x00, 0x0b, 0x6f, 0x01, 0xd0, 0x6f,
            0x0b, // flag 6: active table 1
            0x07, 0x70, 0x01, 0xd0, 0x70, 0x0b, // flag 7: declarative funcref expr
        ];
        w.push(0x09);
        w.push(elem_payload.len() as u8);
        w.extend_from_slice(elem_payload);
        // DataCount section (12): 3 segments
        w.extend_from_slice(&[0x0c, 0x01, 0x03]);
        // Code section (10): func using typed select 0x1c 0x01 0x70 (funcref)
        let body: &[u8] = &[
            0x00, // 0 locals
            0xd0, 0x70, // ref.null funcref
            0xd0, 0x70, // ref.null funcref
            0x41, 0x01, // i32.const 1
            0x1c, 0x01, 0x70, // select (funcref)
            0x1a, // drop
            0x0b, // end
        ];
        w.extend_from_slice(&[0x0a, (body.len() + 2) as u8, 0x01, body.len() as u8]);
        w.extend_from_slice(body);
        // Data section (11): flags 0, 1, 2
        let data_payload: &[u8] = &[
            0x03, // 3 segments
            0x00, 0x41, 0x00, 0x0b, 0x01, b'a', // flag 0: active mem 0
            0x01, 0x01, b'b', // flag 1: passive
            0x02, 0x01, 0x41, 0x04, 0x0b, 0x01, b'c', // flag 2: active mem 1
        ];
        w.push(0x0b);
        w.push(data_payload.len() as u8);
        w.extend_from_slice(data_payload);

        let m = decode_module(&w).expect("valid module with all elem/data flags");
        assert_eq!(m.elements.len(), 8);
        assert_eq!(m.data_count, Some(3));
        assert_eq!(m.data.len(), 3);
        assert!(matches!(
            m.data[0].mode,
            DataMode::Active { mem_idx: 0, .. }
        ));
        assert!(matches!(m.data[1].mode, DataMode::Passive));
        assert!(matches!(
            m.data[2].mode,
            DataMode::Active { mem_idx: 1, .. }
        ));
        assert!(
            m.codes[0]
                .body
                .contains(&Instr::Select(Some(ValType::FUNCREF)))
        );
    }

    #[test]
    fn reject_malformed_binaries_and_all_deferred_core3_prefixes() {
        // Invalid UTF-8 in custom section name.
        let bad_utf8 = &[
            0x00, 0x61, 0x73, 0x6d, 0x01, 0x00, 0x00, 0x00, 0x00, 0x03, 0x02, 0xff, 0xfe,
        ];
        assert_eq!(decode_module(bad_utf8), Err(DecodeError::InvalidUtf8));

        // Section length mismatch (extra unconsumed byte in Type section).
        let bad_len = &[
            0x00, 0x61, 0x73, 0x6d, 0x01, 0x00, 0x00, 0x00, 0x01, 0x02, 0x00, 0x00,
        ];
        assert!(matches!(
            decode_module(bad_len),
            Err(DecodeError::SectionLengthMismatch { section: 1, .. })
        ));

        // Function/code count mismatch.
        let count_mismatch = &[
            0x00, 0x61, 0x73, 0x6d, 0x01, 0x00, 0x00, 0x00, 0x01, 0x04, 0x01, 0x60, 0x00, 0x00,
            0x03, 0x02, 0x01, 0x00,
        ];
        assert_eq!(
            decode_module(count_mismatch),
            Err(DecodeError::FunctionCodeCountMismatch {
                functions: 1,
                bodies: 0
            })
        );

        // WasmGC (0xFB) and call_ref (0x14) decode cleanly in Core 3.0;
        // threads (0xFE) still fails explicitly as unsupported.
        assert_eq!(
            Reader::new(&[0xfb, 0x00, 0x00]).read_instr(),
            Ok(Instr::Gc(GcInstr::StructNew(0)))
        );
        assert!(matches!(
            Reader::new(&[0xfb, 0x99, 0x01]).read_instr(),
            Err(DecodeError::InvalidPrefixOpcode(0xfb, _))
        ));
        assert!(matches!(
            Reader::new(&[0xfe, 0x00]).read_instr(),
            Err(DecodeError::UnsupportedFeature(_))
        ));
        assert_eq!(Reader::new(&[0x08, 0x00]).read_instr(), Ok(Instr::Throw(0)));
        assert_eq!(Reader::new(&[0x0a]).read_instr(), Ok(Instr::ThrowRef));
        assert_eq!(
            Reader::new(&[0x14, 0x00]).read_instr(),
            Ok(Instr::CallRef(0))
        );
        assert_eq!(
            Reader::new(&[0x15, 0x02]).read_instr(),
            Ok(Instr::ReturnCallRef(2))
        );
        assert!(matches!(
            Reader::new(&[0xfc, 0x99, 0x01]).read_instr(),
            Err(DecodeError::InvalidPrefixOpcode(0xfc, _))
        ));
        assert_eq!(
            Reader::new(&[0x28, 0x80, 0x01, 0x00]).read_instr(),
            Err(DecodeError::InvalidMemArgAlign(128))
        );
    }

    #[test]
    fn decode_enforces_cumulative_locals_and_module_limits() {
        // Two functions each declaring 50 locals (valid per-function, exceeds cumulative cap of 80).
        let wasm: &[u8] = &[
            0x00, 0x61, 0x73, 0x6d, 0x01, 0x00, 0x00, 0x00, // header
            0x01, 0x04, 0x01, 0x60, 0x00, 0x00, // type () -> ()
            0x03, 0x03, 0x02, 0x00, 0x00, // 2 funcs
            // code section: 2 bodies, each: size=4, 1 local group of (50, i32), end
            0x0a, 0x0b, 0x02, 0x04, 0x01, 50, 0x7f, 0x0b, 0x04, 0x01, 50, 0x7f, 0x0b,
        ];
        let tight = DecodeConfig {
            max_total_locals: 80,
            ..DecodeConfig::default()
        };
        assert_eq!(
            decode_module_with_config(wasm, tight),
            Err(DecodeError::LimitExceeded("module locals"))
        );
        // Succeeds under default config.
        let m = decode_module(wasm).expect("valid under default config");
        assert_eq!(m.codes.len(), 2);
        assert_eq!(m.codes[0].locals.len(), 50);

        // Module size cap enforced before decoding.
        let tiny_mod = DecodeConfig {
            max_module_bytes: 8,
            ..DecodeConfig::default()
        };
        assert_eq!(
            decode_module_with_config(wasm, tiny_mod),
            Err(DecodeError::LimitExceeded("module size"))
        );
    }

    #[test]
    fn decode_table_initializer_expression() {
        // Core 3.0 table with `0x40 0x00` init expr: `(table 4 funcref (ref.func 0))`.
        let wasm: &[u8] = &[
            0x00, 0x61, 0x73, 0x6d, 0x01, 0x00, 0x00, 0x00, // header
            0x01, 0x04, 0x01, 0x60, 0x00, 0x00, // type () -> ()
            0x03, 0x02, 0x01, 0x00, // func 0
            // table section: 1 table, 0x40 0x00, funcref (0x70), limits(0x00, min=4), ref.func 0 (0xd2 0x00), end (0x0b)
            0x04, 0x09, 0x01, 0x40, 0x00, 0x70, 0x00, 0x04, 0xd2, 0x00, 0x0b, 0x0a, 0x04, 0x01,
            0x02, 0x00, 0x0b, // code: empty func 0
        ];
        let m = decode_module(wasm).expect("valid Core 3.0 table init");
        assert_eq!(m.tables.len(), 1);
        assert_eq!(
            m.tables[0],
            TableDef {
                ty: TableType {
                    elem_type: RefType::FUNCREF,
                    limits: Limits::new(4, None),
                },
                init: Some(vec![Instr::RefFunc(0), Instr::End]),
            }
        );

        // Non-zero reserved byte after 0x40 must fail cleanly.
        let bad: &[u8] = &[
            0x00, 0x61, 0x73, 0x6d, 0x01, 0x00, 0x00, 0x00, // header
            0x04, 0x09, 0x01, 0x40, 0x01, 0x70, 0x00, 0x04, 0xd0, 0x70, 0x0b,
        ];
        assert_eq!(decode_module(bad), Err(DecodeError::InvalidReservedByte(1)));
    }

    #[test]
    fn limits_flags_and_bottom_heap_types_classified_accurately() {
        // Shared memory with max (0x03 / 0x07) -> UnsupportedFeature("threads / shared memory").
        for flags in [0x03u8, 0x07u8] {
            let wasm = [
                0x00, 0x61, 0x73, 0x6d, 0x01, 0x00, 0x00, 0x00, // header
                0x05, 0x04, 0x01, flags, 0x01, 0x02, // memory section
            ];
            assert_eq!(
                decode_module(&wasm),
                Err(DecodeError::UnsupportedFeature("threads / shared memory")),
                "shared memory flags {flags:#x}"
            );
        }

        // Malformed memory limits flags (shared without max, or unknown upper bits) -> InvalidLimitsFlags.
        for flags in [0x02u8, 0x06u8, 0x0au8, 0xffu8] {
            let wasm = [
                0x00, 0x61, 0x73, 0x6d, 0x01, 0x00, 0x00, 0x00, // header
                0x05, 0x03, 0x01, flags, 0x01, // memory section
            ];
            assert_eq!(
                decode_module(&wasm),
                Err(DecodeError::InvalidLimitsFlags(flags)),
                "malformed memory flags {flags:#x}"
            );
        }

        // Tables cannot be shared even with threads: 0x02/0x03/0x06/0x07 -> InvalidLimitsFlags.
        for flags in [0x02u8, 0x03u8, 0x06u8, 0x07u8] {
            let wasm = [
                0x00, 0x61, 0x73, 0x6d, 0x01, 0x00, 0x00, 0x00, // header
                0x04, 0x05, 0x01, 0x70, flags, 0x01, 0x02, // table section
            ];
            assert_eq!(
                decode_module(&wasm),
                Err(DecodeError::InvalidLimitsFlags(flags)),
                "invalid table flags {flags:#x}"
            );
        }

        // Core 3.0 abstract heap types (`exn`=0x69 .. `noexn`=0x74) decode cleanly.
        assert_eq!(decode_val_type(0x69), Ok(ValType::EXNREF));
        assert_eq!(decode_val_type(0x6a), Ok(ValType::ARRAYREF));
        assert_eq!(decode_val_type(0x6b), Ok(ValType::STRUCTREF));
        assert_eq!(decode_val_type(0x6c), Ok(ValType::I31REF));
        assert_eq!(decode_val_type(0x6d), Ok(ValType::EQREF));
        assert_eq!(decode_val_type(0x6e), Ok(ValType::ANYREF));
        assert_eq!(decode_val_type(0x6f), Ok(ValType::EXTERNREF));
        assert_eq!(decode_val_type(0x70), Ok(ValType::FUNCREF));
        assert_eq!(decode_val_type(0x71), Ok(ValType::NULLREF));
        assert_eq!(decode_val_type(0x72), Ok(ValType::NULLEXTERNREF));
        assert_eq!(decode_val_type(0x73), Ok(ValType::NULLFUNCREF));
        assert_eq!(decode_val_type(0x74), Ok(ValType::NULLEXNREF));

        // Stack-switching heap types (`cont`=0x68, `nocont`=0x75) remain unsupported.
        for b in [0x68u8, 0x75u8] {
            assert_eq!(
                decode_val_type(b),
                Err(DecodeError::UnsupportedFeature("stack switching"))
            );
            assert_eq!(
                decode_ref_type(b),
                Err(DecodeError::UnsupportedFeature("stack switching"))
            );
        }

        // `ref.null 0` (concrete typeidx 0) decodes to `Instr::RefNull(HeapType::Concrete(0))`.
        let ref_null_concrete: &[u8] = &[
            0x00, 0x61, 0x73, 0x6d, 0x01, 0x00, 0x00, 0x00, // header
            0x01, 0x04, 0x01, 0x60, 0x00, 0x00, // type 0: () -> ()
            0x03, 0x02, 0x01, 0x00, // func 0
            0x0a, 0x07, 0x01, 0x05, 0x00, 0xd0, 0x00, 0x1a, 0x0b, // ref.null 0; drop; end
        ];
        let m = decode_module(ref_null_concrete).expect("concrete ref.null decodes");
        assert_eq!(
            m.codes[0].body,
            vec![
                Instr::RefNull(HeapType::Concrete(0)),
                Instr::Drop,
                Instr::End,
            ]
        );

        // Tag count limit enforced in tag section and cumulatively with imported tags.
        let three_tags: &[u8] = &[
            0x00, 0x61, 0x73, 0x6d, 0x01, 0x00, 0x00, 0x00, // header
            0x01, 0x04, 0x01, 0x60, 0x00, 0x00, // type 0: () -> ()
            0x0d, 0x07, 0x03, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, // 3 tags of type 0
        ];
        let tight = DecodeConfig {
            max_tags: 2,
            ..DecodeConfig::default()
        };
        assert_eq!(
            decode_module_with_config(three_tags, tight),
            Err(DecodeError::LimitExceeded("tags"))
        );
    }

    #[test]
    fn decode_name_custom_section_and_ignore_malformed() {
        // Minimal valid module with 1 function + standard `"name"` subsection 1.
        let mut wasm = vec![
            0x00, 0x61, 0x73, 0x6d, 0x01, 0x00, 0x00, 0x00, // header
            0x01, 0x04, 0x01, 0x60, 0x00, 0x00, // type 0
            0x03, 0x02, 0x01, 0x00, // func 0
            0x0a, 0x04, 0x01, 0x02, 0x00, 0x0b, // empty body
        ];
        // Custom section `"name"`: subsection 1 (func names), count=1, idx=0, "hot_loop"
        let mut name_payload = vec![4, b'n', b'a', b'm', b'e'];
        let mut sub1 = vec![1, 0, 8];
        sub1.extend_from_slice(b"hot_loop");
        name_payload.push(1); // subsection id = function names
        name_payload.push(sub1.len() as u8);
        name_payload.extend_from_slice(&sub1);
        wasm.push(0); // custom section id
        wasm.push(name_payload.len() as u8);
        wasm.extend_from_slice(&name_payload);

        let m = decode_module(&wasm).expect("valid module with name section");
        assert_eq!(m.func_names, vec![(0, "hot_loop".to_owned())]);

        // Malformed `"name"` subsection payload must be ignored without failing decode.
        let mut bad = vec![
            0x00, 0x61, 0x73, 0x6d, 0x01, 0x00, 0x00, 0x00, // header
            0x00, 0x09, 0x04, b'n', b'a', b'm', b'e', 0x01, 0x20, 0x01,
            0x00, // truncated sub1
        ];
        let m_bad = decode_module(&bad).expect("malformed name section must not fail decode");
        assert!(m_bad.func_names.is_empty());
        // Valid non-UTF-8 custom section name still fails per spec.
        bad[11] = 0xff;
        assert!(decode_module(&bad).is_err());
    }

    #[test]
    fn decode_core3_rec_groups_subtypes_and_gc_opcodes() {
        // Type section containing:
        // - rec group of 2 mutually recursive types:
        //   type 0: sub (struct (field (mut i8)) (field (ref null 1)))
        //   type 1: sub final 0 (struct (field (mut i8)) (field (ref null 1)) (field i16))
        // - singleton type 2: (array (mut (ref 0)))
        // - singleton type 3: (func (param (ref null any)) (result (ref i31)))
        let type_payload: &[u8] = &[
            0x03, // 3 entries in type section
            // Entry 0: rec group (0x4e) of 2 subtypes
            0x4e, 0x02, // type 0: non-final sub (0x50), 0 supers, struct (0x5f), 2 fields
            0x50, 0x00, 0x5f, 0x02, 0x78, 0x01, // (mut i8)
            0x63, 0x01, 0x00, // (const (ref null 1))
            // type 1: final sub (0x4f), 1 super [0], struct (0x5f), 3 fields
            0x4f, 0x01, 0x00, 0x5f, 0x03, 0x78, 0x01, // (mut i8)
            0x63, 0x01, 0x00, // (const (ref null 1))
            0x77, 0x00, // (const i16)
            // Entry 1: type 2 = final array (0x5e) of (mut (ref 0))
            0x5e, 0x64, 0x00, 0x01,
            // Entry 2: type 3 = final func (0x60) (param (ref null any)) (result (ref i31))
            0x60, 0x01, 0x63, 0x6e, 0x01, 0x64, 0x6c,
        ];
        let mut wasm = Vec::new();
        wasm.extend_from_slice(&WASM_MAGIC);
        wasm.extend_from_slice(&WASM_VERSION);
        wasm.push(0x01);
        wasm.push(type_payload.len() as u8);
        wasm.extend_from_slice(type_payload);

        let m = decode_module(&wasm).expect("valid Core 3.0 type section");
        assert_eq!(m.rec_groups.len(), 3);
        assert_eq!(m.rec_groups[0].types.len(), 2);
        assert_eq!(m.types.len(), 4);
        assert!(!m.types[0].is_final);
        assert!(m.types[0].supers.is_empty());
        assert!(m.types[1].is_final);
        assert_eq!(m.types[1].supers, vec![0]);
        assert_eq!(
            m.types[2].composite,
            CompositeType::Array(ArrayType {
                element: FieldType {
                    storage: StorageType::Val(ValType::Ref(RefType::new(
                        false,
                        HeapType::Concrete(0)
                    ))),
                    mutable: true,
                }
            })
        );
        let ft = m.func_type(3).expect("type 3 is func");
        assert_eq!(ft.params, vec![ValType::ANYREF]);
        assert_eq!(
            ft.results,
            vec![ValType::Ref(RefType::new(false, HeapType::I31))]
        );

        // Verify GC 0xFB instructions and typed-funcref / ref.eq instructions.
        assert_eq!(Reader::new(&[0xd3]).read_instr(), Ok(Instr::RefEq));
        assert_eq!(Reader::new(&[0xd4]).read_instr(), Ok(Instr::RefAsNonNull));
        assert_eq!(
            Reader::new(&[0xd5, 0x03]).read_instr(),
            Ok(Instr::BrOnNull(3))
        );
        assert_eq!(
            Reader::new(&[0xd6, 0x04]).read_instr(),
            Ok(Instr::BrOnNonNull(4))
        );
        assert_eq!(
            Reader::new(&[0xfb, 0x02, 0x00, 0x01]).read_instr(),
            Ok(Instr::Gc(GcInstr::StructGet {
                type_idx: 0,
                field_idx: 1,
            }))
        );
        assert_eq!(
            Reader::new(&[0xfb, 0x08, 0x02, 0x05]).read_instr(),
            Ok(Instr::Gc(GcInstr::ArrayNewFixed {
                type_idx: 2,
                len: 5,
            }))
        );
        assert_eq!(
            Reader::new(&[0xfb, 0x15, 0x6b]).read_instr(),
            Ok(Instr::Gc(GcInstr::RefTest(RefType::STRUCTREF)))
        );
        assert_eq!(
            Reader::new(&[0xfb, 0x16, 0x00]).read_instr(),
            Ok(Instr::Gc(GcInstr::RefCast(RefType::new(
                false,
                HeapType::Concrete(0)
            ))))
        );
        // br_on_cast: flags=0x01 (from_nullable=true, to_nullable=false), label=2, from=any, to=0
        assert_eq!(
            Reader::new(&[0xfb, 0x18, 0x01, 0x02, 0x6e, 0x00]).read_instr(),
            Ok(Instr::Gc(GcInstr::BrOnCast {
                label_idx: 2,
                from: RefType::ANYREF,
                to: RefType::new(false, HeapType::Concrete(0)),
            }))
        );
        // br_on_cast with reserved flags bit 2 set must fail explicitly.
        assert!(matches!(
            Reader::new(&[0xfb, 0x18, 0x04, 0x00, 0x6e, 0x6c]).read_instr(),
            Err(DecodeError::InvalidReservedByte(0x04))
        ));
        assert_eq!(
            Reader::new(&[0xfb, 0x1c]).read_instr(),
            Ok(Instr::Gc(GcInstr::RefI31))
        );
        assert_eq!(
            Reader::new(&[0xfb, 0x1d]).read_instr(),
            Ok(Instr::Gc(GcInstr::I31GetS))
        );
        assert_eq!(
            Reader::new(&[0xfb, 0x1e]).read_instr(),
            Ok(Instr::Gc(GcInstr::I31GetU))
        );
    }

    #[test]
    fn decode_enforces_max_struct_fields_and_single_supertype() {
        // Struct type with 3 i32 fields decoded with max_struct_fields = 2 must fail.
        let mut struct_bytes = Vec::new();
        struct_bytes.extend_from_slice(&WASM_MAGIC);
        struct_bytes.extend_from_slice(&WASM_VERSION);
        // Type section (id=1): 1 type = struct with 3 fields (i32 immut x3)
        let type_sec = [0x01, 0x5f, 0x03, 0x7f, 0x00, 0x7f, 0x00, 0x7f, 0x00];
        struct_bytes.push(1);
        struct_bytes.push(type_sec.len() as u8);
        struct_bytes.extend_from_slice(&type_sec);
        let cfg = DecodeConfig {
            max_struct_fields: 2,
            ..DecodeConfig::default()
        };
        assert!(matches!(
            decode_module_with_config(&struct_bytes, cfg),
            Err(DecodeError::LimitExceeded("struct fields"))
        ));

        // Sub type with 2 supertypes must fail explicitly at decode time.
        let mut multi_sup = Vec::new();
        multi_sup.extend_from_slice(&WASM_MAGIC);
        multi_sup.extend_from_slice(&WASM_VERSION);
        // Type section: 1 subtype (0x50) with 2 supers (0, 1) and empty struct
        let sup_sec = [0x01, 0x50, 0x02, 0x00, 0x01, 0x5f, 0x00];
        multi_sup.push(1);
        multi_sup.push(sup_sec.len() as u8);
        multi_sup.extend_from_slice(&sup_sec);
        assert!(matches!(
            decode_module(&multi_sup),
            Err(DecodeError::LimitExceeded("sub type supertypes"))
        ));
    }
}
