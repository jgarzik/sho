//! Bounded WebAssembly Core 3.0 (December 2026) binary decoder.
//!
//! Parses standard binary modules without external WebAssembly crates.
//! Enforces section ordering, exact section lengths, LEB128 bit-width rules,
//! and allocation caps. Unimplemented Core 3.0 proposals (SIMD, WasmGC,
//! exception handling, memory64, threads) fail explicitly with
//! [`DecodeError::UnsupportedFeature`].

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

/// Default cap on target entries per `br_table` instruction.
pub const DEFAULT_MAX_BR_TABLE_TARGETS: usize = 10_000;

/// Default cap on linear memories per module (each reserves an 8 GiB virtual slab).
pub const DEFAULT_MAX_MEMORIES: usize = 16;

/// Default cap on tables per module.
pub const DEFAULT_MAX_TABLES: usize = 16;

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
    pub max_br_table_targets: usize,
    pub max_memories: usize,
    pub max_tables: usize,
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
            max_br_table_targets: DEFAULT_MAX_BR_TABLE_TARGETS,
            max_memories: DEFAULT_MAX_MEMORIES,
            max_tables: DEFAULT_MAX_TABLES,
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

/// Reference types supported by the Core 3.0 execution subset.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum RefType {
    FuncRef,
    ExternRef,
    ExnRef,
}

/// WebAssembly value types.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum ValType {
    I32,
    I64,
    F32,
    F64,
    FuncRef,
    ExternRef,
    ExnRef,
}

impl ValType {
    /// Returns the reference type if this value type is a reference.
    pub const fn as_ref_type(self) -> Option<RefType> {
        match self {
            Self::FuncRef => Some(RefType::FuncRef),
            Self::ExternRef => Some(RefType::ExternRef),
            Self::ExnRef => Some(RefType::ExnRef),
            _ => None,
        }
    }

    /// Converts a [`RefType`] into its corresponding [`ValType`].
    pub const fn from_ref_type(rt: RefType) -> Self {
        match rt {
            RefType::FuncRef => Self::FuncRef,
            RefType::ExternRef => Self::ExternRef,
            RefType::ExnRef => Self::ExnRef,
        }
    }
}

/// Function type signature (`params -> results`).
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct FuncType {
    pub params: Vec<ValType>,
    pub results: Vec<ValType>,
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
    pub types: Vec<FuncType>,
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

    // Reference instructions
    RefNull(RefType),
    RefIsNull,
    RefFunc(u32),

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
                max_br_table_targets: DEFAULT_MAX_BR_TABLE_TARGETS,
                max_memories: DEFAULT_MAX_MEMORIES,
                max_tables: DEFAULT_MAX_TABLES,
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
        decode_val_type(b)
    }

    fn read_ref_type(&mut self) -> Result<RefType, DecodeError> {
        let b = self.read_u8()?;
        decode_ref_type(b)
    }

    fn read_heap_type(&mut self) -> Result<RefType, DecodeError> {
        let b = self.read_u8()?;
        decode_ref_type(b)
    }

    fn read_block_type(&mut self) -> Result<BlockType, DecodeError> {
        let first = *self.bytes.get(self.pos).ok_or(DecodeError::UnexpectedEof)?;
        if first == 0x40 {
            self.pos += 1;
            return Ok(BlockType::Empty);
        }
        if (first & 0x80) == 0 && (first & 0x40) != 0 {
            // Single-byte negative s33: must be a value type.
            self.pos += 1;
            return Ok(BlockType::Val(decode_val_type(first)?));
        }
        let raw = self.read_s33()?;
        if raw < 0 {
            return Err(DecodeError::InvalidBlockType(raw));
        }
        let idx = u32::try_from(raw).map_err(|_| DecodeError::InvalidBlockType(raw))?;
        Ok(BlockType::TypeIdx(idx))
    }

    fn read_limits(&mut self) -> Result<Limits, DecodeError> {
        let flags = self.read_u8()?;
        if (flags & 0x02) != 0 {
            return Err(DecodeError::UnsupportedFeature("threads / shared memory"));
        }
        if (flags & !0x05) != 0 {
            return Err(DecodeError::InvalidLimitsFlags(flags));
        }
        let has_max = (flags & 0x01) != 0;
        let is_64 = (flags & 0x04) != 0;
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
        let limits = self.read_limits()?;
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
        let limits = self.read_limits()?;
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
            0x14 | 0x15 => {
                return Err(DecodeError::UnsupportedFeature("typed function references"));
            }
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
            0xd3..=0xd6 => {
                return Err(DecodeError::UnsupportedFeature(
                    "GC / non-null reference instructions",
                ));
            }

            0xfb => return Err(DecodeError::UnsupportedFeature("WasmGC (0xFB prefix)")),
            0xfc => self.read_fc_instr()?,
            0xfd => return Err(DecodeError::UnsupportedFeature("v128 SIMD (0xFD prefix)")),
            0xfe => return Err(DecodeError::UnsupportedFeature("threads (0xFE prefix)")),

            _ => return Err(DecodeError::InvalidOpcode(op)),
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
}

/// Decodes a single value type byte according to WebAssembly Core 3.0.
pub fn decode_val_type(b: u8) -> Result<ValType, DecodeError> {
    match b {
        0x7f => Ok(ValType::I32),
        0x7e => Ok(ValType::I64),
        0x7d => Ok(ValType::F32),
        0x7c => Ok(ValType::F64),
        0x70 => Ok(ValType::FuncRef),
        0x6f => Ok(ValType::ExternRef),
        0x69 => Ok(ValType::ExnRef),
        0x7b => Err(DecodeError::UnsupportedFeature("v128 SIMD value type")),
        0x63 | 0x64 | 0x6a..=0x6e => Err(DecodeError::UnsupportedFeature(
            "WasmGC / typed reference type",
        )),
        _ => Err(DecodeError::InvalidValType(b)),
    }
}

/// Decodes a reference type byte.
pub fn decode_ref_type(b: u8) -> Result<RefType, DecodeError> {
    match b {
        0x70 => Ok(RefType::FuncRef),
        0x6f => Ok(RefType::ExternRef),
        0x69 => Ok(RefType::ExnRef),
        0x63 | 0x64 | 0x6a..=0x6e => Err(DecodeError::UnsupportedFeature(
            "WasmGC / typed reference type",
        )),
        _ => Err(DecodeError::InvalidRefType(b)),
    }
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
            // Custom section: validate its leading UTF-8 name, ignore payload.
            let mut sr = Reader::with_config(payload, config);
            let _name = sr.read_name()?;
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
            1 => module.types = decode_type_section(&mut sr)?,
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
                module.tags = sr.read_vec(Reader::read_tag_type)?;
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

    if module.functions.len() != module.codes.len() {
        return Err(DecodeError::FunctionCodeCountMismatch {
            functions: module.functions.len(),
            bodies: module.codes.len(),
        });
    }

    Ok(module)
}

fn decode_type_section(r: &mut Reader<'_>) -> Result<Vec<FuncType>, DecodeError> {
    let max_params = r.config.max_params;
    let max_results = r.config.max_results;
    r.read_vec(|r| {
        let form = r.read_u8()?;
        match form {
            0x60 => {
                let params =
                    r.read_vec_bounded(max_params, "function params", Reader::read_val_type)?;
                let results =
                    r.read_vec_bounded(max_results, "function results", Reader::read_val_type)?;
                Ok(FuncType { params, results })
            }
            0x4e | 0x4f | 0x50 | 0x5e | 0x5f => Err(DecodeError::UnsupportedFeature(
                "WasmGC composite/recursive types",
            )),
            _ => Err(DecodeError::InvalidValType(form)),
        }
    })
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
    r.read_vec(|r| {
        let flags = r.read_u32()?;
        match flags {
            0 => {
                let offset = r.read_expr()?;
                let funcs = r.read_vec(Reader::read_u32)?;
                Ok(ElemSegment {
                    elem_type: RefType::FuncRef,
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
                    elem_type: RefType::FuncRef,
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
                    elem_type: RefType::FuncRef,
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
                    elem_type: RefType::FuncRef,
                    mode: ElemMode::Declarative,
                    items: ElemItems::FuncIndices(funcs),
                })
            }
            4 => {
                let offset = r.read_expr()?;
                let exprs = r.read_vec(Reader::read_expr)?;
                Ok(ElemSegment {
                    elem_type: RefType::FuncRef,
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
        assert_eq!(m.types[0].params, vec![ValType::I32, ValType::I32]);
        assert_eq!(m.types[0].results, vec![ValType::I32]);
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

        // SIMD prefix (0xFD) fails explicitly inside function body.
        let simd_fn = &[
            0x00, 0x61, 0x73, 0x6d, 0x01, 0x00, 0x00, 0x00, // header
            0x01, 0x04, 0x01, 0x60, 0x00, 0x00, // () -> ()
            0x03, 0x02, 0x01, 0x00, // func 0
            0x0a, 0x06, 0x01, 0x04, 0x00, 0xfd, 0x00, 0x0b, // body with 0xFD
        ];
        assert!(matches!(
            decode_module(simd_fn),
            Err(DecodeError::UnsupportedFeature("v128 SIMD (0xFD prefix)"))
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
                .contains(&Instr::Select(Some(ValType::FuncRef)))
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

        // Deferred instruction prefixes fail explicitly.
        assert!(matches!(
            Reader::new(&[0xfb, 0x00]).read_instr(),
            Err(DecodeError::UnsupportedFeature(_))
        ));
        assert!(matches!(
            Reader::new(&[0xfe, 0x00]).read_instr(),
            Err(DecodeError::UnsupportedFeature(_))
        ));
        assert_eq!(Reader::new(&[0x08, 0x00]).read_instr(), Ok(Instr::Throw(0)));
        assert_eq!(Reader::new(&[0x0a]).read_instr(), Ok(Instr::ThrowRef));
        assert!(matches!(
            Reader::new(&[0x14, 0x00]).read_instr(),
            Err(DecodeError::UnsupportedFeature(_))
        ));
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
                    elem_type: RefType::FuncRef,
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
}
