use super::{HostCaller, Store};
use crate::binary::{DEFAULT_MAX_MEMORIES, FuncType, HeapType, RefType, ValType};
use crate::fiber::DEFAULT_FIBER_STACK_BYTES;
use crate::gc::{DEFAULT_MAX_GC_BYTES, DEFAULT_MAX_GC_OBJECTS, GcRef, I31};
use crate::memory::MemoryError;
use crate::trap::Trap;
use std::borrow::Cow;
use std::collections::HashMap;
use std::fmt;
use std::sync::Arc;

/// Strongly-typed raw 64-bit WebAssembly ABI slot value used for reference
/// tables and scalar slots.
#[repr(transparent)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct RawVal(pub u64);

impl RawVal {
    /// Zero-initialized numeric slot.
    pub const ZERO: Self = Self(0);

    /// Sentinel value representing a null `funcref`, `externref`, or `exnref` in 64-bit slots.
    pub const NULL_REF: Self = Self(u64::MAX);

    #[inline]
    pub const fn as_u64(self) -> u64 {
        self.0
    }

    #[inline]
    pub const fn is_null_ref(self) -> bool {
        self.0 == Self::NULL_REF.0
    }
}

/// 16-byte aligned ABI slot capable of storing any WebAssembly value including `v128`.
///
/// For all scalar and reference types, the low 64 bits (`lo`) hold the [`RawVal`]
/// representation and `hi` is zero.
#[repr(C, align(16))]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct ValSlot {
    pub lo: u64,
    pub hi: u64,
}

impl ValSlot {
    pub const ZERO: Self = Self { lo: 0, hi: 0 };

    #[inline]
    pub const fn new(lo: u64, hi: u64) -> Self {
        Self { lo, hi }
    }

    #[inline]
    pub const fn from_u64(v: u64) -> Self {
        Self { lo: v, hi: 0 }
    }

    #[inline]
    pub const fn from_raw(raw: RawVal) -> Self {
        Self {
            lo: raw.as_u64(),
            hi: 0,
        }
    }

    #[inline]
    pub const fn from_u128(v: u128) -> Self {
        Self {
            lo: v as u64,
            hi: (v >> 64) as u64,
        }
    }

    #[inline]
    pub const fn as_raw(self) -> RawVal {
        RawVal(self.lo)
    }

    #[inline]
    pub const fn as_u64(self) -> u64 {
        self.lo
    }

    #[inline]
    pub const fn as_u128(self) -> u128 {
        (self.lo as u128) | ((self.hi as u128) << 64)
    }
}

/// Sentinel value representing a null `funcref` or `externref` in 64-bit slots.
pub const NULL_REF: u64 = RawVal::NULL_REF.as_u64();

/// Default per-slice fuel before invoking the preemption hook (if installed).
pub const DEFAULT_FUEL_SLICE: u64 = 250_000;

/// Bytes charged per fuel unit for bulk memory operations and host I/O copies.
pub const FUEL_BYTES_PER_UNIT: usize = 64;

/// Table elements charged per fuel unit for bulk table operations.
pub const FUEL_ELEMS_PER_UNIT: usize = 8;

/// Typed WebAssembly runtime value.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Val {
    I32(i32),
    I64(i64),
    F32(f32),
    F64(f64),
    V128(u128),
    FuncRef(Option<u32>),
    ExternRef(Option<u64>),
    ExnRef(Option<ExnRef>),
    I31(I31),
    GcRef(Option<GcRef>),
}

impl Val {
    /// Returns the WebAssembly default zero/null value for `ty`.
    #[inline]
    pub const fn default_for(ty: ValType) -> Self {
        match ty {
            ValType::I32 => Self::I32(0),
            ValType::I64 => Self::I64(0),
            ValType::F32 => Self::F32(0.0),
            ValType::F64 => Self::F64(0.0),
            ValType::V128 => Self::V128(0),
            ValType::Ref(rt) => match rt.heap {
                HeapType::Func | HeapType::NoFunc => Self::FuncRef(None),
                HeapType::Extern | HeapType::NoExtern => Self::ExternRef(None),
                HeapType::Exn | HeapType::NoExn => Self::ExnRef(None),
                HeapType::Any
                | HeapType::Eq
                | HeapType::I31
                | HeapType::Struct
                | HeapType::Array
                | HeapType::None
                | HeapType::Concrete(_) => Self::GcRef(None),
            },
        }
    }

    pub const fn val_type(self) -> ValType {
        match self {
            Self::I32(_) => ValType::I32,
            Self::I64(_) => ValType::I64,
            Self::F32(_) => ValType::F32,
            Self::F64(_) => ValType::F64,
            Self::V128(_) => ValType::V128,
            Self::FuncRef(_) => ValType::FUNCREF,
            Self::ExternRef(_) => ValType::EXTERNREF,
            Self::ExnRef(_) => ValType::EXNREF,
            Self::I31(_) => ValType::Ref(RefType::new(false, HeapType::I31)),
            Self::GcRef(Some(r)) if r.externalized => ValType::EXTERNREF,
            Self::GcRef(_) => ValType::ANYREF,
        }
    }

    #[inline]
    pub(crate) fn to_raw(self) -> RawVal {
        RawVal(match self {
            Self::I32(v) => u64::from(v as u32),
            Self::I64(v) => v as u64,
            Self::F32(v) => u64::from(v.to_bits()),
            Self::F64(v) => v.to_bits(),
            Self::V128(v) => v as u64,
            Self::FuncRef(Some(idx)) => u64::from(idx),
            Self::FuncRef(None)
            | Self::ExternRef(None)
            | Self::ExnRef(None)
            | Self::GcRef(None) => RawVal::NULL_REF.as_u64(),
            Self::ExternRef(Some(v)) => v,
            Self::ExnRef(Some(exn)) => u64::from(exn.id),
            Self::I31(v) => v.to_raw().as_u64(),
            Self::GcRef(Some(r)) => r.raw.as_u64(),
        })
    }

    #[inline]
    pub fn to_slot(self) -> ValSlot {
        match self {
            Self::V128(v) => ValSlot::from_u128(v),
            other => ValSlot::from_raw(other.to_raw()),
        }
    }

    pub fn as_i31(self) -> Option<I31> {
        match self {
            Self::I31(v) => Some(v),
            _ => None,
        }
    }

    pub fn as_gc_ref(self) -> Option<Option<GcRef>> {
        match self {
            Self::GcRef(r) => Some(r),
            _ => None,
        }
    }

    pub fn as_v128(self) -> Option<u128> {
        match self {
            Self::V128(v) => Some(v),
            _ => None,
        }
    }

    pub fn as_i32(self) -> Option<i32> {
        match self {
            Self::I32(v) => Some(v),
            _ => None,
        }
    }

    pub fn as_i64(self) -> Option<i64> {
        match self {
            Self::I64(v) => Some(v),
            _ => None,
        }
    }

    pub fn as_f32(self) -> Option<f32> {
        match self {
            Self::F32(v) => Some(v),
            _ => None,
        }
    }

    pub fn as_f64(self) -> Option<f64> {
        match self {
            Self::F64(v) => Some(v),
            _ => None,
        }
    }
}

/// Errors returned during module linking and instantiation.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum LinkError {
    MissingImport {
        module: String,
        name: String,
    },
    ImportTypeMismatch {
        module: String,
        name: String,
    },
    UnsupportedImportKind {
        module: String,
        name: String,
    },
    ExportNotFound(String),
    InvalidFuncIndex(u32),
    ArgumentMismatch {
        expected: usize,
        found: usize,
    },
    ResultMismatch {
        expected: usize,
        found: usize,
    },
    ArgumentTypeMismatch {
        index: usize,
        expected: ValType,
        found: ValType,
    },
    InvalidFuncRef {
        index: usize,
        func_idx: u32,
        total_funcs: usize,
    },
    InvalidExternRef {
        index: usize,
    },
    InvalidExnRef {
        index: usize,
    },
    InvalidGcRef {
        index: usize,
    },
    GcQuotaExceeded,
    ReservedModuleName(String),
    Memory(MemoryError),
    Trap(Trap),
}

impl fmt::Display for LinkError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::MissingImport { module, name } => {
                write!(f, "missing import `{module}.{name}`")
            }
            Self::ImportTypeMismatch { module, name } => {
                write!(f, "import `{module}.{name}` signature mismatch")
            }
            Self::UnsupportedImportKind { module, name } => {
                write!(f, "unsupported import kind for `{module}.{name}`")
            }
            Self::ExportNotFound(name) => write!(f, "export `{name}` not found"),
            Self::InvalidFuncIndex(idx) => write!(f, "function index {idx} out of bounds"),
            Self::ArgumentMismatch { expected, found } => {
                write!(f, "expected {expected} arguments, got {found}")
            }
            Self::ResultMismatch { expected, found } => {
                write!(f, "expected {expected} result slots, got {found}")
            }
            Self::ArgumentTypeMismatch {
                index,
                expected,
                found,
            } => write!(
                f,
                "argument {index} type mismatch: expected {expected:?}, got {found:?}"
            ),
            Self::InvalidFuncRef {
                index,
                func_idx,
                total_funcs,
            } => write!(
                f,
                "argument {index} funcref index {func_idx} out of bounds (total functions: {total_funcs})"
            ),
            Self::InvalidExternRef { index } => write!(
                f,
                "argument {index} uses reserved externref null sentinel (u64::MAX)"
            ),
            Self::InvalidExnRef { index } => {
                write!(f, "argument {index} references an unknown exception handle")
            }
            Self::InvalidGcRef { index } => {
                write!(
                    f,
                    "argument {index} references a foreign, stale, or incompatible GC handle"
                )
            }
            Self::GcQuotaExceeded => write!(f, "store WasmGC heap quota exceeded"),
            Self::ReservedModuleName(name) => {
                write!(
                    f,
                    "linked module name `{name}` is reserved for the kernel ABI"
                )
            }
            Self::Memory(e) => write!(f, "{e}"),
            Self::Trap(t) => write!(f, "{t}"),
        }
    }
}

impl std::error::Error for LinkError {}

/// Typed errors returned by [`HostCaller`] guest linear-memory helpers.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GuestMemoryError {
    MissingMemory,
    PointerOverflow,
    OutOfBounds,
    InvalidUtf8,
}

impl fmt::Display for GuestMemoryError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::MissingMemory => write!(f, "no linear memory 0"),
            Self::PointerOverflow => write!(f, "guest pointer arithmetic overflow"),
            Self::OutOfBounds => write!(f, "guest memory access out of bounds"),
            Self::InvalidUtf8 => write!(f, "invalid UTF-8 from guest"),
        }
    }
}

impl std::error::Error for GuestMemoryError {}

#[derive(Clone, Debug, PartialEq, Eq)]
pub(super) enum HostErrorKind {
    Message(Cow<'static, str>),
    Throw(ExnRef),
}

/// Typed error returned by a host import callback to trap the guest with
/// [`Trap::HostError`] or throw a WebAssembly exception (`HostError::throw`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct HostError(HostErrorKind);

impl HostError {
    pub fn new(message: impl Into<Cow<'static, str>>) -> Self {
        Self(HostErrorKind::Message(message.into()))
    }

    /// Throws a WebAssembly exception from a host import callback into the
    /// calling guest, where any enclosing `try_table` may catch it.
    pub const fn throw(exn: ExnRef) -> Self {
        Self(HostErrorKind::Throw(exn))
    }

    /// Returns the thrown [`ExnRef`] if this error represents a thrown exception.
    pub const fn thrown_exception(&self) -> Option<ExnRef> {
        match self.0 {
            HostErrorKind::Throw(exn) => Some(exn),
            HostErrorKind::Message(_) => None,
        }
    }

    pub fn message(&self) -> &str {
        match &self.0 {
            HostErrorKind::Message(s) => s,
            HostErrorKind::Throw(_) => "thrown wasm exception",
        }
    }

    pub fn into_string(self) -> String {
        match self.0 {
            HostErrorKind::Message(s) => s.into_owned(),
            HostErrorKind::Throw(_) => "thrown wasm exception".to_owned(),
        }
    }
}

impl fmt::Display for HostError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.message())
    }
}

impl std::error::Error for HostError {}

impl From<&'static str> for HostError {
    fn from(msg: &'static str) -> Self {
        Self(HostErrorKind::Message(Cow::Borrowed(msg)))
    }
}

impl From<String> for HostError {
    fn from(msg: String) -> Self {
        Self(HostErrorKind::Message(Cow::Owned(msg)))
    }
}

impl From<GuestMemoryError> for HostError {
    fn from(err: GuestMemoryError) -> Self {
        Self(HostErrorKind::Message(Cow::Owned(err.to_string())))
    }
}

/// Opaque handle to a WebAssembly instance living inside a [`Store`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct InstanceId {
    pub(crate) store_id: u64,
    pub(crate) id: u32,
}

/// Opaque handle to a WebAssembly or host function living inside a [`Store`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct FuncHandle {
    pub(crate) store_id: u64,
    pub(crate) id: u32,
}

/// Opaque handle to a linear memory living inside a [`Store`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct MemoryHandle {
    pub(crate) store_id: u64,
    pub(crate) id: u32,
}

/// Opaque handle to a table living inside a [`Store`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct TableHandle {
    pub(crate) store_id: u64,
    pub(crate) id: u32,
}

/// Opaque handle to a global variable living inside a [`Store`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct GlobalHandle {
    pub(crate) store_id: u64,
    pub(crate) id: u32,
}

/// Opaque handle to a WebAssembly exception tag living inside a [`Store`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct TagHandle {
    pub(crate) store_id: u64,
    pub(crate) id: u32,
}

/// Opaque handle to a live WebAssembly exception instance (`exnref`) inside a [`Store`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct ExnRef {
    pub(crate) store_id: u64,
    pub(crate) id: u32,
}

impl ExnRef {
    /// Sentinel handle that matches no live [`Store`].
    pub(crate) const INVALID: Self = Self { store_id: 0, id: 0 };
}

/// Externally linkable WebAssembly entity exported from or allocated in a [`Store`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum ExternVal {
    Func(FuncHandle),
    Table(TableHandle),
    Memory(MemoryHandle),
    Global(GlobalHandle),
    Tag(TagHandle),
}

#[derive(Clone)]
pub(super) enum ImportEntry {
    HostFunc(FuncType, HostCallback),
    Extern(ExternVal),
}

/// Zero-allocation host callback invoked by guest WASM imports.
///
/// Arguments are passed in `args` and results are written directly into the
/// pre-sized `results` slice (initialized to the WebAssembly default values
/// matching the declared result types).
pub type HostCallback =
    Arc<dyn Fn(&mut HostCaller<'_>, &[Val], &mut [Val]) -> Result<(), HostError> + Send + Sync>;

/// Default-deny import table explicitly granted to a sandboxed instance or store.
#[derive(Clone, Default)]
pub struct Imports {
    pub(super) entries: HashMap<String, HashMap<String, ImportEntry>>,
    /// Optional positional import bindings (1-to-1 with `module.imports` order),
    /// allowing duplicate `(module, name)` imports with distinct types/values.
    pub(super) positional: Option<Vec<ImportEntry>>,
}

impl Imports {
    pub fn new() -> Self {
        Self::default()
    }

    /// Registers a typed host function callback under `(module, name)`.
    pub fn add_func<F>(
        &mut self,
        module: impl Into<String>,
        name: impl Into<String>,
        params: Vec<ValType>,
        results: Vec<ValType>,
        func: F,
    ) where
        F: Fn(&mut HostCaller<'_>, &[Val], &mut [Val]) -> Result<(), HostError>
            + Send
            + Sync
            + 'static,
    {
        self.entries.entry(module.into()).or_default().insert(
            name.into(),
            ImportEntry::HostFunc(FuncType { params, results }, Arc::new(func)),
        );
    }

    /// Registers an existing [`Store`] external value under `(module, name)`.
    pub fn add_extern(
        &mut self,
        module: impl Into<String>,
        name: impl Into<String>,
        val: ExternVal,
    ) {
        self.entries
            .entry(module.into())
            .or_default()
            .insert(name.into(), ImportEntry::Extern(val));
    }

    /// Registers a [`FuncHandle`] from a [`Store`] under `(module, name)`.
    pub fn add_func_handle(
        &mut self,
        module: impl Into<String>,
        name: impl Into<String>,
        func: FuncHandle,
    ) {
        self.add_extern(module, name, ExternVal::Func(func));
    }

    /// Registers a [`MemoryHandle`] from a [`Store`] under `(module, name)`.
    pub fn add_memory(
        &mut self,
        module: impl Into<String>,
        name: impl Into<String>,
        mem: MemoryHandle,
    ) {
        self.add_extern(module, name, ExternVal::Memory(mem));
    }

    /// Registers a [`TableHandle`] from a [`Store`] under `(module, name)`.
    pub fn add_table(
        &mut self,
        module: impl Into<String>,
        name: impl Into<String>,
        table: TableHandle,
    ) {
        self.add_extern(module, name, ExternVal::Table(table));
    }

    /// Registers a [`GlobalHandle`] from a [`Store`] under `(module, name)`.
    pub fn add_global(
        &mut self,
        module: impl Into<String>,
        name: impl Into<String>,
        global: GlobalHandle,
    ) {
        self.add_extern(module, name, ExternVal::Global(global));
    }

    /// Registers a [`TagHandle`] from a [`Store`] under `(module, name)`.
    pub fn add_tag(&mut self, module: impl Into<String>, name: impl Into<String>, tag: TagHandle) {
        self.add_extern(module, name, ExternVal::Tag(tag));
    }

    /// Registers every export of `inst` in `store` under `module`.
    pub fn add_instance(&mut self, module: impl Into<String>, store: &Store, inst: InstanceId) {
        let mod_name = module.into();
        let map = self.entries.entry(mod_name).or_default();
        for (name, val) in store.exports(inst) {
            map.insert(name, ImportEntry::Extern(val));
        }
    }

    /// Appends a positional external import binding matching `module.imports` order.
    pub(crate) fn push_positional_extern(&mut self, val: ExternVal) {
        self.positional
            .get_or_insert_with(Vec::new)
            .push(ImportEntry::Extern(val));
    }

    #[inline]
    pub(super) fn get_entry(&self, module: &str, name: &str) -> Option<&ImportEntry> {
        self.entries.get(module)?.get(name)
    }

    #[inline]
    pub(super) fn get_entry_at(
        &self,
        idx: usize,
        module: &str,
        name: &str,
    ) -> Option<&ImportEntry> {
        if let Some(pos) = &self.positional {
            pos.get(idx)
        } else {
            self.get_entry(module, name)
        }
    }
}

/// Default hard cap on total elements across all tables in one [`Store`] / [`Instance`].
pub const DEFAULT_MAX_TABLE_ELEMENTS: u32 = 65_536;

/// Configuration bounds for a sandboxed [`Store`] / [`Instance`].
#[derive(Clone, Copy, Debug)]
pub struct InstanceConfig {
    /// Hard cap on total pages across all linear memories in a store (default: 1024 = 64 MiB).
    pub max_memory_pages: u32,
    /// Hard cap on the number of linear memories per module instance (default: 16).
    pub max_memories: usize,
    /// Hard cap on total elements across all tables in a store (default: 65,536).
    pub max_table_elements: u32,
    /// Hard cap on live WasmGC objects in a store (default: 1,000,000).
    pub max_gc_objects: usize,
    /// Hard cap on live WasmGC heap bytes in a store (default: 64 MiB).
    pub max_gc_bytes: usize,
    /// Usable guest stack size for direct `call` execution (default: 256 KiB).
    pub stack_bytes: usize,
    /// Total execution fuel budget (`u64::MAX` for unlimited).
    pub fuel_budget: u64,
    /// Fuel per preemption slice.
    pub fuel_slice: u64,
    /// Enable automatic background Cranelift OSR on hot baseline T1 loops
    /// (`false` by default for raw `Store::new`, enabled by default on `DomainSpec`).
    pub background_osr: bool,
    /// Slice-size-invariant cumulative T1 loop fuel units before enqueueing a
    /// background OSR entry compile (default: [`DEFAULT_FUEL_SLICE`]).
    pub osr_fuel_threshold: u64,
}

impl Default for InstanceConfig {
    fn default() -> Self {
        Self {
            max_memory_pages: 1024,
            max_memories: DEFAULT_MAX_MEMORIES,
            max_table_elements: DEFAULT_MAX_TABLE_ELEMENTS,
            max_gc_objects: DEFAULT_MAX_GC_OBJECTS,
            max_gc_bytes: DEFAULT_MAX_GC_BYTES,
            stack_bytes: DEFAULT_FIBER_STACK_BYTES,
            fuel_budget: u64::MAX,
            fuel_slice: DEFAULT_FUEL_SLICE,
            background_osr: false,
            osr_fuel_threshold: DEFAULT_FUEL_SLICE,
        }
    }
}
