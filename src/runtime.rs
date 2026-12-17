//! WebAssembly runtime state (`Store`, `VmCtx`, `Instance`, host imports, and helpers).
//!
//! Each [`Store`] owns isolated linear memories, globals, tables, WasmGC heap,
//! and passive data/element segments for its [`InstanceId`]s while sharing
//! immutable compiled machine code via `Arc<CompiledModule>`.

use std::borrow::Cow;
use std::collections::HashMap;
use std::fmt;
use std::ptr;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};

use crate::binary::{
    DEFAULT_MAX_MEMORIES, DataMode, ElemItems, ElemMode, ExportKind, FuncType, GcInstr, GlobalType,
    HeapType, ImportDesc, Instr, Limits, MAX_MEM32_PAGES, MAX_MEM64_PAGES, MemType, PackedType,
    RefType, SimdInstr, TableType, ValType,
};
use crate::compile::{CompiledBacking, CompiledModule};
use crate::fiber::{DEFAULT_FIBER_STACK_BYTES, FiberStack, StackBounds, fiber_switch};
use crate::gc::{
    DEFAULT_MAX_GC_BYTES, DEFAULT_MAX_GC_OBJECTS, GcAllocError, GcArrayData, GcHeap, GcObjKind,
    GcRef, I31, decode_i31, encode_i31, storage_may_hold_gc_ref,
};
use crate::memory::{LinearMemory, MemoryError};
use crate::simd::{rt_simd_binary, rt_simd_shift, rt_simd_unary};
use crate::trap::{
    CodeRange, MemSlab, Trap, TrapCode, TrapFrame, TrapFrameGuard, ensure_thread_alt_stack,
    enter_jit_fn, enter_jit_ret_addr, install_signal_handler, raise_trap, resume_catch,
};
use crate::types::{
    CanonFuncType, CanonHeapType, CanonRefType, CanonStorageType, CanonValType, CanonicalTypeId,
    TypeRegistry,
};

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
enum HostErrorKind {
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

/// Safe view handed to registered host functions when invoked by guest WASM.
///
/// Holds an exclusive borrow of the active [`Store`] alongside the calling
/// instance index so host callbacks can access guest linear memories, charge
/// fuel, allocate exceptions, and (for trusted kernel opcodes) dynamically
/// instantiate validated modules inside the caller's store with zero aliasing.
pub struct HostCaller<'a> {
    store: &'a mut Store,
    caller_inst_id: Option<usize>,
    caller_ctx: *mut VmCtx,
}

/// Table slots registered for exported functions of a dynamically instantiated
/// module inside a domain's [`Store`].
pub(crate) struct DynamicInstResult {
    pub table_addr: Option<u32>,
    pub slots: Vec<u32>,
}

impl<'a> HostCaller<'a> {
    /// Immutable slice over committed bytes of linear memory `mem_idx`.
    #[inline]
    pub fn memory(&self, mem_idx: usize) -> Option<&[u8]> {
        let inst_id = self.caller_inst_id?;
        let addr = *self.store.instances.get(inst_id)?.memory_ids.get(mem_idx)? as usize;
        Some(self.store.memories[addr].mem.as_slice())
    }

    /// Mutable slice over committed bytes of linear memory `mem_idx`.
    #[inline]
    pub fn memory_mut(&mut self, mem_idx: usize) -> Option<&mut [u8]> {
        let inst_id = self.caller_inst_id?;
        let addr = *self.store.instances.get(inst_id)?.memory_ids.get(mem_idx)? as usize;
        Some(self.store.memories[addr].mem.as_mut_slice())
    }

    /// Reads `len` raw bytes from linear memory `0` starting at `ptr`.
    pub(crate) fn read_bytes(&self, ptr: u32, len: usize) -> Result<Vec<u8>, GuestMemoryError> {
        let mem = self.memory(0).ok_or(GuestMemoryError::OutOfBounds)?;
        let start = ptr as usize;
        let end = start
            .checked_add(len)
            .ok_or(GuestMemoryError::OutOfBounds)?;
        mem.get(start..end)
            .map(<[u8]>::to_vec)
            .ok_or(GuestMemoryError::OutOfBounds)
    }

    /// Reads a UTF-8 slice from linear memory `0`.
    pub fn read_str(&self, ptr: u32, len: u32) -> Result<&str, GuestMemoryError> {
        let mem = self.memory(0).ok_or(GuestMemoryError::MissingMemory)?;
        let start = ptr as usize;
        let end = start
            .checked_add(len as usize)
            .ok_or(GuestMemoryError::PointerOverflow)?;
        let bytes = mem.get(start..end).ok_or(GuestMemoryError::OutOfBounds)?;
        std::str::from_utf8(bytes).map_err(|_| GuestMemoryError::InvalidUtf8)
    }

    /// Writes `data` into linear memory `0` at `ptr`, checking bounds.
    pub fn write_bytes(&mut self, ptr: u32, data: &[u8]) -> Result<(), GuestMemoryError> {
        let mem = self.memory_mut(0).ok_or(GuestMemoryError::MissingMemory)?;
        let start = ptr as usize;
        let end = start
            .checked_add(data.len())
            .ok_or(GuestMemoryError::PointerOverflow)?;
        let dst = mem
            .get_mut(start..end)
            .ok_or(GuestMemoryError::OutOfBounds)?;
        dst.copy_from_slice(data);
        Ok(())
    }

    /// Charges `units` of execution fuel from the running store, yielding on
    /// slice exhaustion and trapping with [`Trap::OutOfFuel`] if the budget runs dry.
    pub fn consume_fuel(&mut self, units: u64) -> Result<(), Trap> {
        // SAFETY: `self.store.store_rt` is exclusively borrowed and `self.caller_ctx`
        // is forwarded opaquely only to the optional `fuel_yield_hook`.
        match unsafe { consume_fuel_units_rt(&mut self.store.store_rt, self.caller_ctx, units) } {
            Ok(()) => Ok(()),
            Err(code) => {
                self.store.pending_trap = Some(code);
                Err(code.into_trap(None))
            }
        }
    }

    /// Allocates a new WebAssembly exception in this store with `tag` and `fields`
    /// that the host callback can throw via `Err(HostError::throw(exn))`.
    pub fn new_exception(&mut self, tag: TagHandle, fields: &[Val]) -> Result<ExnRef, LinkError> {
        self.store.new_exception(tag, fields)
    }

    /// Returns the [`TagHandle`] of an existing exception in this store.
    pub fn exception_tag(&self, exn: ExnRef) -> Option<TagHandle> {
        self.store.exception_tag(exn)
    }

    /// Returns the typed payload values of an existing exception in this store.
    pub fn exception_fields(&self, exn: ExnRef) -> Option<Vec<Val>> {
        self.store.exception_fields(exn)
    }

    /// Returns a shared reference to the owning [`Store`].
    #[inline]
    pub fn store(&self) -> &Store {
        self.store
    }

    /// Returns an exclusive reference to the owning [`Store`] (e.g., to trigger
    /// [`Store::collect_gc`] or perform re-entrant guest calls).
    #[inline]
    pub fn store_mut(&mut self) -> &mut Store {
        self.store
    }

    /// Returns the [`InstanceId`] of the guest instance that invoked this host callback.
    #[inline]
    pub fn caller_instance(&self) -> Option<InstanceId> {
        self.caller_inst_id.map(|id| InstanceId {
            store_id: self.store.id,
            id: id as u32,
        })
    }

    /// Returns true if the hosting kernel has requested cancellation of this domain.
    pub(crate) fn is_cancelled(&self) -> bool {
        self.store.store_rt.is_cancelled()
    }

    /// Records a clean `Trap::Cancelled` unwind once this host callback returns.
    pub(crate) fn mark_cancelled(&mut self) {
        self.store.pending_trap = Some(TrapCode::Cancelled);
    }

    /// Records a pending aborting trap code (e.g. `OutOfFuel` / `Cancelled`)
    /// so `rt_call_host` unwinds the domain immediately on return.
    pub(crate) fn set_pending_trap(&mut self, code: TrapCode) {
        self.store.pending_trap = Some(code);
    }

    /// Instantiates `compiled` inside the calling domain's [`Store`], optionally
    /// linking against the calling instance's own exports under `"env"` (when
    /// `link_caller_env` is true; empty imports when false) and registering all
    /// exported functions of the new instance into the caller's exported
    /// `funcref` table (`__indirect_function_table` or first exported `funcref`
    /// table).
    pub(crate) fn instantiate_linked_to_caller(
        &mut self,
        compiled: Arc<CompiledModule>,
        link_caller_env: bool,
        free_slots: &mut Vec<(u32, u32)>,
        funcref_slot_cache: &mut HashMap<(u32, u32), u32>,
    ) -> Result<DynamicInstResult, LinkError> {
        let Some(caller_idx) = self.caller_inst_id else {
            return Err(LinkError::ExportNotFound("caller instance".to_owned()));
        };
        let caller_inst = InstanceId {
            store_id: self.store.id,
            id: caller_idx as u32,
        };

        // Build strictly scoped imports: either caller's own exports under "env"
        // (for trusted self-hosted compiler output) or completely empty imports
        // (`MODULE_INSTANTIATE_NO_ENV`, isolating untrusted user WebAssembly).
        let mut imports = Imports::new();
        if link_caller_env {
            imports.add_instance("env", self.store, caller_inst);
        }

        let res = self.instantiate_with_explicit_imports(
            compiled,
            &imports,
            free_slots,
            funcref_slot_cache,
        )?;
        Ok(DynamicInstResult {
            table_addr: res.table_addr,
            slots: res.func_slots,
        })
    }

    /// Overwrites dynamically registered table slots back to `NULL_REF` on
    /// `OP_MODULE_UNLOAD` so stale indirect calls trap with `UninitializedElement`.
    pub(crate) fn clear_dynamic_table_slots(
        &mut self,
        slots: &[(u32, u32)],
        funcref_slot_cache: &mut HashMap<(u32, u32), u32>,
    ) {
        for &(table_addr, slot_idx) in slots {
            if let Some(tab) = self.store.tables.get_mut(table_addr as usize)
                && let Some(elem) = tab.elems.get_mut(slot_idx as usize)
            {
                if *elem != RawVal::NULL_REF {
                    let func_addr = elem.0 as u32;
                    if funcref_slot_cache.get(&(table_addr, func_addr)) == Some(&slot_idx) {
                        funcref_slot_cache.remove(&(table_addr, func_addr));
                    }
                }
                *elem = RawVal::NULL_REF;
            }
        }
    }

    /// Resolves `table_slot` in the caller's exported `funcref` table to
    /// `(func_addr, result_count)` if the slot is in bounds and non-null.
    pub(crate) fn resolve_caller_table_func(&self, table_slot: u32) -> Option<(u32, usize)> {
        let caller_idx = self.caller_inst_id?;
        let caller_inst = InstanceId {
            store_id: self.store.id,
            id: caller_idx as u32,
        };
        let table_addr = find_caller_funcref_table(self.store, caller_inst)?;
        let tab = self.store.tables.get(table_addr as usize)?;
        let raw = *tab.elems.get(table_slot as usize)?;
        if raw == RawVal::NULL_REF {
            return None;
        }
        let func_addr = raw.0 as u32;
        let entry = self.store.funcs.get(func_addr as usize)?;
        Some((func_addr, entry.canon_ty.results.len()))
    }

    /// Resolves `table_slot` in the caller's exported `funcref` table to a
    /// live store function address.
    pub(crate) fn resolve_caller_funcref_slot(&self, table_slot: u32) -> Option<u32> {
        let (func_addr, _) = self.resolve_caller_table_func(table_slot)?;
        Some(func_addr)
    }

    /// Returns a slot in the caller's exported `funcref` table holding `func_addr`,
    /// using an O(1) cache lookup or registering into a recycled / newly grown
    /// slot within table limits.
    pub(crate) fn register_caller_funcref(
        &mut self,
        func_addr: u32,
        free_slots: &mut Vec<(u32, u32)>,
        funcref_slot_cache: &mut HashMap<(u32, u32), u32>,
    ) -> Result<u32, LinkError> {
        if (func_addr as usize) >= self.store.funcs.len() {
            return Err(LinkError::InvalidFuncIndex(func_addr));
        }
        let Some(caller_idx) = self.caller_inst_id else {
            return Err(LinkError::ExportNotFound("caller instance".to_owned()));
        };
        let caller_inst = InstanceId {
            store_id: self.store.id,
            id: caller_idx as u32,
        };
        let table_addr = find_caller_funcref_table(self.store, caller_inst)
            .ok_or_else(|| LinkError::ExportNotFound("__indirect_function_table".to_owned()))?;
        let target_raw = RawVal(u64::from(func_addr));
        if let Some(&cached_slot) = funcref_slot_cache.get(&(table_addr, func_addr))
            && self.store.tables[table_addr as usize]
                .elems
                .get(cached_slot as usize)
                == Some(&target_raw)
        {
            return Ok(cached_slot);
        }
        if let Some(pos) = free_slots.iter().rposition(|&(t, _)| t == table_addr) {
            let (_, slot_idx) = free_slots.swap_remove(pos);
            let tab = &mut self.store.tables[table_addr as usize];
            tab.elems[slot_idx as usize] = target_raw;
            tab.sync_view();
            funcref_slot_cache.insert((table_addr, func_addr), slot_idx);
            return Ok(slot_idx);
        }
        let tab = &mut self.store.tables[table_addr as usize];
        let new_len = (tab.elems.len() as u64)
            .checked_add(1)
            .ok_or(LinkError::Memory(MemoryError::LimitExceeded))?;
        if new_len > u64::from(u32::MAX) {
            return Err(LinkError::Memory(MemoryError::LimitExceeded));
        }
        if let Some(max) = tab.max
            && new_len > max
        {
            return Err(LinkError::Memory(MemoryError::LimitExceeded));
        }
        let new_total = self
            .store
            .total_table_elements
            .checked_add(1)
            .ok_or(LinkError::Memory(MemoryError::LimitExceeded))?;
        if new_total > self.store.max_table_elements {
            return Err(LinkError::Memory(MemoryError::LimitExceeded));
        }
        tab.elems
            .try_reserve(1)
            .map_err(|_| LinkError::Memory(MemoryError::LimitExceeded))?;
        let slot_idx = tab.elems.len() as u32;
        tab.elems.push(target_raw);
        self.store.total_table_elements += 1;
        tab.sync_view();
        self.store.sync_runtime_pointers();
        funcref_slot_cache.insert((table_addr, func_addr), slot_idx);
        Ok(slot_idx)
    }

    /// Invokes a function in the caller's [`Store`] by `func_addr`, clearing
    /// any caught non-fatal `pending_trap` before returning so the outer caller
    /// can observe the error cleanly.
    pub(crate) fn call_func_by_addr(
        &mut self,
        func_addr: u32,
        args: &[Val],
    ) -> Result<Vec<Val>, LinkError> {
        let handle = FuncHandle {
            store_id: self.store.id,
            id: func_addr,
        };
        let res = self.store.call_func(handle, args);
        if res.is_err() {
            self.store.pending_trap = None;
        }
        res
    }

    /// Returns the caller's [`InstanceId`] inside the current [`Store`].
    #[inline]
    pub(crate) fn caller_instance_id(&self) -> Option<InstanceId> {
        let id = self.caller_inst_id? as u32;
        Some(InstanceId {
            store_id: self.store.id,
            id,
        })
    }

    /// Reads bytes from a specific [`InstanceId`]'s memory 0 (used by re-entrant
    /// JS-import trampolines targeting the JS host instance rather than the child Wasm instance).
    pub(crate) fn read_instance_memory0(
        &self,
        inst: InstanceId,
        offset: u32,
        len: usize,
    ) -> Option<Vec<u8>> {
        let mem_addr = *self
            .store
            .instances
            .get(inst.id as usize)?
            .memory_ids
            .first()?;
        let data = self.store.memories.get(mem_addr as usize)?.mem.as_slice();
        let start = offset as usize;
        let end = start.checked_add(len)?;
        data.get(start..end).map(<[u8]>::to_vec)
    }

    /// Writes bytes into a specific [`InstanceId`]'s memory 0.
    pub(crate) fn write_instance_memory0(
        &mut self,
        inst: InstanceId,
        offset: u32,
        bytes: &[u8],
    ) -> bool {
        let Some(mem_addr) = self
            .store
            .instances
            .get(inst.id as usize)
            .and_then(|i| i.memory_ids.first().copied())
        else {
            return false;
        };
        let Some(mem_ent) = self.store.memories.get_mut(mem_addr as usize) else {
            return false;
        };
        let data = mem_ent.mem.as_mut_slice();
        let start = offset as usize;
        let Some(end) = start.checked_add(bytes.len()) else {
            return false;
        };
        if let Some(dst) = data.get_mut(start..end) {
            dst.copy_from_slice(bytes);
            true
        } else {
            false
        }
    }

    /// Resolves an exported function name on `inst` to its store `func_addr`.
    pub(crate) fn resolve_instance_export_func(&self, inst: InstanceId, name: &str) -> Option<u32> {
        match self.store.export(inst, name)? {
            ExternVal::Func(h) => Some(h.id),
            _ => None,
        }
    }

    /// Registers `func_addr` into a specific `target_inst`'s exported `funcref` table.
    pub(crate) fn register_funcref_in_instance(
        &mut self,
        target_inst: InstanceId,
        func_addr: u32,
        free_slots: &mut Vec<(u32, u32)>,
        funcref_slot_cache: &mut HashMap<(u32, u32), u32>,
    ) -> Result<u32, LinkError> {
        let saved = self.caller_inst_id;
        self.caller_inst_id = Some(target_inst.id as usize);
        let res = self.register_caller_funcref(func_addr, free_slots, funcref_slot_cache);
        self.caller_inst_id = saved;
        res
    }

    /// Resolves `table_slot` in a specific `target_inst`'s exported `funcref` table.
    pub(crate) fn resolve_funcref_in_instance(
        &self,
        target_inst: InstanceId,
        table_slot: u32,
    ) -> Option<u32> {
        let table_addr = find_caller_funcref_table(self.store, target_inst)?;
        let tab = self.store.tables.get(table_addr as usize)?;
        let raw = *tab.elems.get(table_slot as usize)?;
        if raw == RawVal::NULL_REF {
            return None;
        }
        let func_addr = raw.0 as u32;
        if (func_addr as usize) < self.store.funcs.len() {
            Some(func_addr)
        } else {
            None
        }
    }

    /// Returns `(table_addr, params, results)` for a live function in caller's `funcref` table.
    pub(crate) fn table_func_sig(
        &self,
        table_slot: u32,
    ) -> Option<(u32, Vec<ValType>, Vec<ValType>)> {
        let caller_idx = self.caller_inst_id?;
        let caller_inst = InstanceId {
            store_id: self.store.id,
            id: caller_idx as u32,
        };
        let table_addr = find_caller_funcref_table(self.store, caller_inst)?;
        let (func_addr, _) = self.resolve_caller_table_func(table_slot)?;
        let entry = self.store.funcs.get(func_addr as usize)?;
        Some((
            table_addr,
            entry.ty.params.clone(),
            entry.ty.results.clone(),
        ))
    }

    /// Allocates a standalone dynamic linear memory in the caller's `Store`.
    pub(crate) fn create_dynamic_memory(
        &mut self,
        initial: u32,
        max: Option<u32>,
    ) -> Result<MemoryHandle, LinkError> {
        let h = self.store.new_memory(crate::binary::MemType {
            limits: crate::binary::Limits {
                min: u64::from(initial),
                max: max.map(u64::from),
                is_64: false,
            },
        })?;
        self.store.sync_runtime_pointers();
        Ok(h)
    }

    pub(crate) fn dynamic_memory_pages(&self, h: MemoryHandle) -> Option<u32> {
        if h.store_id != self.store.id {
            return None;
        }
        let ent = self.store.memories.get(h.id as usize)?;
        Some(ent.mem.pages() as u32)
    }

    pub(crate) fn grow_dynamic_memory(
        &mut self,
        h: MemoryHandle,
        delta: u32,
    ) -> Result<u32, LinkError> {
        if h.store_id != self.store.id {
            return Err(LinkError::Memory(MemoryError::LimitExceeded));
        }
        let ent = self
            .store
            .memories
            .get_mut(h.id as usize)
            .ok_or(LinkError::Memory(MemoryError::LimitExceeded))?;
        let old = ent.mem.pages() as u32;
        let new_total = self
            .store
            .total_memory_pages
            .checked_add(delta)
            .ok_or(LinkError::Memory(MemoryError::LimitExceeded))?;
        if new_total > self.store.max_memory_pages {
            return Err(LinkError::Memory(MemoryError::LimitExceeded));
        }
        ent.mem
            .grow(u64::from(delta))
            .ok_or(LinkError::Memory(MemoryError::LimitExceeded))?;
        ent.view.base = ent.mem.base_ptr();
        ent.view.byte_len = ent.mem.byte_len();
        self.store.total_memory_pages = new_total;
        self.store.sync_runtime_pointers();
        Ok(old)
    }

    pub(crate) fn read_dynamic_memory(
        &self,
        h: MemoryHandle,
        offset: usize,
        len: usize,
    ) -> Option<Vec<u8>> {
        if h.store_id != self.store.id {
            return None;
        }
        let data = self.store.memories.get(h.id as usize)?.mem.as_slice();
        let end = offset.checked_add(len)?;
        data.get(offset..end).map(<[u8]>::to_vec)
    }

    pub(crate) fn write_dynamic_memory(
        &mut self,
        h: MemoryHandle,
        offset: usize,
        src: &[u8],
    ) -> bool {
        if h.store_id != self.store.id {
            return false;
        }
        let Some(ent) = self.store.memories.get_mut(h.id as usize) else {
            return false;
        };
        let data = ent.mem.as_mut_slice();
        let Some(end) = offset.checked_add(src.len()) else {
            return false;
        };
        if let Some(dst) = data.get_mut(offset..end) {
            dst.copy_from_slice(src);
            true
        } else {
            false
        }
    }

    pub(crate) fn create_dynamic_table(
        &mut self,
        elem_type: RefType,
        initial: u32,
        max: Option<u32>,
        init: Val,
    ) -> Result<TableHandle, LinkError> {
        let h = self.store.new_table(
            crate::binary::TableType {
                elem_type,
                limits: crate::binary::Limits {
                    min: u64::from(initial),
                    max: max.map(u64::from),
                    is_64: false,
                },
            },
            init,
        )?;
        self.store.sync_runtime_pointers();
        Ok(h)
    }

    pub(crate) fn dynamic_table_len(&self, h: TableHandle) -> Option<u32> {
        if h.store_id != self.store.id {
            return None;
        }
        Some(self.store.tables.get(h.id as usize)?.elems.len() as u32)
    }

    pub(crate) fn dynamic_table_get(&self, h: TableHandle, idx: u32) -> Result<Val, LinkError> {
        if h.store_id != self.store.id {
            return Err(LinkError::Memory(MemoryError::LimitExceeded));
        }
        let tab = self
            .store
            .tables
            .get(h.id as usize)
            .ok_or(LinkError::Memory(MemoryError::LimitExceeded))?;
        let raw = *tab
            .elems
            .get(idx as usize)
            .ok_or(LinkError::Trap(Trap::UndefinedElement))?;
        Ok(self.store.slot_to_val(
            CanonValType::Ref(tab.canon_elem_type),
            ValSlot::from_raw(raw),
        ))
    }

    pub(crate) fn dynamic_table_set(
        &mut self,
        h: TableHandle,
        idx: u32,
        val: Val,
    ) -> Result<(), LinkError> {
        if h.store_id != self.store.id {
            return Err(LinkError::Memory(MemoryError::LimitExceeded));
        }
        let (elem_type, canon_rt, len) = {
            let tab = self
                .store
                .tables
                .get(h.id as usize)
                .ok_or(LinkError::Memory(MemoryError::LimitExceeded))?;
            (tab.elem_type, tab.canon_elem_type, tab.elems.len())
        };
        if (idx as usize) >= len {
            return Err(LinkError::Trap(Trap::UndefinedElement));
        }
        self.store.validate_val_canon(
            0,
            val,
            CanonValType::Ref(canon_rt),
            ValType::from_ref_type(elem_type),
        )?;
        let raw = self.store.val_to_slot_checked(val)?.as_raw();
        let tab = &mut self.store.tables[h.id as usize];
        tab.elems[idx as usize] = raw;
        Ok(())
    }

    pub(crate) fn dynamic_table_grow(
        &mut self,
        h: TableHandle,
        delta: u32,
        init: Val,
    ) -> Result<u32, LinkError> {
        if h.store_id != self.store.id {
            return Err(LinkError::Memory(MemoryError::LimitExceeded));
        }
        let (elem_type, canon_rt, old_len, max) = {
            let tab = self
                .store
                .tables
                .get(h.id as usize)
                .ok_or(LinkError::Memory(MemoryError::LimitExceeded))?;
            (tab.elem_type, tab.canon_elem_type, tab.elems.len(), tab.max)
        };
        self.store.validate_val_canon(
            0,
            init,
            CanonValType::Ref(canon_rt),
            ValType::from_ref_type(elem_type),
        )?;
        let new_len = (old_len as u64)
            .checked_add(u64::from(delta))
            .ok_or(LinkError::Memory(MemoryError::LimitExceeded))?;
        if new_len > u64::from(u32::MAX) || max.is_some_and(|m| new_len > m) {
            return Err(LinkError::Memory(MemoryError::LimitExceeded));
        }
        let new_total = self
            .store
            .total_table_elements
            .checked_add(delta)
            .ok_or(LinkError::Memory(MemoryError::LimitExceeded))?;
        if new_total > self.store.max_table_elements {
            return Err(LinkError::Memory(MemoryError::LimitExceeded));
        }
        let raw = self.store.val_to_slot_checked(init)?.as_raw();
        let tab = &mut self.store.tables[h.id as usize];
        tab.elems
            .try_reserve(delta as usize)
            .map_err(|_| LinkError::Memory(MemoryError::LimitExceeded))?;
        tab.elems.resize(new_len as usize, raw);
        tab.sync_view();
        self.store.total_table_elements = new_total;
        self.store.sync_runtime_pointers();
        Ok(old_len as u32)
    }

    pub(crate) fn create_dynamic_global(
        &mut self,
        ty: crate::binary::GlobalType,
        init: Val,
    ) -> Result<GlobalHandle, LinkError> {
        self.store.new_global(ty, init)
    }

    pub(crate) fn dynamic_global_get(&self, h: GlobalHandle) -> Option<Val> {
        self.store.get_global(h)
    }

    pub(crate) fn dynamic_global_set(
        &mut self,
        h: GlobalHandle,
        val: Val,
    ) -> Result<(), LinkError> {
        self.store.set_global(h, val)
    }

    pub(crate) fn register_dynamic_host_func(
        &mut self,
        ty: FuncType,
        cb: HostCallback,
    ) -> Result<FuncHandle, LinkError> {
        self.store.register_host_func(ty, cb)
    }

    /// Estimates fuel proportional to the mark-and-sweep work performed by
    /// `collect_live_externref_ids` (GC heap slots, tables, globals, passive
    /// element segments, and exception slots).
    pub(crate) fn gc_work_fuel(&self) -> u64 {
        let gc_slots = self.store.gc.slot_count() as u64;
        let table_elems = u64::from(self.store.total_table_elements);
        let globals = self.store.globals.len() as u64;
        let exns = self.store.exns.slots.len() as u64;
        let passive_elems: u64 = self
            .store
            .instances
            .iter()
            .flat_map(|inst| inst.elem_segments.iter().flatten())
            .map(|seg| seg.len() as u64)
            .sum();
        let unit = FUEL_ELEMS_PER_UNIT as u64;
        16u64
            .saturating_add(gc_slots.div_ceil(unit))
            .saturating_add(table_elems.div_ceil(unit))
            .saturating_add(globals.div_ceil(unit))
            .saturating_add(exns.div_ceil(unit))
            .saturating_add(passive_elems.div_ceil(unit))
    }

    /// Runs a WasmGC collection on the domain's `Store` and returns all live
    /// boxed host `externref` `u64` payloads (for cross-store JS reclamation).
    pub(crate) fn collect_live_externref_ids(&mut self) -> Vec<u64> {
        self.store.collect_gc();
        self.store.gc.live_host_extern_ids()
    }

    /// Releases a standalone dynamic linear memory's backing pages and slab
    /// when no `InstanceState` in the store references it.
    pub(crate) fn release_dynamic_memory(&mut self, h: MemoryHandle) {
        if h.store_id != self.store.id {
            return;
        }
        if self
            .store
            .instances
            .iter()
            .any(|inst| inst.memory_ids.contains(&h.id))
        {
            return;
        }
        let Some(ent) = self.store.memories.get_mut(h.id as usize) else {
            return;
        };
        let pages = ent.mem.pages() as u32;
        let slab_start = ent.mem.base_ptr() as u64;
        let slab_end = slab_start.saturating_add(ent.mem.slab_len() as u64);
        ent.mem.release();
        ent.view = MemoryView {
            base: ptr::null_mut(),
            byte_len: 0,
        };
        if slab_start != 0
            && let Some(pos) = self
                .store
                .mem_slabs
                .iter()
                .position(|s| s.start == slab_start && s.end == slab_end)
        {
            self.store.mem_slabs.swap_remove(pos);
        }
        self.store.total_memory_pages = self.store.total_memory_pages.saturating_sub(pages);
        self.store.sync_runtime_pointers();
    }

    /// Releases a standalone dynamic table's element storage and quota when no
    /// `InstanceState` in the store references it.
    pub(crate) fn release_dynamic_table(&mut self, h: TableHandle) {
        if h.store_id != self.store.id {
            return;
        }
        if self
            .store
            .instances
            .iter()
            .any(|inst| inst.table_ids.contains(&h.id))
        {
            return;
        }
        let Some(tab) = self.store.tables.get_mut(h.id as usize) else {
            return;
        };
        let elems = tab.elems.len() as u32;
        tab.elems = Vec::new();
        tab.sync_view();
        self.store.total_table_elements = self.store.total_table_elements.saturating_sub(elems);
        self.store.sync_runtime_pointers();
    }

    /// Clears a standalone dynamic global's value slot (releasing any GC ref or
    /// externref it holds) when no `InstanceState` in the store references it.
    pub(crate) fn release_dynamic_global(&mut self, h: GlobalHandle) {
        if h.store_id != self.store.id {
            return;
        }
        if self
            .store
            .instances
            .iter()
            .any(|inst| inst.global_ids.contains(&h.id))
        {
            return;
        }
        if let Some(g) = self.store.globals.get_mut(h.id as usize) {
            g.val = ValSlot::ZERO;
        }
    }

    /// Instantiates `compiled` with explicit `Imports` (for `WASM_CTL_INSTANTIATE`),
    /// registering exported functions into caller's `__indirect_function_table`
    /// and returning all exports (`Func` slot, `Memory`, `Table`, `Global`) in order.
    pub(crate) fn instantiate_with_explicit_imports(
        &mut self,
        compiled: Arc<CompiledModule>,
        imports: &Imports,
        free_slots: &mut Vec<(u32, u32)>,
        funcref_slot_cache: &mut HashMap<(u32, u32), u32>,
    ) -> Result<DynamicExplicitInstResult, LinkError> {
        let Some(caller_idx) = self.caller_inst_id else {
            return Err(LinkError::ExportNotFound("caller instance".to_owned()));
        };
        let caller_inst = InstanceId {
            store_id: self.store.id,
            id: caller_idx as u32,
        };
        let num_exported_funcs = compiled.exported_func_count();
        let target_table_addr = if num_exported_funcs > 0 {
            let addr = find_caller_funcref_table(self.store, caller_inst)
                .ok_or_else(|| LinkError::ExportNotFound("__indirect_function_table".to_owned()))?;
            Some(addr)
        } else {
            None
        };

        let new_inst = self.store.instantiate_unstarted(compiled, imports)?;
        if let Err(trap) = self.store.run_start(new_inst) {
            return Err(LinkError::Trap(trap));
        }

        let raw_exports: Vec<ExternVal> = self
            .store
            .exports(new_inst)
            .into_iter()
            .map(|(_, ev)| ev)
            .collect();
        let mut func_slots = Vec::new();
        let mut exports = Vec::with_capacity(raw_exports.len());

        if let Some(table_addr) = target_table_addr {
            let exported_func_count = raw_exports
                .iter()
                .filter(|ev| matches!(ev, ExternVal::Func(_)))
                .count();
            let reusable = free_slots.iter().filter(|&&(t, _)| t == table_addr).count();
            let growth_needed = exported_func_count.saturating_sub(reusable);
            if growth_needed > 0 {
                let tab = &mut self.store.tables[table_addr as usize];
                let new_len = (tab.elems.len() as u64)
                    .checked_add(growth_needed as u64)
                    .ok_or(LinkError::Memory(MemoryError::LimitExceeded))?;
                if new_len > u64::from(u32::MAX) || tab.max.is_some_and(|m| new_len > m) {
                    return Err(LinkError::Memory(MemoryError::LimitExceeded));
                }
                let growth_u32 = u32::try_from(growth_needed)
                    .map_err(|_| LinkError::Memory(MemoryError::LimitExceeded))?;
                let new_total = self
                    .store
                    .total_table_elements
                    .checked_add(growth_u32)
                    .ok_or(LinkError::Memory(MemoryError::LimitExceeded))?;
                if new_total > self.store.max_table_elements {
                    return Err(LinkError::Memory(MemoryError::LimitExceeded));
                }
                tab.elems
                    .try_reserve(growth_needed)
                    .map_err(|_| LinkError::Memory(MemoryError::LimitExceeded))?;
            }
            let tab = &mut self.store.tables[table_addr as usize];
            for ev in raw_exports {
                match ev {
                    ExternVal::Func(h) => {
                        let slot_idx = if let Some(pos) =
                            free_slots.iter().rposition(|&(t, _)| t == table_addr)
                        {
                            let (_, slot_idx) = free_slots.swap_remove(pos);
                            tab.elems[slot_idx as usize] = RawVal(u64::from(h.id));
                            slot_idx
                        } else {
                            let slot_idx = tab.elems.len() as u32;
                            tab.elems.push(RawVal(u64::from(h.id)));
                            self.store.total_table_elements += 1;
                            slot_idx
                        };
                        funcref_slot_cache
                            .entry((table_addr, h.id))
                            .or_insert(slot_idx);
                        func_slots.push(slot_idx);
                        exports.push(DynamicExportItem::FuncSlot(slot_idx));
                    }
                    ExternVal::Memory(h) => exports.push(DynamicExportItem::Memory(h)),
                    ExternVal::Table(h) => exports.push(DynamicExportItem::Table(h)),
                    ExternVal::Global(h) => exports.push(DynamicExportItem::Global(h)),
                    ExternVal::Tag(_) => exports.push(DynamicExportItem::Unsupported),
                }
            }
            tab.sync_view();
        } else {
            for ev in raw_exports {
                match ev {
                    ExternVal::Memory(h) => exports.push(DynamicExportItem::Memory(h)),
                    ExternVal::Table(h) => exports.push(DynamicExportItem::Table(h)),
                    ExternVal::Global(h) => exports.push(DynamicExportItem::Global(h)),
                    ExternVal::Func(_) | ExternVal::Tag(_) => {
                        exports.push(DynamicExportItem::Unsupported)
                    }
                }
            }
        }

        self.store.sync_runtime_pointers();
        Ok(DynamicExplicitInstResult {
            table_addr: target_table_addr,
            func_slots,
            exports,
        })
    }
}

pub(crate) enum DynamicExportItem {
    FuncSlot(u32),
    Memory(MemoryHandle),
    Table(TableHandle),
    Global(GlobalHandle),
    Unsupported,
}

pub(crate) struct DynamicExplicitInstResult {
    pub(crate) table_addr: Option<u32>,
    pub(crate) func_slots: Vec<u32>,
    pub(crate) exports: Vec<DynamicExportItem>,
}

/// Finds the caller instance's exported `funcref` table, preferring
/// `"__indirect_function_table"` and falling back to its first exported `FuncRef` table.
fn find_caller_funcref_table(store: &Store, caller_inst: InstanceId) -> Option<u32> {
    if let Some(ExternVal::Table(h)) = store.export(caller_inst, "__indirect_function_table")
        && store
            .tables
            .get(h.id as usize)
            .is_some_and(|t| t.elem_type == RefType::FUNCREF)
    {
        return Some(h.id);
    }
    for (_, ev) in store.exports(caller_inst) {
        if let ExternVal::Table(h) = ev
            && store
                .tables
                .get(h.id as usize)
                .is_some_and(|t| t.elem_type == RefType::FUNCREF)
        {
            return Some(h.id);
        }
    }
    None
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
enum ImportEntry {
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
    entries: HashMap<String, HashMap<String, ImportEntry>>,
    /// Optional positional import bindings (1-to-1 with `module.imports` order),
    /// allowing duplicate `(module, name)` imports with distinct types/values.
    positional: Option<Vec<ImportEntry>>,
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
    fn get_entry(&self, module: &str, name: &str) -> Option<&ImportEntry> {
        self.entries.get(module)?.get(name)
    }

    #[inline]
    fn get_entry_at(&self, idx: usize, module: &str, name: &str) -> Option<&ImportEntry> {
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
        }
    }
}

/// ABI-stable per-table element pointer/length descriptor exposed to JIT code
/// for inline `call_indirect` bounds and element checks.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub(crate) struct TableView {
    pub ptr: *const RawVal,
    pub len: usize,
}

/// ABI-stable 32-byte store function entry exposed to JIT code for inline
/// `call_indirect` canonical type verification and direct WASM dispatch.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub(crate) struct FuncTableEntry {
    pub entry_ptr: *const u8,
    pub vmctx: *mut VmCtx,
    pub mem0_base: *mut u8,
    pub store_type_id: u32,
    pub _pad: u32,
}

const _: () = {
    assert!(std::mem::size_of::<FuncTableEntry>() == 32);
};

/// Runtime table storage for a single WebAssembly table.
pub struct Table {
    pub elem_type: RefType,
    pub(crate) canon_elem_type: CanonRefType,
    pub is_64: bool,
    pub max: Option<u64>,
    pub elems: Vec<RawVal>,
    /// Address-stable descriptor synced whenever `elems` is allocated or grown.
    pub(crate) view: Box<TableView>,
}

impl Table {
    fn new(
        elem_type: RefType,
        canon_elem_type: CanonRefType,
        is_64: bool,
        max: Option<u64>,
        elems: Vec<RawVal>,
    ) -> Self {
        let view = Box::new(TableView {
            ptr: elems.as_ptr(),
            len: elems.len(),
        });
        Self {
            elem_type,
            canon_elem_type,
            is_64,
            max,
            elems,
            view,
        }
    }

    #[inline]
    fn sync_view(&mut self) {
        self.view.ptr = self.elems.as_ptr();
        self.view.len = self.elems.len();
    }
}

/// ABI-stable per-memory pointer/size descriptor exposed to JIT code.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub(crate) struct MemoryView {
    pub base: *mut u8,
    pub byte_len: usize,
}

/// Store-owned linear memory at a stable heap address so `MemoryView` pointers
/// shared across linked instances never dangle.
#[repr(C)]
struct MemoryEntity {
    view: MemoryView,
    mem: LinearMemory,
    is_64: bool,
    declared_max: Option<u64>,
}

/// Store-owned global variable at a stable heap address so `*mut ValSlot`
/// pointers shared across linked instances never dangle.
#[repr(C)]
struct GlobalEntity {
    val: ValSlot,
    ty: GlobalType,
    canon_val_type: CanonValType,
}

/// Resolved cross-instance or host call target stored in `VmCtx::import_targets`
/// and `StoreRuntime::indirect_target`.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub(crate) struct ResolvedFunc {
    /// Executable entry point (`null` for host callbacks).
    pub entry_ptr: *const u8,
    /// Callee `VmCtx` (`null` for host callbacks).
    pub vmctx: *mut VmCtx,
    /// Callee memory 0 base pointer (`null` if none or host callback).
    pub mem0_base: *mut u8,
    /// Store-wide `FuncHandle` address (used to dispatch host callbacks).
    pub func_addr: u64,
}

impl ResolvedFunc {
    const fn null() -> Self {
        Self {
            entry_ptr: ptr::null(),
            vmctx: ptr::null_mut(),
            mem0_base: ptr::null_mut(),
            func_addr: 0,
        }
    }
}

/// ABI-stable table of native runtime helper function pointers exposed to
/// 100% position-independent (PIC) JIT and AOT machine code via [`VmCtx::helpers`].
#[repr(C)]
pub(crate) struct RuntimeHelpers {
    pub trap: unsafe extern "C" fn(*mut VmCtx, u64) -> !,
    pub fuel_check: unsafe extern "C" fn(*mut VmCtx) -> u64,
    pub call_host: unsafe extern "C" fn(*mut VmCtx, u32, u64, u64, u32) -> u64,
    pub throw: unsafe extern "C" fn(*mut VmCtx, u32, u64, u64) -> !,
    pub throw_ref: unsafe extern "C" fn(*mut VmCtx, u64, u64, u64) -> !,
    pub resolve_indirect: unsafe extern "C" fn(*mut VmCtx, u32, u64, u32),
    pub memory_size: unsafe extern "C" fn(*mut VmCtx, u32) -> u64,
    pub memory_grow: unsafe extern "C" fn(*mut VmCtx, u32, u64) -> i64,
    pub memory_copy: unsafe extern "C" fn(*mut VmCtx, u32, u32, u64, u64, u64),
    pub memory_fill: unsafe extern "C" fn(*mut VmCtx, u32, u64, u32, u64),
    pub memory_init: unsafe extern "C" fn(*mut VmCtx, u32, u32, u64, u32, u32),
    pub data_drop: unsafe extern "C" fn(*mut VmCtx, u32),
    pub table_get: unsafe extern "C" fn(*mut VmCtx, u32, u64) -> u64,
    pub table_set: unsafe extern "C" fn(*mut VmCtx, u32, u64, u64),
    pub table_size: unsafe extern "C" fn(*mut VmCtx, u32) -> u64,
    pub table_grow: unsafe extern "C" fn(*mut VmCtx, u32, u64, u64) -> i64,
    pub table_fill: unsafe extern "C" fn(*mut VmCtx, u32, u64, u64, u64),
    pub table_copy: unsafe extern "C" fn(*mut VmCtx, u32, u32, u64, u64, u64),
    pub table_init: unsafe extern "C" fn(*mut VmCtx, u32, u32, u64, u32, u32),
    pub elem_drop: unsafe extern "C" fn(*mut VmCtx, u32),
    pub f32_min: extern "C" fn(u32, u32) -> u32,
    pub f32_max: extern "C" fn(u32, u32) -> u32,
    pub f64_min: extern "C" fn(u64, u64) -> u64,
    pub f64_max: extern "C" fn(u64, u64) -> u64,
    pub i32_trunc_f32_s: unsafe extern "C" fn(*mut VmCtx, u32) -> u32,
    pub i32_trunc_f32_u: unsafe extern "C" fn(*mut VmCtx, u32) -> u32,
    pub i32_trunc_f64_s: unsafe extern "C" fn(*mut VmCtx, u64) -> u32,
    pub i32_trunc_f64_u: unsafe extern "C" fn(*mut VmCtx, u64) -> u32,
    pub i64_trunc_f32_s: unsafe extern "C" fn(*mut VmCtx, u32) -> u64,
    pub i64_trunc_f32_u: unsafe extern "C" fn(*mut VmCtx, u32) -> u64,
    pub i64_trunc_f64_s: unsafe extern "C" fn(*mut VmCtx, u64) -> u64,
    pub i64_trunc_f64_u: unsafe extern "C" fn(*mut VmCtx, u64) -> u64,
    pub i32_trunc_sat_f32_s: extern "C" fn(u32) -> u32,
    pub i32_trunc_sat_f32_u: extern "C" fn(u32) -> u32,
    pub i32_trunc_sat_f64_s: extern "C" fn(u64) -> u32,
    pub i32_trunc_sat_f64_u: extern "C" fn(u64) -> u32,
    pub i64_trunc_sat_f32_s: extern "C" fn(u32) -> u64,
    pub i64_trunc_sat_f32_u: extern "C" fn(u32) -> u64,
    pub i64_trunc_sat_f64_s: extern "C" fn(u64) -> u64,
    pub i64_trunc_sat_f64_u: extern "C" fn(u64) -> u64,
    pub f32_convert_i64_u: extern "C" fn(u64) -> u32,
    pub f64_convert_i64_u: extern "C" fn(u64) -> u64,
    pub simd_unary: unsafe extern "C" fn(u32, *const u8, *mut u8),
    pub simd_binary: unsafe extern "C" fn(u32, *const u8, *const u8, *mut u8),
    pub simd_shift: unsafe extern "C" fn(u32, *const u8, u32, *mut u8),
    pub resolve_call_ref: unsafe extern "C" fn(*mut VmCtx, u64),
    pub gc_struct_new: unsafe extern "C" fn(*mut VmCtx, u32) -> u64,
    pub gc_struct_new_default: unsafe extern "C" fn(*mut VmCtx, u32) -> u64,
    pub gc_struct_get: unsafe extern "C" fn(*mut VmCtx, u64, u32, u32) -> u64,
    pub gc_struct_get_s: unsafe extern "C" fn(*mut VmCtx, u64, u32, u32) -> u64,
    pub gc_struct_get_u: unsafe extern "C" fn(*mut VmCtx, u64, u32, u32) -> u64,
    pub gc_struct_set: unsafe extern "C" fn(*mut VmCtx, u64, u32, u32, u64),
    pub gc_array_new: unsafe extern "C" fn(*mut VmCtx, u32, u32) -> u64,
    pub gc_array_new_default: unsafe extern "C" fn(*mut VmCtx, u32, u32) -> u64,
    pub gc_array_new_fixed: unsafe extern "C" fn(*mut VmCtx, u32, u32) -> u64,
    pub gc_array_new_data: unsafe extern "C" fn(*mut VmCtx, u32, u32, u32, u32) -> u64,
    pub gc_array_new_elem: unsafe extern "C" fn(*mut VmCtx, u32, u32, u32, u32) -> u64,
    pub gc_array_get: unsafe extern "C" fn(*mut VmCtx, u64, u32, u32) -> u64,
    pub gc_array_get_s: unsafe extern "C" fn(*mut VmCtx, u64, u32, u32) -> u64,
    pub gc_array_get_u: unsafe extern "C" fn(*mut VmCtx, u64, u32, u32) -> u64,
    pub gc_array_set: unsafe extern "C" fn(*mut VmCtx, u64, u32, u32, u64),
    pub gc_array_len: unsafe extern "C" fn(*mut VmCtx, u64) -> u64,
    pub gc_array_fill: unsafe extern "C" fn(*mut VmCtx, u64, u32, u32, u32),
    pub gc_array_copy: unsafe extern "C" fn(*mut VmCtx, u64, u32, u64, u32, u32),
    pub gc_array_init_data: unsafe extern "C" fn(*mut VmCtx, u64, u32, u32, u32, u32),
    pub gc_array_init_elem: unsafe extern "C" fn(*mut VmCtx, u64, u32, u32, u32, u32),
    pub gc_ref_test: unsafe extern "C" fn(*mut VmCtx, u64, u32, u32) -> u64,
}

/// Process-global immutable runtime helper table shared by all instances.
pub(crate) static RUNTIME_HELPERS: RuntimeHelpers = RuntimeHelpers {
    trap: rt_trap,
    fuel_check: rt_fuel_check,
    call_host: rt_call_host,
    throw: rt_throw,
    throw_ref: rt_throw_ref,
    resolve_indirect: rt_resolve_indirect,
    memory_size: rt_memory_size,
    memory_grow: rt_memory_grow,
    memory_copy: rt_memory_copy,
    memory_fill: rt_memory_fill,
    memory_init: rt_memory_init,
    data_drop: rt_data_drop,
    table_get: rt_table_get,
    table_set: rt_table_set,
    table_size: rt_table_size,
    table_grow: rt_table_grow,
    table_fill: rt_table_fill,
    table_copy: rt_table_copy,
    table_init: rt_table_init,
    elem_drop: rt_elem_drop,
    f32_min: rt_f32_min,
    f32_max: rt_f32_max,
    f64_min: rt_f64_min,
    f64_max: rt_f64_max,
    i32_trunc_f32_s: rt_i32_trunc_f32_s,
    i32_trunc_f32_u: rt_i32_trunc_f32_u,
    i32_trunc_f64_s: rt_i32_trunc_f64_s,
    i32_trunc_f64_u: rt_i32_trunc_f64_u,
    i64_trunc_f32_s: rt_i64_trunc_f32_s,
    i64_trunc_f32_u: rt_i64_trunc_f32_u,
    i64_trunc_f64_s: rt_i64_trunc_f64_s,
    i64_trunc_f64_u: rt_i64_trunc_f64_u,
    i32_trunc_sat_f32_s: rt_i32_trunc_sat_f32_s,
    i32_trunc_sat_f32_u: rt_i32_trunc_sat_f32_u,
    i32_trunc_sat_f64_s: rt_i32_trunc_sat_f64_s,
    i32_trunc_sat_f64_u: rt_i32_trunc_sat_f64_u,
    i64_trunc_sat_f32_s: rt_i64_trunc_sat_f32_s,
    i64_trunc_sat_f32_u: rt_i64_trunc_sat_f32_u,
    i64_trunc_sat_f64_s: rt_i64_trunc_sat_f64_s,
    i64_trunc_sat_f64_u: rt_i64_trunc_sat_f64_u,
    f32_convert_i64_u: rt_f32_convert_i64_u,
    f64_convert_i64_u: rt_f64_convert_i64_u,
    simd_unary: rt_simd_unary,
    simd_binary: rt_simd_binary,
    simd_shift: rt_simd_shift,
    resolve_call_ref: rt_resolve_call_ref,
    gc_struct_new: rt_gc_struct_new,
    gc_struct_new_default: rt_gc_struct_new_default,
    gc_struct_get: rt_gc_struct_get,
    gc_struct_get_s: rt_gc_struct_get_s,
    gc_struct_get_u: rt_gc_struct_get_u,
    gc_struct_set: rt_gc_struct_set,
    gc_array_new: rt_gc_array_new,
    gc_array_new_default: rt_gc_array_new_default,
    gc_array_new_fixed: rt_gc_array_new_fixed,
    gc_array_new_data: rt_gc_array_new_data,
    gc_array_new_elem: rt_gc_array_new_elem,
    gc_array_get: rt_gc_array_get,
    gc_array_get_s: rt_gc_array_get_s,
    gc_array_get_u: rt_gc_array_get_u,
    gc_array_set: rt_gc_array_set,
    gc_array_len: rt_gc_array_len,
    gc_array_fill: rt_gc_array_fill,
    gc_array_copy: rt_gc_array_copy,
    gc_array_init_data: rt_gc_array_init_data,
    gc_array_init_elem: rt_gc_array_init_elem,
    gc_ref_test: rt_gc_ref_test,
};

/// Store-wide execution state shared by every [`VmCtx`] inside a [`Store`].
///
/// Allocated in a `Box` at a stable address so all linked instances see the
/// exact same fuel budget, call staging buffers, stack limit, and trap frame.
#[repr(C)]
pub(crate) struct StoreRuntime {
    pub call_args: *mut ValSlot,
    pub call_rets: *mut ValSlot,
    pub fuel_remaining: u64,
    pub fuel_budget: u64,
    pub fuel_slice: u64,
    pub fuel_yield_hook: Option<unsafe extern "C" fn(*mut VmCtx)>,
    pub yield_user_data: *mut u8,
    pub trap_frame: *mut TrapFrame,
    pub stack_limit: u64,
    pub cancelled: *const AtomicBool,
    pub indirect_target: ResolvedFunc,
    pub store: *mut Store,
    /// Cumulative fuel units granted into `fuel_remaining` across all slices.
    pub fuel_granted: u64,
    /// Flat 32-byte `FuncTableEntry` slice synced with `Store.func_entries`.
    pub funcs_ptr: *const FuncTableEntry,
    pub funcs_len: usize,
    /// Active GC safepoint frame pointer (`rbp`) set by JIT before GC-capable helpers.
    pub gc_safepoint_rbp: u64,
    /// Active GC safepoint return PC set by JIT via PIC `lea [rip + after_call]`.
    pub gc_safepoint_pc: u64,
}

impl StoreRuntime {
    #[inline]
    fn is_cancelled(&self) -> bool {
        !self.cancelled.is_null() && unsafe { (*self.cancelled).load(Ordering::Acquire) }
    }
}

/// Per-instance ABI-stable execution context passed to JIT code in pinned register `rbx`.
#[repr(C)]
pub(crate) struct VmCtx {
    pub store_rt: *mut StoreRuntime,
    pub helpers: *const RuntimeHelpers,
    pub memories: *const *mut MemoryView,
    pub globals: *const *mut ValSlot,
    pub func_addrs: *const u32,
    pub import_targets: *const ResolvedFunc,
    pub mem0_base: *mut u8,
    pub instance_id: u32,
    pub tables: *const *const TableView,
    pub type_ids: *const u32,
}

impl VmCtx {
    /// # Safety
    /// `ctx` must point to a live [`VmCtx`] whose `store_rt` has exclusive access.
    #[inline]
    unsafe fn store_rt_mut<'a>(ctx: *mut Self) -> &'a mut StoreRuntime {
        unsafe { &mut *(*ctx).store_rt }
    }

    /// # Safety
    /// `ctx` must point to a live [`VmCtx`] whose owning [`Store`] has no conflicting `&mut`.
    #[inline]
    unsafe fn store<'a>(ctx: *mut Self) -> &'a Store {
        unsafe { &*(*(*ctx).store_rt).store }
    }

    /// # Safety
    /// `ctx` must point to a live [`VmCtx`] with exclusive access to its owning [`Store`].
    #[inline]
    unsafe fn store_mut<'a>(ctx: *mut Self) -> &'a mut Store {
        unsafe { &mut *(*(*ctx).store_rt).store }
    }
}

enum FuncKind {
    Wasm {
        entry_ptr: *const u8,
        vmctx: *mut VmCtx,
        mem0_base: *mut u8,
    },
    Host {
        callback: HostCallback,
    },
}

struct FuncEntity {
    ty: FuncType,
    canon_type_id: CanonicalTypeId,
    canon_ty: CanonFuncType,
    is_standalone_host: bool,
    kind: FuncKind,
}

struct TagEntity {
    canon_type_id: CanonicalTypeId,
    is_standalone_host: bool,
    params: Arc<[ValType]>,
    canon_params: Box<[CanonValType]>,
}

struct ExnEntity {
    tag_addr: u32,
    fields: Box<[ValSlot]>,
}

/// Bounded store exception table supporting O(1) slot reclamation for freshly
/// thrown exceptions caught without escaping their `exnref`.
#[derive(Default)]
struct ExnTable {
    slots: Vec<Option<ExnEntity>>,
    free: Vec<u32>,
    live_count: usize,
    total_payload_slots: usize,
}

impl ExnTable {
    #[inline]
    fn get(&self, id: u32) -> Option<&ExnEntity> {
        self.slots.get(id as usize).and_then(Option::as_ref)
    }

    #[inline]
    fn contains(&self, id: u32) -> bool {
        self.get(id).is_some()
    }

    fn alloc(&mut self, tag_addr: u32, fields: Box<[ValSlot]>) -> Result<u32, MemoryError> {
        if self.live_count >= MAX_STORE_EXCEPTIONS {
            return Err(MemoryError::LimitExceeded);
        }
        let new_payload = self
            .total_payload_slots
            .checked_add(fields.len())
            .ok_or(MemoryError::LimitExceeded)?;
        if new_payload > MAX_STORE_EXN_SLOTS {
            return Err(MemoryError::LimitExceeded);
        }
        let id = if let Some(recycled) = self.free.pop() {
            self.slots[recycled as usize] = Some(ExnEntity { tag_addr, fields });
            recycled
        } else {
            if self.slots.len() >= u32::MAX as usize {
                return Err(MemoryError::LimitExceeded);
            }
            self.slots
                .try_reserve(1)
                .map_err(|_| MemoryError::LimitExceeded)?;
            let id = self.slots.len() as u32;
            self.slots.push(Some(ExnEntity { tag_addr, fields }));
            id
        };
        self.live_count += 1;
        self.total_payload_slots = new_payload;
        Ok(id)
    }

    /// Reclaims a freshly thrown exception whose `exnref` never escaped into
    /// guest or host code (zero aliasing possible).
    fn reclaim_unescaped(&mut self, id: u32) {
        let idx = id as usize;
        if let Some(entity) = self.slots.get_mut(idx).and_then(Option::take) {
            self.live_count -= 1;
            self.total_payload_slots -= entity.fields.len();
            if idx + 1 == self.slots.len() {
                self.slots.pop();
            } else if self.free.try_reserve(1).is_ok() {
                self.free.push(id);
            }
        }
    }
}

/// Default hard cap on allocated exception instances per store to prevent unbounded OOM.
const MAX_STORE_EXCEPTIONS: usize = 1_048_576;

/// Default hard cap on total exception payload slots (`16 bytes` each = 16 MiB)
/// per store so a tight loop throwing wide tags cannot exhaust host RAM.
const MAX_STORE_EXN_SLOTS: usize = 1_048_576;

/// Monotonic store identifier generator (`0` is reserved for [`ExnRef::INVALID`]).
static NEXT_STORE_ID: AtomicU64 = AtomicU64::new(1);

fn next_store_id() -> u64 {
    let id = NEXT_STORE_ID.fetch_add(1, Ordering::Relaxed);
    assert!(id != 0, "store id counter wrapped");
    id
}

struct InstanceState {
    compiled: Arc<CompiledModule>,
    memory_ids: Box<[u32]>,
    _memory_ptrs: Box<[*mut MemoryView]>,
    table_ids: Box<[u32]>,
    _table_ptrs: Box<[*const TableView]>,
    store_type_ids: Box<[u32]>,
    global_ids: Box<[u32]>,
    _global_ptrs: Box<[*mut ValSlot]>,
    tag_ids: Box<[u32]>,
    func_addrs: Box<[u32]>,
    _import_targets: Box<[ResolvedFunc]>,
    data_segments: Vec<Option<Cow<'static, [u8]>>>,
    elem_segments: Vec<Option<Cow<'static, [RawVal]>>>,
    ctx: Box<VmCtx>,
    start_executed: bool,
}

/// Shared-nothing WebAssembly store owning one or more linked module instances
/// and their memories, tables, globals, tags, exceptions, functions, and WasmGC
/// managed heap as a single `Send` unit.
pub struct Store {
    id: u64,
    instances: Vec<InstanceState>,
    // `Box` provides address stability across `Vec::push` for raw pointers in `VmCtx`.
    #[allow(clippy::vec_box)]
    memories: Vec<Box<MemoryEntity>>,
    tables: Vec<Table>,
    // `Box` provides address stability across `Vec::push` for raw pointers in `VmCtx`.
    #[allow(clippy::vec_box)]
    globals: Vec<Box<GlobalEntity>>,
    tags: Vec<TagEntity>,
    exns: ExnTable,
    funcs: Vec<FuncEntity>,
    func_entries: Vec<FuncTableEntry>,
    types: TypeRegistry,
    gc: GcHeap,
    /// Saved `(caller_rbp, caller_ret_pc)` anchors across nested WASM -> Host -> WASM calls.
    active_jit_chains: Vec<(u64, u64)>,
    /// Temporary GC roots pinned while inside host callbacks or helper allocations.
    active_temp_roots: Vec<RawVal>,
    code_ranges: Vec<CodeRange>,
    mem_slabs: Vec<MemSlab>,
    call_args: Vec<ValSlot>,
    call_rets: Vec<ValSlot>,
    store_rt: Box<StoreRuntime>,
    trap_frame: Box<TrapFrame>,
    last_host_error: Option<String>,
    pending_trap: Option<TrapCode>,
    pending_exception: Option<ExnRef>,
    total_memory_pages: u32,
    max_memory_pages: u32,
    max_memories_per_instance: usize,
    total_table_elements: u32,
    max_table_elements: u32,
    owned_stack: Option<FiberStack>,
    on_external_fiber: bool,
    stack_bytes: usize,
}

// SAFETY: A `Store` owns all its instances, linear memories, tables, globals,
// and execution contexts exclusively; moving a paused `Store` between threads
// transfers sole ownership of every raw pointer inside it.
unsafe impl Send for Store {}

impl Store {
    /// Creates an empty WebAssembly store bounded by `config`.
    pub fn new(config: InstanceConfig) -> Self {
        let fuel_slice = config.fuel_slice.clamp(1, i64::MAX as u64);
        let initial_slice = config.fuel_budget.min(fuel_slice);
        let remaining_budget = if config.fuel_budget == u64::MAX {
            u64::MAX
        } else {
            config.fuel_budget - initial_slice
        };
        let trap_frame = Box::new(TrapFrame::default());
        let store_rt = Box::new(StoreRuntime {
            call_args: ptr::null_mut(),
            call_rets: ptr::null_mut(),
            fuel_remaining: initial_slice,
            fuel_budget: remaining_budget,
            fuel_slice,
            fuel_yield_hook: None,
            yield_user_data: ptr::null_mut(),
            trap_frame: ptr::null_mut(),
            stack_limit: 0,
            cancelled: ptr::null(),
            indirect_target: ResolvedFunc::null(),
            store: ptr::null_mut(),
            fuel_granted: initial_slice,
            funcs_ptr: ptr::null(),
            funcs_len: 0,
            gc_safepoint_rbp: 0,
            gc_safepoint_pc: 0,
        });
        Self {
            id: next_store_id(),
            instances: Vec::new(),
            memories: Vec::new(),
            tables: Vec::new(),
            globals: Vec::new(),
            tags: Vec::new(),
            exns: ExnTable::default(),
            funcs: Vec::new(),
            func_entries: Vec::new(),
            types: TypeRegistry::new(),
            gc: GcHeap::new(config.max_gc_objects, config.max_gc_bytes),
            active_jit_chains: Vec::new(),
            active_temp_roots: Vec::new(),
            code_ranges: Vec::new(),
            mem_slabs: Vec::new(),
            call_args: vec![ValSlot::ZERO; 6],
            call_rets: vec![ValSlot::ZERO; 4],
            store_rt,
            trap_frame,
            last_host_error: None,
            pending_trap: None,
            pending_exception: None,
            total_memory_pages: 0,
            max_memory_pages: config.max_memory_pages,
            max_memories_per_instance: config.max_memories,
            total_table_elements: 0,
            max_table_elements: config.max_table_elements,
            owned_stack: None,
            on_external_fiber: false,
            stack_bytes: config.stack_bytes,
        }
    }

    /// Allocates an internalized host reference (`anyref`, matching Core 3.0
    /// `any.convert_extern` / `(ref.host N)`) scoped to this store.
    pub fn new_host_any(&mut self, value: u64) -> Result<GcRef, LinkError> {
        if self.gc.should_collect(32) {
            self.collect_gc();
        }
        let raw = self
            .gc
            .alloc_host_extern(value)
            .map_err(|_| LinkError::GcQuotaExceeded)?;
        Ok(GcRef {
            store_id: self.id,
            raw,
            externalized: false,
        })
    }

    /// If `r` is a live internalized host reference (`HostExtern`) in this
    /// store, returns its underlying host `u64` value.
    pub fn gc_ref_host_extern(&self, r: GcRef) -> Option<u64> {
        if r.store_id != self.id {
            return None;
        }
        match self.gc.get(r.raw).map(|o| &o.kind) {
            Some(GcObjKind::HostExtern(v)) => Some(*v),
            _ => None,
        }
    }

    /// Returns `true` if `r` refers to a live WasmGC `struct` in this store.
    pub fn gc_ref_is_struct(&self, r: GcRef) -> bool {
        r.store_id == self.id
            && matches!(
                self.gc.get(r.raw).map(|o| &o.kind),
                Some(GcObjKind::Struct(_))
            )
    }

    /// Returns `true` if `r` refers to a live WasmGC `array` in this store.
    pub fn gc_ref_is_array(&self, r: GcRef) -> bool {
        r.store_id == self.id
            && matches!(
                self.gc.get(r.raw).map(|o| &o.kind),
                Some(GcObjKind::Array(_))
            )
    }

    /// Returns `true` if `r` wraps an unboxed `i31` (e.g. externalized via `extern.convert_any`).
    pub fn gc_ref_is_i31(&self, r: GcRef) -> bool {
        r.store_id == self.id && decode_i31(r.raw).is_some()
    }

    /// Returns `true` if `r` belongs to this store and is still live.
    pub fn gc_ref_is_live(&self, r: GcRef) -> bool {
        r.store_id == self.id && self.gc.is_live_ref(r.raw)
    }

    /// Pins `r` as an explicit host root so it survives garbage collection
    /// cycles until balanced by [`Self::unroot_gc_ref`].
    pub fn root_gc_ref(&mut self, r: GcRef) -> Result<(), LinkError> {
        if r.store_id != self.id || !self.gc.root_host_raw(r.raw) {
            return Err(LinkError::InvalidGcRef { index: 0 });
        }
        Ok(())
    }

    /// Releases one explicit host root pin previously added by [`Self::root_gc_ref`].
    pub fn unroot_gc_ref(&mut self, r: GcRef) -> Result<(), LinkError> {
        if r.store_id != self.id || !self.gc.unroot_host_raw(r.raw) {
            return Err(LinkError::InvalidGcRef { index: 0 });
        }
        Ok(())
    }

    /// Returns the number of currently live WasmGC objects in this store.
    #[inline]
    pub fn gc_live_objects(&self) -> usize {
        self.gc.live_objects()
    }

    /// Returns the currently accounted live WasmGC heap bytes in this store.
    #[inline]
    pub fn gc_live_bytes(&self) -> usize {
        self.gc.live_bytes()
    }

    /// Returns the number of completed WasmGC collection cycles in this store.
    #[inline]
    pub fn gc_cycles(&self) -> u64 {
        self.gc.gc_cycles()
    }

    /// Runs a stop-the-world, precise mark-sweep WasmGC collection cycle across
    /// all store roots (globals, tables, passive element segments, exception
    /// payloads, explicit host roots, temporary roots, and active native JIT
    /// stack frames via PC-indexed stack maps).
    pub fn collect_gc(&mut self) {
        self.gc.begin_mark();

        // 1. Store globals.
        for g in &self.globals {
            if storage_may_hold_gc_ref(&self.types, CanonStorageType::Val(g.canon_val_type)) {
                self.gc.mark_raw(g.val.as_raw());
            }
        }

        // 2. Store tables.
        for tab in &self.tables {
            if storage_may_hold_gc_ref(
                &self.types,
                CanonStorageType::Val(CanonValType::Ref(tab.canon_elem_type)),
            ) {
                for &raw in &tab.elems {
                    self.gc.mark_raw(raw);
                }
            }
        }

        // 3. Live passive element segments across all instances.
        for inst in &self.instances {
            for seg in inst.elem_segments.iter().flatten() {
                for &raw in seg.iter() {
                    self.gc.mark_raw(raw);
                }
            }
        }

        // 4. Live exception payloads.
        for exn in self.exns.slots.iter().flatten() {
            if let Some(tag) = self.tags.get(exn.tag_addr as usize) {
                for (&ty, &slot) in tag.canon_params.iter().zip(exn.fields.iter()) {
                    if storage_may_hold_gc_ref(&self.types, CanonStorageType::Val(ty)) {
                        self.gc.mark_raw(slot.as_raw());
                    }
                }
            }
        }

        // 5. Active temporary roots (host callback args/rets and in-flight helper allocations).
        for &raw in &self.active_temp_roots {
            self.gc.mark_raw(raw);
        }

        // 6. Active native JIT frames (current safepoint + nested WASM->Host->WASM chains).
        let sp_rbp = self.store_rt.gc_safepoint_rbp;
        let sp_pc = self.store_rt.gc_safepoint_pc;
        if sp_rbp != 0 && sp_pc != 0 {
            // SAFETY: JIT wrote its live frame pointer and return PC immediately before calling
            // into this safepoint helper, and all live GC refs are flushed to `[rbp + off]`.
            unsafe { self.trace_jit_chain(sp_rbp, sp_pc) };
        }
        let chain_count = self.active_jit_chains.len();
        for i in 0..chain_count {
            let (rbp, ret_pc) = self.active_jit_chains[i];
            if rbp != 0 && ret_pc != 0 {
                // SAFETY: `rt_call_host` recorded a valid caller `(rbp, ret_pc)` before invoking
                // the host callback and pops it on exit.
                unsafe { self.trace_jit_chain(rbp, ret_pc) };
            }
        }

        self.gc.finish_mark_and_sweep(&self.types);
    }

    /// Walks a native x86-64 JIT frame pointer chain from `(cur_rbp, cur_ret_pc)`
    /// up to `enter_jit_ret_addr()`, marking every live GC-traceable slot listed
    /// in each frame's PC-indexed [`crate::compile::StackMapEntry`].
    ///
    /// # Safety
    /// `(cur_rbp, cur_ret_pc)` must point to a live compiled WASM frame on an
    /// active or suspended stack belonging to this store.
    unsafe fn trace_jit_chain(&mut self, mut cur_rbp: u64, mut cur_ret_pc: u64) {
        let enter_ret = enter_jit_ret_addr();
        while cur_rbp != 0 && cur_ret_pc != 0 && cur_ret_pc != enter_ret {
            let frame_vmctx = unsafe { *(cur_rbp.wrapping_sub(8) as *const *mut VmCtx) };
            if !frame_vmctx.is_null() {
                let inst_id = unsafe { (*frame_vmctx).instance_id as usize };
                if let Some(inst) = self.instances.get(inst_id) {
                    let code_base = inst.compiled.arena().base() as u64;
                    let code_len = inst.compiled.arena().code_len() as u64;
                    if cur_ret_pc >= code_base && cur_ret_pc <= code_base.wrapping_add(code_len) {
                        let rel_pc = (cur_ret_pc - code_base) as u32;
                        if let Some(offsets) = inst.compiled.find_stack_map(rel_pc) {
                            for &off in offsets {
                                let raw_bits = unsafe {
                                    *(cur_rbp.wrapping_add_signed(i64::from(off)) as *const u64)
                                };
                                self.gc.mark_raw(RawVal(raw_bits));
                            }
                        }
                    }
                }
            }
            let prev_rbp = unsafe { *(cur_rbp as *const u64) };
            let prev_ret_pc = unsafe { *(cur_rbp.wrapping_add(8) as *const u64) };
            cur_rbp = prev_rbp;
            cur_ret_pc = prev_ret_pc;
        }
    }

    /// Converts an internal ABI [`ValSlot`] of canonical type `ty` into a
    /// public [`Val`].
    pub(crate) fn slot_to_val(&self, ty: CanonValType, slot: ValSlot) -> Val {
        let bits = slot.lo;
        let raw = RawVal(bits);
        match ty {
            CanonValType::I32 => Val::I32(bits as i32),
            CanonValType::I64 => Val::I64(bits as i64),
            CanonValType::F32 => Val::F32(f32::from_bits(bits as u32)),
            CanonValType::F64 => Val::F64(f64::from_bits(bits)),
            CanonValType::V128 => Val::V128(slot.as_u128()),
            CanonValType::Ref(rt) => match self.types.top_heap_type(rt.heap) {
                Some(CanonHeapType::Func) => {
                    if raw.is_null_ref() {
                        Val::FuncRef(None)
                    } else {
                        Val::FuncRef(Some(bits as u32))
                    }
                }
                Some(CanonHeapType::Exn) => {
                    if raw.is_null_ref() {
                        Val::ExnRef(None)
                    } else {
                        Val::ExnRef(Some(ExnRef {
                            store_id: self.id,
                            id: bits as u32,
                        }))
                    }
                }
                Some(CanonHeapType::Extern) => {
                    if raw.is_null_ref() {
                        Val::ExternRef(None)
                    } else if let Some(GcObjKind::HostExtern(v)) = self.gc.get(raw).map(|o| &o.kind)
                    {
                        Val::ExternRef(Some(*v))
                    } else {
                        Val::GcRef(Some(GcRef {
                            store_id: self.id,
                            raw,
                            externalized: true,
                        }))
                    }
                }
                Some(CanonHeapType::Any) | None => {
                    if raw.is_null_ref() {
                        Val::GcRef(None)
                    } else if let Some(i31) = decode_i31(raw) {
                        Val::I31(i31)
                    } else {
                        Val::GcRef(Some(GcRef {
                            store_id: self.id,
                            raw,
                            externalized: false,
                        }))
                    }
                }
                _ => Val::GcRef(None),
            },
        }
    }

    /// Validates a host-supplied [`Val`] against canonical expected type
    /// `expected` (and public `expected_vt` for error reporting) without
    /// mutating the store.
    fn validate_val_canon(
        &self,
        index: usize,
        val: Val,
        expected: CanonValType,
        expected_vt: ValType,
    ) -> Result<(), LinkError> {
        match (val, expected) {
            (Val::I32(_), CanonValType::I32)
            | (Val::I64(_), CanonValType::I64)
            | (Val::F32(_), CanonValType::F32)
            | (Val::F64(_), CanonValType::F64)
            | (Val::V128(_), CanonValType::V128) => Ok(()),
            (Val::FuncRef(opt), CanonValType::Ref(rt))
                if self.types.top_heap_type(rt.heap) == Some(CanonHeapType::Func) =>
            {
                match opt {
                    None => {
                        if rt.nullable {
                            Ok(())
                        } else {
                            Err(LinkError::ArgumentTypeMismatch {
                                index,
                                expected: expected_vt,
                                found: val.val_type(),
                            })
                        }
                    }
                    Some(func_idx) => {
                        let Some(func) = self.funcs.get(func_idx as usize) else {
                            return Err(LinkError::InvalidFuncRef {
                                index,
                                func_idx,
                                total_funcs: self.funcs.len(),
                            });
                        };
                        let actual_ht = CanonHeapType::Canonical(func.canon_type_id);
                        if self.types.is_subtype_heap(actual_ht, rt.heap) {
                            Ok(())
                        } else {
                            Err(LinkError::ArgumentTypeMismatch {
                                index,
                                expected: expected_vt,
                                found: val.val_type(),
                            })
                        }
                    }
                }
            }
            (Val::ExnRef(opt), CanonValType::Ref(rt))
                if self.types.top_heap_type(rt.heap) == Some(CanonHeapType::Exn) =>
            {
                match opt {
                    None => {
                        if rt.nullable {
                            Ok(())
                        } else {
                            Err(LinkError::ArgumentTypeMismatch {
                                index,
                                expected: expected_vt,
                                found: val.val_type(),
                            })
                        }
                    }
                    Some(exn) => {
                        if exn.store_id != self.id || !self.exns.contains(exn.id) {
                            Err(LinkError::InvalidExnRef { index })
                        } else if rt.heap == CanonHeapType::NoExn {
                            Err(LinkError::ArgumentTypeMismatch {
                                index,
                                expected: expected_vt,
                                found: val.val_type(),
                            })
                        } else {
                            Ok(())
                        }
                    }
                }
            }
            (Val::ExternRef(opt), CanonValType::Ref(rt))
                if self.types.top_heap_type(rt.heap) == Some(CanonHeapType::Extern) =>
            {
                match opt {
                    None => {
                        if rt.nullable {
                            Ok(())
                        } else {
                            Err(LinkError::ArgumentTypeMismatch {
                                index,
                                expected: expected_vt,
                                found: val.val_type(),
                            })
                        }
                    }
                    Some(raw) => {
                        if raw == NULL_REF {
                            Err(LinkError::InvalidExternRef { index })
                        } else if rt.heap == CanonHeapType::NoExtern {
                            Err(LinkError::ArgumentTypeMismatch {
                                index,
                                expected: expected_vt,
                                found: val.val_type(),
                            })
                        } else {
                            Ok(())
                        }
                    }
                }
            }
            (Val::GcRef(Some(r)), CanonValType::Ref(rt))
                if self.types.top_heap_type(rt.heap) == Some(CanonHeapType::Extern) =>
            {
                if !r.externalized || r.store_id != self.id || !self.gc.is_live_ref(r.raw) {
                    return Err(LinkError::InvalidGcRef { index });
                }
                if rt.heap == CanonHeapType::NoExtern {
                    return Err(LinkError::ArgumentTypeMismatch {
                        index,
                        expected: expected_vt,
                        found: val.val_type(),
                    });
                }
                Ok(())
            }
            (Val::I31(_), CanonValType::Ref(rt))
                if self.types.top_heap_type(rt.heap) == Some(CanonHeapType::Any) =>
            {
                if self.types.is_subtype_heap(CanonHeapType::I31, rt.heap) {
                    Ok(())
                } else {
                    Err(LinkError::ArgumentTypeMismatch {
                        index,
                        expected: expected_vt,
                        found: val.val_type(),
                    })
                }
            }
            (Val::GcRef(opt), CanonValType::Ref(rt))
                if self.types.top_heap_type(rt.heap) == Some(CanonHeapType::Any) =>
            {
                match opt {
                    None => {
                        if rt.nullable {
                            Ok(())
                        } else {
                            Err(LinkError::ArgumentTypeMismatch {
                                index,
                                expected: expected_vt,
                                found: val.val_type(),
                            })
                        }
                    }
                    Some(r) => {
                        if r.externalized || r.store_id != self.id || !self.gc.is_live_ref(r.raw) {
                            return Err(LinkError::InvalidGcRef { index });
                        }
                        if self.gc.ref_matches_heap(r.raw, false, rt.heap, &self.types) {
                            Ok(())
                        } else {
                            Err(LinkError::ArgumentTypeMismatch {
                                index,
                                expected: expected_vt,
                                found: val.val_type(),
                            })
                        }
                    }
                }
            }
            _ => Err(LinkError::ArgumentTypeMismatch {
                index,
                expected: expected_vt,
                found: val.val_type(),
            }),
        }
    }

    /// Converts an already-validated public [`Val`] into its internal ABI
    /// [`ValSlot`], boxing host `Val::ExternRef(Some(v))` values into `GcHeap`.
    fn val_to_slot_checked(&mut self, val: Val) -> Result<ValSlot, LinkError> {
        match val {
            Val::ExternRef(Some(v)) => {
                if self.gc.should_collect(32) {
                    self.collect_gc();
                }
                let raw = self
                    .gc
                    .alloc_host_extern(v)
                    .map_err(|_| LinkError::GcQuotaExceeded)?;
                Ok(ValSlot::from_raw(raw))
            }
            other => Ok(other.to_slot()),
        }
    }

    /// Registers a typed host function in this store and returns its [`FuncHandle`].
    ///
    /// Rejects module-local concrete heap types (`HeapType::Concrete`) with
    /// [`LinkError::ArgumentTypeMismatch`].
    pub fn new_func<F>(
        &mut self,
        params: Vec<ValType>,
        results: Vec<ValType>,
        func: F,
    ) -> Result<FuncHandle, LinkError>
    where
        F: Fn(&mut HostCaller<'_>, &[Val], &mut [Val]) -> Result<(), HostError>
            + Send
            + Sync
            + 'static,
    {
        self.register_host_func(FuncType { params, results }, Arc::new(func))
    }

    fn intern_standalone_func_type(
        &mut self,
        ty: &FuncType,
    ) -> Result<(CanonicalTypeId, CanonFuncType), LinkError> {
        let cft = self.types.resolve_standalone_func_type(ty).map_err(|_| {
            let bad = ty
                .params
                .iter()
                .chain(ty.results.iter())
                .copied()
                .find(|t| matches!(t.as_ref_type().map(|r| r.heap), Some(HeapType::Concrete(_))))
                .unwrap_or(ValType::FUNCREF);
            LinkError::ArgumentTypeMismatch {
                index: 0,
                expected: ValType::FUNCREF,
                found: bad,
            }
        })?;
        let cid = self
            .types
            .register_func_type(ty)
            .map_err(|_| LinkError::Memory(MemoryError::LimitExceeded))?;
        Ok((cid, cft))
    }

    fn push_func_entity_with_canon(
        &mut self,
        ty: FuncType,
        canon_type_id: CanonicalTypeId,
        canon_ty: CanonFuncType,
        is_standalone_host: bool,
        kind: FuncKind,
    ) -> u32 {
        let store_type_id = canon_type_id.as_u32();
        let entry = match &kind {
            FuncKind::Wasm {
                entry_ptr,
                vmctx,
                mem0_base,
            } => FuncTableEntry {
                entry_ptr: *entry_ptr,
                vmctx: *vmctx,
                mem0_base: *mem0_base,
                store_type_id,
                _pad: 0,
            },
            FuncKind::Host { .. } => FuncTableEntry {
                entry_ptr: ptr::null(),
                vmctx: ptr::null_mut(),
                mem0_base: ptr::null_mut(),
                store_type_id,
                _pad: 0,
            },
        };
        let addr = self.funcs.len() as u32;
        self.funcs.push(FuncEntity {
            ty,
            canon_type_id,
            canon_ty,
            is_standalone_host,
            kind,
        });
        self.func_entries.push(entry);
        self.store_rt.funcs_ptr = self.func_entries.as_ptr();
        self.store_rt.funcs_len = self.func_entries.len();
        addr
    }

    fn register_host_func(
        &mut self,
        ty: FuncType,
        callback: HostCallback,
    ) -> Result<FuncHandle, LinkError> {
        let (cid, cft) = self.intern_standalone_func_type(&ty)?;
        let addr =
            self.push_func_entity_with_canon(ty, cid, cft, true, FuncKind::Host { callback });
        Ok(FuncHandle {
            store_id: self.id,
            id: addr,
        })
    }

    /// Allocates a standalone linear memory in this store within aggregate limits.
    pub fn new_memory(&mut self, ty: MemType) -> Result<MemoryHandle, LinkError> {
        validate_memory_limits(ty.limits)?;
        let min_pages = u32::try_from(ty.limits.min)
            .map_err(|_| LinkError::Memory(MemoryError::LimitExceeded))?;
        let new_total = self
            .total_memory_pages
            .checked_add(min_pages)
            .ok_or(LinkError::Memory(MemoryError::LimitExceeded))?;
        if new_total > self.max_memory_pages {
            return Err(LinkError::Memory(MemoryError::LimitExceeded));
        }
        let mem = LinearMemory::new_with_mode(
            ty.limits.is_64,
            ty.limits.min,
            ty.limits.max,
            self.max_memory_pages,
        )
        .map_err(LinkError::Memory)?;
        let view = MemoryView {
            base: mem.base_ptr(),
            byte_len: mem.byte_len(),
        };
        let slab_start = mem.base_ptr() as u64;
        let slab_end = slab_start.saturating_add(mem.slab_len() as u64);
        let addr = self.memories.len() as u32;
        self.memories.push(Box::new(MemoryEntity {
            view,
            mem,
            is_64: ty.limits.is_64,
            declared_max: ty.limits.max,
        }));
        self.mem_slabs.push(MemSlab {
            start: slab_start,
            end: slab_end,
        });
        self.total_memory_pages = new_total;
        Ok(MemoryHandle {
            store_id: self.id,
            id: addr,
        })
    }

    /// Allocates a standalone table in this store initialized to `init`.
    pub fn new_table(&mut self, ty: TableType, init: Val) -> Result<TableHandle, LinkError> {
        validate_table_limits(ty.limits)?;
        let canon_rt = self.types.resolve_ref_type(ty.elem_type, &[]).ok_or(
            LinkError::ArgumentTypeMismatch {
                index: 0,
                expected: ValType::from_ref_type(ty.elem_type),
                found: init.val_type(),
            },
        )?;
        self.validate_val_canon(
            0,
            init,
            CanonValType::Ref(canon_rt),
            ValType::from_ref_type(ty.elem_type),
        )?;
        let min_elems = u32::try_from(ty.limits.min)
            .map_err(|_| LinkError::Memory(MemoryError::LimitExceeded))?;
        let new_total = self
            .total_table_elements
            .checked_add(min_elems)
            .ok_or(LinkError::Memory(MemoryError::LimitExceeded))?;
        if new_total > self.max_table_elements {
            return Err(LinkError::Memory(MemoryError::LimitExceeded));
        }
        let init_raw = self.val_to_slot_checked(init)?.as_raw();
        let len = min_elems as usize;
        let mut elems = Vec::new();
        elems
            .try_reserve_exact(len)
            .map_err(|_| LinkError::Memory(MemoryError::LimitExceeded))?;
        elems.resize(len, init_raw);
        let addr = self.tables.len() as u32;
        self.tables.push(Table::new(
            ty.elem_type,
            canon_rt,
            ty.limits.is_64,
            ty.limits.max,
            elems,
        ));
        self.total_table_elements = new_total;
        Ok(TableHandle {
            store_id: self.id,
            id: addr,
        })
    }

    /// Allocates a standalone global in this store initialized to `init`.
    pub fn new_global(&mut self, ty: GlobalType, init: Val) -> Result<GlobalHandle, LinkError> {
        let canon_vt = self.types.resolve_val_type(ty.val_type, &[]).ok_or(
            LinkError::ArgumentTypeMismatch {
                index: 0,
                expected: ty.val_type,
                found: init.val_type(),
            },
        )?;
        self.validate_val_canon(0, init, canon_vt, ty.val_type)?;
        let slot = self.val_to_slot_checked(init)?;
        let addr = self.globals.len() as u32;
        self.globals.push(Box::new(GlobalEntity {
            val: slot,
            ty,
            canon_val_type: canon_vt,
        }));
        Ok(GlobalHandle {
            store_id: self.id,
            id: addr,
        })
    }

    /// Allocates a standalone WebAssembly exception tag in this store.
    ///
    /// Rejects module-local concrete heap types (`HeapType::Concrete`) with
    /// [`LinkError::ArgumentTypeMismatch`].
    pub fn new_tag(&mut self, params: Vec<ValType>) -> Result<TagHandle, LinkError> {
        let ft = FuncType {
            params: params.clone(),
            results: Vec::new(),
        };
        let (canon_type_id, cft) = self.intern_standalone_func_type(&ft)?;
        let addr = self.tags.len() as u32;
        self.tags.push(TagEntity {
            canon_type_id,
            is_standalone_host: true,
            params: Arc::from(params.into_boxed_slice()),
            canon_params: cft.params,
        });
        Ok(TagHandle {
            store_id: self.id,
            id: addr,
        })
    }

    /// Allocates a new WebAssembly exception instance in this store for `tag`
    /// carrying typed payload `fields`.
    pub fn new_exception(&mut self, tag: TagHandle, fields: &[Val]) -> Result<ExnRef, LinkError> {
        if tag.store_id != self.id {
            return Err(LinkError::ExportNotFound(format!("tag {}", tag.id)));
        }
        let Some(tag_entity) = self.tags.get(tag.id as usize) else {
            return Err(LinkError::ExportNotFound(format!("tag {}", tag.id)));
        };
        if fields.len() != tag_entity.params.len() {
            return Err(LinkError::ArgumentMismatch {
                expected: tag_entity.params.len(),
                found: fields.len(),
            });
        }
        let expected_vts: Vec<ValType> = tag_entity.params.to_vec();
        let expected_canons: Vec<CanonValType> = tag_entity.canon_params.to_vec();
        for (i, ((&val, &canon), &vt)) in fields
            .iter()
            .zip(expected_canons.iter())
            .zip(expected_vts.iter())
            .enumerate()
        {
            self.validate_val_canon(i, val, canon, vt)?;
        }
        let mut raw_fields = Vec::new();
        raw_fields
            .try_reserve_exact(fields.len())
            .map_err(|_| LinkError::Memory(MemoryError::LimitExceeded))?;
        // Root all validated `GcRef` inputs and each boxed `ExternRef` slot until
        // the exception is committed to `self.exns` so boxing field `k` cannot
        // collect earlier boxed fields or later unboxed `GcRef` fields.
        let temp_root_base = self.active_temp_roots.len();
        for &val in fields {
            if let Val::GcRef(Some(r)) = val {
                self.active_temp_roots.push(r.raw);
            }
        }
        for &val in fields {
            let slot = self.val_to_slot_checked(val).inspect_err(|_| {
                self.active_temp_roots.truncate(temp_root_base);
            })?;
            self.active_temp_roots.push(slot.as_raw());
            raw_fields.push(slot);
        }
        let alloc_res = self
            .exns
            .alloc(tag.id, raw_fields.into_boxed_slice())
            .map_err(LinkError::Memory);
        self.active_temp_roots.truncate(temp_root_base);
        let id = alloc_res?;
        Ok(ExnRef {
            store_id: self.id,
            id,
        })
    }

    /// Returns the [`TagHandle`] of an exception allocated in this store.
    pub fn exception_tag(&self, exn: ExnRef) -> Option<TagHandle> {
        if exn.store_id != self.id {
            return None;
        }
        self.exns.get(exn.id).map(|e| TagHandle {
            store_id: self.id,
            id: e.tag_addr,
        })
    }

    /// Returns the typed payload values of an exception allocated in this store.
    pub fn exception_fields(&self, exn: ExnRef) -> Option<Vec<Val>> {
        if exn.store_id != self.id {
            return None;
        }
        let e = self.exns.get(exn.id)?;
        let tag = self.tags.get(e.tag_addr as usize)?;
        Some(
            tag.canon_params
                .iter()
                .zip(e.fields.iter())
                .map(|(&ty, &slot)| self.slot_to_val(ty, slot))
                .collect(),
        )
    }

    /// Instantiates a compiled module in this store, resolving all imports and
    /// running the module's `start` function (if any).
    pub fn instantiate(
        &mut self,
        compiled: Arc<CompiledModule>,
        imports: &Imports,
    ) -> Result<InstanceId, LinkError> {
        let id = self.instantiate_unstarted(compiled, imports)?;
        self.run_start(id).map_err(LinkError::Trap)?;
        Ok(id)
    }

    /// Links imports and initializes memories, globals, tables, and active segments
    /// without executing the module's `start` function yet.
    pub(crate) fn instantiate_unstarted(
        &mut self,
        compiled: Arc<CompiledModule>,
        imports: &Imports,
    ) -> Result<InstanceId, LinkError> {
        install_signal_handler().map_err(LinkError::Memory)?;

        // Register this module's iso-recursive type groups in the store's
        // canonical `TypeRegistry` so Phase 1 linking enforces exact Core 3.0
        // cross-module structural equivalence and subtyping.
        let store_type_ids: Vec<CanonicalTypeId> = match compiled.backing() {
            CompiledBacking::Dynamic(d) => {
                let rec_groups = d.validated.module().ensure_rec_groups();
                self.types
                    .register_rec_groups(&rec_groups)
                    .map_err(|_| LinkError::Memory(MemoryError::LimitExceeded))?
            }
            CompiledBacking::Static(s) => {
                let mut ids = Vec::with_capacity(s.types.len());
                for st in s.types {
                    let ft = FuncType {
                        params: st.params.to_vec(),
                        results: st.results.to_vec(),
                    };
                    let cid = self
                        .types
                        .register_func_type(&ft)
                        .map_err(|_| LinkError::Memory(MemoryError::LimitExceeded))?;
                    ids.push(cid);
                }
                ids
            }
        };

        // Phase 1: Validate & resolve all imports BEFORE mutating the store.
        enum PendingFuncImport {
            Existing(u32),
            NewHost(FuncType, CanonicalTypeId, CanonFuncType, HostCallback),
        }

        let mut pending_funcs: Vec<PendingFuncImport> = Vec::new();
        let mut imported_mems: Vec<u32> = Vec::new();
        let mut imported_tables: Vec<u32> = Vec::new();
        let mut imported_globals: Vec<u32> = Vec::new();
        let mut imported_tags: Vec<u32> = Vec::new();

        match compiled.backing() {
            CompiledBacking::Dynamic(d) => {
                let module = d.validated.module();
                for (imp_idx, imp) in module.imports.iter().enumerate() {
                    let Some(entry) = imports.get_entry_at(imp_idx, &imp.module, &imp.name) else {
                        return Err(LinkError::MissingImport {
                            module: imp.module.clone(),
                            name: imp.name.clone(),
                        });
                    };
                    match imp.desc {
                        ImportDesc::Func(ty_idx) => {
                            let expected_cid = store_type_ids[ty_idx as usize];
                            match entry {
                                ImportEntry::HostFunc(got_ty, cb) => {
                                    let Ok(got_cft) =
                                        self.types.resolve_standalone_func_type(got_ty)
                                    else {
                                        return Err(LinkError::ImportTypeMismatch {
                                            module: imp.module.clone(),
                                            name: imp.name.clone(),
                                        });
                                    };
                                    let expected_ft =
                                        self.types.get(expected_cid).and_then(|e| e.as_func());
                                    if expected_ft != Some(&got_cft) {
                                        return Err(LinkError::ImportTypeMismatch {
                                            module: imp.module.clone(),
                                            name: imp.name.clone(),
                                        });
                                    }
                                    // Adopt the import's canonical type ID so host functions
                                    // satisfy open `(sub (func ...))` declarations, `call_ref`,
                                    // and `call_indirect` seamlessly.
                                    pending_funcs.push(PendingFuncImport::NewHost(
                                        got_ty.clone(),
                                        expected_cid,
                                        got_cft,
                                        Arc::clone(cb),
                                    ));
                                }
                                ImportEntry::Extern(ExternVal::Func(h)) => {
                                    if h.store_id != self.id {
                                        return Err(LinkError::ImportTypeMismatch {
                                            module: imp.module.clone(),
                                            name: imp.name.clone(),
                                        });
                                    }
                                    let Some(f) = self.funcs.get(h.id as usize) else {
                                        return Err(LinkError::ImportTypeMismatch {
                                            module: imp.module.clone(),
                                            name: imp.name.clone(),
                                        });
                                    };
                                    let ok =
                                        self.types.is_subtype_id(f.canon_type_id, expected_cid)
                                            || (f.is_standalone_host
                                                && self.types.is_standalone_structural_match(
                                                    &f.canon_ty,
                                                    expected_cid,
                                                ));
                                    if !ok {
                                        return Err(LinkError::ImportTypeMismatch {
                                            module: imp.module.clone(),
                                            name: imp.name.clone(),
                                        });
                                    }
                                    pending_funcs.push(PendingFuncImport::Existing(h.id));
                                }
                                _ => {
                                    return Err(LinkError::ImportTypeMismatch {
                                        module: imp.module.clone(),
                                        name: imp.name.clone(),
                                    });
                                }
                            }
                        }
                        ImportDesc::Memory(expected_mt) => match entry {
                            ImportEntry::Extern(ExternVal::Memory(h)) => {
                                if h.store_id != self.id {
                                    return Err(LinkError::ImportTypeMismatch {
                                        module: imp.module.clone(),
                                        name: imp.name.clone(),
                                    });
                                }
                                let Some(m) = self.memories.get(h.id as usize) else {
                                    return Err(LinkError::ImportTypeMismatch {
                                        module: imp.module.clone(),
                                        name: imp.name.clone(),
                                    });
                                };
                                if !limits_match(
                                    m.is_64,
                                    m.mem.pages(),
                                    m.declared_max,
                                    expected_mt.limits,
                                ) {
                                    return Err(LinkError::ImportTypeMismatch {
                                        module: imp.module.clone(),
                                        name: imp.name.clone(),
                                    });
                                }
                                imported_mems.push(h.id);
                            }
                            _ => {
                                return Err(LinkError::ImportTypeMismatch {
                                    module: imp.module.clone(),
                                    name: imp.name.clone(),
                                });
                            }
                        },
                        ImportDesc::Table(expected_tt) => match entry {
                            ImportEntry::Extern(ExternVal::Table(h)) => {
                                if h.store_id != self.id {
                                    return Err(LinkError::ImportTypeMismatch {
                                        module: imp.module.clone(),
                                        name: imp.name.clone(),
                                    });
                                }
                                let Some(t) = self.tables.get(h.id as usize) else {
                                    return Err(LinkError::ImportTypeMismatch {
                                        module: imp.module.clone(),
                                        name: imp.name.clone(),
                                    });
                                };
                                let expected_crt = self
                                    .types
                                    .resolve_ref_type(expected_tt.elem_type, &store_type_ids)
                                    .expect("validated table import elem type");
                                if t.canon_elem_type != expected_crt
                                    || !limits_match(
                                        t.is_64,
                                        t.elems.len() as u64,
                                        t.max,
                                        expected_tt.limits,
                                    )
                                {
                                    return Err(LinkError::ImportTypeMismatch {
                                        module: imp.module.clone(),
                                        name: imp.name.clone(),
                                    });
                                }
                                imported_tables.push(h.id);
                            }
                            _ => {
                                return Err(LinkError::ImportTypeMismatch {
                                    module: imp.module.clone(),
                                    name: imp.name.clone(),
                                });
                            }
                        },
                        ImportDesc::Global(expected_gt) => match entry {
                            ImportEntry::Extern(ExternVal::Global(h)) => {
                                if h.store_id != self.id {
                                    return Err(LinkError::ImportTypeMismatch {
                                        module: imp.module.clone(),
                                        name: imp.name.clone(),
                                    });
                                }
                                let Some(g) = self.globals.get(h.id as usize) else {
                                    return Err(LinkError::ImportTypeMismatch {
                                        module: imp.module.clone(),
                                        name: imp.name.clone(),
                                    });
                                };
                                let expected_cvt = self
                                    .types
                                    .resolve_val_type(expected_gt.val_type, &store_type_ids)
                                    .expect("validated global import val type");
                                let type_ok = if expected_gt.mutable {
                                    g.ty.mutable && g.canon_val_type == expected_cvt
                                } else {
                                    !g.ty.mutable
                                        && self.types.is_subtype_val(g.canon_val_type, expected_cvt)
                                };
                                if !type_ok {
                                    return Err(LinkError::ImportTypeMismatch {
                                        module: imp.module.clone(),
                                        name: imp.name.clone(),
                                    });
                                }
                                imported_globals.push(h.id);
                            }
                            _ => {
                                return Err(LinkError::ImportTypeMismatch {
                                    module: imp.module.clone(),
                                    name: imp.name.clone(),
                                });
                            }
                        },
                        ImportDesc::Tag(expected_tag) => match entry {
                            ImportEntry::Extern(ExternVal::Tag(h)) => {
                                if h.store_id != self.id {
                                    return Err(LinkError::ImportTypeMismatch {
                                        module: imp.module.clone(),
                                        name: imp.name.clone(),
                                    });
                                }
                                let Some(t) = self.tags.get(h.id as usize) else {
                                    return Err(LinkError::ImportTypeMismatch {
                                        module: imp.module.clone(),
                                        name: imp.name.clone(),
                                    });
                                };
                                let expected_cid = store_type_ids[expected_tag.type_idx as usize];
                                let ok = t.canon_type_id == expected_cid
                                    || (t.is_standalone_host && {
                                        let host_ft = CanonFuncType {
                                            params: t.canon_params.clone(),
                                            results: Box::new([]),
                                        };
                                        self.types
                                            .is_standalone_structural_match(&host_ft, expected_cid)
                                    });
                                if !ok {
                                    return Err(LinkError::ImportTypeMismatch {
                                        module: imp.module.clone(),
                                        name: imp.name.clone(),
                                    });
                                }
                                imported_tags.push(h.id);
                            }
                            _ => {
                                return Err(LinkError::ImportTypeMismatch {
                                    module: imp.module.clone(),
                                    name: imp.name.clone(),
                                });
                            }
                        },
                    }
                }
            }
            CompiledBacking::Static(s) => {
                for (imp_idx, imp) in s.imports.iter().enumerate() {
                    let expected_cid = store_type_ids[imp.type_idx as usize];
                    let Some(entry) = imports.get_entry_at(imp_idx, imp.module, imp.name) else {
                        return Err(LinkError::MissingImport {
                            module: imp.module.to_owned(),
                            name: imp.name.to_owned(),
                        });
                    };
                    match entry {
                        ImportEntry::HostFunc(got_ty, cb) => {
                            let Ok(got_cft) = self.types.resolve_standalone_func_type(got_ty)
                            else {
                                return Err(LinkError::ImportTypeMismatch {
                                    module: imp.module.to_owned(),
                                    name: imp.name.to_owned(),
                                });
                            };
                            if self.types.get(expected_cid).and_then(|e| e.as_func())
                                != Some(&got_cft)
                            {
                                return Err(LinkError::ImportTypeMismatch {
                                    module: imp.module.to_owned(),
                                    name: imp.name.to_owned(),
                                });
                            }
                            pending_funcs.push(PendingFuncImport::NewHost(
                                got_ty.clone(),
                                expected_cid,
                                got_cft,
                                Arc::clone(cb),
                            ));
                        }
                        ImportEntry::Extern(ExternVal::Func(h)) => {
                            if h.store_id != self.id {
                                return Err(LinkError::ImportTypeMismatch {
                                    module: imp.module.to_owned(),
                                    name: imp.name.to_owned(),
                                });
                            }
                            let Some(f) = self.funcs.get(h.id as usize) else {
                                return Err(LinkError::ImportTypeMismatch {
                                    module: imp.module.to_owned(),
                                    name: imp.name.to_owned(),
                                });
                            };
                            let ok = self.types.is_subtype_id(f.canon_type_id, expected_cid)
                                || (f.is_standalone_host
                                    && self
                                        .types
                                        .is_standalone_structural_match(&f.canon_ty, expected_cid));
                            if !ok {
                                return Err(LinkError::ImportTypeMismatch {
                                    module: imp.module.to_owned(),
                                    name: imp.name.to_owned(),
                                });
                            }
                            pending_funcs.push(PendingFuncImport::Existing(h.id));
                        }
                        _ => {
                            return Err(LinkError::ImportTypeMismatch {
                                module: imp.module.to_owned(),
                                name: imp.name.to_owned(),
                            });
                        }
                    }
                }
            }
        }

        // Phase 2: Pre-check memory and table aggregate limits and perform ALL
        // fallible allocations (memories + table buffers) BEFORE mutating `self`
        // so Phase 3 is completely infallible.
        let mut local_table_mins: Vec<usize> = Vec::new();
        let (local_mem_types, local_table_count, local_table_min_sum) = match compiled.backing() {
            CompiledBacking::Dynamic(d) => {
                let m = d.validated.module();
                let mut sum: u32 = 0;
                local_table_mins.reserve_exact(m.tables.len());
                for td in &m.tables {
                    let min = u32::try_from(td.ty.limits.min)
                        .map_err(|_| LinkError::Memory(MemoryError::LimitExceeded))?;
                    sum = sum
                        .checked_add(min)
                        .ok_or(LinkError::Memory(MemoryError::LimitExceeded))?;
                    local_table_mins.push(min as usize);
                }
                (m.memories.as_slice(), m.tables.len(), sum)
            }
            CompiledBacking::Static(s) => {
                let mut sum: u32 = 0;
                local_table_mins.reserve_exact(s.tables.len());
                for td in s.tables {
                    let min = u32::try_from(td.ty.limits.min)
                        .map_err(|_| LinkError::Memory(MemoryError::LimitExceeded))?;
                    sum = sum
                        .checked_add(min)
                        .ok_or(LinkError::Memory(MemoryError::LimitExceeded))?;
                    local_table_mins.push(min as usize);
                }
                (s.memories, s.tables.len(), sum)
            }
        };

        if imported_mems.len() + local_mem_types.len() > self.max_memories_per_instance {
            return Err(LinkError::Memory(MemoryError::LimitExceeded));
        }
        let mut new_total_mem_pages = self.total_memory_pages;
        for mt in local_mem_types {
            let min = u32::try_from(mt.limits.min)
                .map_err(|_| LinkError::Memory(MemoryError::LimitExceeded))?;
            new_total_mem_pages = new_total_mem_pages
                .checked_add(min)
                .ok_or(LinkError::Memory(MemoryError::LimitExceeded))?;
            if new_total_mem_pages > self.max_memory_pages {
                return Err(LinkError::Memory(MemoryError::LimitExceeded));
            }
        }
        let new_total_tab_elems = self
            .total_table_elements
            .checked_add(local_table_min_sum)
            .ok_or(LinkError::Memory(MemoryError::LimitExceeded))?;
        if new_total_tab_elems > self.max_table_elements {
            return Err(LinkError::Memory(MemoryError::LimitExceeded));
        }

        let mut new_table_bufs: Vec<Vec<RawVal>> = Vec::with_capacity(local_table_count);
        for min_len in local_table_mins {
            let mut elems = Vec::new();
            elems
                .try_reserve_exact(min_len)
                .map_err(|_| LinkError::Memory(MemoryError::LimitExceeded))?;
            new_table_bufs.push(elems);
        }

        let mut new_memories: Vec<Box<MemoryEntity>> = Vec::with_capacity(local_mem_types.len());
        for mt in local_mem_types {
            let mem = LinearMemory::new_with_mode(
                mt.limits.is_64,
                mt.limits.min,
                mt.limits.max,
                self.max_memory_pages,
            )
            .map_err(LinkError::Memory)?;
            let view = MemoryView {
                base: mem.base_ptr(),
                byte_len: mem.byte_len(),
            };
            new_memories.push(Box::new(MemoryEntity {
                view,
                mem,
                is_64: mt.limits.is_64,
                declared_max: mt.limits.max,
            }));
        }

        // Phase 2b (fallible): Pre-evaluate all dynamic constant expressions
        // (globals, tables, elem segments, active elem/data offsets) BEFORE
        // mutating `self.funcs`/`self.memories`/`self.globals`/`self.tables`
        // or allocating `VmCtx`, so `GcQuotaExceeded` leaves `Store` untouched
        // with zero dangling `vmctx_ptr`s.
        let num_imported_funcs = pending_funcs.len();
        let total_module_funcs = compiled.func_ptrs().len();
        let mut predicted_func_addrs: Vec<u32> = Vec::with_capacity(total_module_funcs);
        {
            let mut next_func_addr = self.funcs.len() as u32;
            for pending in &pending_funcs {
                match pending {
                    PendingFuncImport::Existing(addr) => predicted_func_addrs.push(*addr),
                    PendingFuncImport::NewHost(..) => {
                        predicted_func_addrs.push(next_func_addr);
                        next_func_addr += 1;
                    }
                }
            }
            for _ in num_imported_funcs..total_module_funcs {
                predicted_func_addrs.push(next_func_addr);
                next_func_addr += 1;
            }
        }

        struct PreparedDynamicInits {
            global_vals: Vec<ValSlot>,
            table_inits: Vec<RawVal>,
            elem_segments: Vec<Option<Cow<'static, [RawVal]>>>,
            active_elems: Vec<(usize, u64, Vec<RawVal>)>,
            data_segments: Vec<Option<Cow<'static, [u8]>>>,
            active_data: Vec<(usize, u64, Cow<'static, [u8]>)>,
        }

        let temp_root_base = self.active_temp_roots.len();
        let prepared_dynamic: Option<PreparedDynamicInits> = match compiled.backing() {
            CompiledBacking::Dynamic(d) => {
                let module = d.validated.module();
                let mut init_global_vals: Vec<ValSlot> =
                    Vec::with_capacity(imported_globals.len() + module.globals.len());
                for &addr in &imported_globals {
                    init_global_vals.push(self.globals[addr as usize].val);
                }

                let mut predicted_table_ids: Vec<u32> =
                    Vec::with_capacity(imported_tables.len() + local_table_count);
                predicted_table_ids.extend_from_slice(&imported_tables);
                let base_table_addr = self.tables.len() as u32;
                for i in 0..local_table_count {
                    predicted_table_ids.push(base_table_addr + i as u32);
                }

                let mut predicted_memory_ids: Vec<u32> =
                    Vec::with_capacity(imported_mems.len() + new_memories.len());
                predicted_memory_ids.extend_from_slice(&imported_mems);
                let base_mem_addr = self.memories.len() as u32;
                for i in 0..new_memories.len() {
                    predicted_memory_ids.push(base_mem_addr + i as u32);
                }

                let eval_res = (|| -> Result<PreparedDynamicInits, LinkError> {
                    let mut global_vals = Vec::with_capacity(module.globals.len());
                    for g in &module.globals {
                        let val = self.eval_const_expr_with_gc_retry(
                            &g.init,
                            &init_global_vals,
                            &predicted_func_addrs,
                            &store_type_ids,
                        )?;
                        self.active_temp_roots.push(val.as_raw());
                        init_global_vals.push(val);
                        global_vals.push(val);
                    }

                    let mut table_inits = Vec::with_capacity(module.tables.len());
                    for td in &module.tables {
                        let init_val = match &td.init {
                            Some(expr) => {
                                let raw = self
                                    .eval_const_expr_with_gc_retry(
                                        expr,
                                        &init_global_vals[..imported_globals.len()],
                                        &predicted_func_addrs,
                                        &store_type_ids,
                                    )?
                                    .as_raw();
                                self.active_temp_roots.push(raw);
                                raw
                            }
                            None => RawVal::NULL_REF,
                        };
                        table_inits.push(init_val);
                    }

                    let mut elem_segments = Vec::with_capacity(module.elements.len());
                    let mut active_elems = Vec::new();
                    for seg in &module.elements {
                        let values: Vec<RawVal> = match &seg.items {
                            ElemItems::FuncIndices(idxs) => idxs
                                .iter()
                                .map(|&i| RawVal(u64::from(predicted_func_addrs[i as usize])))
                                .collect(),
                            ElemItems::Exprs(exprs) => {
                                let mut vals = Vec::with_capacity(exprs.len());
                                for e in exprs {
                                    let raw = self
                                        .eval_const_expr_with_gc_retry(
                                            e,
                                            &init_global_vals,
                                            &predicted_func_addrs,
                                            &store_type_ids,
                                        )?
                                        .as_raw();
                                    self.active_temp_roots.push(raw);
                                    vals.push(raw);
                                }
                                vals
                            }
                        };
                        match &seg.mode {
                            ElemMode::Active { table_idx, offset } => {
                                let t_idx = *table_idx as usize;
                                let t_addr = predicted_table_ids[t_idx] as usize;
                                let raw_off = self
                                    .eval_const_expr_with_gc_retry(
                                        offset,
                                        &init_global_vals,
                                        &predicted_func_addrs,
                                        &store_type_ids,
                                    )?
                                    .as_u64();
                                let is_64 = if t_idx < imported_tables.len() {
                                    self.tables[t_addr].is_64
                                } else {
                                    module.tables[t_idx - imported_tables.len()].ty.limits.is_64
                                };
                                let off = if is_64 {
                                    raw_off
                                } else {
                                    u64::from(raw_off as u32)
                                };
                                active_elems.push((t_addr, off, values));
                                elem_segments.push(None);
                            }
                            ElemMode::Passive => elem_segments.push(Some(Cow::Owned(values))),
                            ElemMode::Declarative => elem_segments.push(None),
                        }
                    }

                    let mut data_segments = Vec::with_capacity(module.data.len());
                    let mut active_data = Vec::new();
                    for seg in &module.data {
                        match &seg.mode {
                            DataMode::Active { mem_idx, offset } => {
                                let m_idx = *mem_idx as usize;
                                let m_addr = predicted_memory_ids[m_idx] as usize;
                                let raw_off = self
                                    .eval_const_expr_with_gc_retry(
                                        offset,
                                        &init_global_vals,
                                        &predicted_func_addrs,
                                        &store_type_ids,
                                    )?
                                    .as_u64();
                                let is_64 = if m_idx < imported_mems.len() {
                                    self.memories[m_addr].is_64
                                } else {
                                    new_memories[m_idx - imported_mems.len()].is_64
                                };
                                let off = if is_64 {
                                    raw_off
                                } else {
                                    u64::from(raw_off as u32)
                                };
                                active_data.push((m_addr, off, Cow::Owned(seg.data.clone())));
                                data_segments.push(None);
                            }
                            DataMode::Passive => {
                                data_segments.push(Some(Cow::Owned(seg.data.clone())));
                            }
                        }
                    }

                    Ok(PreparedDynamicInits {
                        global_vals,
                        table_inits,
                        elem_segments,
                        active_elems,
                        data_segments,
                        active_data,
                    })
                })();
                match eval_res {
                    Ok(p) => Some(p),
                    Err(e) => {
                        self.active_temp_roots.truncate(temp_root_base);
                        return Err(e);
                    }
                }
            }
            CompiledBacking::Static(_) => None,
        };

        // Phase 3 (infallible): Commit imports, memories, functions, globals,
        // tables, and `VmCtx`. Zero `?` may appear below until `self.instances.push`.
        let instance_id = self.instances.len() as u32;
        let mut func_addrs: Vec<u32> = Vec::with_capacity(total_module_funcs);
        let mut import_targets: Vec<ResolvedFunc> = Vec::with_capacity(num_imported_funcs);

        for pending in pending_funcs {
            let addr = match pending {
                PendingFuncImport::Existing(addr) => addr,
                PendingFuncImport::NewHost(ty, cid, cft, callback) => self
                    .push_func_entity_with_canon(ty, cid, cft, false, FuncKind::Host { callback }),
            };
            func_addrs.push(addr);
            let target = match &self.funcs[addr as usize].kind {
                FuncKind::Wasm {
                    entry_ptr,
                    vmctx,
                    mem0_base,
                    ..
                } => ResolvedFunc {
                    entry_ptr: *entry_ptr,
                    vmctx: *vmctx,
                    mem0_base: *mem0_base,
                    func_addr: u64::from(addr),
                },
                FuncKind::Host { .. } => ResolvedFunc {
                    entry_ptr: ptr::null(),
                    vmctx: ptr::null_mut(),
                    mem0_base: ptr::null_mut(),
                    func_addr: u64::from(addr),
                },
            };
            import_targets.push(target);
        }

        // Commit local memories and build per-instance `memory_ids` + `memory_ptrs`.
        let mut memory_ids: Vec<u32> = Vec::with_capacity(imported_mems.len() + new_memories.len());
        memory_ids.extend_from_slice(&imported_mems);
        for entity in new_memories {
            let slab_start = entity.mem.base_ptr() as u64;
            let slab_end = slab_start.saturating_add(entity.mem.slab_len() as u64);
            let addr = self.memories.len() as u32;
            self.memories.push(entity);
            self.mem_slabs.push(MemSlab {
                start: slab_start,
                end: slab_end,
            });
            memory_ids.push(addr);
        }
        self.total_memory_pages = new_total_mem_pages;

        let mut memory_ptrs: Vec<*mut MemoryView> = Vec::with_capacity(memory_ids.len());
        for &addr in &memory_ids {
            let view_ptr: *mut MemoryView = &raw mut self.memories[addr as usize].view;
            memory_ptrs.push(view_ptr);
        }
        let mem0_base = memory_ids.first().map_or(ptr::null_mut(), |&addr| {
            self.memories[addr as usize].view.base
        });

        // Allocate VmCtx box now so local FuncEntities can record its stable pointer.
        let mut vmctx = Box::new(VmCtx {
            store_rt: &raw mut *self.store_rt,
            helpers: &raw const RUNTIME_HELPERS,
            memories: ptr::null(),
            globals: ptr::null(),
            func_addrs: ptr::null(),
            import_targets: ptr::null(),
            mem0_base,
            instance_id,
            tables: ptr::null(),
            type_ids: ptr::null(),
        });
        let vmctx_ptr: *mut VmCtx = &raw mut *vmctx;

        // Register all locally defined functions in `self.funcs`.
        let func_ptrs = compiled.func_ptrs();
        for (local_idx, &entry_ptr) in func_ptrs.iter().enumerate().skip(num_imported_funcs) {
            let mod_type_idx = match compiled.backing() {
                CompiledBacking::Dynamic(d) => d.validated.func_types()[local_idx],
                CompiledBacking::Static(s) => s.func_types[local_idx],
            };
            let cid = store_type_ids[mod_type_idx as usize];
            let canon_ty = self
                .types
                .get(cid)
                .and_then(|e| e.as_func())
                .expect("validated local func type")
                .clone();
            let (params, results) = compiled
                .func_type_slices(local_idx as u32)
                .expect("validated local func type");
            let addr = self.push_func_entity_with_canon(
                FuncType {
                    params: params.to_vec(),
                    results: results.to_vec(),
                },
                cid,
                canon_ty,
                false,
                FuncKind::Wasm {
                    entry_ptr,
                    vmctx: vmctx_ptr,
                    mem0_base,
                },
            );
            func_addrs.push(addr);
        }

        // Register this module's code arena in `self.code_ranges` (deduped).
        let code_range = CodeRange {
            start: compiled.arena().base() as u64,
            end: compiled.arena().end() as u64,
        };
        if !self.code_ranges.contains(&code_range) {
            self.code_ranges.push(code_range);
        }

        // Commit pre-evaluated globals, allocate local tables, and attach segments.
        debug_assert_eq!(func_addrs, predicted_func_addrs);
        let mut global_ids: Vec<u32> = Vec::with_capacity(imported_globals.len() + 8);
        global_ids.extend_from_slice(&imported_globals);

        let mut table_ids: Vec<u32> = Vec::with_capacity(imported_tables.len() + local_table_count);
        table_ids.extend_from_slice(&imported_tables);
        let mut tag_ids: Vec<u32> = Vec::with_capacity(imported_tags.len() + 4);
        tag_ids.extend_from_slice(&imported_tags);

        let mut active_elems_to_apply: Vec<(usize, u64, Vec<RawVal>)> = Vec::new();
        let mut active_data_to_apply: Vec<(usize, u64, Cow<'static, [u8]>)> = Vec::new();
        let elem_segments: Vec<Option<Cow<'static, [RawVal]>>>;
        let data_segments: Vec<Option<Cow<'static, [u8]>>>;
        let max_params: usize;
        let max_results: usize;

        let mut new_table_bufs = new_table_bufs.into_iter();
        match compiled.backing() {
            CompiledBacking::Dynamic(d) => {
                let module = d.validated.module();
                let prepared = prepared_dynamic.expect("prepared dynamic inits");

                for (g, val) in module.globals.iter().zip(prepared.global_vals) {
                    let canon_val_type = self
                        .types
                        .resolve_val_type(g.ty.val_type, &store_type_ids)
                        .expect("validated global val type");
                    let addr = self.globals.len() as u32;
                    self.globals.push(Box::new(GlobalEntity {
                        val,
                        ty: g.ty,
                        canon_val_type,
                    }));
                    global_ids.push(addr);
                }

                type TagParamPair = (Arc<[ValType]>, Box<[CanonValType]>);
                let mut shared_tag_params: HashMap<u32, TagParamPair> = HashMap::new();
                for tt in &module.tags {
                    let (params, canon_params) = shared_tag_params
                        .entry(tt.type_idx)
                        .or_insert_with(|| {
                            let cid = store_type_ids[tt.type_idx as usize];
                            let cparams = self
                                .types
                                .get(cid)
                                .and_then(|e| e.as_func())
                                .expect("validated tag is func")
                                .params
                                .clone();
                            let vparams = Arc::from(
                                module
                                    .func_type(tt.type_idx)
                                    .expect("validated tag is func")
                                    .params
                                    .clone()
                                    .into_boxed_slice(),
                            );
                            (vparams, cparams)
                        })
                        .clone();
                    let canon_type_id = store_type_ids[tt.type_idx as usize];
                    let addr = self.tags.len() as u32;
                    self.tags.push(TagEntity {
                        canon_type_id,
                        is_standalone_host: false,
                        params,
                        canon_params,
                    });
                    tag_ids.push(addr);
                }

                for (td, init_val) in module.tables.iter().zip(prepared.table_inits) {
                    let canon_elem_type = self
                        .types
                        .resolve_ref_type(td.ty.elem_type, &store_type_ids)
                        .expect("validated table elem type");
                    let len = td.ty.limits.min as usize;
                    let mut elems = new_table_bufs
                        .next()
                        .expect("pre-allocated local table buffer");
                    elems.resize(len, init_val);
                    let addr = self.tables.len() as u32;
                    self.tables.push(Table::new(
                        td.ty.elem_type,
                        canon_elem_type,
                        td.ty.limits.is_64,
                        td.ty.limits.max,
                        elems,
                    ));
                    table_ids.push(addr);
                }
                self.total_table_elements = new_total_tab_elems;

                active_elems_to_apply = prepared.active_elems;
                elem_segments = prepared.elem_segments;
                active_data_to_apply = prepared.active_data;
                data_segments = prepared.data_segments;
                // All pre-evaluated GC objects are now rooted in globals/tables/elem_segments.
                self.active_temp_roots.truncate(temp_root_base);

                let max_struct_fields = module
                    .types
                    .iter()
                    .filter_map(|t| t.as_struct().map(|st| st.fields.len()))
                    .max()
                    .unwrap_or(0);
                let max_array_fixed = module
                    .codes
                    .iter()
                    .enumerate()
                    .flat_map(|(local_i, b)| {
                        let max_s = d.validated.func_layouts()[local_i].max_stack();
                        b.body.iter().filter_map(move |i| match *i {
                            Instr::Gc(GcInstr::ArrayNewFixed { len, .. }) => {
                                Some((len as usize).min(max_s))
                            }
                            _ => None,
                        })
                    })
                    .max()
                    .unwrap_or(0);
                max_params = module
                    .types
                    .iter()
                    .filter_map(|t| t.as_func().map(|ft| ft.params.len()))
                    .max()
                    .unwrap_or(0)
                    .max(max_struct_fields)
                    .max(max_array_fixed)
                    .max(6);
                max_results = module
                    .types
                    .iter()
                    .filter_map(|t| t.as_func().map(|ft| ft.results.len()))
                    .max()
                    .unwrap_or(0)
                    .max(4);
            }
            CompiledBacking::Static(s) => {
                let is_identity_funcs = func_addrs.iter().enumerate().all(|(i, &a)| a == i as u32);
                let remap_funcref = |raw: RawVal| -> RawVal {
                    if raw.is_null_ref() || is_identity_funcs {
                        raw
                    } else {
                        RawVal(u64::from(func_addrs[raw.as_u64() as usize]))
                    }
                };

                for g in s.globals {
                    let val = if g.val_type == ValType::FUNCREF {
                        ValSlot::from_raw(remap_funcref(g.init.as_raw()))
                    } else {
                        g.init
                    };
                    let canon_val_type = self
                        .types
                        .resolve_val_type(g.val_type, &store_type_ids)
                        .expect("static global val type");
                    let addr = self.globals.len() as u32;
                    self.globals.push(Box::new(GlobalEntity {
                        val,
                        ty: GlobalType {
                            val_type: g.val_type,
                            mutable: g.mutable,
                        },
                        canon_val_type,
                    }));
                    global_ids.push(addr);
                }

                type TagParamPair = (Arc<[ValType]>, Box<[CanonValType]>);
                let mut shared_tag_params: HashMap<u32, TagParamPair> = HashMap::new();
                for &ty_idx in s.tags {
                    let (params, canon_params) = shared_tag_params
                        .entry(ty_idx)
                        .or_insert_with(|| {
                            let cid = store_type_ids[ty_idx as usize];
                            let cparams = self
                                .types
                                .get(cid)
                                .and_then(|e| e.as_func())
                                .expect("static tag is func")
                                .params
                                .clone();
                            (Arc::from(s.types[ty_idx as usize].params), cparams)
                        })
                        .clone();
                    let canon_type_id = store_type_ids[ty_idx as usize];
                    let addr = self.tags.len() as u32;
                    self.tags.push(TagEntity {
                        canon_type_id,
                        is_standalone_host: false,
                        params,
                        canon_params,
                    });
                    tag_ids.push(addr);
                }

                for td in s.tables {
                    let init_val = if td.ty.elem_type == RefType::FUNCREF {
                        remap_funcref(td.init)
                    } else {
                        td.init
                    };
                    let canon_elem_type = self
                        .types
                        .resolve_ref_type(td.ty.elem_type, &store_type_ids)
                        .expect("static table elem type");
                    let len = td.ty.limits.min as usize;
                    let mut elems = new_table_bufs
                        .next()
                        .expect("pre-allocated local table buffer");
                    elems.resize(len, init_val);
                    let addr = self.tables.len() as u32;
                    self.tables.push(Table::new(
                        td.ty.elem_type,
                        canon_elem_type,
                        td.ty.limits.is_64,
                        td.ty.limits.max,
                        elems,
                    ));
                    table_ids.push(addr);
                }
                self.total_table_elements = new_total_tab_elems;

                for seg in s.active_elems {
                    let t_addr = table_ids[seg.table_idx as usize] as usize;
                    let is_func = self.tables[t_addr].elem_type == RefType::FUNCREF;
                    let values: Vec<RawVal> = if is_func && !is_identity_funcs {
                        seg.values.iter().map(|&v| remap_funcref(v)).collect()
                    } else {
                        seg.values.to_vec()
                    };
                    active_elems_to_apply.push((t_addr, seg.offset, values));
                }
                elem_segments = s
                    .passive_elems
                    .iter()
                    .map(|opt| {
                        opt.map(|vals| {
                            if is_identity_funcs {
                                Cow::Borrowed(vals)
                            } else {
                                Cow::Owned(vals.iter().map(|&v| remap_funcref(v)).collect())
                            }
                        })
                    })
                    .collect();

                for seg in s.active_data {
                    let m_addr = memory_ids[seg.mem_idx as usize] as usize;
                    active_data_to_apply.push((
                        m_addr,
                        seg.offset,
                        Cow::Borrowed(s.data_slice(seg.range)),
                    ));
                }
                data_segments = s
                    .passive_data
                    .iter()
                    .map(|opt| opt.map(|r| Cow::Borrowed(s.data_slice(r))))
                    .collect();

                max_params = s.max_params;
                max_results = s.max_results;
            }
        }

        if self.call_args.len() < max_params {
            self.call_args.resize(max_params, ValSlot::ZERO);
        }
        if self.call_rets.len() < max_results {
            self.call_rets.resize(max_results, ValSlot::ZERO);
        }

        let mut global_ptrs: Vec<*mut ValSlot> = Vec::with_capacity(global_ids.len());
        for &addr in &global_ids {
            let val_ptr: *mut ValSlot = &raw mut self.globals[addr as usize].val;
            global_ptrs.push(val_ptr);
        }

        let mut table_ptrs: Vec<*const TableView> = Vec::with_capacity(table_ids.len());
        for &addr in &table_ids {
            let view_ptr: *const TableView = &raw const *self.tables[addr as usize].view;
            table_ptrs.push(view_ptr);
        }

        let type_ids: Box<[u32]> = store_type_ids.iter().map(|cid| cid.as_u32()).collect();

        let memory_ptrs = memory_ptrs.into_boxed_slice();
        let global_ptrs = global_ptrs.into_boxed_slice();
        let table_ptrs = table_ptrs.into_boxed_slice();
        let func_addrs = func_addrs.into_boxed_slice();
        let import_targets = import_targets.into_boxed_slice();

        vmctx.memories = memory_ptrs.as_ptr();
        vmctx.globals = global_ptrs.as_ptr();
        vmctx.tables = table_ptrs.as_ptr();
        vmctx.type_ids = type_ids.as_ptr();
        vmctx.func_addrs = func_addrs.as_ptr();
        vmctx.import_targets = import_targets.as_ptr();

        self.instances.push(InstanceState {
            compiled,
            memory_ids: memory_ids.into_boxed_slice(),
            _memory_ptrs: memory_ptrs,
            table_ids: table_ids.into_boxed_slice(),
            _table_ptrs: table_ptrs,
            store_type_ids: type_ids,
            global_ids: global_ids.into_boxed_slice(),
            _global_ptrs: global_ptrs,
            tag_ids: tag_ids.into_boxed_slice(),
            func_addrs,
            _import_targets: import_targets,
            data_segments,
            elem_segments,
            ctx: vmctx,
            start_executed: false,
        });

        // Synchronize cached raw pointers immediately after Phase 3 commit so an
        // OOB trap in Phase 4/5 never leaves dangling `store_rt`/`trap_frame` pointers.
        self.sync_runtime_pointers();

        // Phase 4: Apply active element segments in spec order.
        for (t_addr, off, values) in active_elems_to_apply {
            apply_active_elem(&mut self.tables[t_addr], off, &values)?;
        }

        // Phase 5: Apply active data segments in spec order.
        for (m_addr, off, data) in active_data_to_apply {
            apply_active_data(&mut self.memories[m_addr].mem, off, &data)?;
        }

        Ok(InstanceId {
            store_id: self.id,
            id: instance_id,
        })
    }

    /// Executes the `start` function of `inst` at most once.
    pub(crate) fn run_start(&mut self, inst: InstanceId) -> Result<(), Trap> {
        debug_assert_eq!(inst.store_id, self.id);
        let state = &mut self.instances[inst.id as usize];
        if state.start_executed {
            return Ok(());
        }
        state.start_executed = true;
        if let Some(start_idx) = state.compiled.start() {
            // Execute via `inst`'s compiled function pointer so an imported host
            // `start` function runs through `inst`'s stub with `inst`'s `VmCtx`
            // (preserving access to `inst`'s linear memories).
            self.exec_instance_func_idx_unchecked(inst, start_idx, &[], &mut [])?;
        }
        Ok(())
    }

    /// Looks up an export of `inst` by name.
    pub fn export(&self, inst: InstanceId, name: &str) -> Option<ExternVal> {
        if inst.store_id != self.id {
            return None;
        }
        let state = self.instances.get(inst.id as usize)?;
        let (kind, idx) = state.compiled.export(name)?;
        let idx = idx as usize;
        let store_id = self.id;
        Some(match kind {
            ExportKind::Func => ExternVal::Func(FuncHandle {
                store_id,
                id: state.func_addrs[idx],
            }),
            ExportKind::Table => ExternVal::Table(TableHandle {
                store_id,
                id: state.table_ids[idx],
            }),
            ExportKind::Memory => ExternVal::Memory(MemoryHandle {
                store_id,
                id: state.memory_ids[idx],
            }),
            ExportKind::Global => ExternVal::Global(GlobalHandle {
                store_id,
                id: state.global_ids[idx],
            }),
            ExportKind::Tag => ExternVal::Tag(TagHandle {
                store_id,
                id: state.tag_ids[idx],
            }),
        })
    }

    /// Returns all `(name, ExternVal)` exports of `inst`.
    pub fn exports(&self, inst: InstanceId) -> Vec<(String, ExternVal)> {
        if inst.store_id != self.id {
            return Vec::new();
        }
        let Some(state) = self.instances.get(inst.id as usize) else {
            return Vec::new();
        };
        let mut out = Vec::new();
        match state.compiled.backing() {
            CompiledBacking::Dynamic(d) => {
                for exp in &d.validated.module().exports {
                    if let Some(ev) = self.export(inst, &exp.name) {
                        out.push((exp.name.clone(), ev));
                    }
                }
            }
            CompiledBacking::Static(s) => {
                for exp in s.exports {
                    if let Some(ev) = self.export(inst, exp.name) {
                        out.push((exp.name.to_owned(), ev));
                    }
                }
            }
        }
        out
    }

    /// Reads the committed bytes of `mem`.
    pub fn memory(&self, mem: MemoryHandle) -> Option<&[u8]> {
        if mem.store_id != self.id {
            return None;
        }
        self.memories.get(mem.id as usize).map(|m| m.mem.as_slice())
    }

    /// Mutably accesses the committed bytes of `mem`.
    pub fn memory_mut(&mut self, mem: MemoryHandle) -> Option<&mut [u8]> {
        if mem.store_id != self.id {
            return None;
        }
        self.memories
            .get_mut(mem.id as usize)
            .map(|m| m.mem.as_mut_slice())
    }

    /// Reads the current value of `global`.
    pub fn get_global(&self, global: GlobalHandle) -> Option<Val> {
        if global.store_id != self.id {
            return None;
        }
        let g = self.globals.get(global.id as usize)?;
        Some(self.slot_to_val(g.canon_val_type, g.val))
    }

    /// Writes a new value to a mutable `global`.
    pub fn set_global(&mut self, global: GlobalHandle, val: Val) -> Result<(), LinkError> {
        if global.store_id != self.id {
            return Err(LinkError::ExportNotFound(format!("global {}", global.id)));
        }
        let (mutable, canon_ty, val_ty) = {
            let g = self
                .globals
                .get(global.id as usize)
                .ok_or_else(|| LinkError::ExportNotFound(format!("global {}", global.id)))?;
            (g.ty.mutable, g.canon_val_type, g.ty.val_type)
        };
        if !mutable {
            return Err(LinkError::ImportTypeMismatch {
                module: String::new(),
                name: format!("immutable global {}", global.id),
            });
        }
        self.validate_val_canon(0, val, canon_ty, val_ty)?;
        let slot = self.val_to_slot_checked(val)?;
        self.globals[global.id as usize].val = slot;
        Ok(())
    }

    /// Reads a global exported from `inst` by name.
    pub fn get_export_global(&self, inst: InstanceId, export_name: &str) -> Result<Val, LinkError> {
        match self.export(inst, export_name) {
            Some(ExternVal::Global(h)) => Ok(self.get_global(h).expect("valid global handle")),
            _ => Err(LinkError::ExportNotFound(export_name.to_owned())),
        }
    }

    /// Invokes an exported function of `inst` by name.
    pub fn call(
        &mut self,
        inst: InstanceId,
        export_name: &str,
        args: &[Val],
    ) -> Result<Vec<Val>, LinkError> {
        if inst.store_id != self.id {
            return Err(LinkError::ExportNotFound(export_name.to_owned()));
        }
        let Some(state) = self.instances.get(inst.id as usize) else {
            return Err(LinkError::ExportNotFound(export_name.to_owned()));
        };
        let Some((ExportKind::Func, func_idx)) = state.compiled.export(export_name) else {
            return Err(LinkError::ExportNotFound(export_name.to_owned()));
        };
        let func_addr = state.func_addrs[func_idx as usize];
        let num_results = self.validate_func_call_args(func_addr, args)?;
        let mut results = vec![Val::I32(0); num_results];
        // Execute via `inst`'s compiled function table so a re-exported host
        // import runs with `inst`'s `VmCtx` and sees `inst`'s linear memories.
        self.exec_instance_func_idx_unchecked(inst, func_idx, args, &mut results)
            .map_err(LinkError::Trap)?;
        Ok(results)
    }

    /// Invokes a function handle in this store, allocating a result `Vec`.
    pub fn call_func(&mut self, func: FuncHandle, args: &[Val]) -> Result<Vec<Val>, LinkError> {
        if func.store_id != self.id {
            return Err(LinkError::InvalidFuncIndex(func.id));
        }
        let num_results = self.validate_func_call_args(func.id, args)?;
        let mut results = vec![Val::I32(0); num_results];
        self.exec_func_addr_unchecked(func.id, args, &mut results)
            .map_err(LinkError::Trap)?;
        Ok(results)
    }

    /// Invokes a function handle in this store, writing results into `results`.
    pub fn call_func_into(
        &mut self,
        func: FuncHandle,
        args: &[Val],
        results: &mut [Val],
    ) -> Result<(), LinkError> {
        if func.store_id != self.id {
            return Err(LinkError::InvalidFuncIndex(func.id));
        }
        let expected_results = self.validate_func_call_args(func.id, args)?;
        if results.len() != expected_results {
            return Err(LinkError::ResultMismatch {
                expected: expected_results,
                found: results.len(),
            });
        }
        self.exec_func_addr_unchecked(func.id, args, results)
            .map_err(LinkError::Trap)
    }

    /// Returns remaining total fuel (current slice + banked budget).
    pub fn fuel_remaining(&self) -> u64 {
        if self.store_rt.fuel_budget == u64::MAX {
            u64::MAX
        } else {
            self.store_rt
                .fuel_budget
                .saturating_add(self.store_rt.fuel_remaining)
        }
    }

    /// Returns total fuel units consumed so far (including under unlimited budgets).
    pub fn fuel_consumed(&self) -> u64 {
        self.store_rt
            .fuel_granted
            .saturating_sub(self.store_rt.fuel_remaining)
    }

    fn sync_runtime_pointers(&mut self) {
        let self_ptr: *mut Self = &raw mut *self;
        self.store_rt.call_args = self.call_args.as_mut_ptr();
        self.store_rt.call_rets = self.call_rets.as_mut_ptr();
        self.store_rt.trap_frame = &raw mut *self.trap_frame;
        self.store_rt.store = self_ptr;
        self.store_rt.funcs_ptr = self.func_entries.as_ptr();
        self.store_rt.funcs_len = self.func_entries.len();
        self.trap_frame.code_ranges = self.code_ranges.as_ptr();
        self.trap_frame.code_range_count = self.code_ranges.len();
        self.trap_frame.mem_slabs = self.mem_slabs.as_ptr();
        self.trap_frame.mem_slab_count = self.mem_slabs.len();
    }

    #[inline]
    fn apply_stack_bounds(&mut self, bounds: StackBounds) {
        self.trap_frame.stack_guard_start = bounds.guard_start;
        self.trap_frame.stack_guard_end = bounds.guard_end;
        self.store_rt.stack_limit = bounds.host_limit;
    }

    fn validate_func_call_args(&self, func_addr: u32, args: &[Val]) -> Result<usize, LinkError> {
        let entry = self
            .funcs
            .get(func_addr as usize)
            .ok_or(LinkError::InvalidFuncIndex(func_addr))?;
        if args.len() != entry.canon_ty.params.len() {
            return Err(LinkError::ArgumentMismatch {
                expected: entry.canon_ty.params.len(),
                found: args.len(),
            });
        }
        for (i, ((&arg, &canon_ty), &vt)) in args
            .iter()
            .zip(entry.canon_ty.params.iter())
            .zip(entry.ty.params.iter())
            .enumerate()
        {
            self.validate_val_canon(i, arg, canon_ty, vt)?;
        }
        Ok(entry.canon_ty.results.len())
    }

    fn exec_func_addr_unchecked(
        &mut self,
        func_addr: u32,
        args: &[Val],
        results: &mut [Val],
    ) -> Result<(), Trap> {
        match self.funcs[func_addr as usize].kind {
            FuncKind::Wasm {
                entry_ptr,
                vmctx,
                mem0_base,
                ..
            } => self
                .exec_wasm_entry_unchecked(func_addr, entry_ptr, vmctx, mem0_base, args, results),
            FuncKind::Host { .. } => self.exec_host_func_direct(func_addr, args, results),
        }
    }

    /// Executes a function by local `(inst, func_idx)` via `inst`'s compiled `func_ptrs`
    /// (preserving `inst`'s `VmCtx` when invoking a re-exported or imported host callback).
    fn exec_instance_func_idx_unchecked(
        &mut self,
        inst: InstanceId,
        func_idx: u32,
        args: &[Val],
        results: &mut [Val],
    ) -> Result<(), Trap> {
        debug_assert_eq!(inst.store_id, self.id);
        let state = &mut self.instances[inst.id as usize];
        let func_addr = state.func_addrs[func_idx as usize];
        let entry_ptr = state.compiled.func_ptrs()[func_idx as usize];
        let vmctx = &raw mut *state.ctx;
        let mem0_base = state.ctx.mem0_base;
        self.exec_wasm_entry_unchecked(func_addr, entry_ptr, vmctx, mem0_base, args, results)
    }

    fn exec_host_func_direct(
        &mut self,
        func_addr: u32,
        args: &[Val],
        results: &mut [Val],
    ) -> Result<(), Trap> {
        let store_id = self.id;
        self.last_host_error = None;
        self.pending_trap = None;
        self.sync_runtime_pointers();

        let callback = {
            let entry = &self.funcs[func_addr as usize];
            let FuncKind::Host { callback } = &entry.kind else {
                unreachable!("checked Host");
            };
            for (slot, &ty) in results.iter_mut().zip(entry.ty.results.iter()) {
                *slot = Val::default_for(ty);
            }
            Arc::clone(callback)
        };
        let temp_root_base = self.active_temp_roots.len();
        for &arg in args {
            if let Val::GcRef(Some(r)) = arg {
                self.active_temp_roots.push(r.raw);
            }
        }
        let outcome = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let mut caller = HostCaller {
                store: self,
                caller_inst_id: None,
                caller_ctx: ptr::null_mut(),
            };
            callback(&mut caller, args, results)
        }));
        self.active_temp_roots.truncate(temp_root_base);
        if let Some(code) = self.pending_trap.take() {
            return Err(code.into_trap(None));
        }
        match outcome {
            Ok(Ok(())) => {
                let func = &self.funcs[func_addr as usize];
                for (i, ((&val, &canon_ty), &vt)) in results
                    .iter()
                    .zip(func.canon_ty.results.iter())
                    .zip(func.ty.results.iter())
                    .enumerate()
                {
                    if let Err(err) = self.validate_val_canon(i, val, canon_ty, vt) {
                        return Err(Trap::HostError(format!(
                            "host import invalid return: {err}"
                        )));
                    }
                }
                Ok(())
            }
            Ok(Err(err)) => match err.thrown_exception() {
                Some(exn) => {
                    if exn.store_id != store_id || !self.exns.contains(exn.id) {
                        return Err(Trap::HostError(
                            "host threw unknown exception handle".to_owned(),
                        ));
                    }
                    Err(Trap::UncaughtException(exn))
                }
                None => Err(Trap::HostError(err.into_string())),
            },
            Err(payload) => Err(Trap::HostError(format_panic_payload(payload))),
        }
    }

    fn exec_wasm_entry_unchecked(
        &mut self,
        func_addr: u32,
        func_ptr: *const u8,
        vmctx_ptr: *mut VmCtx,
        mem0_base: *mut u8,
        args: &[Val],
        results: &mut [Val],
    ) -> Result<(), Trap> {
        ensure_thread_alt_stack().map_err(|e| Trap::HostError(e.to_string()))?;
        // Snapshot the outer `TrapFrame` recovery registers so re-entrant
        // execution (such as a dynamic module's `start` function inside
        // `OP_MODULE_INSTANTIATE`) restores the caller's live recovery context
        // instead of clobbering it or re-initializing `owned_stack`.
        let prev_tf = *self.trap_frame;
        let prev_sp_rbp = self.store_rt.gc_safepoint_rbp;
        let prev_sp_pc = self.store_rt.gc_safepoint_pc;
        self.store_rt.gc_safepoint_rbp = 0;
        self.store_rt.gc_safepoint_pc = 0;
        let on_guarded_stack = self.on_external_fiber || prev_tf.active != 0;
        if !on_guarded_stack && self.owned_stack.is_none() {
            let stack =
                FiberStack::new(self.stack_bytes).map_err(|e| Trap::HostError(e.to_string()))?;
            self.apply_stack_bounds(stack.bounds());
            self.owned_stack = Some(stack);
        }
        if self.call_args.len() < args.len().max(6) {
            self.call_args.resize(args.len().max(6), ValSlot::ZERO);
        }
        if self.call_rets.len() < results.len().max(4) {
            self.call_rets.resize(results.len().max(4), ValSlot::ZERO);
        }
        self.last_host_error = None;
        self.pending_trap = None;
        self.pending_exception = None;
        self.trap_frame.has_trapped_fuel = 0;
        self.trap_frame.trapped_fuel = 0;
        // Convert public args into ABI slots (boxing any `Val::ExternRef(Some)`).
        // Pre-root ALL validated `Val::GcRef` inputs before boxing any `ExternRef`
        // so boxing arg `i` cannot sweep a later unrooted `GcRef` arg `j > i`,
        // and root each converted slot until JIT enters.
        let temp_root_base = self.active_temp_roots.len();
        for &v in args {
            if let Val::GcRef(Some(r)) = v {
                self.active_temp_roots.push(r.raw);
            }
        }
        for (i, &v) in args.iter().enumerate() {
            let slot = self.val_to_slot_checked(v).map_err(|e| {
                self.active_temp_roots.truncate(temp_root_base);
                self.store_rt.gc_safepoint_rbp = prev_sp_rbp;
                self.store_rt.gc_safepoint_pc = prev_sp_pc;
                Trap::HostError(e.to_string())
            })?;
            self.call_args[i] = slot;
            self.active_temp_roots.push(slot.as_raw());
        }
        self.active_temp_roots.truncate(temp_root_base);
        let initial_fuel = self.store_rt.fuel_remaining;

        // Refresh all cached `StoreRuntime` / `TrapFrame` raw pointers AFTER all
        // `self` mutations so provenance is fresh under Stacked/Tree Borrows.
        self.sync_runtime_pointers();

        let code = if on_guarded_stack {
            let trap_frame_ptr = self.store_rt.trap_frame;
            let _trap_guard = TrapFrameGuard::activate(trap_frame_ptr);
            // SAFETY: Already executing on a guarded fiber stack.
            unsafe {
                (enter_jit_fn())(
                    trap_frame_ptr,
                    vmctx_ptr.cast::<u8>(),
                    func_ptr,
                    mem0_base,
                    initial_fuel,
                )
            }
        } else {
            let mut call_state = DirectCallArgs {
                caller_rsp: 0,
                trap_frame: self.store_rt.trap_frame,
                vmctx: vmctx_ptr.cast::<u8>(),
                func_ptr,
                mem0_base,
                initial_fuel,
                code: 0,
            };
            let stack = self.owned_stack.as_mut().expect("allocated above");
            let fiber_rsp =
                stack.init_frame(direct_call_fiber_entry, (&raw mut call_state).cast::<u8>());
            // Refresh `store_rt.store` after `self.owned_stack` borrow ends.
            self.store_rt.store = &raw mut *self;
            let trap_frame_ptr = self.store_rt.trap_frame;
            call_state.trap_frame = trap_frame_ptr;

            {
                let _trap_guard = TrapFrameGuard::activate(trap_frame_ptr);
                // SAFETY: Switches onto `self.owned_stack` for the duration of the guest call
                // and returns cleanly to `call_state.caller_rsp` after normal exit or trap.
                unsafe { fiber_switch(&raw mut call_state.caller_rsp, fiber_rsp) };
            }
            call_state.code
        };

        let trapped_fuel =
            (self.trap_frame.has_trapped_fuel != 0).then_some(self.trap_frame.trapped_fuel);
        self.trap_frame.has_trapped_fuel = 0;
        self.store_rt.gc_safepoint_rbp = prev_sp_rbp;
        self.store_rt.gc_safepoint_pc = prev_sp_pc;

        // Restore outer recovery context if this was a re-entrant call, preserving
        // any newly registered `code_ranges` / `mem_slabs`.
        if prev_tf.active != 0 {
            self.trap_frame.active = prev_tf.active;
            self.trap_frame.recover_rip = prev_tf.recover_rip;
            self.trap_frame.saved_rsp = prev_tf.saved_rsp;
            self.trap_frame.saved_rbp = prev_tf.saved_rbp;
            self.trap_frame.saved_rbx = prev_tf.saved_rbx;
            self.trap_frame.saved_r12 = prev_tf.saved_r12;
            self.trap_frame.saved_r13 = prev_tf.saved_r13;
            self.trap_frame.saved_r14 = prev_tf.saved_r14;
            self.trap_frame.saved_r15 = prev_tf.saved_r15;
            self.sync_runtime_pointers();
        } else {
            debug_assert!(self.active_jit_chains.is_empty());
            self.active_jit_chains.clear();
            self.active_temp_roots.clear();
        }

        if code != 0 {
            if let Some(tfuel) = trapped_fuel {
                self.store_rt.fuel_remaining = tfuel;
            }
            let tc = TrapCode::from_u64(code);
            if tc == TrapCode::UncaughtException {
                let exn = self.pending_exception.take().unwrap_or(ExnRef::INVALID);
                return Err(Trap::UncaughtException(exn));
            }
            let err = self.last_host_error.take();
            return Err(tc.into_trap(err));
        }

        let func = &self.funcs[func_addr as usize];
        for (i, (slot, &ty)) in results
            .iter_mut()
            .zip(func.canon_ty.results.iter())
            .enumerate()
        {
            *slot = self.slot_to_val(ty, self.call_rets[i]);
        }
        Ok(())
    }

    fn eval_const_expr_with_gc_retry(
        &mut self,
        instrs: &[Instr],
        globals: &[ValSlot],
        func_addrs: &[u32],
        store_type_ids: &[CanonicalTypeId],
    ) -> Result<ValSlot, LinkError> {
        match eval_const_expr_gc(
            instrs,
            globals,
            func_addrs,
            store_type_ids,
            &self.types,
            &mut self.gc,
        ) {
            Ok(v) => Ok(v),
            Err(LinkError::GcQuotaExceeded) => {
                self.collect_gc();
                eval_const_expr_gc(
                    instrs,
                    globals,
                    func_addrs,
                    store_type_ids,
                    &self.types,
                    &mut self.gc,
                )
            }
            Err(e) => Err(e),
        }
    }
}

/// Live standalone WebAssembly module instance (ergonomic single-instance
/// wrapper over a [`Store`]).
pub struct Instance {
    store: Box<Store>,
    linked_ids: Vec<InstanceId>,
    id: InstanceId,
}

impl Instance {
    /// Instantiates a compiled module with explicit default-deny `imports` and `config`,
    /// running the module's `start` function (if any) on a guarded fiber stack.
    pub fn instantiate(
        compiled: Arc<CompiledModule>,
        imports: &Imports,
        config: InstanceConfig,
    ) -> Result<Box<Self>, LinkError> {
        let mut instance = Self::instantiate_unstarted(compiled, imports, config)?;
        instance.run_start().map_err(LinkError::Trap)?;
        Ok(instance)
    }

    /// Links imports and allocates memories, globals, tables, and active segments
    /// without invoking the module's `start` function yet (used by [`crate::kernel::Kernel`]
    /// so `start` executes inside the scheduled domain fiber).
    pub(crate) fn instantiate_unstarted(
        compiled: Arc<CompiledModule>,
        imports: &Imports,
        config: InstanceConfig,
    ) -> Result<Box<Self>, LinkError> {
        let mut store = Box::new(Store::new(config));
        let id = store.instantiate_unstarted(compiled, imports)?;
        Ok(Box::new(Self {
            store,
            linked_ids: Vec::new(),
            id,
        }))
    }

    /// Instantiates `linked_modules` in order inside the same [`Store`],
    /// exposing each library's exports under its configured module name to
    /// subsequent libraries and the primary `compiled` module, without running
    /// any `start` functions yet.
    pub(crate) fn instantiate_unstarted_with_links(
        compiled: Arc<CompiledModule>,
        linked_modules: &[(String, Arc<CompiledModule>)],
        mut imports: Imports,
        config: InstanceConfig,
    ) -> Result<Box<Self>, LinkError> {
        let mut store = Box::new(Store::new(config));
        let mut linked_ids = Vec::with_capacity(linked_modules.len());
        for (mod_name, lib_mod) in linked_modules {
            let lib_id = store.instantiate_unstarted(Arc::clone(lib_mod), &imports)?;
            imports.add_instance(mod_name.clone(), &store, lib_id);
            linked_ids.push(lib_id);
        }
        let id = store.instantiate_unstarted(compiled, &imports)?;
        Ok(Box::new(Self {
            store,
            linked_ids,
            id,
        }))
    }

    /// Executes linked library `start` functions (in declaration order)
    /// followed by the primary module's `start` function, each at most once.
    pub(crate) fn run_start(&mut self) -> Result<(), Trap> {
        for &lib_id in &self.linked_ids {
            self.store.run_start(lib_id)?;
        }
        self.store.run_start(self.id)
    }

    /// Installs the kernel's atomic cancellation flag pointer on the store.
    pub(crate) fn set_cancelled_flag(&mut self, flag: *const AtomicBool) {
        self.store.store_rt.cancelled = flag;
    }

    /// Configures stack-guard bounds and host-headroom limit on this instance (used by fiber runner).
    pub(crate) fn set_stack_bounds(&mut self, bounds: StackBounds) {
        self.store.apply_stack_bounds(bounds);
        self.store.on_external_fiber = true;
    }

    /// Installs a fuel-slice preemption hook and opaque user data pointer (used by scheduler).
    pub(crate) fn set_fuel_yield_hook(
        &mut self,
        hook: Option<unsafe extern "C" fn(*mut VmCtx)>,
        user_data: *mut u8,
    ) {
        self.store.store_rt.fuel_yield_hook = hook;
        self.store.store_rt.yield_user_data = user_data;
    }

    /// Returns a raw pointer to this instance's [`TrapFrame`].
    pub(crate) fn trap_frame_ptr(&mut self) -> *mut TrapFrame {
        &raw mut *self.store.trap_frame
    }

    /// Returns remaining total fuel (current slice + banked budget).
    pub fn fuel_remaining(&self) -> u64 {
        self.store.fuel_remaining()
    }

    /// Returns total fuel units consumed so far (including under unlimited budgets).
    pub fn fuel_consumed(&self) -> u64 {
        self.store.fuel_consumed()
    }

    /// Reads linear memory `idx` bytes.
    pub fn memory(&self, idx: usize) -> Option<&[u8]> {
        let addr = *self.store.instances[self.id.id as usize]
            .memory_ids
            .get(idx)?;
        self.store.memory(MemoryHandle {
            store_id: self.store.id,
            id: addr,
        })
    }

    /// Mutably accesses linear memory `idx` bytes.
    pub fn memory_mut(&mut self, idx: usize) -> Option<&mut [u8]> {
        let addr = *self.store.instances[self.id.id as usize]
            .memory_ids
            .get(idx)?;
        self.store.memory_mut(MemoryHandle {
            store_id: self.store.id,
            id: addr,
        })
    }

    /// Reads a global variable by export name in O(1) time (dynamic) or binary search (static).
    pub fn get_global(&self, export_name: &str) -> Result<Val, LinkError> {
        self.store.get_export_global(self.id, export_name)
    }

    /// Invokes an exported function by name, allocating a result `Vec`.
    pub fn call(&mut self, export_name: &str, args: &[Val]) -> Result<Vec<Val>, LinkError> {
        let func_idx = self.resolve_export_func(export_name)?;
        self.call_func_idx(func_idx, args)
    }

    /// Invokes an exported function by name, writing results into caller-provided `results`
    /// with zero heap allocation.
    pub fn call_into(
        &mut self,
        export_name: &str,
        args: &[Val],
        results: &mut [Val],
    ) -> Result<(), LinkError> {
        let func_idx = self.resolve_export_func(export_name)?;
        self.call_func_idx_into(func_idx, args, results)
    }

    #[inline]
    fn resolve_export_func(&self, export_name: &str) -> Result<u32, LinkError> {
        match self.store.instances[self.id.id as usize]
            .compiled
            .export(export_name)
        {
            Some((ExportKind::Func, idx)) => Ok(idx),
            _ => Err(LinkError::ExportNotFound(export_name.to_owned())),
        }
    }

    /// Invokes a function by index after verifying index, arity, types, and reference handles.
    pub fn call_func_idx(&mut self, func_idx: u32, args: &[Val]) -> Result<Vec<Val>, LinkError> {
        let num_results = self.validate_call_args(func_idx, args)?;
        let mut results = vec![Val::I32(0); num_results];
        self.exec_func_idx_unchecked(func_idx, args, &mut results)
            .map_err(LinkError::Trap)?;
        Ok(results)
    }

    /// Invokes a function by index and writes typed return values into `results`
    /// with zero heap allocation.
    pub fn call_func_idx_into(
        &mut self,
        func_idx: u32,
        args: &[Val],
        results: &mut [Val],
    ) -> Result<(), LinkError> {
        let expected_results = self.validate_call_args(func_idx, args)?;
        if results.len() != expected_results {
            return Err(LinkError::ResultMismatch {
                expected: expected_results,
                found: results.len(),
            });
        }
        self.exec_func_idx_unchecked(func_idx, args, results)
            .map_err(LinkError::Trap)
    }

    #[inline]
    fn validate_call_args(&self, func_idx: u32, args: &[Val]) -> Result<usize, LinkError> {
        let state = &self.store.instances[self.id.id as usize];
        let func_addr = *state
            .func_addrs
            .get(func_idx as usize)
            .ok_or(LinkError::InvalidFuncIndex(func_idx))?;
        self.store.validate_func_call_args(func_addr, args)
    }

    /// Internal unchecked function invocation (caller has verified `func_idx`, `args`, and `results`).
    pub(crate) fn exec_func_idx_unchecked(
        &mut self,
        func_idx: u32,
        args: &[Val],
        results: &mut [Val],
    ) -> Result<(), Trap> {
        self.store
            .exec_instance_func_idx_unchecked(self.id, func_idx, args, results)
    }
}

#[inline]
fn limits_match(
    actual_is_64: bool,
    actual_min: u64,
    actual_max: Option<u64>,
    expected: Limits,
) -> bool {
    if actual_is_64 != expected.is_64 || actual_min < expected.min {
        return false;
    }
    match (actual_max, expected.max) {
        (_, None) => true,
        (Some(a), Some(e)) => a <= e,
        (None, Some(_)) => false,
    }
}

fn format_panic_payload(payload: Box<dyn std::any::Any + Send>) -> String {
    if let Some(s) = payload.downcast_ref::<&str>() {
        format!("host import panicked: {s}")
    } else if let Some(s) = payload.downcast_ref::<String>() {
        format!("host import panicked: {s}")
    } else {
        "host import panicked".to_owned()
    }
}

fn apply_active_elem(tab: &mut Table, off: u64, values: &[RawVal]) -> Result<(), LinkError> {
    let off = usize::try_from(off).map_err(|_| LinkError::Trap(Trap::UndefinedElement))?;
    let end = off
        .checked_add(values.len())
        .ok_or(LinkError::Trap(Trap::UndefinedElement))?;
    if end > tab.elems.len() {
        return Err(LinkError::Trap(Trap::UndefinedElement));
    }
    tab.elems[off..end].copy_from_slice(values);
    Ok(())
}

fn apply_active_data(mem: &mut LinearMemory, off: u64, data: &[u8]) -> Result<(), LinkError> {
    let off = usize::try_from(off).map_err(|_| LinkError::Trap(Trap::MemoryOutOfBounds))?;
    let end = off
        .checked_add(data.len())
        .ok_or(LinkError::Trap(Trap::MemoryOutOfBounds))?;
    if end > mem.byte_len() {
        return Err(LinkError::Trap(Trap::MemoryOutOfBounds));
    }
    mem.as_mut_slice()[off..end].copy_from_slice(data);
    Ok(())
}

struct DirectCallArgs {
    caller_rsp: usize,
    trap_frame: *mut TrapFrame,
    vmctx: *mut u8,
    func_ptr: *const u8,
    mem0_base: *mut u8,
    initial_fuel: u64,
    code: u64,
}

extern "C" fn direct_call_fiber_entry(arg: *mut u8) -> ! {
    // SAFETY: `arg` points to `DirectCallArgs` pinned on the caller's stack while suspended.
    let state = unsafe { &mut *arg.cast::<DirectCallArgs>() };
    state.code = unsafe {
        (enter_jit_fn())(
            state.trap_frame,
            state.vmctx,
            state.func_ptr,
            state.mem0_base,
            state.initial_fuel,
        )
    };
    let mut discard_rsp: usize = 0;
    // SAFETY: Returns directly to caller's suspended stack; zero Rust Drop locals live here.
    unsafe { fiber_switch(&raw mut discard_rsp, state.caller_rsp) };
    unreachable!("direct call fiber resumed");
}

/// Validates Core 3.0 limits invariants for standalone host-allocated memories.
fn validate_memory_limits(limits: Limits) -> Result<(), LinkError> {
    let max_pages = if limits.is_64 {
        MAX_MEM64_PAGES
    } else {
        u64::from(MAX_MEM32_PAGES)
    };
    if limits.min > max_pages {
        return Err(LinkError::Memory(MemoryError::LimitExceeded));
    }
    if let Some(max) = limits.max
        && (max < limits.min || max > max_pages)
    {
        return Err(LinkError::Memory(MemoryError::LimitExceeded));
    }
    Ok(())
}

/// Validates Core 3.0 limits invariants for standalone host-allocated tables.
fn validate_table_limits(limits: Limits) -> Result<(), LinkError> {
    let max_elems = if limits.is_64 {
        u64::MAX
    } else {
        u64::from(u32::MAX)
    };
    if limits.min > max_elems {
        return Err(LinkError::Memory(MemoryError::LimitExceeded));
    }
    if let Some(max) = limits.max
        && (max < limits.min || max > max_elems)
    {
        return Err(LinkError::Memory(MemoryError::LimitExceeded));
    }
    Ok(())
}

/// Default initial ABI slot for a canonical storage type (`0` for numeric/v128/packed,
/// `RawVal::NULL_REF` for nullable references).
#[inline]
fn default_slot_for_storage(storage: CanonStorageType) -> ValSlot {
    match storage {
        CanonStorageType::Val(CanonValType::Ref(_)) => ValSlot::from_raw(RawVal::NULL_REF),
        _ => ValSlot::ZERO,
    }
}

#[inline]
fn pop_u32(stack: &mut Vec<ValSlot>) -> u32 {
    stack.pop().expect("validated const expr stack").lo as u32
}

#[inline]
fn pop_u64(stack: &mut Vec<ValSlot>) -> u64 {
    stack.pop().expect("validated const expr stack").lo
}

fn eval_const_expr_inner(
    instrs: &[Instr],
    globals: &[ValSlot],
    func_addrs: &[u32],
    mut gc_ctx: Option<(&[CanonicalTypeId], &TypeRegistry, &mut GcHeap)>,
) -> Result<ValSlot, LinkError> {
    let mut stack: Vec<ValSlot> = Vec::new();
    for instr in instrs {
        match *instr {
            Instr::I32Const(v) => stack.push(ValSlot::new(u64::from(v as u32), 0)),
            Instr::I64Const(v) => stack.push(ValSlot::new(v as u64, 0)),
            Instr::F32Const(v) => stack.push(ValSlot::new(u64::from(v.to_bits()), 0)),
            Instr::F64Const(v) => stack.push(ValSlot::new(v.to_bits(), 0)),
            Instr::Simd(SimdInstr::V128Const(v)) => stack.push(ValSlot::from_u128(v)),
            Instr::RefNull(_) => stack.push(ValSlot::from_raw(RawVal::NULL_REF)),
            Instr::RefFunc(idx) => stack.push(ValSlot::new(u64::from(func_addrs[idx as usize]), 0)),
            Instr::GlobalGet(idx) => stack.push(globals[idx as usize]),
            Instr::I32Add => {
                let b = pop_u32(&mut stack);
                let a = pop_u32(&mut stack);
                stack.push(ValSlot::new(u64::from(a.wrapping_add(b)), 0));
            }
            Instr::I32Sub => {
                let b = pop_u32(&mut stack);
                let a = pop_u32(&mut stack);
                stack.push(ValSlot::new(u64::from(a.wrapping_sub(b)), 0));
            }
            Instr::I32Mul => {
                let b = pop_u32(&mut stack);
                let a = pop_u32(&mut stack);
                stack.push(ValSlot::new(u64::from(a.wrapping_mul(b)), 0));
            }
            Instr::I64Add => {
                let b = pop_u64(&mut stack);
                let a = pop_u64(&mut stack);
                stack.push(ValSlot::new(a.wrapping_add(b), 0));
            }
            Instr::I64Sub => {
                let b = pop_u64(&mut stack);
                let a = pop_u64(&mut stack);
                stack.push(ValSlot::new(a.wrapping_sub(b), 0));
            }
            Instr::I64Mul => {
                let b = pop_u64(&mut stack);
                let a = pop_u64(&mut stack);
                stack.push(ValSlot::new(a.wrapping_mul(b), 0));
            }
            Instr::Gc(GcInstr::RefI31) => {
                let v = pop_u32(&mut stack) as i32;
                stack.push(ValSlot::from_raw(encode_i31(v)));
            }
            Instr::Gc(GcInstr::StructNew(type_idx)) => {
                let (store_type_ids, types, gc) =
                    gc_ctx.as_mut().expect("GC const expr requires GC heap");
                let cid = store_type_ids[type_idx as usize];
                let st = types
                    .get(cid)
                    .and_then(|e| e.as_struct())
                    .expect("validated struct type");
                let n = st.fields.len();
                gc.check_quota(GcHeap::struct_bytes(n))
                    .map_err(|_| LinkError::GcQuotaExceeded)?;
                let start = stack.len() - n;
                let fields: Box<[ValSlot]> = stack.drain(start..).collect();
                let raw = gc
                    .alloc_struct(cid, fields)
                    .map_err(|_| LinkError::GcQuotaExceeded)?;
                stack.push(ValSlot::from_raw(raw));
            }
            Instr::Gc(GcInstr::StructNewDefault(type_idx)) => {
                let (store_type_ids, types, gc) =
                    gc_ctx.as_mut().expect("GC const expr requires GC heap");
                let cid = store_type_ids[type_idx as usize];
                let st = types
                    .get(cid)
                    .and_then(|e| e.as_struct())
                    .expect("validated struct type");
                gc.check_quota(GcHeap::struct_bytes(st.fields.len()))
                    .map_err(|_| LinkError::GcQuotaExceeded)?;
                let fields: Box<[ValSlot]> = st
                    .fields
                    .iter()
                    .map(|f| default_slot_for_storage(f.storage))
                    .collect();
                let raw = gc
                    .alloc_struct(cid, fields)
                    .map_err(|_| LinkError::GcQuotaExceeded)?;
                stack.push(ValSlot::from_raw(raw));
            }
            Instr::Gc(GcInstr::ArrayNew(type_idx)) => {
                let (store_type_ids, types, gc) =
                    gc_ctx.as_mut().expect("GC const expr requires GC heap");
                let cid = store_type_ids[type_idx as usize];
                let at = types
                    .get(cid)
                    .and_then(|e| e.as_array())
                    .expect("validated array type");
                let len = pop_u32(&mut stack) as usize;
                let init = stack.pop().expect("validated const expr stack");
                gc.check_quota(GcHeap::array_bytes(at.element.storage, len))
                    .map_err(|_| LinkError::GcQuotaExceeded)?;
                let trace_refs = storage_may_hold_gc_ref(types, at.element.storage);
                let data = GcArrayData::new_filled(at.element.storage, len, init, trace_refs)
                    .map_err(|_| LinkError::GcQuotaExceeded)?;
                let raw = gc
                    .alloc_array(cid, data)
                    .map_err(|_| LinkError::GcQuotaExceeded)?;
                stack.push(ValSlot::from_raw(raw));
            }
            Instr::Gc(GcInstr::ArrayNewDefault(type_idx)) => {
                let (store_type_ids, types, gc) =
                    gc_ctx.as_mut().expect("GC const expr requires GC heap");
                let cid = store_type_ids[type_idx as usize];
                let at = types
                    .get(cid)
                    .and_then(|e| e.as_array())
                    .expect("validated array type");
                let len = pop_u32(&mut stack) as usize;
                gc.check_quota(GcHeap::array_bytes(at.element.storage, len))
                    .map_err(|_| LinkError::GcQuotaExceeded)?;
                let init = default_slot_for_storage(at.element.storage);
                let trace_refs = storage_may_hold_gc_ref(types, at.element.storage);
                let data = GcArrayData::new_filled(at.element.storage, len, init, trace_refs)
                    .map_err(|_| LinkError::GcQuotaExceeded)?;
                let raw = gc
                    .alloc_array(cid, data)
                    .map_err(|_| LinkError::GcQuotaExceeded)?;
                stack.push(ValSlot::from_raw(raw));
            }
            Instr::Gc(GcInstr::ArrayNewFixed { type_idx, len }) => {
                let (store_type_ids, types, gc) =
                    gc_ctx.as_mut().expect("GC const expr requires GC heap");
                let cid = store_type_ids[type_idx as usize];
                let at = types
                    .get(cid)
                    .and_then(|e| e.as_array())
                    .expect("validated array type");
                let n = len as usize;
                gc.check_quota(GcHeap::array_bytes(at.element.storage, n))
                    .map_err(|_| LinkError::GcQuotaExceeded)?;
                let start = stack.len() - n;
                let trace_refs = storage_may_hold_gc_ref(types, at.element.storage);
                let mut data =
                    GcArrayData::new_filled(at.element.storage, n, ValSlot::ZERO, trace_refs)
                        .map_err(|_| LinkError::GcQuotaExceeded)?;
                for (i, slot) in stack.drain(start..).enumerate() {
                    data.set_slot(i, slot);
                }
                let raw = gc
                    .alloc_array(cid, data)
                    .map_err(|_| LinkError::GcQuotaExceeded)?;
                stack.push(ValSlot::from_raw(raw));
            }
            Instr::Gc(GcInstr::AnyConvertExtern | GcInstr::ExternConvertAny) => {
                // Tagged single-word representation is lossless across any <-> extern.
            }
            Instr::End => break,
            _ => unreachable!("validated const expr"),
        }
    }
    Ok(stack.pop().unwrap_or(ValSlot::ZERO))
}

/// Evaluates a validated Core 3.0 constant expression (including WasmGC
/// `ref.i31`, `struct.new*`, `array.new*`, `any.convert_extern`,
/// `extern.convert_any`) into a 16-byte [`ValSlot`].
fn eval_const_expr_gc(
    instrs: &[Instr],
    globals: &[ValSlot],
    func_addrs: &[u32],
    store_type_ids: &[CanonicalTypeId],
    types: &TypeRegistry,
    gc: &mut GcHeap,
) -> Result<ValSlot, LinkError> {
    eval_const_expr_inner(
        instrs,
        globals,
        func_addrs,
        Some((store_type_ids, types, gc)),
    )
}

/// Evaluates a compile-time constant expression without GC heap allocation
/// (used by build-time AOT folding in [`crate::aot`]).
pub(crate) fn eval_const_expr_slot(
    instrs: &[Instr],
    globals: &[ValSlot],
    func_addrs: &[u32],
) -> ValSlot {
    eval_const_expr_inner(instrs, globals, func_addrs, None)
        .expect("non-GC const expr cannot fail quota")
}

// ---------------------------------------------------------------------------
// Extern "C" runtime helpers invoked directly by JIT-compiled code.
//
// SAFETY INVARIANT: Every helper that may call `raise_trap` MUST ensure zero
// owned Rust values (`Vec`, `String`, `Box`, locks) remain live on the stack
// when `raise_trap` is invoked.
// ---------------------------------------------------------------------------

#[inline]
unsafe fn trap_now(ctx: *mut VmCtx, code: TrapCode) -> ! {
    // SAFETY: `(*ctx).store_rt` points to the active `StoreRuntime` with a live `TrapFrame`.
    unsafe { raise_trap((*(*ctx).store_rt).trap_frame, code) }
}

/// Runs `body` in a dedicated scope so all owned locals drop before any
/// nonlocal trap unwind via [`trap_now`].
///
/// # Safety
/// `ctx` must point to the active thread's `VmCtx` with a live `TrapFrame`.
#[inline]
unsafe fn run_or_trap<T>(ctx: *mut VmCtx, body: impl FnOnce() -> Result<T, TrapCode>) -> T {
    match body() {
        Ok(val) => val,
        Err(code) => unsafe { trap_now(ctx, code) },
    }
}

pub(crate) unsafe extern "C" fn rt_trap(ctx: *mut VmCtx, code: u64) -> ! {
    unsafe { trap_now(ctx, TrapCode::from_u64(code)) }
}

/// Refills `rt.fuel_remaining` from `rt.fuel_budget`, invoking the scheduler
/// preemption hook between slices. Returns `Err(TrapCode::Cancelled)` if the
/// hosting kernel cancelled the domain, or `Err(TrapCode::OutOfFuel)` when
/// exhausted.
unsafe fn refill_fuel_slice_rt(
    rt: &mut StoreRuntime,
    hook_ctx: *mut VmCtx,
) -> Result<u64, TrapCode> {
    rt.fuel_remaining = 0;
    if rt.is_cancelled() {
        return Err(TrapCode::Cancelled);
    }
    if rt.fuel_budget == 0 {
        return Err(TrapCode::OutOfFuel);
    }
    if let Some(hook) = rt.fuel_yield_hook {
        // Yield back to the per-core SMP scheduler so sibling domains run fairly.
        unsafe { hook(hook_ctx) };
    }
    if rt.is_cancelled() {
        rt.fuel_remaining = 0;
        return Err(TrapCode::Cancelled);
    }
    if rt.fuel_budget == 0 {
        rt.fuel_remaining = 0;
        return Err(TrapCode::OutOfFuel);
    }
    let slice = rt.fuel_slice.clamp(1, i64::MAX as u64);
    let grant = if rt.fuel_budget == u64::MAX {
        slice
    } else {
        let g = rt.fuel_budget.min(slice);
        rt.fuel_budget -= g;
        g
    };
    rt.fuel_granted = rt.fuel_granted.saturating_add(grant);
    rt.fuel_remaining = grant;
    Ok(grant)
}

unsafe fn refill_fuel_slice(ctx: *mut VmCtx) -> Result<u64, TrapCode> {
    let rt = unsafe { VmCtx::store_rt_mut(ctx) };
    unsafe { refill_fuel_slice_rt(rt, ctx) }
}

/// Consumes `units` of fuel across one or more preemption slices using an
/// exclusively borrowed [`StoreRuntime`].
unsafe fn consume_fuel_units_rt(
    rt: &mut StoreRuntime,
    hook_ctx: *mut VmCtx,
    mut units: u64,
) -> Result<(), TrapCode> {
    while units > 0 {
        if rt.fuel_remaining == 0 {
            unsafe { refill_fuel_slice_rt(rt, hook_ctx)? };
            continue;
        }
        let take = units.min(rt.fuel_remaining);
        rt.fuel_remaining -= take;
        units -= take;
    }
    Ok(())
}

/// Consumes `units` of fuel across one or more preemption slices.
unsafe fn consume_fuel_units(ctx: *mut VmCtx, units: u64) -> Result<(), TrapCode> {
    let rt = unsafe { VmCtx::store_rt_mut(ctx) };
    unsafe { consume_fuel_units_rt(rt, ctx, units) }
}

/// Called when the register fuel counter `r13` underflows from `0` to `-1`.
///
/// Refills one slice from `fuel_budget`, yields to the scheduler if hooked,
/// charges 1 unit for the check that triggered this refill, and returns the
/// remaining slice count in `rax`.
pub(crate) unsafe extern "C" fn rt_fuel_check(ctx: *mut VmCtx) -> u64 {
    unsafe {
        run_or_trap(ctx, || {
            let grant = refill_fuel_slice(ctx)?;
            let after = grant - 1;
            (*(*ctx).store_rt).fuel_remaining = after;
            Ok(after)
        })
    }
}

/// Dispatches an imported or indirectly called host function using stack-backed
/// argument and result buffers on the common (`<= 8` args / `<= 8` results) path.
///
/// Arguments are already placed in `store_rt.call_args[0..num_params]`.
/// Writes results to `store_rt.call_rets[0..num_results]` and returns `call_rets[0]`.
/// If the host returns `Err(HostError::throw(exn))`, all Rust locals are dropped
/// before unwinding into any enclosing guest `try_table` handler.
pub(crate) unsafe extern "C" fn rt_call_host(
    ctx: *mut VmCtx,
    func_addr: u32,
    caller_rbp: u64,
    caller_pc: u64,
    is_ret_addr: u32,
) -> u64 {
    enum HostCallOutcome {
        Return(u64),
        Throw(ExnRef),
    }
    let outcome = unsafe {
        run_or_trap(ctx, || -> Result<HostCallOutcome, TrapCode> {
            // Read raw metadata from `ctx` BEFORE forming `&mut Store` so no
            // `&mut VmCtx` / `&mut StoreRuntime` alias overlaps `&mut Store`.
            let caller_inst_id = (*ctx).instance_id as usize;
            let store_ptr = (*(*ctx).store_rt).store;
            let store = &mut *store_ptr;
            let store_id = store.id;
            store.pending_trap = None;

            let mut stack_args = [Val::I32(0); 8];
            let mut heap_args: Vec<Val> = Vec::new();
            let mut stack_rets = [Val::I32(0); 8];
            let mut heap_rets: Vec<Val> = Vec::new();
            let (callback, num_params, num_results) = {
                let entry = &store.funcs[func_addr as usize];
                let FuncKind::Host { callback } = &entry.kind else {
                    return Err(TrapCode::HostError);
                };
                let np = entry.canon_ty.params.len();
                let nr = entry.canon_ty.results.len();
                if np <= stack_args.len() {
                    for (i, &ty) in entry.canon_ty.params.iter().enumerate() {
                        stack_args[i] = store.slot_to_val(ty, store.call_args[i]);
                    }
                } else {
                    heap_args.reserve_exact(np);
                    for (i, &ty) in entry.canon_ty.params.iter().enumerate() {
                        heap_args.push(store.slot_to_val(ty, store.call_args[i]));
                    }
                }
                if nr <= stack_rets.len() {
                    for (i, &ty) in entry.ty.results.iter().enumerate() {
                        stack_rets[i] = Val::default_for(ty);
                    }
                } else {
                    heap_rets.reserve_exact(nr);
                    for &ty in entry.ty.results.iter() {
                        heap_rets.push(Val::default_for(ty));
                    }
                }
                (Arc::clone(callback), np, nr)
            };

            let args: &[Val] = if num_params <= stack_args.len() {
                &stack_args[..num_params]
            } else {
                &heap_args
            };
            let rets: &mut [Val] = if num_results <= stack_rets.len() {
                &mut stack_rets[..num_results]
            } else {
                &mut heap_rets
            };

            // Anchor the caller's native JIT frame chain and root any GC args
            // across re-entrant calls or GC collections triggered by the host.
            // Both `is_ret_addr != 0` (import stub / return_call) and
            // `is_ret_addr == 0` (`call_indirect` / `call_ref` host site) pass
            // a valid `(caller_rbp, caller_pc)` matching a recorded stack map.
            let chain_pushed = if caller_rbp != 0 && caller_pc != 0 {
                store.active_jit_chains.push((caller_rbp, caller_pc));
                true
            } else {
                false
            };
            let temp_root_base = store.active_temp_roots.len();
            for &arg in args {
                if let Val::GcRef(Some(r)) = arg {
                    store.active_temp_roots.push(r.raw);
                }
            }
            for i in 0..num_params {
                let param_ty = store.funcs[func_addr as usize].canon_ty.params[i];
                if storage_may_hold_gc_ref(&store.types, CanonStorageType::Val(param_ty)) {
                    store.active_temp_roots.push(store.call_args[i].as_raw());
                }
            }

            let call_outcome = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                let mut caller = HostCaller {
                    store,
                    caller_inst_id: Some(caller_inst_id),
                    caller_ctx: ctx,
                };
                callback(&mut caller, args, rets)
            }));

            // Keep `active_jit_chains` and argument `active_temp_roots` live
            // across host return validation and `val_to_slot_checked` boxing so
            // any GC cycle triggered while boxing `Val::ExternRef(Some(_))`
            // results still traces the caller's native JIT frames and all
            // host args + validated `GcRef` results.
            let outcome = if let Some(code) = store.pending_trap.take() {
                Err(code)
            } else {
                match call_outcome {
                    Ok(Ok(())) => {
                        let mut valid_err = None;
                        {
                            let func = &store.funcs[func_addr as usize];
                            for (i, ((&val, &canon_ty), &vt)) in rets
                                .iter()
                                .zip(func.canon_ty.results.iter())
                                .zip(func.ty.results.iter())
                                .enumerate()
                            {
                                if let Err(err) = store.validate_val_canon(i, val, canon_ty, vt) {
                                    valid_err = Some(err);
                                    break;
                                }
                            }
                        }
                        if let Some(err) = valid_err {
                            store.last_host_error =
                                Some(format!("host import invalid return: {err}"));
                            Err(TrapCode::HostError)
                        } else {
                            // Root every validated `GcRef` result before boxing any `ExternRef`.
                            for &v in rets.iter() {
                                if let Val::GcRef(Some(r)) = v {
                                    store.active_temp_roots.push(r.raw);
                                }
                            }
                            let mut conv_err = None;
                            for (i, &v) in rets.iter().enumerate() {
                                match store.val_to_slot_checked(v) {
                                    Ok(slot) => {
                                        store.call_rets[i] = slot;
                                        store.active_temp_roots.push(slot.as_raw());
                                    }
                                    Err(err) => {
                                        conv_err = Some(err);
                                        break;
                                    }
                                }
                            }
                            if let Some(err) = conv_err {
                                store.last_host_error = Some(err.to_string());
                                Err(TrapCode::HostError)
                            } else {
                                Ok(HostCallOutcome::Return(if num_results == 0 {
                                    0
                                } else {
                                    store.call_rets[0].lo
                                }))
                            }
                        }
                    }
                    Ok(Err(err)) => match err.thrown_exception() {
                        Some(exn) => {
                            if exn.store_id != store_id || !store.exns.contains(exn.id) {
                                store.last_host_error =
                                    Some("host threw unknown exception handle".to_owned());
                                Err(TrapCode::HostError)
                            } else {
                                Ok(HostCallOutcome::Throw(exn))
                            }
                        }
                        None => {
                            if let Some(fatal @ (TrapCode::OutOfFuel | TrapCode::Cancelled)) =
                                store.pending_trap
                            {
                                Err(fatal)
                            } else if store.store_rt.is_cancelled() {
                                Err(TrapCode::Cancelled)
                            } else {
                                store.last_host_error = Some(err.into_string());
                                Err(TrapCode::HostError)
                            }
                        }
                    },
                    Err(payload) => {
                        store.last_host_error = Some(format_panic_payload(payload));
                        Err(TrapCode::HostError)
                    }
                }
            };
            store.active_temp_roots.truncate(temp_root_base);
            if chain_pushed {
                store.active_jit_chains.pop();
            }
            // Final operation on `store`: refresh raw pointers in `store_rt` so
            // JIT code observes valid provenance after any child reborrow inside `callback`.
            store.sync_runtime_pointers();
            outcome
        })
    };
    match outcome {
        HostCallOutcome::Return(v) => v,
        HostCallOutcome::Throw(exn) => unsafe {
            unwind_exception(ctx, exn, caller_rbp, caller_pc, is_ret_addr != 0, false)
        },
    }
}

/// Allocates a new exception for module-local `tag_idx` (payload already in
/// `store_rt.call_args[0..arity]`) and unwinds through JIT frames.
pub(crate) unsafe extern "C" fn rt_throw(
    ctx: *mut VmCtx,
    tag_idx: u32,
    caller_rbp: u64,
    throw_pc: u64,
) -> ! {
    let exn = unsafe {
        run_or_trap(ctx, || -> Result<ExnRef, TrapCode> {
            let inst_id = (*ctx).instance_id as usize;
            let (tag_addr, arity) = {
                let store = VmCtx::store(ctx);
                let tag_addr = store.instances[inst_id].tag_ids[tag_idx as usize];
                let arity = store.tags[tag_addr as usize].params.len();
                (tag_addr, arity)
            };
            // Charge fuel proportional to payload size so wide-tag throws cannot bypass fuel limits.
            let fuel_cost =
                1u64.saturating_add((arity as u64).div_ceil(FUEL_ELEMS_PER_UNIT as u64));
            consume_fuel_units(ctx, fuel_cost)?;

            let store = VmCtx::store_mut(ctx);
            let mut fields = Vec::new();
            if fields.try_reserve_exact(arity).is_err() {
                store.last_host_error = Some("store exception allocation OOM".to_owned());
                return Err(TrapCode::HostError);
            }
            fields.extend_from_slice(&store.call_args[..arity]);
            let store_id = store.id;
            match store.exns.alloc(tag_addr, fields.into_boxed_slice()) {
                Ok(exn_id) => Ok(ExnRef {
                    store_id,
                    id: exn_id,
                }),
                Err(_) => {
                    store.last_host_error =
                        Some("store exception allocation limit exceeded".to_owned());
                    Err(TrapCode::HostError)
                }
            }
        })
    };
    unsafe { unwind_exception(ctx, exn, caller_rbp, throw_pc, false, true) }
}

/// Rethrows an existing `exnref` (trapping with `NullExnReference` if null).
pub(crate) unsafe extern "C" fn rt_throw_ref(
    ctx: *mut VmCtx,
    raw_exn: u64,
    caller_rbp: u64,
    throw_pc: u64,
) -> ! {
    let exn = unsafe {
        run_or_trap(ctx, || -> Result<ExnRef, TrapCode> {
            if raw_exn == NULL_REF {
                return Err(TrapCode::NullExnReference);
            }
            consume_fuel_units(ctx, 1)?;
            let store = VmCtx::store(ctx);
            let Ok(id) = u32::try_from(raw_exn) else {
                return Err(TrapCode::NullExnReference);
            };
            if !store.exns.contains(id) {
                return Err(TrapCode::NullExnReference);
            }
            Ok(ExnRef {
                store_id: store.id,
                id,
            })
        })
    };
    unsafe { unwind_exception(ctx, exn, caller_rbp, throw_pc, false, false) }
}

/// Walks active JIT frames via the `rbp` chain up to the `enter_jit_fn` boundary,
/// transferring control directly to the innermost matching `try_table` catch
/// clause or returning `Trap::UncaughtException` cleanly to Rust.
///
/// Charges proportional fuel for each unwound frame and catch entry visited so
/// deep or clause-heavy unwinds yield between slices and respect fuel budgets.
/// When `reclaim_if_unref` is `true` (fresh `rt_throw`) and the catching clause
/// does not capture `exnref`, the temporary exception slot is reclaimed in O(1).
///
/// # Safety
/// Must be called with zero owned Rust `Drop` locals live on the current stack.
unsafe fn unwind_exception(
    ctx: *mut VmCtx,
    exn: ExnRef,
    mut cur_rbp: u64,
    mut cur_pc: u64,
    mut is_ret_addr: bool,
    reclaim_if_unref: bool,
) -> ! {
    let enter_ret = enter_jit_ret_addr();
    let store_ptr: *mut Store = unsafe { (*(*ctx).store_rt).store };
    let (exn_tag_addr, payload_len) = {
        let store = unsafe { &*store_ptr };
        let Some(e) = store.exns.get(exn.id) else {
            unsafe { trap_now(ctx, TrapCode::NullExnReference) };
        };
        (e.tag_addr, e.fields.len())
    };

    loop {
        if is_ret_addr {
            if cur_pc == enter_ret || cur_rbp == 0 {
                break;
            }
            cur_pc = cur_pc.wrapping_sub(1);
        }

        // Every compiled WASM frame saves its own `VMCTX` at `[rbp - 8]` and `MEM0` at `[rbp - 16]`.
        let frame_vmctx = unsafe { *(cur_rbp.wrapping_sub(8) as *const *mut VmCtx) };
        let frame_mem0 = unsafe { *(cur_rbp.wrapping_sub(16) as *const *mut u8) };
        // Dereference `frame_vmctx` BEFORE borrowing `store` to avoid aliasing `Box<VmCtx>`.
        let inst_id = unsafe { (*frame_vmctx).instance_id as usize };

        let (matched_catch, work_units, code_base) = {
            let store = unsafe { &*store_ptr };
            let inst = &store.instances[inst_id];
            let code_base = inst.compiled.arena().base() as u64;
            let code_len = inst.compiled.arena().code_len() as u64;

            if cur_pc >= code_base && cur_pc < code_base.wrapping_add(code_len) {
                let rel_pc = (cur_pc - code_base) as u32;
                let (found, work) = inst
                    .compiled
                    .find_catch(rel_pc, &inst.tag_ids, exn_tag_addr);
                (found, work, code_base)
            } else {
                (None, 1, code_base)
            }
        };

        // Meter every unwound frame and catch entry visited; yields cleanly on slice exhaustion.
        if let Err(code) = unsafe { consume_fuel_units(ctx, work_units) } {
            if reclaim_if_unref {
                unsafe { (*store_ptr).exns.reclaim_unescaped(exn.id) };
            }
            unsafe { trap_now(ctx, code) }
        }

        if let Some((entry, clause)) = matched_catch {
            let stride = i64::from(clause.slot_stride);
            let mut slot_off = clause.dst_base_off as i64;
            if clause.kind.pushes_payload() {
                let store = unsafe { &*store_ptr };
                let Some(exn_entry) = store.exns.get(exn.id) else {
                    unsafe { trap_now(ctx, TrapCode::NullExnReference) };
                };
                for &slot in exn_entry.fields.iter().take(payload_len) {
                    let dst = (cur_rbp as i64 + slot_off) as *mut u64;
                    if stride == 16 {
                        unsafe {
                            *dst = slot.lo;
                            *dst.add(1) = slot.hi;
                        }
                    } else {
                        unsafe { *dst = slot.lo };
                    }
                    slot_off -= stride;
                }
            }
            if clause.kind.pushes_exnref() {
                let dst = (cur_rbp as i64 + slot_off) as *mut RawVal;
                unsafe { *dst = RawVal(u64::from(exn.id)) };
            } else if reclaim_if_unref {
                // `exnref` never escaped: reclaim slot & payload immediately in O(1).
                unsafe { (*store_ptr).exns.reclaim_unescaped(exn.id) };
            }
            let target_rip = code_base + u64::from(clause.handler_pc);
            let target_rsp = cur_rbp - u64::from(entry.frame_bytes);
            let fuel = unsafe { (*store_ptr).store_rt.fuel_remaining };
            unsafe {
                resume_catch(
                    target_rip,
                    cur_rbp,
                    target_rsp,
                    frame_vmctx as u64,
                    frame_mem0 as u64,
                    fuel,
                )
            }
        }

        let prev_rbp = unsafe { *(cur_rbp as *const u64) };
        let prev_ret = unsafe { *(cur_rbp.wrapping_add(8) as *const u64) };
        cur_rbp = prev_rbp;
        cur_pc = prev_ret;
        is_ret_addr = true;
    }

    let trap_frame = unsafe {
        let store = &mut *store_ptr;
        store.pending_exception = Some(exn);
        store.store_rt.trap_frame
    };
    unsafe { raise_trap(trap_frame, TrapCode::UncaughtException) }
}

/// Resolves an indirect call target, verifies its structural signature across
/// instances, and writes the resolved target into `store_rt.indirect_target`.
pub(crate) unsafe extern "C" fn rt_resolve_indirect(
    ctx: *mut VmCtx,
    table_idx: u32,
    elem_idx: u64,
    expected_type_idx: u32,
) {
    unsafe {
        run_or_trap(ctx, || {
            let caller_inst_id = (*ctx).instance_id;
            let store_rt_ptr = (*ctx).store_rt;
            let resolved = {
                let store = &*(*store_rt_ptr).store;
                let caller_inst = &store.instances[caller_inst_id as usize];
                let t_addr = caller_inst.table_ids[table_idx as usize] as usize;
                let tab = &store.tables[t_addr];
                let slot = usize::try_from(elem_idx)
                    .ok()
                    .and_then(|i| tab.elems.get(i).copied());
                match slot {
                    None => return Err(TrapCode::UndefinedElement),
                    Some(raw) if raw.is_null_ref() => return Err(TrapCode::UninitializedElement),
                    Some(raw_addr) => {
                        let func_addr = raw_addr.as_u64() as usize;
                        let Some(callee) = store.funcs.get(func_addr) else {
                            return Err(TrapCode::UndefinedElement);
                        };
                        let expected_cid =
                            CanonicalTypeId(caller_inst.store_type_ids[expected_type_idx as usize]);
                        let type_ok = store
                            .types
                            .is_subtype_id(callee.canon_type_id, expected_cid)
                            || (callee.is_standalone_host
                                && store.types.is_standalone_structural_match(
                                    &callee.canon_ty,
                                    expected_cid,
                                ));
                        if !type_ok {
                            return Err(TrapCode::IndirectCallTypeMismatch);
                        }
                        match callee.kind {
                            FuncKind::Wasm {
                                entry_ptr,
                                vmctx,
                                mem0_base,
                                ..
                            } => ResolvedFunc {
                                entry_ptr,
                                vmctx,
                                mem0_base,
                                func_addr: func_addr as u64,
                            },
                            FuncKind::Host { .. } => ResolvedFunc {
                                entry_ptr: ptr::null(),
                                vmctx: ptr::null_mut(),
                                mem0_base: ptr::null_mut(),
                                func_addr: func_addr as u64,
                            },
                        }
                    }
                }
            };
            (*store_rt_ptr).indirect_target = resolved;
            Ok(())
        });
    }
}

// ---------------------------------------------------------------------------
// Memory helpers
// ---------------------------------------------------------------------------

pub(crate) unsafe extern "C" fn rt_memory_size(ctx: *mut VmCtx, mem_idx: u32) -> u64 {
    let inst_id = unsafe { (*ctx).instance_id as usize };
    let store = unsafe { VmCtx::store(ctx) };
    let inst = &store.instances[inst_id];
    let m_addr = inst.memory_ids[mem_idx as usize] as usize;
    store.memories[m_addr].mem.pages()
}

pub(crate) unsafe extern "C" fn rt_memory_grow(ctx: *mut VmCtx, mem_idx: u32, delta: u64) -> i64 {
    let inst_id = unsafe { (*ctx).instance_id as usize };
    let store = unsafe { VmCtx::store_mut(ctx) };
    let m_addr = store.instances[inst_id].memory_ids[mem_idx as usize] as usize;
    let Ok(delta_u32) = u32::try_from(delta) else {
        return -1;
    };
    let Some(new_total) = store.total_memory_pages.checked_add(delta_u32) else {
        return -1;
    };
    if new_total > store.max_memory_pages {
        return -1;
    }
    let entity = &mut store.memories[m_addr];
    match entity.mem.grow(delta) {
        Some(old) => {
            store.total_memory_pages = new_total;
            // Update `MemoryView::byte_len` inside the stable `Box<MemoryEntity>`
            // so every linked instance sharing this memory observes the new length.
            entity.view.byte_len = entity.mem.byte_len();
            old as i64
        }
        None => -1,
    }
}

/// Reserves up to `rem_items` worth of chunked bulk work from the current fuel
/// slice, yielding and refilling between slices. Total fuel charged is exact
/// (`count.div_ceil(items_per_unit)`) and independent of `fuel_slice`.
unsafe fn take_bulk_chunk(
    ctx: *mut VmCtx,
    rem_items: usize,
    items_per_unit: usize,
) -> Result<usize, TrapCode> {
    let mut avail = unsafe { (*(*ctx).store_rt).fuel_remaining };
    if avail == 0 {
        avail = unsafe { refill_fuel_slice(ctx)? };
    }
    let rem_units = rem_items.div_ceil(items_per_unit) as u64;
    let take_units = rem_units.min(avail);
    unsafe { (*(*ctx).store_rt).fuel_remaining -= take_units };
    let chunk = (take_units as usize)
        .saturating_mul(items_per_unit)
        .min(rem_items);
    Ok(chunk)
}

pub(crate) unsafe extern "C" fn rt_memory_copy(
    ctx: *mut VmCtx,
    dst_mem: u32,
    src_mem: u32,
    dst_off: u64,
    src_off: u64,
    len: u64,
) {
    unsafe {
        // Fast path: bounds-check directly via `VmCtx.memories` views and copy
        // in one `memmove` when the active fuel slice covers `len`.
        let d_view = *(*(*ctx).memories.add(dst_mem as usize));
        let s_view = *(*(*ctx).memories.add(src_mem as usize));
        let d_len = d_view.byte_len as u64;
        let s_len = s_view.byte_len as u64;
        let ok = matches!(
            (dst_off.checked_add(len), src_off.checked_add(len)),
            (Some(de), Some(se)) if de <= d_len && se <= s_len
        );
        if !ok {
            trap_now(ctx, TrapCode::MemoryOutOfBounds);
        }
        let count = len as usize;
        if count == 0 {
            return;
        }
        let units = count.div_ceil(FUEL_BYTES_PER_UNIT) as u64;
        let store_rt = &mut *(*ctx).store_rt;
        if units <= store_rt.fuel_remaining {
            store_rt.fuel_remaining -= units;
            std::ptr::copy(
                s_view.base.add(src_off as usize),
                d_view.base.add(dst_off as usize),
                count,
            );
            return;
        }
        run_or_trap(ctx, || {
            let (d_addr, s_addr) = {
                let inst_id = (*ctx).instance_id as usize;
                let store = VmCtx::store(ctx);
                let inst = &store.instances[inst_id];
                let d_addr = inst.memory_ids[dst_mem as usize] as usize;
                let s_addr = inst.memory_ids[src_mem as usize] as usize;
                (d_addr, s_addr)
            };
            let d_start = dst_off as usize;
            let s_start = src_off as usize;
            if d_addr == s_addr && d_start > s_start {
                let mut rem = count;
                while rem > 0 {
                    let chunk = take_bulk_chunk(ctx, rem, FUEL_BYTES_PER_UNIT)?;
                    let off = rem - chunk;
                    let store = VmCtx::store_mut(ctx);
                    if !store.memories[d_addr].mem.copy_within_bytes(
                        s_start + off,
                        d_start + off,
                        chunk,
                    ) {
                        return Err(TrapCode::MemoryOutOfBounds);
                    }
                    rem = off;
                }
            } else {
                let mut done = 0usize;
                while done < count {
                    let chunk = take_bulk_chunk(ctx, count - done, FUEL_BYTES_PER_UNIT)?;
                    let store = VmCtx::store_mut(ctx);
                    let ok = if d_addr == s_addr {
                        store.memories[d_addr].mem.copy_within_bytes(
                            s_start + done,
                            d_start + done,
                            chunk,
                        )
                    } else if d_addr < s_addr {
                        let (left, right) = store.memories.split_at_mut(s_addr);
                        left[d_addr].mem.copy_from_memory(
                            &right[0].mem,
                            s_start + done,
                            d_start + done,
                            chunk,
                        )
                    } else {
                        let (left, right) = store.memories.split_at_mut(d_addr);
                        right[0].mem.copy_from_memory(
                            &left[s_addr].mem,
                            s_start + done,
                            d_start + done,
                            chunk,
                        )
                    };
                    if !ok {
                        return Err(TrapCode::MemoryOutOfBounds);
                    }
                    done += chunk;
                }
            }
            Ok(())
        });
    }
}

pub(crate) unsafe extern "C" fn rt_memory_fill(
    ctx: *mut VmCtx,
    mem_idx: u32,
    dst_off: u64,
    val: u32,
    len: u64,
) {
    unsafe {
        // Fast path: bounds-check directly via `VmCtx.memories` view and fill
        // in one `memset` when the active fuel slice covers `len`.
        let m_view = *(*(*ctx).memories.add(mem_idx as usize));
        let mem_len = m_view.byte_len as u64;
        if !matches!(dst_off.checked_add(len), Some(end) if end <= mem_len) {
            trap_now(ctx, TrapCode::MemoryOutOfBounds);
        }
        let count = len as usize;
        if count == 0 {
            return;
        }
        let units = count.div_ceil(FUEL_BYTES_PER_UNIT) as u64;
        let store_rt = &mut *(*ctx).store_rt;
        if units <= store_rt.fuel_remaining {
            store_rt.fuel_remaining -= units;
            std::ptr::write_bytes(m_view.base.add(dst_off as usize), val as u8, count);
            return;
        }
        run_or_trap(ctx, || {
            let m_addr = {
                let inst_id = (*ctx).instance_id as usize;
                let store = VmCtx::store(ctx);
                let inst = &store.instances[inst_id];
                inst.memory_ids[mem_idx as usize] as usize
            };
            let start = dst_off as usize;
            let mut done = 0usize;
            while done < count {
                let chunk = take_bulk_chunk(ctx, count - done, FUEL_BYTES_PER_UNIT)?;
                let store = VmCtx::store_mut(ctx);
                let mem = &mut store.memories[m_addr].mem;
                mem.as_mut_slice()[start + done..start + done + chunk].fill(val as u8);
                done += chunk;
            }
            Ok(())
        });
    }
}

pub(crate) unsafe extern "C" fn rt_memory_init(
    ctx: *mut VmCtx,
    data_idx: u32,
    mem_idx: u32,
    dst_off: u64,
    src_off: u32,
    len: u32,
) {
    unsafe {
        run_or_trap(ctx, || {
            let inst_id = (*ctx).instance_id as usize;
            let len_u64 = u64::from(len);
            let src_u64 = u64::from(src_off);
            let m_addr = {
                let store = VmCtx::store(ctx);
                let inst = &store.instances[inst_id];
                let seg_len = inst.data_segments[data_idx as usize]
                    .as_deref()
                    .map_or(0, <[u8]>::len) as u64;
                let m_addr = inst.memory_ids[mem_idx as usize] as usize;
                let mem_len = store.memories[m_addr].mem.byte_len() as u64;
                let ok = matches!(
                    (dst_off.checked_add(len_u64), src_u64.checked_add(len_u64)),
                    (Some(de), Some(se)) if de <= mem_len && se <= seg_len
                );
                if !ok {
                    return Err(TrapCode::MemoryOutOfBounds);
                }
                m_addr
            };
            let d_start = dst_off as usize;
            let s_start = src_off as usize;
            let count = len as usize;
            let mut done = 0usize;
            while done < count {
                let chunk = take_bulk_chunk(ctx, count - done, FUEL_BYTES_PER_UNIT)?;
                let store = VmCtx::store_mut(ctx);
                let seg: &[u8] = store.instances[inst_id].data_segments[data_idx as usize]
                    .as_deref()
                    .unwrap_or(&[]);
                let mem = &mut store.memories[m_addr].mem;
                mem.as_mut_slice()[d_start + done..d_start + done + chunk]
                    .copy_from_slice(&seg[s_start + done..s_start + done + chunk]);
                done += chunk;
            }
            Ok(())
        });
    }
}

pub(crate) unsafe extern "C" fn rt_data_drop(ctx: *mut VmCtx, data_idx: u32) {
    let inst_id = unsafe { (*ctx).instance_id as usize };
    let store = unsafe { VmCtx::store_mut(ctx) };
    store.instances[inst_id].data_segments[data_idx as usize] = None;
}

// ---------------------------------------------------------------------------
// Table helpers
// ---------------------------------------------------------------------------

pub(crate) unsafe extern "C" fn rt_table_get(ctx: *mut VmCtx, table_idx: u32, idx: u64) -> u64 {
    unsafe {
        run_or_trap(ctx, || {
            let inst_id = (*ctx).instance_id as usize;
            let store = VmCtx::store(ctx);
            let t_addr = store.instances[inst_id].table_ids[table_idx as usize] as usize;
            usize::try_from(idx)
                .ok()
                .and_then(|i| store.tables[t_addr].elems.get(i))
                .map(|v| v.as_u64())
                .ok_or(TrapCode::UndefinedElement)
        })
    }
}

pub(crate) unsafe extern "C" fn rt_table_set(ctx: *mut VmCtx, table_idx: u32, idx: u64, val: u64) {
    unsafe {
        run_or_trap(ctx, || {
            let inst_id = (*ctx).instance_id as usize;
            let store = VmCtx::store_mut(ctx);
            let t_addr = store.instances[inst_id].table_ids[table_idx as usize] as usize;
            match usize::try_from(idx)
                .ok()
                .and_then(|i| store.tables[t_addr].elems.get_mut(i))
            {
                Some(slot) => {
                    *slot = RawVal(val);
                    Ok(())
                }
                None => Err(TrapCode::UndefinedElement),
            }
        });
    }
}

pub(crate) unsafe extern "C" fn rt_table_size(ctx: *mut VmCtx, table_idx: u32) -> u64 {
    let inst_id = unsafe { (*ctx).instance_id as usize };
    let store = unsafe { VmCtx::store(ctx) };
    let t_addr = store.instances[inst_id].table_ids[table_idx as usize] as usize;
    store.tables[t_addr].elems.len() as u64
}

pub(crate) unsafe extern "C" fn rt_table_grow(
    ctx: *mut VmCtx,
    table_idx: u32,
    init_val: u64,
    delta: u64,
) -> i64 {
    unsafe {
        run_or_trap(ctx, || {
            let (t_addr, old, new_len, new_total) = {
                let inst_id = (*ctx).instance_id as usize;
                let store = VmCtx::store(ctx);
                let t_addr = store.instances[inst_id].table_ids[table_idx as usize] as usize;
                let tab = &store.tables[t_addr];
                let old = tab.elems.len() as u64;
                if delta == 0 {
                    return Ok(old as i64);
                }
                let Some(new_len) = old.checked_add(delta) else {
                    return Ok(-1);
                };
                if !tab.is_64 && new_len > u64::from(u32::MAX) {
                    return Ok(-1);
                }
                if let Some(declared_max) = tab.max
                    && new_len > declared_max
                {
                    return Ok(-1);
                }
                let Ok(delta_u32) = u32::try_from(delta) else {
                    return Ok(-1);
                };
                let Some(new_total) = store.total_table_elements.checked_add(delta_u32) else {
                    return Ok(-1);
                };
                if new_total > store.max_table_elements {
                    return Ok(-1);
                }
                (t_addr, old, new_len, new_total)
            };
            let fuel_units = (delta as usize).div_ceil(FUEL_ELEMS_PER_UNIT) as u64;
            consume_fuel_units(ctx, fuel_units)?;
            let store = VmCtx::store_mut(ctx);
            let tab = &mut store.tables[t_addr];
            if tab.elems.try_reserve_exact(delta as usize).is_err() {
                return Ok(-1);
            }
            tab.elems.resize(new_len as usize, RawVal(init_val));
            tab.sync_view();
            store.total_table_elements = new_total;
            Ok(old as i64)
        })
    }
}

pub(crate) unsafe extern "C" fn rt_table_fill(
    ctx: *mut VmCtx,
    table_idx: u32,
    dst: u64,
    val: u64,
    len: u64,
) {
    unsafe {
        run_or_trap(ctx, || {
            let t_addr = {
                let inst_id = (*ctx).instance_id as usize;
                let store = VmCtx::store(ctx);
                let t_addr = store.instances[inst_id].table_ids[table_idx as usize] as usize;
                let tab_len = store.tables[t_addr].elems.len() as u64;
                if !matches!(dst.checked_add(len), Some(end) if end <= tab_len) {
                    return Err(TrapCode::UndefinedElement);
                }
                t_addr
            };
            let start = dst as usize;
            let count = len as usize;
            let mut done = 0usize;
            while done < count {
                let chunk = take_bulk_chunk(ctx, count - done, FUEL_ELEMS_PER_UNIT)?;
                let store = VmCtx::store_mut(ctx);
                let tab = &mut store.tables[t_addr];
                tab.elems[start + done..start + done + chunk].fill(RawVal(val));
                done += chunk;
            }
            Ok(())
        });
    }
}

pub(crate) unsafe extern "C" fn rt_table_copy(
    ctx: *mut VmCtx,
    dst_tab: u32,
    src_tab: u32,
    dst: u64,
    src: u64,
    len: u64,
) {
    unsafe {
        run_or_trap(ctx, || {
            let (d_addr, s_addr) = {
                let inst_id = (*ctx).instance_id as usize;
                let store = VmCtx::store(ctx);
                let inst = &store.instances[inst_id];
                let d_addr = inst.table_ids[dst_tab as usize] as usize;
                let s_addr = inst.table_ids[src_tab as usize] as usize;
                let d_len = store.tables[d_addr].elems.len() as u64;
                let s_len = store.tables[s_addr].elems.len() as u64;
                let ok = matches!(
                    (dst.checked_add(len), src.checked_add(len)),
                    (Some(de), Some(se)) if de <= d_len && se <= s_len
                );
                if !ok {
                    return Err(TrapCode::UndefinedElement);
                }
                (d_addr, s_addr)
            };
            let d_start = dst as usize;
            let s_start = src as usize;
            let count = len as usize;
            if count == 0 {
                return Ok(());
            }
            if d_addr == s_addr && d_start > s_start {
                let mut rem = count;
                while rem > 0 {
                    let chunk = take_bulk_chunk(ctx, rem, FUEL_ELEMS_PER_UNIT)?;
                    let off = rem - chunk;
                    let store = VmCtx::store_mut(ctx);
                    store.tables[d_addr]
                        .elems
                        .copy_within(s_start + off..s_start + rem, d_start + off);
                    rem = off;
                }
            } else {
                let mut done = 0usize;
                while done < count {
                    let chunk = take_bulk_chunk(ctx, count - done, FUEL_ELEMS_PER_UNIT)?;
                    let store = VmCtx::store_mut(ctx);
                    let ds = d_start + done;
                    let de = ds + chunk;
                    let ss = s_start + done;
                    let se = ss + chunk;
                    if d_addr == s_addr {
                        store.tables[d_addr].elems.copy_within(ss..se, ds);
                    } else if d_addr < s_addr {
                        let (left, right) = store.tables.split_at_mut(s_addr);
                        left[d_addr].elems[ds..de].copy_from_slice(&right[0].elems[ss..se]);
                    } else {
                        let (left, right) = store.tables.split_at_mut(d_addr);
                        right[0].elems[ds..de].copy_from_slice(&left[s_addr].elems[ss..se]);
                    }
                    done += chunk;
                }
            }
            Ok(())
        });
    }
}

pub(crate) unsafe extern "C" fn rt_table_init(
    ctx: *mut VmCtx,
    elem_idx: u32,
    table_idx: u32,
    dst: u64,
    src: u32,
    len: u32,
) {
    unsafe {
        run_or_trap(ctx, || {
            let inst_id = (*ctx).instance_id as usize;
            let len_u64 = u64::from(len);
            let src_u64 = u64::from(src);
            let t_addr = {
                let store = VmCtx::store(ctx);
                let inst = &store.instances[inst_id];
                let seg_len = inst.elem_segments[elem_idx as usize]
                    .as_deref()
                    .map_or(0, <[RawVal]>::len) as u64;
                let t_addr = inst.table_ids[table_idx as usize] as usize;
                let d_len = store.tables[t_addr].elems.len() as u64;
                let ok = matches!(
                    (dst.checked_add(len_u64), src_u64.checked_add(len_u64)),
                    (Some(de), Some(se)) if de <= d_len && se <= seg_len
                );
                if !ok {
                    return Err(TrapCode::UndefinedElement);
                }
                t_addr
            };
            let d_start = dst as usize;
            let s_start = src as usize;
            let count = len as usize;
            let mut done = 0usize;
            while done < count {
                let chunk = take_bulk_chunk(ctx, count - done, FUEL_ELEMS_PER_UNIT)?;
                let store = VmCtx::store_mut(ctx);
                let seg: &[RawVal] = store.instances[inst_id].elem_segments[elem_idx as usize]
                    .as_deref()
                    .unwrap_or(&[]);
                let tab = &mut store.tables[t_addr];
                tab.elems[d_start + done..d_start + done + chunk]
                    .copy_from_slice(&seg[s_start + done..s_start + done + chunk]);
                done += chunk;
            }
            Ok(())
        });
    }
}

pub(crate) unsafe extern "C" fn rt_elem_drop(ctx: *mut VmCtx, elem_idx: u32) {
    let inst_id = unsafe { (*ctx).instance_id as usize };
    let store = unsafe { VmCtx::store_mut(ctx) };
    store.instances[inst_id].elem_segments[elem_idx as usize] = None;
}

// ---------------------------------------------------------------------------
// Exact IEEE-754 / WebAssembly floating-point helpers
// ---------------------------------------------------------------------------

pub(crate) extern "C" fn rt_f32_min(a_bits: u32, b_bits: u32) -> u32 {
    let a = f32::from_bits(a_bits);
    let b = f32::from_bits(b_bits);
    let res = if a.is_nan() || b.is_nan() {
        f32::NAN
    } else if a == 0.0 && b == 0.0 {
        if a.is_sign_negative() || b.is_sign_negative() {
            -0.0
        } else {
            0.0
        }
    } else if a < b {
        a
    } else {
        b
    };
    res.to_bits()
}

pub(crate) extern "C" fn rt_f32_max(a_bits: u32, b_bits: u32) -> u32 {
    let a = f32::from_bits(a_bits);
    let b = f32::from_bits(b_bits);
    let res = if a.is_nan() || b.is_nan() {
        f32::NAN
    } else if a == 0.0 && b == 0.0 {
        if a.is_sign_positive() || b.is_sign_positive() {
            0.0
        } else {
            -0.0
        }
    } else if a > b {
        a
    } else {
        b
    };
    res.to_bits()
}

pub(crate) extern "C" fn rt_f64_min(a_bits: u64, b_bits: u64) -> u64 {
    let a = f64::from_bits(a_bits);
    let b = f64::from_bits(b_bits);
    let res = if a.is_nan() || b.is_nan() {
        f64::NAN
    } else if a == 0.0 && b == 0.0 {
        if a.is_sign_negative() || b.is_sign_negative() {
            -0.0
        } else {
            0.0
        }
    } else if a < b {
        a
    } else {
        b
    };
    res.to_bits()
}

pub(crate) extern "C" fn rt_f64_max(a_bits: u64, b_bits: u64) -> u64 {
    let a = f64::from_bits(a_bits);
    let b = f64::from_bits(b_bits);
    let res = if a.is_nan() || b.is_nan() {
        f64::NAN
    } else if a == 0.0 && b == 0.0 {
        if a.is_sign_positive() || b.is_sign_positive() {
            0.0
        } else {
            -0.0
        }
    } else if a > b {
        a
    } else {
        b
    };
    res.to_bits()
}

pub(crate) unsafe extern "C" fn rt_i32_trunc_f32_s(ctx: *mut VmCtx, bits: u32) -> u32 {
    unsafe {
        run_or_trap(ctx, || {
            let x = f32::from_bits(bits);
            if x.is_nan() {
                return Err(TrapCode::InvalidConversionToInteger);
            }
            if !(-2_147_483_648.0_f32..2_147_483_648.0_f32).contains(&x) {
                return Err(TrapCode::IntegerOverflow);
            }
            Ok((x.trunc() as i32) as u32)
        })
    }
}

pub(crate) unsafe extern "C" fn rt_i32_trunc_f32_u(ctx: *mut VmCtx, bits: u32) -> u32 {
    unsafe {
        run_or_trap(ctx, || {
            let x = f32::from_bits(bits);
            if x.is_nan() {
                return Err(TrapCode::InvalidConversionToInteger);
            }
            if x <= -1.0_f32 || x >= 4_294_967_296.0_f32 {
                return Err(TrapCode::IntegerOverflow);
            }
            Ok(x.trunc() as u32)
        })
    }
}

pub(crate) unsafe extern "C" fn rt_i32_trunc_f64_s(ctx: *mut VmCtx, bits: u64) -> u32 {
    unsafe {
        run_or_trap(ctx, || {
            let x = f64::from_bits(bits);
            if x.is_nan() {
                return Err(TrapCode::InvalidConversionToInteger);
            }
            if x <= -2_147_483_649.0_f64 || x >= 2_147_483_648.0_f64 {
                return Err(TrapCode::IntegerOverflow);
            }
            Ok((x.trunc() as i32) as u32)
        })
    }
}

pub(crate) unsafe extern "C" fn rt_i32_trunc_f64_u(ctx: *mut VmCtx, bits: u64) -> u32 {
    unsafe {
        run_or_trap(ctx, || {
            let x = f64::from_bits(bits);
            if x.is_nan() {
                return Err(TrapCode::InvalidConversionToInteger);
            }
            if x <= -1.0_f64 || x >= 4_294_967_296.0_f64 {
                return Err(TrapCode::IntegerOverflow);
            }
            Ok(x.trunc() as u32)
        })
    }
}

pub(crate) unsafe extern "C" fn rt_i64_trunc_f32_s(ctx: *mut VmCtx, bits: u32) -> u64 {
    unsafe {
        run_or_trap(ctx, || {
            let x = f32::from_bits(bits);
            if x.is_nan() {
                return Err(TrapCode::InvalidConversionToInteger);
            }
            if !(-9_223_372_036_854_775_808.0_f32..9_223_372_036_854_775_808.0_f32).contains(&x) {
                return Err(TrapCode::IntegerOverflow);
            }
            Ok((x.trunc() as i64) as u64)
        })
    }
}

pub(crate) unsafe extern "C" fn rt_i64_trunc_f32_u(ctx: *mut VmCtx, bits: u32) -> u64 {
    unsafe {
        run_or_trap(ctx, || {
            let x = f32::from_bits(bits);
            if x.is_nan() {
                return Err(TrapCode::InvalidConversionToInteger);
            }
            if x <= -1.0_f32 || x >= 18_446_744_073_709_551_616.0_f32 {
                return Err(TrapCode::IntegerOverflow);
            }
            Ok(x.trunc() as u64)
        })
    }
}

pub(crate) unsafe extern "C" fn rt_i64_trunc_f64_s(ctx: *mut VmCtx, bits: u64) -> u64 {
    unsafe {
        run_or_trap(ctx, || {
            let x = f64::from_bits(bits);
            if x.is_nan() {
                return Err(TrapCode::InvalidConversionToInteger);
            }
            if !(-9_223_372_036_854_775_808.0_f64..9_223_372_036_854_775_808.0_f64).contains(&x) {
                return Err(TrapCode::IntegerOverflow);
            }
            Ok((x.trunc() as i64) as u64)
        })
    }
}

pub(crate) unsafe extern "C" fn rt_i64_trunc_f64_u(ctx: *mut VmCtx, bits: u64) -> u64 {
    unsafe {
        run_or_trap(ctx, || {
            let x = f64::from_bits(bits);
            if x.is_nan() {
                return Err(TrapCode::InvalidConversionToInteger);
            }
            if x <= -1.0_f64 || x >= 18_446_744_073_709_551_616.0_f64 {
                return Err(TrapCode::IntegerOverflow);
            }
            Ok(x.trunc() as u64)
        })
    }
}

pub(crate) extern "C" fn rt_i32_trunc_sat_f32_s(bits: u32) -> u32 {
    (f32::from_bits(bits) as i32) as u32
}
pub(crate) extern "C" fn rt_i32_trunc_sat_f32_u(bits: u32) -> u32 {
    f32::from_bits(bits) as u32
}
pub(crate) extern "C" fn rt_i32_trunc_sat_f64_s(bits: u64) -> u32 {
    (f64::from_bits(bits) as i32) as u32
}
pub(crate) extern "C" fn rt_i32_trunc_sat_f64_u(bits: u64) -> u32 {
    f64::from_bits(bits) as u32
}
pub(crate) extern "C" fn rt_i64_trunc_sat_f32_s(bits: u32) -> u64 {
    (f32::from_bits(bits) as i64) as u64
}
pub(crate) extern "C" fn rt_i64_trunc_sat_f32_u(bits: u32) -> u64 {
    f32::from_bits(bits) as u64
}
pub(crate) extern "C" fn rt_i64_trunc_sat_f64_s(bits: u64) -> u64 {
    (f64::from_bits(bits) as i64) as u64
}
pub(crate) extern "C" fn rt_i64_trunc_sat_f64_u(bits: u64) -> u64 {
    f64::from_bits(bits) as u64
}

pub(crate) extern "C" fn rt_f32_convert_i64_u(v: u64) -> u32 {
    (v as f32).to_bits()
}
pub(crate) extern "C" fn rt_f64_convert_i64_u(v: u64) -> u64 {
    (v as f64).to_bits()
}

// ---------------------------------------------------------------------------
// Core 3.0 subtyping, typed-funcref, and WasmGC helpers
// ---------------------------------------------------------------------------

const HT_IMM_ABSTRACT_BIT: u32 = 0x8000_0000;

/// Encodes a module-local [`HeapType`] into a 32-bit PIC immediate for `rt_gc_ref_test`.
#[inline]
pub(crate) const fn encode_heap_type_imm(ht: HeapType) -> u32 {
    match ht {
        HeapType::Func => HT_IMM_ABSTRACT_BIT,
        HeapType::Extern => HT_IMM_ABSTRACT_BIT | 1,
        HeapType::Exn => HT_IMM_ABSTRACT_BIT | 2,
        HeapType::Any => HT_IMM_ABSTRACT_BIT | 3,
        HeapType::Eq => HT_IMM_ABSTRACT_BIT | 4,
        HeapType::I31 => HT_IMM_ABSTRACT_BIT | 5,
        HeapType::Struct => HT_IMM_ABSTRACT_BIT | 6,
        HeapType::Array => HT_IMM_ABSTRACT_BIT | 7,
        HeapType::NoFunc => HT_IMM_ABSTRACT_BIT | 8,
        HeapType::NoExtern => HT_IMM_ABSTRACT_BIT | 9,
        HeapType::NoExn => HT_IMM_ABSTRACT_BIT | 10,
        HeapType::None => HT_IMM_ABSTRACT_BIT | 11,
        HeapType::Concrete(idx) => idx,
    }
}

#[inline]
fn decode_heap_type_imm(imm: u32, store_type_ids: &[u32]) -> Option<CanonHeapType> {
    if (imm & HT_IMM_ABSTRACT_BIT) != 0 {
        match imm & !HT_IMM_ABSTRACT_BIT {
            0 => Some(CanonHeapType::Func),
            1 => Some(CanonHeapType::Extern),
            2 => Some(CanonHeapType::Exn),
            3 => Some(CanonHeapType::Any),
            4 => Some(CanonHeapType::Eq),
            5 => Some(CanonHeapType::I31),
            6 => Some(CanonHeapType::Struct),
            7 => Some(CanonHeapType::Array),
            8 => Some(CanonHeapType::NoFunc),
            9 => Some(CanonHeapType::NoExtern),
            10 => Some(CanonHeapType::NoExn),
            11 => Some(CanonHeapType::None),
            _ => None,
        }
    } else {
        store_type_ids
            .get(imm as usize)
            .map(|&id| CanonHeapType::Canonical(CanonicalTypeId(id)))
    }
}

#[inline]
fn gc_err_to_trap(store: &mut Store, _err: GcAllocError) -> TrapCode {
    store.last_host_error = Some("WasmGC heap quota exceeded".to_owned());
    TrapCode::HostError
}

#[inline]
fn clear_safepoint(store: &mut Store) {
    store.store_rt.gc_safepoint_rbp = 0;
    store.store_rt.gc_safepoint_pc = 0;
}

/// Resolves a `call_ref` / `return_call_ref` target into `store_rt.indirect_target`,
/// trapping `TrapCode::NullFuncReference` if `raw_ref` is null.
pub(crate) unsafe extern "C" fn rt_resolve_call_ref(ctx: *mut VmCtx, raw_ref: u64) {
    unsafe {
        run_or_trap(ctx, || {
            if raw_ref == NULL_REF {
                return Err(TrapCode::NullFuncReference);
            }
            let store_rt_ptr = (*ctx).store_rt;
            let resolved = {
                let store = &*(*store_rt_ptr).store;
                let func_addr = raw_ref as usize;
                let Some(callee) = store.funcs.get(func_addr) else {
                    return Err(TrapCode::NullFuncReference);
                };
                match callee.kind {
                    FuncKind::Wasm {
                        entry_ptr,
                        vmctx,
                        mem0_base,
                    } => ResolvedFunc {
                        entry_ptr,
                        vmctx,
                        mem0_base,
                        func_addr: func_addr as u64,
                    },
                    FuncKind::Host { .. } => ResolvedFunc {
                        entry_ptr: ptr::null(),
                        vmctx: ptr::null_mut(),
                        mem0_base: ptr::null_mut(),
                        func_addr: func_addr as u64,
                    },
                }
            };
            (*store_rt_ptr).indirect_target = resolved;
            Ok(())
        });
    }
}

/// Allocates a WasmGC struct of module-local `type_idx` from `store.call_args[..num_fields]`.
pub(crate) unsafe extern "C" fn rt_gc_struct_new(ctx: *mut VmCtx, type_idx: u32) -> u64 {
    unsafe {
        run_or_trap(ctx, || {
            let inst_id = (*ctx).instance_id as usize;
            let (cid, num_fields) = {
                let store = VmCtx::store(ctx);
                let cid =
                    CanonicalTypeId(store.instances[inst_id].store_type_ids[type_idx as usize]);
                let Some(st) = store.types.get(cid).and_then(|e| e.as_struct()) else {
                    clear_safepoint(VmCtx::store_mut(ctx));
                    return Err(TrapCode::Unreachable);
                };
                (cid, st.fields.len())
            };
            let fuel_cost = 1u64.saturating_add((num_fields as u64).div_ceil(8));
            if let Err(code) = consume_fuel_units(ctx, fuel_cost) {
                clear_safepoint(VmCtx::store_mut(ctx));
                return Err(code);
            }
            let store = VmCtx::store_mut(ctx);
            let incoming = GcHeap::struct_bytes(num_fields);
            if store.gc.should_collect(incoming) {
                let base = store.active_temp_roots.len();
                let Some(st) = store.types.get(cid).and_then(|e| e.as_struct()) else {
                    clear_safepoint(store);
                    return Err(TrapCode::Unreachable);
                };
                for (i, f) in st.fields.iter().enumerate() {
                    if storage_may_hold_gc_ref(&store.types, f.storage) {
                        store.active_temp_roots.push(store.call_args[i].as_raw());
                    }
                }
                store.collect_gc();
                store.active_temp_roots.truncate(base);
            }
            if let Err(e) = store.gc.check_quota(incoming) {
                clear_safepoint(store);
                return Err(gc_err_to_trap(store, e));
            }
            let mut fields = Vec::new();
            if fields.try_reserve_exact(num_fields).is_err() {
                clear_safepoint(store);
                return Err(gc_err_to_trap(store, GcAllocError::Oom));
            }
            fields.extend_from_slice(&store.call_args[..num_fields]);
            let res = store
                .gc
                .alloc_struct(cid, fields.into_boxed_slice())
                .map_err(|e| gc_err_to_trap(store, e));
            clear_safepoint(store);
            res.map(RawVal::as_u64)
        })
    }
}

/// Allocates a default-initialized WasmGC struct of module-local `type_idx`.
pub(crate) unsafe extern "C" fn rt_gc_struct_new_default(ctx: *mut VmCtx, type_idx: u32) -> u64 {
    unsafe {
        run_or_trap(ctx, || {
            let inst_id = (*ctx).instance_id as usize;
            let (cid, num_fields) = {
                let store = VmCtx::store(ctx);
                let cid =
                    CanonicalTypeId(store.instances[inst_id].store_type_ids[type_idx as usize]);
                let Some(st) = store.types.get(cid).and_then(|e| e.as_struct()) else {
                    clear_safepoint(VmCtx::store_mut(ctx));
                    return Err(TrapCode::Unreachable);
                };
                (cid, st.fields.len())
            };
            let fuel_cost = 1u64.saturating_add((num_fields as u64).div_ceil(8));
            if let Err(code) = consume_fuel_units(ctx, fuel_cost) {
                clear_safepoint(VmCtx::store_mut(ctx));
                return Err(code);
            }
            let store = VmCtx::store_mut(ctx);
            let incoming = GcHeap::struct_bytes(num_fields);
            if store.gc.should_collect(incoming) {
                store.collect_gc();
            }
            if let Err(e) = store.gc.check_quota(incoming) {
                clear_safepoint(store);
                return Err(gc_err_to_trap(store, e));
            }
            let mut fields = Vec::new();
            if fields.try_reserve_exact(num_fields).is_err() {
                clear_safepoint(store);
                return Err(gc_err_to_trap(store, GcAllocError::Oom));
            }
            {
                let Some(st) = store.types.get(cid).and_then(|e| e.as_struct()) else {
                    clear_safepoint(store);
                    return Err(TrapCode::Unreachable);
                };
                for f in st.fields.iter() {
                    fields.push(default_slot_for_storage(f.storage));
                }
            }
            let res = store
                .gc
                .alloc_struct(cid, fields.into_boxed_slice())
                .map_err(|e| gc_err_to_trap(store, e));
            clear_safepoint(store);
            res.map(RawVal::as_u64)
        })
    }
}

/// Reads unpacked field `field_idx` of a WasmGC struct (for `v128`, writes the
/// 16-byte `ValSlot` to `store.call_rets[0]` as well).
pub(crate) unsafe extern "C" fn rt_gc_struct_get(
    ctx: *mut VmCtx,
    raw_ref: u64,
    _type_idx: u32,
    field_idx: u32,
) -> u64 {
    unsafe {
        run_or_trap(ctx, || {
            if raw_ref == NULL_REF {
                return Err(TrapCode::NullStructReference);
            }
            let store = VmCtx::store_mut(ctx);
            let Some(obj) = store.gc.get(RawVal(raw_ref)) else {
                return Err(TrapCode::NullStructReference);
            };
            let GcObjKind::Struct(fields) = &obj.kind else {
                return Err(TrapCode::NullStructReference);
            };
            let slot = fields[field_idx as usize];
            store.call_rets[0] = slot;
            Ok(slot.lo)
        })
    }
}

/// Reads packed field `field_idx` (`i8`/`i16`) with sign extension (`struct.get_s`).
pub(crate) unsafe extern "C" fn rt_gc_struct_get_s(
    ctx: *mut VmCtx,
    raw_ref: u64,
    type_idx: u32,
    field_idx: u32,
) -> u64 {
    unsafe {
        run_or_trap(ctx, || {
            if raw_ref == NULL_REF {
                return Err(TrapCode::NullStructReference);
            }
            let inst_id = (*ctx).instance_id as usize;
            let store = VmCtx::store(ctx);
            let cid = CanonicalTypeId(store.instances[inst_id].store_type_ids[type_idx as usize]);
            let storage = store
                .types
                .get(cid)
                .and_then(|e| e.as_struct())
                .and_then(|st| st.fields.get(field_idx as usize))
                .ok_or(TrapCode::Unreachable)?
                .storage;
            let Some(obj) = store.gc.get(RawVal(raw_ref)) else {
                return Err(TrapCode::NullStructReference);
            };
            let GcObjKind::Struct(fields) = &obj.kind else {
                return Err(TrapCode::NullStructReference);
            };
            let raw = fields[field_idx as usize].lo;
            let val = match storage {
                CanonStorageType::Packed(PackedType::I8) => i32::from(raw as u8 as i8) as u32,
                CanonStorageType::Packed(PackedType::I16) => i32::from(raw as u16 as i16) as u32,
                _ => raw as u32,
            };
            Ok(u64::from(val))
        })
    }
}

/// Reads packed field `field_idx` (`i8`/`i16`) with zero extension (`struct.get_u`).
pub(crate) unsafe extern "C" fn rt_gc_struct_get_u(
    ctx: *mut VmCtx,
    raw_ref: u64,
    type_idx: u32,
    field_idx: u32,
) -> u64 {
    unsafe {
        run_or_trap(ctx, || {
            if raw_ref == NULL_REF {
                return Err(TrapCode::NullStructReference);
            }
            let inst_id = (*ctx).instance_id as usize;
            let store = VmCtx::store(ctx);
            let cid = CanonicalTypeId(store.instances[inst_id].store_type_ids[type_idx as usize]);
            let storage = store
                .types
                .get(cid)
                .and_then(|e| e.as_struct())
                .and_then(|st| st.fields.get(field_idx as usize))
                .ok_or(TrapCode::Unreachable)?
                .storage;
            let Some(obj) = store.gc.get(RawVal(raw_ref)) else {
                return Err(TrapCode::NullStructReference);
            };
            let GcObjKind::Struct(fields) = &obj.kind else {
                return Err(TrapCode::NullStructReference);
            };
            let raw = fields[field_idx as usize].lo;
            let val = match storage {
                CanonStorageType::Packed(PackedType::I8) => u32::from(raw as u8),
                CanonStorageType::Packed(PackedType::I16) => u32::from(raw as u16),
                _ => raw as u32,
            };
            Ok(u64::from(val))
        })
    }
}

/// Writes mutable field `field_idx` of a WasmGC struct (`v128` reads `store.call_args[0]`).
pub(crate) unsafe extern "C" fn rt_gc_struct_set(
    ctx: *mut VmCtx,
    raw_ref: u64,
    type_idx: u32,
    field_idx: u32,
    val_lo: u64,
) {
    unsafe {
        run_or_trap(ctx, || {
            if raw_ref == NULL_REF {
                return Err(TrapCode::NullStructReference);
            }
            let inst_id = (*ctx).instance_id as usize;
            let store = VmCtx::store_mut(ctx);
            let cid = CanonicalTypeId(store.instances[inst_id].store_type_ids[type_idx as usize]);
            let storage = store
                .types
                .get(cid)
                .and_then(|e| e.as_struct())
                .and_then(|st| st.fields.get(field_idx as usize))
                .ok_or(TrapCode::Unreachable)?
                .storage;
            let slot = if storage == CanonStorageType::Val(CanonValType::V128) {
                store.call_args[0]
            } else {
                ValSlot::new(val_lo, 0)
            };
            let Some(obj) = store.gc.get_mut(RawVal(raw_ref)) else {
                return Err(TrapCode::NullStructReference);
            };
            let GcObjKind::Struct(fields) = &mut obj.kind else {
                return Err(TrapCode::NullStructReference);
            };
            fields[field_idx as usize] = slot;
            Ok(())
        });
    }
}

/// Allocates a WasmGC array of `len` elements filled with `store.call_args[0]`.
pub(crate) unsafe extern "C" fn rt_gc_array_new(ctx: *mut VmCtx, type_idx: u32, len: u32) -> u64 {
    unsafe {
        run_or_trap(ctx, || {
            let inst_id = (*ctx).instance_id as usize;
            let len_usize = len as usize;
            let (cid, storage, trace_refs, incoming, max_bytes) = {
                let store = VmCtx::store(ctx);
                let cid =
                    CanonicalTypeId(store.instances[inst_id].store_type_ids[type_idx as usize]);
                let Some(arr_ty) = store.types.get(cid).and_then(|e| e.as_array()) else {
                    clear_safepoint(VmCtx::store_mut(ctx));
                    return Err(TrapCode::Unreachable);
                };
                let storage = arr_ty.element.storage;
                let trace_refs = storage_may_hold_gc_ref(&store.types, storage);
                let incoming = GcHeap::array_bytes(storage, len_usize);
                (cid, storage, trace_refs, incoming, store.gc.max_bytes())
            };
            // Reject impossible allocations exceeding the entire GC heap cap BEFORE
            // charging element-proportional fuel.
            if incoming > max_bytes {
                let store = VmCtx::store_mut(ctx);
                clear_safepoint(store);
                return Err(gc_err_to_trap(store, GcAllocError::QuotaExceeded));
            }
            let fuel_cost =
                1u64.saturating_add((len_usize as u64).div_ceil(FUEL_ELEMS_PER_UNIT as u64));
            if let Err(code) = consume_fuel_units(ctx, fuel_cost) {
                clear_safepoint(VmCtx::store_mut(ctx));
                return Err(code);
            }
            let store = VmCtx::store_mut(ctx);
            let init = store.call_args[0];
            if store.gc.should_collect(incoming) {
                let base = store.active_temp_roots.len();
                if trace_refs {
                    store.active_temp_roots.push(init.as_raw());
                }
                store.collect_gc();
                store.active_temp_roots.truncate(base);
            }
            if let Err(e) = store.gc.check_quota(incoming) {
                clear_safepoint(store);
                return Err(gc_err_to_trap(store, e));
            }
            let res = GcArrayData::new_filled(storage, len_usize, init, trace_refs)
                .and_then(|data| store.gc.alloc_array(cid, data))
                .map_err(|e| gc_err_to_trap(store, e));
            clear_safepoint(store);
            res.map(RawVal::as_u64)
        })
    }
}

/// Allocates a default-initialized WasmGC array of `len` elements.
pub(crate) unsafe extern "C" fn rt_gc_array_new_default(
    ctx: *mut VmCtx,
    type_idx: u32,
    len: u32,
) -> u64 {
    unsafe {
        run_or_trap(ctx, || {
            let inst_id = (*ctx).instance_id as usize;
            let len_usize = len as usize;
            let (cid, storage, trace_refs, incoming, max_bytes) = {
                let store = VmCtx::store(ctx);
                let cid =
                    CanonicalTypeId(store.instances[inst_id].store_type_ids[type_idx as usize]);
                let Some(arr_ty) = store.types.get(cid).and_then(|e| e.as_array()) else {
                    clear_safepoint(VmCtx::store_mut(ctx));
                    return Err(TrapCode::Unreachable);
                };
                let storage = arr_ty.element.storage;
                let trace_refs = storage_may_hold_gc_ref(&store.types, storage);
                let incoming = GcHeap::array_bytes(storage, len_usize);
                (cid, storage, trace_refs, incoming, store.gc.max_bytes())
            };
            if incoming > max_bytes {
                let store = VmCtx::store_mut(ctx);
                clear_safepoint(store);
                return Err(gc_err_to_trap(store, GcAllocError::QuotaExceeded));
            }
            let fuel_cost =
                1u64.saturating_add((len_usize as u64).div_ceil(FUEL_ELEMS_PER_UNIT as u64));
            if let Err(code) = consume_fuel_units(ctx, fuel_cost) {
                clear_safepoint(VmCtx::store_mut(ctx));
                return Err(code);
            }
            let store = VmCtx::store_mut(ctx);
            if store.gc.should_collect(incoming) {
                store.collect_gc();
            }
            if let Err(e) = store.gc.check_quota(incoming) {
                clear_safepoint(store);
                return Err(gc_err_to_trap(store, e));
            }
            let init = default_slot_for_storage(storage);
            let res = GcArrayData::new_filled(storage, len_usize, init, trace_refs)
                .and_then(|data| store.gc.alloc_array(cid, data))
                .map_err(|e| gc_err_to_trap(store, e));
            clear_safepoint(store);
            res.map(RawVal::as_u64)
        })
    }
}

/// Allocates a WasmGC array of `len` elements copied from `store.call_args[..len]`.
pub(crate) unsafe extern "C" fn rt_gc_array_new_fixed(
    ctx: *mut VmCtx,
    type_idx: u32,
    len: u32,
) -> u64 {
    unsafe {
        run_or_trap(ctx, || {
            let inst_id = (*ctx).instance_id as usize;
            let len_usize = len as usize;
            let (cid, storage, trace_refs) = {
                let store = VmCtx::store(ctx);
                let cid =
                    CanonicalTypeId(store.instances[inst_id].store_type_ids[type_idx as usize]);
                let Some(arr_ty) = store.types.get(cid).and_then(|e| e.as_array()) else {
                    clear_safepoint(VmCtx::store_mut(ctx));
                    return Err(TrapCode::Unreachable);
                };
                let storage = arr_ty.element.storage;
                let trace_refs = storage_may_hold_gc_ref(&store.types, storage);
                (cid, storage, trace_refs)
            };
            let fuel_cost =
                1u64.saturating_add((len_usize as u64).div_ceil(FUEL_ELEMS_PER_UNIT as u64));
            if let Err(code) = consume_fuel_units(ctx, fuel_cost) {
                clear_safepoint(VmCtx::store_mut(ctx));
                return Err(code);
            }
            let store = VmCtx::store_mut(ctx);
            let incoming = GcHeap::array_bytes(storage, len_usize);
            if store.gc.should_collect(incoming) {
                let base = store.active_temp_roots.len();
                if trace_refs {
                    for i in 0..len_usize {
                        store.active_temp_roots.push(store.call_args[i].as_raw());
                    }
                }
                store.collect_gc();
                store.active_temp_roots.truncate(base);
            }
            if let Err(e) = store.gc.check_quota(incoming) {
                clear_safepoint(store);
                return Err(gc_err_to_trap(store, e));
            }
            let res = GcArrayData::new_filled(storage, len_usize, ValSlot::ZERO, trace_refs)
                .and_then(|mut data| {
                    for (i, &slot) in store.call_args.iter().enumerate().take(len_usize) {
                        data.set_slot(i, slot);
                    }
                    store.gc.alloc_array(cid, data)
                })
                .map_err(|e| gc_err_to_trap(store, e));
            clear_safepoint(store);
            res.map(RawVal::as_u64)
        })
    }
}

/// Allocates a WasmGC numeric/vector/packed array initialized from data segment `data_idx`.
pub(crate) unsafe extern "C" fn rt_gc_array_new_data(
    ctx: *mut VmCtx,
    type_idx: u32,
    data_idx: u32,
    data_off: u32,
    len: u32,
) -> u64 {
    unsafe {
        run_or_trap(ctx, || {
            let inst_id = (*ctx).instance_id as usize;
            let len_usize = len as usize;
            let off_usize = data_off as usize;
            let (cid, storage, elem_width) = {
                let store = VmCtx::store(ctx);
                let cid =
                    CanonicalTypeId(store.instances[inst_id].store_type_ids[type_idx as usize]);
                let Some(arr_ty) = store.types.get(cid).and_then(|e| e.as_array()) else {
                    clear_safepoint(VmCtx::store_mut(ctx));
                    return Err(TrapCode::Unreachable);
                };
                let storage = arr_ty.element.storage;
                let width = match storage {
                    CanonStorageType::Packed(PackedType::I8) => 1usize,
                    CanonStorageType::Packed(PackedType::I16) => 2,
                    CanonStorageType::Val(CanonValType::I32 | CanonValType::F32) => 4,
                    CanonStorageType::Val(CanonValType::I64 | CanonValType::F64) => 8,
                    CanonStorageType::Val(CanonValType::V128) => 16,
                    CanonStorageType::Val(CanonValType::Ref(_)) => {
                        clear_safepoint(VmCtx::store_mut(ctx));
                        return Err(TrapCode::Unreachable);
                    }
                };
                let seg_len = store.instances[inst_id].data_segments[data_idx as usize]
                    .as_deref()
                    .map_or(0, <[u8]>::len);
                let ok = len_usize
                    .checked_mul(width)
                    .and_then(|bl| off_usize.checked_add(bl))
                    .is_some_and(|end| end <= seg_len);
                if !ok {
                    clear_safepoint(VmCtx::store_mut(ctx));
                    return Err(TrapCode::MemoryOutOfBounds);
                }
                (cid, storage, width)
            };
            let fuel_cost = 1u64.saturating_add(
                ((len_usize * elem_width) as u64).div_ceil(FUEL_BYTES_PER_UNIT as u64),
            );
            if let Err(code) = consume_fuel_units(ctx, fuel_cost) {
                clear_safepoint(VmCtx::store_mut(ctx));
                return Err(code);
            }
            let store = VmCtx::store_mut(ctx);
            let incoming = GcHeap::array_bytes(storage, len_usize);
            if store.gc.should_collect(incoming) {
                store.collect_gc();
            }
            if let Err(e) = store.gc.check_quota(incoming) {
                clear_safepoint(store);
                return Err(gc_err_to_trap(store, e));
            }
            let mut data = match GcArrayData::new_filled(storage, len_usize, ValSlot::ZERO, false) {
                Ok(d) => d,
                Err(e) => {
                    clear_safepoint(store);
                    return Err(gc_err_to_trap(store, e));
                }
            };
            {
                let seg: &[u8] = store.instances[inst_id].data_segments[data_idx as usize]
                    .as_deref()
                    .unwrap_or(&[]);
                let byte_len = len_usize * elem_width;
                if data
                    .init_from_bytes(0, len_usize, &seg[off_usize..off_usize + byte_len])
                    .is_none()
                {
                    clear_safepoint(store);
                    return Err(TrapCode::MemoryOutOfBounds);
                }
            }
            let res = store
                .gc
                .alloc_array(cid, data)
                .map_err(|e| gc_err_to_trap(store, e));
            clear_safepoint(store);
            res.map(RawVal::as_u64)
        })
    }
}

/// Allocates a WasmGC reference array initialized from element segment `elem_idx`.
pub(crate) unsafe extern "C" fn rt_gc_array_new_elem(
    ctx: *mut VmCtx,
    type_idx: u32,
    elem_idx: u32,
    elem_off: u32,
    len: u32,
) -> u64 {
    unsafe {
        run_or_trap(ctx, || {
            let inst_id = (*ctx).instance_id as usize;
            let len_usize = len as usize;
            let off_usize = elem_off as usize;
            let (cid, storage, trace_refs) = {
                let store = VmCtx::store(ctx);
                let cid =
                    CanonicalTypeId(store.instances[inst_id].store_type_ids[type_idx as usize]);
                let Some(arr_ty) = store.types.get(cid).and_then(|e| e.as_array()) else {
                    clear_safepoint(VmCtx::store_mut(ctx));
                    return Err(TrapCode::Unreachable);
                };
                let storage = arr_ty.element.storage;
                let trace_refs = storage_may_hold_gc_ref(&store.types, storage);
                let seg_len = store.instances[inst_id].elem_segments[elem_idx as usize]
                    .as_deref()
                    .map_or(0, <[RawVal]>::len);
                if !off_usize
                    .checked_add(len_usize)
                    .is_some_and(|e| e <= seg_len)
                {
                    clear_safepoint(VmCtx::store_mut(ctx));
                    return Err(TrapCode::UndefinedElement);
                }
                (cid, storage, trace_refs)
            };
            let fuel_cost =
                1u64.saturating_add((len_usize as u64).div_ceil(FUEL_ELEMS_PER_UNIT as u64));
            if let Err(code) = consume_fuel_units(ctx, fuel_cost) {
                clear_safepoint(VmCtx::store_mut(ctx));
                return Err(code);
            }
            let store = VmCtx::store_mut(ctx);
            let incoming = GcHeap::array_bytes(storage, len_usize);
            if store.gc.should_collect(incoming) {
                store.collect_gc();
            }
            if let Err(e) = store.gc.check_quota(incoming) {
                clear_safepoint(store);
                return Err(gc_err_to_trap(store, e));
            }
            let mut elems = Vec::new();
            if elems.try_reserve_exact(len_usize).is_err() {
                clear_safepoint(store);
                return Err(gc_err_to_trap(store, GcAllocError::Oom));
            }
            {
                let seg: &[RawVal] = store.instances[inst_id].elem_segments[elem_idx as usize]
                    .as_deref()
                    .unwrap_or(&[]);
                elems.extend_from_slice(&seg[off_usize..off_usize + len_usize]);
            }
            let data = GcArrayData::Ref {
                elems: elems.into_boxed_slice(),
                trace_refs,
            };
            let res = store
                .gc
                .alloc_array(cid, data)
                .map_err(|e| gc_err_to_trap(store, e));
            clear_safepoint(store);
            res.map(RawVal::as_u64)
        })
    }
}

/// Reads unpacked element `idx` from a WasmGC array (also writes `store.call_rets[0]` for `v128`).
pub(crate) unsafe extern "C" fn rt_gc_array_get(
    ctx: *mut VmCtx,
    raw_ref: u64,
    _type_idx: u32,
    idx: u32,
) -> u64 {
    unsafe {
        run_or_trap(ctx, || {
            if raw_ref == NULL_REF {
                return Err(TrapCode::NullArrayReference);
            }
            let store = VmCtx::store_mut(ctx);
            let Some(obj) = store.gc.get(RawVal(raw_ref)) else {
                return Err(TrapCode::NullArrayReference);
            };
            let GcObjKind::Array(arr) = &obj.kind else {
                return Err(TrapCode::NullArrayReference);
            };
            let Some(slot) = arr.get_slot(idx as usize) else {
                return Err(TrapCode::ArrayOutOfBounds);
            };
            store.call_rets[0] = slot;
            Ok(slot.lo)
        })
    }
}

/// Reads packed element `idx` with sign extension (`array.get_s`).
pub(crate) unsafe extern "C" fn rt_gc_array_get_s(
    ctx: *mut VmCtx,
    raw_ref: u64,
    _type_idx: u32,
    idx: u32,
) -> u64 {
    unsafe {
        run_or_trap(ctx, || {
            if raw_ref == NULL_REF {
                return Err(TrapCode::NullArrayReference);
            }
            let store = VmCtx::store(ctx);
            let Some(obj) = store.gc.get(RawVal(raw_ref)) else {
                return Err(TrapCode::NullArrayReference);
            };
            let GcObjKind::Array(arr) = &obj.kind else {
                return Err(TrapCode::NullArrayReference);
            };
            let Some(v) = arr.get_packed_s(idx as usize) else {
                return Err(TrapCode::ArrayOutOfBounds);
            };
            Ok(u64::from(v as u32))
        })
    }
}

/// Reads packed element `idx` with zero extension (`array.get_u`).
pub(crate) unsafe extern "C" fn rt_gc_array_get_u(
    ctx: *mut VmCtx,
    raw_ref: u64,
    _type_idx: u32,
    idx: u32,
) -> u64 {
    unsafe {
        run_or_trap(ctx, || {
            if raw_ref == NULL_REF {
                return Err(TrapCode::NullArrayReference);
            }
            let store = VmCtx::store(ctx);
            let Some(obj) = store.gc.get(RawVal(raw_ref)) else {
                return Err(TrapCode::NullArrayReference);
            };
            let GcObjKind::Array(arr) = &obj.kind else {
                return Err(TrapCode::NullArrayReference);
            };
            let Some(v) = arr.get_packed_u(idx as usize) else {
                return Err(TrapCode::ArrayOutOfBounds);
            };
            Ok(u64::from(v))
        })
    }
}

/// Writes element `idx` of a mutable WasmGC array (`v128` reads `store.call_args[0]`).
pub(crate) unsafe extern "C" fn rt_gc_array_set(
    ctx: *mut VmCtx,
    raw_ref: u64,
    type_idx: u32,
    idx: u32,
    val_lo: u64,
) {
    unsafe {
        run_or_trap(ctx, || {
            if raw_ref == NULL_REF {
                return Err(TrapCode::NullArrayReference);
            }
            let inst_id = (*ctx).instance_id as usize;
            let store = VmCtx::store_mut(ctx);
            let cid = CanonicalTypeId(store.instances[inst_id].store_type_ids[type_idx as usize]);
            let storage = store
                .types
                .get(cid)
                .and_then(|e| e.as_array())
                .ok_or(TrapCode::Unreachable)?
                .element
                .storage;
            let slot = if storage == CanonStorageType::Val(CanonValType::V128) {
                store.call_args[0]
            } else {
                ValSlot::new(val_lo, 0)
            };
            let Some(obj) = store.gc.get_mut(RawVal(raw_ref)) else {
                return Err(TrapCode::NullArrayReference);
            };
            let GcObjKind::Array(arr) = &mut obj.kind else {
                return Err(TrapCode::NullArrayReference);
            };
            arr.set_slot(idx as usize, slot)
                .ok_or(TrapCode::ArrayOutOfBounds)
        });
    }
}

/// Returns the length of a WasmGC array (`array.len`), trapping if null.
pub(crate) unsafe extern "C" fn rt_gc_array_len(ctx: *mut VmCtx, raw_ref: u64) -> u64 {
    unsafe {
        run_or_trap(ctx, || {
            if raw_ref == NULL_REF {
                return Err(TrapCode::NullArrayReference);
            }
            let store = VmCtx::store(ctx);
            let Some(obj) = store.gc.get(RawVal(raw_ref)) else {
                return Err(TrapCode::NullArrayReference);
            };
            let GcObjKind::Array(arr) = &obj.kind else {
                return Err(TrapCode::NullArrayReference);
            };
            Ok(arr.len() as u64)
        })
    }
}

/// Fills `dst_off..dst_off+len` of a mutable WasmGC array with `store.call_args[0]`.
pub(crate) unsafe extern "C" fn rt_gc_array_fill(
    ctx: *mut VmCtx,
    raw_ref: u64,
    _type_idx: u32,
    dst_off: u32,
    len: u32,
) {
    unsafe {
        run_or_trap(ctx, || {
            if raw_ref == NULL_REF {
                return Err(TrapCode::NullArrayReference);
            }
            let start = dst_off as usize;
            let count = len as usize;
            let val = {
                let store = VmCtx::store(ctx);
                let Some(obj) = store.gc.get(RawVal(raw_ref)) else {
                    return Err(TrapCode::NullArrayReference);
                };
                let GcObjKind::Array(arr) = &obj.kind else {
                    return Err(TrapCode::NullArrayReference);
                };
                if !start.checked_add(count).is_some_and(|e| e <= arr.len()) {
                    return Err(TrapCode::ArrayOutOfBounds);
                }
                store.call_args[0]
            };
            let mut done = 0usize;
            while done < count {
                let chunk = take_bulk_chunk(ctx, count - done, FUEL_ELEMS_PER_UNIT)?;
                let store = VmCtx::store_mut(ctx);
                let Some(GcObjKind::Array(arr)) =
                    store.gc.get_mut(RawVal(raw_ref)).map(|o| &mut o.kind)
                else {
                    return Err(TrapCode::NullArrayReference);
                };
                arr.fill_range(start + done, chunk, val)
                    .ok_or(TrapCode::ArrayOutOfBounds)?;
                done += chunk;
            }
            Ok(())
        });
    }
}

/// Copies `len` elements between two WasmGC arrays (supporting overlap when `dst_ref == src_ref`).
pub(crate) unsafe extern "C" fn rt_gc_array_copy(
    ctx: *mut VmCtx,
    dst_ref: u64,
    dst_off: u32,
    src_ref: u64,
    src_off: u32,
    len: u32,
) {
    unsafe {
        run_or_trap(ctx, || {
            if dst_ref == NULL_REF || src_ref == NULL_REF {
                return Err(TrapCode::NullArrayReference);
            }
            let d_start = dst_off as usize;
            let s_start = src_off as usize;
            let count = len as usize;
            {
                let store = VmCtx::store(ctx);
                let Some(GcObjKind::Array(d_arr)) = store.gc.get(RawVal(dst_ref)).map(|o| &o.kind)
                else {
                    return Err(TrapCode::NullArrayReference);
                };
                let Some(GcObjKind::Array(s_arr)) = store.gc.get(RawVal(src_ref)).map(|o| &o.kind)
                else {
                    return Err(TrapCode::NullArrayReference);
                };
                let ok = d_start.checked_add(count).is_some_and(|e| e <= d_arr.len())
                    && s_start.checked_add(count).is_some_and(|e| e <= s_arr.len());
                if !ok {
                    return Err(TrapCode::ArrayOutOfBounds);
                }
            }
            if count == 0 {
                return Ok(());
            }
            let copy_backward =
                dst_ref == src_ref && d_start > s_start && d_start < s_start + count;
            let mut done = 0usize;
            while done < count {
                let remaining = count - done;
                let chunk = take_bulk_chunk(ctx, remaining, FUEL_ELEMS_PER_UNIT)?;
                let store = VmCtx::store_mut(ctx);
                if dst_ref == src_ref {
                    let off = if copy_backward {
                        remaining - chunk
                    } else {
                        done
                    };
                    let Some(GcObjKind::Array(arr)) =
                        store.gc.get_mut(RawVal(dst_ref)).map(|o| &mut o.kind)
                    else {
                        return Err(TrapCode::NullArrayReference);
                    };
                    arr.copy_within_checked(d_start + off, s_start + off, chunk)
                        .ok_or(TrapCode::ArrayOutOfBounds)?;
                } else {
                    let Some((dst_obj, src_obj)) =
                        store.gc.get_two_mut(RawVal(dst_ref), RawVal(src_ref))
                    else {
                        return Err(TrapCode::NullArrayReference);
                    };
                    let (GcObjKind::Array(d_arr), GcObjKind::Array(s_arr)) =
                        (&mut dst_obj.kind, &src_obj.kind)
                    else {
                        return Err(TrapCode::NullArrayReference);
                    };
                    d_arr
                        .copy_from_other(d_start + done, s_arr, s_start + done, chunk)
                        .ok_or(TrapCode::ArrayOutOfBounds)?;
                }
                done += chunk;
            }
            Ok(())
        });
    }
}

/// Initializes a range of a mutable numeric/vector/packed WasmGC array from data segment `data_idx`.
pub(crate) unsafe extern "C" fn rt_gc_array_init_data(
    ctx: *mut VmCtx,
    dst_ref: u64,
    data_idx: u32,
    dst_off: u32,
    src_off: u32,
    len: u32,
) {
    unsafe {
        run_or_trap(ctx, || {
            if dst_ref == NULL_REF {
                return Err(TrapCode::NullArrayReference);
            }
            let inst_id = (*ctx).instance_id as usize;
            let d_start = dst_off as usize;
            let s_start = src_off as usize;
            let count = len as usize;
            let elem_width = {
                let store = VmCtx::store(ctx);
                let Some(GcObjKind::Array(arr)) = store.gc.get(RawVal(dst_ref)).map(|o| &o.kind)
                else {
                    return Err(TrapCode::NullArrayReference);
                };
                let width = arr.elem_byte_width().ok_or(TrapCode::ArrayOutOfBounds)?;
                if !d_start.checked_add(count).is_some_and(|e| e <= arr.len()) {
                    return Err(TrapCode::ArrayOutOfBounds);
                }
                let seg_len = store.instances[inst_id].data_segments[data_idx as usize]
                    .as_deref()
                    .map_or(0, <[u8]>::len);
                let data_ok = count
                    .checked_mul(width)
                    .and_then(|bl| s_start.checked_add(bl))
                    .is_some_and(|e| e <= seg_len);
                if !data_ok {
                    return Err(TrapCode::MemoryOutOfBounds);
                }
                width
            };
            if count == 0 {
                return Ok(());
            }
            let elems_per_unit = (FUEL_BYTES_PER_UNIT / elem_width).max(1);
            let mut done = 0usize;
            while done < count {
                let chunk = take_bulk_chunk(ctx, count - done, elems_per_unit)?;
                let store = VmCtx::store_mut(ctx);
                let seg: &[u8] = store.instances[inst_id].data_segments[data_idx as usize]
                    .as_deref()
                    .unwrap_or(&[]);
                let byte_off = s_start + done * elem_width;
                let byte_len = chunk * elem_width;
                let Some(GcObjKind::Array(arr)) =
                    store.gc.get_mut(RawVal(dst_ref)).map(|o| &mut o.kind)
                else {
                    return Err(TrapCode::NullArrayReference);
                };
                arr.init_from_bytes(d_start + done, chunk, &seg[byte_off..byte_off + byte_len])
                    .ok_or(TrapCode::ArrayOutOfBounds)?;
                done += chunk;
            }
            Ok(())
        });
    }
}

/// Initializes a range of a mutable reference WasmGC array from element segment `elem_idx`.
pub(crate) unsafe extern "C" fn rt_gc_array_init_elem(
    ctx: *mut VmCtx,
    dst_ref: u64,
    elem_idx: u32,
    dst_off: u32,
    src_off: u32,
    len: u32,
) {
    unsafe {
        run_or_trap(ctx, || {
            if dst_ref == NULL_REF {
                return Err(TrapCode::NullArrayReference);
            }
            let inst_id = (*ctx).instance_id as usize;
            let d_start = dst_off as usize;
            let s_start = src_off as usize;
            let count = len as usize;
            {
                let store = VmCtx::store(ctx);
                let Some(GcObjKind::Array(arr)) = store.gc.get(RawVal(dst_ref)).map(|o| &o.kind)
                else {
                    return Err(TrapCode::NullArrayReference);
                };
                if !d_start.checked_add(count).is_some_and(|e| e <= arr.len()) {
                    return Err(TrapCode::ArrayOutOfBounds);
                }
                let seg_len = store.instances[inst_id].elem_segments[elem_idx as usize]
                    .as_deref()
                    .map_or(0, <[RawVal]>::len);
                if !s_start.checked_add(count).is_some_and(|e| e <= seg_len) {
                    return Err(TrapCode::UndefinedElement);
                }
            }
            if count == 0 {
                return Ok(());
            }
            let mut done = 0usize;
            while done < count {
                let chunk = take_bulk_chunk(ctx, count - done, FUEL_ELEMS_PER_UNIT)?;
                let store = VmCtx::store_mut(ctx);
                let seg: &[RawVal] = store.instances[inst_id].elem_segments[elem_idx as usize]
                    .as_deref()
                    .unwrap_or(&[]);
                let Some(GcObjKind::Array(GcArrayData::Ref { elems, .. })) =
                    store.gc.get_mut(RawVal(dst_ref)).map(|o| &mut o.kind)
                else {
                    return Err(TrapCode::NullArrayReference);
                };
                elems[d_start + done..d_start + done + chunk]
                    .copy_from_slice(&seg[s_start + done..s_start + done + chunk]);
                done += chunk;
            }
            Ok(())
        });
    }
}

/// Evaluates Core 3.0 `ref.test` / `ref.cast` / `br_on_cast` / `br_on_cast_fail`
/// across all four reference hierarchies (`any`, `func`, `extern`, `exn`),
/// returning `1` if `raw_ref` matches `(nullable != 0, encoded_ht)` and `0` otherwise.
pub(crate) unsafe extern "C" fn rt_gc_ref_test(
    ctx: *mut VmCtx,
    raw_ref: u64,
    nullable: u32,
    encoded_ht: u32,
) -> u64 {
    let inst_id = unsafe { (*ctx).instance_id as usize };
    let store = unsafe { VmCtx::store(ctx) };
    let is_nullable = nullable != 0;
    let raw = RawVal(raw_ref);
    let Some(target) = decode_heap_type_imm(encoded_ht, &store.instances[inst_id].store_type_ids)
    else {
        return 0;
    };
    let matched = if raw.is_null_ref() {
        is_nullable
    } else {
        match target {
            CanonHeapType::Func
            | CanonHeapType::Extern
            | CanonHeapType::Exn
            | CanonHeapType::Any => true,
            CanonHeapType::NoFunc
            | CanonHeapType::NoExtern
            | CanonHeapType::NoExn
            | CanonHeapType::None => false,
            CanonHeapType::Eq
            | CanonHeapType::I31
            | CanonHeapType::Struct
            | CanonHeapType::Array => store.gc.ref_matches_heap(raw, false, target, &store.types),
            CanonHeapType::Canonical(target_cid) => {
                let kind = store.types.get(target_cid).map(|e| e.kind());
                match kind {
                    Some(crate::types::CompositeKind::Func) => {
                        let func_addr = raw_ref as usize;
                        store
                            .funcs
                            .get(func_addr)
                            .is_some_and(|f| store.types.is_subtype_id(f.canon_type_id, target_cid))
                    }
                    Some(
                        crate::types::CompositeKind::Struct | crate::types::CompositeKind::Array,
                    ) => store.gc.ref_matches_heap(raw, false, target, &store.types),
                    None => false,
                }
            }
            CanonHeapType::RecGroupIdx(_) => false,
        }
    };
    u64::from(matched)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::binary::{
        BlockType, ElemSegment, Export, FuncBody, Import, Limits, MemArg, Module, RefType,
        TableType,
    };
    use crate::validate::validate_module;

    fn compile(m: Module) -> Arc<CompiledModule> {
        CompiledModule::compile(validate_module(m).unwrap()).unwrap()
    }

    #[test]
    fn host_call_and_callback_enforce_full_value_and_panic_contract() {
        // Module with:
        // - import 0: host.bad_ret() -> (i32)
        // - import 1: host.bad_ref() -> (funcref)
        // - import 2: host.bad_ext() -> (externref)
        // - import 3: host.panics() -> (i32)
        // - func 4 (export "f0"): (i32, i32) -> i32 (returns a + b)
        // - func 5 (export "f1"): (i32) -> i32 (returns x)
        // - func 6 (export "use_fref"): (funcref) -> () (table.set 0, 0, local 0; call_indirect)
        // - func 7 (export "use_eref"): (externref) -> externref
        // - func 8..11: call imports 0..3
        let mut m = Module::default();
        m.types.push(crate::binary::SubType::func(FuncType {
            params: vec![],
            results: vec![ValType::I32],
        })); // 0
        m.types.push(crate::binary::SubType::func(FuncType {
            params: vec![],
            results: vec![ValType::FUNCREF],
        })); // 1
        m.types.push(crate::binary::SubType::func(FuncType {
            params: vec![],
            results: vec![ValType::EXTERNREF],
        })); // 2
        m.types.push(crate::binary::SubType::func(FuncType {
            params: vec![ValType::I32, ValType::I32],
            results: vec![ValType::I32],
        })); // 3
        m.types.push(crate::binary::SubType::func(FuncType {
            params: vec![ValType::I32],
            results: vec![ValType::I32],
        })); // 4
        m.types.push(crate::binary::SubType::func(FuncType {
            params: vec![ValType::FUNCREF],
            results: vec![],
        })); // 5
        m.types.push(crate::binary::SubType::func(FuncType {
            params: vec![ValType::EXTERNREF],
            results: vec![ValType::EXTERNREF],
        })); // 6

        for (name, ty) in [
            ("bad_ret", 0),
            ("bad_ref", 1),
            ("bad_ext", 2),
            ("panics", 0),
        ] {
            m.imports.push(Import {
                module: "host".to_owned(),
                name: name.to_owned(),
                desc: ImportDesc::Func(ty),
            });
        }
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
        m.functions.extend([3, 4, 5, 6, 0, 1, 2, 0]);
        m.exports.extend([
            Export {
                name: "f0".to_owned(),
                kind: ExportKind::Func,
                index: 4,
            },
            Export {
                name: "f1".to_owned(),
                kind: ExportKind::Func,
                index: 5,
            },
            Export {
                name: "use_fref".to_owned(),
                kind: ExportKind::Func,
                index: 6,
            },
            Export {
                name: "use_eref".to_owned(),
                kind: ExportKind::Func,
                index: 7,
            },
            Export {
                name: "call_bad_ret".to_owned(),
                kind: ExportKind::Func,
                index: 8,
            },
            Export {
                name: "call_bad_ref".to_owned(),
                kind: ExportKind::Func,
                index: 9,
            },
            Export {
                name: "call_bad_ext".to_owned(),
                kind: ExportKind::Func,
                index: 10,
            },
            Export {
                name: "call_panics".to_owned(),
                kind: ExportKind::Func,
                index: 11,
            },
        ]);
        m.codes.extend([
            FuncBody {
                locals: vec![],
                body: vec![
                    Instr::LocalGet(0),
                    Instr::LocalGet(1),
                    Instr::I32Add,
                    Instr::End,
                ],
            },
            FuncBody {
                locals: vec![],
                body: vec![Instr::LocalGet(0), Instr::End],
            },
            FuncBody {
                locals: vec![],
                body: vec![
                    Instr::I32Const(0),
                    Instr::LocalGet(0),
                    Instr::TableSet(0),
                    Instr::I32Const(0),
                    Instr::CallIndirect {
                        type_idx: 0,
                        table_idx: 0,
                    },
                    Instr::Drop,
                    Instr::End,
                ],
            },
            FuncBody {
                locals: vec![],
                body: vec![Instr::LocalGet(0), Instr::End],
            },
            FuncBody {
                locals: vec![],
                body: vec![Instr::Call(0), Instr::End],
            },
            FuncBody {
                locals: vec![],
                body: vec![Instr::Call(1), Instr::End],
            },
            FuncBody {
                locals: vec![],
                body: vec![Instr::Call(2), Instr::End],
            },
            FuncBody {
                locals: vec![],
                body: vec![Instr::Call(3), Instr::End],
            },
        ]);

        let compiled = compile(m);
        let mut imports = Imports::new();
        imports.add_func(
            "host",
            "bad_ret",
            vec![],
            vec![ValType::I32],
            |_, _, rets| {
                rets[0] = Val::I64(123);
                Ok(())
            },
        );
        imports.add_func(
            "host",
            "bad_ref",
            vec![],
            vec![ValType::FUNCREF],
            |_, _, rets| {
                rets[0] = Val::FuncRef(Some(9999));
                Ok(())
            },
        );
        imports.add_func(
            "host",
            "bad_ext",
            vec![],
            vec![ValType::EXTERNREF],
            |_, _, rets| {
                rets[0] = Val::ExternRef(Some(u64::MAX));
                Ok(())
            },
        );
        imports.add_func("host", "panics", vec![], vec![ValType::I32], |_, _, _| {
            panic!("boom from callback")
        });

        let mut inst = Instance::instantiate(compiled, &imports, InstanceConfig::default())
            .expect("instantiate");

        // Consecutive indexed calls with different arg counts, call_into, & invalid index.
        assert_eq!(
            inst.call_func_idx(4, &[Val::I32(10), Val::I32(32)]),
            Ok(vec![Val::I32(42)])
        );
        let mut out = [Val::I32(0)];
        inst.call_into("f0", &[Val::I32(20), Val::I32(22)], &mut out)
            .expect("call_into");
        assert_eq!(out, [Val::I32(42)]);
        assert_eq!(
            inst.call_into("f0", &[Val::I32(1), Val::I32(2)], &mut []),
            Err(LinkError::ResultMismatch {
                expected: 1,
                found: 0
            })
        );
        assert_eq!(
            inst.call_func_idx(4, &[Val::I32(10)]),
            Err(LinkError::ArgumentMismatch {
                expected: 2,
                found: 1
            })
        );
        assert_eq!(
            inst.call_func_idx(5, &[Val::I32(7), Val::I32(8)]),
            Err(LinkError::ArgumentMismatch {
                expected: 1,
                found: 2
            })
        );
        assert_eq!(
            inst.call_func_idx(999, &[]),
            Err(LinkError::InvalidFuncIndex(999))
        );

        // Invalid FuncRef and reserved ExternRef(Some(u64::MAX)) rejected at call boundary.
        assert!(matches!(
            inst.call("use_fref", &[Val::FuncRef(Some(9999))]),
            Err(LinkError::InvalidFuncRef { func_idx: 9999, .. })
        ));
        assert_eq!(
            inst.call("use_eref", &[Val::ExternRef(Some(u64::MAX))]),
            Err(LinkError::InvalidExternRef { index: 0 })
        );
        // Maximum non-reserved ExternRef round-trips intact.
        assert_eq!(
            inst.call("use_eref", &[Val::ExternRef(Some(u64::MAX - 1))]),
            Ok(vec![Val::ExternRef(Some(u64::MAX - 1))])
        );

        // Bad callback return types, invalid refs, and panics convert to Trap::HostError.
        assert!(matches!(
            inst.call("call_bad_ret", &[]),
            Err(LinkError::Trap(Trap::HostError(_)))
        ));
        assert!(matches!(
            inst.call("call_bad_ref", &[]),
            Err(LinkError::Trap(Trap::HostError(_)))
        ));
        assert!(matches!(
            inst.call("call_bad_ext", &[]),
            Err(LinkError::Trap(Trap::HostError(_)))
        ));
        match inst.call("call_panics", &[]) {
            Err(LinkError::Trap(Trap::HostError(msg))) => {
                assert!(msg.contains("boom from callback"), "got: {msg}");
            }
            other => panic!("expected HostError trap on callback panic, got {other:?}"),
        }
    }

    #[test]
    fn aggregate_memory_and_table_limits_and_overlap_table_copy() {
        use crate::binary::MemType;

        // 1. Aggregate memory page cap across multiple memories.
        let mut m = Module::default();
        m.types.push(crate::binary::SubType::func(FuncType {
            params: vec![ValType::I32],
            results: vec![ValType::I32],
        }));
        m.memories.push(MemType {
            limits: Limits {
                is_64: false,
                min: 2,
                max: Some(10),
            },
        });
        m.memories.push(MemType {
            limits: Limits {
                is_64: false,
                min: 2,
                max: Some(10),
            },
        });
        m.functions.push(0);
        m.exports.push(Export {
            name: "grow0".to_owned(),
            kind: ExportKind::Func,
            index: 0,
        });
        m.codes.push(FuncBody {
            locals: vec![],
            body: vec![Instr::LocalGet(0), Instr::MemoryGrow(0), Instr::End],
        });
        let compiled = compile(m);

        // Total initial = 4 pages > cap 3 -> rejected at instantiation.
        let tight = InstanceConfig {
            max_memory_pages: 3,
            ..InstanceConfig::default()
        };
        assert!(matches!(
            Instance::instantiate(Arc::clone(&compiled), &Imports::new(), tight),
            Err(LinkError::Memory(MemoryError::LimitExceeded))
        ));

        // Cap 1 memory -> rejected at instantiation.
        let one_mem = InstanceConfig {
            max_memories: 1,
            ..InstanceConfig::default()
        };
        assert!(matches!(
            Instance::instantiate(Arc::clone(&compiled), &Imports::new(), one_mem),
            Err(LinkError::Memory(MemoryError::LimitExceeded))
        ));

        // Cap 5 pages -> instantiates (4 pages), grow(1) succeeds (-> 5), grow(1) returns -1.
        let cap5 = InstanceConfig {
            max_memory_pages: 5,
            ..InstanceConfig::default()
        };
        let mut inst = Instance::instantiate(compiled, &Imports::new(), cap5).unwrap();
        assert_eq!(inst.call("grow0", &[Val::I32(1)]), Ok(vec![Val::I32(2)]));
        assert_eq!(inst.call("grow0", &[Val::I32(1)]), Ok(vec![Val::I32(-1)]));

        // 2. Huge table min = u32::MAX returns LimitExceeded without aborting.
        let mut huge_tab = Module::default();
        huge_tab.tables.push(
            TableType {
                elem_type: RefType::FUNCREF,
                limits: Limits {
                    is_64: false,
                    min: u64::from(u32::MAX),
                    max: None,
                },
            }
            .into(),
        );
        let huge_compiled = compile(huge_tab);
        assert!(matches!(
            Instance::instantiate(huge_compiled, &Imports::new(), InstanceConfig::default()),
            Err(LinkError::Memory(MemoryError::LimitExceeded))
        ));

        // 3. Aggregate table limit, table.grow(0) above 65536, and overlapping table.copy.
        let mut tm = Module::default();
        tm.types.push(crate::binary::SubType::func(FuncType {
            params: vec![ValType::I32],
            results: vec![ValType::I32],
        })); // 0: grow0(delta) -> old
        tm.types.push(crate::binary::SubType::func(FuncType {
            params: vec![ValType::I32, ValType::I32, ValType::I32],
            results: vec![],
        })); // 1: copy0(dst, src, len)
        tm.types.push(crate::binary::SubType::func(FuncType {
            params: vec![ValType::I32, ValType::EXTERNREF],
            results: vec![],
        })); // 2: set0(idx, val)
        tm.types.push(crate::binary::SubType::func(FuncType {
            params: vec![ValType::I32],
            results: vec![ValType::EXTERNREF],
        })); // 3: get0(idx) -> val
        tm.tables.push(
            TableType {
                elem_type: RefType::EXTERNREF,
                limits: Limits {
                    is_64: false,
                    min: 4,
                    max: None,
                },
            }
            .into(),
        );
        tm.tables.push(
            TableType {
                elem_type: RefType::EXTERNREF,
                limits: Limits {
                    is_64: false,
                    min: 4,
                    max: None,
                },
            }
            .into(),
        );
        tm.functions.extend([0, 1, 2, 3]);
        tm.exports.extend([
            Export {
                name: "grow0".to_owned(),
                kind: ExportKind::Func,
                index: 0,
            },
            Export {
                name: "copy0".to_owned(),
                kind: ExportKind::Func,
                index: 1,
            },
            Export {
                name: "set0".to_owned(),
                kind: ExportKind::Func,
                index: 2,
            },
            Export {
                name: "get0".to_owned(),
                kind: ExportKind::Func,
                index: 3,
            },
        ]);
        tm.codes.extend([
            FuncBody {
                locals: vec![],
                body: vec![
                    Instr::RefNull(crate::binary::HeapType::Extern),
                    Instr::LocalGet(0),
                    Instr::TableGrow(0),
                    Instr::End,
                ],
            },
            FuncBody {
                locals: vec![],
                body: vec![
                    Instr::LocalGet(0),
                    Instr::LocalGet(1),
                    Instr::LocalGet(2),
                    Instr::TableCopy { dst: 0, src: 0 },
                    Instr::End,
                ],
            },
            FuncBody {
                locals: vec![],
                body: vec![
                    Instr::LocalGet(0),
                    Instr::LocalGet(1),
                    Instr::TableSet(0),
                    Instr::End,
                ],
            },
            FuncBody {
                locals: vec![],
                body: vec![Instr::LocalGet(0), Instr::TableGet(0), Instr::End],
            },
        ]);
        let tm_compiled = compile(tm);
        // Aggregate initial = 8 > cap 7 -> rejected.
        assert!(matches!(
            Instance::instantiate(
                Arc::clone(&tm_compiled),
                &Imports::new(),
                InstanceConfig {
                    max_table_elements: 7,
                    ..InstanceConfig::default()
                }
            ),
            Err(LinkError::Memory(MemoryError::LimitExceeded))
        ));
        let mut tinst = Instance::instantiate(
            tm_compiled,
            &Imports::new(),
            InstanceConfig {
                max_table_elements: 10,
                ..InstanceConfig::default()
            },
        )
        .unwrap();
        assert_eq!(tinst.call("grow0", &[Val::I32(0)]), Ok(vec![Val::I32(4)]));
        assert_eq!(tinst.call("grow0", &[Val::I32(2)]), Ok(vec![Val::I32(4)]));
        // Total now 10 == max_table_elements; growing by 1 fails, growing by 0 succeeds.
        assert_eq!(tinst.call("grow0", &[Val::I32(1)]), Ok(vec![Val::I32(-1)]));
        assert_eq!(tinst.call("grow0", &[Val::I32(0)]), Ok(vec![Val::I32(6)]));

        // Verify overlapping table.copy in both directions.
        for i in 0..4u64 {
            tinst
                .call("set0", &[Val::I32(i as i32), Val::ExternRef(Some(100 + i))])
                .unwrap();
        }
        // Forward overlap: dst=1, src=0, len=3 -> [100, 100, 101, 102]
        tinst
            .call("copy0", &[Val::I32(1), Val::I32(0), Val::I32(3)])
            .unwrap();
        assert_eq!(
            tinst.call("get0", &[Val::I32(3)]),
            Ok(vec![Val::ExternRef(Some(102))])
        );
        // Backward overlap: dst=0, src=1, len=3 -> [100, 101, 102, 102]
        tinst
            .call("copy0", &[Val::I32(0), Val::I32(1), Val::I32(3)])
            .unwrap();
        assert_eq!(
            tinst.call("get0", &[Val::I32(2)]),
            Ok(vec![Val::ExternRef(Some(102))])
        );
    }

    #[test]
    fn direct_call_recursion_host_headroom_huge_frame_and_moved_thread() {
        // 1. Plain infinite recursion with NO memory traps CallStackExhausted (not MemoryOutOfBounds).
        let mut rec = Module::default();
        rec.types.push(crate::binary::SubType::func(FuncType {
            params: vec![],
            results: vec![ValType::I32],
        }));
        rec.functions.push(0);
        rec.exports.push(Export {
            name: "rec".to_owned(),
            kind: ExportKind::Func,
            index: 0,
        });
        rec.codes.push(FuncBody {
            locals: vec![],
            body: vec![
                Instr::Call(0),
                Instr::I32Const(1),
                Instr::I32Add,
                Instr::End,
            ],
        });
        let rec_compiled = compile(rec);
        let mut inst = Instance::instantiate(
            Arc::clone(&rec_compiled),
            &Imports::new(),
            InstanceConfig {
                stack_bytes: 64 * 1024,
                ..InstanceConfig::default()
            },
        )
        .unwrap();
        assert_eq!(
            inst.call("rec", &[]),
            Err(LinkError::Trap(Trap::CallStackExhausted))
        );

        // 2. Moving a Send Instance to a brand-new OS thread initializes alt stack and traps cleanly.
        let moved_res = std::thread::spawn(move || inst.call("rec", &[]))
            .join()
            .expect("thread did not panic or die");
        assert_eq!(moved_res, Err(LinkError::Trap(Trap::CallStackExhausted)));

        // 3. Recursion calling a host import with a 16 KiB Rust stack buffer across varied frame sizes.
        for num_locals in [0usize, 1, 7, 31, 127, 511] {
            let mut m = Module::default();
            m.types.push(crate::binary::SubType::func(FuncType {
                params: vec![],
                results: vec![],
            }));
            m.imports.push(Import {
                module: "host".to_owned(),
                name: "big_frame".to_owned(),
                desc: ImportDesc::Func(0),
            });
            m.functions.push(0);
            m.exports.push(Export {
                name: "go".to_owned(),
                kind: ExportKind::Func,
                index: 1,
            });
            m.codes.push(FuncBody {
                locals: vec![ValType::I64; num_locals],
                body: vec![Instr::Call(0), Instr::Call(1), Instr::End],
            });
            let mut imports = Imports::new();
            imports.add_func("host", "big_frame", vec![], vec![], |_, _, _| {
                let buf = std::hint::black_box([0x5au8; 16 * 1024]);
                let _ = std::hint::black_box(buf[16 * 1024 - 1]);
                Ok(())
            });
            let mut inst = Instance::instantiate(
                compile(m),
                &imports,
                InstanceConfig {
                    stack_bytes: 64 * 1024,
                    ..InstanceConfig::default()
                },
            )
            .unwrap();
            assert_eq!(
                inst.call("go", &[]),
                Err(LinkError::Trap(Trap::CallStackExhausted)),
                "failed for num_locals={num_locals}"
            );
        }

        // 4. Single giant frame (50,000 locals = 400 KiB > 64 KiB stack) traps without skipping guard.
        let mut huge = Module::default();
        huge.types.push(crate::binary::SubType::func(FuncType {
            params: vec![],
            results: vec![],
        }));
        huge.functions.push(0);
        huge.exports.push(Export {
            name: "huge".to_owned(),
            kind: ExportKind::Func,
            index: 0,
        });
        huge.codes.push(FuncBody {
            locals: vec![ValType::I64; 50_000],
            body: vec![Instr::End],
        });
        let mut hinst = Instance::instantiate(
            compile(huge),
            &Imports::new(),
            InstanceConfig {
                stack_bytes: 64 * 1024,
                ..InstanceConfig::default()
            },
        )
        .unwrap();
        assert_eq!(
            hinst.call("huge", &[]),
            Err(LinkError::Trap(Trap::CallStackExhausted))
        );
    }

    #[test]
    fn fuel_boundary_slice_invariance_trap_reconciliation_and_bulk_metering() {
        use crate::binary::{BlockType, GlobalDef, GlobalType, MemArg, MemType};

        // 1. Exact 1-check boundary: budget=0 traps, budget=1 succeeds with 0 remaining, next call traps.
        let mut simple = Module::default();
        simple.types.push(crate::binary::SubType::func(FuncType {
            params: vec![],
            results: vec![ValType::I32],
        }));
        simple.functions.push(0);
        simple.exports.push(Export {
            name: "f".to_owned(),
            kind: ExportKind::Func,
            index: 0,
        });
        simple.codes.push(FuncBody {
            locals: vec![],
            body: vec![Instr::I32Const(42), Instr::End],
        });
        let simple_c = compile(simple);

        let mut i0 = Instance::instantiate(
            Arc::clone(&simple_c),
            &Imports::new(),
            InstanceConfig {
                fuel_budget: 0,
                fuel_slice: 10,
                ..InstanceConfig::default()
            },
        )
        .unwrap();
        assert_eq!(i0.call("f", &[]), Err(LinkError::Trap(Trap::OutOfFuel)));
        assert_eq!(i0.fuel_remaining(), 0);

        let mut i1 = Instance::instantiate(
            simple_c,
            &Imports::new(),
            InstanceConfig {
                fuel_budget: 1,
                fuel_slice: 10,
                ..InstanceConfig::default()
            },
        )
        .unwrap();
        assert_eq!(i1.call("f", &[]), Ok(vec![Val::I32(42)]));
        assert_eq!(i1.fuel_remaining(), 0);
        assert_eq!(i1.call("f", &[]), Err(LinkError::Trap(Trap::OutOfFuel)));

        // 2. Slice-size invariance: infinite loop incrementing global 0 stops at identical count
        //    under fuel_budget = 25 regardless of fuel_slice.
        let mut loop_mod = Module::default();
        loop_mod.types.push(crate::binary::SubType::func(FuncType {
            params: vec![],
            results: vec![],
        }));
        loop_mod.globals.push(GlobalDef {
            ty: GlobalType {
                val_type: ValType::I32,
                mutable: true,
            },
            init: vec![Instr::I32Const(0), Instr::End],
        });
        loop_mod.functions.push(0);
        loop_mod.exports.extend([
            Export {
                name: "spin".to_owned(),
                kind: ExportKind::Func,
                index: 0,
            },
            Export {
                name: "count".to_owned(),
                kind: ExportKind::Global,
                index: 0,
            },
        ]);
        loop_mod.codes.push(FuncBody {
            locals: vec![],
            body: vec![
                Instr::Loop(BlockType::Empty),
                Instr::GlobalGet(0),
                Instr::I32Const(1),
                Instr::I32Add,
                Instr::GlobalSet(0),
                Instr::Br(0),
                Instr::End,
                Instr::End,
            ],
        });
        let loop_c = compile(loop_mod);
        for slice in [1u64, 2, 3, 5, 7, 25, 1000] {
            let mut inst = Instance::instantiate(
                Arc::clone(&loop_c),
                &Imports::new(),
                InstanceConfig {
                    fuel_budget: 25,
                    fuel_slice: slice,
                    ..InstanceConfig::default()
                },
            )
            .unwrap();
            assert_eq!(
                inst.call("spin", &[]),
                Err(LinkError::Trap(Trap::OutOfFuel))
            );
            assert_eq!(inst.fuel_remaining(), 0);
            // 1 entry check + 24 loop-head checks = 24 iterations!
            assert_eq!(
                inst.get_global("count").unwrap(),
                Val::I32(24),
                "slice={slice} diverged"
            );
        }

        // 3. Fuel reconciliation across software trap (unreachable) and hardware trap (SIGSEGV OOB).
        let mut trap_mod = Module::default();
        trap_mod.types.push(crate::binary::SubType::func(FuncType {
            params: vec![ValType::I32],
            results: vec![],
        }));
        trap_mod.memories.push(MemType {
            limits: Limits {
                is_64: false,
                min: 1,
                max: Some(1),
            },
        });
        trap_mod.functions.extend([0, 0]);
        trap_mod.exports.extend([
            Export {
                name: "sw_trap".to_owned(),
                kind: ExportKind::Func,
                index: 0,
            },
            Export {
                name: "hw_trap".to_owned(),
                kind: ExportKind::Func,
                index: 1,
            },
        ]);
        // Runs `n` loop iterations then hits unreachable (or OOB load).
        let make_loop_then = |tail: Vec<Instr>| -> FuncBody {
            let mut body = vec![
                Instr::Loop(BlockType::Empty),
                Instr::LocalGet(0),
                Instr::I32Const(1),
                Instr::I32Sub,
                Instr::LocalTee(0),
                Instr::BrIf(0),
                Instr::End,
            ];
            body.extend(tail);
            body.push(Instr::End);
            FuncBody {
                locals: vec![],
                body,
            }
        };
        trap_mod
            .codes
            .push(make_loop_then(vec![Instr::Unreachable]));
        trap_mod.codes.push(make_loop_then(vec![
            Instr::I32Const(0x20000), // OOB for 1-page memory -> SIGSEGV
            Instr::I32Load(MemArg {
                align: 2,
                offset: 0,
                mem_idx: 0,
            }),
            Instr::Drop,
        ]));
        let trap_c = compile(trap_mod);
        let mut tinst = Instance::instantiate(
            trap_c,
            &Imports::new(),
            InstanceConfig {
                fuel_budget: 100,
                fuel_slice: 100,
                ..InstanceConfig::default()
            },
        )
        .unwrap();
        // 1 entry + 10 loop heads = 11 fuel consumed on software trap -> 89 remaining.
        assert_eq!(
            tinst.call("sw_trap", &[Val::I32(10)]),
            Err(LinkError::Trap(Trap::Unreachable))
        );
        assert_eq!(tinst.fuel_remaining(), 89);
        // 1 entry + 10 loop heads = 11 fuel consumed on hardware SIGSEGV trap -> 78 remaining.
        assert_eq!(
            tinst.call("hw_trap", &[Val::I32(10)]),
            Err(LinkError::Trap(Trap::MemoryOutOfBounds))
        );
        assert_eq!(tinst.fuel_remaining(), 78);

        // 4. Bulk memory metering & chunked overlapping copy correctness under tiny slice.
        let mut bulk = Module::default();
        bulk.types.push(crate::binary::SubType::func(FuncType {
            params: vec![ValType::I32, ValType::I32, ValType::I32],
            results: vec![],
        }));
        bulk.memories.push(MemType {
            limits: Limits {
                is_64: false,
                min: 1,
                max: Some(1),
            },
        });
        bulk.functions.extend([0, 0]);
        bulk.exports.extend([
            Export {
                name: "fill".to_owned(),
                kind: ExportKind::Func,
                index: 0,
            },
            Export {
                name: "copy".to_owned(),
                kind: ExportKind::Func,
                index: 1,
            },
        ]);
        bulk.codes.extend([
            FuncBody {
                locals: vec![],
                body: vec![
                    Instr::LocalGet(0),
                    Instr::LocalGet(1),
                    Instr::LocalGet(2),
                    Instr::MemoryFill(0),
                    Instr::End,
                ],
            },
            FuncBody {
                locals: vec![],
                body: vec![
                    Instr::LocalGet(0),
                    Instr::LocalGet(1),
                    Instr::LocalGet(2),
                    Instr::MemoryCopy { dst: 0, src: 0 },
                    Instr::End,
                ],
            },
        ]);
        let bulk_c = compile(bulk);
        // Filling 1024 bytes costs 1 (entry) + 16 (1024/64) = 17 fuel.
        let mut binst = Instance::instantiate(
            Arc::clone(&bulk_c),
            &Imports::new(),
            InstanceConfig {
                fuel_budget: 20,
                fuel_slice: 2,
                ..InstanceConfig::default()
            },
        )
        .unwrap();
        binst
            .call("fill", &[Val::I32(0), Val::I32(0xab), Val::I32(1024)])
            .unwrap();
        assert_eq!(binst.fuel_remaining(), 3);
        // Another 1024-byte fill exceeds remaining 3 fuel -> traps OutOfFuel.
        assert_eq!(
            binst.call("fill", &[Val::I32(0), Val::I32(0xcd), Val::I32(1024)]),
            Err(LinkError::Trap(Trap::OutOfFuel))
        );

        // Chunked overlapping memory.copy across multiple slices (fuel_slice = 1 => 64-byte chunks).
        let mut oinst = Instance::instantiate(
            Arc::clone(&bulk_c),
            &Imports::new(),
            InstanceConfig {
                fuel_budget: 1000,
                fuel_slice: 1,
                ..InstanceConfig::default()
            },
        )
        .unwrap();
        {
            let mem = oinst.memory_mut(0).unwrap();
            for (i, b) in mem[..512].iter_mut().enumerate() {
                *b = (i % 251) as u8;
            }
        }
        let expected_src: Vec<u8> = oinst.memory(0).unwrap()[0..300].to_vec();
        // Forward overlap: dst=50, src=0, len=300
        oinst
            .call("copy", &[Val::I32(50), Val::I32(0), Val::I32(300)])
            .unwrap();
        assert_eq!(&oinst.memory(0).unwrap()[50..350], expected_src.as_slice());
        // Backward overlap: dst=10, src=50, len=300
        oinst
            .call("copy", &[Val::I32(10), Val::I32(50), Val::I32(300)])
            .unwrap();
        assert_eq!(&oinst.memory(0).unwrap()[10..310], expected_src.as_slice());

        // Single-slice fast path (fuel_slice covers full copy/fill): verify exact
        // fuel metering, overlapping copy, fill, zero-length, and OOB trapping.
        let mut finst = Instance::instantiate(
            bulk_c,
            &Imports::new(),
            InstanceConfig {
                fuel_budget: 1000,
                fuel_slice: 1000,
                ..InstanceConfig::default()
            },
        )
        .unwrap();
        finst
            .call("fill", &[Val::I32(0), Val::I32(0x5a), Val::I32(256)])
            .unwrap();
        assert_eq!(finst.fuel_remaining(), 1000 - (1 + 4));
        assert!(finst.memory(0).unwrap()[..256].iter().all(|&b| b == 0x5a));
        finst.memory_mut(0).unwrap()[..300].copy_from_slice(&expected_src);
        finst
            .call("copy", &[Val::I32(40), Val::I32(0), Val::I32(300)])
            .unwrap();
        assert_eq!(&finst.memory(0).unwrap()[40..340], expected_src.as_slice());
        assert_eq!(
            finst.fuel_remaining(),
            1000 - (1 + 4) - (1 + 300usize.div_ceil(64) as u64)
        );
        finst
            .call("copy", &[Val::I32(0), Val::I32(40), Val::I32(300)])
            .unwrap();
        assert_eq!(&finst.memory(0).unwrap()[0..300], expected_src.as_slice());
        assert_eq!(
            finst.call("copy", &[Val::I32(65_500), Val::I32(0), Val::I32(100)]),
            Err(LinkError::Trap(Trap::MemoryOutOfBounds))
        );
        assert_eq!(
            finst.call("fill", &[Val::I32(65_500), Val::I32(1), Val::I32(100)]),
            Err(LinkError::Trap(Trap::MemoryOutOfBounds))
        );
    }

    #[test]
    fn table_initializer_expression_fills_and_calls_indirect() {
        // Module: func 0 returns 77; table 0 has 5 slots initialized with `(ref.func 0)`;
        // export `call_slot(idx)` runs `call_indirect (type 0) idx`.
        let mut m = Module::default();
        m.types.push(crate::binary::SubType::func(FuncType {
            params: vec![],
            results: vec![ValType::I32],
        })); // 0: () -> i32
        m.types.push(crate::binary::SubType::func(FuncType {
            params: vec![ValType::I32],
            results: vec![ValType::I32],
        })); // 1: (i32) -> i32
        m.functions.extend([0, 1]);
        m.tables.push(crate::binary::TableDef {
            ty: TableType {
                elem_type: RefType::FUNCREF,
                limits: Limits {
                    is_64: false,
                    min: 5,
                    max: Some(8),
                },
            },
            init: Some(vec![Instr::RefFunc(0), Instr::End]),
        });
        m.exports.push(Export {
            name: "call_slot".to_owned(),
            kind: ExportKind::Func,
            index: 1,
        });
        m.codes.push(FuncBody {
            locals: vec![],
            body: vec![Instr::I32Const(77), Instr::End],
        });
        m.codes.push(FuncBody {
            locals: vec![],
            body: vec![
                Instr::LocalGet(0),
                Instr::CallIndirect {
                    type_idx: 0,
                    table_idx: 0,
                },
                Instr::End,
            ],
        });

        let compiled = compile(m);
        let mut inst =
            Instance::instantiate(compiled, &Imports::new(), InstanceConfig::default()).unwrap();
        for slot in 0..5 {
            assert_eq!(
                inst.call("call_slot", &[Val::I32(slot)]),
                Ok(vec![Val::I32(77)])
            );
        }
        assert_eq!(
            inst.call("call_slot", &[Val::I32(5)]),
            Err(LinkError::Trap(Trap::UndefinedElement))
        );

        // Local (non-imported) global in a table init expression must fail validation.
        let mut bad = Module::default();
        bad.globals.push(crate::binary::GlobalDef {
            ty: crate::binary::GlobalType {
                val_type: ValType::FUNCREF,
                mutable: false,
            },
            init: vec![Instr::RefNull(crate::binary::HeapType::Func), Instr::End],
        });
        bad.tables.push(crate::binary::TableDef {
            ty: TableType {
                elem_type: RefType::FUNCREF,
                limits: Limits {
                    is_64: false,
                    min: 1,
                    max: None,
                },
            },
            init: Some(vec![Instr::GlobalGet(0), Instr::End]),
        });
        assert!(crate::validate::validate_module(bad).is_err());
    }

    #[test]
    fn store_cross_module_linking_shared_state_o1_tail_calls_and_callee_sigsegv() {
        let mut store = Store::new(InstanceConfig {
            stack_bytes: 64 * 1024,
            ..InstanceConfig::default()
        });

        // Host function registered in store and stored into a shared table later.
        let host_inc = store
            .new_func(vec![ValType::I32], vec![ValType::I32], |_, args, rets| {
                rets[0] = Val::I32(args[0].as_i32().unwrap() + 100);
                Ok(())
            })
            .unwrap();

        // Module A: defines memory (1..4), mutable global (10), table (4 funcref),
        // func `even(n)` tail-calling imported `B.odd`, plus `oob_read()` that faults in A.
        // First build Module B: imports mem, glob, tab, host_inc; exports `grow_and_write`,
        // `odd(n)` tail-calling `A` via `return_call_indirect` slot 0, and `oob_in_b`.
        let shared_mem = store
            .new_memory(MemType {
                limits: Limits {
                    is_64: false,
                    min: 1,
                    max: Some(4),
                },
            })
            .unwrap();
        let shared_glob = store
            .new_global(
                GlobalType {
                    val_type: ValType::I32,
                    mutable: true,
                },
                Val::I32(10),
            )
            .unwrap();
        let shared_tab = store
            .new_table(
                TableType {
                    elem_type: RefType::FUNCREF,
                    limits: Limits {
                        is_64: false,
                        min: 4,
                        max: Some(8),
                    },
                },
                Val::FuncRef(None),
            )
            .unwrap();

        // Module B:
        // imports:
        //   mem 0 = shared_mem, mem 1 = shared_mem (aliased!)
        //   tab 0 = shared_tab, tab 1 = shared_tab (aliased!)
        //   glob 0 = shared_glob
        //   func 0 = host_inc
        // funcs:
        //   func 1 (`odd(n) -> i32`): if n == 0 return 0; else return_call_indirect tab0[0] (n - 1)
        //   func 2 (`grow_and_alias_copy() -> i32`): grow mem0 by 1, write bytes, aliased memory.copy mem0<-mem1,
        //           inc glob0, install host_inc at tab0[1], aliased table.copy tab0[2]<-tab1[1],
        //           return call_indirect tab0[2](7) -> 107
        //   func 3 (`oob_in_b() -> i32`): i32.load mem0 at 200_000 (SIGSEGV trap!)
        let mut mb = Module::default();
        mb.types.push(crate::binary::SubType::func(FuncType {
            params: vec![ValType::I32],
            results: vec![ValType::I32],
        })); // 0: (i32) -> i32
        mb.types.push(crate::binary::SubType::func(FuncType {
            params: vec![],
            results: vec![ValType::I32],
        })); // 1: () -> i32
        mb.imports.extend([
            Import {
                module: "env".into(),
                name: "mem0".into(),
                desc: ImportDesc::Memory(MemType {
                    limits: Limits {
                        is_64: false,
                        min: 1,
                        max: Some(4),
                    },
                }),
            },
            Import {
                module: "env".into(),
                name: "mem1".into(),
                desc: ImportDesc::Memory(MemType {
                    limits: Limits {
                        is_64: false,
                        min: 1,
                        max: Some(4),
                    },
                }),
            },
            Import {
                module: "env".into(),
                name: "tab0".into(),
                desc: ImportDesc::Table(TableType {
                    elem_type: RefType::FUNCREF,
                    limits: Limits {
                        is_64: false,
                        min: 4,
                        max: Some(8),
                    },
                }),
            },
            Import {
                module: "env".into(),
                name: "tab1".into(),
                desc: ImportDesc::Table(TableType {
                    elem_type: RefType::FUNCREF,
                    limits: Limits {
                        is_64: false,
                        min: 4,
                        max: Some(8),
                    },
                }),
            },
            Import {
                module: "env".into(),
                name: "g".into(),
                desc: ImportDesc::Global(GlobalType {
                    val_type: ValType::I32,
                    mutable: true,
                }),
            },
            Import {
                module: "env".into(),
                name: "host_inc".into(),
                desc: ImportDesc::Func(0),
            },
        ]);
        mb.functions.extend([0, 1, 1]);
        mb.elements.push(ElemSegment {
            elem_type: RefType::FUNCREF,
            mode: ElemMode::Declarative,
            items: ElemItems::FuncIndices(vec![0]),
        });
        mb.exports.extend([
            Export {
                name: "odd".into(),
                kind: ExportKind::Func,
                index: 1,
            },
            Export {
                name: "grow_and_alias_copy".into(),
                kind: ExportKind::Func,
                index: 2,
            },
            Export {
                name: "oob_in_b".into(),
                kind: ExportKind::Func,
                index: 3,
            },
        ]);
        // func 1: odd(n)
        mb.codes.push(FuncBody {
            locals: vec![],
            body: vec![
                Instr::LocalGet(0),
                Instr::I32Eqz,
                Instr::If(BlockType::Empty),
                Instr::I32Const(0),
                Instr::Return,
                Instr::End,
                Instr::LocalGet(0),
                Instr::I32Const(1),
                Instr::I32Sub,
                Instr::I32Const(0), // tab0[0] = A.even
                Instr::ReturnCallIndirect {
                    type_idx: 0,
                    table_idx: 0,
                },
                Instr::End,
            ],
        });
        // func 2: grow_and_alias_copy() -> i32
        mb.codes.push(FuncBody {
            locals: vec![],
            body: vec![
                // grow mem0 by 1 (now 2 pages)
                Instr::I32Const(1),
                Instr::MemoryGrow(0),
                Instr::Drop,
                // store 0x11223344 at offset 0 in mem0
                Instr::I32Const(0),
                Instr::I32Const(0x1122_3344),
                Instr::I32Store(MemArg {
                    align: 2,
                    offset: 0,
                    mem_idx: 0,
                }),
                // aliased overlapping memory.copy from mem1[0..4] -> mem0[2..6]
                Instr::I32Const(2),
                Instr::I32Const(0),
                Instr::I32Const(4),
                Instr::MemoryCopy { dst: 0, src: 1 },
                // increment shared global by 5
                Instr::GlobalGet(0),
                Instr::I32Const(5),
                Instr::I32Add,
                Instr::GlobalSet(0),
                // tab0[1] = host_inc; aliased table.copy tab0[2..3] <- tab1[1..2]
                Instr::I32Const(1),
                Instr::RefFunc(0),
                Instr::TableSet(0),
                Instr::I32Const(2),
                Instr::I32Const(1),
                Instr::I32Const(1),
                Instr::TableCopy { dst: 0, src: 1 },
                // call_indirect host_inc via tab0[2](7) -> 107
                Instr::I32Const(7),
                Instr::I32Const(2),
                Instr::CallIndirect {
                    type_idx: 0,
                    table_idx: 0,
                },
                Instr::End,
            ],
        });
        // func 3: oob_in_b() -> i32
        mb.codes.push(FuncBody {
            locals: vec![],
            body: vec![
                Instr::I32Const(200_000),
                Instr::I32Load(MemArg {
                    align: 2,
                    offset: 0,
                    mem_idx: 0,
                }),
                Instr::End,
            ],
        });

        let mut imp_b = Imports::new();
        imp_b.add_memory("env", "mem0", shared_mem);
        imp_b.add_memory("env", "mem1", shared_mem);
        imp_b.add_table("env", "tab0", shared_tab);
        imp_b.add_table("env", "tab1", shared_tab);
        imp_b.add_global("env", "g", shared_glob);
        imp_b.add_func_handle("env", "host_inc", host_inc);

        let inst_b = store.instantiate(compile(mb), &imp_b).unwrap();

        // Module A:
        // imports:
        //   mem 0 = shared_mem, tab 0 = shared_tab, glob 0 = shared_glob
        //   func 0 = B.odd, func 1 = B.oob_in_b
        // active elem: tab0[0] = A.even (func 2)
        // funcs:
        //   func 2 (`even(n) -> i32`): if n == 0 return 1; else return_call B.odd(n - 1)
        //   func 3 (`mem_size_and_glob() -> (i32, i32)`): (memory.size 0, global.get 0)
        //   func 4 (`call_b_oob() -> i32`): call B.oob_in_b()
        let mut ma = Module::default();
        ma.types.push(crate::binary::SubType::func(FuncType {
            params: vec![ValType::I32],
            results: vec![ValType::I32],
        })); // 0: (i32) -> i32
        ma.types.push(crate::binary::SubType::func(FuncType {
            params: vec![],
            results: vec![ValType::I32],
        })); // 1: () -> i32
        ma.types.push(crate::binary::SubType::func(FuncType {
            params: vec![],
            results: vec![ValType::I32, ValType::I32],
        })); // 2: () -> (i32, i32)
        ma.imports.extend([
            Import {
                module: "env".into(),
                name: "mem".into(),
                desc: ImportDesc::Memory(MemType {
                    limits: Limits {
                        is_64: false,
                        min: 1,
                        max: Some(4),
                    },
                }),
            },
            Import {
                module: "env".into(),
                name: "tab".into(),
                desc: ImportDesc::Table(TableType {
                    elem_type: RefType::FUNCREF,
                    limits: Limits {
                        is_64: false,
                        min: 4,
                        max: Some(8),
                    },
                }),
            },
            Import {
                module: "env".into(),
                name: "g".into(),
                desc: ImportDesc::Global(GlobalType {
                    val_type: ValType::I32,
                    mutable: true,
                }),
            },
            Import {
                module: "B".into(),
                name: "odd".into(),
                desc: ImportDesc::Func(0),
            },
            Import {
                module: "B".into(),
                name: "oob_in_b".into(),
                desc: ImportDesc::Func(1),
            },
        ]);
        ma.functions.extend([0, 2, 1]);
        ma.elements.push(ElemSegment {
            elem_type: RefType::FUNCREF,
            mode: ElemMode::Active {
                table_idx: 0,
                offset: vec![Instr::I32Const(0), Instr::End],
            },
            items: ElemItems::FuncIndices(vec![2]),
        });
        ma.exports.extend([
            Export {
                name: "even".into(),
                kind: ExportKind::Func,
                index: 2,
            },
            Export {
                name: "mem_size_and_glob".into(),
                kind: ExportKind::Func,
                index: 3,
            },
            Export {
                name: "call_b_oob".into(),
                kind: ExportKind::Func,
                index: 4,
            },
        ]);
        ma.codes.push(FuncBody {
            locals: vec![],
            body: vec![
                Instr::LocalGet(0),
                Instr::I32Eqz,
                Instr::If(BlockType::Empty),
                Instr::I32Const(1),
                Instr::Return,
                Instr::End,
                Instr::LocalGet(0),
                Instr::I32Const(1),
                Instr::I32Sub,
                Instr::ReturnCall(0), // cross-instance tail call to B.odd!
                Instr::End,
            ],
        });
        ma.codes.push(FuncBody {
            locals: vec![],
            body: vec![Instr::MemorySize(0), Instr::GlobalGet(0), Instr::End],
        });
        ma.codes.push(FuncBody {
            locals: vec![],
            body: vec![Instr::Call(1), Instr::End],
        });

        let mut imp_a = Imports::new();
        imp_a.add_memory("env", "mem", shared_mem);
        imp_a.add_table("env", "tab", shared_tab);
        imp_a.add_global("env", "g", shared_glob);
        imp_a.add_instance("B", &store, inst_b);

        let inst_a = store.instantiate(compile(ma), &imp_a).unwrap();

        // 1. Live cross-instance memory grow, aliased memory.copy, global.set, aliased table.copy,
        //    and indirect call to a Host function stored in the shared table.
        assert_eq!(
            store.call(inst_b, "grow_and_alias_copy", &[]),
            Ok(vec![Val::I32(107)])
        );
        assert_eq!(
            store.call(inst_a, "mem_size_and_glob", &[]),
            Ok(vec![Val::I32(2), Val::I32(15)])
        );
        let mem_bytes = store.memory(shared_mem).unwrap();
        assert_eq!(&mem_bytes[0..6], &[0x44, 0x33, 0x44, 0x33, 0x22, 0x11]);

        // 2. Deep O(1)-stack mutual cross-instance tail calls (50,000 hops on 64 KiB stack!).
        assert_eq!(
            store.call(inst_a, "even", &[Val::I32(50_000)]),
            Ok(vec![Val::I32(1)])
        );
        assert_eq!(
            store.call(inst_a, "even", &[Val::I32(50_001)]),
            Ok(vec![Val::I32(0)])
        );

        // 3. Hardware SIGSEGV OOB trap in callee instance B recovers cleanly to caller A / Rust.
        assert_eq!(
            store.call(inst_a, "call_b_oob", &[]),
            Err(LinkError::Trap(Trap::MemoryOutOfBounds))
        );
        // Store remains completely healthy after callee SIGSEGV recovery.
        assert_eq!(
            store.call(inst_a, "mem_size_and_glob", &[]),
            Ok(vec![Val::I32(2), Val::I32(15)])
        );
    }

    #[test]
    fn memory64_and_table64_security_and_mixed_copy() {
        // Verify Memory64 allocates a bounded reservation + 64 KiB guard tail (not 8 GiB).
        let m64 = LinearMemory::new_with_mode(true, 0, Some(4), 64).unwrap();
        assert_eq!(m64.slab_len(), 5 * 65_536);
        assert_eq!(m64.pages(), 0);
        drop(m64);

        let mut m = Module::default();
        // Type 0: (i64) -> (i32)
        // Type 1: () -> (i64)
        // Type 2: (i64, i32) -> ()
        // Type 3: () -> (i32)
        m.types.extend(
            [
                FuncType {
                    params: vec![ValType::I64],
                    results: vec![ValType::I32],
                },
                FuncType {
                    params: vec![],
                    results: vec![ValType::I64],
                },
                FuncType {
                    params: vec![ValType::I64, ValType::I32],
                    results: vec![],
                },
                FuncType {
                    params: vec![],
                    results: vec![ValType::I32],
                },
            ]
            .into_iter()
            .map(crate::binary::SubType::func),
        );
        // mem 0: 64-bit starting at 0 pages, max 4
        // mem 1: 32-bit starting at 1 page, max 2
        m.memories.extend([
            MemType {
                limits: Limits::new64(0, Some(4)),
            },
            MemType {
                limits: Limits::new(1, Some(2)),
            },
        ]);
        // table 0: 64-bit funcref min 2 max 4
        // table 1: 32-bit funcref min 2 max 4
        m.tables.extend([
            crate::binary::TableDef {
                ty: TableType {
                    elem_type: RefType::FUNCREF,
                    limits: Limits::new64(2, Some(4)),
                },
                init: None,
            },
            crate::binary::TableDef {
                ty: TableType {
                    elem_type: RefType::FUNCREF,
                    limits: Limits::new(2, Some(4)),
                },
                init: None,
            },
        ]);
        // Functions:
        // 0: load64_offset8(addr: i64) -> i32  (i32.load mem0 offset=8)
        // 1: grow_m64() -> i64                 (memory.grow 0 (i64.const 1))
        // 2: store64(addr: i64, v: i32)        (i32.store mem0)
        // 3: copy_64_to_32() -> i32            (memory.copy dst=1 src=0, i32.load mem1 0)
        // 4: callee_42() -> i32                (i32.const 42)
        // 5: call_tab64(idx: i64) -> i32       (table.copy dst=0 src=1; call_indirect tab0 type 3)
        m.functions.extend([0, 1, 2, 3, 3, 0]);
        m.elements.push(ElemSegment {
            elem_type: RefType::FUNCREF,
            mode: ElemMode::Active {
                table_idx: 1,
                offset: vec![Instr::I32Const(1), Instr::End],
            },
            items: ElemItems::FuncIndices(vec![4]),
        });
        m.exports.extend([
            Export {
                name: "load64_offset8".into(),
                kind: ExportKind::Func,
                index: 0,
            },
            Export {
                name: "grow_m64".into(),
                kind: ExportKind::Func,
                index: 1,
            },
            Export {
                name: "store64".into(),
                kind: ExportKind::Func,
                index: 2,
            },
            Export {
                name: "copy_64_to_32".into(),
                kind: ExportKind::Func,
                index: 3,
            },
            Export {
                name: "call_tab64".into(),
                kind: ExportKind::Func,
                index: 5,
            },
        ]);
        m.codes.extend([
            FuncBody {
                locals: vec![],
                body: vec![
                    Instr::LocalGet(0),
                    Instr::I32Load(MemArg {
                        align: 2,
                        offset: 8,
                        mem_idx: 0,
                    }),
                    Instr::End,
                ],
            },
            FuncBody {
                locals: vec![],
                body: vec![Instr::I64Const(1), Instr::MemoryGrow(0), Instr::End],
            },
            FuncBody {
                locals: vec![],
                body: vec![
                    Instr::LocalGet(0),
                    Instr::LocalGet(1),
                    Instr::I32Store(MemArg {
                        align: 2,
                        offset: 0,
                        mem_idx: 0,
                    }),
                    Instr::End,
                ],
            },
            FuncBody {
                locals: vec![],
                body: vec![
                    // dst=mem1 (i32), src=mem0 (i64), len=(i32 because mixed!)
                    Instr::I32Const(0),
                    Instr::I64Const(16),
                    Instr::I32Const(4),
                    Instr::MemoryCopy { dst: 1, src: 0 },
                    Instr::I32Const(0),
                    Instr::I32Load(MemArg {
                        align: 2,
                        offset: 0,
                        mem_idx: 1,
                    }),
                    Instr::End,
                ],
            },
            FuncBody {
                locals: vec![],
                body: vec![Instr::I32Const(42), Instr::End],
            },
            FuncBody {
                locals: vec![],
                body: vec![
                    // table.copy dst=tab0 (i64), src=tab1 (i32), len=(i32 because mixed!)
                    Instr::I64Const(0),
                    Instr::I32Const(1),
                    Instr::I32Const(1),
                    Instr::TableCopy { dst: 0, src: 1 },
                    Instr::LocalGet(0),
                    Instr::CallIndirect {
                        type_idx: 3,
                        table_idx: 0,
                    },
                    Instr::End,
                ],
            },
        ]);

        let mut inst =
            Instance::instantiate(compile(m), &Imports::new(), InstanceConfig::default()).unwrap();
        // 0-page Memory64 load must trap cleanly (no underflow in byte_len - width).
        assert_eq!(
            inst.call("load64_offset8", &[Val::I64(0)]),
            Err(LinkError::Trap(Trap::MemoryOutOfBounds))
        );
        // Grow Memory64 to 1 page and write sentinel at offset 16.
        assert_eq!(inst.call("grow_m64", &[]), Ok(vec![Val::I64(0)]));
        assert_eq!(
            inst.call("store64", &[Val::I64(16), Val::I32(0x1234_5678)]),
            Ok(vec![])
        );
        // Valid offset-added load succeeds.
        assert_eq!(
            inst.call("load64_offset8", &[Val::I64(8)]),
            Ok(vec![Val::I32(0x1234_5678)])
        );
        // u64 wrap-around (u64::MAX - 4 + 8 == 3) MUST trap, never wrap into low memory!
        assert_eq!(
            inst.call("load64_offset8", &[Val::I64(-5i64)]),
            Err(LinkError::Trap(Trap::MemoryOutOfBounds))
        );
        // Mixed 64 -> 32 memory.copy succeeds.
        assert_eq!(
            inst.call("copy_64_to_32", &[]),
            Ok(vec![Val::I32(0x1234_5678)])
        );
        // Mixed 32 -> 64 table.copy + 64-bit call_indirect succeeds, and huge i64 idx traps.
        assert_eq!(
            inst.call("call_tab64", &[Val::I64(0)]),
            Ok(vec![Val::I32(42)])
        );
        assert_eq!(
            inst.call("call_tab64", &[Val::I64(i64::MAX)]),
            Err(LinkError::Trap(Trap::UndefinedElement))
        );
    }

    #[test]
    fn exception_handling_wasm_host_wasm_and_tail_call_unwind() {
        let mut store = Store::new(InstanceConfig::default());
        let shared_tag = store.new_tag(vec![ValType::I32, ValType::I64]).unwrap();

        // Host function 0: allocates a fresh exception with `shared_tag` and throws it into WASM.
        let host_throw_new = store
            .new_func(
                vec![ValType::I32, ValType::I64],
                vec![],
                move |caller, args, _| {
                    let exn = caller
                        .new_exception(shared_tag, args)
                        .map_err(|e| HostError::new(e.to_string()))?;
                    Err(HostError::throw(exn))
                },
            )
            .unwrap();

        // Host function 1: inspects an incoming `exnref` and rethrows it via `HostError::throw`.
        let host_rethrow = store
            .new_func(vec![ValType::EXNREF], vec![], move |caller, args, _| {
                let Val::ExnRef(Some(exn)) = args[0] else {
                    return Err(HostError::new("expected non-null exnref"));
                };
                assert_eq!(caller.exception_tag(exn), Some(shared_tag));
                Err(HostError::throw(exn))
            })
            .unwrap();

        let mut m = Module::default();
        // Type 0: (i32, i64) -> ()   (tag type + host_throw_new)
        // Type 1: (exnref) -> ()     (host_rethrow)
        // Type 2: () -> (i32, i64)
        // Type 3: (exnref) -> (i32, i64)
        // Type 4: () -> ()
        // Type 5: (i32) -> (i32)
        m.types.extend(
            [
                FuncType {
                    params: vec![ValType::I32, ValType::I64],
                    results: vec![],
                },
                FuncType {
                    params: vec![ValType::EXNREF],
                    results: vec![],
                },
                FuncType {
                    params: vec![],
                    results: vec![ValType::I32, ValType::I64],
                },
                FuncType {
                    params: vec![ValType::EXNREF],
                    results: vec![ValType::I32, ValType::I64],
                },
                FuncType {
                    params: vec![],
                    results: vec![],
                },
                FuncType {
                    params: vec![ValType::I32],
                    results: vec![ValType::I32],
                },
            ]
            .into_iter()
            .map(crate::binary::SubType::func),
        );
        m.imports.extend([
            Import {
                module: "env".into(),
                name: "tag".into(),
                desc: ImportDesc::Tag(crate::binary::TagType { type_idx: 0 }),
            },
            Import {
                module: "env".into(),
                name: "host_throw_new".into(),
                desc: ImportDesc::Func(0),
            },
            Import {
                module: "env".into(),
                name: "host_rethrow".into(),
                desc: ImportDesc::Func(1),
            },
        ]);
        // Local functions (indices 2..7):
        // 2: catch_from_host() -> (i32, i64)     -- calls host_throw_new(99, 777) inside try_table
        // 3: throw_uncaught() -> ()              -- throws shared_tag(12, 345) uncaught to Rust
        // 4: catch_host_rethrow(exnref) -> (i32, i64) -- calls host_rethrow inside try_table
        // 5: tail_call_host_throw() -> ()        -- return_call host_throw_new inside try_table (MUST NOT catch!)
        // 6: null_throw_ref_traps() -> ()        -- throw_ref(null) inside catch_all (MUST trap NullExnReference!)
        // 7: catch_to_loop(n: i32) -> i32        -- catches back to enclosing loop label `n` times
        m.functions.extend([2, 4, 3, 4, 4, 5]);
        m.exports.extend([
            Export {
                name: "catch_from_host".into(),
                kind: ExportKind::Func,
                index: 2,
            },
            Export {
                name: "throw_uncaught".into(),
                kind: ExportKind::Func,
                index: 3,
            },
            Export {
                name: "catch_host_rethrow".into(),
                kind: ExportKind::Func,
                index: 4,
            },
            Export {
                name: "tail_call_host_throw".into(),
                kind: ExportKind::Func,
                index: 5,
            },
            Export {
                name: "null_throw_ref_traps".into(),
                kind: ExportKind::Func,
                index: 6,
            },
            Export {
                name: "catch_to_loop".into(),
                kind: ExportKind::Func,
                index: 7,
            },
        ]);
        m.codes.extend([
            // 2: catch_from_host
            FuncBody {
                locals: vec![],
                body: vec![
                    Instr::Block(BlockType::TypeIdx(2)),
                    Instr::TryTable {
                        block_type: BlockType::Empty,
                        catches: vec![crate::binary::CatchClause::Catch {
                            tag_idx: 0,
                            label_idx: 0,
                        }],
                    },
                    Instr::I32Const(99),
                    Instr::I64Const(777),
                    Instr::Call(0),
                    Instr::End,
                    Instr::Unreachable,
                    Instr::End,
                    Instr::End,
                ],
            },
            // 3: throw_uncaught
            FuncBody {
                locals: vec![],
                body: vec![
                    Instr::I32Const(12),
                    Instr::I64Const(345),
                    Instr::Throw(0),
                    Instr::End,
                ],
            },
            // 4: catch_host_rethrow
            FuncBody {
                locals: vec![],
                body: vec![
                    Instr::Block(BlockType::TypeIdx(2)),
                    Instr::TryTable {
                        block_type: BlockType::Empty,
                        catches: vec![crate::binary::CatchClause::Catch {
                            tag_idx: 0,
                            label_idx: 0,
                        }],
                    },
                    Instr::LocalGet(0),
                    Instr::Call(1),
                    Instr::End,
                    Instr::Unreachable,
                    Instr::End,
                    Instr::End,
                ],
            },
            // 5: tail_call_host_throw (return_call inside try_table must bypass local catch!)
            FuncBody {
                locals: vec![],
                body: vec![
                    Instr::Block(BlockType::Empty),
                    Instr::TryTable {
                        block_type: BlockType::Empty,
                        catches: vec![crate::binary::CatchClause::CatchAll { label_idx: 0 }],
                    },
                    Instr::I32Const(1),
                    Instr::I64Const(2),
                    Instr::ReturnCall(0),
                    Instr::End,
                    Instr::End,
                    Instr::End,
                ],
            },
            // 6: null_throw_ref_traps (traps are NEVER caught by catch_all!)
            FuncBody {
                locals: vec![],
                body: vec![
                    Instr::Block(BlockType::Empty),
                    Instr::TryTable {
                        block_type: BlockType::Empty,
                        catches: vec![crate::binary::CatchClause::CatchAll { label_idx: 0 }],
                    },
                    Instr::RefNull(crate::binary::HeapType::Exn),
                    Instr::ThrowRef,
                    Instr::End,
                    Instr::End,
                    Instr::End,
                ],
            },
            // 7: catch_to_loop(n: i32) -> i32
            FuncBody {
                locals: vec![ValType::I32], // local 1 = counter
                body: vec![
                    Instr::Loop(BlockType::Empty),
                    Instr::LocalGet(1),
                    Instr::LocalGet(0),
                    Instr::I32GeS,
                    Instr::If(BlockType::Empty),
                    Instr::LocalGet(1),
                    Instr::Return,
                    Instr::End,
                    Instr::LocalGet(1),
                    Instr::I32Const(1),
                    Instr::I32Add,
                    Instr::LocalSet(1),
                    Instr::TryTable {
                        block_type: BlockType::Empty,
                        catches: vec![crate::binary::CatchClause::CatchAll { label_idx: 0 }],
                    },
                    Instr::I32Const(0),
                    Instr::I64Const(0),
                    Instr::Throw(0),
                    Instr::End,
                    Instr::End,
                    Instr::I32Const(-1),
                    Instr::End,
                ],
            },
        ]);

        let mut imports = Imports::new();
        imports.add_tag("env", "tag", shared_tag);
        imports.add_func_handle("env", "host_throw_new", host_throw_new);
        imports.add_func_handle("env", "host_rethrow", host_rethrow);

        let inst = store.instantiate(compile(m), &imports).unwrap();

        // 1. Host allocates and throws exception -> caught by WASM try_table.
        assert_eq!(
            store.call(inst, "catch_from_host", &[]),
            Ok(vec![Val::I32(99), Val::I64(777)])
        );

        // 2. WASM throws uncaught -> Rust inspects tag & payload -> passes ExnRef to WASM ->
        //    WASM calls Host -> Host rethrows -> WASM catches payload!
        let err = store.call(inst, "throw_uncaught", &[]).unwrap_err();
        let LinkError::Trap(Trap::UncaughtException(exn)) = err else {
            panic!("expected UncaughtException, got {err:?}");
        };
        assert_eq!(store.exception_tag(exn), Some(shared_tag));
        assert_eq!(
            store.exception_fields(exn),
            Some(vec![Val::I32(12), Val::I64(345)])
        );
        assert_eq!(
            store.call(inst, "catch_host_rethrow", &[Val::ExnRef(Some(exn))]),
            Ok(vec![Val::I32(12), Val::I64(345)])
        );

        // 3. `return_call` to throwing host function skips the tail-caller's `try_table`.
        assert!(matches!(
            store.call(inst, "tail_call_host_throw", &[]),
            Err(LinkError::Trap(Trap::UncaughtException(_)))
        ));

        // 4. `throw_ref` on null `exnref` traps with `NullExnReference` (not caught by `catch_all`).
        assert_eq!(
            store.call(inst, "null_throw_ref_traps", &[]),
            Err(LinkError::Trap(Trap::NullExnReference))
        );

        // 5. Catching directly to an enclosing `loop` label works and stays live across iterations.
        assert_eq!(
            store.call(inst, "catch_to_loop", &[Val::I32(10)]),
            Ok(vec![Val::I32(10)])
        );
    }

    #[test]
    fn v128_simd_with_host_imports_exceptions_globals_and_memory64() {
        let mut store = Store::new(InstanceConfig::default());
        let v128_tag = store.new_tag(vec![ValType::V128]).unwrap();
        let v128_glob = store
            .new_global(
                GlobalType {
                    val_type: ValType::V128,
                    mutable: true,
                },
                Val::V128(0x1122_3344_5566_7788_99aa_bbcc_ddee_ff00u128),
            )
            .unwrap();
        let host_xor = store
            .new_func(
                vec![ValType::V128, ValType::V128],
                vec![ValType::V128],
                |_caller, args, rets| {
                    let a = args[0].as_v128().unwrap();
                    let b = args[1].as_v128().unwrap();
                    rets[0] = Val::V128(a ^ b);
                    Ok(())
                },
            )
            .unwrap();

        let mut m = Module::default();
        // Type 0: (v128) -> ()
        // Type 1: (v128, v128) -> (v128)
        // Type 2: (v128) -> (v128)
        m.types.extend(
            [
                FuncType {
                    params: vec![ValType::V128],
                    results: vec![],
                },
                FuncType {
                    params: vec![ValType::V128, ValType::V128],
                    results: vec![ValType::V128],
                },
                FuncType {
                    params: vec![ValType::V128],
                    results: vec![ValType::V128],
                },
            ]
            .into_iter()
            .map(crate::binary::SubType::func),
        );
        m.imports.extend([
            Import {
                module: "env".into(),
                name: "tag".into(),
                desc: ImportDesc::Tag(crate::binary::TagType { type_idx: 0 }),
            },
            Import {
                module: "env".into(),
                name: "g".into(),
                desc: ImportDesc::Global(GlobalType {
                    val_type: ValType::V128,
                    mutable: true,
                }),
            },
            Import {
                module: "env".into(),
                name: "host_xor".into(),
                desc: ImportDesc::Func(1),
            },
        ]);
        m.memories.push(MemType {
            limits: Limits::new64(1, Some(2)),
        });
        // Func 1: roundtrip(x: v128) -> v128
        //   - throws `x ^ global` via `tag` and catches it back via `try_table`
        //   - stores into Memory64 at offset 32, loads back, calls `host_xor` with `global`
        m.functions.push(2);
        m.exports.push(Export {
            name: "roundtrip".into(),
            kind: ExportKind::Func,
            index: 1,
        });
        m.codes.push(FuncBody {
            locals: vec![ValType::V128],
            body: vec![
                Instr::Block(BlockType::Val(ValType::V128)),
                Instr::TryTable {
                    block_type: BlockType::Empty,
                    catches: vec![crate::binary::CatchClause::Catch {
                        tag_idx: 0,
                        label_idx: 0,
                    }],
                },
                Instr::LocalGet(0),
                Instr::GlobalGet(0),
                Instr::Simd(SimdInstr::V128Xor),
                Instr::Throw(0),
                Instr::End,
                Instr::Unreachable,
                Instr::End,
                Instr::LocalSet(1),
                // Store caught v128 to Memory64 offset 32 and load it back.
                Instr::I64Const(32),
                Instr::LocalGet(1),
                Instr::Simd(SimdInstr::V128Store(MemArg {
                    align: 4,
                    offset: 0,
                    mem_idx: 0,
                })),
                Instr::I64Const(32),
                Instr::Simd(SimdInstr::V128Load(MemArg {
                    align: 4,
                    offset: 0,
                    mem_idx: 0,
                })),
                // Call host_xor with global to undo the xor and recover original `x`!
                Instr::GlobalGet(0),
                Instr::Call(0),
                Instr::End,
            ],
        });

        let mut imports = Imports::new();
        imports.add_tag("env", "tag", v128_tag);
        imports.add_global("env", "g", v128_glob);
        imports.add_func_handle("env", "host_xor", host_xor);

        let inst = store.instantiate(compile(m), &imports).unwrap();
        let input = 0xdead_beef_cafe_babe_0123_4567_89ab_cdefu128;
        assert_eq!(
            store.call(inst, "roundtrip", &[Val::V128(input)]),
            Ok(vec![Val::V128(input)])
        );
    }

    #[test]
    fn failed_instantiation_phase2_leaves_store_untouched() {
        // Module with 1 local function + 1 table exceeding `max_table_elements`
        // (and separately a memory exceeding `max_memory_pages`).
        // Must fail in Phase 2 BEFORE mutating `funcs`, `memories`, `tables`,
        // `code_ranges`, or `instances`.
        let mut m = Module::default();
        m.types.push(crate::binary::SubType::func(FuncType {
            params: vec![],
            results: vec![ValType::I32],
        }));
        m.functions.push(0);
        m.tables.push(crate::binary::TableDef {
            ty: TableType {
                elem_type: RefType::FUNCREF,
                limits: Limits::new(64, None),
            },
            init: None,
        });
        m.codes.push(FuncBody {
            locals: vec![],
            body: vec![Instr::I32Const(1), Instr::End],
        });
        let compiled = compile(m);

        let mut store = Store::new(InstanceConfig {
            max_table_elements: 16,
            ..InstanceConfig::default()
        });
        assert!(matches!(
            store.instantiate(compiled, &Imports::new()),
            Err(LinkError::Memory(MemoryError::LimitExceeded))
        ));
        assert!(store.instances.is_empty());
        assert!(store.funcs.is_empty());
        assert!(store.tables.is_empty());
        assert!(store.memories.is_empty());
        assert!(store.code_ranges.is_empty());
        assert_eq!(store.total_table_elements, 0);
        assert_eq!(store.total_memory_pages, 0);
    }

    #[test]
    fn cross_store_handle_isolation_rejects_foreign_handles_and_exnrefs() {
        let mut mod_export = Module::default();
        mod_export.types.extend(
            [
                FuncType {
                    params: vec![ValType::EXNREF],
                    results: vec![],
                },
                FuncType {
                    params: vec![],
                    results: vec![ValType::I32],
                },
            ]
            .into_iter()
            .map(crate::binary::SubType::func),
        );
        mod_export.functions.push(0);
        mod_export.functions.push(1);
        mod_export.exports.extend([
            Export {
                name: "take_exn".into(),
                kind: ExportKind::Func,
                index: 0,
            },
            Export {
                name: "const42".into(),
                kind: ExportKind::Func,
                index: 1,
            },
        ]);
        mod_export.codes.extend([
            FuncBody {
                locals: vec![],
                body: vec![Instr::End],
            },
            FuncBody {
                locals: vec![],
                body: vec![Instr::I32Const(42), Instr::End],
            },
        ]);
        let compiled_export = compile(mod_export);

        let mut store_a = Store::new(InstanceConfig::default());
        let mut store_b = Store::new(InstanceConfig::default());

        let inst_a = store_a
            .instantiate(Arc::clone(&compiled_export), &Imports::new())
            .unwrap();
        let inst_b = store_b
            .instantiate(compiled_export, &Imports::new())
            .unwrap();

        let func_a = match store_a.export(inst_a, "const42").unwrap() {
            ExternVal::Func(h) => h,
            _ => unreachable!(),
        };
        let mem_a = store_a
            .new_memory(MemType {
                limits: Limits::new(1, Some(2)),
            })
            .unwrap();
        let _mem_b = store_b
            .new_memory(MemType {
                limits: Limits::new(1, Some(2)),
            })
            .unwrap();
        let tab_a = store_a
            .new_table(
                TableType {
                    elem_type: RefType::FUNCREF,
                    limits: Limits::new(2, Some(4)),
                },
                Val::FuncRef(None),
            )
            .unwrap();
        let _tab_b = store_b
            .new_table(
                TableType {
                    elem_type: RefType::FUNCREF,
                    limits: Limits::new(2, Some(4)),
                },
                Val::FuncRef(None),
            )
            .unwrap();
        let glob_a = store_a
            .new_global(
                GlobalType {
                    val_type: ValType::EXNREF,
                    mutable: true,
                },
                Val::ExnRef(None),
            )
            .unwrap();
        let glob_b = store_b
            .new_global(
                GlobalType {
                    val_type: ValType::EXNREF,
                    mutable: true,
                },
                Val::ExnRef(None),
            )
            .unwrap();
        let tag_a = store_a.new_tag(vec![ValType::I32]).unwrap();
        let tag_b = store_b.new_tag(vec![ValType::I32]).unwrap();
        let exn_a = store_a.new_exception(tag_a, &[Val::I32(111)]).unwrap();
        let _exn_b = store_b.new_exception(tag_b, &[Val::I32(222)]).unwrap();

        // Direct store queries reject foreign handles even when numeric IDs match (0 == 0).
        assert!(store_b.export(inst_a, "const42").is_none());
        assert!(store_b.exports(inst_a).is_empty());
        assert!(store_b.memory(mem_a).is_none());
        assert!(store_b.memory_mut(mem_a).is_none());
        assert!(store_b.get_global(glob_a).is_none());
        assert!(store_b.set_global(glob_a, Val::ExnRef(None)).is_err());
        assert!(store_b.call_func(func_a, &[]).is_err());
        assert!(
            store_b
                .call_func_into(func_a, &[], &mut [Val::I32(0)])
                .is_err()
        );
        assert!(store_b.exception_tag(exn_a).is_none());
        assert!(store_b.exception_fields(exn_a).is_none());
        assert!(store_b.new_exception(tag_a, &[Val::I32(1)]).is_err());

        // Passing foreign ExnRef as Val argument or global value is rejected.
        assert!(matches!(
            store_b.call(inst_b, "take_exn", &[Val::ExnRef(Some(exn_a))]),
            Err(LinkError::InvalidExnRef { index: 0 })
        ));
        assert!(matches!(
            store_b.set_global(glob_b, Val::ExnRef(Some(exn_a))),
            Err(LinkError::InvalidExnRef { index: 0 })
        ));

        // Direct host call throwing foreign ExnRef fails with HostError (never aliases exn_b).
        let bad_host = store_b
            .new_func(vec![], vec![], move |_, _, _| Err(HostError::throw(exn_a)))
            .unwrap();
        assert!(matches!(
            store_b.call_func(bad_host, &[]),
            Err(LinkError::Trap(Trap::HostError(_)))
        ));

        // WASM-to-host call throwing foreign ExnRef also fails with HostError.
        let mut mod_call_host = Module::default();
        mod_call_host
            .types
            .push(crate::binary::SubType::func(FuncType {
                params: vec![],
                results: vec![],
            }));
        mod_call_host.imports.push(Import {
            module: "env".into(),
            name: "bad".into(),
            desc: ImportDesc::Func(0),
        });
        mod_call_host.functions.push(0);
        mod_call_host.exports.push(Export {
            name: "run".into(),
            kind: ExportKind::Func,
            index: 1,
        });
        mod_call_host.codes.push(FuncBody {
            locals: vec![],
            body: vec![Instr::Call(0), Instr::End],
        });
        let mut imp_bad = Imports::new();
        imp_bad.add_func_handle("env", "bad", bad_host);
        let inst_bad = store_b
            .instantiate(compile(mod_call_host), &imp_bad)
            .unwrap();
        assert!(matches!(
            store_b.call(inst_bad, "run", &[]),
            Err(LinkError::Trap(Trap::HostError(_)))
        ));

        // Imports carrying foreign handles fail type/store matching cleanly.
        let mut mod_imp_all = Module::default();
        mod_imp_all
            .types
            .push(crate::binary::SubType::func(FuncType {
                params: vec![ValType::I32],
                results: vec![],
            }));
        mod_imp_all.imports.extend([
            Import {
                module: "a".into(),
                name: "m".into(),
                desc: ImportDesc::Memory(MemType {
                    limits: Limits::new(1, None),
                }),
            },
            Import {
                module: "a".into(),
                name: "t".into(),
                desc: ImportDesc::Table(TableType {
                    elem_type: RefType::FUNCREF,
                    limits: Limits::new(1, None),
                }),
            },
            Import {
                module: "a".into(),
                name: "g".into(),
                desc: ImportDesc::Global(GlobalType {
                    val_type: ValType::EXNREF,
                    mutable: true,
                }),
            },
            Import {
                module: "a".into(),
                name: "tag".into(),
                desc: ImportDesc::Tag(crate::binary::TagType { type_idx: 0 }),
            },
        ]);
        let mut foreign_imports = Imports::new();
        foreign_imports.add_memory("a", "m", mem_a);
        foreign_imports.add_table("a", "t", tab_a);
        foreign_imports.add_global("a", "g", glob_a);
        foreign_imports.add_tag("a", "tag", tag_a);
        assert!(matches!(
            store_b.instantiate(compile(mod_imp_all), &foreign_imports),
            Err(LinkError::ImportTypeMismatch { .. })
        ));
    }

    #[test]
    fn store_limits_and_exception_payload_budget_enforced() {
        let mut store = Store::new(InstanceConfig::default());

        // Standalone memory & table limits reject inverted or out-of-range bounds.
        assert!(matches!(
            store.new_memory(MemType {
                limits: Limits::new(5, Some(2)),
            }),
            Err(LinkError::Memory(MemoryError::LimitExceeded))
        ));
        assert!(matches!(
            store.new_memory(MemType {
                limits: Limits {
                    is_64: false,
                    min: 0,
                    max: Some(u64::from(MAX_MEM32_PAGES) + 1),
                },
            }),
            Err(LinkError::Memory(MemoryError::LimitExceeded))
        ));
        assert!(matches!(
            store.new_table(
                TableType {
                    elem_type: RefType::FUNCREF,
                    limits: Limits::new(5, Some(2)),
                },
                Val::FuncRef(None),
            ),
            Err(LinkError::Memory(MemoryError::LimitExceeded))
        ));
        assert!(matches!(
            store.new_table(
                TableType {
                    elem_type: RefType::FUNCREF,
                    limits: Limits {
                        is_64: false,
                        min: 0,
                        max: Some(u64::from(u32::MAX) + 1),
                    },
                },
                Val::FuncRef(None),
            ),
            Err(LinkError::Memory(MemoryError::LimitExceeded))
        ));

        // Exception payload slot budget stops wide-tag OOM cleanly.
        let wide_tag = store.new_tag(vec![ValType::I64; 1024]).unwrap();
        let payload = vec![Val::I64(7); 1024];
        let mut allocated = 0usize;
        loop {
            match store.new_exception(wide_tag, &payload) {
                Ok(_) => allocated += 1,
                Err(LinkError::Memory(MemoryError::LimitExceeded)) => break,
                Err(other) => panic!("unexpected error: {other:?}"),
            }
        }
        assert_eq!(allocated, MAX_STORE_EXN_SLOTS / 1024);
    }

    #[test]
    fn imported_host_start_and_reexported_call_access_guest_memory_and_share_tag_params() {
        let mut m = Module::default();
        m.types.extend(
            [
                FuncType {
                    params: vec![],
                    results: vec![],
                },
                FuncType {
                    params: vec![ValType::I64; 16],
                    results: vec![],
                },
            ]
            .into_iter()
            .map(crate::binary::SubType::func),
        );
        m.imports.push(Import {
            module: "env".into(),
            name: "init_mem".into(),
            desc: ImportDesc::Func(0),
        });
        m.memories.push(MemType {
            limits: Limits::new(1, Some(1)),
        });
        // Two tags sharing type 1 must share a single `Arc<[ValType]>` allocation.
        m.tags.push(crate::binary::TagType { type_idx: 1 });
        m.tags.push(crate::binary::TagType { type_idx: 1 });
        m.exports.extend([
            Export {
                name: "mem".into(),
                kind: ExportKind::Memory,
                index: 0,
            },
            Export {
                name: "init_mem".into(),
                kind: ExportKind::Func,
                index: 0,
            },
        ]);
        m.start = Some(0);

        let mut store = Store::new(InstanceConfig::default());
        let mut imports = Imports::new();
        imports.add_func("env", "init_mem", vec![], vec![], |caller, _, _| {
            let cur = caller
                .memory(0)
                .ok_or_else(|| HostError::from("missing mem0"))?[0];
            caller
                .write_bytes(0, &[cur.wrapping_add(1), 0xAB])
                .map_err(HostError::from)
        });

        // `start` executes the imported host function with guest memory 0 visible.
        let inst = store.instantiate(compile(m), &imports).unwrap();
        let mem_h = match store.export(inst, "mem").unwrap() {
            ExternVal::Memory(h) => h,
            _ => unreachable!(),
        };
        assert_eq!(&store.memory(mem_h).unwrap()[..2], &[1, 0xAB]);

        // Re-exported host import invoked via `Store::call` also sees guest memory 0.
        store.call(inst, "init_mem", &[]).unwrap();
        assert_eq!(&store.memory(mem_h).unwrap()[..2], &[2, 0xAB]);

        // Both tags share the exact same underlying `Arc<[ValType]>` buffer.
        assert!(Arc::ptr_eq(&store.tags[0].params, &store.tags[1].params));
    }

    #[test]
    fn exception_reclamation_and_proportional_unwind_payload_fuel() {
        let mut m = Module::default();
        // Type 0: () -> ()
        // Type 1: (i64 x 64) -> ()   (wide tag payload)
        // Type 2: (i32) -> (i32)     (loop count / recursion depth)
        // Type 3: () -> (exnref)     (catch_ref escape)
        m.types.extend(
            [
                FuncType {
                    params: vec![],
                    results: vec![],
                },
                FuncType {
                    params: vec![ValType::I64; 64],
                    results: vec![],
                },
                FuncType {
                    params: vec![ValType::I32],
                    results: vec![ValType::I32],
                },
                FuncType {
                    params: vec![],
                    results: vec![ValType::EXNREF],
                },
            ]
            .into_iter()
            .map(crate::binary::SubType::func),
        );
        // Tag 0: 0 params; Tag 1: 64 i64 params.
        m.tags.push(crate::binary::TagType { type_idx: 0 });
        m.tags.push(crate::binary::TagType { type_idx: 1 });
        m.functions.extend([2, 2, 3, 2]);
        m.exports.extend([
            Export {
                name: "throw_wide_loop".into(),
                kind: ExportKind::Func,
                index: 0,
            },
            Export {
                name: "throw_empty_loop".into(),
                kind: ExportKind::Func,
                index: 1,
            },
            Export {
                name: "catch_ref_escape".into(),
                kind: ExportKind::Func,
                index: 2,
            },
            Export {
                name: "deep_unwind".into(),
                kind: ExportKind::Func,
                index: 3,
            },
        ]);

        // Func 0: throw_wide_loop(n: i32) -> i32
        // Throws tag 1 (64 i64s) and catches via `catch_all` `n` times.
        let mut wide_body = vec![Instr::Loop(BlockType::Empty)];
        wide_body.push(Instr::Block(BlockType::Empty));
        wide_body.push(Instr::TryTable {
            block_type: BlockType::Empty,
            catches: vec![crate::binary::CatchClause::CatchAll { label_idx: 0 }],
        });
        for i in 0..64 {
            wide_body.push(Instr::I64Const(i));
        }
        wide_body.push(Instr::Throw(1));
        wide_body.push(Instr::End); // try_table
        wide_body.push(Instr::End); // block
        wide_body.extend([
            Instr::LocalGet(0),
            Instr::I32Const(1),
            Instr::I32Sub,
            Instr::LocalTee(0),
            Instr::BrIf(0),
            Instr::End, // loop
            Instr::I32Const(1),
            Instr::End,
        ]);

        // Func 1: throw_empty_loop(n: i32) -> i32
        let empty_body = vec![
            Instr::Loop(BlockType::Empty),
            Instr::Block(BlockType::Empty),
            Instr::TryTable {
                block_type: BlockType::Empty,
                catches: vec![crate::binary::CatchClause::CatchAll { label_idx: 0 }],
            },
            Instr::Throw(0),
            Instr::End,
            Instr::End,
            Instr::LocalGet(0),
            Instr::I32Const(1),
            Instr::I32Sub,
            Instr::LocalTee(0),
            Instr::BrIf(0),
            Instr::End,
            Instr::I32Const(1),
            Instr::End,
        ];

        // Func 2: catch_ref_escape() -> exnref
        let escape_body = vec![
            Instr::Block(BlockType::Val(ValType::EXNREF)),
            Instr::TryTable {
                block_type: BlockType::Empty,
                catches: vec![crate::binary::CatchClause::CatchAllRef { label_idx: 0 }],
            },
            Instr::Throw(0),
            Instr::End,
            Instr::Unreachable,
            Instr::End,
            Instr::End,
        ];

        // Func 3: deep_unwind(depth: i32) -> i32
        // Recurses `depth` frames, throws tag 0 at the bottom, caught by outer `catch_all` at depth==0?
        // Simpler: recurse `depth` times without catch; at depth == 0 throw tag 0!
        let deep_body = vec![
            Instr::LocalGet(0),
            Instr::I32Eqz,
            Instr::If(BlockType::Empty),
            Instr::Throw(0),
            Instr::End,
            Instr::LocalGet(0),
            Instr::I32Const(1),
            Instr::I32Sub,
            Instr::Call(3),
            Instr::End,
        ];

        m.codes.extend([
            FuncBody {
                locals: vec![],
                body: wide_body,
            },
            FuncBody {
                locals: vec![],
                body: empty_body,
            },
            FuncBody {
                locals: vec![],
                body: escape_body,
            },
            FuncBody {
                locals: vec![],
                body: deep_body,
            },
        ]);
        let compiled = compile(m);

        // 1. Throwing/catching 10,000 wide exceptions reclaims every slot in O(1).
        let mut store = Store::new(InstanceConfig::default());
        let inst = store
            .instantiate(Arc::clone(&compiled), &Imports::new())
            .unwrap();
        assert_eq!(
            store.call(inst, "throw_wide_loop", &[Val::I32(10_000)]),
            Ok(vec![Val::I32(1)])
        );
        assert_eq!(store.exns.live_count, 0);
        assert_eq!(store.exns.total_payload_slots, 0);
        assert!(store.exns.slots.is_empty());

        // 2. Escaped `catch_all_ref` retains its slot, and subsequent throws still reclaim cleanly.
        let escaped = store.call(inst, "catch_ref_escape", &[]).unwrap();
        let Val::ExnRef(Some(exn)) = escaped[0] else {
            panic!("expected non-null exnref");
        };
        assert_eq!(store.exns.live_count, 1);
        assert_eq!(
            store.call(inst, "throw_wide_loop", &[Val::I32(1_000)]),
            Ok(vec![Val::I32(1)])
        );
        assert_eq!(store.exns.live_count, 1);
        assert!(store.exception_tag(exn).is_some());

        // 3. Wide-payload throw charges strictly more fuel than empty-payload throw.
        let mut s_wide = Store::new(InstanceConfig {
            fuel_budget: 100_000,
            ..InstanceConfig::default()
        });
        let i_wide = s_wide
            .instantiate(Arc::clone(&compiled), &Imports::new())
            .unwrap();
        s_wide
            .call(i_wide, "throw_wide_loop", &[Val::I32(50)])
            .unwrap();
        let used_wide = 100_000 - s_wide.fuel_remaining();

        let mut s_empty = Store::new(InstanceConfig {
            fuel_budget: 100_000,
            ..InstanceConfig::default()
        });
        let i_empty = s_empty
            .instantiate(Arc::clone(&compiled), &Imports::new())
            .unwrap();
        s_empty
            .call(i_empty, "throw_empty_loop", &[Val::I32(50)])
            .unwrap();
        let used_empty = 100_000 - s_empty.fuel_remaining();
        assert!(
            used_wide > used_empty + 300,
            "expected wide throw fuel ({used_wide}) >> empty throw fuel ({used_empty})"
        );

        // 4. Deep unwinding meters every unwound frame and traps OutOfFuel when budget is tight.
        let mut s_deep = Store::new(InstanceConfig {
            fuel_budget: 150,
            fuel_slice: 32,
            ..InstanceConfig::default()
        });
        let i_deep = s_deep.instantiate(compiled, &Imports::new()).unwrap();
        // 100 recursive calls take ~101 fuel to reach the bottom, leaving ~49 fuel
        // — not enough to unwind 100 frames (100+ unwind fuel units).
        assert_eq!(
            s_deep.call(i_deep, "deep_unwind", &[Val::I32(100)]),
            Err(LinkError::Trap(Trap::OutOfFuel))
        );
        assert_eq!(s_deep.exns.live_count, 0);
    }

    #[test]
    fn store_gc_isolation_stale_rejection_rooting_and_val_boundaries() {
        let mut s1 = Store::new(InstanceConfig::default());
        let mut s2 = Store::new(InstanceConfig::default());

        // 1. Store-scoped GcRef creation, rooting, and cross-store isolation.
        let h1 = s1.new_host_any(0xCAFE_BABE).unwrap();
        assert_eq!(s1.gc_ref_host_extern(h1), Some(0xCAFE_BABE));
        assert_eq!(s2.gc_ref_host_extern(h1), None);
        assert!(s1.gc_ref_is_live(h1));
        assert!(!s2.gc_ref_is_live(h1));
        assert_eq!(
            s2.root_gc_ref(h1),
            Err(LinkError::InvalidGcRef { index: 0 })
        );

        // 2. Rooted GcRef survives GC; unrooted GcRef is collected and rejected on reuse.
        s1.root_gc_ref(h1).unwrap();
        let unrooted = s1.new_host_any(99).unwrap();
        assert_eq!(s1.gc_live_objects(), 2);
        s1.collect_gc();
        assert_eq!(s1.gc_live_objects(), 1);
        assert!(s1.gc_ref_is_live(h1));
        assert!(!s1.gc_ref_is_live(unrooted));

        // Passing collected stale GcRef into a global or host call fails cleanly.
        let g_any = s1
            .new_global(
                GlobalType {
                    val_type: ValType::ANYREF,
                    mutable: true,
                },
                Val::GcRef(Some(h1)),
            )
            .unwrap();
        assert_eq!(s1.get_global(g_any), Some(Val::GcRef(Some(h1))));
        assert_eq!(
            s1.set_global(g_any, Val::GcRef(Some(unrooted))),
            Err(LinkError::InvalidGcRef { index: 0 })
        );

        // Unroot h1; it stays alive because `g_any` still holds it!
        s1.unroot_gc_ref(h1).unwrap();
        s1.collect_gc();
        assert!(s1.gc_ref_is_live(h1));

        // Overwrite `g_any` with null -> now `h1` is collected.
        s1.set_global(g_any, Val::GcRef(None)).unwrap();
        assert_eq!(s1.get_global(g_any), Some(Val::GcRef(None)));
        s1.collect_gc();
        assert_eq!(s1.gc_live_objects(), 0);
        assert!(!s1.gc_ref_is_live(h1));

        // 3. I31 round-trips through globals with zero heap allocation.
        let i31_val = I31::new_i32(-42).unwrap();
        s1.set_global(g_any, Val::I31(i31_val)).unwrap();
        assert_eq!(s1.get_global(g_any), Some(Val::I31(i31_val)));
        assert_eq!(s1.gc_live_objects(), 0);

        // 4. Separate null families are enforced at the typed API boundary.
        assert!(matches!(
            s1.set_global(g_any, Val::FuncRef(None)),
            Err(LinkError::ArgumentTypeMismatch { .. })
        ));
        assert!(matches!(
            s1.set_global(g_any, Val::ExternRef(None)),
            Err(LinkError::ArgumentTypeMismatch { .. })
        ));
        assert!(matches!(
            s1.set_global(g_any, Val::ExnRef(None)),
            Err(LinkError::ArgumentTypeMismatch { .. })
        ));

        // 5. Host ExternRef values with top bits resembling GC tags never collide.
        let tricky_host = crate::gc::TAG_GC_OBJ | 0x0001_0000_0000;
        let g_ext = s1
            .new_global(
                GlobalType {
                    val_type: ValType::EXTERNREF,
                    mutable: true,
                },
                Val::ExternRef(Some(tricky_host)),
            )
            .unwrap();
        assert_eq!(
            s1.get_global(g_ext),
            Some(Val::ExternRef(Some(tricky_host)))
        );
        s1.collect_gc();
        assert_eq!(
            s1.get_global(g_ext),
            Some(Val::ExternRef(Some(tricky_host)))
        );

        // 6. Heap-type PIC immediate encoding round-trips all abstract and concrete heap types.
        let sample_ids = [7u32, 42u32];
        for (ht, expected) in [
            (HeapType::Func, CanonHeapType::Func),
            (HeapType::Extern, CanonHeapType::Extern),
            (HeapType::Exn, CanonHeapType::Exn),
            (HeapType::Any, CanonHeapType::Any),
            (HeapType::Eq, CanonHeapType::Eq),
            (HeapType::I31, CanonHeapType::I31),
            (HeapType::Struct, CanonHeapType::Struct),
            (HeapType::Array, CanonHeapType::Array),
            (HeapType::NoFunc, CanonHeapType::NoFunc),
            (HeapType::NoExtern, CanonHeapType::NoExtern),
            (HeapType::NoExn, CanonHeapType::NoExn),
            (HeapType::None, CanonHeapType::None),
            (
                HeapType::Concrete(1),
                CanonHeapType::Canonical(CanonicalTypeId(42)),
            ),
        ] {
            let imm = encode_heap_type_imm(ht);
            assert_eq!(decode_heap_type_imm(imm, &sample_ids), Some(expected));
        }
        assert_eq!(
            decode_heap_type_imm(HT_IMM_ABSTRACT_BIT | 99, &sample_ids),
            None
        );
    }

    #[test]
    fn instantiate_gc_quota_exceeded_is_transactional_and_array_ops_bounded() {
        let wat_bytes = |src: &str| -> Vec<u8> {
            let buf = wast::parser::ParseBuffer::new(src).expect("lex wat");
            let mut wat = wast::parser::parse::<wast::Wat<'_>>(&buf).expect("parse wat");
            wat.encode().expect("encode wat")
        };
        // 1. Transactional instantiation: failing const-expr GC allocation leaves
        //    Store untouched (no leaked funcs/globals/memories, no dangling VmCtx).
        let ok_mod = CompiledModule::from_bytes(&wat_bytes(
            r#"(module (func (export "ping") (result i32) (i32.const 7)))"#,
        ))
        .unwrap();
        let oom_mod = CompiledModule::from_bytes(&wat_bytes(
            r#"(module
                (type $arr (array (mut i32)))
                (global (ref $arr) (array.new_default $arr (i32.const 2048)))
                (func (export "boom") (result i32) (i32.const 1))
            )"#,
        ))
        .unwrap();

        let cfg = InstanceConfig {
            max_gc_bytes: 512,
            ..InstanceConfig::default()
        };
        let mut store = Store::new(cfg);
        let id1 = store
            .instantiate_unstarted(ok_mod, &Imports::new())
            .unwrap();
        let pre_funcs = store.funcs.len();
        let pre_globals = store.globals.len();
        let pre_instances = store.instances.len();
        assert!(matches!(
            store.instantiate_unstarted(oom_mod, &Imports::new()),
            Err(LinkError::GcQuotaExceeded)
        ));
        assert_eq!(store.funcs.len(), pre_funcs);
        assert_eq!(store.globals.len(), pre_globals);
        assert_eq!(store.instances.len(), pre_instances);
        assert_eq!(store.call(id1, "ping", &[]).unwrap(), vec![Val::I32(7)]);

        // 2. `array.new_default` exceeding `max_gc_bytes` traps with HostError
        //    BEFORE charging huge element-proportional fuel.
        let big_arr_mod = CompiledModule::from_bytes(&wat_bytes(
            r#"(module
                (type $arr (array (mut i32)))
                (func (export "alloc")
                    (drop (array.new_default $arr (i32.const 1000000)))
                )
            )"#,
        ))
        .unwrap();
        let mut inst = Instance::instantiate(
            big_arr_mod,
            &Imports::new(),
            InstanceConfig {
                fuel_budget: 50,
                max_gc_bytes: 4096,
                ..InstanceConfig::default()
            },
        )
        .unwrap();
        match inst.call("alloc", &[]) {
            Err(LinkError::Trap(Trap::HostError(msg))) => {
                assert!(msg.contains("WasmGC"), "unexpected msg: {msg}");
            }
            other => panic!("expected WasmGC quota HostError before OutOfFuel, got {other:?}"),
        }

        // 3. Chunked `array.copy` with tiny fuel slice handles both overlapping
        //    backward and overlapping forward self-copies identically to memmove.
        let copy_mod = CompiledModule::from_bytes(&wat_bytes(
            r#"(module
                (type $arr (array (mut i32)))
                (func (export "test_overlap") (result i32)
                    (local $a (ref $arr))
                    (local $i i32)
                    (local $sum i32)
                    (local.set $a (array.new_default $arr (i32.const 64)))
                    (loop $init
                        (array.set $arr (local.get $a) (local.get $i) (local.get $i))
                        (local.set $i (i32.add (local.get $i) (i32.const 1)))
                        (br_if $init (i32.lt_u (local.get $i) (i32.const 64)))
                    )
                    ;; Backward overlap: copy [0..40) -> [10..50)
                    (array.copy $arr $arr (local.get $a) (i32.const 10) (local.get $a) (i32.const 0) (i32.const 40))
                    ;; Verify a[10] == 0, a[49] == 39, a[50] == 50
                    (if (i32.ne (array.get $arr (local.get $a) (i32.const 10)) (i32.const 0)) (then (return (i32.const -1))))
                    (if (i32.ne (array.get $arr (local.get $a) (i32.const 49)) (i32.const 39)) (then (return (i32.const -2))))
                    (if (i32.ne (array.get $arr (local.get $a) (i32.const 50)) (i32.const 50)) (then (return (i32.const -3))))
                    ;; Forward overlap: copy [10..50) -> [0..40)
                    (array.copy $arr $arr (local.get $a) (i32.const 0) (local.get $a) (i32.const 10) (i32.const 40))
                    (if (i32.ne (array.get $arr (local.get $a) (i32.const 0)) (i32.const 0)) (then (return (i32.const -4))))
                    (if (i32.ne (array.get $arr (local.get $a) (i32.const 39)) (i32.const 39)) (then (return (i32.const -5))))
                    (i32.const 1)
                )
            )"#,
        ))
        .unwrap();
        let mut copy_inst = Instance::instantiate(
            copy_mod,
            &Imports::new(),
            InstanceConfig {
                fuel_slice: 2,
                ..InstanceConfig::default()
            },
        )
        .unwrap();
        assert_eq!(copy_inst.call("test_overlap", &[]), Ok(vec![Val::I32(1)]));
    }
}
