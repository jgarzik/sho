//! WebAssembly runtime state (`VmCtx`, `Instance`, host imports, and helpers).
//!
//! Each [`Instance`] owns isolated linear memories, globals, tables, and
//! passive data/element segments while sharing immutable compiled machine code
//! via `Arc<CompiledModule>`.

use std::borrow::Cow;
use std::collections::HashMap;
use std::fmt;
use std::ptr;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};

use crate::binary::{
    DEFAULT_MAX_MEMORIES, DataMode, ElemItems, ElemMode, ExportKind, FuncType, ImportDesc, Instr,
    MemType, TableType, ValType,
};
use crate::compile::{CompiledBacking, CompiledModule};
use crate::fiber::{DEFAULT_FIBER_STACK_BYTES, FiberStack, StackBounds, fiber_switch};
use crate::memory::{LinearMemory, MemoryError};
use crate::trap::{
    Trap, TrapCode, TrapFrame, TrapFrameGuard, ensure_thread_alt_stack, enter_jit_fn,
    install_signal_handler, raise_trap,
};

/// Strongly-typed raw 64-bit WebAssembly ABI slot value shared between Rust
/// runtime tables/globals/buffers and x86-64 JIT code.
#[repr(transparent)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct RawVal(pub u64);

impl RawVal {
    /// Zero-initialized numeric slot.
    pub const ZERO: Self = Self(0);

    /// Sentinel value representing a null `funcref` or `externref` in 64-bit slots.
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

/// Sentinel value representing a null `funcref` or `externref` in 64-bit slots.
pub const NULL_REF: u64 = RawVal::NULL_REF.as_u64();

/// Default per-slice fuel before invoking the preemption hook (if installed).
pub const DEFAULT_FUEL_SLICE: u64 = 10_000;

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
    FuncRef(Option<u32>),
    ExternRef(Option<u64>),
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
            ValType::FuncRef => Self::FuncRef(None),
            ValType::ExternRef => Self::ExternRef(None),
        }
    }

    pub const fn val_type(self) -> ValType {
        match self {
            Self::I32(_) => ValType::I32,
            Self::I64(_) => ValType::I64,
            Self::F32(_) => ValType::F32,
            Self::F64(_) => ValType::F64,
            Self::FuncRef(_) => ValType::FuncRef,
            Self::ExternRef(_) => ValType::ExternRef,
        }
    }

    #[inline]
    pub fn to_raw(self) -> RawVal {
        RawVal(match self {
            Self::I32(v) => u64::from(v as u32),
            Self::I64(v) => v as u64,
            Self::F32(v) => u64::from(v.to_bits()),
            Self::F64(v) => v.to_bits(),
            Self::FuncRef(Some(idx)) => u64::from(idx),
            Self::FuncRef(None) | Self::ExternRef(None) => RawVal::NULL_REF.as_u64(),
            Self::ExternRef(Some(v)) => v,
        })
    }

    #[inline]
    pub fn from_raw(ty: ValType, raw: RawVal) -> Self {
        let bits = raw.as_u64();
        match ty {
            ValType::I32 => Self::I32(bits as i32),
            ValType::I64 => Self::I64(bits as i64),
            ValType::F32 => Self::F32(f32::from_bits(bits as u32)),
            ValType::F64 => Self::F64(f64::from_bits(bits)),
            ValType::FuncRef => {
                if raw.is_null_ref() {
                    Self::FuncRef(None)
                } else {
                    Self::FuncRef(Some(bits as u32))
                }
            }
            ValType::ExternRef => {
                if raw.is_null_ref() {
                    Self::ExternRef(None)
                } else {
                    Self::ExternRef(Some(bits))
                }
            }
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

/// Typed error returned by a host import callback to trap the guest with
/// [`Trap::HostError`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct HostError(Cow<'static, str>);

impl HostError {
    pub fn new(message: impl Into<Cow<'static, str>>) -> Self {
        Self(message.into())
    }

    pub fn message(&self) -> &str {
        &self.0
    }

    pub fn into_string(self) -> String {
        self.0.into_owned()
    }
}

impl fmt::Display for HostError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.0)
    }
}

impl std::error::Error for HostError {}

impl From<&'static str> for HostError {
    fn from(msg: &'static str) -> Self {
        Self(Cow::Borrowed(msg))
    }
}

impl From<String> for HostError {
    fn from(msg: String) -> Self {
        Self(Cow::Owned(msg))
    }
}

impl From<GuestMemoryError> for HostError {
    fn from(err: GuestMemoryError) -> Self {
        Self(Cow::Owned(err.to_string()))
    }
}

/// Safe view handed to registered host functions when invoked by guest WASM.
///
/// Borrows only the disjoint instance fields a host callback may touch
/// (`memories`, `ctx`, `pending_trap`) so `rt_call_host` invokes the callback
/// directly without cloning `Arc`s or aliasing `Instance`.
pub struct HostCaller<'a> {
    memories: &'a mut [LinearMemory],
    ctx: &'a mut VmCtx,
    pending_trap: &'a mut Option<TrapCode>,
}

impl<'a> HostCaller<'a> {
    /// Immutable slice over committed bytes of linear memory `mem_idx`.
    #[inline]
    pub fn memory(&self, mem_idx: usize) -> Option<&[u8]> {
        self.memories.get(mem_idx).map(LinearMemory::as_slice)
    }

    /// Mutable slice over committed bytes of linear memory `mem_idx`.
    #[inline]
    pub fn memory_mut(&mut self, mem_idx: usize) -> Option<&mut [u8]> {
        self.memories
            .get_mut(mem_idx)
            .map(LinearMemory::as_mut_slice)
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

    /// Charges `units` of execution fuel from the running instance, yielding on
    /// slice exhaustion and trapping with [`Trap::OutOfFuel`] if the budget runs dry.
    pub fn consume_fuel(&mut self, units: u64) -> Result<(), Trap> {
        let ctx_ptr: *mut VmCtx = &raw mut *self.ctx;
        // SAFETY: `ctx_ptr` belongs to the active instance whose live `r13` was
        // synced to `ctx.fuel_remaining` before entering `rt_call_host`.
        match unsafe { consume_fuel_units(ctx_ptr, units) } {
            Ok(()) => Ok(()),
            Err(code) => {
                *self.pending_trap = Some(code);
                Err(code.into_trap(None))
            }
        }
    }

    /// Returns true if the hosting kernel has requested cancellation of this domain.
    pub(crate) fn is_cancelled(&self) -> bool {
        self.ctx.is_cancelled()
    }

    /// Records a clean `Trap::Cancelled` unwind once this host callback returns.
    pub(crate) fn mark_cancelled(&mut self) {
        *self.pending_trap = Some(TrapCode::Cancelled);
    }
}

/// Zero-allocation host callback invoked by guest WASM imports.
///
/// Arguments are passed in `args` and results are written directly into the
/// pre-sized `results` slice (initialized to the WebAssembly default values
/// matching the declared result types).
pub type HostCallback =
    Arc<dyn Fn(&mut HostCaller<'_>, &[Val], &mut [Val]) -> Result<(), HostError> + Send + Sync>;

/// Default-deny import table explicitly granted to a sandboxed instance.
#[derive(Clone, Default)]
pub struct Imports {
    funcs: HashMap<String, HashMap<String, (FuncType, HostCallback)>>,
}

impl Imports {
    pub fn new() -> Self {
        Self::default()
    }

    /// Registers a typed host function under `(module, name)`.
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
        self.funcs
            .entry(module.into())
            .or_default()
            .insert(name.into(), (FuncType { params, results }, Arc::new(func)));
    }

    #[inline]
    fn get_func(&self, module: &str, name: &str) -> Option<&(FuncType, HostCallback)> {
        self.funcs.get(module)?.get(name)
    }
}

/// Default hard cap on total elements across all tables in one [`Instance`].
pub const DEFAULT_MAX_TABLE_ELEMENTS: u32 = 65_536;

/// Configuration bounds for a sandboxed [`Instance`].
#[derive(Clone, Copy, Debug)]
pub struct InstanceConfig {
    /// Hard cap on total pages across all linear memories in an instance (default: 1024 = 64 MiB).
    pub max_memory_pages: u32,
    /// Hard cap on the number of linear memories in an instance (default: 16).
    pub max_memories: usize,
    /// Hard cap on total elements across all tables in an instance (default: 65,536).
    pub max_table_elements: u32,
    /// Usable guest stack size for direct `Instance::call` execution (default: 256 KiB).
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
            stack_bytes: DEFAULT_FIBER_STACK_BYTES,
            fuel_budget: u64::MAX,
            fuel_slice: DEFAULT_FUEL_SLICE,
        }
    }
}

/// Runtime table storage for a single WebAssembly table.
pub struct Table {
    pub max: Option<u32>,
    pub elems: Vec<RawVal>,
}

/// ABI-stable per-memory pointer/size descriptor exposed to JIT code.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub(crate) struct MemoryView {
    pub base: *mut u8,
    pub byte_len: usize,
}

/// ABI-stable table of native runtime helper function pointers exposed to
/// 100% position-independent (PIC) JIT and AOT machine code via [`VmCtx::helpers`].
#[repr(C)]
pub(crate) struct RuntimeHelpers {
    pub trap: unsafe extern "C" fn(*mut VmCtx, u64) -> !,
    pub fuel_check: unsafe extern "C" fn(*mut VmCtx) -> u64,
    pub call_host: unsafe extern "C" fn(*mut VmCtx, u32) -> u64,
    pub resolve_indirect: unsafe extern "C" fn(*mut VmCtx, u32, u32, u32) -> *const u8,
    pub memory_size: unsafe extern "C" fn(*mut VmCtx, u32) -> u32,
    pub memory_grow: unsafe extern "C" fn(*mut VmCtx, u32, u32) -> i32,
    pub memory_copy: unsafe extern "C" fn(*mut VmCtx, u32, u32, u32, u32, u32),
    pub memory_fill: unsafe extern "C" fn(*mut VmCtx, u32, u32, u32, u32),
    pub memory_init: unsafe extern "C" fn(*mut VmCtx, u32, u32, u32, u32, u32),
    pub data_drop: unsafe extern "C" fn(*mut VmCtx, u32),
    pub table_get: unsafe extern "C" fn(*mut VmCtx, u32, u32) -> u64,
    pub table_set: unsafe extern "C" fn(*mut VmCtx, u32, u32, u64),
    pub table_size: unsafe extern "C" fn(*mut VmCtx, u32) -> u32,
    pub table_grow: unsafe extern "C" fn(*mut VmCtx, u32, u64, u32) -> i32,
    pub table_fill: unsafe extern "C" fn(*mut VmCtx, u32, u32, u64, u32),
    pub table_copy: unsafe extern "C" fn(*mut VmCtx, u32, u32, u32, u32, u32),
    pub table_init: unsafe extern "C" fn(*mut VmCtx, u32, u32, u32, u32, u32),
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
}

/// Process-global immutable runtime helper table shared by all instances.
pub(crate) static RUNTIME_HELPERS: RuntimeHelpers = RuntimeHelpers {
    trap: rt_trap,
    fuel_check: rt_fuel_check,
    call_host: rt_call_host,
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
};

/// ABI-stable execution context passed to JIT code in pinned register `rbx`.
#[repr(C)]
pub(crate) struct VmCtx {
    pub memories: *mut MemoryView,
    pub globals: *mut RawVal,
    pub func_ptrs: *const *const u8,
    pub call_args: *mut RawVal,
    pub call_rets: *mut RawVal,
    pub helpers: *const RuntimeHelpers,
    pub fuel_remaining: u64,
    pub fuel_budget: u64,
    pub fuel_slice: u64,
    pub fuel_yield_hook: Option<unsafe extern "C" fn(*mut VmCtx)>,
    pub yield_user_data: *mut u8,
    pub instance: *mut Instance,
    pub trap_frame: *mut TrapFrame,
    pub stack_limit: u64,
    pub cancelled: *const AtomicBool,
}

impl VmCtx {
    #[inline]
    fn is_cancelled(&self) -> bool {
        !self.cancelled.is_null() && unsafe { (*self.cancelled).load(Ordering::Acquire) }
    }

    /// # Safety
    /// `ctx` must point to a live [`VmCtx`] with exclusive access.
    #[inline]
    unsafe fn as_mut<'a>(ctx: *mut Self) -> &'a mut Self {
        unsafe { &mut *ctx }
    }

    /// # Safety
    /// `ctx` must point to a live [`VmCtx`] whose `instance` has no conflicting `&mut`.
    #[inline]
    unsafe fn instance<'a>(ctx: *mut Self) -> &'a Instance {
        unsafe { &*(*ctx).instance }
    }

    /// # Safety
    /// `ctx` must point to a live [`VmCtx`] with exclusive access to its [`Instance`].
    #[inline]
    unsafe fn instance_mut<'a>(ctx: *mut Self) -> &'a mut Instance {
        unsafe { &mut *(*ctx).instance }
    }
}

struct HostFuncEntry {
    params: Box<[ValType]>,
    results: Box<[ValType]>,
    callback: HostCallback,
}

/// Live WebAssembly module instance with isolated memory, globals, and tables.
pub struct Instance {
    compiled: Arc<CompiledModule>,
    memories: Vec<LinearMemory>,
    memory_views: Vec<MemoryView>,
    globals: Vec<RawVal>,
    tables: Vec<Table>,
    data_segments: Vec<Option<Cow<'static, [u8]>>>,
    elem_segments: Vec<Option<Cow<'static, [RawVal]>>>,
    host_funcs: Box<[HostFuncEntry]>,
    call_args: Vec<RawVal>,
    call_rets: Vec<RawVal>,
    ctx: Box<VmCtx>,
    trap_frame: Box<TrapFrame>,
    last_host_error: Option<String>,
    pending_trap: Option<TrapCode>,
    total_memory_pages: u32,
    max_memory_pages: u32,
    total_table_elements: u32,
    max_table_elements: u32,
    owned_stack: Option<FiberStack>,
    on_external_fiber: bool,
    stack_bytes: usize,
    start_executed: bool,
}

// SAFETY: An `Instance` owns all its linear memories, globals, tables, and
// contexts exclusively; it is moved between worker threads only when paused.
unsafe impl Send for Instance {}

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
        install_signal_handler().map_err(LinkError::Memory)?;

        let (
            host_funcs,
            memories,
            memory_views,
            total_memory_pages,
            globals,
            tables,
            total_table_elements,
            elem_segments,
            data_segments,
            max_params,
            max_results,
        ) = match compiled.backing() {
            CompiledBacking::Dynamic(d) => {
                let module = d.validated.module();

                // 1. Resolve imports (default-deny).
                let mut host_funcs = Vec::new();
                for imp in &module.imports {
                    match imp.desc {
                        ImportDesc::Func(ty_idx) => {
                            let expected = &module.types[ty_idx as usize];
                            let Some((got_ty, cb)) = imports.get_func(&imp.module, &imp.name)
                            else {
                                return Err(LinkError::MissingImport {
                                    module: imp.module.clone(),
                                    name: imp.name.clone(),
                                });
                            };
                            if got_ty != expected {
                                return Err(LinkError::ImportTypeMismatch {
                                    module: imp.module.clone(),
                                    name: imp.name.clone(),
                                });
                            }
                            host_funcs.push(HostFuncEntry {
                                params: expected.params.clone().into_boxed_slice(),
                                results: expected.results.clone().into_boxed_slice(),
                                callback: Arc::clone(cb),
                            });
                        }
                        _ => {
                            return Err(LinkError::UnsupportedImportKind {
                                module: imp.module.clone(),
                                name: imp.name.clone(),
                            });
                        }
                    }
                }

                // 2. Allocate isolated 8 GiB guard-page linear memories within aggregate budget.
                let (mut memories, memory_views, total_memory_pages) =
                    alloc_memories(&module.memories, config)?;

                // 3. Evaluate global initializers.
                let mut globals = Vec::with_capacity(module.globals.len());
                for g in &module.globals {
                    let val = eval_const_expr(&g.init, &globals);
                    globals.push(val);
                }

                // 4. Allocate tables (using explicit Core 3.0 table init exprs or NULL_REF).
                let table_inits: Vec<(TableType, RawVal)> = module
                    .tables
                    .iter()
                    .map(|td| {
                        let init = match &td.init {
                            Some(expr) => eval_const_expr(expr, &globals),
                            None => RawVal::NULL_REF,
                        };
                        (td.ty, init)
                    })
                    .collect();
                let (mut tables, total_table_elements) = alloc_tables(&table_inits, config)?;

                // 5. Prepare element segments and apply active ones.
                let mut elem_segments = Vec::with_capacity(module.elements.len());
                for seg in &module.elements {
                    let values: Vec<RawVal> = match &seg.items {
                        ElemItems::FuncIndices(idxs) => {
                            idxs.iter().map(|&i| RawVal(u64::from(i))).collect()
                        }
                        ElemItems::Exprs(exprs) => {
                            exprs.iter().map(|e| eval_const_expr(e, &globals)).collect()
                        }
                    };
                    match &seg.mode {
                        ElemMode::Active { table_idx, offset } => {
                            let off = eval_const_expr(offset, &globals).as_u64() as u32 as usize;
                            apply_active_elem(&mut tables[*table_idx as usize], off, &values)?;
                            elem_segments.push(None);
                        }
                        ElemMode::Passive => elem_segments.push(Some(Cow::Owned(values))),
                        ElemMode::Declarative => elem_segments.push(None),
                    }
                }

                // 6. Prepare data segments and copy active ones into linear memory.
                let mut data_segments = Vec::with_capacity(module.data.len());
                for seg in &module.data {
                    match &seg.mode {
                        DataMode::Active { mem_idx, offset } => {
                            let off = eval_const_expr(offset, &globals).as_u64() as u32 as usize;
                            apply_active_data(&mut memories[*mem_idx as usize], off, &seg.data)?;
                            data_segments.push(None);
                        }
                        DataMode::Passive => data_segments.push(Some(Cow::Owned(seg.data.clone()))),
                    }
                }

                let max_params = module
                    .types
                    .iter()
                    .map(|t| t.params.len())
                    .max()
                    .unwrap_or(0)
                    .max(6);
                let max_results = module
                    .types
                    .iter()
                    .map(|t| t.results.len())
                    .max()
                    .unwrap_or(0)
                    .max(4);

                (
                    host_funcs,
                    memories,
                    memory_views,
                    total_memory_pages,
                    globals,
                    tables,
                    total_table_elements,
                    elem_segments,
                    data_segments,
                    max_params,
                    max_results,
                )
            }
            CompiledBacking::Static(s) => {
                // 1. Resolve imports directly from `.rodata` slices.
                let mut host_funcs = Vec::with_capacity(s.imports.len());
                for imp in s.imports {
                    let expected = s.types[imp.type_idx as usize];
                    let Some((got_ty, cb)) = imports.get_func(imp.module, imp.name) else {
                        return Err(LinkError::MissingImport {
                            module: imp.module.to_owned(),
                            name: imp.name.to_owned(),
                        });
                    };
                    if got_ty.params.as_slice() != expected.params
                        || got_ty.results.as_slice() != expected.results
                    {
                        return Err(LinkError::ImportTypeMismatch {
                            module: imp.module.to_owned(),
                            name: imp.name.to_owned(),
                        });
                    }
                    host_funcs.push(HostFuncEntry {
                        params: expected.params.to_vec().into_boxed_slice(),
                        results: expected.results.to_vec().into_boxed_slice(),
                        callback: Arc::clone(cb),
                    });
                }

                // 2. Allocate linear memories.
                let (mut memories, memory_views, total_memory_pages) =
                    alloc_memories(s.memories, config)?;

                // 3. Copy compile-time constant-folded globals (zero const-expr eval!).
                let globals: Vec<RawVal> = s.globals.iter().map(|g| g.init).collect();

                // 4. Allocate tables with pre-folded initializers.
                let table_inits: Vec<(TableType, RawVal)> =
                    s.tables.iter().map(|t| (t.ty, t.init)).collect();
                let (mut tables, total_table_elements) = alloc_tables(&table_inits, config)?;

                // 5. Apply pre-folded active element segments and borrow passive ones from `.rodata`.
                for seg in s.active_elems {
                    apply_active_elem(
                        &mut tables[seg.table_idx as usize],
                        seg.offset as usize,
                        seg.values,
                    )?;
                }
                let elem_segments: Vec<Option<Cow<'static, [RawVal]>>> = s
                    .passive_elems
                    .iter()
                    .map(|opt| opt.map(Cow::Borrowed))
                    .collect();

                // 6. Copy active data segments and borrow passive ones directly from `.rodata`!
                for seg in s.active_data {
                    apply_active_data(
                        &mut memories[seg.mem_idx as usize],
                        seg.offset as usize,
                        s.data_slice(seg.range),
                    )?;
                }
                let data_segments: Vec<Option<Cow<'static, [u8]>>> = s
                    .passive_data
                    .iter()
                    .map(|opt| opt.map(|r| Cow::Borrowed(s.data_slice(r))))
                    .collect();

                (
                    host_funcs,
                    memories,
                    memory_views,
                    total_memory_pages,
                    globals,
                    tables,
                    total_table_elements,
                    elem_segments,
                    data_segments,
                    s.max_params,
                    s.max_results,
                )
            }
        };

        let call_args = vec![RawVal::ZERO; max_params];
        let call_rets = vec![RawVal::ZERO; max_results];

        let mut trap_frame = Box::new(TrapFrame::default());
        trap_frame.code_start = compiled.arena().base() as u64;
        trap_frame.code_end = compiled.arena().end() as u64;

        let fuel_slice = config.fuel_slice.clamp(1, i64::MAX as u64);
        let initial_slice = config.fuel_budget.min(fuel_slice);
        let remaining_budget = if config.fuel_budget == u64::MAX {
            u64::MAX
        } else {
            config.fuel_budget - initial_slice
        };

        let ctx = Box::new(VmCtx {
            memories: ptr::null_mut(),
            globals: ptr::null_mut(),
            func_ptrs: ptr::null(),
            call_args: ptr::null_mut(),
            call_rets: ptr::null_mut(),
            helpers: &raw const RUNTIME_HELPERS,
            fuel_remaining: initial_slice,
            fuel_budget: remaining_budget,
            fuel_slice,
            fuel_yield_hook: None,
            yield_user_data: ptr::null_mut(),
            instance: ptr::null_mut(),
            trap_frame: ptr::null_mut(),
            stack_limit: 0,
            cancelled: ptr::null(),
        });

        let mut instance = Box::new(Self {
            compiled,
            memories,
            memory_views,
            globals,
            tables,
            data_segments,
            elem_segments,
            host_funcs: host_funcs.into_boxed_slice(),
            call_args,
            call_rets,
            ctx,
            trap_frame,
            last_host_error: None,
            pending_trap: None,
            total_memory_pages,
            max_memory_pages: config.max_memory_pages,
            total_table_elements,
            max_table_elements: config.max_table_elements,
            owned_stack: None,
            on_external_fiber: false,
            stack_bytes: config.stack_bytes,
            start_executed: false,
        });
        instance.sync_ctx_pointers();
        Ok(instance)
    }

    /// Executes the module's `start` function at most once.
    pub(crate) fn run_start(&mut self) -> Result<(), Trap> {
        if self.start_executed {
            return Ok(());
        }
        self.start_executed = true;
        if let Some(start_idx) = self.compiled.start() {
            self.exec_func_idx_unchecked(start_idx, &[], &mut [])?;
        }
        Ok(())
    }

    /// Installs the kernel's atomic cancellation flag pointer on `VmCtx`.
    pub(crate) fn set_cancelled_flag(&mut self, flag: *const AtomicBool) {
        self.ctx.cancelled = flag;
    }

    fn sync_ctx_pointers(&mut self) {
        let self_ptr: *mut Self = &raw mut *self;
        self.ctx.memories = self.memory_views.as_mut_ptr();
        self.ctx.globals = self.globals.as_mut_ptr();
        self.ctx.func_ptrs = self.compiled.func_ptrs().as_ptr();
        self.ctx.call_args = self.call_args.as_mut_ptr();
        self.ctx.call_rets = self.call_rets.as_mut_ptr();
        self.ctx.instance = self_ptr;
        self.ctx.trap_frame = &raw mut *self.trap_frame;
        self.trap_frame.mem_views = self.memory_views.as_ptr();
        self.trap_frame.mem_count = self.memory_views.len();
    }

    #[inline]
    fn apply_stack_bounds(&mut self, bounds: StackBounds) {
        self.trap_frame.stack_guard_start = bounds.guard_start;
        self.trap_frame.stack_guard_end = bounds.guard_end;
        self.ctx.stack_limit = bounds.host_limit;
    }

    /// Configures stack-guard bounds and host-headroom limit on this instance (used by fiber runner).
    pub(crate) fn set_stack_bounds(&mut self, bounds: StackBounds) {
        self.apply_stack_bounds(bounds);
        self.on_external_fiber = true;
    }

    /// Installs a fuel-slice preemption hook and opaque user data pointer (used by scheduler).
    pub(crate) fn set_fuel_yield_hook(
        &mut self,
        hook: Option<unsafe extern "C" fn(*mut VmCtx)>,
        user_data: *mut u8,
    ) {
        self.ctx.fuel_yield_hook = hook;
        self.ctx.yield_user_data = user_data;
    }

    /// Returns a raw pointer to this instance's [`TrapFrame`].
    pub(crate) fn trap_frame_ptr(&mut self) -> *mut TrapFrame {
        &raw mut *self.trap_frame
    }

    /// Returns remaining total fuel (current slice + banked budget).
    pub fn fuel_remaining(&self) -> u64 {
        if self.ctx.fuel_budget == u64::MAX {
            u64::MAX
        } else {
            self.ctx.fuel_budget.saturating_add(self.ctx.fuel_remaining)
        }
    }

    /// Reads linear memory `idx` bytes.
    pub fn memory(&self, idx: usize) -> Option<&[u8]> {
        self.memories.get(idx).map(LinearMemory::as_slice)
    }

    /// Mutably accesses linear memory `idx` bytes.
    pub fn memory_mut(&mut self, idx: usize) -> Option<&mut [u8]> {
        self.memories.get_mut(idx).map(LinearMemory::as_mut_slice)
    }

    /// Reads a global variable by export name in O(1) time (dynamic) or binary search (static).
    pub fn get_global(&self, export_name: &str) -> Result<Val, LinkError> {
        let idx = match self.compiled.export(export_name) {
            Some((ExportKind::Global, idx)) => idx as usize,
            _ => return Err(LinkError::ExportNotFound(export_name.to_owned())),
        };
        let ty = self.compiled.global_val_type(idx);
        Ok(Val::from_raw(ty, self.globals[idx]))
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
        match self.compiled.export(export_name) {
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
        let total_funcs = self.compiled.func_ptrs().len();
        let (params, results) = self
            .compiled
            .func_type_slices(func_idx)
            .ok_or(LinkError::InvalidFuncIndex(func_idx))?;
        if args.len() != params.len() {
            return Err(LinkError::ArgumentMismatch {
                expected: params.len(),
                found: args.len(),
            });
        }
        for (i, (&arg, &expected)) in args.iter().zip(params.iter()).enumerate() {
            validate_host_val(i, arg, expected, total_funcs)?;
        }
        Ok(results.len())
    }

    /// Internal unchecked function invocation (caller has verified `func_idx`, `args`, and `results`).
    pub(crate) fn exec_func_idx_unchecked(
        &mut self,
        func_idx: u32,
        args: &[Val],
        results: &mut [Val],
    ) -> Result<(), Trap> {
        ensure_thread_alt_stack().map_err(|e| Trap::HostError(e.to_string()))?;
        if !self.on_external_fiber && self.owned_stack.is_none() {
            let stack =
                FiberStack::new(self.stack_bytes).map_err(|e| Trap::HostError(e.to_string()))?;
            self.apply_stack_bounds(stack.bounds());
            self.owned_stack = Some(stack);
        }
        self.last_host_error = None;
        self.pending_trap = None;
        self.trap_frame.has_trapped_fuel = 0;
        self.trap_frame.trapped_fuel = 0;
        for (i, v) in args.iter().enumerate() {
            self.call_args[i] = v.to_raw();
        }
        let func_ptr = self.compiled.func_ptrs()[func_idx as usize];
        let mem0_base = self
            .memory_views
            .first()
            .map_or(ptr::null_mut(), |m| m.base);
        let initial_fuel = self.ctx.fuel_remaining;

        // Refresh all cached `VmCtx` / `TrapFrame` raw pointers AFTER all `self`
        // mutations so provenance is fresh under Stacked/Tree Borrows.
        self.sync_ctx_pointers();

        let code = if self.on_external_fiber {
            let trap_frame_ptr = self.ctx.trap_frame;
            let vmctx_ptr = (&raw mut *self.ctx).cast::<u8>();
            let _trap_guard = TrapFrameGuard::activate(trap_frame_ptr);
            // SAFETY: Already executing on the kernel's guarded `FiberStack`.
            unsafe {
                (enter_jit_fn())(trap_frame_ptr, vmctx_ptr, func_ptr, mem0_base, initial_fuel)
            }
        } else {
            let mut call_state = DirectCallArgs {
                caller_rsp: 0,
                trap_frame: self.ctx.trap_frame,
                vmctx: (&raw mut *self.ctx).cast::<u8>(),
                func_ptr,
                mem0_base,
                initial_fuel,
                code: 0,
            };
            let stack = self.owned_stack.as_mut().expect("allocated above");
            let fiber_rsp =
                stack.init_frame(direct_call_fiber_entry, (&raw mut call_state).cast::<u8>());
            // Refresh `ctx.instance` and `vmctx` after `self.owned_stack` borrow ends.
            self.ctx.instance = &raw mut *self;
            let trap_frame_ptr = self.ctx.trap_frame;
            call_state.trap_frame = trap_frame_ptr;
            call_state.vmctx = (&raw mut *self.ctx).cast::<u8>();

            {
                let _trap_guard = TrapFrameGuard::activate(trap_frame_ptr);
                // SAFETY: Switches onto `self.owned_stack` for the duration of the guest call
                // and returns cleanly to `call_state.caller_rsp` after normal exit or trap.
                unsafe { fiber_switch(&raw mut call_state.caller_rsp, fiber_rsp) };
            }
            call_state.code
        };

        if code != 0 {
            if self.trap_frame.has_trapped_fuel != 0 {
                self.ctx.fuel_remaining = self.trap_frame.trapped_fuel;
                self.trap_frame.has_trapped_fuel = 0;
            }
            let err = self.last_host_error.take();
            return Err(TrapCode::from_u64(code).into_trap(err));
        }

        let (_, result_tys) = self
            .compiled
            .func_type_slices(func_idx)
            .expect("validated func_idx");
        for ((slot, &ty), &raw) in results
            .iter_mut()
            .zip(result_tys.iter())
            .zip(self.call_rets.iter())
        {
            *slot = Val::from_raw(ty, raw);
        }
        Ok(())
    }
}

fn alloc_memories(
    mem_types: &[MemType],
    config: InstanceConfig,
) -> Result<(Vec<LinearMemory>, Vec<MemoryView>, u32), LinkError> {
    if mem_types.len() > config.max_memories {
        return Err(LinkError::Memory(MemoryError::LimitExceeded));
    }
    let mut memories = Vec::with_capacity(mem_types.len());
    let mut memory_views = Vec::with_capacity(mem_types.len());
    let mut total_memory_pages: u32 = 0;
    for mt in mem_types {
        let new_total = total_memory_pages
            .checked_add(mt.limits.min)
            .ok_or(LinkError::Memory(MemoryError::LimitExceeded))?;
        if new_total > config.max_memory_pages {
            return Err(LinkError::Memory(MemoryError::LimitExceeded));
        }
        let mem = LinearMemory::new(mt.limits.min, mt.limits.max, config.max_memory_pages)
            .map_err(LinkError::Memory)?;
        total_memory_pages = new_total;
        memory_views.push(MemoryView {
            base: mem.base_ptr(),
            byte_len: mem.byte_len(),
        });
        memories.push(mem);
    }
    Ok((memories, memory_views, total_memory_pages))
}

fn alloc_tables(
    tables_spec: &[(TableType, RawVal)],
    config: InstanceConfig,
) -> Result<(Vec<Table>, u32), LinkError> {
    let mut tables = Vec::with_capacity(tables_spec.len());
    let mut total_table_elements: u32 = 0;
    for &(tt, init_val) in tables_spec {
        let new_total = total_table_elements
            .checked_add(tt.limits.min)
            .ok_or(LinkError::Memory(MemoryError::LimitExceeded))?;
        if new_total > config.max_table_elements {
            return Err(LinkError::Memory(MemoryError::LimitExceeded));
        }
        let len = tt.limits.min as usize;
        let mut elems = Vec::new();
        elems
            .try_reserve_exact(len)
            .map_err(|_| LinkError::Memory(MemoryError::LimitExceeded))?;
        elems.resize(len, init_val);
        total_table_elements = new_total;
        tables.push(Table {
            max: tt.limits.max,
            elems,
        });
    }
    Ok((tables, total_table_elements))
}

fn apply_active_elem(tab: &mut Table, off: usize, values: &[RawVal]) -> Result<(), LinkError> {
    let end = off
        .checked_add(values.len())
        .ok_or(LinkError::Trap(Trap::UndefinedElement))?;
    if end > tab.elems.len() {
        return Err(LinkError::Trap(Trap::UndefinedElement));
    }
    tab.elems[off..end].copy_from_slice(values);
    Ok(())
}

fn apply_active_data(mem: &mut LinearMemory, off: usize, data: &[u8]) -> Result<(), LinkError> {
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

/// Validates a host-supplied [`Val`] against `expected` type and instance bounds.
fn validate_host_val(
    index: usize,
    val: Val,
    expected: ValType,
    total_funcs: usize,
) -> Result<(), LinkError> {
    if val.val_type() != expected {
        return Err(LinkError::ArgumentTypeMismatch {
            index,
            expected,
            found: val.val_type(),
        });
    }
    match val {
        Val::FuncRef(Some(func_idx)) if (func_idx as usize) >= total_funcs => {
            Err(LinkError::InvalidFuncRef {
                index,
                func_idx,
                total_funcs,
            })
        }
        Val::ExternRef(Some(raw)) if raw == NULL_REF => Err(LinkError::InvalidExternRef { index }),
        _ => Ok(()),
    }
}

/// Evaluates a validated constant initializer expression into a raw 64-bit slot.
pub(crate) fn eval_const_expr(instrs: &[Instr], globals: &[RawVal]) -> RawVal {
    let mut stack: Vec<u64> = Vec::new();
    for instr in instrs {
        match *instr {
            Instr::I32Const(v) => stack.push(u64::from(v as u32)),
            Instr::I64Const(v) => stack.push(v as u64),
            Instr::F32Const(v) => stack.push(u64::from(v.to_bits())),
            Instr::F64Const(v) => stack.push(v.to_bits()),
            Instr::RefNull(_) => stack.push(RawVal::NULL_REF.as_u64()),
            Instr::RefFunc(idx) => stack.push(u64::from(idx)),
            Instr::GlobalGet(idx) => stack.push(globals[idx as usize].as_u64()),
            Instr::I32Add => {
                let b = stack.pop().unwrap() as u32;
                let a = stack.pop().unwrap() as u32;
                stack.push(u64::from(a.wrapping_add(b)));
            }
            Instr::I32Sub => {
                let b = stack.pop().unwrap() as u32;
                let a = stack.pop().unwrap() as u32;
                stack.push(u64::from(a.wrapping_sub(b)));
            }
            Instr::I32Mul => {
                let b = stack.pop().unwrap() as u32;
                let a = stack.pop().unwrap() as u32;
                stack.push(u64::from(a.wrapping_mul(b)));
            }
            Instr::I64Add => {
                let b = stack.pop().unwrap();
                let a = stack.pop().unwrap();
                stack.push(a.wrapping_add(b));
            }
            Instr::I64Sub => {
                let b = stack.pop().unwrap();
                let a = stack.pop().unwrap();
                stack.push(a.wrapping_sub(b));
            }
            Instr::I64Mul => {
                let b = stack.pop().unwrap();
                let a = stack.pop().unwrap();
                stack.push(a.wrapping_mul(b));
            }
            Instr::End => break,
            _ => unreachable!("validated const expr"),
        }
    }
    RawVal(stack.pop().unwrap_or(0))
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
    // SAFETY: `ctx.trap_frame` points to the active thread's `TrapFrame`.
    unsafe { raise_trap((*ctx).trap_frame, code) }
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

/// Refills `ctx.fuel_remaining` from `ctx.fuel_budget`, invoking the scheduler
/// preemption hook between slices. Returns `Err(TrapCode::Cancelled)` if the
/// hosting kernel cancelled the domain, or `Err(TrapCode::OutOfFuel)` when
/// exhausted.
unsafe fn refill_fuel_slice(ctx: *mut VmCtx) -> Result<u64, TrapCode> {
    let c = unsafe { VmCtx::as_mut(ctx) };
    c.fuel_remaining = 0;
    if c.is_cancelled() {
        return Err(TrapCode::Cancelled);
    }
    if c.fuel_budget == 0 {
        return Err(TrapCode::OutOfFuel);
    }
    if let Some(hook) = c.fuel_yield_hook {
        // Yield back to the per-core SMP scheduler so sibling domains run fairly.
        unsafe { hook(ctx) };
    }
    // Re-acquire reference after potential fiber switch across worker threads.
    let c = unsafe { VmCtx::as_mut(ctx) };
    if c.is_cancelled() {
        c.fuel_remaining = 0;
        return Err(TrapCode::Cancelled);
    }
    if c.fuel_budget == 0 {
        c.fuel_remaining = 0;
        return Err(TrapCode::OutOfFuel);
    }
    let slice = c.fuel_slice.clamp(1, i64::MAX as u64);
    let grant = if c.fuel_budget == u64::MAX {
        slice
    } else {
        let g = c.fuel_budget.min(slice);
        c.fuel_budget -= g;
        g
    };
    c.fuel_remaining = grant;
    Ok(grant)
}

/// Consumes `units` of fuel across one or more preemption slices.
unsafe fn consume_fuel_units(ctx: *mut VmCtx, mut units: u64) -> Result<(), TrapCode> {
    while units > 0 {
        let avail = unsafe { (*ctx).fuel_remaining };
        if avail == 0 {
            unsafe { refill_fuel_slice(ctx)? };
            continue;
        }
        let take = units.min(avail);
        unsafe { (*ctx).fuel_remaining -= take };
        units -= take;
    }
    Ok(())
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
            (*ctx).fuel_remaining = after;
            Ok(after)
        })
    }
}

/// Dispatches an imported host function call with zero heap allocations and
/// zero `Arc` clones on the common (`<= 8` args / `<= 8` results) path.
///
/// Arguments are already placed in `ctx.call_args[0..num_params]`.
/// Writes results to `ctx.call_rets[0..num_results]` and returns `call_rets[0]`.
pub(crate) unsafe extern "C" fn rt_call_host(ctx: *mut VmCtx, import_idx: u32) -> u64 {
    unsafe {
        run_or_trap(ctx, || {
            // Reborrow `VmCtx` directly from `ctx` (never via `inst.ctx`) so
            // `ctx`'s pointer provenance stays valid for `trap_now(ctx, code)`.
            let ctx_ref = VmCtx::as_mut(ctx);
            let inst = &mut *ctx_ref.instance;
            let total_funcs = inst.compiled.func_ptrs().len();
            inst.pending_trap = None;

            // Disjoint borrows: `entry` borrows `inst.host_funcs` immutably while
            // `HostCaller` borrows only `memories`, `ctx_ref`, and `pending_trap` mutably.
            let entry = &inst.host_funcs[import_idx as usize];
            let num_params = entry.params.len();
            let num_results = entry.results.len();

            let call_args_ptr = ctx_ref.call_args;
            let call_rets_ptr = ctx_ref.call_rets;

            let mut stack_args = [Val::I32(0); 8];
            let mut heap_args: Vec<Val> = Vec::new();
            let args: &[Val] = if num_params <= stack_args.len() {
                for (i, &ty) in entry.params.iter().enumerate() {
                    stack_args[i] = Val::from_raw(ty, *call_args_ptr.add(i));
                }
                &stack_args[..num_params]
            } else {
                heap_args.reserve_exact(num_params);
                for (i, &ty) in entry.params.iter().enumerate() {
                    heap_args.push(Val::from_raw(ty, *call_args_ptr.add(i)));
                }
                &heap_args
            };

            let mut stack_rets = [Val::I32(0); 8];
            let mut heap_rets: Vec<Val> = Vec::new();
            let rets: &mut [Val] = if num_results <= stack_rets.len() {
                for (i, &ty) in entry.results.iter().enumerate() {
                    stack_rets[i] = Val::default_for(ty);
                }
                &mut stack_rets[..num_results]
            } else {
                heap_rets.reserve_exact(num_results);
                for &ty in entry.results.iter() {
                    heap_rets.push(Val::default_for(ty));
                }
                &mut heap_rets
            };

            let call_outcome = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                let mut caller = HostCaller {
                    memories: &mut inst.memories,
                    ctx: ctx_ref,
                    pending_trap: &mut inst.pending_trap,
                };
                (entry.callback)(&mut caller, args, rets)
            }));

            if let Some(code) = inst.pending_trap.take() {
                return Err(code);
            }
            match call_outcome {
                Ok(Ok(())) => {
                    for (i, (&val, &expected)) in rets.iter().zip(entry.results.iter()).enumerate()
                    {
                        if let Err(err) = validate_host_val(i, val, expected, total_funcs) {
                            inst.last_host_error =
                                Some(format!("host import invalid return: {err}"));
                            return Err(TrapCode::HostError);
                        }
                    }
                    for (i, &v) in rets.iter().enumerate() {
                        *call_rets_ptr.add(i) = v.to_raw();
                    }
                    Ok(rets.first().map_or(0, |v| v.to_raw().as_u64()))
                }
                Ok(Err(err)) => {
                    inst.last_host_error = Some(err.into_string());
                    Err(TrapCode::HostError)
                }
                Err(payload) => {
                    let msg = if let Some(s) = payload.downcast_ref::<&str>() {
                        format!("host import panicked: {s}")
                    } else if let Some(s) = payload.downcast_ref::<String>() {
                        format!("host import panicked: {s}")
                    } else {
                        "host import panicked".to_owned()
                    };
                    inst.last_host_error = Some(msg);
                    Err(TrapCode::HostError)
                }
            }
        })
    }
}

/// Resolves an indirect call target and verifies its canonical function signature.
pub(crate) unsafe extern "C" fn rt_resolve_indirect(
    ctx: *mut VmCtx,
    table_idx: u32,
    elem_idx: u32,
    expected_canon_type: u32,
) -> *const u8 {
    unsafe {
        run_or_trap(ctx, || {
            let inst = VmCtx::instance(ctx);
            let tab = &inst.tables[table_idx as usize];
            match tab.elems.get(elem_idx as usize).copied() {
                None => Err(TrapCode::UndefinedElement),
                Some(raw) if raw.is_null_ref() => Err(TrapCode::UninitializedElement),
                Some(func_idx) => {
                    let fi = func_idx.as_u64() as usize;
                    match (
                        inst.compiled.func_canon_types().get(fi).copied(),
                        inst.compiled.func_ptrs().get(fi).copied(),
                    ) {
                        (Some(got_canon), Some(ptr)) => {
                            if got_canon != expected_canon_type {
                                Err(TrapCode::IndirectCallTypeMismatch)
                            } else {
                                Ok(ptr)
                            }
                        }
                        _ => Err(TrapCode::UndefinedElement),
                    }
                }
            }
        })
    }
}

// ---------------------------------------------------------------------------
// Memory helpers
// ---------------------------------------------------------------------------

pub(crate) unsafe extern "C" fn rt_memory_size(ctx: *mut VmCtx, mem_idx: u32) -> u32 {
    let inst = unsafe { VmCtx::instance(ctx) };
    inst.memories[mem_idx as usize].pages()
}

pub(crate) unsafe extern "C" fn rt_memory_grow(ctx: *mut VmCtx, mem_idx: u32, delta: u32) -> i32 {
    let ctx_ref = unsafe { VmCtx::as_mut(ctx) };
    let inst = unsafe { &mut *ctx_ref.instance };
    let idx = mem_idx as usize;
    let Some(new_total) = inst.total_memory_pages.checked_add(delta) else {
        return -1;
    };
    if new_total > inst.max_memory_pages {
        return -1;
    }
    match inst.memories[idx].grow(delta) {
        Some(old) => {
            inst.total_memory_pages = new_total;
            // Update `MemoryView::byte_len` through `ctx_ref.memories` so JIT's
            // cached pointer provenance is never invalidated by retagging the Vec.
            let new_len = inst.memories[idx].byte_len();
            unsafe { (*ctx_ref.memories.add(idx)).byte_len = new_len };
            old as i32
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
    let mut avail = unsafe { (*ctx).fuel_remaining };
    if avail == 0 {
        avail = unsafe { refill_fuel_slice(ctx)? };
    }
    let rem_units = rem_items.div_ceil(items_per_unit) as u64;
    let take_units = rem_units.min(avail);
    unsafe { (*ctx).fuel_remaining -= take_units };
    let chunk = (take_units as usize)
        .saturating_mul(items_per_unit)
        .min(rem_items);
    Ok(chunk)
}

pub(crate) unsafe extern "C" fn rt_memory_copy(
    ctx: *mut VmCtx,
    dst_mem: u32,
    src_mem: u32,
    dst_off: u32,
    src_off: u32,
    len: u32,
) {
    unsafe {
        run_or_trap(ctx, || {
            let d_start = dst_off as usize;
            let s_start = src_off as usize;
            let count = len as usize;
            let d_idx = dst_mem as usize;
            let s_idx = src_mem as usize;
            {
                let inst = VmCtx::instance(ctx);
                let d_len = inst.memories[d_idx].byte_len();
                let s_len = inst.memories[s_idx].byte_len();
                let ok = matches!(
                    (d_start.checked_add(count), s_start.checked_add(count)),
                    (Some(de), Some(se)) if de <= d_len && se <= s_len
                );
                if !ok {
                    return Err(TrapCode::MemoryOutOfBounds);
                }
            }
            if count == 0 {
                return Ok(());
            }
            if d_idx == s_idx && d_start > s_start {
                let mut rem = count;
                while rem > 0 {
                    let chunk = take_bulk_chunk(ctx, rem, FUEL_BYTES_PER_UNIT)?;
                    let off = rem - chunk;
                    let inst = VmCtx::instance_mut(ctx);
                    if !inst.memories[d_idx].copy_within_bytes(s_start + off, d_start + off, chunk)
                    {
                        return Err(TrapCode::MemoryOutOfBounds);
                    }
                    rem = off;
                }
            } else {
                let mut done = 0usize;
                while done < count {
                    let chunk = take_bulk_chunk(ctx, count - done, FUEL_BYTES_PER_UNIT)?;
                    let inst = VmCtx::instance_mut(ctx);
                    let ok = if d_idx == s_idx {
                        inst.memories[d_idx].copy_within_bytes(
                            s_start + done,
                            d_start + done,
                            chunk,
                        )
                    } else if d_idx < s_idx {
                        let (left, right) = inst.memories.split_at_mut(s_idx);
                        left[d_idx].copy_from_memory(
                            &right[0],
                            s_start + done,
                            d_start + done,
                            chunk,
                        )
                    } else {
                        let (left, right) = inst.memories.split_at_mut(d_idx);
                        right[0].copy_from_memory(
                            &left[s_idx],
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
    dst_off: u32,
    val: u32,
    len: u32,
) {
    unsafe {
        run_or_trap(ctx, || {
            let start = dst_off as usize;
            let count = len as usize;
            {
                let inst = VmCtx::instance(ctx);
                let mem_len = inst.memories[mem_idx as usize].byte_len();
                if !matches!(start.checked_add(count), Some(end) if end <= mem_len) {
                    return Err(TrapCode::MemoryOutOfBounds);
                }
            }
            let mut done = 0usize;
            while done < count {
                let chunk = take_bulk_chunk(ctx, count - done, FUEL_BYTES_PER_UNIT)?;
                let inst = VmCtx::instance_mut(ctx);
                let mem = &mut inst.memories[mem_idx as usize];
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
    dst_off: u32,
    src_off: u32,
    len: u32,
) {
    unsafe {
        run_or_trap(ctx, || {
            let d_start = dst_off as usize;
            let s_start = src_off as usize;
            let count = len as usize;
            {
                let inst = VmCtx::instance(ctx);
                let seg_len = inst.data_segments[data_idx as usize]
                    .as_deref()
                    .map_or(0, <[u8]>::len);
                let mem_len = inst.memories[mem_idx as usize].byte_len();
                let ok = matches!(
                    (d_start.checked_add(count), s_start.checked_add(count)),
                    (Some(de), Some(se)) if de <= mem_len && se <= seg_len
                );
                if !ok {
                    return Err(TrapCode::MemoryOutOfBounds);
                }
            }
            let mut done = 0usize;
            while done < count {
                let chunk = take_bulk_chunk(ctx, count - done, FUEL_BYTES_PER_UNIT)?;
                let inst = VmCtx::instance_mut(ctx);
                let seg: &[u8] = inst.data_segments[data_idx as usize]
                    .as_deref()
                    .unwrap_or(&[]);
                let mem = &mut inst.memories[mem_idx as usize];
                mem.as_mut_slice()[d_start + done..d_start + done + chunk]
                    .copy_from_slice(&seg[s_start + done..s_start + done + chunk]);
                done += chunk;
            }
            Ok(())
        });
    }
}

pub(crate) unsafe extern "C" fn rt_data_drop(ctx: *mut VmCtx, data_idx: u32) {
    let inst = unsafe { VmCtx::instance_mut(ctx) };
    inst.data_segments[data_idx as usize] = None;
}

// ---------------------------------------------------------------------------
// Table helpers
// ---------------------------------------------------------------------------

pub(crate) unsafe extern "C" fn rt_table_get(ctx: *mut VmCtx, table_idx: u32, idx: u32) -> u64 {
    unsafe {
        run_or_trap(ctx, || {
            let inst = VmCtx::instance(ctx);
            inst.tables[table_idx as usize]
                .elems
                .get(idx as usize)
                .map(|v| v.as_u64())
                .ok_or(TrapCode::UndefinedElement)
        })
    }
}

pub(crate) unsafe extern "C" fn rt_table_set(ctx: *mut VmCtx, table_idx: u32, idx: u32, val: u64) {
    unsafe {
        run_or_trap(ctx, || {
            let inst = VmCtx::instance_mut(ctx);
            match inst.tables[table_idx as usize].elems.get_mut(idx as usize) {
                Some(slot) => {
                    *slot = RawVal(val);
                    Ok(())
                }
                None => Err(TrapCode::UndefinedElement),
            }
        });
    }
}

pub(crate) unsafe extern "C" fn rt_table_size(ctx: *mut VmCtx, table_idx: u32) -> u32 {
    let inst = unsafe { VmCtx::instance(ctx) };
    inst.tables[table_idx as usize].elems.len() as u32
}

pub(crate) unsafe extern "C" fn rt_table_grow(
    ctx: *mut VmCtx,
    table_idx: u32,
    init_val: u64,
    delta: u32,
) -> i32 {
    unsafe {
        run_or_trap(ctx, || {
            let (old, new_len, new_total) = {
                let inst = VmCtx::instance(ctx);
                let tab = &inst.tables[table_idx as usize];
                let old = tab.elems.len() as u32;
                if delta == 0 {
                    return Ok(old as i32);
                }
                let Some(new_len) = old.checked_add(delta) else {
                    return Ok(-1);
                };
                if let Some(declared_max) = tab.max
                    && new_len > declared_max
                {
                    return Ok(-1);
                }
                let Some(new_total) = inst.total_table_elements.checked_add(delta) else {
                    return Ok(-1);
                };
                if new_total > inst.max_table_elements {
                    return Ok(-1);
                }
                (old, new_len, new_total)
            };
            let fuel_units = (delta as usize).div_ceil(FUEL_ELEMS_PER_UNIT) as u64;
            consume_fuel_units(ctx, fuel_units)?;
            let inst = VmCtx::instance_mut(ctx);
            let tab = &mut inst.tables[table_idx as usize];
            if tab.elems.try_reserve_exact(delta as usize).is_err() {
                return Ok(-1);
            }
            tab.elems.resize(new_len as usize, RawVal(init_val));
            inst.total_table_elements = new_total;
            Ok(old as i32)
        })
    }
}

pub(crate) unsafe extern "C" fn rt_table_fill(
    ctx: *mut VmCtx,
    table_idx: u32,
    dst: u32,
    val: u64,
    len: u32,
) {
    unsafe {
        run_or_trap(ctx, || {
            let start = dst as usize;
            let count = len as usize;
            {
                let inst = VmCtx::instance(ctx);
                let tab_len = inst.tables[table_idx as usize].elems.len();
                if !matches!(start.checked_add(count), Some(end) if end <= tab_len) {
                    return Err(TrapCode::UndefinedElement);
                }
            }
            let mut done = 0usize;
            while done < count {
                let chunk = take_bulk_chunk(ctx, count - done, FUEL_ELEMS_PER_UNIT)?;
                let inst = VmCtx::instance_mut(ctx);
                let tab = &mut inst.tables[table_idx as usize];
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
    dst: u32,
    src: u32,
    len: u32,
) {
    unsafe {
        run_or_trap(ctx, || {
            let d_start = dst as usize;
            let s_start = src as usize;
            let count = len as usize;
            let d_idx = dst_tab as usize;
            let s_idx = src_tab as usize;
            {
                let inst = VmCtx::instance(ctx);
                let d_len = inst.tables[d_idx].elems.len();
                let s_len = inst.tables[s_idx].elems.len();
                let ok = matches!(
                    (d_start.checked_add(count), s_start.checked_add(count)),
                    (Some(de), Some(se)) if de <= d_len && se <= s_len
                );
                if !ok {
                    return Err(TrapCode::UndefinedElement);
                }
            }
            if count == 0 {
                return Ok(());
            }
            if d_idx == s_idx && d_start > s_start {
                let mut rem = count;
                while rem > 0 {
                    let chunk = take_bulk_chunk(ctx, rem, FUEL_ELEMS_PER_UNIT)?;
                    let off = rem - chunk;
                    let inst = VmCtx::instance_mut(ctx);
                    inst.tables[d_idx]
                        .elems
                        .copy_within(s_start + off..s_start + rem, d_start + off);
                    rem = off;
                }
            } else {
                let mut done = 0usize;
                while done < count {
                    let chunk = take_bulk_chunk(ctx, count - done, FUEL_ELEMS_PER_UNIT)?;
                    let inst = VmCtx::instance_mut(ctx);
                    let ds = d_start + done;
                    let de = ds + chunk;
                    let ss = s_start + done;
                    let se = ss + chunk;
                    if d_idx == s_idx {
                        inst.tables[d_idx].elems.copy_within(ss..se, ds);
                    } else if d_idx < s_idx {
                        let (left, right) = inst.tables.split_at_mut(s_idx);
                        left[d_idx].elems[ds..de].copy_from_slice(&right[0].elems[ss..se]);
                    } else {
                        let (left, right) = inst.tables.split_at_mut(d_idx);
                        right[0].elems[ds..de].copy_from_slice(&left[s_idx].elems[ss..se]);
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
    dst: u32,
    src: u32,
    len: u32,
) {
    unsafe {
        run_or_trap(ctx, || {
            let d_start = dst as usize;
            let s_start = src as usize;
            let count = len as usize;
            {
                let inst = VmCtx::instance(ctx);
                let seg_len = inst.elem_segments[elem_idx as usize]
                    .as_deref()
                    .map_or(0, <[RawVal]>::len);
                let d_len = inst.tables[table_idx as usize].elems.len();
                let ok = matches!(
                    (d_start.checked_add(count), s_start.checked_add(count)),
                    (Some(de), Some(se)) if de <= d_len && se <= seg_len
                );
                if !ok {
                    return Err(TrapCode::UndefinedElement);
                }
            }
            let mut done = 0usize;
            while done < count {
                let chunk = take_bulk_chunk(ctx, count - done, FUEL_ELEMS_PER_UNIT)?;
                let inst = VmCtx::instance_mut(ctx);
                let seg: &[RawVal] = inst.elem_segments[elem_idx as usize]
                    .as_deref()
                    .unwrap_or(&[]);
                let tab = &mut inst.tables[table_idx as usize];
                tab.elems[d_start + done..d_start + done + chunk]
                    .copy_from_slice(&seg[s_start + done..s_start + done + chunk]);
                done += chunk;
            }
            Ok(())
        });
    }
}

pub(crate) unsafe extern "C" fn rt_elem_drop(ctx: *mut VmCtx, elem_idx: u32) {
    let inst = unsafe { VmCtx::instance_mut(ctx) };
    inst.elem_segments[elem_idx as usize] = None;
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::binary::{Export, FuncBody, Import, Limits, Module, RefType, TableType};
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
        m.types.push(FuncType {
            params: vec![],
            results: vec![ValType::I32],
        }); // 0
        m.types.push(FuncType {
            params: vec![],
            results: vec![ValType::FuncRef],
        }); // 1
        m.types.push(FuncType {
            params: vec![],
            results: vec![ValType::ExternRef],
        }); // 2
        m.types.push(FuncType {
            params: vec![ValType::I32, ValType::I32],
            results: vec![ValType::I32],
        }); // 3
        m.types.push(FuncType {
            params: vec![ValType::I32],
            results: vec![ValType::I32],
        }); // 4
        m.types.push(FuncType {
            params: vec![ValType::FuncRef],
            results: vec![],
        }); // 5
        m.types.push(FuncType {
            params: vec![ValType::ExternRef],
            results: vec![ValType::ExternRef],
        }); // 6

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
                elem_type: RefType::FuncRef,
                limits: Limits { min: 1, max: None },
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
            vec![ValType::FuncRef],
            |_, _, rets| {
                rets[0] = Val::FuncRef(Some(9999));
                Ok(())
            },
        );
        imports.add_func(
            "host",
            "bad_ext",
            vec![],
            vec![ValType::ExternRef],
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
        m.types.push(FuncType {
            params: vec![ValType::I32],
            results: vec![ValType::I32],
        });
        m.memories.push(MemType {
            limits: Limits {
                min: 2,
                max: Some(10),
            },
        });
        m.memories.push(MemType {
            limits: Limits {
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
                elem_type: RefType::FuncRef,
                limits: Limits {
                    min: u32::MAX,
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
        tm.types.push(FuncType {
            params: vec![ValType::I32],
            results: vec![ValType::I32],
        }); // 0: grow0(delta) -> old
        tm.types.push(FuncType {
            params: vec![ValType::I32, ValType::I32, ValType::I32],
            results: vec![],
        }); // 1: copy0(dst, src, len)
        tm.types.push(FuncType {
            params: vec![ValType::I32, ValType::ExternRef],
            results: vec![],
        }); // 2: set0(idx, val)
        tm.types.push(FuncType {
            params: vec![ValType::I32],
            results: vec![ValType::ExternRef],
        }); // 3: get0(idx) -> val
        tm.tables.push(
            TableType {
                elem_type: RefType::ExternRef,
                limits: Limits { min: 4, max: None },
            }
            .into(),
        );
        tm.tables.push(
            TableType {
                elem_type: RefType::ExternRef,
                limits: Limits { min: 4, max: None },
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
                    Instr::RefNull(RefType::ExternRef),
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
        rec.types.push(FuncType {
            params: vec![],
            results: vec![ValType::I32],
        });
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
            m.types.push(FuncType {
                params: vec![],
                results: vec![],
            });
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
        huge.types.push(FuncType {
            params: vec![],
            results: vec![],
        });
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
        simple.types.push(FuncType {
            params: vec![],
            results: vec![ValType::I32],
        });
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
        loop_mod.types.push(FuncType {
            params: vec![],
            results: vec![],
        });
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
        trap_mod.types.push(FuncType {
            params: vec![ValType::I32],
            results: vec![],
        });
        trap_mod.memories.push(MemType {
            limits: Limits {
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
        bulk.types.push(FuncType {
            params: vec![ValType::I32, ValType::I32, ValType::I32],
            results: vec![],
        });
        bulk.memories.push(MemType {
            limits: Limits {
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
            bulk_c,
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
    }

    #[test]
    fn table_initializer_expression_fills_and_calls_indirect() {
        // Module: func 0 returns 77; table 0 has 5 slots initialized with `(ref.func 0)`;
        // export `call_slot(idx)` runs `call_indirect (type 0) idx`.
        let mut m = Module::default();
        m.types.push(FuncType {
            params: vec![],
            results: vec![ValType::I32],
        }); // 0: () -> i32
        m.types.push(FuncType {
            params: vec![ValType::I32],
            results: vec![ValType::I32],
        }); // 1: (i32) -> i32
        m.functions.extend([0, 1]);
        m.tables.push(crate::binary::TableDef {
            ty: TableType {
                elem_type: RefType::FuncRef,
                limits: Limits {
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
                val_type: ValType::FuncRef,
                mutable: false,
            },
            init: vec![Instr::RefNull(RefType::FuncRef), Instr::End],
        });
        bad.tables.push(crate::binary::TableDef {
            ty: TableType {
                elem_type: RefType::FuncRef,
                limits: Limits { min: 1, max: None },
            },
            init: Some(vec![Instr::GlobalGet(0), Instr::End]),
        });
        assert!(crate::validate::validate_module(bad).is_err());
    }
}
