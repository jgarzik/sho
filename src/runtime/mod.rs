//! WebAssembly runtime state (`Store`, `VmCtx`, `Instance`, host imports, and helpers).
//!
//! Each [`Store`] owns isolated linear memories, globals, tables, WasmGC heap,
//! and passive data/element segments for its [`InstanceId`]s while sharing
//! immutable compiled machine code via `Arc<CompiledModule>`.

use std::borrow::Cow;
use std::collections::{HashMap, VecDeque};
use std::fmt;
use std::ptr;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Instant;

use crate::binary::{
    DEFAULT_MAX_MEMORIES, DataMode, ElemItems, ElemMode, ExportKind, FuncType, GcInstr, GlobalType,
    HeapType, ImportDesc, Instr, Limits, MAX_MEM32_PAGES, MAX_MEM64_PAGES, MemType, PackedType,
    RefType, SimdInstr, TableType, ValType,
};
use crate::compile::{CompileConfig, CompiledBacking, CompiledModule, debug_tierup};
use crate::cranelift::{OsrEntry, compile_osr_entry, submit_bg_compile};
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

mod abi;
mod gc_helpers;
mod helpers;
mod host;
mod instantiate;
mod store;
#[cfg(test)]
mod tests;
mod val;

/// Minimum `Store::call_args` slot floor guaranteed for `enter_jit` and `clif_to_t1_tramp`.
pub(crate) const MIN_CALL_ARGS_SLOTS: usize = 6;
/// Minimum `Store::call_rets` slot floor guaranteed for `enter_jit` and bridges.
pub(crate) const MIN_CALL_RETS_SLOTS: usize = 4;

pub use self::abi::Table;
use self::abi::*;
pub(crate) use self::abi::{
    FuncTableEntry, IndirectDispatchEntry, MemoryView, ResolvedFunc, RuntimeHelpers, StoreRuntime,
    TableView, VmCtx,
};
#[cfg(test)]
use self::gc_helpers::{HT_IMM_ABSTRACT_BIT, decode_heap_type_imm};
pub(crate) use self::gc_helpers::{
    encode_heap_type_imm, rt_gc_array_copy, rt_gc_array_fill, rt_gc_array_get, rt_gc_array_get_s,
    rt_gc_array_get_u, rt_gc_array_init_data, rt_gc_array_init_elem, rt_gc_array_len,
    rt_gc_array_new, rt_gc_array_new_data, rt_gc_array_new_default, rt_gc_array_new_elem,
    rt_gc_array_new_fixed, rt_gc_array_set, rt_gc_ref_test, rt_gc_struct_get, rt_gc_struct_get_s,
    rt_gc_struct_get_u, rt_gc_struct_new, rt_gc_struct_new_default, rt_gc_struct_set,
    rt_resolve_call_ref,
};
use self::helpers::*;
#[cfg(test)]
pub(crate) use self::helpers::{rt_call_host, rt_fuel_check, rt_memory_size, rt_trap};
pub(crate) use self::host::DynamicExportItem;
pub use self::host::HostCaller;
pub(crate) use self::instantiate::eval_const_expr_slot;
use self::instantiate::*;
use self::store::*;
pub(crate) use self::store::{FiberExecSnapshot, try_reserve_code_bytes};
pub use self::store::{Instance, Store};
use self::val::*;
pub use self::val::{
    ExnRef, ExternVal, FUEL_BYTES_PER_UNIT, FUEL_ELEMS_PER_UNIT, FuncHandle, GlobalHandle,
    GuestMemoryError, HostCallback, HostError, Imports, InstanceConfig, InstanceId, LinkError,
    MemoryHandle, NULL_REF, RawVal, TableHandle, TagHandle, Val, ValSlot,
};
