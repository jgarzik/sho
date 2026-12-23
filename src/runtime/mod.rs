//! WebAssembly runtime state (`Store`, `VmCtx`, `Instance`, host imports, and helpers).
//!
//! Each [`Store`] owns isolated linear memories, globals, tables, WasmGC heap,
//! and passive data/element segments for its [`InstanceId`]s while sharing
//! immutable compiled machine code via `Arc<CompiledModule>`.

mod abi;
mod gc_helpers;
mod helpers;
mod host;
mod instantiate;
mod store;
#[cfg(test)]
mod tests;
mod tier;
mod val;

/// Minimum `Store::call_args` slot floor guaranteed for `enter_jit` and `clif_to_t1_tramp`.
pub(crate) const MIN_CALL_ARGS_SLOTS: usize = 6;
/// Minimum `Store::call_rets` slot floor guaranteed for `enter_jit` and bridges.
pub(crate) const MIN_CALL_RETS_SLOTS: usize = 4;

pub use self::abi::Table;
pub(crate) use self::abi::{
    EPOCH_CANCELLED, EPOCH_YIELD, FuncTableEntry, IndirectDispatchEntry, MemoryView, ResolvedFunc,
    RuntimeHelpers, StoreRuntime, TableView, VmCtx,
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
#[cfg(test)]
pub(crate) use self::helpers::{rt_call_host, rt_fuel_check, rt_memory_size, rt_trap};
pub(crate) use self::host::DynamicExportItem;
pub use self::host::HostCaller;
pub(crate) use self::instantiate::eval_const_expr_slot;
pub(crate) use self::store::FiberExecSnapshot;
pub use self::store::{Instance, Store};
pub(crate) use self::tier::{TierAsyncOutcome, TierStats, TierSyncOutcome, mapped_code_bytes};
pub use self::val::{
    ExnRef, ExternVal, FUEL_BYTES_PER_UNIT, FUEL_ELEMS_PER_UNIT, FuncHandle, GlobalHandle,
    GuestMemoryError, HostCallback, HostError, Imports, InstanceConfig, InstanceId, LinkError,
    MemoryHandle, NULL_REF, RawVal, TableHandle, TagHandle, Val, ValSlot,
};
