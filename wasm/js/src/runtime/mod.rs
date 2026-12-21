//! Core ECMAScript runtime: realm intrinsics, tracing GC root management,
//! prototype/descriptor property semantics, coercions, operators, and calls.

mod async_driver;
mod call;
mod classes;
mod ic;
mod ops;
mod promise;
mod property;
#[cfg(test)]
mod tests;

pub use ic::{
    CompiledFuncMeta, CompiledScript, FastIc, FastIcEntry, LazyFuncCompiled, LazyFuncEntry,
    ModuleExportTarget, ModuleRecord, ModuleStatus, PROP_IC_EMPTY_SHAPE, PROP_IC_NO_HOLDER,
    PROP_IC_NO_PROTO, PropIc, PropIcEntry, TemplateSiteEntry,
};

use std::collections::VecDeque;

use crate::builtins;
use crate::ext::{
    HostClassId, HostClassOps, HostFnCallback, HostFnId, HostObjectData, HostPropResult,
    HostRuntimeHooks, HostTracer,
};
use crate::fxhash::{FxHashMap as HashMap, FxHashSet as HashSet};
use crate::gc::{
    Heap, JsEnv, JsFunction, JsObject, NativeFn, ObjectKind, PromiseReaction, PropertyAttrs,
    ShadowStack, ShapeTable, WeakKey,
};
use crate::host::host_module_unload;
use crate::intern::{
    FIRST_USER_SYMBOL_ID, Interner, SYM_CONFIGURABLE, SYM_CONSTRUCTOR, SYM_ENUMERABLE, SYM_LENGTH,
    SYM_MESSAGE, SYM_NAME, SYM_PROTOTYPE, SYM_VALUE, SYM_WRITABLE, WELL_KNOWN_SYMBOLS,
};
use crate::value::{GcRef, GcRoot, JsResult, JsThrow, JsValue, ShapeId, SymId};

pub const MAX_CALL_DEPTH: u32 = 128;
pub(super) const MAX_MICROTASKS_PER_TURN: usize = 100_000;
pub const MAX_ITER_ELEMS: usize = 1_000_000;

/// Outcome of stepping an ES6 Generator without allocating `{ value, done }`.
pub(crate) enum GenStepOutcome {
    Yielded(JsValue),
    Done(JsValue),
    /// Raw inner iterator result object delegated via `yield*`.
    RawResult(JsValue),
}

/// Callback invoked by indirect `eval(...)` and `Function(...)` to compile and
/// execute JavaScript source dynamically via `sho.ring_enter`.
pub type EvalCompilerFn = fn(&mut Runtime, &str, bool) -> JsResult<JsValue>;

/// Callback invoked by direct `eval(...)` with the caller's live lexical `JsEnv`,
/// strict-mode flag, and `this` binding.
pub type DirectEvalCompilerFn =
    fn(&mut Runtime, &str, Option<GcRef>, bool, JsValue) -> JsResult<JsValue>;

/// Callback invoked on first invocation of a lazily pre-parsed function to
/// parse, compile, instantiate, and register it on demand.
pub type DelazifyCompilerFn = fn(&mut Runtime, u32, u32) -> JsResult<LazyFuncCompiled>;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ToPrimitiveHint {
    Default,
    Number,
    String,
}

impl ToPrimitiveHint {
    #[inline]
    fn as_str(self) -> &'static str {
        match self {
            Self::Default => "default",
            Self::Number => "number",
            Self::String => "string",
        }
    }
}

/// Queued ECMA-262 Promise / `queueMicrotask` Job executed in FIFO order during microtask draining.
#[derive(Clone, Debug)]
pub enum Microtask {
    Reaction {
        reaction: PromiseReaction,
        argument: JsValue,
    },
    ThenableJob {
        promise: GcRef,
        thenable: JsValue,
        then_fn: JsValue,
    },
    Callback(JsValue),
    /// ES2021 `FinalizationRegistry` cleanup job for a registry with cleared target cells.
    FinalizationCleanup(GcRef),
}

/// Active timer scheduled by `setTimeout` / `setInterval` (GC-rooted).
#[derive(Clone, Debug)]
pub struct TimerEntry {
    pub id: u32,
    pub callback: JsValue,
    pub args: Vec<JsValue>,
    pub due_ms: i64,
    pub interval_ms: Option<i64>,
    pub refed: bool,
}

/// Active ES2024 `Atomics.waitAsync` waiter entry (GC-rooted).
#[derive(Clone, Debug)]
pub struct AsyncWaiter {
    pub buffer: GcRef,
    pub byte_offset: usize,
    pub resolve_fn: JsValue,
    pub timer_id: Option<u32>,
}

/// Pre-allocated intrinsic prototype references owned by a realm.
#[derive(Clone, Copy)]
pub struct Intrinsics {
    pub object_proto: GcRef,
    pub function_proto: GcRef,
    pub array_proto: GcRef,
    pub string_proto: GcRef,
    pub number_proto: GcRef,
    pub bigint_proto: GcRef,
    pub boolean_proto: GcRef,
    pub symbol_proto: GcRef,
    pub error_proto: GcRef,
    pub type_error_proto: GcRef,
    pub reference_error_proto: GcRef,
    pub syntax_error_proto: GcRef,
    pub range_error_proto: GcRef,
    pub uri_error_proto: GcRef,
    pub eval_error_proto: GcRef,
    pub aggregate_error_proto: GcRef,
    pub map_proto: GcRef,
    pub set_proto: GcRef,
    pub weak_map_proto: GcRef,
    pub weak_set_proto: GcRef,
    pub weak_ref_proto: GcRef,
    pub finalization_registry_proto: GcRef,
    pub date_proto: GcRef,
    pub array_buffer_proto: GcRef,
    pub shared_array_buffer_proto: GcRef,
    pub data_view_proto: GcRef,
    pub typed_array_proto: GcRef,
    pub typed_array_protos: [GcRef; 12],
    pub typed_array_ctors: [GcRef; 12],
    pub iterator_proto: GcRef,
    pub iterator_ctor: GcRef,
    pub iterator_helper_proto: GcRef,
    pub wrap_for_valid_iterator_proto: GcRef,
    pub array_iterator_proto: GcRef,
    pub string_iterator_proto: GcRef,
    pub map_iterator_proto: GcRef,
    pub set_iterator_proto: GcRef,
    pub generator_function_proto: GcRef,
    pub generator_proto: GcRef,
    pub async_function_proto: GcRef,
    pub async_iterator_proto: GcRef,
    pub async_from_sync_iterator_proto: GcRef,
    pub async_generator_function_proto: GcRef,
    pub async_generator_proto: GcRef,
    pub function_ctor: GcRef,
    pub promise_proto: GcRef,
    pub promise_ctor: GcRef,
    pub regexp_proto: GcRef,
    pub regexp_ctor: GcRef,
    pub regexp_string_iterator_proto: GcRef,
    pub array_proto_values: GcRef,
    pub eval_fn: GcRef,
    pub math_obj: GcRef,
    pub shadow_realm_proto: GcRef,
    pub wasm_compile_error_proto: GcRef,
    pub wasm_link_error_proto: GcRef,
    pub wasm_runtime_error_proto: GcRef,
    pub wasm_module_proto: GcRef,
    pub wasm_instance_proto: GcRef,
    pub wasm_memory_proto: GcRef,
    pub wasm_table_proto: GcRef,
    pub wasm_global_proto: GcRef,
    pub intl_locale_proto: GcRef,
    pub intl_collator_proto: GcRef,
    pub intl_number_format_proto: GcRef,
    pub intl_date_time_format_proto: GcRef,
    pub intl_plural_rules_proto: GcRef,
    pub intl_list_format_proto: GcRef,
    pub intl_relative_time_format_proto: GcRef,
    pub intl_segmenter_proto: GcRef,
    pub intl_segments_proto: GcRef,
    pub intl_segment_iterator_proto: GcRef,
    pub temporal_instant_proto: GcRef,
    pub temporal_duration_proto: GcRef,
    pub temporal_plain_date_proto: GcRef,
    pub temporal_plain_time_proto: GcRef,
    pub temporal_plain_date_time_proto: GcRef,
    pub temporal_plain_year_month_proto: GcRef,
    pub temporal_plain_month_day_proto: GcRef,
    pub temporal_zoned_date_time_proto: GcRef,
    /// Pre-built hidden-class shape `{ length, name }` for non-constructor closures.
    pub fn_len_name_shape: ShapeId,
    /// Pre-built hidden-class shape `{ length, name, prototype }` for constructor/generator functions.
    pub fn_len_name_proto_shape: ShapeId,
    /// Pre-built hidden-class shape `{ constructor }` for newly created function `.prototype` objects.
    pub proto_ctor_shape: ShapeId,
}

impl Intrinsics {
    fn trace_roots(&self, out: &mut Vec<GcRoot>) {
        let refs = [
            self.object_proto,
            self.function_proto,
            self.array_proto,
            self.string_proto,
            self.number_proto,
            self.bigint_proto,
            self.boolean_proto,
            self.symbol_proto,
            self.error_proto,
            self.type_error_proto,
            self.reference_error_proto,
            self.syntax_error_proto,
            self.range_error_proto,
            self.uri_error_proto,
            self.eval_error_proto,
            self.aggregate_error_proto,
            self.map_proto,
            self.set_proto,
            self.weak_map_proto,
            self.weak_set_proto,
            self.weak_ref_proto,
            self.finalization_registry_proto,
            self.date_proto,
            self.array_buffer_proto,
            self.shared_array_buffer_proto,
            self.data_view_proto,
            self.typed_array_proto,
            self.iterator_proto,
            self.iterator_ctor,
            self.iterator_helper_proto,
            self.wrap_for_valid_iterator_proto,
            self.array_iterator_proto,
            self.string_iterator_proto,
            self.map_iterator_proto,
            self.set_iterator_proto,
            self.generator_function_proto,
            self.generator_proto,
            self.async_function_proto,
            self.async_iterator_proto,
            self.async_from_sync_iterator_proto,
            self.async_generator_function_proto,
            self.async_generator_proto,
            self.function_ctor,
            self.promise_proto,
            self.promise_ctor,
            self.regexp_proto,
            self.regexp_ctor,
            self.regexp_string_iterator_proto,
            self.array_proto_values,
            self.eval_fn,
            self.math_obj,
            self.shadow_realm_proto,
            self.wasm_compile_error_proto,
            self.wasm_link_error_proto,
            self.wasm_runtime_error_proto,
            self.wasm_module_proto,
            self.wasm_instance_proto,
            self.wasm_memory_proto,
            self.wasm_table_proto,
            self.wasm_global_proto,
            self.intl_locale_proto,
            self.intl_collator_proto,
            self.intl_number_format_proto,
            self.intl_date_time_format_proto,
            self.intl_plural_rules_proto,
            self.intl_list_format_proto,
            self.intl_relative_time_format_proto,
            self.intl_segmenter_proto,
            self.intl_segments_proto,
            self.intl_segment_iterator_proto,
            self.temporal_instant_proto,
            self.temporal_duration_proto,
            self.temporal_plain_date_proto,
            self.temporal_plain_time_proto,
            self.temporal_plain_date_time_proto,
            self.temporal_plain_year_month_proto,
            self.temporal_plain_month_day_proto,
            self.temporal_zoned_date_time_proto,
        ];
        out.extend(refs.into_iter().map(GcRoot::Object));
        out.extend(self.typed_array_protos.into_iter().map(GcRoot::Object));
        out.extend(self.typed_array_ctors.into_iter().map(GcRoot::Object));
    }
}

/// Complete sandboxed ECMAScript realm runtime.
#[repr(C)]
pub struct Runtime {
    /// Kept at offset 0 (`sp` +0, `cap` +4, `ptr` +8) so compiled JS-to-WASM
    /// functions inline shadow-stack frame bumps and pops directly off `P_RT`.
    pub shadow: ShadowStack,
    /// Raw `wasm32` pointer to `self.script_ic_ptrs.as_ptr()` at offset 12
    /// (`RT_OFF_IC_TABLE_PTR`), allowing compiled JS prologues to load their
    /// script's `mono_ics` base address in two instructions.
    pub fast_ic_ptrs: u32,
    /// Non-zero while `globalThis.Math` and all intrinsic `Math.*` methods
    /// remain unmutated (offset 16 = `RT_OFF_FAST_MATH_VALID` on `wasm32`).
    pub fast_math_valid: u32,
    /// Active JS call nesting depth (offset 20 = `RT_OFF_CALL_DEPTH` on `wasm32`).
    pub call_depth: u32,
    /// Non-zero whenever any dynamic script is awaiting Tier-2 promotion OR a
    /// constructor `new.target` frame is active (offset 24 = `RT_OFF_FAST_CALL_DISABLED`).
    pub fast_call_disabled: u32,
    /// Global object reference (offset 28 = `RT_OFF_GLOBAL_OBJ` on `wasm32`).
    pub global_obj: GcRef,
    /// Monotonic epoch bumped on prototype mutations, `setPrototypeOf`, and GC
    /// sweeps to invalidate prototype-chain and shape-transition property ICs
    /// (offset 32 = `RT_OFF_PROTO_EPOCH` on `wasm32`).
    pub proto_epoch: u32,
    /// Holds `intrinsics.array_proto.0` while `Array.prototype` & `Object.prototype`
    /// remain unmutated, else `FAST_BUILTIN_INVALID` (offset 36 = `RT_OFF_FAST_ARRAY_PROTO`).
    pub fast_array_proto: u32,
    /// Non-zero while `String.prototype` & `Object.prototype` remain unmutated
    /// (offset 40 = `RT_OFF_FAST_STRING_VALID` on `wasm32`).
    pub fast_string_valid: u32,
    /// Holds `intrinsics.map_proto.0` while `Map.prototype` & `Object.prototype`
    /// remain unmutated, else `FAST_BUILTIN_INVALID` (offset 44 = `RT_OFF_FAST_MAP_PROTO`).
    pub fast_map_proto: u32,
    /// Holds `intrinsics.set_proto.0` while `Set.prototype` & `Object.prototype`
    /// remain unmutated, else `FAST_BUILTIN_INVALID` (offset 48 = `RT_OFF_FAST_SET_PROTO`).
    pub fast_set_proto: u32,
    /// Holds `intrinsics.promise_proto.0` while `Promise`, `Promise.prototype`,
    /// and `Object.prototype` remain unmutated, else `FAST_BUILTIN_INVALID`
    /// (offset 52 = `RT_OFF_FAST_PROMISE_PROTO`).
    pub fast_promise_proto: u32,
    /// Raw `wasm32` pointer to `global_lex_cells.as_ptr()` (`0` during
    /// `vm.runInContext`, offset 56 = `RT_OFF_GLOBAL_LEX_PTR`).
    pub global_lex_ptr: u32,
    /// Number of entries in `global_lex_cells` (`0` during `vm.runInContext`,
    /// offset 60 = `RT_OFF_GLOBAL_LEX_LEN`, keeping `heap` 8-byte aligned at 64).
    pub global_lex_len: u32,
    /// Kept at offset 64 (`RT_OFF_OBJECTS_PTR` = 64, `RT_OFF_ENVS_PTR` = 96,
    /// `RT_OFF_STRINGS_PTR` = 128) so inline property ICs, array ops, `JsEnv`,
    /// `String`, and `call_indirect` fast paths index GC arenas directly.
    pub heap: Heap,
    pub shapes: ShapeTable,
    pub interner: Interner,
    pub intrinsics: Intrinsics,
    pub pending_exception: JsValue,
    /// Permanently cleared if `intrinsics.math_obj` or main `globalThis.Math`
    /// is ever mutated, so temporary `vm.runInContext` global swaps know whether
    /// `fast_math_valid` is still safe to re-enable on exit.
    pub math_intact: bool,
    pub next_symbol_id: u32,
    pub symbol_descriptions: Vec<Option<String>>,
    /// Global symbol registry (`Symbol.for` / `Symbol.keyFor`).
    pub symbol_registry: HashMap<String, u32>,
    pub symbol_registry_rev: HashMap<u32, String>,
    /// Direct-indexed cells for main-realm top-level script lexical bindings
    /// (`let` / `const` / `class`), distinct from `var` properties on `globalThis`.
    pub global_lex_cells: Vec<crate::gc::GlobalLexCell>,
    /// Symbol -> cell index map into `global_lex_cells`.
    pub global_lex_idx: HashMap<SymId, u32>,
    /// Active sandbox lexical environment while executing inside `vm.runInContext`
    /// (disables direct `global_lex_cells` fast paths until restored).
    pub vm_active_lex: Option<HashMap<SymId, (JsValue, bool)>>,
    /// FIFO ECMAScript Promise microtask job queue.
    pub microtasks: VecDeque<Microtask>,
    /// Active macrotask timers scheduled by `setTimeout` / `setInterval` (GC-rooted).
    pub timers: Vec<TimerEntry>,
    /// Next positive timer handle ID returned by `setTimeout` / `setInterval`.
    pub next_timer_id: u32,
    /// Hook for indirect `eval()` / `Function()` compilation.
    pub eval_compiler: Option<EvalCompilerFn>,
    /// Hook for direct `eval()` compilation with caller lexical scope.
    pub direct_eval_compiler: Option<DirectEvalCompilerFn>,
    /// Hook for on-demand delazification of pre-parsed functions.
    pub delazify_compiler: Option<DelazifyCompilerFn>,
    /// Lazy pre-parsing configuration for runtime script/module compilation.
    pub lazy_parse_config: crate::parser::LazyParseConfig,
    /// Active dynamically compiled JS scripts indexed by `script_id`.
    pub scripts: Vec<Option<CompiledScript>>,
    /// Parallel `wasm32` pointer table (`script_id -> script.mono_ics.as_ptr() as u32`)
    /// mirrored into `Runtime::fast_ic_ptrs` for inline compiled JS IC prologues.
    pub script_ic_ptrs: Vec<u32>,
    /// Number of currently loaded dynamic user scripts eligible for Tier-1 -> Cranelift Tier-2 promotion.
    pub unoptimized_scripts: u32,
    /// Number of leading `scripts` slots reserved for precompiled AOT bundles
    /// (excluded from dynamic runtime tier-up).
    pub reserved_aot_scripts: u32,
    /// Low-overhead sampling counter for intra-script tier-up accounting.
    tier_up_sample: u32,
    /// Stack of `script_id`s currently executing on the call stack (pinned from GC unload).
    pub active_scripts: Vec<u32>,
    /// Stack of active `new.target` values for non-arrow calls/constructions (GC-rooted).
    pub new_target_stack: Vec<JsValue>,
    /// Registered ES module source code keyed by canonical specifier.
    pub module_sources: HashMap<String, String>,
    /// Linked/evaluated ES module records keyed by canonical specifier (GC-rooted).
    pub module_records: HashMap<String, ModuleRecord>,
    /// Stack of currently executing ES module specifiers (for relative `import()`).
    pub module_stack: Vec<String>,
    /// Optional fallback base specifier for relative dynamic `import()` from scripts.
    pub script_base_spec: Option<String>,
    /// Isolated child `ShadowRealm` instances owned by this realm.
    pub shadow_realms: Vec<Option<Box<Runtime>>>,
    /// Free-list of reusable `shadow_realms` slot indices after GC collection.
    pub shadow_realm_free: Vec<u32>,
    /// Reusable handle table rooting callables exported across a `ShadowRealm` boundary.
    pub realm_exports: Vec<Option<GcRef>>,
    /// Free-list of reusable `realm_exports` slot indices.
    pub realm_export_free: Vec<u32>,
    /// Parent `realm_exports` slots currently held by `ParentRealmFn`s inside this child realm.
    pub parent_export_slots: Vec<u32>,
    /// Active caller realm pointer during a `ShadowRealm` call (null outside cross-realm calls).
    pub parent_realm_ptr: *mut Runtime,
    /// `(realm_obj_in_parent, realm_id)` for this child realm while executing inside a cross-realm call.
    pub active_realm_ctx: Option<(GcRef, u32)>,
    /// Temporarily paused child runtimes currently active on the Rust call stack
    /// while invoking a reverse-wrapped parent callback, enabling safe nested
    /// `parent -> child -> parent -> child` re-entrancy without aliasing.
    pub reentrant_shadow_realms: Vec<(u32, *mut Runtime)>,
    /// Nested GC-inhibition counter preventing automatic collection while unattached
    /// bootstrap or internal objects are being assembled.
    gc_inhibit: u32,
    /// Monotonic counter allocating unique ES2022 class private brand IDs.
    pub next_private_brand: u32,
    /// ECMA-262 `[[KeptAlive]]` weak-ref targets kept strongly alive for the current turn.
    pub kept_objects: Vec<WeakKey>,
    /// Active ES2024 `Atomics.waitAsync` waiters for same-agent `Atomics.notify` wakeups.
    pub async_waiters: Vec<AsyncWaiter>,
    /// Rooted JS values exposed as 1-based WebAssembly `externref` handles
    /// (reclaimed via `WASM_CTL_EXTERNREF_LIVE_IDS` during GC).
    pub wasm_externrefs: Vec<Option<JsValue>>,
    /// Free list of reclaimed 0-based indices into `wasm_externrefs`.
    pub wasm_externref_free: Vec<u32>,
    /// Deduplication map from `JsValue::to_bits()` to 1-based `externref` handle.
    pub wasm_externref_index: HashMap<u64, u64>,
    /// Temporarily pinned in-flight `externref` handles being marshaled across a
    /// host call boundary (protected from `WASM_CTL_EXTERNREF_LIVE_IDS` sweep).
    pub wasm_externref_pins: Vec<u64>,
    /// True when a re-entrant JS import threw (distinguishing `throw undefined;`
    /// from synthetic host/Wasm traps).
    pub wasm_import_threw: bool,
    /// Weak map from `__indirect_function_table` slot to exported JS `WasmExportFn` object.
    pub wasm_funcref_wrappers: HashMap<u32, GcRef>,
    /// Weak map from host `mod_id` to its JS `WebAssembly.Module` wrapper.
    pub wasm_modules: HashMap<u32, GcRef>,
    /// Dispatch map for JS functions bound as `WebAssembly.Instance` function
    /// imports (`cb_id -> (fn, sig)`). Entries are rooted by their owning
    /// `WasmInstanceData` and removed when the instance is swept or fails to link.
    pub wasm_import_callbacks: HashMap<u32, (JsValue, crate::wasm_api::WasmFuncSig)>,
    /// Monotonic generator for `wasm_import_callbacks` IDs.
    pub next_wasm_cb_id: u32,
    /// Weak map from host `WASM_CTL` memory handle ID to its JS `WebAssembly.Memory` wrapper.
    pub wasm_host_memories: HashMap<u32, GcRef>,
    /// Weak map from host `WASM_CTL` table handle ID to its JS `WebAssembly.Table` wrapper.
    pub wasm_host_tables: HashMap<u32, GcRef>,
    /// Weak map from host `WASM_CTL` global handle ID to its JS `WebAssembly.Global` wrapper.
    pub wasm_host_globals: HashMap<u32, GcRef>,
    /// Registered host object class hook tables indexed by [`HostClassId`].
    host_classes: Vec<HostClassOps>,
    /// Registered host extension function callbacks indexed by [`HostFnId`].
    host_fns: Vec<HostFnCallback>,
    /// Runtime-wide external GC and script checkpoint hooks.
    pub host_hooks: HostRuntimeHooks,
    /// Re-entrancy guard preventing recursive checkpoint dispatch.
    in_checkpoint: bool,
    /// PRNG state for `Math.random()`.
    pub rng_state: u64,
    /// Opt-in Node.js / Web platform host state (strictly `None` for pure ECMA-262).
    pub node: Option<Box<crate::node::NodeState>>,
}

impl Drop for Runtime {
    fn drop(&mut self) {
        for script in self.scripts.drain(..).flatten() {
            let _ = crate::host::host_module_unload(script.mod_id);
        }
        if self.host_classes.is_empty() {
            return;
        }
        for data in self.heap.collect_live_host_objects() {
            if let Some(finalize) = self
                .host_classes
                .get(data.class_id.0 as usize)
                .and_then(|c| c.finalize)
            {
                finalize(data.class_id, data.payload);
            }
        }
    }
}

const _: () = {
    assert!(std::mem::offset_of!(Runtime, shadow) == 0);
};

#[cfg(target_arch = "wasm32")]
const _: () = {
    use std::mem::offset_of;
    assert!(offset_of!(Runtime, fast_ic_ptrs) == crate::gc::RT_OFF_IC_TABLE_PTR as usize);
    assert!(offset_of!(Runtime, fast_math_valid) == crate::gc::RT_OFF_FAST_MATH_VALID as usize);
    assert!(offset_of!(Runtime, call_depth) == crate::gc::RT_OFF_CALL_DEPTH as usize);
    assert!(
        offset_of!(Runtime, fast_call_disabled) == crate::gc::RT_OFF_FAST_CALL_DISABLED as usize
    );
    assert!(offset_of!(Runtime, global_obj) == crate::gc::RT_OFF_GLOBAL_OBJ as usize);
    assert!(offset_of!(Runtime, proto_epoch) == crate::gc::RT_OFF_PROTO_EPOCH as usize);
    assert!(offset_of!(Runtime, fast_array_proto) == crate::gc::RT_OFF_FAST_ARRAY_PROTO as usize);
    assert!(offset_of!(Runtime, fast_string_valid) == crate::gc::RT_OFF_FAST_STRING_VALID as usize);
    assert!(offset_of!(Runtime, fast_map_proto) == crate::gc::RT_OFF_FAST_MAP_PROTO as usize);
    assert!(offset_of!(Runtime, fast_set_proto) == crate::gc::RT_OFF_FAST_SET_PROTO as usize);
    assert!(
        offset_of!(Runtime, fast_promise_proto) == crate::gc::RT_OFF_FAST_PROMISE_PROTO as usize
    );
    assert!(offset_of!(Runtime, global_lex_ptr) == crate::gc::RT_OFF_GLOBAL_LEX_PTR as usize);
    assert!(offset_of!(Runtime, global_lex_len) == crate::gc::RT_OFF_GLOBAL_LEX_LEN as usize);
    assert!(offset_of!(Runtime, heap) == crate::gc::RT_OFF_OBJECTS_PTR as usize);
    assert!(
        std::mem::size_of::<crate::gc::GlobalLexCell>()
            == crate::gc::GLOBAL_LEX_CELL_STRIDE as usize
    );
    assert!(offset_of!(crate::gc::GlobalLexCell, val) == crate::gc::GLOBAL_LEX_OFF_VAL as usize);
    assert!(
        offset_of!(crate::gc::GlobalLexCell, flags) == crate::gc::GLOBAL_LEX_OFF_FLAGS as usize
    );
    assert!(std::mem::size_of::<FastIcEntry>() == crate::gc::FAST_IC_ENTRY_STRIDE as usize);
    assert!(std::mem::size_of::<FastIc>() == crate::gc::FAST_IC_STRIDE as usize);
    assert!(offset_of!(FastIcEntry, shape) == crate::gc::FAST_IC_OFF_SHAPE as usize);
    assert!(offset_of!(FastIcEntry, proto_ref) == crate::gc::FAST_IC_OFF_PROTO_REF as usize);
    assert!(offset_of!(FastIcEntry, holder_ref) == crate::gc::FAST_IC_OFF_HOLDER_REF as usize);
    assert!(offset_of!(FastIcEntry, slot_kind) == crate::gc::FAST_IC_OFF_SLOT_KIND as usize);
    assert!(offset_of!(FastIc, proto_epoch) == crate::gc::FAST_IC_OFF_PROTO_EPOCH as usize);
};

/// RAII guard that restores `Runtime::shadow` to its entry stack pointer on drop,
/// eliminating shadow-stack leaks across `?` early returns.
pub struct ShadowScope<'a> {
    rt: &'a mut Runtime,
    saved_sp: usize,
}

impl<'a> ShadowScope<'a> {
    #[inline]
    pub fn new(rt: &'a mut Runtime) -> Self {
        let saved_sp = rt.shadow.sp();
        Self { rt, saved_sp }
    }

    /// Current shadow-stack pointer inside this scope (for per-iteration resets).
    #[inline]
    pub fn sp(&self) -> usize {
        self.rt.shadow.sp()
    }

    /// Pushes `val` onto the GC shadow stack, throwing a JS `RangeError` on overflow.
    #[inline]
    pub fn root(&mut self, val: JsValue) -> JsResult<usize> {
        self.rt.root_push(val)
    }

    /// Pushes every value in `vals` onto the GC shadow stack, throwing a JS
    /// `RangeError` on overflow. Any partial pushes are unwound when this scope drops.
    #[inline]
    pub fn root_all(&mut self, vals: &[JsValue]) -> JsResult<()> {
        self.rt.root_push_all(vals)
    }

    /// Resets the shadow stack to `sp` (must be `>= self.saved_sp`) between loop iterations.
    #[inline]
    pub fn pop_to(&mut self, sp: usize) {
        debug_assert!(sp >= self.saved_sp);
        self.rt.shadow.pop_to(sp);
    }
}

impl std::ops::Deref for ShadowScope<'_> {
    type Target = Runtime;
    #[inline]
    fn deref(&self) -> &Runtime {
        self.rt
    }
}

impl std::ops::DerefMut for ShadowScope<'_> {
    #[inline]
    fn deref_mut(&mut self) -> &mut Runtime {
        self.rt
    }
}

impl Drop for ShadowScope<'_> {
    #[inline]
    fn drop(&mut self) {
        self.rt.shadow.pop_to(self.saved_sp);
    }
}

/// RAII guard that suppresses automatic `maybe_gc` collection while unattached
/// internal/bootstrap objects are being constructed.
pub struct GcInhibitGuard<'a> {
    rt: &'a mut Runtime,
}

impl<'a> GcInhibitGuard<'a> {
    #[inline]
    pub fn new(rt: &'a mut Runtime) -> Self {
        rt.gc_inhibit += 1;
        Self { rt }
    }
}

impl std::ops::Deref for GcInhibitGuard<'_> {
    type Target = Runtime;
    #[inline]
    fn deref(&self) -> &Runtime {
        self.rt
    }
}

impl std::ops::DerefMut for GcInhibitGuard<'_> {
    #[inline]
    fn deref_mut(&mut self) -> &mut Runtime {
        self.rt
    }
}

impl Drop for GcInhibitGuard<'_> {
    #[inline]
    fn drop(&mut self) {
        self.rt.gc_inhibit -= 1;
    }
}

impl Default for Runtime {
    fn default() -> Self {
        Self::new()
    }
}

impl Runtime {
    pub fn new() -> Self {
        let mut heap = Heap::new();
        let mut shapes = ShapeTable::new();
        let interner = Interner::new();
        let shadow = ShadowStack::new();
        let fn_len_shape = shapes
            .transition_add(
                ShapeTable::EMPTY,
                SYM_LENGTH,
                PropertyAttrs::new(false, false, true),
            )
            .0;
        let fn_len_name_shape = shapes
            .transition_add(
                fn_len_shape,
                SYM_NAME,
                PropertyAttrs::new(false, false, true),
            )
            .0;
        let fn_len_name_proto_shape = shapes
            .transition_add(
                fn_len_name_shape,
                SYM_PROTOTYPE,
                PropertyAttrs::new(true, false, false),
            )
            .0;
        let proto_ctor_shape = shapes
            .transition_add(
                ShapeTable::EMPTY,
                SYM_CONSTRUCTOR,
                PropertyAttrs::METHOD_DEFAULT,
            )
            .0;

        // Allocate intrinsic prototype objects first so all prototypes link cleanly.
        let object_proto = heap.alloc_object(JsObject::new_ordinary(None));
        let function_proto = heap.alloc_object(JsObject::new_function(
            Some(object_proto),
            JsFunction::Native {
                func: NativeFn::FunctionProtoNoop,
                arity: 0,
                is_constructor: false,
                name: crate::intern::SYM_EMPTY,
            },
        ));
        let array_proto = heap.alloc_object(JsObject::new_array(Some(object_proto), Vec::new()));
        let empty_str_val =
            JsValue::from_string(heap.alloc_string(crate::js_string::JsString::empty()));
        let mut str_proto_obj = JsObject::new_ordinary(Some(object_proto));
        str_proto_obj.kind = ObjectKind::BoxedPrimitive(empty_str_val);
        let string_proto = heap.alloc_object(str_proto_obj);
        let mut num_proto_obj = JsObject::new_ordinary(Some(object_proto));
        num_proto_obj.kind = ObjectKind::BoxedPrimitive(JsValue::from_number(0.0));
        let number_proto = heap.alloc_object(num_proto_obj);
        let bigint_proto = heap.alloc_object(JsObject::new_ordinary(Some(object_proto)));
        let mut bool_proto_obj = JsObject::new_ordinary(Some(object_proto));
        bool_proto_obj.kind = ObjectKind::BoxedPrimitive(JsValue::FALSE);
        let boolean_proto = heap.alloc_object(bool_proto_obj);
        let symbol_proto = heap.alloc_object(JsObject::new_ordinary(Some(object_proto)));
        let error_proto = heap.alloc_object(JsObject::new_ordinary(Some(object_proto)));
        let type_error_proto = heap.alloc_object(JsObject::new_ordinary(Some(error_proto)));
        let reference_error_proto = heap.alloc_object(JsObject::new_ordinary(Some(error_proto)));
        let syntax_error_proto = heap.alloc_object(JsObject::new_ordinary(Some(error_proto)));
        let range_error_proto = heap.alloc_object(JsObject::new_ordinary(Some(error_proto)));
        let uri_error_proto = heap.alloc_object(JsObject::new_ordinary(Some(error_proto)));
        let eval_error_proto = heap.alloc_object(JsObject::new_ordinary(Some(error_proto)));
        let aggregate_error_proto = heap.alloc_object(JsObject::new_ordinary(Some(error_proto)));
        let map_proto = heap.alloc_object(JsObject::new_ordinary(Some(object_proto)));
        let set_proto = heap.alloc_object(JsObject::new_ordinary(Some(object_proto)));
        let weak_map_proto = heap.alloc_object(JsObject::new_ordinary(Some(object_proto)));
        let weak_set_proto = heap.alloc_object(JsObject::new_ordinary(Some(object_proto)));
        let weak_ref_proto = heap.alloc_object(JsObject::new_ordinary(Some(object_proto)));
        let finalization_registry_proto =
            heap.alloc_object(JsObject::new_ordinary(Some(object_proto)));
        let date_proto = heap.alloc_object(JsObject::new_ordinary(Some(object_proto)));
        let array_buffer_proto = heap.alloc_object(JsObject::new_ordinary(Some(object_proto)));
        let shared_array_buffer_proto =
            heap.alloc_object(JsObject::new_ordinary(Some(object_proto)));
        let data_view_proto = heap.alloc_object(JsObject::new_ordinary(Some(object_proto)));
        let typed_array_proto = heap.alloc_object(JsObject::new_ordinary(Some(object_proto)));
        let typed_array_protos = std::array::from_fn(|_| {
            heap.alloc_object(JsObject::new_ordinary(Some(typed_array_proto)))
        });
        let iterator_proto = heap.alloc_object(JsObject::new_ordinary(Some(object_proto)));
        let iterator_helper_proto = heap.alloc_object(JsObject::new_ordinary(Some(iterator_proto)));
        let wrap_for_valid_iterator_proto =
            heap.alloc_object(JsObject::new_ordinary(Some(iterator_proto)));
        let array_iterator_proto = heap.alloc_object(JsObject::new_ordinary(Some(iterator_proto)));
        let string_iterator_proto = heap.alloc_object(JsObject::new_ordinary(Some(iterator_proto)));
        let map_iterator_proto = heap.alloc_object(JsObject::new_ordinary(Some(iterator_proto)));
        let set_iterator_proto = heap.alloc_object(JsObject::new_ordinary(Some(iterator_proto)));
        let generator_function_proto =
            heap.alloc_object(JsObject::new_ordinary(Some(function_proto)));
        let generator_proto = heap.alloc_object(JsObject::new_ordinary(Some(iterator_proto)));
        let async_function_proto = heap.alloc_object(JsObject::new_ordinary(Some(function_proto)));
        let async_iterator_proto = heap.alloc_object(JsObject::new_ordinary(Some(object_proto)));
        let async_from_sync_iterator_proto =
            heap.alloc_object(JsObject::new_ordinary(Some(async_iterator_proto)));
        let async_generator_function_proto =
            heap.alloc_object(JsObject::new_ordinary(Some(function_proto)));
        let async_generator_proto =
            heap.alloc_object(JsObject::new_ordinary(Some(async_iterator_proto)));
        let promise_proto = heap.alloc_object(JsObject::new_ordinary(Some(object_proto)));
        let regexp_proto = heap.alloc_object(JsObject::new_ordinary(Some(object_proto)));
        let regexp_string_iterator_proto =
            heap.alloc_object(JsObject::new_ordinary(Some(iterator_proto)));
        let shadow_realm_proto = heap.alloc_object(JsObject::new_ordinary(Some(object_proto)));
        let wasm_compile_error_proto = heap.alloc_object(JsObject::new_ordinary(Some(error_proto)));
        let wasm_link_error_proto = heap.alloc_object(JsObject::new_ordinary(Some(error_proto)));
        let wasm_runtime_error_proto = heap.alloc_object(JsObject::new_ordinary(Some(error_proto)));
        let wasm_module_proto = heap.alloc_object(JsObject::new_ordinary(Some(object_proto)));
        let wasm_instance_proto = heap.alloc_object(JsObject::new_ordinary(Some(object_proto)));
        let wasm_memory_proto = heap.alloc_object(JsObject::new_ordinary(Some(object_proto)));
        let wasm_table_proto = heap.alloc_object(JsObject::new_ordinary(Some(object_proto)));
        let wasm_global_proto = heap.alloc_object(JsObject::new_ordinary(Some(object_proto)));
        let intl_locale_proto = heap.alloc_object(JsObject::new_ordinary(Some(object_proto)));
        let intl_collator_proto = heap.alloc_object(JsObject::new_ordinary(Some(object_proto)));
        let intl_number_format_proto =
            heap.alloc_object(JsObject::new_ordinary(Some(object_proto)));
        let intl_date_time_format_proto =
            heap.alloc_object(JsObject::new_ordinary(Some(object_proto)));
        let intl_plural_rules_proto = heap.alloc_object(JsObject::new_ordinary(Some(object_proto)));
        let intl_list_format_proto = heap.alloc_object(JsObject::new_ordinary(Some(object_proto)));
        let intl_relative_time_format_proto =
            heap.alloc_object(JsObject::new_ordinary(Some(object_proto)));
        let intl_segmenter_proto = heap.alloc_object(JsObject::new_ordinary(Some(object_proto)));
        let intl_segments_proto = heap.alloc_object(JsObject::new_ordinary(Some(object_proto)));
        let intl_segment_iterator_proto =
            heap.alloc_object(JsObject::new_ordinary(Some(iterator_proto)));
        let temporal_instant_proto = heap.alloc_object(JsObject::new_ordinary(Some(object_proto)));
        let temporal_duration_proto = heap.alloc_object(JsObject::new_ordinary(Some(object_proto)));
        let temporal_plain_date_proto =
            heap.alloc_object(JsObject::new_ordinary(Some(object_proto)));
        let temporal_plain_time_proto =
            heap.alloc_object(JsObject::new_ordinary(Some(object_proto)));
        let temporal_plain_date_time_proto =
            heap.alloc_object(JsObject::new_ordinary(Some(object_proto)));
        let temporal_plain_year_month_proto =
            heap.alloc_object(JsObject::new_ordinary(Some(object_proto)));
        let temporal_plain_month_day_proto =
            heap.alloc_object(JsObject::new_ordinary(Some(object_proto)));
        let temporal_zoned_date_time_proto =
            heap.alloc_object(JsObject::new_ordinary(Some(object_proto)));
        let global_obj = heap.alloc_object(JsObject::new_ordinary(Some(object_proto)));

        let intrinsics = Intrinsics {
            object_proto,
            function_proto,
            array_proto,
            string_proto,
            number_proto,
            bigint_proto,
            boolean_proto,
            symbol_proto,
            error_proto,
            type_error_proto,
            reference_error_proto,
            syntax_error_proto,
            range_error_proto,
            uri_error_proto,
            eval_error_proto,
            aggregate_error_proto,
            map_proto,
            set_proto,
            weak_map_proto,
            weak_set_proto,
            weak_ref_proto,
            finalization_registry_proto,
            date_proto,
            array_buffer_proto,
            shared_array_buffer_proto,
            data_view_proto,
            typed_array_proto,
            typed_array_protos,
            typed_array_ctors: [object_proto; 12],
            iterator_proto,
            iterator_ctor: object_proto,
            iterator_helper_proto,
            wrap_for_valid_iterator_proto,
            array_iterator_proto,
            string_iterator_proto,
            map_iterator_proto,
            set_iterator_proto,
            generator_function_proto,
            generator_proto,
            async_function_proto,
            async_iterator_proto,
            async_from_sync_iterator_proto,
            async_generator_function_proto,
            async_generator_proto,
            // Replaced during `install_realm_builtins`.
            function_ctor: object_proto,
            promise_proto,
            promise_ctor: object_proto,
            regexp_proto,
            regexp_ctor: object_proto,
            regexp_string_iterator_proto,
            array_proto_values: object_proto,
            eval_fn: object_proto,
            math_obj: object_proto,
            shadow_realm_proto,
            wasm_compile_error_proto,
            wasm_link_error_proto,
            wasm_runtime_error_proto,
            wasm_module_proto,
            wasm_instance_proto,
            wasm_memory_proto,
            wasm_table_proto,
            wasm_global_proto,
            intl_locale_proto,
            intl_collator_proto,
            intl_number_format_proto,
            intl_date_time_format_proto,
            intl_plural_rules_proto,
            intl_list_format_proto,
            intl_relative_time_format_proto,
            intl_segmenter_proto,
            intl_segments_proto,
            intl_segment_iterator_proto,
            temporal_instant_proto,
            temporal_duration_proto,
            temporal_plain_date_proto,
            temporal_plain_time_proto,
            temporal_plain_date_time_proto,
            temporal_plain_year_month_proto,
            temporal_plain_month_day_proto,
            temporal_zoned_date_time_proto,
            fn_len_name_shape,
            fn_len_name_proto_shape,
            proto_ctor_shape,
        };

        let mut symbol_descriptions = vec![None; FIRST_USER_SYMBOL_ID as usize];
        for &(id, _, desc) in WELL_KNOWN_SYMBOLS {
            symbol_descriptions[id as usize] = Some(desc.to_owned());
        }

        let mut rt = Self {
            shadow,
            fast_ic_ptrs: 0,
            fast_math_valid: 0,
            call_depth: 0,
            fast_call_disabled: 0,
            global_obj,
            proto_epoch: 1,
            fast_array_proto: crate::gc::FAST_BUILTIN_INVALID,
            fast_string_valid: 0,
            fast_map_proto: crate::gc::FAST_BUILTIN_INVALID,
            fast_set_proto: crate::gc::FAST_BUILTIN_INVALID,
            fast_promise_proto: crate::gc::FAST_BUILTIN_INVALID,
            global_lex_ptr: 0,
            global_lex_len: 0,
            heap,
            shapes,
            interner,
            intrinsics,
            pending_exception: JsValue::UNDEFINED,
            math_intact: false,
            next_symbol_id: FIRST_USER_SYMBOL_ID,
            symbol_descriptions,
            symbol_registry: HashMap::default(),
            symbol_registry_rev: HashMap::default(),
            global_lex_cells: Vec::new(),
            global_lex_idx: HashMap::default(),
            vm_active_lex: None,
            microtasks: VecDeque::new(),
            timers: Vec::new(),
            next_timer_id: 1,
            eval_compiler: None,
            direct_eval_compiler: None,
            delazify_compiler: Some(crate::compiler::delazify_function),
            lazy_parse_config: crate::parser::LazyParseConfig::DEFAULT,
            scripts: Vec::new(),
            script_ic_ptrs: Vec::new(),
            unoptimized_scripts: 0,
            reserved_aot_scripts: 0,
            tier_up_sample: 0,
            active_scripts: Vec::new(),
            new_target_stack: Vec::new(),
            module_sources: HashMap::default(),
            module_records: HashMap::default(),
            module_stack: Vec::new(),
            script_base_spec: None,
            shadow_realms: Vec::new(),
            shadow_realm_free: Vec::new(),
            realm_exports: Vec::new(),
            realm_export_free: Vec::new(),
            parent_export_slots: Vec::new(),
            parent_realm_ptr: std::ptr::null_mut(),
            active_realm_ctx: None,
            reentrant_shadow_realms: Vec::new(),
            gc_inhibit: 0,
            next_private_brand: 1,
            kept_objects: Vec::new(),
            async_waiters: Vec::new(),
            wasm_externrefs: Vec::new(),
            wasm_externref_free: Vec::new(),
            wasm_externref_index: HashMap::default(),
            wasm_externref_pins: Vec::new(),
            wasm_import_threw: false,
            wasm_funcref_wrappers: HashMap::default(),
            wasm_modules: HashMap::default(),
            wasm_import_callbacks: HashMap::default(),
            next_wasm_cb_id: 1,
            wasm_host_memories: HashMap::default(),
            wasm_host_tables: HashMap::default(),
            wasm_host_globals: HashMap::default(),
            host_classes: Vec::new(),
            host_fns: Vec::new(),
            host_hooks: HostRuntimeHooks::default(),
            in_checkpoint: false,
            rng_state: crate::host::host_random_u64(),
            node: None,
        };
        rt.define_own_data_property(
            rt.intrinsics.string_proto,
            SYM_LENGTH,
            JsValue::from_number(0.0),
            PropertyAttrs::CONST_HIDDEN,
        );
        rt.define_own_data_property(
            rt.intrinsics.function_proto,
            SYM_LENGTH,
            JsValue::from_number(0.0),
            PropertyAttrs::new(false, false, true),
        );
        let empty_fn_name = rt.alloc_string(String::new());
        rt.define_own_data_property(
            rt.intrinsics.function_proto,
            SYM_NAME,
            empty_fn_name,
            PropertyAttrs::new(false, false, true),
        );
        builtins::install_realm_builtins(&mut rt);
        rt
    }

    // -----------------------------------------------------------------------
    // Allocation & precise mark-sweep GC
    // -----------------------------------------------------------------------

    #[inline]
    pub fn maybe_gc(&mut self) {
        if self.gc_inhibit == 0 && self.heap.should_collect() {
            self.gc_collect_with_extra(&[], &[]);
        }
    }

    #[inline]
    pub(super) fn maybe_gc_with_extra(&mut self, extra_vals: &[JsValue], extra_refs: &[GcRoot]) {
        if self.gc_inhibit == 0 && self.heap.should_collect() {
            self.gc_collect_with_extra(extra_vals, extra_refs);
        }
    }

    /// Pushes `val` onto the GC shadow stack, throwing a JS `RangeError` on overflow.
    #[inline]
    pub fn root_push(&mut self, val: JsValue) -> JsResult<usize> {
        if let Some(slot) = self.shadow.push(val) {
            Ok(slot)
        } else {
            self.throw_range_error("Maximum call stack size exceeded");
            Err(JsThrow)
        }
    }

    /// Pushes every value in `vals` onto the GC shadow stack, throwing a JS
    /// `RangeError` on overflow (rolling back any partial pushes from this call).
    #[inline]
    pub fn root_push_all(&mut self, vals: &[JsValue]) -> JsResult<()> {
        let saved = self.shadow.sp();
        for &v in vals {
            if self.root_push(v).is_err() {
                self.shadow.pop_to(saved);
                return Err(JsThrow);
            }
        }
        Ok(())
    }

    /// Non-throwing shadow-stack root push for C-ABI/diagnostic boundaries that
    /// cannot return `JsResult`.
    #[inline]
    pub fn try_root_push(&mut self, val: JsValue) -> Option<usize> {
        self.shadow.push(val)
    }

    /// Updates an existing rooted shadow-stack slot.
    #[inline]
    pub fn root_set(&mut self, slot: usize, val: JsValue) {
        self.shadow.set(slot, val);
    }

    /// Reads an existing rooted shadow-stack slot.
    #[inline]
    pub fn root_get(&self, slot: usize) -> JsValue {
        self.shadow.get(slot)
    }

    /// Current shadow-stack depth.
    #[inline]
    pub fn shadow_sp(&self) -> usize {
        self.shadow.sp()
    }

    /// Opens an RAII [`ShadowScope`] that automatically restores `self.shadow`
    /// to its entry stack pointer on drop (including `?` early returns).
    #[inline]
    pub fn shadow_scope(&mut self) -> ShadowScope<'_> {
        ShadowScope::new(self)
    }

    /// Executes `f` inside an RAII [`ShadowScope`] that automatically restores
    /// `self.shadow` on every return or `?` exit path.
    #[inline]
    pub fn with_shadow_scope<R>(&mut self, f: impl FnOnce(&mut Runtime) -> R) -> R {
        let mut scope = self.shadow_scope();
        f(&mut scope)
    }

    /// Opens an RAII [`GcInhibitGuard`] that suppresses automatic GC triggers
    /// until dropped (used during realm bootstrap and infallible multi-object assembly).
    #[inline]
    pub fn inhibit_gc(&mut self) -> GcInhibitGuard<'_> {
        GcInhibitGuard::new(self)
    }

    /// Interns a non-null JS value into the GC-reclaimed WebAssembly `externref`
    /// table, returning its 1-based handle (`1..=65536`, never `u64::MAX`).
    pub fn intern_wasm_externref(&mut self, val: JsValue) -> JsResult<u64> {
        const MAX_WASM_EXTERNREFS: usize = 65_536;
        let bits = val.to_bits();
        if let Some(&id) = self.wasm_externref_index.get(&bits) {
            return Ok(id);
        }
        if let Some(free_idx) = self.wasm_externref_free.pop() {
            let id = u64::from(free_idx) + 1;
            self.wasm_externrefs[free_idx as usize] = Some(val);
            self.wasm_externref_index.insert(bits, id);
            return Ok(id);
        }
        if self.wasm_externrefs.len() >= MAX_WASM_EXTERNREFS {
            let saved = self.shadow.sp();
            self.root_push(val)?;
            self.gc_collect();
            self.shadow.pop_to(saved);
            if let Some(&id) = self.wasm_externref_index.get(&bits) {
                return Ok(id);
            }
            if let Some(free_idx) = self.wasm_externref_free.pop() {
                let id = u64::from(free_idx) + 1;
                self.wasm_externrefs[free_idx as usize] = Some(val);
                self.wasm_externref_index.insert(bits, id);
                return Ok(id);
            }
            self.throw_range_error("WebAssembly externref handle table capacity exceeded");
            return Err(JsThrow);
        }
        let id = (self.wasm_externrefs.len() as u64) + 1;
        self.wasm_externrefs.push(Some(val));
        self.wasm_externref_index.insert(bits, id);
        Ok(id)
    }

    /// Resolves a 1-based WebAssembly `externref` handle back to its JS value.
    pub fn lookup_wasm_externref(&self, handle: u64) -> Option<JsValue> {
        let idx = handle.checked_sub(1)? as usize;
        self.wasm_externrefs.get(idx).copied().flatten()
    }

    // -----------------------------------------------------------------------
    // Generic host extension API (`crate::ext`)
    // -----------------------------------------------------------------------

    /// Registers a host object class hook table and returns its [`HostClassId`].
    pub fn register_host_class(&mut self, ops: HostClassOps) -> HostClassId {
        let id = HostClassId(self.host_classes.len() as u32);
        self.host_classes.push(ops);
        id
    }

    /// Returns the registered [`HostClassOps`] for `class_id`, if valid.
    #[inline]
    pub fn host_class_ops(&self, class_id: HostClassId) -> Option<&HostClassOps> {
        self.host_classes.get(class_id.0 as usize)
    }

    /// Allocates an opaque [`ObjectKind::HostObject`] with `class_id`, `payload`, and `proto`.
    pub fn alloc_host_object(
        &mut self,
        class_id: HostClassId,
        payload: u64,
        proto: Option<GcRef>,
    ) -> GcRef {
        if let Some(p) = proto {
            self.maybe_gc_with_extra(&[], &[GcRoot::Object(p)]);
        } else {
            self.maybe_gc();
        }
        let mut obj = JsObject::new_ordinary(proto);
        obj.kind = ObjectKind::HostObject(HostObjectData { class_id, payload });
        self.heap.alloc_object(obj)
    }

    /// Returns the [`HostObjectData`] for `r` if it is a host object.
    #[inline]
    pub fn host_object_data(&self, r: GcRef) -> Option<HostObjectData> {
        match self.heap.get_object(r).kind {
            ObjectKind::HostObject(data) => Some(data),
            _ => None,
        }
    }

    /// Updates the opaque `u64` payload stored on an existing `HostObject`.
    #[inline]
    pub fn set_host_object_payload(&mut self, r: GcRef, payload: u64) -> bool {
        if let ObjectKind::HostObject(data) = &mut self.heap.get_object_mut(r).kind {
            data.payload = payload;
            true
        } else {
            false
        }
    }

    /// Registers a host extension function callback and returns its [`HostFnId`].
    pub fn register_host_fn(&mut self, cb: HostFnCallback) -> HostFnId {
        let id = HostFnId(self.host_fns.len() as u32);
        self.host_fns.push(cb);
        id
    }

    /// Allocates a JS function object invoking registered host function `fn_id`.
    pub fn alloc_host_fn(
        &mut self,
        name: &str,
        fn_id: HostFnId,
        arity: u32,
        is_constructor: bool,
    ) -> GcRef {
        // Allocate `name_val` BEFORE `heap.alloc_object` so `maybe_gc()` cannot
        // sweep the newly allocated function object while it is unrooted.
        let name_val = self.alloc_string(name);
        let name_sym = self.interner.intern(name);
        let obj = JsObject::new_function(
            Some(self.intrinsics.function_proto),
            JsFunction::HostExt {
                fn_id,
                arity,
                is_constructor,
                name: name_sym,
            },
        );
        let r = self.heap.alloc_object(obj);
        self.define_own_data_property(
            r,
            SYM_LENGTH,
            JsValue::from_number(f64::from(arity)),
            PropertyAttrs::new(false, false, true),
        );
        self.define_own_data_property(
            r,
            SYM_NAME,
            name_val,
            PropertyAttrs::new(false, false, true),
        );
        r
    }

    /// Queries a `HostObject`'s dynamic `has` + `get` hooks to synthesize an
    /// own property descriptor for `Object.hasOwn`, `hasOwnProperty`, and
    /// `Object.getOwnPropertyDescriptor` when `key` is not in the ordinary shape.
    pub fn host_own_property_descriptor(
        &mut self,
        obj_ref: GcRef,
        data: HostObjectData,
        key: SymId,
    ) -> JsResult<Option<JsValue>> {
        if self
            .heap
            .get_object(obj_ref)
            .lookup_prop(&self.shapes, key)
            .is_some()
        {
            return Ok(None);
        }
        let ops = match self.host_classes.get(data.class_id.0 as usize) {
            Some(c) => *c,
            None => return Ok(None),
        };
        let obj_val = JsValue::from_object(obj_ref);
        let saved = self.shadow.sp();
        self.root_push(obj_val)?;
        let res = (|| -> JsResult<Option<JsValue>> {
            if let Some(gop_fn) = ops.get_own_property {
                match gop_fn(self, obj_ref, data.payload, key)? {
                    HostPropResult::Handled(None) => return Ok(None),
                    HostPropResult::Handled(Some(desc)) => {
                        self.root_push(desc.value)?;
                        let d = self.alloc_ordinary_object();
                        let dr = d.as_object_ref().unwrap();
                        self.define_own_data_property(
                            dr,
                            SYM_VALUE,
                            desc.value,
                            PropertyAttrs::DATA_DEFAULT,
                        );
                        self.define_own_data_property(
                            dr,
                            SYM_WRITABLE,
                            JsValue::from_bool(desc.writable),
                            PropertyAttrs::DATA_DEFAULT,
                        );
                        self.define_own_data_property(
                            dr,
                            SYM_ENUMERABLE,
                            JsValue::from_bool(desc.enumerable),
                            PropertyAttrs::DATA_DEFAULT,
                        );
                        self.define_own_data_property(
                            dr,
                            SYM_CONFIGURABLE,
                            JsValue::from_bool(desc.configurable),
                            PropertyAttrs::DATA_DEFAULT,
                        );
                        return Ok(Some(d));
                    }
                    HostPropResult::NotHandled => {}
                }
            }
            let Some(has_fn) = ops.has else {
                return Ok(None);
            };
            let present = match has_fn(self, obj_ref, data.payload, key)? {
                HostPropResult::Handled(b) => b,
                HostPropResult::NotHandled => false,
            };
            if !present {
                return Ok(None);
            }
            let val = if let Some(get_fn) = ops.get {
                match get_fn(self, obj_ref, data.payload, key, obj_val)? {
                    HostPropResult::Handled(v) => v,
                    HostPropResult::NotHandled => JsValue::UNDEFINED,
                }
            } else {
                JsValue::UNDEFINED
            };
            self.root_push(val)?;
            let d = self.alloc_ordinary_object();
            let dr = d.as_object_ref().unwrap();
            self.define_own_data_property(dr, SYM_VALUE, val, PropertyAttrs::DATA_DEFAULT);
            self.define_own_data_property(
                dr,
                SYM_WRITABLE,
                JsValue::TRUE,
                PropertyAttrs::DATA_DEFAULT,
            );
            self.define_own_data_property(
                dr,
                SYM_ENUMERABLE,
                JsValue::TRUE,
                PropertyAttrs::DATA_DEFAULT,
            );
            self.define_own_data_property(
                dr,
                SYM_CONFIGURABLE,
                JsValue::TRUE,
                PropertyAttrs::DATA_DEFAULT,
            );
            Ok(Some(d))
        })();
        self.shadow.pop_to(saved);
        res
    }

    /// Installs runtime-wide external GC and script checkpoint hooks.
    pub fn set_host_hooks(&mut self, hooks: HostRuntimeHooks) {
        self.host_hooks = hooks;
    }

    /// Runs the registered host checkpoint hook (non-re-entrantly).
    pub fn run_checkpoint(&mut self) -> JsResult<()> {
        if self.in_checkpoint {
            return Ok(());
        }
        let Some(cb) = self.host_hooks.on_checkpoint else {
            return Ok(());
        };
        self.in_checkpoint = true;
        let res = cb(self);
        self.in_checkpoint = false;
        res
    }

    pub fn alloc_realm_export(&mut self, target: GcRef) -> u32 {
        if let Some(slot) = self.realm_export_free.pop() {
            self.realm_exports[slot as usize] = Some(target);
            slot
        } else {
            let slot = self.realm_exports.len() as u32;
            self.realm_exports.push(Some(target));
            slot
        }
    }

    pub fn free_realm_export(&mut self, slot: u32) {
        if let Some(entry) = self.realm_exports.get_mut(slot as usize)
            && entry.take().is_some()
        {
            self.realm_export_free.push(slot);
        }
    }

    /// Reclaims any parent `realm_exports` slots whose `ParentRealmFn` wrappers
    /// were swept in child realm `child`.
    pub fn reclaim_child_parent_exports(&mut self, child: &mut Runtime) {
        for slot in child.heap.dead_wrapped_parent_fns.drain(..) {
            if let Some(pos) = child.parent_export_slots.iter().position(|&s| s == slot) {
                child.parent_export_slots.swap_remove(pos);
            }
            self.free_realm_export(slot);
        }
    }

    /// Runs a full mark-sweep garbage collection from all precise roots
    /// (shadow stack, realm intrinsics, global object, global lexical bindings,
    /// live scripts' constant string pools, and pending exception), returning
    /// freed object count.
    pub fn gc_collect(&mut self) -> usize {
        self.gc_collect_with_extra(&[], &[])
    }

    pub(super) fn gc_collect_with_extra(
        &mut self,
        extra_vals: &[JsValue],
        extra_refs: &[GcRoot],
    ) -> usize {
        let mut roots = Vec::with_capacity(
            self.shadow.sp()
                + self.global_lex_cells.len()
                + self.vm_active_lex.as_ref().map_or(0, HashMap::len)
                + extra_vals.len()
                + extra_refs.len()
                + 128,
        );
        roots.push(GcRoot::Object(self.global_obj));
        self.intrinsics.trace_roots(&mut roots);
        if let Some(r) = self.pending_exception.as_gc_root() {
            roots.push(r);
        }
        self.shadow.for_each_active(|v| {
            if let Some(r) = v.as_gc_root() {
                roots.push(r);
            }
        });
        for cell in &self.global_lex_cells {
            if let Some(r) = cell.val.as_gc_root() {
                roots.push(r);
            }
        }
        if let Some(ref vm_lex) = self.vm_active_lex {
            for &(v, _) in vm_lex.values() {
                if let Some(r) = v.as_gc_root() {
                    roots.push(r);
                }
            }
        }
        for script in self.scripts.iter().flatten() {
            roots.extend(script.funcs.iter().map(|f| GcRoot::String(f.name_str)));
            roots.extend(script.const_strings.iter().copied().map(GcRoot::String));
            roots.extend(script.const_bigints.iter().copied().map(GcRoot::BigInt));
            for (cooked, raw, cached) in &script.template_sites {
                for &r in cooked.iter().flatten() {
                    roots.push(GcRoot::String(r));
                }
                roots.extend(raw.iter().copied().map(GcRoot::String));
                if let Some(c) = *cached {
                    roots.push(GcRoot::Object(c));
                }
            }
            for &(env_r, _) in &script.import_cells {
                roots.push(GcRoot::Env(env_r));
            }
            roots.extend(script.import_namespaces.iter().copied().map(GcRoot::Object));
            if let Some(m) = script.module_meta {
                roots.push(GcRoot::Object(m));
            }
        }
        for rec in self.module_records.values() {
            if let Some(e) = rec.env {
                roots.push(GcRoot::Env(e));
            }
            if let Some(ns) = rec.namespace_obj {
                roots.push(GcRoot::Object(ns));
            }
            if let Some(m) = rec.meta_obj {
                roots.push(GcRoot::Object(m));
            }
            if let Some(err) = rec.error.as_gc_root() {
                roots.push(err);
            }
        }
        for &nt in &self.new_target_stack {
            if let Some(r) = nt.as_gc_root() {
                roots.push(r);
            }
        }
        for &r in self.realm_exports.iter().flatten() {
            roots.push(GcRoot::Object(r));
        }
        if !self.wasm_externrefs.is_empty() {
            if let Ok(live_ids) = crate::host::host_wasm_externref_live_ids() {
                let mut live_set: HashSet<u64> = live_ids.into_iter().collect();
                live_set.extend(self.wasm_externref_pins.iter().copied());
                for (idx, slot) in self.wasm_externrefs.iter_mut().enumerate() {
                    if let Some(v) = *slot {
                        let id = (idx as u64) + 1;
                        if live_set.contains(&id) {
                            if let Some(r) = v.as_gc_root() {
                                roots.push(r);
                            }
                        } else {
                            self.wasm_externref_index.remove(&v.to_bits());
                            *slot = None;
                            self.wasm_externref_free.push(idx as u32);
                        }
                    }
                }
            } else {
                for v in self.wasm_externrefs.iter().flatten() {
                    if let Some(r) = v.as_gc_root() {
                        roots.push(r);
                    }
                }
            }
        }
        for job in &self.microtasks {
            match job {
                Microtask::Reaction { reaction, argument } => {
                    match reaction.target {
                        crate::gc::PromiseTarget::Direct(child) => {
                            roots.push(GcRoot::Object(child));
                        }
                        crate::gc::PromiseTarget::Capability { resolve, reject } => {
                            if let Some(r) = resolve.as_gc_root() {
                                roots.push(r);
                            }
                            if let Some(r) = reject.as_gc_root() {
                                roots.push(r);
                            }
                        }
                    }
                    if let Some(r) = reaction.handler.as_gc_root() {
                        roots.push(r);
                    }
                    if let Some(r) = argument.as_gc_root() {
                        roots.push(r);
                    }
                }
                Microtask::ThenableJob {
                    promise,
                    thenable,
                    then_fn,
                } => {
                    roots.push(GcRoot::Object(*promise));
                    if let Some(r) = thenable.as_gc_root() {
                        roots.push(r);
                    }
                    if let Some(r) = then_fn.as_gc_root() {
                        roots.push(r);
                    }
                }
                Microtask::Callback(cb) => {
                    if let Some(r) = cb.as_gc_root() {
                        roots.push(r);
                    }
                }
                Microtask::FinalizationCleanup(fr) => {
                    roots.push(GcRoot::Object(*fr));
                }
            }
        }
        for &wk in &self.kept_objects {
            if let WeakKey::Object(r) = wk {
                roots.push(GcRoot::Object(r));
            }
        }
        for w in &self.async_waiters {
            roots.push(GcRoot::Object(w.buffer));
            if let Some(r) = w.resolve_fn.as_gc_root() {
                roots.push(r);
            }
        }
        for t in &self.timers {
            if let Some(r) = t.callback.as_gc_root() {
                roots.push(r);
            }
            for &a in &t.args {
                if let Some(r) = a.as_gc_root() {
                    roots.push(r);
                }
            }
        }
        for &v in extra_vals {
            if let Some(r) = v.as_gc_root() {
                roots.push(r);
            }
        }
        roots.extend_from_slice(extra_refs);
        if let Some(node) = &self.node {
            node.trace_roots(&mut roots);
        }
        if let Some(on_gc_trace) = self.host_hooks.on_gc_trace {
            let mut tracer = HostTracer::new(&mut roots);
            on_gc_trace(&mut tracer);
        }
        let freed = self.heap.collect(&roots, &self.host_classes);
        self.bump_proto_epoch();
        let dead_hosts = std::mem::take(&mut self.heap.dead_host_objects);
        for data in dead_hosts {
            if let Some(finalize) = self
                .host_classes
                .get(data.class_id.0 as usize)
                .and_then(|c| c.finalize)
            {
                finalize(data.class_id, data.payload);
            }
        }
        if let Some(on_sweep_done) = self.host_hooks.on_gc_sweep_done {
            on_sweep_done();
        }
        let pending_frs: Vec<GcRef> =
            std::mem::take(&mut self.heap.pending_finalization_registries);
        for fr_ref in pending_frs {
            let already_queued = self
                .microtasks
                .iter()
                .any(|m| matches!(m, Microtask::FinalizationCleanup(r) if *r == fr_ref));
            if !already_queued {
                self.microtasks
                    .push_back(Microtask::FinalizationCleanup(fr_ref));
            }
        }
        // Release child-realm export slots for swept `WrappedRealmFn` wrappers.
        // If a live child realm is temporarily `.take()`n out on the Rust call
        // stack, retain the slot and free it on the next GC once restored.
        let dead_child_fns: Vec<(u32, u32)> = std::mem::take(&mut self.heap.dead_wrapped_child_fns);
        for (realm_id, export_slot) in dead_child_fns {
            if let Some(Some(child)) = self.shadow_realms.get_mut(realm_id as usize) {
                child.free_realm_export(export_slot);
            } else if (realm_id as usize) < self.shadow_realms.len()
                && !self.shadow_realm_free.contains(&realm_id)
            {
                self.heap
                    .dead_wrapped_child_fns
                    .push((realm_id, export_slot));
            }
        }
        // Reclaim dead `ParentRealmFn` slots from surviving child realms.
        let mut parent_slots_to_free = Vec::new();
        for child in self.shadow_realms.iter_mut().flatten() {
            for slot in child.heap.dead_wrapped_parent_fns.drain(..) {
                if let Some(pos) = child.parent_export_slots.iter().position(|&s| s == slot) {
                    child.parent_export_slots.swap_remove(pos);
                }
                parent_slots_to_free.push(slot);
            }
        }
        for slot in parent_slots_to_free {
            self.free_realm_export(slot);
        }
        // Drop unreachable `ShadowRealm` child runtimes and free all parent slots they held.
        let dead_realms: Vec<u32> = std::mem::take(&mut self.heap.dead_shadow_realms);
        for realm_id in dead_realms {
            if let Some(entry) = self.shadow_realms.get_mut(realm_id as usize)
                && let Some(child) = entry.take()
            {
                for &slot in &child.parent_export_slots {
                    self.free_realm_export(slot);
                }
                drop(child);
                self.shadow_realm_free.push(realm_id);
            }
        }
        let dead_cbs: Vec<u32> = std::mem::take(&mut self.heap.dead_wasm_import_callbacks);
        for cb_id in dead_cbs {
            self.wasm_import_callbacks.remove(&cb_id);
        }
        self.wasm_funcref_wrappers
            .retain(|_, &mut r| self.heap.is_object_live(r));
        self.wasm_modules
            .retain(|_, &mut r| self.heap.is_object_live(r));
        self.wasm_host_memories
            .retain(|_, &mut r| self.heap.is_object_live(r));
        self.wasm_host_tables
            .retain(|_, &mut r| self.heap.is_object_live(r));
        self.wasm_host_globals
            .retain(|_, &mut r| self.heap.is_object_live(r));
        if let Some(node) = self.node.as_mut() {
            node.vm_lex_envs
                .retain(|&sandbox_ref, _| self.heap.is_object_live(sandbox_ref));
        }
        self.unload_dead_scripts();
        freed
    }

    /// Installs `script` at `script_id` and updates `script_ic_ptrs` /
    /// `fast_ic_ptrs` so inline compiled JS property ICs resolve its `fast_ics`.
    pub fn register_script(&mut self, script_id: u32, script: CompiledScript) {
        let idx = script_id as usize;
        if self.scripts.len() <= idx {
            self.scripts.resize(idx + 1, None);
        }
        if self.script_ic_ptrs.len() <= idx {
            self.script_ic_ptrs.resize(idx + 1, 0);
        }
        let ic_ptr = if script.fast_ics.is_empty() {
            0
        } else {
            script.fast_ics.as_ptr() as usize as u32
        };
        self.scripts[idx] = Some(script);
        self.script_ic_ptrs[idx] = ic_ptr;
        self.fast_ic_ptrs = self.script_ic_ptrs.as_ptr() as usize as u32;
    }

    /// Clears `script_id` from `scripts` and zeroes its `script_ic_ptrs` entry.
    pub fn unregister_script(&mut self, script_id: u32) -> Option<CompiledScript> {
        let idx = script_id as usize;
        if idx < self.script_ic_ptrs.len() {
            self.script_ic_ptrs[idx] = 0;
        }
        self.scripts.get_mut(idx).and_then(Option::take)
    }

    /// Registers one dynamic script awaiting Tier-2 Cranelift promotion.
    #[inline]
    pub fn inc_unoptimized_scripts(&mut self) {
        self.unoptimized_scripts = self.unoptimized_scripts.saturating_add(1);
        self.fast_call_disabled = self.fast_call_disabled.saturating_add(1);
    }

    /// Marks one dynamic script as promoted or unloaded.
    #[inline]
    pub fn dec_unoptimized_scripts(&mut self) {
        if self.unoptimized_scripts > 0 {
            self.unoptimized_scripts -= 1;
            self.fast_call_disabled = self.fast_call_disabled.saturating_sub(1);
        }
    }

    /// Unloads dynamically compiled script modules that are neither on the active
    /// call stack nor referenced by any live compiled JS closure.
    pub fn unload_dead_scripts(&mut self) {
        if self.scripts.is_empty() {
            return;
        }
        let mut live_ids = Vec::new();
        self.heap.collect_live_script_ids(&mut live_ids);
        live_ids.extend_from_slice(&self.active_scripts);
        live_ids.sort_unstable();
        live_ids.dedup();
        // Transitively keep compiled lazy children of live parent scripts alive
        // so inner closures created repeatedly by a live outer function stay
        // warm across GC cycles and unload automatically once the parent dies.
        let mut cursor = 0;
        while cursor < live_ids.len() {
            let sid = live_ids[cursor];
            cursor += 1;
            if let Some(script) = self.scripts.get(sid as usize).and_then(|s| s.as_ref()) {
                for lf in &script.lazy_funcs {
                    if let Some(c) = lf.compiled
                        && !live_ids.contains(&c.child_script_id)
                    {
                        live_ids.push(c.child_script_id);
                    }
                }
            }
        }
        live_ids.sort_unstable();
        live_ids.dedup();

        let mut unloaded_unopt = 0u32;
        for (idx, slot) in self.scripts.iter_mut().enumerate() {
            let sid = idx as u32;
            if let Some(script) = slot
                && live_ids.binary_search(&sid).is_err()
            {
                if script.hotness < script.tier_up_threshold {
                    unloaded_unopt = unloaded_unopt.saturating_add(1);
                }
                let _ = host_module_unload(script.mod_id);
                *slot = None;
                if idx < self.script_ic_ptrs.len() {
                    self.script_ic_ptrs[idx] = 0;
                }
            }
        }
        for _ in 0..unloaded_unopt {
            self.dec_unoptimized_scripts();
        }
    }

    pub fn alloc_string(&mut self, s: impl Into<crate::js_string::JsString>) -> JsValue {
        self.maybe_gc();
        JsValue::from_string(self.heap.alloc_string(s))
    }

    pub fn alloc_bigint(&mut self, b: crate::bigint::JsBigInt) -> JsValue {
        self.maybe_gc();
        JsValue::from_bigint(self.heap.alloc_bigint(b))
    }

    pub fn alloc_ordinary_object(&mut self) -> JsValue {
        JsValue::from_object(self.alloc_ordinary_ref())
    }

    /// Allocates a new ordinary JS object inheriting from `Object.prototype` and returns its [`GcRef`].
    pub fn alloc_ordinary_ref(&mut self) -> GcRef {
        self.maybe_gc();
        self.heap
            .alloc_object(JsObject::new_ordinary(Some(self.intrinsics.object_proto)))
    }

    /// Invalidates all prototype-chain and shape-transition property ICs.
    #[inline]
    pub fn bump_proto_epoch(&mut self) {
        self.proto_epoch = self.proto_epoch.wrapping_add(1);
        if self.proto_epoch == 0 {
            self.proto_epoch = 1;
        }
    }

    /// Clears `fast_math_valid` whenever `Math` or `globalThis.Math` (or their
    /// prototype chain) is mutated, deleted, or redefined.
    #[inline]
    pub fn note_obj_mutated(&mut self, obj_ref: GcRef, key: Option<SymId>) {
        if self.math_intact
            && (obj_ref == self.intrinsics.math_obj
                || (obj_ref == self.global_obj && key.is_none_or(|k| k == crate::intern::SYM_MATH)))
        {
            self.fast_math_valid = 0;
            self.math_intact = false;
        }
        if obj_ref == self.intrinsics.array_proto || obj_ref == self.intrinsics.object_proto {
            self.fast_array_proto = crate::gc::FAST_BUILTIN_INVALID;
        }
        if obj_ref == self.intrinsics.string_proto || obj_ref == self.intrinsics.object_proto {
            self.fast_string_valid = 0;
        }
        if obj_ref == self.intrinsics.map_proto || obj_ref == self.intrinsics.object_proto {
            self.fast_map_proto = crate::gc::FAST_BUILTIN_INVALID;
        }
        if obj_ref == self.intrinsics.set_proto || obj_ref == self.intrinsics.object_proto {
            self.fast_set_proto = crate::gc::FAST_BUILTIN_INVALID;
        }
        if obj_ref == self.intrinsics.promise_proto
            || obj_ref == self.intrinsics.promise_ctor
            || obj_ref == self.intrinsics.object_proto
        {
            self.fast_promise_proto = crate::gc::FAST_BUILTIN_INVALID;
        }
    }

    /// Updates `obj_ref`'s prototype pointer, marks `proto` as a prototype, and
    /// bumps `proto_epoch` when `obj_ref` itself is already on a prototype chain
    /// (so constructing subclasses like `new Buffer(...)` never invalidates global ICs).
    #[inline]
    pub fn set_object_proto(&mut self, obj_ref: GcRef, proto: Option<GcRef>) {
        self.note_obj_mutated(obj_ref, None);
        let was_proto = self.heap.get_object(obj_ref).is_proto;
        if let Some(p) = proto {
            self.heap.get_object_mut(p).is_proto = true;
        }
        self.heap.get_object_mut(obj_ref).set_proto_raw(proto);
        if was_proto {
            self.bump_proto_epoch();
        }
    }

    pub fn alloc_object_with_proto(&mut self, proto: Option<GcRef>) -> GcRef {
        if let Some(p) = proto {
            self.maybe_gc_with_extra(&[], &[GcRoot::Object(p)]);
        } else {
            self.maybe_gc();
        }
        self.heap.alloc_object(JsObject::new_ordinary(proto))
    }

    pub fn alloc_array(&mut self, elems: Vec<JsValue>) -> JsValue {
        JsValue::from_object(self.alloc_array_ref(elems))
    }

    /// Allocates a new JS `Array` inheriting from `Array.prototype` and returns its [`GcRef`].
    pub fn alloc_array_ref(&mut self, elems: Vec<JsValue>) -> GcRef {
        self.maybe_gc_with_extra(&elems, &[]);
        self.heap.alloc_object(JsObject::new_array(
            Some(self.intrinsics.array_proto),
            elems,
        ))
    }

    /// Allocates an empty boxed-mode JS `Array` pre-reserved for `cap` non-numeric
    /// elements (such as strings), avoiding an `i32 -> boxed` mode transition.
    pub fn alloc_boxed_array_with_capacity(&mut self, cap: usize) -> JsValue {
        self.maybe_gc();
        let mut obj = JsObject::new_array(Some(self.intrinsics.array_proto), Vec::new());
        obj.kind = ObjectKind::Array(crate::gc::JsArray::from_boxed_vec(Vec::with_capacity(cap)));
        let r = self.heap.alloc_object(obj);
        self.heap.charge_bytes(cap.saturating_mul(8));
        JsValue::from_object(r)
    }

    pub fn alloc_env(&mut self, parent: Option<GcRef>, count: usize) -> GcRef {
        if let Some(p) = parent {
            self.maybe_gc_with_extra(&[], &[GcRoot::Env(p)]);
        } else {
            self.maybe_gc();
        }
        self.heap
            .alloc_env(JsEnv::new(parent, vec![JsValue::EMPTY; count]))
    }

    pub fn alloc_native_fn(
        &mut self,
        name: &str,
        func: NativeFn,
        arity: u32,
        is_constructor: bool,
    ) -> GcRef {
        let name_sym = self.interner.intern(name);
        let fn_ref = self.heap.alloc_object(JsObject::new_function(
            Some(self.intrinsics.function_proto),
            JsFunction::Native {
                func,
                arity,
                is_constructor,
                name: name_sym,
            },
        ));
        let name_val = JsValue::from_string(self.heap.alloc_string(name.to_owned()));
        self.define_own_data_property(
            fn_ref,
            SYM_LENGTH,
            JsValue::from_number(f64::from(arity)),
            PropertyAttrs::new(false, false, true),
        );
        self.define_own_data_property(
            fn_ref,
            SYM_NAME,
            name_val,
            PropertyAttrs::new(false, false, true),
        );
        fn_ref
    }

    /// Fast-path closure allocator used by `js_rt_make_closure` with pre-interned
    /// `name_sym`, GC-rooted `name_str`, and cached hidden-class shapes (avoiding
    /// `String` clones, interner lookups, string allocations, and shape transitions).
    #[inline]
    pub fn alloc_compiled_fn_meta(
        &mut self,
        script_id: u32,
        meta: CompiledFuncMeta,
        env: Option<GcRef>,
    ) -> GcRef {
        if let Some(e) = env {
            self.maybe_gc_with_extra(&[], &[GcRoot::Env(e)]);
        } else {
            self.maybe_gc();
        }
        let fn_proto = match (meta.is_async, meta.is_generator) {
            (true, true) => self.intrinsics.async_generator_function_proto,
            (true, false) => self.intrinsics.async_function_proto,
            (false, true) => self.intrinsics.generator_function_proto,
            (false, false) => self.intrinsics.function_proto,
        };
        let len_val = JsValue::from_number(f64::from(meta.arity));
        let name_val = JsValue::from_string(meta.name_str);
        let mut flags = 0u8;
        if meta.is_strict {
            flags |= crate::gc::CompiledFnData::FLAG_STRICT;
        }
        if meta.is_arrow {
            flags |= crate::gc::CompiledFnData::FLAG_ARROW;
        }
        if meta.is_generator {
            flags |= crate::gc::CompiledFnData::FLAG_GENERATOR;
        }
        if meta.is_async {
            flags |= crate::gc::CompiledFnData::FLAG_ASYNC;
        }
        if meta.is_constructor && !meta.is_generator && !meta.is_async {
            flags |= crate::gc::CompiledFnData::FLAG_CONSTRUCTOR;
        }
        if meta.has_direct_eval {
            flags |= crate::gc::CompiledFnData::FLAG_HAS_DIRECT_EVAL;
        }
        let (eff_script_id, eff_table_slot, eff_fast_slot, eff_fast_arity) =
            if meta.lazy_idx != u32::MAX {
                let cached = self
                    .scripts
                    .get(script_id as usize)
                    .and_then(|s| s.as_ref())
                    .and_then(|s| s.lazy_funcs.get(meta.lazy_idx as usize))
                    .and_then(|e| e.compiled)
                    .filter(|c| {
                        self.scripts
                            .get(c.child_script_id as usize)
                            .and_then(|s| s.as_ref())
                            .is_some_and(|s| s.mod_id == c.mod_id)
                    });
                if let Some(c) = cached {
                    if c.has_direct_eval {
                        flags |= crate::gc::CompiledFnData::FLAG_HAS_DIRECT_EVAL;
                    }
                    (
                        c.child_script_id,
                        c.table_slot,
                        c.fast_table_slot,
                        c.fast_arity,
                    )
                } else {
                    flags |= crate::gc::CompiledFnData::FLAG_LAZY;
                    (script_id, meta.lazy_idx, u32::MAX, 0xFF)
                }
            } else {
                (
                    script_id,
                    meta.table_slot,
                    meta.fast_table_slot,
                    meta.fast_arity,
                )
            };
        let mut fn_obj = JsObject::new_function(
            Some(fn_proto),
            JsFunction::Compiled(crate::gc::CompiledFnData {
                script_id: eff_script_id,
                table_slot: eff_table_slot,
                env_raw: env.map_or(u32::MAX, |r| r.0),
                fast_table_slot: eff_fast_slot,
                arity: meta.arity.min(u32::from(u16::MAX)) as u16,
                fast_arity: eff_fast_arity,
                flags,
                name: meta.name_sym,
            }),
        );
        if meta.is_generator {
            let gen_proto_base = if meta.is_async {
                self.intrinsics.async_generator_proto
            } else {
                self.intrinsics.generator_proto
            };
            let gen_proto_obj = self
                .heap
                .alloc_object(JsObject::new_ordinary(Some(gen_proto_base)));
            fn_obj.shape = self.intrinsics.fn_len_name_proto_shape;
            fn_obj.slots = crate::gc::PropSlots::from_inline3(
                len_val,
                name_val,
                JsValue::from_object(gen_proto_obj),
            );
            self.heap.alloc_object(fn_obj)
        } else if meta.is_constructor && !meta.is_async {
            fn_obj.shape = self.intrinsics.fn_len_name_proto_shape;
            fn_obj.slots =
                crate::gc::PropSlots::from_inline3(len_val, name_val, JsValue::UNDEFINED);
            let fn_ref = self.heap.alloc_object(fn_obj);
            let mut proto_obj = JsObject::new_ordinary(Some(self.intrinsics.object_proto));
            proto_obj.shape = self.intrinsics.proto_ctor_shape;
            proto_obj.slots = crate::gc::PropSlots::from_inline1(JsValue::from_object(fn_ref));
            let proto_ref = self.heap.alloc_object(proto_obj);
            self.heap.get_object_mut(fn_ref).slots[2] = JsValue::from_object(proto_ref);
            fn_ref
        } else {
            fn_obj.shape = self.intrinsics.fn_len_name_shape;
            fn_obj.slots = crate::gc::PropSlots::from_inline2(len_val, name_val);
            self.heap.alloc_object(fn_obj)
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn alloc_compiled_fn(
        &mut self,
        script_id: u32,
        table_slot: u32,
        arity: u32,
        env: Option<GcRef>,
        is_arrow: bool,
        is_constructor: bool,
        is_strict: bool,
        is_generator: bool,
        is_async: bool,
        name: &str,
    ) -> GcRef {
        if let Some(e) = env {
            self.maybe_gc_with_extra(&[], &[GcRoot::Env(e)]);
        } else {
            self.maybe_gc();
        }
        let name_sym = self.interner.intern(name);
        let name_str = self.heap.alloc_string(name.to_owned());
        let meta = CompiledFuncMeta {
            table_slot,
            fast_table_slot: u32::MAX,
            fast_arity: 0xFF,
            arity,
            is_arrow,
            is_constructor,
            is_strict,
            is_generator,
            is_async,
            has_direct_eval: false,
            lazy_idx: u32::MAX,
            name_sym,
            name_str,
        };
        let mut rt = self.inhibit_gc();
        rt.alloc_compiled_fn_meta(script_id, meta, env)
    }

    pub fn alloc_error(&mut self, proto: GcRef, name: &str, message: &str) -> JsValue {
        let name_sym = self.interner.intern(name);
        let mut obj = JsObject::new_ordinary(Some(proto));
        obj.kind = ObjectKind::Error { name: name_sym };
        let err_ref = self.heap.alloc_object(obj);
        if !message.is_empty() {
            let msg_val = JsValue::from_string(self.heap.alloc_string(message.to_owned()));
            self.define_own_data_property(
                err_ref,
                SYM_MESSAGE,
                msg_val,
                PropertyAttrs::METHOD_DEFAULT,
            );
        }
        JsValue::from_object(err_ref)
    }

    pub fn alloc_aggregate_error(&mut self, errors_arr: JsValue, message: &str) -> JsValue {
        let mut rt = self.inhibit_gc();
        let proto = rt.intrinsics.aggregate_error_proto;
        let err = rt.alloc_error(proto, "AggregateError", message);
        if let Some(err_ref) = err.as_object_ref() {
            let sym_errors = rt.interner.intern("errors");
            rt.define_own_data_property(
                err_ref,
                sym_errors,
                errors_arr,
                PropertyAttrs::METHOD_DEFAULT,
            );
        }
        err
    }

    // -----------------------------------------------------------------------
    // Exception helpers
    // -----------------------------------------------------------------------

    #[inline]
    pub fn throw_value(&mut self, val: JsValue) {
        self.pending_exception = val;
    }

    pub fn throw_error(&mut self, proto: GcRef, name: &str, msg: &str) {
        let err = self.alloc_error(proto, name, msg);
        self.pending_exception = err;
    }

    pub fn throw_type_error(&mut self, msg: &str) {
        self.throw_error(self.intrinsics.type_error_proto, "TypeError", msg);
    }

    pub fn throw_reference_error(&mut self, msg: &str) {
        self.throw_error(self.intrinsics.reference_error_proto, "ReferenceError", msg);
    }

    pub fn throw_syntax_error(&mut self, msg: &str) {
        self.throw_error(self.intrinsics.syntax_error_proto, "SyntaxError", msg);
    }

    pub fn throw_range_error(&mut self, msg: &str) {
        self.throw_error(self.intrinsics.range_error_proto, "RangeError", msg);
    }

    pub fn throw_compile_error(&mut self, err: &crate::error::CompileError) {
        match err.kind {
            crate::error::CompileErrorKind::Syntax => self.throw_syntax_error(&err.message),
            crate::error::CompileErrorKind::Range => self.throw_range_error(&err.message),
            crate::error::CompileErrorKind::Internal => {
                self.throw_error(self.intrinsics.error_proto, "Error", &err.message);
            }
        }
    }

    #[inline]
    pub fn err_type<T>(&mut self, msg: &str) -> JsResult<T> {
        self.throw_type_error(msg);
        Err(JsThrow)
    }

    #[inline]
    pub fn err_range<T>(&mut self, msg: &str) -> JsResult<T> {
        self.throw_range_error(msg);
        Err(JsThrow)
    }

    #[inline]
    pub fn err_syntax<T>(&mut self, msg: &str) -> JsResult<T> {
        self.throw_syntax_error(msg);
        Err(JsThrow)
    }

    #[inline]
    pub fn err_reference<T>(&mut self, msg: &str) -> JsResult<T> {
        self.throw_reference_error(msg);
        Err(JsThrow)
    }

    pub fn take_exception(&mut self) -> JsValue {
        let v = self.pending_exception;
        self.pending_exception = JsValue::UNDEFINED;
        v
    }
}
