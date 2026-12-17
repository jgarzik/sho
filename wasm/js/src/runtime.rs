//! Core ECMAScript runtime: realm intrinsics, tracing GC root management,
//! prototype/descriptor property semantics, coercions, operators, and calls.

use std::collections::VecDeque;

use crate::builtins;
use crate::ext::{
    HostClassId, HostClassOps, HostFnCallback, HostFnId, HostObjectData, HostPropResult,
    HostRuntimeHooks, HostTracer,
};
use crate::fxhash::{FxHashMap as HashMap, FxHashSet as HashSet};
use crate::gc::{
    AsyncFrameData, AsyncFromSyncIterData, AsyncGenRequest, AsyncGenState, AsyncGeneratorData,
    DICT_MODE_THRESHOLD, GenResumeKind, GenStatus, GeneratorData, Heap, JsEnv, JsFunction,
    JsObject, NativeFn, ObjectKind, PrivateKind, PrivateNameData, PrivateStorage, PromiseData,
    PromiseFinallyThunkData, PromiseReaction, PromiseState, PropertyAttrs, RegExpData, ShadowStack,
    ShapeTable, SuspendKind, WeakKey,
};
use crate::host::{call_compiled_js, host_module_unload};
use crate::intern::{
    FIRST_USER_SYMBOL_ID, Interner, SYM_CONFIGURABLE, SYM_CONSTRUCTOR, SYM_DONE, SYM_ENUMERABLE,
    SYM_GET, SYM_LAST_INDEX, SYM_LENGTH, SYM_MESSAGE, SYM_NAME, SYM_NEXT, SYM_PROTO, SYM_PROTOTYPE,
    SYM_RETURN, SYM_SET, SYM_THEN, SYM_THROW, SYM_TO_STRING, SYM_VALUE, SYM_VALUE_OF,
    SYM_WK_ASYNC_ITERATOR, SYM_WK_HAS_INSTANCE, SYM_WK_ITERATOR, SYM_WK_MATCH, SYM_WK_SPECIES,
    SYM_WK_TO_PRIMITIVE, SYM_WRITABLE, WELL_KNOWN_SYMBOLS,
};
use crate::js_string::JsString;
use crate::value::{
    GcRef, GcRoot, JsResult, JsThrow, JsValue, SymId, TAG_BIGINT, TAG_BOOL, TAG_EMPTY, TAG_NULL,
    TAG_OBJECT, TAG_STRING, TAG_SYMBOL, TAG_UNDEFINED, format_number, number_to_array_index,
    parse_array_index_str, string_to_number, to_int32, to_uint32,
};

const MAX_CALL_DEPTH: usize = 128;
const MAX_MICROTASKS_PER_TURN: usize = 100_000;
pub const MAX_ITER_ELEMS: usize = 1_000_000;

/// Callback invoked by indirect `eval(...)` and `Function(...)` to compile and
/// execute JavaScript source dynamically via `sho.ring_enter`.
pub type EvalCompilerFn = fn(&mut Runtime, &str, bool) -> JsResult<JsValue>;

/// Callback invoked by direct `eval(...)` with the caller's live lexical `JsEnv`,
/// strict-mode flag, and `this` binding.
pub type DirectEvalCompilerFn =
    fn(&mut Runtime, &str, Option<GcRef>, bool, JsValue) -> JsResult<JsValue>;

/// Per-function metadata emitted alongside a compiled JS-to-WASM script module.
#[derive(Clone, Debug)]
pub struct CompiledFuncMeta {
    pub table_slot: u32,
    pub arity: u32,
    pub is_arrow: bool,
    pub is_constructor: bool,
    pub is_strict: bool,
    pub is_generator: bool,
    pub is_async: bool,
    pub name: String,
}

/// Per-site tagged template literal pool entry: `(cooked_strings, raw_strings, cached_frozen_obj)`.
pub type TemplateSiteEntry = (Vec<Option<GcRef>>, Vec<GcRef>, Option<GcRef>);

/// Active dynamically compiled JS-to-WASM script registered in this realm.
#[derive(Clone, Debug)]
pub struct CompiledScript {
    pub mod_id: u32,
    pub funcs: Vec<CompiledFuncMeta>,
    /// Per-script GC-rooted string literal pool (released automatically on unload).
    pub const_strings: Vec<GcRef>,
    /// Per-script GC-rooted BigInt literal pool (released automatically on unload).
    pub const_bigints: Vec<GcRef>,
    /// Per-script GC-rooted tagged template literal sites (cached frozen objects).
    pub template_sites: Vec<TemplateSiteEntry>,
    /// Optional `JsEnv` variable-name metadata tables for functions containing direct `eval`.
    pub env_metas: Vec<Vec<(SymId, bool)>>,
    /// Live ES module import binding cells `(exporting_env, slot)` (GC-rooted).
    pub import_cells: Vec<(GcRef, u32)>,
    /// Local names corresponding 1:1 to `import_cells` (used by direct `eval` inside modules).
    pub import_names: Vec<String>,
    /// Cached ES module namespace objects for `import * as ns` (GC-rooted).
    pub import_namespaces: Vec<GcRef>,
    /// Local names corresponding 1:1 to `import_namespaces` (used by direct `eval` inside modules).
    pub import_ns_names: Vec<String>,
    /// Cached `import.meta` object for this module (GC-rooted).
    pub module_meta: Option<GcRef>,
    /// Canonical module specifier for lexical dynamic `import()` resolution.
    pub module_specifier: Option<String>,
}

/// Target of an ES module export entry.
#[derive(Clone, Debug)]
pub enum ModuleExportTarget {
    Local { slot: u32 },
    Indirect { module: String, export_name: String },
    Namespace { module: String },
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ModuleStatus {
    Unlinked,
    Linking,
    Linked,
    Evaluating,
    Evaluated,
    Errored,
}

/// Realm-cached ES module record (GC-rooted via `Runtime::module_records`).
#[derive(Clone, Debug)]
pub struct ModuleRecord {
    pub specifier: String,
    pub status: ModuleStatus,
    pub env: Option<GcRef>,
    pub exports: Vec<(String, ModuleExportTarget)>,
    pub star_exports: Vec<String>,
    pub deps: Vec<String>,
    pub namespace_obj: Option<GcRef>,
    pub meta_obj: Option<GcRef>,
    pub error: JsValue,
    pub script_id: Option<u32>,
    pub entry_slot: Option<u32>,
}

/// Preferred-type hint for ECMA-262 `ToPrimitive(input, preferredType)`.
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
    pub heap: Heap,
    pub shapes: ShapeTable,
    pub interner: Interner,
    pub intrinsics: Intrinsics,
    pub global_obj: GcRef,
    pub pending_exception: JsValue,
    pub call_depth: usize,
    pub next_symbol_id: u32,
    pub symbol_descriptions: Vec<Option<String>>,
    /// Global symbol registry (`Symbol.for` / `Symbol.keyFor`).
    pub symbol_registry: HashMap<String, u32>,
    pub symbol_registry_rev: HashMap<u32, String>,
    /// Global lexical bindings (`let` / `const` / `class` declared at top-level
    /// script scope, distinct from `var` properties on `globalThis`).
    pub global_lex: HashMap<SymId, (JsValue, bool)>,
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
    /// Active dynamically compiled JS scripts indexed by `script_id`.
    pub scripts: Vec<Option<CompiledScript>>,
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
    host_hooks: HostRuntimeHooks,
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

    /// Pushes `val` onto the GC shadow stack, throwing a JS `RangeError` on overflow.
    #[inline]
    pub fn root(&mut self, val: JsValue) -> JsResult<usize> {
        self.rt.root_push(val)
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
        let shapes = ShapeTable::new();
        let interner = Interner::new();
        let shadow = ShadowStack::new();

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
        };

        let mut symbol_descriptions = vec![None; FIRST_USER_SYMBOL_ID as usize];
        for &(id, _, desc) in WELL_KNOWN_SYMBOLS {
            symbol_descriptions[id as usize] = Some(desc.to_owned());
        }

        let mut rt = Self {
            heap,
            shapes,
            interner,
            shadow,
            intrinsics,
            global_obj,
            pending_exception: JsValue::UNDEFINED,
            call_depth: 0,
            next_symbol_id: FIRST_USER_SYMBOL_ID,
            symbol_descriptions,
            symbol_registry: HashMap::default(),
            symbol_registry_rev: HashMap::default(),
            global_lex: HashMap::default(),
            microtasks: VecDeque::new(),
            timers: Vec::new(),
            next_timer_id: 1,
            eval_compiler: None,
            direct_eval_compiler: None,
            scripts: Vec::new(),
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
    fn maybe_gc_with_extra(&mut self, extra_vals: &[JsValue], extra_refs: &[GcRoot]) {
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

    /// Opens an RAII [`ShadowScope`] that automatically restores `self.shadow`
    /// to its entry stack pointer on drop (including `?` early returns).
    #[inline]
    pub fn shadow_scope(&mut self) -> ShadowScope<'_> {
        ShadowScope::new(self)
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
            if self.shadow.push(val).is_none() {
                self.throw_range_error("Maximum call stack size exceeded");
                return Err(JsThrow);
            }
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
        if self.shadow.push(obj_val).is_none() {
            self.throw_range_error("Maximum call stack size exceeded");
            return Err(JsThrow);
        }
        let res = (|| -> JsResult<Option<JsValue>> {
            if let Some(gop_fn) = ops.get_own_property {
                match gop_fn(self, obj_ref, data.payload, key)? {
                    HostPropResult::Handled(None) => return Ok(None),
                    HostPropResult::Handled(Some(desc)) => {
                        if self.shadow.push(desc.value).is_none() {
                            self.throw_range_error("Maximum call stack size exceeded");
                            return Err(JsThrow);
                        }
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
            if self.shadow.push(val).is_none() {
                self.throw_range_error("Maximum call stack size exceeded");
                return Err(JsThrow);
            }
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

    fn gc_collect_with_extra(&mut self, extra_vals: &[JsValue], extra_refs: &[GcRoot]) -> usize {
        let mut roots = Vec::with_capacity(
            self.shadow.sp() + self.global_lex.len() + extra_vals.len() + extra_refs.len() + 128,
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
        for &(v, _) in self.global_lex.values() {
            if let Some(r) = v.as_gc_root() {
                roots.push(r);
            }
        }
        for script in self.scripts.iter().flatten() {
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
                    if let Some(r) = reaction.resolve.as_gc_root() {
                        roots.push(r);
                    }
                    if let Some(r) = reaction.reject.as_gc_root() {
                        roots.push(r);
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
        let dead_child_fns: Vec<(u32, u32)> = std::mem::take(&mut self.heap.dead_wrapped_child_fns);
        for (realm_id, export_slot) in dead_child_fns {
            if let Some(Some(child)) = self.shadow_realms.get_mut(realm_id as usize) {
                child.free_realm_export(export_slot);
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

        for (idx, slot) in self.scripts.iter_mut().enumerate() {
            let sid = idx as u32;
            if let Some(script) = slot
                && live_ids.binary_search(&sid).is_err()
            {
                let _ = host_module_unload(script.mod_id);
                *slot = None;
            }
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
        self.maybe_gc();
        let r = self
            .heap
            .alloc_object(JsObject::new_ordinary(Some(self.intrinsics.object_proto)));
        JsValue::from_object(r)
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
        self.maybe_gc_with_extra(&elems, &[]);
        let r = self.heap.alloc_object(JsObject::new_array(
            Some(self.intrinsics.array_proto),
            elems,
        ));
        JsValue::from_object(r)
    }

    pub fn alloc_env(&mut self, parent: Option<GcRef>, count: usize) -> GcRef {
        if let Some(p) = parent {
            self.maybe_gc_with_extra(&[], &[GcRoot::Env(p)]);
        } else {
            self.maybe_gc();
        }
        self.heap.alloc_env(JsEnv {
            parent,
            slots: vec![JsValue::EMPTY; count],
            names: Vec::new(),
            is_var_env: false,
        })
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
        let fn_proto = match (is_async, is_generator) {
            (true, true) => self.intrinsics.async_generator_function_proto,
            (true, false) => self.intrinsics.async_function_proto,
            (false, true) => self.intrinsics.generator_function_proto,
            (false, false) => self.intrinsics.function_proto,
        };
        let fn_ref = self.heap.alloc_object(JsObject::new_function(
            Some(fn_proto),
            JsFunction::Compiled {
                script_id,
                table_slot,
                arity,
                env,
                is_arrow,
                is_constructor: is_constructor && !is_generator && !is_async,
                is_strict,
                is_generator,
                is_async,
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
        if is_generator {
            let gen_proto_base = if is_async {
                self.intrinsics.async_generator_proto
            } else {
                self.intrinsics.generator_proto
            };
            let gen_proto_obj = self
                .heap
                .alloc_object(JsObject::new_ordinary(Some(gen_proto_base)));
            self.define_own_data_property(
                fn_ref,
                SYM_PROTOTYPE,
                JsValue::from_object(gen_proto_obj),
                PropertyAttrs::new(true, false, false),
            );
        } else if is_constructor && !is_async {
            let proto_obj = self
                .heap
                .alloc_object(JsObject::new_ordinary(Some(self.intrinsics.object_proto)));
            self.define_own_data_property(
                proto_obj,
                SYM_CONSTRUCTOR,
                JsValue::from_object(fn_ref),
                PropertyAttrs::METHOD_DEFAULT,
            );
            self.define_own_data_property(
                fn_ref,
                SYM_PROTOTYPE,
                JsValue::from_object(proto_obj),
                PropertyAttrs::new(true, false, false),
            );
        }
        fn_ref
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

    pub fn take_exception(&mut self) -> JsValue {
        let v = self.pending_exception;
        self.pending_exception = JsValue::UNDEFINED;
        v
    }

    // -----------------------------------------------------------------------
    // Property & Descriptor Model (Shapes + Prototypes + Accessors)
    // -----------------------------------------------------------------------

    pub fn define_own_data_property(
        &mut self,
        obj_ref: GcRef,
        key: SymId,
        val: JsValue,
        attrs: PropertyAttrs,
    ) {
        let is_index = self
            .interner
            .try_get(key)
            .is_some_and(|s| parse_array_index_str(s).is_some());
        let (is_dict, shape) = {
            let obj = self.heap.get_object(obj_ref);
            (obj.is_dict(), obj.shape)
        };
        if is_dict {
            let obj = self.heap.get_object_mut(obj_ref);
            let dict = obj.dict.as_deref_mut().expect("dict mode");
            if let Some(prop) = dict.lookup(key) {
                if prop.attrs != attrs {
                    dict.reconfigure(key, attrs);
                }
                obj.slots[prop.slot as usize] = val;
            } else {
                let slot = dict.add(key, attrs);
                if slot >= obj.slots.len() {
                    obj.slots.resize(slot + 1, JsValue::EMPTY);
                }
                obj.slots[slot] = val;
            }
            if is_index {
                obj.has_index_props = true;
            }
            return;
        }
        if let Some(prop) = self.shapes.lookup(shape, key) {
            let new_shape = if prop.attrs == attrs {
                shape
            } else {
                self.shapes.transition_reconfigure(shape, key, attrs)
            };
            let obj = self.heap.get_object_mut(obj_ref);
            obj.shape = new_shape;
            obj.slots[prop.slot as usize] = val;
            if is_index {
                obj.has_index_props = true;
            }
        } else if self.shapes.get(shape).props.len() >= DICT_MODE_THRESHOLD {
            let obj = self.heap.get_object_mut(obj_ref);
            let slot = obj.to_dict_mode(&self.shapes).add(key, attrs);
            if slot >= obj.slots.len() {
                obj.slots.resize(slot + 1, JsValue::EMPTY);
            }
            obj.slots[slot] = val;
            if is_index {
                obj.has_index_props = true;
            }
        } else {
            let (new_shape, slot) = self.shapes.transition_add(shape, key, attrs);
            let obj = self.heap.get_object_mut(obj_ref);
            obj.shape = new_shape;
            if slot >= obj.slots.len() {
                obj.slots.resize(slot + 1, JsValue::EMPTY);
            }
            obj.slots[slot] = val;
            if is_index {
                obj.has_index_props = true;
            }
        }
    }

    pub fn define_own_accessor_property(
        &mut self,
        obj_ref: GcRef,
        key: SymId,
        getter: JsValue,
        setter: JsValue,
        attrs: PropertyAttrs,
    ) {
        let is_index = self
            .interner
            .try_get(key)
            .is_some_and(|s| parse_array_index_str(s).is_some());
        let acc_attrs = PropertyAttrs::accessor(attrs.enumerable(), attrs.configurable());
        let (is_dict, shape) = {
            let obj = self.heap.get_object(obj_ref);
            (obj.is_dict(), obj.shape)
        };
        if is_dict {
            let existing = self.heap.get_object(obj_ref).lookup_prop(&self.shapes, key);
            if let Some(prop) = existing {
                let existing_acc =
                    self.heap.get_object(obj_ref).slots[prop.slot as usize].as_accessor_ref();
                if let Some(acc_ref) = existing_acc {
                    let obj = self.heap.get_object_mut(obj_ref);
                    if prop.attrs != acc_attrs {
                        obj.dict
                            .as_deref_mut()
                            .expect("dict mode")
                            .reconfigure(key, acc_attrs);
                    }
                    if is_index {
                        obj.has_index_props = true;
                    }
                    self.heap.set_accessor(acc_ref, getter, setter);
                } else {
                    self.maybe_gc_with_extra(&[getter, setter], &[GcRoot::Object(obj_ref)]);
                    let acc_ref = self.heap.alloc_accessor(getter, setter);
                    let obj = self.heap.get_object_mut(obj_ref);
                    if prop.attrs != acc_attrs {
                        obj.dict
                            .as_deref_mut()
                            .expect("dict mode")
                            .reconfigure(key, acc_attrs);
                    }
                    obj.slots[prop.slot as usize] = JsValue::from_accessor(acc_ref);
                    if is_index {
                        obj.has_index_props = true;
                    }
                }
            } else {
                self.maybe_gc_with_extra(&[getter, setter], &[GcRoot::Object(obj_ref)]);
                let acc_ref = self.heap.alloc_accessor(getter, setter);
                let obj = self.heap.get_object_mut(obj_ref);
                let slot = obj
                    .dict
                    .as_deref_mut()
                    .expect("dict mode")
                    .add(key, acc_attrs);
                if slot >= obj.slots.len() {
                    obj.slots.resize(slot + 1, JsValue::EMPTY);
                }
                obj.slots[slot] = JsValue::from_accessor(acc_ref);
                if is_index {
                    obj.has_index_props = true;
                }
            }
            return;
        }
        if let Some(prop) = self.shapes.lookup(shape, key) {
            let new_shape = if prop.attrs == acc_attrs {
                shape
            } else {
                self.shapes.transition_reconfigure(shape, key, acc_attrs)
            };
            let existing_acc =
                self.heap.get_object(obj_ref).slots[prop.slot as usize].as_accessor_ref();
            if let Some(acc_ref) = existing_acc {
                let obj = self.heap.get_object_mut(obj_ref);
                obj.shape = new_shape;
                if is_index {
                    obj.has_index_props = true;
                }
                self.heap.set_accessor(acc_ref, getter, setter);
            } else {
                self.maybe_gc_with_extra(&[getter, setter], &[GcRoot::Object(obj_ref)]);
                let acc_ref = self.heap.alloc_accessor(getter, setter);
                let obj = self.heap.get_object_mut(obj_ref);
                obj.shape = new_shape;
                obj.slots[prop.slot as usize] = JsValue::from_accessor(acc_ref);
                if is_index {
                    obj.has_index_props = true;
                }
            }
        } else if self.shapes.get(shape).props.len() >= DICT_MODE_THRESHOLD {
            self.maybe_gc_with_extra(&[getter, setter], &[GcRoot::Object(obj_ref)]);
            let acc_ref = self.heap.alloc_accessor(getter, setter);
            let obj = self.heap.get_object_mut(obj_ref);
            let slot = obj.to_dict_mode(&self.shapes).add(key, acc_attrs);
            if slot >= obj.slots.len() {
                obj.slots.resize(slot + 1, JsValue::EMPTY);
            }
            obj.slots[slot] = JsValue::from_accessor(acc_ref);
            if is_index {
                obj.has_index_props = true;
            }
        } else {
            self.maybe_gc_with_extra(&[getter, setter], &[GcRoot::Object(obj_ref)]);
            let acc_ref = self.heap.alloc_accessor(getter, setter);
            let (new_shape, slot) = self.shapes.transition_add(shape, key, acc_attrs);
            let obj = self.heap.get_object_mut(obj_ref);
            obj.shape = new_shape;
            if slot >= obj.slots.len() {
                obj.slots.resize(slot + 1, JsValue::EMPTY);
            }
            obj.slots[slot] = JsValue::from_accessor(acc_ref);
            if is_index {
                obj.has_index_props = true;
            }
        }
    }

    /// Allocates a new unique ES6 Symbol with optional description.
    pub fn alloc_symbol(&mut self, desc: Option<String>) -> JsResult<u32> {
        let id = self.next_symbol_id;
        if id >= SymId::SYMBOL_BIT {
            self.throw_range_error("Maximum symbol table size exceeded");
            return Err(JsThrow);
        }
        self.next_symbol_id = id + 1;
        self.symbol_descriptions.push(desc);
        Ok(id)
    }

    /// Formats `Symbol(desc)` per ECMA-262 `SymbolDescriptiveString`.
    pub fn symbol_descriptive_string(&self, id: u32) -> String {
        let desc = self
            .symbol_descriptions
            .get(id as usize)
            .and_then(Option::as_deref)
            .unwrap_or("");
        format!("Symbol({desc})")
    }

    /// Formats a property key (string or ES6 Symbol) for diagnostics/TypeErrors.
    pub fn format_key(&self, key: SymId) -> String {
        if let Some(sym_id) = key.as_js_symbol() {
            self.symbol_descriptive_string(sym_id)
        } else {
            self.interner.get(key).into_owned()
        }
    }

    /// Converts an arbitrary property key `JsValue` into a [`SymId`] per ECMA-262 `ToPropertyKey`.
    pub fn to_property_key(&mut self, key: JsValue) -> JsResult<SymId> {
        if let Some(s_ref) = key.as_string_ref() {
            let s = self.heap.get_string(s_ref).clone();
            return Ok(self.interner.intern_js_string(&s));
        }
        if let Some(sym_id) = key.as_symbol_id() {
            return Ok(SymId::from_js_symbol(sym_id));
        }
        let prim = self.to_primitive_hint(key, ToPrimitiveHint::String)?;
        if let Some(sym_id) = prim.as_symbol_id() {
            return Ok(SymId::from_js_symbol(sym_id));
        }
        let s = self.to_js_string(prim)?;
        Ok(self.interner.intern_js_string(&s))
    }

    /// Returns the effective prototype chain entry point for any non-nullish value.
    fn prototype_for_value(&self, val: JsValue) -> Option<GcRef> {
        if val.is_number() {
            return Some(self.intrinsics.number_proto);
        }
        match val.hi_tag() {
            TAG_OBJECT => val.as_object_ref(),
            TAG_STRING => Some(self.intrinsics.string_proto),
            TAG_BIGINT => Some(self.intrinsics.bigint_proto),
            TAG_BOOL => Some(self.intrinsics.boolean_proto),
            TAG_SYMBOL => Some(self.intrinsics.symbol_proto),
            _ => None,
        }
    }

    /// Reads property `key` from `val`, invoking any accessor getter with `val` as `this`.
    pub fn get_property_sym(&mut self, val: JsValue, key: SymId) -> JsResult<JsValue> {
        self.get_property_sym_with_receiver(val, key, val)
    }

    /// Reads property `key` starting on `val`, invoking any accessor getter with `receiver` as `this`.
    pub fn get_property_sym_with_receiver(
        &mut self,
        val: JsValue,
        key: SymId,
        receiver: JsValue,
    ) -> JsResult<JsValue> {
        if val.is_nullish() {
            let k = self.format_key(key);
            let what = if val.is_null() { "null" } else { "undefined" };
            self.throw_type_error(&format!("Cannot read properties of {what} (reading '{k}')"));
            return Err(JsThrow);
        }

        // String exotic own properties: `length` and integer character indices.
        if let Some(s_ref) = val.as_string_ref() {
            if key == SYM_LENGTH {
                let len = self.heap.get_string(s_ref).utf16_len();
                return Ok(JsValue::from_number(len as f64));
            }
            if let Some(key_str) = self.interner.try_get(key)
                && let Some(idx) = parse_array_index_str(key_str)
            {
                let ch = self
                    .heap
                    .get_string(s_ref)
                    .code_unit_at(idx)
                    .map(crate::js_string::JsString::from_code_unit);
                if let Some(ch_s) = ch {
                    return Ok(self.alloc_string(ch_s));
                }
            }
        }

        // Array / Proxy / Map / Set exotic own properties.
        if let Some(obj_ref) = val.as_object_ref() {
            if matches!(self.heap.get_object(obj_ref).kind, ObjectKind::Proxy(_)) {
                return crate::proxy::proxy_get(self, obj_ref, key, receiver);
            }
            let obj = self.heap.get_object(obj_ref);
            match &obj.kind {
                ObjectKind::Array(elems) => {
                    if key == SYM_LENGTH {
                        return Ok(JsValue::from_number(elems.len() as f64));
                    }
                    if let Some(key_str) = self.interner.try_get(key)
                        && let Some(idx) = parse_array_index_str(key_str)
                        && let Some(&elem) = elems.get(idx)
                        && !elem.is_empty()
                    {
                        return Ok(elem);
                    }
                }
                ObjectKind::TypedArray(_) => {
                    if let Some(key_str) = self.interner.try_get(key)
                        && let Some(idx) = parse_array_index_str(key_str)
                    {
                        return Ok(crate::typed_array::read_typed_array_elem(
                            self, obj_ref, idx,
                        ));
                    }
                }
                ObjectKind::BoxedPrimitive(inner) if inner.is_string() => {
                    if let Some(key_str) = self.interner.try_get(key)
                        && let Some(idx) = parse_array_index_str(key_str)
                    {
                        let s_ref = inner.as_string_ref().unwrap();
                        let ch = self
                            .heap
                            .get_string(s_ref)
                            .code_unit_at(idx)
                            .map(crate::js_string::JsString::from_code_unit);
                        if let Some(ch_s) = ch {
                            return Ok(self.alloc_string(ch_s));
                        }
                    }
                }
                ObjectKind::HostObject(data) => {
                    let data = *data;
                    if let Some(get_fn) = self
                        .host_classes
                        .get(data.class_id.0 as usize)
                        .and_then(|c| c.get)
                    {
                        let saved = self.shadow.sp();
                        if self.shadow.push(val).is_none() || self.shadow.push(receiver).is_none() {
                            self.shadow.pop_to(saved);
                            self.throw_range_error("Maximum call stack size exceeded");
                            return Err(JsThrow);
                        }
                        let hook_res = get_fn(self, obj_ref, data.payload, key, receiver);
                        self.shadow.pop_to(saved);
                        match hook_res? {
                            HostPropResult::Handled(v) => return Ok(v),
                            HostPropResult::NotHandled => {}
                        }
                    }
                }
                _ => {}
            }
        }

        // Walk the prototype chain.
        let mut cur = self.prototype_for_value(val);
        let mut hops = 0usize;
        while let Some(obj_ref) = cur {
            if hops > 512 {
                break;
            }
            hops += 1;
            if matches!(self.heap.get_object(obj_ref).kind, ObjectKind::Proxy(_)) {
                return crate::proxy::proxy_get(self, obj_ref, key, receiver);
            }
            if hops > 1 {
                match &self.heap.get_object(obj_ref).kind {
                    ObjectKind::Array(elems) => {
                        if key == SYM_LENGTH {
                            return Ok(JsValue::from_number(elems.len() as f64));
                        }
                        if let Some(key_str) = self.interner.try_get(key)
                            && let Some(idx) = parse_array_index_str(key_str)
                            && let Some(&elem) = elems.get(idx)
                            && !elem.is_empty()
                        {
                            return Ok(elem);
                        }
                    }
                    ObjectKind::BoxedPrimitive(inner) if inner.is_string() => {
                        if let Some(key_str) = self.interner.try_get(key)
                            && let Some(idx) = parse_array_index_str(key_str)
                        {
                            let s_ref = inner.as_string_ref().unwrap();
                            if let Some(ch_s) = self
                                .heap
                                .get_string(s_ref)
                                .code_unit_at(idx)
                                .map(crate::js_string::JsString::from_code_unit)
                            {
                                return Ok(self.alloc_string(ch_s));
                            }
                        }
                    }
                    ObjectKind::TypedArray(_) => {
                        if let Some(key_str) = self.interner.try_get(key)
                            && let Some(idx) = parse_array_index_str(key_str)
                        {
                            return Ok(crate::typed_array::read_typed_array_elem(
                                self, obj_ref, idx,
                            ));
                        }
                    }
                    _ => {}
                }
            }
            if hops > 1
                && let ObjectKind::HostObject(data) = self.heap.get_object(obj_ref).kind
                && let Some(get_fn) = self
                    .host_classes
                    .get(data.class_id.0 as usize)
                    .and_then(|c| c.get)
            {
                let saved = self.shadow.sp();
                if self.shadow.push(JsValue::from_object(obj_ref)).is_none()
                    || self.shadow.push(receiver).is_none()
                {
                    self.shadow.pop_to(saved);
                    self.throw_range_error("Maximum call stack size exceeded");
                    return Err(JsThrow);
                }
                let hook_res = get_fn(self, obj_ref, data.payload, key, receiver);
                self.shadow.pop_to(saved);
                match hook_res? {
                    HostPropResult::Handled(v) => return Ok(v),
                    HostPropResult::NotHandled => {}
                }
            }
            let (prop_opt, proto) = {
                let o = self.heap.get_object(obj_ref);
                (o.lookup_prop(&self.shapes, key), o.proto)
            };
            if let Some(prop) = prop_opt {
                let slot = self.heap.get_object(obj_ref).slots[prop.slot as usize];
                if !slot.is_special_slot() {
                    return Ok(slot);
                }
                if let Some(acc_ref) = slot.as_accessor_ref() {
                    let (getter, _) = self.heap.get_accessor(acc_ref);
                    if getter.is_undefined() {
                        return Ok(JsValue::UNDEFINED);
                    }
                    return self.call_value(getter, receiver, &[]);
                }
            }
            if key == SYM_PROTO && obj_ref == self.intrinsics.object_proto {
                return Ok(match self.prototype_for_value(receiver) {
                    Some(p) => {
                        if let Some(recv_ref) = receiver.as_object_ref() {
                            match self.heap.get_object(recv_ref).proto {
                                Some(rp) => JsValue::from_object(rp),
                                None => JsValue::NULL,
                            }
                        } else {
                            JsValue::from_object(p)
                        }
                    }
                    None => JsValue::NULL,
                });
            }
            cur = proto;
        }
        Ok(JsValue::UNDEFINED)
    }

    /// Reads computed property `key_val` from `val` (fast-pathing numeric array/string indexing).
    pub fn get_property_val(&mut self, val: JsValue, key_val: JsValue) -> JsResult<JsValue> {
        if val.is_nullish() {
            let what = if val.is_null() { "null" } else { "undefined" };
            self.throw_type_error(&format!("Cannot read properties of {what}"));
            return Err(JsThrow);
        }
        if let Some(n) = key_val.as_number()
            && let Some(idx) = number_to_array_index(n)
        {
            if let Some(obj_ref) = val.as_object_ref() {
                match &self.heap.get_object(obj_ref).kind {
                    ObjectKind::Array(elems) => {
                        if let Some(&v) = elems.get(idx)
                            && !v.is_empty()
                        {
                            return Ok(v);
                        }
                    }
                    ObjectKind::TypedArray(_) => {
                        return Ok(crate::typed_array::read_typed_array_elem(
                            self, obj_ref, idx,
                        ));
                    }
                    ObjectKind::BoxedPrimitive(inner) if inner.is_string() => {
                        let s_ref = inner.as_string_ref().unwrap();
                        let ch = self
                            .heap
                            .get_string(s_ref)
                            .code_unit_at(idx)
                            .map(crate::js_string::JsString::from_code_unit);
                        if let Some(ch_s) = ch {
                            return Ok(self.alloc_string(ch_s));
                        }
                    }
                    _ => {}
                }
            }
            if let Some(s_ref) = val.as_string_ref() {
                let ch = self
                    .heap
                    .get_string(s_ref)
                    .code_unit_at(idx)
                    .map(crate::js_string::JsString::from_code_unit);
                if let Some(ch_s) = ch {
                    return Ok(self.alloc_string(ch_s));
                }
            }
        }
        let sym = self.to_property_key(key_val)?;
        self.get_property_sym(val, sym)
    }

    /// Sets property `key` on `val` respecting descriptors, inherited setters,
    /// `writable`, `extensible`, array `length`/indices, Proxy traps, and `strict` mode.
    pub fn set_property_sym(
        &mut self,
        val: JsValue,
        key: SymId,
        new_val: JsValue,
        strict: bool,
    ) -> JsResult<bool> {
        self.set_property_sym_with_receiver(val, key, new_val, val, strict)
    }

    /// Sets property `key` on `val` with explicit `receiver` (ECMA-262 `[[Set]](P, V, Receiver)`).
    pub fn set_property_sym_with_receiver(
        &mut self,
        val: JsValue,
        key: SymId,
        new_val: JsValue,
        receiver: JsValue,
        strict: bool,
    ) -> JsResult<bool> {
        if val.is_nullish() {
            let k = self.format_key(key);
            let what = if val.is_null() { "null" } else { "undefined" };
            self.throw_type_error(&format!("Cannot set properties of {what} (setting '{k}')"));
            return Err(JsThrow);
        }
        let Some(obj_ref) = val.as_object_ref() else {
            if strict {
                self.throw_type_error("Cannot create property on primitive value");
                return Err(JsThrow);
            }
            return Ok(false);
        };

        if matches!(self.heap.get_object(obj_ref).kind, ObjectKind::Proxy(_)) {
            let ok = crate::proxy::proxy_set(self, obj_ref, key, new_val, receiver)?;
            if !ok && strict {
                let k = self.format_key(key);
                self.throw_type_error(&format!(
                    "'set' on proxy: trap returned falsish for property '{k}'"
                ));
                return Err(JsThrow);
            }
            return Ok(ok);
        }

        let same_receiver = receiver.to_bits() == val.to_bits();

        // Handle `__proto__` mutation cleanly (only when `Object.prototype` is in chain).
        if key == SYM_PROTO && same_receiver && self.inherits_from_object_proto(obj_ref) {
            let new_proto = if new_val.is_null() {
                None
            } else if let Some(p) = new_val.as_object_ref() {
                if self.is_proto_cycle(obj_ref, p) {
                    self.throw_type_error("Cyclic __proto__ value");
                    return Err(JsThrow);
                }
                Some(p)
            } else {
                return Ok(true);
            };
            if self.heap.get_object(obj_ref).extensible {
                self.heap.get_object_mut(obj_ref).proto = new_proto;
            }
            return Ok(true);
        }

        // Host extension dynamic property write hook.
        if let ObjectKind::HostObject(data) = self.heap.get_object(obj_ref).kind
            && let Some(set_fn) = self
                .host_classes
                .get(data.class_id.0 as usize)
                .and_then(|c| c.set)
        {
            let saved = self.shadow.sp();
            if self.shadow.push(val).is_none()
                || self.shadow.push(new_val).is_none()
                || self.shadow.push(receiver).is_none()
            {
                self.shadow.pop_to(saved);
                self.throw_range_error("Maximum call stack size exceeded");
                return Err(JsThrow);
            }
            let hook_res = set_fn(self, obj_ref, data.payload, key, new_val, receiver, strict);
            self.shadow.pop_to(saved);
            match hook_res? {
                HostPropResult::Handled(ok) => {
                    if !ok && strict {
                        let k = self.format_key(key);
                        self.throw_type_error(&format!("Cannot set property '{k}' on host object"));
                        return Err(JsThrow);
                    }
                    return Ok(ok);
                }
                HostPropResult::NotHandled => {}
            }
        }

        // Boxed String exotic non-writable `length` and character index writes.
        if let ObjectKind::BoxedPrimitive(inner) = self.heap.get_object(obj_ref).kind
            && let Some(s_ref) = inner.as_string_ref()
        {
            let is_str_prop = key == SYM_LENGTH
                || self
                    .interner
                    .try_get(key)
                    .and_then(parse_array_index_str)
                    .is_some_and(|idx| idx < self.heap.get_string(s_ref).utf16_len());
            if is_str_prop {
                if strict {
                    let k = self.format_key(key);
                    self.throw_type_error(&format!(
                        "Cannot assign to read only property '{k}' of String"
                    ));
                    return Err(JsThrow);
                }
                return Ok(false);
            }
        }

        // TypedArray integer-indexed exotic writes.
        if matches!(
            self.heap.get_object(obj_ref).kind,
            ObjectKind::TypedArray(_)
        ) && let Some(key_str) = self.interner.try_get(key)
            && let Some(idx) = parse_array_index_str(key_str)
        {
            crate::typed_array::write_typed_array_elem(self, obj_ref, idx, new_val)?;
            return Ok(true);
        }

        // Array exotic `length` and numeric element writes (when receiver is this array).
        if same_receiver && self.heap.get_object(obj_ref).is_array() {
            if key == SYM_LENGTH {
                let (frozen_elements, sealed_elements) = {
                    let o = self.heap.get_object(obj_ref);
                    (o.frozen_elements, o.sealed_elements)
                };
                if frozen_elements {
                    if strict {
                        self.throw_type_error(
                            "Cannot assign to read only property 'length' of Array",
                        );
                        return Err(JsThrow);
                    }
                    return Ok(false);
                }
                let n = self.to_number(new_val)?;
                let new_len = to_uint32(n);
                if f64::from(new_len) != n {
                    self.throw_range_error("Invalid array length");
                    return Err(JsThrow);
                }
                let new_len = new_len as usize;
                if let ObjectKind::Array(elems) = &mut self.heap.get_object_mut(obj_ref).kind {
                    if new_len < elems.len() {
                        if sealed_elements {
                            // Cannot delete non-configurable elements on a sealed array.
                            let min_len = elems
                                .iter()
                                .rposition(|v| !v.is_empty())
                                .map_or(0, |last| last + 1);
                            if new_len < min_len {
                                elems.truncate(min_len);
                                if strict {
                                    self.throw_type_error(
                                        "Cannot delete non-configurable element of sealed Array",
                                    );
                                    return Err(JsThrow);
                                }
                                return Ok(false);
                            }
                        }
                        elems.truncate(new_len);
                    } else if new_len > elems.len() {
                        let add = new_len - elems.len();
                        if elems.try_reserve(add).is_err() {
                            self.throw_range_error("Invalid array length");
                            return Err(JsThrow);
                        }
                        elems.resize(new_len, JsValue::EMPTY);
                    }
                }
                return Ok(true);
            }
            if let Some(key_str) = self.interner.try_get(key)
                && let Some(idx) = parse_array_index_str(key_str)
            {
                return self.set_array_element(obj_ref, idx, new_val, strict);
            }
        }

        // Check own property first.
        if let Some(prop) = self.heap.get_object(obj_ref).lookup_prop(&self.shapes, key) {
            let slot = self.heap.get_object(obj_ref).slots[prop.slot as usize];
            if !slot.is_special_slot() {
                if !prop.attrs.writable() {
                    if strict {
                        let k = self.format_key(key);
                        self.throw_type_error(&format!(
                            "Cannot assign to read only property '{k}'"
                        ));
                        return Err(JsThrow);
                    }
                    return Ok(false);
                }
                if same_receiver {
                    self.heap.get_object_mut(obj_ref).slots[prop.slot as usize] = new_val;
                    return Ok(true);
                }
                return self.ordinary_set_on_receiver(receiver, key, new_val, strict);
            }
            if let Some(acc_ref) = slot.as_accessor_ref() {
                let (_, setter) = self.heap.get_accessor(acc_ref);
                if setter.is_undefined() {
                    if strict {
                        let k = self.format_key(key);
                        self.throw_type_error(&format!(
                            "Cannot set property '{k}' which has only a getter"
                        ));
                        return Err(JsThrow);
                    }
                    return Ok(false);
                }
                self.call_value(setter, receiver, &[new_val])?;
                return Ok(true);
            }
        }

        // Check prototype chain for inherited setters, Proxy traps, or non-writable data properties.
        let mut cur = self.heap.get_object(obj_ref).proto;
        let mut hops = 0usize;
        while let Some(proto_ref) = cur {
            if hops > 512 {
                break;
            }
            hops += 1;
            if matches!(self.heap.get_object(proto_ref).kind, ObjectKind::Proxy(_)) {
                let ok = crate::proxy::proxy_set(self, proto_ref, key, new_val, receiver)?;
                if !ok && strict {
                    let k = self.format_key(key);
                    self.throw_type_error(&format!(
                        "'set' on proxy: trap returned falsish for property '{k}'"
                    ));
                    return Err(JsThrow);
                }
                return Ok(ok);
            }
            if let ObjectKind::HostObject(data) = self.heap.get_object(proto_ref).kind
                && let Some(set_fn) = self
                    .host_classes
                    .get(data.class_id.0 as usize)
                    .and_then(|c| c.set)
            {
                let saved = self.shadow.sp();
                if self.shadow.push(JsValue::from_object(proto_ref)).is_none()
                    || self.shadow.push(new_val).is_none()
                    || self.shadow.push(receiver).is_none()
                {
                    self.shadow.pop_to(saved);
                    self.throw_range_error("Maximum call stack size exceeded");
                    return Err(JsThrow);
                }
                let hook_res = set_fn(
                    self,
                    proto_ref,
                    data.payload,
                    key,
                    new_val,
                    receiver,
                    strict,
                );
                self.shadow.pop_to(saved);
                match hook_res? {
                    HostPropResult::Handled(ok) => {
                        if !ok && strict {
                            let k = self.format_key(key);
                            self.throw_type_error(&format!(
                                "Cannot set property '{k}' on host object"
                            ));
                            return Err(JsThrow);
                        }
                        return Ok(ok);
                    }
                    HostPropResult::NotHandled => {}
                }
            }
            let (prop_opt, next_proto) = {
                let o = self.heap.get_object(proto_ref);
                (o.lookup_prop(&self.shapes, key), o.proto)
            };
            if let Some(prop) = prop_opt {
                let slot = self.heap.get_object(proto_ref).slots[prop.slot as usize];
                if !slot.is_special_slot() {
                    if !prop.attrs.writable() {
                        if strict {
                            let k = self.format_key(key);
                            self.throw_type_error(&format!(
                                "Cannot assign to read only property '{k}'"
                            ));
                            return Err(JsThrow);
                        }
                        return Ok(false);
                    }
                    break;
                }
                if let Some(acc_ref) = slot.as_accessor_ref() {
                    let (_, setter) = self.heap.get_accessor(acc_ref);
                    if setter.is_undefined() {
                        if strict {
                            let k = self.format_key(key);
                            self.throw_type_error(&format!(
                                "Cannot set property '{k}' which has only a getter"
                            ));
                            return Err(JsThrow);
                        }
                        return Ok(false);
                    }
                    self.call_value(setter, receiver, &[new_val])?;
                    return Ok(true);
                }
            }
            cur = next_proto;
        }

        if !same_receiver {
            return self.ordinary_set_on_receiver(receiver, key, new_val, strict);
        }

        if !self.heap.get_object(obj_ref).extensible {
            if strict {
                let k = self.format_key(key);
                self.throw_type_error(&format!(
                    "Cannot add property '{k}', object is not extensible"
                ));
                return Err(JsThrow);
            }
            return Ok(false);
        }

        self.define_own_data_property(obj_ref, key, new_val, PropertyAttrs::DATA_DEFAULT);
        Ok(true)
    }

    fn ordinary_set_on_receiver(
        &mut self,
        receiver: JsValue,
        key: SymId,
        new_val: JsValue,
        strict: bool,
    ) -> JsResult<bool> {
        let Some(recv_ref) = receiver.as_object_ref() else {
            return Ok(false);
        };
        if matches!(self.heap.get_object(recv_ref).kind, ObjectKind::Proxy(_)) {
            let mut rt = self.shadow_scope();
            let desc = rt.alloc_ordinary_object();
            let desc_ref = desc.as_object_ref().unwrap();
            rt.root(desc)?;
            rt.root(new_val)?;
            let existing = crate::proxy::mop_get_own_property_descriptor(&mut rt, recv_ref, key)?;
            rt.define_own_data_property(desc_ref, SYM_VALUE, new_val, PropertyAttrs::DATA_DEFAULT);
            if existing.is_undefined() {
                rt.define_own_data_property(
                    desc_ref,
                    SYM_WRITABLE,
                    JsValue::TRUE,
                    PropertyAttrs::DATA_DEFAULT,
                );
                rt.define_own_data_property(
                    desc_ref,
                    SYM_ENUMERABLE,
                    JsValue::TRUE,
                    PropertyAttrs::DATA_DEFAULT,
                );
                rt.define_own_data_property(
                    desc_ref,
                    SYM_CONFIGURABLE,
                    JsValue::TRUE,
                    PropertyAttrs::DATA_DEFAULT,
                );
            }
            return crate::proxy::mop_define_own_property(&mut rt, recv_ref, key, desc);
        }
        if let Some(prop) = self
            .heap
            .get_object(recv_ref)
            .lookup_prop(&self.shapes, key)
        {
            let slot = self.heap.get_object(recv_ref).slots[prop.slot as usize];
            if slot.as_accessor_ref().is_some() || !prop.attrs.writable() {
                if strict {
                    let k = self.format_key(key);
                    self.throw_type_error(&format!("Cannot assign to read only property '{k}'"));
                    return Err(JsThrow);
                }
                return Ok(false);
            }
            self.heap.get_object_mut(recv_ref).slots[prop.slot as usize] = new_val;
            return Ok(true);
        }
        if !self.heap.get_object(recv_ref).extensible {
            if strict {
                let k = self.format_key(key);
                self.throw_type_error(&format!(
                    "Cannot add property '{k}', object is not extensible"
                ));
                return Err(JsThrow);
            }
            return Ok(false);
        }
        self.define_own_data_property(recv_ref, key, new_val, PropertyAttrs::DATA_DEFAULT);
        Ok(true)
    }

    fn set_array_element(
        &mut self,
        obj_ref: GcRef,
        idx: usize,
        new_val: JsValue,
        strict: bool,
    ) -> JsResult<bool> {
        let (extensible, frozen_elements) = {
            let o = self.heap.get_object(obj_ref);
            (o.extensible, o.frozen_elements)
        };
        if frozen_elements {
            if strict {
                self.throw_type_error(&format!(
                    "Cannot assign to read only property '{idx}' of Array"
                ));
                return Err(JsThrow);
            }
            return Ok(false);
        }
        if let ObjectKind::Array(elems) = &mut self.heap.get_object_mut(obj_ref).kind {
            if idx >= elems.len() {
                if !extensible {
                    if strict {
                        self.throw_type_error("Cannot add element to non-extensible array");
                        return Err(JsThrow);
                    }
                    return Ok(false);
                }
                let add = (idx + 1) - elems.len();
                if elems.try_reserve(add).is_err() {
                    self.throw_range_error("Invalid array length");
                    return Err(JsThrow);
                }
                elems.resize(idx + 1, JsValue::EMPTY);
            } else if elems[idx].is_empty() && !extensible {
                if strict {
                    self.throw_type_error("Cannot add element to non-extensible array");
                    return Err(JsThrow);
                }
                return Ok(false);
            }
            elems[idx] = new_val;
        }
        Ok(true)
    }

    pub fn set_property_val(
        &mut self,
        val: JsValue,
        key_val: JsValue,
        new_val: JsValue,
        strict: bool,
    ) -> JsResult<bool> {
        if let Some(n) = key_val.as_number()
            && let Some(idx) = number_to_array_index(n)
            && let Some(obj_ref) = val.as_object_ref()
        {
            if self.heap.get_object(obj_ref).is_array() {
                return self.set_array_element(obj_ref, idx, new_val, strict);
            }
            if matches!(
                self.heap.get_object(obj_ref).kind,
                ObjectKind::TypedArray(_)
            ) {
                crate::typed_array::write_typed_array_elem(self, obj_ref, idx, new_val)?;
                return Ok(true);
            }
        }
        let sym = self.to_property_key(key_val)?;
        self.set_property_sym(val, sym, new_val, strict)
    }

    pub fn delete_property_sym(
        &mut self,
        val: JsValue,
        key: SymId,
        strict: bool,
    ) -> JsResult<bool> {
        if val.is_nullish() {
            self.throw_type_error("Cannot convert undefined or null to object");
            return Err(JsThrow);
        }
        let Some(obj_ref) = val.as_object_ref() else {
            return Ok(true);
        };
        if matches!(self.heap.get_object(obj_ref).kind, ObjectKind::Proxy(_)) {
            let ok = crate::proxy::proxy_delete(self, obj_ref, key)?;
            if !ok && strict {
                let k = self.format_key(key);
                self.throw_type_error(&format!(
                    "'deleteProperty' on proxy: trap returned falsish for property '{k}'"
                ));
                return Err(JsThrow);
            }
            return Ok(ok);
        }
        if let ObjectKind::HostObject(data) = self.heap.get_object(obj_ref).kind
            && let Some(del_fn) = self
                .host_classes
                .get(data.class_id.0 as usize)
                .and_then(|c| c.delete)
        {
            let saved = self.shadow.sp();
            if self.shadow.push(val).is_none() {
                self.throw_range_error("Maximum call stack size exceeded");
                return Err(JsThrow);
            }
            let hook_res = del_fn(self, obj_ref, data.payload, key, strict);
            self.shadow.pop_to(saved);
            match hook_res? {
                HostPropResult::Handled(ok) => {
                    if !ok && strict {
                        let k = self.format_key(key);
                        self.throw_type_error(&format!(
                            "Cannot delete property '{k}' of host object"
                        ));
                        return Err(JsThrow);
                    }
                    return Ok(ok);
                }
                HostPropResult::NotHandled => {}
            }
        }
        if self.heap.get_object(obj_ref).is_array() {
            if key == SYM_LENGTH {
                if strict {
                    self.throw_type_error("Cannot delete property 'length' of Array");
                    return Err(JsThrow);
                }
                return Ok(false);
            }
            if let Some(key_str) = self.interner.try_get(key)
                && let Some(idx) = parse_array_index_str(key_str)
            {
                let non_configurable = {
                    let o = self.heap.get_object(obj_ref);
                    o.frozen_elements || o.sealed_elements
                };
                if let ObjectKind::Array(elems) = &mut self.heap.get_object_mut(obj_ref).kind
                    && idx < elems.len()
                    && !elems[idx].is_empty()
                {
                    if non_configurable {
                        if strict {
                            self.throw_type_error(&format!(
                                "Cannot delete property '{idx}' of Array"
                            ));
                            return Err(JsThrow);
                        }
                        return Ok(false);
                    }
                    elems[idx] = JsValue::EMPTY;
                }
                return Ok(true);
            }
        }
        let Some(prop) = self.heap.get_object(obj_ref).lookup_prop(&self.shapes, key) else {
            return Ok(true);
        };
        if !prop.attrs.configurable() {
            if strict {
                let k = self.format_key(key);
                self.throw_type_error(&format!("Cannot delete property '{k}'"));
                return Err(JsThrow);
            }
            return Ok(false);
        }
        let obj = self.heap.get_object_mut(obj_ref);
        let deleted_slot = obj.to_dict_mode(&self.shapes).delete(key);
        if let Some(s) = deleted_slot {
            obj.slots[s] = JsValue::EMPTY;
        }
        Ok(true)
    }

    pub fn delete_property_val(
        &mut self,
        val: JsValue,
        key_val: JsValue,
        strict: bool,
    ) -> JsResult<bool> {
        let sym = self.to_property_key(key_val)?;
        self.delete_property_sym(val, sym, strict)
    }

    pub fn has_own_property(&self, obj_ref: GcRef, key: SymId) -> bool {
        let obj = self.heap.get_object(obj_ref);
        if let ObjectKind::Array(elems) = &obj.kind {
            if key == SYM_LENGTH {
                return true;
            }
            if let Some(key_str) = self.interner.try_get(key)
                && let Some(idx) = parse_array_index_str(key_str)
                && elems.get(idx).is_some_and(|v| !v.is_empty())
            {
                return true;
            }
        }
        if let ObjectKind::TypedArray(ta) = &obj.kind
            && let Some(key_str) = self.interner.try_get(key)
            && let Some(idx) = parse_array_index_str(key_str)
            && idx < crate::typed_array::typed_array_effective_len(&self.heap, **ta)
        {
            return true;
        }
        if let ObjectKind::BoxedPrimitive(inner) = obj.kind
            && let Some(s_ref) = inner.as_string_ref()
            && let Some(key_str) = self.interner.try_get(key)
            && let Some(idx) = parse_array_index_str(key_str)
            && idx < self.heap.get_string(s_ref).utf16_len()
        {
            return true;
        }
        obj.lookup_prop(&self.shapes, key).is_some()
    }

    pub fn has_property_sym(&self, obj_ref: GcRef, key: SymId) -> bool {
        let mut cur = Some(obj_ref);
        let mut hops = 0usize;
        while let Some(r) = cur {
            if hops > 512 {
                break;
            }
            hops += 1;
            if self.has_own_property(r, key) {
                return true;
            }
            cur = self.heap.get_object(r).proto;
        }
        false
    }

    pub fn in_op(&mut self, key_val: JsValue, rhs: JsValue) -> JsResult<bool> {
        let Some(obj_ref) = rhs.as_object_ref() else {
            self.throw_type_error("Cannot use 'in' operator to search in non-object");
            return Err(JsThrow);
        };
        let sym = self.to_property_key(key_val)?;
        crate::proxy::mop_has_property(self, obj_ref, sym)
    }

    /// ECMA-262 `GetMethod(V, P)`.
    pub fn get_method(&mut self, val: JsValue, key: SymId) -> JsResult<Option<JsValue>> {
        let func = self.get_property_sym(val, key)?;
        if func.is_nullish() {
            return Ok(None);
        }
        if !self.is_callable(func) {
            let k = self.format_key(key);
            self.throw_type_error(&format!("Property '{k}' is not callable"));
            return Err(JsThrow);
        }
        Ok(Some(func))
    }

    /// Allocates an ECMA-262 iterator result object `{ value, done }`.
    pub fn alloc_iter_result(&mut self, value: JsValue, done: bool) -> JsResult<JsValue> {
        let saved_sp = self.shadow.sp();
        if self.shadow.push(value).is_none() {
            self.throw_range_error("Maximum call stack size exceeded");
            return Err(JsThrow);
        }
        let res = self.alloc_ordinary_object();
        let res_ref = res.as_object_ref().unwrap();
        self.define_own_data_property(res_ref, SYM_VALUE, value, PropertyAttrs::DATA_DEFAULT);
        self.define_own_data_property(
            res_ref,
            SYM_DONE,
            JsValue::from_bool(done),
            PropertyAttrs::DATA_DEFAULT,
        );
        self.shadow.pop_to(saved_sp);
        Ok(res)
    }

    /// ECMA-262 `GetIterator(obj)` returning `(iterator, nextMethod)`.
    pub fn get_iterator(&mut self, iterable: JsValue) -> JsResult<(JsValue, JsValue)> {
        let saved_sp = self.shadow.sp();
        if self.shadow.push(iterable).is_none() {
            self.throw_range_error("Maximum call stack size exceeded");
            return Err(JsThrow);
        }
        let method = match self.get_method(iterable, SYM_WK_ITERATOR) {
            Ok(Some(m)) => m,
            Ok(None) => {
                self.shadow.pop_to(saved_sp);
                self.throw_type_error("Value is not iterable");
                return Err(JsThrow);
            }
            Err(JsThrow) => {
                self.shadow.pop_to(saved_sp);
                return Err(JsThrow);
            }
        };
        let res = self.get_iterator_with_method(iterable, method);
        self.shadow.pop_to(saved_sp);
        res
    }

    /// ECMA-262 `GetIterator(obj, sync, method)` using a pre-fetched `@@iterator` method.
    pub fn get_iterator_with_method(
        &mut self,
        iterable: JsValue,
        method: JsValue,
    ) -> JsResult<(JsValue, JsValue)> {
        let saved_sp = self.shadow.sp();
        if self.shadow.push(iterable).is_none() || self.shadow.push(method).is_none() {
            self.shadow.pop_to(saved_sp);
            self.throw_range_error("Maximum call stack size exceeded");
            return Err(JsThrow);
        }
        let iter = match self.call_value(method, iterable, &[]) {
            Ok(v) => v,
            Err(JsThrow) => {
                self.shadow.pop_to(saved_sp);
                return Err(JsThrow);
            }
        };
        if !iter.is_object() {
            self.shadow.pop_to(saved_sp);
            self.throw_type_error("Result of the Symbol.iterator method is not an object");
            return Err(JsThrow);
        }
        if self.shadow.push(iter).is_none() {
            self.shadow.pop_to(saved_sp);
            self.throw_range_error("Maximum call stack size exceeded");
            return Err(JsThrow);
        }
        let next_method = match self.get_property_sym(iter, SYM_NEXT) {
            Ok(m) => m,
            Err(JsThrow) => {
                self.shadow.pop_to(saved_sp);
                return Err(JsThrow);
            }
        };
        self.shadow.pop_to(saved_sp);
        Ok((iter, next_method))
    }

    /// ECMA-262 `IteratorStep` + `IteratorValue`: returns `Ok(None)` when done,
    /// `Ok(Some(val))` for each yielded value, or `Err(JsThrow)` on error.
    pub fn iterator_step(
        &mut self,
        iter: JsValue,
        next_method: JsValue,
    ) -> JsResult<Option<JsValue>> {
        let saved_sp = self.shadow.sp();
        if self.shadow.push(iter).is_none() || self.shadow.push(next_method).is_none() {
            self.shadow.pop_to(saved_sp);
            self.throw_range_error("Maximum call stack size exceeded");
            return Err(JsThrow);
        }
        let result = match self.call_value(next_method, iter, &[]) {
            Ok(v) => v,
            Err(JsThrow) => {
                self.shadow.pop_to(saved_sp);
                return Err(JsThrow);
            }
        };
        if !result.is_object() {
            self.shadow.pop_to(saved_sp);
            self.throw_type_error("Iterator result is not an object");
            return Err(JsThrow);
        }
        if self.shadow.push(result).is_none() {
            self.shadow.pop_to(saved_sp);
            self.throw_range_error("Maximum call stack size exceeded");
            return Err(JsThrow);
        }
        let done_val = match self.get_property_sym(result, SYM_DONE) {
            Ok(v) => v,
            Err(JsThrow) => {
                self.shadow.pop_to(saved_sp);
                return Err(JsThrow);
            }
        };
        if self.to_boolean(done_val) {
            self.shadow.pop_to(saved_sp);
            return Ok(None);
        }
        let value = match self.get_property_sym(result, SYM_VALUE) {
            Ok(v) => v,
            Err(JsThrow) => {
                self.shadow.pop_to(saved_sp);
                return Err(JsThrow);
            }
        };
        self.shadow.pop_to(saved_sp);
        Ok(Some(value))
    }

    /// ECMA-262 `IteratorClose(iterator, completion)`.
    ///
    /// When `is_abrupt_throw` is true, any exception thrown by `iterator.return()`
    /// is suppressed and the original `pending_exception` is preserved.
    pub fn iterator_close(&mut self, iter: JsValue, is_abrupt_throw: bool) -> JsResult<()> {
        let saved_sp = self.shadow.sp();
        let saved_exc = self.pending_exception;
        if self.shadow.push(iter).is_none() || self.shadow.push(saved_exc).is_none() {
            self.shadow.pop_to(saved_sp);
            if is_abrupt_throw {
                self.pending_exception = saved_exc;
                return Err(JsThrow);
            }
            self.throw_range_error("Maximum call stack size exceeded");
            return Err(JsThrow);
        }
        if is_abrupt_throw {
            self.pending_exception = JsValue::UNDEFINED;
        }
        let ret_method = match self.get_method(iter, SYM_RETURN) {
            Ok(m) => m,
            Err(JsThrow) => {
                self.shadow.pop_to(saved_sp);
                if is_abrupt_throw {
                    self.pending_exception = saved_exc;
                }
                return Err(JsThrow);
            }
        };
        if let Some(method) = ret_method {
            let inner = self.call_value(method, iter, &[]);
            if is_abrupt_throw {
                self.pending_exception = saved_exc;
                self.shadow.pop_to(saved_sp);
                return Err(JsThrow);
            }
            let inner_val = match inner {
                Ok(v) => v,
                Err(JsThrow) => {
                    self.shadow.pop_to(saved_sp);
                    return Err(JsThrow);
                }
            };
            if !inner_val.is_object() {
                self.shadow.pop_to(saved_sp);
                self.throw_type_error("Iterator result is not an object");
                return Err(JsThrow);
            }
        }
        self.shadow.pop_to(saved_sp);
        if is_abrupt_throw {
            self.pending_exception = saved_exc;
            Err(JsThrow)
        } else {
            Ok(())
        }
    }

    /// ECMA-262 `OrdinaryHasInstance(C, O)`.
    pub fn ordinary_has_instance(&mut self, ctor: JsValue, lhs: JsValue) -> JsResult<bool> {
        let Some(ctor_ref) = ctor.as_object_ref() else {
            return Ok(false);
        };
        if !self.heap.get_object(ctor_ref).is_callable() {
            return Ok(false);
        }
        // Unwrap bound functions per ECMA-262 7.3.19 step 2.
        if let ObjectKind::Function(JsFunction::Bound(b)) = &self.heap.get_object(ctor_ref).kind {
            let target = b.target;
            return self.instanceof_op(lhs, JsValue::from_object(target));
        }
        let Some(lhs_ref) = lhs.as_object_ref() else {
            return Ok(false);
        };
        let proto_val = self.get_property_sym(ctor, SYM_PROTOTYPE)?;
        let Some(target_proto) = proto_val.as_object_ref() else {
            self.throw_type_error("Function has non-object prototype in instanceof check");
            return Err(JsThrow);
        };
        let mut cur = self.heap.get_object(lhs_ref).proto;
        let mut hops = 0usize;
        while let Some(p) = cur {
            if p == target_proto {
                return Ok(true);
            }
            if hops > 512 {
                break;
            }
            hops += 1;
            cur = self.heap.get_object(p).proto;
        }
        Ok(false)
    }

    /// ECMA-262 `InstanceofOperator(V, target)` honoring `Symbol.hasInstance`.
    pub fn instanceof_op(&mut self, lhs: JsValue, rhs: JsValue) -> JsResult<bool> {
        let Some(ctor_ref) = rhs.as_object_ref() else {
            self.throw_type_error("Right-hand side of 'instanceof' is not an object");
            return Err(JsThrow);
        };
        let saved_sp = self.shadow.sp();
        if self.shadow.push(lhs).is_none() || self.shadow.push(rhs).is_none() {
            self.shadow.pop_to(saved_sp);
            self.throw_range_error("Maximum call stack size exceeded");
            return Err(JsThrow);
        }
        let handler = match self.get_method(rhs, SYM_WK_HAS_INSTANCE) {
            Ok(h) => h,
            Err(JsThrow) => {
                self.shadow.pop_to(saved_sp);
                return Err(JsThrow);
            }
        };
        if let Some(method) = handler {
            let res = self.call_value(method, rhs, &[lhs]);
            self.shadow.pop_to(saved_sp);
            return res.map(|v| self.to_boolean(v));
        }
        self.shadow.pop_to(saved_sp);
        if !self.heap.get_object(ctor_ref).is_callable() {
            self.throw_type_error("Right-hand side of 'instanceof' is not callable");
            return Err(JsThrow);
        }
        self.ordinary_has_instance(rhs, lhs)
    }

    pub fn inherits_from_object_proto(&self, obj: GcRef) -> bool {
        let mut cur = Some(obj);
        let mut hops = 0usize;
        while let Some(p) = cur {
            if p == self.intrinsics.object_proto {
                return true;
            }
            if hops > 512 {
                return false;
            }
            hops += 1;
            cur = self.heap.get_object(p).proto;
        }
        false
    }

    pub fn is_proto_cycle(&self, obj: GcRef, new_proto: GcRef) -> bool {
        let mut cur = Some(new_proto);
        let mut hops = 0usize;
        while let Some(p) = cur {
            if p == obj {
                return true;
            }
            if hops > 512 {
                return true;
            }
            hops += 1;
            cur = self.heap.get_object(p).proto;
        }
        false
    }

    /// Collects all own property keys (array indices, string keys, then Symbol
    /// keys) of an ordinary object in ECMA-262 `OrdinaryOwnPropertyKeys` order.
    pub fn ordinary_own_property_keys(&mut self, obj_ref: GcRef) -> JsResult<Vec<SymId>> {
        let mut keys = Vec::new();
        let mut array_indices: Vec<usize> = Vec::new();
        let mut is_array = false;
        let mut host_own_keys = Vec::new();
        match &self.heap.get_object(obj_ref).kind {
            ObjectKind::Array(elems) => {
                is_array = true;
                for (i, v) in elems.iter().enumerate() {
                    if !v.is_empty() {
                        array_indices.push(i);
                    }
                }
            }
            ObjectKind::TypedArray(ta) => {
                let len = crate::typed_array::typed_array_effective_len(&self.heap, **ta);
                for i in 0..len {
                    array_indices.push(i);
                }
            }
            ObjectKind::BoxedPrimitive(v) => {
                if let Some(sr) = v.as_string_ref() {
                    is_array = true;
                    let len = self.heap.get_string(sr).utf16_len();
                    for i in 0..len {
                        array_indices.push(i);
                    }
                }
            }
            ObjectKind::HostObject(data) => {
                let data = *data;
                if let Some(own_keys_fn) = self
                    .host_classes
                    .get(data.class_id.0 as usize)
                    .and_then(|c| c.own_keys)
                {
                    let saved = self.shadow.sp();
                    if self.shadow.push(JsValue::from_object(obj_ref)).is_none() {
                        self.throw_range_error("Maximum call stack size exceeded");
                        return Err(JsThrow);
                    }
                    let res = own_keys_fn(self, obj_ref, data.payload);
                    self.shadow.pop_to(saved);
                    host_own_keys = res?;
                }
            }
            _ => {}
        }
        let mut idx_props: Vec<(usize, SymId)> = Vec::with_capacity(array_indices.len());
        for i in array_indices {
            let s = i.to_string();
            let sym = self.interner.intern(&s);
            idx_props.push((i, sym));
        }
        let obj = self.heap.get_object(obj_ref);
        let check_idx = obj.has_index_props;
        let need_dedup = !host_own_keys.is_empty() || (!idx_props.is_empty() && check_idx);
        let mut seen: HashSet<SymId> = if need_dedup {
            idx_props.iter().map(|&(_, sym)| sym).collect()
        } else {
            HashSet::default()
        };
        let mut str_props: Vec<SymId> = Vec::new();
        let mut sym_props: Vec<SymId> = Vec::new();
        let mut idx_unsorted = false;
        for sym in host_own_keys {
            if !seen.insert(sym) {
                continue;
            }
            if sym.is_symbol() {
                sym_props.push(sym);
            } else if let Some(s) = self.interner.try_get(sym)
                && let Some(idx) = parse_array_index_str(s)
            {
                idx_props.push((idx, sym));
                idx_unsorted = true;
            } else {
                str_props.push(sym);
            }
        }
        let obj = self.heap.get_object(obj_ref);
        let mut has_length_prop = need_dedup && seen.contains(&SYM_LENGTH);
        obj.for_each_own_prop(&self.shapes, |p| {
            if obj
                .slots
                .get(p.slot as usize)
                .is_some_and(|v| !v.is_empty())
            {
                if need_dedup && !seen.insert(p.key) {
                    return;
                }
                if p.key == SYM_LENGTH {
                    has_length_prop = true;
                }
                if p.key.is_symbol() {
                    sym_props.push(p.key);
                } else if check_idx
                    && let Some(s) = self.interner.try_get(p.key)
                    && let Some(idx) = parse_array_index_str(s)
                {
                    idx_props.push((idx, p.key));
                    idx_unsorted = true;
                } else {
                    str_props.push(p.key);
                }
            }
        });
        if idx_unsorted {
            idx_props.sort_by_key(|&(i, _)| i);
        }
        keys.reserve(idx_props.len() + str_props.len() + sym_props.len() + usize::from(is_array));
        keys.extend(idx_props.into_iter().map(|(_, sym)| sym));
        if is_array && !has_length_prop {
            keys.push(SYM_LENGTH);
        }
        keys.extend(str_props);
        keys.extend(sym_props);
        Ok(keys)
    }

    /// Collects own enumerable string keys (honoring Proxy `ownKeys` and host class hooks) in O(N).
    pub fn own_enumerable_keys(&mut self, obj_ref: GcRef) -> JsResult<Vec<JsString>> {
        if matches!(self.heap.get_object(obj_ref).kind, ObjectKind::Proxy(_)) {
            let all = crate::proxy::mop_own_property_keys(self, obj_ref)?;
            let mut out = Vec::new();
            for sym in all {
                if sym.is_symbol() {
                    continue;
                }
                let desc = crate::proxy::mop_get_own_property_descriptor(self, obj_ref, sym)?;
                if !desc.is_undefined() {
                    let en = self.get_property_sym(desc, SYM_ENUMERABLE)?;
                    if self.to_boolean(en) {
                        out.push(self.interner.get_js_string(sym));
                    }
                }
            }
            return Ok(out);
        }
        let mut idx_keys: Vec<(usize, JsString)> = Vec::new();
        let mut host_syms = Vec::new();
        match &self.heap.get_object(obj_ref).kind {
            ObjectKind::Array(elems) => {
                for (i, v) in elems.iter().enumerate() {
                    if !v.is_empty() {
                        idx_keys.push((i, JsString::from(i.to_string())));
                    }
                }
            }
            ObjectKind::TypedArray(ta) => {
                let len = crate::typed_array::typed_array_effective_len(&self.heap, **ta);
                for i in 0..len {
                    idx_keys.push((i, JsString::from(i.to_string())));
                }
            }
            ObjectKind::BoxedPrimitive(v) => {
                if let Some(sr) = v.as_string_ref() {
                    let len = self.heap.get_string(sr).utf16_len();
                    for i in 0..len {
                        idx_keys.push((i, JsString::from(i.to_string())));
                    }
                }
            }
            ObjectKind::HostObject(data) => {
                let data = *data;
                if let Some(own_keys_fn) = self
                    .host_classes
                    .get(data.class_id.0 as usize)
                    .and_then(|c| c.own_keys)
                {
                    let saved = self.shadow.sp();
                    if self.shadow.push(JsValue::from_object(obj_ref)).is_none() {
                        self.throw_range_error("Maximum call stack size exceeded");
                        return Err(JsThrow);
                    }
                    let res = own_keys_fn(self, obj_ref, data.payload);
                    self.shadow.pop_to(saved);
                    host_syms = res?;
                }
            }
            _ => {}
        }

        // Fast O(N) path for standard objects without dynamic host keys or numeric shape keys:
        // own properties have unique keys by construction, so zero HashSet or sorting is needed.
        let obj = self.heap.get_object(obj_ref);
        if host_syms.is_empty() && !obj.has_index_props {
            let mut keys = Vec::with_capacity(idx_keys.len() + obj.prop_count(&self.shapes));
            keys.extend(idx_keys.into_iter().map(|(_, s)| s));
            obj.for_each_own_prop(&self.shapes, |p| {
                if p.attrs.enumerable()
                    && !p.key.is_symbol()
                    && obj
                        .slots
                        .get(p.slot as usize)
                        .is_some_and(|v| !v.is_empty())
                {
                    keys.push(self.interner.get_js_string(p.key));
                }
            });
            return Ok(keys);
        }

        // O(N) merge path when numeric shape keys or dynamic host keys are present.
        let mut seen_idx: HashSet<usize> = idx_keys.iter().map(|&(i, _)| i).collect();
        let mut seen_sym: HashSet<SymId> = HashSet::default();
        let mut str_keys: Vec<JsString> = Vec::new();
        for sym in host_syms {
            if sym.is_symbol() || !seen_sym.insert(sym) {
                continue;
            }
            if let Some(s) = self.interner.try_get(sym)
                && let Some(idx) = parse_array_index_str(s)
            {
                if seen_idx.insert(idx) {
                    idx_keys.push((idx, self.interner.get_js_string(sym)));
                }
            } else {
                str_keys.push(self.interner.get_js_string(sym));
            }
        }
        let check_idx = obj.has_index_props;
        obj.for_each_own_prop(&self.shapes, |p| {
            if p.attrs.enumerable()
                && !p.key.is_symbol()
                && obj
                    .slots
                    .get(p.slot as usize)
                    .is_some_and(|v| !v.is_empty())
            {
                if !seen_sym.insert(p.key) {
                    return;
                }
                if check_idx
                    && let Some(s) = self.interner.try_get(p.key)
                    && let Some(idx) = parse_array_index_str(s)
                {
                    if seen_idx.insert(idx) {
                        idx_keys.push((idx, self.interner.get_js_string(p.key)));
                    }
                } else {
                    str_keys.push(self.interner.get_js_string(p.key));
                }
            }
        });
        idx_keys.sort_by_key(|&(i, _)| i);
        let mut keys = Vec::with_capacity(idx_keys.len() + str_keys.len());
        keys.extend(idx_keys.into_iter().map(|(_, s)| s));
        keys.extend(str_keys);
        Ok(keys)
    }

    /// Collects own enumerable property keys (array indices, string keys, then
    /// enumerable Symbol keys) in ECMA-262 `OwnPropertyKeys` order, honoring Proxies
    /// and `HostObject` dynamic keys in O(N).
    pub fn own_enumerable_property_keys(&mut self, obj_ref: GcRef) -> JsResult<Vec<SymId>> {
        if matches!(self.heap.get_object(obj_ref).kind, ObjectKind::Proxy(_)) {
            let all = crate::proxy::mop_own_property_keys(self, obj_ref)?;
            let mut out = Vec::new();
            for sym in all {
                let desc = crate::proxy::mop_get_own_property_descriptor(self, obj_ref, sym)?;
                if !desc.is_undefined() {
                    let en = self.get_property_sym(desc, SYM_ENUMERABLE)?;
                    if self.to_boolean(en) {
                        out.push(sym);
                    }
                }
            }
            return Ok(out);
        }
        let mut idx_keys: Vec<(usize, SymId)> = Vec::new();
        let mut host_syms = Vec::new();
        let live_indices: Vec<usize> = match &self.heap.get_object(obj_ref).kind {
            ObjectKind::Array(elems) => elems
                .iter()
                .enumerate()
                .filter_map(|(i, v)| (!v.is_empty()).then_some(i))
                .collect(),
            ObjectKind::TypedArray(ta) => {
                (0..crate::typed_array::typed_array_effective_len(&self.heap, **ta)).collect()
            }
            ObjectKind::BoxedPrimitive(inner) if inner.is_string() => {
                let s_ref = inner.as_string_ref().unwrap();
                (0..self.heap.get_string(s_ref).utf16_len()).collect()
            }
            ObjectKind::HostObject(data) => {
                let data = *data;
                if let Some(own_keys_fn) = self
                    .host_classes
                    .get(data.class_id.0 as usize)
                    .and_then(|c| c.own_keys)
                {
                    let saved = self.shadow.sp();
                    if self.shadow.push(JsValue::from_object(obj_ref)).is_none() {
                        self.throw_range_error("Maximum call stack size exceeded");
                        return Err(JsThrow);
                    }
                    let res = own_keys_fn(self, obj_ref, data.payload);
                    self.shadow.pop_to(saved);
                    host_syms = res?;
                }
                Vec::new()
            }
            _ => Vec::new(),
        };
        for i in live_indices {
            let s = i.to_string();
            idx_keys.push((i, self.interner.intern(&s)));
        }
        let obj = self.heap.get_object(obj_ref);
        if host_syms.is_empty() && !obj.has_index_props {
            let mut keys = Vec::with_capacity(idx_keys.len() + obj.prop_count(&self.shapes));
            keys.extend(idx_keys.into_iter().map(|(_, sym)| sym));
            let mut sym_keys = Vec::new();
            obj.for_each_own_prop(&self.shapes, |p| {
                if p.attrs.enumerable()
                    && obj
                        .slots
                        .get(p.slot as usize)
                        .is_some_and(|v| !v.is_empty())
                {
                    if p.key.is_symbol() {
                        sym_keys.push(p.key);
                    } else {
                        keys.push(p.key);
                    }
                }
            });
            keys.extend(sym_keys);
            return Ok(keys);
        }

        let mut seen_idx: HashSet<usize> = idx_keys.iter().map(|&(i, _)| i).collect();
        let mut seen_sym: HashSet<SymId> = HashSet::default();
        let mut str_keys: Vec<SymId> = Vec::new();
        let mut sym_keys: Vec<SymId> = Vec::new();
        for sym in host_syms {
            if !seen_sym.insert(sym) {
                continue;
            }
            if sym.is_symbol() {
                sym_keys.push(sym);
            } else if let Some(s) = self.interner.try_get(sym)
                && let Some(idx) = parse_array_index_str(s)
            {
                if seen_idx.insert(idx) {
                    idx_keys.push((idx, sym));
                }
            } else {
                str_keys.push(sym);
            }
        }
        let check_idx = obj.has_index_props;
        obj.for_each_own_prop(&self.shapes, |p| {
            if p.attrs.enumerable()
                && obj
                    .slots
                    .get(p.slot as usize)
                    .is_some_and(|v| !v.is_empty())
            {
                if !seen_sym.insert(p.key) {
                    return;
                }
                if p.key.is_symbol() {
                    sym_keys.push(p.key);
                } else if check_idx
                    && let Some(s) = self.interner.try_get(p.key)
                    && let Some(idx) = parse_array_index_str(s)
                {
                    if seen_idx.insert(idx) {
                        idx_keys.push((idx, p.key));
                    }
                } else {
                    str_keys.push(p.key);
                }
            }
        });
        idx_keys.sort_by_key(|&(i, _)| i);
        let mut keys = Vec::with_capacity(idx_keys.len() + str_keys.len() + sym_keys.len());
        keys.extend(idx_keys.into_iter().map(|(_, sym)| sym));
        keys.extend(str_keys);
        keys.extend(sym_keys);
        Ok(keys)
    }

    /// Collects all own Symbol property keys (enumerable and non-enumerable) in insertion order.
    pub fn own_symbol_keys(&self, obj_ref: GcRef) -> Vec<u32> {
        let obj = self.heap.get_object(obj_ref);
        let mut out = Vec::new();
        obj.for_each_own_prop(&self.shapes, |p| {
            if let Some(sym_id) = p.key.as_js_symbol()
                && obj
                    .slots
                    .get(p.slot as usize)
                    .is_some_and(|v| !v.is_empty())
            {
                out.push(sym_id);
            }
        });
        out
    }

    /// Collects all own + inherited enumerable keys for `for..in` (honoring Proxy traps).
    pub fn for_in_keys(&mut self, val: JsValue) -> JsResult<Vec<JsString>> {
        if val.is_nullish() {
            return Ok(Vec::new());
        }
        let mut seen: HashSet<SymId> = HashSet::default();
        let mut out = Vec::new();
        if let Some(s_ref) = val.as_string_ref() {
            let len = self.heap.get_string(s_ref).utf16_len();
            for i in 0..len {
                let s = i.to_string();
                let sym = self.interner.intern(&s);
                if seen.insert(sym) {
                    out.push(JsString::from(s));
                }
            }
        }
        let mut cur = self.prototype_for_value(val);
        let mut hops = 0usize;
        while let Some(r) = cur {
            if hops > 512 {
                break;
            }
            hops += 1;
            for k in self.own_enumerable_keys(r)? {
                let sym = self.interner.intern_js_string(&k);
                if seen.insert(sym) {
                    out.push(k);
                }
            }
            cur = crate::proxy::mop_get_prototype_of(self, r)?;
        }
        Ok(out)
    }

    /// Implements `Object.defineProperty(obj, key, desc)` (throws `TypeError` on rejection).
    pub fn define_property_from_desc(
        &mut self,
        obj_ref: GcRef,
        key: SymId,
        desc: JsValue,
    ) -> JsResult<()> {
        if !crate::proxy::mop_define_own_property(self, obj_ref, key, desc)? {
            let k = self.format_key(key);
            self.throw_type_error(&format!("Cannot define property '{k}'"));
            return Err(JsThrow);
        }
        Ok(())
    }

    /// Ordinary `[[DefineOwnProperty]]` returning `Ok(false)` on descriptor/extensibility
    /// rejection (throwing only on invalid descriptor objects per `ToPropertyDescriptor`).
    pub fn ordinary_define_own_property(
        &mut self,
        obj_ref: GcRef,
        key: SymId,
        desc: JsValue,
    ) -> JsResult<bool> {
        let Some(desc_ref) = desc.as_object_ref() else {
            self.throw_type_error("Property description must be an object");
            return Err(JsThrow);
        };
        let has_get = crate::proxy::mop_has_property(self, desc_ref, SYM_GET)?;
        let has_set = crate::proxy::mop_has_property(self, desc_ref, SYM_SET)?;
        let has_value = crate::proxy::mop_has_property(self, desc_ref, SYM_VALUE)?;
        let has_writable = crate::proxy::mop_has_property(self, desc_ref, SYM_WRITABLE)?;
        if (has_get || has_set) && (has_value || has_writable) {
            self.throw_type_error(
                "Invalid property descriptor. Cannot both specify accessors and a value or writable attribute",
            );
            return Err(JsThrow);
        }

        // Array exotic `[[DefineOwnProperty]]` for `length` and array indices
        // (ECMA-262 10.4.2.1; required for `Object.defineProperty(arr, ...)` and
        // proxied `Array.prototype` writes forwarded via `ordinary_set_on_receiver`).
        if self.heap.get_object(obj_ref).is_array() && !(has_get || has_set) {
            if key == SYM_LENGTH {
                let (frozen_elements, sealed_elements) = {
                    let o = self.heap.get_object(obj_ref);
                    (o.frozen_elements, o.sealed_elements)
                };
                let has_enum = crate::proxy::mop_has_property(self, desc_ref, SYM_ENUMERABLE)?;
                if has_enum {
                    let v = self.get_property_sym(desc, SYM_ENUMERABLE)?;
                    if self.to_boolean(v) {
                        return Ok(false);
                    }
                }
                let has_conf = crate::proxy::mop_has_property(self, desc_ref, SYM_CONFIGURABLE)?;
                if has_conf {
                    let v = self.get_property_sym(desc, SYM_CONFIGURABLE)?;
                    if self.to_boolean(v) {
                        return Ok(false);
                    }
                }
                if has_writable {
                    let w = self.get_property_sym(desc, SYM_WRITABLE)?;
                    if frozen_elements && self.to_boolean(w) {
                        return Ok(false);
                    }
                }
                if has_value {
                    let val = self.get_property_sym(desc, SYM_VALUE)?;
                    let n = self.to_number(val)?;
                    if !n.is_finite() || n < 0.0 || n.fract() != 0.0 || n > u32::MAX as f64 {
                        self.throw_range_error("Invalid array length");
                        return Err(JsThrow);
                    }
                    let new_len = n as usize;
                    if frozen_elements {
                        let cur_len = match &self.heap.get_object(obj_ref).kind {
                            ObjectKind::Array(e) => e.len(),
                            _ => 0,
                        };
                        return Ok(new_len == cur_len);
                    }
                    if let ObjectKind::Array(elems) = &mut self.heap.get_object_mut(obj_ref).kind {
                        if new_len < elems.len() {
                            if sealed_elements {
                                return Ok(false);
                            }
                            elems.truncate(new_len);
                        } else if new_len > elems.len() {
                            let added = new_len - elems.len();
                            if added > 16_777_216 {
                                self.throw_range_error("Invalid array length");
                                return Err(JsThrow);
                            }
                            elems.resize(new_len, JsValue::EMPTY);
                            self.heap.charge_bytes(added * 8);
                        }
                    }
                }
                if has_writable {
                    let w = self.get_property_sym(desc, SYM_WRITABLE)?;
                    if !self.to_boolean(w) {
                        self.heap.get_object_mut(obj_ref).frozen_elements = true;
                    }
                }
                return Ok(true);
            }
            if let Some(key_str) = self.interner.try_get(key)
                && let Some(idx) = parse_array_index_str(key_str)
            {
                let value = if has_value {
                    self.get_property_sym(desc, SYM_VALUE)?
                } else {
                    match &self.heap.get_object(obj_ref).kind {
                        ObjectKind::Array(elems) => elems
                            .get(idx)
                            .copied()
                            .filter(|v| !v.is_empty())
                            .unwrap_or(JsValue::UNDEFINED),
                        _ => JsValue::UNDEFINED,
                    }
                };
                return self.set_array_element(obj_ref, idx, value, false);
            }
        }

        let existing = self.heap.get_object(obj_ref).lookup_prop(&self.shapes, key);

        if existing.is_none() && !self.heap.get_object(obj_ref).extensible {
            return Ok(false);
        }

        let enumerable = if crate::proxy::mop_has_property(self, desc_ref, SYM_ENUMERABLE)? {
            let v = self.get_property_sym(desc, SYM_ENUMERABLE)?;
            self.to_boolean(v)
        } else {
            existing.is_some_and(|p| p.attrs.enumerable())
        };
        let configurable = if crate::proxy::mop_has_property(self, desc_ref, SYM_CONFIGURABLE)? {
            let v = self.get_property_sym(desc, SYM_CONFIGURABLE)?;
            self.to_boolean(v)
        } else {
            existing.is_some_and(|p| p.attrs.configurable())
        };

        if let Some(ex) = existing
            && !ex.attrs.configurable()
        {
            if configurable || enumerable != ex.attrs.enumerable() {
                return Ok(false);
            }
            if (has_get || has_set) && !ex.attrs.is_accessor() {
                return Ok(false);
            }
            if (has_value || has_writable) && ex.attrs.is_accessor() {
                return Ok(false);
            }
        }

        if has_get || has_set {
            let saved_sp = self.shadow.sp();
            let getter = if has_get {
                let g = self.get_property_sym(desc, SYM_GET)?;
                if !g.is_undefined() && !self.is_callable(g) {
                    self.throw_type_error("Getter must be a function");
                    return Err(JsThrow);
                }
                g
            } else if let Some(ex) = existing
                && let Some(acc_ref) =
                    self.heap.get_object(obj_ref).slots[ex.slot as usize].as_accessor_ref()
            {
                self.heap.get_accessor(acc_ref).0
            } else {
                JsValue::UNDEFINED
            };
            if self.shadow.push(getter).is_none() {
                self.throw_range_error("Maximum call stack size exceeded");
                return Err(JsThrow);
            }
            let setter = if has_set {
                let s = match self.get_property_sym(desc, SYM_SET) {
                    Ok(v) => v,
                    Err(JsThrow) => {
                        self.shadow.pop_to(saved_sp);
                        return Err(JsThrow);
                    }
                };
                if !s.is_undefined() && !self.is_callable(s) {
                    self.shadow.pop_to(saved_sp);
                    self.throw_type_error("Setter must be a function");
                    return Err(JsThrow);
                }
                s
            } else if let Some(ex) = existing
                && let Some(acc_ref) =
                    self.heap.get_object(obj_ref).slots[ex.slot as usize].as_accessor_ref()
            {
                self.heap.get_accessor(acc_ref).1
            } else {
                JsValue::UNDEFINED
            };
            if let Some(ex) = existing
                && !ex.attrs.configurable()
                && let Some(acc_ref) =
                    self.heap.get_object(obj_ref).slots[ex.slot as usize].as_accessor_ref()
            {
                let (old_g, old_s) = self.heap.get_accessor(acc_ref);
                if (has_get && !self.same_value(old_g, getter))
                    || (has_set && !self.same_value(old_s, setter))
                {
                    self.shadow.pop_to(saved_sp);
                    return Ok(false);
                }
            }
            self.shadow.pop_to(saved_sp);
            self.define_own_accessor_property(
                obj_ref,
                key,
                getter,
                setter,
                PropertyAttrs::accessor(enumerable, configurable),
            );
        } else {
            let writable = if has_writable {
                let w = self.get_property_sym(desc, SYM_WRITABLE)?;
                self.to_boolean(w)
            } else {
                existing.is_some_and(|p| p.attrs.writable())
            };
            let value = if has_value {
                self.get_property_sym(desc, SYM_VALUE)?
            } else if let Some(ex) = existing {
                let s = self.heap.get_object(obj_ref).slots[ex.slot as usize];
                if !s.is_special_slot() {
                    s
                } else {
                    JsValue::UNDEFINED
                }
            } else {
                JsValue::UNDEFINED
            };
            if let Some(ex) = existing
                && !ex.attrs.configurable()
                && !ex.attrs.writable()
            {
                if writable {
                    return Ok(false);
                }
                let old = self.heap.get_object(obj_ref).slots[ex.slot as usize];
                if !old.is_special_slot() && !self.same_value(old, value) {
                    return Ok(false);
                }
            }
            self.define_own_data_property(
                obj_ref,
                key,
                value,
                PropertyAttrs::new(writable, enumerable, configurable),
            );
        }
        Ok(true)
    }

    /// Implements `Object.getOwnPropertyDescriptor(obj, key)`.
    pub fn get_own_property_descriptor(&mut self, obj_ref: GcRef, key: SymId) -> JsValue {
        let Some(prop) = self.heap.get_object(obj_ref).lookup_prop(&self.shapes, key) else {
            // Array length / numeric index descriptors.
            let (frozen_elems, sealed_elems) = {
                let o = self.heap.get_object(obj_ref);
                (o.frozen_elements, o.sealed_elements)
            };
            if let ObjectKind::Array(elems) = &self.heap.get_object(obj_ref).kind {
                if key == SYM_LENGTH {
                    let len = elems.len() as f64;
                    let d = self.alloc_ordinary_object();
                    let dr = d.as_object_ref().unwrap();
                    self.define_own_data_property(
                        dr,
                        SYM_VALUE,
                        JsValue::from_number(len),
                        PropertyAttrs::DATA_DEFAULT,
                    );
                    self.define_own_data_property(
                        dr,
                        SYM_WRITABLE,
                        JsValue::from_bool(!frozen_elems),
                        PropertyAttrs::DATA_DEFAULT,
                    );
                    self.define_own_data_property(
                        dr,
                        SYM_ENUMERABLE,
                        JsValue::FALSE,
                        PropertyAttrs::DATA_DEFAULT,
                    );
                    self.define_own_data_property(
                        dr,
                        SYM_CONFIGURABLE,
                        JsValue::FALSE,
                        PropertyAttrs::DATA_DEFAULT,
                    );
                    return d;
                }
                if let Some(key_str) = self.interner.try_get(key)
                    && let Some(idx) = parse_array_index_str(key_str)
                    && let Some(&val) = elems.get(idx)
                    && !val.is_empty()
                {
                    let d = self.alloc_ordinary_object();
                    let dr = d.as_object_ref().unwrap();
                    self.define_own_data_property(dr, SYM_VALUE, val, PropertyAttrs::DATA_DEFAULT);
                    self.define_own_data_property(
                        dr,
                        SYM_WRITABLE,
                        JsValue::from_bool(!frozen_elems),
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
                        JsValue::from_bool(!(frozen_elems || sealed_elems)),
                        PropertyAttrs::DATA_DEFAULT,
                    );
                    return d;
                }
            }
            if let ObjectKind::TypedArray(ta) = &self.heap.get_object(obj_ref).kind
                && let Some(key_str) = self.interner.try_get(key)
                && let Some(idx) = parse_array_index_str(key_str)
                && idx < crate::typed_array::typed_array_effective_len(&self.heap, **ta)
            {
                let val = crate::typed_array::read_typed_array_elem(self, obj_ref, idx);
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
                return d;
            }
            if let ObjectKind::BoxedPrimitive(v) = self.heap.get_object(obj_ref).kind
                && let Some(sr) = v.as_string_ref()
            {
                let len = self.heap.get_string(sr).utf16_len();
                if key == SYM_LENGTH {
                    let d = self.alloc_ordinary_object();
                    let dr = d.as_object_ref().unwrap();
                    self.define_own_data_property(
                        dr,
                        SYM_VALUE,
                        JsValue::from_number(len as f64),
                        PropertyAttrs::DATA_DEFAULT,
                    );
                    self.define_own_data_property(
                        dr,
                        SYM_WRITABLE,
                        JsValue::FALSE,
                        PropertyAttrs::DATA_DEFAULT,
                    );
                    self.define_own_data_property(
                        dr,
                        SYM_ENUMERABLE,
                        JsValue::FALSE,
                        PropertyAttrs::DATA_DEFAULT,
                    );
                    self.define_own_data_property(
                        dr,
                        SYM_CONFIGURABLE,
                        JsValue::FALSE,
                        PropertyAttrs::DATA_DEFAULT,
                    );
                    return d;
                }
                if let Some(key_str) = self.interner.try_get(key)
                    && let Some(idx) = parse_array_index_str(key_str)
                    && let Some(cu) = self.heap.get_string(sr).code_unit_at(idx)
                {
                    let mut rt = self.inhibit_gc();
                    let ch = rt.alloc_string(JsString::from_utf16(vec![cu]));
                    let d = rt.alloc_ordinary_object();
                    let dr = d.as_object_ref().unwrap();
                    rt.define_own_data_property(dr, SYM_VALUE, ch, PropertyAttrs::DATA_DEFAULT);
                    rt.define_own_data_property(
                        dr,
                        SYM_WRITABLE,
                        JsValue::FALSE,
                        PropertyAttrs::DATA_DEFAULT,
                    );
                    rt.define_own_data_property(
                        dr,
                        SYM_ENUMERABLE,
                        JsValue::TRUE,
                        PropertyAttrs::DATA_DEFAULT,
                    );
                    rt.define_own_data_property(
                        dr,
                        SYM_CONFIGURABLE,
                        JsValue::FALSE,
                        PropertyAttrs::DATA_DEFAULT,
                    );
                    return d;
                }
            }
            return JsValue::UNDEFINED;
        };
        let slot = self.heap.get_object(obj_ref).slots[prop.slot as usize];
        if slot.is_empty() {
            if let ObjectKind::TypedArray(ta) = &self.heap.get_object(obj_ref).kind
                && let Some(key_str) = self.interner.try_get(key)
                && let Some(idx) = parse_array_index_str(key_str)
                && idx < crate::typed_array::typed_array_effective_len(&self.heap, **ta)
            {
                let val = crate::typed_array::read_typed_array_elem(self, obj_ref, idx);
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
                return d;
            }
            if let ObjectKind::BoxedPrimitive(v) = self.heap.get_object(obj_ref).kind
                && let Some(sr) = v.as_string_ref()
            {
                let len = self.heap.get_string(sr).utf16_len();
                if key == SYM_LENGTH {
                    let d = self.alloc_ordinary_object();
                    let dr = d.as_object_ref().unwrap();
                    self.define_own_data_property(
                        dr,
                        SYM_VALUE,
                        JsValue::from_number(len as f64),
                        PropertyAttrs::DATA_DEFAULT,
                    );
                    self.define_own_data_property(
                        dr,
                        SYM_WRITABLE,
                        JsValue::FALSE,
                        PropertyAttrs::DATA_DEFAULT,
                    );
                    self.define_own_data_property(
                        dr,
                        SYM_ENUMERABLE,
                        JsValue::FALSE,
                        PropertyAttrs::DATA_DEFAULT,
                    );
                    self.define_own_data_property(
                        dr,
                        SYM_CONFIGURABLE,
                        JsValue::FALSE,
                        PropertyAttrs::DATA_DEFAULT,
                    );
                    return d;
                }
                if let Some(key_str) = self.interner.try_get(key)
                    && let Some(idx) = parse_array_index_str(key_str)
                    && let Some(cu) = self.heap.get_string(sr).code_unit_at(idx)
                {
                    let mut rt = self.inhibit_gc();
                    let ch = rt.alloc_string(JsString::from_utf16(vec![cu]));
                    let d = rt.alloc_ordinary_object();
                    let dr = d.as_object_ref().unwrap();
                    rt.define_own_data_property(dr, SYM_VALUE, ch, PropertyAttrs::DATA_DEFAULT);
                    rt.define_own_data_property(
                        dr,
                        SYM_WRITABLE,
                        JsValue::FALSE,
                        PropertyAttrs::DATA_DEFAULT,
                    );
                    rt.define_own_data_property(
                        dr,
                        SYM_ENUMERABLE,
                        JsValue::TRUE,
                        PropertyAttrs::DATA_DEFAULT,
                    );
                    rt.define_own_data_property(
                        dr,
                        SYM_CONFIGURABLE,
                        JsValue::FALSE,
                        PropertyAttrs::DATA_DEFAULT,
                    );
                    return d;
                }
            }
            return JsValue::UNDEFINED;
        }
        let saved_sp = self.shadow.sp();
        let pushed = self.shadow.push(slot).is_some();
        let d = self.alloc_ordinary_object();
        let dr = d.as_object_ref().unwrap();
        if let Some(acc_ref) = slot.as_accessor_ref() {
            let (getter, setter) = self.heap.get_accessor(acc_ref);
            self.define_own_data_property(dr, SYM_GET, getter, PropertyAttrs::DATA_DEFAULT);
            self.define_own_data_property(dr, SYM_SET, setter, PropertyAttrs::DATA_DEFAULT);
        } else {
            self.define_own_data_property(dr, SYM_VALUE, slot, PropertyAttrs::DATA_DEFAULT);
            self.define_own_data_property(
                dr,
                SYM_WRITABLE,
                JsValue::from_bool(prop.attrs.writable()),
                PropertyAttrs::DATA_DEFAULT,
            );
        }
        if pushed {
            self.shadow.pop_to(saved_sp);
        }
        self.define_own_data_property(
            dr,
            SYM_ENUMERABLE,
            JsValue::from_bool(prop.attrs.enumerable()),
            PropertyAttrs::DATA_DEFAULT,
        );
        self.define_own_data_property(
            dr,
            SYM_CONFIGURABLE,
            JsValue::from_bool(prop.attrs.configurable()),
            PropertyAttrs::DATA_DEFAULT,
        );
        d
    }

    // -----------------------------------------------------------------------
    // Global lexical bindings (`let` / `const`)
    // -----------------------------------------------------------------------

    pub fn define_global_lex(&mut self, name: SymId, val: JsValue, is_const: bool) {
        self.global_lex.insert(name, (val, is_const));
    }

    pub fn get_global_binding(&mut self, name: SymId) -> JsResult<JsValue> {
        if let Some(&(val, _)) = self.global_lex.get(&name) {
            if val.is_empty() {
                let s = self.interner.get(name).into_owned();
                self.throw_reference_error(&format!("Cannot access '{s}' before initialization"));
                return Err(JsThrow);
            }
            return Ok(val);
        }
        if self.has_property_sym(self.global_obj, name) {
            return self.get_property_sym(JsValue::from_object(self.global_obj), name);
        }
        let s = self.interner.get(name).into_owned();
        self.throw_reference_error(&format!("{s} is not defined"));
        Err(JsThrow)
    }

    pub fn set_global_binding(&mut self, name: SymId, val: JsValue, strict: bool) -> JsResult<()> {
        if let Some(entry) = self.global_lex.get_mut(&name) {
            if entry.0.is_empty() {
                let s = self.interner.get(name).into_owned();
                self.throw_reference_error(&format!("Cannot access '{s}' before initialization"));
                return Err(JsThrow);
            }
            if entry.1 {
                let s = self.interner.get(name).into_owned();
                self.throw_type_error(&format!("Assignment to constant variable '{s}'"));
                return Err(JsThrow);
            }
            entry.0 = val;
            return Ok(());
        }
        if strict && !self.has_property_sym(self.global_obj, name) {
            let s = self.interner.get(name).into_owned();
            self.throw_reference_error(&format!("{s} is not defined"));
            return Err(JsThrow);
        }
        self.set_property_sym(JsValue::from_object(self.global_obj), name, val, strict)?;
        Ok(())
    }

    // -----------------------------------------------------------------------
    // ECMAScript Type Conversions & Equality
    // -----------------------------------------------------------------------

    #[inline]
    pub fn is_callable(&self, val: JsValue) -> bool {
        val.as_object_ref()
            .is_some_and(|r| self.heap.get_object(r).is_callable())
    }

    /// ECMA-262 ES2023 `CanBeHeldWeakly(v)`: any Object or non-registered Symbol.
    #[inline]
    pub fn can_be_held_weakly(&self, val: JsValue) -> Option<crate::gc::WeakKey> {
        if let Some(r) = val.as_object_ref() {
            return Some(crate::gc::WeakKey::Object(r));
        }
        if let Some(sym_id) = val.as_symbol_id()
            && !self.symbol_registry_rev.contains_key(&sym_id)
        {
            return Some(crate::gc::WeakKey::Symbol(sym_id));
        }
        None
    }

    pub fn is_constructor(&self, val: JsValue) -> bool {
        let Some(r) = val.as_object_ref() else {
            return false;
        };
        match &self.heap.get_object(r).kind {
            ObjectKind::Function(JsFunction::Compiled { is_constructor, .. })
            | ObjectKind::Function(JsFunction::Native { is_constructor, .. })
            | ObjectKind::Function(JsFunction::HostExt { is_constructor, .. }) => *is_constructor,
            ObjectKind::Function(JsFunction::Bound(b)) => {
                self.is_constructor(JsValue::from_object(b.target))
            }
            ObjectKind::Proxy(p) => p.is_constructor,
            _ => false,
        }
    }

    #[inline]
    pub fn typeof_str(&self, val: JsValue) -> &'static str {
        if val.is_number() {
            return "number";
        }
        match val.hi_tag() {
            TAG_UNDEFINED => "undefined",
            TAG_NULL => "object",
            TAG_BOOL => "boolean",
            TAG_STRING => "string",
            TAG_BIGINT => "bigint",
            TAG_SYMBOL => "symbol",
            TAG_OBJECT => {
                if self.is_callable(val) {
                    "function"
                } else {
                    "object"
                }
            }
            _ => "undefined",
        }
    }

    #[inline]
    pub fn to_boolean(&self, val: JsValue) -> bool {
        if let Some(i) = val.as_int() {
            return i != 0;
        }
        if val.is_f64() {
            let n = f64::from_bits(val.to_bits());
            return n != 0.0 && !n.is_nan();
        }
        match val.hi_tag() {
            TAG_UNDEFINED | TAG_NULL | TAG_EMPTY => false,
            TAG_BOOL => val.lo_u32() != 0,
            TAG_STRING => !self.heap.get_string(GcRef(val.lo_u32())).is_empty(),
            TAG_BIGINT => !self.heap.get_bigint(GcRef(val.lo_u32())).is_zero(),
            TAG_OBJECT | TAG_SYMBOL => true,
            _ => false,
        }
    }

    /// ECMA-262 `ToPrimitive(val, hint)` honoring `Symbol.toPrimitive`.
    pub fn to_primitive_hint(&mut self, val: JsValue, hint: ToPrimitiveHint) -> JsResult<JsValue> {
        if !val.is_object() {
            return Ok(val);
        }
        let saved_sp = self.shadow.sp();
        if self.shadow.push(val).is_none() {
            self.throw_range_error("Maximum call stack size exceeded");
            return Err(JsThrow);
        }
        let exotic = match self.get_method(val, SYM_WK_TO_PRIMITIVE) {
            Ok(m) => m,
            Err(JsThrow) => {
                self.shadow.pop_to(saved_sp);
                return Err(JsThrow);
            }
        };
        if let Some(method) = exotic {
            if self.shadow.push(method).is_none() {
                self.shadow.pop_to(saved_sp);
                self.throw_range_error("Maximum call stack size exceeded");
                return Err(JsThrow);
            }
            let hint_val = self.alloc_string(hint.as_str().to_owned());
            let res = self.call_value(method, val, &[hint_val]);
            self.shadow.pop_to(saved_sp);
            let res = res?;
            if !res.is_object() {
                return Ok(res);
            }
            self.throw_type_error("Cannot convert object to primitive value");
            return Err(JsThrow);
        }
        let prefer_string = hint == ToPrimitiveHint::String;
        let methods = if prefer_string {
            [SYM_TO_STRING, SYM_VALUE_OF]
        } else {
            [SYM_VALUE_OF, SYM_TO_STRING]
        };
        for sym in methods {
            let method = match self.get_property_sym(val, sym) {
                Ok(m) => m,
                Err(JsThrow) => {
                    self.shadow.pop_to(saved_sp);
                    return Err(JsThrow);
                }
            };
            if self.is_callable(method) {
                let res = match self.call_value(method, val, &[]) {
                    Ok(r) => r,
                    Err(JsThrow) => {
                        self.shadow.pop_to(saved_sp);
                        return Err(JsThrow);
                    }
                };
                if !res.is_object() {
                    self.shadow.pop_to(saved_sp);
                    return Ok(res);
                }
            }
        }
        self.shadow.pop_to(saved_sp);
        self.throw_type_error("Cannot convert object to primitive value");
        Err(JsThrow)
    }

    pub fn to_number(&mut self, val: JsValue) -> JsResult<f64> {
        if let Some(n) = val.as_number() {
            return Ok(n);
        }
        match val.hi_tag() {
            TAG_UNDEFINED => Ok(f64::NAN),
            TAG_NULL => Ok(0.0),
            TAG_BOOL => Ok(if val.lo_u32() != 0 { 1.0 } else { 0.0 }),
            TAG_STRING => {
                let s = self.heap.get_string(GcRef(val.lo_u32()));
                if let Some(ascii) = s.as_ascii_str() {
                    Ok(string_to_number(ascii))
                } else {
                    Ok(string_to_number(&s.to_rust_string_lossy()))
                }
            }
            TAG_BIGINT => {
                self.throw_type_error("Cannot convert a BigInt value to a number");
                Err(JsThrow)
            }
            TAG_SYMBOL => {
                self.throw_type_error("Cannot convert a Symbol value to a number");
                Err(JsThrow)
            }
            TAG_OBJECT => {
                let prim = self.to_primitive_hint(val, ToPrimitiveHint::Number)?;
                self.to_number(prim)
            }
            _ => Ok(f64::NAN),
        }
    }

    /// ECMA-262 `ToNumeric(value)`: returns a Number or BigInt `JsValue`.
    pub fn to_numeric(&mut self, val: JsValue) -> JsResult<JsValue> {
        if val.is_number() || val.is_bigint() {
            return Ok(val);
        }
        let prim = self.to_primitive_hint(val, ToPrimitiveHint::Number)?;
        if prim.is_bigint() {
            return Ok(prim);
        }
        Ok(JsValue::from_number(self.to_number(prim)?))
    }

    /// ECMA-262 `ToBigInt(argument)`.
    pub fn to_bigint(&mut self, val: JsValue) -> JsResult<crate::bigint::JsBigInt> {
        let prim = self.to_primitive_hint(val, ToPrimitiveHint::Number)?;
        if let Some(br) = prim.as_bigint_ref() {
            return Ok(self.heap.get_bigint(br).clone());
        }
        if let Some(b) = prim.as_bool() {
            return Ok(if b {
                crate::bigint::JsBigInt::one()
            } else {
                crate::bigint::JsBigInt::zero()
            });
        }
        if let Some(sr) = prim.as_string_ref() {
            let s = self.heap.get_string(sr).to_rust_string_lossy();
            if let Some(bi) = crate::bigint::JsBigInt::parse_js_string(&s) {
                return Ok(bi);
            }
            self.throw_syntax_error(&format!("Cannot convert {s} to a BigInt"));
            return Err(JsThrow);
        }
        self.throw_type_error("Cannot convert value to a BigInt");
        Err(JsThrow)
    }

    pub fn to_js_string(&mut self, val: JsValue) -> JsResult<crate::js_string::JsString> {
        if let Some(i) = val.as_int() {
            return Ok(crate::js_string::JsString::Ascii(i.to_string()));
        }
        if val.is_f64() {
            return Ok(crate::js_string::JsString::Ascii(format_number(
                f64::from_bits(val.to_bits()),
            )));
        }
        match val.hi_tag() {
            TAG_UNDEFINED => Ok(crate::js_string::JsString::Ascii("undefined".to_owned())),
            TAG_NULL => Ok(crate::js_string::JsString::Ascii("null".to_owned())),
            TAG_BOOL => Ok(crate::js_string::JsString::Ascii(
                if val.lo_u32() != 0 { "true" } else { "false" }.to_owned(),
            )),
            TAG_STRING => Ok(self.heap.get_string(GcRef(val.lo_u32())).clone()),
            TAG_BIGINT => Ok(crate::js_string::JsString::Ascii(
                self.heap
                    .get_bigint(GcRef(val.lo_u32()))
                    .to_radix_string(10),
            )),
            TAG_SYMBOL => {
                self.throw_type_error("Cannot convert a Symbol value to a string");
                Err(JsThrow)
            }
            TAG_OBJECT => {
                let prim = self.to_primitive_hint(val, ToPrimitiveHint::String)?;
                self.to_js_string(prim)
            }
            _ => Ok(crate::js_string::JsString::Ascii("undefined".to_owned())),
        }
    }

    pub fn to_string_rust(&mut self, val: JsValue) -> JsResult<String> {
        if let Some(i) = val.as_int() {
            return Ok(i.to_string());
        }
        if val.is_f64() {
            return Ok(format_number(f64::from_bits(val.to_bits())));
        }
        match val.hi_tag() {
            TAG_UNDEFINED => Ok("undefined".to_owned()),
            TAG_NULL => Ok("null".to_owned()),
            TAG_BOOL => Ok(if val.lo_u32() != 0 { "true" } else { "false" }.to_owned()),
            TAG_STRING => Ok(self
                .heap
                .get_string(GcRef(val.lo_u32()))
                .to_rust_string_lossy()),
            TAG_BIGINT => Ok(self
                .heap
                .get_bigint(GcRef(val.lo_u32()))
                .to_radix_string(10)),
            TAG_SYMBOL => {
                self.throw_type_error("Cannot convert a Symbol value to a string");
                Err(JsThrow)
            }
            TAG_OBJECT => {
                let prim = self.to_primitive_hint(val, ToPrimitiveHint::String)?;
                self.to_string_rust(prim)
            }
            _ => Ok("undefined".to_owned()),
        }
    }

    /// Non-throwing display formatting used by `eval_ipc` top-level output and `console.log`.
    pub fn format_display(&mut self, val: JsValue) -> String {
        if let Some(sym_id) = val.as_symbol_id() {
            return self.symbol_descriptive_string(sym_id);
        }
        let saved_sp = self.shadow.sp();
        let saved_exc = self.pending_exception;
        if self.shadow.push(saved_exc).is_none() || self.shadow.push(val).is_none() {
            self.shadow.pop_to(saved_sp);
            return "[object Object]".to_owned();
        }
        self.pending_exception = JsValue::UNDEFINED;
        let out = match self.to_string_rust(val) {
            Ok(s) => s,
            Err(JsThrow) => "[object Object]".to_owned(),
        };
        self.pending_exception = saved_exc;
        self.shadow.pop_to(saved_sp);
        out
    }

    pub fn strict_eq(&self, a: JsValue, b: JsValue) -> bool {
        if a.is_number() && b.is_number() {
            if a.is_int() && b.is_int() {
                return a.to_bits() == b.to_bits();
            }
            return a.as_number().unwrap() == b.as_number().unwrap();
        }
        if a.hi_tag() != b.hi_tag() {
            return false;
        }
        match a.hi_tag() {
            TAG_UNDEFINED | TAG_NULL => true,
            TAG_BOOL | TAG_OBJECT | TAG_SYMBOL => a.to_bits() == b.to_bits(),
            TAG_STRING => {
                self.heap.get_string(GcRef(a.lo_u32())) == self.heap.get_string(GcRef(b.lo_u32()))
            }
            TAG_BIGINT => {
                self.heap.get_bigint(GcRef(a.lo_u32())) == self.heap.get_bigint(GcRef(b.lo_u32()))
            }
            _ => false,
        }
    }

    pub fn same_value(&self, a: JsValue, b: JsValue) -> bool {
        if a.is_number() && b.is_number() {
            if a.is_int() && b.is_int() {
                return a.to_bits() == b.to_bits();
            }
            let na = a.as_number().unwrap();
            let nb = b.as_number().unwrap();
            if na.is_nan() && nb.is_nan() {
                return true;
            }
            return na.to_bits() == nb.to_bits();
        }
        self.strict_eq(a, b)
    }

    pub fn same_value_zero(&self, a: JsValue, b: JsValue) -> bool {
        if a.is_number() && b.is_number() {
            if a.is_int() && b.is_int() {
                return a.to_bits() == b.to_bits();
            }
            let na = a.as_number().unwrap();
            let nb = b.as_number().unwrap();
            if na.is_nan() && nb.is_nan() {
                return true;
            }
            return na == nb;
        }
        self.strict_eq(a, b)
    }

    /// Computes a deterministic hash strictly consistent with [`Self::same_value_zero`]:
    /// if `same_value_zero(a, b)` is true, `hash_same_value_zero(a) == hash_same_value_zero(b)`.
    #[inline]
    pub fn hash_same_value_zero(&self, v: JsValue) -> u64 {
        #[inline]
        const fn splitmix64(mut x: u64) -> u64 {
            x = x.wrapping_add(0x9e37_79b9_7f4a_7c15);
            x = (x ^ (x >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
            x = (x ^ (x >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
            x ^ (x >> 31)
        }
        if v.is_number() {
            let bits = if let Some(i) = v.as_int() {
                if i == 0 { 0u64 } else { (i as f64).to_bits() }
            } else {
                let n = v.as_number().unwrap();
                if n.is_nan() {
                    0x7ff8_0000_0000_0000u64
                } else if n == 0.0 {
                    0u64
                } else {
                    n.to_bits()
                }
            };
            return splitmix64(bits ^ 0x4e55_4d42_4552_0001);
        }
        if let Some(s_ref) = v.as_string_ref() {
            let h = self.heap.get_string(s_ref).hash_fnv1a();
            return splitmix64(h ^ 0x5354_5249_4e47_0002);
        }
        if let Some(b_ref) = v.as_bigint_ref() {
            let h = self.heap.get_bigint(b_ref).hash_fnv1a();
            return splitmix64(h ^ 0x4249_4749_4e54_0003);
        }
        splitmix64(v.to_bits())
    }

    pub fn abstract_eq(&mut self, a: JsValue, b: JsValue) -> JsResult<bool> {
        if a.is_number() && b.is_number() {
            return Ok(self.strict_eq(a, b));
        }
        if !a.is_number() && !b.is_number() && a.hi_tag() == b.hi_tag() {
            return Ok(self.strict_eq(a, b));
        }
        if (a.is_null() && b.is_undefined()) || (a.is_undefined() && b.is_null()) {
            return Ok(true);
        }
        if a.is_number() && b.is_string() {
            let nb = self.to_number(b)?;
            return Ok(a.as_number().unwrap() == nb);
        }
        if a.is_string() && b.is_number() {
            let na = self.to_number(a)?;
            return Ok(na == b.as_number().unwrap());
        }
        if let (Some(br), Some(sr)) = (a.as_bigint_ref(), b.as_string_ref()) {
            let s = self.heap.get_string(sr).to_rust_string_lossy();
            return Ok(crate::bigint::JsBigInt::parse_js_string(&s)
                .is_some_and(|bi| *self.heap.get_bigint(br) == bi));
        }
        if let (Some(sr), Some(br)) = (a.as_string_ref(), b.as_bigint_ref()) {
            let s = self.heap.get_string(sr).to_rust_string_lossy();
            return Ok(crate::bigint::JsBigInt::parse_js_string(&s)
                .is_some_and(|bi| bi == *self.heap.get_bigint(br)));
        }
        if let (Some(br), Some(nb)) = (a.as_bigint_ref(), b.as_number()) {
            return Ok(self.heap.get_bigint(br).cmp_f64(nb) == Some(std::cmp::Ordering::Equal));
        }
        if let (Some(na), Some(br)) = (a.as_number(), b.as_bigint_ref()) {
            return Ok(self.heap.get_bigint(br).cmp_f64(na) == Some(std::cmp::Ordering::Equal));
        }
        if let Some(ba) = a.as_bool() {
            let na = JsValue::from_i32(i32::from(ba));
            return self.abstract_eq(na, b);
        }
        if let Some(bb) = b.as_bool() {
            let nb = JsValue::from_i32(i32::from(bb));
            return self.abstract_eq(a, nb);
        }
        if (a.is_string() || a.is_number() || a.is_bigint() || a.is_symbol()) && b.is_object() {
            let pb = self.to_primitive_hint(b, ToPrimitiveHint::Default)?;
            return self.abstract_eq(a, pb);
        }
        if a.is_object() && (b.is_string() || b.is_number() || b.is_bigint() || b.is_symbol()) {
            let pa = self.to_primitive_hint(a, ToPrimitiveHint::Default)?;
            return self.abstract_eq(pa, b);
        }
        Ok(false)
    }

    // -----------------------------------------------------------------------
    // Operators
    // -----------------------------------------------------------------------

    pub fn op_add(&mut self, lhs: JsValue, rhs: JsValue) -> JsResult<JsValue> {
        if let (Some(a), Some(b)) = (lhs.as_number(), rhs.as_number()) {
            return Ok(JsValue::from_number(a + b));
        }
        // Fast zero-temporary paths for common String + String / String + Int50 concatenations.
        if let (Some(ls_ref), Some(rs_ref)) = (lhs.as_string_ref(), rhs.as_string_ref()) {
            let out = self
                .heap
                .get_string(ls_ref)
                .concat(self.heap.get_string(rs_ref));
            return Ok(self.alloc_string(out));
        }
        if let (Some(ls_ref), Some(ri)) = (lhs.as_string_ref(), rhs.as_int()) {
            let mut buf = [0u8; 24];
            let num_s = fmt_i64_stack(ri, &mut buf);
            let out = self
                .heap
                .get_string(ls_ref)
                .concat(&crate::js_string::JsString::Ascii(num_s.to_owned()));
            return Ok(self.alloc_string(out));
        }
        if let (Some(li), Some(rs_ref)) = (lhs.as_int(), rhs.as_string_ref()) {
            let mut buf = [0u8; 24];
            let num_s = fmt_i64_stack(li, &mut buf);
            let out = crate::js_string::JsString::Ascii(num_s.to_owned())
                .concat(self.heap.get_string(rs_ref));
            return Ok(self.alloc_string(out));
        }
        let saved_sp = self.shadow.sp();
        let lp = self.to_primitive_hint(lhs, ToPrimitiveHint::Default)?;
        if self.shadow.push(lp).is_none() {
            self.throw_range_error("Maximum call stack size exceeded");
            return Err(JsThrow);
        }
        let rp = match self.to_primitive_hint(rhs, ToPrimitiveHint::Default) {
            Ok(v) => v,
            Err(JsThrow) => {
                self.shadow.pop_to(saved_sp);
                return Err(JsThrow);
            }
        };
        if self.shadow.push(rp).is_none() {
            self.shadow.pop_to(saved_sp);
            self.throw_range_error("Maximum call stack size exceeded");
            return Err(JsThrow);
        }
        let res = if lp.is_string() || rp.is_string() {
            let ls = self.to_js_string(lp);
            let rs = ls.and_then(|ls| self.to_js_string(rp).map(|rs| (ls, rs)));
            rs.map(|(ls, rs)| {
                let out = ls.concat(&rs);
                self.alloc_string(out)
            })
        } else {
            self.to_numeric(lp).and_then(|a| {
                self.to_numeric(rp).and_then(|b| {
                    if let (Some(la), Some(rb)) = (a.as_bigint_ref(), b.as_bigint_ref()) {
                        let sum = self.heap.get_bigint(la).add(self.heap.get_bigint(rb));
                        Ok(self.alloc_bigint(sum))
                    } else if a.is_bigint() || b.is_bigint() {
                        self.throw_type_error(
                            "Cannot mix BigInt and other types, use explicit conversions",
                        );
                        Err(JsThrow)
                    } else {
                        Ok(JsValue::from_number(
                            a.as_number().unwrap() + b.as_number().unwrap(),
                        ))
                    }
                })
            })
        };
        self.shadow.pop_to(saved_sp);
        res
    }

    fn pair_numeric(&mut self, lhs: JsValue, rhs: JsValue) -> JsResult<(JsValue, JsValue)> {
        let a = self.to_numeric(lhs)?;
        let saved = self.shadow.sp();
        if self.shadow.push(a).is_none() {
            self.throw_range_error("Maximum call stack size exceeded");
            return Err(JsThrow);
        }
        let b = match self.to_numeric(rhs) {
            Ok(v) => v,
            Err(JsThrow) => {
                self.shadow.pop_to(saved);
                return Err(JsThrow);
            }
        };
        self.shadow.pop_to(saved);
        if a.is_bigint() != b.is_bigint() {
            self.throw_type_error("Cannot mix BigInt and other types, use explicit conversions");
            return Err(JsThrow);
        }
        Ok((a, b))
    }

    pub fn op_neg(&mut self, val: JsValue) -> JsResult<JsValue> {
        let n = self.to_numeric(val)?;
        if let Some(br) = n.as_bigint_ref() {
            let neg = self.heap.get_bigint(br).negate();
            return Ok(self.alloc_bigint(neg));
        }
        Ok(JsValue::from_number(-n.as_number().unwrap()))
    }

    pub fn op_sub(&mut self, lhs: JsValue, rhs: JsValue) -> JsResult<JsValue> {
        let (a, b) = self.pair_numeric(lhs, rhs)?;
        if let (Some(la), Some(rb)) = (a.as_bigint_ref(), b.as_bigint_ref()) {
            let out = self.heap.get_bigint(la).sub(self.heap.get_bigint(rb));
            return Ok(self.alloc_bigint(out));
        }
        Ok(JsValue::from_number(
            a.as_number().unwrap() - b.as_number().unwrap(),
        ))
    }

    pub fn op_mul(&mut self, lhs: JsValue, rhs: JsValue) -> JsResult<JsValue> {
        let (a, b) = self.pair_numeric(lhs, rhs)?;
        if let (Some(la), Some(rb)) = (a.as_bigint_ref(), b.as_bigint_ref()) {
            return match self.heap.get_bigint(la).mul(self.heap.get_bigint(rb)) {
                Ok(out) => Ok(self.alloc_bigint(out)),
                Err(msg) => {
                    self.throw_range_error(msg);
                    Err(JsThrow)
                }
            };
        }
        Ok(JsValue::from_number(
            a.as_number().unwrap() * b.as_number().unwrap(),
        ))
    }

    pub fn op_div(&mut self, lhs: JsValue, rhs: JsValue) -> JsResult<JsValue> {
        let (a, b) = self.pair_numeric(lhs, rhs)?;
        if let (Some(la), Some(rb)) = (a.as_bigint_ref(), b.as_bigint_ref()) {
            return match self.heap.get_bigint(la).div_rem(self.heap.get_bigint(rb)) {
                Ok((q, _)) => Ok(self.alloc_bigint(q)),
                Err(msg) => {
                    self.throw_range_error(msg);
                    Err(JsThrow)
                }
            };
        }
        Ok(JsValue::from_number(
            a.as_number().unwrap() / b.as_number().unwrap(),
        ))
    }

    pub fn op_mod(&mut self, lhs: JsValue, rhs: JsValue) -> JsResult<JsValue> {
        let (a, b) = self.pair_numeric(lhs, rhs)?;
        if let (Some(la), Some(rb)) = (a.as_bigint_ref(), b.as_bigint_ref()) {
            return match self.heap.get_bigint(la).div_rem(self.heap.get_bigint(rb)) {
                Ok((_, r)) => Ok(self.alloc_bigint(r)),
                Err(msg) => {
                    self.throw_range_error(msg);
                    Err(JsThrow)
                }
            };
        }
        Ok(JsValue::from_number(
            a.as_number().unwrap() % b.as_number().unwrap(),
        ))
    }

    pub fn op_pow(&mut self, lhs: JsValue, rhs: JsValue) -> JsResult<JsValue> {
        let (a, b) = self.pair_numeric(lhs, rhs)?;
        if let (Some(la), Some(rb)) = (a.as_bigint_ref(), b.as_bigint_ref()) {
            return match self.heap.get_bigint(la).pow(self.heap.get_bigint(rb)) {
                Ok(out) => Ok(self.alloc_bigint(out)),
                Err(msg) => {
                    self.throw_range_error(msg);
                    Err(JsThrow)
                }
            };
        }
        let a = a.as_number().unwrap();
        let b = b.as_number().unwrap();
        if b.is_nan() {
            return Ok(JsValue::from_number(f64::NAN));
        }
        if b == 0.0 {
            return Ok(JsValue::from_number(1.0));
        }
        if a.abs() == 1.0 && b.is_infinite() {
            return Ok(JsValue::from_number(f64::NAN));
        }
        Ok(JsValue::from_number(a.powf(b)))
    }

    pub fn op_bit_and(&mut self, lhs: JsValue, rhs: JsValue) -> JsResult<JsValue> {
        let (a, b) = self.pair_numeric(lhs, rhs)?;
        if let (Some(la), Some(rb)) = (a.as_bigint_ref(), b.as_bigint_ref()) {
            let out = self.heap.get_bigint(la).bit_and(self.heap.get_bigint(rb));
            return Ok(self.alloc_bigint(out));
        }
        Ok(JsValue::from_i32(
            to_int32(a.as_number().unwrap()) & to_int32(b.as_number().unwrap()),
        ))
    }

    pub fn op_bit_or(&mut self, lhs: JsValue, rhs: JsValue) -> JsResult<JsValue> {
        let (a, b) = self.pair_numeric(lhs, rhs)?;
        if let (Some(la), Some(rb)) = (a.as_bigint_ref(), b.as_bigint_ref()) {
            let out = self.heap.get_bigint(la).bit_or(self.heap.get_bigint(rb));
            return Ok(self.alloc_bigint(out));
        }
        Ok(JsValue::from_i32(
            to_int32(a.as_number().unwrap()) | to_int32(b.as_number().unwrap()),
        ))
    }

    pub fn op_bit_xor(&mut self, lhs: JsValue, rhs: JsValue) -> JsResult<JsValue> {
        let (a, b) = self.pair_numeric(lhs, rhs)?;
        if let (Some(la), Some(rb)) = (a.as_bigint_ref(), b.as_bigint_ref()) {
            let out = self.heap.get_bigint(la).bit_xor(self.heap.get_bigint(rb));
            return Ok(self.alloc_bigint(out));
        }
        Ok(JsValue::from_i32(
            to_int32(a.as_number().unwrap()) ^ to_int32(b.as_number().unwrap()),
        ))
    }

    pub fn op_shl(&mut self, lhs: JsValue, rhs: JsValue) -> JsResult<JsValue> {
        let (a, b) = self.pair_numeric(lhs, rhs)?;
        if let (Some(la), Some(rb)) = (a.as_bigint_ref(), b.as_bigint_ref()) {
            return match self.heap.get_bigint(la).shl(self.heap.get_bigint(rb)) {
                Ok(out) => Ok(self.alloc_bigint(out)),
                Err(msg) => {
                    self.throw_range_error(msg);
                    Err(JsThrow)
                }
            };
        }
        let a = to_int32(a.as_number().unwrap());
        let b = to_uint32(b.as_number().unwrap()) & 0x1f;
        Ok(JsValue::from_i32(a.wrapping_shl(b)))
    }

    pub fn op_shr(&mut self, lhs: JsValue, rhs: JsValue) -> JsResult<JsValue> {
        let (a, b) = self.pair_numeric(lhs, rhs)?;
        if let (Some(la), Some(rb)) = (a.as_bigint_ref(), b.as_bigint_ref()) {
            return match self.heap.get_bigint(la).shr(self.heap.get_bigint(rb)) {
                Ok(out) => Ok(self.alloc_bigint(out)),
                Err(msg) => {
                    self.throw_range_error(msg);
                    Err(JsThrow)
                }
            };
        }
        let a = to_int32(a.as_number().unwrap());
        let b = to_uint32(b.as_number().unwrap()) & 0x1f;
        Ok(JsValue::from_i32(a.wrapping_shr(b)))
    }

    pub fn op_ushr(&mut self, lhs: JsValue, rhs: JsValue) -> JsResult<JsValue> {
        let (a, b) = self.pair_numeric(lhs, rhs)?;
        if a.is_bigint() || b.is_bigint() {
            self.throw_type_error("BigInts have no unsigned right shift, use >> instead");
            return Err(JsThrow);
        }
        let a = to_uint32(a.as_number().unwrap());
        let b = to_uint32(b.as_number().unwrap()) & 0x1f;
        Ok(JsValue::from_number(f64::from(a.wrapping_shr(b))))
    }

    pub fn op_bit_not(&mut self, val: JsValue) -> JsResult<JsValue> {
        let n = self.to_numeric(val)?;
        if let Some(br) = n.as_bigint_ref() {
            let out = self.heap.get_bigint(br).bit_not();
            return Ok(self.alloc_bigint(out));
        }
        let a = to_int32(n.as_number().unwrap());
        Ok(JsValue::from_i32(!a))
    }

    /// ECMA-262 `AbstractRelationalComparison(x, y, leftFirst)`.
    /// Returns `Some(true)` if `x < y`, `Some(false)` if `!(x < y)`, `None` if `NaN`.
    fn abstract_lt(&mut self, x: JsValue, y: JsValue, left_first: bool) -> JsResult<Option<bool>> {
        let saved_sp = self.shadow.sp();
        let (px, py) = if left_first {
            let px = self.to_primitive_hint(x, ToPrimitiveHint::Number)?;
            if self.shadow.push(px).is_none() {
                self.throw_range_error("Maximum call stack size exceeded");
                return Err(JsThrow);
            }
            let py = match self.to_primitive_hint(y, ToPrimitiveHint::Number) {
                Ok(v) => v,
                Err(JsThrow) => {
                    self.shadow.pop_to(saved_sp);
                    return Err(JsThrow);
                }
            };
            (px, py)
        } else {
            let py = self.to_primitive_hint(y, ToPrimitiveHint::Number)?;
            if self.shadow.push(py).is_none() {
                self.throw_range_error("Maximum call stack size exceeded");
                return Err(JsThrow);
            }
            let px = match self.to_primitive_hint(x, ToPrimitiveHint::Number) {
                Ok(v) => v,
                Err(JsThrow) => {
                    self.shadow.pop_to(saved_sp);
                    return Err(JsThrow);
                }
            };
            (px, py)
        };
        if self.shadow.push(if left_first { py } else { px }).is_none() {
            self.shadow.pop_to(saved_sp);
            self.throw_range_error("Maximum call stack size exceeded");
            return Err(JsThrow);
        }
        let res = if let (Some(sx), Some(sy)) = (px.as_string_ref(), py.as_string_ref()) {
            let a = self.heap.get_string(sx);
            let b = self.heap.get_string(sy);
            Ok(Some(a < b))
        } else if let (Some(bx), Some(sy)) = (px.as_bigint_ref(), py.as_string_ref()) {
            let s = self.heap.get_string(sy).to_rust_string_lossy();
            Ok(crate::bigint::JsBigInt::parse_js_string(&s)
                .map(|by| *self.heap.get_bigint(bx) < by))
        } else if let (Some(sx), Some(by)) = (px.as_string_ref(), py.as_bigint_ref()) {
            let s = self.heap.get_string(sx).to_rust_string_lossy();
            Ok(crate::bigint::JsBigInt::parse_js_string(&s)
                .map(|bx| bx < *self.heap.get_bigint(by)))
        } else {
            self.to_numeric(px).and_then(|nx| {
                self.to_numeric(py)
                    .map(|ny| match (nx.as_bigint_ref(), ny.as_bigint_ref()) {
                        (Some(bx), Some(by)) => {
                            Some(self.heap.get_bigint(bx) < self.heap.get_bigint(by))
                        }
                        (Some(bx), None) => self
                            .heap
                            .get_bigint(bx)
                            .cmp_f64(ny.as_number().unwrap())
                            .map(|ord| ord == std::cmp::Ordering::Less),
                        (None, Some(by)) => self
                            .heap
                            .get_bigint(by)
                            .cmp_f64(nx.as_number().unwrap())
                            .map(|ord| ord == std::cmp::Ordering::Greater),
                        (None, None) => {
                            let fx = nx.as_number().unwrap();
                            let fy = ny.as_number().unwrap();
                            if fx.is_nan() || fy.is_nan() {
                                None
                            } else {
                                Some(fx < fy)
                            }
                        }
                    })
            })
        };
        self.shadow.pop_to(saved_sp);
        res
    }

    pub fn op_lt(&mut self, lhs: JsValue, rhs: JsValue) -> JsResult<bool> {
        Ok(self.abstract_lt(lhs, rhs, true)?.unwrap_or(false))
    }

    pub fn op_gt(&mut self, lhs: JsValue, rhs: JsValue) -> JsResult<bool> {
        Ok(self.abstract_lt(rhs, lhs, false)?.unwrap_or(false))
    }

    pub fn op_le(&mut self, lhs: JsValue, rhs: JsValue) -> JsResult<bool> {
        Ok(matches!(self.abstract_lt(rhs, lhs, false)?, Some(false)))
    }

    pub fn op_ge(&mut self, lhs: JsValue, rhs: JsValue) -> JsResult<bool> {
        Ok(matches!(self.abstract_lt(lhs, rhs, true)?, Some(false)))
    }

    // -----------------------------------------------------------------------
    // Function Call & Construct
    // -----------------------------------------------------------------------

    /// Returns `true` when Node.js `process.exit()` has been invoked and the
    /// current execution must unwind without running catch/finally/microtasks.
    #[inline]
    pub fn is_exiting(&self) -> bool {
        self.node.as_ref().is_some_and(|n| n.exited)
    }

    pub fn call_value(
        &mut self,
        callee: JsValue,
        this_arg: JsValue,
        args: &[JsValue],
    ) -> JsResult<JsValue> {
        if self.is_exiting() {
            self.pending_exception = JsValue::UNDEFINED;
            return Err(JsThrow);
        }
        let Some(fn_ref) = callee.as_object_ref() else {
            self.throw_type_error("Value is not a function");
            return Err(JsThrow);
        };
        if let ObjectKind::Proxy(p) = &self.heap.get_object(fn_ref).kind {
            if !p.is_callable {
                self.throw_type_error("Proxy target is not callable");
                return Err(JsThrow);
            }
            if self.call_depth >= MAX_CALL_DEPTH {
                self.throw_range_error("Maximum call stack size exceeded");
                return Err(JsThrow);
            }
            self.call_depth += 1;
            let res = crate::proxy::proxy_call(self, fn_ref, this_arg, args);
            self.call_depth -= 1;
            return res;
        }
        let func = match &self.heap.get_object(fn_ref).kind {
            ObjectKind::Function(f) => f.clone(),
            _ => {
                self.throw_type_error("Object is not a function");
                return Err(JsThrow);
            }
        };
        if self.call_depth >= MAX_CALL_DEPTH {
            self.throw_range_error("Maximum call stack size exceeded");
            return Err(JsThrow);
        }
        let call_saved_sp = self.shadow.sp();
        let Some(_callee_slot) = self.shadow.push(callee) else {
            self.throw_range_error("Maximum call stack size exceeded");
            return Err(JsThrow);
        };
        let Some(this_slot) = self.shadow.push(this_arg) else {
            self.shadow.pop_to(call_saved_sp);
            self.throw_range_error("Maximum call stack size exceeded");
            return Err(JsThrow);
        };
        let args_base = self.shadow.sp();
        for &a in args {
            if self.shadow.push(a).is_none() {
                self.shadow.pop_to(call_saved_sp);
                self.throw_range_error("Maximum call stack size exceeded");
                return Err(JsThrow);
            }
        }
        self.call_depth += 1;
        let res = match func {
            JsFunction::Native { func, .. } => {
                builtins::call_native(self, func, this_arg, args, false)
            }
            JsFunction::HostExt { fn_id, .. } => {
                if let Some(&cb) = self.host_fns.get(fn_id.0 as usize) {
                    cb(self, this_arg, args, false)
                } else {
                    self.throw_type_error("Invalid host extension function");
                    Err(JsThrow)
                }
            }
            JsFunction::Bound(b) => {
                let mut combined = Vec::with_capacity(b.bound_args.len() + args.len());
                combined.extend_from_slice(&b.bound_args);
                combined.extend_from_slice(args);
                self.call_value(JsValue::from_object(b.target), b.bound_this, &combined)
            }
            JsFunction::Compiled {
                script_id,
                table_slot,
                env,
                is_arrow,
                is_strict,
                is_generator,
                is_async,
                ..
            } => {
                let effective_this = if !is_strict && this_arg.is_nullish() {
                    JsValue::from_object(self.global_obj)
                } else {
                    this_arg
                };
                let pushed_nt = !is_arrow;
                if pushed_nt {
                    self.new_target_stack.push(JsValue::UNDEFINED);
                }
                let call_res = if is_async && !is_generator {
                    self.start_async_function(script_id, table_slot, env, effective_this, args)
                } else if is_async && is_generator {
                    let env_rooted = env
                        .is_none_or(|e| self.shadow.push(JsValue::from_env(e)).is_some())
                        && self.shadow.push(effective_this).is_some();
                    if !env_rooted {
                        self.throw_range_error("Maximum call stack size exceeded");
                        Err(JsThrow)
                    } else {
                        match self.get_property_sym(callee, SYM_PROTOTYPE) {
                            Ok(proto_val) => {
                                let gen_proto = proto_val
                                    .as_object_ref()
                                    .unwrap_or(self.intrinsics.async_generator_proto);
                                let mut obj = JsObject::new_ordinary(Some(gen_proto));
                                obj.kind =
                                    ObjectKind::AsyncGenerator(Box::new(AsyncGeneratorData {
                                        frame: GeneratorData {
                                            script_id,
                                            table_slot,
                                            status: GenStatus::Executing,
                                            pc: 0,
                                            saved_env: env,
                                            saved_slots: Vec::new(),
                                            this_val: effective_this,
                                            args: Vec::new(),
                                            outer_env: env,
                                            resume_kind: GenResumeKind::Next,
                                            resume_val: JsValue::UNDEFINED,
                                            yield_val: JsValue::UNDEFINED,
                                            did_yield: false,
                                            suspend_kind: SuspendKind::InitialStart,
                                        },
                                        state: AsyncGenState::Executing,
                                        queue: VecDeque::new(),
                                    }));
                                let gen_ref = self.heap.alloc_object(obj);
                                let gen_val = JsValue::from_object(gen_ref);
                                if self.shadow.push(gen_val).is_none() {
                                    self.throw_range_error("Maximum call stack size exceeded");
                                    Err(JsThrow)
                                } else {
                                    // ECMA-262 15.6.4: evaluate formal parameters synchronously before SuspendedStart.
                                    match self
                                        .invoke_compiled(script_id, table_slot, gen_val, args, env)
                                    {
                                        Err(JsThrow) => Err(JsThrow),
                                        Ok(_) => {
                                            if let ObjectKind::AsyncGenerator(ag) =
                                                &mut self.heap.get_object_mut(gen_ref).kind
                                            {
                                                ag.state = AsyncGenState::SuspendedStart;
                                                ag.frame.status = GenStatus::SuspendedStart;
                                                ag.frame.did_yield = false;
                                                ag.frame.yield_val = JsValue::UNDEFINED;
                                            }
                                            Ok(gen_val)
                                        }
                                    }
                                }
                            }
                            Err(JsThrow) => Err(JsThrow),
                        }
                    }
                } else if is_generator {
                    let env_rooted = env
                        .is_none_or(|e| self.shadow.push(JsValue::from_env(e)).is_some())
                        && self.shadow.push(effective_this).is_some();
                    if !env_rooted {
                        self.throw_range_error("Maximum call stack size exceeded");
                        Err(JsThrow)
                    } else {
                        match self.get_property_sym(callee, SYM_PROTOTYPE) {
                            Ok(proto_val) => {
                                let gen_proto = proto_val
                                    .as_object_ref()
                                    .unwrap_or(self.intrinsics.generator_proto);
                                let mut obj = JsObject::new_ordinary(Some(gen_proto));
                                obj.kind = ObjectKind::Generator(Box::new(GeneratorData {
                                    script_id,
                                    table_slot,
                                    status: GenStatus::Executing,
                                    pc: 0,
                                    saved_env: env,
                                    saved_slots: Vec::new(),
                                    this_val: effective_this,
                                    args: Vec::new(),
                                    outer_env: env,
                                    resume_kind: GenResumeKind::Next,
                                    resume_val: JsValue::UNDEFINED,
                                    yield_val: JsValue::UNDEFINED,
                                    did_yield: false,
                                    suspend_kind: SuspendKind::InitialStart,
                                }));
                                let gen_ref = self.heap.alloc_object(obj);
                                let gen_val = JsValue::from_object(gen_ref);
                                if self.shadow.push(gen_val).is_none() {
                                    self.throw_range_error("Maximum call stack size exceeded");
                                    Err(JsThrow)
                                } else {
                                    // ECMA-262 15.5.4: evaluate formal parameters synchronously before SuspendedStart.
                                    match self
                                        .invoke_compiled(script_id, table_slot, gen_val, args, env)
                                    {
                                        Err(JsThrow) => Err(JsThrow),
                                        Ok(_) => {
                                            if let ObjectKind::Generator(g) =
                                                &mut self.heap.get_object_mut(gen_ref).kind
                                            {
                                                g.status = GenStatus::SuspendedStart;
                                                g.did_yield = false;
                                                g.yield_val = JsValue::UNDEFINED;
                                            }
                                            Ok(gen_val)
                                        }
                                    }
                                }
                            }
                            Err(JsThrow) => Err(JsThrow),
                        }
                    }
                } else {
                    if !is_strict && this_arg.is_nullish() {
                        self.shadow.set(this_slot, effective_this);
                    }
                    self.invoke_compiled_rooted(
                        script_id,
                        table_slot,
                        this_slot as u32,
                        args_base as u32,
                        args.len() as u32,
                        env,
                    )
                };
                if pushed_nt {
                    self.new_target_stack.pop();
                }
                call_res
            }
            JsFunction::PromiseResolve {
                promise,
                cell,
                is_reject,
            } => {
                let already = match self.heap.get_object(cell).kind {
                    ObjectKind::BoolCell(b) => b,
                    _ => true,
                };
                if !already {
                    if let ObjectKind::BoolCell(b) = &mut self.heap.get_object_mut(cell).kind {
                        *b = true;
                    }
                    let val = args.first().copied().unwrap_or(JsValue::UNDEFINED);
                    if is_reject {
                        self.reject_promise(promise, val);
                    } else {
                        self.resolve_promise(promise, val);
                    }
                }
                Ok(JsValue::UNDEFINED)
            }
            JsFunction::PromiseAllElement(d) => {
                let crate::gc::PromiseAllElementData {
                    values,
                    remaining_cell,
                    index,
                    resolve,
                    already_called,
                    mode,
                } = *d;
                let called = match self.heap.get_object(already_called).kind {
                    ObjectKind::BoolCell(b) => b,
                    _ => true,
                };
                if called {
                    Ok(JsValue::UNDEFINED)
                } else {
                    if let ObjectKind::BoolCell(b) =
                        &mut self.heap.get_object_mut(already_called).kind
                    {
                        *b = true;
                    }
                    let val = args.first().copied().unwrap_or(JsValue::UNDEFINED);
                    let stored_val = match mode {
                        crate::gc::PromiseCombinatorMode::All
                        | crate::gc::PromiseCombinatorMode::AnyReject => val,
                        crate::gc::PromiseCombinatorMode::AllSettledFulfill => {
                            let mut rt = self.inhibit_gc();
                            let entry = rt.alloc_ordinary_object();
                            let entry_ref = entry.as_object_ref().unwrap();
                            let sym_status = rt.interner.intern("status");
                            let sym_value = rt.interner.intern("value");
                            let st = rt.alloc_string("fulfilled");
                            rt.define_own_data_property(
                                entry_ref,
                                sym_status,
                                st,
                                PropertyAttrs::DATA_DEFAULT,
                            );
                            rt.define_own_data_property(
                                entry_ref,
                                sym_value,
                                val,
                                PropertyAttrs::DATA_DEFAULT,
                            );
                            entry
                        }
                        crate::gc::PromiseCombinatorMode::AllSettledReject => {
                            let mut rt = self.inhibit_gc();
                            let entry = rt.alloc_ordinary_object();
                            let entry_ref = entry.as_object_ref().unwrap();
                            let sym_status = rt.interner.intern("status");
                            let sym_reason = rt.interner.intern("reason");
                            let st = rt.alloc_string("rejected");
                            rt.define_own_data_property(
                                entry_ref,
                                sym_status,
                                st,
                                PropertyAttrs::DATA_DEFAULT,
                            );
                            rt.define_own_data_property(
                                entry_ref,
                                sym_reason,
                                val,
                                PropertyAttrs::DATA_DEFAULT,
                            );
                            entry
                        }
                    };
                    if let ObjectKind::Array(elems) = &mut self.heap.get_object_mut(values).kind {
                        if index >= elems.len() {
                            elems.resize(index + 1, JsValue::UNDEFINED);
                        }
                        elems[index] = stored_val;
                    }
                    let rem = match &mut self.heap.get_object_mut(remaining_cell).kind {
                        ObjectKind::PromiseAllCounter(c) => {
                            *c = c.saturating_sub(1);
                            *c
                        }
                        _ => 1,
                    };
                    if rem == 0 {
                        let out_arg = if mode == crate::gc::PromiseCombinatorMode::AnyReject {
                            self.alloc_aggregate_error(
                                JsValue::from_object(values),
                                "All promises were rejected",
                            )
                        } else {
                            JsValue::from_object(values)
                        };
                        self.call_value(resolve, JsValue::UNDEFINED, &[out_arg])
                            .map(|_| JsValue::UNDEFINED)
                    } else {
                        Ok(JsValue::UNDEFINED)
                    }
                }
            }
            JsFunction::PromiseFinallyThunk(d) => {
                let PromiseFinallyThunkData {
                    on_finally,
                    ctor,
                    is_throw,
                } = *d;
                let val = args.first().copied().unwrap_or(JsValue::UNDEFINED);
                if self.shadow.push(on_finally).is_none() || self.shadow.push(ctor).is_none() {
                    self.throw_range_error("Maximum call stack size exceeded");
                    Err(JsThrow)
                } else {
                    match self.call_value(on_finally, JsValue::UNDEFINED, &[]) {
                        Err(JsThrow) => Err(JsThrow),
                        Ok(fin_res) => {
                            if self.shadow.push(fin_res).is_none() {
                                self.throw_range_error("Maximum call stack size exceeded");
                                Err(JsThrow)
                            } else {
                                match self.promise_resolve_ctor(ctor, fin_res) {
                                    Err(JsThrow) => Err(JsThrow),
                                    Ok(resolved) => {
                                        if self.shadow.push(resolved).is_none() {
                                            self.throw_range_error(
                                                "Maximum call stack size exceeded",
                                            );
                                            Err(JsThrow)
                                        } else {
                                            let thunk =
                                                self.alloc_promise_value_thunk(val, is_throw);
                                            let thunk_val = JsValue::from_object(thunk);
                                            if self.shadow.push(thunk_val).is_none() {
                                                self.throw_range_error(
                                                    "Maximum call stack size exceeded",
                                                );
                                                Err(JsThrow)
                                            } else {
                                                match self.get_property_sym(resolved, SYM_THEN) {
                                                    Err(JsThrow) => Err(JsThrow),
                                                    Ok(then_fn) => self.call_value(
                                                        then_fn,
                                                        resolved,
                                                        &[thunk_val],
                                                    ),
                                                }
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }
            JsFunction::PromiseValueThunk { value, is_throw } => {
                if is_throw {
                    self.pending_exception = value;
                    Err(JsThrow)
                } else {
                    Ok(value)
                }
            }
            JsFunction::PromiseCapabilityExecutor { cap_arr } => {
                let res_arg = args.first().copied().unwrap_or(JsValue::UNDEFINED);
                let rej_arg = args.get(1).copied().unwrap_or(JsValue::UNDEFINED);
                let already_set = match &self.heap.get_object(cap_arr).kind {
                    ObjectKind::Array(e) => !e[0].is_undefined() || !e[1].is_undefined(),
                    _ => true,
                };
                if already_set {
                    self.throw_type_error("Promise capability executor already called");
                    Err(JsThrow)
                } else {
                    if let ObjectKind::Array(e) = &mut self.heap.get_object_mut(cap_arr).kind {
                        e[0] = res_arg;
                        e[1] = rej_arg;
                    }
                    Ok(JsValue::UNDEFINED)
                }
            }
            JsFunction::AsyncResume { frame, is_throw } => {
                let val = args.first().copied().unwrap_or(JsValue::UNDEFINED);
                self.resume_async_frame(frame, is_throw, val);
                Ok(JsValue::UNDEFINED)
            }
            JsFunction::AsyncGenAwaitResume { gen_ref, is_throw } => {
                let val = args.first().copied().unwrap_or(JsValue::UNDEFINED);
                self.resume_async_generator_await(gen_ref, is_throw, val);
                Ok(JsValue::UNDEFINED)
            }
            JsFunction::AsyncGenAwaitReturnResume { gen_ref, is_throw } => {
                let val = args.first().copied().unwrap_or(JsValue::UNDEFINED);
                self.complete_async_generator_await_return(gen_ref, is_throw, val);
                Ok(JsValue::UNDEFINED)
            }
            JsFunction::AsyncFromSyncContinuation { done } => {
                let val = args.first().copied().unwrap_or(JsValue::UNDEFINED);
                self.alloc_iter_result(val, done)
            }
            JsFunction::AsyncFromSyncCloseOnReject { sync_iter } => {
                let err = args.first().copied().unwrap_or(JsValue::UNDEFINED);
                self.pending_exception = err;
                let _ = self.iterator_close(sync_iter, true);
                self.pending_exception = err;
                Err(JsThrow)
            }
            JsFunction::ProxyRevoke { proxy } => {
                if let ObjectKind::Proxy(p) = &mut self.heap.get_object_mut(proxy).kind {
                    p.target = None;
                    p.handler = None;
                }
                Ok(JsValue::UNDEFINED)
            }
            JsFunction::ModuleGetter { env, slot } => {
                let val = self.heap.get_env(env).slots[slot as usize];
                if val.is_empty() {
                    self.throw_reference_error(
                        "Cannot access uninitialized module binding before initialization",
                    );
                    return Err(JsThrow);
                }
                Ok(val)
            }
            JsFunction::WrappedRealmFn {
                realm_obj,
                realm_id,
                export_slot,
            } => crate::shadow_realm::call_wrapped_child_fn(
                self,
                realm_obj,
                realm_id,
                export_slot,
                args,
            ),
            JsFunction::ParentRealmFn { export_slot } => {
                crate::shadow_realm::call_wrapped_parent_fn(self, export_slot, args)
            }
            JsFunction::WasmExportFn(w) => {
                crate::wasm_api::call_wasm_export_fn(self, w.table_slot, &w.sig, args)
            }
        };
        self.shadow.pop_to(call_saved_sp);
        self.call_depth -= 1;
        res
    }

    pub fn construct_value(&mut self, callee: JsValue, args: &[JsValue]) -> JsResult<JsValue> {
        self.construct_value_with_new_target(callee, args, callee)
    }

    pub fn construct_value_with_new_target(
        &mut self,
        callee: JsValue,
        args: &[JsValue],
        new_target: JsValue,
    ) -> JsResult<JsValue> {
        let Some(fn_ref) = callee.as_object_ref() else {
            self.throw_type_error("Value is not a constructor");
            return Err(JsThrow);
        };
        if let ObjectKind::Proxy(p) = &self.heap.get_object(fn_ref).kind {
            if !p.is_constructor {
                self.throw_type_error("Proxy target is not a constructor");
                return Err(JsThrow);
            }
            if self.call_depth >= MAX_CALL_DEPTH {
                self.throw_range_error("Maximum call stack size exceeded");
                return Err(JsThrow);
            }
            self.call_depth += 1;
            let res = crate::proxy::proxy_construct(self, fn_ref, args, new_target);
            self.call_depth -= 1;
            return res;
        }
        let func = match &self.heap.get_object(fn_ref).kind {
            ObjectKind::Function(f) => f.clone(),
            _ => {
                self.throw_type_error("Object is not a constructor");
                return Err(JsThrow);
            }
        };
        if self.call_depth >= MAX_CALL_DEPTH {
            self.throw_range_error("Maximum call stack size exceeded");
            return Err(JsThrow);
        }
        let ctor_saved_sp = self.shadow.sp();
        let mut root_ok =
            self.shadow.push(callee).is_some() && self.shadow.push(new_target).is_some();
        for &a in args {
            root_ok = root_ok && self.shadow.push(a).is_some();
        }
        if !root_ok {
            self.shadow.pop_to(ctor_saved_sp);
            self.throw_range_error("Maximum call stack size exceeded");
            return Err(JsThrow);
        }
        self.call_depth += 1;
        let res = match func {
            JsFunction::Native {
                func,
                is_constructor,
                ..
            } => {
                if !is_constructor {
                    self.throw_type_error("Function is not a constructor");
                    Err(JsThrow)
                } else {
                    let pushed_nt = new_target.to_bits() != callee.to_bits();
                    if pushed_nt {
                        self.new_target_stack.push(new_target);
                    }
                    let res = builtins::call_native(self, func, JsValue::UNDEFINED, args, true);
                    if pushed_nt {
                        self.new_target_stack.pop();
                    }
                    // Honor custom `newTarget.prototype` when `newTarget !== callee` (e.g., `Reflect.construct`),
                    // propagating any abrupt completion from reading `newTarget.prototype`.
                    // Root `v` on `self.shadow` across the `prototype` property lookup (popped by `ctor_saved_sp`).
                    if let Ok(v) = res {
                        if pushed_nt && let Some(obj_ref) = v.as_object_ref() {
                            if self.shadow.push(v).is_none() {
                                self.throw_range_error("Maximum call stack size exceeded");
                                Err(JsThrow)
                            } else {
                                match self.get_property_sym(new_target, SYM_PROTOTYPE) {
                                    Ok(nt_proto) => {
                                        if let Some(p_ref) = nt_proto.as_object_ref() {
                                            self.heap.get_object_mut(obj_ref).proto = Some(p_ref);
                                        }
                                        Ok(v)
                                    }
                                    Err(JsThrow) => Err(JsThrow),
                                }
                            }
                        } else {
                            Ok(v)
                        }
                    } else {
                        res
                    }
                }
            }
            JsFunction::HostExt {
                fn_id,
                is_constructor,
                ..
            } => {
                if !is_constructor {
                    self.throw_type_error("Host function is not a constructor");
                    Err(JsThrow)
                } else if let Some(&cb) = self.host_fns.get(fn_id.0 as usize) {
                    let custom_nt = new_target.to_bits() != callee.to_bits();
                    self.new_target_stack.push(new_target);
                    let res = cb(self, JsValue::UNDEFINED, args, true);
                    self.new_target_stack.pop();
                    if let Ok(v) = res {
                        if custom_nt && let Some(obj_ref) = v.as_object_ref() {
                            if self.shadow.push(v).is_none() {
                                self.throw_range_error("Maximum call stack size exceeded");
                                Err(JsThrow)
                            } else {
                                match self.get_property_sym(new_target, SYM_PROTOTYPE) {
                                    Ok(nt_proto) => {
                                        if let Some(p_ref) = nt_proto.as_object_ref() {
                                            self.heap.get_object_mut(obj_ref).proto = Some(p_ref);
                                        }
                                        Ok(v)
                                    }
                                    Err(JsThrow) => Err(JsThrow),
                                }
                            }
                        } else {
                            Ok(v)
                        }
                    } else {
                        res
                    }
                } else {
                    self.throw_type_error("Invalid host extension constructor");
                    Err(JsThrow)
                }
            }
            JsFunction::Bound(b) => {
                let mut combined = Vec::with_capacity(b.bound_args.len() + args.len());
                combined.extend_from_slice(&b.bound_args);
                combined.extend_from_slice(args);
                let target_val = JsValue::from_object(b.target);
                let next_nt = if new_target.to_bits() == callee.to_bits() {
                    target_val
                } else {
                    new_target
                };
                self.construct_value_with_new_target(target_val, &combined, next_nt)
            }
            JsFunction::Compiled {
                script_id,
                table_slot,
                env,
                is_constructor,
                ..
            } => self.construct_compiled(
                new_target,
                script_id,
                table_slot,
                env,
                is_constructor,
                args,
            ),
            JsFunction::PromiseResolve { .. }
            | JsFunction::PromiseAllElement(_)
            | JsFunction::PromiseFinallyThunk(_)
            | JsFunction::PromiseValueThunk { .. }
            | JsFunction::PromiseCapabilityExecutor { .. }
            | JsFunction::AsyncResume { .. }
            | JsFunction::AsyncGenAwaitResume { .. }
            | JsFunction::AsyncGenAwaitReturnResume { .. }
            | JsFunction::AsyncFromSyncContinuation { .. }
            | JsFunction::AsyncFromSyncCloseOnReject { .. }
            | JsFunction::ProxyRevoke { .. }
            | JsFunction::ModuleGetter { .. }
            | JsFunction::WrappedRealmFn { .. }
            | JsFunction::ParentRealmFn { .. }
            | JsFunction::WasmExportFn(_) => {
                self.throw_type_error("Function is not a constructor");
                Err(JsThrow)
            }
        };
        self.shadow.pop_to(ctor_saved_sp);
        self.call_depth -= 1;
        res
    }

    fn construct_compiled(
        &mut self,
        callee: JsValue,
        script_id: u32,
        table_slot: u32,
        env: Option<GcRef>,
        is_constructor: bool,
        args: &[JsValue],
    ) -> JsResult<JsValue> {
        if !is_constructor {
            self.throw_type_error("Function is not a constructor");
            return Err(JsThrow);
        }
        let saved_sp = self.shadow.sp();
        // Root `args` across the `prototype` property lookup and instance allocation.
        for &a in args {
            if self.shadow.push(a).is_none() {
                self.shadow.pop_to(saved_sp);
                self.throw_range_error("Maximum call stack size exceeded");
                return Err(JsThrow);
            }
        }
        let proto_val = match self.get_property_sym(callee, SYM_PROTOTYPE) {
            Ok(v) => v,
            Err(JsThrow) => {
                self.shadow.pop_to(saved_sp);
                return Err(JsThrow);
            }
        };
        let proto_ref = proto_val
            .as_object_ref()
            .unwrap_or(self.intrinsics.object_proto);
        let instance = JsValue::from_object(self.alloc_object_with_proto(Some(proto_ref)));
        let Some(inst_slot) = self.shadow.push(instance) else {
            self.shadow.pop_to(saved_sp);
            self.throw_range_error("Maximum call stack size exceeded");
            return Err(JsThrow);
        };
        let args_base = self.shadow.sp() as u32;
        for &a in args {
            if self.shadow.push(a).is_none() {
                self.shadow.pop_to(saved_sp);
                self.throw_range_error("Maximum call stack size exceeded");
                return Err(JsThrow);
            }
        }
        self.new_target_stack.push(callee);
        let ret = self.invoke_compiled_rooted(
            script_id,
            table_slot,
            inst_slot as u32,
            args_base,
            args.len() as u32,
            env,
        );
        self.new_target_stack.pop();
        let final_this = self.shadow.get(inst_slot);
        self.shadow.pop_to(saved_sp);
        match ret {
            Ok(v) if v.is_object() => Ok(v),
            Ok(_) => Ok(final_this),
            Err(JsThrow) => Err(JsThrow),
        }
    }

    // -----------------------------------------------------------------------
    // ES2022 Class Fields, Private Elements & Brands
    // -----------------------------------------------------------------------

    pub fn alloc_private_brand(&mut self) -> u32 {
        let id = self.next_private_brand;
        self.next_private_brand = self.next_private_brand.wrapping_add(1).max(1);
        id
    }

    pub fn alloc_private_name(
        &mut self,
        brand_id: u32,
        is_static: bool,
        owner_ctor: Option<GcRef>,
        kind: PrivateKind,
    ) -> JsValue {
        let mut obj = JsObject::new_ordinary(None);
        obj.kind = ObjectKind::PrivateName(Box::new(PrivateNameData {
            brand_id,
            is_static,
            owner_ctor,
            kind,
        }));
        JsValue::from_object(self.heap.alloc_object(obj))
    }

    pub fn private_brand_add(&mut self, obj_val: JsValue, brand_id: u32) -> JsResult<()> {
        let Some(obj_ref) = obj_val.as_object_ref() else {
            self.throw_type_error("Cannot initialize private brand on non-object");
            return Err(JsThrow);
        };
        let obj = self.heap.get_object_mut(obj_ref);
        let ps = obj
            .private_slots
            .get_or_insert_with(|| Box::new(PrivateStorage::default()));
        if ps.brands.contains(&brand_id) {
            self.throw_type_error(
                "Cannot initialize private methods of class twice on the same object",
            );
            return Err(JsThrow);
        }
        ps.brands.push(brand_id);
        Ok(())
    }

    pub fn private_field_add(
        &mut self,
        obj_val: JsValue,
        priv_val: JsValue,
        val: JsValue,
    ) -> JsResult<()> {
        let Some(obj_ref) = obj_val.as_object_ref() else {
            self.throw_type_error("Cannot initialize private field on non-object");
            return Err(JsThrow);
        };
        let Some(priv_ref) = priv_val.as_object_ref() else {
            self.throw_type_error("Invalid private name");
            return Err(JsThrow);
        };
        let obj = self.heap.get_object_mut(obj_ref);
        let ps = obj
            .private_slots
            .get_or_insert_with(|| Box::new(PrivateStorage::default()));
        if ps.fields.iter().any(|&(k, _)| k == priv_ref) {
            self.throw_type_error("Cannot initialize private field twice on the same object");
            return Err(JsThrow);
        }
        ps.fields.push((priv_ref, val));
        Ok(())
    }

    pub fn private_get(&mut self, obj_val: JsValue, priv_val: JsValue) -> JsResult<JsValue> {
        let Some(obj_ref) = obj_val.as_object_ref() else {
            self.throw_type_error("Cannot read private member from non-object");
            return Err(JsThrow);
        };
        let Some(priv_ref) = priv_val.as_object_ref() else {
            self.throw_type_error("Invalid private name");
            return Err(JsThrow);
        };
        let ObjectKind::PrivateName(pn) = self.heap.get_object(priv_ref).kind.clone() else {
            self.throw_type_error("Invalid private name");
            return Err(JsThrow);
        };
        match pn.kind {
            PrivateKind::Field => {
                if let Some(ps) = &self.heap.get_object(obj_ref).private_slots
                    && let Some(&(_, v)) = ps.fields.iter().find(|&&(k, _)| k == priv_ref)
                {
                    return Ok(v);
                }
                self.throw_type_error(
                    "Cannot read private member from an object whose class did not declare it",
                );
                Err(JsThrow)
            }
            PrivateKind::Method(fn_val) => {
                let has_brand = if pn.is_static {
                    pn.owner_ctor == Some(obj_ref)
                } else {
                    self.heap
                        .get_object(obj_ref)
                        .private_slots
                        .as_ref()
                        .is_some_and(|ps| ps.brands.contains(&pn.brand_id))
                };
                if !has_brand {
                    self.throw_type_error(
                        "Cannot read private method from an object whose class did not declare it",
                    );
                    return Err(JsThrow);
                }
                Ok(fn_val)
            }
            PrivateKind::Accessor { get, .. } => {
                let has_brand = if pn.is_static {
                    pn.owner_ctor == Some(obj_ref)
                } else {
                    self.heap
                        .get_object(obj_ref)
                        .private_slots
                        .as_ref()
                        .is_some_and(|ps| ps.brands.contains(&pn.brand_id))
                };
                if !has_brand {
                    self.throw_type_error(
                        "Cannot read private accessor from an object whose class did not declare it",
                    );
                    return Err(JsThrow);
                }
                let Some(getter) = get else {
                    self.throw_type_error("Private accessor was defined without a getter");
                    return Err(JsThrow);
                };
                self.call_value(getter, obj_val, &[])
            }
        }
    }

    pub fn private_set(
        &mut self,
        obj_val: JsValue,
        priv_val: JsValue,
        val: JsValue,
    ) -> JsResult<()> {
        let Some(obj_ref) = obj_val.as_object_ref() else {
            self.throw_type_error("Cannot write private member to non-object");
            return Err(JsThrow);
        };
        let Some(priv_ref) = priv_val.as_object_ref() else {
            self.throw_type_error("Invalid private name");
            return Err(JsThrow);
        };
        let ObjectKind::PrivateName(pn) = self.heap.get_object(priv_ref).kind.clone() else {
            self.throw_type_error("Invalid private name");
            return Err(JsThrow);
        };
        match pn.kind {
            PrivateKind::Field => {
                if let Some(ps) = &mut self.heap.get_object_mut(obj_ref).private_slots
                    && let Some(entry) = ps.fields.iter_mut().find(|(k, _)| *k == priv_ref)
                {
                    entry.1 = val;
                    return Ok(());
                }
                self.throw_type_error(
                    "Cannot write private member to an object whose class did not declare it",
                );
                Err(JsThrow)
            }
            PrivateKind::Method(_) => {
                self.throw_type_error("Private method is not writable");
                Err(JsThrow)
            }
            PrivateKind::Accessor { set, .. } => {
                let has_brand = if pn.is_static {
                    pn.owner_ctor == Some(obj_ref)
                } else {
                    self.heap
                        .get_object(obj_ref)
                        .private_slots
                        .as_ref()
                        .is_some_and(|ps| ps.brands.contains(&pn.brand_id))
                };
                if !has_brand {
                    self.throw_type_error(
                        "Cannot write private accessor to an object whose class did not declare it",
                    );
                    return Err(JsThrow);
                }
                let Some(setter) = set else {
                    self.throw_type_error("Private accessor was defined without a setter");
                    return Err(JsThrow);
                };
                self.call_value(setter, obj_val, &[val])?;
                Ok(())
            }
        }
    }

    pub fn private_has(&mut self, obj_val: JsValue, priv_val: JsValue) -> JsResult<bool> {
        let Some(obj_ref) = obj_val.as_object_ref() else {
            self.throw_type_error(
                "Cannot use 'in' operator to search for private name in non-object",
            );
            return Err(JsThrow);
        };
        let Some(priv_ref) = priv_val.as_object_ref() else {
            return Ok(false);
        };
        let ObjectKind::PrivateName(pn) = self.heap.get_object(priv_ref).kind.clone() else {
            return Ok(false);
        };
        match pn.kind {
            PrivateKind::Field => Ok(self
                .heap
                .get_object(obj_ref)
                .private_slots
                .as_ref()
                .is_some_and(|ps| ps.fields.iter().any(|&(k, _)| k == priv_ref))),
            PrivateKind::Method(_) | PrivateKind::Accessor { .. } => {
                if pn.is_static {
                    Ok(pn.owner_ctor == Some(obj_ref))
                } else {
                    Ok(self
                        .heap
                        .get_object(obj_ref)
                        .private_slots
                        .as_ref()
                        .is_some_and(|ps| ps.brands.contains(&pn.brand_id)))
                }
            }
        }
    }

    /// Implements ECMA-262 `CreateDataPropertyOrThrow(O, P, V)` (used by class public fields).
    pub fn create_data_property_or_throw(
        &mut self,
        obj_val: JsValue,
        key_val: JsValue,
        val: JsValue,
    ) -> JsResult<()> {
        let Some(obj_ref) = obj_val.as_object_ref() else {
            self.throw_type_error("Cannot define property on non-object");
            return Err(JsThrow);
        };
        let sym = self.to_property_key(key_val)?;
        if matches!(self.heap.get_object(obj_ref).kind, ObjectKind::Proxy(_)) {
            let desc = self.alloc_ordinary_object();
            let desc_ref = desc.as_object_ref().unwrap();
            self.define_own_data_property(desc_ref, SYM_VALUE, val, PropertyAttrs::DATA_DEFAULT);
            self.define_own_data_property(
                desc_ref,
                SYM_WRITABLE,
                JsValue::TRUE,
                PropertyAttrs::DATA_DEFAULT,
            );
            self.define_own_data_property(
                desc_ref,
                SYM_ENUMERABLE,
                JsValue::TRUE,
                PropertyAttrs::DATA_DEFAULT,
            );
            self.define_own_data_property(
                desc_ref,
                SYM_CONFIGURABLE,
                JsValue::TRUE,
                PropertyAttrs::DATA_DEFAULT,
            );
            return self.define_property_from_desc(obj_ref, sym, desc);
        }
        if let ObjectKind::Array(_) = &self.heap.get_object(obj_ref).kind
            && !sym.is_symbol()
            && let Some(idx) = parse_array_index_str(&self.interner.get(sym))
        {
            let (ext, frozen, len) = {
                let obj = self.heap.get_object(obj_ref);
                let len = match &obj.kind {
                    ObjectKind::Array(elems) => elems.len(),
                    _ => 0,
                };
                (obj.extensible, obj.frozen_elements, len)
            };
            if frozen || (!ext && idx >= len) {
                self.throw_type_error("Cannot define property on non-extensible or frozen array");
                return Err(JsThrow);
            }
            if let ObjectKind::Array(elems) = &mut self.heap.get_object_mut(obj_ref).kind {
                if idx >= elems.len() {
                    let add = (idx + 1) - elems.len();
                    if elems.try_reserve(add).is_err() {
                        self.throw_range_error("Invalid array length");
                        return Err(JsThrow);
                    }
                    elems.resize(idx + 1, JsValue::EMPTY);
                }
                elems[idx] = val;
            }
            return Ok(());
        }
        if let Some(ex) = self.heap.get_object(obj_ref).lookup_prop(&self.shapes, sym) {
            if !ex.attrs.configurable() {
                self.throw_type_error("Cannot redefine non-configurable property");
                return Err(JsThrow);
            }
        } else if !self.heap.get_object(obj_ref).extensible {
            self.throw_type_error("Cannot define property on non-extensible object");
            return Err(JsThrow);
        }
        self.define_own_data_property(obj_ref, sym, val, PropertyAttrs::DATA_DEFAULT);
        Ok(())
    }

    /// Defines a non-enumerable class method (`{ writable: true, enumerable: false, configurable: true }`).
    pub fn define_class_method(
        &mut self,
        obj_val: JsValue,
        key_val: JsValue,
        fn_val: JsValue,
    ) -> JsResult<()> {
        let Some(obj_ref) = obj_val.as_object_ref() else {
            self.throw_type_error("Cannot define method on non-object");
            return Err(JsThrow);
        };
        let sym = self.to_property_key(key_val)?;
        if let Some(ex) = self.heap.get_object(obj_ref).lookup_prop(&self.shapes, sym) {
            if !ex.attrs.configurable() {
                self.throw_type_error("Cannot redefine non-configurable property");
                return Err(JsThrow);
            }
        } else if !self.heap.get_object(obj_ref).extensible {
            self.throw_type_error("Cannot define property on non-extensible object");
            return Err(JsThrow);
        }
        self.define_own_data_property(obj_ref, sym, fn_val, PropertyAttrs::METHOD_DEFAULT);
        Ok(())
    }

    /// Invokes a dynamically compiled JS-to-WASM function via `call_indirect`
    /// with all arguments, `this`, and return slot precisely GC-rooted on `self.shadow`.
    /// Invokes a compiled JS function whose `this` and `args` are ALREADY rooted
    /// on `self.shadow` at `this_slot` and `args_base..args_base+argc`, avoiding
    /// duplicate shadow-stack pushes and heap `Vec` allocations.
    #[inline]
    pub fn invoke_compiled_rooted(
        &mut self,
        script_id: u32,
        table_slot: u32,
        this_slot: u32,
        args_base: u32,
        argc: u32,
        env: Option<GcRef>,
    ) -> JsResult<JsValue> {
        let saved_sp = self.shadow.sp();
        let Some(ret_slot) = self.shadow.push(JsValue::UNDEFINED) else {
            self.throw_range_error("Maximum call stack size exceeded");
            return Err(JsThrow);
        };
        if let Some(env_gcref) = env
            && self.shadow.push(JsValue::from_env(env_gcref)).is_none()
        {
            self.shadow.pop_to(saved_sp);
            self.throw_range_error("Maximum call stack size exceeded");
            return Err(JsThrow);
        }
        let env_ref = env.map_or(u32::MAX, |r| r.0);
        self.active_scripts.push(script_id);
        let rt_ptr = (self as *mut Runtime) as usize as u32;
        // SAFETY: `rt_ptr` points to this dormant `Runtime`, `table_slot` is a
        // validated compiled JS function, and `this_slot` + `args_base..args_base+argc`
        // + `ret_slot` + `env` are all rooted on `self.shadow`.
        let status = unsafe {
            call_compiled_js(
                table_slot,
                rt_ptr,
                ret_slot as u32,
                this_slot,
                args_base,
                argc,
                env_ref,
            )
        };
        self.active_scripts.pop();
        let result = self.shadow.get(ret_slot);
        self.shadow.pop_to(saved_sp);
        if status == 0 {
            Ok(result)
        } else {
            Err(JsThrow)
        }
    }

    /// Direct zero-alloc fast path used by `js_rt_call` when the callee is a
    /// non-generator compiled JS function whose `callee`, `this`, and `args`
    /// already reside in the caller's rooted `ShadowStack` frame.
    #[allow(clippy::too_many_arguments)]
    pub fn call_compiled_from_shadow(
        &mut self,
        script_id: u32,
        table_slot: u32,
        env: Option<GcRef>,
        is_strict: bool,
        is_arrow: bool,
        this_slot: u32,
        this_arg: JsValue,
        args_base: u32,
        argc: u32,
        dst: u32,
    ) -> i32 {
        if self.call_depth >= MAX_CALL_DEPTH {
            self.throw_range_error("Maximum call stack size exceeded");
            return 1;
        }
        let saved_sp = self.shadow.sp();
        let eff_this_slot = if !is_strict && this_arg.is_nullish() {
            let Some(s) = self.shadow.push(JsValue::from_object(self.global_obj)) else {
                self.throw_range_error("Maximum call stack size exceeded");
                return 1;
            };
            s as u32
        } else {
            this_slot
        };
        if !is_arrow {
            self.new_target_stack.push(JsValue::UNDEFINED);
        }
        self.call_depth += 1;
        let res =
            self.invoke_compiled_rooted(script_id, table_slot, eff_this_slot, args_base, argc, env);
        self.call_depth -= 1;
        if !is_arrow {
            self.new_target_stack.pop();
        }
        self.shadow.pop_to(saved_sp);
        match res {
            Ok(v) => {
                self.shadow.set(dst as usize, v);
                0
            }
            Err(JsThrow) => 1,
        }
    }

    pub fn invoke_compiled(
        &mut self,
        script_id: u32,
        table_slot: u32,
        this_arg: JsValue,
        args: &[JsValue],
        env: Option<GcRef>,
    ) -> JsResult<JsValue> {
        let saved_sp = self.shadow.sp();
        // Reserve [ret_slot, this_slot, args[0..argc]] on the shadow stack.
        let Some(ret_slot) = self.shadow.push(JsValue::UNDEFINED) else {
            self.throw_range_error("Maximum call stack size exceeded");
            return Err(JsThrow);
        };
        let Some(this_slot) = self.shadow.push(this_arg) else {
            self.shadow.pop_to(saved_sp);
            self.throw_range_error("Maximum call stack size exceeded");
            return Err(JsThrow);
        };
        let args_base = self.shadow.sp();
        for &a in args {
            if self.shadow.push(a).is_none() {
                self.shadow.pop_to(saved_sp);
                self.throw_range_error("Maximum call stack size exceeded");
                return Err(JsThrow);
            }
        }
        // Root the closure environment on the shadow stack as well if present.
        if let Some(env_gcref) = env
            && self.shadow.push(JsValue::from_env(env_gcref)).is_none()
        {
            self.shadow.pop_to(saved_sp);
            self.throw_range_error("Maximum call stack size exceeded");
            return Err(JsThrow);
        }
        let env_ref = env.map_or(u32::MAX, |r| r.0);
        self.active_scripts.push(script_id);
        let rt_ptr = (self as *mut Runtime) as usize as u32;
        // SAFETY: `rt_ptr` points to this dormant `Runtime`, and `table_slot`
        // was registered for a validated compiled JS function in `scripts[script_id]`.
        let status = unsafe {
            call_compiled_js(
                table_slot,
                rt_ptr,
                ret_slot as u32,
                this_slot as u32,
                args_base as u32,
                args.len() as u32,
                env_ref,
            )
        };
        self.active_scripts.pop();
        let result = self.shadow.get(ret_slot);
        self.shadow.pop_to(saved_sp);
        if status == 0 {
            Ok(result)
        } else {
            Err(JsThrow)
        }
    }

    /// Resumes an ES6 Generator instance via `.next(v)`, `.return(v)`, or `.throw(e)`.
    pub fn resume_generator(
        &mut self,
        gen_val: JsValue,
        kind: GenResumeKind,
        arg_val: JsValue,
    ) -> JsResult<JsValue> {
        let Some(gen_ref) = gen_val.as_object_ref() else {
            self.throw_type_error("Generator.prototype method requires a Generator");
            return Err(JsThrow);
        };
        let (status, script_id, table_slot, outer_env, init_args) =
            match &self.heap.get_object(gen_ref).kind {
                ObjectKind::Generator(g) => (
                    g.status,
                    g.script_id,
                    g.table_slot,
                    g.outer_env,
                    if g.status == GenStatus::SuspendedStart {
                        g.args.clone()
                    } else {
                        Vec::new()
                    },
                ),
                _ => {
                    self.throw_type_error("Generator.prototype method requires a Generator");
                    return Err(JsThrow);
                }
            };

        match status {
            GenStatus::Executing => {
                self.throw_type_error("Generator is already running");
                return Err(JsThrow);
            }
            GenStatus::Completed => {
                return match kind {
                    GenResumeKind::Next => self.alloc_iter_result(JsValue::UNDEFINED, true),
                    GenResumeKind::Return => self.alloc_iter_result(arg_val, true),
                    GenResumeKind::Throw => {
                        self.pending_exception = arg_val;
                        Err(JsThrow)
                    }
                };
            }
            GenStatus::SuspendedStart => {
                if kind == GenResumeKind::Return {
                    if let ObjectKind::Generator(g) = &mut self.heap.get_object_mut(gen_ref).kind {
                        Self::complete_generator(g);
                    }
                    return self.alloc_iter_result(arg_val, true);
                }
                if kind == GenResumeKind::Throw {
                    if let ObjectKind::Generator(g) = &mut self.heap.get_object_mut(gen_ref).kind {
                        Self::complete_generator(g);
                    }
                    self.pending_exception = arg_val;
                    return Err(JsThrow);
                }
            }
            GenStatus::SuspendedYield => {}
        }

        if let ObjectKind::Generator(g) = &mut self.heap.get_object_mut(gen_ref).kind {
            g.status = GenStatus::Executing;
            g.resume_kind = kind;
            g.resume_val = arg_val;
            g.did_yield = false;
            g.suspend_kind = SuspendKind::Yield;
            g.yield_val = JsValue::UNDEFINED;
        }

        self.new_target_stack.push(JsValue::UNDEFINED);
        let call_res = self.invoke_compiled(script_id, table_slot, gen_val, &init_args, outer_env);
        self.new_target_stack.pop();
        match call_res {
            Err(JsThrow) => {
                if let ObjectKind::Generator(g) = &mut self.heap.get_object_mut(gen_ref).kind {
                    Self::complete_generator(g);
                }
                Err(JsThrow)
            }
            Ok(_) => {
                let (did_yield, yield_raw, out_val) =
                    match &mut self.heap.get_object_mut(gen_ref).kind {
                        ObjectKind::Generator(g) => {
                            let dy = g.did_yield;
                            let raw = g.suspend_kind == SuspendKind::YieldRaw;
                            let val = g.yield_val;
                            g.args.clear();
                            g.resume_val = JsValue::UNDEFINED;
                            g.yield_val = JsValue::UNDEFINED;
                            g.suspend_kind = SuspendKind::Yield;
                            if dy {
                                g.status = GenStatus::SuspendedYield;
                            } else {
                                Self::complete_generator(g);
                            }
                            (dy, raw, val)
                        }
                        _ => unreachable!(),
                    };
                if did_yield && yield_raw {
                    Ok(out_val)
                } else {
                    self.alloc_iter_result(out_val, !did_yield)
                }
            }
        }
    }

    fn complete_generator(g: &mut GeneratorData) {
        g.status = GenStatus::Completed;
        g.saved_slots.clear();
        g.args.clear();
        g.saved_env = None;
        g.outer_env = None;
        g.this_val = JsValue::UNDEFINED;
        g.resume_val = JsValue::UNDEFINED;
        g.yield_val = JsValue::UNDEFINED;
        g.did_yield = false;
        g.suspend_kind = SuspendKind::Yield;
    }

    /// Borrows the underlying state-machine frame of a `Generator`, `AsyncFrame`, or `AsyncGenerator`.
    pub fn gen_data(&self, r: GcRef) -> Option<&GeneratorData> {
        match &self.heap.get_object(r).kind {
            ObjectKind::Generator(g) => Some(g),
            ObjectKind::AsyncFrame(f) => Some(&f.frame),
            ObjectKind::AsyncGenerator(ag) => Some(&ag.frame),
            _ => None,
        }
    }

    /// Mutably borrows the underlying state-machine frame of a `Generator`, `AsyncFrame`, or `AsyncGenerator`.
    pub fn gen_data_mut(&mut self, r: GcRef) -> Option<&mut GeneratorData> {
        match &mut self.heap.get_object_mut(r).kind {
            ObjectKind::Generator(g) => Some(g),
            ObjectKind::AsyncFrame(f) => Some(&mut f.frame),
            ObjectKind::AsyncGenerator(ag) => Some(&mut ag.frame),
            _ => None,
        }
    }

    // -----------------------------------------------------------------------
    // ES2017 AsyncFunction Driver (ECMA-262 27.7)
    // -----------------------------------------------------------------------

    fn start_async_function(
        &mut self,
        script_id: u32,
        table_slot: u32,
        env: Option<GcRef>,
        effective_this: JsValue,
        args: &[JsValue],
    ) -> JsResult<JsValue> {
        let saved_sp = self.shadow.sp();
        if env.is_some_and(|e| self.shadow.push(JsValue::from_env(e)).is_none())
            || self.shadow.push(effective_this).is_none()
        {
            self.shadow.pop_to(saved_sp);
            self.throw_range_error("Maximum call stack size exceeded");
            return Err(JsThrow);
        }
        let promise_ref = self.alloc_promise(self.intrinsics.promise_proto);
        let promise_val = JsValue::from_object(promise_ref);
        if self.shadow.push(promise_val).is_none() {
            self.shadow.pop_to(saved_sp);
            self.throw_range_error("Maximum call stack size exceeded");
            return Err(JsThrow);
        }
        let (resolve, reject) = self.create_resolving_functions(promise_ref);
        if self.shadow.push(resolve).is_none() || self.shadow.push(reject).is_none() {
            self.shadow.pop_to(saved_sp);
            self.throw_range_error("Maximum call stack size exceeded");
            return Err(JsThrow);
        }
        let mut frame_obj = JsObject::new_ordinary(None);
        frame_obj.kind = ObjectKind::AsyncFrame(Box::new(AsyncFrameData {
            frame: GeneratorData {
                script_id,
                table_slot,
                status: GenStatus::SuspendedStart,
                pc: 0,
                saved_env: env,
                saved_slots: Vec::new(),
                this_val: effective_this,
                args: Vec::new(),
                outer_env: env,
                resume_kind: GenResumeKind::Next,
                resume_val: JsValue::UNDEFINED,
                yield_val: JsValue::UNDEFINED,
                did_yield: false,
                suspend_kind: SuspendKind::Await,
            },
            resolve,
            reject,
        }));
        let frame_ref = self.heap.alloc_object(frame_obj);
        if self.shadow.push(JsValue::from_object(frame_ref)).is_none() {
            self.shadow.pop_to(saved_sp);
            self.throw_range_error("Maximum call stack size exceeded");
            return Err(JsThrow);
        }
        self.step_async_frame(frame_ref, args);
        self.shadow.pop_to(saved_sp);
        Ok(promise_val)
    }

    fn resume_async_frame(&mut self, frame_ref: GcRef, is_throw: bool, val: JsValue) {
        if let ObjectKind::AsyncFrame(f) = &mut self.heap.get_object_mut(frame_ref).kind {
            if f.frame.status == GenStatus::Completed {
                return;
            }
            f.frame.resume_kind = if is_throw {
                GenResumeKind::Throw
            } else {
                GenResumeKind::Next
            };
            f.frame.resume_val = val;
            f.frame.did_yield = false;
            f.frame.yield_val = JsValue::UNDEFINED;
        }
        self.step_async_frame(frame_ref, &[]);
    }

    fn step_async_frame(&mut self, frame_ref: GcRef, first_args: &[JsValue]) {
        let saved_sp = self.shadow.sp();
        let frame_val = JsValue::from_object(frame_ref);
        if self.shadow.push(frame_val).is_none() {
            return;
        }
        let loop_sp = self.shadow.sp();
        let mut init_args = first_args;
        loop {
            self.shadow.pop_to(loop_sp);
            let (script_id, table_slot, outer_env) =
                match &mut self.heap.get_object_mut(frame_ref).kind {
                    ObjectKind::AsyncFrame(f) => {
                        if f.frame.status == GenStatus::Completed {
                            break;
                        }
                        f.frame.status = GenStatus::Executing;
                        f.frame.did_yield = false;
                        f.frame.yield_val = JsValue::UNDEFINED;
                        (f.frame.script_id, f.frame.table_slot, f.frame.outer_env)
                    }
                    _ => break,
                };

            self.new_target_stack.push(JsValue::UNDEFINED);
            let call_res =
                self.invoke_compiled(script_id, table_slot, frame_val, init_args, outer_env);
            self.new_target_stack.pop();
            init_args = &[];
            match call_res {
                Err(JsThrow) => {
                    if self.is_exiting() {
                        break;
                    }
                    let exc = self.pending_exception;
                    self.pending_exception = JsValue::UNDEFINED;
                    let reject = match &mut self.heap.get_object_mut(frame_ref).kind {
                        ObjectKind::AsyncFrame(f) => {
                            Self::complete_generator(&mut f.frame);
                            let rej = f.reject;
                            f.resolve = JsValue::UNDEFINED;
                            f.reject = JsValue::UNDEFINED;
                            rej
                        }
                        _ => JsValue::UNDEFINED,
                    };
                    if !reject.is_undefined()
                        && self.shadow.push(exc).is_some()
                        && self.shadow.push(reject).is_some()
                    {
                        let _ = self.call_value(reject, JsValue::UNDEFINED, &[exc]);
                    }
                    break;
                }
                Ok(_) => {
                    let (did_yield, out_val, resolve) =
                        match &mut self.heap.get_object_mut(frame_ref).kind {
                            ObjectKind::AsyncFrame(f) => {
                                let dy = f.frame.did_yield;
                                let val = f.frame.yield_val;
                                f.frame.args.clear();
                                f.frame.resume_val = JsValue::UNDEFINED;
                                f.frame.yield_val = JsValue::UNDEFINED;
                                if dy {
                                    f.frame.status = GenStatus::SuspendedYield;
                                    (true, val, JsValue::UNDEFINED)
                                } else {
                                    Self::complete_generator(&mut f.frame);
                                    let res = f.resolve;
                                    f.resolve = JsValue::UNDEFINED;
                                    f.reject = JsValue::UNDEFINED;
                                    (false, val, res)
                                }
                            }
                            _ => break,
                        };
                    if !did_yield {
                        if !resolve.is_undefined()
                            && self.shadow.push(out_val).is_some()
                            && self.shadow.push(resolve).is_some()
                        {
                            let _ = self.call_value(resolve, JsValue::UNDEFINED, &[out_val]);
                        }
                        break;
                    }
                    // ES2019 `Await(out_val)`: `PromiseResolve(%Promise%, out_val)` + `PerformPromiseThen`.
                    if self.shadow.push(out_val).is_none() {
                        break;
                    }
                    let prom_ctor = JsValue::from_object(self.intrinsics.promise_ctor);
                    match self.promise_resolve_ctor(prom_ctor, out_val) {
                        Err(JsThrow) => {
                            // Per ECMA-262 27.7.5.3 `Await` step 2, a synchronous throw from
                            // `PromiseResolve(%Promise%, value)` throws into the async body's `try/catch`
                            // iteratively (without Rust call-stack or ShadowStack growth).
                            let exc = self.pending_exception;
                            self.pending_exception = JsValue::UNDEFINED;
                            if let ObjectKind::AsyncFrame(f) =
                                &mut self.heap.get_object_mut(frame_ref).kind
                            {
                                f.frame.resume_kind = GenResumeKind::Throw;
                                f.frame.resume_val = exc;
                                f.frame.did_yield = false;
                                f.frame.yield_val = JsValue::UNDEFINED;
                            }
                            continue;
                        }
                        Ok(awaited_prom) => {
                            let mut rt = self.inhibit_gc();
                            let fn_proto = rt.intrinsics.function_proto;
                            let on_ful = rt.heap.alloc_object(JsObject::new_function(
                                Some(fn_proto),
                                JsFunction::AsyncResume {
                                    frame: frame_ref,
                                    is_throw: false,
                                },
                            ));
                            let on_ful_val = JsValue::from_object(on_ful);
                            let on_rej = rt.heap.alloc_object(JsObject::new_function(
                                Some(fn_proto),
                                JsFunction::AsyncResume {
                                    frame: frame_ref,
                                    is_throw: true,
                                },
                            ));
                            let on_rej_val = JsValue::from_object(on_rej);
                            if let Some(p_ref) = awaited_prom.as_object_ref() {
                                rt.perform_promise_then(
                                    p_ref,
                                    on_ful_val,
                                    on_rej_val,
                                    JsValue::UNDEFINED,
                                    JsValue::UNDEFINED,
                                );
                            }
                            break;
                        }
                    }
                }
            }
        }
        self.shadow.pop_to(saved_sp);
    }

    // -----------------------------------------------------------------------
    // ES2018 AsyncGenerator Driver (ECMA-262 27.6.3)
    // -----------------------------------------------------------------------

    /// Enqueues a `.next(v)` / `.return(v)` / `.throw(e)` request onto an AsyncGenerator,
    /// returning a fresh `%Promise%` (rejecting with TypeError if receiver is invalid).
    pub fn async_generator_enqueue(
        &mut self,
        this_arg: JsValue,
        kind: GenResumeKind,
        value: JsValue,
    ) -> JsResult<JsValue> {
        let saved_sp = self.shadow.sp();
        if self.shadow.push(this_arg).is_none() || self.shadow.push(value).is_none() {
            self.shadow.pop_to(saved_sp);
            self.throw_range_error("Maximum call stack size exceeded");
            return Err(JsThrow);
        }
        let promise_ref = self.alloc_promise(self.intrinsics.promise_proto);
        let promise_val = JsValue::from_object(promise_ref);
        if self.shadow.push(promise_val).is_none() {
            self.shadow.pop_to(saved_sp);
            self.throw_range_error("Maximum call stack size exceeded");
            return Err(JsThrow);
        }
        let (resolve, reject) = self.create_resolving_functions(promise_ref);
        if self.shadow.push(resolve).is_none() || self.shadow.push(reject).is_none() {
            self.shadow.pop_to(saved_sp);
            self.throw_range_error("Maximum call stack size exceeded");
            return Err(JsThrow);
        }

        let Some(gen_ref) = this_arg.as_object_ref() else {
            let err = self.alloc_error(
                self.intrinsics.type_error_proto,
                "TypeError",
                "AsyncGenerator.prototype method requires an AsyncGenerator",
            );
            let _ = self.call_value(reject, JsValue::UNDEFINED, &[err]);
            self.shadow.pop_to(saved_sp);
            return Ok(promise_val);
        };
        let should_resume = match &mut self.heap.get_object_mut(gen_ref).kind {
            ObjectKind::AsyncGenerator(ag) => {
                ag.queue.push_back(AsyncGenRequest {
                    kind,
                    value,
                    resolve,
                    reject,
                });
                ag.state != AsyncGenState::Executing
            }
            _ => {
                let err = self.alloc_error(
                    self.intrinsics.type_error_proto,
                    "TypeError",
                    "AsyncGenerator.prototype method requires an AsyncGenerator",
                );
                let _ = self.call_value(reject, JsValue::UNDEFINED, &[err]);
                self.shadow.pop_to(saved_sp);
                return Ok(promise_val);
            }
        };
        if should_resume {
            self.async_generator_resume_next(gen_ref);
        }
        self.shadow.pop_to(saved_sp);
        Ok(promise_val)
    }

    /// Roots a popped `AsyncGenRequest`'s `resolve`, `reject`, and `value` across allocations
    /// and resolves it with `{ value, done }`.
    fn resolve_async_gen_request(&mut self, req: AsyncGenRequest, value: JsValue, done: bool) {
        let mut rt = self.shadow_scope();
        if rt.shadow.push(req.resolve).is_none() || rt.shadow.push(value).is_none() {
            return;
        }
        if let Ok(iter_res) = rt.alloc_iter_result(value, done)
            && rt.shadow.push(iter_res).is_some()
        {
            let _ = rt.call_value(req.resolve, JsValue::UNDEFINED, &[iter_res]);
        }
    }

    /// Roots a popped `AsyncGenRequest`'s `reject` and `reason` across `call_value`.
    fn reject_async_gen_request(&mut self, req: AsyncGenRequest, reason: JsValue) {
        let mut rt = self.shadow_scope();
        if rt.shadow.push(req.reject).is_none() || rt.shadow.push(reason).is_none() {
            return;
        }
        let _ = rt.call_value(req.reject, JsValue::UNDEFINED, &[reason]);
    }

    /// ECMA-262 27.6.3.5 `AsyncGeneratorResumeNext(generator)`.
    fn async_generator_resume_next(&mut self, gen_ref: GcRef) {
        let saved_sp = self.shadow.sp();
        let gen_val = JsValue::from_object(gen_ref);
        if self.shadow.push(gen_val).is_none() {
            return;
        }
        let loop_sp = self.shadow.sp();
        while let Some((state, front)) = match &self.heap.get_object(gen_ref).kind {
            ObjectKind::AsyncGenerator(ag) => Some((ag.state, ag.queue.front().copied())),
            _ => None,
        } {
            self.shadow.pop_to(loop_sp);
            if matches!(
                state,
                AsyncGenState::Executing | AsyncGenState::AwaitingReturn
            ) {
                break;
            }
            let Some(req) = front else {
                break;
            };
            if req.kind != GenResumeKind::Next {
                let eff_state = if state == AsyncGenState::SuspendedStart {
                    if let ObjectKind::AsyncGenerator(ag) =
                        &mut self.heap.get_object_mut(gen_ref).kind
                    {
                        ag.state = AsyncGenState::Completed;
                        Self::complete_generator(&mut ag.frame);
                    }
                    AsyncGenState::Completed
                } else {
                    state
                };
                if eff_state == AsyncGenState::Completed {
                    if req.kind == GenResumeKind::Return {
                        if !self.async_generator_await_return(gen_ref, req.value) {
                            // Synchronous error rejected front request; continue draining queue.
                            continue;
                        }
                        break;
                    }
                    // Throw on Completed / SuspendedStart
                    let popped = match &mut self.heap.get_object_mut(gen_ref).kind {
                        ObjectKind::AsyncGenerator(ag) => ag.queue.pop_front(),
                        _ => None,
                    };
                    if let Some(p) = popped {
                        self.reject_async_gen_request(p, p.value);
                    }
                    continue;
                }
            } else if state == AsyncGenState::Completed {
                let popped = match &mut self.heap.get_object_mut(gen_ref).kind {
                    ObjectKind::AsyncGenerator(ag) => ag.queue.pop_front(),
                    _ => None,
                };
                if let Some(p) = popped {
                    self.resolve_async_gen_request(p, JsValue::UNDEFINED, true);
                }
                continue;
            }

            // Start or resume execution of the async generator state machine.
            if let ObjectKind::AsyncGenerator(ag) = &mut self.heap.get_object_mut(gen_ref).kind {
                ag.state = AsyncGenState::Executing;
                ag.frame.status = GenStatus::Executing;
                ag.frame.resume_kind = req.kind;
                ag.frame.resume_val = req.value;
                ag.frame.did_yield = false;
                ag.frame.suspend_kind = SuspendKind::Yield;
                ag.frame.yield_val = JsValue::UNDEFINED;
            } else {
                break;
            }
            if !self.step_async_generator(gen_ref) {
                break;
            }
        }
        self.shadow.pop_to(saved_sp);
    }

    /// ECMA-262 27.6.3.6 `AsyncGeneratorAwaitReturn(generator)`.
    /// Returns `true` if awaiting asynchronously, or `false` if rejected synchronously.
    fn async_generator_await_return(&mut self, gen_ref: GcRef, ret_val: JsValue) -> bool {
        let mut rt = self.shadow_scope();
        if rt.shadow.push(JsValue::from_object(gen_ref)).is_none()
            || rt.shadow.push(ret_val).is_none()
        {
            return false;
        }
        if let ObjectKind::AsyncGenerator(ag) = &mut rt.heap.get_object_mut(gen_ref).kind {
            ag.state = AsyncGenState::AwaitingReturn;
        }
        let prom_ctor = JsValue::from_object(rt.intrinsics.promise_ctor);
        match rt.promise_resolve_ctor(prom_ctor, ret_val) {
            Err(JsThrow) => {
                if rt.is_exiting() {
                    rt.pending_exception = JsValue::UNDEFINED;
                    return false;
                }
                let err = rt.pending_exception;
                rt.pending_exception = JsValue::UNDEFINED;
                let popped = match &mut rt.heap.get_object_mut(gen_ref).kind {
                    ObjectKind::AsyncGenerator(ag) => {
                        ag.state = AsyncGenState::Completed;
                        ag.queue.pop_front()
                    }
                    _ => None,
                };
                if let Some(req) = popped {
                    rt.reject_async_gen_request(req, err);
                }
                false
            }
            Ok(prom) => {
                let mut rt = rt.inhibit_gc();
                let fn_proto = rt.intrinsics.function_proto;
                let on_ful = rt.heap.alloc_object(JsObject::new_function(
                    Some(fn_proto),
                    JsFunction::AsyncGenAwaitReturnResume {
                        gen_ref,
                        is_throw: false,
                    },
                ));
                let on_ful_val = JsValue::from_object(on_ful);
                let on_rej = rt.heap.alloc_object(JsObject::new_function(
                    Some(fn_proto),
                    JsFunction::AsyncGenAwaitReturnResume {
                        gen_ref,
                        is_throw: true,
                    },
                ));
                let on_rej_val = JsValue::from_object(on_rej);
                if let Some(p_ref) = prom.as_object_ref() {
                    rt.perform_promise_then(
                        p_ref,
                        on_ful_val,
                        on_rej_val,
                        JsValue::UNDEFINED,
                        JsValue::UNDEFINED,
                    );
                }
                true
            }
        }
    }

    fn complete_async_generator_await_return(
        &mut self,
        gen_ref: GcRef,
        is_throw: bool,
        val: JsValue,
    ) {
        let mut rt = self.shadow_scope();
        if rt.shadow.push(JsValue::from_object(gen_ref)).is_none() || rt.shadow.push(val).is_none()
        {
            return;
        }
        let popped = match &mut rt.heap.get_object_mut(gen_ref).kind {
            ObjectKind::AsyncGenerator(ag) => {
                ag.state = AsyncGenState::Completed;
                ag.queue.pop_front()
            }
            _ => None,
        };
        if let Some(req) = popped {
            if is_throw {
                rt.reject_async_gen_request(req, val);
            } else {
                rt.resolve_async_gen_request(req, val, true);
            }
        }
        rt.async_generator_resume_next(gen_ref);
    }

    fn resume_async_generator_await(&mut self, gen_ref: GcRef, is_throw: bool, val: JsValue) {
        if let ObjectKind::AsyncGenerator(ag) = &mut self.heap.get_object_mut(gen_ref).kind {
            if ag.state == AsyncGenState::Completed {
                return;
            }
            ag.frame.status = GenStatus::Executing;
            ag.frame.resume_kind = if is_throw {
                GenResumeKind::Throw
            } else {
                GenResumeKind::Next
            };
            ag.frame.resume_val = val;
            ag.frame.did_yield = false;
            ag.frame.yield_val = JsValue::UNDEFINED;
        }
        if self.step_async_generator(gen_ref) {
            self.async_generator_resume_next(gen_ref);
        }
    }

    /// Runs the compiled async generator state machine until it suspends on an async
    /// `await`, yields a value, or completes. Returns `true` if the caller should
    /// continue draining `[[AsyncGeneratorQueue]]` via `async_generator_resume_next`.
    fn step_async_generator(&mut self, gen_ref: GcRef) -> bool {
        let saved_sp = self.shadow.sp();
        let gen_val = JsValue::from_object(gen_ref);
        if self.shadow.push(gen_val).is_none() {
            return false;
        }
        let loop_sp = self.shadow.sp();
        let should_resume_next = loop {
            self.shadow.pop_to(loop_sp);
            let (script_id, table_slot, outer_env) = match &self.heap.get_object(gen_ref).kind {
                ObjectKind::AsyncGenerator(ag) => {
                    (ag.frame.script_id, ag.frame.table_slot, ag.frame.outer_env)
                }
                _ => break false,
            };

            self.new_target_stack.push(JsValue::UNDEFINED);
            let call_res = self.invoke_compiled(script_id, table_slot, gen_val, &[], outer_env);
            self.new_target_stack.pop();
            match call_res {
                Err(JsThrow) => {
                    if self.is_exiting() {
                        break false;
                    }
                    let exc = self.pending_exception;
                    self.pending_exception = JsValue::UNDEFINED;
                    let popped = match &mut self.heap.get_object_mut(gen_ref).kind {
                        ObjectKind::AsyncGenerator(ag) => {
                            ag.state = AsyncGenState::Completed;
                            Self::complete_generator(&mut ag.frame);
                            ag.queue.pop_front()
                        }
                        _ => None,
                    };
                    if let Some(req) = popped {
                        self.reject_async_gen_request(req, exc);
                    }
                    break true;
                }
                Ok(_) => {
                    let (did_yield, suspend_kind, out_val) =
                        match &mut self.heap.get_object_mut(gen_ref).kind {
                            ObjectKind::AsyncGenerator(ag) => {
                                let dy = ag.frame.did_yield;
                                let sk = ag.frame.suspend_kind;
                                let val = ag.frame.yield_val;
                                ag.frame.args.clear();
                                ag.frame.resume_val = JsValue::UNDEFINED;
                                ag.frame.yield_val = JsValue::UNDEFINED;
                                ag.frame.suspend_kind = SuspendKind::Yield;
                                (dy, sk, val)
                            }
                            _ => break false,
                        };
                    if self.shadow.push(out_val).is_none() {
                        break false;
                    }
                    if !did_yield {
                        let popped = match &mut self.heap.get_object_mut(gen_ref).kind {
                            ObjectKind::AsyncGenerator(ag) => {
                                ag.state = AsyncGenState::Completed;
                                Self::complete_generator(&mut ag.frame);
                                ag.queue.pop_front()
                            }
                            _ => None,
                        };
                        if let Some(req) = popped {
                            self.resolve_async_gen_request(req, out_val, true);
                        }
                        break true;
                    } else if suspend_kind == SuspendKind::Await {
                        // Stay in `AsyncGenState::Executing` while awaiting the internal Promise!
                        if let ObjectKind::AsyncGenerator(ag) =
                            &mut self.heap.get_object_mut(gen_ref).kind
                        {
                            ag.frame.status = GenStatus::SuspendedYield;
                        }
                        let prom_ctor = JsValue::from_object(self.intrinsics.promise_ctor);
                        match self.promise_resolve_ctor(prom_ctor, out_val) {
                            Err(JsThrow) => {
                                // Per ECMA-262 `Await` step 2, a synchronous throw from
                                // `PromiseResolve` throws back into the async generator's
                                // `try/catch` iteratively without stack/ShadowStack growth!
                                let exc = self.pending_exception;
                                self.pending_exception = JsValue::UNDEFINED;
                                if let ObjectKind::AsyncGenerator(ag) =
                                    &mut self.heap.get_object_mut(gen_ref).kind
                                {
                                    ag.frame.status = GenStatus::Executing;
                                    ag.frame.resume_kind = GenResumeKind::Throw;
                                    ag.frame.resume_val = exc;
                                    ag.frame.did_yield = false;
                                    ag.frame.yield_val = JsValue::UNDEFINED;
                                }
                                continue;
                            }
                            Ok(awaited_prom) => {
                                let mut rt = self.inhibit_gc();
                                let fn_proto = rt.intrinsics.function_proto;
                                let on_ful = rt.heap.alloc_object(JsObject::new_function(
                                    Some(fn_proto),
                                    JsFunction::AsyncGenAwaitResume {
                                        gen_ref,
                                        is_throw: false,
                                    },
                                ));
                                let on_ful_val = JsValue::from_object(on_ful);
                                let on_rej = rt.heap.alloc_object(JsObject::new_function(
                                    Some(fn_proto),
                                    JsFunction::AsyncGenAwaitResume {
                                        gen_ref,
                                        is_throw: true,
                                    },
                                ));
                                let on_rej_val = JsValue::from_object(on_rej);
                                if let Some(p_ref) = awaited_prom.as_object_ref() {
                                    rt.perform_promise_then(
                                        p_ref,
                                        on_ful_val,
                                        on_rej_val,
                                        JsValue::UNDEFINED,
                                        JsValue::UNDEFINED,
                                    );
                                }
                                break false;
                            }
                        }
                    } else {
                        // `SuspendKind::Yield`: yield `out_val` to the front queued request.
                        let popped = match &mut self.heap.get_object_mut(gen_ref).kind {
                            ObjectKind::AsyncGenerator(ag) => {
                                ag.state = AsyncGenState::SuspendedYield;
                                ag.frame.status = GenStatus::SuspendedYield;
                                ag.queue.pop_front()
                            }
                            _ => None,
                        };
                        if let Some(req) = popped {
                            self.resolve_async_gen_request(req, out_val, false);
                        }
                        break true;
                    }
                }
            }
        };
        self.shadow.pop_to(saved_sp);
        should_resume_next
    }

    // -----------------------------------------------------------------------
    // ES2018 GetIterator(obj, async) & CreateAsyncFromSyncIterator (ECMA-262 27.1.4)
    // -----------------------------------------------------------------------

    /// ECMA-262 7.4.1 `GetIterator(obj, async)`.
    pub fn get_async_iterator(&mut self, obj: JsValue) -> JsResult<(JsValue, JsValue)> {
        let saved_sp = self.shadow.sp();
        if self.shadow.push(obj).is_none() {
            self.throw_range_error("Maximum call stack size exceeded");
            return Err(JsThrow);
        }
        let method = match self.get_method(obj, SYM_WK_ASYNC_ITERATOR) {
            Ok(m) => m,
            Err(JsThrow) => {
                self.shadow.pop_to(saved_sp);
                return Err(JsThrow);
            }
        };
        if let Some(m) = method {
            let iter = match self.call_value(m, obj, &[]) {
                Ok(it) => it,
                Err(JsThrow) => {
                    self.shadow.pop_to(saved_sp);
                    return Err(JsThrow);
                }
            };
            if !iter.is_object() {
                self.shadow.pop_to(saved_sp);
                self.throw_type_error("Async iterator must be an object");
                return Err(JsThrow);
            }
            if self.shadow.push(iter).is_none() {
                self.shadow.pop_to(saved_sp);
                self.throw_range_error("Maximum call stack size exceeded");
                return Err(JsThrow);
            }
            let next_fn = self.get_property_sym(iter, SYM_NEXT);
            self.shadow.pop_to(saved_sp);
            return Ok((iter, next_fn?));
        }

        // Fall back to sync `[Symbol.iterator]` wrapped in `CreateAsyncFromSyncIterator`.
        let sync_method = match self.get_method(obj, SYM_WK_ITERATOR) {
            Ok(Some(m)) => m,
            Ok(None) => {
                self.shadow.pop_to(saved_sp);
                self.throw_type_error("Object is not async iterable");
                return Err(JsThrow);
            }
            Err(JsThrow) => {
                self.shadow.pop_to(saved_sp);
                return Err(JsThrow);
            }
        };
        let sync_iter = match self.call_value(sync_method, obj, &[]) {
            Ok(it) => it,
            Err(JsThrow) => {
                self.shadow.pop_to(saved_sp);
                return Err(JsThrow);
            }
        };
        if !sync_iter.is_object() {
            self.shadow.pop_to(saved_sp);
            self.throw_type_error("Iterator must be an object");
            return Err(JsThrow);
        }
        if self.shadow.push(sync_iter).is_none() {
            self.shadow.pop_to(saved_sp);
            self.throw_range_error("Maximum call stack size exceeded");
            return Err(JsThrow);
        }
        let sync_next = match self.get_property_sym(sync_iter, SYM_NEXT) {
            Ok(n) => n,
            Err(JsThrow) => {
                self.shadow.pop_to(saved_sp);
                return Err(JsThrow);
            }
        };
        if self.shadow.push(sync_next).is_none() {
            self.shadow.pop_to(saved_sp);
            self.throw_range_error("Maximum call stack size exceeded");
            return Err(JsThrow);
        }
        let async_iter = self.create_async_from_sync_iterator(sync_iter, sync_next);
        if self.shadow.push(async_iter).is_none() {
            self.shadow.pop_to(saved_sp);
            self.throw_range_error("Maximum call stack size exceeded");
            return Err(JsThrow);
        }
        let next_fn = self.get_property_sym(async_iter, SYM_NEXT);
        self.shadow.pop_to(saved_sp);
        Ok((async_iter, next_fn?))
    }

    pub fn create_async_from_sync_iterator(
        &mut self,
        sync_iter: JsValue,
        sync_next: JsValue,
    ) -> JsValue {
        self.maybe_gc_with_extra(&[sync_iter, sync_next], &[]);
        let mut obj = JsObject::new_ordinary(Some(self.intrinsics.async_from_sync_iterator_proto));
        obj.kind = ObjectKind::AsyncFromSyncIterator(AsyncFromSyncIterData {
            sync_iter,
            sync_next,
        });
        JsValue::from_object(self.heap.alloc_object(obj))
    }

    /// Implements `%AsyncFromSyncIteratorPrototype%.{next, return, throw}` (ECMA-262 27.1.4.2).
    pub fn async_from_sync_iterator_method(
        &mut self,
        this_arg: JsValue,
        kind: GenResumeKind,
        args: &[JsValue],
    ) -> JsResult<JsValue> {
        let mut rt = self.shadow_scope();
        rt.root(this_arg)?;
        let promise_proto = rt.intrinsics.promise_proto;
        let type_err_proto = rt.intrinsics.type_error_proto;
        let promise_ref = rt.alloc_promise(promise_proto);
        let promise_val = JsValue::from_object(promise_ref);
        rt.root(promise_val)?;
        let (resolve, reject) = rt.create_resolving_functions(promise_ref);
        rt.root(resolve)?;
        rt.root(reject)?;

        let (sync_iter, sync_next) = match this_arg
            .as_object_ref()
            .map(|r| &rt.heap.get_object(r).kind)
        {
            Some(ObjectKind::AsyncFromSyncIterator(it)) => (it.sync_iter, it.sync_next),
            _ => {
                let err = rt.alloc_error(
                    type_err_proto,
                    "TypeError",
                    "AsyncFromSyncIterator method requires an AsyncFromSyncIterator",
                );
                let _ = rt.call_value(reject, JsValue::UNDEFINED, &[err]);
                return Ok(promise_val);
            }
        };
        rt.root(sync_iter)?;
        rt.root(sync_next)?;

        let step_result = match kind {
            GenResumeKind::Next => {
                if args.is_empty() {
                    rt.call_value(sync_next, sync_iter, &[])
                } else {
                    rt.call_value(sync_next, sync_iter, &[args[0]])
                }
            }
            GenResumeKind::Return => match rt.get_method(sync_iter, SYM_RETURN) {
                Err(JsThrow) => Err(JsThrow),
                Ok(None) => {
                    let v = args.first().copied().unwrap_or(JsValue::UNDEFINED);
                    if let Ok(iter_res) = rt.alloc_iter_result(v, true) {
                        let _ = rt.call_value(resolve, JsValue::UNDEFINED, &[iter_res]);
                    }
                    return Ok(promise_val);
                }
                Ok(Some(ret_fn)) => {
                    if args.is_empty() {
                        rt.call_value(ret_fn, sync_iter, &[])
                    } else {
                        rt.call_value(ret_fn, sync_iter, &[args[0]])
                    }
                }
            },
            GenResumeKind::Throw => match rt.get_method(sync_iter, SYM_THROW) {
                Err(JsThrow) => Err(JsThrow),
                Ok(None) => {
                    if rt.iterator_close(sync_iter, false).is_err() {
                        let err = rt.pending_exception;
                        rt.pending_exception = JsValue::UNDEFINED;
                        let _ = rt.call_value(reject, JsValue::UNDEFINED, &[err]);
                    } else {
                        let err = rt.alloc_error(
                            type_err_proto,
                            "TypeError",
                            "The iterator does not provide a 'throw' method",
                        );
                        let _ = rt.call_value(reject, JsValue::UNDEFINED, &[err]);
                    }
                    return Ok(promise_val);
                }
                Ok(Some(throw_fn)) => {
                    if args.is_empty() {
                        rt.call_value(throw_fn, sync_iter, &[])
                    } else {
                        rt.call_value(throw_fn, sync_iter, &[args[0]])
                    }
                }
            },
        };

        let result = match step_result {
            Ok(r) => r,
            Err(JsThrow) => {
                if rt.is_exiting() {
                    rt.pending_exception = JsValue::UNDEFINED;
                    return Err(JsThrow);
                }
                let err = rt.pending_exception;
                rt.pending_exception = JsValue::UNDEFINED;
                let _ = rt.call_value(reject, JsValue::UNDEFINED, &[err]);
                return Ok(promise_val);
            }
        };

        if !result.is_object() {
            let err = rt.alloc_error(
                type_err_proto,
                "TypeError",
                "Iterator result is not an object",
            );
            let _ = rt.call_value(reject, JsValue::UNDEFINED, &[err]);
            return Ok(promise_val);
        }
        rt.root(result)?;

        // ECMA-262 27.1.4.4 `AsyncFromSyncIteratorContinuation(result, promiseCapability, syncIteratorRecord, closeOnRejection)`.
        let done_val = match rt.get_property_sym(result, SYM_DONE) {
            Ok(v) => v,
            Err(JsThrow) => {
                if rt.is_exiting() {
                    rt.pending_exception = JsValue::UNDEFINED;
                    return Err(JsThrow);
                }
                let err = rt.pending_exception;
                rt.pending_exception = JsValue::UNDEFINED;
                let _ = rt.call_value(reject, JsValue::UNDEFINED, &[err]);
                return Ok(promise_val);
            }
        };
        let done = rt.to_boolean(done_val);
        let value = match rt.get_property_sym(result, SYM_VALUE) {
            Ok(v) => v,
            Err(JsThrow) => {
                if rt.is_exiting() {
                    rt.pending_exception = JsValue::UNDEFINED;
                    return Err(JsThrow);
                }
                let err = rt.pending_exception;
                rt.pending_exception = JsValue::UNDEFINED;
                let _ = rt.call_value(reject, JsValue::UNDEFINED, &[err]);
                return Ok(promise_val);
            }
        };
        rt.root(value)?;

        let prom_ctor = JsValue::from_object(rt.intrinsics.promise_ctor);
        let value_wrapper = match rt.promise_resolve_ctor(prom_ctor, value) {
            Ok(p) => p,
            Err(JsThrow) => {
                if rt.is_exiting() {
                    rt.pending_exception = JsValue::UNDEFINED;
                    return Err(JsThrow);
                }
                let err = rt.pending_exception;
                rt.pending_exception = JsValue::UNDEFINED;
                if rt.shadow.push(err).is_some() {
                    if !done {
                        let _ = rt.iterator_close(sync_iter, true);
                        rt.pending_exception = JsValue::UNDEFINED;
                    }
                    let _ = rt.call_value(reject, JsValue::UNDEFINED, &[err]);
                }
                return Ok(promise_val);
            }
        };
        {
            let mut rt = rt.inhibit_gc();
            let fn_proto = rt.intrinsics.function_proto;
            let on_ful = rt.heap.alloc_object(JsObject::new_function(
                Some(fn_proto),
                JsFunction::AsyncFromSyncContinuation { done },
            ));
            let on_ful_val = JsValue::from_object(on_ful);
            let on_rej_val = if !done {
                let on_rej = rt.heap.alloc_object(JsObject::new_function(
                    Some(fn_proto),
                    JsFunction::AsyncFromSyncCloseOnReject { sync_iter },
                ));
                JsValue::from_object(on_rej)
            } else {
                JsValue::UNDEFINED
            };
            if let Some(vw_ref) = value_wrapper.as_object_ref() {
                rt.perform_promise_then(vw_ref, on_ful_val, on_rej_val, resolve, reject);
            }
        }
        Ok(promise_val)
    }

    // -----------------------------------------------------------------------
    // ES2024 RegExp allocation & classification (backed by shomado_regexp.wasm)
    // -----------------------------------------------------------------------

    /// Compiles `pattern` + `flags` via `shomado_regexp.wasm` and allocates a new
    /// ES2022 `RegExp` object with `lastIndex` initialized to `0`
    /// (`{ writable: true, enumerable: false, configurable: false }`).
    pub fn alloc_regexp(
        &mut self,
        pattern: &str,
        flags: &str,
        proto: Option<GcRef>,
    ) -> JsResult<GcRef> {
        let proto_ref = proto.unwrap_or(self.intrinsics.regexp_proto);
        self.maybe_gc_with_extra(&[], &[GcRoot::Object(proto_ref)]);
        let compiled = match self.heap.regexp.compile(pattern, flags) {
            Ok(c) => c,
            Err(crate::regexp_bridge::RegExpBridgeError::LimitExceeded(_)) => {
                // Reclaim unreachable JS RegExp objects before failing on the handle cap.
                self.gc_collect_with_extra(&[], &[GcRoot::Object(proto_ref)]);
                match self.heap.regexp.compile(pattern, flags) {
                    Ok(c) => c,
                    Err(crate::regexp_bridge::RegExpBridgeError::LimitExceeded(msg)) => {
                        self.throw_range_error(&msg);
                        return Err(JsThrow);
                    }
                    Err(crate::regexp_bridge::RegExpBridgeError::Syntax(msg)) => {
                        self.throw_syntax_error(&msg);
                        return Err(JsThrow);
                    }
                    Err(crate::regexp_bridge::RegExpBridgeError::InvalidHandle) => {
                        self.throw_range_error("Invalid RegExp handle");
                        return Err(JsThrow);
                    }
                }
            }
            Err(crate::regexp_bridge::RegExpBridgeError::Syntax(msg)) => {
                self.throw_syntax_error(&msg);
                return Err(JsThrow);
            }
            Err(crate::regexp_bridge::RegExpBridgeError::InvalidHandle) => {
                self.throw_range_error("Invalid RegExp handle");
                return Err(JsThrow);
            }
        };
        let mut obj = JsObject::new_ordinary(Some(proto_ref));
        obj.kind = ObjectKind::RegExp(Box::new(RegExpData {
            handle: compiled.handle,
            source: pattern.to_owned(),
            flags: compiled.flags,
            capture_count: compiled.capture_count,
            named_groups: compiled.named_groups,
        }));
        let obj_ref = self.heap.alloc_object(obj);
        self.define_own_data_property(
            obj_ref,
            SYM_LAST_INDEX,
            JsValue::from_i32(0),
            PropertyAttrs::new(true, false, false),
        );
        Ok(obj_ref)
    }

    /// ECMA-262 7.2.8 `IsRegExp(argument)`.
    pub fn is_regexp(&mut self, val: JsValue) -> JsResult<bool> {
        let Some(obj_ref) = val.as_object_ref() else {
            return Ok(false);
        };
        let matcher = self.get_property_sym(val, SYM_WK_MATCH)?;
        if !matcher.is_undefined() {
            return Ok(self.to_boolean(matcher));
        }
        Ok(matches!(
            self.heap.get_object(obj_ref).kind,
            ObjectKind::RegExp(_)
        ))
    }

    // -----------------------------------------------------------------------
    // ES6 Promise & Microtask Job Queue (ECMA-262 25.4)
    // -----------------------------------------------------------------------

    pub fn alloc_promise(&mut self, proto: GcRef) -> GcRef {
        self.maybe_gc_with_extra(&[], &[GcRoot::Object(proto)]);
        let mut obj = JsObject::new_ordinary(Some(proto));
        obj.kind = ObjectKind::Promise(Box::new(PromiseData {
            state: PromiseState::Pending,
            result: JsValue::UNDEFINED,
            fulfill_reactions: Vec::new(),
            reject_reactions: Vec::new(),
            handled: false,
        }));
        self.heap.alloc_object(obj)
    }

    pub fn alloc_bool_cell(&mut self, initial: bool) -> GcRef {
        let mut obj = JsObject::new_ordinary(None);
        obj.kind = ObjectKind::BoolCell(initial);
        self.heap.alloc_object(obj)
    }

    pub fn alloc_promise_all_counter(&mut self, initial: usize) -> GcRef {
        let mut obj = JsObject::new_ordinary(None);
        obj.kind = ObjectKind::PromiseAllCounter(initial);
        self.heap.alloc_object(obj)
    }

    pub fn alloc_promise_value_thunk(&mut self, value: JsValue, is_throw: bool) -> GcRef {
        self.maybe_gc_with_extra(&[value], &[]);
        self.heap.alloc_object(JsObject::new_function(
            Some(self.intrinsics.function_proto),
            JsFunction::PromiseValueThunk { value, is_throw },
        ))
    }

    pub fn alloc_promise_finally_thunk(
        &mut self,
        on_finally: JsValue,
        ctor: JsValue,
        is_throw: bool,
    ) -> GcRef {
        self.maybe_gc_with_extra(&[on_finally, ctor], &[]);
        self.heap.alloc_object(JsObject::new_function(
            Some(self.intrinsics.function_proto),
            JsFunction::PromiseFinallyThunk(Box::new(PromiseFinallyThunkData {
                on_finally,
                ctor,
                is_throw,
            })),
        ))
    }

    /// ECMA-262 `CreateResolvingFunctions(promise)`.
    pub fn create_resolving_functions(&mut self, promise: GcRef) -> (JsValue, JsValue) {
        let cell = self.alloc_bool_cell(false);
        let resolve_ref = self.heap.alloc_object(JsObject::new_function(
            Some(self.intrinsics.function_proto),
            JsFunction::PromiseResolve {
                promise,
                cell,
                is_reject: false,
            },
        ));
        self.define_own_data_property(
            resolve_ref,
            SYM_LENGTH,
            JsValue::from_number(1.0),
            PropertyAttrs::new(false, false, true),
        );
        let reject_ref = self.heap.alloc_object(JsObject::new_function(
            Some(self.intrinsics.function_proto),
            JsFunction::PromiseResolve {
                promise,
                cell,
                is_reject: true,
            },
        ));
        self.define_own_data_property(
            reject_ref,
            SYM_LENGTH,
            JsValue::from_number(1.0),
            PropertyAttrs::new(false, false, true),
        );
        (
            JsValue::from_object(resolve_ref),
            JsValue::from_object(reject_ref),
        )
    }

    /// ECMA-262 `FulfillPromise(promise, value)`.
    pub fn fulfill_promise(&mut self, promise: GcRef, value: JsValue) {
        let reactions = match &mut self.heap.get_object_mut(promise).kind {
            ObjectKind::Promise(p) if p.state == PromiseState::Pending => {
                p.state = PromiseState::Fulfilled;
                p.result = value;
                p.reject_reactions.clear();
                std::mem::take(&mut p.fulfill_reactions)
            }
            _ => return,
        };
        for reaction in reactions {
            self.microtasks.push_back(Microtask::Reaction {
                reaction,
                argument: value,
            });
        }
    }

    /// ECMA-262 `RejectPromise(promise, reason)`.
    pub fn reject_promise(&mut self, promise: GcRef, reason: JsValue) {
        let (reactions, was_handled) = match &mut self.heap.get_object_mut(promise).kind {
            ObjectKind::Promise(p) if p.state == PromiseState::Pending => {
                p.state = PromiseState::Rejected;
                p.result = reason;
                p.fulfill_reactions.clear();
                let rxs = std::mem::take(&mut p.reject_reactions);
                if !rxs.is_empty() {
                    p.handled = true;
                }
                (rxs, p.handled)
            }
            _ => return,
        };
        if !was_handled
            && let Some(node) = self.node.as_mut()
            && !node.exited
        {
            node.unhandled_rejections.push_back(promise);
        }
        for reaction in reactions {
            self.microtasks.push_back(Microtask::Reaction {
                reaction,
                argument: reason,
            });
        }
    }

    /// ECMA-262 Promise Resolution Procedure (self-check + thenable assimilation).
    pub fn resolve_promise(&mut self, promise: GcRef, resolution: JsValue) {
        if resolution.as_object_ref() == Some(promise) {
            let err = self.alloc_error(
                self.intrinsics.type_error_proto,
                "TypeError",
                "Chaining cycle detected for promise",
            );
            self.reject_promise(promise, err);
            return;
        }
        if !resolution.is_object() {
            self.fulfill_promise(promise, resolution);
            return;
        }
        let saved_sp = self.shadow.sp();
        let saved_exc = self.pending_exception;
        if self.shadow.push(JsValue::from_object(promise)).is_none()
            || self.shadow.push(resolution).is_none()
            || self.shadow.push(saved_exc).is_none()
        {
            self.shadow.pop_to(saved_sp);
            let err = self.alloc_error(
                self.intrinsics.range_error_proto,
                "RangeError",
                "Maximum call stack size exceeded",
            );
            self.reject_promise(promise, err);
            return;
        }
        self.pending_exception = JsValue::UNDEFINED;
        let then_res = self.get_property_sym(resolution, SYM_THEN);
        match then_res {
            Err(JsThrow) => {
                if self.is_exiting() {
                    self.pending_exception = JsValue::UNDEFINED;
                    self.shadow.pop_to(saved_sp);
                    return;
                }
                let err = self.pending_exception;
                self.pending_exception = saved_exc;
                self.shadow.pop_to(saved_sp);
                self.reject_promise(promise, err);
            }
            Ok(then_val) => {
                self.pending_exception = saved_exc;
                self.shadow.pop_to(saved_sp);
                if !self.is_callable(then_val) {
                    self.fulfill_promise(promise, resolution);
                } else {
                    self.microtasks.push_back(Microtask::ThenableJob {
                        promise,
                        thenable: resolution,
                        then_fn: then_val,
                    });
                }
            }
        }
    }

    /// ECMA-262 `SpeciesConstructor(O, defaultConstructor)`.
    pub fn species_constructor(&mut self, obj: JsValue, default_ctor: GcRef) -> JsResult<JsValue> {
        let ctor = self.get_property_sym(obj, SYM_CONSTRUCTOR)?;
        if ctor.is_undefined() {
            return Ok(JsValue::from_object(default_ctor));
        }
        if !ctor.is_object() {
            self.throw_type_error("Constructor is not an object");
            return Err(JsThrow);
        }
        let saved_sp = self.shadow.sp();
        if self.shadow.push(ctor).is_none() {
            self.throw_range_error("Maximum call stack size exceeded");
            return Err(JsThrow);
        }
        let species = self.get_property_sym(ctor, SYM_WK_SPECIES);
        self.shadow.pop_to(saved_sp);
        let species = species?;
        if species.is_nullish() {
            return Ok(JsValue::from_object(default_ctor));
        }
        if !self.is_callable(species) {
            self.throw_type_error("Symbol.species is not a constructor");
            return Err(JsThrow);
        }
        Ok(species)
    }

    /// ECMA-262 `NewPromiseCapability(C)` returning `(promise, resolve, reject)`.
    pub fn new_promise_capability(
        &mut self,
        ctor: JsValue,
    ) -> JsResult<(JsValue, JsValue, JsValue)> {
        if !self.is_callable(ctor) {
            self.throw_type_error("Promise constructor is not callable");
            return Err(JsThrow);
        }
        // Fast path for the built-in `Promise` constructor.
        if ctor.as_object_ref() == Some(self.intrinsics.promise_ctor) {
            let p = self.alloc_promise(self.intrinsics.promise_proto);
            let (resolve, reject) = self.create_resolving_functions(p);
            return Ok((JsValue::from_object(p), resolve, reject));
        }
        let saved_sp = self.shadow.sp();
        if self.shadow.push(ctor).is_none() {
            self.throw_range_error("Maximum call stack size exceeded");
            return Err(JsThrow);
        }
        let cap_arr = self.alloc_array(vec![JsValue::UNDEFINED, JsValue::UNDEFINED]);
        let cap_ref = cap_arr.as_object_ref().unwrap();
        if self.shadow.push(cap_arr).is_none() {
            self.shadow.pop_to(saved_sp);
            self.throw_range_error("Maximum call stack size exceeded");
            return Err(JsThrow);
        }
        let exec_fn = self.heap.alloc_object(JsObject::new_function(
            Some(self.intrinsics.function_proto),
            JsFunction::PromiseCapabilityExecutor { cap_arr: cap_ref },
        ));
        let exec_val = JsValue::from_object(exec_fn);
        if self.shadow.push(exec_val).is_none() {
            self.shadow.pop_to(saved_sp);
            self.throw_range_error("Maximum call stack size exceeded");
            return Err(JsThrow);
        }
        let promise = match self.construct_value(ctor, &[exec_val]) {
            Ok(p) => p,
            Err(JsThrow) => {
                self.shadow.pop_to(saved_sp);
                return Err(JsThrow);
            }
        };
        let (resolve, reject) = match &self.heap.get_object(cap_ref).kind {
            ObjectKind::Array(e) => (e[0], e[1]),
            _ => (JsValue::UNDEFINED, JsValue::UNDEFINED),
        };
        self.shadow.pop_to(saved_sp);
        if !self.is_callable(resolve) || !self.is_callable(reject) {
            self.throw_type_error("Promise resolve or reject function is not callable");
            return Err(JsThrow);
        }
        Ok((promise, resolve, reject))
    }

    /// ECMA-262 `PromiseResolve(C, x)`.
    pub fn promise_resolve_ctor(&mut self, ctor: JsValue, x: JsValue) -> JsResult<JsValue> {
        if !ctor.is_object() {
            self.throw_type_error("Promise.resolve called on non-object");
            return Err(JsThrow);
        }
        let saved_sp = self.shadow.sp();
        if self.shadow.push(ctor).is_none() || self.shadow.push(x).is_none() {
            self.shadow.pop_to(saved_sp);
            self.throw_range_error("Maximum call stack size exceeded");
            return Err(JsThrow);
        }
        if let Some(x_ref) = x.as_object_ref()
            && matches!(self.heap.get_object(x_ref).kind, ObjectKind::Promise(_))
        {
            let x_ctor = match self.get_property_sym(x, SYM_CONSTRUCTOR) {
                Ok(c) => c,
                Err(JsThrow) => {
                    self.shadow.pop_to(saved_sp);
                    return Err(JsThrow);
                }
            };
            if self.same_value(x_ctor, ctor) {
                self.shadow.pop_to(saved_sp);
                return Ok(x);
            }
        }
        let (promise, resolve, _reject) = match self.new_promise_capability(ctor) {
            Ok(cap) => cap,
            Err(JsThrow) => {
                self.shadow.pop_to(saved_sp);
                return Err(JsThrow);
            }
        };
        if self.shadow.push(promise).is_none() || self.shadow.push(resolve).is_none() {
            self.shadow.pop_to(saved_sp);
            self.throw_range_error("Maximum call stack size exceeded");
            return Err(JsThrow);
        }
        let res = self.call_value(resolve, JsValue::UNDEFINED, &[x]);
        self.shadow.pop_to(saved_sp);
        res?;
        Ok(promise)
    }

    /// ECMA-262 `PerformPromiseThen(promise, onFulfilled, onRejected, resultCapability)`.
    pub fn perform_promise_then(
        &mut self,
        promise_ref: GcRef,
        on_fulfilled: JsValue,
        on_rejected: JsValue,
        resolve: JsValue,
        reject: JsValue,
    ) {
        let on_ful = if self.is_callable(on_fulfilled) {
            on_fulfilled
        } else {
            JsValue::UNDEFINED
        };
        let on_rej = if self.is_callable(on_rejected) {
            on_rejected
        } else {
            JsValue::UNDEFINED
        };
        let ful_rx = PromiseReaction {
            resolve,
            reject,
            handler: on_ful,
            is_fulfill: true,
        };
        let rej_rx = PromiseReaction {
            resolve,
            reject,
            handler: on_rej,
            is_fulfill: false,
        };
        let (state, result) = match &mut self.heap.get_object_mut(promise_ref).kind {
            ObjectKind::Promise(p) => match p.state {
                PromiseState::Pending => {
                    p.fulfill_reactions.push(ful_rx);
                    p.reject_reactions.push(rej_rx);
                    p.handled = true;
                    return;
                }
                st => {
                    p.handled = true;
                    (st, p.result)
                }
            },
            _ => return,
        };
        if state == PromiseState::Rejected
            && let Some(node) = self.node.as_mut()
        {
            node.unhandled_rejections.retain(|&r| r != promise_ref);
        }
        let reaction = if state == PromiseState::Fulfilled {
            ful_rx
        } else {
            rej_rx
        };
        self.microtasks.push_back(Microtask::Reaction {
            reaction,
            argument: result,
        });
    }

    /// Drains all queued ECMAScript Promise microtask jobs in FIFO order, bounded
    /// by `MAX_MICROTASKS_PER_TURN` to prevent infinite Promise self-requeue or
    /// looping checkpoint DoS without adding recursive stack frames.
    pub fn drain_microtasks(&mut self) {
        let mut executed = 0usize;
        loop {
            while let Some(job) = self.microtasks.pop_front() {
                if self.is_exiting() {
                    self.microtasks.clear();
                    return;
                }
                if executed >= MAX_MICROTASKS_PER_TURN {
                    self.microtasks.clear();
                    break;
                }
                executed += 1;
                let saved_sp = self.shadow.sp();
                let saved_exc = self.pending_exception;
                if self.shadow.push(saved_exc).is_none() {
                    self.shadow.pop_to(saved_sp);
                    break;
                }
                self.pending_exception = JsValue::UNDEFINED;
                match job {
                    Microtask::ThenableJob {
                        promise,
                        thenable,
                        then_fn,
                    } => {
                        if self.shadow.push(JsValue::from_object(promise)).is_none()
                            || self.shadow.push(thenable).is_none()
                            || self.shadow.push(then_fn).is_none()
                        {
                            self.shadow.pop_to(saved_sp);
                            self.pending_exception = saved_exc;
                            break;
                        }
                        let (res_fn, rej_fn) = self.create_resolving_functions(promise);
                        if self.shadow.push(res_fn).is_none() || self.shadow.push(rej_fn).is_none()
                        {
                            self.shadow.pop_to(saved_sp);
                            self.pending_exception = saved_exc;
                            break;
                        }
                        if self
                            .call_value(then_fn, thenable, &[res_fn, rej_fn])
                            .is_err()
                        {
                            if self.is_exiting() {
                                self.shadow.pop_to(saved_sp);
                                self.pending_exception = JsValue::UNDEFINED;
                                return;
                            }
                            let err = self.pending_exception;
                            self.pending_exception = JsValue::UNDEFINED;
                            let _ = self.call_value(rej_fn, JsValue::UNDEFINED, &[err]);
                        }
                    }
                    Microtask::Reaction { reaction, argument } => {
                        let root_ok = self.shadow.push(argument).is_some()
                            && self.shadow.push(reaction.handler).is_some()
                            && self.shadow.push(reaction.resolve).is_some()
                            && self.shadow.push(reaction.reject).is_some();
                        if !root_ok {
                            self.shadow.pop_to(saved_sp);
                            self.pending_exception = saved_exc;
                            break;
                        }
                        let (is_reject_out, out_val) = if reaction.handler.is_undefined() {
                            (!reaction.is_fulfill, argument)
                        } else {
                            match self.call_value(reaction.handler, JsValue::UNDEFINED, &[argument])
                            {
                                Ok(v) => (false, v),
                                Err(JsThrow) => {
                                    if self.is_exiting() {
                                        self.shadow.pop_to(saved_sp);
                                        self.pending_exception = JsValue::UNDEFINED;
                                        return;
                                    }
                                    let err = self.pending_exception;
                                    self.pending_exception = JsValue::UNDEFINED;
                                    (true, err)
                                }
                            }
                        };
                        if is_reject_out {
                            if !reaction.reject.is_undefined() {
                                let _ = self.call_value(
                                    reaction.reject,
                                    JsValue::UNDEFINED,
                                    &[out_val],
                                );
                            }
                        } else if !reaction.resolve.is_undefined() {
                            let _ =
                                self.call_value(reaction.resolve, JsValue::UNDEFINED, &[out_val]);
                        }
                    }
                    Microtask::Callback(cb) => {
                        if self.shadow.push(cb).is_none() {
                            self.shadow.pop_to(saved_sp);
                            self.pending_exception = saved_exc;
                            break;
                        }
                        if self.call_value(cb, JsValue::UNDEFINED, &[]).is_err() {
                            if self.is_exiting() {
                                self.shadow.pop_to(saved_sp);
                                self.pending_exception = JsValue::UNDEFINED;
                                return;
                            }
                            let exc = self.pending_exception;
                            self.pending_exception = JsValue::UNDEFINED;
                            if let Some(node) = self.node.as_mut()
                                && node.uncaught_error.is_none()
                            {
                                node.uncaught_error = Some(exc);
                            }
                        }
                        self.pending_exception = JsValue::UNDEFINED;
                    }
                    Microtask::FinalizationCleanup(fr_ref) => {
                        if self.shadow.push(JsValue::from_object(fr_ref)).is_none() {
                            self.shadow.pop_to(saved_sp);
                            self.pending_exception = saved_exc;
                            break;
                        }
                        loop {
                            let next_item = if let ObjectKind::FinalizationRegistry(fr) =
                                &mut self.heap.get_object_mut(fr_ref).kind
                            {
                                if let Some(pos) = fr.cells.iter().position(|c| c.target.is_none())
                                {
                                    let cell = fr.cells.remove(pos);
                                    Some((fr.cleanup_callback, cell.held_value))
                                } else {
                                    None
                                }
                            } else {
                                None
                            };
                            let Some((cb, held_val)) = next_item else {
                                break;
                            };
                            let cell_sp = self.shadow.sp();
                            if self.shadow.push(cb).is_none()
                                || self.shadow.push(held_val).is_none()
                            {
                                self.shadow.pop_to(cell_sp);
                                break;
                            }
                            let res = self.call_value(cb, JsValue::UNDEFINED, &[held_val]);
                            self.shadow.pop_to(cell_sp);
                            if res.is_err() {
                                let exc = self.pending_exception;
                                self.pending_exception = JsValue::UNDEFINED;
                                let exc_sp = self.shadow.sp();
                                let msg = if self.shadow.push(exc).is_some() {
                                    self.to_string_rust(exc).unwrap_or_else(|_| {
                                        "Uncaught FinalizationRegistry error".to_owned()
                                    })
                                } else {
                                    "Uncaught FinalizationRegistry error".to_owned()
                                };
                                self.shadow.pop_to(exc_sp);
                                self.pending_exception = JsValue::UNDEFINED;
                                crate::host::host_log(&format!(
                                    "Uncaught in FinalizationRegistry: {msg}"
                                ));
                                let has_more = matches!(
                                    &self.heap.get_object(fr_ref).kind,
                                    ObjectKind::FinalizationRegistry(fr)
                                        if fr.cells.iter().any(|c| c.target.is_none())
                                );
                                if has_more {
                                    self.microtasks
                                        .push_back(Microtask::FinalizationCleanup(fr_ref));
                                }
                                break;
                            }
                        }
                    }
                }
                self.shadow.pop_to(saved_sp);
                self.pending_exception = saved_exc;
                if self.is_exiting() {
                    self.microtasks.clear();
                    return;
                }
            }
            if self
                .node
                .as_ref()
                .is_some_and(|n| !n.exited && !n.next_tick_queue.is_empty())
            {
                let saved_exc = self.pending_exception;
                let saved_sp = self.shadow.sp();
                let pushed = self.shadow.push(saved_exc).is_some();
                self.pending_exception = JsValue::UNDEFINED;
                if crate::node::drain_next_ticks(self).is_err() {
                    if !self.is_exiting() {
                        let exc = self.pending_exception;
                        self.pending_exception = JsValue::UNDEFINED;
                        if let Some(node) = self.node.as_mut()
                            && node.uncaught_error.is_none()
                        {
                            node.uncaught_error = Some(exc);
                        }
                    } else {
                        self.pending_exception = JsValue::UNDEFINED;
                    }
                    if pushed {
                        self.shadow.pop_to(saved_sp);
                    }
                    self.pending_exception = saved_exc;
                    break;
                }
                if pushed {
                    self.shadow.pop_to(saved_sp);
                }
                self.pending_exception = saved_exc;
                if self.is_exiting() {
                    return;
                }
                if !self.microtasks.is_empty() && executed < MAX_MICROTASKS_PER_TURN {
                    continue;
                }
            }
            if executed >= MAX_MICROTASKS_PER_TURN
                || self.host_hooks.on_checkpoint.is_none()
                || self.in_checkpoint
            {
                break;
            }
            executed += 1;
            let saved_sp = self.shadow.sp();
            let saved_exc = self.pending_exception;
            if self.shadow.push(saved_exc).is_none() {
                self.shadow.pop_to(saved_sp);
                break;
            }
            self.pending_exception = JsValue::UNDEFINED;
            if self.run_checkpoint().is_err() {
                let exc = self.pending_exception;
                self.pending_exception = JsValue::UNDEFINED;
                let exc_sp = self.shadow.sp();
                let msg = if self.shadow.push(exc).is_some() {
                    self.to_string_rust(exc)
                        .unwrap_or_else(|_| "Uncaught host checkpoint error".to_owned())
                } else {
                    "Uncaught host checkpoint error".to_owned()
                };
                self.shadow.pop_to(exc_sp);
                self.pending_exception = JsValue::UNDEFINED;
                crate::host::host_log(&format!("Uncaught in host checkpoint: {msg}"));
            }
            self.pending_exception = saved_exc;
            self.shadow.pop_to(saved_sp);
            if self.microtasks.is_empty() {
                break;
            }
        }
        // ECMA-262 ClearKeptObjects at end of execution turn / job drain.
        self.kept_objects.clear();
    }

    #[inline]
    pub fn add_to_kept_objects(&mut self, key: WeakKey) {
        if !self.kept_objects.contains(&key) {
            self.kept_objects.push(key);
        }
    }

    /// Runs the guest event loop until all queued microtasks and active
    /// `setTimeout`/`setInterval` timers have completed, parking via kernel
    /// `OP_TIMEOUT` (`io_uring` `IORING_OP_TIMEOUT`) between timer expirations.
    pub fn run_event_loop(&mut self) -> JsResult<()> {
        if self.node.is_some() {
            return crate::node::drive_node_event_loop(self);
        }
        const MAX_TIMER_TICKS: usize = 100_000;
        self.drain_microtasks();
        let mut ticks = 0usize;
        while !self.timers.is_empty() && ticks < MAX_TIMER_TICKS {
            ticks += 1;
            // Pick earliest due timer (FIFO tie-break by timer `id`).
            let mut best_idx = 0usize;
            for i in 1..self.timers.len() {
                let a = &self.timers[i];
                let b = &self.timers[best_idx];
                if a.due_ms < b.due_ms || (a.due_ms == b.due_ms && a.id < b.id) {
                    best_idx = i;
                }
            }
            let due_ms = self.timers[best_idx].due_ms;
            let mut now = crate::host::host_clock_now_ms();
            if due_ms > now {
                let wait_ms = (due_ms - now) as u64;
                let _ = crate::host::host_timeout_ns(wait_ms.saturating_mul(1_000_000));
                now = crate::host::host_clock_now_ms().max(due_ms);
            }
            let entry = self.timers.remove(best_idx);
            self.async_waiters.retain(|w| w.timer_id != Some(entry.id));
            // Reschedule interval BEFORE invoking callback so `clearInterval(id)`
            // inside the callback cancels future firings cleanly.
            if let Some(iv) = entry.interval_ms {
                self.timers.push(TimerEntry {
                    id: entry.id,
                    callback: entry.callback,
                    args: entry.args.clone(),
                    due_ms: now.saturating_add(iv),
                    interval_ms: Some(iv),
                    refed: entry.refed,
                });
            }
            let saved_sp = self.shadow.sp();
            let saved_exc = self.pending_exception;
            let mut root_ok =
                self.shadow.push(saved_exc).is_some() && self.shadow.push(entry.callback).is_some();
            if root_ok {
                for &a in &entry.args {
                    if self.shadow.push(a).is_none() {
                        root_ok = false;
                        break;
                    }
                }
            }
            let mut cb_res: JsResult<()> = Ok(());
            if root_ok {
                self.pending_exception = JsValue::UNDEFINED;
                if self.is_callable(entry.callback) {
                    let global_this = JsValue::from_object(self.global_obj);
                    if self
                        .call_value(entry.callback, global_this, &entry.args)
                        .is_err()
                    {
                        cb_res = Err(JsThrow);
                    }
                } else if let Some(eval_fn) = self.eval_compiler {
                    match self.to_string_rust(entry.callback) {
                        Ok(src) => {
                            if eval_fn(self, &src, false).is_err() {
                                cb_res = Err(JsThrow);
                            }
                        }
                        Err(JsThrow) => cb_res = Err(JsThrow),
                    }
                }
            }
            self.shadow.pop_to(saved_sp);
            if cb_res.is_err() {
                // Propagate uncaught timer callback exception to host/CLI.
                self.timers.clear();
                return Err(JsThrow);
            }
            self.pending_exception = saved_exc;
            self.drain_microtasks();
        }
        Ok(())
    }
}

/// Formats a signed 64-bit integer into a stack buffer with zero heap allocation.
fn fmt_i64_stack(n: i64, buf: &mut [u8; 24]) -> &str {
    let neg = n < 0;
    let mut u = n.unsigned_abs();
    let mut i = buf.len();
    loop {
        i -= 1;
        buf[i] = b'0' + (u % 10) as u8;
        u /= 10;
        if u == 0 {
            break;
        }
    }
    if neg {
        i -= 1;
        buf[i] = b'-';
    }
    // SAFETY: `buf[i..]` contains only ASCII '-' and '0'..'9'.
    unsafe { std::str::from_utf8_unchecked(&buf[i..]) }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::json;

    #[test]
    fn js_value_64bit_nan_boxing_and_ieee754_semantics() {
        assert_eq!(std::mem::size_of::<JsValue>(), 8);
        assert_eq!(std::mem::align_of::<JsValue>(), 8);

        let rt = Runtime::new();
        let pos_zero = JsValue::from_number(0.0);
        let neg_zero = JsValue::from_number(-0.0);
        let nan = JsValue::from_number(f64::NAN);

        assert!(rt.strict_eq(pos_zero, neg_zero));
        assert!(!rt.same_value(pos_zero, neg_zero));
        assert!(rt.same_value_zero(pos_zero, neg_zero));
        assert!(!rt.strict_eq(nan, nan));
        assert!(rt.same_value(nan, nan));
        assert!(rt.same_value_zero(nan, nan));
    }

    #[test]
    fn tracing_gc_collects_cycles_and_preserves_shadow_stack_roots() {
        let mut rt = Runtime::new();
        rt.gc_collect();
        let baseline = rt.heap.live_count();

        // Build an unreachable cycle: a.next = b; b.next = a; plus closure env cycle.
        let sym_next = rt.interner.intern("next");
        let a = rt.alloc_ordinary_object();
        let b = rt.alloc_ordinary_object();
        rt.set_property_sym(a, sym_next, b, true).unwrap();
        rt.set_property_sym(b, sym_next, a, true).unwrap();

        let env_ref = rt.alloc_env(None, 2);
        let fn_ref = rt.alloc_compiled_fn(
            0,
            99,
            1,
            Some(env_ref),
            false,
            true,
            true,
            false,
            false,
            "cyclic",
        );
        rt.heap.get_env_mut(env_ref).slots[0] = JsValue::from_object(fn_ref);

        // Build a rooted object chain on the shadow stack that MUST survive GC.
        let saved_sp = rt.shadow.sp();
        let rooted = rt.alloc_ordinary_object();
        let payload = rt.alloc_string("alive".to_owned());
        rt.set_property_sym(rooted, sym_next, payload, true)
            .unwrap();
        rt.shadow.push(rooted).unwrap();

        assert!(rt.heap.live_count() > baseline + 4);
        let freed = rt.gc_collect();
        assert!(
            freed >= 4,
            "unreachable cycle must be reclaimed, freed={freed}"
        );
        assert!(!rt.heap.is_object_live(a.as_object_ref().unwrap()));
        assert!(!rt.heap.is_object_live(b.as_object_ref().unwrap()));
        assert!(!rt.heap.is_env_live(env_ref));
        assert!(!rt.heap.is_object_live(fn_ref));

        // Rooted object and its string property survived intact.
        assert!(rt.heap.is_object_live(rooted.as_object_ref().unwrap()));
        let got = rt.get_property_sym(rooted, sym_next).unwrap();
        assert_eq!(rt.to_string_rust(got).unwrap(), "alive");

        // Pop root -> next GC reclaims `rooted` + `"alive"` back to baseline!
        rt.shadow.pop_to(saved_sp);
        let freed2 = rt.gc_collect();
        assert_eq!(freed2, 2);
        assert_eq!(rt.heap.live_count(), baseline);
    }

    #[test]
    fn boxed_accessor_slots_trace_and_collect_cycles() {
        let mut rt = Runtime::new();
        rt.gc_collect();
        let baseline = rt.heap.live_count();

        let sym_prop = rt.interner.intern("prop");
        let saved_sp = rt.shadow.sp();

        // Rooted object with a boxed accessor whose getter/setter closures close over a string.
        let host = rt.alloc_ordinary_object();
        let host_ref = host.as_object_ref().unwrap();
        let env_ref = rt.alloc_env(None, 1);
        let secret = rt.alloc_string("kept-via-accessor".to_owned());
        rt.heap.get_env_mut(env_ref).slots[0] = secret;
        let getter_ref = rt.alloc_compiled_fn(
            0,
            10,
            0,
            Some(env_ref),
            false,
            false,
            true,
            false,
            false,
            "get",
        );
        let setter_ref = rt.alloc_compiled_fn(
            0,
            11,
            1,
            Some(env_ref),
            false,
            false,
            true,
            false,
            false,
            "set",
        );
        rt.define_own_accessor_property(
            host_ref,
            sym_prop,
            JsValue::from_object(getter_ref),
            JsValue::from_object(setter_ref),
            PropertyAttrs::new(false, true, true),
        );
        rt.shadow.push(host).unwrap();

        // Unreachable object with an accessor whose getter closes back over the object (cycle).
        let dead = rt.alloc_ordinary_object();
        let dead_ref = dead.as_object_ref().unwrap();
        let dead_env = rt.alloc_env(None, 1);
        rt.heap.get_env_mut(dead_env).slots[0] = dead;
        let dead_get = rt.alloc_compiled_fn(
            0,
            12,
            0,
            Some(dead_env),
            false,
            false,
            true,
            false,
            false,
            "dead",
        );
        rt.define_own_accessor_property(
            dead_ref,
            sym_prop,
            JsValue::from_object(dead_get),
            JsValue::UNDEFINED,
            PropertyAttrs::new(false, true, true),
        );

        let acc_ref = rt.heap.get_object(host_ref).slots[0]
            .as_accessor_ref()
            .expect("accessor slot holds HeapObj::Accessor ref");
        let dead_acc_ref = rt.heap.get_object(dead_ref).slots[0]
            .as_accessor_ref()
            .expect("dead accessor slot holds HeapObj::Accessor ref");

        // GC must keep host, its accessor, getter, setter, env, and captured string alive,
        // while reclaiming the dead accessor cycle (object + accessor + getter + name + env).
        let freed = rt.gc_collect();
        assert_eq!(freed, 5);
        assert!(rt.heap.is_object_live(host_ref));
        assert!(rt.heap.is_accessor_live(acc_ref));
        assert!(rt.heap.is_object_live(getter_ref));
        assert!(rt.heap.is_object_live(setter_ref));
        assert!(rt.heap.is_env_live(env_ref));
        assert!(rt.heap.is_string_live(secret.as_string_ref().unwrap()));
        assert!(!rt.heap.is_object_live(dead_ref));
        assert!(!rt.heap.is_accessor_live(dead_acc_ref));
        assert!(!rt.heap.is_object_live(dead_get));
        assert!(!rt.heap.is_env_live(dead_env));

        // Redefining an existing accessor with matching attributes must update in place
        // without leaking new accessor arena entries or shapes.
        let live_before = rt.heap.live_count();
        let shape_before = rt.heap.get_object(host_ref).shape;
        for _ in 0..16 {
            rt.define_own_accessor_property(
                host_ref,
                sym_prop,
                JsValue::from_object(getter_ref),
                JsValue::from_object(setter_ref),
                PropertyAttrs::new(false, true, true),
            );
        }
        assert_eq!(rt.heap.live_count(), live_before);
        assert_eq!(rt.heap.get_object(host_ref).shape, shape_before);
        assert_eq!(
            rt.heap.get_object(host_ref).slots[0].as_accessor_ref(),
            Some(acc_ref)
        );

        // Unroot host -> all live objects (host + accessor + getter + setter + 2 names + env + secret) collected.
        rt.shadow.pop_to(saved_sp);
        let freed2 = rt.gc_collect();
        assert_eq!(freed2, 8);
        assert_eq!(rt.heap.live_count(), baseline);
    }

    #[test]
    fn shapes_prototypes_descriptors_accessors_and_freeze() {
        let mut rt = Runtime::new();
        let sym_x = rt.interner.intern("x");
        let sym_y = rt.interner.intern("y");

        // Two objects constructed with the same property sequence share the exact same ShapeId.
        let o1 = rt.alloc_ordinary_object();
        let o2 = rt.alloc_ordinary_object();
        rt.set_property_sym(o1, sym_x, JsValue::from_i32(1), true)
            .unwrap();
        rt.set_property_sym(o1, sym_y, JsValue::from_i32(2), true)
            .unwrap();
        rt.set_property_sym(o2, sym_x, JsValue::from_i32(10), true)
            .unwrap();
        rt.set_property_sym(o2, sym_y, JsValue::from_i32(20), true)
            .unwrap();
        assert_eq!(
            rt.heap.get_object(o1.as_object_ref().unwrap()).shape,
            rt.heap.get_object(o2.as_object_ref().unwrap()).shape
        );

        // Prototype inheritance & shadowing.
        let child = JsValue::from_object(rt.alloc_object_with_proto(o1.as_object_ref()));
        assert_eq!(
            rt.get_property_sym(child, sym_x).unwrap().as_number(),
            Some(1.0)
        );
        rt.set_property_sym(child, sym_x, JsValue::from_i32(99), true)
            .unwrap();
        assert_eq!(
            rt.get_property_sym(child, sym_x).unwrap().as_number(),
            Some(99.0)
        );
        assert_eq!(
            rt.get_property_sym(o1, sym_x).unwrap().as_number(),
            Some(1.0)
        );

        // Non-writable property rejects writes in strict mode.
        let sym_ro = rt.interner.intern("ro");
        rt.define_own_data_property(
            o1.as_object_ref().unwrap(),
            sym_ro,
            JsValue::from_i32(7),
            PropertyAttrs::new(false, true, false),
        );
        assert!(
            rt.set_property_sym(o1, sym_ro, JsValue::from_i32(8), true)
                .is_err()
        );
        assert_eq!(
            rt.get_property_sym(o1, sym_ro).unwrap().as_number(),
            Some(7.0)
        );
        assert!(rt.delete_property_sym(o1, sym_ro, true).is_err());

        // Error subclass instanceof chain: TypeError -> Error -> Object.
        let te_sym = rt.interner.intern("TypeError");
        let err_sym = rt.interner.intern("Error");
        let te_ctor = rt.get_global_binding(te_sym).unwrap();
        let err_ctor = rt.get_global_binding(err_sym).unwrap();
        let msg = rt.alloc_string("bad".to_owned());
        let te = rt.construct_value(te_ctor, &[msg]).unwrap();
        assert!(rt.instanceof_op(te, te_ctor).unwrap());
        assert!(rt.instanceof_op(te, err_ctor).unwrap());
        assert_eq!(rt.to_string_rust(te).unwrap(), "TypeError: bad");
    }

    #[test]
    fn json_parse_stringify_and_cycle_rejection() {
        let mut rt = Runtime::new();
        let parsed = json::parse(
            &mut rt,
            r#"{"a":1,"b":[true,null,"hi\n\u0041\uD83D\uDE00"],"c":-3.5e1}"#,
        )
        .unwrap();
        let out = json::stringify(&mut rt, parsed).unwrap().unwrap();
        assert_eq!(out, r#"{"a":1,"b":[true,null,"hi\nA😀"],"c":-35}"#);

        // Negative zero, >15-digit integer precision, escapes, omitted undefineds,
        // and canonical array-index key ordering on ordinary objects.
        let neg_zero = json::parse(&mut rt, "-0").unwrap();
        let nz = neg_zero.as_number().unwrap();
        assert!(nz == 0.0 && nz.is_sign_negative());
        assert_eq!(json::stringify(&mut rt, neg_zero).unwrap().unwrap(), "0");

        let big_int = json::parse(&mut rt, "9007199254740991").unwrap();
        assert_eq!(big_int.as_number(), Some(9_007_199_254_740_991.0));

        let ordered = json::parse(&mut rt, r#"{"b":"x\"y\\z","10":10,"2":2,"0":0}"#).unwrap();
        let sym_skip1 = rt.interner.intern("skip1");
        let sym_skip2 = rt.interner.intern("skip2");
        rt.set_property_sym(ordered, sym_skip1, JsValue::UNDEFINED, true)
            .unwrap();
        rt.set_property_sym(ordered, sym_skip2, JsValue::UNDEFINED, true)
            .unwrap();
        assert_eq!(
            json::stringify(&mut rt, ordered).unwrap().unwrap(),
            r#"{"0":0,"2":2,"10":10,"b":"x\"y\\z"}"#
        );

        // Cycle throws TypeError.
        let cyc = rt.alloc_ordinary_object();
        let sym_self = rt.interner.intern("self");
        rt.set_property_sym(cyc, sym_self, cyc, true).unwrap();
        assert!(json::stringify(&mut rt, cyc).is_err());
        let exc = rt.take_exception();
        assert!(rt.format_display(exc).contains("TypeError"));
    }

    #[test]
    fn ephemeron_weakmap_collects_key_value_cycles_and_preserves_chains() {
        let mut rt = Runtime::new();
        let wm_sym = rt.interner.intern("WeakMap");
        let wm_ctor = rt.get_global_binding(wm_sym).unwrap();
        let wm = rt.construct_value(wm_ctor, &[]).unwrap();
        let wm_ref = wm.as_object_ref().unwrap();
        let ws_sym = rt.interner.intern("WeakSet");
        let ws_ctor = rt.get_global_binding(ws_sym).unwrap();
        let ws = rt.construct_value(ws_ctor, &[]).unwrap();
        let ws_ref = ws.as_object_ref().unwrap();

        // Root `wm` and `ws` on shadow stack.
        let saved = rt.shadow.sp();
        rt.shadow.push(wm).unwrap();
        rt.shadow.push(ws).unwrap();

        // 1. Ephemeron cycle: unreachable key `k` whose value points back to `k`!
        let set_sym = rt.interner.intern("set");
        let add_sym = rt.interner.intern("add");
        let back_sym = rt.interner.intern("back");
        let wm_set = rt.get_property_sym(wm, set_sym).unwrap();
        let ws_add = rt.get_property_sym(ws, add_sym).unwrap();
        // Stabilize GC threshold after intrinsic initialization so all 64
        // ephemeron cycles are collected in the explicit `gc_collect()` below.
        rt.gc_collect();
        for _ in 0..64 {
            let k = rt.alloc_ordinary_object();
            let v = rt.alloc_ordinary_object();
            rt.set_property_sym(v, back_sym, k, true).unwrap();
            rt.call_value(wm_set, wm, &[k, v]).unwrap();
            rt.call_value(ws_add, ws, &[k]).unwrap();
        }
        // 2. Chained ephemeron: live `k1` -> `k2` -> `payload` (only reachable via chain!).
        let k1 = rt.alloc_ordinary_object();
        rt.shadow.push(k1).unwrap();
        let k2 = rt.alloc_ordinary_object();
        let payload = rt.alloc_string("chained-alive".to_owned());
        rt.call_value(wm_set, wm, &[k1, k2]).unwrap();
        rt.call_value(wm_set, wm, &[k2, payload]).unwrap();

        let freed = rt.gc_collect();
        assert!(
            freed >= 128,
            "ephemeron GC must collect all 64 unreachable key<->value cycles, freed={freed}"
        );
        // Live WeakMap should now contain ONLY k1 and k2 (2 entries); WeakSet should be empty (0)!
        if let ObjectKind::WeakMap(m) = &rt.heap.get_object(wm_ref).kind {
            assert_eq!(m.len(), 2, "only chained live entries remain");
        } else {
            panic!("expected WeakMap");
        }
        if let ObjectKind::WeakSet(s) = &rt.heap.get_object(ws_ref).kind {
            assert_eq!(s.len(), 0, "all unreachable WeakSet keys pruned");
        } else {
            panic!("expected WeakSet");
        }
        // Verify chained payload survived intact!
        let get_sym = rt.interner.intern("get");
        let wm_get = rt.get_property_sym(wm, get_sym).unwrap();
        let got_k2 = rt.call_value(wm_get, wm, &[k1]).unwrap();
        let got_payload = rt.call_value(wm_get, wm, &[got_k2]).unwrap();
        assert_eq!(rt.to_string_rust(got_payload).unwrap(), "chained-alive");

        // Drop `k1` from roots -> entire chain (`k1`, `k2`, `payload`) must now be collected!
        rt.shadow.pop_to(saved + 2);
        let freed2 = rt.gc_collect();
        assert!(freed2 >= 3, "dropping k1 must collect k1, k2, and payload");
        if let ObjectKind::WeakMap(m) = &rt.heap.get_object(wm_ref).kind {
            assert_eq!(m.len(), 0);
        }
        rt.shadow.pop_to(saved);
    }

    #[test]
    fn shadow_scope_and_gc_inhibit_raii_invariants() {
        let mut rt = Runtime::new();
        let base_sp = rt.shadow.sp();

        // ShadowScope automatically restores shadow SP even on `?` early return.
        fn failing_op(rt: &mut Runtime) -> JsResult<()> {
            let mut scope = rt.shadow_scope();
            let obj = scope.alloc_ordinary_object();
            scope.root(obj)?;
            let s = scope.alloc_string("temp");
            scope.root(s)?;
            assert_eq!(scope.shadow.sp(), 2);
            scope.throw_type_error("boom");
            Err(JsThrow)
        }
        assert!(failing_op(&mut rt).is_err());
        assert_eq!(rt.shadow.sp(), base_sp);
        rt.pending_exception = JsValue::UNDEFINED;

        // Nested GcInhibitGuard suppresses automatic `maybe_gc` until outermost drops.
        let collections_before = rt.heap.collections;
        {
            let mut g1 = rt.inhibit_gc();
            g1.heap.charge_bytes(16 * 1024 * 1024);
            g1.maybe_gc();
            assert_eq!(g1.heap.collections, collections_before);
            {
                let mut g2 = g1.inhibit_gc();
                g2.maybe_gc();
                assert_eq!(g2.heap.collections, collections_before);
            }
            // Still inhibited by g1.
            g1.maybe_gc();
            assert_eq!(g1.heap.collections, collections_before);
        }
        // Now uninhibited: `maybe_gc` runs normally.
        rt.maybe_gc();
        assert!(rt.heap.collections > collections_before);
    }

    #[test]
    fn shadow_realm_evaluate_roots_return_value_across_microtask_gc() {
        let mut rt = Runtime::new();
        fn mock_eval(child: &mut Runtime, _src: &str, _strict: bool) -> JsResult<JsValue> {
            // Allocate a fresh unattached string return value and enqueue a microtask
            // that forces a full GC cycle during `child.drain_microtasks()`.
            let ret = child.alloc_string("survived-microtask-gc");
            let prom = child.alloc_promise(child.intrinsics.promise_proto);
            child.fulfill_promise(prom, JsValue::UNDEFINED);
            let cb_id = child.register_host_fn(|rt, _, _, _| {
                rt.gc_collect();
                Ok(JsValue::UNDEFINED)
            });
            let cb = JsValue::from_object(child.alloc_host_fn("forceGc", cb_id, 0, false));
            child.perform_promise_then(
                prom,
                cb,
                JsValue::UNDEFINED,
                JsValue::UNDEFINED,
                JsValue::UNDEFINED,
            );
            Ok(ret)
        }
        rt.eval_compiler = Some(mock_eval);
        let sr_val = crate::shadow_realm::shadow_realm_ctor(&mut rt, true).unwrap();
        let src_val = rt.alloc_string("ignored");
        let out = crate::shadow_realm::shadow_realm_evaluate(&mut rt, sr_val, src_val).unwrap();
        assert_eq!(rt.to_string_rust(out).unwrap(), "survived-microtask-gc");
    }

    #[test]
    fn dict_mode_threshold_delete_order_and_single_pass_freeze_seal() {
        let mut rt = Runtime::new();
        let saved = rt.shadow.sp();

        // 1. Adding > DICT_MODE_THRESHOLD keys migrates to dictionary mode in O(1) per key
        //    and preserves exact ES2015 insertion order.
        let big = rt.alloc_ordinary_object();
        let big_ref = big.as_object_ref().unwrap();
        rt.shadow.push(big).unwrap();
        let total = DICT_MODE_THRESHOLD + 40;
        for i in 0..total {
            let sym = rt.interner.intern(&format!("k{i}"));
            rt.set_property_sym(big, sym, JsValue::from_i32(i as i32), true)
                .unwrap();
        }
        assert!(rt.heap.get_object(big_ref).is_dict());
        assert_eq!(rt.heap.get_object(big_ref).shape, ShapeTable::DICT);
        let keys = rt.own_enumerable_keys(big_ref).unwrap();
        assert_eq!(keys.len(), total);
        for (i, k) in keys.iter().enumerate() {
            assert_eq!(k.to_rust_string_lossy(), format!("k{i}"));
        }

        // 2. Deleting a property on a shape-mode object transitions it to dictionary mode;
        //    re-adding the deleted key appends it at the end and reuses the freed slot.
        let small = rt.alloc_ordinary_object();
        let small_ref = small.as_object_ref().unwrap();
        rt.shadow.push(small).unwrap();
        let ka = rt.interner.intern("a");
        let kb = rt.interner.intern("b");
        let kc = rt.interner.intern("c");
        rt.set_property_sym(small, ka, JsValue::from_i32(1), true)
            .unwrap();
        rt.set_property_sym(small, kb, JsValue::from_i32(2), true)
            .unwrap();
        rt.set_property_sym(small, kc, JsValue::from_i32(3), true)
            .unwrap();
        assert!(!rt.heap.get_object(small_ref).is_dict());
        assert!(rt.delete_property_sym(small, kb, true).unwrap());
        assert!(rt.heap.get_object(small_ref).is_dict());
        let slots_len_before = rt.heap.get_object(small_ref).slots.len();
        rt.set_property_sym(small, kb, JsValue::from_i32(22), true)
            .unwrap();
        assert_eq!(
            rt.heap.get_object(small_ref).slots.len(),
            slots_len_before,
            "dict mode must reuse freed property slots"
        );
        let small_keys: Vec<String> = rt
            .own_enumerable_keys(small_ref)
            .unwrap()
            .into_iter()
            .map(|s| s.to_rust_string_lossy())
            .collect();
        assert_eq!(small_keys, vec!["a", "c", "b"]);
        assert_eq!(
            rt.get_property_sym(small, kb).unwrap().as_number(),
            Some(22.0)
        );

        // 3. Single-pass Object.freeze / Object.seal work on both shape-mode and dict-mode objects.
        let sym_object = rt.interner.intern("Object");
        let sym_freeze = rt.interner.intern("freeze");
        let sym_is_frozen = rt.interner.intern("isFrozen");
        let sym_seal = rt.interner.intern("seal");
        let sym_is_sealed = rt.interner.intern("isSealed");
        let sym_p0 = rt.interner.intern("p0");
        let sym_k0 = rt.interner.intern("k0");
        let obj_ctor = rt.get_global_binding(sym_object).unwrap();
        let freeze_fn = rt.get_property_sym(obj_ctor, sym_freeze).unwrap();
        let is_frozen_fn = rt.get_property_sym(obj_ctor, sym_is_frozen).unwrap();
        let seal_fn = rt.get_property_sym(obj_ctor, sym_seal).unwrap();
        let is_sealed_fn = rt.get_property_sym(obj_ctor, sym_is_sealed).unwrap();

        let shaped = rt.alloc_ordinary_object();
        let shaped_ref = shaped.as_object_ref().unwrap();
        rt.shadow.push(shaped).unwrap();
        for i in 0..16 {
            let sym = rt.interner.intern(&format!("p{i}"));
            rt.set_property_sym(shaped, sym, JsValue::from_i32(i), true)
                .unwrap();
        }
        assert!(!rt.heap.get_object(shaped_ref).is_dict());
        rt.call_value(freeze_fn, obj_ctor, &[shaped]).unwrap();
        assert_eq!(
            rt.call_value(is_frozen_fn, obj_ctor, &[shaped])
                .unwrap()
                .as_bool(),
            Some(true)
        );
        assert!(
            rt.set_property_sym(shaped, sym_p0, JsValue::from_i32(99), true)
                .is_err()
        );

        rt.call_value(seal_fn, obj_ctor, &[big]).unwrap();
        assert_eq!(
            rt.call_value(is_sealed_fn, obj_ctor, &[big])
                .unwrap()
                .as_bool(),
            Some(true)
        );
        assert!(rt.delete_property_sym(big, sym_k0, true).is_err());
        rt.call_value(freeze_fn, obj_ctor, &[big]).unwrap();
        assert_eq!(
            rt.call_value(is_frozen_fn, obj_ctor, &[big])
                .unwrap()
                .as_bool(),
            Some(true)
        );

        // 4. All 5 typed GC arenas reclaim unreachable allocations cleanly.
        rt.gc_collect();
        let base_live = rt.heap.live_count();
        let tmp_obj = rt.alloc_ordinary_object();
        let tmp_str = rt.alloc_string("ephemeral-str");
        let tmp_env = rt.alloc_env(None, 1);
        let tmp_bi = rt.alloc_bigint(crate::bigint::JsBigInt::from_i64(42));
        let tmp_acc = rt
            .heap
            .alloc_accessor(JsValue::UNDEFINED, JsValue::UNDEFINED);
        let _ = (tmp_obj, tmp_str, tmp_env, tmp_bi, tmp_acc);
        assert_eq!(rt.heap.live_count(), base_live + 5);
        assert_eq!(rt.gc_collect(), 5);
        assert_eq!(rt.heap.live_count(), base_live);

        rt.shadow.pop_to(saved);
    }
}
