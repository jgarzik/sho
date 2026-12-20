//! Core ECMAScript runtime: realm intrinsics, tracing GC root management,
//! prototype/descriptor property semantics, coercions, operators, and calls.

mod async_driver;
mod promise;
mod property;

use std::collections::VecDeque;

use crate::builtins;
use crate::ext::{
    HostClassId, HostClassOps, HostFnCallback, HostFnId, HostObjectData, HostPropResult,
    HostRuntimeHooks, HostTracer,
};
use crate::fxhash::{FxHashMap as HashMap, FxHashSet as HashSet};
use crate::gc::{
    AsyncGenState, AsyncGeneratorData, GenResumeKind, GenStatus, GeneratorData, Heap, JsEnv,
    JsFunction, JsObject, NativeFn, ObjectKind, PrivateKind, PrivateNameData, PrivateStorage,
    PromiseFinallyThunkData, PromiseReaction, PropertyAttrs, RegExpData, ShadowStack, ShapeTable,
    SuspendKind, WeakKey,
};
use crate::host::{call_compiled_js, host_module_unload};
use crate::intern::{
    FIRST_USER_SYMBOL_ID, Interner, SYM_CONFIGURABLE, SYM_CONSTRUCTOR, SYM_ENUMERABLE,
    SYM_LAST_INDEX, SYM_LENGTH, SYM_MESSAGE, SYM_NAME, SYM_PROTOTYPE, SYM_THEN, SYM_TO_STRING,
    SYM_VALUE, SYM_VALUE_OF, SYM_WK_MATCH, SYM_WK_TO_PRIMITIVE, SYM_WRITABLE, WELL_KNOWN_SYMBOLS,
};
use crate::value::{
    GcRef, GcRoot, JsResult, JsThrow, JsValue, ShapeId, SymId, TAG_BIGINT, TAG_BOOL, TAG_EMPTY,
    TAG_NULL, TAG_OBJECT, TAG_STRING, TAG_SYMBOL, TAG_UNDEFINED, format_number,
    parse_array_index_str, string_to_number, to_int32, to_uint32,
};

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

/// Resolved compilation target cached on a [`LazyFuncEntry`] after first
/// delazification so sibling closures created from the same function reuse it.
#[derive(Clone, Copy, Debug)]
pub struct LazyFuncCompiled {
    pub child_script_id: u32,
    pub mod_id: u32,
    pub table_slot: u32,
    pub fast_table_slot: u32,
    pub fast_arity: u8,
    pub has_direct_eval: bool,
}

/// Deferred function descriptor attached to a parent [`CompiledScript`] until
/// first invocation.
#[derive(Clone, Debug)]
pub struct LazyFuncEntry {
    pub func_idx: u32,
    pub params_start: u32,
    pub body_start: u32,
    pub body_end: u32,
    pub ctx: crate::parser::LazyFuncContext,
    /// Enclosing lexical `JsEnv` variable bindings (`(name, slot, is_const)`).
    pub outer_envs: Vec<Vec<(String, u32, bool)>>,
    pub module_imports: Vec<String>,
    pub module_ns_imports: Vec<String>,
    pub self_expr_name: Option<String>,
    pub is_constructor: bool,
    pub in_static_class_member: bool,
    pub compiled: Option<LazyFuncCompiled>,
}

/// Per-function metadata emitted alongside a compiled JS-to-WASM script module.
#[derive(Clone, Copy, Debug)]
pub struct CompiledFuncMeta {
    pub table_slot: u32,
    pub fast_table_slot: u32,
    pub fast_arity: u8,
    pub arity: u32,
    pub is_arrow: bool,
    pub is_constructor: bool,
    pub is_strict: bool,
    pub is_generator: bool,
    pub is_async: bool,
    pub has_direct_eval: bool,
    /// Index into `CompiledScript::lazy_funcs`, or `u32::MAX` if eagerly compiled.
    pub lazy_idx: u32,
    pub name_sym: SymId,
    pub name_str: GcRef,
}

/// Per-site tagged template literal pool entry: `(cooked_strings, raw_strings, cached_frozen_obj)`.
pub type TemplateSiteEntry = (Vec<Option<GcRef>>, Vec<GcRef>, Option<GcRef>);

/// Sentinel for an unpopulated [`PropIcEntry::shape_id`] slot (`u32::MAX` avoids
/// colliding with `ShapeTable::EMPTY == ShapeId(0)`).
pub const PROP_IC_EMPTY_SHAPE: u32 = u32::MAX;
/// Sentinel for [`PropIcEntry::holder_ref`] indicating an own data property
/// rather than an inherited holder or shape transition (`u32::MAX` avoids
/// colliding with `Object.prototype == GcRef(0)`).
pub const PROP_IC_NO_HOLDER: u32 = u32::MAX;
/// Sentinel for [`PropIcEntry::proto_ref`] indicating a `null` prototype
/// (`u32::MAX` avoids colliding with `Object.prototype == GcRef(0)`).
pub const PROP_IC_NO_PROTO: u32 = u32::MAX;

/// Single entry in a 4-way polymorphic property inline cache.
///
/// For GET sites:
/// - `holder_ref == PROP_IC_NO_HOLDER`: own non-accessor data property on an
///   `ObjectKind::Ordinary` receiver matching `shape_id >= 2`, stored at
///   `receiver.slots[slot]`.
/// - `holder_ref != PROP_IC_NO_HOLDER`: inherited non-accessor data property on
///   `GcRef(holder_ref)` at `holder.slots[slot]` when `proto_epoch == rt.proto_epoch`,
///   receiver matches `shape_id`, and `proto == Some(GcRef(proto_ref))`.
///
/// For SET sites:
/// - `holder_ref == PROP_IC_NO_HOLDER`: existing writable own data property on
///   non-prototype `ObjectKind::Ordinary` receiver matching `shape_id >= 2`,
///   at `receiver.slots[slot]`.
/// - `holder_ref != PROP_IC_NO_HOLDER`: shape transition
///   (`shape_id -> ShapeId(holder_ref)`) appending a new own data property when
///   `proto_epoch == rt.proto_epoch`, `extensible`, `!is_proto`, and
///   `proto.map_or(PROP_IC_NO_PROTO, |p| p.0) == proto_ref`.
#[derive(Clone, Copy, Debug)]
pub struct PropIcEntry {
    pub shape_id: u32,
    pub slot: u32,
    pub holder_ref: u32,
    pub proto_ref: u32,
    pub proto_epoch: u32,
}

impl Default for PropIcEntry {
    #[inline]
    fn default() -> Self {
        Self {
            shape_id: PROP_IC_EMPTY_SHAPE,
            slot: 0,
            holder_ref: PROP_IC_NO_HOLDER,
            proto_ref: PROP_IC_NO_PROTO,
            proto_epoch: 0,
        }
    }
}

/// 4-way polymorphic inline cache for a compiled JS named property get/set site.
#[derive(Clone, Copy, Debug, Default)]
pub struct PropIc {
    pub entries: [PropIcEntry; 4],
    pub next_evict: u8,
}

impl PropIc {
    #[inline]
    pub fn insert(&mut self, entry: PropIcEntry) {
        // Update an existing slot for the same receiver shape & prototype if present.
        for e in &mut self.entries {
            if e.shape_id == entry.shape_id && e.proto_ref == entry.proto_ref {
                *e = entry;
                return;
            }
        }
        for e in &mut self.entries {
            if e.shape_id == PROP_IC_EMPTY_SHAPE {
                *e = entry;
                return;
            }
        }
        let idx = (self.next_evict & 3) as usize;
        self.entries[idx] = entry;
        self.next_evict = self.next_evict.wrapping_add(1);
    }
}

/// Single 16-byte entry in a 4-way inline property cache read directly by
/// compiled JS-to-WASM property GET/SET fast paths and `$__ic_{get,set}_poly`.
///
/// `slot_kind` encodes `(kind << 16) | slot`:
/// - `FAST_IC_KIND_OWN_DATA` (`0`): own non-accessor data property on
///   `ObjectKind::Ordinary` receiver matching `shape` (for SET, also `!is_proto`).
/// - `FAST_IC_KIND_PROTO_DATA` (`1`): inherited non-accessor data property on
///   `GcRef(holder_ref)` at `holder.slots[slot]` when `ic.proto_epoch == rt.proto_epoch`,
///   `obj.kind_tag <= OBJ_KIND_MAX_PROTO_CACHEABLE`, `obj.shape == shape`, and
///   `obj.proto_raw == proto_ref`.
/// - `FAST_IC_KIND_PROTO_GETTER` (`2`): inherited compiled JS getter function
///   `GcRef(holder_ref)` with the same receiver/prototype/epoch guard.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct FastIcEntry {
    pub shape: u32,
    pub proto_ref: u32,
    pub holder_ref: u32,
    pub slot_kind: u32,
}

impl Default for FastIcEntry {
    #[inline]
    fn default() -> Self {
        Self {
            shape: PROP_IC_EMPTY_SHAPE,
            proto_ref: PROP_IC_NO_PROTO,
            holder_ref: PROP_IC_NO_HOLDER,
            slot_kind: 0,
        }
    }
}

/// Fixed-address 72-byte 4-way inline property cache site indexed directly
/// from compiled JS-to-WASM code (allocated once per script, never resized).
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct FastIc {
    pub entries: [FastIcEntry; 4],
    pub proto_epoch: u32,
    pub next_evict: u32,
}

impl Default for FastIc {
    #[inline]
    fn default() -> Self {
        Self {
            entries: [FastIcEntry::default(); 4],
            proto_epoch: 0,
            next_evict: 0,
        }
    }
}

impl FastIc {
    #[inline]
    pub fn insert_own(&mut self, shape: u32, slot: u32) {
        if slot > u16::MAX as u32 || (shape & crate::gc::FAST_IC_SHAPE_PROTO_BIT) != 0 {
            return;
        }
        let entry = FastIcEntry {
            shape,
            proto_ref: PROP_IC_NO_PROTO,
            holder_ref: PROP_IC_NO_HOLDER,
            slot_kind: slot,
        };
        for e in &mut self.entries {
            if e.shape == shape {
                *e = entry;
                return;
            }
        }
        for e in &mut self.entries {
            if e.shape == PROP_IC_EMPTY_SHAPE {
                *e = entry;
                return;
            }
        }
        let idx = (self.next_evict & 3) as usize;
        self.entries[idx] = entry;
        self.next_evict = self.next_evict.wrapping_add(1);
    }

    #[inline]
    pub fn insert_proto(
        &mut self,
        epoch: u32,
        shape: u32,
        proto_ref: u32,
        holder_ref: u32,
        slot_kind: u32,
    ) {
        if (shape & crate::gc::FAST_IC_SHAPE_PROTO_BIT) != 0 {
            return;
        }
        if self.proto_epoch != epoch {
            for e in &mut self.entries {
                if (e.shape & crate::gc::FAST_IC_SHAPE_PROTO_BIT) != 0 {
                    *e = FastIcEntry::default();
                }
            }
            self.proto_epoch = epoch;
        }
        let tagged_shape = shape | crate::gc::FAST_IC_SHAPE_PROTO_BIT;
        let entry = FastIcEntry {
            shape: tagged_shape,
            proto_ref,
            holder_ref,
            slot_kind,
        };
        for e in &mut self.entries {
            if e.shape == tagged_shape && e.proto_ref == proto_ref {
                *e = entry;
                return;
            }
        }
        for e in &mut self.entries {
            if e.shape == PROP_IC_EMPTY_SHAPE {
                *e = entry;
                return;
            }
        }
        let idx = (self.next_evict & 3) as usize;
        self.entries[idx] = entry;
        self.next_evict = self.next_evict.wrapping_add(1);
    }
}

/// Active dynamically compiled JS-to-WASM script registered in this realm.
#[derive(Clone, Debug)]
pub struct CompiledScript {
    pub mod_id: u32,
    pub funcs: Vec<CompiledFuncMeta>,
    /// Per-script GC-rooted string literal pool (released automatically on unload).
    pub const_strings: Vec<GcRef>,
    /// Per-script runtime-interned symbol pool for portable AOT-compiled scripts.
    pub const_syms: Vec<SymId>,
    /// Per-script runtime-constructed shape pool for portable AOT-compiled scripts.
    pub const_shapes: Vec<crate::value::ShapeId>,
    /// Per-site 4-way polymorphic property inline caches.
    pub prop_ics: Vec<PropIc>,
    /// Fixed-address per-site 4-way fast-path ICs indexed directly from
    /// compiled JS-to-WASM code (allocated once per script, never resized).
    pub fast_ics: Vec<FastIc>,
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
    /// Invocation counter for dynamic Tier-1 -> Cranelift Tier-2 promotion
    /// (`u32::MAX` once promoted or already Cranelift AOT).
    pub hotness: u32,
    /// Call count at which this dynamic script promotes to Cranelift Tier-2.
    pub tier_up_threshold: u32,
    /// Size of the compiled WASM module in bytes (used for cost-aware tier-up).
    pub wasm_bytes: u32,
    /// Shared root source string retained while this script has lazy functions.
    pub lazy_source: Option<std::rc::Rc<str>>,
    /// Deferred function descriptors owned by this script.
    pub lazy_funcs: Vec<LazyFuncEntry>,
    /// True when this script was materialized by on-demand delazification of a
    /// function from a larger parent script (suppresses 4-call fast tier-up).
    pub is_delazified: bool,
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

    pub fn take_exception(&mut self) -> JsValue {
        let v = self.pending_exception;
        self.pending_exception = JsValue::UNDEFINED;
        v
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
            ObjectKind::Function(JsFunction::Compiled(cf)) => cf.is_constructor(),
            ObjectKind::Function(JsFunction::Native { is_constructor, .. })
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

    #[inline]
    pub fn same_value_zero(&self, a: JsValue, b: JsValue) -> bool {
        if a.to_bits() == b.to_bits() {
            return true;
        }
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
            let out = self.heap.get_string(ls_ref).concat_ascii_str(num_s);
            return Ok(self.alloc_string(out));
        }
        if let (Some(li), Some(rs_ref)) = (lhs.as_int(), rhs.as_string_ref()) {
            let mut buf = [0u8; 24];
            let num_s = fmt_i64_stack(li, &mut buf);
            let out =
                crate::js_string::JsString::prepend_ascii_str(num_s, self.heap.get_string(rs_ref));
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

    /// Compiles a lazily pre-parsed function on first invocation (or reuses a
    /// live compilation already triggered by a sibling closure) and patches
    /// `fn_ref`'s [`CompiledFnData`] in place.
    pub fn ensure_compiled_fn(
        &mut self,
        fn_ref: GcRef,
        cf: crate::gc::CompiledFnData,
    ) -> JsResult<crate::gc::CompiledFnData> {
        if !cf.is_lazy() {
            return Ok(cf);
        }
        let parent_script_id = cf.script_id;
        let lazy_idx = cf.table_slot;

        // Fast cache hit if a sibling closure already compiled this lazy entry
        // and its child dynamic module is still live (ABA-checked via `mod_id`).
        let cached = self
            .scripts
            .get(parent_script_id as usize)
            .and_then(|s| s.as_ref())
            .and_then(|s| s.lazy_funcs.get(lazy_idx as usize))
            .and_then(|e| e.compiled)
            .filter(|c| {
                self.scripts
                    .get(c.child_script_id as usize)
                    .and_then(|s| s.as_ref())
                    .is_some_and(|s| s.mod_id == c.mod_id)
            });

        let compiled = if let Some(c) = cached {
            c
        } else {
            let Some(hook) = self.delazify_compiler else {
                self.throw_type_error("Lazy function compiler is not configured");
                return Err(JsThrow);
            };
            // Pin `fn_ref` and `parent_script_id` across compilation/GC retry.
            let saved_sp = self.shadow.sp();
            if self.shadow.push(JsValue::from_object(fn_ref)).is_none() {
                self.throw_range_error("Maximum call stack size exceeded");
                return Err(JsThrow);
            }
            self.active_scripts.push(parent_script_id);
            let res = hook(self, parent_script_id, lazy_idx);
            self.active_scripts.pop();
            self.shadow.pop_to(saved_sp);
            res?
        };

        let mut patched = cf;
        patched.script_id = compiled.child_script_id;
        patched.table_slot = compiled.table_slot;
        patched.fast_table_slot = compiled.fast_table_slot;
        patched.fast_arity = compiled.fast_arity;
        patched.flags &= !crate::gc::CompiledFnData::FLAG_LAZY;
        if compiled.has_direct_eval {
            patched.flags |= crate::gc::CompiledFnData::FLAG_HAS_DIRECT_EVAL;
        }
        if let ObjectKind::Function(JsFunction::Compiled(slot)) =
            &mut self.heap.get_object_mut(fn_ref).kind
        {
            *slot = patched;
        }
        Ok(patched)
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
        // Direct register-ABI fast path for compiled JS callbacks invoked from
        // native builtins (e.g. `Array.prototype.{map,filter,forEach,reduce}`,
        // `Promise` microtask reactions) once Tier-2 promotion has completed.
        #[cfg(target_arch = "wasm32")]
        if self.fast_call_disabled == 0
            && self.call_depth < MAX_CALL_DEPTH
            && let ObjectKind::Function(JsFunction::Compiled(cf)) =
                &self.heap.get_object(fn_ref).kind
            && cf.fast_table_slot != u32::MAX
            && cf.fast_arity <= 3
        {
            let script_id = cf.script_id;
            let fast_table_slot = cf.fast_table_slot;
            let fast_arity = cf.fast_arity;
            let env_raw = cf.env_raw;
            let saved_sp = self.shadow.sp();
            if self.shadow.push(callee).is_none() {
                self.throw_range_error("Maximum call stack size exceeded");
                return Err(JsThrow);
            }
            let a0 = args
                .first()
                .copied()
                .unwrap_or(JsValue::UNDEFINED)
                .to_bits();
            let a1 = args.get(1).copied().unwrap_or(JsValue::UNDEFINED).to_bits();
            let a2 = args.get(2).copied().unwrap_or(JsValue::UNDEFINED).to_bits();
            self.active_scripts.push(script_id);
            self.call_depth += 1;
            let rt_ptr = self as *mut Runtime as usize as u32;
            // SAFETY: `fast_table_slot` was produced by the compiler for `fast_arity`,
            // `script_id` is pinned on `active_scripts`, `callee` is rooted on
            // `shadow`, and `rt_ptr` points to this live `Runtime`.
            let raw = unsafe {
                crate::host::call_compiled_fast(
                    fast_table_slot,
                    fast_arity,
                    rt_ptr,
                    env_raw,
                    this_arg.to_bits(),
                    a0,
                    a1,
                    a2,
                )
            };
            self.call_depth -= 1;
            self.active_scripts.pop();
            self.shadow.pop_to(saved_sp);
            if raw == crate::value::V_EMPTY {
                return Err(JsThrow);
            }
            return Ok(JsValue::from_bits(raw));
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
            JsFunction::Compiled(cf) => {
                let cf = if cf.is_lazy() {
                    self.ensure_compiled_fn(fn_ref, cf)?
                } else {
                    cf
                };
                let script_id = cf.script_id;
                let table_slot = cf.table_slot;
                let env = cf.env();
                let is_arrow = cf.is_arrow();
                let is_strict = cf.is_strict();
                let is_generator = cf.is_generator();
                let is_async = cf.is_async();
                let effective_this = if !is_strict && !is_arrow && !this_arg.is_object() {
                    self.bind_sloppy_this(this_arg)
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
                    if !is_strict && !is_arrow && !this_arg.is_object() {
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
                        elems.set_val(index, stored_val);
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
                    ObjectKind::Array(e) => {
                        !e.get_val(0).unwrap_or(JsValue::UNDEFINED).is_undefined()
                            || !e.get_val(1).unwrap_or(JsValue::UNDEFINED).is_undefined()
                    }
                    _ => true,
                };
                if already_set {
                    self.throw_type_error("Promise capability executor already called");
                    Err(JsThrow)
                } else {
                    if let ObjectKind::Array(e) = &mut self.heap.get_object_mut(cap_arr).kind {
                        e.set_val(0, res_arg);
                        e.set_val(1, rej_arg);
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
                        self.fast_call_disabled = self.fast_call_disabled.saturating_add(1);
                    }
                    let res = builtins::call_native(self, func, JsValue::UNDEFINED, args, true);
                    if pushed_nt {
                        self.new_target_stack.pop();
                        self.fast_call_disabled = self.fast_call_disabled.saturating_sub(1);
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
                                            self.set_object_proto(obj_ref, Some(p_ref));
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
                    self.fast_call_disabled = self.fast_call_disabled.saturating_add(1);
                    let res = cb(self, JsValue::UNDEFINED, args, true);
                    self.new_target_stack.pop();
                    self.fast_call_disabled = self.fast_call_disabled.saturating_sub(1);
                    if let Ok(v) = res {
                        if custom_nt && let Some(obj_ref) = v.as_object_ref() {
                            if self.shadow.push(v).is_none() {
                                self.throw_range_error("Maximum call stack size exceeded");
                                Err(JsThrow)
                            } else {
                                match self.get_property_sym(new_target, SYM_PROTOTYPE) {
                                    Ok(nt_proto) => {
                                        if let Some(p_ref) = nt_proto.as_object_ref() {
                                            self.set_object_proto(obj_ref, Some(p_ref));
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
            JsFunction::Compiled(cf) => {
                let cf = if cf.is_lazy() {
                    self.ensure_compiled_fn(fn_ref, cf)?
                } else {
                    cf
                };
                self.construct_compiled(
                    new_target,
                    cf.script_id,
                    cf.table_slot,
                    cf.env(),
                    cf.is_constructor(),
                    args,
                )
            }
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
        self.fast_call_disabled = self.fast_call_disabled.saturating_add(1);
        let ret = self.invoke_compiled_rooted(
            script_id,
            table_slot,
            inst_slot as u32,
            args_base,
            args.len() as u32,
            env,
        );
        self.new_target_stack.pop();
        self.fast_call_disabled = self.fast_call_disabled.saturating_sub(1);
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
                if idx == elems.len() {
                    if elems.try_reserve(1).is_err() {
                        self.throw_range_error("Invalid array length");
                        return Err(JsThrow);
                    }
                    elems.push(val);
                    return Ok(());
                }
                if idx > elems.len() {
                    let add = (idx + 1) - elems.len();
                    if elems.try_reserve(add).is_err() {
                        self.throw_range_error("Invalid array length");
                        return Err(JsThrow);
                    }
                    elems.resize(idx + 1, JsValue::EMPTY);
                }
                elems.set_val(idx, val);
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

    /// Counts weighted invocations of a dynamic Tier-1 script and promotes its
    /// module to Cranelift Tier-2 x86-64-v3 code once `tier_up_threshold` is
    /// reached. Small focused modules promote quickly on repeated cross-script
    /// entry; larger multi-function libraries/harnesses require proportionally
    /// more calls before paying Cranelift compile cost.
    #[cold]
    #[inline(never)]
    fn maybe_tier_up_script(&mut self, script_id: u32, is_cross_entry: bool, sample_weight: u32) {
        let Some(Some(script)) = self.scripts.get_mut(script_id as usize) else {
            return;
        };
        if script.hotness >= script.tier_up_threshold {
            return;
        }
        let weight = if is_cross_entry {
            if !script.is_delazified && script.funcs.len() <= 8 && script.wasm_bytes <= 64 * 1024 {
                65_536
            } else {
                256
            }
        } else {
            sample_weight
        };
        script.hotness = script.hotness.saturating_add(weight);
        if script.hotness >= script.tier_up_threshold {
            let mod_id = script.mod_id;
            let retry_hotness = script.tier_up_threshold / 2;
            match crate::host::host_module_optimize_async(mod_id) {
                Ok(3) => {
                    // Background compiler queue busy; retry cleanly on a later call.
                    script.hotness = retry_hotness;
                }
                _ => {
                    script.hotness = u32::MAX;
                    self.dec_unoptimized_scripts();
                }
            }
        }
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
        if self.unoptimized_scripts != 0 && script_id >= crate::compiler::NUM_AOT_NODE_BUNDLES {
            self.maybe_tier_up_script(script_id, false, 1);
        }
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

    /// Boxes a non-nullish primitive value into its wrapper object (`ToObject`),
    /// returning `val` unchanged if it is already an object.
    pub fn box_primitive_object(&mut self, val: JsValue) -> JsValue {
        if val.is_object() {
            return val;
        }
        let proto = if val.is_number() {
            self.intrinsics.number_proto
        } else if val.is_string() {
            self.intrinsics.string_proto
        } else if val.is_bool() {
            self.intrinsics.boolean_proto
        } else if val.is_symbol() {
            self.intrinsics.symbol_proto
        } else if val.is_bigint() {
            self.intrinsics.bigint_proto
        } else {
            self.intrinsics.object_proto
        };
        let mut boxed = JsObject::new_ordinary(Some(proto));
        boxed.kind = ObjectKind::BoxedPrimitive(val);
        let obj_ref = self.heap.alloc_object(boxed);
        if let Some(s_ref) = val.as_string_ref() {
            let u16_len = self.heap.get_string(s_ref).utf16_len();
            self.define_own_data_property(
                obj_ref,
                SYM_LENGTH,
                JsValue::from_number(u16_len as f64),
                PropertyAttrs::CONST_HIDDEN,
            );
        }
        JsValue::from_object(obj_ref)
    }

    /// ECMA-262 `OrdinaryCallBindThis` step 6 for non-strict, non-arrow functions
    /// when `this_arg` is not already an object: maps nullish to `global_obj` and
    /// boxes primitives via `ToObject`.
    #[inline]
    fn bind_sloppy_this(&mut self, this_arg: JsValue) -> JsValue {
        if this_arg.is_nullish() {
            JsValue::from_object(self.global_obj)
        } else {
            self.box_primitive_object(this_arg)
        }
    }

    /// Runs a dense-array callback loop (`map`/`filter`) with a single pre-rooted
    /// `ShadowStack` frame and hoisted `call_depth`/`new_target_stack`/`active_scripts`
    /// bookkeeping when `cb` is a compiled synchronous JS function and `arr_ref`
    /// is a plain dense `Array`. Returns `Ok(true)` if handled on the fast path,
    /// `Ok(false)` to fall back to generic iteration.
    pub fn try_dense_array_compiled_loop(
        &mut self,
        arr_ref: GcRef,
        len: usize,
        cb: JsValue,
        cb_this: JsValue,
        mut on_result: impl FnMut(&mut Self, usize, JsValue, JsValue),
    ) -> JsResult<bool> {
        let Some(cb_ref) = cb.as_object_ref() else {
            return Ok(false);
        };
        let ObjectKind::Function(JsFunction::Compiled(cf)) = self.heap.get_object(cb_ref).kind
        else {
            return Ok(false);
        };
        let cf = if cf.is_lazy() {
            self.ensure_compiled_fn(cb_ref, cf)?
        } else {
            cf
        };
        if cf.is_generator() || cf.is_async() {
            return Ok(false);
        }
        // Sloppy non-arrow callbacks with a non-nullish primitive `thisArg` must
        // receive a fresh `ToObject(thisArg)` wrapper on each iteration.
        if !cf.is_strict() && !cf.is_arrow() && !cb_this.is_object() && !cb_this.is_nullish() {
            return Ok(false);
        }
        {
            let o = self.heap.get_object(arr_ref);
            if !matches!(o.kind, ObjectKind::Array(_))
                || o.shape != crate::gc::ShapeTable::EMPTY
                || o.proto_raw != self.fast_array_proto
            {
                return Ok(false);
            }
        }
        if self.call_depth >= MAX_CALL_DEPTH {
            self.throw_range_error("Maximum call stack size exceeded");
            return Err(JsThrow);
        }
        let saved_sp = self.shadow.sp();
        let eff_this = if !cf.is_strict() && !cf.is_arrow() && !cb_this.is_object() {
            self.bind_sloppy_this(cb_this)
        } else {
            cb_this
        };
        let arr_val = JsValue::from_object(arr_ref);
        let Some(this_slot) = self.shadow.push(eff_this) else {
            self.throw_range_error("Maximum call stack size exceeded");
            return Err(JsThrow);
        };
        let Some(arg0_slot) = self.shadow.push(JsValue::UNDEFINED) else {
            self.shadow.pop_to(saved_sp);
            self.throw_range_error("Maximum call stack size exceeded");
            return Err(JsThrow);
        };
        let Some(arg1_slot) = self.shadow.push(JsValue::UNDEFINED) else {
            self.shadow.pop_to(saved_sp);
            self.throw_range_error("Maximum call stack size exceeded");
            return Err(JsThrow);
        };
        let Some(_arg2_slot) = self.shadow.push(arr_val) else {
            self.shadow.pop_to(saved_sp);
            self.throw_range_error("Maximum call stack size exceeded");
            return Err(JsThrow);
        };
        let Some(ret_slot) = self.shadow.push(JsValue::UNDEFINED) else {
            self.shadow.pop_to(saved_sp);
            self.throw_range_error("Maximum call stack size exceeded");
            return Err(JsThrow);
        };
        if self.shadow.push(cb).is_none() {
            self.shadow.pop_to(saved_sp);
            self.throw_range_error("Maximum call stack size exceeded");
            return Err(JsThrow);
        }
        if let Some(env_ref) = cf.env()
            && self.shadow.push(JsValue::from_env(env_ref)).is_none()
        {
            self.shadow.pop_to(saved_sp);
            self.throw_range_error("Maximum call stack size exceeded");
            return Err(JsThrow);
        }

        let pushed_nt = !cf.is_arrow();
        if pushed_nt {
            self.new_target_stack.push(JsValue::UNDEFINED);
        }
        self.active_scripts.push(cf.script_id);
        self.call_depth += 1;
        let env_raw = cf.env_raw;
        let script_id = cf.script_id;
        let table_slot = cf.table_slot;
        let fast_table_slot = cf.fast_table_slot;
        let fast_arity = cf.fast_arity;
        let eff_this_bits = eff_this.to_bits();
        let arr_val_bits = arr_val.to_bits();
        let mut status = 0i32;

        for i in 0..len {
            if self.is_exiting() {
                self.pending_exception = JsValue::UNDEFINED;
                status = 1;
                break;
            }
            // Fast dense read; if array mutated to sparse/exotic/shrunk, use generic lookup.
            let item_opt = {
                let o = self.heap.get_object(arr_ref);
                if o.shape == crate::gc::ShapeTable::EMPTY
                    && o.proto_raw == self.fast_array_proto
                    && let ObjectKind::Array(elems) = &o.kind
                {
                    if let Some(v) = elems.get_val(i) {
                        if v.is_empty() { None } else { Some(Ok(v)) }
                    } else {
                        None
                    }
                } else {
                    Some(Err(()))
                }
            };
            let item = match item_opt {
                None => continue,
                Some(Ok(v)) => v,
                Some(Err(())) => {
                    let key = self.interner.intern(&i.to_string());
                    if !self.has_property_sym(arr_ref, key) {
                        continue;
                    }
                    match self.get_property_sym(arr_val, key) {
                        Ok(v) => v,
                        Err(JsThrow) => {
                            status = 1;
                            break;
                        }
                    }
                }
            };
            if self.unoptimized_scripts != 0 && script_id >= crate::compiler::NUM_AOT_NODE_BUNDLES {
                self.maybe_tier_up_script(script_id, false, 1);
            }
            #[cfg(target_arch = "wasm32")]
            if self.fast_call_disabled == 0 && fast_table_slot != u32::MAX && fast_arity <= 3 {
                if item.as_gc_root().is_some() {
                    self.shadow.set(arg0_slot, item);
                }
                let rt_ptr = (self as *mut Runtime) as usize as u32;
                let raw = unsafe {
                    crate::host::call_compiled_fast(
                        fast_table_slot,
                        fast_arity,
                        rt_ptr,
                        env_raw,
                        eff_this_bits,
                        item.to_bits(),
                        JsValue::from_i64(i as i64).to_bits(),
                        arr_val_bits,
                    )
                };
                if raw == crate::value::V_EMPTY {
                    status = 1;
                    break;
                }
                on_result(self, i, item, JsValue::from_bits(raw));
                continue;
            }
            #[cfg(not(target_arch = "wasm32"))]
            let _ = (fast_table_slot, fast_arity, eff_this_bits, arr_val_bits);
            self.shadow.set(arg0_slot, item);
            self.shadow.set(arg1_slot, JsValue::from_i64(i as i64));
            self.shadow.set(ret_slot, JsValue::UNDEFINED);
            let rt_ptr = (self as *mut Runtime) as usize as u32;
            // SAFETY: `rt_ptr` points to this dormant `Runtime`, `table_slot` is a
            // validated compiled JS function, and all args/this/ret/cb/env are rooted.
            status = unsafe {
                call_compiled_js(
                    table_slot,
                    rt_ptr,
                    ret_slot as u32,
                    this_slot as u32,
                    arg0_slot as u32,
                    3,
                    env_raw,
                )
            };
            if status != 0 {
                break;
            }
            let out_v = self.shadow.get(ret_slot);
            on_result(self, i, item, out_v);
        }

        self.call_depth -= 1;
        self.active_scripts.pop();
        if pushed_nt {
            self.new_target_stack.pop();
        }
        self.shadow.pop_to(saved_sp);
        if status == 0 { Ok(true) } else { Err(JsThrow) }
    }

    /// Direct zero-alloc fast path used by `js_rt_call` when the callee is a
    /// non-generator compiled JS function whose `callee`, `this`, and `args`
    /// already reside in the caller's rooted `ShadowStack` frame.
    #[inline(always)]
    #[allow(clippy::too_many_arguments)]
    pub fn call_compiled_from_shadow(
        &mut self,
        script_id: u32,
        table_slot: u32,
        env: Option<GcRef>,
        is_strict: bool,
        is_arrow: bool,
        callee_slot: u32,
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
        let pushed_script = self.active_scripts.last().copied() != Some(script_id);
        if self.unoptimized_scripts != 0 && script_id >= crate::compiler::NUM_AOT_NODE_BUNDLES {
            if pushed_script {
                let is_cross_entry = self.active_scripts.last().is_some_and(|&caller_sid| {
                    caller_sid >= crate::compiler::NUM_AOT_NODE_BUNDLES
                        && !self.active_scripts.contains(&script_id)
                });
                self.maybe_tier_up_script(script_id, is_cross_entry, 1);
            } else {
                let sample = self.tier_up_sample.wrapping_add(1);
                self.tier_up_sample = sample;
                if (sample & 255) == 0 {
                    self.maybe_tier_up_script(script_id, false, 256);
                }
            }
        }
        let saved_sp = self.shadow.sp();
        let eff_this_slot = if !is_strict && !is_arrow && !this_arg.is_object() {
            let boxed_this = self.bind_sloppy_this(this_arg);
            let Some(s) = self.shadow.push(boxed_this) else {
                self.throw_range_error("Maximum call stack size exceeded");
                return 1;
            };
            s as u32
        } else {
            this_slot
        };
        // Reuse `dst` directly as `ret_slot` whenever it does not alias `callee_slot`,
        // `eff_this_slot`, or `args_base..args_base+argc`. Keeping `callee_slot`
        // untouched also keeps `callee` (and its captured `env`) GC-rooted without
        // pushing an extra shadow slot.
        let direct_dst = dst != callee_slot
            && dst != eff_this_slot
            && (dst < args_base || dst >= args_base.wrapping_add(argc));
        let ret_slot = if direct_dst {
            self.shadow.set(dst as usize, JsValue::UNDEFINED);
            dst
        } else {
            let Some(s) = self.shadow.push(JsValue::UNDEFINED) else {
                self.shadow.pop_to(saved_sp);
                self.throw_range_error("Maximum call stack size exceeded");
                return 1;
            };
            if let Some(env_gcref) = env
                && self.shadow.push(JsValue::from_env(env_gcref)).is_none()
            {
                self.shadow.pop_to(saved_sp);
                self.throw_range_error("Maximum call stack size exceeded");
                return 1;
            }
            s as u32
        };
        if !is_arrow {
            self.new_target_stack.push(JsValue::UNDEFINED);
        }
        if pushed_script {
            self.active_scripts.push(script_id);
        }
        self.call_depth += 1;
        let env_ref = env.map_or(u32::MAX, |r| r.0);
        let rt_ptr = (self as *mut Runtime) as usize as u32;
        // SAFETY: `rt_ptr` points to this dormant `Runtime`, `table_slot` is a
        // validated compiled JS function, and `ret_slot`, `eff_this_slot`,
        // `args_base..args_base+argc`, and `env` (via `callee_slot` or shadow push)
        // are all GC-rooted on `self.shadow`.
        let status = unsafe {
            call_compiled_js(
                table_slot,
                rt_ptr,
                ret_slot,
                eff_this_slot,
                args_base,
                argc,
                env_ref,
            )
        };
        self.call_depth -= 1;
        if pushed_script {
            self.active_scripts.pop();
        }
        if !is_arrow {
            self.new_target_stack.pop();
        }
        if !direct_dst && status == 0 {
            let v = self.shadow.get(ret_slot as usize);
            self.shadow.set(dst as usize, v);
        }
        self.shadow.pop_to(saved_sp);
        status
    }

    pub fn invoke_compiled(
        &mut self,
        script_id: u32,
        table_slot: u32,
        this_arg: JsValue,
        args: &[JsValue],
        env: Option<GcRef>,
    ) -> JsResult<JsValue> {
        if self.unoptimized_scripts != 0 && script_id >= crate::compiler::NUM_AOT_NODE_BUNDLES {
            self.maybe_tier_up_script(script_id, false, 1);
        }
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
    /// Direct result of stepping an ES6 Generator state machine without
    /// allocating an intermediate `{ value, done }` iterator result object.
    pub(crate) fn resume_generator_step(
        &mut self,
        gen_ref: GcRef,
        gen_val: JsValue,
        kind: GenResumeKind,
        arg_val: JsValue,
    ) -> JsResult<GenStepOutcome> {
        let (status, script_id, table_slot, outer_env, init_args) =
            match &self.heap.get_object(gen_ref).kind {
                ObjectKind::Generator(g) => (
                    g.status,
                    g.script_id,
                    g.table_slot,
                    g.outer_env,
                    if g.status == GenStatus::SuspendedStart && !g.args.is_empty() {
                        Some(g.args.clone())
                    } else {
                        None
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
                    GenResumeKind::Next => Ok(GenStepOutcome::Done(JsValue::UNDEFINED)),
                    GenResumeKind::Return => Ok(GenStepOutcome::Done(arg_val)),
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
                    return Ok(GenStepOutcome::Done(arg_val));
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

        let args_slice: &[JsValue] = init_args.as_deref().unwrap_or(&[]);
        self.new_target_stack.push(JsValue::UNDEFINED);
        let call_res = self.invoke_compiled(script_id, table_slot, gen_val, args_slice, outer_env);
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
                            if !g.args.is_empty() {
                                g.args.clear();
                            }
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
                    Ok(GenStepOutcome::RawResult(out_val))
                } else if did_yield {
                    Ok(GenStepOutcome::Yielded(out_val))
                } else {
                    Ok(GenStepOutcome::Done(out_val))
                }
            }
        }
    }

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
        match self.resume_generator_step(gen_ref, gen_val, kind, arg_val)? {
            GenStepOutcome::Yielded(v) => self.alloc_iter_result(v, false),
            GenStepOutcome::Done(v) => self.alloc_iter_result(v, true),
            GenStepOutcome::RawResult(obj) => Ok(obj),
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
    use crate::gc::DICT_MODE_THRESHOLD;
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
    fn json_parse_deep_malformed_shadow_stack_invariance_and_proto() {
        let mut rt = Runtime::new();
        let malformed_cases = [
            format!("{}{{", "[".repeat(120)),
            format!("{}x", "{\"a\":".repeat(127)),
            format!("{}1", "[".repeat(128)),
            format!("{}{}", "[".repeat(256), "]".repeat(256)),
            format!("{}[1,2,3,\"hello\",", "{\"k\":".repeat(64)),
        ];
        let base_sp = rt.shadow.sp();
        for case in &malformed_cases {
            assert!(json::parse(&mut rt, case).is_err());
            let exc = rt.take_exception();
            assert!(
                rt.format_display(exc).contains("SyntaxError"),
                "expected SyntaxError for malformed JSON"
            );
            assert_eq!(
                rt.shadow.sp(),
                base_sp,
                "shadow stack must unwind completely on JSON.parse error"
            );
            rt.gc_collect();
        }

        // Subsequent valid parse + __proto__ own-data-property safety.
        let parsed = json::parse(&mut rt, r#"{"__proto__":{"polluted":true},"ok":[1,2]}"#).unwrap();
        let obj_ref = parsed.as_object_ref().unwrap();
        let sym_proto = rt.interner.intern("__proto__");
        assert!(
            rt.heap
                .get_object(obj_ref)
                .lookup_prop(&rt.shapes, sym_proto)
                .is_some(),
            "__proto__ must be defined as an own data property"
        );
        let sym_polluted = rt.interner.intern("polluted");
        let obj_proto_val = JsValue::from_object(rt.intrinsics.object_proto);
        assert!(
            rt.get_property_sym(obj_proto_val, sym_polluted)
                .unwrap()
                .is_undefined(),
            "Object.prototype must not be polluted"
        );
        assert_eq!(rt.shadow.sp(), base_sp);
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

    #[test]
    fn delazified_script_uses_library_tier_up_weight() {
        let mut rt = Runtime::new();
        let make_script = |is_delazified: bool| CompiledScript {
            mod_id: 1,
            funcs: Vec::new(),
            const_strings: Vec::new(),
            const_syms: Vec::new(),
            const_shapes: Vec::new(),
            prop_ics: Vec::new(),
            fast_ics: Vec::new(),
            const_bigints: Vec::new(),
            template_sites: Vec::new(),
            env_metas: Vec::new(),
            import_cells: Vec::new(),
            import_names: Vec::new(),
            import_namespaces: Vec::new(),
            import_ns_names: Vec::new(),
            module_meta: None,
            module_specifier: None,
            hotness: 0,
            tier_up_threshold: 262_144,
            wasm_bytes: 2048,
            lazy_source: None,
            lazy_funcs: Vec::new(),
            is_delazified,
        };
        rt.register_script(10, make_script(false));
        rt.register_script(11, make_script(true));
        rt.inc_unoptimized_scripts();
        rt.inc_unoptimized_scripts();

        // Small standalone script fast-promotes on 4 cross-entries (4 * 65_536).
        for _ in 0..4 {
            rt.maybe_tier_up_script(10, true, 1);
        }
        assert_eq!(rt.scripts[10].as_ref().unwrap().hotness, u32::MAX);

        // Delazified child script from a larger parent uses library weight (256),
        // avoiding spurious Cranelift compiles on cold harness calls while still
        // promoting once genuinely hot.
        for _ in 0..100 {
            rt.maybe_tier_up_script(11, true, 1);
        }
        assert_eq!(rt.scripts[11].as_ref().unwrap().hotness, 100 * 256);
        assert!(rt.scripts[11].as_ref().unwrap().hotness < 262_144);
    }
}
