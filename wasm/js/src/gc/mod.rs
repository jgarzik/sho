//! Guest-managed tracing mark-sweep garbage collector, linear-memory shadow
//! root stack, hidden-class object shapes, and heap object representations.
//!
//! Collects cyclic object, array, prototype, closure-environment, `Map`, and
//! `Set` graphs deterministically with zero `Rc`/`RefCell` leaks.

mod arena;
mod array;
mod native_fn;
mod object;
mod shape;

pub use arena::ShadowStack;
pub use array::{
    ARRAY_ELEM_BOXED, ARRAY_ELEM_F64, ARRAY_ELEM_I32, JsArray, JsArrayIter, JsSlotVec,
};
pub use native_fn::{
    ArrayFn, BuiltinFn, BuiltinMeta, CollectionFn, DateFn, FunctionSymbolFn, IteratorFn, NativeFn,
    NumberMathFn, ObjectFn, PromiseFn, ProxyReflectFn, RegExpFn, ShadowRealmFn, StringFn,
    TypedArrayFn, WasmFn, WeakRefFn,
};
pub use object::{
    AbBytes, ArrayBufferData, AsyncContextSnapshot, AsyncContextState, AsyncFrameData,
    AsyncFromSyncIterData, AsyncGenRequest, AsyncGenState, AsyncGeneratorData, BoundFnData,
    BuiltinIterator, COLLECTION_BUCKET_EMPTY, COLLECTION_BUCKET_TOMBSTONE, CompiledFnData,
    DataViewData, ENV_OFF_GC_BARRIER, ENV_OFF_SLOTS_PTR, ENV_SLOT_SHIFT, FAST_BUILTIN_INVALID,
    FAST_IC_ENTRIES_BYTES, FAST_IC_ENTRY_STRIDE, FAST_IC_KIND_MODULE_GETTER, FAST_IC_KIND_OWN_DATA,
    FAST_IC_KIND_PROTO_DATA, FAST_IC_KIND_PROTO_GETTER, FAST_IC_KIND_SET_TRANSITION,
    FAST_IC_NS_RECEIVER_BIT, FAST_IC_OFF_HOLDER_REF, FAST_IC_OFF_PROTO_EPOCH,
    FAST_IC_OFF_PROTO_REF, FAST_IC_OFF_SHAPE, FAST_IC_OFF_SLOT_KIND, FAST_IC_SHAPE_PROTO_BIT,
    FAST_IC_STRIDE, FUNC_TAG_COMPILED, FinalizationCell, FinalizationRegistryData,
    GLOBAL_LEX_CELL_STRIDE, GLOBAL_LEX_CONST, GLOBAL_LEX_LET, GLOBAL_LEX_OFF_FLAGS,
    GLOBAL_LEX_OFF_VAL, GLOBAL_LEX_UNDECLARED, GenResumeKind, GenStatus, GeneratorData,
    GlobalLexCell, INLINE_PROP_SLOTS, IterKind, IteratorHelperData, IteratorHelperKind,
    IteratorHelperState, JsEnv, JsFunction, JsObject, MapData, OBJ_FLAGS_WRITABLE_ARRAY,
    OBJ_KIND_ARRAY, OBJ_KIND_FUNCTION, OBJ_KIND_MAP, OBJ_KIND_MAX_PROTO_CACHEABLE,
    OBJ_KIND_PROMISE, OBJ_KIND_SET, OBJ_KIND_TYPED_ARRAY, OBJ_OFF_ARRAY_CAP,
    OBJ_OFF_ARRAY_ELEM_KIND, OBJ_OFF_ARRAY_LEN, OBJ_OFF_ARRAY_PTR, OBJ_OFF_EXTENSIBLE,
    OBJ_OFF_FLAGS_U32, OBJ_OFF_FN_ENV_RAW, OBJ_OFF_FN_FAST_ARITY, OBJ_OFF_FN_FAST_TABLE_SLOT,
    OBJ_OFF_FN_FLAGS, OBJ_OFF_FN_SCRIPT_ID, OBJ_OFF_FN_TABLE_SLOT, OBJ_OFF_FROZEN_ELEMENTS,
    OBJ_OFF_FUNC_TAG, OBJ_OFF_GC_BARRIER, OBJ_OFF_IS_PROTO, OBJ_OFF_KIND_TAG, OBJ_OFF_PROTO_RAW,
    OBJ_OFF_SHAPE, OBJ_OFF_SLOTS_HEAP_PTR, OBJ_OFF_SLOTS_INLINE, OBJ_OFF_SLOTS_LEN,
    OBJ_OFF_TA_DATA_PTR, OBJ_OFF_TA_KIND, OBJ_OFF_TA_LIVE_LEN, OBJ_SLOT_SHIFT, ObjectKind,
    PrivateKind, PrivateNameData, PrivateStorage, PromiseAllElementData, PromiseCombinatorMode,
    PromiseData, PromiseFinallyThunkData, PromiseReaction, PromiseState, PromiseTarget, PropSlots,
    ProxyData, RT_OFF_CALL_DEPTH, RT_OFF_ENVS_PTR, RT_OFF_FAST_ARRAY_PROTO,
    RT_OFF_FAST_CALL_DISABLED, RT_OFF_FAST_MAP_PROTO, RT_OFF_FAST_MATH_IMUL_FN,
    RT_OFF_FAST_MATH_VALID, RT_OFF_FAST_PROMISE_PROTO, RT_OFF_FAST_SET_PROTO,
    RT_OFF_FAST_STRING_VALID, RT_OFF_FAST_TA_VALID, RT_OFF_FUNC_TABLE_PTR, RT_OFF_GLOBAL_LEX_LEN,
    RT_OFF_GLOBAL_LEX_PTR, RT_OFF_GLOBAL_OBJ, RT_OFF_IC_TABLE_PTR, RT_OFF_OBJECTS_PTR,
    RT_OFF_PROTO_EPOCH, RT_OFF_SCRIPT_FAST_OK_PTR, RT_OFF_STRINGS_PTR, RegExpData,
    RegExpStringIterData, STR_OFF_IS_UTF16, STR_OFF_LEN, STR_OFF_PTR, STR_SLOT_SHIFT, SetData,
    SharedArrayBufferData, SuspendKind, TypedArrayData, TypedArrayKind, WasmExportFnData, WeakKey,
};
pub use shape::{DICT_MODE_THRESHOLD, DictProps, PropertyAttrs, Shape, ShapeProp, ShapeTable};

use crate::bigint::JsBigInt;
use crate::js_string::JsString;
use crate::value::{GcRef, GcRoot, JsValue};

use arena::{
    EnvArena, EnvArenaSlot, ObjectArena, ObjectArenaSlot, StringArena, StringArenaSlot, TypedArena,
};

/// Fixed capacity of the 8-byte-aligned linear-memory shadow root stack
/// (`16_384 * 8 = 128 KiB`). Because the backing buffer never reallocates,
/// compiled WASM functions cache its linear-memory base address in their
/// prologue for direct inline slot loads/stores while keeping every live
/// value precisely GC-rooted.
pub const SHADOW_STACK_CAPACITY: usize = 16_384;

/// Young-generation object count triggering a fast minor nursery collection.
const MINOR_GC_THRESHOLD: usize = 8_192;

/// Young-generation byte-allocation trigger for minor GC so large string/buffer
/// loops reclaim dead allocations promptly even when object count stays low.
const MINOR_GC_BYTES_THRESHOLD: usize = 2 * 1024 * 1024;

/// Minimum tenured-object count before a full major mark-sweep triggers.
const MAJOR_GC_MIN_THRESHOLD: usize = 32_768;

/// Cumulative tenured/live byte growth trigger for major GC (matches the 4 MiB
/// linear-memory budget so multi-megabyte string/buffer promotion loops never
/// exceed tight guest memory caps).
const MAJOR_GC_BYTES_THRESHOLD: usize = 4 * 1024 * 1024;

/// Number of minor collections between periodic major-GC upgrades when tenured
/// weak containers (`WeakMap`/`WeakSet`/`WeakRef`/`FinalizationRegistry`) are
/// present, bounding tenured weak-target reclamation without degrading nursery
/// throughput into back-to-back full collections.
const WEAK_MAJOR_GC_MINOR_INTERVAL: u64 = 16;

#[inline]
fn is_weak_container(kind: &ObjectKind) -> bool {
    matches!(
        kind,
        ObjectKind::WeakMap(_)
            | ObjectKind::WeakSet(_)
            | ObjectKind::WeakRef(_)
            | ObjectKind::FinalizationRegistry(_)
    )
}

/// Generational dense typed-arena tracing mark-sweep garbage collector.
///
/// Newly allocated slots enter the nursery (`gc_old == false`) and are tracked
/// in per-arena `young_*` lists. Minor collections trace only young roots and
/// old->young edges recorded by the write barrier (`remembered_*`), sweeping
/// strictly young slots in O(nursery) time without scanning tenured builtins.
/// Surviving young slots promote to the tenured generation (`gc_old == true`,
/// `gc_barrier == 1`); major collections perform full mark-sweep across all arenas.
#[repr(C)]
pub struct Heap {
    objects: ObjectArena,
    envs: EnvArena,
    strings: StringArena,
    bigints: TypedArena<JsBigInt>,
    accessors: TypedArena<(JsValue, JsValue)>,
    young_objects: Vec<u32>,
    young_envs: Vec<u32>,
    young_strings: Vec<u32>,
    young_bigints: Vec<u32>,
    young_accessors: Vec<u32>,
    remembered_objects: Vec<GcRef>,
    remembered_envs: Vec<GcRef>,
    remembered_accessors: Vec<GcRef>,
    /// Value-level write-barrier log for O(1) incremental recording of young
    /// refs written into large tenured containers (`Map`, `Set`, `Array`)
    /// without rescanning the entire container on every minor GC.
    remembered_roots: Vec<GcRoot>,
    /// Tenured weak containers (`WeakMap`/`WeakSet`/`WeakRef`/`FinalizationRegistry`)
    /// checked during minor GC for ephemeron liveness and dead-young pruning.
    old_weak_objects: Vec<GcRef>,
    /// Set when `ClearKeptObjects` drops previously pinned weak targets so the
    /// next scheduled collection upgrades to major and reclaims any tenured ones.
    old_weak_dirty: bool,
    /// Tenured `HostObject`s traced during minor GC via `HostClassOps::trace`.
    old_host_objects: Vec<GcRef>,
    old_live_count: usize,
    major_gc_threshold: usize,
    young_bytes: usize,
    old_bytes_since_major: usize,
    /// True iff the most recent collection freed at least one `is_proto` object
    /// (requiring `Runtime::bump_proto_epoch()` to keep prototype ICs ABA-safe).
    pub last_freed_any_proto: bool,
    /// When true (or compiled with `--features gc-stress`), `should_collect()`
    /// triggers a collection on every uninhibited allocation check (alternating
    /// minor and major) to surface missing roots or write barriers deterministically.
    pub gc_stress: bool,
    pub collections: u64,
    pub minor_collections: u64,
    pub major_collections: u64,
    minor_collections_since_major: u64,
    pub total_allocated: u64,
    /// `ShadowRealm` IDs swept during GC, awaiting drop of their child `Runtime`.
    pub dead_shadow_realms: Vec<u32>,
    /// `(realm_id, export_slot)` pairs for swept `WrappedRealmFn` wrappers.
    pub dead_wrapped_child_fns: Vec<(u32, u32)>,
    /// `export_slot`s in the parent realm for swept `ParentRealmFn` wrappers.
    pub dead_wrapped_parent_fns: Vec<u32>,
    /// Live `FinalizationRegistry` objects that had one or more cells cleared during GC.
    pub pending_finalization_registries: Vec<GcRef>,
    /// Unreachable `HostObject`s swept during GC, awaiting class finalizers.
    pub dead_host_objects: Vec<crate::ext::HostObjectData>,
    /// `cb_id`s for JS import callbacks owned by swept `WebAssembly.Instance`s.
    pub dead_wasm_import_callbacks: Vec<u32>,
    /// Recycled `Box<PromiseData>` frames reclaimed during GC sweep to avoid
    /// `dlmalloc` churn on short-lived promise chains.
    #[allow(clippy::vec_box)]
    promise_pool: Vec<Box<PromiseData>>,
    /// Per-heap RegExp handle store (ZST on `wasm32`, isolated `RegExpStore` on native).
    pub regexp: crate::regexp_bridge::RegExpEngine,
}

impl Default for Heap {
    fn default() -> Self {
        Self::new()
    }
}

#[derive(Clone, Copy)]
enum MarkWork {
    Object(GcRef),
    Env(GcRef),
}

impl Heap {
    pub fn new() -> Self {
        Self {
            objects: ObjectArena::with_capacity(256),
            envs: EnvArena::with_capacity(64),
            strings: StringArena::with_capacity(128),
            bigints: TypedArena::with_capacity(16),
            accessors: TypedArena::with_capacity(32),
            young_objects: Vec::with_capacity(256),
            young_envs: Vec::with_capacity(64),
            young_strings: Vec::with_capacity(128),
            young_bigints: Vec::new(),
            young_accessors: Vec::new(),
            remembered_objects: Vec::new(),
            remembered_envs: Vec::new(),
            remembered_accessors: Vec::new(),
            remembered_roots: Vec::new(),
            old_weak_objects: Vec::new(),
            old_weak_dirty: false,
            old_host_objects: Vec::new(),
            old_live_count: 0,
            major_gc_threshold: MAJOR_GC_MIN_THRESHOLD,
            young_bytes: 0,
            old_bytes_since_major: 0,
            last_freed_any_proto: false,
            gc_stress: cfg!(feature = "gc-stress"),
            collections: 0,
            minor_collections: 0,
            major_collections: 0,
            minor_collections_since_major: 0,
            total_allocated: 0,
            dead_shadow_realms: Vec::new(),
            dead_wrapped_child_fns: Vec::new(),
            dead_wrapped_parent_fns: Vec::new(),
            pending_finalization_registries: Vec::new(),
            dead_host_objects: Vec::new(),
            dead_wasm_import_callbacks: Vec::new(),
            promise_pool: Vec::new(),
            regexp: crate::regexp_bridge::RegExpEngine::new(),
        }
    }

    #[inline]
    pub fn take_promise_data(&mut self) -> Box<PromiseData> {
        if let Some(mut p) = self.promise_pool.pop() {
            p.reset_pending();
            p
        } else {
            Box::new(PromiseData {
                state: PromiseState::Pending,
                result: JsValue::UNDEFINED,
                first_fulfill: None,
                first_reject: None,
                fulfill_reactions: Vec::new(),
                reject_reactions: Vec::new(),
                handled: false,
            })
        }
    }

    #[inline]
    pub fn live_count(&self) -> usize {
        self.objects.live_count
            + self.strings.live_count
            + self.envs.live_count
            + self.bigints.live_count
            + self.accessors.live_count
    }

    #[cfg(test)]
    pub fn iter_live_objects(&self) -> impl Iterator<Item = &JsObject> {
        self.objects
            .slots
            .iter()
            .filter(|s| s.val.gc_live)
            .map(|s| &s.val)
    }

    fn compute_ta_cache(
        buf_info: Option<(*mut u8, usize)>,
        kind: TypedArrayKind,
        byte_offset: usize,
        length: usize,
        auto_length: bool,
    ) -> (*mut u8, u32) {
        let Some((base_ptr, buf_len)) = buf_info else {
            return (core::ptr::null_mut(), 0);
        };
        if byte_offset > buf_len {
            return (core::ptr::null_mut(), 0);
        }
        let elem_size = kind.elem_size();
        let live = if auto_length {
            (buf_len - byte_offset) / elem_size
        } else {
            match length
                .checked_mul(elem_size)
                .and_then(|bl| byte_offset.checked_add(bl))
            {
                Some(end) if end <= buf_len => length,
                _ => return (core::ptr::null_mut(), 0),
            }
        };
        if live == 0 {
            return (core::ptr::null_mut(), 0);
        }
        // SAFETY: `byte_offset < buf_len` because `live > 0` and `byte_offset + live * elem_size <= buf_len`.
        let ptr = unsafe { base_ptr.add(byte_offset) };
        (ptr, live as u32)
    }

    /// Builds an inline [`TypedArrayData`] with freshly synchronized cached
    /// `(data_ptr, live_len)` from its backing buffer `buffer`.
    pub fn make_typed_array_data(
        &mut self,
        buffer: GcRef,
        kind: TypedArrayKind,
        byte_offset: usize,
        length: usize,
        auto_length: bool,
    ) -> TypedArrayData {
        let buf_info = match &mut self.get_object_mut(buffer).kind {
            ObjectKind::ArrayBuffer(ab) if !ab.detached => {
                Some((ab.data.as_mut_ptr(), ab.data.len()))
            }
            ObjectKind::SharedArrayBuffer(sab) => Some((sab.data.as_mut_ptr(), sab.data.len())),
            _ => None,
        };
        let (data_ptr, live_len) =
            Self::compute_ta_cache(buf_info, kind, byte_offset, length, auto_length);
        TypedArrayData {
            data_ptr,
            live_len,
            buffer,
            byte_offset,
            length,
            kind,
            auto_length,
        }
    }

    /// Refreshes cached `(data_ptr, live_len)` on every live `TypedArray` view
    /// backed by `buf_ref`. Must be called after every `ArrayBuffer` detach,
    /// transfer, or resize and every `SharedArrayBuffer` grow.
    pub fn sync_typed_array_views(&mut self, buf_ref: GcRef) {
        let buf_info = match &mut self.get_object_mut(buf_ref).kind {
            ObjectKind::ArrayBuffer(ab) if !ab.detached => {
                Some((ab.data.as_mut_ptr(), ab.data.len()))
            }
            ObjectKind::SharedArrayBuffer(sab) => Some((sab.data.as_mut_ptr(), sab.data.len())),
            _ => None,
        };
        for slot in &mut self.objects.slots {
            if slot.val.gc_live
                && let ObjectKind::TypedArray(ta) = &mut slot.val.kind
                && ta.buffer == buf_ref
            {
                let (ptr, len) = Self::compute_ta_cache(
                    buf_info,
                    ta.kind,
                    ta.byte_offset,
                    ta.length,
                    ta.auto_length,
                );
                ta.data_ptr = ptr;
                ta.live_len = len;
            }
        }
    }

    #[inline]
    pub fn young_count(&self) -> usize {
        self.young_objects.len()
            + self.young_strings.len()
            + self.young_envs.len()
            + self.young_bigints.len()
            + self.young_accessors.len()
    }

    #[inline]
    fn needs_major_gc_immediate(&self) -> bool {
        self.old_live_count >= self.major_gc_threshold
            || self.old_bytes_since_major >= MAJOR_GC_BYTES_THRESHOLD
            || self.old_bytes_since_major.saturating_add(self.young_bytes)
                >= MAJOR_GC_BYTES_THRESHOLD
    }

    #[inline]
    pub fn should_collect(&self) -> bool {
        self.gc_stress
            || self.young_count() >= MINOR_GC_THRESHOLD
            || self.young_bytes >= MINOR_GC_BYTES_THRESHOLD
            || self.needs_major_gc_immediate()
    }

    #[inline]
    pub fn mark_weak_dirty(&mut self) {
        self.old_weak_dirty = true;
    }

    #[inline]
    pub fn needs_major_gc(&self) -> bool {
        if self.gc_stress && (self.collections % 4 == 3) {
            return true;
        }
        if !self.old_weak_objects.is_empty()
            && (self.old_weak_dirty
                || self.minor_collections_since_major >= WEAK_MAJOR_GC_MINOR_INTERVAL)
        {
            return true;
        }
        self.needs_major_gc_immediate()
    }

    /// Charges heap growth (e.g. pushing elements into a live `Array`) toward the
    /// major-GC byte budget so repeated container growth reclaims garbage promptly
    /// without double-counting against `young_bytes`.
    #[inline]
    pub fn charge_bytes(&mut self, bytes: usize) {
        self.old_bytes_since_major = self.old_bytes_since_major.saturating_add(bytes);
    }

    #[inline]
    pub fn alloc_string(&mut self, s: impl Into<JsString>) -> GcRef {
        let s = s.into();
        let bytes = s
            .utf16_len()
            .saturating_mul(if s.is_ascii() { 1 } else { 2 });
        self.young_bytes = self.young_bytes.saturating_add(bytes);
        self.total_allocated += 1;
        let r = self.strings.alloc(s);
        self.young_strings.push(r.0);
        r
    }

    #[inline]
    pub fn alloc_bigint(&mut self, b: JsBigInt) -> GcRef {
        self.total_allocated += 1;
        let r = self.bigints.alloc(b);
        self.young_bigints.push(r.0);
        r
    }

    #[inline]
    pub fn alloc_object(&mut self, obj: JsObject) -> GcRef {
        match &obj.kind {
            ObjectKind::Array(elems) => {
                self.young_bytes = self.young_bytes.saturating_add(elems.len() * 8);
            }
            ObjectKind::ArrayBuffer(ab) => {
                self.young_bytes = self.young_bytes.saturating_add(ab.data.len());
            }
            ObjectKind::SharedArrayBuffer(sab) => {
                self.young_bytes = self.young_bytes.saturating_add(sab.data.len());
            }
            ObjectKind::WasmTable(t) => {
                self.young_bytes = self.young_bytes.saturating_add(t.elements.len() * 8);
            }
            ObjectKind::ShadowRealm(_) => {
                // Account for the owned child `Box<Runtime>` native footprint so
                // loops creating ephemeral `ShadowRealm`s trigger GC promptly.
                self.young_bytes = self.young_bytes.saturating_add(512 * 1024);
                self.old_bytes_since_major = self.old_bytes_since_major.saturating_add(512 * 1024);
            }
            _ => {}
        }
        if let Some(p) = obj.proto() {
            let p_obj = self.objects.get_mut(p);
            if !p_obj.is_proto {
                p_obj.is_proto = true;
            }
        }
        self.total_allocated += 1;
        let r = self.objects.alloc(obj);
        self.young_objects.push(r.0);
        r
    }

    #[inline]
    pub fn alloc_env(&mut self, env: JsEnv) -> GcRef {
        self.total_allocated += 1;
        let r = self.envs.alloc(env);
        self.young_envs.push(r.0);
        r
    }

    #[inline]
    pub fn alloc_accessor(&mut self, getter: JsValue, setter: JsValue) -> GcRef {
        self.total_allocated += 1;
        let r = self.accessors.alloc((getter, setter));
        self.young_accessors.push(r.0);
        r
    }

    /// Records an old-generation object mutation in the generational remembered
    /// set (invoked by compiled WASM write barriers on `obj.gc_barrier != 0`).
    #[inline]
    pub fn record_old_object_write(&mut self, r: GcRef) {
        if let Some(obj) = self.objects.get_opt_mut(r)
            && obj.gc_barrier != 0
        {
            obj.gc_barrier = 0;
            self.remembered_objects.push(r);
        }
    }

    /// Records an old-generation `JsEnv` mutation in the generational remembered
    /// set (invoked by compiled WASM write barriers on `env.gc_barrier != 0`).
    #[inline]
    pub fn record_old_env_write(&mut self, r: GcRef) {
        if let Some(env) = self.envs.get_opt_mut(r)
            && env.gc_barrier != 0
        {
            env.gc_barrier = 0;
            self.remembered_envs.push(r);
        }
    }

    #[inline]
    pub fn is_object_live(&self, r: GcRef) -> bool {
        self.objects.is_live(r)
    }

    #[inline]
    pub fn is_object_old(&self, r: GcRef) -> bool {
        self.objects.get_opt(r).is_some_and(|o| o.gc_old)
    }

    #[inline]
    pub fn is_string_live(&self, r: GcRef) -> bool {
        self.strings.is_live(r)
    }

    #[inline]
    pub fn is_env_live(&self, r: GcRef) -> bool {
        self.envs.is_live(r)
    }

    #[inline]
    pub fn is_bigint_live(&self, r: GcRef) -> bool {
        self.bigints.is_live(r)
    }

    #[inline]
    pub fn is_accessor_live(&self, r: GcRef) -> bool {
        self.accessors.is_live(r)
    }

    #[inline]
    pub fn get_string(&self, r: GcRef) -> &JsString {
        self.strings.get(r)
    }

    #[inline]
    pub fn get_bigint(&self, r: GcRef) -> &JsBigInt {
        self.bigints.get(r)
    }

    #[inline]
    pub fn get_object(&self, r: GcRef) -> &JsObject {
        self.objects.get(r)
    }

    #[inline]
    pub fn get_object_mut(&mut self, r: GcRef) -> &mut JsObject {
        let obj = self.objects.get_mut(r);
        if obj.gc_barrier != 0 {
            obj.gc_barrier = 0;
            self.remembered_objects.push(r);
        }
        obj
    }

    /// Returns mutable access to an object WITHOUT arming the coarse
    /// whole-object remembered set. Callers that write new `JsValue` references
    /// into a tenured container MUST call [`Heap::remember_value`] for each
    /// written value when [`Heap::is_object_old`] is true.
    #[inline]
    pub fn get_object_mut_unbarriered(&mut self, r: GcRef) -> &mut JsObject {
        self.objects.get_mut(r)
    }

    #[inline]
    fn is_root_old(&self, root: GcRoot) -> bool {
        match root {
            GcRoot::Object(r) => self.objects.is_old(r),
            GcRoot::String(r) => self.strings.is_old(r),
            GcRoot::Env(r) => self.envs.is_old(r),
            GcRoot::BigInt(r) => self.bigints.is_old(r),
            GcRoot::Accessor(r) => self.accessors.is_old(r),
        }
    }

    /// Value-level generational write barrier: records a young GC reference
    /// written into a tenured container in O(1) without rescanning the whole
    /// container during minor GC.
    #[inline]
    pub fn remember_value(&mut self, val: JsValue) {
        if let Some(root) = val.as_gc_root()
            && !self.is_root_old(root)
        {
            self.remembered_roots.push(root);
        }
    }

    /// Value-level generational write barrier for a slice of values written
    /// into a container when `is_old` is true.
    #[inline]
    pub fn remember_values_if_old(&mut self, is_old: bool, vals: &[JsValue]) {
        if is_old {
            for &v in vals {
                self.remember_value(v);
            }
        }
    }

    #[inline]
    pub fn get_env(&self, r: GcRef) -> &JsEnv {
        self.envs.get(r)
    }

    #[inline]
    pub fn get_env_mut(&mut self, r: GcRef) -> &mut JsEnv {
        let env = self.envs.get_mut(r);
        if env.gc_barrier != 0 {
            env.gc_barrier = 0;
            self.remembered_envs.push(r);
        }
        env
    }

    #[inline]
    pub fn get_accessor(&self, r: GcRef) -> (JsValue, JsValue) {
        *self.accessors.get(r)
    }

    #[inline]
    pub fn set_accessor(&mut self, r: GcRef, new_getter: JsValue, new_setter: JsValue) {
        if self.accessors.needs_remember(r) {
            self.remembered_accessors.push(r);
        }
        *self.accessors.get_mut(r) = (new_getter, new_setter);
    }

    /// Returns all currently live `HostObjectData` entries in the heap (used on `Runtime::drop`).
    pub fn collect_live_host_objects(&self) -> Vec<crate::ext::HostObjectData> {
        let mut out = Vec::new();
        for slot in &self.objects.slots {
            if slot.val.gc_live
                && let ObjectKind::HostObject(data) = slot.val.kind
            {
                out.push(data);
            }
        }
        out
    }

    #[inline]
    fn is_root_live(&self, root: GcRoot) -> bool {
        match root {
            GcRoot::Object(r) => self.objects.is_live(r),
            GcRoot::String(r) => self.strings.is_live(r),
            GcRoot::Env(r) => self.envs.is_live(r),
            GcRoot::BigInt(r) => self.bigints.is_live(r),
            GcRoot::Accessor(r) => self.accessors.is_live(r),
        }
    }

    #[inline]
    fn is_root_marked(&self, root: GcRoot) -> bool {
        match root {
            GcRoot::Object(r) => self.objects.is_marked(r),
            GcRoot::String(r) => self.strings.is_marked(r),
            GcRoot::Env(r) => self.envs.is_marked(r),
            GcRoot::BigInt(r) => self.bigints.is_marked(r),
            GcRoot::Accessor(r) => self.accessors.is_marked(r),
        }
    }

    #[inline]
    fn mark_root(&mut self, root: GcRoot, worklist: &mut Vec<MarkWork>) -> bool {
        if self.gc_stress {
            assert!(
                self.is_root_live(root),
                "GC stress caught dangling root during mark phase: {root:?}"
            );
        }
        match root {
            GcRoot::Object(r) => {
                if self.objects.mark(r) {
                    worklist.push(MarkWork::Object(r));
                    true
                } else {
                    false
                }
            }
            GcRoot::Env(r) => {
                if self.envs.mark(r) {
                    worklist.push(MarkWork::Env(r));
                    true
                } else {
                    false
                }
            }
            GcRoot::String(r) => self.strings.mark(r),
            GcRoot::BigInt(r) => self.bigints.mark(r),
            GcRoot::Accessor(r) => {
                if self.accessors.mark(r) {
                    let (getter, setter) = *self.accessors.get(r);
                    if let Some(c) = getter.as_gc_root() {
                        self.mark_root(c, worklist);
                    }
                    if let Some(c) = setter.as_gc_root() {
                        self.mark_root(c, worklist);
                    }
                    true
                } else {
                    false
                }
            }
        }
    }

    #[inline]
    fn is_root_alive_minor(&self, root: GcRoot) -> bool {
        match root {
            GcRoot::Object(r) => self.objects.is_alive_minor(r),
            GcRoot::String(r) => self.strings.is_alive_minor(r),
            GcRoot::Env(r) => self.envs.is_alive_minor(r),
            GcRoot::BigInt(r) => self.bigints.is_alive_minor(r),
            GcRoot::Accessor(r) => self.accessors.is_alive_minor(r),
        }
    }

    #[inline]
    fn mark_young_root(&mut self, root: GcRoot, worklist: &mut Vec<MarkWork>) -> bool {
        if self.gc_stress {
            assert!(
                self.is_root_live(root),
                "GC stress caught dangling root during minor mark phase: {root:?}"
            );
        }
        match root {
            GcRoot::Object(r) => {
                if self.objects.mark_young(r) {
                    worklist.push(MarkWork::Object(r));
                    true
                } else {
                    false
                }
            }
            GcRoot::Env(r) => {
                if self.envs.mark_young(r) {
                    worklist.push(MarkWork::Env(r));
                    true
                } else {
                    false
                }
            }
            GcRoot::String(r) => self.strings.mark_young(r),
            GcRoot::BigInt(r) => self.bigints.mark_young(r),
            GcRoot::Accessor(r) => {
                if self.accessors.mark_young(r) {
                    let (getter, setter) = *self.accessors.get(r);
                    if let Some(c) = getter.as_gc_root() {
                        self.mark_young_root(c, worklist);
                    }
                    if let Some(c) = setter.as_gc_root() {
                        self.mark_young_root(c, worklist);
                    }
                    true
                } else {
                    false
                }
            }
        }
    }

    /// Runs a fast generational minor collection over the nursery (`young_*`)
    /// starting from `roots` and the write-barrier remembered set, promoting
    /// surviving young slots to the tenured generation without scanning tenured
    /// builtins.
    pub fn collect_minor(
        &mut self,
        roots: &[GcRoot],
        host_classes: &[crate::ext::HostClassOps],
    ) -> usize {
        let mut worklist: Vec<MarkWork> = Vec::with_capacity(64);
        let mut children: Vec<GcRoot> = Vec::with_capacity(64);
        let mut pinned_collections: Vec<u32> = Vec::new();
        let mut live_weak_maps: Vec<GcRef> = Vec::new();
        let mut live_weak_sets: Vec<GcRef> = Vec::new();
        let mut live_weak_refs: Vec<GcRef> = Vec::new();
        let mut live_fin_regs: Vec<GcRef> = Vec::new();

        // Seed tenured weak containers so old WeakMaps/WeakSets/WeakRefs/
        // FinalizationRegistries participate in minor ephemeron tracing and
        // dead-young pruning.
        for &wr in &self.old_weak_objects {
            if let Some(obj) = self.objects.get_opt(wr) {
                match &obj.kind {
                    ObjectKind::WeakMap(_) => live_weak_maps.push(wr),
                    ObjectKind::WeakSet(_) => live_weak_sets.push(wr),
                    ObjectKind::WeakRef(_) => live_weak_refs.push(wr),
                    ObjectKind::FinalizationRegistry(_) => live_fin_regs.push(wr),
                    _ => {}
                }
            }
        }

        // 1. Mark young roots (tenured roots are skipped in O(1)).
        for &root in roots {
            self.mark_young_root(root, &mut worklist);
        }

        // 2. Trace old->young edges from the remembered sets and re-arm barriers.
        let rem_roots: Vec<GcRoot> = std::mem::take(&mut self.remembered_roots);
        for root in rem_roots {
            self.mark_young_root(root, &mut worklist);
        }

        let rem_objs: Vec<GcRef> = std::mem::take(&mut self.remembered_objects);
        for r in rem_objs {
            children.clear();
            let mut add_weak = false;
            let mut add_host = false;
            if let Some(obj) = self.objects.get_opt_mut(r) {
                if !obj.gc_old {
                    continue;
                }
                obj.gc_barrier = 1;
                if is_weak_container(&obj.kind) {
                    add_weak = true;
                }
                if matches!(obj.kind, ObjectKind::HostObject(_)) {
                    add_host = true;
                }
                if let Some(p) = obj.proto() {
                    children.push(GcRoot::Object(p));
                }
                for &v in &obj.slots {
                    if let Some(c) = v.as_gc_root() {
                        children.push(c);
                    }
                }
                if let Some(ps) = &obj.private_slots {
                    for &(k_ref, val) in &ps.fields {
                        children.push(GcRoot::Object(k_ref));
                        if let Some(c) = val.as_gc_root() {
                            children.push(c);
                        }
                    }
                }
                trace_object_kind(
                    r,
                    &obj.kind,
                    host_classes,
                    &mut children,
                    &mut pinned_collections,
                    &mut live_weak_maps,
                    &mut live_weak_sets,
                    &mut live_weak_refs,
                    &mut live_fin_regs,
                );
            }
            if add_weak && !self.old_weak_objects.contains(&r) {
                self.old_weak_objects.push(r);
            }
            if add_host && !self.old_host_objects.contains(&r) {
                self.old_host_objects.push(r);
            }
            for &child in &children {
                self.mark_young_root(child, &mut worklist);
            }
        }

        // Trace tenured HostObjects whose external payloads may hold young refs.
        let old_hosts_len = self.old_host_objects.len();
        for i in 0..old_hosts_len {
            let r = self.old_host_objects[i];
            children.clear();
            if let Some(obj) = self.objects.get_opt(r)
                && let ObjectKind::HostObject(data) = obj.kind
                && let Some(trace) = host_classes
                    .get(data.class_id.0 as usize)
                    .and_then(|c| c.trace)
            {
                let mut tracer = crate::ext::HostTracer::new(&mut children);
                trace(r, data.payload, &mut tracer);
            }
            for &child in &children {
                self.mark_young_root(child, &mut worklist);
            }
        }

        let rem_envs: Vec<GcRef> = std::mem::take(&mut self.remembered_envs);
        for r in rem_envs {
            children.clear();
            if let Some(env) = self.envs.get_opt_mut(r) {
                if !env.gc_old {
                    continue;
                }
                env.gc_barrier = 1;
                if let Some(p) = env.parent {
                    children.push(GcRoot::Env(p));
                }
                for &v in &env.slots {
                    if let Some(c) = v.as_gc_root() {
                        children.push(c);
                    }
                }
            }
            for &child in &children {
                self.mark_young_root(child, &mut worklist);
            }
        }

        let rem_accs: Vec<GcRef> = std::mem::take(&mut self.remembered_accessors);
        for r in rem_accs {
            self.accessors.clear_remembered(r);
            if self.accessors.is_live(r) {
                let (getter, setter) = *self.accessors.get(r);
                if let Some(c) = getter.as_gc_root() {
                    self.mark_young_root(c, &mut worklist);
                }
                if let Some(c) = setter.as_gc_root() {
                    self.mark_young_root(c, &mut worklist);
                }
            }
        }

        // 3. Drain young->young worklist + minor ephemeron fixpoint.
        loop {
            while let Some(item) = worklist.pop() {
                children.clear();
                match item {
                    MarkWork::Env(r) => {
                        if let Some(env) = self.envs.get_opt(r) {
                            if let Some(p) = env.parent {
                                children.push(GcRoot::Env(p));
                            }
                            for &v in &env.slots {
                                if let Some(c) = v.as_gc_root() {
                                    children.push(c);
                                }
                            }
                        }
                    }
                    MarkWork::Object(r) => {
                        if let Some(obj) = self.objects.get_opt(r) {
                            if let Some(p) = obj.proto() {
                                children.push(GcRoot::Object(p));
                            }
                            for &v in &obj.slots {
                                if let Some(c) = v.as_gc_root() {
                                    children.push(c);
                                }
                            }
                            if let Some(ps) = &obj.private_slots {
                                for &(k_ref, val) in &ps.fields {
                                    children.push(GcRoot::Object(k_ref));
                                    if let Some(c) = val.as_gc_root() {
                                        children.push(c);
                                    }
                                }
                            }
                            trace_object_kind(
                                r,
                                &obj.kind,
                                host_classes,
                                &mut children,
                                &mut pinned_collections,
                                &mut live_weak_maps,
                                &mut live_weak_sets,
                                &mut live_weak_refs,
                                &mut live_fin_regs,
                            );
                        }
                    }
                }
                for &child in &children {
                    self.mark_young_root(child, &mut worklist);
                }
            }

            if live_weak_maps.is_empty() {
                break;
            }
            let mut newly_marked: Vec<GcRoot> = Vec::new();
            for &wm_ref in &live_weak_maps {
                if let Some(obj) = self.objects.get_opt(wm_ref)
                    && let ObjectKind::WeakMap(entries) = &obj.kind
                {
                    for (&k, &v) in entries.iter() {
                        let key_alive = match k {
                            WeakKey::Object(kr) => self.objects.is_alive_minor(kr),
                            WeakKey::Symbol(_) => true,
                        };
                        if key_alive
                            && let Some(vr) = v.as_gc_root()
                            && !self.is_root_alive_minor(vr)
                        {
                            newly_marked.push(vr);
                        }
                    }
                }
            }
            if newly_marked.is_empty() {
                break;
            }
            let mut any_marked = false;
            for vr in newly_marked {
                if self.mark_young_root(vr, &mut worklist) {
                    any_marked = true;
                }
            }
            if !any_marked {
                break;
            }
        }

        // 4. Prune dead young targets from weak containers BEFORE sweeping young.
        self.prune_weak_containers(
            &live_weak_maps,
            &live_weak_sets,
            &live_weak_refs,
            &live_fin_regs,
            true,
        );

        // 5. Sweep ONLY nursery lists in O(nursery) and promote survivors.
        let mut young_strings = std::mem::take(&mut self.young_strings);
        let (fs, ps, mut promoted_bytes) = self.strings.sweep_young(&mut young_strings);
        self.young_strings = young_strings;

        let mut young_envs = std::mem::take(&mut self.young_envs);
        let (fe, pe) = self.envs.sweep_young(&mut young_envs);
        self.young_envs = young_envs;

        let mut young_bigints = std::mem::take(&mut self.young_bigints);
        let (fb, pb) = self.bigints.sweep_young(&mut young_bigints);
        self.young_bigints = young_bigints;

        let mut young_accessors = std::mem::take(&mut self.young_accessors);
        let (fa, pa) = self.accessors.sweep_young(&mut young_accessors);
        self.young_accessors = young_accessors;

        let mut freed = fs + fe + fb + fa;
        let mut promoted = ps + pe + pb + pa;
        let mut freed_any_proto = false;

        let mut young_objects = std::mem::take(&mut self.young_objects);
        for id in young_objects.drain(..) {
            let slot = &mut self.objects.slots[id as usize];
            if !slot.val.gc_live {
                continue;
            }
            if slot.val.gc_marked {
                slot.val.gc_marked = false;
                slot.val.gc_old = true;
                slot.val.gc_barrier = 1;
                promoted += 1;
                let obj_bytes = match &slot.val.kind {
                    ObjectKind::Array(elems) => elems.len().saturating_mul(8),
                    ObjectKind::ArrayBuffer(ab) => ab.data.len(),
                    ObjectKind::SharedArrayBuffer(sab) => sab.data.len(),
                    ObjectKind::WasmTable(t) => t.elements.len().saturating_mul(8),
                    ObjectKind::Map(m) => m.entries.len().saturating_mul(16),
                    ObjectKind::Set(s) => s.entries.len().saturating_mul(8),
                    _ => 0,
                };
                promoted_bytes = promoted_bytes.saturating_add(obj_bytes);
                if is_weak_container(&slot.val.kind) {
                    self.old_weak_objects.push(GcRef(id));
                }
                if matches!(slot.val.kind, ObjectKind::HostObject(_)) {
                    self.old_host_objects.push(GcRef(id));
                }
            } else {
                if slot.val.is_proto {
                    freed_any_proto = true;
                }
                finalize_and_clear_dead_object(
                    &mut slot.val,
                    &mut self.regexp,
                    &mut self.dead_wasm_import_callbacks,
                    &mut self.dead_shadow_realms,
                    &mut self.dead_wrapped_child_fns,
                    &mut self.dead_wrapped_parent_fns,
                    &mut self.dead_host_objects,
                    &mut self.promise_pool,
                );
                self.objects.free.push(id);
                self.objects.live_count -= 1;
                freed += 1;
            }
        }
        self.young_objects = young_objects;

        self.old_live_count = self.old_live_count.saturating_add(promoted);
        self.old_bytes_since_major = self.old_bytes_since_major.saturating_add(promoted_bytes);
        self.last_freed_any_proto = freed_any_proto;
        self.young_bytes = 0;
        self.collections += 1;
        self.minor_collections += 1;
        self.minor_collections_since_major += 1;
        freed
    }

    fn prune_weak_containers(
        &mut self,
        live_weak_maps: &[GcRef],
        live_weak_sets: &[GcRef],
        live_weak_refs: &[GcRef],
        live_fin_regs: &[GcRef],
        minor: bool,
    ) {
        let is_obj_alive = |objs: &ObjectArena, r: GcRef| -> bool {
            if minor {
                objs.is_alive_minor(r)
            } else {
                objs.is_marked(r)
            }
        };
        if !live_weak_maps.is_empty() {
            let mut dead_wm: Vec<(GcRef, Vec<WeakKey>)> = Vec::new();
            for &wm_ref in live_weak_maps {
                let mut dead_keys = Vec::new();
                if let Some(obj) = self.objects.get_opt(wm_ref)
                    && let ObjectKind::WeakMap(entries) = &obj.kind
                {
                    for &k in entries.keys() {
                        if let WeakKey::Object(kr) = k
                            && !is_obj_alive(&self.objects, kr)
                        {
                            dead_keys.push(k);
                        }
                    }
                }
                if !dead_keys.is_empty() {
                    dead_wm.push((wm_ref, dead_keys));
                }
            }
            for (wm_ref, dead_keys) in dead_wm {
                if let Some(obj) = self.objects.get_opt_mut(wm_ref)
                    && let ObjectKind::WeakMap(entries) = &mut obj.kind
                {
                    for k in dead_keys {
                        entries.remove(&k);
                    }
                }
            }
        }
        if !live_weak_sets.is_empty() {
            let mut dead_ws: Vec<(GcRef, Vec<WeakKey>)> = Vec::new();
            for &ws_ref in live_weak_sets {
                let mut dead_keys = Vec::new();
                if let Some(obj) = self.objects.get_opt(ws_ref)
                    && let ObjectKind::WeakSet(entries) = &obj.kind
                {
                    for &k in entries.iter() {
                        if let WeakKey::Object(kr) = k
                            && !is_obj_alive(&self.objects, kr)
                        {
                            dead_keys.push(k);
                        }
                    }
                }
                if !dead_keys.is_empty() {
                    dead_ws.push((ws_ref, dead_keys));
                }
            }
            for (ws_ref, dead_keys) in dead_ws {
                if let Some(obj) = self.objects.get_opt_mut(ws_ref)
                    && let ObjectKind::WeakSet(entries) = &mut obj.kind
                {
                    for k in dead_keys {
                        entries.remove(&k);
                    }
                }
            }
        }
        if !live_weak_refs.is_empty() {
            let mut dead_wrs: Vec<GcRef> = Vec::new();
            for &wr_ref in live_weak_refs {
                if let Some(obj) = self.objects.get_opt(wr_ref)
                    && let ObjectKind::WeakRef(Some(WeakKey::Object(tr))) = obj.kind
                    && !is_obj_alive(&self.objects, tr)
                {
                    dead_wrs.push(wr_ref);
                }
            }
            for wr_ref in dead_wrs {
                if let Some(obj) = self.objects.get_opt_mut(wr_ref)
                    && let ObjectKind::WeakRef(target) = &mut obj.kind
                {
                    *target = None;
                }
            }
        }
        if !live_fin_regs.is_empty() {
            let mut updates: Vec<(GcRef, Vec<usize>, Vec<usize>)> = Vec::new();
            for &fr_ref in live_fin_regs {
                let mut dead_targets = Vec::new();
                let mut dead_tokens = Vec::new();
                if let Some(obj) = self.objects.get_opt(fr_ref)
                    && let ObjectKind::FinalizationRegistry(fr) = &obj.kind
                {
                    for (idx, cell) in fr.cells.iter().enumerate() {
                        if let Some(WeakKey::Object(tr)) = cell.target
                            && !is_obj_alive(&self.objects, tr)
                        {
                            dead_targets.push(idx);
                        }
                        if let Some(WeakKey::Object(ur)) = cell.unregister_token
                            && !is_obj_alive(&self.objects, ur)
                        {
                            dead_tokens.push(idx);
                        }
                    }
                }
                if !dead_targets.is_empty() || !dead_tokens.is_empty() {
                    updates.push((fr_ref, dead_targets, dead_tokens));
                }
            }
            for (fr_ref, dead_targets, dead_tokens) in updates {
                let has_dead_target = !dead_targets.is_empty();
                if let Some(obj) = self.objects.get_opt_mut(fr_ref)
                    && let ObjectKind::FinalizationRegistry(fr) = &mut obj.kind
                {
                    for idx in dead_targets {
                        fr.cells[idx].target = None;
                    }
                    for idx in dead_tokens {
                        fr.cells[idx].unregister_token = None;
                    }
                }
                if has_dead_target && !self.pending_finalization_registries.contains(&fr_ref) {
                    self.pending_finalization_registries.push(fr_ref);
                }
            }
        }
    }

    /// Runs a full major mark-sweep collection starting from `roots`, invoking
    /// per-class host trace hooks during marking and recording swept host objects,
    /// returning the number of freed heap slots across all arenas.
    pub fn collect(
        &mut self,
        roots: &[GcRoot],
        host_classes: &[crate::ext::HostClassOps],
    ) -> usize {
        let mut worklist: Vec<MarkWork> = Vec::with_capacity(roots.len() * 2);
        let mut children: Vec<GcRoot> = Vec::with_capacity(64);
        let mut pinned_collections: Vec<u32> = Vec::new();
        let mut live_weak_maps: Vec<GcRef> = Vec::new();
        let mut live_weak_sets: Vec<GcRef> = Vec::new();
        let mut live_weak_refs: Vec<GcRef> = Vec::new();
        let mut live_fin_regs: Vec<GcRef> = Vec::new();

        for &root in roots {
            self.mark_root(root, &mut worklist);
        }

        // Ephemeron-aware mark phase: drain strong references, then iterate over
        // live WeakMaps to mark values whose keys are marked until fixpoint.
        loop {
            while let Some(item) = worklist.pop() {
                children.clear();
                match item {
                    MarkWork::Env(r) => {
                        if let Some(env) = self.envs.get_opt(r) {
                            if let Some(p) = env.parent {
                                children.push(GcRoot::Env(p));
                            }
                            for &v in &env.slots {
                                if let Some(c) = v.as_gc_root() {
                                    children.push(c);
                                }
                            }
                        }
                    }
                    MarkWork::Object(r) => {
                        if let Some(obj) = self.objects.get_opt(r) {
                            if let Some(p) = obj.proto() {
                                children.push(GcRoot::Object(p));
                            }
                            for &v in &obj.slots {
                                if let Some(c) = v.as_gc_root() {
                                    children.push(c);
                                }
                            }
                            if let Some(ps) = &obj.private_slots {
                                for &(k_ref, val) in &ps.fields {
                                    children.push(GcRoot::Object(k_ref));
                                    if let Some(c) = val.as_gc_root() {
                                        children.push(c);
                                    }
                                }
                            }
                            trace_object_kind(
                                r,
                                &obj.kind,
                                host_classes,
                                &mut children,
                                &mut pinned_collections,
                                &mut live_weak_maps,
                                &mut live_weak_sets,
                                &mut live_weak_refs,
                                &mut live_fin_regs,
                            );
                        }
                    }
                }
                for &child in &children {
                    self.mark_root(child, &mut worklist);
                }
            }

            // Ephemeron fixpoint step: mark values in live WeakMaps whose keys are marked.
            let mut newly_marked: Vec<GcRoot> = Vec::new();
            for &wm_ref in &live_weak_maps {
                if let Some(obj) = self.objects.get_opt(wm_ref)
                    && let ObjectKind::WeakMap(entries) = &obj.kind
                {
                    for (&k, &v) in entries.iter() {
                        let key_alive = match k {
                            WeakKey::Object(kr) => self.objects.is_marked(kr),
                            WeakKey::Symbol(_) => true,
                        };
                        if key_alive
                            && let Some(vr) = v.as_gc_root()
                            && !self.is_root_marked(vr)
                        {
                            newly_marked.push(vr);
                        }
                    }
                }
            }
            if newly_marked.is_empty() {
                break;
            }
            let mut any_marked = false;
            for vr in newly_marked {
                if self.mark_root(vr, &mut worklist) {
                    any_marked = true;
                }
            }
            if !any_marked {
                break;
            }
        }

        // Prune dead weak keys/targets from live weak containers BEFORE sweep clears mark bits!
        self.prune_weak_containers(
            &live_weak_maps,
            &live_weak_sets,
            &live_weak_refs,
            &live_fin_regs,
            false,
        );

        pinned_collections.sort_unstable();
        pinned_collections.dedup();

        // Major GC subsumes the nursery and remembered sets completely.
        self.young_objects.clear();
        self.young_envs.clear();
        self.young_strings.clear();
        self.young_bigints.clear();
        self.young_accessors.clear();
        self.remembered_objects.clear();
        self.remembered_envs.clear();
        self.remembered_accessors.clear();
        self.remembered_roots.clear();
        self.old_weak_objects.clear();
        self.old_host_objects.clear();

        // Sweep non-object arenas in tight, finalizer-free loops.
        let mut freed = self.strings.sweep()
            + self.envs.sweep()
            + self.bigints.sweep()
            + self.accessors.sweep();

        let mut freed_any_proto = false;

        // Sweep objects arena, compacting Map/Set tombstones on live collections and
        // running resource finalizers on unreachable objects.
        for (idx, slot) in self.objects.slots.iter_mut().enumerate() {
            if slot.val.gc_live {
                if slot.val.gc_marked {
                    slot.val.gc_marked = false;
                    slot.val.gc_old = true;
                    slot.val.gc_barrier = 1;
                    if is_weak_container(&slot.val.kind) {
                        self.old_weak_objects.push(GcRef(idx as u32));
                    }
                    if matches!(slot.val.kind, ObjectKind::HostObject(_)) {
                        self.old_host_objects.push(GcRef(idx as u32));
                    }
                    match &mut slot.val.kind {
                        ObjectKind::Map(m)
                            if m.iter_depth == 0
                                && m.entries.len() > m.live_len.saturating_mul(2) + 16
                                && pinned_collections.binary_search(&(idx as u32)).is_err() =>
                        {
                            m.entries.retain(Option::is_some);
                            m.buckets.clear();
                            m.bucket_used = 0;
                        }
                        ObjectKind::Set(set)
                            if set.iter_depth == 0
                                && set.entries.len() > set.live_len.saturating_mul(2) + 16
                                && pinned_collections.binary_search(&(idx as u32)).is_err() =>
                        {
                            set.entries.retain(Option::is_some);
                            set.buckets.clear();
                            set.bucket_used = 0;
                        }
                        _ => {}
                    }
                } else {
                    if slot.val.is_proto {
                        freed_any_proto = true;
                    }
                    finalize_and_clear_dead_object(
                        &mut slot.val,
                        &mut self.regexp,
                        &mut self.dead_wasm_import_callbacks,
                        &mut self.dead_shadow_realms,
                        &mut self.dead_wrapped_child_fns,
                        &mut self.dead_wrapped_parent_fns,
                        &mut self.dead_host_objects,
                        &mut self.promise_pool,
                    );
                    self.objects.free.push(idx as u32);
                    self.objects.live_count -= 1;
                    freed += 1;
                }
            }
        }
        self.old_live_count = self.live_count();
        self.last_freed_any_proto = freed_any_proto;
        self.collections += 1;
        self.major_collections += 1;
        self.minor_collections_since_major = 0;
        self.old_weak_dirty = false;
        self.young_bytes = 0;
        self.old_bytes_since_major = 0;
        self.major_gc_threshold =
            (self.old_live_count.saturating_mul(2)).max(MAJOR_GC_MIN_THRESHOLD);
        freed
    }

    /// Collects all `script_id`s still referenced by live compiled closures or generators.
    pub fn collect_live_script_ids(&self, out: &mut Vec<u32>) {
        out.clear();
        for slot in &self.objects.slots {
            if !slot.val.gc_live {
                continue;
            }
            match &slot.val.kind {
                ObjectKind::Function(JsFunction::Compiled(cf)) => {
                    out.push(cf.script_id);
                }
                ObjectKind::Function(JsFunction::Bytecode(bf)) => {
                    if let Some((sid, _)) = bf.parent_lazy {
                        out.push(sid);
                    }
                    if let Some(sid) = bf.module.lazy_owner_script_id {
                        out.push(sid);
                    }
                }
                ObjectKind::Generator(g) if g.status != GenStatus::Completed => {
                    out.push(g.script_id);
                }
                ObjectKind::AsyncFrame(f) if f.frame.status != GenStatus::Completed => {
                    out.push(f.frame.script_id);
                }
                ObjectKind::AsyncGenerator(ag) if ag.state != AsyncGenState::Completed => {
                    out.push(ag.frame.script_id);
                }
                _ => {}
            }
        }
    }
}

#[allow(clippy::too_many_arguments, clippy::vec_box)]
#[inline]
fn finalize_and_clear_dead_object(
    slot_val: &mut JsObject,
    regexp: &mut crate::regexp_bridge::RegExpEngine,
    dead_wasm_import_callbacks: &mut Vec<u32>,
    dead_shadow_realms: &mut Vec<u32>,
    dead_wrapped_child_fns: &mut Vec<(u32, u32)>,
    dead_wrapped_parent_fns: &mut Vec<u32>,
    dead_host_objects: &mut Vec<crate::ext::HostObjectData>,
    promise_pool: &mut Vec<Box<PromiseData>>,
) {
    // Fast path for plain inline ordinary objects (the 99% nursery case):
    // zero heap-owned sub-buffers, so clear GC/shape flags in place without
    // constructing a fresh 128-byte JsObject or running Drop glue.
    if matches!(slot_val.kind, ObjectKind::Ordinary)
        && slot_val.slots.is_inline()
        && slot_val.dict.is_none()
        && slot_val.private_slots.is_none()
    {
        slot_val.shape = ShapeTable::EMPTY;
        slot_val.is_proto = false;
        slot_val.gc_live = false;
        slot_val.gc_marked = false;
        slot_val.gc_old = false;
        slot_val.gc_barrier = 0;
        return;
    }
    match &slot_val.kind {
        ObjectKind::RegExp(re) => regexp.free(re.handle),
        ObjectKind::WasmModule(wm) => {
            let _ = crate::host::host_module_unload(wm.mod_id);
        }
        ObjectKind::WasmInstance(wi) => {
            dead_wasm_import_callbacks.extend_from_slice(&wi.callback_ids);
        }
        ObjectKind::WasmMemory(m) => {
            if let Some(hid) = m.host_id {
                let _ = crate::host::host_wasm_res_free(1, hid);
            }
        }
        ObjectKind::WasmTable(t) => {
            if let Some(hid) = t.host_id {
                let _ = crate::host::host_wasm_res_free(2, hid);
            }
        }
        ObjectKind::WasmGlobal(g) => {
            if let Some(hid) = g.host_id {
                let _ = crate::host::host_wasm_res_free(3, hid);
            }
        }
        ObjectKind::ShadowRealm(id) => {
            dead_shadow_realms.push(*id);
        }
        ObjectKind::Function(JsFunction::WrappedRealmFn {
            realm_id,
            export_slot,
            ..
        }) => {
            dead_wrapped_child_fns.push((*realm_id, *export_slot));
        }
        ObjectKind::Function(JsFunction::ParentRealmFn { export_slot }) => {
            dead_wrapped_parent_fns.push(*export_slot);
        }
        ObjectKind::HostObject(data) => {
            dead_host_objects.push(*data);
        }
        _ => {}
    }
    let dead = std::mem::replace(slot_val, JsObject::new_ordinary(None));
    if let ObjectKind::Promise(mut p) = dead.kind
        && promise_pool.len() < 1024
    {
        p.reset_pending();
        promise_pool.push(p);
    }
}

#[unsafe(no_mangle)]
pub extern "C" fn js_rt_gc_barrier_obj(rt_ptr: usize, obj_id: u32) {
    // SAFETY: `rt_ptr` is the active `Runtime` pointer passed by compiled JS code.
    let rt = unsafe { &mut *(rt_ptr as *mut crate::runtime::Runtime) };
    rt.heap.record_old_object_write(GcRef(obj_id));
}

#[unsafe(no_mangle)]
pub extern "C" fn js_rt_gc_barrier_env(rt_ptr: usize, env_id: u32) {
    // SAFETY: `rt_ptr` is the active `Runtime` pointer passed by compiled JS code.
    let rt = unsafe { &mut *(rt_ptr as *mut crate::runtime::Runtime) };
    rt.heap.record_old_env_write(GcRef(env_id));
}

#[allow(clippy::too_many_arguments)]
fn trace_object_kind(
    r: GcRef,
    kind: &ObjectKind,
    host_classes: &[crate::ext::HostClassOps],
    children: &mut Vec<GcRoot>,
    pinned_collections: &mut Vec<u32>,
    live_weak_maps: &mut Vec<GcRef>,
    live_weak_sets: &mut Vec<GcRef>,
    live_weak_refs: &mut Vec<GcRef>,
    live_fin_regs: &mut Vec<GcRef>,
) {
    match kind {
        ObjectKind::Ordinary | ObjectKind::Arguments | ObjectKind::Error { .. } => {}
        ObjectKind::Array(elems) => {
            if let Some(slice) = elems.as_boxed_slice() {
                for &v in slice {
                    if let Some(c) = v.as_gc_root() {
                        children.push(c);
                    }
                }
            }
        }
        ObjectKind::Function(func) => match func {
            JsFunction::Compiled(cf) => {
                if let Some(e) = cf.env() {
                    children.push(GcRoot::Env(e));
                }
            }
            JsFunction::Native { .. }
            | JsFunction::HostExt { .. }
            | JsFunction::AsyncFromSyncContinuation { .. }
            | JsFunction::ParentRealmFn { .. } => {}
            JsFunction::Bound(b) => {
                children.push(GcRoot::Object(b.target));
                if let Some(c) = b.bound_this.as_gc_root() {
                    children.push(c);
                }
                for &v in &b.bound_args {
                    if let Some(c) = v.as_gc_root() {
                        children.push(c);
                    }
                }
            }
            JsFunction::PromiseResolve { promise, cell, .. } => {
                children.push(GcRoot::Object(*promise));
                children.push(GcRoot::Object(*cell));
            }
            JsFunction::PromiseAllElement(d) => {
                children.push(GcRoot::Object(d.values));
                children.push(GcRoot::Object(d.remaining_cell));
                children.push(GcRoot::Object(d.already_called));
                if let Some(c) = d.resolve.as_gc_root() {
                    children.push(c);
                }
            }
            JsFunction::PromiseFinallyThunk(d) => {
                if let Some(c) = d.on_finally.as_gc_root() {
                    children.push(c);
                }
                if let Some(c) = d.ctor.as_gc_root() {
                    children.push(c);
                }
            }
            JsFunction::PromiseValueThunk { value, .. } => {
                if let Some(c) = value.as_gc_root() {
                    children.push(c);
                }
            }
            JsFunction::PromiseCapabilityExecutor { cap_arr } => {
                children.push(GcRoot::Object(*cap_arr));
            }
            JsFunction::AsyncResume { frame, .. } => {
                children.push(GcRoot::Object(*frame));
            }
            JsFunction::AsyncGenAwaitResume { gen_ref, .. }
            | JsFunction::AsyncGenAwaitReturnResume { gen_ref, .. } => {
                children.push(GcRoot::Object(*gen_ref));
            }
            JsFunction::AsyncFromSyncCloseOnReject { sync_iter } => {
                if let Some(c) = sync_iter.as_gc_root() {
                    children.push(c);
                }
            }
            JsFunction::ProxyRevoke { proxy } => {
                children.push(GcRoot::Object(*proxy));
            }
            JsFunction::ModuleGetter { env, .. } => {
                children.push(GcRoot::Env(*env));
            }
            JsFunction::WrappedRealmFn { realm_obj, .. } => {
                children.push(GcRoot::Object(*realm_obj));
            }
            JsFunction::WasmExportFn(w) => {
                if let Some(m) = w.mod_ref {
                    children.push(GcRoot::Object(m));
                }
                if let Some(inst) = w.inst_ref {
                    children.push(GcRoot::Object(inst));
                }
            }
            JsFunction::Bytecode(bf) => {
                if let Some(e) = bf.env {
                    children.push(GcRoot::Env(e));
                }
                for &sr in &bf.module.const_strings {
                    children.push(GcRoot::String(sr));
                }
            }
        },
        ObjectKind::Proxy(p) => {
            if let Some(t) = p.target {
                children.push(GcRoot::Object(t));
            }
            if let Some(h) = p.handler {
                children.push(GcRoot::Object(h));
            }
        }
        ObjectKind::BoxedPrimitive(v) => {
            if let Some(c) = v.as_gc_root() {
                children.push(c);
            }
        }
        ObjectKind::Map(m) => {
            for &(k, v) in m.entries.iter().flatten() {
                if let Some(c) = k.as_gc_root() {
                    children.push(c);
                }
                if let Some(c) = v.as_gc_root() {
                    children.push(c);
                }
            }
        }
        ObjectKind::Set(s) => {
            for &v in s.entries.iter().flatten() {
                if let Some(c) = v.as_gc_root() {
                    children.push(c);
                }
            }
        }
        ObjectKind::WeakMap(_) => live_weak_maps.push(r),
        ObjectKind::WeakSet(_) => live_weak_sets.push(r),
        ObjectKind::WeakRef(_) => live_weak_refs.push(r),
        ObjectKind::FinalizationRegistry(fr) => {
            if let Some(c) = fr.cleanup_callback.as_gc_root() {
                children.push(c);
            }
            for cell in &fr.cells {
                if let Some(c) = cell.held_value.as_gc_root() {
                    children.push(c);
                }
            }
            live_fin_regs.push(r);
        }
        ObjectKind::BuiltinIterator(it) => {
            if let Some(t) = it.target {
                if it.kind == IterKind::StringChars {
                    children.push(GcRoot::String(t));
                } else {
                    children.push(GcRoot::Object(t));
                    if matches!(
                        it.kind,
                        IterKind::MapKeys
                            | IterKind::MapValues
                            | IterKind::MapEntries
                            | IterKind::SetValues
                            | IterKind::SetEntries
                    ) {
                        pinned_collections.push(t.0);
                    }
                }
            }
        }
        ObjectKind::WrapForValidIterator { iter, next } => {
            if let Some(c) = iter.as_gc_root() {
                children.push(c);
            }
            if let Some(c) = next.as_gc_root() {
                children.push(c);
            }
        }
        ObjectKind::IteratorHelper(h) => {
            if let Some(c) = h.underlying_iter.as_gc_root() {
                children.push(c);
            }
            if let Some(c) = h.underlying_next.as_gc_root() {
                children.push(c);
            }
            match &h.kind {
                IteratorHelperKind::Map { mapper, .. }
                | IteratorHelperKind::Filter {
                    predicate: mapper, ..
                } => {
                    if let Some(c) = mapper.as_gc_root() {
                        children.push(c);
                    }
                }
                IteratorHelperKind::FlatMap {
                    mapper,
                    inner_iter,
                    inner_next,
                    ..
                } => {
                    if let Some(c) = mapper.as_gc_root() {
                        children.push(c);
                    }
                    if let Some(c) = inner_iter.as_gc_root() {
                        children.push(c);
                    }
                    if let Some(c) = inner_next.as_gc_root() {
                        children.push(c);
                    }
                }
                IteratorHelperKind::Take { .. } | IteratorHelperKind::Drop { .. } => {}
            }
        }
        ObjectKind::Generator(g) => trace_generator_data(g, children),
        ObjectKind::AsyncFrame(f) => {
            trace_generator_data(&f.frame, children);
            if let Some(c) = f.resolve.as_gc_root() {
                children.push(c);
            }
            if let Some(c) = f.reject.as_gc_root() {
                children.push(c);
            }
        }
        ObjectKind::AsyncGenerator(ag) => {
            trace_generator_data(&ag.frame, children);
            for req in &ag.queue {
                if let Some(c) = req.value.as_gc_root() {
                    children.push(c);
                }
                if let Some(c) = req.resolve.as_gc_root() {
                    children.push(c);
                }
                if let Some(c) = req.reject.as_gc_root() {
                    children.push(c);
                }
            }
        }
        ObjectKind::AsyncFromSyncIterator(it) => {
            if let Some(c) = it.sync_iter.as_gc_root() {
                children.push(c);
            }
            if let Some(c) = it.sync_next.as_gc_root() {
                children.push(c);
            }
        }
        ObjectKind::Promise(p) => {
            if let Some(c) = p.result.as_gc_root() {
                children.push(c);
            }
            for rx in p
                .first_fulfill
                .iter()
                .chain(p.first_reject.iter())
                .chain(p.fulfill_reactions.iter())
                .chain(p.reject_reactions.iter())
            {
                match rx.target {
                    PromiseTarget::Direct(child) => children.push(GcRoot::Object(child)),
                    PromiseTarget::Capability { resolve, reject } => {
                        if let Some(c) = resolve.as_gc_root() {
                            children.push(c);
                        }
                        if let Some(c) = reject.as_gc_root() {
                            children.push(c);
                        }
                    }
                }
                if let Some(c) = rx.handler.as_gc_root() {
                    children.push(c);
                }
                if let Some(c) = rx.async_ctx.context.as_gc_root() {
                    children.push(c);
                }
            }
        }
        ObjectKind::RegExp(_) => {}
        ObjectKind::RegExpStringIterator(it) => {
            children.push(GcRoot::Object(it.regexp));
            children.push(GcRoot::String(it.string));
        }
        ObjectKind::BoolCell(_)
        | ObjectKind::PromiseAllCounter(_)
        | ObjectKind::Date(_)
        | ObjectKind::SharedArrayBuffer(_)
        | ObjectKind::ShadowRealm(_)
        | ObjectKind::Temporal(_)
        | ObjectKind::WasmModule(_) => {}
        ObjectKind::ArrayBuffer(ab) => {
            if let Some(mem_ref) = ab.wasm_memory {
                children.push(GcRoot::Object(mem_ref));
            }
        }
        ObjectKind::WasmInstance(wi) => {
            children.push(GcRoot::Object(wi.mod_ref));
            for &cb in &wi.callbacks {
                if let Some(c) = cb.as_gc_root() {
                    children.push(c);
                }
            }
            children.extend(wi.deps.iter().copied().map(GcRoot::Object));
        }
        ObjectKind::WasmMemory(m) => {
            children.push(GcRoot::Object(m.buffer));
        }
        ObjectKind::WasmTable(t) => {
            for &v in &t.elements {
                if let Some(c) = v.as_gc_root() {
                    children.push(c);
                }
            }
            children.extend(t.linked_instances.iter().copied().map(GcRoot::Object));
        }
        ObjectKind::WasmGlobal(g) => {
            if let Some(c) = g.value.as_gc_root() {
                children.push(c);
            }
            children.extend(g.linked_instances.iter().copied().map(GcRoot::Object));
        }
        ObjectKind::DataView(dv) => {
            children.push(GcRoot::Object(dv.buffer));
        }
        ObjectKind::TypedArray(ta) => {
            children.push(GcRoot::Object(ta.buffer));
        }
        ObjectKind::Intl(intl) => {
            if let Some(bf) = intl.bound_fn_ref() {
                children.push(GcRoot::Object(bf));
            }
        }
        ObjectKind::HostObject(data) => {
            if let Some(trace_fn) = host_classes
                .get(data.class_id.0 as usize)
                .and_then(|c| c.trace)
            {
                let mut tracer = crate::ext::HostTracer::new(children);
                trace_fn(r, data.payload, &mut tracer);
            }
        }
        ObjectKind::PrivateName(pn) => {
            if let Some(owner) = pn.owner_ctor {
                children.push(GcRoot::Object(owner));
            }
            match &pn.kind {
                PrivateKind::Field => {}
                PrivateKind::Method(v) => {
                    if let Some(c) = v.as_gc_root() {
                        children.push(c);
                    }
                }
                PrivateKind::Accessor { get, set } => {
                    if let Some(c) = get.and_then(JsValue::as_gc_root) {
                        children.push(c);
                    }
                    if let Some(c) = set.and_then(JsValue::as_gc_root) {
                        children.push(c);
                    }
                }
            }
        }
    }
}

fn trace_generator_data(g: &GeneratorData, children: &mut Vec<GcRoot>) {
    if let Some(e) = g.saved_env {
        children.push(GcRoot::Env(e));
    }
    if let Some(e) = g.outer_env {
        children.push(GcRoot::Env(e));
    }
    if let Some(c) = g.this_val.as_gc_root() {
        children.push(c);
    }
    if let Some(c) = g.resume_val.as_gc_root() {
        children.push(c);
    }
    if let Some(c) = g.yield_val.as_gc_root() {
        children.push(c);
    }
    for &v in &g.saved_slots {
        if let Some(c) = v.as_gc_root() {
            children.push(c);
        }
    }
    for &v in &g.args {
        if let Some(c) = v.as_gc_root() {
            children.push(c);
        }
    }
}

impl Drop for Heap {
    fn drop(&mut self) {
        for slot in &self.objects.slots {
            if !slot.val.gc_live {
                continue;
            }
            match &slot.val.kind {
                ObjectKind::RegExp(re) => self.regexp.free(re.handle),
                ObjectKind::WasmModule(wm) => {
                    let _ = crate::host::host_module_unload(wm.mod_id);
                }
                ObjectKind::WasmMemory(m) => {
                    if let Some(hid) = m.host_id {
                        let _ = crate::host::host_wasm_res_free(1, hid);
                    }
                }
                ObjectKind::WasmTable(t) => {
                    if let Some(hid) = t.host_id {
                        let _ = crate::host::host_wasm_res_free(2, hid);
                    }
                }
                ObjectKind::WasmGlobal(g) => {
                    if let Some(hid) = g.host_id {
                        let _ = crate::host::host_wasm_res_free(3, hid);
                    }
                }
                _ => {}
            }
        }
    }
}

#[cfg(not(all(not(target_arch = "wasm32"), feature = "precompile")))]
const _: () = {
    use std::mem::{offset_of, size_of};
    assert!(size_of::<ObjectArenaSlot>() == (1usize << OBJ_SLOT_SHIFT));
    assert!(size_of::<EnvArenaSlot>() == (1usize << ENV_SLOT_SHIFT));
    assert!(offset_of!(Heap, objects) == 0);
    assert!(offset_of!(ObjectArena, fast_ptr) == 0);
    assert!(offset_of!(Heap, envs) == (RT_OFF_ENVS_PTR - RT_OFF_OBJECTS_PTR) as usize);
    assert!(offset_of!(EnvArena, fast_ptr) == 0);
    assert!(offset_of!(Heap, strings) == (RT_OFF_STRINGS_PTR - RT_OFF_OBJECTS_PTR) as usize);
    assert!(offset_of!(StringArena, fast_ptr) == 0);
    assert!(size_of::<StringArenaSlot>() == (1usize << STR_SLOT_SHIFT));
    assert!(offset_of!(StringArenaSlot, data_ptr) == STR_OFF_PTR as usize);
    assert!(offset_of!(StringArenaSlot, len) == STR_OFF_LEN as usize);
    assert!(offset_of!(StringArenaSlot, is_utf16) == STR_OFF_IS_UTF16 as usize);
};

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn prop_slots_inline_spill_and_resize_invariants() {
        let mut s = PropSlots::new();
        assert!(s.is_inline());
        assert_eq!(s.len(), 0);

        for i in 0..INLINE_PROP_SLOTS {
            s.push(JsValue::from_number(i as f64));
        }
        assert!(s.is_inline());
        assert_eq!(s.len(), 4);
        assert_eq!(s[3].as_number(), Some(3.0));

        // 5th push spills cleanly to heap preserving all existing slots.
        s.push(JsValue::from_number(4.0));
        assert!(!s.is_inline());
        assert_eq!(s.len(), 5);
        for i in 0..5 {
            assert_eq!(s[i].as_number(), Some(i as f64));
        }
        let cloned = s.clone();
        assert!(!cloned.is_inline());
        assert_ne!(cloned.heap_ptr, s.heap_ptr);
        assert_eq!(cloned[4].as_number(), Some(4.0));

        // Resize within inline stays inline; resize past 4 spills cleanly.
        let mut r = PropSlots::from_inline1(JsValue::from_number(9.0));
        r.resize(4, JsValue::EMPTY);
        assert!(r.is_inline());
        assert_eq!(r[0].as_number(), Some(9.0));
        assert!(r[3].is_empty());
        r.resize(6, JsValue::UNDEFINED);
        assert!(!r.is_inline());
        assert_eq!(r.len(), 6);
        assert_eq!(r[0].as_number(), Some(9.0));
        assert!(r[3].is_empty());
        assert!(r[5].is_undefined());
    }

    #[test]
    fn js_array_repr_c_and_mutations() {
        let mut a = JsArray::new();
        assert!(a.is_empty());
        assert_eq!(a.elem_kind(), ARRAY_ELEM_I32);
        a.push(JsValue::from_number(10.0));
        a.push(JsValue::from_number(20.0));
        a.extend_from_slice(&[JsValue::from_number(30.0), JsValue::from_number(40.0)]);
        assert_eq!(a.elem_kind(), ARRAY_ELEM_I32);
        assert_eq!(a.len(), 4);
        assert_eq!(a.get_val(2).and_then(JsValue::as_number), Some(30.0));
        assert_eq!(a.pop().and_then(JsValue::as_number), Some(40.0));
        a.push(JsValue::from_number(1.5));
        assert_eq!(a.elem_kind(), ARRAY_ELEM_F64);
        assert_eq!(a.pop().and_then(JsValue::as_number), Some(1.5));
        a.insert(1, JsValue::from_number(15.0));
        assert_eq!(a.elem_kind(), ARRAY_ELEM_BOXED);
        assert_eq!(a.get_val(1).and_then(JsValue::as_number), Some(15.0));
        assert_eq!(a.remove(1).as_number(), Some(15.0));
        let b = a.clone();
        assert_ne!(a.ptr, b.ptr);
        assert_eq!(b.len(), 3);
        a.resize(5, JsValue::EMPTY);
        assert_eq!(a.len(), 5);
        assert!(a.get_val(4).unwrap().is_empty());
        a.truncate(2);
        assert_eq!(a.len(), 2);
        a.clear();
        assert!(a.is_empty());

        // Verify `#[repr(C, u8)] ObjectKind::Array` byte offset matches payload union alignment.
        let obj = JsObject::new_array(None, vec![JsValue::from_number(7.0)]);
        let base = (&raw const obj).cast::<u8>() as usize;
        let kind_off = (&raw const obj.kind).cast::<u8>() as usize - base;
        if let ObjectKind::Array(ref arr) = obj.kind {
            let ptr_off = (&raw const arr.ptr).cast::<u8>() as usize - base;
            let len_off = (&raw const arr.len).cast::<u8>() as usize - base;
            let elem_kind_off = (&raw const arr.elem_kind).cast::<u8>() as usize - base;
            assert_eq!(ptr_off, kind_off + std::mem::align_of::<ObjectKind>());
            assert_eq!(len_off, ptr_off + std::mem::size_of::<*mut u8>());
            assert_eq!(elem_kind_off, len_off + 2 * std::mem::size_of::<usize>());
        } else {
            panic!("expected ObjectKind::Array");
        }
    }

    #[test]
    fn tenured_weak_container_paces_major_gc_without_back_to_back_triggers() {
        let mut heap = Heap::new();
        heap.gc_stress = false;
        let mut wm_obj = JsObject::new_ordinary(None);
        wm_obj.kind = ObjectKind::WeakMap(Box::default());
        let wm = heap.alloc_object(wm_obj);
        let roots = [GcRoot::Object(wm)];
        // Promote the WeakMap into old generation with one minor GC.
        heap.collect_minor(&roots, &[]);
        assert_eq!(heap.minor_collections, 1);
        assert_eq!(heap.major_collections, 0);
        // Must NOT immediately trigger a back-to-back major GC after a single minor GC.
        assert!(!heap.should_collect());
        assert!(!heap.needs_major_gc());

        // Run minors up to WEAK_MAJOR_GC_MINOR_INTERVAL - 1: still no major upgrade.
        for _ in 1..WEAK_MAJOR_GC_MINOR_INTERVAL {
            assert!(!heap.needs_major_gc());
            heap.collect_minor(&roots, &[]);
        }
        // After WEAK_MAJOR_GC_MINOR_INTERVAL minors, the next scheduled collection upgrades
        // to major, while `should_collect()` still waits for normal nursery pressure.
        assert!(!heap.should_collect());
        assert!(heap.needs_major_gc());
    }

    #[test]
    fn charge_bytes_does_not_double_count_major_gc_threshold() {
        let mut heap = Heap::new();
        heap.gc_stress = false;
        // Charging half the major budget (2 MiB) must not prematurely trigger a 4 MiB major GC.
        heap.charge_bytes(2 * 1024 * 1024);
        assert!(!heap.should_collect());
        assert!(!heap.needs_major_gc());

        // Charging another 2 MiB reaches the full 4 MiB budget and triggers major GC.
        heap.charge_bytes(2 * 1024 * 1024);
        assert!(heap.should_collect());
        assert!(heap.needs_major_gc());
    }

    #[test]
    fn eager_bytecode_closure_reports_lazy_owner_script_id_as_live() {
        use std::rc::Rc;

        let mut heap = Heap::new();
        let module = Rc::new(crate::vm::BytecodeModule {
            const_vals: Vec::new(),
            const_strings: Vec::new(),
            const_syms: Vec::new(),
            const_shapes: Vec::new(),
            env_metas: Vec::new(),
            lazy_descs: Vec::new(),
            lazy_owner_script_id: Some(77),
            funcs: Vec::new(),
        });
        let bf = Box::new(crate::vm::BytecodeFnData {
            module,
            func_idx: 0,
            env: None,
            parent_lazy: None,
            name: crate::value::SymId(0),
            arity: 0,
            is_strict: false,
            is_arrow: true,
            is_constructor: false,
        });
        let mut fn_obj = JsObject::new_ordinary(None);
        fn_obj.kind = ObjectKind::Function(JsFunction::Bytecode(bf));
        let _fn_ref = heap.alloc_object(fn_obj);

        let mut live_ids = Vec::new();
        heap.collect_live_script_ids(&mut live_ids);
        assert!(
            live_ids.contains(&77),
            "expected lazy_owner_script_id 77 to be reported live, got {live_ids:?}"
        );
    }

    #[test]
    fn value_level_write_barrier_keeps_large_tenured_containers_out_of_object_rescan() {
        let mut heap = Heap::new();
        heap.gc_stress = false;
        let mut map_obj = JsObject::new_ordinary(None);
        map_obj.kind = ObjectKind::Map(Box::default());
        let map_ref = heap.alloc_object(map_obj);
        let roots = [GcRoot::Object(map_ref)];

        // Promote the Map to old generation.
        heap.collect_minor(&roots, &[]);
        assert!(heap.is_object_old(map_ref));
        assert_eq!(heap.get_object(map_ref).gc_barrier, 1);

        // Allocate a young value and store it using the O(1) value-level barrier.
        let young_val_ref = heap.alloc_object(JsObject::new_ordinary(None));
        let young_val = JsValue::from_object(young_val_ref);
        assert!(!heap.is_object_old(young_val_ref));

        let is_old = heap.is_object_old(map_ref);
        if let ObjectKind::Map(m) = &mut heap.get_object_mut_unbarriered(map_ref).kind {
            m.entries.push(Some((JsValue::from_i32(1), young_val)));
            m.live_len += 1;
        }
        if is_old {
            heap.remember_value(JsValue::from_i32(1));
            heap.remember_value(young_val);
        }

        // The tenured Map was NOT placed on the coarse whole-object rescan list.
        assert!(heap.remembered_objects.is_empty());
        assert_eq!(heap.get_object(map_ref).gc_barrier, 1);
        assert_eq!(heap.remembered_roots.len(), 1);

        // Minor GC marks & promotes the young value via `remembered_roots`.
        heap.collect_minor(&roots, &[]);
        assert!(heap.is_object_live(young_val_ref));
        assert!(heap.is_object_old(young_val_ref));
        assert!(heap.remembered_roots.is_empty());
    }
}
