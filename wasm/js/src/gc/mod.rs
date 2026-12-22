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
    ArrayBufferData, AsyncContextSnapshot, AsyncContextState, AsyncFrameData,
    AsyncFromSyncIterData, AsyncGenRequest, AsyncGenState, AsyncGeneratorData, BoundFnData,
    BuiltinIterator, COLLECTION_BUCKET_EMPTY, COLLECTION_BUCKET_TOMBSTONE, CompiledFnData,
    DataViewData, ENV_OFF_SLOTS_PTR, ENV_SLOT_SHIFT, FAST_BUILTIN_INVALID, FAST_IC_ENTRIES_BYTES,
    FAST_IC_ENTRY_STRIDE, FAST_IC_KIND_OWN_DATA, FAST_IC_KIND_PROTO_DATA,
    FAST_IC_KIND_PROTO_GETTER, FAST_IC_OFF_HOLDER_REF, FAST_IC_OFF_PROTO_EPOCH,
    FAST_IC_OFF_PROTO_REF, FAST_IC_OFF_SHAPE, FAST_IC_OFF_SLOT_KIND, FAST_IC_SHAPE_PROTO_BIT,
    FAST_IC_STRIDE, FUNC_TAG_COMPILED, FinalizationCell, FinalizationRegistryData,
    GLOBAL_LEX_CELL_STRIDE, GLOBAL_LEX_CONST, GLOBAL_LEX_LET, GLOBAL_LEX_OFF_FLAGS,
    GLOBAL_LEX_OFF_VAL, GLOBAL_LEX_UNDECLARED, GenResumeKind, GenStatus, GeneratorData,
    GlobalLexCell, INLINE_PROP_SLOTS, IterKind, IteratorHelperData, IteratorHelperKind,
    IteratorHelperState, JsEnv, JsFunction, JsObject, MapData, OBJ_FLAGS_WRITABLE_ARRAY,
    OBJ_KIND_ARRAY, OBJ_KIND_FUNCTION, OBJ_KIND_MAP, OBJ_KIND_MAX_PROTO_CACHEABLE,
    OBJ_KIND_PROMISE, OBJ_KIND_SET, OBJ_OFF_ARRAY_CAP, OBJ_OFF_ARRAY_ELEM_KIND, OBJ_OFF_ARRAY_LEN,
    OBJ_OFF_ARRAY_PTR, OBJ_OFF_FLAGS_U32, OBJ_OFF_FN_ENV_RAW, OBJ_OFF_FN_FAST_ARITY,
    OBJ_OFF_FN_FAST_TABLE_SLOT, OBJ_OFF_FN_FLAGS, OBJ_OFF_FN_SCRIPT_ID, OBJ_OFF_FN_TABLE_SLOT,
    OBJ_OFF_FROZEN_ELEMENTS, OBJ_OFF_FUNC_TAG, OBJ_OFF_IS_PROTO, OBJ_OFF_KIND_TAG,
    OBJ_OFF_PROTO_RAW, OBJ_OFF_SHAPE, OBJ_OFF_SLOTS_HEAP_PTR, OBJ_OFF_SLOTS_INLINE, OBJ_SLOT_SHIFT,
    ObjectKind, PrivateKind, PrivateNameData, PrivateStorage, PromiseAllElementData,
    PromiseCombinatorMode, PromiseData, PromiseFinallyThunkData, PromiseReaction, PromiseState,
    PromiseTarget, PropSlots, ProxyData, RT_OFF_CALL_DEPTH, RT_OFF_ENVS_PTR,
    RT_OFF_FAST_ARRAY_PROTO, RT_OFF_FAST_CALL_DISABLED, RT_OFF_FAST_MAP_PROTO,
    RT_OFF_FAST_MATH_VALID, RT_OFF_FAST_PROMISE_PROTO, RT_OFF_FAST_SET_PROTO,
    RT_OFF_FAST_STRING_VALID, RT_OFF_GLOBAL_LEX_LEN, RT_OFF_GLOBAL_LEX_PTR, RT_OFF_GLOBAL_OBJ,
    RT_OFF_IC_TABLE_PTR, RT_OFF_OBJECTS_PTR, RT_OFF_PROTO_EPOCH, RT_OFF_STRINGS_PTR, RegExpData,
    RegExpStringIterData, STR_OFF_IS_UTF16, STR_OFF_LEN, STR_OFF_PTR, STR_SLOT_SHIFT, SetData,
    SharedArrayBufferData, SuspendKind, TypedArrayData, TypedArrayKind, WasmExportFnData, WeakKey,
};
pub use shape::{DICT_MODE_THRESHOLD, DictProps, PropertyAttrs, Shape, ShapeProp, ShapeTable};

use crate::bigint::JsBigInt;
use crate::js_string::JsString;
use crate::value::{GcRef, GcRoot, JsValue};

use arena::{EnvArena, ObjectArena, StringArena, TypedArena};
#[cfg(target_arch = "wasm32")]
use arena::{EnvArenaSlot, ObjectArenaSlot, StringArenaSlot};

/// Fixed capacity of the 8-byte-aligned linear-memory shadow root stack
/// (`16_384 * 8 = 128 KiB`). Because the backing buffer never reallocates,
/// compiled WASM functions cache its linear-memory base address in their
/// prologue for direct inline slot loads/stores while keeping every live
/// value precisely GC-rooted.
pub const SHADOW_STACK_CAPACITY: usize = 16_384;

/// Initial object count before the first automatic mark-sweep cycle.
const INITIAL_GC_THRESHOLD: usize = 8_192;

/// Byte-allocation trigger threshold for GC so large string/buffer loops reclaim
/// dead allocations promptly even when object count stays low.
const GC_BYTES_THRESHOLD: usize = 4 * 1024 * 1024;

/// Dense typed-arena tracing mark-sweep garbage collector.
#[repr(C)]
pub struct Heap {
    objects: ObjectArena,
    envs: EnvArena,
    strings: StringArena,
    bigints: TypedArena<JsBigInt>,
    accessors: TypedArena<(JsValue, JsValue)>,
    gc_threshold: usize,
    bytes_since_gc: usize,
    /// When true (or compiled with `--features gc-stress`), `should_collect()`
    /// triggers a full mark-sweep cycle on every uninhibited allocation check
    /// to surface missing GC shadow-stack roots deterministically.
    pub gc_stress: bool,
    pub collections: u64,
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
            gc_threshold: INITIAL_GC_THRESHOLD,
            bytes_since_gc: 0,
            gc_stress: cfg!(feature = "gc-stress"),
            collections: 0,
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

    #[inline]
    pub fn should_collect(&self) -> bool {
        self.gc_stress
            || self.live_count() >= self.gc_threshold
            || self.bytes_since_gc >= GC_BYTES_THRESHOLD
    }

    /// Charges heap growth (e.g. pushing elements into a live `Array`) toward the
    /// byte-budget GC trigger so repeated array-building calls reclaim garbage promptly.
    #[inline]
    pub fn charge_bytes(&mut self, bytes: usize) {
        self.bytes_since_gc = self.bytes_since_gc.saturating_add(bytes);
    }

    #[inline]
    pub fn alloc_string(&mut self, s: impl Into<JsString>) -> GcRef {
        let s = s.into();
        let bytes = s
            .utf16_len()
            .saturating_mul(if s.is_ascii() { 1 } else { 2 });
        self.bytes_since_gc = self.bytes_since_gc.saturating_add(bytes);
        self.total_allocated += 1;
        self.strings.alloc(s)
    }

    #[inline]
    pub fn alloc_bigint(&mut self, b: JsBigInt) -> GcRef {
        self.total_allocated += 1;
        self.bigints.alloc(b)
    }

    #[inline]
    pub fn alloc_object(&mut self, obj: JsObject) -> GcRef {
        match &obj.kind {
            ObjectKind::Array(elems) => {
                self.bytes_since_gc = self.bytes_since_gc.saturating_add(elems.len() * 8);
            }
            ObjectKind::ArrayBuffer(ab) => {
                self.bytes_since_gc = self.bytes_since_gc.saturating_add(ab.data.len());
            }
            ObjectKind::SharedArrayBuffer(sab) => {
                self.bytes_since_gc = self.bytes_since_gc.saturating_add(sab.data.len());
            }
            ObjectKind::WasmTable(t) => {
                self.bytes_since_gc = self.bytes_since_gc.saturating_add(t.elements.len() * 8);
            }
            ObjectKind::ShadowRealm(_) => {
                // Account for the owned child `Box<Runtime>` native footprint so
                // loops creating ephemeral `ShadowRealm`s trigger GC promptly.
                self.bytes_since_gc = self.bytes_since_gc.saturating_add(512 * 1024);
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
        self.objects.alloc(obj)
    }

    #[inline]
    pub fn alloc_env(&mut self, env: JsEnv) -> GcRef {
        self.total_allocated += 1;
        self.envs.alloc(env)
    }

    #[inline]
    pub fn alloc_accessor(&mut self, getter: JsValue, setter: JsValue) -> GcRef {
        self.total_allocated += 1;
        self.accessors.alloc((getter, setter))
    }

    #[inline]
    pub fn is_object_live(&self, r: GcRef) -> bool {
        self.objects.is_live(r)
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
        self.objects.get_mut(r)
    }

    #[inline]
    pub fn get_env(&self, r: GcRef) -> &JsEnv {
        self.envs.get(r)
    }

    #[inline]
    pub fn get_env_mut(&mut self, r: GcRef) -> &mut JsEnv {
        self.envs.get_mut(r)
    }

    #[inline]
    pub fn get_accessor(&self, r: GcRef) -> (JsValue, JsValue) {
        *self.accessors.get(r)
    }

    #[inline]
    pub fn set_accessor(&mut self, r: GcRef, new_getter: JsValue, new_setter: JsValue) {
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

    /// Runs a precise mark-sweep collection starting from `roots`, invoking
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

        // Prune dead weak keys from live WeakMaps & WeakSets BEFORE sweep clears mark bits!
        if !live_weak_maps.is_empty() {
            let mut dead_wm: Vec<(GcRef, Vec<WeakKey>)> = Vec::new();
            for &wm_ref in &live_weak_maps {
                let mut dead_keys = Vec::new();
                if let Some(obj) = self.objects.get_opt(wm_ref)
                    && let ObjectKind::WeakMap(entries) = &obj.kind
                {
                    for &k in entries.keys() {
                        if let WeakKey::Object(kr) = k
                            && !self.objects.is_marked(kr)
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
            for &ws_ref in &live_weak_sets {
                let mut dead_keys = Vec::new();
                if let Some(obj) = self.objects.get_opt(ws_ref)
                    && let ObjectKind::WeakSet(entries) = &obj.kind
                {
                    for &k in entries.iter() {
                        if let WeakKey::Object(kr) = k
                            && !self.objects.is_marked(kr)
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

        // Clear dead targets in live WeakRefs BEFORE sweep clears mark bits.
        if !live_weak_refs.is_empty() {
            let mut dead_wrs: Vec<GcRef> = Vec::new();
            for &wr_ref in &live_weak_refs {
                if let Some(obj) = self.objects.get_opt(wr_ref)
                    && let ObjectKind::WeakRef(Some(WeakKey::Object(tr))) = obj.kind
                    && !self.objects.is_marked(tr)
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

        // Clear dead targets & dead unregister tokens in live FinalizationRegistries BEFORE sweep.
        if !live_fin_regs.is_empty() {
            let mut updates: Vec<(GcRef, Vec<usize>, Vec<usize>)> = Vec::new();
            for &fr_ref in &live_fin_regs {
                let mut dead_targets = Vec::new();
                let mut dead_tokens = Vec::new();
                if let Some(obj) = self.objects.get_opt(fr_ref)
                    && let ObjectKind::FinalizationRegistry(fr) = &obj.kind
                {
                    for (idx, cell) in fr.cells.iter().enumerate() {
                        if let Some(WeakKey::Object(tr)) = cell.target
                            && !self.objects.is_marked(tr)
                        {
                            dead_targets.push(idx);
                        }
                        if let Some(WeakKey::Object(ur)) = cell.unregister_token
                            && !self.objects.is_marked(ur)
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

        pinned_collections.sort_unstable();
        pinned_collections.dedup();

        // Sweep non-object arenas in tight, finalizer-free loops.
        let mut freed = self.strings.sweep()
            + self.envs.sweep()
            + self.bigints.sweep()
            + self.accessors.sweep();

        // Sweep objects arena, compacting Map/Set tombstones on live collections and
        // running resource finalizers on unreachable objects.
        for (idx, slot) in self.objects.slots.iter_mut().enumerate() {
            if slot.val.gc_live {
                if slot.val.gc_marked {
                    slot.val.gc_marked = false;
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
                    match &slot.val.kind {
                        ObjectKind::RegExp(re) => self.regexp.free(re.handle),
                        ObjectKind::WasmModule(wm) => {
                            let _ = crate::host::host_module_unload(wm.mod_id);
                        }
                        ObjectKind::WasmInstance(wi) => {
                            self.dead_wasm_import_callbacks
                                .extend_from_slice(&wi.callback_ids);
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
                            self.dead_shadow_realms.push(*id);
                        }
                        ObjectKind::Function(JsFunction::WrappedRealmFn {
                            realm_id,
                            export_slot,
                            ..
                        }) => {
                            self.dead_wrapped_child_fns.push((*realm_id, *export_slot));
                        }
                        ObjectKind::Function(JsFunction::ParentRealmFn { export_slot }) => {
                            self.dead_wrapped_parent_fns.push(*export_slot);
                        }
                        ObjectKind::HostObject(data) => {
                            self.dead_host_objects.push(*data);
                        }
                        _ => {}
                    }
                    // Reset to empty dead ordinary object (`shape == 0`, `gc_live == false`)
                    // recycling pooled PromiseData boxes and dropping other owned buffers.
                    let dead = std::mem::replace(&mut slot.val, JsObject::new_ordinary(None));
                    if let ObjectKind::Promise(mut p) = dead.kind
                        && self.promise_pool.len() < 1024
                    {
                        p.reset_pending();
                        self.promise_pool.push(p);
                    }
                    self.objects.free.push(idx as u32);
                    self.objects.live_count -= 1;
                    freed += 1;
                }
            }
        }
        self.collections += 1;
        self.bytes_since_gc = 0;
        self.gc_threshold = (self.live_count().saturating_mul(2)).max(INITIAL_GC_THRESHOLD);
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

#[cfg(target_arch = "wasm32")]
const _: () = {
    use std::mem::{align_of, offset_of, size_of};
    assert!(offset_of!(JsObject, shape) == OBJ_OFF_SHAPE as usize);
    assert!(offset_of!(JsObject, is_proto) == OBJ_OFF_IS_PROTO as usize);
    assert!(offset_of!(JsObject, frozen_elements) == OBJ_OFF_FROZEN_ELEMENTS as usize);
    assert!(
        offset_of!(JsObject, slots) + offset_of!(PropSlots, heap_ptr)
            == OBJ_OFF_SLOTS_HEAP_PTR as usize
    );
    assert!(
        offset_of!(JsObject, slots) + offset_of!(PropSlots, inline)
            == OBJ_OFF_SLOTS_INLINE as usize
    );
    assert!(offset_of!(JsObject, kind) == OBJ_OFF_KIND_TAG as usize);
    // For `#[repr(C, u8)]`, the payload union starts at `align_of::<ObjectKind>()`.
    assert!(align_of::<ObjectKind>() == 8);
    assert!(offset_of!(JsObject, kind) + align_of::<ObjectKind>() == OBJ_OFF_ARRAY_PTR as usize);
    assert!(offset_of!(JsArray, ptr) == 0);
    assert!(offset_of!(JsArray, len) == 4);
    assert!(offset_of!(JsArray, cap) == 8);
    assert!(offset_of!(JsArray, elem_kind) == 12);
    assert!(
        offset_of!(JsObject, kind) + align_of::<ObjectKind>() + offset_of!(JsArray, len)
            == OBJ_OFF_ARRAY_LEN as usize
    );
    assert!(
        offset_of!(JsObject, kind) + align_of::<ObjectKind>() + offset_of!(JsArray, cap)
            == OBJ_OFF_ARRAY_CAP as usize
    );
    assert!(
        offset_of!(JsObject, kind) + align_of::<ObjectKind>() + offset_of!(JsArray, elem_kind)
            == OBJ_OFF_ARRAY_ELEM_KIND as usize
    );
    assert!(offset_of!(JsObject, is_proto) == OBJ_OFF_FLAGS_U32 as usize);
    assert!(offset_of!(JsObject, extensible) == OBJ_OFF_FLAGS_U32 as usize + 1);
    assert!(offset_of!(JsObject, sealed_elements) == OBJ_OFF_FLAGS_U32 as usize + 2);
    assert!(offset_of!(JsObject, frozen_elements) == OBJ_OFF_FLAGS_U32 as usize + 3);
    assert!(align_of::<JsFunction>() == 8);
    assert!(offset_of!(JsObject, kind) + align_of::<ObjectKind>() == OBJ_OFF_FUNC_TAG as usize);
    let fn_base = offset_of!(JsObject, kind) + align_of::<ObjectKind>() + align_of::<JsFunction>();
    assert!(fn_base + offset_of!(CompiledFnData, script_id) == OBJ_OFF_FN_SCRIPT_ID as usize);
    assert!(fn_base + offset_of!(CompiledFnData, table_slot) == OBJ_OFF_FN_TABLE_SLOT as usize);
    assert!(fn_base + offset_of!(CompiledFnData, env_raw) == OBJ_OFF_FN_ENV_RAW as usize);
    assert!(
        fn_base + offset_of!(CompiledFnData, fast_table_slot)
            == OBJ_OFF_FN_FAST_TABLE_SLOT as usize
    );
    assert!(fn_base + offset_of!(CompiledFnData, fast_arity) == OBJ_OFF_FN_FAST_ARITY as usize);
    assert!(fn_base + offset_of!(CompiledFnData, flags) == OBJ_OFF_FN_FLAGS as usize);
    assert!(offset_of!(JsObject, proto_raw) == OBJ_OFF_PROTO_RAW as usize);
    assert!(size_of::<JsObject>() <= (1usize << OBJ_SLOT_SHIFT));
    assert!(size_of::<ObjectArenaSlot>() == (1usize << OBJ_SLOT_SHIFT));
    assert!(size_of::<JsEnv>() <= (1usize << ENV_SLOT_SHIFT));
    assert!(size_of::<EnvArenaSlot>() == (1usize << ENV_SLOT_SHIFT));
    assert!(offset_of!(JsEnv, slots) + offset_of!(JsSlotVec, ptr) == ENV_OFF_SLOTS_PTR as usize);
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
}
