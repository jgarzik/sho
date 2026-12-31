//! Inline caches (`PropIc`, `FastIc`), compiled script/function metadata,
//! lazy delazification tables, and ES module record types.

use crate::value::{GcRef, JsValue, SymId};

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
    pub uses_new_target: bool,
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
    /// Cached Tier-0 bytecode module for cold lazy invocations prior to WASM tier-up.
    pub bytecode: Option<std::rc::Rc<crate::vm::BytecodeModule>>,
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
    pub uses_new_target: bool,
    pub needs_outer_env: bool,
    pub is_immutable_self_fn: bool,
    /// Index into `CompiledScript::lazy_funcs`, or `u32::MAX` if eagerly compiled.
    pub lazy_idx: u32,
    pub arrow_span: Option<(u32, u32)>,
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
/// - `FAST_IC_KIND_MODULE_GETTER` (`3`): own non-configurable ES module
///   namespace `ModuleGetter { env: holder_ref, slot }` on a null-prototype
///   ordinary receiver pinned by `proto_ref = obj_ref | FAST_IC_NS_RECEIVER_BIT`.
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
/// Single Tier-2 JS-SSA compiled function produced alongside a baseline Tier-2
/// Cranelift module in the background compiler.
#[derive(Clone, Debug)]
pub struct SsaCompiledEntry {
    pub compile_id: u64,
    pub func_idx: u32,
    pub table_slot: u32,
    pub fast_table_slot: Option<u32>,
    pub fast_arity: u8,
    pub is_strict: bool,
    pub respec_ast: Option<std::sync::Arc<crate::ast::FuncNode>>,
    pub ssa_func: std::sync::Arc<crate::jit_ssa::SsaFunc>,
    pub compiled: crate::jit_ssa::SsaCompiledFunc,
}

/// Completed background Tier-2 optimization payload (baseline Cranelift module
/// plus any per-function JS-SSA native specializations).
#[derive(Debug)]
pub struct Tier2Bundle {
    pub baseline: Option<crate::clif_emit::NativeCompiledModule>,
    pub ssa_funcs: Vec<SsaCompiledEntry>,
}

/// Per-script compiled metadata, constant pools, inline caches, and native code.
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
    /// First non-whitespace location in the original module (one-based).
    pub module_entry: Option<(u32, u32)>,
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
    /// Native W^X executable machine code arena owning this script's functions.
    pub native_code: Option<std::sync::Arc<shoken::jit::CodeArena>>,
    /// Tier-1 arenas kept alive after Tier-2 swap until the script is unloaded
    /// (in case any Tier-1 frames are still active on the call stack).
    pub retired_arenas: Vec<std::sync::Arc<shoken::jit::CodeArena>>,
    /// Retained native `ClifModule` IR for background Tier-2 optimization
    /// (dropped once Tier-2 finishes).
    pub clif_module: Option<std::sync::Arc<crate::clif_ir::ClifModule>>,
    /// `Runtime::func_table` slots owned by this script (recycled on unload and
    /// patched in-place upon Tier-2 promotion).
    pub export_slots: Vec<u32>,
    /// Completion slot for in-flight background Cranelift Tier-2 compilation.
    pub tier2_pending: Option<std::sync::Arc<std::sync::OnceLock<Tier2Bundle>>>,
    /// Per-function feedback vectors and retained ASTs for Rank-2 JS-SSA Tier-2.
    pub feedback: crate::feedback::ScriptFeedback,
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
    pub is_async: bool,
    pub eval_promise: Option<GcRef>,
}

impl super::Runtime {
    /// Populates `prop_ics[ic_idx]` and `fast_ics[ic_idx]` after a cache miss
    /// on `obj_ref[key]` succeeded in `get_property_sym`.
    pub(crate) fn populate_get_prop_ic(
        &mut self,
        script_id: usize,
        ic_idx: usize,
        obj_ref: GcRef,
        key: SymId,
    ) {
        let obj = self.heap.get_object(obj_ref);
        let shape_id = obj.shape.0;
        if matches!(obj.kind, crate::gc::ObjectKind::Ordinary)
            && shape_id >= 2
            && let Some(prop) = self.shapes.lookup(obj.shape, key)
        {
            if !prop.attrs.is_accessor() {
                let entry = PropIcEntry {
                    shape_id,
                    slot: prop.slot,
                    holder_ref: PROP_IC_NO_HOLDER,
                    proto_ref: PROP_IC_NO_PROTO,
                    proto_epoch: 0,
                };
                let script = self.scripts[script_id].as_mut().expect("script registered");
                script.prop_ics[ic_idx].insert(entry);
                script.fast_ics[ic_idx].insert_own(shape_id, prop.slot);
                return;
            }
            if !prop.attrs.configurable()
                && obj.proto().is_none()
                && !obj.is_dict()
                && (obj_ref.0 & crate::gc::FAST_IC_NS_RECEIVER_BIT) == 0
                && let Some(acc_ref) = obj.slots[prop.slot as usize].as_accessor_ref()
                && let Some(getter_ref) = self.heap.get_accessor(acc_ref).0.as_object_ref()
                && let crate::gc::ObjectKind::Function(crate::gc::JsFunction::ModuleGetter {
                    env,
                    slot,
                }) = self.heap.get_object(getter_ref).kind
                && slot <= u16::MAX as u32
                && (slot as usize) < self.heap.get_env(env).slots.len()
            {
                // Mark the namespace object so sweeping it bumps `proto_epoch`
                // and keeps receiver-pinned `FAST_IC_KIND_MODULE_GETTER` ABA-safe.
                let nobj = self.heap.get_object_mut(obj_ref);
                if !nobj.is_proto {
                    nobj.is_proto = true;
                }
                let epoch = self.proto_epoch;
                self.scripts[script_id]
                    .as_mut()
                    .expect("script registered")
                    .fast_ics[ic_idx]
                    .insert_proto(
                        epoch,
                        shape_id,
                        obj_ref.0 | crate::gc::FAST_IC_NS_RECEIVER_BIT,
                        env.0,
                        (crate::gc::FAST_IC_KIND_MODULE_GETTER << 16) | slot,
                    );
            }
            return;
        }
        let proto_cacheable_kind = matches!(obj.kind, crate::gc::ObjectKind::Ordinary)
            || (matches!(
                obj.kind,
                crate::gc::ObjectKind::Array(_)
                    | crate::gc::ObjectKind::Map(_)
                    | crate::gc::ObjectKind::Set(_)
                    | crate::gc::ObjectKind::Promise(_)
                    | crate::gc::ObjectKind::Function(_)
                    | crate::gc::ObjectKind::TypedArray(_)
            ) && key != crate::intern::SYM_LENGTH
                && self.interner.array_index(key).is_none());
        if !proto_cacheable_kind || obj.is_dict() || obj.lookup_prop(&self.shapes, key).is_some() {
            return;
        }
        let Some(first_proto) = obj.proto() else {
            return;
        };
        let mut cur = Some(first_proto);
        let mut hops = 0usize;
        while let Some(p_ref) = cur {
            if hops > 16 {
                break;
            }
            hops += 1;
            let pobj = self.heap.get_object_mut(p_ref);
            if !pobj.is_proto {
                pobj.is_proto = true;
            }
            if !matches!(
                pobj.kind,
                crate::gc::ObjectKind::Ordinary
                    | crate::gc::ObjectKind::Array(_)
                    | crate::gc::ObjectKind::Function(_)
            ) {
                break;
            }
            if matches!(pobj.kind, crate::gc::ObjectKind::Array(_))
                && key == crate::intern::SYM_LENGTH
            {
                break;
            }
            if let Some(prop) = pobj.lookup_prop(&self.shapes, key) {
                if !pobj.is_dict() {
                    if !prop.attrs.is_accessor() {
                        let entry = PropIcEntry {
                            shape_id,
                            slot: prop.slot,
                            holder_ref: p_ref.0,
                            proto_ref: first_proto.0,
                            proto_epoch: self.proto_epoch,
                        };
                        let epoch = self.proto_epoch;
                        let script = self.scripts[script_id].as_mut().expect("script registered");
                        script.prop_ics[ic_idx].insert(entry);
                        if prop.slot <= u16::MAX as u32 {
                            script.fast_ics[ic_idx].insert_proto(
                                epoch,
                                shape_id,
                                first_proto.0,
                                p_ref.0,
                                (crate::gc::FAST_IC_KIND_PROTO_DATA << 16) | prop.slot,
                            );
                        }
                    } else if let Some(acc_ref) = pobj.slots[prop.slot as usize].as_accessor_ref()
                        && let Some(getter_ref) = self.heap.get_accessor(acc_ref).0.as_object_ref()
                        && let crate::gc::ObjectKind::Function(crate::gc::JsFunction::Compiled(cf)) =
                            self.heap.get_object(getter_ref).kind
                        && (cf.flags & crate::gc::CompiledFnData::FLAG_SLOW_CALL_MASK) == 0
                    {
                        let epoch = self.proto_epoch;
                        self.scripts[script_id]
                            .as_mut()
                            .expect("script registered")
                            .fast_ics[ic_idx]
                            .insert_proto(
                                epoch,
                                shape_id,
                                first_proto.0,
                                getter_ref.0,
                                crate::gc::FAST_IC_KIND_PROTO_GETTER << 16,
                            );
                    }
                }
                break;
            }
            cur = pobj.proto();
        }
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
        if self.script_fast_ok.len() <= idx {
            self.script_fast_ok.resize(idx + 1, 0);
        }
        let ic_ptr = if script.fast_ics.is_empty() {
            0
        } else {
            script.fast_ics.as_ptr() as usize
        };
        let fast_ok = u8::from(script.hotness >= script.tier_up_threshold);
        self.scripts[idx] = Some(script);
        self.script_ic_ptrs[idx] = ic_ptr;
        self.script_fast_ok[idx] = fast_ok;
        self.fast_ic_ptrs = self.script_ic_ptrs.as_ptr() as usize;
        self.script_fast_ok_ptr = self.script_fast_ok.as_ptr() as usize;
    }

    /// Updates the per-script fast-call eligibility flag (`1` once Tier-2/AOT).
    #[inline]
    pub fn set_script_fast_ok(&mut self, script_id: u32, flag: u8) {
        let idx = script_id as usize;
        if idx >= self.script_fast_ok.len() {
            self.script_fast_ok.resize(idx + 1, 0);
            self.script_fast_ok_ptr = self.script_fast_ok.as_ptr() as usize;
        }
        self.script_fast_ok[idx] = flag;
    }

    /// Returns `true` when `script_id` has completed/bypassed Tier-2 hotness
    /// gating and may be invoked via direct register-ABI `call_indirect`.
    #[inline]
    pub fn is_script_fast_ok(&self, script_id: u32) -> bool {
        self.script_fast_ok
            .get(script_id as usize)
            .copied()
            .unwrap_or(0)
            != 0
    }

    /// Allocates a non-zero slot in `func_table`, stores `ptr`, and keeps
    /// `func_table_ptr` synchronized for inline `call_indirect` dispatch.
    pub fn alloc_func_table_slot(&mut self, ptr: *const u8) -> u32 {
        if let Some(slot) = self.func_table_free.pop() {
            self.func_table[slot as usize] = ptr;
            return slot;
        }
        if self.func_table.is_empty() {
            self.func_table.push(std::ptr::null());
        }
        let slot = self.func_table.len() as u32;
        self.func_table.push(ptr);
        self.func_table_ptr = self.func_table.as_ptr() as usize;
        slot
    }

    /// Updates an already-allocated `func_table` slot (e.g., on Tier-2 upgrade).
    #[inline]
    pub fn patch_func_table_slot(&mut self, slot: u32, ptr: *const u8) {
        if let Some(entry) = self.func_table.get_mut(slot as usize) {
            *entry = ptr;
        }
    }

    /// Nulls and recycles a previously allocated `func_table` slot.
    pub fn free_func_table_slot(&mut self, slot: u32) {
        if slot == 0 {
            return;
        }
        if let Some(entry) = self.func_table.get_mut(slot as usize)
            && !entry.is_null()
        {
            *entry = std::ptr::null();
            self.func_table_free.push(slot);
            // Bump `proto_epoch` so any live `GuardGlobalCallee` referencing a
            // recycled `table_slot` invalidates immediately.
            self.proto_epoch = self.proto_epoch.wrapping_add(1);
        }
    }

    /// Installs any completed background Cranelift Tier-2 native compilations
    /// (baseline + JS-SSA specializations) into `func_table`, retaining prior
    /// arenas in `retired_arenas` until script unload so active frames stay valid.
    pub fn poll_pending_tier2(&mut self) {
        if self.pending_tier2_scripts.is_empty() {
            return;
        }
        let mut idx = 0;
        while idx < self.pending_tier2_scripts.len() {
            let sid = self.pending_tier2_scripts[idx];
            let is_ready = self
                .scripts
                .get(sid as usize)
                .and_then(|s| s.as_ref())
                .and_then(|s| s.tier2_pending.as_ref())
                .is_some_and(|cell| cell.get().is_some());
            if !is_ready {
                if self
                    .scripts
                    .get(sid as usize)
                    .and_then(|s| s.as_ref())
                    .is_none_or(|s| s.tier2_pending.is_none())
                {
                    self.pending_tier2_scripts.swap_remove(idx);
                } else {
                    idx += 1;
                }
                continue;
            }
            self.pending_tier2_scripts.swap_remove(idx);

            let mut patches: Vec<(u32, *const u8)> = Vec::new();
            let mut ssa_installs: Vec<(
                crate::jit_ssa::SsaTier2Meta,
                Vec<crate::jit_ssa::SsaStackMapEntry>,
                *const u8,
                Option<*const u8>,
            )> = Vec::new();

            if let Some(Some(script)) = self.scripts.get_mut(sid as usize) {
                let pending_arc = script.tier2_pending.take();
                script.clif_module = None;
                script.feedback.release_asts();
                if let Some(cell) = pending_arc
                    && let Some(bundle) = cell.get()
                {
                    // 1. Install baseline Tier-2 Cranelift module first so every
                    //    slot has a fast baseline pointer (also used as deopt target).
                    let mut baseline_slot_ptrs: crate::fxhash::FxHashMap<u32, *const u8> =
                        crate::fxhash::FxHashMap::default();
                    if let Some(ref base_mod) = bundle.baseline
                        && base_mod.export_offsets.len() == script.export_slots.len()
                    {
                        if let Some(old) = script.native_code.replace(base_mod.arena.clone()) {
                            script.retired_arenas.push(old);
                        }
                        let base = base_mod.arena.base();
                        for (&slot, &off) in script
                            .export_slots
                            .iter()
                            .zip(base_mod.export_offsets.iter())
                        {
                            // SAFETY: `off.0` is an in-bounds entry offset returned by `compile_clif_module`.
                            let ptr = unsafe { base.add(off.0) };
                            patches.push((slot, ptr));
                            baseline_slot_ptrs.insert(slot, ptr);
                        }
                    }

                    // 2. Overlay eligible per-function JS-SSA native specializations.
                    for entry in &bundle.ssa_funcs {
                        let base_std = baseline_slot_ptrs
                            .get(&entry.table_slot)
                            .copied()
                            .or_else(|| self.func_table.get(entry.table_slot as usize).copied())
                            .unwrap_or(std::ptr::null());
                        if base_std.is_null() {
                            continue;
                        }
                        let base_fast = entry.fast_table_slot.and_then(|fs| {
                            baseline_slot_ptrs
                                .get(&fs)
                                .copied()
                                .or_else(|| self.func_table.get(fs as usize).copied())
                        });
                        let arena = entry.compiled.arena.clone();
                        // SAFETY: `std_offset` and `fast_offset` are valid entry offsets inside `arena`.
                        let ssa_std_ptr = unsafe { arena.base().add(entry.compiled.std_offset.0) };
                        let ssa_fast_ptr = entry.compiled.fast_offset.map(|fo| unsafe {
                            // SAFETY: `fo.0` is an in-bounds entry offset inside `arena`.
                            arena.base().add(fo.0)
                        });
                        let meta = crate::jit_ssa::SsaTier2Meta {
                            compile_id: entry.compile_id,
                            script_id: sid,
                            func_idx: entry.func_idx,
                            table_slot: entry.table_slot,
                            fast_table_slot: entry.fast_table_slot,
                            fast_arity: entry.fast_arity,
                            baseline_std_ptr: base_std,
                            baseline_fast_ptr: base_fast,
                            is_strict: entry.is_strict,
                            respec_ast: entry.respec_ast.clone(),
                            ssa_func: entry.ssa_func.clone(),
                            arena,
                        };
                        ssa_installs.push((
                            meta,
                            entry.compiled.stack_maps.clone(),
                            ssa_std_ptr,
                            ssa_fast_ptr,
                        ));
                    }
                }
            }
            for (slot, ptr) in patches {
                self.patch_func_table_slot(slot, ptr);
            }
            for (meta, maps, ssa_std_ptr, ssa_fast_ptr) in ssa_installs {
                self.ssa_stack_maps.register(sid, &meta.arena, maps);
                let key = meta.compile_id;
                let std_slot = meta.table_slot;
                let fast_slot = meta.fast_table_slot;
                self.ssa_tier2_metas.insert(key, meta);
                self.patch_func_table_slot(std_slot, ssa_std_ptr);
                if let (Some(fs), Some(fp)) = (fast_slot, ssa_fast_ptr) {
                    self.patch_func_table_slot(fs, fp);
                }
            }
        }
    }

    /// Clears `script_id` from `scripts` and zeroes its `script_ic_ptrs` entry.
    pub fn unregister_script(&mut self, script_id: u32) -> Option<CompiledScript> {
        let idx = script_id as usize;
        if idx < self.script_ic_ptrs.len() {
            self.script_ic_ptrs[idx] = 0;
        }
        if idx < self.script_fast_ok.len() {
            self.script_fast_ok[idx] = 0;
        }
        let removed = self.scripts.get_mut(idx).and_then(Option::take);
        self.pending_tier2_scripts.retain(|&id| id != script_id);
        self.ssa_stack_maps.unregister_script(script_id);
        self.ssa_tier2_metas.retain(|_, m| m.script_id != script_id);
        if let Some(ref script) = removed {
            for &slot in &script.export_slots {
                self.free_func_table_slot(slot);
            }
        }
        removed
    }

    /// Registers one dynamic script awaiting Tier-2 Cranelift promotion.
    #[inline]
    pub fn inc_unoptimized_scripts(&mut self) {
        self.unoptimized_scripts = self.unoptimized_scripts.saturating_add(1);
    }

    /// Pushes `script_id` onto the active call stack with O(1) liveness count.
    #[inline]
    pub fn push_active_script(&mut self, script_id: u32) {
        self.active_scripts.push(script_id);
        let idx = script_id as usize;
        if idx >= self.active_script_counts.len() {
            self.active_script_counts.resize(idx + 1, 0);
        }
        self.active_script_counts[idx] += 1;
    }

    /// Pops the top `script_id` from the active call stack.
    #[inline]
    pub fn pop_active_script(&mut self) {
        if let Some(script_id) = self.active_scripts.pop()
            && let Some(c) = self.active_script_counts.get_mut(script_id as usize)
        {
            *c -= 1;
        }
    }

    /// O(1) check whether `script_id` is currently active on the call stack.
    #[inline]
    pub fn is_script_active(&self, script_id: u32) -> bool {
        self.active_script_counts
            .get(script_id as usize)
            .copied()
            .unwrap_or(0)
            != 0
    }

    /// Marks one dynamic script as promoted or unloaded.
    #[inline]
    pub fn dec_unoptimized_scripts(&mut self) {
        if self.unoptimized_scripts > 0 {
            self.unoptimized_scripts -= 1;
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
        let mut slots_to_free: Vec<u32> = Vec::new();
        let mut unloaded_sids: Vec<u32> = Vec::new();
        for (idx, slot) in self.scripts.iter_mut().enumerate() {
            let sid = idx as u32;
            if let Some(script) = slot
                && live_ids.binary_search(&sid).is_err()
            {
                if script.hotness < script.tier_up_threshold {
                    unloaded_unopt = unloaded_unopt.saturating_add(1);
                }
                slots_to_free.extend_from_slice(&script.export_slots);
                unloaded_sids.push(sid);
                *slot = None;
                if idx < self.script_ic_ptrs.len() {
                    self.script_ic_ptrs[idx] = 0;
                }
                if idx < self.script_fast_ok.len() {
                    self.script_fast_ok[idx] = 0;
                }
            }
        }
        if !unloaded_sids.is_empty() {
            if !self.pending_tier2_scripts.is_empty() {
                self.pending_tier2_scripts
                    .retain(|id| unloaded_sids.binary_search(id).is_err());
            }
            for &sid in &unloaded_sids {
                self.ssa_stack_maps.unregister_script(sid);
            }
            self.ssa_tier2_metas
                .retain(|_, m| unloaded_sids.binary_search(&m.script_id).is_err());
        }
        for slot in slots_to_free {
            self.free_func_table_slot(slot);
        }
        for _ in 0..unloaded_unopt {
            self.dec_unoptimized_scripts();
        }
    }
}

impl CompiledScript {
    pub(crate) fn module_entry(source: &str) -> (u32, u32) {
        let (mut line, mut column) = (1, 1);
        let mut previous_cr = false;
        for c in source.chars() {
            match c {
                '\n' if previous_cr => {}
                '\r' | '\n' | '\u{2028}' | '\u{2029}' => {
                    line += 1;
                    column = 1;
                }
                c if c.is_whitespace() || c == '\u{feff}' => column += 1,
                _ => break,
            }
            previous_cr = c == '\r';
        }
        (line, column)
    }

    pub(crate) fn cjs_entry(wrapped: &str) -> Option<(u32, u32)> {
        // The synthetic CommonJS function header occupies one line.
        wrapped
            .split_once('\n')
            .map(|(_, src)| Self::module_entry(src))
    }
}
