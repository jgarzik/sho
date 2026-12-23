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
    pub is_async: bool,
    pub eval_promise: Option<GcRef>,
}
