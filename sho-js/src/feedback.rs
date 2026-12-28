//! Per-function and per-script runtime type/call/property/element feedback
//! vectors shared between Tier-0 (`vm`), Tier-1 (`compiler`/`runtime`), and the
//! Rank-2 JS-semantic SSA Tier-2 optimizer (`jit_ssa`).
//!
//! Feedback collection is strictly bounded to the cold/warmup profiling window
//! (`PROFILE_CALL_LIMIT` calls per function) so steady-state execution pays
//! zero profiling overhead once a site stabilizes or Tier-2 is installed.

use std::sync::Arc;

use crate::ast::FuncNode;
use crate::fxhash::FxHashMap as HashMap;
use crate::gc::{ObjectKind, TypedArrayKind};
use crate::runtime::Runtime;
use crate::value::{GcRef, JsValue, ShapeId};

/// Maximum calls per function during which Tier-0/Tier-1 actively samples
/// parameter types and call/property/element sites.
pub const PROFILE_CALL_LIMIT: u32 = 64;

/// Maximum polymorphic targets tracked at a call or property site before
/// transitioning to megamorphic.
pub const MAX_POLY_TARGETS: usize = 4;

/// Deoptimization reason flags persisted on [`FunctionFeedback::deopt_reasons`]
/// so Tier-2 never enters a deopt loop for the same speculative assumption.
pub mod deopt_reason {
    pub const INT32_OVERFLOW: u32 = 1 << 0;
    pub const PARAM_TYPE: u32 = 1 << 1;
    pub const SHAPE: u32 = 1 << 2;
    pub const TYPED_ARRAY: u32 = 1 << 3;
    pub const DENSE_ARRAY: u32 = 1 << 4;
    pub const CALLEE: u32 = 1 << 5;
    pub const BOUNDS: u32 = 1 << 6;
    pub const LOOP_BOUND: u32 = 1 << 7;
}

/// Compact bitmask lattice of observed runtime value representations.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct TypeFeedback(pub u8);

impl TypeFeedback {
    pub const NONE: Self = Self(0);
    pub const INT32: Self = Self(1 << 0);
    pub const F64: Self = Self(1 << 1);
    pub const BOOL: Self = Self(1 << 2);
    pub const STRING: Self = Self(1 << 3);
    pub const OBJECT: Self = Self(1 << 4);
    pub const TYPED_ARRAY: Self = Self(1 << 5);
    pub const DENSE_ARRAY: Self = Self(1 << 6);
    pub const OTHER: Self = Self(1 << 7);

    /// Classifies `val` in O(1) without allocating or invoking user JS.
    #[inline]
    pub fn classify(rt: &Runtime, val: JsValue) -> Self {
        if let Some(n) = val.as_int() {
            if i32::try_from(n).is_ok() {
                Self::INT32
            } else {
                Self::F64
            }
        } else if val.is_number() {
            Self::F64
        } else if val.is_bool() {
            Self::BOOL
        } else if val.is_string() {
            Self::STRING
        } else if let Some(obj_ref) = val.as_object_ref() {
            match &rt.heap.get_object(obj_ref).kind {
                ObjectKind::TypedArray(_) => Self::TYPED_ARRAY,
                ObjectKind::Array(_) => Self::DENSE_ARRAY,
                _ => Self::OBJECT,
            }
        } else {
            Self::OTHER
        }
    }

    #[inline]
    pub fn merge(&mut self, other: Self) {
        self.0 |= other.0;
    }

    #[inline]
    pub fn observe(&mut self, rt: &Runtime, val: JsValue) {
        self.0 |= Self::classify(rt, val).0;
    }

    #[inline]
    pub const fn is_empty(self) -> bool {
        self.0 == 0
    }

    /// True iff every observed value was a signed 32-bit integer.
    #[inline]
    pub const fn is_always_int32(self) -> bool {
        self.0 == Self::INT32.0
    }

    /// True iff every observed value was a JS number (`Int32` or `F64`).
    #[inline]
    pub const fn is_always_number(self) -> bool {
        self.0 != 0 && (self.0 & !(Self::INT32.0 | Self::F64.0)) == 0
    }

    /// True iff every observed value was a `TypedArray`.
    #[inline]
    pub const fn is_always_typed_array(self) -> bool {
        self.0 == Self::TYPED_ARRAY.0
    }

    /// True iff every observed value was a dense `Array`.
    #[inline]
    pub const fn is_always_dense_array(self) -> bool {
        self.0 == Self::DENSE_ARRAY.0
    }
}

/// Recorded callee target identity at a call site (`Uninit -> Mono -> Poly -> Mega`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum CallSiteFeedback {
    #[default]
    Uninit,
    Mono {
        script_id: u32,
        func_idx: u32,
        table_slot: u32,
        fast_slot: u32,
        hits: u32,
    },
    Poly {
        targets: [(u32, u32); MAX_POLY_TARGETS],
        len: u8,
    },
    Mega,
}

impl CallSiteFeedback {
    pub fn observe_compiled(
        &mut self,
        script_id: u32,
        func_idx: u32,
        table_slot: u32,
        fast_slot: u32,
    ) {
        match self {
            Self::Uninit => {
                *self = Self::Mono {
                    script_id,
                    func_idx,
                    table_slot,
                    fast_slot,
                    hits: 1,
                };
            }
            Self::Mono {
                script_id: s,
                func_idx: f,
                hits,
                ..
            } => {
                if *s == script_id && *f == func_idx {
                    *hits = hits.saturating_add(1);
                } else {
                    let mut targets = [(0u32, 0u32); MAX_POLY_TARGETS];
                    targets[0] = (*s, *f);
                    targets[1] = (script_id, func_idx);
                    *self = Self::Poly { targets, len: 2 };
                }
            }
            Self::Poly { targets, len } => {
                let n = *len as usize;
                if targets[..n].contains(&(script_id, func_idx)) {
                    return;
                }
                if n < MAX_POLY_TARGETS {
                    targets[n] = (script_id, func_idx);
                    *len = (n + 1) as u8;
                } else {
                    *self = Self::Mega;
                }
            }
            Self::Mega => {}
        }
    }

    pub fn observe_non_compiled(&mut self) {
        *self = Self::Mega;
    }

    pub fn merge(&mut self, other: &Self) {
        match *other {
            Self::Uninit => {}
            Self::Mono {
                script_id,
                func_idx,
                table_slot,
                fast_slot,
                ..
            } => self.observe_compiled(script_id, func_idx, table_slot, fast_slot),
            Self::Poly { targets, len } => {
                for &(sid, fidx) in &targets[..len as usize] {
                    self.observe_compiled(sid, fidx, u32::MAX, u32::MAX);
                }
            }
            Self::Mega => *self = Self::Mega,
        }
    }
}

/// Recorded receiver shape / slot layout at a property access site.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum PropSiteFeedback {
    #[default]
    Uninit,
    Mono {
        shape: ShapeId,
        slot: u16,
        is_inline: bool,
        is_proto: bool,
        holder_shape: ShapeId,
        hits: u32,
    },
    Poly {
        shapes: [ShapeId; MAX_POLY_TARGETS],
        len: u8,
    },
    Mega,
}

impl PropSiteFeedback {
    pub fn observe_own(&mut self, shape: ShapeId, slot: u16, is_inline: bool) {
        match self {
            Self::Uninit => {
                *self = Self::Mono {
                    shape,
                    slot,
                    is_inline,
                    is_proto: false,
                    holder_shape: shape,
                    hits: 1,
                };
            }
            Self::Mono {
                shape: s,
                slot: sl,
                is_inline: inl,
                is_proto,
                hits,
                ..
            } => {
                if !*is_proto && *s == shape && *sl == slot && *inl == is_inline {
                    *hits = hits.saturating_add(1);
                } else {
                    let mut shapes = [ShapeId(0); MAX_POLY_TARGETS];
                    shapes[0] = *s;
                    shapes[1] = shape;
                    *self = Self::Poly { shapes, len: 2 };
                }
            }
            Self::Poly { shapes, len } => {
                let n = *len as usize;
                if shapes[..n].contains(&shape) {
                    return;
                }
                if n < MAX_POLY_TARGETS {
                    shapes[n] = shape;
                    *len = (n + 1) as u8;
                } else {
                    *self = Self::Mega;
                }
            }
            Self::Mega => {}
        }
    }

    pub fn observe_proto(
        &mut self,
        shape: ShapeId,
        holder_shape: ShapeId,
        slot: u16,
        is_inline: bool,
    ) {
        match self {
            Self::Uninit => {
                *self = Self::Mono {
                    shape,
                    slot,
                    is_inline,
                    is_proto: true,
                    holder_shape,
                    hits: 1,
                };
            }
            Self::Mono {
                shape: s,
                slot: sl,
                is_inline: inl,
                is_proto,
                holder_shape: hs,
                hits,
            } => {
                if *is_proto
                    && *s == shape
                    && *hs == holder_shape
                    && *sl == slot
                    && *inl == is_inline
                {
                    *hits = hits.saturating_add(1);
                } else {
                    let mut shapes = [ShapeId(0); MAX_POLY_TARGETS];
                    shapes[0] = *s;
                    shapes[1] = shape;
                    *self = Self::Poly { shapes, len: 2 };
                }
            }
            Self::Poly { shapes, len } => {
                let n = *len as usize;
                if shapes[..n].contains(&shape) {
                    return;
                }
                if n < MAX_POLY_TARGETS {
                    shapes[n] = shape;
                    *len = (n + 1) as u8;
                } else {
                    *self = Self::Mega;
                }
            }
            Self::Mega => {}
        }
    }

    pub fn observe_megamorphic(&mut self) {
        *self = Self::Mega;
    }

    pub fn merge(&mut self, other: &Self) {
        match *other {
            Self::Uninit => {}
            Self::Mono {
                shape,
                slot,
                is_inline,
                is_proto: false,
                ..
            } => self.observe_own(shape, slot, is_inline),
            Self::Mono {
                shape,
                slot,
                is_inline,
                is_proto: true,
                holder_shape,
                ..
            } => self.observe_proto(shape, holder_shape, slot, is_inline),
            Self::Poly { shapes, len } => {
                for &sh in &shapes[..len as usize] {
                    self.observe_own(sh, 0, true);
                }
            }
            Self::Mega => self.observe_megamorphic(),
        }
    }
}

/// Recorded indexed-access receiver kind (`TypedArray` or dense `Array`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum ElemSiteFeedback {
    #[default]
    Uninit,
    TypedArray {
        kind: TypedArrayKind,
        hits: u32,
        saw_oob: bool,
    },
    DenseArray {
        elem_kind: u8,
        hits: u32,
        saw_oob: bool,
    },
    Poly,
}

impl ElemSiteFeedback {
    pub fn observe_obj(&mut self, rt: &Runtime, obj_ref: GcRef, oob: bool) {
        match &rt.heap.get_object(obj_ref).kind {
            ObjectKind::TypedArray(ta) => self.observe_typed_array(ta.kind, oob),
            ObjectKind::Array(arr) => self.observe_dense_array(arr.elem_kind(), oob),
            _ => *self = Self::Poly,
        }
    }

    pub fn observe_typed_array(&mut self, kind: TypedArrayKind, oob: bool) {
        match self {
            Self::Uninit => {
                *self = Self::TypedArray {
                    kind,
                    hits: 1,
                    saw_oob: oob,
                };
            }
            Self::TypedArray {
                kind: k,
                hits,
                saw_oob,
            } if *k == kind => {
                *hits = hits.saturating_add(1);
                *saw_oob |= oob;
            }
            _ => *self = Self::Poly,
        }
    }

    pub fn observe_dense_array(&mut self, elem_kind: u8, oob: bool) {
        match self {
            Self::Uninit => {
                *self = Self::DenseArray {
                    elem_kind,
                    hits: 1,
                    saw_oob: oob,
                };
            }
            Self::DenseArray {
                elem_kind: k,
                hits,
                saw_oob,
            } if *k == elem_kind => {
                *hits = hits.saturating_add(1);
                *saw_oob |= oob;
            }
            _ => *self = Self::Poly,
        }
    }

    pub fn merge(&mut self, other: &Self) {
        match *other {
            Self::Uninit => {}
            Self::TypedArray { kind, saw_oob, .. } => self.observe_typed_array(kind, saw_oob),
            Self::DenseArray {
                elem_kind, saw_oob, ..
            } => self.observe_dense_array(elem_kind, saw_oob),
            Self::Poly => *self = Self::Poly,
        }
    }
}

/// Per-function feedback vector collected across Tier-0 and Tier-1 executions.
#[derive(Clone, Debug, Default)]
pub struct FunctionFeedback {
    pub call_count: u32,
    pub loop_backedges: u32,
    pub param_types: Vec<TypeFeedback>,
    /// Observed concrete `TypedArrayKind` for parameters that are typed arrays.
    pub param_ta_kinds: Vec<Option<TypedArrayKind>>,
    /// Observed concrete dense `JsArray::elem_kind` for parameters that are arrays.
    pub param_arr_elem_kinds: Vec<Option<u8>>,
    /// Observed receiver `ShapeId` for `this` (`None` = uninit, `Some(ShapeId(u32::MAX))` = poly).
    pub this_shape: Option<ShapeId>,
    /// Call-site callee feedback keyed by bytecode PC (Tier-0) or site id (Tier-1).
    pub call_sites: HashMap<u32, CallSiteFeedback>,
    /// Property-site receiver shape feedback keyed by bytecode PC or IC id.
    pub prop_sites: HashMap<u32, PropSiteFeedback>,
    /// Element-site array/TypedArray kind feedback keyed by bytecode PC or site id.
    pub elem_sites: HashMap<u32, ElemSiteFeedback>,
    /// Number of speculative Tier-2 deoptimizations recorded for this function.
    pub deopt_count: u16,
    /// Bitmask of [`deopt_reason`] flags observed on prior deopts.
    pub deopt_reasons: u32,
}

impl FunctionFeedback {
    pub fn new(param_count: usize) -> Self {
        Self {
            param_types: vec![TypeFeedback::NONE; param_count],
            param_ta_kinds: vec![None; param_count],
            param_arr_elem_kinds: vec![None; param_count],
            ..Self::default()
        }
    }

    /// Records a call entry with `this_val` and `args`, sampling parameter types
    /// during the warmup profiling window.
    #[inline]
    pub fn observe_entry(&mut self, rt: &Runtime, this_val: JsValue, args: &[JsValue]) {
        self.call_count = self.call_count.saturating_add(1);
        if self.call_count > PROFILE_CALL_LIMIT {
            return;
        }
        if let Some(obj_ref) = this_val.as_object_ref() {
            let sid = rt.heap.get_object(obj_ref).shape;
            match self.this_shape {
                None => self.this_shape = Some(sid),
                Some(prev) if prev == sid => {}
                Some(_) => self.this_shape = Some(ShapeId(u32::MAX)),
            }
        }
        let n = self.param_types.len();
        for i in 0..n {
            let v = args.get(i).copied().unwrap_or(JsValue::UNDEFINED);
            self.param_types[i].observe(rt, v);
            if let Some(obj_ref) = v.as_object_ref() {
                match &rt.heap.get_object(obj_ref).kind {
                    ObjectKind::TypedArray(ta) => {
                        if self.param_ta_kinds[i].is_none() {
                            self.param_ta_kinds[i] = Some(ta.kind);
                        } else if self.param_ta_kinds[i] != Some(ta.kind) {
                            // Polymorphic TypedArray kind: widen param type to generic OBJECT.
                            self.param_types[i].merge(TypeFeedback::OBJECT);
                        }
                    }
                    ObjectKind::Array(arr) => {
                        let ek = arr.elem_kind();
                        if self.param_arr_elem_kinds.len() <= i {
                            self.param_arr_elem_kinds.resize(n, None);
                        }
                        if self.param_arr_elem_kinds[i].is_none() {
                            self.param_arr_elem_kinds[i] = Some(ek);
                        } else if self.param_arr_elem_kinds[i] != Some(ek) {
                            self.param_types[i].merge(TypeFeedback::OBJECT);
                        }
                    }
                    _ => {}
                }
            }
        }
    }

    /// Records a deoptimization event so future Tier-2 compilations disable the
    /// failing speculation.
    pub fn record_deopt(&mut self, reason: u32) {
        self.deopt_count = self.deopt_count.saturating_add(1);
        self.deopt_reasons |= reason;
    }

    /// Merges feedback collected in Tier-0 into this Tier-1 feedback vector.
    pub fn merge_from(&mut self, other: &Self) {
        self.call_count = self.call_count.saturating_add(other.call_count);
        self.loop_backedges = self.loop_backedges.saturating_add(other.loop_backedges);
        if self.param_types.len() < other.param_types.len() {
            self.param_types
                .resize(other.param_types.len(), TypeFeedback::NONE);
            self.param_ta_kinds.resize(other.param_ta_kinds.len(), None);
            self.param_arr_elem_kinds
                .resize(other.param_arr_elem_kinds.len(), None);
        }
        for (dst, &src) in self.param_types.iter_mut().zip(other.param_types.iter()) {
            dst.merge(src);
        }
        for (dst, &src) in self
            .param_ta_kinds
            .iter_mut()
            .zip(other.param_ta_kinds.iter())
        {
            if dst.is_none() {
                *dst = src;
            }
        }
        for (dst, &src) in self
            .param_arr_elem_kinds
            .iter_mut()
            .zip(other.param_arr_elem_kinds.iter())
        {
            if dst.is_none() {
                *dst = src;
            }
        }
        for (&site, fb) in &other.call_sites {
            self.call_sites.entry(site).or_default().merge(fb);
        }
        for (&site, fb) in &other.prop_sites {
            self.prop_sites.entry(site).or_default().merge(fb);
        }
        for (&site, fb) in &other.elem_sites {
            self.elem_sites.entry(site).or_default().merge(fb);
        }
        self.deopt_count = self.deopt_count.saturating_add(other.deopt_count);
        self.deopt_reasons |= other.deopt_reasons;
    }
}

/// Captured outer-environment lexical variable binding metadata for Tier-2
/// JS-SSA closure-call inlining.
#[derive(Clone, Debug)]
pub struct EnvBindingInfo {
    pub name: String,
    /// Number of parent hops from the closure's `env_raw` (`0` = direct env).
    pub depth: u16,
    pub slot: u16,
    pub is_const: bool,
}

impl EnvBindingInfo {
    /// Collects innermost-wins captured outer-environment bindings from compiler
    /// scope layers ordered outermost-to-innermost.
    pub fn collect<'a, L, I>(layers: L) -> Vec<Self>
    where
        L: ExactSizeIterator<Item = I> + DoubleEndedIterator,
        I: Iterator<Item = (&'a str, u32, bool)>,
    {
        let total = layers.len();
        if total == 0 {
            return Vec::new();
        }
        let mut out = Vec::new();
        for (layer_idx, layer) in layers.enumerate().rev() {
            let depth = (total - 1 - layer_idx) as u16;
            for (name, slot, is_const) in layer {
                if !out.iter().any(|e: &Self| e.name == name) && slot <= u16::MAX as u32 {
                    out.push(Self {
                        name: name.to_owned(),
                        depth,
                        slot: slot as u16,
                        is_const,
                    });
                }
            }
        }
        out
    }
}

/// Script-wide feedback vectors and retained function ASTs for background
/// Rank-2 JS-SSA Tier-2 compilation.
#[derive(Clone, Debug, Default)]
pub struct ScriptFeedback {
    /// Per-function feedback vectors indexed 1:1 with `CompiledScript::funcs`.
    pub funcs: Vec<FunctionFeedback>,
    /// Retained ASTs for Tier-2 SSA-eligible functions (dropped after Tier-2 finishes).
    pub func_asts: Vec<Option<Arc<FuncNode>>>,
    /// Captured outer `JsEnv` variable bindings per function (indexed 1:1 with `funcs`).
    pub func_outer_envs: Vec<Vec<EnvBindingInfo>>,
    /// Snapshot of script-level monomorphic `PropIc` shapes captured at tier-up.
    pub prop_ic_snapshot: Vec<PropSiteFeedback>,
}

impl ScriptFeedback {
    pub fn new(
        func_arities: &[u32],
        func_asts: Vec<Option<Arc<FuncNode>>>,
        func_outer_envs: Vec<Vec<EnvBindingInfo>>,
    ) -> Self {
        let funcs = func_arities
            .iter()
            .map(|&a| FunctionFeedback::new(a as usize))
            .collect();
        Self {
            funcs,
            func_asts,
            func_outer_envs,
            prop_ic_snapshot: Vec::new(),
        }
    }

    /// Releases large retained ASTs once Tier-2 optimization finishes while
    /// keeping small (`<= 32` top-level statements) inline-candidate helper ASTs
    /// available for cross-script speculative inlining.
    pub fn release_asts(&mut self) {
        for (i, slot) in self.func_asts.iter_mut().enumerate() {
            if let Some(ast) = slot
                && ast.body.len() > 32
            {
                *slot = None;
                if let Some(env) = self.func_outer_envs.get_mut(i) {
                    env.clear();
                    env.shrink_to_fit();
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::gc::{JsObject, TypedArrayData};
    use crate::runtime::Runtime;

    #[test]
    fn type_feedback_lattice_classifies_int32_f64_arrays_and_typed_arrays() {
        let mut rt = Box::new(Runtime::new());
        let mut tf = TypeFeedback::NONE;
        assert!(tf.is_empty());

        tf.observe(&rt, JsValue::from_i32(42));
        assert!(tf.is_always_int32());
        assert!(tf.is_always_number());

        tf.observe(&rt, JsValue::from_number(3.5));
        assert!(!tf.is_always_int32());
        assert!(tf.is_always_number());

        let s = rt.alloc_string("hi");
        tf.observe(&rt, s);
        assert!(!tf.is_always_number());

        let mut ta_tf = TypeFeedback::NONE;
        let ab_ref = rt.heap.alloc_object({
            let mut o = JsObject::new_ordinary(Some(rt.intrinsics.array_buffer_proto));
            o.kind = ObjectKind::ArrayBuffer(Box::new(crate::gc::ArrayBufferData {
                data: crate::gc::AbBytes::Owned(vec![0u8; 16]),
                max_byte_length: 16,
                resizable: false,
                detached: false,
                wasm_memory: None,
            }));
            o
        });
        let ta_ref = rt.heap.alloc_object({
            let mut o = JsObject::new_ordinary(Some(rt.intrinsics.typed_array_proto));
            o.kind = ObjectKind::TypedArray(TypedArrayData {
                kind: TypedArrayKind::Uint8,
                buffer: ab_ref,
                byte_offset: 0,
                length: 16,
                auto_length: false,
                data_ptr: std::ptr::null_mut(),
                live_len: 16,
            });
            o
        });
        ta_tf.observe(&rt, JsValue::from_object(ta_ref));
        assert!(ta_tf.is_always_typed_array());
    }

    #[test]
    fn call_and_prop_site_feedback_transitions_uninit_mono_poly_mega() {
        let mut cs = CallSiteFeedback::Uninit;
        cs.observe_compiled(1, 2, 10, 11);
        cs.observe_compiled(1, 2, 10, 11);
        assert_eq!(
            cs,
            CallSiteFeedback::Mono {
                script_id: 1,
                func_idx: 2,
                table_slot: 10,
                fast_slot: 11,
                hits: 2,
            }
        );
        cs.observe_compiled(1, 3, 12, 13);
        assert!(matches!(cs, CallSiteFeedback::Poly { len: 2, .. }));
        cs.observe_compiled(1, 4, 14, 15);
        cs.observe_compiled(1, 5, 16, 17);
        assert!(matches!(cs, CallSiteFeedback::Poly { len: 4, .. }));
        cs.observe_compiled(1, 6, 18, 19);
        assert_eq!(cs, CallSiteFeedback::Mega);

        let mut ps = PropSiteFeedback::Uninit;
        ps.observe_own(ShapeId(10), 0, true);
        ps.observe_own(ShapeId(10), 0, true);
        assert!(matches!(
            ps,
            PropSiteFeedback::Mono {
                shape: ShapeId(10),
                slot: 0,
                is_inline: true,
                is_proto: false,
                hits: 2,
                ..
            }
        ));
        for s in 11..=15 {
            ps.observe_own(ShapeId(s), 0, true);
        }
        assert_eq!(ps, PropSiteFeedback::Mega);
    }

    #[test]
    fn function_feedback_records_params_ta_kinds_and_deopts() {
        let rt = Box::new(Runtime::new());
        let mut fb = FunctionFeedback::new(2);
        fb.observe_entry(
            &rt,
            JsValue::UNDEFINED,
            &[JsValue::from_i32(7), JsValue::from_number(1.25)],
        );
        assert_eq!(fb.call_count, 1);
        assert!(fb.param_types[0].is_always_int32());
        assert!(fb.param_types[1].is_always_number());
        assert!(!fb.param_types[1].is_always_int32());

        fb.record_deopt(deopt_reason::INT32_OVERFLOW);
        assert_eq!(fb.deopt_count, 1);
        assert_ne!(fb.deopt_reasons & deopt_reason::INT32_OVERFLOW, 0);
    }

    #[test]
    fn live_tier1_execution_populates_param_types_ta_kinds_and_func_asts() {
        let mut rt = Box::new(Runtime::new());
        crate::compiler::eval_script_source(
            &mut rt,
            r#"
            function sumU8(buf, n) {
                let s = 0;
                for (let i = 0; i < n; i++) s += buf[i];
                return s;
            }
            globalThis.__sumU8 = sumU8;
            globalThis.__buf = new Uint8Array([1, 2, 3, 4]);
            "#,
            false,
        )
        .expect("define sumU8");
        let val = crate::compiler::eval_script_source(
            &mut rt,
            "globalThis.__sumU8(globalThis.__buf, 4) + globalThis.__sumU8(globalThis.__buf, 4)",
            false,
        )
        .expect("call sumU8");
        assert_eq!(rt.format_display(val), "20");

        let found = rt.scripts.iter().flatten().any(|script| {
            script.funcs.iter().enumerate().any(|(idx, meta)| {
                rt.interner.get(meta.name_sym) == "sumU8"
                    && script
                        .feedback
                        .func_asts
                        .get(idx)
                        .and_then(|a| a.as_ref())
                        .is_some()
                    && script.feedback.funcs.get(idx).is_some_and(|fb| {
                        fb.call_count >= 2
                            && fb.param_types.first().copied() == Some(TypeFeedback::TYPED_ARRAY)
                            && fb.param_ta_kinds.first().copied()
                                == Some(Some(TypedArrayKind::Uint8))
                            && fb.param_types.get(1).copied() == Some(TypeFeedback::INT32)
                    })
            })
        });
        assert!(found, "expected Tier-1 feedback vector + AST for sumU8");
    }
}
