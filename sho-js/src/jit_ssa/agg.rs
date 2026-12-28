//! Aggregate (object/array literal), `Array.prototype.push`, shape-transition,
//! and `Math.round` support for the Tier-2 JS-semantic SSA compiler (`jit_ssa`).
//!
//! Keeps literal shape pre-resolution, GC-safe runtime allocation trampolines,
//! and Cranelift aggregate lowering isolated in a small focused module so
//! `build.rs` and `lower.rs` remain compact.

use shoken::jit::cranelift_codegen::Context;
use shoken::jit::cranelift_codegen::ir::condcodes::{FloatCC, IntCC};
use shoken::jit::cranelift_codegen::ir::immediates::Ieee64;
use shoken::jit::cranelift_codegen::ir::types::{F32, F64, I8, I16, I32, I64};
use shoken::jit::cranelift_codegen::ir::{
    AbiParam, Block, BlockArg, ExtFuncData, ExternalName, FuncRef, InstBuilder, MemFlagsData,
    Signature, StackSlotData, StackSlotKind, Type, UserExternalName, UserFuncName, Value,
};
use shoken::jit::cranelift_codegen::isa::CallConv;
use shoken::jit::cranelift_frontend::{FunctionBuilder, FunctionBuilderContext};

use crate::ast::{
    ArrayElem, AssignTarget, CallArg, Expr, ForInit, FuncNode, MemberProp, ObjProp, Pattern,
    PropKey, Stmt,
};
use crate::fxhash::{FxHashMap as HashMap, FxHashSet as HashSet};
use crate::gc::{
    ARRAY_ELEM_BOXED, ARRAY_ELEM_F64, ARRAY_ELEM_I32, ENV_OFF_GC_BARRIER, ENV_OFF_SLOTS_PTR,
    ENV_SLOT_SHIFT, FAST_IC_KIND_OWN_DATA, FAST_IC_KIND_PROTO_DATA, FAST_IC_KIND_PROTO_GETTER,
    FAST_IC_SHAPE_PROTO_BIT, FUNC_TAG_COMPILED, GLOBAL_LEX_CELL_STRIDE, GLOBAL_LEX_OFF_FLAGS,
    GLOBAL_LEX_OFF_VAL, GLOBAL_LEX_UNDECLARED, INLINE_PROP_SLOTS, JsArray, JsFunction, JsObject,
    OBJ_KIND_FUNCTION, OBJ_OFF_ARRAY_CAP, OBJ_OFF_ARRAY_LEN, OBJ_OFF_ARRAY_PTR, OBJ_OFF_EXTENSIBLE,
    OBJ_OFF_FN_ENV_RAW, OBJ_OFF_FN_TABLE_SLOT, OBJ_OFF_FROZEN_ELEMENTS, OBJ_OFF_FUNC_TAG,
    OBJ_OFF_GC_BARRIER, OBJ_OFF_KIND_TAG, OBJ_OFF_PROTO_RAW, OBJ_OFF_SHAPE, OBJ_OFF_SLOTS_HEAP_PTR,
    OBJ_OFF_SLOTS_INLINE, OBJ_OFF_SLOTS_LEN, OBJ_SLOT_SHIFT, ObjectKind, PropSlots, PropertyAttrs,
    RT_OFF_ENVS_PTR, RT_OFF_FAST_ARRAY_PROTO, RT_OFF_GLOBAL_LEX_LEN, RT_OFF_GLOBAL_LEX_PTR,
    RT_OFF_GLOBAL_OBJ, RT_OFF_OBJECTS_PTR, RT_OFF_PROTO_EPOCH, RT_OFF_SSA_EXIT_FRAME, ShapeTable,
    TypedArrayKind,
};
use crate::jit_ssa::ir::SsaType;
use crate::rt_abi::RtFn;
use crate::runtime::Runtime;
use crate::value::{
    GcRef, JsValue, ShapeId, TAG_ENV, TAG_OBJECT, V_BOOL_FALSE, V_CANON_NAN, V_EMPTY, V_GC_LO,
    V_GC_RANGE, V_INT_BIAS, V_UNDEFINED,
};

/// Maximum plain data properties in an SSA-lowered object literal.
pub(crate) const MAX_SSA_OBJ_LIT_PROPS: usize = 16;
/// Maximum elements in an SSA-lowered array literal.
pub(crate) const MAX_SSA_ARR_LIT_ELEMS: usize = 32;

/// Pre-resolved hidden-class shape and slot offsets for an object literal.
#[derive(Clone, Debug)]
pub struct LiteralShapeInfo {
    pub shape: ShapeId,
    /// Ordered property names matching slot indices `0..prop_names.len()`.
    pub prop_names: Vec<String>,
}

/// Pre-resolved shape catalog snapshotted on the main thread before background
/// Tier-2 JS-SSA compilation.
#[derive(Clone, Debug, Default)]
pub struct LiteralShapeCatalog {
    /// `Runtime::proto_epoch` when this catalog was snapshotted (guards
    /// `StoreObjPropTransition` against later `Object.prototype` setters).
    pub proto_epoch: u32,
    /// Exact ordered literal keys -> pre-built `ShapeId`.
    pub literal_shapes: HashMap<Vec<String>, LiteralShapeInfo>,
    /// `ShapeId` -> map of `prop_name -> (slot, is_inline, writable)`.
    pub shape_props: HashMap<ShapeId, HashMap<String, (u16, bool, bool)>>,
    /// `(from_shape, prop_name) -> (to_shape, new_slot, to_is_inline)`.
    pub shape_transitions: HashMap<(ShapeId, String), (ShapeId, u16, bool)>,
}

/// Snapshot entry from a 1–4-way polymorphic `FastIc` site for Tier-2 JS-SSA
/// polymorphic own-property loads and prototype method/getter inlining.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum PolyPropKind {
    /// Own non-accessor data slot on an `Ordinary` receiver matching `shape`.
    OwnData {
        shape: ShapeId,
        slot: u16,
        is_inline: bool,
    },
    /// Inherited data property on `holder_ref` at `slot` (optionally a compiled
    /// method `(script_id, func_idx, table_slot)`).
    ProtoData {
        shape: ShapeId,
        proto_ref: u32,
        proto_epoch: u32,
        holder_ref: u32,
        slot: u16,
        callee: Option<(u32, u32, u32)>,
    },
    /// Inherited compiled JS getter `(script_id, func_idx, table_slot)`.
    ProtoGetter {
        shape: ShapeId,
        proto_ref: u32,
        proto_epoch: u32,
        callee: (u32, u32, u32),
    },
}

/// Extracts plain non-duplicate data property names from an object literal,
/// returning `None` if any property is computed, spread, accessor, method,
/// `__proto__`, duplicate, or exceeds [`MAX_SSA_OBJ_LIT_PROPS`].
pub(crate) fn extract_plain_obj_keys(props: &[ObjProp]) -> Option<Vec<String>> {
    if props.len() > MAX_SSA_OBJ_LIT_PROPS {
        return None;
    }
    let mut keys = Vec::with_capacity(props.len());
    let mut seen = HashSet::default();
    for p in props {
        let ObjProp::Prop(key, _) = p else {
            return None;
        };
        let name = match key {
            PropKey::Ident(s) => s.clone(),
            PropKey::Str(js) => js.as_ascii_str()?.to_owned(),
            _ => return None,
        };
        if name == "__proto__"
            || crate::value::parse_array_index_str(&name).is_some()
            || !seen.insert(name.clone())
        {
            return None;
        }
        keys.push(name);
    }
    Some(keys)
}

/// Iteratively collects all plain object literal key lists and simple property
/// transitions (`v.prop = ...` on a variable initialized from an object literal)
/// referenced in `func`.
pub(crate) fn collect_literal_shapes_in_func(
    func: &FuncNode,
    out_lits: &mut Vec<Vec<String>>,
    out_trans: &mut Vec<(Vec<String>, String)>,
) {
    let mut var_lits: HashMap<String, Vec<String>> = HashMap::default();
    let mut stmt_stack: Vec<&Stmt> = func.body.iter().rev().collect();
    let mut expr_stack: Vec<&Expr> = Vec::new();

    while let Some(s) = stmt_stack.pop() {
        match s {
            Stmt::Block(b) => stmt_stack.extend(b.iter().rev()),
            Stmt::VarDecl { decls, .. } => {
                for d in decls {
                    if let Some(init) = &d.init {
                        if let Pattern::Ident(vname) = &d.pat
                            && let Expr::Object(props) = init
                            && let Some(keys) = extract_plain_obj_keys(props)
                        {
                            var_lits.insert(vname.clone(), keys);
                        }
                        expr_stack.push(init);
                    }
                }
            }
            Stmt::Expr(e) | Stmt::Return(Some(e)) => expr_stack.push(e),
            Stmt::If { test, cons, alt } => {
                expr_stack.push(test);
                if let Some(a) = alt {
                    stmt_stack.push(a);
                }
                stmt_stack.push(cons);
            }
            Stmt::While { test, body } | Stmt::DoWhile { body, test } => {
                expr_stack.push(test);
                stmt_stack.push(body);
            }
            Stmt::For {
                init,
                test,
                update,
                body,
            } => {
                if let Some(fi) = init.as_deref() {
                    match fi {
                        ForInit::Expr(e) => expr_stack.push(e),
                        ForInit::Var(_, decls) => {
                            for d in decls {
                                if let Some(e) = &d.init {
                                    expr_stack.push(e);
                                }
                            }
                        }
                    }
                }
                if let Some(t) = test {
                    expr_stack.push(t);
                }
                if let Some(u) = update {
                    expr_stack.push(u);
                }
                stmt_stack.push(body);
            }
            _ => {}
        }

        while let Some(e) = expr_stack.pop() {
            match e {
                Expr::Object(props) => {
                    if let Some(keys) = extract_plain_obj_keys(props) {
                        out_lits.push(keys);
                    }
                    for p in props {
                        if let ObjProp::Prop(_, val) = p {
                            expr_stack.push(val);
                        }
                    }
                }
                Expr::Array(elems) => {
                    for el in elems {
                        if let ArrayElem::Expr(ee) = el {
                            expr_stack.push(ee);
                        }
                    }
                }
                Expr::Unary(_, a) => expr_stack.push(a),
                Expr::Binary(_, l, r) | Expr::Logical(_, l, r) => {
                    expr_stack.push(l);
                    expr_stack.push(r);
                }
                Expr::Assign { left, right, .. } => {
                    if let AssignTarget::Ident(vname) = left
                        && let Expr::Object(props) = right.as_ref()
                        && let Some(keys) = extract_plain_obj_keys(props)
                    {
                        var_lits.insert(vname.clone(), keys);
                    }
                    if let AssignTarget::Member { obj, prop } = left {
                        if let Expr::Ident(vname) = obj.as_ref()
                            && let MemberProp::Named(pname) = prop
                            && let Some(keys) = var_lits.get(vname)
                            && !keys.contains(pname)
                            && keys.len() < MAX_SSA_OBJ_LIT_PROPS
                        {
                            out_trans.push((keys.clone(), pname.clone()));
                        }
                        expr_stack.push(obj);
                        if let MemberProp::Computed(p) = prop {
                            expr_stack.push(p);
                        }
                    }
                    expr_stack.push(right);
                }
                Expr::Conditional { test, cons, alt } => {
                    expr_stack.push(test);
                    expr_stack.push(cons);
                    expr_stack.push(alt);
                }
                Expr::Sequence(es) => expr_stack.extend(es.iter()),
                Expr::Member { obj, prop, .. } => {
                    expr_stack.push(obj);
                    if let MemberProp::Computed(p) = prop {
                        expr_stack.push(p);
                    }
                }
                Expr::Call { callee, args, .. } => {
                    expr_stack.push(callee);
                    for a in args {
                        let (CallArg::Expr(ae) | CallArg::Spread(ae)) = a;
                        expr_stack.push(ae);
                    }
                }
                _ => {}
            }
        }
    }
}

impl Runtime {
    /// Pre-builds hidden-class shapes and property transitions for plain object
    /// literals present in `asts` so background Tier-2 JS-SSA compilation can
    /// emit direct shape-typed `AllocObj` / `LoadObjProp` / `StoreObjProp`.
    pub(crate) fn build_literal_shape_catalog(
        &mut self,
        asts: &[&FuncNode],
    ) -> LiteralShapeCatalog {
        let mut lits = Vec::new();
        let mut trans = Vec::new();
        for ast in asts {
            collect_literal_shapes_in_func(ast, &mut lits, &mut trans);
        }
        let mut cat = LiteralShapeCatalog {
            proto_epoch: self.proto_epoch,
            ..LiteralShapeCatalog::default()
        };
        if lits.is_empty() && trans.is_empty() {
            return cat;
        }

        let mut register_shape = |rt: &mut Runtime, keys: &[String]| -> ShapeId {
            let mut sid = ShapeTable::EMPTY;
            for k in keys {
                let sym = rt.interner.intern(k);
                let (next, _) = rt
                    .shapes
                    .transition_add(sid, sym, PropertyAttrs::DATA_DEFAULT);
                sid = next;
            }
            cat.shape_props.entry(sid).or_insert_with(|| {
                let mut m = HashMap::default();
                let is_inline = keys.len() <= INLINE_PROP_SLOTS;
                for (i, k) in keys.iter().enumerate() {
                    m.insert(k.clone(), (i as u16, is_inline, true));
                }
                m
            });
            sid
        };

        for keys in lits {
            if cat.literal_shapes.contains_key(&keys) {
                continue;
            }
            let sid = register_shape(self, &keys);
            cat.literal_shapes.insert(
                keys.clone(),
                LiteralShapeInfo {
                    shape: sid,
                    prop_names: keys,
                },
            );
        }

        for (base_keys, added) in trans {
            // Skip transition if `added` already exists on `Object.prototype`
            // (could be a setter or non-writable property per ECMA-262 Put).
            let added_sym = self.interner.intern(&added);
            let mut on_proto = false;
            let mut cur = Some(self.intrinsics.object_proto);
            for _ in 0..16 {
                let Some(pr) = cur else { break };
                let pobj = self.heap.get_object(pr);
                if pobj.lookup_prop(&self.shapes, added_sym).is_some() {
                    on_proto = true;
                    break;
                }
                cur = pobj.proto();
            }
            if on_proto {
                continue;
            }
            let from_sid = register_shape(self, &base_keys);
            let mut next_keys = base_keys.clone();
            next_keys.push(added.clone());
            let to_sid = register_shape(self, &next_keys);
            let new_slot = base_keys.len() as u16;
            let to_inline = next_keys.len() <= INLINE_PROP_SLOTS;
            cat.shape_transitions
                .insert((from_sid, added), (to_sid, new_slot, to_inline));
        }

        cat
    }

    /// Snapshots 1–4-way polymorphic `FastIc` entries (own data, prototype
    /// methods, and prototype getters) keyed by property name for Tier-2 JS-SSA.
    pub(crate) fn snapshot_poly_props(&self, script_id: u32) -> HashMap<String, Vec<PolyPropKind>> {
        let Some(Some(script)) = self.scripts.get(script_id as usize) else {
            return HashMap::default();
        };
        let mut by_name: HashMap<String, Option<Vec<PolyPropKind>>> = HashMap::default();
        let resolve_func_idx = |sid: u32, table_slot: u32| -> Option<u32> {
            let s = self.scripts.get(sid as usize)?.as_ref()?;
            s.funcs
                .iter()
                .position(|m| m.table_slot == table_slot)
                .map(|i| i as u32)
        };

        for ic in &script.fast_ics {
            let mut site_name: Option<String> = None;
            let mut entries = Vec::new();
            let mut consistent = true;
            for e in &ic.entries {
                if e.shape == crate::runtime::PROP_IC_EMPTY_SHAPE {
                    continue;
                }
                let kind = e.slot_kind >> 16;
                let slot = (e.slot_kind & 0xFFFF) as u16;
                let sid = ShapeId(e.shape & !FAST_IC_SHAPE_PROTO_BIT);
                let resolved = match kind {
                    FAST_IC_KIND_OWN_DATA => {
                        let shape = self.shapes.get(sid);
                        shape
                            .props
                            .iter()
                            .find(|p| p.slot as u16 == slot && !p.attrs.is_accessor())
                            .map(|p| {
                                let name = self.interner.get(p.key).into_owned();
                                let is_inline = shape.props.len() <= INLINE_PROP_SLOTS;
                                (
                                    name,
                                    PolyPropKind::OwnData {
                                        shape: sid,
                                        slot,
                                        is_inline,
                                    },
                                )
                            })
                    }
                    FAST_IC_KIND_PROTO_DATA => {
                        if ic.proto_epoch != self.proto_epoch {
                            None
                        } else {
                            let holder = self.heap.get_object(GcRef(e.holder_ref));
                            let hshape = self.shapes.get(holder.shape);
                            hshape
                                .props
                                .iter()
                                .find(|p| p.slot as u16 == slot && !p.attrs.is_accessor())
                                .map(|p| {
                                    let name = self.interner.get(p.key).into_owned();
                                    let callee = holder
                                        .slots
                                        .get(slot as usize)
                                        .and_then(|v| v.as_object_ref())
                                        .and_then(|fr| match &self.heap.get_object(fr).kind {
                                            ObjectKind::Function(JsFunction::Compiled(cf)) => {
                                                resolve_func_idx(cf.script_id, cf.table_slot)
                                                    .map(|fi| (cf.script_id, fi, cf.table_slot))
                                            }
                                            _ => None,
                                        });
                                    (
                                        name,
                                        PolyPropKind::ProtoData {
                                            shape: sid,
                                            proto_ref: e.proto_ref,
                                            proto_epoch: ic.proto_epoch,
                                            holder_ref: e.holder_ref,
                                            slot,
                                            callee,
                                        },
                                    )
                                })
                        }
                    }
                    FAST_IC_KIND_PROTO_GETTER => {
                        if ic.proto_epoch != self.proto_epoch {
                            None
                        } else {
                            let getter_ref = GcRef(e.holder_ref);
                            let callee = match &self.heap.get_object(getter_ref).kind {
                                ObjectKind::Function(JsFunction::Compiled(cf)) => {
                                    resolve_func_idx(cf.script_id, cf.table_slot)
                                        .map(|fi| (cf.script_id, fi, cf.table_slot))
                                }
                                _ => None,
                            };
                            callee.and_then(|callee_id| {
                                let getter_val = JsValue::from_object(getter_ref);
                                let mut cur = Some(GcRef(e.proto_ref));
                                let mut found = None;
                                for _ in 0..16 {
                                    let Some(pr) = cur else { break };
                                    let pobj = self.heap.get_object(pr);
                                    let pshape = self.shapes.get(pobj.shape);
                                    for p in &pshape.props {
                                        if p.attrs.is_accessor()
                                            && let Some(sv) = pobj.slots.get(p.slot as usize)
                                            && let Some(acc) = sv.as_accessor_ref()
                                            && self.heap.get_accessor(acc).0.to_bits()
                                                == getter_val.to_bits()
                                        {
                                            found = Some(self.interner.get(p.key).into_owned());
                                            break;
                                        }
                                    }
                                    if found.is_some() {
                                        break;
                                    }
                                    cur = pobj.proto();
                                }
                                found.map(|name| {
                                    (
                                        name,
                                        PolyPropKind::ProtoGetter {
                                            shape: sid,
                                            proto_ref: e.proto_ref,
                                            proto_epoch: ic.proto_epoch,
                                            callee: callee_id,
                                        },
                                    )
                                })
                            })
                        }
                    }
                    _ => None,
                };
                if let Some((name, pk)) = resolved {
                    match &site_name {
                        None => site_name = Some(name),
                        Some(prev) if prev != &name => {
                            consistent = false;
                            break;
                        }
                        _ => {}
                    }
                    entries.push(pk);
                } else {
                    consistent = false;
                    break;
                }
            }
            if consistent
                && !entries.is_empty()
                && let Some(name) = site_name
            {
                by_name
                    .entry(name)
                    .and_modify(|existing| {
                        if let Some(prev) = existing
                            && prev != &entries
                        {
                            *existing = None;
                        }
                    })
                    .or_insert(Some(entries));
            }
        }
        by_name
            .into_iter()
            .filter_map(|(k, v)| v.map(|es| (k, es)))
            .collect()
    }
}

// ---------------------------------------------------------------------------
// GC-safe runtime helpers invoked via Cranelift `ssa_rt_trampoline`
// ---------------------------------------------------------------------------

/// Allocates an ordinary JS object with pre-built `ShapeId(shape_id)` and
/// `len` initial `JsValue` slot bits copied from `slots_ptr`.
///
/// Roots `slots_ptr[0..len]` across `maybe_gc_with_extra` so GC cannot collect
/// newly created field values even when Cranelift kills them at the call site.
#[unsafe(no_mangle)]
pub extern "C" fn js_rt_ssa_alloc_obj(
    rt_ptr: usize,
    shape_id: u32,
    slots_ptr: usize,
    len: u32,
) -> u32 {
    // SAFETY: `rt_ptr` is the valid active `Runtime` pointer from `invoke_compiled`.
    let rt = unsafe { &mut *(rt_ptr as *mut Runtime) };
    let n = len as usize;
    if n <= INLINE_PROP_SLOTS {
        let mut inline = [JsValue::EMPTY; INLINE_PROP_SLOTS];
        if n > 0 && slots_ptr != 0 {
            // SAFETY: Caller spilled `len` initialized `u64` `JsValue` bits to `slots_ptr`.
            let slice = unsafe { std::slice::from_raw_parts(slots_ptr as *const u64, n) };
            for (dst, &bits) in inline.iter_mut().zip(slice.iter()) {
                *dst = JsValue::from_bits(bits);
            }
        }
        rt.maybe_gc_with_extra(&inline[..n], &[]);
        let mut obj = JsObject::new_ordinary(Some(rt.intrinsics.object_proto));
        obj.shape = ShapeId(shape_id);
        obj.slots = PropSlots::from_inline_array(len, inline);
        return rt.heap.alloc_object(obj).0;
    }
    let mut vals = Vec::with_capacity(n);
    if slots_ptr != 0 {
        // SAFETY: Caller spilled `len` initialized `u64` `JsValue` bits to `slots_ptr`.
        let slice = unsafe { std::slice::from_raw_parts(slots_ptr as *const u64, n) };
        for &bits in slice {
            vals.push(JsValue::from_bits(bits));
        }
    }
    rt.maybe_gc_with_extra(&vals, &[]);
    let mut obj = JsObject::new_ordinary(Some(rt.intrinsics.object_proto));
    obj.shape = ShapeId(shape_id);
    obj.slots = PropSlots::from_vec(vals);
    rt.heap.alloc_object(obj).0
}

/// Allocates a dense `JsArray` (`ARRAY_ELEM_BOXED`, `ARRAY_ELEM_I32`, or
/// `ARRAY_ELEM_F64`) initialized from `elems_ptr[0..len]` (packed as `u64`
/// `JsValue` bits for boxed, `i32` for `ARRAY_ELEM_I32`, or `u64` `f64` bits
/// for `ARRAY_ELEM_F64`).
#[unsafe(no_mangle)]
pub extern "C" fn js_rt_ssa_alloc_arr(
    rt_ptr: usize,
    elem_kind: u32,
    elems_ptr: usize,
    len: u32,
) -> u32 {
    // SAFETY: `rt_ptr` is the valid active `Runtime` pointer from `invoke_compiled`.
    let rt = unsafe { &mut *(rt_ptr as *mut Runtime) };
    let n = len as usize;
    let arr = match elem_kind as u8 {
        ARRAY_ELEM_I32 => {
            rt.maybe_gc();
            let mut v = Vec::with_capacity(n);
            if n > 0 && elems_ptr != 0 {
                // SAFETY: Caller spilled `len` initialized `i32` values to `elems_ptr`.
                let slice = unsafe { std::slice::from_raw_parts(elems_ptr as *const i32, n) };
                v.extend_from_slice(slice);
            }
            JsArray::from_i32_vec(v)
        }
        ARRAY_ELEM_F64 => {
            rt.maybe_gc();
            let mut v = Vec::with_capacity(n);
            if n > 0 && elems_ptr != 0 {
                // SAFETY: Caller spilled `len` initialized `f64` values to `elems_ptr`.
                let slice = unsafe { std::slice::from_raw_parts(elems_ptr as *const f64, n) };
                v.extend_from_slice(slice);
            }
            JsArray::from_f64_vec(v)
        }
        _ => {
            let mut v = Vec::with_capacity(n);
            if n > 0 && elems_ptr != 0 {
                // SAFETY: Caller spilled `len` initialized `u64` `JsValue` bits to `elems_ptr`.
                let slice = unsafe { std::slice::from_raw_parts(elems_ptr as *const u64, n) };
                for &bits in slice {
                    v.push(JsValue::from_bits(bits));
                }
            }
            rt.maybe_gc_with_extra(&v, &[]);
            JsArray::from_boxed_vec(v)
        }
    };
    let mut obj = JsObject::new_ordinary(Some(rt.intrinsics.array_proto));
    obj.kind = ObjectKind::Array(arr);
    rt.heap.alloc_object(obj).0
}

/// Slow/growth path for `SsaOp::ArrayPush`: grows the backing buffer (preserving
/// `elem_kind`) or widens cleanly if needed, runs write barrier for boxed pushes,
/// and returns the new length (or `-1` on exception).
#[unsafe(no_mangle)]
pub extern "C" fn js_rt_ssa_array_push(
    rt_ptr: usize,
    arr_ref: u32,
    elem_kind: u32,
    val_bits: u64,
) -> i32 {
    // SAFETY: `rt_ptr` is the valid active `Runtime` pointer from `invoke_compiled`.
    let rt = unsafe { &mut *(rt_ptr as *mut Runtime) };
    let val = match elem_kind as u8 {
        ARRAY_ELEM_I32 => JsValue::from_i32(val_bits as i32),
        ARRAY_ELEM_F64 => JsValue::from_number(f64::from_bits(val_bits)),
        _ => JsValue::from_bits(val_bits),
    };
    let obj_ref = GcRef(arr_ref);
    if !rt.heap.get_object(obj_ref).extensible || rt.heap.get_object(obj_ref).frozen_elements {
        rt.throw_type_error("Cannot add property to non-extensible or frozen array");
        return -1;
    }
    let new_len = {
        let ObjectKind::Array(arr) = &mut rt.heap.get_object_mut(obj_ref).kind else {
            rt.throw_type_error("ArrayPush target is not an Array");
            return -1;
        };
        if arr.try_reserve(1).is_err() {
            rt.throw_range_error("Invalid array length");
            return -1;
        }
        arr.push(val);
        arr.len()
    };
    i32::try_from(new_len).unwrap_or(i32::MAX)
}

/// Slow/spill path for `SsaOp::StoreObjPropTransition` when adding a property
/// pushes the object past `INLINE_PROP_SLOTS` (spilling inline slots to heap).
#[unsafe(no_mangle)]
pub extern "C" fn js_rt_ssa_obj_set_transition(
    rt_ptr: usize,
    obj_ref: u32,
    to_shape: u32,
    slot: u32,
    val_bits: u64,
) -> i32 {
    // SAFETY: `rt_ptr` is the valid active `Runtime` pointer from `invoke_compiled`.
    let rt = unsafe { &mut *(rt_ptr as *mut Runtime) };
    let val = JsValue::from_bits(val_bits);
    let r = GcRef(obj_ref);
    let obj = rt.heap.get_object_mut(r);
    obj.shape = ShapeId(to_shape);
    let slot_idx = slot as usize;
    if slot_idx == obj.slots.len() {
        obj.slots.push(val);
    } else {
        if slot_idx >= obj.slots.len() {
            obj.slots.resize(slot_idx + 1, JsValue::UNDEFINED);
        }
        obj.slots[slot_idx] = val;
    }
    0
}

/// GC-safe runtime call helper for `SsaOp::CallJsVal`: invokes arbitrary JS
/// `callee` with `this = undefined` and `args_ptr[0..argc]`, returning boxed
/// `JsValue` bits or `V_EMPTY` on uncaught JS exception.
#[unsafe(no_mangle)]
pub extern "C" fn js_rt_ssa_call_js(
    rt_ptr: usize,
    callee_bits: u64,
    args_ptr: usize,
    argc: u32,
) -> u64 {
    // SAFETY: `rt_ptr` is the valid active `Runtime` pointer from `invoke_compiled`.
    let rt = unsafe { &mut *(rt_ptr as *mut Runtime) };
    let callee = JsValue::from_bits(callee_bits);
    let n = argc as usize;
    let mut args = Vec::with_capacity(n);
    if n > 0 && args_ptr != 0 {
        // SAFETY: Caller spilled `argc` initialized `u64` `JsValue` bits to `args_ptr`.
        let slice = unsafe { std::slice::from_raw_parts(args_ptr as *const u64, n) };
        for &b in slice {
            args.push(JsValue::from_bits(b));
        }
    }
    match rt.call_value(callee, JsValue::UNDEFINED, &args) {
        Ok(v) => v.to_bits(),
        Err(_) => V_EMPTY,
    }
}

// ---------------------------------------------------------------------------
// Cranelift emission helpers invoked from `jit_ssa/lower.rs`
// ---------------------------------------------------------------------------

/// Emits exact ECMA-262 21.3.2.28 `Math.round(x)` in 7 Cranelift instructions:
/// - `NaN`, `±0`, `±Inf`, `|x| >= 2^52` -> `x`
/// - `-0.5 <= x < 0` -> `-0.0`
/// - otherwise `floor(x) + (x - floor(x) >= 0.5 ? 1.0 : 0.0)` with sign preserved on zero.
pub(crate) fn emit_f64_round(fb: &mut FunctionBuilder<'_>, x: Value) -> Value {
    let f = fb.ins().floor(x);
    let diff = fb.ins().fsub(x, f);
    let half = fb.ins().f64const(Ieee64::with_bits(0.5f64.to_bits()));
    let one = fb.ins().f64const(Ieee64::with_bits(1.0f64.to_bits()));
    let ge_half = fb.ins().fcmp(FloatCC::GreaterThanOrEqual, diff, half);
    let f_plus_1 = fb.ins().fadd(f, one);
    let rounded = fb.ins().select(ge_half, f_plus_1, f);
    // Preserve `-0.0` for `x` in `[-0.5, -0.0]` (and `±0.0` sign for `x == ±0.0`).
    let zero = fb.ins().f64const(Ieee64::with_bits(0.0f64.to_bits()));
    let is_zero = fb.ins().fcmp(FloatCC::Equal, rounded, zero);
    let signed_zero = fb.ins().fcopysign(zero, x);
    fb.ins().select(is_zero, signed_zero, rounded)
}

/// Emits `SsaOp::AllocObj` via stack spill + `tramp_alloc_obj`.
pub(crate) fn emit_alloc_obj(
    fb: &mut FunctionBuilder<'_>,
    rt_ptr: Value,
    shape: ShapeId,
    slot_vals: &[Value],
    tramp_alloc_obj: FuncRef,
) -> Value {
    let len = slot_vals.len() as u32;
    let ptr = if slot_vals.is_empty() {
        fb.ins().iconst(I64, 0)
    } else {
        let ss =
            fb.create_sized_stack_slot(StackSlotData::new(StackSlotKind::ExplicitSlot, len * 8, 3));
        for (i, &v) in slot_vals.iter().enumerate() {
            fb.ins().stack_store(I64, v, ss, (i * 8) as i32);
        }
        fb.ins().stack_addr(I64, ss, 0)
    };
    let sid = fb.ins().iconst(I32, i64::from(shape.0));
    let cnt = fb.ins().iconst(I32, i64::from(len));
    let call = fb.ins().call(tramp_alloc_obj, &[rt_ptr, sid, ptr, cnt]);
    fb.inst_results(call)[0]
}

/// Emits `SsaOp::AllocArr` via stack spill + `tramp_alloc_arr`.
pub(crate) fn emit_alloc_arr(
    fb: &mut FunctionBuilder<'_>,
    rt_ptr: Value,
    elem_kind: u8,
    elem_vals: &[Value],
    tramp_alloc_arr: FuncRef,
) -> Value {
    let len = elem_vals.len() as u32;
    let elem_bytes: u32 = if elem_kind == ARRAY_ELEM_I32 { 4 } else { 8 };
    let align_shift: u8 = if elem_kind == ARRAY_ELEM_I32 { 2 } else { 3 };
    let elem_ty = match elem_kind {
        ARRAY_ELEM_I32 => I32,
        ARRAY_ELEM_F64 => F64,
        _ => I64,
    };
    let ptr = if elem_vals.is_empty() {
        fb.ins().iconst(I64, 0)
    } else {
        let ss = fb.create_sized_stack_slot(StackSlotData::new(
            StackSlotKind::ExplicitSlot,
            len * elem_bytes,
            align_shift,
        ));
        for (i, &v) in elem_vals.iter().enumerate() {
            fb.ins()
                .stack_store(elem_ty, v, ss, (i as u32 * elem_bytes) as i32);
        }
        fb.ins().stack_addr(I64, ss, 0)
    };
    let ek = fb.ins().iconst(I32, i64::from(elem_kind));
    let cnt = fb.ins().iconst(I32, i64::from(len));
    let call = fb.ins().call(tramp_alloc_arr, &[rt_ptr, ek, ptr, cnt]);
    fb.inst_results(call)[0]
}

/// Emits `SsaOp::ArrayPush` with prototype/shape/extensibility guards, an
/// inline `len < cap` fast path, and cold growth trampoline (`tramp_arr_push`).
#[allow(clippy::too_many_arguments)]
pub(crate) fn emit_array_push(
    fb: &mut FunctionBuilder<'_>,
    rt_ptr: Value,
    arr_ref: Value,
    obj_ptr: Value,
    elem_kind: u8,
    val: Value,
    val_is_non_gc: bool,
    mem_flags: (MemFlagsData, MemFlagsData, MemFlagsData, MemFlagsData),
    tramp_arr_push: FuncRef,
    tramp_barrier: FuncRef,
    deopt_bb: Block,
) -> Value {
    let (rt_flags, arr_header, arr_data, obj_header) = mem_flags;
    // Deopt if the array has a custom prototype (`class Sub extends Array`),
    // own properties (e.g. own `push` or dict mode), or is non-extensible/frozen.
    let fast_proto = fb
        .ins()
        .load(I32, rt_flags, rt_ptr, RT_OFF_FAST_ARRAY_PROTO as i32);
    let got_proto = fb
        .ins()
        .load(I32, obj_header, obj_ptr, OBJ_OFF_PROTO_RAW as i32);
    let proto_ok = fb.ins().icmp(IntCC::Equal, got_proto, fast_proto);
    let got_shape = fb
        .ins()
        .load(I32, obj_header, obj_ptr, OBJ_OFF_SHAPE as i32);
    let shape_ok = fb
        .ins()
        .icmp_imm_s(IntCC::Equal, got_shape, i64::from(ShapeTable::EMPTY.0));
    let ext = fb
        .ins()
        .uload8(I32, obj_header, obj_ptr, OBJ_OFF_EXTENSIBLE as i32);
    let ext_ok = fb.ins().icmp_imm_s(IntCC::NotEqual, ext, 0);
    let frozen = fb
        .ins()
        .uload8(I32, obj_header, obj_ptr, OBJ_OFF_FROZEN_ELEMENTS as i32);
    let not_frozen = fb.ins().icmp_imm_s(IntCC::Equal, frozen, 0);
    let ok1 = fb.ins().band(proto_ok, shape_ok);
    let ok2 = fb.ins().band(ext_ok, not_frozen);
    let guard_ok = fb.ins().band(ok1, ok2);
    let push_bb = fb.create_block();
    fb.ins().brif(guard_ok, push_bb, &[], deopt_bb, &[]);
    fb.switch_to_block(push_bb);

    let len64 = fb
        .ins()
        .load(I64, arr_header, obj_ptr, OBJ_OFF_ARRAY_LEN as i32);
    let cap64 = fb
        .ins()
        .load(I64, arr_header, obj_ptr, OBJ_OFF_ARRAY_CAP as i32);
    let has_room = fb.ins().icmp(IntCC::UnsignedLessThan, len64, cap64);

    let fast_bb = fb.create_block();
    let slow_bb = fb.create_block();
    let merge_bb = fb.create_block();
    fb.append_block_param(merge_bb, I32);
    fb.set_cold_block(slow_bb);
    fb.ins().brif(has_room, fast_bb, &[], slow_bb, &[]);

    // Fast path: write element in place and bump `len`.
    fb.switch_to_block(fast_bb);
    let data_ptr = fb
        .ins()
        .load(I64, arr_header, obj_ptr, OBJ_OFF_ARRAY_PTR as i32);
    let shift = if elem_kind == ARRAY_ELEM_I32 { 2 } else { 3 };
    let byte_off = fb.ins().ishl_imm_s(len64, shift);
    let elem_addr = fb.ins().iadd(data_ptr, byte_off);
    fb.ins().store(arr_data, val, elem_addr, 0);
    let next_len = fb.ins().iadd_imm_s(len64, 1);
    fb.ins()
        .store(arr_header, next_len, obj_ptr, OBJ_OFF_ARRAY_LEN as i32);
    if elem_kind == ARRAY_ELEM_BOXED && !val_is_non_gc {
        let barrier_byte = fb.ins().load(
            I8,
            obj_header,
            obj_ptr,
            crate::gc::OBJ_OFF_GC_BARRIER as i32,
        );
        let needs_barrier = fb.ins().icmp_imm_s(IntCC::NotEqual, barrier_byte, 0);
        let bar_bb = fb.create_block();
        let after_bar = fb.create_block();
        fb.set_cold_block(bar_bb);
        fb.ins().brif(needs_barrier, bar_bb, &[], after_bar, &[]);
        fb.switch_to_block(bar_bb);
        fb.ins().call(tramp_barrier, &[rt_ptr, arr_ref]);
        fb.ins().jump(after_bar, &[]);
        fb.switch_to_block(after_bar);
    }
    let fast_len_i32 = fb.ins().ireduce(I32, next_len);
    fb.ins().jump(
        merge_bb,
        &[shoken::jit::cranelift_codegen::ir::BlockArg::Value(
            fast_len_i32,
        )],
    );

    // Slow path: capacity growth / non-extensible / OOM check.
    fb.switch_to_block(slow_bb);
    let val_bits = match elem_kind {
        ARRAY_ELEM_I32 => fb.ins().uextend(I64, val),
        ARRAY_ELEM_F64 => fb.ins().bitcast(I64, MemFlagsData::new(), val),
        _ => val,
    };
    let ek_val = fb.ins().iconst(I32, i64::from(elem_kind));
    let call = fb
        .ins()
        .call(tramp_arr_push, &[rt_ptr, arr_ref, ek_val, val_bits]);
    let slow_len = fb.inst_results(call)[0];
    fb.ins().jump(
        merge_bb,
        &[shoken::jit::cranelift_codegen::ir::BlockArg::Value(
            slow_len,
        )],
    );

    fb.switch_to_block(merge_bb);
    fb.block_params(merge_bb)[0]
}

/// Emits `SsaOp::StoreObjPropTransition`: verifies `obj.shape == from_shape`
/// (deopting on mismatch), then runs inline fast path when `to_is_inline`
/// (`slot < INLINE_PROP_SLOTS`), else calls `tramp_obj_trans`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn emit_store_obj_prop_transition(
    fb: &mut FunctionBuilder<'_>,
    rt_ptr: Value,
    obj_ref: Value,
    obj_ptr: Value,
    from_shape: ShapeId,
    to_shape: ShapeId,
    slot: u16,
    to_is_inline: bool,
    val: Value,
    val_is_non_gc: bool,
    obj_header: MemFlagsData,
    prop_flags: MemFlagsData,
    tramp_obj_trans: FuncRef,
    tramp_barrier: FuncRef,
    deopt_bb: Block,
) {
    let got_shape = fb
        .ins()
        .load(I32, obj_header, obj_ptr, OBJ_OFF_SHAPE as i32);
    let shape_ok = fb
        .ins()
        .icmp_imm_s(IntCC::Equal, got_shape, i64::from(from_shape.0));
    let ok_bb = fb.create_block();
    fb.ins().brif(shape_ok, ok_bb, &[], deopt_bb, &[]);
    fb.switch_to_block(ok_bb);

    if to_is_inline && usize::from(slot) < INLINE_PROP_SLOTS {
        let inline_off = OBJ_OFF_SLOTS_INLINE as i32 + i32::from(slot) * 8;
        fb.ins().store(prop_flags, val, obj_ptr, inline_off);
        let new_shape = fb.ins().iconst(I32, i64::from(to_shape.0));
        fb.ins()
            .store(obj_header, new_shape, obj_ptr, OBJ_OFF_SHAPE as i32);
        let new_len = fb.ins().iconst(I32, i64::from(slot) + 1);
        fb.ins()
            .store(obj_header, new_len, obj_ptr, OBJ_OFF_SLOTS_LEN as i32);
        if !val_is_non_gc {
            let barrier_byte = fb.ins().load(
                I8,
                obj_header,
                obj_ptr,
                crate::gc::OBJ_OFF_GC_BARRIER as i32,
            );
            let needs_barrier = fb.ins().icmp_imm_s(IntCC::NotEqual, barrier_byte, 0);
            let bar_bb = fb.create_block();
            let after_bar = fb.create_block();
            fb.set_cold_block(bar_bb);
            fb.ins().brif(needs_barrier, bar_bb, &[], after_bar, &[]);
            fb.switch_to_block(bar_bb);
            fb.ins().call(tramp_barrier, &[rt_ptr, obj_ref]);
            fb.ins().jump(after_bar, &[]);
            fb.switch_to_block(after_bar);
        }
    } else {
        let ts = fb.ins().iconst(I32, i64::from(to_shape.0));
        let sl = fb.ins().iconst(I32, i64::from(slot));
        fb.ins()
            .call(tramp_obj_trans, &[rt_ptr, obj_ref, ts, sl, val]);
    }
}

#[inline]
pub(crate) fn emit_obj_ptr(
    fb: &mut FunctionBuilder<'_>,
    rt_ptr: Value,
    obj_ref: Value,
    rt_flags: MemFlagsData,
) -> Value {
    let objs_base = fb
        .ins()
        .load(I64, rt_flags, rt_ptr, RT_OFF_OBJECTS_PTR as i32);
    let idx64 = fb.ins().uextend(I64, obj_ref);
    let off = fb.ins().ishl_imm_s(idx64, i64::from(OBJ_SLOT_SHIFT));
    fb.ins().iadd(objs_base, off)
}

#[inline]
pub(crate) fn emit_box_f64(fb: &mut FunctionBuilder<'_>, f: Value) -> Value {
    let bits = fb.ins().bitcast(I64, MemFlagsData::new(), f);
    let is_nan = fb.ins().fcmp(FloatCC::NotEqual, f, f);
    let canon = fb.ins().iconst(I64, V_CANON_NAN as i64);
    fb.ins().select(is_nan, canon, bits)
}

pub(crate) fn box_for_deopt(fb: &mut FunctionBuilder<'_>, v: Value, ty: SsaType) -> Value {
    match ty {
        SsaType::Any => v,
        SsaType::Int32 => {
            let ext = fb.ins().sextend(I64, v);
            fb.ins().iadd_imm_s(ext, V_INT_BIAS as i64)
        }
        SsaType::Float64 => emit_box_f64(fb, v),
        SsaType::Bool => {
            let ext = fb.ins().uextend(I64, v);
            fb.ins().bor_imm_s(ext, V_BOOL_FALSE as i64)
        }
        SsaType::U32 => {
            let ext = fb.ins().uextend(I64, v);
            fb.ins().iadd_imm_s(ext, V_INT_BIAS as i64)
        }
        SsaType::ObjRef => {
            let ext = fb.ins().uextend(I64, v);
            fb.ins().bor_imm_s(ext, ((TAG_OBJECT as u64) << 32) as i64)
        }
        SsaType::Ptr => fb.ins().iconst(I64, V_UNDEFINED as i64),
    }
}

/// Exact ECMA-262 `ToInt32(f64)` for every IEEE-754 `f64` value.
pub(crate) fn emit_js_f64_to_i32(fb: &mut FunctionBuilder<'_>, f: Value) -> Value {
    let lo = fb
        .ins()
        .f64const(Ieee64::with_bits((-2147483648.0f64).to_bits()));
    let hi = fb
        .ins()
        .f64const(Ieee64::with_bits((2147483648.0f64).to_bits()));
    let ge_lo = fb.ins().fcmp(FloatCC::GreaterThanOrEqual, f, lo);
    let lt_hi = fb.ins().fcmp(FloatCC::LessThan, f, hi);
    let fast_ok = fb.ins().band(ge_lo, lt_hi);
    let fast_bb = fb.create_block();
    let slow_bb = fb.create_block();
    let huge_bb = fb.create_block();
    let join_bb = fb.create_block();
    fb.append_block_param(join_bb, I32);
    fb.set_cold_block(slow_bb);
    fb.set_cold_block(huge_bb);
    fb.ins().brif(fast_ok, fast_bb, &[], slow_bb, &[]);

    fb.switch_to_block(fast_bb);
    let i_fast = fb.ins().fcvt_to_sint_sat(I32, f);
    fb.ins().jump(join_bb, &[BlockArg::Value(i_fast)]);

    fb.switch_to_block(slow_bb);
    let abs_f = fb.ins().fabs(f);
    let lim_63 = fb
        .ins()
        .f64const(Ieee64::with_bits(9223372036854775808.0f64.to_bits()));
    let in_63 = fb.ins().fcmp(FloatCC::LessThan, abs_f, lim_63);
    let med_bb = fb.create_block();
    fb.set_cold_block(med_bb);
    fb.ins().brif(in_63, med_bb, &[], huge_bb, &[]);

    fb.switch_to_block(med_bb);
    let i64_val = fb.ins().fcvt_to_sint_sat(I64, f);
    let i32_wrap = fb.ins().ireduce(I32, i64_val);
    fb.ins().jump(join_bb, &[BlockArg::Value(i32_wrap)]);

    fb.switch_to_block(huge_bb);
    let bits = fb.ins().bitcast(I64, MemFlagsData::new(), f);
    let exp_raw = fb.ins().ushr_imm_s(bits, 52);
    let exp_masked = fb.ins().band_imm_s(exp_raw, 0x7FF);
    let exp = fb.ins().iadd_imm_s(exp_masked, -1023);
    let shift64 = fb.ins().iadd_imm_s(exp, -52);
    let in_84 = fb.ins().icmp_imm_s(IntCC::UnsignedLessThan, shift64, 32);
    let shift32 = fb.ins().ireduce(I32, shift64);
    let mant32 = fb.ins().ireduce(I32, bits);
    let shifted = fb.ins().ishl(mant32, shift32);
    let neg_shifted = fb.ins().ineg(shifted);
    let is_neg = fb.ins().icmp_imm_s(IntCC::SignedLessThan, bits, 0);
    let signed_res = fb.ins().select(is_neg, neg_shifted, shifted);
    let zero = fb.ins().iconst(I32, 0);
    let huge_res = fb.ins().select(in_84, signed_res, zero);
    fb.ins().jump(join_bb, &[BlockArg::Value(huge_res)]);

    fb.switch_to_block(join_bb);
    fb.block_params(join_bb)[0]
}

pub(crate) fn emit_gc_write_barrier(
    fb: &mut FunctionBuilder<'_>,
    rt_ptr: Value,
    obj_ref: Value,
    obj_ptr: Value,
    stored_val: Value,
    obj_header_flags: MemFlagsData,
    tramp_barrier: FuncRef,
) {
    let shifted = fb
        .ins()
        .iadd_imm_s(stored_val, (V_GC_LO.wrapping_neg()) as i64);
    let is_gc = fb
        .ins()
        .icmp_imm_s(IntCC::UnsignedLessThan, shifted, V_GC_RANGE as i64);
    let chk_bb = fb.create_block();
    let call_bb = fb.create_block();
    let done_bb = fb.create_block();
    fb.set_cold_block(chk_bb);
    fb.set_cold_block(call_bb);
    fb.ins().brif(is_gc, chk_bb, &[], done_bb, &[]);

    fb.switch_to_block(chk_bb);
    let bar = fb
        .ins()
        .uload8(I32, obj_header_flags, obj_ptr, OBJ_OFF_GC_BARRIER as i32);
    let armed = fb.ins().icmp_imm_s(IntCC::NotEqual, bar, 0);
    fb.ins().brif(armed, call_bb, &[], done_bb, &[]);

    fb.switch_to_block(call_bb);
    fb.ins().call(tramp_barrier, &[rt_ptr, obj_ref]);
    fb.ins().jump(done_bb, &[]);

    fb.switch_to_block(done_bb);
}

pub(crate) fn emit_load_ta_elem(
    fb: &mut FunctionBuilder<'_>,
    ptr: Value,
    idx: Value,
    kind: TypedArrayKind,
    flags: MemFlagsData,
) -> Result<Value, String> {
    let idx64 = fb.ins().uextend(I64, idx);
    let addr = |fb: &mut FunctionBuilder<'_>, shift: i64| {
        if shift == 0 {
            fb.ins().iadd(ptr, idx64)
        } else {
            let off = fb.ins().ishl_imm_s(idx64, shift);
            fb.ins().iadd(ptr, off)
        }
    };
    Ok(match kind {
        TypedArrayKind::Int8 => {
            let a = addr(fb, 0);
            fb.ins().sload8(I32, flags, a, 0)
        }
        TypedArrayKind::Uint8 | TypedArrayKind::Uint8Clamped => {
            let a = addr(fb, 0);
            fb.ins().uload8(I32, flags, a, 0)
        }
        TypedArrayKind::Int16 => {
            let a = addr(fb, 1);
            fb.ins().sload16(I32, flags, a, 0)
        }
        TypedArrayKind::Uint16 => {
            let a = addr(fb, 1);
            fb.ins().uload16(I32, flags, a, 0)
        }
        TypedArrayKind::Int32 => {
            let a = addr(fb, 2);
            fb.ins().load(I32, flags, a, 0)
        }
        TypedArrayKind::Uint32 => {
            let a = addr(fb, 2);
            let u = fb.ins().load(I32, flags, a, 0);
            fb.ins().fcvt_from_uint(F64, u)
        }
        TypedArrayKind::Float32 => {
            let a = addr(fb, 2);
            let f32v = fb.ins().load(F32, flags, a, 0);
            fb.ins().fpromote(F64, f32v)
        }
        TypedArrayKind::Float64 => {
            let a = addr(fb, 3);
            fb.ins().load(F64, flags, a, 0)
        }
        other => {
            return Err(format!(
                "unsupported TypedArrayKind in SSA lower: {other:?}"
            ));
        }
    })
}

pub(crate) fn emit_store_ta_elem(
    fb: &mut FunctionBuilder<'_>,
    ptr: Value,
    idx: Value,
    kind: TypedArrayKind,
    val: Value,
    flags: MemFlagsData,
) -> Result<(), String> {
    let idx64 = fb.ins().uextend(I64, idx);
    let addr = |fb: &mut FunctionBuilder<'_>, shift: i64| {
        if shift == 0 {
            fb.ins().iadd(ptr, idx64)
        } else {
            let off = fb.ins().ishl_imm_s(idx64, shift);
            fb.ins().iadd(ptr, off)
        }
    };
    match kind {
        TypedArrayKind::Int8 | TypedArrayKind::Uint8 => {
            let a = addr(fb, 0);
            let b = fb.ins().ireduce(I8, val);
            fb.ins().store(flags, b, a, 0);
        }
        TypedArrayKind::Uint8Clamped => {
            let a = addr(fb, 0);
            let zero = fb.ins().iconst(I32, 0);
            let max = fb.ins().iconst(I32, 255);
            let c1 = fb.ins().smax(val, zero);
            let c2 = fb.ins().smin(c1, max);
            let b = fb.ins().ireduce(I8, c2);
            fb.ins().store(flags, b, a, 0);
        }
        TypedArrayKind::Int16 | TypedArrayKind::Uint16 => {
            let a = addr(fb, 1);
            let h = fb.ins().ireduce(I16, val);
            fb.ins().store(flags, h, a, 0);
        }
        TypedArrayKind::Int32 => {
            let a = addr(fb, 2);
            fb.ins().store(flags, val, a, 0);
        }
        TypedArrayKind::Uint32 => {
            let a = addr(fb, 2);
            let i = emit_js_f64_to_i32(fb, val);
            fb.ins().store(flags, i, a, 0);
        }
        TypedArrayKind::Float32 => {
            let a = addr(fb, 2);
            let f32v = fb.ins().fdemote(F32, val);
            fb.ins().store(flags, f32v, a, 0);
        }
        TypedArrayKind::Float64 => {
            let a = addr(fb, 3);
            fb.ins().store(flags, val, a, 0);
        }
        other => {
            return Err(format!(
                "unsupported TypedArrayKind store in SSA lower: {other:?}"
            ));
        }
    }
    Ok(())
}

pub(crate) fn emit_load_arr_elem(
    fb: &mut FunctionBuilder<'_>,
    ptr: Value,
    idx: Value,
    elem_kind: u8,
    flags: MemFlagsData,
) -> Result<Value, String> {
    let idx64 = fb.ins().uextend(I64, idx);
    match elem_kind {
        ARRAY_ELEM_I32 => {
            let off = fb.ins().ishl_imm_s(idx64, 2);
            let a = fb.ins().iadd(ptr, off);
            Ok(fb.ins().load(I32, flags, a, 0))
        }
        ARRAY_ELEM_F64 => {
            let off = fb.ins().ishl_imm_s(idx64, 3);
            let a = fb.ins().iadd(ptr, off);
            Ok(fb.ins().load(F64, flags, a, 0))
        }
        ARRAY_ELEM_BOXED => {
            let off = fb.ins().ishl_imm_s(idx64, 3);
            let a = fb.ins().iadd(ptr, off);
            Ok(fb.ins().load(I64, flags, a, 0))
        }
        other => Err(format!("unsupported ARRAY_ELEM kind {other}")),
    }
}

pub(crate) fn emit_store_arr_elem(
    fb: &mut FunctionBuilder<'_>,
    ptr: Value,
    idx: Value,
    elem_kind: u8,
    val: Value,
    flags: MemFlagsData,
) -> Result<(), String> {
    let idx64 = fb.ins().uextend(I64, idx);
    match elem_kind {
        ARRAY_ELEM_I32 => {
            let off = fb.ins().ishl_imm_s(idx64, 2);
            let a = fb.ins().iadd(ptr, off);
            fb.ins().store(flags, val, a, 0);
            Ok(())
        }
        ARRAY_ELEM_F64 => {
            let off = fb.ins().ishl_imm_s(idx64, 3);
            let a = fb.ins().iadd(ptr, off);
            fb.ins().store(flags, val, a, 0);
            Ok(())
        }
        ARRAY_ELEM_BOXED => {
            let off = fb.ins().ishl_imm_s(idx64, 3);
            let a = fb.ins().iadd(ptr, off);
            fb.ins().store(flags, val, a, 0);
            Ok(())
        }
        other => Err(format!("unsupported ARRAY_ELEM store kind {other}")),
    }
}

/// Emits `SsaOp::LoadGlobalSlot`: guards `rt.global_obj == global_obj_ref` and
/// `rt.proto_epoch == proto_epoch`, then loads `globalThis.slots[slot]`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn emit_load_global_slot(
    fb: &mut FunctionBuilder<'_>,
    rt_ptr: Value,
    global_obj_ref: u32,
    proto_epoch: u32,
    slot: u16,
    rt_flags: MemFlagsData,
    obj_header: MemFlagsData,
    prop_flags: MemFlagsData,
    deopt_bb: Block,
) -> Value {
    let cur_g = fb
        .ins()
        .load(I32, rt_flags, rt_ptr, RT_OFF_GLOBAL_OBJ as i32);
    let g_ok = fb
        .ins()
        .icmp_imm_s(IntCC::Equal, cur_g, i64::from(global_obj_ref));
    let cur_ep = fb
        .ins()
        .load(I32, rt_flags, rt_ptr, RT_OFF_PROTO_EPOCH as i32);
    let ep_ok = fb
        .ins()
        .icmp_imm_s(IntCC::Equal, cur_ep, i64::from(proto_epoch));
    let ok = fb.ins().band(g_ok, ep_ok);
    let load_bb = fb.create_block();
    fb.ins().brif(ok, load_bb, &[], deopt_bb, &[]);

    fb.switch_to_block(load_bb);
    let g_ref = fb.ins().iconst(I32, i64::from(global_obj_ref));
    let g_ptr = emit_obj_ptr(fb, rt_ptr, g_ref, rt_flags);
    let heap_ptr = fb
        .ins()
        .load(I64, obj_header, g_ptr, OBJ_OFF_SLOTS_HEAP_PTR as i32);
    let inline_ptr = fb.ins().iadd_imm_s(g_ptr, i64::from(OBJ_OFF_SLOTS_INLINE));
    let is_heap = fb.ins().icmp_imm_s(IntCC::NotEqual, heap_ptr, 0);
    let base = fb.ins().select(is_heap, heap_ptr, inline_ptr);
    fb.ins().load(I64, prop_flags, base, i32::from(slot) * 8)
}

/// Emits `SsaOp::LoadGlobalLex`: checks `global_lex_ptr != 0`, `slot < len`,
/// and `cell.flags != GLOBAL_LEX_UNDECLARED`, then loads `cell.val`.
pub(crate) fn emit_load_global_lex(
    fb: &mut FunctionBuilder<'_>,
    rt_ptr: Value,
    slot: u32,
    rt_flags: MemFlagsData,
    lex_flags: MemFlagsData,
    deopt_bb: Block,
) -> Value {
    let lex_ptr = fb
        .ins()
        .load(I64, rt_flags, rt_ptr, RT_OFF_GLOBAL_LEX_PTR as i32);
    let lex_len = fb
        .ins()
        .load(I32, rt_flags, rt_ptr, RT_OFF_GLOBAL_LEX_LEN as i32);
    let ptr_ok = fb.ins().icmp_imm_s(IntCC::NotEqual, lex_ptr, 0);
    let in_bounds = fb
        .ins()
        .icmp_imm_s(IntCC::UnsignedGreaterThan, lex_len, i64::from(slot));
    let ok1 = fb.ins().band(ptr_ok, in_bounds);
    let cell_bb = fb.create_block();
    fb.ins().brif(ok1, cell_bb, &[], deopt_bb, &[]);

    fb.switch_to_block(cell_bb);
    let cell_off = i32::try_from(slot * GLOBAL_LEX_CELL_STRIDE).expect("lex slot offset");
    let fl = fb.ins().load(
        I64,
        lex_flags,
        lex_ptr,
        cell_off + GLOBAL_LEX_OFF_FLAGS as i32,
    );
    let declared = fb
        .ins()
        .icmp_imm_s(IntCC::NotEqual, fl, GLOBAL_LEX_UNDECLARED as i64);
    let ok_bb = fb.create_block();
    fb.ins().brif(declared, ok_bb, &[], deopt_bb, &[]);

    fb.switch_to_block(ok_bb);
    fb.ins().load(
        I64,
        lex_flags,
        lex_ptr,
        cell_off + GLOBAL_LEX_OFF_VAL as i32,
    )
}

/// Emits `SsaOp::IsCallee`: pure boolean check (`I8`) that `callee` is a
/// `JsFunction::Compiled` matching `expected_table_slot`.
pub(crate) fn emit_is_callee(
    fb: &mut FunctionBuilder<'_>,
    rt_ptr: Value,
    callee: Value,
    expected_table_slot: u32,
    rt_flags: MemFlagsData,
    obj_header: MemFlagsData,
) -> Value {
    let hi = fb.ins().ushr_imm_s(callee, 32);
    let is_obj = fb.ins().icmp_imm_s(IntCC::Equal, hi, i64::from(TAG_OBJECT));
    let chk_bb = fb.create_block();
    let join_bb = fb.create_block();
    fb.append_block_param(join_bb, I8);
    let zero = fb.ins().iconst(I8, 0);
    fb.ins()
        .brif(is_obj, chk_bb, &[], join_bb, &[BlockArg::Value(zero)]);

    fb.switch_to_block(chk_bb);
    let obj_ref = fb.ins().ireduce(I32, callee);
    let obj_ptr = emit_obj_ptr(fb, rt_ptr, obj_ref, rt_flags);
    let kind_tag = fb
        .ins()
        .uload8(I32, obj_header, obj_ptr, OBJ_OFF_KIND_TAG as i32);
    let is_fn = fb
        .ins()
        .icmp_imm_s(IntCC::Equal, kind_tag, i64::from(OBJ_KIND_FUNCTION));
    let fn_tag = fb
        .ins()
        .uload8(I32, obj_header, obj_ptr, OBJ_OFF_FUNC_TAG as i32);
    let is_comp = fb
        .ins()
        .icmp_imm_s(IntCC::Equal, fn_tag, i64::from(FUNC_TAG_COMPILED));
    let tslot = fb
        .ins()
        .load(I32, obj_header, obj_ptr, OBJ_OFF_FN_TABLE_SLOT as i32);
    let slot_ok = fb
        .ins()
        .icmp_imm_s(IntCC::Equal, tslot, i64::from(expected_table_slot));
    let b1 = fb.ins().band(is_fn, is_comp);
    let ok = fb.ins().band(b1, slot_ok);
    fb.ins().jump(join_bb, &[BlockArg::Value(ok)]);

    fb.switch_to_block(join_bb);
    fb.block_params(join_bb)[0]
}

/// Emits `SsaOp::LoadFnEnv`: loads `CompiledFnData::env_raw` from a guarded
/// `JsFunction::Compiled` object and tags it as `JsValue::from_env` (`SsaType::Any`)
/// so Cranelift `user_stack_maps` traces it as `GcRoot::Env` automatically.
pub(crate) fn emit_load_fn_env(
    fb: &mut FunctionBuilder<'_>,
    rt_ptr: Value,
    callee: Value,
    rt_flags: MemFlagsData,
    obj_header: MemFlagsData,
) -> Value {
    let obj_ref = fb.ins().ireduce(I32, callee);
    let obj_ptr = emit_obj_ptr(fb, rt_ptr, obj_ref, rt_flags);
    let env_raw = fb
        .ins()
        .load(I32, obj_header, obj_ptr, OBJ_OFF_FN_ENV_RAW as i32);
    let ext = fb.ins().uextend(I64, env_raw);
    fb.ins().bor_imm_s(ext, ((TAG_ENV as u64) << 32) as i64)
}

#[inline]
fn emit_env_ptr(
    fb: &mut FunctionBuilder<'_>,
    rt_ptr: Value,
    env_val: Value,
    rt_flags: MemFlagsData,
) -> (Value, Value) {
    let env_ref = fb.ins().ireduce(I32, env_val);
    let envs_base = fb.ins().load(I64, rt_flags, rt_ptr, RT_OFF_ENVS_PTR as i32);
    let idx64 = fb.ins().uextend(I64, env_ref);
    let off = fb.ins().ishl_imm_s(idx64, i64::from(ENV_SLOT_SHIFT));
    (env_ref, fb.ins().iadd(envs_base, off))
}

/// Emits `SsaOp::LoadEnvSlot`: loads `rt.envs[env_ref].slots[slot]`, deopting
/// on TDZ sentinel `V_EMPTY`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn emit_load_env_slot(
    fb: &mut FunctionBuilder<'_>,
    rt_ptr: Value,
    env_val: Value,
    slot: u16,
    rt_flags: MemFlagsData,
    env_header: MemFlagsData,
    slot_flags: MemFlagsData,
    deopt_bb: Block,
) -> Value {
    let (_env_ref, env_ptr) = emit_env_ptr(fb, rt_ptr, env_val, rt_flags);
    let slots_ptr = fb
        .ins()
        .load(I64, env_header, env_ptr, ENV_OFF_SLOTS_PTR as i32);
    let val = fb
        .ins()
        .load(I64, slot_flags, slots_ptr, i32::from(slot) * 8);
    let is_tdz = fb.ins().icmp_imm_s(IntCC::Equal, val, V_EMPTY as i64);
    let ok_bb = fb.create_block();
    fb.ins().brif(is_tdz, deopt_bb, &[], ok_bb, &[]);
    fb.switch_to_block(ok_bb);
    val
}

/// Emits `SsaOp::StoreEnvSlot`: checks TDZ sentinel `V_EMPTY`, stores `val`
/// into `rt.envs[env_ref].slots[slot]`, and runs the generational env write
/// barrier unless `val_is_non_gc`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn emit_store_env_slot(
    fb: &mut FunctionBuilder<'_>,
    rt_ptr: Value,
    env_val: Value,
    slot: u16,
    val: Value,
    val_is_non_gc: bool,
    skip_tdz: bool,
    rt_flags: MemFlagsData,
    env_header: MemFlagsData,
    slot_flags: MemFlagsData,
    tramp_env_barrier: FuncRef,
    deopt_bb: Block,
) {
    let (env_ref, env_ptr) = emit_env_ptr(fb, rt_ptr, env_val, rt_flags);
    let slots_ptr = fb
        .ins()
        .load(I64, env_header, env_ptr, ENV_OFF_SLOTS_PTR as i32);
    if !skip_tdz {
        let cur = fb
            .ins()
            .load(I64, slot_flags, slots_ptr, i32::from(slot) * 8);
        let is_tdz = fb.ins().icmp_imm_s(IntCC::Equal, cur, V_EMPTY as i64);
        let ok_bb = fb.create_block();
        fb.ins().brif(is_tdz, deopt_bb, &[], ok_bb, &[]);
        fb.switch_to_block(ok_bb);
    }
    fb.ins()
        .store(slot_flags, val, slots_ptr, i32::from(slot) * 8);
    if !val_is_non_gc {
        let shifted = fb.ins().iadd_imm_s(val, (V_GC_LO.wrapping_neg()) as i64);
        let is_gc = fb
            .ins()
            .icmp_imm_s(IntCC::UnsignedLessThan, shifted, V_GC_RANGE as i64);
        let chk_bb = fb.create_block();
        let call_bb = fb.create_block();
        let done_bb = fb.create_block();
        fb.set_cold_block(chk_bb);
        fb.set_cold_block(call_bb);
        fb.ins().brif(is_gc, chk_bb, &[], done_bb, &[]);

        fb.switch_to_block(chk_bb);
        let bar = fb
            .ins()
            .uload8(I32, env_header, env_ptr, ENV_OFF_GC_BARRIER as i32);
        let armed = fb.ins().icmp_imm_s(IntCC::NotEqual, bar, 0);
        fb.ins().brif(armed, call_bb, &[], done_bb, &[]);

        fb.switch_to_block(call_bb);
        fb.ins().call(tramp_env_barrier, &[rt_ptr, env_ref]);
        fb.ins().jump(done_bb, &[]);

        fb.switch_to_block(done_bb);
    }
}

/// Emits `SsaOp::CallJsVal`: spills `args` to stack, calls `tramp_call_js`
/// (`CallConv::PreserveAll` with 8-byte out-slot so cold fallback calls inside
/// loops never clobber hot-path XMM/GPR registers), and propagates `V_EMPTY`.
pub(crate) fn emit_call_js_val(
    fb: &mut FunctionBuilder<'_>,
    rt_ptr: Value,
    callee: Value,
    args: &[Value],
    tramp_call_js: FuncRef,
) -> Value {
    let argc = args.len() as u32;
    let ptr = if args.is_empty() {
        fb.ins().iconst(I64, 0)
    } else {
        let ss = fb.create_sized_stack_slot(StackSlotData::new(
            StackSlotKind::ExplicitSlot,
            argc * 8,
            3,
        ));
        for (i, &v) in args.iter().enumerate() {
            fb.ins().stack_store(I64, v, ss, (i * 8) as i32);
        }
        fb.ins().stack_addr(I64, ss, 0)
    };
    let out_ss = fb.create_sized_stack_slot(StackSlotData::new(StackSlotKind::ExplicitSlot, 8, 3));
    let out_addr = fb.ins().stack_addr(I64, out_ss, 0);
    let cnt = fb.ins().iconst(I32, i64::from(argc));
    fb.ins()
        .call(tramp_call_js, &[rt_ptr, callee, ptr, cnt, out_addr]);
    let ret = fb.ins().stack_load(I64, I64, out_ss, 0);
    let is_exc = fb.ins().icmp_imm_s(IntCC::Equal, ret, V_EMPTY as i64);
    let exc_bb = fb.create_block();
    let ok_bb = fb.create_block();
    fb.set_cold_block(exc_bb);
    fb.ins().brif(is_exc, exc_bb, &[], ok_bb, &[]);
    fb.switch_to_block(exc_bb);
    fb.ins().return_(&[ret]);
    fb.switch_to_block(ok_bb);
    ret
}

/// Builds a tiny Cranelift frame-pointer trampoline (`preserve_frame_pointers = true`)
/// that links `[prev_link, get_frame_pointer()]` onto `rt.ssa_exit_frame`,
/// invokes `rt_fn`, restores `rt.ssa_exit_frame`, and returns.
#[allow(clippy::too_many_arguments)]
pub(crate) fn build_rt_trampoline(
    ctx: &mut Context,
    fb_ctx: &mut FunctionBuilderContext,
    local_idx: u32,
    rt_fn: RtFn,
    param_tys: &[Type],
    ret_ty: Option<Type>,
    outer_cc: CallConv,
    fcfg: shoken::jit::cranelift_codegen::isa::TargetFrontendConfig,
) {
    ctx.clear();
    let preserve_out_ptr = outer_cc == CallConv::PreserveAll && ret_ty.is_some();
    let mut outer_sig = Signature::new(outer_cc);
    let mut sysv_sig = Signature::new(CallConv::SystemV);
    for &t in param_tys {
        outer_sig.params.push(AbiParam::new(t));
        sysv_sig.params.push(AbiParam::new(t));
    }
    if preserve_out_ptr {
        outer_sig.params.push(AbiParam::new(I64));
    }
    if let Some(r) = ret_ty {
        if !preserve_out_ptr {
            outer_sig.returns.push(AbiParam::new(r));
        }
        sysv_sig.returns.push(AbiParam::new(r));
    }
    ctx.func.signature = outer_sig;
    ctx.func.name = UserFuncName::user(0, local_idx);

    let mut fb = FunctionBuilder::new(&mut ctx.func, fb_ctx);
    let entry = fb.create_block();
    fb.append_block_params_for_function_params(entry);
    fb.switch_to_block(entry);
    fb.seal_block(entry);

    let all_params: Vec<Value> = fb.block_params(entry).to_vec();
    let (call_params, out_ptr) = if preserve_out_ptr {
        let (head, tail) = all_params.split_at(param_tys.len());
        (head, Some(tail[0]))
    } else {
        (all_params.as_slice(), None)
    };
    let rt_ptr = call_params[0];

    let link_slot =
        fb.create_sized_stack_slot(StackSlotData::new(StackSlotKind::ExplicitSlot, 16, 3));
    let link_addr = fb.ins().stack_addr(I64, link_slot, 0);
    let mf = MemFlagsData::trusted();

    let prev = fb.ins().load(I64, mf, rt_ptr, RT_OFF_SSA_EXIT_FRAME as i32);
    let my_fp = fb.ins().get_frame_pointer(I64);
    fb.ins().store(mf, prev, link_addr, 0);
    fb.ins().store(mf, my_fp, link_addr, 8);
    fb.ins()
        .store(mf, link_addr, rt_ptr, RT_OFF_SSA_EXIT_FRAME as i32);

    let callee_sig = fb.import_signature(sysv_sig);
    let uname = fb
        .func
        .declare_imported_user_function(UserExternalName::new(1, rt_fn as u32));
    let callee = fb.import_function(ExtFuncData {
        name: ExternalName::user(uname),
        signature: callee_sig,
        colocated: false,
        patchable: false,
    });
    let call = fb.ins().call(callee, call_params);
    let results: Vec<Value> = fb.inst_results(call).to_vec();

    fb.ins()
        .store(mf, prev, rt_ptr, RT_OFF_SSA_EXIT_FRAME as i32);
    if let Some(optr) = out_ptr {
        fb.ins().store(mf, results[0], optr, 0);
        fb.ins().return_(&[]);
    } else {
        fb.ins().return_(&results);
    }
    fb.finalize(fcfg);
}

/// Emits `SsaOp::GuardProtoEpoch`: checks `rt.proto_epoch == proto_epoch`.
pub(crate) fn emit_guard_proto_epoch(
    fb: &mut FunctionBuilder<'_>,
    rt_ptr: Value,
    proto_epoch: u32,
    rt_flags: MemFlagsData,
    deopt_bb: Block,
) -> Value {
    let cur = fb
        .ins()
        .load(I32, rt_flags, rt_ptr, RT_OFF_PROTO_EPOCH as i32);
    let ok = fb
        .ins()
        .icmp_imm_s(IntCC::Equal, cur, i64::from(proto_epoch));
    let ok_bb = fb.create_block();
    fb.ins().brif(ok, ok_bb, &[], deopt_bb, &[]);
    fb.switch_to_block(ok_bb);
    fb.ins().iconst(I8, 1)
}

/// Emits `SsaOp::GuardPolyProto`: verifies `obj` is an `Ordinary` object with
/// `obj.proto_raw == proto_ref` and `obj.shape` in `shapes` (up to 4 ways).
pub(crate) fn emit_guard_poly_proto(
    fb: &mut FunctionBuilder<'_>,
    rt_ptr: Value,
    obj: Value,
    proto_ref: u32,
    shapes: &[ShapeId],
    mem_flags: (MemFlagsData, MemFlagsData),
    deopt_bb: Block,
) -> Value {
    let (rt_flags, obj_header) = mem_flags;
    let hi = fb.ins().ushr_imm_s(obj, 32);
    let is_obj = fb.ins().icmp_imm_s(IntCC::Equal, hi, i64::from(TAG_OBJECT));
    let chk_bb = fb.create_block();
    fb.ins().brif(is_obj, chk_bb, &[], deopt_bb, &[]);

    fb.switch_to_block(chk_bb);
    let obj_ref = fb.ins().ireduce(I32, obj);
    let obj_ptr = emit_obj_ptr(fb, rt_ptr, obj_ref, rt_flags);
    let kind_tag = fb
        .ins()
        .uload8(I32, obj_header, obj_ptr, OBJ_OFF_KIND_TAG as i32);
    let is_ord = fb.ins().icmp_imm_s(IntCC::Equal, kind_tag, 0);
    let got_proto = fb
        .ins()
        .load(I32, obj_header, obj_ptr, OBJ_OFF_PROTO_RAW as i32);
    let proto_ok = fb
        .ins()
        .icmp_imm_s(IntCC::Equal, got_proto, i64::from(proto_ref));
    let got_shape = fb
        .ins()
        .load(I32, obj_header, obj_ptr, OBJ_OFF_SHAPE as i32);
    let mut shape_ok = fb.ins().iconst(I8, 0);
    for &s in shapes {
        let eq = fb.ins().icmp_imm_s(IntCC::Equal, got_shape, i64::from(s.0));
        shape_ok = fb.ins().bor(shape_ok, eq);
    }
    let b1 = fb.ins().band(is_ord, proto_ok);
    let all_ok = fb.ins().band(b1, shape_ok);
    let ok_bb = fb.create_block();
    fb.ins().brif(all_ok, ok_bb, &[], deopt_bb, &[]);

    fb.switch_to_block(ok_bb);
    obj_ref
}

/// Emits `SsaOp::LoadPolyOwnProp`: tight 1–4-way inline shape ladder loading
/// the matching own data property slot directly from `obj_ptr`.
pub(crate) fn emit_load_poly_own_prop(
    fb: &mut FunctionBuilder<'_>,
    rt_ptr: Value,
    obj: Value,
    entries: &[(ShapeId, u16, bool)],
    mem_flags: (MemFlagsData, MemFlagsData),
    deopt_bb: Block,
) -> Value {
    let (rt_flags, obj_header) = mem_flags;
    let hi = fb.ins().ushr_imm_s(obj, 32);
    let is_obj = fb.ins().icmp_imm_s(IntCC::Equal, hi, i64::from(TAG_OBJECT));
    let chk_bb = fb.create_block();
    fb.ins().brif(is_obj, chk_bb, &[], deopt_bb, &[]);

    fb.switch_to_block(chk_bb);
    let obj_ref = fb.ins().ireduce(I32, obj);
    let obj_ptr = emit_obj_ptr(fb, rt_ptr, obj_ref, rt_flags);
    let kind_tag = fb
        .ins()
        .uload8(I32, obj_header, obj_ptr, OBJ_OFF_KIND_TAG as i32);
    let is_ord = fb.ins().icmp_imm_s(IntCC::Equal, kind_tag, 0);
    let disp_bb = fb.create_block();
    fb.ins().brif(is_ord, disp_bb, &[], deopt_bb, &[]);

    fb.switch_to_block(disp_bb);
    let got_shape = fb
        .ins()
        .load(I32, obj_header, obj_ptr, OBJ_OFF_SHAPE as i32);
    let join_bb = fb.create_block();
    fb.append_block_param(join_bb, I64);
    let prop_mf = MemFlagsData::trusted();

    for (i, &(sid, slot, is_inline)) in entries.iter().enumerate() {
        let eq = fb
            .ins()
            .icmp_imm_s(IntCC::Equal, got_shape, i64::from(sid.0));
        let hit_bb = fb.create_block();
        let next_bb = if i + 1 < entries.len() {
            fb.create_block()
        } else {
            deopt_bb
        };
        fb.ins().brif(eq, hit_bb, &[], next_bb, &[]);

        fb.switch_to_block(hit_bb);
        let heap_ptr = fb
            .ins()
            .load(I64, obj_header, obj_ptr, OBJ_OFF_SLOTS_HEAP_PTR as i32);
        let base = if is_inline {
            let inline_ptr = fb
                .ins()
                .iadd_imm_s(obj_ptr, i64::from(OBJ_OFF_SLOTS_INLINE));
            let is_heap = fb.ins().icmp_imm_s(IntCC::NotEqual, heap_ptr, 0);
            fb.ins().select(is_heap, heap_ptr, inline_ptr)
        } else {
            heap_ptr
        };
        let loaded = fb.ins().load(I64, prop_mf, base, i32::from(slot) * 8);
        fb.ins().jump(join_bb, &[BlockArg::Value(loaded)]);

        if i + 1 < entries.len() {
            fb.switch_to_block(next_bb);
        }
    }

    fb.switch_to_block(join_bb);
    fb.block_params(join_bb)[0]
}
