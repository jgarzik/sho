//! ES2022 class fields, private elements/brands, and ES2024 RegExp allocation.

use crate::gc::{
    GenResumeKind, GenStatus, GeneratorData, JsFunction, JsObject, ObjectKind, PrivateKind,
    PrivateNameData, PrivateStorage, PropertyAttrs, RegExpData, SuspendKind,
};
use crate::host::call_compiled_js;
use crate::intern::{
    SYM_CONFIGURABLE, SYM_ENUMERABLE, SYM_LAST_INDEX, SYM_LENGTH, SYM_VALUE, SYM_WK_MATCH,
    SYM_WRITABLE,
};
use crate::runtime::{GenStepOutcome, MAX_CALL_DEPTH, Runtime};
use crate::value::{GcRef, GcRoot, JsResult, JsThrow, JsValue};

impl Runtime {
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
        self.create_data_property_sym_or_throw(obj_ref, sym, val)
    }

    /// Bulk-defines `count` public instance fields described by pre-built
    /// `shape_id` from `self.shadow[vals_base..vals_base + count]` onto
    /// `self.shadow[this_slot]`, stamping `shape` + `slots` in one step when
    /// `this` is a fresh empty ordinary object and falling back to per-field
    /// `CreateDataPropertyOrThrow` otherwise.
    pub fn init_fields_shape(
        &mut self,
        this_slot: u32,
        shape_id: u32,
        vals_base: u32,
        count: u32,
    ) -> i32 {
        let this_val = self.shadow.get(this_slot as usize);
        let shape = crate::value::ShapeId(shape_id);
        let n = count as usize;
        let base = vals_base as usize;
        if let Some(obj_ref) = this_val.as_object_ref() {
            let can_fast = {
                let obj = self.heap.get_object(obj_ref);
                matches!(obj.kind, ObjectKind::Ordinary)
                    && obj.shape == crate::gc::ShapeTable::EMPTY
                    && obj.extensible
                    && !obj.is_proto
            };
            if can_fast {
                let cached = self.shapes.get(shape).has_index_props;
                let has_index_props = if cached != 0 {
                    cached == 2
                } else {
                    let has = self
                        .shapes
                        .get(shape)
                        .props
                        .iter()
                        .any(|p| self.interner.array_index(p.key).is_some());
                    self.shapes.get_mut(shape).has_index_props = if has { 2 } else { 1 };
                    has
                };
                let mut any_gc_val = false;
                let slots = if n <= crate::gc::INLINE_PROP_SLOTS {
                    let mut data = [JsValue::EMPTY; crate::gc::INLINE_PROP_SLOTS];
                    for (i, dst_slot) in data.iter_mut().enumerate().take(n) {
                        let v = self.shadow.get(base + i);
                        if v.as_gc_root().is_some() {
                            any_gc_val = true;
                        }
                        *dst_slot = v;
                    }
                    crate::gc::PropSlots::from_inline_array(n as u32, data)
                } else {
                    let mut v = Vec::with_capacity(n);
                    for i in 0..n {
                        let val = self.shadow.get(base + i);
                        if val.as_gc_root().is_some() {
                            any_gc_val = true;
                        }
                        v.push(val);
                    }
                    crate::gc::PropSlots::from_vec(v)
                };
                let obj = self.heap.get_object_mut(obj_ref);
                obj.shape = shape;
                obj.slots = slots;
                if has_index_props {
                    obj.has_index_props = true;
                }
                if any_gc_val {
                    self.heap.record_old_object_write(obj_ref);
                }
                return 0;
            }
        }
        let Some(obj_ref) = this_val.as_object_ref() else {
            self.throw_type_error("Cannot define property on non-object");
            return 1;
        };
        let keys: Vec<crate::value::SymId> = self
            .shapes
            .get(shape)
            .props
            .iter()
            .take(n)
            .map(|p| p.key)
            .collect();
        for (i, key) in keys.into_iter().enumerate() {
            let val = self.shadow.get(base + i);
            if self
                .create_data_property_sym_or_throw(obj_ref, key, val)
                .is_err()
            {
                return 1;
            }
        }
        0
    }

    fn create_data_property_sym_or_throw(
        &mut self,
        obj_ref: GcRef,
        sym: crate::value::SymId,
        val: JsValue,
    ) -> JsResult<()> {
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
            && let Some(idx) = self.interner.array_index(sym)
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
    pub(crate) fn maybe_tier_up_script(
        &mut self,
        script_id: u32,
        is_cross_entry: bool,
        sample_weight: u32,
    ) {
        if !self.pending_tier2_scripts.is_empty() {
            self.poll_pending_tier2();
        }
        let gc_inhibited = self.is_gc_inhibited();
        let Some(Some(script)) = self.scripts.get_mut(script_id as usize) else {
            return;
        };
        if script.hotness >= script.tier_up_threshold {
            return;
        }
        let weight = if is_cross_entry {
            if !script.is_delazified && script.funcs.len() <= 8 && script.wasm_bytes <= 64 * 1024 {
                65_536
            } else if script.is_delazified
                && script.funcs.len() == 1
                && script.wasm_bytes <= 16 * 1024
            {
                32_768
            } else {
                256
            }
        } else {
            sample_weight
        };
        script.hotness = script.hotness.saturating_add(weight);
        if script.hotness >= script.tier_up_threshold {
            // Snapshot live `PropIc` monomorphic shapes into `ScriptFeedback`
            // before launching background Tier-2 optimization.
            script.feedback.prop_ic_snapshot = script
                .prop_ics
                .iter()
                .map(|ic| {
                    let mut ps = crate::feedback::PropSiteFeedback::Uninit;
                    for e in &ic.entries {
                        if e.shape_id == crate::runtime::PROP_IC_EMPTY_SHAPE {
                            continue;
                        }
                        let is_inline = (e.slot as usize) < crate::gc::INLINE_PROP_SLOTS;
                        if e.holder_ref == crate::runtime::PROP_IC_NO_HOLDER {
                            ps.observe_own(
                                crate::value::ShapeId(e.shape_id),
                                e.slot as u16,
                                is_inline,
                            );
                        } else {
                            ps.observe_proto(
                                crate::value::ShapeId(e.shape_id),
                                crate::value::ShapeId(e.holder_ref),
                                e.slot as u16,
                                is_inline,
                            );
                        }
                    }
                    ps
                })
                .collect();
            let cost = if !script.is_delazified
                && script.funcs.len() <= 8
                && script.wasm_bytes <= 64 * 1024
            {
                1
            } else {
                (script.wasm_bytes as usize).max(2)
            };
            let clif_opt = if script.tier2_pending.is_none() {
                script.clif_module.clone()
            } else {
                None
            };
            if let Some(clif) = clif_opt {
                let export_slots = script.export_slots.clone();
                let is_delazified = script.is_delazified;
                let mut referenced_callees = crate::fxhash::FxHashSet::default();
                for ast in script.feedback.func_asts.iter().flatten() {
                    for stmt in &ast.body {
                        crate::jit_ssa::collect_direct_callees_in_stmt(
                            stmt,
                            &mut referenced_callees,
                        );
                    }
                }
                // Eagerly delazify cold global helper callees only when NOT
                // inside `js_rt_loop_check` (`gc_inhibited`). If a referenced
                // global callee is still lazy while GC is inhibited, defer
                // Tier-2 submission until the next non-GC-inhibited entry so
                // the helper is delazified and available for SSA inlining.
                if gc_inhibited {
                    if referenced_callees
                        .iter()
                        .any(|cname| self.has_lazy_global_callee(cname))
                    {
                        if let Some(Some(s)) = self.scripts.get_mut(script_id as usize) {
                            s.hotness = s.tier_up_threshold.saturating_sub(1);
                        }
                        return;
                    }
                } else {
                    for cname in referenced_callees {
                        self.eagerly_delazify_global_callee(&cname);
                    }
                }
                // Collect Rank-2 JS-SSA snapshot data while holding `&mut self`
                // cleanly (all `Send + 'static` for the background compiler thread).
                let hot_slots: crate::fxhash::FxHashSet<u32> = self
                    .scripts
                    .get(script_id as usize)
                    .and_then(|s| s.as_ref())
                    .map(|s| {
                        let mut hs = crate::fxhash::FxHashSet::default();
                        for (i, fm) in s.funcs.iter().enumerate() {
                            if s.feedback.funcs.get(i).is_some_and(|fb| fb.call_count > 0) {
                                hs.insert(fm.table_slot);
                                if fm.fast_table_slot != u32::MAX {
                                    hs.insert(fm.fast_table_slot);
                                }
                            }
                        }
                        hs
                    })
                    .unwrap_or_default();
                let ssa_job = self.snapshot_ssa_tier2_job(script_id);
                let slot = std::sync::Arc::new(std::sync::OnceLock::new());
                let job_slot = slot.clone();
                let cache = self.code_cache.clone();
                let submitted = shoken::jit::submit_bg_compile_prioritized(cost, move || {
                    let bundle =
                        std::panic::catch_unwind(std::panic::AssertUnwindSafe(move || {
                            let ssa_funcs = ssa_job.compile_all(cache.as_deref());
                            let mut slot_overrides = crate::fxhash::FxHashMap::default();
                            let mut needs_baseline = ssa_funcs.is_empty();
                            if !ssa_funcs.is_empty() {
                                let mut ssa_slots = crate::fxhash::FxHashSet::default();
                                for e in &ssa_funcs {
                                    ssa_slots.insert(e.table_slot);
                                    if let Some(fs) = e.fast_table_slot {
                                        ssa_slots.insert(fs);
                                    }
                                }
                                let mut uncovered_defs = Vec::new();
                                let mut exp_i = 0usize;
                                for (def_idx, func) in clif.funcs.iter().enumerate() {
                                    if !func.export_name.is_empty() {
                                        if let Some(&slot) = export_slots.get(exp_i) {
                                            if ssa_slots.contains(&slot) {
                                                slot_overrides.insert(def_idx as u32, slot);
                                            } else if is_delazified || func.export_name != "f0" {
                                                if hot_slots.contains(&slot) {
                                                    needs_baseline = true;
                                                } else {
                                                    uncovered_defs.push(def_idx);
                                                }
                                            }
                                        }
                                        exp_i += 1;
                                    }
                                }
                                if !needs_baseline && !slot_overrides.is_empty() {
                                    needs_baseline = uncovered_defs.into_iter().any(|d| {
                                        clif.funcs[d].ops.iter().any(|op| {
                                            matches!(
                                                op,
                                                crate::clif_ir::ClifOp::CallDefined(callee)
                                                    if slot_overrides.contains_key(callee)
                                            )
                                        })
                                    });
                                }
                            }
                            // Skip baseline Tier-2 Cranelift compilation when every hot
                            // or SSA-calling callable export is covered by `ssa_funcs`
                            // (Tier-1 remains installed as the cold deopt fallback).
                            let baseline = if !needs_baseline {
                                None
                            } else {
                                crate::clif_emit::compile_clif_module_with_slot_overrides(
                                    &clif,
                                    true,
                                    cache.as_deref(),
                                    &slot_overrides,
                                )
                                .ok()
                            };
                            crate::runtime::Tier2Bundle {
                                baseline,
                                ssa_funcs,
                            }
                        }))
                        .unwrap_or_else(|_| {
                            crate::runtime::Tier2Bundle {
                                baseline: None,
                                ssa_funcs: Vec::new(),
                            }
                        });
                    let _ = job_slot.set(bundle);
                });
                let Some(Some(script)) = self.scripts.get_mut(script_id as usize) else {
                    return;
                };
                if submitted {
                    script.tier2_pending = Some(slot);
                    script.hotness = u32::MAX;
                    self.pending_tier2_scripts.push(script_id);
                    self.set_script_fast_ok(script_id, 1);
                    self.dec_unoptimized_scripts();
                } else {
                    script.hotness = script.tier_up_threshold / 2;
                }
            } else {
                script.hotness = u32::MAX;
                self.set_script_fast_ok(script_id, 1);
                self.dec_unoptimized_scripts();
            }
        }
    }

    /// Snapshots script feedback, retained function ASTs, monomorphic own-data
    /// property hints, pre-built literal shapes, and global callee slots for
    /// background JS-SSA Tier-2.
    fn snapshot_ssa_tier2_job(&mut self, script_id: u32) -> SsaTier2Job {
        let Some(Some(script)) = self.scripts.get(script_id as usize) else {
            return SsaTier2Job::default();
        };
        let target_asts: Vec<std::sync::Arc<crate::ast::FuncNode>> = script
            .feedback
            .func_asts
            .iter()
            .flatten()
            .cloned()
            .collect();
        let target_ast_refs: Vec<&crate::ast::FuncNode> =
            target_asts.iter().map(|a| a.as_ref()).collect();
        let shapes = self.build_literal_shape_catalog(&target_ast_refs);
        let poly_props = self.snapshot_poly_props(script_id);
        let Some(Some(script)) = self.scripts.get(script_id as usize) else {
            return SsaTier2Job::default();
        };
        let mut mono_props: crate::fxhash::FxHashMap<String, Option<crate::jit_ssa::MonoPropHint>> =
            crate::fxhash::FxHashMap::default();
        for ic in &script.prop_ics {
            let e0 = ic.entries[0];
            let e1 = ic.entries[1];
            if e0.shape_id == crate::runtime::PROP_IC_EMPTY_SHAPE
                || e1.shape_id != crate::runtime::PROP_IC_EMPTY_SHAPE
                || e0.holder_ref != crate::runtime::PROP_IC_NO_HOLDER
            {
                continue;
            }
            let sid = crate::value::ShapeId(e0.shape_id);
            let slot_usize = e0.slot as usize;
            let shape = self.shapes.get(sid);
            if let Some(prop) = shape.props.iter().find(|p| p.slot as usize == slot_usize)
                && !prop.attrs.is_accessor()
            {
                let name = self.interner.get(prop.key).into_owned();
                let hint = crate::jit_ssa::MonoPropHint {
                    shape: sid,
                    slot: e0.slot as u16,
                    is_inline: shape.props.len() <= crate::gc::INLINE_PROP_SLOTS,
                    writable: prop.attrs.writable(),
                };
                mono_props
                    .entry(name)
                    .and_modify(|existing| {
                        if let Some(prev) = *existing
                            && (prev.shape != hint.shape || prev.slot != hint.slot)
                        {
                            *existing = None;
                        }
                    })
                    .or_insert(Some(hint));
            }
        }
        let resolved_props: crate::fxhash::FxHashMap<String, crate::jit_ssa::MonoPropHint> =
            mono_props
                .into_iter()
                .filter_map(|(k, v)| v.map(|h| (k, h)))
                .collect();

        // Snapshot global `FuncDecl` slots so `GuardGlobalCallee` can safely
        // guard speculative inlining & direct self-recursion against global mutation
        // and global lexical (`let`/`const`) shadowing.
        let global_obj = self.heap.get_object(self.global_obj);
        let global_shape = global_obj.shape;
        let mut callees_by_name = crate::fxhash::FxHashMap::default();
        let mut callees_by_id = crate::fxhash::FxHashMap::default();
        let mut global_var_slots = crate::fxhash::FxHashMap::default();
        let mut global_lex_slots = crate::fxhash::FxHashMap::default();
        let mut hot_closure_pairs: Vec<(u32, crate::jit_ssa::CalleeTarget)> = Vec::new();
        let mut targets = Vec::new();

        // Snapshot main-realm top-level global lexical (`let`/`const`) cells.
        if self.vm_active_lex.is_none() {
            for (&sym, &slot_idx) in &self.global_lex_idx {
                if let Some(cell) = self.global_lex_cells.get(slot_idx as usize)
                    && cell.flags != crate::gc::GLOBAL_LEX_UNDECLARED
                    && !cell.val.is_empty()
                {
                    let (arr_elem_kind, ta_kind) = if let Some(r) = cell.val.as_object_ref() {
                        match &self.heap.get_object(r).kind {
                            ObjectKind::Array(a) => (Some(a.elem_kind()), None),
                            ObjectKind::TypedArray(ta) => (None, Some(ta.kind)),
                            _ => (None, None),
                        }
                    } else {
                        (None, None)
                    };
                    let name = self.interner.get(sym).into_owned();
                    global_lex_slots.insert(
                        name,
                        crate::jit_ssa::build::GlobalLexHint {
                            slot: slot_idx,
                            is_const: cell.flags == crate::gc::GLOBAL_LEX_CONST,
                            arr_elem_kind,
                            ta_kind,
                        },
                    );
                }
            }
        }

        // Snapshot non-shadowed global `FuncDecl` / data slots from `script.funcs`
        // (including functions like `mk` whose AST was not retained for SSA).
        for meta in &script.funcs {
            let fname = self.interner.get(meta.name_sym).into_owned();
            if fname.is_empty()
                || global_var_slots.contains_key(&fname)
                || self.get_global_lex_entry(meta.name_sym).is_some()
            {
                continue;
            }
            let gp = if let Some(dict) = global_obj.dict.as_deref() {
                dict.lookup(meta.name_sym)
            } else {
                self.shapes.lookup(global_shape, meta.name_sym)
            };
            if let Some(gp) = gp
                && !gp.attrs.is_accessor()
                && gp.slot <= u16::MAX as u32
            {
                global_var_slots
                    .insert(fname, (self.global_obj.0, self.proto_epoch, gp.slot as u16));
            }
        }

        // Also scan other live scripts (e.g. delazified sibling helpers like
        // `rotlMix` or `fmix32`) for global functions so cross-script
        // speculative inlining works seamlessly on >32 KiB lazy-parsed bundles.
        for (other_sid, other_opt) in self.scripts.iter().enumerate() {
            let other_sid = other_sid as u32;
            if other_sid == script_id {
                continue;
            }
            let Some(other) = other_opt.as_ref() else {
                continue;
            };
            for (ofidx, ometa) in other.funcs.iter().enumerate() {
                if (!other.is_delazified && ofidx == 0)
                    || ometa.lazy_idx != u32::MAX
                    || ometa.is_generator
                    || ometa.is_async
                {
                    continue;
                }
                let Some(oast) = other.feedback.func_asts.get(ofidx).and_then(|a| a.clone()) else {
                    continue;
                };
                let ofname = self.interner.get(ometa.name_sym).into_owned();
                if ofname.is_empty()
                    || callees_by_name.contains_key(&ofname)
                    || self.get_global_lex_entry(ometa.name_sym).is_some()
                {
                    continue;
                }
                let ogp = if let Some(dict) = global_obj.dict.as_deref() {
                    dict.lookup(ometa.name_sym)
                } else {
                    self.shapes.lookup(global_shape, ometa.name_sym)
                };
                if let Some(gp) = ogp
                    && !gp.attrs.is_accessor()
                    && let Some(val) = global_obj.slots.get(gp.slot as usize)
                    && let Some(fref) = val.as_object_ref()
                    && matches!(
                        self.heap.get_object(fref).kind,
                        ObjectKind::Function(JsFunction::Compiled(cf))
                            if cf.script_id == other_sid && cf.table_slot == ometa.table_slot
                    )
                {
                    let target = crate::jit_ssa::CalleeTarget {
                        script_id: other_sid,
                        func_idx: ofidx as u32,
                        table_slot: ometa.table_slot,
                        ast: oast,
                        immutable_binding: false,
                        global_slot: Some((self.global_obj.0, self.proto_epoch, gp.slot as u16)),
                        outer_envs: other
                            .feedback
                            .func_outer_envs
                            .get(ofidx)
                            .cloned()
                            .unwrap_or_default(),
                    };
                    callees_by_name.insert(ofname.clone(), target.clone());
                    global_var_slots.entry(ofname).or_insert((
                        self.global_obj.0,
                        self.proto_epoch,
                        gp.slot as u16,
                    ));
                    callees_by_id.insert((other_sid, ofidx as u32), target);
                }
            }
        }

        for (fidx, meta) in script.funcs.iter().enumerate() {
            // Skip script entry wrapper (index 0 on non-delazified scripts) and
            // lazy/async/generator functions; delazified child scripts store
            // their user function at index 0.
            if (!script.is_delazified && fidx == 0)
                || meta.lazy_idx != u32::MAX
                || meta.is_generator
                || meta.is_async
            {
                continue;
            }
            let Some(ast) = script.feedback.func_asts.get(fidx).and_then(|a| a.clone()) else {
                continue;
            };
            let fname = self.interner.get(meta.name_sym).into_owned();
            let gp_opt = if !fname.is_empty() && self.get_global_lex_entry(meta.name_sym).is_none()
            {
                if let Some(dict) = global_obj.dict.as_deref() {
                    dict.lookup(meta.name_sym)
                } else {
                    self.shapes.lookup(global_shape, meta.name_sym)
                }
            } else {
                None
            };
            let global_slot = if let Some(gp) = gp_opt
                && !gp.attrs.is_accessor()
                && let Some(val) = global_obj.slots.get(gp.slot as usize)
                && let Some(fref) = val.as_object_ref()
                && matches!(
                    self.heap.get_object(fref).kind,
                    ObjectKind::Function(JsFunction::Compiled(cf))
                        if cf.script_id == script_id && cf.table_slot == meta.table_slot
                ) {
                Some((self.global_obj.0, self.proto_epoch, gp.slot as u16))
            } else {
                None
            };
            // A non-global nested `FuncDecl` proven immutable in its enclosing
            // scope by Tier-1's `pre_reserve_fast_nested_function` analysis may
            // use unguarded direct self-recursion ONLY (never cross-fn inlining).
            let self_immutable =
                !fname.is_empty() && global_slot.is_none() && meta.is_immutable_self_fn;
            let outer_envs = script
                .feedback
                .func_outer_envs
                .get(fidx)
                .cloned()
                .unwrap_or_default();
            let target = crate::jit_ssa::CalleeTarget {
                script_id,
                func_idx: fidx as u32,
                table_slot: meta.table_slot,
                ast: ast.clone(),
                immutable_binding: self_immutable,
                global_slot,
                outer_envs: outer_envs.clone(),
            };
            if !fname.is_empty() && global_slot.is_some() {
                callees_by_name.insert(fname.clone(), target.clone());
            }
            callees_by_id.insert((script_id, fidx as u32), target.clone());

            let fb = script
                .feedback
                .funcs
                .get(fidx)
                .cloned()
                .unwrap_or_else(|| crate::feedback::FunctionFeedback::new(meta.arity as usize));
            if !outer_envs.is_empty() || fname.is_empty() {
                hot_closure_pairs.push((fb.call_count, target));
            }
            if fb.deopt_count >= 4 {
                continue;
            }
            targets.push(SsaTier2Target {
                func_idx: fidx as u32,
                table_slot: meta.table_slot,
                fast_table_slot: (meta.fast_table_slot != u32::MAX).then_some(meta.fast_table_slot),
                fast_arity: meta.fast_arity,
                is_strict: meta.is_strict,
                ast,
                feedback: fb,
                outer_envs,
            });
        }

        hot_closure_pairs.sort_by_key(|a| std::cmp::Reverse(a.0));
        let hot_closures = hot_closure_pairs.into_iter().map(|(_, t)| t).collect();

        SsaTier2Job {
            script_id,
            mono_props: resolved_props,
            poly_props,
            shapes,
            callees_by_name,
            callees_by_id,
            global_var_slots,
            global_lex_slots,
            hot_closures,
            used_compile_ids: self.ssa_tier2_metas.keys().copied().collect(),
            targets,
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
        if !self.pending_tier2_scripts.is_empty() {
            self.poll_pending_tier2();
        }
        if self.unoptimized_scripts != 0 && script_id >= self.reserved_aot_scripts {
            self.record_compiled_entry_feedback_rooted(
                script_id, table_slot, this_slot, args_base, argc,
            );
            self.maybe_tier_up_script(script_id, false, 1);
        }
        let saved_sp = self.shadow.sp();
        let ret_slot = self.root_push(JsValue::UNDEFINED)?;
        if let Some(env_gcref) = env
            && self.try_root_push(JsValue::from_env(env_gcref)).is_none()
        {
            self.shadow.pop_to(saved_sp);
            self.throw_range_error("Maximum call stack size exceeded");
            return Err(JsThrow);
        }
        let env_ref = env.map_or(u32::MAX, |r| r.0);
        self.push_active_script(script_id);
        let rt_ptr = (self as *mut Runtime) as usize;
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
        self.pop_active_script();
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
    pub(crate) fn bind_sloppy_this(&mut self, this_arg: JsValue) -> JsValue {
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
        let this_slot = self.root_push(eff_this)?;
        let Ok(arg0_slot) = self.root_push(JsValue::UNDEFINED) else {
            self.shadow.pop_to(saved_sp);
            return Err(JsThrow);
        };
        let Ok(arg1_slot) = self.root_push(JsValue::UNDEFINED) else {
            self.shadow.pop_to(saved_sp);
            return Err(JsThrow);
        };
        let Ok(_arg2_slot) = self.root_push(arr_val) else {
            self.shadow.pop_to(saved_sp);
            return Err(JsThrow);
        };
        let Ok(ret_slot) = self.root_push(JsValue::UNDEFINED) else {
            self.shadow.pop_to(saved_sp);
            return Err(JsThrow);
        };
        if self.root_push(cb).is_err() {
            self.shadow.pop_to(saved_sp);
            return Err(JsThrow);
        }
        if let Some(env_ref) = cf.env()
            && self.try_root_push(JsValue::from_env(env_ref)).is_none()
        {
            self.shadow.pop_to(saved_sp);
            self.throw_range_error("Maximum call stack size exceeded");
            return Err(JsThrow);
        }

        let pushed_nt = !cf.is_arrow();
        if pushed_nt {
            self.new_target_stack.push(JsValue::UNDEFINED);
        }
        self.push_active_script(cf.script_id);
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
            if self.unoptimized_scripts != 0 && script_id >= self.reserved_aot_scripts {
                self.maybe_tier_up_script(script_id, false, 1);
            }
            if self.fast_call_disabled == 0
                && self.is_script_fast_ok(script_id)
                && fast_table_slot != u32::MAX
                && fast_arity <= 3
            {
                if item.as_gc_root().is_some() {
                    self.shadow.set(arg0_slot, item);
                }
                let rt_ptr = (self as *mut Runtime) as usize;
                // SAFETY: `fast_table_slot` is a live compiled fast-ABI slot with
                // arity `fast_arity`, and `rt_ptr` points to this live `Runtime`.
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
            self.shadow.set(arg0_slot, item);
            self.shadow.set(arg1_slot, JsValue::from_i64(i as i64));
            self.shadow.set(ret_slot, JsValue::UNDEFINED);
            let rt_ptr = (self as *mut Runtime) as usize;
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
        self.pop_active_script();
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
        if self.unoptimized_scripts != 0 && script_id >= self.reserved_aot_scripts {
            self.record_compiled_entry_feedback_rooted(
                script_id, table_slot, this_slot, args_base, argc,
            );
            if pushed_script {
                let is_cross_entry = self.active_scripts.last().is_some_and(|&caller_sid| {
                    caller_sid >= self.reserved_aot_scripts && !self.is_script_active(script_id)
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
            let Some(s) = self.try_root_push(boxed_this) else {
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
            let Some(s) = self.try_root_push(JsValue::UNDEFINED) else {
                self.shadow.pop_to(saved_sp);
                self.throw_range_error("Maximum call stack size exceeded");
                return 1;
            };
            if let Some(env_gcref) = env
                && self.try_root_push(JsValue::from_env(env_gcref)).is_none()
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
            self.push_active_script(script_id);
        }
        self.call_depth += 1;
        let env_ref = env.map_or(u32::MAX, |r| r.0);
        let rt_ptr = (self as *mut Runtime) as usize;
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
            self.pop_active_script();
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
        if !self.pending_tier2_scripts.is_empty() {
            self.poll_pending_tier2();
        }
        if self.unoptimized_scripts != 0 && script_id >= self.reserved_aot_scripts {
            self.record_compiled_entry_feedback(script_id, table_slot, this_arg, args);
            self.maybe_tier_up_script(script_id, false, 1);
        }
        let saved_sp = self.shadow.sp();
        // Reserve [ret_slot, this_slot, args[0..argc]] on the shadow stack.
        let ret_slot = self.root_push(JsValue::UNDEFINED)?;
        let Ok(this_slot) = self.root_push(this_arg) else {
            self.shadow.pop_to(saved_sp);
            return Err(JsThrow);
        };
        let args_base = self.shadow.sp();
        for &a in args {
            if self.root_push(a).is_err() {
                self.shadow.pop_to(saved_sp);
                return Err(JsThrow);
            }
        }
        // Root the closure environment on the shadow stack as well if present.
        if let Some(env_gcref) = env
            && self.try_root_push(JsValue::from_env(env_gcref)).is_none()
        {
            self.shadow.pop_to(saved_sp);
            self.throw_range_error("Maximum call stack size exceeded");
            return Err(JsThrow);
        }
        let env_ref = env.map_or(u32::MAX, |r| r.0);
        self.push_active_script(script_id);
        let rt_ptr = (self as *mut Runtime) as usize;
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
        self.pop_active_script();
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

    pub(super) fn complete_generator(g: &mut GeneratorData) {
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
                self.gc_collect_with_extra(&[], &[GcRoot::Object(proto_ref)], true);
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

    /// Samples parameter types and receiver shape for a Tier-1 compiled function
    /// during its warmup profiling window (`call_count <= PROFILE_CALL_LIMIT`).
    fn record_compiled_entry_feedback(
        &mut self,
        script_id: u32,
        table_slot: u32,
        this_arg: JsValue,
        args: &[JsValue],
    ) {
        let Some((func_idx, param_count)) = self
            .scripts
            .get(script_id as usize)
            .and_then(|s| s.as_ref())
            .and_then(|s| {
                let fidx = s.funcs.iter().position(|f| f.table_slot == table_slot)?;
                let fb = s.feedback.funcs.get(fidx)?;
                (fb.call_count < crate::feedback::PROFILE_CALL_LIMIT)
                    .then_some((fidx, fb.param_types.len()))
            })
        else {
            return;
        };
        let this_shape = this_arg
            .as_object_ref()
            .map(|r| self.heap.get_object(r).shape);
        let mut types = [crate::feedback::TypeFeedback::NONE; 8];
        let mut ta_kinds = [None; 8];
        let mut arr_kinds = [None; 8];
        let n = param_count.min(8);
        for i in 0..n {
            let v = args.get(i).copied().unwrap_or(JsValue::UNDEFINED);
            types[i] = crate::feedback::TypeFeedback::classify(self, v);
            if let Some(oref) = v.as_object_ref() {
                match &self.heap.get_object(oref).kind {
                    ObjectKind::TypedArray(ta) => ta_kinds[i] = Some(ta.kind),
                    ObjectKind::Array(arr) => arr_kinds[i] = Some(arr.elem_kind()),
                    _ => {}
                }
            }
        }
        if let Some(Some(script)) = self.scripts.get_mut(script_id as usize)
            && let Some(fb) = script.feedback.funcs.get_mut(func_idx)
        {
            fb.call_count = fb.call_count.saturating_add(1);
            if let Some(sid) = this_shape {
                match fb.this_shape {
                    None => fb.this_shape = Some(sid),
                    Some(prev) if prev == sid => {}
                    Some(_) => fb.this_shape = Some(crate::value::ShapeId(u32::MAX)),
                }
            }
            if fb.param_arr_elem_kinds.len() < n {
                fb.param_arr_elem_kinds.resize(n, None);
            }
            for i in 0..n {
                fb.param_types[i].merge(types[i]);
                if let Some(k) = ta_kinds[i] {
                    if fb.param_ta_kinds[i].is_none() {
                        fb.param_ta_kinds[i] = Some(k);
                    } else if fb.param_ta_kinds[i] != Some(k) {
                        fb.param_types[i].merge(crate::feedback::TypeFeedback::OBJECT);
                    }
                }
                if let Some(ek) = arr_kinds[i] {
                    if fb.param_arr_elem_kinds[i].is_none() {
                        fb.param_arr_elem_kinds[i] = Some(ek);
                    } else if fb.param_arr_elem_kinds[i] != Some(ek) {
                        fb.param_types[i].merge(crate::feedback::TypeFeedback::OBJECT);
                    }
                }
            }
        }
    }

    /// Rooted-stack variant of [`Self::record_compiled_entry_feedback`].
    fn record_compiled_entry_feedback_rooted(
        &mut self,
        script_id: u32,
        table_slot: u32,
        this_slot: u32,
        args_base: u32,
        argc: u32,
    ) {
        let should_sample = self
            .scripts
            .get(script_id as usize)
            .and_then(|s| s.as_ref())
            .is_some_and(|s| {
                s.funcs
                    .iter()
                    .position(|f| f.table_slot == table_slot)
                    .and_then(|fidx| s.feedback.funcs.get(fidx))
                    .is_some_and(|fb| fb.call_count < crate::feedback::PROFILE_CALL_LIMIT)
            });
        if !should_sample {
            return;
        }
        let this_arg = self.shadow.get(this_slot as usize);
        let n = (argc as usize).min(8);
        let mut stack_args = [JsValue::UNDEFINED; 8];
        for (i, dst) in stack_args[..n].iter_mut().enumerate() {
            *dst = self.shadow.get(args_base as usize + i);
        }
        self.record_compiled_entry_feedback(script_id, table_slot, this_arg, &stack_args[..n]);
    }

    /// Cooperative periodic check invoked from Tier-0 and compiled JS loop
    /// back-edges to enforce `--fuel` budgets and `worker.terminate()`
    /// cancellation on CPU-bound loops.
    pub fn check_loop_interrupt(&mut self, ticks: u64) -> JsResult<()> {
        if self.exiting {
            return Err(JsThrow);
        }
        if let Some(flag) = &self.external_cancel
            && flag.load(std::sync::atomic::Ordering::Relaxed)
        {
            self.request_exit();
            let proto = self.intrinsics.error_proto;
            self.throw_error(proto, "Error", "Worker terminated");
            return Err(JsThrow);
        }
        if self.fuel_remaining != u64::MAX {
            self.fuel_remaining = self.fuel_remaining.saturating_sub(ticks);
            if self.fuel_remaining == 0 {
                self.request_exit();
                let proto = self.intrinsics.error_proto;
                self.throw_error(proto, "Error", "OutOfFuel");
                return Err(JsThrow);
            }
        }
        Ok(())
    }
}

/// Periodic loop back-edge interrupt helper called every 4096 iterations from
/// compiled JS loops (`RtFn::LoopCheck`). Also feeds loop hotness into
/// background Tier-2 promotion so hot single-call and delazified loop functions
/// promote promptly without penalizing cold startup scripts.
#[unsafe(no_mangle)]
pub extern "C" fn js_rt_loop_check(rt_ptr: usize) -> i32 {
    // SAFETY: `rt_ptr` is the valid address of the dormant `Runtime` passed by
    // `invoke_compiled` into compiled JS code.
    let rt = unsafe { &mut *(rt_ptr as *mut Runtime) };
    // Inhibit GC while inside loop polling so hoisted `LoadTaPtr`/`LoadArrPtr`
    // raw pointers in Tier-2 JS-SSA registers can never be freed mid-loop.
    {
        let mut guard = crate::runtime::GcInhibitGuard::new(rt);
        if !guard.pending_tier2_scripts.is_empty() {
            guard.poll_pending_tier2();
        }
        if guard.unoptimized_scripts != 0
            && let Some(&sid) = guard.active_scripts.last()
            && sid >= guard.reserved_aot_scripts
        {
            guard.maybe_tier_up_script(sid, false, 65_536);
        }
    }
    i32::from(rt.check_loop_interrupt(4096).is_err())
}

struct SsaTier2Target {
    func_idx: u32,
    table_slot: u32,
    fast_table_slot: Option<u32>,
    fast_arity: u8,
    is_strict: bool,
    ast: std::sync::Arc<crate::ast::FuncNode>,
    feedback: crate::feedback::FunctionFeedback,
    outer_envs: Vec<crate::feedback::EnvBindingInfo>,
}

#[derive(Default)]
struct SsaTier2Job {
    script_id: u32,
    mono_props: crate::fxhash::FxHashMap<String, crate::jit_ssa::MonoPropHint>,
    poly_props: crate::fxhash::FxHashMap<String, Vec<crate::jit_ssa::agg::PolyPropKind>>,
    shapes: crate::jit_ssa::LiteralShapeCatalog,
    callees_by_name: crate::fxhash::FxHashMap<String, crate::jit_ssa::CalleeTarget>,
    callees_by_id: crate::fxhash::FxHashMap<(u32, u32), crate::jit_ssa::CalleeTarget>,
    global_var_slots: crate::fxhash::FxHashMap<String, (u32, u32, u16)>,
    global_lex_slots: crate::fxhash::FxHashMap<String, crate::jit_ssa::build::GlobalLexHint>,
    hot_closures: Vec<crate::jit_ssa::CalleeTarget>,
    used_compile_ids: Vec<u64>,
    targets: Vec<SsaTier2Target>,
}

impl SsaTier2Job {
    fn compile_all(
        self,
        cache: Option<&dyn shoken::CodeCache>,
    ) -> Vec<crate::runtime::SsaCompiledEntry> {
        let mut out = Vec::new();
        let mut batch_ids: Vec<u64> = self.used_compile_ids;
        for t in &self.targets {
            let ctx = crate::jit_ssa::BuildContext {
                script_id: self.script_id,
                func_idx: t.func_idx,
                feedback: &t.feedback,
                callees_by_name: &self.callees_by_name,
                callees_by_id: &self.callees_by_id,
                mono_props: &self.mono_props,
                poly_props: &self.poly_props,
                shapes: &self.shapes,
                global_var_slots: &self.global_var_slots,
                global_lex_slots: &self.global_lex_slots,
                hot_closures: &self.hot_closures,
                outer_envs: &t.outer_envs,
            };
            let Some(mut ssa) = crate::jit_ssa::build_ssa_func(&t.ast, &ctx) else {
                continue;
            };
            if !crate::jit_ssa::optimize_ssa_func(&mut ssa) {
                continue;
            }
            let (compile_id, compiled) = if let Some(c) = cache
                && crate::jit_ssa::is_ssa_func_pic_cacheable(&ssa)
            {
                let (key, det_id) = crate::jit_ssa::ssa_cache_key_and_compile_id(&ssa, c);
                if !batch_ids.contains(&det_id) {
                    batch_ids.push(det_id);
                    let Ok((compiled, _hit)) =
                        crate::jit_ssa::lower_ssa_func_cached(&ssa, det_id, &key, c)
                    else {
                        continue;
                    };
                    (det_id, compiled)
                } else {
                    let id = crate::jit_ssa::next_ssa_compile_id();
                    let Ok(compiled) = crate::jit_ssa::lower_ssa_func(&ssa, id) else {
                        continue;
                    };
                    (id, compiled)
                }
            } else {
                let id = crate::jit_ssa::next_ssa_compile_id();
                let Ok(compiled) = crate::jit_ssa::lower_ssa_func(&ssa, id) else {
                    continue;
                };
                (id, compiled)
            };
            out.push(crate::runtime::SsaCompiledEntry {
                compile_id,
                func_idx: t.func_idx,
                table_slot: t.table_slot,
                fast_table_slot: t.fast_table_slot,
                fast_arity: t.fast_arity,
                is_strict: t.is_strict,
                respec_ast: (t.feedback.deopt_count == 0).then(|| t.ast.clone()),
                ssa_func: std::sync::Arc::new(ssa),
                compiled,
            });
        }
        out
    }
}
