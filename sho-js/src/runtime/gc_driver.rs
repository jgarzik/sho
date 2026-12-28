//! Runtime-level generational GC root enumeration and post-sweep cleanup
//! (`gc_collect`, `gc_collect_minor`, `gc_collect_with_extra`).

use crate::ext::HostTracer;
use crate::fxhash::FxHashSet as HashSet;
use crate::gc::WeakKey;
use crate::value::{GcRef, GcRoot, JsValue};

use super::{Microtask, Runtime};

impl Runtime {
    /// Runs a full major mark-sweep garbage collection from all precise roots
    /// (shadow stack, realm intrinsics, global object, global lexical bindings,
    /// live scripts' constant string pools, and pending exception), returning
    /// freed object count.
    pub fn gc_collect(&mut self) -> usize {
        self.gc_collect_with_extra(&[], &[], true)
    }

    /// Runs a generational minor nursery collection from all precise roots and
    /// remembered old->young edges, returning freed young slot count.
    pub fn gc_collect_minor(&mut self) -> usize {
        self.gc_collect_with_extra(&[], &[], false)
    }

    pub(super) fn gc_collect_with_extra(
        &mut self,
        extra_vals: &[JsValue],
        extra_refs: &[GcRoot],
        is_major: bool,
    ) -> usize {
        let mut roots = std::mem::take(&mut self.gc_roots_scratch);
        roots.clear();
        if is_major || !self.heap.is_object_old(self.global_obj) {
            roots.push(GcRoot::Object(self.global_obj));
            self.intrinsics.trace_roots(&mut roots);
        }
        if let Some(r) = self.pending_exception.as_gc_root() {
            roots.push(r);
        }
        self.shadow.for_each_active(|v| {
            if let Some(r) = v.as_gc_root() {
                roots.push(r);
            }
        });
        crate::jit_ssa::trace_ssa_stack_maps(self, &mut roots);
        for &v in &self.vm_stack {
            if let Some(r) = v.as_gc_root() {
                roots.push(r);
            }
        }
        for m in &self.vm_active_modules {
            roots.extend(m.const_strings.iter().copied().map(GcRoot::String));
        }
        if is_major {
            self.eval_cache.clear();
        } else {
            for entry in self.eval_cache.iter().flatten() {
                roots.extend(
                    entry
                        .module
                        .const_strings
                        .iter()
                        .copied()
                        .map(GcRoot::String),
                );
                for &v in &entry.module.const_vals {
                    if let Some(r) = v.as_gc_root() {
                        roots.push(r);
                    }
                }
            }
        }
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
            for lf in &script.lazy_funcs {
                if let Some(bm) = &lf.bytecode {
                    roots.extend(bm.const_strings.iter().copied().map(GcRoot::String));
                }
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
            if let Some(p) = rec.eval_promise {
                roots.push(GcRoot::Object(p));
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
        if self.fast_math_imul_fn != crate::gc::FAST_BUILTIN_INVALID {
            roots.push(GcRoot::Object(GcRef(self.fast_math_imul_fn)));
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
        self.collect_async_roots(&mut roots);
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
        for &v in extra_vals {
            if let Some(r) = v.as_gc_root() {
                roots.push(r);
            }
        }
        roots.extend_from_slice(extra_refs);
        if let Some(host) = self.host_state.as_deref() {
            let mut tracer = HostTracer::new(&mut roots);
            host.trace_roots(&mut tracer);
        }
        if let Some(on_gc_trace) = self.host_hooks.on_gc_trace {
            let mut tracer = HostTracer::new(&mut roots);
            on_gc_trace(&mut tracer);
        }
        let freed = if is_major {
            self.heap.collect(&roots, &self.host_classes)
        } else {
            self.heap.collect_minor(&roots, &self.host_classes)
        };
        roots.clear();
        self.gc_roots_scratch = roots;
        if self.heap.last_freed_any_proto {
            self.bump_proto_epoch();
        }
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
        if let Some(host) = self.host_state.as_deref_mut() {
            let heap = &self.heap;
            host.sweep_weak_refs(&|r| heap.is_object_live(r));
        }
        if is_major {
            self.unload_dead_scripts();
        }
        freed
    }
}
