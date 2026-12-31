//! Generic host extension interface for embedding `wasm/js` as an `rlib`.
//!
//! Keeps `wasm/js` strictly agnostic of host domains (CLI runtimes, Node.js
//! builtins, or future `shomado` modules) while giving embedders first-class
//! opaque host objects, host functions/constructors, dynamic indexed and named
//! property hooks, cross-graph GC tracing and finalization, and microtask /
//! script checkpoints.

use std::any::Any;

use crate::runtime::Runtime;
use crate::value::{GcRef, GcRoot, JsResult, JsValue, SymId};

pub use crate::gc::AsyncContextSnapshot;

/// Registered host object class identifier returned by [`Runtime::register_host_class`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct HostClassId(pub u32);

/// Registered host function identifier returned by [`Runtime::register_host_fn`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct HostFnId(pub u32);

/// Opaque payload stored inside [`crate::gc::ObjectKind::HostObject`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct HostObjectData {
    pub class_id: HostClassId,
    pub payload: u64,
}

/// Callback signature for registered host functions and constructors.
///
/// Receives `(rt, this_arg, args, is_construct)`.
pub type HostFnCallback = fn(&mut Runtime, JsValue, &[JsValue], bool) -> JsResult<JsValue>;

/// Return value of dynamic host property hooks (`get`, `set`, `has`, `delete`).
///
/// Returning [`HostPropResult::NotHandled`] falls through to ordinary JS own
/// properties and prototype chain lookup so host objects support expandos and
/// inherited methods seamlessly.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum HostPropResult<T> {
    Handled(T),
    NotHandled,
}

/// Tracing sink passed to [`HostClassOps::trace`] and [`HostRuntimeHooks::on_gc_trace`]
/// during the mark phase of garbage collection.
pub struct HostTracer<'a> {
    out: &'a mut Vec<GcRoot>,
}

impl<'a> HostTracer<'a> {
    #[inline]
    pub(crate) fn new(out: &'a mut Vec<GcRoot>) -> Self {
        Self { out }
    }

    /// Marks an object heap [`GcRef`] as reachable from an external host graph.
    #[inline]
    pub fn mark_ref(&mut self, r: GcRef) {
        self.out.push(GcRoot::Object(r));
    }

    /// Marks any GC-managed reference carried inside `val`.
    #[inline]
    pub fn mark_value(&mut self, v: JsValue) {
        if let Some(r) = v.as_gc_root() {
            self.out.push(r);
        }
    }
}

/// Property get hook: `(rt, obj_ref, payload, key, receiver)`.
pub type HostGetHook =
    fn(&mut Runtime, GcRef, u64, SymId, JsValue) -> JsResult<HostPropResult<JsValue>>;

/// Property set hook: `(rt, obj_ref, payload, key, value, receiver, strict)`.
/// Returning `Handled(true)` succeeds; `Handled(false)` rejects (throwing
/// `TypeError` in strict mode).
pub type HostSetHook =
    fn(&mut Runtime, GcRef, u64, SymId, JsValue, JsValue, bool) -> JsResult<HostPropResult<bool>>;

/// Property existence (`key in obj` / `[[HasProperty]]`) hook: `(rt, obj_ref, payload, key)`.
pub type HostHasHook = fn(&mut Runtime, GcRef, u64, SymId) -> JsResult<HostPropResult<bool>>;

/// Property deletion (`delete obj[key]`) hook: `(rt, obj_ref, payload, key, strict)`.
pub type HostDeleteHook =
    fn(&mut Runtime, GcRef, u64, SymId, bool) -> JsResult<HostPropResult<bool>>;

/// Property descriptor returned by [`HostClassOps::get_own_property`].
#[derive(Clone, Copy, Debug)]
pub struct HostPropDescriptor {
    pub value: JsValue,
    pub writable: bool,
    pub enumerable: bool,
    pub configurable: bool,
}

/// Dynamic own property descriptor (`[[GetOwnProperty]]`) hook:
/// `(rt, obj_ref, payload, key)`. Returning `Handled(Some(desc))` synthesizes
/// a JS property descriptor object with exact attributes without invoking `get`.
pub type HostGetOwnPropertyHook =
    fn(&mut Runtime, GcRef, u64, SymId) -> JsResult<HostPropResult<Option<HostPropDescriptor>>>;

/// Dynamic enumerable own property keys hook: `(rt, obj_ref, payload)`.
pub type HostOwnKeysHook = fn(&mut Runtime, GcRef, u64) -> JsResult<Vec<SymId>>;

/// Per-object GC mark hook invoked when a live `HostObject` is visited during marking.
pub type HostTraceHook = fn(GcRef, u64, &mut HostTracer<'_>);

/// Per-object GC finalizer invoked after sweeping an unreachable `HostObject`.
pub type HostFinalizeHook = fn(HostClassId, u64);

/// Per-class hook table registered via [`Runtime::register_host_class`].
#[derive(Clone, Copy, Default)]
pub struct HostClassOps {
    pub get: Option<HostGetHook>,
    pub set: Option<HostSetHook>,
    pub has: Option<HostHasHook>,
    pub delete: Option<HostDeleteHook>,
    pub get_own_property: Option<HostGetOwnPropertyHook>,
    pub own_keys: Option<HostOwnKeysHook>,
    pub trace: Option<HostTraceHook>,
    pub finalize: Option<HostFinalizeHook>,
}

/// Host ES module specifier resolver hook: `(rt, referrer, specifier) -> resolved`.
pub type HostResolveModuleHook = fn(&mut Runtime, Option<&str>, &str) -> String;

/// Host resolver capable of throwing a JS exception during linking.
pub type TryResolveModuleHook = fn(&mut Runtime, Option<&str>, &str) -> JsResult<String>;

/// Host script-entry interceptor hook: `(rt, source) -> Ok(Some(val)) | Ok(None)`.
pub type HostRunScriptEntryHook = fn(&mut Runtime, &str) -> JsResult<Option<JsValue>>;

/// Host hook implementing `import.meta.resolve(specifier, parentUrl)`.
pub type HostImportMetaResolveHook = fn(&mut Runtime, &str, &str) -> JsResult<String>;

/// Host hook transforming raw ES module source before parsing (e.g. TypeScript stripping).
pub type HostTransformModuleSourceHook = fn(&mut Runtime, &str, &str) -> JsResult<String>;

/// Read-only host hook that returns raw ES module source text without executing
/// CommonJS or side-effecting loaders (used for pre-evaluation top-level `await` checks).
pub type HostReadEsmSourceHook = fn(&mut Runtime, &str) -> Option<String>;

/// Runtime-wide external GC, event-loop, and module-loader hooks installed via
/// [`Runtime::set_host_hooks`].
///
/// Keeping host embedder callbacks behind this hook table keeps core ECMAScript
/// modules (`runtime/`, `modules.rs`) decoupled from specific hosts like `node`.
#[derive(Clone, Copy, Default)]
pub struct HostRuntimeHooks {
    /// Called during GC root gathering to mark external roots held outside the JS heap.
    pub on_gc_trace: Option<fn(&mut HostTracer<'_>)>,
    /// Called after GC sweep and per-object host finalizers complete.
    pub on_gc_sweep_done: Option<fn()>,
    /// Called at microtask / script checkpoints (end of `drain_microtasks` and `run_checkpoint`).
    pub on_checkpoint: Option<fn(&mut Runtime) -> JsResult<()>>,
    /// Drives a host-managed event loop (replacing the default timer-only loop).
    pub on_drive_event_loop: Option<fn(&mut Runtime) -> JsResult<()>>,
    /// Drains host micro-phase queues (e.g. Node `process.nextTick`) between
    /// Promise microtasks. Returns `Ok(true)` if any host ticks were pending.
    pub on_drain_host_ticks: Option<fn(&mut Runtime) -> JsResult<bool>>,
    /// Invoked when a Promise is rejected with no rejection handler attached.
    pub on_unhandled_rejection: Option<fn(&mut Runtime, GcRef)>,
    /// Invoked when a previously unhandled rejected Promise receives a handler.
    pub on_rejection_handled: Option<fn(&mut Runtime, GcRef)>,
    /// Invoked when an uncaught exception escapes a microtask/tick callback.
    pub on_uncaught_error: Option<fn(&mut Runtime, JsValue)>,
    /// Resolves an ES module specifier via host rules (e.g. Node ESM resolution).
    pub on_resolve_module: Option<HostResolveModuleHook>,
    /// Takes precedence over the infallible resolver when installed.
    pub try_resolve_module: Option<TryResolveModuleHook>,
    /// Loads a host-backed ES/CJS/JSON/WASM module record into `rt`.
    pub on_load_module: Option<fn(&mut Runtime, &str) -> JsResult<bool>>,
    /// Exposes `file://` URLs plus `filename`/`dirname` on `import.meta` for
    /// absolute host module paths.
    pub import_meta_file_urls: bool,
    /// Implements `import.meta.resolve(specifier, parentUrl)` returning a
    /// resolved URL or `node:` specifier string.
    pub on_import_meta_resolve: Option<HostImportMetaResolveHook>,
    /// Preprocesses raw script/module source before parsing or registration
    /// (e.g. stripping Unix `#!` shebang lines in Node mode).
    pub on_preprocess_source: Option<fn(&str) -> &str>,
    /// Optional module source transformer invoked before parsing an ES module
    /// (e.g. erasable TypeScript type-stripping for `.ts`/`.mts` in Node mode).
    pub on_transform_module_source: Option<HostTransformModuleSourceHook>,
    /// Read-only ES module source reader that skips CommonJS execution (used
    /// for side-effect-free top-level `await` detection in `require(esm)`).
    pub on_read_esm_source: Option<HostReadEsmSourceHook>,
    /// Optional host script-entry interceptor (e.g. Node CommonJS entry wrapper).
    /// Returning `Ok(Some(val))` reports the entry result; `Ok(None)` falls
    /// through to standard script evaluation.
    pub on_run_script_entry: Option<HostRunScriptEntryHook>,
}

/// Opaque per-runtime host embedder state attached via [`Runtime::set_host_state`].
///
/// Core ECMAScript subsystems (`runtime/`, `gc/`, `compiler/`, `modules.rs`)
/// interact with host state exclusively through this trait and
/// [`HostRuntimeHooks`], keeping them decoupled from specific hosts like `node`.
pub trait HostState: Any {
    fn as_any(&self) -> &dyn Any;
    fn as_any_mut(&mut self) -> &mut dyn Any;

    /// Marks all GC-managed JS values and objects retained by this host state.
    fn trace_roots(&self, tracer: &mut HostTracer<'_>);

    /// Prunes weak host-held object references after the GC mark phase completes.
    fn sweep_weak_refs(&mut self, _is_live: &dyn Fn(GcRef) -> bool) {}

    /// Returns the host-configured process exit code, if any.
    fn exit_code(&self) -> Option<i32> {
        None
    }
}

impl Runtime {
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

    /// Attaches opaque host embedder state to this runtime and clears the exiting flag.
    pub fn set_host_state(&mut self, state: Box<dyn HostState>) {
        self.host_state = Some(state);
        self.exiting = false;
    }

    /// Detaches any host embedder state and clears the exiting flag.
    pub fn clear_host_state(&mut self) {
        self.host_state = None;
        self.exiting = false;
    }

    /// Returns `true` if opaque host embedder state is attached.
    #[inline]
    pub fn has_host_state(&self) -> bool {
        self.host_state.is_some()
    }

    /// Returns an immutable reference to the attached host state downcast to `T`.
    #[inline]
    pub fn host_state<T: HostState>(&self) -> Option<&T> {
        self.host_state.as_deref()?.as_any().downcast_ref::<T>()
    }

    /// Returns a mutable reference to the attached host state downcast to `T`.
    #[inline]
    pub fn host_state_mut<T: HostState>(&mut self) -> Option<&mut T> {
        self.host_state
            .as_deref_mut()?
            .as_any_mut()
            .downcast_mut::<T>()
    }

    /// Marks the runtime as exiting so JS execution unwinds without running
    /// catch/finally blocks or further microtasks.
    #[inline]
    pub fn request_exit(&mut self) {
        self.exiting = true;
    }

    /// Returns the host-configured exit code, if any.
    #[inline]
    pub fn host_exit_code(&self) -> Option<i32> {
        self.host_state.as_deref().and_then(HostState::exit_code)
    }

    /// Reserves `0..count` script ID slots for build-time AOT precompiled host
    /// bundles so dynamically compiled user scripts never collide with them.
    pub fn reserve_aot_script_slots(&mut self, count: u32) {
        self.reserved_aot_scripts = self.reserved_aot_scripts.max(count);
        let base = self.reserved_aot_scripts as usize;
        if self.scripts.len() < base {
            self.scripts.resize(base, None);
        }
    }

    /// Preprocesses raw script/module source via the installed host hook, if any.
    #[inline]
    pub fn preprocess_source<'a>(&self, src: &'a str) -> &'a str {
        if let Some(preprocess) = self.host_hooks.on_preprocess_source {
            preprocess(src)
        } else {
            src
        }
    }
}

#[cfg(test)]
mod tests {
    use std::cell::RefCell;
    use std::collections::HashMap;

    use super::*;
    use crate::gc::PropertyAttrs;

    #[derive(Default)]
    struct TestHostState {
        /// External graph: payload -> (dynamic props, held JS callback/value)
        objects: HashMap<u64, (HashMap<String, i32>, Vec<JsValue>)>,
        /// External roots pinned outside the JS heap (e.g. active parser / open handle).
        external_roots: Vec<GcRef>,
        /// Finalized payloads recorded by `finalize`.
        finalized: Vec<u64>,
        sweep_done_count: usize,
        checkpoint_count: usize,
    }

    thread_local! {
        static HOST_STATE: RefCell<TestHostState> = RefCell::new(TestHostState::default());
    }

    fn hook_get(
        rt: &mut Runtime,
        _obj: GcRef,
        payload: u64,
        key: SymId,
        _receiver: JsValue,
    ) -> JsResult<HostPropResult<JsValue>> {
        let Some(k) = rt.interner.try_get(key) else {
            return Ok(HostPropResult::NotHandled);
        };
        if k == "0" {
            return Ok(HostPropResult::Handled(JsValue::from_number(
                (payload * 10) as f64,
            )));
        }
        let val = HOST_STATE.with(|s| {
            s.borrow()
                .objects
                .get(&payload)
                .and_then(|(props, _)| props.get(k).copied())
        });
        match val {
            Some(n) => Ok(HostPropResult::Handled(JsValue::from_number(f64::from(n)))),
            None => Ok(HostPropResult::NotHandled),
        }
    }

    fn hook_set(
        rt: &mut Runtime,
        _obj: GcRef,
        payload: u64,
        key: SymId,
        value: JsValue,
        _receiver: JsValue,
        _strict: bool,
    ) -> JsResult<HostPropResult<bool>> {
        let Some(k) = rt.interner.try_get(key).map(str::to_owned) else {
            return Ok(HostPropResult::NotHandled);
        };
        if k == "readonly_slot" {
            return Ok(HostPropResult::Handled(false));
        }
        if k.starts_with("dyn_") {
            let n = rt.to_number(value)? as i32;
            HOST_STATE.with(|s| {
                if let Some((props, _)) = s.borrow_mut().objects.get_mut(&payload) {
                    props.insert(k, n);
                }
            });
            return Ok(HostPropResult::Handled(true));
        }
        Ok(HostPropResult::NotHandled)
    }

    fn hook_has(
        rt: &mut Runtime,
        _obj: GcRef,
        payload: u64,
        key: SymId,
    ) -> JsResult<HostPropResult<bool>> {
        let Some(k) = rt.interner.try_get(key) else {
            return Ok(HostPropResult::NotHandled);
        };
        if k == "0" {
            return Ok(HostPropResult::Handled(true));
        }
        let present = HOST_STATE.with(|s| {
            s.borrow()
                .objects
                .get(&payload)
                .is_some_and(|(props, _)| props.contains_key(k))
        });
        if present {
            Ok(HostPropResult::Handled(true))
        } else {
            Ok(HostPropResult::NotHandled)
        }
    }

    fn hook_delete(
        rt: &mut Runtime,
        _obj: GcRef,
        payload: u64,
        key: SymId,
        _strict: bool,
    ) -> JsResult<HostPropResult<bool>> {
        let Some(k) = rt.interner.try_get(key) else {
            return Ok(HostPropResult::NotHandled);
        };
        if k == "0" {
            return Ok(HostPropResult::Handled(false));
        }
        let removed = HOST_STATE.with(|s| {
            s.borrow_mut()
                .objects
                .get_mut(&payload)
                .and_then(|(props, _)| props.remove(k))
                .is_some()
        });
        if removed {
            Ok(HostPropResult::Handled(true))
        } else {
            Ok(HostPropResult::NotHandled)
        }
    }

    fn hook_own_keys(rt: &mut Runtime, _obj: GcRef, payload: u64) -> JsResult<Vec<SymId>> {
        let mut names = vec!["0".to_owned()];
        HOST_STATE.with(|s| {
            if let Some((props, _)) = s.borrow().objects.get(&payload) {
                let mut ks: Vec<String> = props.keys().cloned().collect();
                ks.sort();
                names.extend(ks);
            }
        });
        Ok(names.iter().map(|n| rt.interner.intern(n)).collect())
    }

    fn hook_trace(_obj: GcRef, payload: u64, tracer: &mut HostTracer<'_>) {
        HOST_STATE.with(|s| {
            if let Some((_, refs)) = s.borrow().objects.get(&payload) {
                for &v in refs {
                    tracer.mark_value(v);
                }
            }
        });
    }

    fn hook_finalize(_class_id: HostClassId, payload: u64) {
        HOST_STATE.with(|s| {
            let mut st = s.borrow_mut();
            st.objects.remove(&payload);
            st.finalized.push(payload);
        });
    }

    fn host_add_fn(
        rt: &mut Runtime,
        this_arg: JsValue,
        args: &[JsValue],
        is_construct: bool,
    ) -> JsResult<JsValue> {
        let a = rt.to_number(args.first().copied().unwrap_or(JsValue::UNDEFINED))?;
        let b = rt.to_number(args.get(1).copied().unwrap_or(JsValue::UNDEFINED))?;
        if is_construct {
            let obj = rt.alloc_ordinary_object();
            let obj_ref = obj.as_object_ref().unwrap();
            let sym_sum = rt.interner.intern("sum");
            rt.define_own_data_property(
                obj_ref,
                sym_sum,
                JsValue::from_number(a + b),
                PropertyAttrs::DATA_DEFAULT,
            );
            Ok(obj)
        } else {
            let bias = this_arg
                .as_object_ref()
                .and_then(|r| rt.host_object_data(r))
                .map_or(0.0, |d| d.payload as f64);
            Ok(JsValue::from_number(a + b + bias))
        }
    }

    #[test]
    fn host_extension_objects_property_hooks_functions_gc_cycles_and_checkpoints() {
        HOST_STATE.with(|s| *s.borrow_mut() = TestHostState::default());

        let mut rt = Runtime::new();
        let class_id = rt.register_host_class(HostClassOps {
            get: Some(hook_get),
            set: Some(hook_set),
            has: Some(hook_has),
            delete: Some(hook_delete),
            get_own_property: None,
            own_keys: Some(hook_own_keys),
            trace: Some(hook_trace),
            finalize: Some(hook_finalize),
        });
        rt.set_host_hooks(HostRuntimeHooks {
            on_gc_trace: Some(|tracer| {
                HOST_STATE.with(|s| {
                    for &r in &s.borrow().external_roots {
                        tracer.mark_ref(r);
                    }
                });
            }),
            on_gc_sweep_done: Some(|| {
                HOST_STATE.with(|s| s.borrow_mut().sweep_done_count += 1);
            }),
            on_checkpoint: Some(|rt| {
                HOST_STATE.with(|s| s.borrow_mut().checkpoint_count += 1);
                // Re-entrant checkpoint call must be a no-op.
                rt.run_checkpoint()
            }),
            ..HostRuntimeHooks::default()
        });

        // 1. Host object with indexed/named hooks + expando fallback + `in`/`delete`/`ownKeys`
        HOST_STATE.with(|s| {
            s.borrow_mut()
                .objects
                .insert(7, (HashMap::new(), Vec::new()));
        });
        let proto = rt.intrinsics.object_proto;
        let mut rt = rt.shadow_scope();
        let host_ref = rt.alloc_host_object(class_id, 7, Some(proto));
        let host_val = JsValue::from_object(host_ref);
        rt.root(host_val).unwrap();
        assert_eq!(
            rt.host_object_data(host_ref),
            Some(HostObjectData {
                class_id,
                payload: 7
            })
        );

        // Indexed read `host[0]` -> 70
        let v0 = rt
            .get_property_val(host_val, JsValue::from_number(0.0))
            .unwrap();
        assert_eq!(v0.as_number(), Some(70.0));

        // Dynamic write `host.dyn_color = 42`, read back, and expando write `host.expando = 99`
        let sym_dyn = rt.interner.intern("dyn_color");
        let sym_exp = rt.interner.intern("expando");
        let sym_ro = rt.interner.intern("readonly_slot");
        let sym_zero = rt.interner.intern("0");
        assert!(
            rt.set_property_sym(host_val, sym_dyn, JsValue::from_number(42.0), true)
                .unwrap()
        );
        assert_eq!(
            rt.get_property_sym(host_val, sym_dyn).unwrap().as_number(),
            Some(42.0)
        );
        assert!(
            rt.set_property_sym(host_val, sym_exp, JsValue::from_number(99.0), true)
                .unwrap()
        );
        assert_eq!(
            rt.get_property_sym(host_val, sym_exp).unwrap().as_number(),
            Some(99.0)
        );
        // Readonly hook rejects in strict mode
        assert!(
            rt.set_property_sym(host_val, sym_ro, JsValue::from_number(1.0), true)
                .is_err()
        );
        rt.pending_exception = JsValue::UNDEFINED;

        // `has`, `getOwnPropertyDescriptor`, and ECMA-262 index-first `own_enumerable_keys`
        assert!(crate::proxy::mop_has_property(&mut rt, host_ref, sym_zero).unwrap());
        assert!(crate::proxy::mop_has_property(&mut rt, host_ref, sym_dyn).unwrap());
        assert!(crate::proxy::mop_has_property(&mut rt, host_ref, sym_exp).unwrap());
        let desc0 =
            crate::proxy::mop_get_own_property_descriptor(&mut rt, host_ref, sym_zero).unwrap();
        let sym_value = rt.interner.intern("value");
        assert_eq!(
            rt.get_property_sym(desc0, sym_value).unwrap().as_number(),
            Some(70.0)
        );
        let sym_two = rt.interner.intern("2");
        assert!(
            rt.set_property_sym(host_val, sym_two, JsValue::from_number(200.0), true)
                .unwrap()
        );
        let keys: Vec<String> = rt
            .own_enumerable_keys(host_ref)
            .unwrap()
            .into_iter()
            .map(|s| s.to_rust_string_lossy())
            .collect();
        assert_eq!(keys, vec!["0", "2", "dyn_color", "expando"]);

        // `delete`: dynamic deletable succeeds, `0` rejects in strict mode
        assert!(rt.delete_property_sym(host_val, sym_dyn, true).unwrap());
        assert!(!crate::proxy::mop_has_property(&mut rt, host_ref, sym_dyn).unwrap());
        assert!(rt.delete_property_sym(host_val, sym_zero, true).is_err());
        rt.pending_exception = JsValue::UNDEFINED;

        // 2. Host function (callable with `this` host object + constructible with `new`)
        let fn_id = rt.register_host_fn(host_add_fn);
        let fn_ref = rt.alloc_host_fn("hostAdd", fn_id, 2, true);
        let fn_val = JsValue::from_object(fn_ref);
        rt.root(fn_val).unwrap();
        assert!(rt.is_callable(fn_val));
        assert!(rt.is_constructor(fn_val));
        let sum = rt
            .call_value(
                fn_val,
                host_val,
                &[JsValue::from_number(3.0), JsValue::from_number(4.0)],
            )
            .unwrap();
        assert_eq!(sum.as_number(), Some(14.0)); // 3 + 4 + payload(7)
        let inst = rt
            .construct_value(
                fn_val,
                &[JsValue::from_number(10.0), JsValue::from_number(20.0)],
            )
            .unwrap();
        let sym_sum = rt.interner.intern("sum");
        assert_eq!(
            rt.get_property_sym(inst, sym_sum).unwrap().as_number(),
            Some(30.0)
        );

        // 3. Cross-graph GC liveness + cycle collection + finalization
        // Create a cycle: host_obj(payload=100) -> (via host trace) js_listener -> (via property) host_obj(100)
        let (cyc_host, js_listener_ref) = {
            let mut rt = rt.inhibit_gc();
            let cyc_host = rt.alloc_host_object(class_id, 100, Some(proto));
            let js_listener = rt.alloc_ordinary_object();
            let js_listener_ref = js_listener.as_object_ref().unwrap();
            let sym_target = rt.interner.intern("target");
            rt.define_own_data_property(
                js_listener_ref,
                sym_target,
                JsValue::from_object(cyc_host),
                PropertyAttrs::DATA_DEFAULT,
            );
            HOST_STATE.with(|s| {
                let mut st = s.borrow_mut();
                st.objects.insert(100, (HashMap::new(), vec![js_listener]));
                // Pin externally via on_gc_trace
                st.external_roots.push(cyc_host);
            });
            (cyc_host, js_listener_ref)
        };

        // While externally pinned, both cyc_host and js_listener survive GC
        rt.gc_collect();
        assert!(rt.heap.is_object_live(cyc_host));
        assert!(rt.heap.is_object_live(js_listener_ref));
        assert!(HOST_STATE.with(|s| !s.borrow().finalized.contains(&100)));
        assert!(HOST_STATE.with(|s| s.borrow().sweep_done_count >= 1));

        // Drop external root: the HostObject <-> JS cycle is now collected and finalized!
        HOST_STATE.with(|s| s.borrow_mut().external_roots.clear());
        rt.gc_collect();
        assert!(!rt.heap.is_object_live(cyc_host));
        assert!(!rt.heap.is_object_live(js_listener_ref));
        assert!(HOST_STATE.with(|s| s.borrow().finalized.contains(&100)));

        // 4. Microtask / script checkpoint hook (with re-entrancy guard)
        let before_cp = HOST_STATE.with(|s| s.borrow().checkpoint_count);
        rt.drain_microtasks();
        assert_eq!(
            HOST_STATE.with(|s| s.borrow().checkpoint_count),
            before_cp + 1
        );
    }

    fn host_new_target_ctor(
        rt: &mut Runtime,
        _this_arg: JsValue,
        _args: &[JsValue],
        is_construct: bool,
    ) -> JsResult<JsValue> {
        assert!(is_construct);
        let nt = rt
            .new_target_stack
            .last()
            .copied()
            .unwrap_or(JsValue::UNDEFINED);
        let obj = rt.alloc_ordinary_object();
        let obj_ref = obj.as_object_ref().unwrap();
        let sym_nt = rt.interner.intern("seenNewTarget");
        rt.define_own_data_property(obj_ref, sym_nt, nt, PropertyAttrs::DATA_DEFAULT);
        Ok(obj)
    }

    #[test]
    fn host_extension_spread_proto_set_new_target_checkpoint_loop_and_gc() {
        HOST_STATE.with(|s| *s.borrow_mut() = TestHostState::default());

        let mut rt = Runtime::new();
        let class_id = rt.register_host_class(HostClassOps {
            get: Some(hook_get),
            set: Some(hook_set),
            has: Some(hook_has),
            delete: Some(hook_delete),
            get_own_property: None,
            own_keys: Some(hook_own_keys),
            trace: Some(hook_trace),
            finalize: Some(hook_finalize),
        });
        HOST_STATE.with(|s| {
            let mut props = HashMap::new();
            props.insert("dyn_a".to_owned(), 11);
            s.borrow_mut().objects.insert(9, (props, Vec::new()));
        });

        let base_proto = rt.intrinsics.object_proto;
        let host_ref = rt.alloc_host_object(class_id, 9, Some(base_proto));
        let host_val = JsValue::from_object(host_ref);
        assert!(rt.try_root_push(host_val).is_some());
        let sym_exp = rt.interner.intern("exp");
        let sym_tag = SymId::from_js_symbol(rt.alloc_symbol(Some("tag".to_owned())).unwrap());
        rt.define_own_data_property(
            host_ref,
            sym_exp,
            JsValue::from_number(5.0),
            PropertyAttrs::DATA_DEFAULT,
        );
        rt.define_own_data_property(
            host_ref,
            sym_tag,
            JsValue::from_number(6.0),
            PropertyAttrs::DATA_DEFAULT,
        );

        // #9: `own_enumerable_property_keys` (used by `Object.assign` / `{...obj}`)
        // merges dynamic host keys with expando string and symbol keys in ECMA-262 order.
        let prop_keys = rt.own_enumerable_property_keys(host_ref).unwrap();
        let names: Vec<String> = prop_keys
            .iter()
            .map(|&k| {
                if k == sym_tag {
                    "Symbol(tag)".to_owned()
                } else {
                    rt.interner.get_js_string(k).to_rust_string_lossy()
                }
            })
            .collect();
        assert_eq!(names, vec!["0", "dyn_a", "exp", "Symbol(tag)"]);

        // #9: `HostObject` in prototype chain handles `set` (both accepted and strict-rejected).
        let child_ref = rt.alloc_object_with_proto(Some(host_ref));
        let child_val = JsValue::from_object(child_ref);
        let sym_dyn_b = rt.interner.intern("dyn_b");
        let sym_ro = rt.interner.intern("readonly_slot");
        assert!(
            rt.set_property_sym(child_val, sym_dyn_b, JsValue::from_number(77.0), true)
                .unwrap()
        );
        assert_eq!(
            rt.get_property_sym(host_val, sym_dyn_b)
                .unwrap()
                .as_number(),
            Some(77.0)
        );
        assert!(
            rt.set_property_sym(child_val, sym_ro, JsValue::from_number(1.0), true)
                .is_err()
        );
        rt.pending_exception = JsValue::UNDEFINED;

        // #14: `HostExt` constructor observes `new.target` even for direct `new HostCtor()`.
        let ctor_id = rt.register_host_fn(host_new_target_ctor);
        let ctor_ref = rt.alloc_host_fn("HostNtCtor", ctor_id, 0, true);
        let ctor_val = JsValue::from_object(ctor_ref);
        let inst = rt.construct_value(ctor_val, &[]).unwrap();
        let sym_nt = rt.interner.intern("seenNewTarget");
        let seen_nt = rt.get_property_sym(inst, sym_nt).unwrap();
        assert_eq!(seen_nt.to_bits(), ctor_val.to_bits());
        assert!(rt.new_target_stack.is_empty());

        // Forced-GC liveness when allocating host functions and host objects with a custom proto.
        for i in 0..16u64 {
            let custom_proto = rt.alloc_ordinary_object().as_object_ref().unwrap();
            rt.heap.charge_bytes(16 * 1024 * 1024);
            let h = rt.alloc_host_object(class_id, 1000 + i, Some(custom_proto));
            assert_eq!(rt.heap.get_object(h).proto(), Some(custom_proto));
            rt.heap.charge_bytes(16 * 1024 * 1024);
            let f = rt.alloc_host_fn("gcHostFn", ctor_id, 0, false);
            assert!(rt.is_callable(JsValue::from_object(f)));
        }
        rt.shadow.pop_to(0);

        // #10 & #16: Iterative `drain_microtasks` handles 2,000+ checkpoint->microtask rounds
        // without recursion/stack overflow, respects `MAX_MICROTASKS_PER_TURN`, and cleans up
        // uncaught checkpoint exceptions while preserving prior `pending_exception`.
        fn noop_host_cb(
            _rt: &mut Runtime,
            _this: JsValue,
            _args: &[JsValue],
            _construct: bool,
        ) -> JsResult<JsValue> {
            Ok(JsValue::UNDEFINED)
        }
        let noop_id = rt.register_host_fn(noop_host_cb);
        let noop_ref = rt.alloc_host_fn("noop", noop_id, 0, false);
        let noop_val = JsValue::from_object(noop_ref);
        assert!(rt.try_root_push(noop_val).is_some());
        let sym_noop = rt.interner.intern("__test_noop");
        let global = rt.global_obj;
        rt.define_own_data_property(global, sym_noop, noop_val, PropertyAttrs::DATA_DEFAULT);

        HOST_STATE.with(|s| s.borrow_mut().checkpoint_count = 0);
        rt.set_host_hooks(HostRuntimeHooks {
            on_gc_trace: None,
            on_gc_sweep_done: None,
            on_checkpoint: Some(|rt| {
                let n = HOST_STATE.with(|s| {
                    let mut st = s.borrow_mut();
                    st.checkpoint_count += 1;
                    st.checkpoint_count
                });
                if n <= 3_000 {
                    let sym = rt.interner.intern("__test_noop");
                    let g = rt.global_obj;
                    if let Ok(cb) = rt.get_property_sym(JsValue::from_object(g), sym) {
                        rt.queue_microtask_cb(cb);
                    }
                }
                if n == 2 {
                    rt.throw_type_error("boom inside checkpoint");
                    return Err(crate::value::JsThrow);
                }
                Ok(())
            }),
            ..HostRuntimeHooks::default()
        });

        let sentinel = JsValue::from_number(12345.0);
        rt.pending_exception = sentinel;
        rt.drain_microtasks();
        let rounds = HOST_STATE.with(|s| s.borrow().checkpoint_count);
        assert!(
            (2_500..=3_001).contains(&rounds),
            "expected >2500 iterative checkpoint rounds without overflow, got {rounds}"
        );
        assert_eq!(rt.pending_exception.to_bits(), sentinel.to_bits());
        rt.pending_exception = JsValue::UNDEFINED;
        rt.shadow.pop_to(0);
    }

    #[test]
    fn host_extension_get_own_property_hook_returns_exact_descriptor_without_calling_get() {
        fn panic_get(
            _rt: &mut Runtime,
            _obj: GcRef,
            _payload: u64,
            _key: SymId,
            _receiver: JsValue,
        ) -> JsResult<HostPropResult<JsValue>> {
            panic!("get hook must not be invoked when get_own_property handles key");
        }

        fn custom_gopd(
            rt: &mut Runtime,
            _obj: GcRef,
            payload: u64,
            key: SymId,
        ) -> JsResult<HostPropResult<Option<HostPropDescriptor>>> {
            if rt.interner.try_get(key) == Some("secret") {
                return Ok(HostPropResult::Handled(Some(HostPropDescriptor {
                    value: JsValue::from_number(payload as f64),
                    writable: false,
                    enumerable: false,
                    configurable: true,
                })));
            }
            if rt.interner.try_get(key) == Some("absent") {
                return Ok(HostPropResult::Handled(None));
            }
            Ok(HostPropResult::NotHandled)
        }

        let mut rt = Runtime::new();
        let class_id = rt.register_host_class(HostClassOps {
            get: Some(panic_get),
            get_own_property: Some(custom_gopd),
            ..HostClassOps::default()
        });
        let proto = rt.intrinsics.object_proto;
        let host_ref = rt.alloc_host_object(class_id, 42, Some(proto));
        let sym_secret = rt.interner.intern("secret");
        let sym_absent = rt.interner.intern("absent");

        let desc =
            crate::proxy::mop_get_own_property_descriptor(&mut rt, host_ref, sym_secret).unwrap();
        let sym_value = rt.interner.intern("value");
        let sym_writable = rt.interner.intern("writable");
        let sym_enumerable = rt.interner.intern("enumerable");
        let sym_configurable = rt.interner.intern("configurable");
        assert_eq!(
            rt.get_property_sym(desc, sym_value).unwrap().as_number(),
            Some(42.0)
        );
        assert_eq!(
            rt.get_property_sym(desc, sym_writable).unwrap().as_bool(),
            Some(false)
        );
        assert_eq!(
            rt.get_property_sym(desc, sym_enumerable).unwrap().as_bool(),
            Some(false)
        );
        assert_eq!(
            rt.get_property_sym(desc, sym_configurable)
                .unwrap()
                .as_bool(),
            Some(true)
        );

        let absent_desc =
            crate::proxy::mop_get_own_property_descriptor(&mut rt, host_ref, sym_absent).unwrap();
        assert!(absent_desc.is_undefined());
    }

    #[test]
    fn opaque_host_state_traces_roots_sweeps_weak_refs_and_exits() {
        struct CustomHost {
            pinned: JsValue,
            weak_ref: Option<GcRef>,
            code: Option<i32>,
        }

        impl HostState for CustomHost {
            fn as_any(&self) -> &dyn Any {
                self
            }
            fn as_any_mut(&mut self) -> &mut dyn Any {
                self
            }
            fn trace_roots(&self, tracer: &mut HostTracer<'_>) {
                tracer.mark_value(self.pinned);
            }
            fn sweep_weak_refs(&mut self, is_live: &dyn Fn(GcRef) -> bool) {
                if let Some(r) = self.weak_ref
                    && !is_live(r)
                {
                    self.weak_ref = None;
                }
            }
            fn exit_code(&self) -> Option<i32> {
                self.code
            }
        }

        fn strip_comment_header(src: &str) -> &str {
            src.strip_prefix("#!custom\n").unwrap_or(src)
        }

        let mut rt = Runtime::new();
        assert!(!rt.has_host_state());
        assert!(!rt.is_exiting());
        assert_eq!(rt.host_exit_code(), None);
        assert_eq!(rt.preprocess_source("#!custom\n1+1"), "#!custom\n1+1");

        let proto = rt.intrinsics.object_proto;
        let pinned_ref = rt.alloc_object_with_proto(Some(proto));
        let sym_tag = rt.interner.intern("tag");
        {
            let mut scope = rt.shadow_scope();
            scope.root(JsValue::from_object(pinned_ref)).unwrap();
            scope.define_own_data_property(
                pinned_ref,
                sym_tag,
                JsValue::from_number(99.0),
                PropertyAttrs::DATA_DEFAULT,
            );
            let weak_ref = scope.alloc_object_with_proto(Some(proto));
            scope.set_host_state(Box::new(CustomHost {
                pinned: JsValue::from_object(pinned_ref),
                weak_ref: Some(weak_ref),
                code: Some(7),
            }));
        }
        rt.host_hooks.on_preprocess_source = Some(strip_comment_header);
        rt.reserve_aot_script_slots(4);

        assert!(rt.has_host_state());
        assert_eq!(rt.reserved_aot_scripts, 4);
        assert_eq!(rt.host_exit_code(), Some(7));
        assert_eq!(rt.preprocess_source("#!custom\n1+1"), "1+1");

        rt.gc_collect();
        // Pinned object survives GC via `HostState::trace_roots`, while weak_ref is pruned.
        assert!(rt.heap.is_object_live(pinned_ref));
        assert_eq!(
            rt.get_property_sym(JsValue::from_object(pinned_ref), sym_tag)
                .unwrap()
                .as_number(),
            Some(99.0)
        );
        assert_eq!(rt.host_state::<CustomHost>().unwrap().weak_ref, None);

        rt.request_exit();
        assert!(rt.is_exiting());
        rt.host_state_mut::<CustomHost>().unwrap().code = Some(42);
        assert_eq!(rt.host_exit_code(), Some(42));

        rt.clear_host_state();
        assert!(!rt.has_host_state());
        assert!(!rt.is_exiting());
        assert_eq!(rt.host_exit_code(), None);
    }
}
