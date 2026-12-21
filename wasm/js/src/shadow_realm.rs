//! TC39 `ShadowRealm` isolated realm implementation with wrapped callable boundary.

use crate::gc::{JsFunction, JsObject, NativeFn, ObjectKind, PropertyAttrs};
use crate::intern::{SYM_LENGTH, SYM_NAME, SYM_WK_TO_STRING_TAG};
use crate::runtime::Runtime;
use crate::value::{GcRef, JsResult, JsThrow, JsValue};

/// Installs `ShadowRealm` and `ShadowRealm.prototype` on the realm's global object.
pub fn install_shadow_realm(rt: &mut Runtime) {
    let global = rt.global_obj;
    let proto = rt.intrinsics.shadow_realm_proto;
    let ctor = rt.alloc_native_fn("ShadowRealm", NativeFn::ShadowRealmCtor, 0, true);

    let sym_proto = rt.interner.intern("prototype");
    let sym_ctor = rt.interner.intern("constructor");
    rt.define_own_data_property(
        ctor,
        sym_proto,
        JsValue::from_object(proto),
        PropertyAttrs::new(false, false, false),
    );
    rt.define_own_data_property(
        proto,
        sym_ctor,
        JsValue::from_object(ctor),
        PropertyAttrs::METHOD_DEFAULT,
    );

    let eval_fn = rt.alloc_native_fn("evaluate", NativeFn::ShadowRealmProtoEvaluate, 1, false);
    let sym_eval = rt.interner.intern("evaluate");
    rt.define_own_data_property(
        proto,
        sym_eval,
        JsValue::from_object(eval_fn),
        PropertyAttrs::METHOD_DEFAULT,
    );

    let imp_fn = rt.alloc_native_fn(
        "importValue",
        NativeFn::ShadowRealmProtoImportValue,
        2,
        false,
    );
    let sym_imp = rt.interner.intern("importValue");
    rt.define_own_data_property(
        proto,
        sym_imp,
        JsValue::from_object(imp_fn),
        PropertyAttrs::METHOD_DEFAULT,
    );

    let tag = rt.alloc_string("ShadowRealm");
    rt.define_own_data_property(
        proto,
        SYM_WK_TO_STRING_TAG,
        tag,
        PropertyAttrs::new(false, false, true),
    );

    let sym_sr = rt.interner.intern("ShadowRealm");
    rt.define_own_data_property(
        global,
        sym_sr,
        JsValue::from_object(ctor),
        PropertyAttrs::METHOD_DEFAULT,
    );
}

/// Transfers a primitive value from `src_rt` into `dst_rt`. Returns `None` if `val` is an object.
fn transfer_primitive(
    src_rt: &Runtime,
    dst_rt: &mut Runtime,
    val: JsValue,
) -> JsResult<Option<JsValue>> {
    if val.is_undefined() || val.is_null() || val.is_bool() || val.is_number() {
        return Ok(Some(val));
    }
    if let Some(sref) = val.as_string_ref() {
        let js_str = src_rt.heap.get_string(sref).clone();
        return Ok(Some(dst_rt.alloc_string(js_str)));
    }
    if let Some(bref) = val.as_bigint_ref() {
        let bi = src_rt.heap.get_bigint(bref).clone();
        return Ok(Some(dst_rt.alloc_bigint(bi)));
    }
    if let Some(sym_id) = val.as_symbol_id() {
        // Registered symbols map through the global symbol registry key; well-known
        // symbols share identical IDs across all realms; unique symbols keep description.
        if let Some(key) = src_rt.symbol_registry_rev.get(&sym_id) {
            if let Some(&existing) = dst_rt.symbol_registry.get(key) {
                return Ok(Some(JsValue::from_symbol(existing)));
            }
            let new_id = dst_rt.alloc_symbol(Some(key.clone()))?;
            dst_rt.symbol_registry.insert(key.clone(), new_id);
            dst_rt.symbol_registry_rev.insert(new_id, key.clone());
            return Ok(Some(JsValue::from_symbol(new_id)));
        }
        if sym_id < crate::intern::FIRST_USER_SYMBOL_ID {
            return Ok(Some(JsValue::from_symbol(sym_id)));
        }
        let desc = src_rt
            .symbol_descriptions
            .get(sym_id as usize)
            .cloned()
            .flatten();
        let new_id = dst_rt.alloc_symbol(desc)?;
        return Ok(Some(JsValue::from_symbol(new_id)));
    }
    Ok(None)
}

fn wrapped_fn_meta(rt: &mut Runtime, target: GcRef) -> (f64, String) {
    let target_val = JsValue::from_object(target);
    let len = rt
        .get_property_sym(target_val, SYM_LENGTH)
        .ok()
        .and_then(|v| v.as_number())
        .filter(|n| n.is_finite() && *n >= 0.0)
        .map_or(0.0, f64::trunc);
    rt.pending_exception = JsValue::UNDEFINED;
    let name = rt
        .get_property_sym(target_val, SYM_NAME)
        .ok()
        .and_then(|v| v.as_string_ref())
        .map(|sr| rt.heap.get_string(sr).to_rust_string_lossy())
        .unwrap_or_default();
    rt.pending_exception = JsValue::UNDEFINED;
    (len, name)
}

fn alloc_wrapped_fn(rt: &mut Runtime, func: JsFunction, len: f64, name: &str) -> JsValue {
    // Allocate `name_val` first because `alloc_string` may trigger GC, whereas
    // `heap.alloc_object` and `define_own_data_property` do not trigger GC.
    let name_val = rt.alloc_string(name.to_owned());
    let fref = rt.heap.alloc_object(JsObject::new_function(
        Some(rt.intrinsics.function_proto),
        func,
    ));
    rt.define_own_data_property(
        fref,
        SYM_LENGTH,
        JsValue::from_number(len),
        PropertyAttrs::new(false, false, true),
    );
    rt.define_own_data_property(
        fref,
        SYM_NAME,
        name_val,
        PropertyAttrs::new(false, false, true),
    );
    JsValue::from_object(fref)
}

/// Wraps a value from child realm `realm_id` (`child_rt`) for return into `parent_rt`.
fn wrap_from_child(
    parent_rt: &mut Runtime,
    child_rt: &mut Runtime,
    realm_obj: GcRef,
    realm_id: u32,
    val: JsValue,
) -> JsResult<JsValue> {
    if let Some(prim) = transfer_primitive(child_rt, parent_rt, val)? {
        return Ok(prim);
    }
    if child_rt.is_callable(val)
        && let Some(target_ref) = val.as_object_ref()
    {
        let export_slot = child_rt.alloc_realm_export(target_ref);
        // Clear `parent_realm_ptr` across `wrapped_fn_meta` so a child getter on
        // `length`/`name` cannot re-enter `call_wrapped_parent_fn` and form a
        // second simultaneous `&mut Runtime` to `parent_rt` while `parent_rt`
        // is already exclusively borrowed here.
        let saved_parent = std::mem::replace(&mut child_rt.parent_realm_ptr, std::ptr::null_mut());
        let (len, name) = wrapped_fn_meta(child_rt, target_ref);
        child_rt.parent_realm_ptr = saved_parent;
        let saved = parent_rt.shadow.sp();
        if parent_rt
            .shadow
            .push(JsValue::from_object(realm_obj))
            .is_none()
        {
            child_rt.free_realm_export(export_slot);
            parent_rt.throw_range_error("Maximum call stack size exceeded");
            return Err(JsThrow);
        }
        let wrapped = alloc_wrapped_fn(
            parent_rt,
            JsFunction::WrappedRealmFn {
                realm_obj,
                realm_id,
                export_slot,
            },
            len,
            &name,
        );
        parent_rt.shadow.pop_to(saved);
        return Ok(wrapped);
    }
    parent_rt.throw_type_error("ShadowRealm cannot transfer non-callable object across boundary");
    Err(JsThrow)
}

/// Wraps a value from `parent_rt` for passing into child realm (`child_rt`).
fn wrap_from_parent(
    parent_rt: &mut Runtime,
    child_rt: &mut Runtime,
    val: JsValue,
) -> JsResult<JsValue> {
    if let Some(prim) = transfer_primitive(parent_rt, child_rt, val)? {
        return Ok(prim);
    }
    if parent_rt.is_callable(val)
        && let Some(target_ref) = val.as_object_ref()
    {
        let export_slot = parent_rt.alloc_realm_export(target_ref);
        child_rt.parent_export_slots.push(export_slot);
        let (len, name) = wrapped_fn_meta(parent_rt, target_ref);
        return Ok(alloc_wrapped_fn(
            child_rt,
            JsFunction::ParentRealmFn { export_slot },
            len,
            &name,
        ));
    }
    parent_rt.throw_type_error("WrappedFunction cannot accept non-callable object across boundary");
    Err(JsThrow)
}

enum BorrowedChild {
    Owned(Box<Runtime>),
    Reentrant(*mut Runtime),
}

impl BorrowedChild {
    fn as_mut(&mut self) -> &mut Runtime {
        match self {
            Self::Owned(b) => b,
            // SAFETY: Pushed by `call_wrapped_parent_fn` while its `child_rt`
            // borrow is paused and popped exclusively while this nested child
            // frame runs, maintaining strictly LIFO non-aliasing borrows.
            Self::Reentrant(ptr) => unsafe { &mut **ptr },
        }
    }
}

fn take_child_realm(parent: &mut Runtime, realm_id: u32) -> Option<BorrowedChild> {
    if let Some(owned) = parent
        .shadow_realms
        .get_mut(realm_id as usize)
        .and_then(Option::take)
    {
        return Some(BorrowedChild::Owned(owned));
    }
    if let Some(pos) = parent
        .reentrant_shadow_realms
        .iter()
        .rposition(|&(id, _)| id == realm_id)
    {
        let (_, ptr) = parent.reentrant_shadow_realms.remove(pos);
        return Some(BorrowedChild::Reentrant(ptr));
    }
    None
}

fn restore_child_realm(parent: &mut Runtime, realm_id: u32, borrowed: BorrowedChild) {
    match borrowed {
        BorrowedChild::Owned(owned) => {
            parent.shadow_realms[realm_id as usize] = Some(owned);
        }
        BorrowedChild::Reentrant(ptr) => {
            parent.reentrant_shadow_realms.push((realm_id, ptr));
        }
    }
}

fn is_syntax_error_val(rt: &Runtime, exc: JsValue) -> bool {
    let Some(r) = exc.as_object_ref() else {
        return false;
    };
    let mut cur = Some(r);
    while let Some(obj_ref) = cur {
        if obj_ref == rt.intrinsics.syntax_error_proto {
            return true;
        }
        cur = rt.heap.get_object(obj_ref).proto();
    }
    false
}

/// `new ShadowRealm()` constructor.
pub fn shadow_realm_ctor(rt: &mut Runtime, is_construct: bool) -> JsResult<JsValue> {
    if !is_construct {
        rt.throw_type_error("Constructor ShadowRealm requires 'new'");
        return Err(JsThrow);
    }
    // Reclaim any unreachable child runtimes before allocating a new one.
    rt.maybe_gc();
    let mut child = Box::new(Runtime::new());
    child.eval_compiler = rt.eval_compiler;
    child.direct_eval_compiler = rt.direct_eval_compiler;
    child.delazify_compiler = rt.delazify_compiler;
    child.lazy_parse_config = rt.lazy_parse_config;
    child.module_sources = rt.module_sources.clone();
    let realm_id = if let Some(reused) = rt.shadow_realm_free.pop() {
        rt.shadow_realms[reused as usize] = Some(child);
        reused
    } else {
        let id = rt.shadow_realms.len() as u32;
        rt.shadow_realms.push(Some(child));
        id
    };

    let mut obj = JsObject::new_ordinary(Some(rt.intrinsics.shadow_realm_proto));
    obj.kind = ObjectKind::ShadowRealm(realm_id);
    let r = rt.heap.alloc_object(obj);
    Ok(JsValue::from_object(r))
}

fn get_realm_handle(rt: &mut Runtime, this_arg: JsValue, method: &str) -> JsResult<(GcRef, u32)> {
    if let Some(r) = this_arg.as_object_ref()
        && let ObjectKind::ShadowRealm(id) = rt.heap.get_object(r).kind
    {
        return Ok((r, id));
    }
    rt.throw_type_error(&format!(
        "ShadowRealm.prototype.{method} called on incompatible receiver"
    ));
    Err(JsThrow)
}

/// `ShadowRealm.prototype.evaluate(sourceText)`.
pub fn shadow_realm_evaluate(
    rt: &mut Runtime,
    this_arg: JsValue,
    source_val: JsValue,
) -> JsResult<JsValue> {
    let (realm_obj, realm_id) = get_realm_handle(rt, this_arg, "evaluate")?;
    let Some(sref) = source_val.as_string_ref() else {
        rt.throw_type_error("ShadowRealm.prototype.evaluate requires a string sourceText");
        return Err(JsThrow);
    };
    let src = rt.heap.get_string(sref).to_rust_string_lossy();

    let Some(mut borrowed_child) = take_child_realm(rt, realm_id) else {
        rt.throw_type_error("ShadowRealm is unavailable");
        return Err(JsThrow);
    };
    let child = borrowed_child.as_mut();

    // `child` is now exclusively borrowed outside `rt.shadow_realms`, so `rt`
    // and `child` are strictly disjoint allocations. Only raw `parent_ptr` is
    // stored while `child` runs so no `&mut Runtime` to `rt` exists across callbacks.
    let saved_child_sp = child.shadow.sp();
    let (eval_res, was_syntax_err, err_msg) = {
        let parent_ptr: *mut Runtime = rt;
        let prev_parent = std::mem::replace(&mut child.parent_realm_ptr, parent_ptr);
        let prev_ctx = child.active_realm_ctx.replace((realm_obj, realm_id));
        let res = match child.eval_compiler {
            Some(eval_fn) => eval_fn(child, &src, false),
            None => {
                child.throw_type_error("ShadowRealm eval compiler not initialized");
                Err(JsThrow)
            }
        };
        let out = match res {
            Ok(v) => {
                // Root `v` across `child.drain_microtasks()` so GC during microtasks cannot sweep it.
                if child.try_root_push(v).is_none() {
                    child.throw_range_error("Maximum call stack size exceeded");
                    let exc = child.pending_exception;
                    child.pending_exception = JsValue::UNDEFINED;
                    (Err(JsThrow), false, child.format_display(exc))
                } else {
                    child.drain_microtasks();
                    (Ok(v), false, String::new())
                }
            }
            Err(JsThrow) => {
                let exc = child.pending_exception;
                child.pending_exception = JsValue::UNDEFINED;
                let syn = is_syntax_error_val(child, exc);
                let msg = child.format_display(exc);
                child.drain_microtasks();
                (Err(JsThrow), syn, msg)
            }
        };
        child.active_realm_ctx = prev_ctx;
        child.parent_realm_ptr = prev_parent;
        out
    };

    rt.reclaim_child_parent_exports(child);

    let result = match eval_res {
        Ok(val) => wrap_from_child(rt, child, realm_obj, realm_id, val),
        Err(JsThrow) => {
            if was_syntax_err {
                rt.throw_syntax_error(&err_msg);
            } else {
                rt.throw_type_error(&format!("ShadowRealm evaluation failed: {err_msg}"));
            }
            Err(JsThrow)
        }
    };
    child.shadow.pop_to(saved_child_sp);
    restore_child_realm(rt, realm_id, borrowed_child);
    result
}

/// `ShadowRealm.prototype.importValue(specifier, exportName)`.
pub fn shadow_realm_import_value(
    rt: &mut Runtime,
    this_arg: JsValue,
    spec_val: JsValue,
    export_val: JsValue,
) -> JsResult<JsValue> {
    let (realm_obj, realm_id) = get_realm_handle(rt, this_arg, "importValue")?;
    let spec_str = rt.to_string_rust(spec_val)?;
    let Some(eref) = export_val.as_string_ref() else {
        rt.throw_type_error("ShadowRealm.prototype.importValue exportName must be a string");
        return Err(JsThrow);
    };
    let export_name = rt.heap.get_string(eref).to_rust_string_lossy();

    // Sync any newly registered module sources from parent into child realm.
    let parent_sources = rt.module_sources.clone();

    let mut scope = rt.shadow_scope();
    let prom_proto = scope.intrinsics.promise_proto;
    let prom_ref = scope.alloc_promise(prom_proto);
    let prom_val = JsValue::from_object(prom_ref);
    scope.root(prom_val)?;

    let Some(mut borrowed_child) = take_child_realm(&mut scope, realm_id) else {
        scope.throw_type_error("ShadowRealm is unavailable");
        let exc = scope.pending_exception;
        scope.pending_exception = JsValue::UNDEFINED;
        scope.reject_promise(prom_ref, exc);
        return Ok(prom_val);
    };
    let child = borrowed_child.as_mut();

    let saved_child_sp = child.shadow.sp();
    let child_val_res: Result<JsValue, String> = {
        let parent_ptr: *mut Runtime = &mut *scope;
        for (k, v) in parent_sources {
            child.module_sources.entry(k).or_insert(v);
        }
        let prev_parent = std::mem::replace(&mut child.parent_realm_ptr, parent_ptr);
        let prev_ctx = child.active_realm_ctx.replace((realm_obj, realm_id));
        let res = (|| -> Result<JsValue, String> {
            let resolved = crate::modules::resolve_specifier(None, &spec_str);
            let ns_ref = match crate::modules::evaluate_module_entry(child, &resolved) {
                Ok(ns) => ns,
                Err(JsThrow) => {
                    let exc = child.pending_exception;
                    child.pending_exception = JsValue::UNDEFINED;
                    return Err(child.format_display(exc));
                }
            };
            let sym = child.interner.intern(&export_name);
            if !child.has_own_property(ns_ref, sym) {
                return Err(format!(
                    "Module '{resolved}' does not export '{export_name}'"
                ));
            }
            match child.get_property_sym(JsValue::from_object(ns_ref), sym) {
                Ok(v) => Ok(v),
                Err(JsThrow) => {
                    let exc = child.pending_exception;
                    child.pending_exception = JsValue::UNDEFINED;
                    Err(child.format_display(exc))
                }
            }
        })();
        let res = match res {
            Ok(v) => {
                if child.try_root_push(v).is_none() {
                    Err("Maximum call stack size exceeded".to_owned())
                } else {
                    child.drain_microtasks();
                    Ok(v)
                }
            }
            Err(msg) => {
                child.drain_microtasks();
                Err(msg)
            }
        };
        child.active_realm_ctx = prev_ctx;
        child.parent_realm_ptr = prev_parent;
        res
    };

    scope.reclaim_child_parent_exports(child);

    match child_val_res {
        Ok(val) => match wrap_from_child(&mut scope, child, realm_obj, realm_id, val) {
            Ok(wrapped) => scope.fulfill_promise(prom_ref, wrapped),
            Err(JsThrow) => {
                let exc = scope.pending_exception;
                scope.pending_exception = JsValue::UNDEFINED;
                scope.reject_promise(prom_ref, exc);
            }
        },
        Err(msg) => {
            scope.throw_type_error(&format!("ShadowRealm.importValue failed: {msg}"));
            let exc = scope.pending_exception;
            scope.pending_exception = JsValue::UNDEFINED;
            scope.reject_promise(prom_ref, exc);
        }
    }

    child.shadow.pop_to(saved_child_sp);
    restore_child_realm(&mut scope, realm_id, borrowed_child);
    Ok(prom_val)
}

/// Invokes a `WrappedFunction` created in `parent_rt` targeting `export_slot`
/// in `shadow_realms[realm_id]`.
pub fn call_wrapped_child_fn(
    parent_rt: &mut Runtime,
    realm_obj: GcRef,
    realm_id: u32,
    export_slot: u32,
    args: &[JsValue],
) -> JsResult<JsValue> {
    let Some(mut borrowed_child) = take_child_realm(parent_rt, realm_id) else {
        parent_rt.throw_type_error("ShadowRealm is unavailable");
        return Err(JsThrow);
    };
    let child = borrowed_child.as_mut();

    let Some(target) = child
        .realm_exports
        .get(export_slot as usize)
        .copied()
        .flatten()
    else {
        restore_child_realm(parent_rt, realm_id, borrowed_child);
        parent_rt.throw_type_error("WrappedFunction target is no longer available");
        return Err(JsThrow);
    };

    // Wrap arguments from parent -> child, pushing each onto `child.shadow`
    // immediately so GC triggered by a later argument cannot sweep an earlier one.
    let saved_sp = child.shadow.sp();
    let mut wrapped_args = Vec::with_capacity(args.len());
    for &a in args {
        let wa = match wrap_from_parent(parent_rt, child, a) {
            Ok(v) => v,
            Err(JsThrow) => {
                child.shadow.pop_to(saved_sp);
                restore_child_realm(parent_rt, realm_id, borrowed_child);
                return Err(JsThrow);
            }
        };
        if child.try_root_push(wa).is_none() {
            child.shadow.pop_to(saved_sp);
            restore_child_realm(parent_rt, realm_id, borrowed_child);
            parent_rt.throw_range_error("Maximum call stack size exceeded");
            return Err(JsThrow);
        }
        wrapped_args.push(wa);
    }

    // Invoke target in child realm with `this = undefined`.
    let call_res: Result<JsValue, String> = {
        let parent_ptr: *mut Runtime = parent_rt;
        let prev_parent = std::mem::replace(&mut child.parent_realm_ptr, parent_ptr);
        let prev_ctx = child.active_realm_ctx.replace((realm_obj, realm_id));
        let res = match child.call_value(
            JsValue::from_object(target),
            JsValue::UNDEFINED,
            &wrapped_args,
        ) {
            Ok(v) => Ok(v),
            Err(JsThrow) => {
                let exc = child.pending_exception;
                child.pending_exception = JsValue::UNDEFINED;
                Err(child.format_display(exc))
            }
        };
        child.shadow.pop_to(saved_sp);
        let res = match res {
            Ok(v) => {
                if child.try_root_push(v).is_none() {
                    Err("Maximum call stack size exceeded".to_owned())
                } else {
                    child.drain_microtasks();
                    Ok(v)
                }
            }
            Err(msg) => {
                child.drain_microtasks();
                Err(msg)
            }
        };
        child.active_realm_ctx = prev_ctx;
        child.parent_realm_ptr = prev_parent;
        res
    };

    parent_rt.reclaim_child_parent_exports(child);

    let result = match call_res {
        Ok(val) => wrap_from_child(parent_rt, child, realm_obj, realm_id, val),
        Err(msg) => {
            parent_rt.throw_type_error(&format!("WrappedFunction call threw: {msg}"));
            Err(JsThrow)
        }
    };
    child.shadow.pop_to(saved_sp);
    restore_child_realm(parent_rt, realm_id, borrowed_child);
    result
}

/// Invokes a reverse-wrapped parent callback from inside a `ShadowRealm` child runtime.
pub fn call_wrapped_parent_fn(
    child_rt: &mut Runtime,
    export_slot: u32,
    args: &[JsValue],
) -> JsResult<JsValue> {
    if child_rt.parent_realm_ptr.is_null() {
        child_rt.throw_type_error("Parent realm is not active");
        return Err(JsThrow);
    }
    let parent_ptr = child_rt.parent_realm_ptr;
    let active_ctx = child_rt.active_realm_ctx;

    // Pre-pass arguments purely inside `child_rt` BEFORE creating any
    // `&mut Runtime` borrow of `parent_ptr`: `wrapped_fn_meta` executes JS
    // getters (`length`/`name`) on callable child arguments, which may
    // legitimately re-enter `call_wrapped_parent_fn`. Doing the pre-pass first
    // ensures zero live `&mut Runtime` aliases to `parent` during getter execution.
    enum PreparedArg {
        Primitive(JsValue),
        ChildCallable {
            target_ref: GcRef,
            len: f64,
            name: String,
        },
    }
    let mut prepared_args = Vec::with_capacity(args.len());
    for &a in args {
        if !a.is_object() {
            prepared_args.push(PreparedArg::Primitive(a));
        } else if child_rt.is_callable(a)
            && let Some(target_ref) = a.as_object_ref()
            && active_ctx.is_some()
        {
            let (len, name) = wrapped_fn_meta(child_rt, target_ref);
            prepared_args.push(PreparedArg::ChildCallable {
                target_ref,
                len,
                name,
            });
        } else {
            child_rt.throw_type_error(
                "WrappedFunction cannot transfer non-callable object to parent realm",
            );
            return Err(JsThrow);
        }
    }

    // SAFETY: `child_rt` was taken out of `parent.shadow_realms` before entering
    // child execution, all child-side JS execution (including `wrapped_fn_meta`)
    // has finished above, and no other `&mut Runtime` to `parent` is live while
    // the child is running. `parent` and `child_rt` are strictly disjoint allocations.
    let parent = unsafe { &mut *parent_ptr };
    let Some(target_in_parent) = parent
        .realm_exports
        .get(export_slot as usize)
        .copied()
        .flatten()
    else {
        child_rt.throw_type_error("WrappedFunction parent target is no longer available");
        return Err(JsThrow);
    };

    // Push each transferred argument onto `parent.shadow` via an RAII scope
    // so GC triggered by a later argument cannot sweep an earlier one and any
    // early error return automatically restores `parent.shadow`.
    let call_res: Result<JsValue, String> = {
        let mut parent_scope = parent.shadow_scope();
        let mut wrapped_args = Vec::with_capacity(prepared_args.len());
        for arg in prepared_args {
            let transferred = match arg {
                PreparedArg::Primitive(a) => {
                    match transfer_primitive(child_rt, &mut parent_scope, a) {
                        Ok(Some(p)) => p,
                        Ok(None) => {
                            child_rt.throw_type_error(
                            "WrappedFunction cannot transfer non-callable object to parent realm",
                        );
                            return Err(JsThrow);
                        }
                        Err(JsThrow) => {
                            let exc = parent_scope.pending_exception;
                            parent_scope.pending_exception = JsValue::UNDEFINED;
                            let msg = parent_scope.format_display(exc);
                            if msg.starts_with("RangeError") {
                                child_rt.throw_range_error(&msg);
                            } else {
                                child_rt.throw_type_error(&format!(
                                    "WrappedFunction argument transfer failed: {msg}"
                                ));
                            }
                            return Err(JsThrow);
                        }
                    }
                }
                PreparedArg::ChildCallable {
                    target_ref,
                    len,
                    name,
                } => {
                    let Some((realm_obj, realm_id)) = active_ctx else {
                        child_rt.throw_type_error(
                            "WrappedFunction cannot transfer non-callable object to parent realm",
                        );
                        return Err(JsThrow);
                    };
                    let child_slot = child_rt.alloc_realm_export(target_ref);
                    if parent_scope.root(JsValue::from_object(realm_obj)).is_err() {
                        child_rt.free_realm_export(child_slot);
                        parent_scope.pending_exception = JsValue::UNDEFINED;
                        child_rt.throw_range_error("Maximum call stack size exceeded");
                        return Err(JsThrow);
                    }
                    alloc_wrapped_fn(
                        &mut parent_scope,
                        JsFunction::WrappedRealmFn {
                            realm_obj,
                            realm_id,
                            export_slot: child_slot,
                        },
                        len,
                        &name,
                    )
                }
            };
            if parent_scope.root(transferred).is_err() {
                parent_scope.pending_exception = JsValue::UNDEFINED;
                child_rt.throw_range_error("Maximum call stack size exceeded");
                return Err(JsThrow);
            }
            wrapped_args.push(transferred);
        }

        // Expose paused `child_rt` for strictly nested LIFO re-entrant calls
        // (e.g. parent invoking a child callback passed as an argument above)
        // while `child_rt` is untouched for the duration of `parent.call_value`.
        let pushed_reentrant = if let Some((_, realm_id)) = active_ctx {
            let child_ptr: *mut Runtime = child_rt;
            parent_scope
                .reentrant_shadow_realms
                .push((realm_id, child_ptr));
            Some(realm_id)
        } else {
            None
        };

        let res = match parent_scope.call_value(
            JsValue::from_object(target_in_parent),
            JsValue::UNDEFINED,
            &wrapped_args,
        ) {
            Ok(v) => Ok(v),
            Err(JsThrow) => {
                let exc = parent_scope.pending_exception;
                parent_scope.pending_exception = JsValue::UNDEFINED;
                Err(parent_scope.format_display(exc))
            }
        };

        if let Some(realm_id) = pushed_reentrant
            && let Some(pos) = parent_scope
                .reentrant_shadow_realms
                .iter()
                .rposition(|&(id, _)| id == realm_id)
        {
            parent_scope.reentrant_shadow_realms.remove(pos);
        }
        res
    };

    match call_res {
        Ok(val) => {
            let mut parent_scope = parent.shadow_scope();
            if parent_scope.root(val).is_err() {
                parent_scope.pending_exception = JsValue::UNDEFINED;
                child_rt.throw_range_error("Maximum call stack size exceeded");
                return Err(JsThrow);
            }
            if let Some(prim) = transfer_primitive(&parent_scope, child_rt, val)? {
                Ok(prim)
            } else if parent_scope.is_callable(val)
                && let Some(tref) = val.as_object_ref()
            {
                let slot = parent_scope.alloc_realm_export(tref);
                child_rt.parent_export_slots.push(slot);
                let (len, name) = wrapped_fn_meta(&mut parent_scope, tref);
                Ok(alloc_wrapped_fn(
                    child_rt,
                    JsFunction::ParentRealmFn { export_slot: slot },
                    len,
                    &name,
                ))
            } else {
                child_rt.throw_type_error(
                    "WrappedFunction cannot return non-callable object across boundary",
                );
                Err(JsThrow)
            }
        }
        Err(msg) => {
            child_rt.throw_type_error(&format!("WrappedFunction callback threw: {msg}"));
            Err(JsThrow)
        }
    }
}
