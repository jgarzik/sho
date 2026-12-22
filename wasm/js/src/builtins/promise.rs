//! `Promise` constructor, prototype, and combinator built-in dispatch.

use crate::gc::{
    JsFunction, JsObject, ObjectKind, PromiseCombinatorMode, PromiseFn, PropertyAttrs,
};
use crate::intern::{SYM_THEN, SYM_WK_SPECIES};
use crate::runtime::{MAX_ITER_ELEMS, Runtime};
use crate::value::{GcRef, JsResult, JsThrow, JsValue};

use super::{define_to_string_tag, install_global_ctor, install_methods, install_sym_getter};

pub(super) fn install_promise_builtins(rt: &mut Runtime, global: GcRef) {
    let prom_proto = rt.intrinsics.promise_proto;
    let prom_ctor = install_global_ctor(rt, global, PromiseFn::Ctor, prom_proto);
    rt.intrinsics.promise_ctor = prom_ctor;
    install_methods(
        rt,
        prom_ctor,
        &[
            PromiseFn::Resolve,
            PromiseFn::Reject,
            PromiseFn::All,
            PromiseFn::AllSettled,
            PromiseFn::Any,
            PromiseFn::Race,
            PromiseFn::WithResolvers,
            PromiseFn::Try,
        ],
    );
    install_sym_getter(rt, prom_ctor, SYM_WK_SPECIES, PromiseFn::Species);
    install_methods(
        rt,
        prom_proto,
        &[
            PromiseFn::ProtoThen,
            PromiseFn::ProtoCatch,
            PromiseFn::ProtoFinally,
        ],
    );
    define_to_string_tag(rt, prom_proto, "Promise");
}

pub(super) fn call_promise_native(
    rt: &mut Runtime,
    func: PromiseFn,
    this_arg: JsValue,
    args: &[JsValue],
    is_construct: bool,
) -> JsResult<JsValue> {
    let arg = |i: usize| args.get(i).copied().unwrap_or(JsValue::UNDEFINED);
    match func {
        PromiseFn::Ctor => {
            if !is_construct {
                rt.throw_type_error("Promise constructor cannot be invoked without 'new'");
                return Err(JsThrow);
            }
            let executor = arg(0);
            if !rt.is_callable(executor) {
                rt.throw_type_error("Promise resolver is not a function");
                return Err(JsThrow);
            }
            rt.root_push(executor)?;
            let p_ref = rt.alloc_promise(rt.intrinsics.promise_proto);
            let p_val = JsValue::from_object(p_ref);
            let (resolve_fn, reject_fn) = rt.create_resolving_functions(p_ref);
            rt.root_push_all(&[p_val, resolve_fn, reject_fn])?;
            if rt
                .call_value(executor, JsValue::UNDEFINED, &[resolve_fn, reject_fn])
                .is_err()
            {
                if rt.is_exiting() {
                    return Err(JsThrow);
                }
                let exc = rt.pending_exception;
                rt.pending_exception = JsValue::UNDEFINED;
                rt.call_value(reject_fn, JsValue::UNDEFINED, &[exc])?;
            }
            Ok(p_val)
        }
        PromiseFn::Resolve => rt.promise_resolve_ctor(this_arg, arg(0)),
        PromiseFn::Reject => {
            let (promise, _resolve, reject) = rt.new_promise_capability(this_arg)?;
            rt.root_push_all(&[promise, reject])?;
            rt.call_value(reject, JsValue::UNDEFINED, &[arg(0)])?;
            Ok(promise)
        }
        PromiseFn::Species => Ok(this_arg),
        PromiseFn::All => promise_all(rt, this_arg, arg(0)),
        PromiseFn::AllSettled => {
            promise_combinator(rt, this_arg, arg(0), CombinatorKind::AllSettled)
        }
        PromiseFn::Any => promise_combinator(rt, this_arg, arg(0), CombinatorKind::Any),
        PromiseFn::Race => promise_race(rt, this_arg, arg(0)),
        PromiseFn::WithResolvers => promise_with_resolvers(rt, this_arg),
        PromiseFn::Try => promise_try(rt, this_arg, args),
        PromiseFn::ProtoThen => {
            let Some(p_ref) = this_arg.as_object_ref() else {
                rt.throw_type_error("Promise.prototype.then requires a Promise");
                return Err(JsThrow);
            };
            let (is_promise, is_fast_builtin) = {
                let obj = rt.heap.get_object(p_ref);
                let is_p = matches!(obj.kind, ObjectKind::Promise(_));
                let fast = is_p
                    && obj.shape == crate::gc::ShapeTable::EMPTY
                    && obj.proto_raw == rt.fast_promise_proto;
                (is_p, fast)
            };
            if !is_promise {
                rt.throw_type_error("Promise.prototype.then requires a Promise");
                return Err(JsThrow);
            }
            if is_fast_builtin {
                let child_ref = rt.alloc_promise(rt.intrinsics.promise_proto);
                rt.perform_promise_then_target(
                    p_ref,
                    arg(0),
                    arg(1),
                    crate::gc::PromiseTarget::Direct(child_ref),
                );
                return Ok(JsValue::from_object(child_ref));
            }
            let species = rt.species_constructor(this_arg, rt.intrinsics.promise_ctor)?;
            if species.as_object_ref() == Some(rt.intrinsics.promise_ctor) {
                let child_ref = rt.alloc_promise(rt.intrinsics.promise_proto);
                rt.perform_promise_then_target(
                    p_ref,
                    arg(0),
                    arg(1),
                    crate::gc::PromiseTarget::Direct(child_ref),
                );
                return Ok(JsValue::from_object(child_ref));
            }
            let (child_val, resolve, reject) = rt.new_promise_capability(species)?;
            rt.perform_promise_then(p_ref, arg(0), arg(1), resolve, reject);
            Ok(child_val)
        }
        PromiseFn::ProtoCatch => {
            let then_fn = rt.get_property_sym(this_arg, SYM_THEN)?;
            rt.call_value(then_fn, this_arg, &[JsValue::UNDEFINED, arg(0)])
        }
        PromiseFn::ProtoFinally => {
            if !this_arg.is_object() {
                rt.throw_type_error("Promise.prototype.finally called on non-object");
                return Err(JsThrow);
            }
            let ctor = rt.species_constructor(this_arg, rt.intrinsics.promise_ctor)?;
            let on_finally = arg(0);
            rt.root_push(ctor)?;
            let (then_fin, catch_fin) = if !rt.is_callable(on_finally) {
                (on_finally, on_finally)
            } else {
                let tf =
                    JsValue::from_object(rt.alloc_promise_finally_thunk(on_finally, ctor, false));
                rt.root_push(tf)?;
                let cf =
                    JsValue::from_object(rt.alloc_promise_finally_thunk(on_finally, ctor, true));
                rt.root_push(cf)?;
                (tf, cf)
            };
            let then_fn = rt.get_property_sym(this_arg, SYM_THEN)?;
            rt.call_value(then_fn, this_arg, &[then_fin, catch_fin])
        }
    }
}

fn reject_promise_cap(
    rt: &mut Runtime,
    promise: JsValue,
    reject: JsValue,
    err: JsValue,
) -> JsResult<JsValue> {
    rt.call_value(reject, JsValue::UNDEFINED, &[err])?;
    Ok(promise)
}

fn promise_all(rt: &mut Runtime, ctor: JsValue, iterable: JsValue) -> JsResult<JsValue> {
    if !ctor.is_object() {
        rt.throw_type_error("Promise.all called on non-object");
        return Err(JsThrow);
    }
    let (promise, resolve, reject) = rt.new_promise_capability(ctor)?;
    rt.root_push_all(&[promise, resolve, reject])?;

    let resolve_sym = rt.interner.intern("resolve");
    let promise_resolve = match rt.get_property_sym(ctor, resolve_sym) {
        Ok(f) if rt.is_callable(f) => f,
        Ok(_) => {
            let err = rt.alloc_error(
                rt.intrinsics.type_error_proto,
                "TypeError",
                "Promise.resolve is not callable",
            );
            return reject_promise_cap(rt, promise, reject, err);
        }
        Err(JsThrow) => {
            let err = rt.pending_exception;
            rt.pending_exception = JsValue::UNDEFINED;
            return reject_promise_cap(rt, promise, reject, err);
        }
    };
    rt.root_push(promise_resolve)?;

    let (iter, next_fn) = match rt.get_iterator(iterable) {
        Ok(pair) => pair,
        Err(JsThrow) => {
            let err = rt.pending_exception;
            rt.pending_exception = JsValue::UNDEFINED;
            return reject_promise_cap(rt, promise, reject, err);
        }
    };
    rt.root_push_all(&[iter, next_fn])?;

    let values_val = rt.alloc_array(Vec::new());
    let values_ref = values_val.as_object_ref().unwrap();
    rt.root_push(values_val)?;
    let remaining_cell = rt.alloc_promise_all_counter(1);
    rt.root_push(JsValue::from_object(remaining_cell))?;

    let mut index = 0usize;
    loop {
        let step = match rt.iterator_step(iter, next_fn) {
            Ok(s) => s,
            Err(JsThrow) => {
                let err = rt.pending_exception;
                rt.pending_exception = JsValue::UNDEFINED;
                return reject_promise_cap(rt, promise, reject, err);
            }
        };
        let Some(next_val) = step else {
            let rem = match &mut rt.heap.get_object_mut(remaining_cell).kind {
                ObjectKind::PromiseAllCounter(c) => {
                    *c = c.saturating_sub(1);
                    *c
                }
                _ => 1,
            };
            if rem == 0 {
                rt.call_value(resolve, JsValue::UNDEFINED, &[values_val])?;
            }
            return Ok(promise);
        };
        if index >= MAX_ITER_ELEMS {
            let err = rt.alloc_error(
                rt.intrinsics.range_error_proto,
                "RangeError",
                "Promise.all iterable limit exceeded",
            );
            rt.pending_exception = err;
            let _ = rt.iterator_close(iter, true);
            let err = rt.pending_exception;
            rt.pending_exception = JsValue::UNDEFINED;
            return reject_promise_cap(rt, promise, reject, err);
        }

        if let ObjectKind::Array(elems) = &mut rt.heap.get_object_mut(values_ref).kind {
            elems.push(JsValue::UNDEFINED);
        }
        let next_promise = match rt.call_value(promise_resolve, ctor, &[next_val]) {
            Ok(p) => p,
            Err(JsThrow) => {
                let _ = rt.iterator_close(iter, true);
                let err = rt.pending_exception;
                rt.pending_exception = JsValue::UNDEFINED;
                return reject_promise_cap(rt, promise, reject, err);
            }
        };
        let iter_sp = rt.shadow.sp();
        rt.root_push(next_promise)?;
        let already_called = rt.alloc_bool_cell(false);
        let on_ful = rt.heap.alloc_object(JsObject::new_function(
            Some(rt.intrinsics.function_proto),
            JsFunction::PromiseAllElement(Box::new(crate::gc::PromiseAllElementData {
                values: values_ref,
                remaining_cell,
                index,
                resolve,
                already_called,
                mode: crate::gc::PromiseCombinatorMode::All,
            })),
        ));
        let on_ful_val = JsValue::from_object(on_ful);
        rt.root_push(on_ful_val)?;
        if let ObjectKind::PromiseAllCounter(c) = &mut rt.heap.get_object_mut(remaining_cell).kind {
            *c += 1;
        }
        let then_res = rt
            .get_property_sym(next_promise, SYM_THEN)
            .and_then(|then_fn| rt.call_value(then_fn, next_promise, &[on_ful_val, reject]));
        rt.shadow.pop_to(iter_sp);
        if then_res.is_err() {
            let _ = rt.iterator_close(iter, true);
            let err = rt.pending_exception;
            rt.pending_exception = JsValue::UNDEFINED;
            return reject_promise_cap(rt, promise, reject, err);
        }
        index += 1;
    }
}

fn promise_race(rt: &mut Runtime, ctor: JsValue, iterable: JsValue) -> JsResult<JsValue> {
    if !ctor.is_object() {
        rt.throw_type_error("Promise.race called on non-object");
        return Err(JsThrow);
    }
    let (promise, resolve, reject) = rt.new_promise_capability(ctor)?;
    rt.root_push_all(&[promise, resolve, reject])?;

    let resolve_sym = rt.interner.intern("resolve");
    let promise_resolve = match rt.get_property_sym(ctor, resolve_sym) {
        Ok(f) if rt.is_callable(f) => f,
        Ok(_) => {
            let err = rt.alloc_error(
                rt.intrinsics.type_error_proto,
                "TypeError",
                "Promise.resolve is not callable",
            );
            return reject_promise_cap(rt, promise, reject, err);
        }
        Err(JsThrow) => {
            let err = rt.pending_exception;
            rt.pending_exception = JsValue::UNDEFINED;
            return reject_promise_cap(rt, promise, reject, err);
        }
    };
    rt.root_push(promise_resolve)?;

    let (iter, next_fn) = match rt.get_iterator(iterable) {
        Ok(pair) => pair,
        Err(JsThrow) => {
            let err = rt.pending_exception;
            rt.pending_exception = JsValue::UNDEFINED;
            return reject_promise_cap(rt, promise, reject, err);
        }
    };
    rt.root_push_all(&[iter, next_fn])?;

    let mut count = 0usize;
    loop {
        let step = match rt.iterator_step(iter, next_fn) {
            Ok(s) => s,
            Err(JsThrow) => {
                let err = rt.pending_exception;
                rt.pending_exception = JsValue::UNDEFINED;
                return reject_promise_cap(rt, promise, reject, err);
            }
        };
        let Some(next_val) = step else {
            return Ok(promise);
        };
        if count >= MAX_ITER_ELEMS {
            let err = rt.alloc_error(
                rt.intrinsics.range_error_proto,
                "RangeError",
                "Promise.race iterable limit exceeded",
            );
            rt.pending_exception = err;
            let _ = rt.iterator_close(iter, true);
            let err = rt.pending_exception;
            rt.pending_exception = JsValue::UNDEFINED;
            return reject_promise_cap(rt, promise, reject, err);
        }
        count += 1;
        let next_promise = match rt.call_value(promise_resolve, ctor, &[next_val]) {
            Ok(p) => p,
            Err(JsThrow) => {
                let _ = rt.iterator_close(iter, true);
                let err = rt.pending_exception;
                rt.pending_exception = JsValue::UNDEFINED;
                return reject_promise_cap(rt, promise, reject, err);
            }
        };
        let iter_sp = rt.shadow.sp();
        rt.root_push(next_promise)?;
        let then_res = rt
            .get_property_sym(next_promise, SYM_THEN)
            .and_then(|then_fn| rt.call_value(then_fn, next_promise, &[resolve, reject]));
        rt.shadow.pop_to(iter_sp);
        if then_res.is_err() {
            let _ = rt.iterator_close(iter, true);
            let err = rt.pending_exception;
            rt.pending_exception = JsValue::UNDEFINED;
            return reject_promise_cap(rt, promise, reject, err);
        }
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum CombinatorKind {
    AllSettled,
    Any,
}

fn promise_combinator(
    rt: &mut Runtime,
    ctor: JsValue,
    iterable: JsValue,
    kind: CombinatorKind,
) -> JsResult<JsValue> {
    let label = match kind {
        CombinatorKind::AllSettled => "Promise.allSettled",
        CombinatorKind::Any => "Promise.any",
    };
    if !ctor.is_object() {
        rt.throw_type_error(&format!("{label} called on non-object"));
        return Err(JsThrow);
    }
    let (promise, resolve, reject) = rt.new_promise_capability(ctor)?;
    rt.root_push_all(&[promise, resolve, reject])?;

    let resolve_sym = rt.interner.intern("resolve");
    let promise_resolve = match rt.get_property_sym(ctor, resolve_sym) {
        Ok(f) if rt.is_callable(f) => f,
        Ok(_) => {
            let err = rt.alloc_error(
                rt.intrinsics.type_error_proto,
                "TypeError",
                "Promise.resolve is not callable",
            );
            return reject_promise_cap(rt, promise, reject, err);
        }
        Err(JsThrow) => {
            let err = rt.pending_exception;
            rt.pending_exception = JsValue::UNDEFINED;
            return reject_promise_cap(rt, promise, reject, err);
        }
    };
    rt.root_push(promise_resolve)?;

    let (iter, next_fn) = match rt.get_iterator(iterable) {
        Ok(pair) => pair,
        Err(JsThrow) => {
            let err = rt.pending_exception;
            rt.pending_exception = JsValue::UNDEFINED;
            return reject_promise_cap(rt, promise, reject, err);
        }
    };
    rt.root_push_all(&[iter, next_fn])?;

    let values_val = rt.alloc_array(Vec::new());
    let values_ref = values_val.as_object_ref().unwrap();
    let remaining_cell = rt.alloc_promise_all_counter(1);
    rt.root_push_all(&[values_val, JsValue::from_object(remaining_cell)])?;

    let mut index = 0usize;
    loop {
        let step = match rt.iterator_step(iter, next_fn) {
            Ok(s) => s,
            Err(JsThrow) => {
                let err = rt.pending_exception;
                rt.pending_exception = JsValue::UNDEFINED;
                return reject_promise_cap(rt, promise, reject, err);
            }
        };
        let Some(next_val) = step else {
            let rem = match &mut rt.heap.get_object_mut(remaining_cell).kind {
                ObjectKind::PromiseAllCounter(c) => {
                    *c = c.saturating_sub(1);
                    *c
                }
                _ => 1,
            };
            if rem == 0 {
                match kind {
                    CombinatorKind::AllSettled => {
                        rt.call_value(resolve, JsValue::UNDEFINED, &[values_val])?;
                    }
                    CombinatorKind::Any => {
                        let agg =
                            rt.alloc_aggregate_error(values_val, "All promises were rejected");
                        rt.call_value(reject, JsValue::UNDEFINED, &[agg])?;
                    }
                }
            }
            return Ok(promise);
        };
        if index >= MAX_ITER_ELEMS {
            let err = rt.alloc_error(
                rt.intrinsics.range_error_proto,
                "RangeError",
                &format!("{label} iterable limit exceeded"),
            );
            rt.pending_exception = err;
            let _ = rt.iterator_close(iter, true);
            let err = rt.pending_exception;
            rt.pending_exception = JsValue::UNDEFINED;
            return reject_promise_cap(rt, promise, reject, err);
        }

        if let ObjectKind::Array(elems) = &mut rt.heap.get_object_mut(values_ref).kind {
            elems.push(JsValue::UNDEFINED);
        }
        let next_promise = match rt.call_value(promise_resolve, ctor, &[next_val]) {
            Ok(p) => p,
            Err(JsThrow) => {
                let _ = rt.iterator_close(iter, true);
                let err = rt.pending_exception;
                rt.pending_exception = JsValue::UNDEFINED;
                return reject_promise_cap(rt, promise, reject, err);
            }
        };
        let iter_sp = rt.shadow.sp();
        rt.root_push(next_promise)?;
        let already_called = rt.alloc_bool_cell(false);
        if let ObjectKind::PromiseAllCounter(c) = &mut rt.heap.get_object_mut(remaining_cell).kind {
            *c += 1;
        }
        let (on_ful_val, on_rej_val) = match kind {
            CombinatorKind::AllSettled => {
                let on_ful = rt.heap.alloc_object(JsObject::new_function(
                    Some(rt.intrinsics.function_proto),
                    JsFunction::PromiseAllElement(Box::new(crate::gc::PromiseAllElementData {
                        values: values_ref,
                        remaining_cell,
                        index,
                        resolve,
                        already_called,
                        mode: PromiseCombinatorMode::AllSettledFulfill,
                    })),
                ));
                let on_rej = rt.heap.alloc_object(JsObject::new_function(
                    Some(rt.intrinsics.function_proto),
                    JsFunction::PromiseAllElement(Box::new(crate::gc::PromiseAllElementData {
                        values: values_ref,
                        remaining_cell,
                        index,
                        resolve,
                        already_called,
                        mode: PromiseCombinatorMode::AllSettledReject,
                    })),
                ));
                (JsValue::from_object(on_ful), JsValue::from_object(on_rej))
            }
            CombinatorKind::Any => {
                let on_rej = rt.heap.alloc_object(JsObject::new_function(
                    Some(rt.intrinsics.function_proto),
                    JsFunction::PromiseAllElement(Box::new(crate::gc::PromiseAllElementData {
                        values: values_ref,
                        remaining_cell,
                        index,
                        resolve: reject,
                        already_called,
                        mode: PromiseCombinatorMode::AnyReject,
                    })),
                ));
                (resolve, JsValue::from_object(on_rej))
            }
        };
        rt.root_push_all(&[on_ful_val, on_rej_val])?;
        let then_res = rt
            .get_property_sym(next_promise, SYM_THEN)
            .and_then(|then_fn| rt.call_value(then_fn, next_promise, &[on_ful_val, on_rej_val]));
        rt.shadow.pop_to(iter_sp);
        if then_res.is_err() {
            let _ = rt.iterator_close(iter, true);
            let err = rt.pending_exception;
            rt.pending_exception = JsValue::UNDEFINED;
            return reject_promise_cap(rt, promise, reject, err);
        }
        index += 1;
    }
}

/// ES2024 `Promise.withResolvers()`.
fn promise_with_resolvers(rt: &mut Runtime, ctor: JsValue) -> JsResult<JsValue> {
    let (promise, resolve, reject) = rt.new_promise_capability(ctor)?;
    rt.root_push_all(&[promise, resolve, reject])?;
    let obj = rt.alloc_ordinary_object();
    let obj_ref = obj.as_object_ref().unwrap();
    let sym_promise = rt.interner.intern("promise");
    let sym_resolve = rt.interner.intern("resolve");
    let sym_reject = rt.interner.intern("reject");
    rt.define_own_data_property(obj_ref, sym_promise, promise, PropertyAttrs::DATA_DEFAULT);
    rt.define_own_data_property(obj_ref, sym_resolve, resolve, PropertyAttrs::DATA_DEFAULT);
    rt.define_own_data_property(obj_ref, sym_reject, reject, PropertyAttrs::DATA_DEFAULT);
    Ok(obj)
}

/// ES2025 `Promise.try(callbackfn, ...args)`.
fn promise_try(rt: &mut Runtime, ctor: JsValue, args: &[JsValue]) -> JsResult<JsValue> {
    if !ctor.is_object() {
        rt.throw_type_error("Promise.try called on non-object");
        return Err(JsThrow);
    }
    let (promise, resolve, reject) = rt.new_promise_capability(ctor)?;
    rt.root_push_all(&[promise, resolve, reject])?;
    let cb = args.first().copied().unwrap_or(JsValue::UNDEFINED);
    let cb_args = if args.len() > 1 { &args[1..] } else { &[] };
    match rt.call_value(cb, JsValue::UNDEFINED, cb_args) {
        Ok(val) => {
            rt.call_value(resolve, JsValue::UNDEFINED, &[val])?;
            Ok(promise)
        }
        Err(JsThrow) => {
            let err = rt.pending_exception;
            rt.pending_exception = JsValue::UNDEFINED;
            reject_promise_cap(rt, promise, reject, err)
        }
    }
}
