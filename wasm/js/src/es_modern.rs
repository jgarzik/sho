//! ES2020–ES2025 standard built-ins:
//! - `Error` `cause` option, `Error.isError`, and `AggregateError`
//! - `Promise.{allSettled, any, withResolvers, try}`
//! - `Object.groupBy` and `Map.groupBy`
//! - ES2025 `Set.prototype` set-algebra methods (`union`, `intersection`,
//!   `difference`, `symmetricDifference`, `isSubsetOf`, `isSupersetOf`,
//!   `isDisjointFrom`)
//! - ES2025 `Iterator` constructor, `Iterator.from`, and `Iterator.prototype`
//!   lazy & eager helpers (`map`, `filter`, `take`, `drop`, `flatMap`, `reduce`,
//!   `toArray`, `forEach`, `some`, `every`, `find`).

use crate::builtins::{map_get, map_set, set_add, set_delete, set_has};
use crate::gc::{
    IteratorHelperData, IteratorHelperKind, IteratorHelperState, JsFunction, JsObject, ObjectKind,
    PromiseCombinatorMode, PropertyAttrs,
};
use crate::intern::{
    SYM_CONSTRUCTOR, SYM_MESSAGE, SYM_NEXT, SYM_THEN, SYM_WK_ITERATOR, SYM_WK_TO_STRING_TAG,
};
use crate::runtime::Runtime;
use crate::value::{GcRef, JsResult, JsThrow, JsValue, to_integer_or_infinity};

const MAX_ITER_ELEMS: usize = 1_000_000;

// ---------------------------------------------------------------------------
// Error cause, Error.isError, AggregateError
// ---------------------------------------------------------------------------

/// ECMA-262 20.5.8.1 `InstallErrorCause(O, options)`.
pub fn install_error_cause(rt: &mut Runtime, err_ref: GcRef, options: JsValue) -> JsResult<()> {
    if !options.is_object() {
        return Ok(());
    }
    let sym_cause = rt.interner.intern("cause");
    let saved = rt.shadow.sp();
    if rt.shadow.push(JsValue::from_object(err_ref)).is_none() || rt.shadow.push(options).is_none()
    {
        rt.shadow.pop_to(saved);
        rt.throw_range_error("Maximum call stack size exceeded");
        return Err(JsThrow);
    }
    let res = (|| -> JsResult<()> {
        let opt_ref = options.as_object_ref().unwrap();
        if crate::proxy::mop_has_property(rt, opt_ref, sym_cause)? {
            let cause = rt.get_property_sym(options, sym_cause)?;
            rt.define_own_data_property(err_ref, sym_cause, cause, PropertyAttrs::METHOD_DEFAULT);
        }
        Ok(())
    })();
    rt.shadow.pop_to(saved);
    res
}

/// ECMA-262 `Error` / native error constructor with optional `options.cause`.
pub fn make_error_instance(
    rt: &mut Runtime,
    proto: GcRef,
    name: &str,
    msg_arg: JsValue,
    options_arg: JsValue,
) -> JsResult<JsValue> {
    let saved = rt.shadow.sp();
    if rt.shadow.push(msg_arg).is_none() || rt.shadow.push(options_arg).is_none() {
        rt.shadow.pop_to(saved);
        rt.throw_range_error("Maximum call stack size exceeded");
        return Err(JsThrow);
    }
    let res = (|| -> JsResult<JsValue> {
        let name_sym = rt.interner.intern(name);
        let mut obj = JsObject::new_ordinary(Some(proto));
        obj.kind = ObjectKind::Error { name: name_sym };
        let err_ref = rt.heap.alloc_object(obj);
        let err_val = JsValue::from_object(err_ref);
        if rt.shadow.push(err_val).is_none() {
            rt.throw_range_error("Maximum call stack size exceeded");
            return Err(JsThrow);
        }
        if !msg_arg.is_undefined() {
            let msg = rt.to_string_rust(msg_arg)?;
            let msg_val = rt.alloc_string(msg);
            rt.define_own_data_property(
                err_ref,
                SYM_MESSAGE,
                msg_val,
                PropertyAttrs::METHOD_DEFAULT,
            );
        }
        install_error_cause(rt, err_ref, options_arg)?;
        Ok(err_val)
    })();
    rt.shadow.pop_to(saved);
    res
}

/// ECMA-262 20.5.7.1.1 `AggregateError(errors, message [, options])`.
pub fn aggregate_error_ctor(rt: &mut Runtime, args: &[JsValue]) -> JsResult<JsValue> {
    let errors_arg = args.first().copied().unwrap_or(JsValue::UNDEFINED);
    let msg_arg = args.get(1).copied().unwrap_or(JsValue::UNDEFINED);
    let options_arg = args.get(2).copied().unwrap_or(JsValue::UNDEFINED);

    let saved = rt.shadow.sp();
    if rt.shadow.push(errors_arg).is_none()
        || rt.shadow.push(msg_arg).is_none()
        || rt.shadow.push(options_arg).is_none()
    {
        rt.shadow.pop_to(saved);
        rt.throw_range_error("Maximum call stack size exceeded");
        return Err(JsThrow);
    }
    let res = (|| -> JsResult<JsValue> {
        let name_sym = rt.interner.intern("AggregateError");
        let mut obj = JsObject::new_ordinary(Some(rt.intrinsics.aggregate_error_proto));
        obj.kind = ObjectKind::Error { name: name_sym };
        let err_ref = rt.heap.alloc_object(obj);
        let err_val = JsValue::from_object(err_ref);
        if rt.shadow.push(err_val).is_none() {
            rt.throw_range_error("Maximum call stack size exceeded");
            return Err(JsThrow);
        }
        if !msg_arg.is_undefined() {
            let msg = rt.to_string_rust(msg_arg)?;
            let msg_val = rt.alloc_string(msg);
            rt.define_own_data_property(
                err_ref,
                SYM_MESSAGE,
                msg_val,
                PropertyAttrs::METHOD_DEFAULT,
            );
        }
        install_error_cause(rt, err_ref, options_arg)?;
        let (iter, next_fn) = rt.get_iterator(errors_arg)?;
        if rt.shadow.push(iter).is_none() || rt.shadow.push(next_fn).is_none() {
            rt.throw_range_error("Maximum call stack size exceeded");
            return Err(JsThrow);
        }
        let errors_arr = rt.alloc_array(Vec::new());
        let arr_ref = errors_arr.as_object_ref().unwrap();
        if rt.shadow.push(errors_arr).is_none() {
            rt.throw_range_error("Maximum call stack size exceeded");
            return Err(JsThrow);
        }
        let mut count = 0usize;
        while let Some(item) = rt.iterator_step(iter, next_fn)? {
            if count >= MAX_ITER_ELEMS {
                let _ = rt.iterator_close(iter, true);
                rt.throw_range_error("AggregateError errors iterable limit exceeded");
                return Err(JsThrow);
            }
            if let ObjectKind::Array(elems) = &mut rt.heap.get_object_mut(arr_ref).kind {
                elems.push(item);
            }
            rt.heap.charge_bytes(8);
            count += 1;
        }
        let sym_errors = rt.interner.intern("errors");
        rt.define_own_data_property(
            err_ref,
            sym_errors,
            errors_arr,
            PropertyAttrs::METHOD_DEFAULT,
        );
        Ok(err_val)
    })();
    rt.shadow.pop_to(saved);
    res
}

/// ES2025 `Error.isError(arg)` — checks `[[ErrorData]]` internal slot (never unwraps Proxy).
pub fn error_is_error(rt: &Runtime, val: JsValue) -> JsValue {
    let is_err = val
        .as_object_ref()
        .is_some_and(|r| matches!(rt.heap.get_object(r).kind, ObjectKind::Error { .. }));
    JsValue::from_bool(is_err)
}

// ---------------------------------------------------------------------------
// Object.groupBy / Map.groupBy (ES2024)
// ---------------------------------------------------------------------------

pub fn object_group_by(rt: &mut Runtime, items: JsValue, callbackfn: JsValue) -> JsResult<JsValue> {
    if items.is_nullish() {
        rt.throw_type_error("Object.groupBy called on null or undefined");
        return Err(JsThrow);
    }
    if !rt.is_callable(callbackfn) {
        rt.throw_type_error("Object.groupBy callback is not a function");
        return Err(JsThrow);
    }
    let saved = rt.shadow.sp();
    if rt.shadow.push(items).is_none() || rt.shadow.push(callbackfn).is_none() {
        rt.shadow.pop_to(saved);
        rt.throw_range_error("Maximum call stack size exceeded");
        return Err(JsThrow);
    }
    let res = (|| -> JsResult<JsValue> {
        let (iter, next_fn) = rt.get_iterator(items)?;
        if rt.shadow.push(iter).is_none() || rt.shadow.push(next_fn).is_none() {
            rt.throw_range_error("Maximum call stack size exceeded");
            return Err(JsThrow);
        }
        let out_ref = rt.alloc_object_with_proto(None);
        let out_val = JsValue::from_object(out_ref);
        if rt.shadow.push(out_val).is_none() {
            rt.throw_range_error("Maximum call stack size exceeded");
            return Err(JsThrow);
        }
        let mut k = 0usize;
        while let Some(val) = rt.iterator_step(iter, next_fn)? {
            if k >= MAX_ITER_ELEMS {
                let _ = rt.iterator_close(iter, true);
                rt.throw_range_error("Object.groupBy iterable limit exceeded");
                return Err(JsThrow);
            }
            let step_sp = rt.shadow.sp();
            if rt.shadow.push(val).is_none() {
                let _ = rt.iterator_close(iter, true);
                rt.throw_range_error("Maximum call stack size exceeded");
                return Err(JsThrow);
            }
            let key_res = rt
                .call_value(
                    callbackfn,
                    JsValue::UNDEFINED,
                    &[val, JsValue::from_number(k as f64)],
                )
                .and_then(|raw_key| rt.to_property_key(raw_key));
            let sym = match key_res {
                Ok(s) => s,
                Err(JsThrow) => {
                    rt.shadow.pop_to(step_sp);
                    let _ = rt.iterator_close(iter, true);
                    return Err(JsThrow);
                }
            };
            let existing = rt.get_property_sym(out_val, sym)?;
            let bucket_ref = if let Some(b) = existing.as_object_ref() {
                b
            } else {
                let arr = rt.alloc_array(Vec::new());
                let arr_ref = arr.as_object_ref().unwrap();
                rt.define_own_data_property(out_ref, sym, arr, PropertyAttrs::DATA_DEFAULT);
                arr_ref
            };
            if let ObjectKind::Array(elems) = &mut rt.heap.get_object_mut(bucket_ref).kind {
                elems.push(val);
            }
            rt.heap.charge_bytes(8);
            rt.shadow.pop_to(step_sp);
            k += 1;
        }
        Ok(out_val)
    })();
    rt.shadow.pop_to(saved);
    res
}

pub fn map_group_by(rt: &mut Runtime, items: JsValue, callbackfn: JsValue) -> JsResult<JsValue> {
    if items.is_nullish() {
        rt.throw_type_error("Map.groupBy called on null or undefined");
        return Err(JsThrow);
    }
    if !rt.is_callable(callbackfn) {
        rt.throw_type_error("Map.groupBy callback is not a function");
        return Err(JsThrow);
    }
    let saved = rt.shadow.sp();
    if rt.shadow.push(items).is_none() || rt.shadow.push(callbackfn).is_none() {
        rt.shadow.pop_to(saved);
        rt.throw_range_error("Maximum call stack size exceeded");
        return Err(JsThrow);
    }
    let res = (|| -> JsResult<JsValue> {
        let (iter, next_fn) = rt.get_iterator(items)?;
        if rt.shadow.push(iter).is_none() || rt.shadow.push(next_fn).is_none() {
            rt.throw_range_error("Maximum call stack size exceeded");
            return Err(JsThrow);
        }
        let mut map_obj = JsObject::new_ordinary(Some(rt.intrinsics.map_proto));
        map_obj.kind = ObjectKind::Map(Box::default());
        let map_ref = rt.heap.alloc_object(map_obj);
        let map_val = JsValue::from_object(map_ref);
        if rt.shadow.push(map_val).is_none() {
            rt.throw_range_error("Maximum call stack size exceeded");
            return Err(JsThrow);
        }
        let mut k = 0usize;
        while let Some(val) = rt.iterator_step(iter, next_fn)? {
            if k >= MAX_ITER_ELEMS {
                let _ = rt.iterator_close(iter, true);
                rt.throw_range_error("Map.groupBy iterable limit exceeded");
                return Err(JsThrow);
            }
            let step_sp = rt.shadow.sp();
            if rt.shadow.push(val).is_none() {
                let _ = rt.iterator_close(iter, true);
                rt.throw_range_error("Maximum call stack size exceeded");
                return Err(JsThrow);
            }
            let key = match rt.call_value(
                callbackfn,
                JsValue::UNDEFINED,
                &[val, JsValue::from_number(k as f64)],
            ) {
                Ok(mut raw_key) => {
                    if let Some(n) = raw_key.as_number()
                        && n == 0.0
                    {
                        raw_key = JsValue::from_number(0.0);
                    }
                    raw_key
                }
                Err(JsThrow) => {
                    rt.shadow.pop_to(step_sp);
                    let _ = rt.iterator_close(iter, true);
                    return Err(JsThrow);
                }
            };
            if rt.shadow.push(key).is_none() {
                rt.shadow.pop_to(step_sp);
                let _ = rt.iterator_close(iter, true);
                rt.throw_range_error("Maximum call stack size exceeded");
                return Err(JsThrow);
            }
            let bucket_ref =
                if let Some(b) = map_get(rt, map_ref, key).and_then(|v| v.as_object_ref()) {
                    b
                } else {
                    let arr = rt.alloc_array(Vec::new());
                    let arr_ref = arr.as_object_ref().unwrap();
                    map_set(rt, map_ref, key, arr);
                    arr_ref
                };
            if let ObjectKind::Array(elems) = &mut rt.heap.get_object_mut(bucket_ref).kind {
                elems.push(val);
            }
            rt.heap.charge_bytes(8);
            rt.shadow.pop_to(step_sp);
            k += 1;
        }
        Ok(map_val)
    })();
    rt.shadow.pop_to(saved);
    res
}

// ---------------------------------------------------------------------------
// Promise.allSettled / Promise.any / Promise.withResolvers / Promise.try
// ---------------------------------------------------------------------------

fn reject_cap(
    rt: &mut Runtime,
    promise: JsValue,
    reject: JsValue,
    err: JsValue,
    saved_sp: usize,
) -> JsResult<JsValue> {
    let call_res = rt.call_value(reject, JsValue::UNDEFINED, &[err]);
    rt.shadow.pop_to(saved_sp);
    call_res?;
    Ok(promise)
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub enum CombinatorKind {
    AllSettled,
    Any,
}

pub fn promise_combinator(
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
    let saved_sp = rt.shadow.sp();
    if rt.shadow.push(promise).is_none()
        || rt.shadow.push(resolve).is_none()
        || rt.shadow.push(reject).is_none()
    {
        rt.shadow.pop_to(saved_sp);
        rt.throw_range_error("Maximum call stack size exceeded");
        return Err(JsThrow);
    }

    let resolve_sym = rt.interner.intern("resolve");
    let promise_resolve = match rt.get_property_sym(ctor, resolve_sym) {
        Ok(f) if rt.is_callable(f) => f,
        Ok(_) => {
            let err = rt.alloc_error(
                rt.intrinsics.type_error_proto,
                "TypeError",
                "Promise.resolve is not callable",
            );
            return reject_cap(rt, promise, reject, err, saved_sp);
        }
        Err(JsThrow) => {
            let err = rt.pending_exception;
            rt.pending_exception = JsValue::UNDEFINED;
            return reject_cap(rt, promise, reject, err, saved_sp);
        }
    };
    if rt.shadow.push(promise_resolve).is_none() {
        rt.shadow.pop_to(saved_sp);
        rt.throw_range_error("Maximum call stack size exceeded");
        return Err(JsThrow);
    }

    let (iter, next_fn) = match rt.get_iterator(iterable) {
        Ok(pair) => pair,
        Err(JsThrow) => {
            let err = rt.pending_exception;
            rt.pending_exception = JsValue::UNDEFINED;
            return reject_cap(rt, promise, reject, err, saved_sp);
        }
    };
    if rt.shadow.push(iter).is_none() || rt.shadow.push(next_fn).is_none() {
        rt.shadow.pop_to(saved_sp);
        rt.throw_range_error("Maximum call stack size exceeded");
        return Err(JsThrow);
    }

    let values_val = rt.alloc_array(Vec::new());
    let values_ref = values_val.as_object_ref().unwrap();
    let remaining_cell = rt.alloc_promise_all_counter(1);
    if rt.shadow.push(values_val).is_none()
        || rt
            .shadow
            .push(JsValue::from_object(remaining_cell))
            .is_none()
    {
        rt.shadow.pop_to(saved_sp);
        rt.throw_range_error("Maximum call stack size exceeded");
        return Err(JsThrow);
    }

    let mut index = 0usize;
    loop {
        let step = match rt.iterator_step(iter, next_fn) {
            Ok(s) => s,
            Err(JsThrow) => {
                let err = rt.pending_exception;
                rt.pending_exception = JsValue::UNDEFINED;
                return reject_cap(rt, promise, reject, err, saved_sp);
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
                let res = match kind {
                    CombinatorKind::AllSettled => {
                        rt.call_value(resolve, JsValue::UNDEFINED, &[values_val])
                    }
                    CombinatorKind::Any => {
                        let agg =
                            rt.alloc_aggregate_error(values_val, "All promises were rejected");
                        rt.call_value(reject, JsValue::UNDEFINED, &[agg])
                    }
                };
                rt.shadow.pop_to(saved_sp);
                res?;
                return Ok(promise);
            }
            rt.shadow.pop_to(saved_sp);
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
            return reject_cap(rt, promise, reject, err, saved_sp);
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
                return reject_cap(rt, promise, reject, err, saved_sp);
            }
        };
        let iter_sp = rt.shadow.sp();
        if rt.shadow.push(next_promise).is_none() {
            rt.shadow.pop_to(saved_sp);
            rt.throw_range_error("Maximum call stack size exceeded");
            return Err(JsThrow);
        }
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
        if rt.shadow.push(on_ful_val).is_none() || rt.shadow.push(on_rej_val).is_none() {
            rt.shadow.pop_to(saved_sp);
            rt.throw_range_error("Maximum call stack size exceeded");
            return Err(JsThrow);
        }
        let then_res = rt
            .get_property_sym(next_promise, SYM_THEN)
            .and_then(|then_fn| rt.call_value(then_fn, next_promise, &[on_ful_val, on_rej_val]));
        rt.shadow.pop_to(iter_sp);
        if then_res.is_err() {
            let _ = rt.iterator_close(iter, true);
            let err = rt.pending_exception;
            rt.pending_exception = JsValue::UNDEFINED;
            return reject_cap(rt, promise, reject, err, saved_sp);
        }
        index += 1;
    }
}

/// ES2024 `Promise.withResolvers()`.
pub fn promise_with_resolvers(rt: &mut Runtime, ctor: JsValue) -> JsResult<JsValue> {
    let (promise, resolve, reject) = rt.new_promise_capability(ctor)?;
    let saved = rt.shadow.sp();
    if rt.shadow.push(promise).is_none()
        || rt.shadow.push(resolve).is_none()
        || rt.shadow.push(reject).is_none()
    {
        rt.shadow.pop_to(saved);
        rt.throw_range_error("Maximum call stack size exceeded");
        return Err(JsThrow);
    }
    let obj = rt.alloc_ordinary_object();
    let obj_ref = obj.as_object_ref().unwrap();
    let sym_promise = rt.interner.intern("promise");
    let sym_resolve = rt.interner.intern("resolve");
    let sym_reject = rt.interner.intern("reject");
    rt.define_own_data_property(obj_ref, sym_promise, promise, PropertyAttrs::DATA_DEFAULT);
    rt.define_own_data_property(obj_ref, sym_resolve, resolve, PropertyAttrs::DATA_DEFAULT);
    rt.define_own_data_property(obj_ref, sym_reject, reject, PropertyAttrs::DATA_DEFAULT);
    rt.shadow.pop_to(saved);
    Ok(obj)
}

/// ES2025 `Promise.try(callbackfn, ...args)`.
pub fn promise_try(rt: &mut Runtime, ctor: JsValue, args: &[JsValue]) -> JsResult<JsValue> {
    if !ctor.is_object() {
        rt.throw_type_error("Promise.try called on non-object");
        return Err(JsThrow);
    }
    let (promise, resolve, reject) = rt.new_promise_capability(ctor)?;
    let saved = rt.shadow.sp();
    if rt.shadow.push(promise).is_none()
        || rt.shadow.push(resolve).is_none()
        || rt.shadow.push(reject).is_none()
    {
        rt.shadow.pop_to(saved);
        rt.throw_range_error("Maximum call stack size exceeded");
        return Err(JsThrow);
    }
    let cb = args.first().copied().unwrap_or(JsValue::UNDEFINED);
    let cb_args = if args.len() > 1 { &args[1..] } else { &[] };
    match rt.call_value(cb, JsValue::UNDEFINED, cb_args) {
        Ok(val) => {
            let res = rt.call_value(resolve, JsValue::UNDEFINED, &[val]);
            rt.shadow.pop_to(saved);
            res?;
            Ok(promise)
        }
        Err(JsThrow) => {
            let err = rt.pending_exception;
            rt.pending_exception = JsValue::UNDEFINED;
            reject_cap(rt, promise, reject, err, saved)
        }
    }
}

// ---------------------------------------------------------------------------
// ES2025 Set.prototype methods
// ---------------------------------------------------------------------------

struct SetRecord {
    set_obj: JsValue,
    size: f64,
    has: JsValue,
    keys: JsValue,
}

fn require_set_receiver(rt: &mut Runtime, this_arg: JsValue, method: &str) -> JsResult<GcRef> {
    let Some(r) = this_arg.as_object_ref() else {
        rt.throw_type_error(&format!("Set.prototype.{method} requires Set"));
        return Err(JsThrow);
    };
    if !matches!(rt.heap.get_object(r).kind, ObjectKind::Set(_)) {
        rt.throw_type_error(&format!("Set.prototype.{method} requires Set"));
        return Err(JsThrow);
    }
    Ok(r)
}

/// ECMA-262 `GetSetRecord(obj)`.
fn get_set_record(rt: &mut Runtime, obj: JsValue) -> JsResult<SetRecord> {
    if !obj.is_object() {
        rt.throw_type_error("Set method argument must be an object");
        return Err(JsThrow);
    }
    let sym_size = rt.interner.intern("size");
    let raw_size = rt.get_property_sym(obj, sym_size)?;
    let num_size = rt.to_number(raw_size)?;
    if num_size.is_nan() {
        rt.throw_type_error("Set-like object size is NaN");
        return Err(JsThrow);
    }
    let int_size = to_integer_or_infinity(num_size);
    if int_size < 0.0 {
        rt.throw_range_error("Set-like object size must be non-negative");
        return Err(JsThrow);
    }
    let sym_has = rt.interner.intern("has");
    let has = rt.get_property_sym(obj, sym_has)?;
    if !rt.is_callable(has) {
        rt.throw_type_error("Set-like object has is not callable");
        return Err(JsThrow);
    }
    let saved = rt.shadow.sp();
    if rt.shadow.push(has).is_none() {
        rt.throw_range_error("Maximum call stack size exceeded");
        return Err(JsThrow);
    }
    let sym_keys = rt.interner.intern("keys");
    let keys = match rt.get_property_sym(obj, sym_keys) {
        Ok(k) => k,
        Err(e) => {
            rt.shadow.pop_to(saved);
            return Err(e);
        }
    };
    rt.shadow.pop_to(saved);
    if !rt.is_callable(keys) {
        rt.throw_type_error("Set-like object keys is not callable");
        return Err(JsThrow);
    }
    Ok(SetRecord {
        set_obj: obj,
        size: int_size,
        has,
        keys,
    })
}

fn get_keys_iterator(rt: &mut Runtime, rec: &SetRecord) -> JsResult<(JsValue, JsValue)> {
    let iter = rt.call_value(rec.keys, rec.set_obj, &[])?;
    if !iter.is_object() {
        rt.throw_type_error("Set-like keys() did not return an object");
        return Err(JsThrow);
    }
    let saved = rt.shadow.sp();
    if rt.shadow.push(iter).is_none() {
        rt.throw_range_error("Maximum call stack size exceeded");
        return Err(JsThrow);
    }
    let next_fn = rt.get_property_sym(iter, SYM_NEXT);
    rt.shadow.pop_to(saved);
    Ok((iter, next_fn?))
}

fn alloc_empty_set(rt: &mut Runtime) -> GcRef {
    let mut obj = JsObject::new_ordinary(Some(rt.intrinsics.set_proto));
    obj.kind = ObjectKind::Set(Box::default());
    rt.heap.alloc_object(obj)
}

fn clone_set(rt: &mut Runtime, src: GcRef) -> GcRef {
    let items: Vec<JsValue> = match &rt.heap.get_object(src).kind {
        ObjectKind::Set(s) => s.entries.iter().filter_map(|e| *e).collect(),
        _ => Vec::new(),
    };
    let dst = alloc_empty_set(rt);
    for v in items {
        set_add(rt, dst, v);
    }
    dst
}

fn set_live_len(rt: &Runtime, r: GcRef) -> usize {
    match &rt.heap.get_object(r).kind {
        ObjectKind::Set(s) => s.live_len,
        _ => 0,
    }
}

fn set_next_entry(rt: &Runtime, r: GcRef, mut idx: usize) -> Option<(usize, JsValue)> {
    if let ObjectKind::Set(s) = &rt.heap.get_object(r).kind {
        while idx < s.entries.len() {
            if let Some(v) = s.entries[idx] {
                return Some((idx + 1, v));
            }
            idx += 1;
        }
    }
    None
}

struct SetIterGuard {
    set_ref: GcRef,
}

impl SetIterGuard {
    fn enter(rt: &mut Runtime, set_ref: GcRef) -> Self {
        if let ObjectKind::Set(s) = &mut rt.heap.get_object_mut(set_ref).kind {
            s.iter_depth = s.iter_depth.saturating_add(1);
        }
        Self { set_ref }
    }

    fn leave(self, rt: &mut Runtime) {
        if let ObjectKind::Set(s) = &mut rt.heap.get_object_mut(self.set_ref).kind {
            s.iter_depth = s.iter_depth.saturating_sub(1);
        }
    }
}

pub fn set_proto_union(rt: &mut Runtime, this_arg: JsValue, other: JsValue) -> JsResult<JsValue> {
    let this_ref = require_set_receiver(rt, this_arg, "union")?;
    let rec = get_set_record(rt, other)?;
    let saved = rt.shadow.sp();
    if rt.shadow.push(this_arg).is_none()
        || rt.shadow.push(rec.set_obj).is_none()
        || rt.shadow.push(rec.has).is_none()
        || rt.shadow.push(rec.keys).is_none()
    {
        rt.shadow.pop_to(saved);
        rt.throw_range_error("Maximum call stack size exceeded");
        return Err(JsThrow);
    }
    let res = (|| -> JsResult<JsValue> {
        let (iter, next_fn) = get_keys_iterator(rt, &rec)?;
        if rt.shadow.push(iter).is_none() || rt.shadow.push(next_fn).is_none() {
            rt.throw_range_error("Maximum call stack size exceeded");
            return Err(JsThrow);
        }
        let result_ref = clone_set(rt, this_ref);
        let result_val = JsValue::from_object(result_ref);
        if rt.shadow.push(result_val).is_none() {
            rt.throw_range_error("Maximum call stack size exceeded");
            return Err(JsThrow);
        }
        let mut count = 0usize;
        while let Some(v) = rt.iterator_step(iter, next_fn)? {
            if count >= MAX_ITER_ELEMS {
                let _ = rt.iterator_close(iter, true);
                rt.throw_range_error("Set.prototype.union iterable limit exceeded");
                return Err(JsThrow);
            }
            set_add(rt, result_ref, v);
            count += 1;
        }
        Ok(result_val)
    })();
    rt.shadow.pop_to(saved);
    res
}

pub fn set_proto_intersection(
    rt: &mut Runtime,
    this_arg: JsValue,
    other: JsValue,
) -> JsResult<JsValue> {
    let this_ref = require_set_receiver(rt, this_arg, "intersection")?;
    let rec = get_set_record(rt, other)?;
    let saved = rt.shadow.sp();
    if rt.shadow.push(this_arg).is_none()
        || rt.shadow.push(rec.set_obj).is_none()
        || rt.shadow.push(rec.has).is_none()
        || rt.shadow.push(rec.keys).is_none()
    {
        rt.shadow.pop_to(saved);
        rt.throw_range_error("Maximum call stack size exceeded");
        return Err(JsThrow);
    }
    let res = (|| -> JsResult<JsValue> {
        let result_ref = alloc_empty_set(rt);
        let result_val = JsValue::from_object(result_ref);
        if rt.shadow.push(result_val).is_none() {
            rt.throw_range_error("Maximum call stack size exceeded");
            return Err(JsThrow);
        }
        if (set_live_len(rt, this_ref) as f64) <= rec.size {
            let guard = SetIterGuard::enter(rt, this_ref);
            let mut idx = 0usize;
            let mut loop_res = Ok(());
            while let Some((next_idx, e)) = set_next_entry(rt, this_ref, idx) {
                idx = next_idx;
                let step_sp = rt.shadow.sp();
                if rt.root_push(e).is_err() {
                    loop_res = Err(JsThrow);
                    break;
                }
                match rt.call_value(rec.has, rec.set_obj, &[e]) {
                    Ok(in_other) => {
                        if rt.to_boolean(in_other) && set_has(rt, this_ref, e) {
                            set_add(rt, result_ref, e);
                        }
                    }
                    Err(JsThrow) => {
                        rt.shadow.pop_to(step_sp);
                        loop_res = Err(JsThrow);
                        break;
                    }
                }
                rt.shadow.pop_to(step_sp);
            }
            guard.leave(rt);
            loop_res?;
        } else {
            let (iter, next_fn) = get_keys_iterator(rt, &rec)?;
            if rt.shadow.push(iter).is_none() || rt.shadow.push(next_fn).is_none() {
                rt.throw_range_error("Maximum call stack size exceeded");
                return Err(JsThrow);
            }
            let mut count = 0usize;
            while let Some(e) = rt.iterator_step(iter, next_fn)? {
                if count >= MAX_ITER_ELEMS {
                    let _ = rt.iterator_close(iter, true);
                    rt.throw_range_error("Set.prototype.intersection iterable limit exceeded");
                    return Err(JsThrow);
                }
                if set_has(rt, this_ref, e) {
                    set_add(rt, result_ref, e);
                }
                count += 1;
            }
        }
        Ok(result_val)
    })();
    rt.shadow.pop_to(saved);
    res
}

pub fn set_proto_difference(
    rt: &mut Runtime,
    this_arg: JsValue,
    other: JsValue,
) -> JsResult<JsValue> {
    let this_ref = require_set_receiver(rt, this_arg, "difference")?;
    let rec = get_set_record(rt, other)?;
    let saved = rt.shadow.sp();
    if rt.shadow.push(this_arg).is_none()
        || rt.shadow.push(rec.set_obj).is_none()
        || rt.shadow.push(rec.has).is_none()
        || rt.shadow.push(rec.keys).is_none()
    {
        rt.shadow.pop_to(saved);
        rt.throw_range_error("Maximum call stack size exceeded");
        return Err(JsThrow);
    }
    let res = (|| -> JsResult<JsValue> {
        let result_ref = clone_set(rt, this_ref);
        let result_val = JsValue::from_object(result_ref);
        if rt.shadow.push(result_val).is_none() {
            rt.throw_range_error("Maximum call stack size exceeded");
            return Err(JsThrow);
        }
        if (set_live_len(rt, this_ref) as f64) <= rec.size {
            let guard = SetIterGuard::enter(rt, result_ref);
            let mut idx = 0usize;
            let mut loop_res = Ok(());
            while let Some((next_idx, e)) = set_next_entry(rt, result_ref, idx) {
                idx = next_idx;
                let step_sp = rt.shadow.sp();
                if rt.root_push(e).is_err() {
                    loop_res = Err(JsThrow);
                    break;
                }
                match rt.call_value(rec.has, rec.set_obj, &[e]) {
                    Ok(in_other) => {
                        if rt.to_boolean(in_other) {
                            set_delete(rt, result_ref, e);
                        }
                    }
                    Err(JsThrow) => {
                        rt.shadow.pop_to(step_sp);
                        loop_res = Err(JsThrow);
                        break;
                    }
                }
                rt.shadow.pop_to(step_sp);
            }
            guard.leave(rt);
            loop_res?;
        } else {
            let (iter, next_fn) = get_keys_iterator(rt, &rec)?;
            if rt.shadow.push(iter).is_none() || rt.shadow.push(next_fn).is_none() {
                rt.throw_range_error("Maximum call stack size exceeded");
                return Err(JsThrow);
            }
            let mut count = 0usize;
            while let Some(e) = rt.iterator_step(iter, next_fn)? {
                if count >= MAX_ITER_ELEMS {
                    let _ = rt.iterator_close(iter, true);
                    rt.throw_range_error("Set.prototype.difference iterable limit exceeded");
                    return Err(JsThrow);
                }
                set_delete(rt, result_ref, e);
                count += 1;
            }
        }
        Ok(result_val)
    })();
    rt.shadow.pop_to(saved);
    res
}

pub fn set_proto_symmetric_difference(
    rt: &mut Runtime,
    this_arg: JsValue,
    other: JsValue,
) -> JsResult<JsValue> {
    let this_ref = require_set_receiver(rt, this_arg, "symmetricDifference")?;
    let rec = get_set_record(rt, other)?;
    let saved = rt.shadow.sp();
    if rt.shadow.push(this_arg).is_none()
        || rt.shadow.push(rec.set_obj).is_none()
        || rt.shadow.push(rec.has).is_none()
        || rt.shadow.push(rec.keys).is_none()
    {
        rt.shadow.pop_to(saved);
        rt.throw_range_error("Maximum call stack size exceeded");
        return Err(JsThrow);
    }
    let res = (|| -> JsResult<JsValue> {
        let (iter, next_fn) = get_keys_iterator(rt, &rec)?;
        if rt.shadow.push(iter).is_none() || rt.shadow.push(next_fn).is_none() {
            rt.throw_range_error("Maximum call stack size exceeded");
            return Err(JsThrow);
        }
        let result_ref = clone_set(rt, this_ref);
        let result_val = JsValue::from_object(result_ref);
        if rt.shadow.push(result_val).is_none() {
            rt.throw_range_error("Maximum call stack size exceeded");
            return Err(JsThrow);
        }
        let mut count = 0usize;
        while let Some(e) = rt.iterator_step(iter, next_fn)? {
            if count >= MAX_ITER_ELEMS {
                let _ = rt.iterator_close(iter, true);
                rt.throw_range_error("Set.prototype.symmetricDifference iterable limit exceeded");
                return Err(JsThrow);
            }
            let in_result = set_has(rt, result_ref, e);
            if set_has(rt, this_ref, e) {
                if in_result {
                    set_delete(rt, result_ref, e);
                }
            } else if !in_result {
                set_add(rt, result_ref, e);
            }
            count += 1;
        }
        Ok(result_val)
    })();
    rt.shadow.pop_to(saved);
    res
}

pub fn set_proto_is_subset_of(
    rt: &mut Runtime,
    this_arg: JsValue,
    other: JsValue,
) -> JsResult<JsValue> {
    let this_ref = require_set_receiver(rt, this_arg, "isSubsetOf")?;
    let rec = get_set_record(rt, other)?;
    if (set_live_len(rt, this_ref) as f64) > rec.size {
        return Ok(JsValue::FALSE);
    }
    let saved = rt.shadow.sp();
    if rt.shadow.push(this_arg).is_none()
        || rt.shadow.push(rec.set_obj).is_none()
        || rt.shadow.push(rec.has).is_none()
    {
        rt.shadow.pop_to(saved);
        rt.throw_range_error("Maximum call stack size exceeded");
        return Err(JsThrow);
    }
    let guard = SetIterGuard::enter(rt, this_ref);
    let mut idx = 0usize;
    let mut res = Ok(JsValue::TRUE);
    while let Some((next_idx, e)) = set_next_entry(rt, this_ref, idx) {
        idx = next_idx;
        let step_sp = rt.shadow.sp();
        if rt.root_push(e).is_err() {
            res = Err(JsThrow);
            break;
        }
        match rt.call_value(rec.has, rec.set_obj, &[e]) {
            Ok(in_other) => {
                rt.shadow.pop_to(step_sp);
                if !rt.to_boolean(in_other) {
                    res = Ok(JsValue::FALSE);
                    break;
                }
            }
            Err(JsThrow) => {
                rt.shadow.pop_to(step_sp);
                res = Err(JsThrow);
                break;
            }
        }
    }
    guard.leave(rt);
    rt.shadow.pop_to(saved);
    res
}

pub fn set_proto_is_superset_of(
    rt: &mut Runtime,
    this_arg: JsValue,
    other: JsValue,
) -> JsResult<JsValue> {
    let this_ref = require_set_receiver(rt, this_arg, "isSupersetOf")?;
    let rec = get_set_record(rt, other)?;
    if (set_live_len(rt, this_ref) as f64) < rec.size {
        return Ok(JsValue::FALSE);
    }
    let saved = rt.shadow.sp();
    if rt.shadow.push(this_arg).is_none()
        || rt.shadow.push(rec.set_obj).is_none()
        || rt.shadow.push(rec.keys).is_none()
    {
        rt.shadow.pop_to(saved);
        rt.throw_range_error("Maximum call stack size exceeded");
        return Err(JsThrow);
    }
    let res = (|| -> JsResult<JsValue> {
        let (iter, next_fn) = get_keys_iterator(rt, &rec)?;
        if rt.shadow.push(iter).is_none() || rt.shadow.push(next_fn).is_none() {
            rt.throw_range_error("Maximum call stack size exceeded");
            return Err(JsThrow);
        }
        let mut count = 0usize;
        while let Some(e) = rt.iterator_step(iter, next_fn)? {
            if count >= MAX_ITER_ELEMS {
                let _ = rt.iterator_close(iter, true);
                rt.throw_range_error("Set.prototype.isSupersetOf iterable limit exceeded");
                return Err(JsThrow);
            }
            if !set_has(rt, this_ref, e) {
                rt.iterator_close(iter, false)?;
                return Ok(JsValue::FALSE);
            }
            count += 1;
        }
        Ok(JsValue::TRUE)
    })();
    rt.shadow.pop_to(saved);
    res
}

pub fn set_proto_is_disjoint_from(
    rt: &mut Runtime,
    this_arg: JsValue,
    other: JsValue,
) -> JsResult<JsValue> {
    let this_ref = require_set_receiver(rt, this_arg, "isDisjointFrom")?;
    let rec = get_set_record(rt, other)?;
    let saved = rt.shadow.sp();
    if rt.shadow.push(this_arg).is_none()
        || rt.shadow.push(rec.set_obj).is_none()
        || rt.shadow.push(rec.has).is_none()
        || rt.shadow.push(rec.keys).is_none()
    {
        rt.shadow.pop_to(saved);
        rt.throw_range_error("Maximum call stack size exceeded");
        return Err(JsThrow);
    }
    let res = (|| -> JsResult<JsValue> {
        if (set_live_len(rt, this_ref) as f64) <= rec.size {
            let guard = SetIterGuard::enter(rt, this_ref);
            let mut idx = 0usize;
            let mut out = Ok(JsValue::TRUE);
            while let Some((next_idx, e)) = set_next_entry(rt, this_ref, idx) {
                idx = next_idx;
                let step_sp = rt.shadow.sp();
                if rt.root_push(e).is_err() {
                    out = Err(JsThrow);
                    break;
                }
                match rt.call_value(rec.has, rec.set_obj, &[e]) {
                    Ok(in_other) => {
                        rt.shadow.pop_to(step_sp);
                        if rt.to_boolean(in_other) {
                            out = Ok(JsValue::FALSE);
                            break;
                        }
                    }
                    Err(JsThrow) => {
                        rt.shadow.pop_to(step_sp);
                        out = Err(JsThrow);
                        break;
                    }
                }
            }
            guard.leave(rt);
            out
        } else {
            let (iter, next_fn) = get_keys_iterator(rt, &rec)?;
            if rt.shadow.push(iter).is_none() || rt.shadow.push(next_fn).is_none() {
                rt.throw_range_error("Maximum call stack size exceeded");
                return Err(JsThrow);
            }
            let mut count = 0usize;
            while let Some(e) = rt.iterator_step(iter, next_fn)? {
                if count >= MAX_ITER_ELEMS {
                    let _ = rt.iterator_close(iter, true);
                    rt.throw_range_error("Set.prototype.isDisjointFrom iterable limit exceeded");
                    return Err(JsThrow);
                }
                if set_has(rt, this_ref, e) {
                    rt.iterator_close(iter, false)?;
                    return Ok(JsValue::FALSE);
                }
                count += 1;
            }
            Ok(JsValue::TRUE)
        }
    })();
    rt.shadow.pop_to(saved);
    res
}

// ---------------------------------------------------------------------------
// ES2025 Iterator Constructor, Iterator.from, and Iterator.prototype helpers
// ---------------------------------------------------------------------------

pub fn iterator_ctor(rt: &mut Runtime, is_construct: bool) -> JsResult<JsValue> {
    let iter_ctor = JsValue::from_object(rt.intrinsics.iterator_ctor);
    let nt = rt
        .new_target_stack
        .last()
        .copied()
        .unwrap_or(JsValue::UNDEFINED);
    if !is_construct || nt.is_undefined() || nt.to_bits() == iter_ctor.to_bits() {
        rt.throw_type_error("Abstract class Iterator not directly constructable");
        return Err(JsThrow);
    }
    let obj_ref = rt.alloc_object_with_proto(Some(rt.intrinsics.iterator_proto));
    Ok(JsValue::from_object(obj_ref))
}

/// ECMA-262 `SetterThatIgnoresPrototypeProperties(this, home, p, v)`.
pub fn setter_ignores_proto_props(
    rt: &mut Runtime,
    this_arg: JsValue,
    home: GcRef,
    key: crate::value::SymId,
    val: JsValue,
) -> JsResult<JsValue> {
    let Some(this_ref) = this_arg.as_object_ref() else {
        rt.throw_type_error("Cannot assign property on non-object");
        return Err(JsThrow);
    };
    if this_ref == home {
        rt.throw_type_error("Cannot assign property on %IteratorPrototype% directly");
        return Err(JsThrow);
    }
    let desc = crate::proxy::mop_get_own_property_descriptor(rt, this_ref, key)?;
    if desc.is_undefined() {
        let key_val = if let Some(sym_id) = key.as_js_symbol() {
            JsValue::from_symbol(sym_id)
        } else {
            let s = rt.interner.get_js_string(key);
            JsValue::from_string(rt.heap.alloc_string(s))
        };
        rt.create_data_property_or_throw(this_arg, key_val, val)?;
    } else {
        rt.set_property_sym(this_arg, key, val, true)?;
    }
    Ok(JsValue::UNDEFINED)
}

pub fn iterator_proto_constructor_get(rt: &Runtime) -> JsValue {
    JsValue::from_object(rt.intrinsics.iterator_ctor)
}

pub fn iterator_proto_constructor_set(
    rt: &mut Runtime,
    this_arg: JsValue,
    val: JsValue,
) -> JsResult<JsValue> {
    setter_ignores_proto_props(
        rt,
        this_arg,
        rt.intrinsics.iterator_proto,
        SYM_CONSTRUCTOR,
        val,
    )
}

pub fn iterator_proto_to_string_tag_get(rt: &mut Runtime) -> JsValue {
    rt.alloc_string("Iterator")
}

pub fn iterator_proto_to_string_tag_set(
    rt: &mut Runtime,
    this_arg: JsValue,
    val: JsValue,
) -> JsResult<JsValue> {
    setter_ignores_proto_props(
        rt,
        this_arg,
        rt.intrinsics.iterator_proto,
        SYM_WK_TO_STRING_TAG,
        val,
    )
}

fn get_iterator_direct(rt: &mut Runtime, obj: JsValue) -> JsResult<(JsValue, JsValue)> {
    let next_fn = rt.get_property_sym(obj, SYM_NEXT)?;
    Ok((obj, next_fn))
}

/// ECMA-262 `GetIteratorFlattenable(obj, stringHandling)`.
fn get_iterator_flattenable(
    rt: &mut Runtime,
    obj: JsValue,
    iterate_strings: bool,
) -> JsResult<(JsValue, JsValue)> {
    if !obj.is_object() && (!iterate_strings || !obj.is_string()) {
        rt.throw_type_error("Value is not an object or iterable");
        return Err(JsThrow);
    }
    let method = rt.get_property_sym(obj, SYM_WK_ITERATOR)?;
    let iter = if method.is_nullish() {
        obj
    } else {
        if !rt.is_callable(method) {
            rt.throw_type_error("Symbol.iterator is not a function");
            return Err(JsThrow);
        }
        rt.call_value(method, obj, &[])?
    };
    if !iter.is_object() {
        rt.throw_type_error("Iterator must be an object");
        return Err(JsThrow);
    }
    let saved = rt.shadow.sp();
    if rt.shadow.push(iter).is_none() {
        rt.throw_range_error("Maximum call stack size exceeded");
        return Err(JsThrow);
    }
    let res = get_iterator_direct(rt, iter);
    rt.shadow.pop_to(saved);
    res
}

fn is_instance_of_iterator(rt: &mut Runtime, obj: JsValue) -> JsResult<bool> {
    let Some(mut cur) = obj.as_object_ref() else {
        return Ok(false);
    };
    let iter_proto = rt.intrinsics.iterator_proto;
    for _ in 0..512 {
        let Some(p) = crate::proxy::mop_get_prototype_of(rt, cur)? else {
            return Ok(false);
        };
        if p == iter_proto {
            return Ok(true);
        }
        cur = p;
    }
    Ok(false)
}

/// ES2025 `Iterator.from(O)`.
pub fn iterator_from(rt: &mut Runtime, arg: JsValue) -> JsResult<JsValue> {
    let saved = rt.shadow.sp();
    if rt.shadow.push(arg).is_none() {
        rt.throw_range_error("Maximum call stack size exceeded");
        return Err(JsThrow);
    }
    let res = (|| -> JsResult<JsValue> {
        let (iter, next_fn) = get_iterator_flattenable(rt, arg, true)?;
        if rt.shadow.push(iter).is_none() || rt.shadow.push(next_fn).is_none() {
            rt.throw_range_error("Maximum call stack size exceeded");
            return Err(JsThrow);
        }
        if is_instance_of_iterator(rt, iter)? {
            return Ok(iter);
        }
        let mut wrapper = JsObject::new_ordinary(Some(rt.intrinsics.wrap_for_valid_iterator_proto));
        wrapper.kind = ObjectKind::WrapForValidIterator {
            iter,
            next: next_fn,
        };
        let r = rt.heap.alloc_object(wrapper);
        Ok(JsValue::from_object(r))
    })();
    rt.shadow.pop_to(saved);
    res
}

pub fn wrap_for_valid_iter_next(rt: &mut Runtime, this_arg: JsValue) -> JsResult<JsValue> {
    let Some(r) = this_arg.as_object_ref() else {
        rt.throw_type_error("Incompatible receiver for iterator wrapper");
        return Err(JsThrow);
    };
    let ObjectKind::WrapForValidIterator { iter, next } = rt.heap.get_object(r).kind else {
        rt.throw_type_error("Incompatible receiver for iterator wrapper");
        return Err(JsThrow);
    };
    rt.call_value(next, iter, &[])
}

pub fn wrap_for_valid_iter_return(rt: &mut Runtime, this_arg: JsValue) -> JsResult<JsValue> {
    let Some(r) = this_arg.as_object_ref() else {
        rt.throw_type_error("Incompatible receiver for iterator wrapper");
        return Err(JsThrow);
    };
    let ObjectKind::WrapForValidIterator { iter, .. } = rt.heap.get_object(r).kind else {
        rt.throw_type_error("Incompatible receiver for iterator wrapper");
        return Err(JsThrow);
    };
    let mut rt = rt.shadow_scope();
    rt.root(iter)?;
    let sym_return = rt.interner.intern("return");
    let ret_method = rt.get_property_sym(iter, sym_return)?;
    if ret_method.is_nullish() {
        rt.alloc_iter_result(JsValue::UNDEFINED, true)
    } else if !rt.is_callable(ret_method) {
        rt.throw_type_error("Iterator return is not a function");
        Err(JsThrow)
    } else {
        rt.call_value(ret_method, iter, &[])
    }
}

fn require_object_this(rt: &mut Runtime, this_arg: JsValue, method: &str) -> JsResult<JsValue> {
    if !this_arg.is_object() {
        rt.throw_type_error(&format!("Iterator.prototype.{method} called on non-object"));
        return Err(JsThrow);
    }
    Ok(this_arg)
}

fn alloc_iterator_helper(
    rt: &mut Runtime,
    underlying_iter: JsValue,
    underlying_next: JsValue,
    kind: IteratorHelperKind,
) -> JsValue {
    let mut obj = JsObject::new_ordinary(Some(rt.intrinsics.iterator_helper_proto));
    obj.kind = ObjectKind::IteratorHelper(Box::new(IteratorHelperData {
        underlying_iter,
        underlying_next,
        state: IteratorHelperState::SuspendedStart,
        kind,
    }));
    JsValue::from_object(rt.heap.alloc_object(obj))
}

fn validate_callable_or_close(
    rt: &mut Runtime,
    iter: JsValue,
    cb: JsValue,
    msg: &str,
) -> JsResult<()> {
    if !rt.is_callable(cb) {
        rt.throw_type_error(msg);
        let _ = rt.iterator_close(iter, true);
        return Err(JsThrow);
    }
    Ok(())
}

pub fn iterator_proto_map(
    rt: &mut Runtime,
    this_arg: JsValue,
    mapper: JsValue,
) -> JsResult<JsValue> {
    let o = require_object_this(rt, this_arg, "map")?;
    let saved = rt.shadow.sp();
    if rt.shadow.push(o).is_none() || rt.shadow.push(mapper).is_none() {
        rt.shadow.pop_to(saved);
        rt.throw_range_error("Maximum call stack size exceeded");
        return Err(JsThrow);
    }
    let res = (|| -> JsResult<JsValue> {
        validate_callable_or_close(
            rt,
            o,
            mapper,
            "Iterator.prototype.map mapper is not callable",
        )?;
        let (iter, next_fn) = get_iterator_direct(rt, o)?;
        Ok(alloc_iterator_helper(
            rt,
            iter,
            next_fn,
            IteratorHelperKind::Map { mapper, counter: 0 },
        ))
    })();
    rt.shadow.pop_to(saved);
    res
}

pub fn iterator_proto_filter(
    rt: &mut Runtime,
    this_arg: JsValue,
    predicate: JsValue,
) -> JsResult<JsValue> {
    let o = require_object_this(rt, this_arg, "filter")?;
    let saved = rt.shadow.sp();
    if rt.shadow.push(o).is_none() || rt.shadow.push(predicate).is_none() {
        rt.shadow.pop_to(saved);
        rt.throw_range_error("Maximum call stack size exceeded");
        return Err(JsThrow);
    }
    let res = (|| -> JsResult<JsValue> {
        validate_callable_or_close(
            rt,
            o,
            predicate,
            "Iterator.prototype.filter predicate is not callable",
        )?;
        let (iter, next_fn) = get_iterator_direct(rt, o)?;
        Ok(alloc_iterator_helper(
            rt,
            iter,
            next_fn,
            IteratorHelperKind::Filter {
                predicate,
                counter: 0,
            },
        ))
    })();
    rt.shadow.pop_to(saved);
    res
}

pub fn iterator_proto_take(
    rt: &mut Runtime,
    this_arg: JsValue,
    limit_arg: JsValue,
) -> JsResult<JsValue> {
    let o = require_object_this(rt, this_arg, "take")?;
    let saved = rt.shadow.sp();
    if rt.shadow.push(o).is_none() || rt.shadow.push(limit_arg).is_none() {
        rt.shadow.pop_to(saved);
        rt.throw_range_error("Maximum call stack size exceeded");
        return Err(JsThrow);
    }
    let res = (|| -> JsResult<JsValue> {
        let num = match rt.to_number(limit_arg) {
            Ok(n) => n,
            Err(JsThrow) => {
                let _ = rt.iterator_close(o, true);
                return Err(JsThrow);
            }
        };
        if num.is_nan() {
            rt.throw_range_error("Iterator.prototype.take limit cannot be NaN");
            let _ = rt.iterator_close(o, true);
            return Err(JsThrow);
        }
        let int_limit = to_integer_or_infinity(num);
        if int_limit < 0.0 {
            rt.throw_range_error("Iterator.prototype.take limit must be non-negative");
            let _ = rt.iterator_close(o, true);
            return Err(JsThrow);
        }
        let (iter, next_fn) = get_iterator_direct(rt, o)?;
        let (remaining, infinite) = if int_limit.is_infinite() {
            (u64::MAX, true)
        } else {
            (int_limit as u64, false)
        };
        Ok(alloc_iterator_helper(
            rt,
            iter,
            next_fn,
            IteratorHelperKind::Take {
                remaining,
                infinite,
            },
        ))
    })();
    rt.shadow.pop_to(saved);
    res
}

pub fn iterator_proto_drop(
    rt: &mut Runtime,
    this_arg: JsValue,
    limit_arg: JsValue,
) -> JsResult<JsValue> {
    let o = require_object_this(rt, this_arg, "drop")?;
    let saved = rt.shadow.sp();
    if rt.shadow.push(o).is_none() || rt.shadow.push(limit_arg).is_none() {
        rt.shadow.pop_to(saved);
        rt.throw_range_error("Maximum call stack size exceeded");
        return Err(JsThrow);
    }
    let res = (|| -> JsResult<JsValue> {
        let num = match rt.to_number(limit_arg) {
            Ok(n) => n,
            Err(JsThrow) => {
                let _ = rt.iterator_close(o, true);
                return Err(JsThrow);
            }
        };
        if num.is_nan() {
            rt.throw_range_error("Iterator.prototype.drop limit cannot be NaN");
            let _ = rt.iterator_close(o, true);
            return Err(JsThrow);
        }
        let int_limit = to_integer_or_infinity(num);
        if int_limit < 0.0 {
            rt.throw_range_error("Iterator.prototype.drop limit must be non-negative");
            let _ = rt.iterator_close(o, true);
            return Err(JsThrow);
        }
        let (iter, next_fn) = get_iterator_direct(rt, o)?;
        let remaining = if int_limit.is_infinite() {
            u64::MAX
        } else {
            int_limit as u64
        };
        Ok(alloc_iterator_helper(
            rt,
            iter,
            next_fn,
            IteratorHelperKind::Drop { remaining },
        ))
    })();
    rt.shadow.pop_to(saved);
    res
}

pub fn iterator_proto_flat_map(
    rt: &mut Runtime,
    this_arg: JsValue,
    mapper: JsValue,
) -> JsResult<JsValue> {
    let o = require_object_this(rt, this_arg, "flatMap")?;
    let saved = rt.shadow.sp();
    if rt.shadow.push(o).is_none() || rt.shadow.push(mapper).is_none() {
        rt.shadow.pop_to(saved);
        rt.throw_range_error("Maximum call stack size exceeded");
        return Err(JsThrow);
    }
    let res = (|| -> JsResult<JsValue> {
        validate_callable_or_close(
            rt,
            o,
            mapper,
            "Iterator.prototype.flatMap mapper is not callable",
        )?;
        let (iter, next_fn) = get_iterator_direct(rt, o)?;
        Ok(alloc_iterator_helper(
            rt,
            iter,
            next_fn,
            IteratorHelperKind::FlatMap {
                mapper,
                counter: 0,
                inner_iter: JsValue::UNDEFINED,
                inner_next: JsValue::UNDEFINED,
            },
        ))
    })();
    rt.shadow.pop_to(saved);
    res
}

pub fn iterator_helper_next(rt: &mut Runtime, this_arg: JsValue) -> JsResult<JsValue> {
    let Some(r) = this_arg.as_object_ref() else {
        rt.throw_type_error("Incompatible receiver for Iterator Helper");
        return Err(JsThrow);
    };
    let (state, u_iter, u_next) = match &rt.heap.get_object(r).kind {
        ObjectKind::IteratorHelper(h) => (h.state, h.underlying_iter, h.underlying_next),
        _ => {
            rt.throw_type_error("Incompatible receiver for Iterator Helper");
            return Err(JsThrow);
        }
    };
    match state {
        IteratorHelperState::Completed => {
            return rt.alloc_iter_result(JsValue::UNDEFINED, true);
        }
        IteratorHelperState::Executing => {
            rt.throw_type_error("Iterator Helper is already executing");
            return Err(JsThrow);
        }
        IteratorHelperState::SuspendedStart | IteratorHelperState::SuspendedYield => {}
    }
    if let ObjectKind::IteratorHelper(h) = &mut rt.heap.get_object_mut(r).kind {
        h.state = IteratorHelperState::Executing;
    }

    let saved = rt.shadow.sp();
    if rt.shadow.push(this_arg).is_none()
        || rt.shadow.push(u_iter).is_none()
        || rt.shadow.push(u_next).is_none()
    {
        if let ObjectKind::IteratorHelper(h) = &mut rt.heap.get_object_mut(r).kind {
            h.state = IteratorHelperState::Completed;
        }
        rt.shadow.pop_to(saved);
        rt.throw_range_error("Maximum call stack size exceeded");
        return Err(JsThrow);
    }

    let step_result: JsResult<Option<JsValue>> = (|| -> JsResult<Option<JsValue>> {
        enum KindSnap {
            Map(JsValue, u64),
            Filter(JsValue, u64),
            Take(u64, bool),
            Drop(u64),
            FlatMap(JsValue, u64, JsValue, JsValue),
        }
        let snap = match &rt.heap.get_object(r).kind {
            ObjectKind::IteratorHelper(h) => match h.kind {
                IteratorHelperKind::Map { mapper, counter } => KindSnap::Map(mapper, counter),
                IteratorHelperKind::Filter { predicate, counter } => {
                    KindSnap::Filter(predicate, counter)
                }
                IteratorHelperKind::Take {
                    remaining,
                    infinite,
                } => KindSnap::Take(remaining, infinite),
                IteratorHelperKind::Drop { remaining } => KindSnap::Drop(remaining),
                IteratorHelperKind::FlatMap {
                    mapper,
                    counter,
                    inner_iter,
                    inner_next,
                } => KindSnap::FlatMap(mapper, counter, inner_iter, inner_next),
            },
            _ => unreachable!(),
        };

        match snap {
            KindSnap::Map(mapper, counter) => {
                let Some(val) = rt.iterator_step(u_iter, u_next)? else {
                    return Ok(None);
                };
                if let ObjectKind::IteratorHelper(h) = &mut rt.heap.get_object_mut(r).kind
                    && let IteratorHelperKind::Map { counter: c, .. } = &mut h.kind
                {
                    *c = counter.saturating_add(1);
                }
                let mapped = match rt.call_value(
                    mapper,
                    JsValue::UNDEFINED,
                    &[val, JsValue::from_number(counter as f64)],
                ) {
                    Ok(v) => v,
                    Err(JsThrow) => {
                        let _ = rt.iterator_close(u_iter, true);
                        return Err(JsThrow);
                    }
                };
                Ok(Some(mapped))
            }
            KindSnap::Filter(predicate, mut counter) => loop {
                let Some(val) = rt.iterator_step(u_iter, u_next)? else {
                    return Ok(None);
                };
                let cur_count = counter;
                counter = counter.saturating_add(1);
                if let ObjectKind::IteratorHelper(h) = &mut rt.heap.get_object_mut(r).kind
                    && let IteratorHelperKind::Filter { counter: c, .. } = &mut h.kind
                {
                    *c = counter;
                }
                let step_sp = rt.shadow.sp();
                rt.root_push(val)?;
                let pred_res = rt.call_value(
                    predicate,
                    JsValue::UNDEFINED,
                    &[val, JsValue::from_number(cur_count as f64)],
                );
                rt.shadow.pop_to(step_sp);
                match pred_res {
                    Ok(v) => {
                        if rt.to_boolean(v) {
                            return Ok(Some(val));
                        }
                    }
                    Err(JsThrow) => {
                        let _ = rt.iterator_close(u_iter, true);
                        return Err(JsThrow);
                    }
                }
            },
            KindSnap::Take(remaining, infinite) => {
                if !infinite && remaining == 0 {
                    rt.iterator_close(u_iter, false)?;
                    return Ok(None);
                }
                if !infinite
                    && let ObjectKind::IteratorHelper(h) = &mut rt.heap.get_object_mut(r).kind
                    && let IteratorHelperKind::Take { remaining: rem, .. } = &mut h.kind
                {
                    *rem = remaining - 1;
                }
                rt.iterator_step(u_iter, u_next)
            }
            KindSnap::Drop(mut remaining) => {
                while remaining > 0 {
                    if rt.iterator_step(u_iter, u_next)?.is_none() {
                        if let ObjectKind::IteratorHelper(h) = &mut rt.heap.get_object_mut(r).kind
                            && let IteratorHelperKind::Drop { remaining: rem } = &mut h.kind
                        {
                            *rem = 0;
                        }
                        return Ok(None);
                    }
                    remaining -= 1;
                    if let ObjectKind::IteratorHelper(h) = &mut rt.heap.get_object_mut(r).kind
                        && let IteratorHelperKind::Drop { remaining: rem } = &mut h.kind
                    {
                        *rem = remaining;
                    }
                }
                rt.iterator_step(u_iter, u_next)
            }
            KindSnap::FlatMap(mapper, mut counter, mut inner_iter, mut inner_next) => loop {
                if !inner_iter.is_undefined() {
                    let step_sp = rt.shadow.sp();
                    rt.root_push(inner_iter)?;
                    rt.root_push(inner_next)?;
                    let inner_res = rt.iterator_step(inner_iter, inner_next);
                    rt.shadow.pop_to(step_sp);
                    match inner_res {
                        Ok(Some(v)) => return Ok(Some(v)),
                        Ok(None) => {
                            if let ObjectKind::IteratorHelper(h) =
                                &mut rt.heap.get_object_mut(r).kind
                                && let IteratorHelperKind::FlatMap {
                                    inner_iter: ii,
                                    inner_next: in_,
                                    ..
                                } = &mut h.kind
                            {
                                *ii = JsValue::UNDEFINED;
                                *in_ = JsValue::UNDEFINED;
                            }
                        }
                        Err(JsThrow) => {
                            if let ObjectKind::IteratorHelper(h) =
                                &mut rt.heap.get_object_mut(r).kind
                                && let IteratorHelperKind::FlatMap {
                                    inner_iter: ii,
                                    inner_next: in_,
                                    ..
                                } = &mut h.kind
                            {
                                *ii = JsValue::UNDEFINED;
                                *in_ = JsValue::UNDEFINED;
                            }
                            let _ = rt.iterator_close(u_iter, true);
                            return Err(JsThrow);
                        }
                    }
                }
                let Some(val) = rt.iterator_step(u_iter, u_next)? else {
                    return Ok(None);
                };
                let cur_count = counter;
                counter = counter.saturating_add(1);
                if let ObjectKind::IteratorHelper(h) = &mut rt.heap.get_object_mut(r).kind
                    && let IteratorHelperKind::FlatMap { counter: c, .. } = &mut h.kind
                {
                    *c = counter;
                }
                let mapped = match rt.call_value(
                    mapper,
                    JsValue::UNDEFINED,
                    &[val, JsValue::from_number(cur_count as f64)],
                ) {
                    Ok(v) => v,
                    Err(JsThrow) => {
                        let _ = rt.iterator_close(u_iter, true);
                        return Err(JsThrow);
                    }
                };
                let step_sp = rt.shadow.sp();
                rt.root_push(mapped)?;
                let flat_res = get_iterator_flattenable(rt, mapped, false);
                rt.shadow.pop_to(step_sp);
                match flat_res {
                    Ok((ii, in_)) => {
                        inner_iter = ii;
                        inner_next = in_;
                        if let ObjectKind::IteratorHelper(h) = &mut rt.heap.get_object_mut(r).kind
                            && let IteratorHelperKind::FlatMap {
                                inner_iter: dst_i,
                                inner_next: dst_n,
                                ..
                            } = &mut h.kind
                        {
                            *dst_i = ii;
                            *dst_n = in_;
                        }
                    }
                    Err(JsThrow) => {
                        let _ = rt.iterator_close(u_iter, true);
                        return Err(JsThrow);
                    }
                }
            },
        }
    })();

    rt.shadow.pop_to(saved);
    match step_result {
        Ok(Some(v)) => {
            if let ObjectKind::IteratorHelper(h) = &mut rt.heap.get_object_mut(r).kind {
                h.state = IteratorHelperState::SuspendedYield;
            }
            rt.alloc_iter_result(v, false)
        }
        Ok(None) => {
            if let ObjectKind::IteratorHelper(h) = &mut rt.heap.get_object_mut(r).kind {
                h.state = IteratorHelperState::Completed;
            }
            rt.alloc_iter_result(JsValue::UNDEFINED, true)
        }
        Err(JsThrow) => {
            if let ObjectKind::IteratorHelper(h) = &mut rt.heap.get_object_mut(r).kind {
                h.state = IteratorHelperState::Completed;
            }
            Err(JsThrow)
        }
    }
}

pub fn iterator_helper_return(rt: &mut Runtime, this_arg: JsValue) -> JsResult<JsValue> {
    let Some(r) = this_arg.as_object_ref() else {
        rt.throw_type_error("Incompatible receiver for Iterator Helper");
        return Err(JsThrow);
    };
    let (state, u_iter, inner_iter) = match &rt.heap.get_object(r).kind {
        ObjectKind::IteratorHelper(h) => {
            let inner = match h.kind {
                IteratorHelperKind::FlatMap { inner_iter, .. } => inner_iter,
                _ => JsValue::UNDEFINED,
            };
            (h.state, h.underlying_iter, inner)
        }
        _ => {
            rt.throw_type_error("Incompatible receiver for Iterator Helper");
            return Err(JsThrow);
        }
    };
    match state {
        IteratorHelperState::Executing => {
            rt.throw_type_error("Iterator Helper is already executing");
            return Err(JsThrow);
        }
        IteratorHelperState::Completed => {
            return rt.alloc_iter_result(JsValue::UNDEFINED, true);
        }
        IteratorHelperState::SuspendedStart => {
            if let ObjectKind::IteratorHelper(h) = &mut rt.heap.get_object_mut(r).kind {
                h.state = IteratorHelperState::Completed;
            }
            rt.iterator_close(u_iter, false)?;
            return rt.alloc_iter_result(JsValue::UNDEFINED, true);
        }
        IteratorHelperState::SuspendedYield => {}
    }
    if let ObjectKind::IteratorHelper(h) = &mut rt.heap.get_object_mut(r).kind {
        h.state = IteratorHelperState::Completed;
        if let IteratorHelperKind::FlatMap {
            inner_iter: ii,
            inner_next: in_,
            ..
        } = &mut h.kind
        {
            *ii = JsValue::UNDEFINED;
            *in_ = JsValue::UNDEFINED;
        }
    }
    {
        let mut rt = rt.shadow_scope();
        rt.root(u_iter)?;
        rt.root(inner_iter)?;
        if !inner_iter.is_undefined() && rt.iterator_close(inner_iter, false).is_err() {
            let _ = rt.iterator_close(u_iter, true);
            return Err(JsThrow);
        }
        rt.iterator_close(u_iter, false)?;
    }
    rt.alloc_iter_result(JsValue::UNDEFINED, true)
}

pub fn iterator_proto_to_array(rt: &mut Runtime, this_arg: JsValue) -> JsResult<JsValue> {
    let o = require_object_this(rt, this_arg, "toArray")?;
    let saved = rt.shadow.sp();
    if rt.shadow.push(o).is_none() {
        rt.throw_range_error("Maximum call stack size exceeded");
        return Err(JsThrow);
    }
    let res = (|| -> JsResult<JsValue> {
        let (iter, next_fn) = get_iterator_direct(rt, o)?;
        if rt.shadow.push(iter).is_none() || rt.shadow.push(next_fn).is_none() {
            rt.throw_range_error("Maximum call stack size exceeded");
            return Err(JsThrow);
        }
        let arr = rt.alloc_array(Vec::new());
        let arr_ref = arr.as_object_ref().unwrap();
        if rt.shadow.push(arr).is_none() {
            rt.throw_range_error("Maximum call stack size exceeded");
            return Err(JsThrow);
        }
        let mut count = 0usize;
        while let Some(v) = rt.iterator_step(iter, next_fn)? {
            if count >= MAX_ITER_ELEMS {
                let _ = rt.iterator_close(iter, true);
                rt.throw_range_error("Iterator.prototype.toArray limit exceeded");
                return Err(JsThrow);
            }
            if let ObjectKind::Array(elems) = &mut rt.heap.get_object_mut(arr_ref).kind {
                elems.push(v);
            }
            rt.heap.charge_bytes(8);
            count += 1;
        }
        Ok(arr)
    })();
    rt.shadow.pop_to(saved);
    res
}

pub fn iterator_proto_for_each(
    rt: &mut Runtime,
    this_arg: JsValue,
    procedure: JsValue,
) -> JsResult<JsValue> {
    let o = require_object_this(rt, this_arg, "forEach")?;
    let saved = rt.shadow.sp();
    if rt.shadow.push(o).is_none() || rt.shadow.push(procedure).is_none() {
        rt.shadow.pop_to(saved);
        rt.throw_range_error("Maximum call stack size exceeded");
        return Err(JsThrow);
    }
    let res = (|| -> JsResult<JsValue> {
        validate_callable_or_close(
            rt,
            o,
            procedure,
            "Iterator.prototype.forEach callback is not callable",
        )?;
        let (iter, next_fn) = get_iterator_direct(rt, o)?;
        if rt.shadow.push(iter).is_none() || rt.shadow.push(next_fn).is_none() {
            rt.throw_range_error("Maximum call stack size exceeded");
            return Err(JsThrow);
        }
        let mut counter = 0u64;
        while let Some(v) = rt.iterator_step(iter, next_fn)? {
            if rt
                .call_value(
                    procedure,
                    JsValue::UNDEFINED,
                    &[v, JsValue::from_number(counter as f64)],
                )
                .is_err()
            {
                let _ = rt.iterator_close(iter, true);
                return Err(JsThrow);
            }
            counter += 1;
        }
        Ok(JsValue::UNDEFINED)
    })();
    rt.shadow.pop_to(saved);
    res
}

pub fn iterator_proto_reduce(
    rt: &mut Runtime,
    this_arg: JsValue,
    args: &[JsValue],
) -> JsResult<JsValue> {
    let o = require_object_this(rt, this_arg, "reduce")?;
    let reducer = args.first().copied().unwrap_or(JsValue::UNDEFINED);
    let has_init = args.len() >= 2;
    let init_val = args.get(1).copied().unwrap_or(JsValue::UNDEFINED);
    let saved = rt.shadow.sp();
    if rt.shadow.push(o).is_none()
        || rt.shadow.push(reducer).is_none()
        || rt.shadow.push(init_val).is_none()
    {
        rt.shadow.pop_to(saved);
        rt.throw_range_error("Maximum call stack size exceeded");
        return Err(JsThrow);
    }
    let res = (|| -> JsResult<JsValue> {
        validate_callable_or_close(
            rt,
            o,
            reducer,
            "Iterator.prototype.reduce callback is not callable",
        )?;
        let (iter, next_fn) = get_iterator_direct(rt, o)?;
        if rt.shadow.push(iter).is_none() || rt.shadow.push(next_fn).is_none() {
            rt.throw_range_error("Maximum call stack size exceeded");
            return Err(JsThrow);
        }
        let (mut acc, mut counter) = if has_init {
            (init_val, 0u64)
        } else {
            let Some(first) = rt.iterator_step(iter, next_fn)? else {
                rt.throw_type_error("Reduce of empty iterator with no initial value");
                return Err(JsThrow);
            };
            (first, 1u64)
        };
        let acc_slot = rt.shadow.sp();
        if rt.shadow.push(acc).is_none() {
            let _ = rt.iterator_close(iter, true);
            rt.throw_range_error("Maximum call stack size exceeded");
            return Err(JsThrow);
        }
        while let Some(v) = rt.iterator_step(iter, next_fn)? {
            let step_sp = rt.shadow.sp();
            if rt.shadow.push(v).is_none() {
                rt.shadow.pop_to(step_sp);
                let _ = rt.iterator_close(iter, true);
                rt.throw_range_error("Maximum call stack size exceeded");
                return Err(JsThrow);
            }
            let next_acc = rt.call_value(
                reducer,
                JsValue::UNDEFINED,
                &[acc, v, JsValue::from_number(counter as f64)],
            );
            rt.shadow.pop_to(step_sp);
            match next_acc {
                Ok(a) => {
                    acc = a;
                    rt.shadow.set(acc_slot, acc);
                }
                Err(JsThrow) => {
                    let _ = rt.iterator_close(iter, true);
                    return Err(JsThrow);
                }
            }
            counter += 1;
        }
        Ok(acc)
    })();
    rt.shadow.pop_to(saved);
    res
}

pub enum IterPredMode {
    Some,
    Every,
    Find,
}

pub fn iterator_proto_predicate(
    rt: &mut Runtime,
    this_arg: JsValue,
    predicate: JsValue,
    mode: IterPredMode,
) -> JsResult<JsValue> {
    let label = match mode {
        IterPredMode::Some => "some",
        IterPredMode::Every => "every",
        IterPredMode::Find => "find",
    };
    let o = require_object_this(rt, this_arg, label)?;
    let saved = rt.shadow.sp();
    if rt.shadow.push(o).is_none() || rt.shadow.push(predicate).is_none() {
        rt.shadow.pop_to(saved);
        rt.throw_range_error("Maximum call stack size exceeded");
        return Err(JsThrow);
    }
    let res = (|| -> JsResult<JsValue> {
        validate_callable_or_close(
            rt,
            o,
            predicate,
            &format!("Iterator.prototype.{label} predicate is not callable"),
        )?;
        let (iter, next_fn) = get_iterator_direct(rt, o)?;
        if rt.shadow.push(iter).is_none() || rt.shadow.push(next_fn).is_none() {
            rt.throw_range_error("Maximum call stack size exceeded");
            return Err(JsThrow);
        }
        let mut counter = 0u64;
        while let Some(v) = rt.iterator_step(iter, next_fn)? {
            let step_sp = rt.shadow.sp();
            rt.root_push(v)?;
            let pred_res = rt.call_value(
                predicate,
                JsValue::UNDEFINED,
                &[v, JsValue::from_number(counter as f64)],
            );
            match pred_res {
                Ok(res_val) => {
                    let matched = rt.to_boolean(res_val);
                    match mode {
                        IterPredMode::Some if matched => {
                            rt.shadow.pop_to(step_sp);
                            rt.iterator_close(iter, false)?;
                            return Ok(JsValue::TRUE);
                        }
                        IterPredMode::Every if !matched => {
                            rt.shadow.pop_to(step_sp);
                            rt.iterator_close(iter, false)?;
                            return Ok(JsValue::FALSE);
                        }
                        IterPredMode::Find if matched => {
                            let close_res = rt.iterator_close(iter, false);
                            rt.shadow.pop_to(step_sp);
                            close_res?;
                            return Ok(v);
                        }
                        _ => {
                            rt.shadow.pop_to(step_sp);
                        }
                    }
                }
                Err(JsThrow) => {
                    rt.shadow.pop_to(step_sp);
                    let _ = rt.iterator_close(iter, true);
                    return Err(JsThrow);
                }
            }
            counter += 1;
        }
        Ok(match mode {
            IterPredMode::Some => JsValue::FALSE,
            IterPredMode::Every => JsValue::TRUE,
            IterPredMode::Find => JsValue::UNDEFINED,
        })
    })();
    rt.shadow.pop_to(saved);
    res
}
