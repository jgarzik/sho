//! `Promise` constructor, prototype, and combinator built-in dispatch.

use crate::gc::{JsFunction, JsObject, NativeFn, ObjectKind};
use crate::intern::SYM_THEN;
use crate::runtime::{MAX_ITER_ELEMS, Runtime};
use crate::value::{JsResult, JsThrow, JsValue};

pub(super) fn call_promise_native(
    rt: &mut Runtime,
    func: NativeFn,
    this_arg: JsValue,
    args: &[JsValue],
    is_construct: bool,
) -> JsResult<JsValue> {
    let arg = |i: usize| args.get(i).copied().unwrap_or(JsValue::UNDEFINED);
    match func {
        NativeFn::PromiseCtor => {
            if !is_construct {
                rt.throw_type_error("Promise constructor cannot be invoked without 'new'");
                return Err(JsThrow);
            }
            let executor = arg(0);
            if !rt.is_callable(executor) {
                rt.throw_type_error("Promise resolver is not a function");
                return Err(JsThrow);
            }
            let saved_sp = rt.shadow.sp();
            if rt.shadow.push(executor).is_none() {
                rt.throw_range_error("Maximum call stack size exceeded");
                return Err(JsThrow);
            }
            let p_ref = rt.alloc_promise(rt.intrinsics.promise_proto);
            let p_val = JsValue::from_object(p_ref);
            let (resolve_fn, reject_fn) = rt.create_resolving_functions(p_ref);
            if rt.shadow.push(p_val).is_none()
                || rt.shadow.push(resolve_fn).is_none()
                || rt.shadow.push(reject_fn).is_none()
            {
                rt.shadow.pop_to(saved_sp);
                rt.throw_range_error("Maximum call stack size exceeded");
                return Err(JsThrow);
            }
            if rt
                .call_value(executor, JsValue::UNDEFINED, &[resolve_fn, reject_fn])
                .is_err()
            {
                if rt.is_exiting() {
                    rt.shadow.pop_to(saved_sp);
                    return Err(JsThrow);
                }
                let exc = rt.pending_exception;
                rt.pending_exception = JsValue::UNDEFINED;
                if rt
                    .call_value(reject_fn, JsValue::UNDEFINED, &[exc])
                    .is_err()
                {
                    rt.shadow.pop_to(saved_sp);
                    return Err(JsThrow);
                }
            }
            rt.shadow.pop_to(saved_sp);
            Ok(p_val)
        }
        NativeFn::PromiseResolve => rt.promise_resolve_ctor(this_arg, arg(0)),
        NativeFn::PromiseReject => {
            let (promise, _resolve, reject) = rt.new_promise_capability(this_arg)?;
            let saved_sp = rt.shadow.sp();
            if rt.shadow.push(promise).is_none() || rt.shadow.push(reject).is_none() {
                rt.shadow.pop_to(saved_sp);
                rt.throw_range_error("Maximum call stack size exceeded");
                return Err(JsThrow);
            }
            let res = rt.call_value(reject, JsValue::UNDEFINED, &[arg(0)]);
            rt.shadow.pop_to(saved_sp);
            res?;
            Ok(promise)
        }
        NativeFn::PromiseSpecies => Ok(this_arg),
        NativeFn::PromiseAll => promise_all(rt, this_arg, arg(0)),
        NativeFn::PromiseAllSettled => crate::es_modern::promise_combinator(
            rt,
            this_arg,
            arg(0),
            crate::es_modern::CombinatorKind::AllSettled,
        ),
        NativeFn::PromiseAny => crate::es_modern::promise_combinator(
            rt,
            this_arg,
            arg(0),
            crate::es_modern::CombinatorKind::Any,
        ),
        NativeFn::PromiseRace => promise_race(rt, this_arg, arg(0)),
        NativeFn::PromiseWithResolvers => crate::es_modern::promise_with_resolvers(rt, this_arg),
        NativeFn::PromiseTry => crate::es_modern::promise_try(rt, this_arg, args),
        NativeFn::PromiseProtoThen => {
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
        NativeFn::PromiseProtoCatch => {
            let then_fn = rt.get_property_sym(this_arg, SYM_THEN)?;
            rt.call_value(then_fn, this_arg, &[JsValue::UNDEFINED, arg(0)])
        }
        NativeFn::PromiseProtoFinally => {
            if !this_arg.is_object() {
                rt.throw_type_error("Promise.prototype.finally called on non-object");
                return Err(JsThrow);
            }
            let ctor = rt.species_constructor(this_arg, rt.intrinsics.promise_ctor)?;
            let on_finally = arg(0);
            let saved_sp = rt.shadow.sp();
            if rt.shadow.push(ctor).is_none() {
                rt.throw_range_error("Maximum call stack size exceeded");
                return Err(JsThrow);
            }
            let (then_fin, catch_fin) = if !rt.is_callable(on_finally) {
                (on_finally, on_finally)
            } else {
                let tf =
                    JsValue::from_object(rt.alloc_promise_finally_thunk(on_finally, ctor, false));
                if rt.shadow.push(tf).is_none() {
                    rt.shadow.pop_to(saved_sp);
                    rt.throw_range_error("Maximum call stack size exceeded");
                    return Err(JsThrow);
                }
                let cf =
                    JsValue::from_object(rt.alloc_promise_finally_thunk(on_finally, ctor, true));
                if rt.shadow.push(cf).is_none() {
                    rt.shadow.pop_to(saved_sp);
                    rt.throw_range_error("Maximum call stack size exceeded");
                    return Err(JsThrow);
                }
                (tf, cf)
            };
            let then_fn = match rt.get_property_sym(this_arg, SYM_THEN) {
                Ok(f) => f,
                Err(JsThrow) => {
                    rt.shadow.pop_to(saved_sp);
                    return Err(JsThrow);
                }
            };
            let res = rt.call_value(then_fn, this_arg, &[then_fin, catch_fin]);
            rt.shadow.pop_to(saved_sp);
            res
        }

        _ => unreachable!("unexpected NativeFn in promise"),
    }
}

fn reject_promise_cap(
    rt: &mut Runtime,
    promise: JsValue,
    reject: JsValue,
    err: JsValue,
    saved_sp: usize,
) -> JsResult<JsValue> {
    let res = rt.call_value(reject, JsValue::UNDEFINED, &[err]);
    rt.shadow.pop_to(saved_sp);
    res?;
    Ok(promise)
}

fn promise_all(rt: &mut Runtime, ctor: JsValue, iterable: JsValue) -> JsResult<JsValue> {
    if !ctor.is_object() {
        rt.throw_type_error("Promise.all called on non-object");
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
            return reject_promise_cap(rt, promise, reject, err, saved_sp);
        }
        Err(JsThrow) => {
            let err = rt.pending_exception;
            rt.pending_exception = JsValue::UNDEFINED;
            return reject_promise_cap(rt, promise, reject, err, saved_sp);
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
            return reject_promise_cap(rt, promise, reject, err, saved_sp);
        }
    };
    if rt.shadow.push(iter).is_none() || rt.shadow.push(next_fn).is_none() {
        rt.shadow.pop_to(saved_sp);
        rt.throw_range_error("Maximum call stack size exceeded");
        return Err(JsThrow);
    }

    let values_val = rt.alloc_array(Vec::new());
    let values_ref = values_val.as_object_ref().unwrap();
    if rt.shadow.push(values_val).is_none() {
        rt.shadow.pop_to(saved_sp);
        rt.throw_range_error("Maximum call stack size exceeded");
        return Err(JsThrow);
    }
    let remaining_cell = rt.alloc_promise_all_counter(1);
    if rt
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
                return reject_promise_cap(rt, promise, reject, err, saved_sp);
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
                let res = rt.call_value(resolve, JsValue::UNDEFINED, &[values_val]);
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
                "Promise.all iterable limit exceeded",
            );
            rt.pending_exception = err;
            let _ = rt.iterator_close(iter, true);
            let err = rt.pending_exception;
            rt.pending_exception = JsValue::UNDEFINED;
            return reject_promise_cap(rt, promise, reject, err, saved_sp);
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
                return reject_promise_cap(rt, promise, reject, err, saved_sp);
            }
        };
        let iter_sp = rt.shadow.sp();
        if rt.shadow.push(next_promise).is_none() {
            rt.shadow.pop_to(saved_sp);
            rt.throw_range_error("Maximum call stack size exceeded");
            return Err(JsThrow);
        }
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
        if rt.shadow.push(on_ful_val).is_none() {
            rt.shadow.pop_to(saved_sp);
            rt.throw_range_error("Maximum call stack size exceeded");
            return Err(JsThrow);
        }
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
            return reject_promise_cap(rt, promise, reject, err, saved_sp);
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
            return reject_promise_cap(rt, promise, reject, err, saved_sp);
        }
        Err(JsThrow) => {
            let err = rt.pending_exception;
            rt.pending_exception = JsValue::UNDEFINED;
            return reject_promise_cap(rt, promise, reject, err, saved_sp);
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
            return reject_promise_cap(rt, promise, reject, err, saved_sp);
        }
    };
    if rt.shadow.push(iter).is_none() || rt.shadow.push(next_fn).is_none() {
        rt.shadow.pop_to(saved_sp);
        rt.throw_range_error("Maximum call stack size exceeded");
        return Err(JsThrow);
    }

    let mut count = 0usize;
    loop {
        let step = match rt.iterator_step(iter, next_fn) {
            Ok(s) => s,
            Err(JsThrow) => {
                let err = rt.pending_exception;
                rt.pending_exception = JsValue::UNDEFINED;
                return reject_promise_cap(rt, promise, reject, err, saved_sp);
            }
        };
        let Some(next_val) = step else {
            rt.shadow.pop_to(saved_sp);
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
            return reject_promise_cap(rt, promise, reject, err, saved_sp);
        }
        count += 1;
        let next_promise = match rt.call_value(promise_resolve, ctor, &[next_val]) {
            Ok(p) => p,
            Err(JsThrow) => {
                let _ = rt.iterator_close(iter, true);
                let err = rt.pending_exception;
                rt.pending_exception = JsValue::UNDEFINED;
                return reject_promise_cap(rt, promise, reject, err, saved_sp);
            }
        };
        let iter_sp = rt.shadow.sp();
        if rt.shadow.push(next_promise).is_none() {
            rt.shadow.pop_to(saved_sp);
            rt.throw_range_error("Maximum call stack size exceeded");
            return Err(JsThrow);
        }
        let then_res = rt
            .get_property_sym(next_promise, SYM_THEN)
            .and_then(|then_fn| rt.call_value(then_fn, next_promise, &[resolve, reject]));
        rt.shadow.pop_to(iter_sp);
        if then_res.is_err() {
            let _ = rt.iterator_close(iter, true);
            let err = rt.pending_exception;
            rt.pending_exception = JsValue::UNDEFINED;
            return reject_promise_cap(rt, promise, reject, err, saved_sp);
        }
    }
}
