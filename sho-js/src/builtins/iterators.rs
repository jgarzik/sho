//! ES2025 `Iterator` constructor, `Iterator.from`, `Iterator.prototype` helpers,
//! iterator wrappers, and `%AsyncIteratorPrototype%` built-in dispatch.

use crate::gc::{
    ArrayFn, CollectionFn, IteratorFn, IteratorHelperData, IteratorHelperKind, IteratorHelperState,
    JsObject, ObjectKind, PropertyAttrs, StringFn,
};
use crate::intern::{
    SYM_CONSTRUCTOR, SYM_NEXT, SYM_PROTOTYPE, SYM_WK_ASYNC_ITERATOR, SYM_WK_ITERATOR,
    SYM_WK_TO_STRING_TAG,
};
use crate::runtime::{MAX_ITER_ELEMS, Runtime};
use crate::value::{GcRef, JsResult, JsThrow, JsValue, to_integer_or_infinity};

use super::{
    define_data, define_to_string_tag, install_accessor, install_method, install_methods,
    install_sym_method,
};

pub(super) fn install_iterator_builtins(rt: &mut Runtime, global: GcRef) {
    let iter_proto = rt.intrinsics.iterator_proto;
    let iter_ctor = rt.alloc_native_builtin(IteratorFn::Ctor);
    rt.intrinsics.iterator_ctor = iter_ctor;
    rt.define_own_data_property(
        iter_ctor,
        SYM_PROTOTYPE,
        JsValue::from_object(iter_proto),
        PropertyAttrs::CONST_HIDDEN,
    );
    install_method(rt, iter_ctor, IteratorFn::From);
    define_data(
        rt,
        global,
        "Iterator",
        JsValue::from_object(iter_ctor),
        PropertyAttrs::METHOD_DEFAULT,
    );
    install_accessor(
        rt,
        iter_proto,
        SYM_CONSTRUCTOR,
        IteratorFn::ProtoConstructorGet,
        IteratorFn::ProtoConstructorSet,
        PropertyAttrs::accessor(false, true),
    );
    install_accessor(
        rt,
        iter_proto,
        SYM_WK_TO_STRING_TAG,
        IteratorFn::ProtoToStringTagGet,
        IteratorFn::ProtoToStringTagSet,
        PropertyAttrs::accessor(false, true),
    );
    install_sym_method(
        rt,
        iter_proto,
        SYM_WK_ITERATOR,
        IteratorFn::ProtoIterator,
        PropertyAttrs::METHOD_DEFAULT,
    );
    install_methods(
        rt,
        iter_proto,
        &[
            IteratorFn::ProtoMap,
            IteratorFn::ProtoFilter,
            IteratorFn::ProtoTake,
            IteratorFn::ProtoDrop,
            IteratorFn::ProtoFlatMap,
            IteratorFn::ProtoReduce,
            IteratorFn::ProtoToArray,
            IteratorFn::ProtoForEach,
            IteratorFn::ProtoSome,
            IteratorFn::ProtoEvery,
            IteratorFn::ProtoFind,
        ],
    );
    let iter_helper_proto = rt.intrinsics.iterator_helper_proto;
    install_methods(
        rt,
        iter_helper_proto,
        &[IteratorFn::HelperProtoNext, IteratorFn::HelperProtoReturn],
    );
    define_to_string_tag(rt, iter_helper_proto, "Iterator Helper");

    let wrap_iter_proto = rt.intrinsics.wrap_for_valid_iterator_proto;
    install_methods(
        rt,
        wrap_iter_proto,
        &[
            IteratorFn::WrapForValidIterProtoNext,
            IteratorFn::WrapForValidIterProtoReturn,
        ],
    );

    install_method(
        rt,
        rt.intrinsics.array_iterator_proto,
        ArrayFn::IterProtoNext,
    );
    define_to_string_tag(rt, rt.intrinsics.array_iterator_proto, "Array Iterator");
    install_method(
        rt,
        rt.intrinsics.string_iterator_proto,
        StringFn::IterProtoNext,
    );
    define_to_string_tag(rt, rt.intrinsics.string_iterator_proto, "String Iterator");
    install_method(
        rt,
        rt.intrinsics.map_iterator_proto,
        CollectionFn::MapIterProtoNext,
    );
    define_to_string_tag(rt, rt.intrinsics.map_iterator_proto, "Map Iterator");
    install_method(
        rt,
        rt.intrinsics.set_iterator_proto,
        CollectionFn::SetIterProtoNext,
    );
    define_to_string_tag(rt, rt.intrinsics.set_iterator_proto, "Set Iterator");

    // `%AsyncIteratorPrototype%` (ECMA-262 27.1.3)
    install_sym_method(
        rt,
        rt.intrinsics.async_iterator_proto,
        SYM_WK_ASYNC_ITERATOR,
        IteratorFn::AsyncIteratorProtoAsyncIterator,
        PropertyAttrs::METHOD_DEFAULT,
    );
}

pub(super) fn call_iterator_native(
    rt: &mut Runtime,
    func: IteratorFn,
    this_arg: JsValue,
    args: &[JsValue],
    is_construct: bool,
) -> JsResult<JsValue> {
    let arg = |i: usize| args.get(i).copied().unwrap_or(JsValue::UNDEFINED);
    match func {
        IteratorFn::Ctor => iterator_ctor(rt, is_construct),
        IteratorFn::From => iterator_from(rt, arg(0)),
        IteratorFn::ProtoConstructorGet => Ok(iterator_proto_constructor_get(rt)),
        IteratorFn::ProtoConstructorSet => iterator_proto_constructor_set(rt, this_arg, arg(0)),
        IteratorFn::ProtoToStringTagGet => Ok(iterator_proto_to_string_tag_get(rt)),
        IteratorFn::ProtoToStringTagSet => iterator_proto_to_string_tag_set(rt, this_arg, arg(0)),
        IteratorFn::ProtoIterator => Ok(this_arg),
        IteratorFn::ProtoMap => iterator_proto_map(rt, this_arg, arg(0)),
        IteratorFn::ProtoFilter => iterator_proto_filter(rt, this_arg, arg(0)),
        IteratorFn::ProtoTake => iterator_proto_take(rt, this_arg, arg(0)),
        IteratorFn::ProtoDrop => iterator_proto_drop(rt, this_arg, arg(0)),
        IteratorFn::ProtoFlatMap => iterator_proto_flat_map(rt, this_arg, arg(0)),
        IteratorFn::ProtoReduce => iterator_proto_reduce(rt, this_arg, args),
        IteratorFn::ProtoToArray => iterator_proto_to_array(rt, this_arg),
        IteratorFn::ProtoForEach => iterator_proto_for_each(rt, this_arg, arg(0)),
        IteratorFn::ProtoSome => iterator_proto_predicate(rt, this_arg, arg(0), IterPredMode::Some),
        IteratorFn::ProtoEvery => {
            iterator_proto_predicate(rt, this_arg, arg(0), IterPredMode::Every)
        }
        IteratorFn::ProtoFind => iterator_proto_predicate(rt, this_arg, arg(0), IterPredMode::Find),
        IteratorFn::HelperProtoNext => iterator_helper_next(rt, this_arg),
        IteratorFn::HelperProtoReturn => iterator_helper_return(rt, this_arg),
        IteratorFn::WrapForValidIterProtoNext => wrap_for_valid_iter_next(rt, this_arg),
        IteratorFn::WrapForValidIterProtoReturn => wrap_for_valid_iter_return(rt, this_arg),
        IteratorFn::AsyncIteratorProtoAsyncIterator => Ok(this_arg),
    }
}

fn iterator_ctor(rt: &mut Runtime, is_construct: bool) -> JsResult<JsValue> {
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
fn setter_ignores_proto_props(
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

fn iterator_proto_constructor_get(rt: &Runtime) -> JsValue {
    JsValue::from_object(rt.intrinsics.iterator_ctor)
}

fn iterator_proto_constructor_set(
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

fn iterator_proto_to_string_tag_get(rt: &mut Runtime) -> JsValue {
    rt.alloc_string("Iterator")
}

fn iterator_proto_to_string_tag_set(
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
    rt.root_push(iter)?;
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
fn iterator_from(rt: &mut Runtime, arg: JsValue) -> JsResult<JsValue> {
    rt.root_push(arg)?;
    let (iter, next_fn) = get_iterator_flattenable(rt, arg, true)?;
    rt.root_push_all(&[iter, next_fn])?;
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
}

fn wrap_for_valid_iter_next(rt: &mut Runtime, this_arg: JsValue) -> JsResult<JsValue> {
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

fn wrap_for_valid_iter_return(rt: &mut Runtime, this_arg: JsValue) -> JsResult<JsValue> {
    let Some(r) = this_arg.as_object_ref() else {
        rt.throw_type_error("Incompatible receiver for iterator wrapper");
        return Err(JsThrow);
    };
    let ObjectKind::WrapForValidIterator { iter, .. } = rt.heap.get_object(r).kind else {
        rt.throw_type_error("Incompatible receiver for iterator wrapper");
        return Err(JsThrow);
    };
    rt.root_push(iter)?;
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

fn iterator_proto_map(rt: &mut Runtime, this_arg: JsValue, mapper: JsValue) -> JsResult<JsValue> {
    let o = require_object_this(rt, this_arg, "map")?;
    rt.root_push_all(&[o, mapper])?;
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
}

fn iterator_proto_filter(
    rt: &mut Runtime,
    this_arg: JsValue,
    predicate: JsValue,
) -> JsResult<JsValue> {
    let o = require_object_this(rt, this_arg, "filter")?;
    rt.root_push_all(&[o, predicate])?;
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
}

fn iterator_proto_take(
    rt: &mut Runtime,
    this_arg: JsValue,
    limit_arg: JsValue,
) -> JsResult<JsValue> {
    let o = require_object_this(rt, this_arg, "take")?;
    rt.root_push_all(&[o, limit_arg])?;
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
}

fn iterator_proto_drop(
    rt: &mut Runtime,
    this_arg: JsValue,
    limit_arg: JsValue,
) -> JsResult<JsValue> {
    let o = require_object_this(rt, this_arg, "drop")?;
    rt.root_push_all(&[o, limit_arg])?;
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
}

fn iterator_proto_flat_map(
    rt: &mut Runtime,
    this_arg: JsValue,
    mapper: JsValue,
) -> JsResult<JsValue> {
    let o = require_object_this(rt, this_arg, "flatMap")?;
    rt.root_push_all(&[o, mapper])?;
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
}

fn iterator_helper_next(rt: &mut Runtime, this_arg: JsValue) -> JsResult<JsValue> {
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

    if rt.root_push_all(&[this_arg, u_iter, u_next]).is_err() {
        if let ObjectKind::IteratorHelper(h) = &mut rt.heap.get_object_mut(r).kind {
            h.state = IteratorHelperState::Completed;
        }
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

fn iterator_helper_return(rt: &mut Runtime, this_arg: JsValue) -> JsResult<JsValue> {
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
    rt.root_push_all(&[u_iter, inner_iter])?;
    if !inner_iter.is_undefined() && rt.iterator_close(inner_iter, false).is_err() {
        let _ = rt.iterator_close(u_iter, true);
        return Err(JsThrow);
    }
    rt.iterator_close(u_iter, false)?;
    rt.alloc_iter_result(JsValue::UNDEFINED, true)
}

fn iterator_proto_to_array(rt: &mut Runtime, this_arg: JsValue) -> JsResult<JsValue> {
    let o = require_object_this(rt, this_arg, "toArray")?;
    rt.root_push(o)?;
    let (iter, next_fn) = get_iterator_direct(rt, o)?;
    rt.root_push_all(&[iter, next_fn])?;
    let arr = rt.alloc_array(Vec::new());
    let arr_ref = arr.as_object_ref().unwrap();
    rt.root_push(arr)?;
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
}

fn iterator_proto_for_each(
    rt: &mut Runtime,
    this_arg: JsValue,
    procedure: JsValue,
) -> JsResult<JsValue> {
    let o = require_object_this(rt, this_arg, "forEach")?;
    rt.root_push_all(&[o, procedure])?;
    validate_callable_or_close(
        rt,
        o,
        procedure,
        "Iterator.prototype.forEach callback is not callable",
    )?;
    let (iter, next_fn) = get_iterator_direct(rt, o)?;
    rt.root_push_all(&[iter, next_fn])?;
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
}

fn iterator_proto_reduce(
    rt: &mut Runtime,
    this_arg: JsValue,
    args: &[JsValue],
) -> JsResult<JsValue> {
    let o = require_object_this(rt, this_arg, "reduce")?;
    let reducer = args.first().copied().unwrap_or(JsValue::UNDEFINED);
    let has_init = args.len() >= 2;
    let init_val = args.get(1).copied().unwrap_or(JsValue::UNDEFINED);
    rt.root_push_all(&[o, reducer, init_val])?;
    validate_callable_or_close(
        rt,
        o,
        reducer,
        "Iterator.prototype.reduce callback is not callable",
    )?;
    let (iter, next_fn) = get_iterator_direct(rt, o)?;
    rt.root_push_all(&[iter, next_fn])?;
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
    if rt.root_push(acc).is_err() {
        let _ = rt.iterator_close(iter, true);
        return Err(JsThrow);
    }
    while let Some(v) = rt.iterator_step(iter, next_fn)? {
        let step_sp = rt.shadow.sp();
        if rt.root_push(v).is_err() {
            let _ = rt.iterator_close(iter, true);
            rt.shadow.pop_to(step_sp);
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
}

enum IterPredMode {
    Some,
    Every,
    Find,
}

fn iterator_proto_predicate(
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
    rt.root_push_all(&[o, predicate])?;
    validate_callable_or_close(
        rt,
        o,
        predicate,
        &format!("Iterator.prototype.{label} predicate is not callable"),
    )?;
    let (iter, next_fn) = get_iterator_direct(rt, o)?;
    rt.root_push_all(&[iter, next_fn])?;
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
}
