//! `Array` and `ArrayIterator` built-in dispatch and array-like helpers.

use crate::gc::{BuiltinIterator, IterKind, JsObject, NativeFn, ObjectKind};
use crate::intern::{SYM_LENGTH, SYM_WK_IS_CONCAT_SPREADABLE, SYM_WK_ITERATOR};
use crate::runtime::{MAX_ITER_ELEMS, Runtime};
use crate::value::{GcRef, JsResult, JsThrow, JsValue, to_integer_or_infinity};

use super::string::normalize_idx;
use super::{
    MAX_ARRAY_ALLOC_LEN, MAX_SAFE_ARRAY_LENGTH, call_native, root_value, to_object_for_array_method,
};

pub(super) fn call_array_native(
    rt: &mut Runtime,
    func: NativeFn,
    this_arg: JsValue,
    args: &[JsValue],
    _is_construct: bool,
) -> JsResult<JsValue> {
    let arg = |i: usize| args.get(i).copied().unwrap_or(JsValue::UNDEFINED);
    match func {
        NativeFn::ArrayCtor => {
            if args.len() == 1
                && let Some(n) = args[0].as_number()
            {
                let len = crate::value::to_uint32(n);
                if f64::from(len) != n {
                    rt.throw_range_error("Invalid array length");
                    return Err(JsThrow);
                }
                let mut elems = Vec::new();
                if elems.try_reserve_exact(len as usize).is_err() {
                    rt.throw_range_error("Invalid array length");
                    return Err(JsThrow);
                }
                elems.resize(len as usize, JsValue::UNDEFINED);
                return Ok(rt.alloc_array(elems));
            }
            Ok(rt.alloc_array(args.to_vec()))
        }
        NativeFn::ArrayIsArray => Ok(JsValue::from_bool(crate::proxy::is_array_checked(
            rt,
            arg(0),
        )?)),
        NativeFn::ArrayOf => Ok(rt.alloc_array(args.to_vec())),
        NativeFn::ArrayFrom => {
            let src = arg(0);
            let map_fn = arg(1);
            let map_this = arg(2);
            if src.is_nullish() {
                rt.throw_type_error("Cannot convert undefined or null to object");
                return Err(JsThrow);
            }
            let has_map = !map_fn.is_undefined();
            if has_map && !rt.is_callable(map_fn) {
                rt.throw_type_error("Array.from mapFn is not a function");
                return Err(JsThrow);
            }
            let (saved_sp, out_val, out_ref) = alloc_rooted_empty_array(rt)?;
            let iter_method = match rt.get_method(src, SYM_WK_ITERATOR) {
                Ok(m) => m,
                Err(JsThrow) => {
                    rt.shadow.pop_to(saved_sp);
                    return Err(JsThrow);
                }
            };
            if let Some(method) = iter_method {
                let (iter, next_fn) = match rt.get_iterator_with_method(src, method) {
                    Ok(pair) => pair,
                    Err(JsThrow) => {
                        rt.shadow.pop_to(saved_sp);
                        return Err(JsThrow);
                    }
                };
                if rt.shadow.push(iter).is_none() || rt.shadow.push(next_fn).is_none() {
                    rt.shadow.pop_to(saved_sp);
                    rt.throw_range_error("Maximum call stack size exceeded");
                    return Err(JsThrow);
                }
                let mut k = 0usize;
                loop {
                    let step = match rt.iterator_step(iter, next_fn) {
                        Ok(s) => s,
                        Err(JsThrow) => {
                            rt.shadow.pop_to(saved_sp);
                            return Err(JsThrow);
                        }
                    };
                    let Some(item) = step else {
                        break;
                    };
                    if k >= MAX_ITER_ELEMS {
                        rt.throw_range_error("Invalid array length");
                        let _ = rt.iterator_close(iter, true);
                        rt.shadow.pop_to(saved_sp);
                        return Err(JsThrow);
                    }
                    let final_item = if has_map {
                        match rt.call_value(
                            map_fn,
                            map_this,
                            &[item, JsValue::from_number(k as f64)],
                        ) {
                            Ok(v) => v,
                            Err(JsThrow) => {
                                let _ = rt.iterator_close(iter, true);
                                rt.shadow.pop_to(saved_sp);
                                return Err(JsThrow);
                            }
                        }
                    } else {
                        item
                    };
                    push_array_elem(rt, out_ref, final_item);
                    k += 1;
                }
                rt.shadow.pop_to(saved_sp);
                return Ok(out_val);
            }

            // Array-like fallback
            let len_v = match rt.get_property_sym(src, SYM_LENGTH) {
                Ok(v) => v,
                Err(JsThrow) => {
                    rt.shadow.pop_to(saved_sp);
                    return Err(JsThrow);
                }
            };
            let len_f = match rt.to_number(len_v) {
                Ok(n) => n,
                Err(JsThrow) => {
                    rt.shadow.pop_to(saved_sp);
                    return Err(JsThrow);
                }
            };
            let len = match bounded_alloc_len(rt, len_f) {
                Ok(n) => n,
                Err(JsThrow) => {
                    rt.shadow.pop_to(saved_sp);
                    return Err(JsThrow);
                }
            };
            for i in 0..len {
                let item = match rt.get_property_val(src, JsValue::from_number(i as f64)) {
                    Ok(v) => v,
                    Err(JsThrow) => {
                        rt.shadow.pop_to(saved_sp);
                        return Err(JsThrow);
                    }
                };
                let final_item = if has_map {
                    match rt.call_value(map_fn, map_this, &[item, JsValue::from_number(i as f64)]) {
                        Ok(v) => v,
                        Err(JsThrow) => {
                            rt.shadow.pop_to(saved_sp);
                            return Err(JsThrow);
                        }
                    }
                } else {
                    item
                };
                push_array_elem(rt, out_ref, final_item);
            }
            rt.shadow.pop_to(saved_sp);
            Ok(out_val)
        }
        NativeFn::ArrayProtoPush => {
            let obj = to_object_for_array_method(rt, this_arg)?;
            if let Some(r) = is_plain_array(rt, obj)
                && !proto_chain_has_indexed_or_exotic(rt, r)
            {
                let (frozen, extensible) = {
                    let o = rt.heap.get_object(r);
                    (o.frozen_elements, o.extensible)
                };
                if frozen || (!extensible && !args.is_empty()) {
                    rt.throw_type_error("Cannot add property to non-extensible or frozen Array");
                    return Err(JsThrow);
                }
                if let ObjectKind::Array(elems) = &mut rt.heap.get_object_mut(r).kind {
                    elems.extend_from_slice(args);
                    return Ok(JsValue::from_number(elems.len() as f64));
                }
            }
            let saved_sp = root_value(rt, obj)?;
            let res = (|| -> JsResult<JsValue> {
                let len = length_of_array_like_u64(rt, obj)?;
                let arg_count = args.len() as u64;
                if len.saturating_add(arg_count) > MAX_SAFE_ARRAY_LENGTH {
                    rt.throw_type_error("Array length exceeds 2^53 - 1");
                    return Err(JsThrow);
                }
                let mut cur = len;
                for &v in args {
                    rt.set_property_val(obj, JsValue::from_number(cur as f64), v, true)?;
                    cur += 1;
                }
                rt.set_property_sym(obj, SYM_LENGTH, JsValue::from_number(cur as f64), true)?;
                Ok(JsValue::from_number(cur as f64))
            })();
            rt.shadow.pop_to(saved_sp);
            res
        }
        NativeFn::ArrayProtoPop => {
            let obj = to_object_for_array_method(rt, this_arg)?;
            if let Some(r) = is_plain_array(rt, obj)
                && !proto_chain_has_indexed_or_exotic(rt, r)
            {
                let (frozen, sealed) = {
                    let o = rt.heap.get_object(r);
                    (o.frozen_elements, o.sealed_elements)
                };
                if frozen {
                    rt.throw_type_error("Cannot pop from frozen Array");
                    return Err(JsThrow);
                }
                if let ObjectKind::Array(elems) = &mut rt.heap.get_object_mut(r).kind {
                    if sealed && !elems.is_empty() {
                        rt.throw_type_error("Cannot delete property of sealed Array");
                        return Err(JsThrow);
                    }
                    let popped = elems.pop().unwrap_or(JsValue::UNDEFINED);
                    return Ok(if popped.is_empty() {
                        JsValue::UNDEFINED
                    } else {
                        popped
                    });
                }
            }
            let saved_sp = root_value(rt, obj)?;
            let res = (|| -> JsResult<JsValue> {
                let len = length_of_array_like_u64(rt, obj)?;
                if len == 0 {
                    rt.set_property_sym(obj, SYM_LENGTH, JsValue::from_number(0.0), true)?;
                    return Ok(JsValue::UNDEFINED);
                }
                let new_len = len - 1;
                let idx_v = JsValue::from_number(new_len as f64);
                let elem = rt.get_property_val(obj, idx_v)?;
                if rt.shadow.push(elem).is_none() {
                    rt.throw_range_error("Maximum call stack size exceeded");
                    return Err(JsThrow);
                }
                rt.delete_property_val(obj, idx_v, true)?;
                rt.set_property_sym(obj, SYM_LENGTH, JsValue::from_number(new_len as f64), true)?;
                Ok(elem)
            })();
            rt.shadow.pop_to(saved_sp);
            res
        }
        NativeFn::ArrayProtoShift => {
            let obj = to_object_for_array_method(rt, this_arg)?;
            if let Some(r) = is_plain_array(rt, obj)
                && !proto_chain_has_indexed_or_exotic(rt, r)
            {
                let (frozen, sealed) = {
                    let o = rt.heap.get_object(r);
                    (o.frozen_elements, o.sealed_elements)
                };
                if frozen {
                    rt.throw_type_error("Cannot shift from frozen Array");
                    return Err(JsThrow);
                }
                if let ObjectKind::Array(elems) = &mut rt.heap.get_object_mut(r).kind {
                    if elems.is_empty() {
                        return Ok(JsValue::UNDEFINED);
                    }
                    if sealed {
                        rt.throw_type_error("Cannot delete property of sealed Array");
                        return Err(JsThrow);
                    }
                    let first = elems.remove(0);
                    return Ok(if first.is_empty() {
                        JsValue::UNDEFINED
                    } else {
                        first
                    });
                }
            }
            let saved_sp = root_value(rt, obj)?;
            let res = (|| -> JsResult<JsValue> {
                let len = length_of_array_like(rt, obj)?;
                if len == 0 {
                    array_like_set_length(rt, obj, 0)?;
                    return Ok(JsValue::UNDEFINED);
                }
                let first = array_like_get_index(rt, obj, 0)?;
                if rt.shadow.push(first).is_none() {
                    rt.throw_range_error("Maximum call stack size exceeded");
                    return Err(JsThrow);
                }
                for k in 1..len {
                    if array_like_has_index(rt, obj, k)? {
                        let v = array_like_get_index(rt, obj, k)?;
                        array_like_set_index(rt, obj, k - 1, v)?;
                    } else {
                        array_like_delete_index(rt, obj, k - 1)?;
                    }
                }
                array_like_delete_index(rt, obj, len - 1)?;
                array_like_set_length(rt, obj, len - 1)?;
                Ok(first)
            })();
            rt.shadow.pop_to(saved_sp);
            res
        }
        NativeFn::ArrayProtoUnshift => {
            let obj = to_object_for_array_method(rt, this_arg)?;
            if let Some(r) = is_plain_array(rt, obj)
                && !proto_chain_has_indexed_or_exotic(rt, r)
            {
                let (frozen, extensible) = {
                    let o = rt.heap.get_object(r);
                    (o.frozen_elements, o.extensible)
                };
                if frozen || (!extensible && !args.is_empty()) {
                    rt.throw_type_error("Cannot add property to non-extensible or frozen Array");
                    return Err(JsThrow);
                }
                if let ObjectKind::Array(elems) = &mut rt.heap.get_object_mut(r).kind {
                    for (i, &a) in args.iter().enumerate() {
                        elems.insert(i, a);
                    }
                    return Ok(JsValue::from_number(elems.len() as f64));
                }
            }
            let saved_sp = root_value(rt, obj)?;
            let res = (|| -> JsResult<JsValue> {
                let len = length_of_array_like(rt, obj)?;
                let arg_count = args.len();
                if arg_count > 0 {
                    if (len as u64).saturating_add(arg_count as u64) > MAX_SAFE_ARRAY_LENGTH {
                        rt.throw_type_error("Array length exceeds 2^53 - 1");
                        return Err(JsThrow);
                    }
                    for k in (0..len).rev() {
                        if array_like_has_index(rt, obj, k)? {
                            let v = array_like_get_index(rt, obj, k)?;
                            array_like_set_index(rt, obj, k + arg_count, v)?;
                        } else {
                            array_like_delete_index(rt, obj, k + arg_count)?;
                        }
                    }
                    for (j, &a) in args.iter().enumerate() {
                        array_like_set_index(rt, obj, j, a)?;
                    }
                }
                let new_len = len + arg_count;
                array_like_set_length(rt, obj, new_len)?;
                Ok(JsValue::from_number(new_len as f64))
            })();
            rt.shadow.pop_to(saved_sp);
            res
        }
        NativeFn::ArrayProtoSlice => {
            let obj = to_object_for_array_method(rt, this_arg)?;
            let saved_sp = root_value(rt, obj)?;
            let res = (|| -> JsResult<JsValue> {
                let len = length_of_array_like(rt, obj)?;
                let len_i = len as isize;
                let start = if arg(0).is_undefined() {
                    0
                } else {
                    to_integer_or_infinity(rt.to_number(arg(0))?) as isize
                };
                let end = if arg(1).is_undefined() {
                    len_i
                } else {
                    to_integer_or_infinity(rt.to_number(arg(1))?) as isize
                };
                let a = normalize_idx(start, len_i);
                let b = normalize_idx(end, len_i);
                if let Some(r) = is_plain_array(rt, obj)
                    && !proto_chain_has_indexed_or_exotic(rt, r)
                    && let ObjectKind::Array(elems) = &rt.heap.get_object(r).kind
                    && elems.len() == len
                {
                    let out = if a < b {
                        elems.iter_vals().skip(a).take(b - a).collect()
                    } else {
                        Vec::new()
                    };
                    return Ok(rt.alloc_array(out));
                }
                let out_val = rt.alloc_array(Vec::with_capacity(b.saturating_sub(a)));
                let out_ref = out_val.as_object_ref().unwrap();
                if rt.shadow.push(out_val).is_none() {
                    rt.throw_range_error("Maximum call stack size exceeded");
                    return Err(JsThrow);
                }
                for k in a..b {
                    if array_like_has_index(rt, obj, k)? {
                        let v = array_like_get_index(rt, obj, k)?;
                        push_array_elem(rt, out_ref, v);
                    } else {
                        push_array_elem(rt, out_ref, JsValue::EMPTY);
                    }
                }
                Ok(out_val)
            })();
            rt.shadow.pop_to(saved_sp);
            res
        }
        NativeFn::ArrayProtoSplice => {
            let obj = to_object_for_array_method(rt, this_arg)?;
            let saved_sp = root_value(rt, obj)?;
            let res = (|| -> JsResult<JsValue> {
                let len = length_of_array_like(rt, obj)?;
                let len_i = len as isize;
                let start_raw = if args.is_empty() {
                    0
                } else {
                    to_integer_or_infinity(rt.to_number(arg(0))?) as isize
                };
                let start = normalize_idx(start_raw, len_i);
                let del_count = if args.is_empty() {
                    0
                } else if args.len() < 2 {
                    len.saturating_sub(start)
                } else {
                    let d = to_integer_or_infinity(rt.to_number(arg(1))?).max(0.0) as usize;
                    d.min(len.saturating_sub(start))
                };
                let inserts = if args.len() > 2 { &args[2..] } else { &[] };
                let insert_count = inserts.len();
                if let Some(r) = is_plain_array(rt, obj)
                    && !proto_chain_has_indexed_or_exotic(rt, r)
                {
                    let (frozen, sealed, extensible, same_len) = {
                        let o = rt.heap.get_object(r);
                        let same = match &o.kind {
                            ObjectKind::Array(elems) => elems.len() == len,
                            _ => false,
                        };
                        (o.frozen_elements, o.sealed_elements, o.extensible, same)
                    };
                    if same_len {
                        if frozen
                            || (sealed && del_count != insert_count)
                            || (!extensible && insert_count > del_count)
                        {
                            rt.throw_type_error(
                                "Cannot splice frozen, sealed, or non-extensible Array",
                            );
                            return Err(JsThrow);
                        }
                        if let ObjectKind::Array(elems) = &mut rt.heap.get_object_mut(r).kind {
                            let removed: Vec<JsValue> = elems.with_vec_mut(|v| {
                                v.splice(start..start + del_count, inserts.iter().copied())
                                    .collect()
                            });
                            return Ok(rt.alloc_array(removed));
                        }
                    }
                }
                let out_val = rt.alloc_array(Vec::with_capacity(del_count));
                let out_ref = out_val.as_object_ref().unwrap();
                if rt.shadow.push(out_val).is_none() {
                    rt.throw_range_error("Maximum call stack size exceeded");
                    return Err(JsThrow);
                }
                for k in 0..del_count {
                    let from = start + k;
                    if array_like_has_index(rt, obj, from)? {
                        let v = array_like_get_index(rt, obj, from)?;
                        push_array_elem(rt, out_ref, v);
                    } else {
                        push_array_elem(rt, out_ref, JsValue::EMPTY);
                    }
                }
                if insert_count < del_count {
                    for k in start..(len - del_count) {
                        let from = k + del_count;
                        let to = k + insert_count;
                        if array_like_has_index(rt, obj, from)? {
                            let v = array_like_get_index(rt, obj, from)?;
                            array_like_set_index(rt, obj, to, v)?;
                        } else {
                            array_like_delete_index(rt, obj, to)?;
                        }
                    }
                    for k in ((len - del_count + insert_count)..len).rev() {
                        array_like_delete_index(rt, obj, k)?;
                    }
                } else if insert_count > del_count {
                    for k in (start..(len - del_count)).rev() {
                        let from = k + del_count;
                        let to = k + insert_count;
                        if array_like_has_index(rt, obj, from)? {
                            let v = array_like_get_index(rt, obj, from)?;
                            array_like_set_index(rt, obj, to, v)?;
                        } else {
                            array_like_delete_index(rt, obj, to)?;
                        }
                    }
                }
                for (i, &item) in inserts.iter().enumerate() {
                    array_like_set_index(rt, obj, start + i, item)?;
                }
                array_like_set_length(rt, obj, len - del_count + insert_count)?;
                Ok(out_val)
            })();
            rt.shadow.pop_to(saved_sp);
            res
        }
        NativeFn::ArrayProtoConcat => {
            let obj = to_object_for_array_method(rt, this_arg)?;
            let saved_sp = root_value(rt, obj)?;
            let res = (|| -> JsResult<JsValue> {
                let out_val = rt.alloc_array(Vec::new());
                let out_ref = out_val.as_object_ref().unwrap();
                if rt.shadow.push(out_val).is_none() {
                    rt.throw_range_error("Maximum call stack size exceeded");
                    return Err(JsThrow);
                }
                let mut items = Vec::with_capacity(1 + args.len());
                items.push(obj);
                items.extend_from_slice(args);
                for item in items {
                    if is_concat_spreadable(rt, item)? {
                        if let Some(r) = is_plain_array(rt, item)
                            && !proto_chain_has_indexed_or_exotic(rt, r)
                            && let ObjectKind::Array(elems) = &rt.heap.get_object(r).kind
                        {
                            let snapshot = elems.clone();
                            let new_total = array_len(rt, out_ref).saturating_add(snapshot.len());
                            if new_total > MAX_ARRAY_ALLOC_LEN {
                                rt.throw_range_error("Invalid array length");
                                return Err(JsThrow);
                            }
                            if let ObjectKind::Array(out_elems) =
                                &mut rt.heap.get_object_mut(out_ref).kind
                            {
                                for v in snapshot.iter_vals() {
                                    out_elems.push(v);
                                }
                            }
                            rt.heap.charge_bytes(snapshot.len().saturating_mul(8));
                            continue;
                        }
                        let len = length_of_array_like(rt, item)?;
                        for i in 0..len {
                            if array_like_has_index(rt, item, i)? {
                                let elem = array_like_get_index(rt, item, i)?;
                                push_array_elem_bounded(rt, out_ref, elem)?;
                            } else {
                                push_array_elem_bounded(rt, out_ref, JsValue::EMPTY)?;
                            }
                        }
                    } else {
                        push_array_elem_bounded(rt, out_ref, item)?;
                    }
                }
                Ok(out_val)
            })();
            rt.shadow.pop_to(saved_sp);
            res
        }
        NativeFn::ArrayProtoToString => {
            let obj = to_object_for_array_method(rt, this_arg)?;
            let saved_sp = root_value(rt, obj)?;
            let res = (|| -> JsResult<JsValue> {
                let sym_join = rt.interner.intern("join");
                let func = rt.get_property_sym(obj, sym_join)?;
                if rt.is_callable(func) {
                    rt.call_value(func, obj, &[])
                } else {
                    call_native(rt, NativeFn::ObjectProtoToString, obj, &[], false)
                }
            })();
            rt.shadow.pop_to(saved_sp);
            res
        }
        NativeFn::ArrayProtoJoin => {
            let obj = to_object_for_array_method(rt, this_arg)?;
            let saved_sp = root_value(rt, obj)?;
            let res = (|| -> JsResult<JsValue> {
                let len = length_of_array_like(rt, obj)?;
                let sep = if arg(0).is_undefined() {
                    ",".to_owned()
                } else {
                    rt.to_string_rust(arg(0))?
                };
                let mut parts = Vec::with_capacity(len);
                for i in 0..len {
                    let item = array_like_get_index(rt, obj, i)?;
                    if item.is_nullish() || item.is_empty() {
                        parts.push(String::new());
                    } else {
                        parts.push(rt.to_string_rust(item)?);
                    }
                }
                Ok(rt.alloc_string(parts.join(&sep)))
            })();
            rt.shadow.pop_to(saved_sp);
            res
        }
        NativeFn::ArrayProtoIndexOf => {
            let obj = to_object_for_array_method(rt, this_arg)?;
            let saved_sp = root_value(rt, obj)?;
            let res = (|| -> JsResult<JsValue> {
                let len = length_of_array_like(rt, obj)?;
                if len == 0 {
                    return Ok(JsValue::from_number(-1.0));
                }
                let needle = arg(0);
                let from = if args.len() > 1 {
                    let n = to_integer_or_infinity(rt.to_number(arg(1))?);
                    if n >= len as f64 {
                        return Ok(JsValue::from_number(-1.0));
                    }
                    normalize_idx(n as isize, len as isize)
                } else {
                    0
                };
                if let Some(r) = is_plain_array(rt, obj)
                    && !proto_chain_has_indexed_or_exotic(rt, r)
                    && let ObjectKind::Array(elems) = &rt.heap.get_object(r).kind
                {
                    let end = len.min(elems.len());
                    for i in from.min(end)..end {
                        let item = elems.get_val(i).unwrap_or(JsValue::EMPTY);
                        if !item.is_empty() && rt.strict_eq(item, needle) {
                            return Ok(JsValue::from_number(i as f64));
                        }
                    }
                    return Ok(JsValue::from_number(-1.0));
                }
                for i in from..len {
                    if array_like_has_index(rt, obj, i)? {
                        let item = array_like_get_index(rt, obj, i)?;
                        if rt.strict_eq(item, needle) {
                            return Ok(JsValue::from_number(i as f64));
                        }
                    }
                }
                Ok(JsValue::from_number(-1.0))
            })();
            rt.shadow.pop_to(saved_sp);
            res
        }
        NativeFn::ArrayProtoLastIndexOf => {
            let obj = to_object_for_array_method(rt, this_arg)?;
            let saved_sp = root_value(rt, obj)?;
            let res = (|| -> JsResult<JsValue> {
                let len = length_of_array_like(rt, obj)?;
                if len == 0 {
                    return Ok(JsValue::from_number(-1.0));
                }
                let needle = arg(0);
                let from = if args.len() > 1 {
                    let n = to_integer_or_infinity(rt.to_number(arg(1))?) as isize;
                    if n < 0 {
                        let idx = len as isize + n;
                        if idx < 0 {
                            return Ok(JsValue::from_number(-1.0));
                        }
                        idx as usize
                    } else {
                        (n as usize).min(len - 1)
                    }
                } else {
                    len - 1
                };
                if let Some(r) = is_plain_array(rt, obj)
                    && !proto_chain_has_indexed_or_exotic(rt, r)
                    && let ObjectKind::Array(elems) = &rt.heap.get_object(r).kind
                {
                    let end = from.min(elems.len().saturating_sub(1));
                    if !elems.is_empty() {
                        for i in (0..=end).rev() {
                            let item = elems.get_val(i).unwrap_or(JsValue::EMPTY);
                            if !item.is_empty() && rt.strict_eq(item, needle) {
                                return Ok(JsValue::from_number(i as f64));
                            }
                        }
                    }
                    return Ok(JsValue::from_number(-1.0));
                }
                for i in (0..=from).rev() {
                    if array_like_has_index(rt, obj, i)? {
                        let item = array_like_get_index(rt, obj, i)?;
                        if rt.strict_eq(item, needle) {
                            return Ok(JsValue::from_number(i as f64));
                        }
                    }
                }
                Ok(JsValue::from_number(-1.0))
            })();
            rt.shadow.pop_to(saved_sp);
            res
        }
        NativeFn::ArrayProtoIncludes => {
            let obj = to_object_for_array_method(rt, this_arg)?;
            let saved_sp = root_value(rt, obj)?;
            let res = (|| -> JsResult<JsValue> {
                let len = length_of_array_like(rt, obj)?;
                if len == 0 {
                    return Ok(JsValue::FALSE);
                }
                let needle = arg(0);
                let from = if args.len() > 1 {
                    let n = to_integer_or_infinity(rt.to_number(arg(1))?);
                    if n >= len as f64 {
                        return Ok(JsValue::FALSE);
                    }
                    normalize_idx(n as isize, len as isize)
                } else {
                    0
                };
                if let Some(r) = is_plain_array(rt, obj)
                    && !proto_chain_has_indexed_or_exotic(rt, r)
                    && let ObjectKind::Array(elems) = &rt.heap.get_object(r).kind
                {
                    let end = len.min(elems.len());
                    for i in from.min(end)..end {
                        let v = elems.get_val(i).unwrap_or(JsValue::EMPTY);
                        let eff = if v.is_empty() { JsValue::UNDEFINED } else { v };
                        if rt.same_value_zero(eff, needle) {
                            return Ok(JsValue::TRUE);
                        }
                    }
                    if end < len && rt.same_value_zero(JsValue::UNDEFINED, needle) {
                        return Ok(JsValue::TRUE);
                    }
                    return Ok(JsValue::FALSE);
                }
                for i in from..len {
                    let item = array_like_get_index(rt, obj, i)?;
                    if rt.same_value_zero(item, needle) {
                        return Ok(JsValue::TRUE);
                    }
                }
                Ok(JsValue::FALSE)
            })();
            rt.shadow.pop_to(saved_sp);
            res
        }
        NativeFn::ArrayProtoReverse => {
            let obj = to_object_for_array_method(rt, this_arg)?;
            if let Some(r) = is_plain_array(rt, obj) {
                let frozen = rt.heap.get_object(r).frozen_elements;
                if let ObjectKind::Array(elems) = &mut rt.heap.get_object_mut(r).kind {
                    if frozen && elems.len() > 1 {
                        rt.throw_type_error("Cannot reverse frozen Array");
                        return Err(JsThrow);
                    }
                    elems.reverse();
                    return Ok(obj);
                }
            }
            let saved_sp = root_value(rt, obj)?;
            let res = (|| -> JsResult<JsValue> {
                let len = length_of_array_like(rt, obj)?;
                let middle = len / 2;
                let Some(lower_slot) = rt.shadow.push(JsValue::UNDEFINED) else {
                    rt.throw_range_error("Maximum call stack size exceeded");
                    return Err(JsThrow);
                };
                let Some(upper_slot) = rt.shadow.push(JsValue::UNDEFINED) else {
                    rt.throw_range_error("Maximum call stack size exceeded");
                    return Err(JsThrow);
                };
                for lower in 0..middle {
                    let upper = len - lower - 1;
                    let lower_exists = array_like_has_index(rt, obj, lower)?;
                    let lower_val = if lower_exists {
                        array_like_get_index(rt, obj, lower)?
                    } else {
                        JsValue::UNDEFINED
                    };
                    rt.shadow.set(lower_slot, lower_val);
                    let upper_exists = array_like_has_index(rt, obj, upper)?;
                    let upper_val = if upper_exists {
                        array_like_get_index(rt, obj, upper)?
                    } else {
                        JsValue::UNDEFINED
                    };
                    rt.shadow.set(upper_slot, upper_val);
                    match (lower_exists, upper_exists) {
                        (true, true) => {
                            array_like_set_index(rt, obj, lower, upper_val)?;
                            array_like_set_index(rt, obj, upper, lower_val)?;
                        }
                        (false, true) => {
                            array_like_set_index(rt, obj, lower, upper_val)?;
                            array_like_delete_index(rt, obj, upper)?;
                        }
                        (true, false) => {
                            array_like_delete_index(rt, obj, lower)?;
                            array_like_set_index(rt, obj, upper, lower_val)?;
                        }
                        (false, false) => {}
                    }
                }
                Ok(obj)
            })();
            rt.shadow.pop_to(saved_sp);
            res
        }
        NativeFn::ArrayProtoSort => {
            let cmp_fn = arg(0);
            if !cmp_fn.is_undefined() && !rt.is_callable(cmp_fn) {
                rt.throw_type_error("Array.prototype.sort comparator must be a function");
                return Err(JsThrow);
            }
            let obj = to_object_for_array_method(rt, this_arg)?;
            if let Some(r) = is_plain_array(rt, obj) {
                let o = rt.heap.get_object(r);
                if o.frozen_elements
                    && let ObjectKind::Array(elems) = &o.kind
                    && elems.len() > 1
                {
                    rt.throw_type_error("Cannot sort frozen Array");
                    return Err(JsThrow);
                }
            }
            let saved_sp = root_value(rt, obj)?;
            let res = (|| -> JsResult<JsValue> {
                let len = length_of_array_like(rt, obj)?;
                let snap_val = rt.alloc_array(Vec::new());
                let snap_ref = snap_val.as_object_ref().unwrap();
                if rt.shadow.push(snap_val).is_none() {
                    rt.throw_range_error("Maximum call stack size exceeded");
                    return Err(JsThrow);
                }
                for i in 0..len {
                    if array_like_has_index(rt, obj, i)? {
                        let v = array_like_get_index(rt, obj, i)?;
                        push_array_elem(rt, snap_ref, v);
                    }
                }
                sort_values_stable(rt, snap_ref, cmp_fn)?;
                let item_count = array_len(rt, snap_ref);
                if let Some(r) = is_plain_array(rt, obj)
                    && rt.heap.get_object(r).frozen_elements
                    && len > 1
                {
                    rt.throw_type_error("Cannot sort frozen Array");
                    return Err(JsThrow);
                }
                for j in 0..item_count {
                    let v = array_get(rt, snap_ref, j);
                    array_like_set_index(rt, obj, j, v)?;
                }
                for j in item_count..len {
                    array_like_delete_index(rt, obj, j)?;
                }
                Ok(obj)
            })();
            rt.shadow.pop_to(saved_sp);
            res
        }
        NativeFn::ArrayProtoMap => {
            let obj = to_object_for_array_method(rt, this_arg)?;
            let cb = arg(0);
            if !rt.is_callable(cb) {
                rt.throw_type_error("Array.prototype.map callback is not a function");
                return Err(JsThrow);
            }
            let saved_sp = root_value(rt, obj)?;
            let res = (|| -> JsResult<JsValue> {
                let len = length_of_array_like(rt, obj)?;
                let cb_this = arg(1);
                rt.maybe_gc_with_extra(&[cb, cb_this], &[]);
                let cap = len.min(1024 * 1024);
                let out_arr = crate::gc::JsArray::with_capacity_i32(cap);
                let mut out_obj = JsObject::new_array(Some(rt.intrinsics.array_proto), Vec::new());
                out_obj.kind = ObjectKind::Array(out_arr);
                let out_ref = rt.heap.alloc_object(out_obj);
                let initial_charged = cap.saturating_mul(4);
                rt.heap.charge_bytes(initial_charged);
                let out_val = JsValue::from_object(out_ref);
                if rt.shadow.push(out_val).is_none() {
                    rt.throw_range_error("Maximum call stack size exceeded");
                    return Err(JsThrow);
                }
                let handled = if let Some(arr_ref) = obj.as_object_ref() {
                    rt.try_dense_array_compiled_loop(arr_ref, len, cb, cb_this, |rt, i, _, v| {
                        array_map_write(rt, out_ref, i, v);
                    })?
                } else {
                    false
                };
                if !handled {
                    for i in 0..len {
                        if !array_like_has_index(rt, obj, i)? {
                            continue;
                        }
                        let item = array_like_get_index(rt, obj, i)?;
                        let v = rt.call_value(
                            cb,
                            cb_this,
                            &[item, JsValue::from_number(i as f64), obj],
                        )?;
                        array_map_write(rt, out_ref, i, v);
                    }
                }
                let extra_bytes =
                    if let ObjectKind::Array(elems) = &mut rt.heap.get_object_mut(out_ref).kind {
                        if elems.len() < len {
                            elems.resize(len, JsValue::EMPTY);
                        }
                        elems.heap_bytes().saturating_sub(initial_charged)
                    } else {
                        0
                    };
                if extra_bytes > 0 {
                    rt.heap.charge_bytes(extra_bytes);
                }
                Ok(out_val)
            })();
            rt.shadow.pop_to(saved_sp);
            res
        }
        NativeFn::ArrayProtoFilter => {
            let obj = to_object_for_array_method(rt, this_arg)?;
            let cb = arg(0);
            if !rt.is_callable(cb) {
                rt.throw_type_error("Array.prototype.filter callback is not a function");
                return Err(JsThrow);
            }
            let saved_sp = root_value(rt, obj)?;
            let res = (|| -> JsResult<JsValue> {
                let len = length_of_array_like(rt, obj)?;
                let out_val = rt.alloc_array(Vec::new());
                let out_ref = out_val.as_object_ref().unwrap();
                if rt.shadow.push(out_val).is_none() {
                    rt.throw_range_error("Maximum call stack size exceeded");
                    return Err(JsThrow);
                }
                let cb_this = arg(1);
                let handled = if let Some(arr_ref) = obj.as_object_ref() {
                    rt.try_dense_array_compiled_loop(
                        arr_ref,
                        len,
                        cb,
                        cb_this,
                        |rt, _, item, keep| {
                            if rt.to_boolean(keep) {
                                push_array_elem(rt, out_ref, item);
                            }
                        },
                    )?
                } else {
                    false
                };
                if !handled {
                    for i in 0..len {
                        if !array_like_has_index(rt, obj, i)? {
                            continue;
                        }
                        let item = array_like_get_index(rt, obj, i)?;
                        let keep = rt.call_value(
                            cb,
                            cb_this,
                            &[item, JsValue::from_number(i as f64), obj],
                        )?;
                        if rt.to_boolean(keep) {
                            push_array_elem(rt, out_ref, item);
                        }
                    }
                }
                Ok(out_val)
            })();
            rt.shadow.pop_to(saved_sp);
            res
        }
        NativeFn::ArrayProtoReduce => {
            let obj = to_object_for_array_method(rt, this_arg)?;
            let cb = arg(0);
            if !rt.is_callable(cb) {
                rt.throw_type_error("Array.prototype.reduce callback is not a function");
                return Err(JsThrow);
            }
            let saved_sp = root_value(rt, obj)?;
            let res = (|| -> JsResult<JsValue> {
                let len = length_of_array_like(rt, obj)?;
                let mut k = 0usize;
                let mut acc = if args.len() > 1 {
                    arg(1)
                } else {
                    let mut found = None;
                    while k < len {
                        if array_like_has_index(rt, obj, k)? {
                            found = Some(array_like_get_index(rt, obj, k)?);
                            k += 1;
                            break;
                        }
                        k += 1;
                    }
                    match found {
                        Some(v) => v,
                        None => {
                            rt.throw_type_error("Reduce of empty array with no initial value");
                            return Err(JsThrow);
                        }
                    }
                };
                let Some(acc_slot) = rt.shadow.push(acc) else {
                    rt.throw_range_error("Maximum call stack size exceeded");
                    return Err(JsThrow);
                };
                while k < len {
                    if array_like_has_index(rt, obj, k)? {
                        let item = array_like_get_index(rt, obj, k)?;
                        acc = rt.call_value(
                            cb,
                            JsValue::UNDEFINED,
                            &[acc, item, JsValue::from_number(k as f64), obj],
                        )?;
                        rt.shadow.set(acc_slot, acc);
                    }
                    k += 1;
                }
                Ok(acc)
            })();
            rt.shadow.pop_to(saved_sp);
            res
        }
        NativeFn::ArrayProtoReduceRight => {
            let obj = to_object_for_array_method(rt, this_arg)?;
            let cb = arg(0);
            if !rt.is_callable(cb) {
                rt.throw_type_error("Array.prototype.reduceRight callback is not a function");
                return Err(JsThrow);
            }
            let saved_sp = root_value(rt, obj)?;
            let res = (|| -> JsResult<JsValue> {
                let len = length_of_array_like(rt, obj)?;
                let mut k = len as isize - 1;
                let mut acc = if args.len() > 1 {
                    arg(1)
                } else {
                    let mut found = None;
                    while k >= 0 {
                        let ku = k as usize;
                        if array_like_has_index(rt, obj, ku)? {
                            found = Some(array_like_get_index(rt, obj, ku)?);
                            k -= 1;
                            break;
                        }
                        k -= 1;
                    }
                    match found {
                        Some(v) => v,
                        None => {
                            rt.throw_type_error("Reduce of empty array with no initial value");
                            return Err(JsThrow);
                        }
                    }
                };
                let Some(acc_slot) = rt.shadow.push(acc) else {
                    rt.throw_range_error("Maximum call stack size exceeded");
                    return Err(JsThrow);
                };
                while k >= 0 {
                    let ku = k as usize;
                    if array_like_has_index(rt, obj, ku)? {
                        let item = array_like_get_index(rt, obj, ku)?;
                        acc = rt.call_value(
                            cb,
                            JsValue::UNDEFINED,
                            &[acc, item, JsValue::from_number(ku as f64), obj],
                        )?;
                        rt.shadow.set(acc_slot, acc);
                    }
                    k -= 1;
                }
                Ok(acc)
            })();
            rt.shadow.pop_to(saved_sp);
            res
        }
        NativeFn::ArrayProtoForEach => {
            let obj = to_object_for_array_method(rt, this_arg)?;
            let cb = arg(0);
            if !rt.is_callable(cb) {
                rt.throw_type_error("Array.prototype.forEach callback is not a function");
                return Err(JsThrow);
            }
            let saved_sp = root_value(rt, obj)?;
            let res = (|| -> JsResult<JsValue> {
                let len = length_of_array_like(rt, obj)?;
                let cb_this = arg(1);
                for i in 0..len {
                    if !array_like_has_index(rt, obj, i)? {
                        continue;
                    }
                    let item = array_like_get_index(rt, obj, i)?;
                    rt.call_value(cb, cb_this, &[item, JsValue::from_number(i as f64), obj])?;
                }
                Ok(JsValue::UNDEFINED)
            })();
            rt.shadow.pop_to(saved_sp);
            res
        }
        NativeFn::ArrayProtoFind => {
            let obj = to_object_for_array_method(rt, this_arg)?;
            let cb = arg(0);
            if !rt.is_callable(cb) {
                rt.throw_type_error("Array.prototype.find callback is not a function");
                return Err(JsThrow);
            }
            let saved_sp = root_value(rt, obj)?;
            let res = (|| -> JsResult<JsValue> {
                let len = length_of_array_like(rt, obj)?;
                let cb_this = arg(1);
                for i in 0..len {
                    let item = array_like_get_index(rt, obj, i)?;
                    let ok =
                        rt.call_value(cb, cb_this, &[item, JsValue::from_number(i as f64), obj])?;
                    if rt.to_boolean(ok) {
                        return Ok(item);
                    }
                }
                Ok(JsValue::UNDEFINED)
            })();
            rt.shadow.pop_to(saved_sp);
            res
        }
        NativeFn::ArrayProtoFindIndex => {
            let obj = to_object_for_array_method(rt, this_arg)?;
            let cb = arg(0);
            if !rt.is_callable(cb) {
                rt.throw_type_error("Array.prototype.findIndex callback is not a function");
                return Err(JsThrow);
            }
            let saved_sp = root_value(rt, obj)?;
            let res = (|| -> JsResult<JsValue> {
                let len = length_of_array_like(rt, obj)?;
                let cb_this = arg(1);
                for i in 0..len {
                    let item = array_like_get_index(rt, obj, i)?;
                    let ok =
                        rt.call_value(cb, cb_this, &[item, JsValue::from_number(i as f64), obj])?;
                    if rt.to_boolean(ok) {
                        return Ok(JsValue::from_number(i as f64));
                    }
                }
                Ok(JsValue::from_number(-1.0))
            })();
            rt.shadow.pop_to(saved_sp);
            res
        }
        NativeFn::ArrayProtoFindLast => {
            let obj = to_object_for_array_method(rt, this_arg)?;
            let cb = arg(0);
            if !rt.is_callable(cb) {
                rt.throw_type_error("Array.prototype.findLast callback is not a function");
                return Err(JsThrow);
            }
            let saved_sp = root_value(rt, obj)?;
            let res = (|| -> JsResult<JsValue> {
                let len = length_of_array_like(rt, obj)?;
                let cb_this = arg(1);
                for i in (0..len).rev() {
                    let item = array_like_get_index(rt, obj, i)?;
                    let ok =
                        rt.call_value(cb, cb_this, &[item, JsValue::from_number(i as f64), obj])?;
                    if rt.to_boolean(ok) {
                        return Ok(item);
                    }
                }
                Ok(JsValue::UNDEFINED)
            })();
            rt.shadow.pop_to(saved_sp);
            res
        }
        NativeFn::ArrayProtoFindLastIndex => {
            let obj = to_object_for_array_method(rt, this_arg)?;
            let cb = arg(0);
            if !rt.is_callable(cb) {
                rt.throw_type_error("Array.prototype.findLastIndex callback is not a function");
                return Err(JsThrow);
            }
            let saved_sp = root_value(rt, obj)?;
            let res = (|| -> JsResult<JsValue> {
                let len = length_of_array_like(rt, obj)?;
                let cb_this = arg(1);
                for i in (0..len).rev() {
                    let item = array_like_get_index(rt, obj, i)?;
                    let ok =
                        rt.call_value(cb, cb_this, &[item, JsValue::from_number(i as f64), obj])?;
                    if rt.to_boolean(ok) {
                        return Ok(JsValue::from_number(i as f64));
                    }
                }
                Ok(JsValue::from_number(-1.0))
            })();
            rt.shadow.pop_to(saved_sp);
            res
        }
        NativeFn::ArrayProtoSome => {
            let obj = to_object_for_array_method(rt, this_arg)?;
            let cb = arg(0);
            if !rt.is_callable(cb) {
                rt.throw_type_error("Array.prototype.some callback is not a function");
                return Err(JsThrow);
            }
            let saved_sp = root_value(rt, obj)?;
            let res = (|| -> JsResult<JsValue> {
                let len = length_of_array_like(rt, obj)?;
                let cb_this = arg(1);
                for i in 0..len {
                    if !array_like_has_index(rt, obj, i)? {
                        continue;
                    }
                    let item = array_like_get_index(rt, obj, i)?;
                    let ok =
                        rt.call_value(cb, cb_this, &[item, JsValue::from_number(i as f64), obj])?;
                    if rt.to_boolean(ok) {
                        return Ok(JsValue::TRUE);
                    }
                }
                Ok(JsValue::FALSE)
            })();
            rt.shadow.pop_to(saved_sp);
            res
        }
        NativeFn::ArrayProtoEvery => {
            let obj = to_object_for_array_method(rt, this_arg)?;
            let cb = arg(0);
            if !rt.is_callable(cb) {
                rt.throw_type_error("Array.prototype.every callback is not a function");
                return Err(JsThrow);
            }
            let saved_sp = root_value(rt, obj)?;
            let res = (|| -> JsResult<JsValue> {
                let len = length_of_array_like(rt, obj)?;
                let cb_this = arg(1);
                for i in 0..len {
                    if !array_like_has_index(rt, obj, i)? {
                        continue;
                    }
                    let item = array_like_get_index(rt, obj, i)?;
                    let ok =
                        rt.call_value(cb, cb_this, &[item, JsValue::from_number(i as f64), obj])?;
                    if !rt.to_boolean(ok) {
                        return Ok(JsValue::FALSE);
                    }
                }
                Ok(JsValue::TRUE)
            })();
            rt.shadow.pop_to(saved_sp);
            res
        }
        NativeFn::ArrayProtoFlat => {
            let obj = to_object_for_array_method(rt, this_arg)?;
            let saved_sp = root_value(rt, obj)?;
            let res = (|| -> JsResult<JsValue> {
                let len = length_of_array_like(rt, obj)?;
                let depth = if arg(0).is_undefined() {
                    1usize
                } else {
                    let n = to_integer_or_infinity(rt.to_number(arg(0))?);
                    if n <= 0.0 || n.is_nan() {
                        0
                    } else if n.is_infinite() {
                        usize::MAX
                    } else {
                        n.min(usize::MAX as f64) as usize
                    }
                };
                let out_val = rt.alloc_array(Vec::new());
                let out_ref = out_val.as_object_ref().unwrap();
                if rt.shadow.push(out_val).is_none() {
                    rt.throw_range_error("Maximum call stack size exceeded");
                    return Err(JsThrow);
                }
                flatten_into_array(rt, out_ref, obj, len, depth, None)?;
                Ok(out_val)
            })();
            rt.shadow.pop_to(saved_sp);
            res
        }
        NativeFn::ArrayProtoFlatMap => {
            let obj = to_object_for_array_method(rt, this_arg)?;
            let cb = arg(0);
            if !rt.is_callable(cb) {
                rt.throw_type_error("Array.prototype.flatMap callback is not a function");
                return Err(JsThrow);
            }
            let saved_sp = root_value(rt, obj)?;
            let res = (|| -> JsResult<JsValue> {
                let len = length_of_array_like(rt, obj)?;
                let out_val = rt.alloc_array(Vec::new());
                let out_ref = out_val.as_object_ref().unwrap();
                if rt.shadow.push(out_val).is_none() {
                    rt.throw_range_error("Maximum call stack size exceeded");
                    return Err(JsThrow);
                }
                flatten_into_array(rt, out_ref, obj, len, 1, Some((cb, arg(1))))?;
                Ok(out_val)
            })();
            rt.shadow.pop_to(saved_sp);
            res
        }
        NativeFn::ArrayProtoFill => {
            let obj = to_object_for_array_method(rt, this_arg)?;
            let saved_sp = root_value(rt, obj)?;
            let res = (|| -> JsResult<JsValue> {
                let len = length_of_array_like(rt, obj)?;
                let len_i = len as isize;
                let value = arg(0);
                let start = if arg(1).is_undefined() {
                    0
                } else {
                    to_integer_or_infinity(rt.to_number(arg(1))?) as isize
                };
                let end = if arg(2).is_undefined() {
                    len_i
                } else {
                    to_integer_or_infinity(rt.to_number(arg(2))?) as isize
                };
                let a = normalize_idx(start, len_i);
                let b = normalize_idx(end, len_i);
                if let Some(r) = is_plain_array(rt, obj)
                    && !proto_chain_has_indexed_or_exotic(rt, r)
                    && {
                        let o = rt.heap.get_object(r);
                        o.extensible && !o.frozen_elements && !o.has_index_props
                    }
                    && let ObjectKind::Array(elems) = &mut rt.heap.get_object_mut(r).kind
                    && elems.len() == len
                {
                    if a == 0 && b == len {
                        if let Some(n) = value.as_i32_exact() {
                            *elems = crate::gc::JsArray::from_i32_vec(vec![n; len]);
                            rt.heap.charge_bytes(len.saturating_mul(4));
                            return Ok(obj);
                        }
                        if let Some(f) = value.as_number() {
                            let cf = if f.is_nan() {
                                f64::from_bits(crate::value::V_CANON_NAN)
                            } else {
                                f
                            };
                            *elems = crate::gc::JsArray::from_f64_vec(vec![cf; len]);
                            rt.heap.charge_bytes(len.saturating_mul(8));
                            return Ok(obj);
                        }
                    }
                    for k in a..b {
                        elems.set_val(k, value);
                    }
                    return Ok(obj);
                }
                for k in a..b {
                    array_like_set_index(rt, obj, k, value)?;
                }
                Ok(obj)
            })();
            rt.shadow.pop_to(saved_sp);
            res
        }
        NativeFn::ArrayProtoCopyWithin => {
            let obj = to_object_for_array_method(rt, this_arg)?;
            let saved_sp = root_value(rt, obj)?;
            let res = (|| -> JsResult<JsValue> {
                let len = length_of_array_like(rt, obj)?;
                let len_i = len as isize;
                let to_raw = to_integer_or_infinity(rt.to_number(arg(0))?) as isize;
                let from_raw = to_integer_or_infinity(rt.to_number(arg(1))?) as isize;
                let end_raw = if arg(2).is_undefined() {
                    len_i
                } else {
                    to_integer_or_infinity(rt.to_number(arg(2))?) as isize
                };
                let mut to = normalize_idx(to_raw, len_i);
                let mut from = normalize_idx(from_raw, len_i);
                let final_idx = normalize_idx(end_raw, len_i);
                let count = final_idx.saturating_sub(from).min(len.saturating_sub(to));
                if count > 0 {
                    if from < to && to < from + count {
                        for step in (0..count).rev() {
                            if array_like_has_index(rt, obj, from + step)? {
                                let v = array_like_get_index(rt, obj, from + step)?;
                                array_like_set_index(rt, obj, to + step, v)?;
                            } else {
                                array_like_delete_index(rt, obj, to + step)?;
                            }
                        }
                    } else {
                        for _ in 0..count {
                            if array_like_has_index(rt, obj, from)? {
                                let v = array_like_get_index(rt, obj, from)?;
                                array_like_set_index(rt, obj, to, v)?;
                            } else {
                                array_like_delete_index(rt, obj, to)?;
                            }
                            from += 1;
                            to += 1;
                        }
                    }
                }
                Ok(obj)
            })();
            rt.shadow.pop_to(saved_sp);
            res
        }
        NativeFn::ArrayProtoAt => {
            let obj = to_object_for_array_method(rt, this_arg)?;
            let saved_sp = root_value(rt, obj)?;
            let res = (|| -> JsResult<JsValue> {
                let len = length_of_array_like(rt, obj)?;
                let rel = to_integer_or_infinity(rt.to_number(arg(0))?) as isize;
                let k = if rel >= 0 { rel } else { len as isize + rel };
                if k < 0 || (k as usize) >= len {
                    return Ok(JsValue::UNDEFINED);
                }
                array_like_get_index(rt, obj, k as usize)
            })();
            rt.shadow.pop_to(saved_sp);
            res
        }
        NativeFn::ArrayProtoToReversed => {
            let obj = to_object_for_array_method(rt, this_arg)?;
            let saved_sp = root_value(rt, obj)?;
            let res = (|| -> JsResult<JsValue> {
                let len = length_of_array_like(rt, obj)?;
                let out_val = rt.alloc_array(Vec::with_capacity(len));
                let out_ref = out_val.as_object_ref().unwrap();
                if rt.shadow.push(out_val).is_none() {
                    rt.throw_range_error("Maximum call stack size exceeded");
                    return Err(JsThrow);
                }
                for k in (0..len).rev() {
                    let v = array_like_get_index(rt, obj, k)?;
                    push_array_elem(rt, out_ref, v);
                }
                Ok(out_val)
            })();
            rt.shadow.pop_to(saved_sp);
            res
        }
        NativeFn::ArrayProtoToSorted => {
            let cmp_fn = arg(0);
            if !cmp_fn.is_undefined() && !rt.is_callable(cmp_fn) {
                rt.throw_type_error("Array.prototype.toSorted comparator must be a function");
                return Err(JsThrow);
            }
            let obj = to_object_for_array_method(rt, this_arg)?;
            let saved_sp = root_value(rt, obj)?;
            let res = (|| -> JsResult<JsValue> {
                let len = length_of_array_like(rt, obj)?;
                let out_val = rt.alloc_array(Vec::with_capacity(len));
                let out_ref = out_val.as_object_ref().unwrap();
                if rt.shadow.push(out_val).is_none() {
                    rt.throw_range_error("Maximum call stack size exceeded");
                    return Err(JsThrow);
                }
                for k in 0..len {
                    let v = array_like_get_index(rt, obj, k)?;
                    push_array_elem(rt, out_ref, v);
                }
                sort_values_stable(rt, out_ref, cmp_fn)?;
                Ok(out_val)
            })();
            rt.shadow.pop_to(saved_sp);
            res
        }
        NativeFn::ArrayProtoToSpliced => {
            let obj = to_object_for_array_method(rt, this_arg)?;
            let saved_sp = root_value(rt, obj)?;
            let res = (|| -> JsResult<JsValue> {
                let len = length_of_array_like(rt, obj)?;
                let len_i = len as isize;
                let start = if args.is_empty() {
                    0
                } else {
                    normalize_idx(
                        to_integer_or_infinity(rt.to_number(arg(0))?) as isize,
                        len_i,
                    )
                };
                let skip_count = if args.is_empty() {
                    0
                } else if args.len() < 2 {
                    len.saturating_sub(start)
                } else {
                    let d = to_integer_or_infinity(rt.to_number(arg(1))?).max(0.0) as usize;
                    d.min(len.saturating_sub(start))
                };
                let inserts = if args.len() > 2 { &args[2..] } else { &[] };
                let new_len = len - skip_count + inserts.len();
                if new_len > MAX_ARRAY_ALLOC_LEN {
                    rt.throw_range_error("Invalid array length");
                    return Err(JsThrow);
                }
                let out_val = rt.alloc_array(Vec::with_capacity(new_len));
                let out_ref = out_val.as_object_ref().unwrap();
                if rt.shadow.push(out_val).is_none() {
                    rt.throw_range_error("Maximum call stack size exceeded");
                    return Err(JsThrow);
                }
                for k in 0..start {
                    let v = array_like_get_index(rt, obj, k)?;
                    push_array_elem(rt, out_ref, v);
                }
                for &item in inserts {
                    push_array_elem(rt, out_ref, item);
                }
                for k in (start + skip_count)..len {
                    let v = array_like_get_index(rt, obj, k)?;
                    push_array_elem(rt, out_ref, v);
                }
                Ok(out_val)
            })();
            rt.shadow.pop_to(saved_sp);
            res
        }
        NativeFn::ArrayProtoWith => {
            let obj = to_object_for_array_method(rt, this_arg)?;
            let saved_sp = root_value(rt, obj)?;
            let res = (|| -> JsResult<JsValue> {
                let len = length_of_array_like(rt, obj)?;
                let rel = to_integer_or_infinity(rt.to_number(arg(0))?) as isize;
                let actual = if rel >= 0 { rel } else { len as isize + rel };
                if actual < 0 || (actual as usize) >= len {
                    rt.throw_range_error("Array.prototype.with index out of range");
                    return Err(JsThrow);
                }
                let target_idx = actual as usize;
                let val = arg(1);
                let out_val = rt.alloc_array(Vec::with_capacity(len));
                let out_ref = out_val.as_object_ref().unwrap();
                if rt.shadow.push(out_val).is_none() {
                    rt.throw_range_error("Maximum call stack size exceeded");
                    return Err(JsThrow);
                }
                for k in 0..len {
                    let v = if k == target_idx {
                        val
                    } else {
                        array_like_get_index(rt, obj, k)?
                    };
                    push_array_elem(rt, out_ref, v);
                }
                Ok(out_val)
            })();
            rt.shadow.pop_to(saved_sp);
            res
        }
        NativeFn::ArrayProtoKeys => create_array_iterator(rt, this_arg, IterKind::ArrayKeys),
        NativeFn::ArrayProtoValues => create_array_iterator(rt, this_arg, IterKind::ArrayValues),
        NativeFn::ArrayProtoEntries => create_array_iterator(rt, this_arg, IterKind::ArrayEntries),
        NativeFn::ArrayIterProtoNext => array_iterator_next(rt, this_arg),
        NativeFn::ArrayProtoToLocaleString => {
            let obj = to_object_for_array_method(rt, this_arg)?;
            let saved = root_value(rt, obj)?;
            let res = (|| -> JsResult<JsValue> {
                let len = length_of_array_like(rt, obj)?;
                let sym_tls = rt.interner.intern("toLocaleString");
                let mut out = String::new();
                for i in 0..len {
                    if i > 0 {
                        out.push(',');
                    }
                    let elem = array_like_get_index(rt, obj, i)?;
                    if !elem.is_nullish() {
                        let e_sp = root_value(rt, elem)?;
                        let step_res = (|| -> JsResult<String> {
                            let fn_val = rt.get_property_sym(elem, sym_tls)?;
                            let s_val = rt.call_value(fn_val, elem, &[])?;
                            rt.to_string_rust(s_val)
                        })();
                        rt.shadow.pop_to(e_sp);
                        out.push_str(&step_res?);
                    }
                }
                Ok(rt.alloc_string(out))
            })();
            rt.shadow.pop_to(saved);
            res
        }

        _ => unreachable!("unexpected NativeFn in array"),
    }
}

fn is_concat_spreadable(rt: &mut Runtime, val: JsValue) -> JsResult<bool> {
    let Some(obj_ref) = val.as_object_ref() else {
        return Ok(false);
    };
    let spreadable = rt.get_property_sym(val, SYM_WK_IS_CONCAT_SPREADABLE)?;
    if !spreadable.is_undefined() {
        return Ok(rt.to_boolean(spreadable));
    }
    Ok(rt.heap.get_object(obj_ref).is_array())
}

const MAX_BUILTIN_ALLOC_LEN: usize = 1_000_000;

pub(super) fn bounded_alloc_len(rt: &mut Runtime, len: f64) -> JsResult<usize> {
    if len <= 0.0 || len.is_nan() {
        return Ok(0);
    }
    if !len.is_finite() || len > MAX_BUILTIN_ALLOC_LEN as f64 {
        rt.throw_range_error("Invalid length");
        return Err(JsThrow);
    }
    Ok(len as usize)
}

#[inline]
fn is_plain_array(rt: &Runtime, obj: JsValue) -> Option<GcRef> {
    let r = obj.as_object_ref()?;
    matches!(rt.heap.get_object(r).kind, ObjectKind::Array(_)).then_some(r)
}

fn length_of_array_like_u64(rt: &mut Runtime, obj: JsValue) -> JsResult<u64> {
    if let Some(r) = obj.as_object_ref() {
        match &rt.heap.get_object(r).kind {
            ObjectKind::Array(elems) => return Ok(elems.len() as u64),
            ObjectKind::TypedArray(ta) => {
                return Ok(crate::typed_array::typed_array_effective_len(&rt.heap, **ta) as u64);
            }
            _ => {}
        }
    }
    let lv = rt.get_property_sym(obj, SYM_LENGTH)?;
    let n = to_integer_or_infinity(rt.to_number(lv)?);
    if n <= 0.0 || n.is_nan() {
        Ok(0)
    } else if n >= MAX_SAFE_ARRAY_LENGTH as f64 {
        Ok(MAX_SAFE_ARRAY_LENGTH)
    } else {
        Ok(n as u64)
    }
}

fn length_of_array_like(rt: &mut Runtime, obj: JsValue) -> JsResult<usize> {
    if let Some(r) = obj.as_object_ref() {
        match &rt.heap.get_object(r).kind {
            ObjectKind::Array(elems) => return Ok(elems.len()),
            ObjectKind::TypedArray(ta) => {
                return Ok(crate::typed_array::typed_array_effective_len(
                    &rt.heap, **ta,
                ));
            }
            _ => {}
        }
    }
    let len = length_of_array_like_u64(rt, obj)?;
    if len > MAX_ARRAY_ALLOC_LEN as u64 {
        rt.throw_range_error("Array-like length exceeds maximum supported bound");
        return Err(JsThrow);
    }
    Ok(len as usize)
}

/// Returns `true` if any prototype of `obj_ref` has numeric index properties or
/// exotic property interception (`Proxy`, `HostObject`, `TypedArray`, boxed `String`,
/// or a non-empty `Array`). For normal `Array.prototype -> Object.prototype -> null`
/// chains this completes in two pointer dereferences with zero allocations.
#[inline]
fn proto_chain_has_indexed_or_exotic(rt: &Runtime, obj_ref: GcRef) -> bool {
    let mut cur = rt.heap.get_object(obj_ref).proto();
    let mut hops = 0usize;
    while let Some(r) = cur {
        if hops > 512 {
            return true;
        }
        hops += 1;
        let o = rt.heap.get_object(r);
        if o.has_index_props {
            return true;
        }
        match &o.kind {
            ObjectKind::Proxy(_) | ObjectKind::HostObject(_) | ObjectKind::TypedArray(_) => {
                return true;
            }
            ObjectKind::Array(elems) if !elems.is_empty() => return true,
            ObjectKind::BoxedPrimitive(inner) if inner.is_string() => return true,
            _ => {}
        }
        cur = o.proto();
    }
    false
}

/// Returns `true` if any prototype of `obj_ref` is a `Proxy` or `HostObject`
/// (which could intercept `HasProperty` for keys never yet interned).
#[inline]
fn proto_chain_has_proxy_or_host(rt: &Runtime, obj_ref: GcRef) -> bool {
    let mut cur = rt.heap.get_object(obj_ref).proto();
    let mut hops = 0usize;
    while let Some(r) = cur {
        if hops > 512 {
            return true;
        }
        hops += 1;
        let o = rt.heap.get_object(r);
        if matches!(o.kind, ObjectKind::Proxy(_) | ObjectKind::HostObject(_)) {
            return true;
        }
        cur = o.proto();
    }
    false
}

fn array_like_has_index(rt: &mut Runtime, obj: JsValue, idx: usize) -> JsResult<bool> {
    let Some(obj_ref) = obj.as_object_ref() else {
        return Ok(false);
    };
    match &rt.heap.get_object(obj_ref).kind {
        ObjectKind::Array(elems) => {
            if let Some(v) = elems.get_val(idx)
                && !v.is_empty()
            {
                return Ok(true);
            }
            if !proto_chain_has_indexed_or_exotic(rt, obj_ref) {
                return Ok(false);
            }
            if let Some(sym) = rt.interner.lookup_usize(idx) {
                return crate::proxy::mop_has_property(rt, obj_ref, sym);
            }
            if !proto_chain_has_proxy_or_host(rt, obj_ref) {
                return Ok(false);
            }
            let sym = rt.interner.intern(&idx.to_string());
            crate::proxy::mop_has_property(rt, obj_ref, sym)
        }
        ObjectKind::TypedArray(ta) => {
            Ok(idx < crate::typed_array::typed_array_effective_len(&rt.heap, **ta))
        }
        ObjectKind::BoxedPrimitive(inner) if inner.is_string() => {
            let s_ref = inner.as_string_ref().unwrap();
            if idx < rt.heap.get_string(s_ref).utf16_len() {
                return Ok(true);
            }
            if let Some(sym) = rt.interner.lookup_usize(idx) {
                return crate::proxy::mop_has_property(rt, obj_ref, sym);
            }
            if !proto_chain_has_proxy_or_host(rt, obj_ref) {
                return Ok(false);
            }
            let sym = rt.interner.intern(&idx.to_string());
            crate::proxy::mop_has_property(rt, obj_ref, sym)
        }
        ObjectKind::Proxy(_) | ObjectKind::HostObject(_) => {
            let sym = rt.interner.intern(&idx.to_string());
            crate::proxy::mop_has_property(rt, obj_ref, sym)
        }
        _ => {
            if let Some(sym) = rt.interner.lookup_usize(idx) {
                return crate::proxy::mop_has_property(rt, obj_ref, sym);
            }
            if !proto_chain_has_indexed_or_exotic(rt, obj_ref) {
                return Ok(false);
            }
            let sym = rt.interner.intern(&idx.to_string());
            crate::proxy::mop_has_property(rt, obj_ref, sym)
        }
    }
}

#[inline]
fn array_like_get_index(rt: &mut Runtime, obj: JsValue, idx: usize) -> JsResult<JsValue> {
    if let Some(r) = obj.as_object_ref()
        && let ObjectKind::Array(elems) = &rt.heap.get_object(r).kind
        && let Some(v) = elems.get_val(idx)
        && !v.is_empty()
    {
        return Ok(v);
    }
    rt.get_property_val(obj, JsValue::from_number(idx as f64))
}

#[inline]
fn array_like_set_index(rt: &mut Runtime, obj: JsValue, idx: usize, val: JsValue) -> JsResult<()> {
    rt.set_property_val(obj, JsValue::from_number(idx as f64), val, true)?;
    Ok(())
}

#[inline]
fn array_like_delete_index(rt: &mut Runtime, obj: JsValue, idx: usize) -> JsResult<()> {
    let _ = rt.delete_property_val(obj, JsValue::from_number(idx as f64), true)?;
    Ok(())
}

#[inline]
fn array_like_set_length(rt: &mut Runtime, obj: JsValue, len: usize) -> JsResult<()> {
    rt.set_property_sym(obj, SYM_LENGTH, JsValue::from_number(len as f64), true)?;
    Ok(())
}

/// Stable insertion sort over a GC-rooted `ObjectKind::Array` snapshot.
///
/// Roots `key` across every shift and comparison, and enforces ECMA-262
/// `CompareArrayElements` (`undefined` elements always sort to the end and
/// are never passed to `cmp_fn`).
fn sort_values_stable(rt: &mut Runtime, snap_ref: GcRef, cmp_fn: JsValue) -> JsResult<()> {
    let len = array_len(rt, snap_ref);
    let saved_sp = rt.shadow.sp();
    let Some(key_slot) = rt.shadow.push(JsValue::UNDEFINED) else {
        rt.throw_range_error("Maximum call stack size exceeded");
        return Err(JsThrow);
    };
    let res = (|| -> JsResult<()> {
        for i in 1..len {
            let key = array_get(rt, snap_ref, i);
            rt.shadow.set(key_slot, key);
            let mut j = i;
            while j > 0 {
                let prev = array_get(rt, snap_ref, j - 1);
                let ord = if prev.is_undefined() && key.is_undefined() {
                    0.0
                } else if prev.is_undefined() {
                    1.0
                } else if key.is_undefined() {
                    -1.0
                } else if cmp_fn.is_undefined() {
                    let sa = rt.to_string_rust(prev)?;
                    let sb = rt.to_string_rust(key)?;
                    match sa.cmp(&sb) {
                        std::cmp::Ordering::Less => -1.0,
                        std::cmp::Ordering::Equal => 0.0,
                        std::cmp::Ordering::Greater => 1.0,
                    }
                } else {
                    let c = rt.call_value(cmp_fn, JsValue::UNDEFINED, &[prev, key])?;
                    rt.to_number(c)?
                };
                if ord > 0.0 {
                    array_set(rt, snap_ref, j, prev);
                    j -= 1;
                } else {
                    break;
                }
            }
            array_set(rt, snap_ref, j, key);
        }
        Ok(())
    })();
    rt.shadow.pop_to(saved_sp);
    res
}

#[inline]
fn push_array_elem_bounded(rt: &mut Runtime, arr_ref: GcRef, val: JsValue) -> JsResult<()> {
    if let ObjectKind::Array(elems) = &mut rt.heap.get_object_mut(arr_ref).kind {
        if elems.len() >= MAX_ARRAY_ALLOC_LEN || elems.try_reserve(1).is_err() {
            rt.throw_range_error("Invalid array length");
            return Err(JsThrow);
        }
        elems.push(val);
        rt.heap.charge_bytes(std::mem::size_of::<JsValue>());
    }
    Ok(())
}

/// Iterative ECMA-262 `FlattenIntoArray` shared by `Array.prototype.flat` and
/// `flatMap`. Uses an explicit heap workstack (single GC-rooted `Array` for
/// live source objects) so arbitrary nesting depths (>128) flatten without
/// consuming guest call stack while bounding total output against OOM bombs.
fn flatten_into_array(
    rt: &mut Runtime,
    target_ref: GcRef,
    source: JsValue,
    source_len: usize,
    depth: usize,
    mapper: Option<(JsValue, JsValue)>,
) -> JsResult<()> {
    let work_sources_val = rt.alloc_array(vec![source]);
    let work_sources_ref = work_sources_val.as_object_ref().unwrap();
    let saved_sp = root_value(rt, work_sources_val)?;
    let mut frames: Vec<(usize, usize, usize, bool)> =
        vec![(0, source_len, depth, mapper.is_some())];
    let res = (|| -> JsResult<()> {
        while let Some((idx, len, cur_depth, use_mapper)) = frames.last_mut() {
            if *idx >= *len {
                frames.pop();
                if let ObjectKind::Array(srcs) = &mut rt.heap.get_object_mut(work_sources_ref).kind
                {
                    srcs.pop();
                }
                continue;
            }
            let i = *idx;
            *idx += 1;
            let frame_depth = *cur_depth;
            let frame_mapper = *use_mapper;
            let cur_src = array_get(rt, work_sources_ref, frames.len() - 1);
            if !array_like_has_index(rt, cur_src, i)? {
                continue;
            }
            let mut elem = array_like_get_index(rt, cur_src, i)?;
            if frame_mapper && let Some((cb, cb_this)) = mapper {
                elem = rt.call_value(
                    cb,
                    cb_this,
                    &[elem, JsValue::from_number(i as f64), cur_src],
                )?;
            }
            let should_flatten = if frame_depth > 0 {
                let saved_elem = root_value(rt, elem)?;
                let is_arr = crate::proxy::is_array_checked(rt, elem);
                rt.shadow.pop_to(saved_elem);
                is_arr?
            } else {
                false
            };
            if should_flatten {
                let saved_elem = root_value(rt, elem)?;
                let inner_len = match length_of_array_like(rt, elem) {
                    Ok(l) => l,
                    Err(JsThrow) => {
                        rt.shadow.pop_to(saved_elem);
                        return Err(JsThrow);
                    }
                };
                rt.shadow.pop_to(saved_elem);
                push_array_elem(rt, work_sources_ref, elem);
                frames.push((0, inner_len, frame_depth - 1, false));
            } else {
                push_array_elem_bounded(rt, target_ref, elem)?;
            }
        }
        Ok(())
    })();
    rt.shadow.pop_to(saved_sp);
    res
}

pub(crate) fn alloc_rooted_empty_array(rt: &mut Runtime) -> JsResult<(usize, JsValue, GcRef)> {
    let saved_sp = rt.shadow.sp();
    let arr_val = rt.alloc_array(Vec::new());
    let arr_ref = arr_val.as_object_ref().unwrap();
    if rt.shadow.push(arr_val).is_none() {
        rt.throw_range_error("Maximum call stack size exceeded");
        return Err(JsThrow);
    }
    Ok((saved_sp, arr_val, arr_ref))
}

#[inline]
pub(crate) fn push_array_elem(rt: &mut Runtime, arr_ref: GcRef, val: JsValue) {
    if let ObjectKind::Array(elems) = &mut rt.heap.get_object_mut(arr_ref).kind {
        elems.push(val);
        rt.heap.charge_bytes(std::mem::size_of::<JsValue>());
    }
}

#[inline]
fn array_len(rt: &Runtime, arr_ref: GcRef) -> usize {
    if let ObjectKind::Array(elems) = &rt.heap.get_object(arr_ref).kind {
        elems.len()
    } else {
        0
    }
}

#[inline]
fn array_get(rt: &Runtime, arr_ref: GcRef, idx: usize) -> JsValue {
    if let ObjectKind::Array(elems) = &rt.heap.get_object(arr_ref).kind {
        let v = elems.get_val(idx).unwrap_or(JsValue::UNDEFINED);
        if v.is_empty() { JsValue::UNDEFINED } else { v }
    } else {
        JsValue::UNDEFINED
    }
}

#[inline]
fn array_set(rt: &mut Runtime, arr_ref: GcRef, idx: usize, val: JsValue) {
    if let ObjectKind::Array(elems) = &mut rt.heap.get_object_mut(arr_ref).kind
        && idx < elems.len()
    {
        elems.set_val(idx, val);
    }
}

#[inline]
fn array_map_write(rt: &mut Runtime, arr_ref: GcRef, idx: usize, val: JsValue) {
    if let ObjectKind::Array(elems) = &mut rt.heap.get_object_mut(arr_ref).kind {
        if idx == elems.len() {
            elems.push(val);
        } else {
            if idx > elems.len() {
                elems.resize(idx + 1, JsValue::EMPTY);
            }
            elems.set_val(idx, val);
        }
    }
}

fn create_array_iterator(rt: &mut Runtime, this_arg: JsValue, kind: IterKind) -> JsResult<JsValue> {
    let target_val = to_object_for_array_method(rt, this_arg)?;
    let target = target_val.as_object_ref().unwrap();
    let mut obj = JsObject::new_ordinary(Some(rt.intrinsics.array_iterator_proto));
    obj.kind = ObjectKind::BuiltinIterator(BuiltinIterator {
        target: Some(target),
        index: 0,
        kind,
    });
    Ok(JsValue::from_object(rt.heap.alloc_object(obj)))
}

fn array_iterator_next(rt: &mut Runtime, this_arg: JsValue) -> JsResult<JsValue> {
    let Some(iter_ref) = this_arg.as_object_ref() else {
        rt.throw_type_error("Array Iterator.prototype.next requires an Array Iterator");
        return Err(JsThrow);
    };
    let (target_opt, idx, kind) = match rt.heap.get_object(iter_ref).kind {
        ObjectKind::BuiltinIterator(it)
            if matches!(
                it.kind,
                IterKind::ArrayKeys
                    | IterKind::ArrayValues
                    | IterKind::ArrayEntries
                    | IterKind::TypedArrayKeys
                    | IterKind::TypedArrayValues
                    | IterKind::TypedArrayEntries
            ) =>
        {
            (it.target, it.index, it.kind)
        }
        _ => {
            rt.throw_type_error("Array Iterator.prototype.next requires an Array Iterator");
            return Err(JsThrow);
        }
    };
    let Some(target_ref) = target_opt else {
        return rt.alloc_iter_result(JsValue::UNDEFINED, true);
    };
    let target_val = JsValue::from_object(target_ref);
    let len = match &rt.heap.get_object(target_ref).kind {
        ObjectKind::Array(elems) => elems.len(),
        ObjectKind::TypedArray(ta) => {
            match crate::typed_array::typed_array_live_len(&rt.heap, **ta) {
                Some(n) => n,
                None => {
                    rt.throw_type_error("TypedArray buffer is detached or out of bounds");
                    return Err(JsThrow);
                }
            }
        }
        _ => {
            let lv = rt.get_property_sym(target_val, SYM_LENGTH)?;
            let lf = rt.to_number(lv)?;
            if lf.is_nan() || lf <= 0.0 {
                0
            } else {
                (to_integer_or_infinity(lf) as usize).min(1_000_000)
            }
        }
    };
    if idx >= len {
        if let ObjectKind::BuiltinIterator(it) = &mut rt.heap.get_object_mut(iter_ref).kind {
            it.target = None;
        }
        return rt.alloc_iter_result(JsValue::UNDEFINED, true);
    }
    if let ObjectKind::BuiltinIterator(it) = &mut rt.heap.get_object_mut(iter_ref).kind {
        it.index = idx + 1;
    }
    if matches!(kind, IterKind::ArrayKeys | IterKind::TypedArrayKeys) {
        return rt.alloc_iter_result(JsValue::from_number(idx as f64), false);
    }
    let elem = match &rt.heap.get_object(target_ref).kind {
        ObjectKind::Array(elems) => {
            let v = elems.get_val(idx).unwrap_or(JsValue::EMPTY);
            if v.is_empty() {
                rt.get_property_val(target_val, JsValue::from_number(idx as f64))?
            } else {
                v
            }
        }
        ObjectKind::TypedArray(_) => crate::typed_array::read_typed_array_elem(rt, target_ref, idx),
        _ => rt.get_property_val(target_val, JsValue::from_number(idx as f64))?,
    };
    if matches!(kind, IterKind::ArrayValues | IterKind::TypedArrayValues) {
        return rt.alloc_iter_result(elem, false);
    }
    let saved_sp = rt.shadow.sp();
    if rt.shadow.push(elem).is_none() {
        rt.throw_range_error("Maximum call stack size exceeded");
        return Err(JsThrow);
    }
    let pair = rt.alloc_array(vec![JsValue::from_number(idx as f64), elem]);
    let res = rt.alloc_iter_result(pair, false);
    rt.shadow.pop_to(saved_sp);
    res
}
