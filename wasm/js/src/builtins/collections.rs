//! `Map`, `Set`, `WeakMap`, `WeakSet`, `WeakRef`, and `FinalizationRegistry` built-in dispatch.

use crate::gc::{
    BuiltinIterator, COLLECTION_BUCKET_EMPTY, COLLECTION_BUCKET_TOMBSTONE, FinalizationCell,
    FinalizationRegistryData, IterKind, JsObject, NativeFn, ObjectKind, WeakKey,
};
use crate::runtime::{MAX_ITER_ELEMS, Runtime};
use crate::value::{GcRef, JsResult, JsThrow, JsValue};

pub(super) fn call_collections_native(
    rt: &mut Runtime,
    func: NativeFn,
    this_arg: JsValue,
    args: &[JsValue],
    is_construct: bool,
) -> JsResult<JsValue> {
    let arg = |i: usize| args.get(i).copied().unwrap_or(JsValue::UNDEFINED);
    match func {
        NativeFn::MapCtor => {
            if !is_construct {
                rt.throw_type_error("Constructor Map requires 'new'");
                return Err(JsThrow);
            }
            let saved_sp = rt.shadow.sp();
            let mut obj = JsObject::new_ordinary(Some(rt.intrinsics.map_proto));
            obj.kind = ObjectKind::Map(Box::default());
            let r = rt.heap.alloc_object(obj);
            let map_val = JsValue::from_object(r);
            if rt.shadow.push(map_val).is_none() {
                rt.throw_range_error("Maximum call stack size exceeded");
                return Err(JsThrow);
            }
            let init = arg(0);
            if !init.is_nullish() {
                let set_sym = crate::intern::SYM_SET;
                let adder = match rt.get_property_sym(map_val, set_sym) {
                    Ok(v) => v,
                    Err(JsThrow) => {
                        rt.shadow.pop_to(saved_sp);
                        return Err(JsThrow);
                    }
                };
                if !rt.is_callable(adder) {
                    rt.shadow.pop_to(saved_sp);
                    rt.throw_type_error("Map.prototype.set is not callable");
                    return Err(JsThrow);
                }
                if rt.shadow.push(adder).is_none() {
                    rt.shadow.pop_to(saved_sp);
                    rt.throw_range_error("Maximum call stack size exceeded");
                    return Err(JsThrow);
                }
                let (iter, next_fn) = match rt.get_iterator(init) {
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
                let mut count = 0usize;
                loop {
                    let step = match rt.iterator_step(iter, next_fn) {
                        Ok(s) => s,
                        Err(JsThrow) => {
                            rt.shadow.pop_to(saved_sp);
                            return Err(JsThrow);
                        }
                    };
                    let Some(pair) = step else {
                        break;
                    };
                    if count >= MAX_ITER_ELEMS {
                        rt.throw_range_error("Map maximum size exceeded");
                        let _ = rt.iterator_close(iter, true);
                        rt.shadow.pop_to(saved_sp);
                        return Err(JsThrow);
                    }
                    count += 1;
                    if !pair.is_object() {
                        rt.throw_type_error("Iterator value is not an entry object");
                        let _ = rt.iterator_close(iter, true);
                        rt.shadow.pop_to(saved_sp);
                        return Err(JsThrow);
                    }
                    let pair_sp = rt.shadow.sp();
                    if rt.shadow.push(pair).is_none() {
                        rt.throw_range_error("Maximum call stack size exceeded");
                        let _ = rt.iterator_close(iter, true);
                        rt.shadow.pop_to(saved_sp);
                        return Err(JsThrow);
                    }
                    let k = match rt.get_property_val(pair, JsValue::from_number(0.0)) {
                        Ok(x) => x,
                        Err(JsThrow) => {
                            let _ = rt.iterator_close(iter, true);
                            rt.shadow.pop_to(saved_sp);
                            return Err(JsThrow);
                        }
                    };
                    if rt.shadow.push(k).is_none() {
                        rt.throw_range_error("Maximum call stack size exceeded");
                        let _ = rt.iterator_close(iter, true);
                        rt.shadow.pop_to(saved_sp);
                        return Err(JsThrow);
                    }
                    let v = match rt.get_property_val(pair, JsValue::from_number(1.0)) {
                        Ok(x) => x,
                        Err(JsThrow) => {
                            let _ = rt.iterator_close(iter, true);
                            rt.shadow.pop_to(saved_sp);
                            return Err(JsThrow);
                        }
                    };
                    let res = rt.call_value(adder, map_val, &[k, v]);
                    rt.shadow.pop_to(pair_sp);
                    if res.is_err() {
                        let _ = rt.iterator_close(iter, true);
                        rt.shadow.pop_to(saved_sp);
                        return Err(JsThrow);
                    }
                }
            }
            rt.shadow.pop_to(saved_sp);
            Ok(map_val)
        }
        NativeFn::MapProtoGet => {
            let Some(r) = this_arg.as_object_ref() else {
                rt.throw_type_error("Map.prototype.get requires Map");
                return Err(JsThrow);
            };
            if !matches!(rt.heap.get_object(r).kind, ObjectKind::Map(_)) {
                rt.throw_type_error("Map.prototype.get requires Map");
                return Err(JsThrow);
            }
            Ok(map_get(rt, r, arg(0)).unwrap_or(JsValue::UNDEFINED))
        }
        NativeFn::MapProtoSet => {
            let Some(r) = this_arg.as_object_ref() else {
                rt.throw_type_error("Map.prototype.set requires Map");
                return Err(JsThrow);
            };
            if !matches!(rt.heap.get_object(r).kind, ObjectKind::Map(_)) {
                rt.throw_type_error("Map.prototype.set requires Map");
                return Err(JsThrow);
            }
            map_set(rt, r, arg(0), arg(1));
            Ok(this_arg)
        }
        NativeFn::MapProtoHas => {
            let Some(r) = this_arg.as_object_ref() else {
                rt.throw_type_error("Map.prototype.has requires Map");
                return Err(JsThrow);
            };
            if !matches!(rt.heap.get_object(r).kind, ObjectKind::Map(_)) {
                rt.throw_type_error("Map.prototype.has requires Map");
                return Err(JsThrow);
            }
            Ok(JsValue::from_bool(map_get(rt, r, arg(0)).is_some()))
        }
        NativeFn::MapProtoDelete => {
            let Some(r) = this_arg.as_object_ref() else {
                rt.throw_type_error("Map.prototype.delete requires Map");
                return Err(JsThrow);
            };
            if !matches!(rt.heap.get_object(r).kind, ObjectKind::Map(_)) {
                rt.throw_type_error("Map.prototype.delete requires Map");
                return Err(JsThrow);
            }
            Ok(JsValue::from_bool(map_delete(rt, r, arg(0))))
        }
        NativeFn::MapProtoClear => {
            if let Some(r) = this_arg.as_object_ref()
                && let ObjectKind::Map(m) = &mut rt.heap.get_object_mut(r).kind
            {
                m.entries.fill(None);
                m.live_len = 0;
                m.buckets.clear();
                m.bucket_used = 0;
                return Ok(JsValue::UNDEFINED);
            }
            rt.throw_type_error("Map.prototype.clear requires Map");
            Err(JsThrow)
        }
        NativeFn::MapProtoForEach => {
            let Some(r) = this_arg.as_object_ref() else {
                rt.throw_type_error("Map.prototype.forEach requires Map");
                return Err(JsThrow);
            };
            if !matches!(rt.heap.get_object(r).kind, ObjectKind::Map(_)) {
                rt.throw_type_error("Map.prototype.forEach requires Map");
                return Err(JsThrow);
            }
            let cb = arg(0);
            if !rt.is_callable(cb) {
                rt.throw_type_error("Map.prototype.forEach callback is not a function");
                return Err(JsThrow);
            }
            let cb_this = arg(1);
            if let ObjectKind::Map(m) = &mut rt.heap.get_object_mut(r).kind {
                m.iter_depth = m.iter_depth.saturating_add(1);
            }
            let mut idx = 0usize;
            let mut res = Ok(JsValue::UNDEFINED);
            loop {
                let next = match &rt.heap.get_object(r).kind {
                    ObjectKind::Map(m) => {
                        let mut cur = idx;
                        let mut found = None;
                        while cur < m.entries.len() {
                            if let Some(pair) = m.entries[cur] {
                                found = Some((cur + 1, pair));
                                break;
                            }
                            cur += 1;
                        }
                        found
                    }
                    _ => None,
                };
                let Some((next_idx, (k, v))) = next else {
                    break;
                };
                idx = next_idx;
                if rt.call_value(cb, cb_this, &[v, k, this_arg]).is_err() {
                    res = Err(JsThrow);
                    break;
                }
            }
            if let ObjectKind::Map(m) = &mut rt.heap.get_object_mut(r).kind {
                m.iter_depth = m.iter_depth.saturating_sub(1);
            }
            res
        }
        NativeFn::MapProtoKeys => create_map_iterator(rt, this_arg, IterKind::MapKeys),
        NativeFn::MapProtoValues => create_map_iterator(rt, this_arg, IterKind::MapValues),
        NativeFn::MapProtoEntries => create_map_iterator(rt, this_arg, IterKind::MapEntries),
        NativeFn::MapGroupBy => crate::es_modern::map_group_by(rt, arg(0), arg(1)),
        NativeFn::SetCtor => {
            if !is_construct {
                rt.throw_type_error("Constructor Set requires 'new'");
                return Err(JsThrow);
            }
            let saved_sp = rt.shadow.sp();
            let mut obj = JsObject::new_ordinary(Some(rt.intrinsics.set_proto));
            obj.kind = ObjectKind::Set(Box::default());
            let r = rt.heap.alloc_object(obj);
            let set_val = JsValue::from_object(r);
            if rt.shadow.push(set_val).is_none() {
                rt.throw_range_error("Maximum call stack size exceeded");
                return Err(JsThrow);
            }
            let init = arg(0);
            if !init.is_nullish() {
                let add_sym = rt.interner.intern("add");
                let adder = match rt.get_property_sym(set_val, add_sym) {
                    Ok(v) => v,
                    Err(JsThrow) => {
                        rt.shadow.pop_to(saved_sp);
                        return Err(JsThrow);
                    }
                };
                if !rt.is_callable(adder) {
                    rt.shadow.pop_to(saved_sp);
                    rt.throw_type_error("Set.prototype.add is not callable");
                    return Err(JsThrow);
                }
                if rt.shadow.push(adder).is_none() {
                    rt.shadow.pop_to(saved_sp);
                    rt.throw_range_error("Maximum call stack size exceeded");
                    return Err(JsThrow);
                }
                let (iter, next_fn) = match rt.get_iterator(init) {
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
                let mut count = 0usize;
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
                    if count >= MAX_ITER_ELEMS {
                        rt.throw_range_error("Set maximum size exceeded");
                        let _ = rt.iterator_close(iter, true);
                        rt.shadow.pop_to(saved_sp);
                        return Err(JsThrow);
                    }
                    count += 1;
                    if rt.call_value(adder, set_val, &[item]).is_err() {
                        let _ = rt.iterator_close(iter, true);
                        rt.shadow.pop_to(saved_sp);
                        return Err(JsThrow);
                    }
                }
            }
            rt.shadow.pop_to(saved_sp);
            Ok(set_val)
        }
        NativeFn::SetProtoAdd => {
            let Some(r) = this_arg.as_object_ref() else {
                rt.throw_type_error("Set.prototype.add requires Set");
                return Err(JsThrow);
            };
            if !matches!(rt.heap.get_object(r).kind, ObjectKind::Set(_)) {
                rt.throw_type_error("Set.prototype.add requires Set");
                return Err(JsThrow);
            }
            set_add(rt, r, arg(0));
            Ok(this_arg)
        }
        NativeFn::SetProtoHas => {
            let Some(r) = this_arg.as_object_ref() else {
                rt.throw_type_error("Set.prototype.has requires Set");
                return Err(JsThrow);
            };
            if !matches!(rt.heap.get_object(r).kind, ObjectKind::Set(_)) {
                rt.throw_type_error("Set.prototype.has requires Set");
                return Err(JsThrow);
            }
            Ok(JsValue::from_bool(set_has(rt, r, arg(0))))
        }
        NativeFn::SetProtoDelete => {
            let Some(r) = this_arg.as_object_ref() else {
                rt.throw_type_error("Set.prototype.delete requires Set");
                return Err(JsThrow);
            };
            if !matches!(rt.heap.get_object(r).kind, ObjectKind::Set(_)) {
                rt.throw_type_error("Set.prototype.delete requires Set");
                return Err(JsThrow);
            }
            Ok(JsValue::from_bool(set_delete(rt, r, arg(0))))
        }
        NativeFn::SetProtoClear => {
            if let Some(r) = this_arg.as_object_ref()
                && let ObjectKind::Set(s) = &mut rt.heap.get_object_mut(r).kind
            {
                s.entries.fill(None);
                s.live_len = 0;
                s.buckets.clear();
                s.bucket_used = 0;
                return Ok(JsValue::UNDEFINED);
            }
            rt.throw_type_error("Set.prototype.clear requires Set");
            Err(JsThrow)
        }
        NativeFn::SetProtoForEach => {
            let Some(r) = this_arg.as_object_ref() else {
                rt.throw_type_error("Set.prototype.forEach requires Set");
                return Err(JsThrow);
            };
            if !matches!(rt.heap.get_object(r).kind, ObjectKind::Set(_)) {
                rt.throw_type_error("Set.prototype.forEach requires Set");
                return Err(JsThrow);
            }
            let cb = arg(0);
            if !rt.is_callable(cb) {
                rt.throw_type_error("Set.prototype.forEach callback is not a function");
                return Err(JsThrow);
            }
            let cb_this = arg(1);
            if let ObjectKind::Set(s) = &mut rt.heap.get_object_mut(r).kind {
                s.iter_depth = s.iter_depth.saturating_add(1);
            }
            let mut idx = 0usize;
            let mut res = Ok(JsValue::UNDEFINED);
            loop {
                let next = match &rt.heap.get_object(r).kind {
                    ObjectKind::Set(s) => {
                        let mut cur = idx;
                        let mut found = None;
                        while cur < s.entries.len() {
                            if let Some(v) = s.entries[cur] {
                                found = Some((cur + 1, v));
                                break;
                            }
                            cur += 1;
                        }
                        found
                    }
                    _ => None,
                };
                let Some((next_idx, v)) = next else {
                    break;
                };
                idx = next_idx;
                if rt.call_value(cb, cb_this, &[v, v, this_arg]).is_err() {
                    res = Err(JsThrow);
                    break;
                }
            }
            if let ObjectKind::Set(s) = &mut rt.heap.get_object_mut(r).kind {
                s.iter_depth = s.iter_depth.saturating_sub(1);
            }
            res
        }
        NativeFn::SetProtoValues => create_set_iterator(rt, this_arg, IterKind::SetValues),
        NativeFn::SetProtoEntries => create_set_iterator(rt, this_arg, IterKind::SetEntries),
        NativeFn::SetProtoUnion => crate::es_modern::set_proto_union(rt, this_arg, arg(0)),
        NativeFn::SetProtoIntersection => {
            crate::es_modern::set_proto_intersection(rt, this_arg, arg(0))
        }
        NativeFn::SetProtoDifference => {
            crate::es_modern::set_proto_difference(rt, this_arg, arg(0))
        }
        NativeFn::SetProtoSymmetricDifference => {
            crate::es_modern::set_proto_symmetric_difference(rt, this_arg, arg(0))
        }
        NativeFn::SetProtoIsSubsetOf => {
            crate::es_modern::set_proto_is_subset_of(rt, this_arg, arg(0))
        }
        NativeFn::SetProtoIsSupersetOf => {
            crate::es_modern::set_proto_is_superset_of(rt, this_arg, arg(0))
        }
        NativeFn::SetProtoIsDisjointFrom => {
            crate::es_modern::set_proto_is_disjoint_from(rt, this_arg, arg(0))
        }
        NativeFn::MapIterProtoNext => map_iterator_next(rt, this_arg),
        NativeFn::SetIterProtoNext => set_iterator_next(rt, this_arg),
        NativeFn::WeakMapCtor => {
            if !is_construct {
                rt.throw_type_error("Constructor WeakMap requires 'new'");
                return Err(JsThrow);
            }
            let mut obj = JsObject::new_ordinary(Some(rt.intrinsics.weak_map_proto));
            obj.kind = ObjectKind::WeakMap(Box::default());
            let obj_ref = rt.heap.alloc_object(obj);
            let wm_val = JsValue::from_object(obj_ref);
            let iterable = arg(0);
            if !iterable.is_nullish() {
                let saved = rt.shadow.sp();
                if rt.shadow.push(wm_val).is_none() || rt.shadow.push(iterable).is_none() {
                    rt.shadow.pop_to(saved);
                    rt.throw_range_error("Maximum call stack size exceeded");
                    return Err(JsThrow);
                }
                let adder_sym = rt.interner.intern("set");
                let adder = match rt.get_property_sym(wm_val, adder_sym) {
                    Ok(v) if rt.is_callable(v) => v,
                    Ok(_) => {
                        rt.shadow.pop_to(saved);
                        rt.throw_type_error("WeakMap.prototype.set is not callable");
                        return Err(JsThrow);
                    }
                    Err(JsThrow) => {
                        rt.shadow.pop_to(saved);
                        return Err(JsThrow);
                    }
                };
                if rt.shadow.push(adder).is_none() {
                    rt.shadow.pop_to(saved);
                    rt.throw_range_error("Maximum call stack size exceeded");
                    return Err(JsThrow);
                }
                let (iter, next_fn) = match rt.get_iterator(iterable) {
                    Ok(pair) => pair,
                    Err(JsThrow) => {
                        rt.shadow.pop_to(saved);
                        return Err(JsThrow);
                    }
                };
                if rt.shadow.push(iter).is_none() || rt.shadow.push(next_fn).is_none() {
                    rt.shadow.pop_to(saved);
                    rt.throw_range_error("Maximum call stack size exceeded");
                    return Err(JsThrow);
                }
                loop {
                    let item = match rt.iterator_step(iter, next_fn) {
                        Ok(Some(v)) => v,
                        Ok(None) => break,
                        Err(JsThrow) => {
                            rt.shadow.pop_to(saved);
                            return Err(JsThrow);
                        }
                    };
                    if !item.is_object() {
                        rt.throw_type_error("Iterator value is not an entry object");
                        let _ = rt.iterator_close(iter, true);
                        rt.shadow.pop_to(saved);
                        return Err(JsThrow);
                    }
                    let step_sp = rt.shadow.sp();
                    if rt.shadow.push(item).is_none() {
                        rt.shadow.pop_to(saved);
                        rt.throw_range_error("Maximum call stack size exceeded");
                        return Err(JsThrow);
                    }
                    let res = (|| -> JsResult<()> {
                        let k = rt.get_property_val(item, JsValue::from_i32(0))?;
                        if rt.shadow.push(k).is_none() {
                            rt.throw_range_error("Maximum call stack size exceeded");
                            return Err(JsThrow);
                        }
                        let v = rt.get_property_val(item, JsValue::from_i32(1))?;
                        rt.call_value(adder, wm_val, &[k, v])?;
                        Ok(())
                    })();
                    rt.shadow.pop_to(step_sp);
                    if res.is_err() {
                        let _ = rt.iterator_close(iter, true);
                        rt.shadow.pop_to(saved);
                        return Err(JsThrow);
                    }
                }
                rt.shadow.pop_to(saved);
            }
            Ok(wm_val)
        }
        NativeFn::WeakMapProtoGet => {
            let Some(r) = this_arg.as_object_ref() else {
                rt.throw_type_error("WeakMap.prototype.get called on incompatible receiver");
                return Err(JsThrow);
            };
            if !matches!(rt.heap.get_object(r).kind, ObjectKind::WeakMap(_)) {
                rt.throw_type_error("WeakMap.prototype.get called on incompatible receiver");
                return Err(JsThrow);
            }
            let Some(key) = rt.can_be_held_weakly(arg(0)) else {
                return Ok(JsValue::UNDEFINED);
            };
            if let ObjectKind::WeakMap(entries) = &rt.heap.get_object(r).kind {
                return Ok(entries.get(&key).copied().unwrap_or(JsValue::UNDEFINED));
            }
            Ok(JsValue::UNDEFINED)
        }
        NativeFn::WeakMapProtoSet => {
            let Some(r) = this_arg.as_object_ref() else {
                rt.throw_type_error("WeakMap.prototype.set called on incompatible receiver");
                return Err(JsThrow);
            };
            if !matches!(rt.heap.get_object(r).kind, ObjectKind::WeakMap(_)) {
                rt.throw_type_error("WeakMap.prototype.set called on incompatible receiver");
                return Err(JsThrow);
            }
            let Some(key) = rt.can_be_held_weakly(arg(0)) else {
                rt.throw_type_error("Invalid value used as weak map key");
                return Err(JsThrow);
            };
            if let ObjectKind::WeakMap(entries) = &mut rt.heap.get_object_mut(r).kind {
                entries.insert(key, arg(1));
            }
            Ok(this_arg)
        }
        NativeFn::WeakMapProtoHas => {
            let Some(r) = this_arg.as_object_ref() else {
                rt.throw_type_error("WeakMap.prototype.has called on incompatible receiver");
                return Err(JsThrow);
            };
            if !matches!(rt.heap.get_object(r).kind, ObjectKind::WeakMap(_)) {
                rt.throw_type_error("WeakMap.prototype.has called on incompatible receiver");
                return Err(JsThrow);
            }
            let Some(key) = rt.can_be_held_weakly(arg(0)) else {
                return Ok(JsValue::FALSE);
            };
            if let ObjectKind::WeakMap(entries) = &rt.heap.get_object(r).kind {
                return Ok(JsValue::from_bool(entries.contains_key(&key)));
            }
            Ok(JsValue::FALSE)
        }
        NativeFn::WeakMapProtoDelete => {
            let Some(r) = this_arg.as_object_ref() else {
                rt.throw_type_error("WeakMap.prototype.delete called on incompatible receiver");
                return Err(JsThrow);
            };
            if !matches!(rt.heap.get_object(r).kind, ObjectKind::WeakMap(_)) {
                rt.throw_type_error("WeakMap.prototype.delete called on incompatible receiver");
                return Err(JsThrow);
            }
            let Some(key) = rt.can_be_held_weakly(arg(0)) else {
                return Ok(JsValue::FALSE);
            };
            if let ObjectKind::WeakMap(entries) = &mut rt.heap.get_object_mut(r).kind {
                return Ok(JsValue::from_bool(entries.remove(&key).is_some()));
            }
            Ok(JsValue::FALSE)
        }
        NativeFn::WeakSetCtor => {
            if !is_construct {
                rt.throw_type_error("Constructor WeakSet requires 'new'");
                return Err(JsThrow);
            }
            let mut obj = JsObject::new_ordinary(Some(rt.intrinsics.weak_set_proto));
            obj.kind = ObjectKind::WeakSet(Box::default());
            let obj_ref = rt.heap.alloc_object(obj);
            let ws_val = JsValue::from_object(obj_ref);
            let iterable = arg(0);
            if !iterable.is_nullish() {
                let saved = rt.shadow.sp();
                if rt.shadow.push(ws_val).is_none() || rt.shadow.push(iterable).is_none() {
                    rt.shadow.pop_to(saved);
                    rt.throw_range_error("Maximum call stack size exceeded");
                    return Err(JsThrow);
                }
                let adder_sym = rt.interner.intern("add");
                let adder = match rt.get_property_sym(ws_val, adder_sym) {
                    Ok(v) if rt.is_callable(v) => v,
                    Ok(_) => {
                        rt.shadow.pop_to(saved);
                        rt.throw_type_error("WeakSet.prototype.add is not callable");
                        return Err(JsThrow);
                    }
                    Err(JsThrow) => {
                        rt.shadow.pop_to(saved);
                        return Err(JsThrow);
                    }
                };
                if rt.shadow.push(adder).is_none() {
                    rt.shadow.pop_to(saved);
                    rt.throw_range_error("Maximum call stack size exceeded");
                    return Err(JsThrow);
                }
                let (iter, next_fn) = match rt.get_iterator(iterable) {
                    Ok(pair) => pair,
                    Err(JsThrow) => {
                        rt.shadow.pop_to(saved);
                        return Err(JsThrow);
                    }
                };
                if rt.shadow.push(iter).is_none() || rt.shadow.push(next_fn).is_none() {
                    rt.shadow.pop_to(saved);
                    rt.throw_range_error("Maximum call stack size exceeded");
                    return Err(JsThrow);
                }
                loop {
                    let item = match rt.iterator_step(iter, next_fn) {
                        Ok(Some(v)) => v,
                        Ok(None) => break,
                        Err(JsThrow) => {
                            rt.shadow.pop_to(saved);
                            return Err(JsThrow);
                        }
                    };
                    if rt.call_value(adder, ws_val, &[item]).is_err() {
                        let _ = rt.iterator_close(iter, true);
                        rt.shadow.pop_to(saved);
                        return Err(JsThrow);
                    }
                }
                rt.shadow.pop_to(saved);
            }
            Ok(ws_val)
        }
        NativeFn::WeakSetProtoAdd => {
            let Some(r) = this_arg.as_object_ref() else {
                rt.throw_type_error("WeakSet.prototype.add called on incompatible receiver");
                return Err(JsThrow);
            };
            if !matches!(rt.heap.get_object(r).kind, ObjectKind::WeakSet(_)) {
                rt.throw_type_error("WeakSet.prototype.add called on incompatible receiver");
                return Err(JsThrow);
            }
            let Some(key) = rt.can_be_held_weakly(arg(0)) else {
                rt.throw_type_error("Invalid value used in weak set");
                return Err(JsThrow);
            };
            if let ObjectKind::WeakSet(entries) = &mut rt.heap.get_object_mut(r).kind {
                entries.insert(key);
            }
            Ok(this_arg)
        }
        NativeFn::WeakSetProtoHas => {
            let Some(r) = this_arg.as_object_ref() else {
                rt.throw_type_error("WeakSet.prototype.has called on incompatible receiver");
                return Err(JsThrow);
            };
            if !matches!(rt.heap.get_object(r).kind, ObjectKind::WeakSet(_)) {
                rt.throw_type_error("WeakSet.prototype.has called on incompatible receiver");
                return Err(JsThrow);
            }
            let Some(key) = rt.can_be_held_weakly(arg(0)) else {
                return Ok(JsValue::FALSE);
            };
            if let ObjectKind::WeakSet(entries) = &rt.heap.get_object(r).kind {
                return Ok(JsValue::from_bool(entries.contains(&key)));
            }
            Ok(JsValue::FALSE)
        }
        NativeFn::WeakSetProtoDelete => {
            let Some(r) = this_arg.as_object_ref() else {
                rt.throw_type_error("WeakSet.prototype.delete called on incompatible receiver");
                return Err(JsThrow);
            };
            if !matches!(rt.heap.get_object(r).kind, ObjectKind::WeakSet(_)) {
                rt.throw_type_error("WeakSet.prototype.delete called on incompatible receiver");
                return Err(JsThrow);
            }
            let Some(key) = rt.can_be_held_weakly(arg(0)) else {
                return Ok(JsValue::FALSE);
            };
            if let ObjectKind::WeakSet(entries) = &mut rt.heap.get_object_mut(r).kind {
                return Ok(JsValue::from_bool(entries.remove(&key)));
            }
            Ok(JsValue::FALSE)
        }
        NativeFn::WeakRefCtor => {
            if !is_construct {
                rt.throw_type_error("Constructor WeakRef requires 'new'");
                return Err(JsThrow);
            }
            let target = arg(0);
            let Some(key) = rt.can_be_held_weakly(target) else {
                rt.throw_type_error("WeakRef: target must be an object or non-registered symbol");
                return Err(JsThrow);
            };
            rt.add_to_kept_objects(key);
            let mut obj = JsObject::new_ordinary(Some(rt.intrinsics.weak_ref_proto));
            obj.kind = ObjectKind::WeakRef(Some(key));
            Ok(JsValue::from_object(rt.heap.alloc_object(obj)))
        }
        NativeFn::WeakRefProtoDeref => {
            let Some(r) = this_arg.as_object_ref() else {
                rt.throw_type_error("WeakRef.prototype.deref called on incompatible receiver");
                return Err(JsThrow);
            };
            let ObjectKind::WeakRef(target) = rt.heap.get_object(r).kind else {
                rt.throw_type_error("WeakRef.prototype.deref called on incompatible receiver");
                return Err(JsThrow);
            };
            match target {
                Some(key) => {
                    rt.add_to_kept_objects(key);
                    Ok(match key {
                        WeakKey::Object(tr) => JsValue::from_object(tr),
                        WeakKey::Symbol(sid) => JsValue::from_symbol(sid),
                    })
                }
                None => Ok(JsValue::UNDEFINED),
            }
        }
        NativeFn::FinalizationRegistryCtor => {
            if !is_construct {
                rt.throw_type_error("Constructor FinalizationRegistry requires 'new'");
                return Err(JsThrow);
            }
            let cb = arg(0);
            if !rt.is_callable(cb) {
                rt.throw_type_error("FinalizationRegistry: cleanup callback must be callable");
                return Err(JsThrow);
            }
            let mut obj = JsObject::new_ordinary(Some(rt.intrinsics.finalization_registry_proto));
            obj.kind = ObjectKind::FinalizationRegistry(Box::new(FinalizationRegistryData {
                cleanup_callback: cb,
                cells: Vec::new(),
            }));
            Ok(JsValue::from_object(rt.heap.alloc_object(obj)))
        }
        NativeFn::FinalizationRegistryProtoRegister => {
            let Some(r) = this_arg.as_object_ref() else {
                rt.throw_type_error(
                    "FinalizationRegistry.prototype.register called on incompatible receiver",
                );
                return Err(JsThrow);
            };
            if !matches!(
                rt.heap.get_object(r).kind,
                ObjectKind::FinalizationRegistry(_)
            ) {
                rt.throw_type_error(
                    "FinalizationRegistry.prototype.register called on incompatible receiver",
                );
                return Err(JsThrow);
            }
            let target = arg(0);
            let held_value = arg(1);
            let unregister_arg = arg(2);
            let Some(target_key) = rt.can_be_held_weakly(target) else {
                rt.throw_type_error(
                    "FinalizationRegistry.prototype.register: target must be an object or non-registered symbol",
                );
                return Err(JsThrow);
            };
            if target.to_bits() == held_value.to_bits() {
                rt.throw_type_error(
                    "FinalizationRegistry.prototype.register: target and heldValue cannot be the same",
                );
                return Err(JsThrow);
            }
            let unregister_token = if unregister_arg.is_undefined() {
                None
            } else {
                let Some(tok) = rt.can_be_held_weakly(unregister_arg) else {
                    rt.throw_type_error(
                        "FinalizationRegistry.prototype.register: unregisterToken must be an object, non-registered symbol, or undefined",
                    );
                    return Err(JsThrow);
                };
                Some(tok)
            };
            if let ObjectKind::FinalizationRegistry(fr) = &mut rt.heap.get_object_mut(r).kind {
                fr.cells.push(FinalizationCell {
                    target: Some(target_key),
                    held_value,
                    unregister_token,
                });
            }
            Ok(JsValue::UNDEFINED)
        }
        NativeFn::FinalizationRegistryProtoUnregister => {
            let Some(r) = this_arg.as_object_ref() else {
                rt.throw_type_error(
                    "FinalizationRegistry.prototype.unregister called on incompatible receiver",
                );
                return Err(JsThrow);
            };
            if !matches!(
                rt.heap.get_object(r).kind,
                ObjectKind::FinalizationRegistry(_)
            ) {
                rt.throw_type_error(
                    "FinalizationRegistry.prototype.unregister called on incompatible receiver",
                );
                return Err(JsThrow);
            }
            let token_arg = arg(0);
            let Some(token_key) = rt.can_be_held_weakly(token_arg) else {
                rt.throw_type_error(
                    "FinalizationRegistry.prototype.unregister: unregisterToken must be an object or non-registered symbol",
                );
                return Err(JsThrow);
            };
            let mut removed = false;
            if let ObjectKind::FinalizationRegistry(fr) = &mut rt.heap.get_object_mut(r).kind {
                let before = fr.cells.len();
                fr.cells
                    .retain(|cell| cell.unregister_token != Some(token_key));
                removed = fr.cells.len() < before;
            }
            Ok(JsValue::from_bool(removed))
        }
        NativeFn::MapProtoGetSize => {
            if let Some(r) = this_arg.as_object_ref()
                && let ObjectKind::Map(m) = &rt.heap.get_object(r).kind
            {
                return Ok(JsValue::from_number(m.live_len as f64));
            }
            rt.throw_type_error("Method get Map.prototype.size called on incompatible receiver");
            Err(JsThrow)
        }
        NativeFn::SetProtoGetSize => {
            if let Some(r) = this_arg.as_object_ref()
                && let ObjectKind::Set(s) = &rt.heap.get_object(r).kind
            {
                return Ok(JsValue::from_number(s.live_len as f64));
            }
            rt.throw_type_error("Method get Set.prototype.size called on incompatible receiver");
            Err(JsThrow)
        }

        _ => unreachable!("unexpected NativeFn in collections"),
    }
}

fn map_rebuild_index(rt: &mut Runtime, r: GcRef, min_cap: usize) {
    let (live_len, hashed_entries): (usize, Vec<(u32, u64)>) = match &rt.heap.get_object(r).kind {
        ObjectKind::Map(m) => {
            let mut pairs = Vec::with_capacity(m.live_len);
            for (idx, slot) in m.entries.iter().enumerate() {
                if let Some((k, _)) = *slot {
                    pairs.push((idx as u32, rt.hash_same_value_zero(k)));
                }
            }
            (m.live_len, pairs)
        }
        _ => return,
    };
    let cap = live_len
        .saturating_mul(2)
        .max(min_cap)
        .next_power_of_two()
        .max(8);
    let mask = cap - 1;
    let mut buckets = vec![COLLECTION_BUCKET_EMPTY; cap];
    for (entry_idx, h) in hashed_entries {
        let mut slot = (h as usize) & mask;
        while buckets[slot] != COLLECTION_BUCKET_EMPTY {
            slot = (slot + 1) & mask;
        }
        buckets[slot] = entry_idx;
    }
    if let ObjectKind::Map(m) = &mut rt.heap.get_object_mut(r).kind {
        m.buckets = buckets;
        m.bucket_used = live_len;
    }
}

fn map_find(rt: &mut Runtime, r: GcRef, key: JsValue) -> Option<(usize, usize)> {
    let needs_rebuild = match &rt.heap.get_object(r).kind {
        ObjectKind::Map(m) => {
            if m.live_len == 0 {
                return None;
            }
            m.buckets.is_empty()
        }
        _ => return None,
    };
    if needs_rebuild {
        map_rebuild_index(rt, r, 8);
    }
    let h = rt.hash_same_value_zero(key);
    let ObjectKind::Map(m) = &rt.heap.get_object(r).kind else {
        return None;
    };
    let mask = m.buckets.len() - 1;
    let mut slot = (h as usize) & mask;
    loop {
        let b = m.buckets[slot];
        if b == COLLECTION_BUCKET_EMPTY {
            return None;
        }
        if b != COLLECTION_BUCKET_TOMBSTONE
            && let Some((k, _)) = m.entries[b as usize]
            && rt.same_value_zero(k, key)
        {
            return Some((slot, b as usize));
        }
        slot = (slot + 1) & mask;
    }
}

#[inline]
pub(crate) fn map_has(rt: &mut Runtime, r: GcRef, key: JsValue) -> bool {
    map_find(rt, r, key).is_some()
}

#[inline]
pub(crate) fn map_get(rt: &mut Runtime, r: GcRef, key: JsValue) -> Option<JsValue> {
    let (_, entry_idx) = map_find(rt, r, key)?;
    match &rt.heap.get_object(r).kind {
        ObjectKind::Map(m) => m.entries[entry_idx].map(|(_, v)| v),
        _ => None,
    }
}

#[inline]
pub(crate) fn map_delete(rt: &mut Runtime, r: GcRef, key: JsValue) -> bool {
    let Some((bucket_slot, entry_idx)) = map_find(rt, r, key) else {
        return false;
    };
    if let ObjectKind::Map(m) = &mut rt.heap.get_object_mut(r).kind {
        m.entries[entry_idx] = None;
        m.buckets[bucket_slot] = COLLECTION_BUCKET_TOMBSTONE;
        m.live_len = m.live_len.saturating_sub(1);
        return true;
    }
    false
}

#[inline]
pub(crate) fn map_set(rt: &mut Runtime, r: GcRef, mut key: JsValue, val: JsValue) {
    // Normalize -0.0 to +0.0 per ECMA-262 Map key semantics.
    if !key.is_int()
        && let Some(n) = key.as_number()
        && n == 0.0
    {
        key = JsValue::from_i32(0);
    }
    let need_rehash = match &rt.heap.get_object(r).kind {
        ObjectKind::Map(m) => {
            m.buckets.is_empty() || (m.bucket_used + 1) * 4 >= m.buckets.len() * 3
        }
        _ => return,
    };
    if need_rehash {
        map_rebuild_index(rt, r, 8);
    }
    let h = rt.hash_same_value_zero(key);
    let probe = match &rt.heap.get_object(r).kind {
        ObjectKind::Map(m) => {
            let mask = m.buckets.len() - 1;
            let mut slot = (h as usize) & mask;
            let mut first_tombstone: Option<usize> = None;
            loop {
                let b = m.buckets[slot];
                if b == COLLECTION_BUCKET_EMPTY {
                    break Err((first_tombstone, slot));
                }
                if b == COLLECTION_BUCKET_TOMBSTONE {
                    if first_tombstone.is_none() {
                        first_tombstone = Some(slot);
                    }
                } else if let Some((k, _)) = m.entries[b as usize]
                    && rt.same_value_zero(k, key)
                {
                    break Ok(b as usize);
                }
                slot = (slot + 1) & mask;
            }
        }
        _ => return,
    };
    if let ObjectKind::Map(m) = &mut rt.heap.get_object_mut(r).kind {
        match probe {
            Ok(entry_idx) => {
                if let Some((_, v)) = &mut m.entries[entry_idx] {
                    *v = val;
                }
            }
            Err((first_tombstone, empty_slot)) => {
                let entry_idx = m.entries.len() as u32;
                m.entries.push(Some((key, val)));
                m.live_len += 1;
                if let Some(ts) = first_tombstone {
                    m.buckets[ts] = entry_idx;
                } else {
                    m.buckets[empty_slot] = entry_idx;
                    m.bucket_used += 1;
                }
            }
        }
    }
}

fn set_rebuild_index(rt: &mut Runtime, r: GcRef, min_cap: usize) {
    let (live_len, hashed_entries): (usize, Vec<(u32, u64)>) = match &rt.heap.get_object(r).kind {
        ObjectKind::Set(s) => {
            let mut pairs = Vec::with_capacity(s.live_len);
            for (idx, slot) in s.entries.iter().enumerate() {
                if let Some(v) = *slot {
                    pairs.push((idx as u32, rt.hash_same_value_zero(v)));
                }
            }
            (s.live_len, pairs)
        }
        _ => return,
    };
    let cap = live_len
        .saturating_mul(2)
        .max(min_cap)
        .next_power_of_two()
        .max(8);
    let mask = cap - 1;
    let mut buckets = vec![COLLECTION_BUCKET_EMPTY; cap];
    for (entry_idx, h) in hashed_entries {
        let mut slot = (h as usize) & mask;
        while buckets[slot] != COLLECTION_BUCKET_EMPTY {
            slot = (slot + 1) & mask;
        }
        buckets[slot] = entry_idx;
    }
    if let ObjectKind::Set(s) = &mut rt.heap.get_object_mut(r).kind {
        s.buckets = buckets;
        s.bucket_used = live_len;
    }
}

fn set_find(rt: &mut Runtime, r: GcRef, val: JsValue) -> Option<(usize, usize)> {
    let needs_rebuild = match &rt.heap.get_object(r).kind {
        ObjectKind::Set(s) => {
            if s.live_len == 0 {
                return None;
            }
            s.buckets.is_empty()
        }
        _ => return None,
    };
    if needs_rebuild {
        set_rebuild_index(rt, r, 8);
    }
    let h = rt.hash_same_value_zero(val);
    let ObjectKind::Set(s) = &rt.heap.get_object(r).kind else {
        return None;
    };
    let mask = s.buckets.len() - 1;
    let mut slot = (h as usize) & mask;
    loop {
        let b = s.buckets[slot];
        if b == COLLECTION_BUCKET_EMPTY {
            return None;
        }
        if b != COLLECTION_BUCKET_TOMBSTONE
            && let Some(v) = s.entries[b as usize]
            && rt.same_value_zero(v, val)
        {
            return Some((slot, b as usize));
        }
        slot = (slot + 1) & mask;
    }
}

pub(crate) fn set_has(rt: &mut Runtime, r: GcRef, val: JsValue) -> bool {
    set_find(rt, r, val).is_some()
}

pub(crate) fn set_delete(rt: &mut Runtime, r: GcRef, val: JsValue) -> bool {
    let Some((bucket_slot, entry_idx)) = set_find(rt, r, val) else {
        return false;
    };
    if let ObjectKind::Set(s) = &mut rt.heap.get_object_mut(r).kind {
        s.entries[entry_idx] = None;
        s.buckets[bucket_slot] = COLLECTION_BUCKET_TOMBSTONE;
        s.live_len = s.live_len.saturating_sub(1);
        return true;
    }
    false
}

#[inline]
pub(crate) fn set_add(rt: &mut Runtime, r: GcRef, mut val: JsValue) {
    if !val.is_int()
        && let Some(n) = val.as_number()
        && n == 0.0
    {
        val = JsValue::from_i32(0);
    }
    let need_rehash = match &rt.heap.get_object(r).kind {
        ObjectKind::Set(s) => {
            s.buckets.is_empty() || (s.bucket_used + 1) * 4 >= s.buckets.len() * 3
        }
        _ => return,
    };
    if need_rehash {
        set_rebuild_index(rt, r, 8);
    }
    let h = rt.hash_same_value_zero(val);
    let probe = match &rt.heap.get_object(r).kind {
        ObjectKind::Set(s) => {
            let mask = s.buckets.len() - 1;
            let mut slot = (h as usize) & mask;
            let mut first_tombstone: Option<usize> = None;
            loop {
                let b = s.buckets[slot];
                if b == COLLECTION_BUCKET_EMPTY {
                    break Err((first_tombstone, slot));
                }
                if b == COLLECTION_BUCKET_TOMBSTONE {
                    if first_tombstone.is_none() {
                        first_tombstone = Some(slot);
                    }
                } else if let Some(v) = s.entries[b as usize]
                    && rt.same_value_zero(v, val)
                {
                    break Ok(());
                }
                slot = (slot + 1) & mask;
            }
        }
        _ => return,
    };
    if let Err((first_tombstone, empty_slot)) = probe
        && let ObjectKind::Set(s) = &mut rt.heap.get_object_mut(r).kind
    {
        let entry_idx = s.entries.len() as u32;
        s.entries.push(Some(val));
        s.live_len += 1;
        if let Some(ts) = first_tombstone {
            s.buckets[ts] = entry_idx;
        } else {
            s.buckets[empty_slot] = entry_idx;
            s.bucket_used += 1;
        }
    }
}

fn create_map_iterator(rt: &mut Runtime, this_arg: JsValue, kind: IterKind) -> JsResult<JsValue> {
    let Some(r) = this_arg.as_object_ref() else {
        rt.throw_type_error("Map.prototype iterator method requires a Map");
        return Err(JsThrow);
    };
    if !matches!(rt.heap.get_object(r).kind, ObjectKind::Map(_)) {
        rt.throw_type_error("Map.prototype iterator method requires a Map");
        return Err(JsThrow);
    }
    let mut obj = JsObject::new_ordinary(Some(rt.intrinsics.map_iterator_proto));
    obj.kind = ObjectKind::BuiltinIterator(BuiltinIterator {
        target: Some(r),
        index: 0,
        kind,
    });
    Ok(JsValue::from_object(rt.heap.alloc_object(obj)))
}

fn create_set_iterator(rt: &mut Runtime, this_arg: JsValue, kind: IterKind) -> JsResult<JsValue> {
    let Some(r) = this_arg.as_object_ref() else {
        rt.throw_type_error("Set.prototype iterator method requires a Set");
        return Err(JsThrow);
    };
    if !matches!(rt.heap.get_object(r).kind, ObjectKind::Set(_)) {
        rt.throw_type_error("Set.prototype iterator method requires a Set");
        return Err(JsThrow);
    }
    let mut obj = JsObject::new_ordinary(Some(rt.intrinsics.set_iterator_proto));
    obj.kind = ObjectKind::BuiltinIterator(BuiltinIterator {
        target: Some(r),
        index: 0,
        kind,
    });
    Ok(JsValue::from_object(rt.heap.alloc_object(obj)))
}

fn map_iterator_next(rt: &mut Runtime, this_arg: JsValue) -> JsResult<JsValue> {
    let Some(iter_ref) = this_arg.as_object_ref() else {
        rt.throw_type_error("Map Iterator.prototype.next requires a Map Iterator");
        return Err(JsThrow);
    };
    let (target_opt, idx, kind) = match rt.heap.get_object(iter_ref).kind {
        ObjectKind::BuiltinIterator(it)
            if matches!(
                it.kind,
                IterKind::MapKeys | IterKind::MapValues | IterKind::MapEntries
            ) =>
        {
            (it.target, it.index, it.kind)
        }
        _ => {
            rt.throw_type_error("Map Iterator.prototype.next requires a Map Iterator");
            return Err(JsThrow);
        }
    };
    let Some(map_ref) = target_opt else {
        return rt.alloc_iter_result(JsValue::UNDEFINED, true);
    };
    let found = match &rt.heap.get_object(map_ref).kind {
        ObjectKind::Map(m) => {
            let mut cur = idx;
            let mut hit = None;
            while cur < m.entries.len() {
                if let Some(pair) = m.entries[cur] {
                    hit = Some((cur + 1, pair));
                    break;
                }
                cur += 1;
            }
            hit
        }
        _ => None,
    };
    let Some((next_idx, (k, v))) = found else {
        if let ObjectKind::BuiltinIterator(it) = &mut rt.heap.get_object_mut(iter_ref).kind {
            it.target = None;
        }
        return rt.alloc_iter_result(JsValue::UNDEFINED, true);
    };
    if let ObjectKind::BuiltinIterator(it) = &mut rt.heap.get_object_mut(iter_ref).kind {
        it.index = next_idx;
    }
    match kind {
        IterKind::MapKeys => rt.alloc_iter_result(k, false),
        IterKind::MapValues => rt.alloc_iter_result(v, false),
        IterKind::MapEntries => {
            let saved_sp = rt.shadow.sp();
            if rt.shadow.push(k).is_none() || rt.shadow.push(v).is_none() {
                rt.shadow.pop_to(saved_sp);
                rt.throw_range_error("Maximum call stack size exceeded");
                return Err(JsThrow);
            }
            let pair = rt.alloc_array(vec![k, v]);
            let res = rt.alloc_iter_result(pair, false);
            rt.shadow.pop_to(saved_sp);
            res
        }
        _ => unreachable!(),
    }
}

fn set_iterator_next(rt: &mut Runtime, this_arg: JsValue) -> JsResult<JsValue> {
    let Some(iter_ref) = this_arg.as_object_ref() else {
        rt.throw_type_error("Set Iterator.prototype.next requires a Set Iterator");
        return Err(JsThrow);
    };
    let (target_opt, idx, kind) = match rt.heap.get_object(iter_ref).kind {
        ObjectKind::BuiltinIterator(it)
            if matches!(it.kind, IterKind::SetValues | IterKind::SetEntries) =>
        {
            (it.target, it.index, it.kind)
        }
        _ => {
            rt.throw_type_error("Set Iterator.prototype.next requires a Set Iterator");
            return Err(JsThrow);
        }
    };
    let Some(set_ref) = target_opt else {
        return rt.alloc_iter_result(JsValue::UNDEFINED, true);
    };
    let found = match &rt.heap.get_object(set_ref).kind {
        ObjectKind::Set(s) => {
            let mut cur = idx;
            let mut hit = None;
            while cur < s.entries.len() {
                if let Some(val) = s.entries[cur] {
                    hit = Some((cur + 1, val));
                    break;
                }
                cur += 1;
            }
            hit
        }
        _ => None,
    };
    let Some((next_idx, v)) = found else {
        if let ObjectKind::BuiltinIterator(it) = &mut rt.heap.get_object_mut(iter_ref).kind {
            it.target = None;
        }
        return rt.alloc_iter_result(JsValue::UNDEFINED, true);
    };
    if let ObjectKind::BuiltinIterator(it) = &mut rt.heap.get_object_mut(iter_ref).kind {
        it.index = next_idx;
    }
    match kind {
        IterKind::SetValues => rt.alloc_iter_result(v, false),
        IterKind::SetEntries => {
            let saved_sp = rt.shadow.sp();
            if rt.shadow.push(v).is_none() {
                rt.throw_range_error("Maximum call stack size exceeded");
                return Err(JsThrow);
            }
            let pair = rt.alloc_array(vec![v, v]);
            let res = rt.alloc_iter_result(pair, false);
            rt.shadow.pop_to(saved_sp);
            res
        }
        _ => unreachable!(),
    }
}
