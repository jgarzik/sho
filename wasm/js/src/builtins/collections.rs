//! `Map` and `Set` built-in dispatch, hash tables, iterators, `Map.groupBy`,
//! and ES2025 `Set.prototype` set-algebra methods.

use crate::gc::{
    BuiltinIterator, COLLECTION_BUCKET_EMPTY, COLLECTION_BUCKET_TOMBSTONE, CollectionFn, IterKind,
    JsObject, ObjectKind, PromiseFn, PropertyAttrs,
};
use crate::intern::{SYM_NEXT, SYM_WK_ITERATOR, SYM_WK_SPECIES};
use crate::runtime::{MAX_ITER_ELEMS, Runtime};
use crate::value::{GcRef, JsResult, JsThrow, JsValue, to_integer_or_infinity};

use super::{
    define_data, define_to_string_tag, install_getter, install_global_ctor, install_method,
    install_methods, install_sym_getter,
};

pub(super) fn install_collection_builtins(rt: &mut Runtime, global: GcRef) {
    let map_proto = rt.intrinsics.map_proto;
    let map_ctor = install_global_ctor(rt, global, CollectionFn::MapCtor, map_proto);
    install_method(rt, map_ctor, CollectionFn::MapGroupBy);
    install_sym_getter(rt, map_ctor, SYM_WK_SPECIES, PromiseFn::Species);
    install_methods(
        rt,
        map_proto,
        &[
            CollectionFn::MapProtoGet,
            CollectionFn::MapProtoSet,
            CollectionFn::MapProtoHas,
            CollectionFn::MapProtoDelete,
            CollectionFn::MapProtoClear,
            CollectionFn::MapProtoForEach,
            CollectionFn::MapProtoKeys,
            CollectionFn::MapProtoValues,
        ],
    );
    let map_entries_fn = rt.alloc_native_builtin(CollectionFn::MapProtoEntries);
    define_data(
        rt,
        map_proto,
        "entries",
        JsValue::from_object(map_entries_fn),
        PropertyAttrs::METHOD_DEFAULT,
    );
    rt.define_own_data_property(
        map_proto,
        SYM_WK_ITERATOR,
        JsValue::from_object(map_entries_fn),
        PropertyAttrs::METHOD_DEFAULT,
    );
    install_getter(rt, map_proto, "size", CollectionFn::MapProtoGetSize);
    define_to_string_tag(rt, map_proto, "Map");

    let set_proto = rt.intrinsics.set_proto;
    let set_ctor = install_global_ctor(rt, global, CollectionFn::SetCtor, set_proto);
    install_sym_getter(rt, set_ctor, SYM_WK_SPECIES, PromiseFn::Species);
    install_methods(
        rt,
        set_proto,
        &[
            CollectionFn::SetProtoAdd,
            CollectionFn::SetProtoHas,
            CollectionFn::SetProtoDelete,
            CollectionFn::SetProtoClear,
            CollectionFn::SetProtoForEach,
            CollectionFn::SetProtoEntries,
            CollectionFn::SetProtoUnion,
            CollectionFn::SetProtoIntersection,
            CollectionFn::SetProtoDifference,
            CollectionFn::SetProtoSymmetricDifference,
            CollectionFn::SetProtoIsSubsetOf,
            CollectionFn::SetProtoIsSupersetOf,
            CollectionFn::SetProtoIsDisjointFrom,
        ],
    );
    let set_values_fn = rt.alloc_native_builtin(CollectionFn::SetProtoValues);
    define_data(
        rt,
        set_proto,
        "values",
        JsValue::from_object(set_values_fn),
        PropertyAttrs::METHOD_DEFAULT,
    );
    define_data(
        rt,
        set_proto,
        "keys",
        JsValue::from_object(set_values_fn),
        PropertyAttrs::METHOD_DEFAULT,
    );
    rt.define_own_data_property(
        set_proto,
        SYM_WK_ITERATOR,
        JsValue::from_object(set_values_fn),
        PropertyAttrs::METHOD_DEFAULT,
    );
    install_getter(rt, set_proto, "size", CollectionFn::SetProtoGetSize);
    define_to_string_tag(rt, set_proto, "Set");
}

pub(super) fn call_collections_native(
    rt: &mut Runtime,
    func: CollectionFn,
    this_arg: JsValue,
    args: &[JsValue],
    is_construct: bool,
) -> JsResult<JsValue> {
    let arg = |i: usize| args.get(i).copied().unwrap_or(JsValue::UNDEFINED);
    match func {
        CollectionFn::MapCtor => {
            if !is_construct {
                rt.throw_type_error("Constructor Map requires 'new'");
                return Err(JsThrow);
            }
            let mut obj = JsObject::new_ordinary(Some(rt.intrinsics.map_proto));
            obj.kind = ObjectKind::Map(Box::default());
            let r = rt.heap.alloc_object(obj);
            let map_val = JsValue::from_object(r);
            rt.root_push(map_val)?;
            let init = arg(0);
            if !init.is_nullish() {
                let set_sym = crate::intern::SYM_SET;
                let adder = rt.get_property_sym(map_val, set_sym)?;
                if !rt.is_callable(adder) {
                    rt.throw_type_error("Map.prototype.set is not callable");
                    return Err(JsThrow);
                }
                rt.root_push(adder)?;
                let (iter, next_fn) = rt.get_iterator(init)?;
                rt.root_push_all(&[iter, next_fn])?;
                let mut count = 0usize;
                loop {
                    let step = rt.iterator_step(iter, next_fn)?;
                    let Some(pair) = step else {
                        break;
                    };
                    if count >= MAX_ITER_ELEMS {
                        rt.throw_range_error("Map maximum size exceeded");
                        let _ = rt.iterator_close(iter, true);
                        return Err(JsThrow);
                    }
                    count += 1;
                    if !pair.is_object() {
                        rt.throw_type_error("Iterator value is not an entry object");
                        let _ = rt.iterator_close(iter, true);
                        return Err(JsThrow);
                    }
                    let res = rt.with_shadow_scope(|rt| -> JsResult<()> {
                        rt.root_push(pair)?;
                        let k = rt.get_property_val(pair, JsValue::from_number(0.0))?;
                        rt.root_push(k)?;
                        let v = rt.get_property_val(pair, JsValue::from_number(1.0))?;
                        rt.call_value(adder, map_val, &[k, v])?;
                        Ok(())
                    });
                    if res.is_err() {
                        let _ = rt.iterator_close(iter, true);
                        return Err(JsThrow);
                    }
                }
            }
            Ok(map_val)
        }
        CollectionFn::MapProtoGet => {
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
        CollectionFn::MapProtoSet => {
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
        CollectionFn::MapProtoHas => {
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
        CollectionFn::MapProtoDelete => {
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
        CollectionFn::MapProtoClear => {
            if let Some(r) = this_arg.as_object_ref()
                && let ObjectKind::Map(m) = &mut rt.heap.get_object_mut_unbarriered(r).kind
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
        CollectionFn::MapProtoForEach => {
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
        CollectionFn::MapProtoKeys => create_map_iterator(rt, this_arg, IterKind::MapKeys),
        CollectionFn::MapProtoValues => create_map_iterator(rt, this_arg, IterKind::MapValues),
        CollectionFn::MapProtoEntries => create_map_iterator(rt, this_arg, IterKind::MapEntries),
        CollectionFn::MapGroupBy => map_group_by(rt, arg(0), arg(1)),
        CollectionFn::SetCtor => {
            if !is_construct {
                rt.throw_type_error("Constructor Set requires 'new'");
                return Err(JsThrow);
            }
            let mut obj = JsObject::new_ordinary(Some(rt.intrinsics.set_proto));
            obj.kind = ObjectKind::Set(Box::default());
            let r = rt.heap.alloc_object(obj);
            let set_val = JsValue::from_object(r);
            rt.root_push(set_val)?;
            let init = arg(0);
            if !init.is_nullish() {
                let add_sym = rt.interner.intern("add");
                let adder = rt.get_property_sym(set_val, add_sym)?;
                if !rt.is_callable(adder) {
                    rt.throw_type_error("Set.prototype.add is not callable");
                    return Err(JsThrow);
                }
                rt.root_push(adder)?;
                let (iter, next_fn) = rt.get_iterator(init)?;
                rt.root_push_all(&[iter, next_fn])?;
                let mut count = 0usize;
                loop {
                    let step = rt.iterator_step(iter, next_fn)?;
                    let Some(item) = step else {
                        break;
                    };
                    if count >= MAX_ITER_ELEMS {
                        rt.throw_range_error("Set maximum size exceeded");
                        let _ = rt.iterator_close(iter, true);
                        return Err(JsThrow);
                    }
                    count += 1;
                    if rt.call_value(adder, set_val, &[item]).is_err() {
                        let _ = rt.iterator_close(iter, true);
                        return Err(JsThrow);
                    }
                }
            }
            Ok(set_val)
        }
        CollectionFn::SetProtoAdd => {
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
        CollectionFn::SetProtoHas => {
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
        CollectionFn::SetProtoDelete => {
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
        CollectionFn::SetProtoClear => {
            if let Some(r) = this_arg.as_object_ref()
                && let ObjectKind::Set(s) = &mut rt.heap.get_object_mut_unbarriered(r).kind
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
        CollectionFn::SetProtoForEach => {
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
        CollectionFn::SetProtoValues => create_set_iterator(rt, this_arg, IterKind::SetValues),
        CollectionFn::SetProtoEntries => create_set_iterator(rt, this_arg, IterKind::SetEntries),
        CollectionFn::SetProtoUnion => set_proto_union(rt, this_arg, arg(0)),
        CollectionFn::SetProtoIntersection => set_proto_intersection(rt, this_arg, arg(0)),
        CollectionFn::SetProtoDifference => set_proto_difference(rt, this_arg, arg(0)),
        CollectionFn::SetProtoSymmetricDifference => {
            set_proto_symmetric_difference(rt, this_arg, arg(0))
        }
        CollectionFn::SetProtoIsSubsetOf => set_proto_is_subset_of(rt, this_arg, arg(0)),
        CollectionFn::SetProtoIsSupersetOf => set_proto_is_superset_of(rt, this_arg, arg(0)),
        CollectionFn::SetProtoIsDisjointFrom => set_proto_is_disjoint_from(rt, this_arg, arg(0)),
        CollectionFn::MapIterProtoNext => map_iterator_next(rt, this_arg),
        CollectionFn::SetIterProtoNext => set_iterator_next(rt, this_arg),
        CollectionFn::MapProtoGetSize => {
            if let Some(r) = this_arg.as_object_ref()
                && let ObjectKind::Map(m) = &rt.heap.get_object(r).kind
            {
                return Ok(JsValue::from_number(m.live_len as f64));
            }
            rt.throw_type_error("Method get Map.prototype.size called on incompatible receiver");
            Err(JsThrow)
        }
        CollectionFn::SetProtoGetSize => {
            if let Some(r) = this_arg.as_object_ref()
                && let ObjectKind::Set(s) = &rt.heap.get_object(r).kind
            {
                return Ok(JsValue::from_number(s.live_len as f64));
            }
            rt.throw_type_error("Method get Set.prototype.size called on incompatible receiver");
            Err(JsThrow)
        }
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
    if let ObjectKind::Map(m) = &mut rt.heap.get_object_mut_unbarriered(r).kind {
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
    if let ObjectKind::Map(m) = &mut rt.heap.get_object_mut_unbarriered(r).kind {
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
    let is_old = rt.heap.is_object_old(r);
    if let ObjectKind::Map(m) = &mut rt.heap.get_object_mut_unbarriered(r).kind {
        match probe {
            Ok(entry_idx) => {
                if let Some((_, v)) = &mut m.entries[entry_idx] {
                    *v = val;
                }
                if is_old {
                    rt.heap.remember_value(val);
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
                if is_old {
                    rt.heap.remember_value(key);
                    rt.heap.remember_value(val);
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
    if let ObjectKind::Set(s) = &mut rt.heap.get_object_mut_unbarriered(r).kind {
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
    if let ObjectKind::Set(s) = &mut rt.heap.get_object_mut_unbarriered(r).kind {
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
    if let Err((first_tombstone, empty_slot)) = probe {
        let is_old = rt.heap.is_object_old(r);
        if let ObjectKind::Set(s) = &mut rt.heap.get_object_mut_unbarriered(r).kind {
            let entry_idx = s.entries.len() as u32;
            s.entries.push(Some(val));
            s.live_len += 1;
            if let Some(ts) = first_tombstone {
                s.buckets[ts] = entry_idx;
            } else {
                s.buckets[empty_slot] = entry_idx;
                s.bucket_used += 1;
            }
            if is_old {
                rt.heap.remember_value(val);
            }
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
            rt.root_push_all(&[k, v])?;
            let pair = rt.alloc_array(vec![k, v]);
            rt.alloc_iter_result(pair, false)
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
            rt.root_push(v)?;
            let pair = rt.alloc_array(vec![v, v]);
            rt.alloc_iter_result(pair, false)
        }
        _ => unreachable!(),
    }
}

/// ES2024 `Map.groupBy(items, callbackfn)`.
fn map_group_by(rt: &mut Runtime, items: JsValue, callbackfn: JsValue) -> JsResult<JsValue> {
    if items.is_nullish() {
        rt.throw_type_error("Map.groupBy called on null or undefined");
        return Err(JsThrow);
    }
    if !rt.is_callable(callbackfn) {
        rt.throw_type_error("Map.groupBy callback is not a function");
        return Err(JsThrow);
    }
    rt.root_push_all(&[items, callbackfn])?;
    let (iter, next_fn) = rt.get_iterator(items)?;
    rt.root_push_all(&[iter, next_fn])?;
    let mut map_obj = JsObject::new_ordinary(Some(rt.intrinsics.map_proto));
    map_obj.kind = ObjectKind::Map(Box::default());
    let map_ref = rt.heap.alloc_object(map_obj);
    let map_val = JsValue::from_object(map_ref);
    rt.root_push(map_val)?;
    let mut k = 0usize;
    while let Some(val) = rt.iterator_step(iter, next_fn)? {
        if k >= MAX_ITER_ELEMS {
            let _ = rt.iterator_close(iter, true);
            rt.throw_range_error("Map.groupBy iterable limit exceeded");
            return Err(JsThrow);
        }
        let step_sp = rt.shadow.sp();
        if rt.root_push(val).is_err() {
            let _ = rt.iterator_close(iter, true);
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
        if rt.root_push(key).is_err() {
            let _ = rt.iterator_close(iter, true);
            rt.shadow.pop_to(step_sp);
            return Err(JsThrow);
        }
        let bucket_ref = if let Some(b) = map_get(rt, map_ref, key).and_then(|v| v.as_object_ref())
        {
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
}

// ---------------------------------------------------------------------------
// ES2025 Set.prototype set-algebra methods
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
    rt.root_push(has)?;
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
    rt.root_push(iter)?;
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

fn set_proto_union(rt: &mut Runtime, this_arg: JsValue, other: JsValue) -> JsResult<JsValue> {
    let this_ref = require_set_receiver(rt, this_arg, "union")?;
    let rec = get_set_record(rt, other)?;
    rt.root_push_all(&[this_arg, rec.set_obj, rec.has, rec.keys])?;
    let (iter, next_fn) = get_keys_iterator(rt, &rec)?;
    rt.root_push_all(&[iter, next_fn])?;
    let result_ref = clone_set(rt, this_ref);
    let result_val = JsValue::from_object(result_ref);
    rt.root_push(result_val)?;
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
}

fn set_proto_intersection(
    rt: &mut Runtime,
    this_arg: JsValue,
    other: JsValue,
) -> JsResult<JsValue> {
    let this_ref = require_set_receiver(rt, this_arg, "intersection")?;
    let rec = get_set_record(rt, other)?;
    rt.root_push_all(&[this_arg, rec.set_obj, rec.has, rec.keys])?;
    let result_ref = alloc_empty_set(rt);
    let result_val = JsValue::from_object(result_ref);
    rt.root_push(result_val)?;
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
        rt.root_push_all(&[iter, next_fn])?;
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
}

fn set_proto_difference(rt: &mut Runtime, this_arg: JsValue, other: JsValue) -> JsResult<JsValue> {
    let this_ref = require_set_receiver(rt, this_arg, "difference")?;
    let rec = get_set_record(rt, other)?;
    rt.root_push_all(&[this_arg, rec.set_obj, rec.has, rec.keys])?;
    let result_ref = clone_set(rt, this_ref);
    let result_val = JsValue::from_object(result_ref);
    rt.root_push(result_val)?;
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
        rt.root_push_all(&[iter, next_fn])?;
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
}

fn set_proto_symmetric_difference(
    rt: &mut Runtime,
    this_arg: JsValue,
    other: JsValue,
) -> JsResult<JsValue> {
    let this_ref = require_set_receiver(rt, this_arg, "symmetricDifference")?;
    let rec = get_set_record(rt, other)?;
    rt.root_push_all(&[this_arg, rec.set_obj, rec.has, rec.keys])?;
    let (iter, next_fn) = get_keys_iterator(rt, &rec)?;
    rt.root_push_all(&[iter, next_fn])?;
    let result_ref = clone_set(rt, this_ref);
    let result_val = JsValue::from_object(result_ref);
    rt.root_push(result_val)?;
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
}

fn set_proto_is_subset_of(
    rt: &mut Runtime,
    this_arg: JsValue,
    other: JsValue,
) -> JsResult<JsValue> {
    let this_ref = require_set_receiver(rt, this_arg, "isSubsetOf")?;
    let rec = get_set_record(rt, other)?;
    if (set_live_len(rt, this_ref) as f64) > rec.size {
        return Ok(JsValue::FALSE);
    }
    rt.root_push_all(&[this_arg, rec.set_obj, rec.has])?;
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
    res
}

fn set_proto_is_superset_of(
    rt: &mut Runtime,
    this_arg: JsValue,
    other: JsValue,
) -> JsResult<JsValue> {
    let this_ref = require_set_receiver(rt, this_arg, "isSupersetOf")?;
    let rec = get_set_record(rt, other)?;
    if (set_live_len(rt, this_ref) as f64) < rec.size {
        return Ok(JsValue::FALSE);
    }
    rt.root_push_all(&[this_arg, rec.set_obj, rec.keys])?;
    let (iter, next_fn) = get_keys_iterator(rt, &rec)?;
    rt.root_push_all(&[iter, next_fn])?;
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
}

fn set_proto_is_disjoint_from(
    rt: &mut Runtime,
    this_arg: JsValue,
    other: JsValue,
) -> JsResult<JsValue> {
    let this_ref = require_set_receiver(rt, this_arg, "isDisjointFrom")?;
    let rec = get_set_record(rt, other)?;
    rt.root_push_all(&[this_arg, rec.set_obj, rec.has, rec.keys])?;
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
        rt.root_push_all(&[iter, next_fn])?;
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
}
