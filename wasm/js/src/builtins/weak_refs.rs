//! `WeakMap`, `WeakSet`, `WeakRef`, and `FinalizationRegistry` built-in dispatch.

use crate::gc::{
    FinalizationCell, FinalizationRegistryData, JsObject, ObjectKind, WeakKey, WeakRefFn,
};
use crate::runtime::Runtime;
use crate::value::{GcRef, JsResult, JsThrow, JsValue};

use super::{define_to_string_tag, install_global_ctor, install_method, install_methods};

pub(super) fn install_weak_ref_builtins(rt: &mut Runtime, global: GcRef) {
    let wm_proto = rt.intrinsics.weak_map_proto;
    install_global_ctor(rt, global, WeakRefFn::WeakMapCtor, wm_proto);
    install_methods(
        rt,
        wm_proto,
        &[
            WeakRefFn::WeakMapProtoGet,
            WeakRefFn::WeakMapProtoSet,
            WeakRefFn::WeakMapProtoHas,
            WeakRefFn::WeakMapProtoDelete,
        ],
    );
    define_to_string_tag(rt, wm_proto, "WeakMap");

    let ws_proto = rt.intrinsics.weak_set_proto;
    install_global_ctor(rt, global, WeakRefFn::WeakSetCtor, ws_proto);
    install_methods(
        rt,
        ws_proto,
        &[
            WeakRefFn::WeakSetProtoAdd,
            WeakRefFn::WeakSetProtoHas,
            WeakRefFn::WeakSetProtoDelete,
        ],
    );
    define_to_string_tag(rt, ws_proto, "WeakSet");

    let wr_proto = rt.intrinsics.weak_ref_proto;
    install_global_ctor(rt, global, WeakRefFn::WeakRefCtor, wr_proto);
    install_method(rt, wr_proto, WeakRefFn::WeakRefProtoDeref);
    define_to_string_tag(rt, wr_proto, "WeakRef");

    let fr_proto = rt.intrinsics.finalization_registry_proto;
    install_global_ctor(rt, global, WeakRefFn::FinalizationRegistryCtor, fr_proto);
    install_methods(
        rt,
        fr_proto,
        &[
            WeakRefFn::FinalizationRegistryProtoRegister,
            WeakRefFn::FinalizationRegistryProtoUnregister,
        ],
    );
    define_to_string_tag(rt, fr_proto, "FinalizationRegistry");
}

pub(super) fn call_weak_refs_native(
    rt: &mut Runtime,
    func: WeakRefFn,
    this_arg: JsValue,
    args: &[JsValue],
    is_construct: bool,
) -> JsResult<JsValue> {
    let arg = |i: usize| args.get(i).copied().unwrap_or(JsValue::UNDEFINED);
    match func {
        WeakRefFn::WeakMapCtor => {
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
                rt.root_push_all(&[wm_val, iterable])?;
                let adder_sym = rt.interner.intern("set");
                let adder = rt.get_property_sym(wm_val, adder_sym)?;
                if !rt.is_callable(adder) {
                    rt.throw_type_error("WeakMap.prototype.set is not callable");
                    return Err(JsThrow);
                }
                rt.root_push(adder)?;
                let (iter, next_fn) = rt.get_iterator(iterable)?;
                rt.root_push_all(&[iter, next_fn])?;
                while let Some(item) = rt.iterator_step(iter, next_fn)? {
                    if !item.is_object() {
                        rt.throw_type_error("Iterator value is not an entry object");
                        let _ = rt.iterator_close(iter, true);
                        return Err(JsThrow);
                    }
                    let res = rt.with_shadow_scope(|rt| -> JsResult<()> {
                        rt.root_push(item)?;

                        let k = rt.get_property_val(item, JsValue::from_i32(0))?;
                        rt.root_push(k)?;
                        let v = rt.get_property_val(item, JsValue::from_i32(1))?;
                        rt.call_value(adder, wm_val, &[k, v])?;
                        Ok(())
                    });
                    if res.is_err() {
                        let _ = rt.iterator_close(iter, true);
                        return Err(JsThrow);
                    }
                }
            }
            Ok(wm_val)
        }
        WeakRefFn::WeakMapProtoGet => {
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
        WeakRefFn::WeakMapProtoSet => {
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
        WeakRefFn::WeakMapProtoHas => {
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
        WeakRefFn::WeakMapProtoDelete => {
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
        WeakRefFn::WeakSetCtor => {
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
                rt.root_push_all(&[ws_val, iterable])?;
                let adder_sym = rt.interner.intern("add");
                let adder = rt.get_property_sym(ws_val, adder_sym)?;
                if !rt.is_callable(adder) {
                    rt.throw_type_error("WeakSet.prototype.add is not callable");
                    return Err(JsThrow);
                }
                rt.root_push(adder)?;
                let (iter, next_fn) = rt.get_iterator(iterable)?;
                rt.root_push_all(&[iter, next_fn])?;
                while let Some(item) = rt.iterator_step(iter, next_fn)? {
                    if rt.call_value(adder, ws_val, &[item]).is_err() {
                        let _ = rt.iterator_close(iter, true);
                        return Err(JsThrow);
                    }
                }
            }
            Ok(ws_val)
        }
        WeakRefFn::WeakSetProtoAdd => {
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
        WeakRefFn::WeakSetProtoHas => {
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
        WeakRefFn::WeakSetProtoDelete => {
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
        WeakRefFn::WeakRefCtor => {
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
        WeakRefFn::WeakRefProtoDeref => {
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
        WeakRefFn::FinalizationRegistryCtor => {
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
        WeakRefFn::FinalizationRegistryProtoRegister => {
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
        WeakRefFn::FinalizationRegistryProtoUnregister => {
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
    }
}
