//! ECMAScript ES6 `Proxy` exotic objects (ECMA-262 10.5 & 28.2) and `Reflect`
//! namespace object (ECMA-262 28.1).
//!
//! Implements all 13 ECMA-262 Meta-Object Protocol (MOP) internal methods,
//! Proxy trap dispatch with full invariant enforcement, revocable proxies
//! (`Proxy.revocable`), callable/constructable proxies, and all 13 `Reflect.*`
//! static operations.

use std::collections::HashSet;

use crate::builtins::{
    alloc_rooted_empty_array, define_data, define_method, define_to_string_tag, push_array_elem,
};
use crate::gc::{JsFunction, JsObject, NativeFn, ObjectKind, PropertyAttrs, ProxyData};
use crate::intern::{
    SYM_CONFIGURABLE, SYM_ENUMERABLE, SYM_GET, SYM_LENGTH, SYM_SET, SYM_VALUE, SYM_WRITABLE,
};
use crate::runtime::Runtime;
use crate::value::{GcRef, JsResult, JsThrow, JsValue, SymId, to_integer_or_infinity};

/// Installs global `Proxy` (with `Proxy.revocable`) and `Reflect` onto `global`.
pub fn install_proxy_and_reflect(rt: &mut Runtime, global: GcRef) {
    let obj_proto = rt.intrinsics.object_proto;

    // `Proxy` constructor (no `.prototype` property per ECMA-262 28.2.2)
    let proxy_ctor = rt.alloc_native_fn("Proxy", NativeFn::ProxyCtor, 2, true);
    define_method(rt, proxy_ctor, "revocable", NativeFn::ProxyRevocable, 2);
    define_data(
        rt,
        global,
        "Proxy",
        JsValue::from_object(proxy_ctor),
        PropertyAttrs::METHOD_DEFAULT,
    );

    // `Reflect` namespace object
    let reflect = rt.alloc_object_with_proto(Some(obj_proto));
    for (name, func, arity) in [
        ("apply", NativeFn::ReflectApply, 3),
        ("construct", NativeFn::ReflectConstruct, 2),
        ("defineProperty", NativeFn::ReflectDefineProperty, 3),
        ("deleteProperty", NativeFn::ReflectDeleteProperty, 2),
        ("get", NativeFn::ReflectGet, 2),
        (
            "getOwnPropertyDescriptor",
            NativeFn::ReflectGetOwnPropertyDescriptor,
            2,
        ),
        ("getPrototypeOf", NativeFn::ReflectGetPrototypeOf, 1),
        ("has", NativeFn::ReflectHas, 2),
        ("isExtensible", NativeFn::ReflectIsExtensible, 1),
        ("ownKeys", NativeFn::ReflectOwnKeys, 1),
        ("preventExtensions", NativeFn::ReflectPreventExtensions, 1),
        ("set", NativeFn::ReflectSet, 3),
        ("setPrototypeOf", NativeFn::ReflectSetPrototypeOf, 2),
    ] {
        define_method(rt, reflect, name, func, arity);
    }
    define_to_string_tag(rt, reflect, "Reflect");
    define_data(
        rt,
        global,
        "Reflect",
        JsValue::from_object(reflect),
        PropertyAttrs::METHOD_DEFAULT,
    );
}

#[inline]
fn root_push(rt: &mut Runtime, v: JsValue) -> JsResult<()> {
    if rt.shadow.push(v).is_none() {
        rt.throw_range_error("Maximum call stack size exceeded");
        return Err(JsThrow);
    }
    Ok(())
}

/// Extracts `(target, handler)` from a Proxy object, or throws `TypeError` if revoked.
fn proxy_target_handler(rt: &mut Runtime, proxy_ref: GcRef) -> JsResult<(GcRef, GcRef)> {
    match &rt.heap.get_object(proxy_ref).kind {
        ObjectKind::Proxy(p) => match (p.target, p.handler) {
            (Some(t), Some(h)) => Ok((t, h)),
            _ => {
                rt.throw_type_error("Cannot perform operation on a proxy that has been revoked");
                Err(JsThrow)
            }
        },
        _ => {
            rt.throw_type_error("Expected Proxy object");
            Err(JsThrow)
        }
    }
}

/// Looks up trap `trap_name` on `handler` per ECMA-262 `GetMethod(handler, trapName)`.
fn get_trap(rt: &mut Runtime, handler: GcRef, trap_name: &str) -> JsResult<Option<JsValue>> {
    let sym = rt.interner.intern(trap_name);
    rt.get_method(JsValue::from_object(handler), sym)
}

/// Converts a `SymId` into a `JsValue` property key (String or Symbol).
pub fn sym_to_js_key(rt: &mut Runtime, key: SymId) -> JsValue {
    if let Some(sym_id) = key.as_js_symbol() {
        JsValue::from_symbol(sym_id)
    } else {
        let s = rt.interner.get_js_string(key);
        rt.alloc_string(s)
    }
}

/// ECMA-262 10.5.14 `ProxyCreate(target, handler)`.
fn proxy_create(rt: &mut Runtime, target_val: JsValue, handler_val: JsValue) -> JsResult<GcRef> {
    let Some(target) = target_val.as_object_ref() else {
        rt.throw_type_error("Cannot create proxy with a non-object as target");
        return Err(JsThrow);
    };
    let Some(handler) = handler_val.as_object_ref() else {
        rt.throw_type_error("Cannot create proxy with a non-object as handler");
        return Err(JsThrow);
    };
    let is_callable = rt.heap.get_object(target).is_callable();
    let is_constructor = rt.is_constructor(target_val);
    let mut obj = JsObject::new_ordinary(None);
    obj.kind = ObjectKind::Proxy(Box::new(ProxyData {
        target: Some(target),
        handler: Some(handler),
        is_callable,
        is_constructor,
    }));
    Ok(rt.heap.alloc_object(obj))
}

/// ECMA-262 7.3.19 `CreateListFromArrayLike(obj)`.
pub fn create_list_from_array_like(rt: &mut Runtime, arg_list: JsValue) -> JsResult<Vec<JsValue>> {
    if !arg_list.is_object() {
        rt.throw_type_error("CreateListFromArrayLike called on non-object");
        return Err(JsThrow);
    }
    let saved = rt.shadow.sp();
    let res = (|| -> JsResult<Vec<JsValue>> {
        root_push(rt, arg_list)?;
        let len_v = rt.get_property_sym(arg_list, SYM_LENGTH)?;
        let len_f = to_integer_or_infinity(rt.to_number(len_v)?);
        let len = if len_f <= 0.0 {
            0u64
        } else if len_f >= 9_007_199_254_740_991.0 {
            9_007_199_254_740_991u64
        } else {
            len_f as u64
        };
        if len > 1_000_000 {
            rt.throw_range_error("Arguments list length exceeded");
            return Err(JsThrow);
        }
        let mut out = Vec::with_capacity(len as usize);
        for i in 0..len {
            let elem = rt.get_property_val(arg_list, JsValue::from_number(i as f64))?;
            root_push(rt, elem)?;
            out.push(elem);
        }
        Ok(out)
    })();
    rt.shadow.pop_to(saved);
    res
}

/// ECMA-262 7.2.2 `IsArray(arg)` supporting Proxies and throwing on revoked Proxies.
pub fn is_array_checked(rt: &mut Runtime, val: JsValue) -> JsResult<bool> {
    let mut cur = match val.as_object_ref() {
        Some(r) => r,
        None => return Ok(false),
    };
    for _ in 0..512 {
        match &rt.heap.get_object(cur).kind {
            ObjectKind::Array(_) => return Ok(true),
            ObjectKind::Proxy(p) => match p.target {
                Some(t) => cur = t,
                None => {
                    rt.throw_type_error(
                        "Cannot perform 'IsArray' on a proxy that has been revoked",
                    );
                    return Err(JsThrow);
                }
            },
            _ => return Ok(false),
        }
    }
    Ok(false)
}

// ---------------------------------------------------------------------------
// Unified ECMA-262 MOP Internal Methods (Ordinary + Proxy dispatch)
// ---------------------------------------------------------------------------

/// `O.[[GetPrototypeOf]]()`
pub fn mop_get_prototype_of(rt: &mut Runtime, obj_ref: GcRef) -> JsResult<Option<GcRef>> {
    if !matches!(rt.heap.get_object(obj_ref).kind, ObjectKind::Proxy(_)) {
        return Ok(rt.heap.get_object(obj_ref).proto);
    }
    let (target, handler) = proxy_target_handler(rt, obj_ref)?;
    let saved = rt.shadow.sp();
    let res = (|| -> JsResult<Option<GcRef>> {
        let target_val = JsValue::from_object(target);
        let handler_val = JsValue::from_object(handler);
        root_push(rt, target_val)?;
        root_push(rt, handler_val)?;
        let Some(trap) = get_trap(rt, handler, "getPrototypeOf")? else {
            return mop_get_prototype_of(rt, target);
        };
        let trap_res = rt.call_value(trap, handler_val, &[target_val])?;
        if !trap_res.is_null() && !trap_res.is_object() {
            rt.throw_type_error("'getPrototypeOf' on proxy: trap returned neither object nor null");
            return Err(JsThrow);
        }
        let handler_proto = trap_res.as_object_ref();
        if mop_is_extensible(rt, target)? {
            return Ok(handler_proto);
        }
        let target_proto = mop_get_prototype_of(rt, target)?;
        if handler_proto != target_proto {
            rt.throw_type_error(
                "'getPrototypeOf' on proxy: proxy target is non-extensible but the trap did not return its actual prototype",
            );
            return Err(JsThrow);
        }
        Ok(handler_proto)
    })();
    rt.shadow.pop_to(saved);
    res
}

/// `O.[[SetPrototypeOf]](V)`
pub fn mop_set_prototype_of(
    rt: &mut Runtime,
    obj_ref: GcRef,
    proto: Option<GcRef>,
) -> JsResult<bool> {
    if !matches!(rt.heap.get_object(obj_ref).kind, ObjectKind::Proxy(_)) {
        if rt.heap.get_object(obj_ref).proto == proto {
            return Ok(true);
        }
        if !rt.heap.get_object(obj_ref).extensible {
            return Ok(false);
        }
        if let Some(p) = proto
            && rt.is_proto_cycle(obj_ref, p)
        {
            return Ok(false);
        }
        rt.heap.get_object_mut(obj_ref).proto = proto;
        return Ok(true);
    }
    let (target, handler) = proxy_target_handler(rt, obj_ref)?;
    let saved = rt.shadow.sp();
    let res = (|| -> JsResult<bool> {
        let target_val = JsValue::from_object(target);
        let handler_val = JsValue::from_object(handler);
        let proto_val = proto.map_or(JsValue::NULL, JsValue::from_object);
        root_push(rt, target_val)?;
        root_push(rt, handler_val)?;
        root_push(rt, proto_val)?;
        let Some(trap) = get_trap(rt, handler, "setPrototypeOf")? else {
            return mop_set_prototype_of(rt, target, proto);
        };
        let trap_res = rt.call_value(trap, handler_val, &[target_val, proto_val])?;
        if !rt.to_boolean(trap_res) {
            return Ok(false);
        }
        if mop_is_extensible(rt, target)? {
            return Ok(true);
        }
        let target_proto = mop_get_prototype_of(rt, target)?;
        if proto != target_proto {
            rt.throw_type_error(
                "'setPrototypeOf' on proxy: trap returned truish for setting a new prototype on the non-extensible proxy target",
            );
            return Err(JsThrow);
        }
        Ok(true)
    })();
    rt.shadow.pop_to(saved);
    res
}

/// `O.[[IsExtensible]]()`
pub fn mop_is_extensible(rt: &mut Runtime, obj_ref: GcRef) -> JsResult<bool> {
    if !matches!(rt.heap.get_object(obj_ref).kind, ObjectKind::Proxy(_)) {
        return Ok(rt.heap.get_object(obj_ref).extensible);
    }
    let (target, handler) = proxy_target_handler(rt, obj_ref)?;
    let saved = rt.shadow.sp();
    let res = (|| -> JsResult<bool> {
        let target_val = JsValue::from_object(target);
        let handler_val = JsValue::from_object(handler);
        root_push(rt, target_val)?;
        root_push(rt, handler_val)?;
        let Some(trap) = get_trap(rt, handler, "isExtensible")? else {
            return mop_is_extensible(rt, target);
        };
        let trap_res = rt.call_value(trap, handler_val, &[target_val])?;
        let bool_res = rt.to_boolean(trap_res);
        let target_res = mop_is_extensible(rt, target)?;
        if bool_res != target_res {
            rt.throw_type_error(
                "'isExtensible' on proxy: trap result does not reflect extensibility of proxy target",
            );
            return Err(JsThrow);
        }
        Ok(bool_res)
    })();
    rt.shadow.pop_to(saved);
    res
}

/// `O.[[PreventExtensions]]()`
pub fn mop_prevent_extensions(rt: &mut Runtime, obj_ref: GcRef) -> JsResult<bool> {
    if !matches!(rt.heap.get_object(obj_ref).kind, ObjectKind::Proxy(_)) {
        rt.heap.get_object_mut(obj_ref).extensible = false;
        return Ok(true);
    }
    let (target, handler) = proxy_target_handler(rt, obj_ref)?;
    let saved = rt.shadow.sp();
    let res = (|| -> JsResult<bool> {
        let target_val = JsValue::from_object(target);
        let handler_val = JsValue::from_object(handler);
        root_push(rt, target_val)?;
        root_push(rt, handler_val)?;
        let Some(trap) = get_trap(rt, handler, "preventExtensions")? else {
            return mop_prevent_extensions(rt, target);
        };
        let trap_res = rt.call_value(trap, handler_val, &[target_val])?;
        let bool_res = rt.to_boolean(trap_res);
        if bool_res && mop_is_extensible(rt, target)? {
            rt.throw_type_error(
                "'preventExtensions' on proxy: trap returned truish but the proxy target is extensible",
            );
            return Err(JsThrow);
        }
        Ok(bool_res)
    })();
    rt.shadow.pop_to(saved);
    res
}

/// Descriptor snapshot used for Proxy invariant checks.
#[derive(Clone, Copy)]
struct DescInfo {
    is_accessor: bool,
    value: JsValue,
    getter: JsValue,
    setter: JsValue,
    writable: bool,
    enumerable: bool,
    configurable: bool,
}

fn read_desc_info(rt: &mut Runtime, desc_val: JsValue) -> JsResult<Option<DescInfo>> {
    if desc_val.is_undefined() {
        return Ok(None);
    }
    let Some(desc_ref) = desc_val.as_object_ref() else {
        rt.throw_type_error("Property description must be an object");
        return Err(JsThrow);
    };
    let saved = rt.shadow.sp();
    let res = (|| -> JsResult<Option<DescInfo>> {
        root_push(rt, desc_val)?;
        let has_get = mop_has_property(rt, desc_ref, SYM_GET)?;
        let has_set = mop_has_property(rt, desc_ref, SYM_SET)?;
        let has_val = mop_has_property(rt, desc_ref, SYM_VALUE)?;
        let has_w = mop_has_property(rt, desc_ref, SYM_WRITABLE)?;
        if (has_get || has_set) && (has_val || has_w) {
            rt.throw_type_error(
                "Invalid property descriptor. Cannot both specify accessors and a value or writable attribute",
            );
            return Err(JsThrow);
        }
        let enumerable = if mop_has_property(rt, desc_ref, SYM_ENUMERABLE)? {
            let v = rt.get_property_sym(desc_val, SYM_ENUMERABLE)?;
            rt.to_boolean(v)
        } else {
            false
        };
        let configurable = if mop_has_property(rt, desc_ref, SYM_CONFIGURABLE)? {
            let v = rt.get_property_sym(desc_val, SYM_CONFIGURABLE)?;
            rt.to_boolean(v)
        } else {
            false
        };
        let writable = if has_w {
            let v = rt.get_property_sym(desc_val, SYM_WRITABLE)?;
            rt.to_boolean(v)
        } else {
            false
        };
        let value = if has_val {
            rt.get_property_sym(desc_val, SYM_VALUE)?
        } else {
            JsValue::UNDEFINED
        };
        let getter = if has_get {
            let g = rt.get_property_sym(desc_val, SYM_GET)?;
            if !g.is_undefined() && !rt.is_callable(g) {
                rt.throw_type_error("Getter must be a function");
                return Err(JsThrow);
            }
            g
        } else {
            JsValue::UNDEFINED
        };
        let setter = if has_set {
            let s = rt.get_property_sym(desc_val, SYM_SET)?;
            if !s.is_undefined() && !rt.is_callable(s) {
                rt.throw_type_error("Setter must be a function");
                return Err(JsThrow);
            }
            s
        } else {
            JsValue::UNDEFINED
        };
        Ok(Some(DescInfo {
            is_accessor: has_get || has_set,
            value,
            getter,
            setter,
            writable,
            enumerable,
            configurable,
        }))
    })();
    rt.shadow.pop_to(saved);
    res
}

fn build_complete_desc_object(rt: &mut Runtime, info: DescInfo) -> JsResult<JsValue> {
    let saved = rt.shadow.sp();
    root_push(rt, info.value)?;
    root_push(rt, info.getter)?;
    root_push(rt, info.setter)?;
    let d = rt.alloc_ordinary_object();
    let dr = d.as_object_ref().unwrap();
    if info.is_accessor {
        rt.define_own_data_property(dr, SYM_GET, info.getter, PropertyAttrs::DATA_DEFAULT);
        rt.define_own_data_property(dr, SYM_SET, info.setter, PropertyAttrs::DATA_DEFAULT);
    } else {
        rt.define_own_data_property(dr, SYM_VALUE, info.value, PropertyAttrs::DATA_DEFAULT);
        rt.define_own_data_property(
            dr,
            SYM_WRITABLE,
            JsValue::from_bool(info.writable),
            PropertyAttrs::DATA_DEFAULT,
        );
    }
    rt.define_own_data_property(
        dr,
        SYM_ENUMERABLE,
        JsValue::from_bool(info.enumerable),
        PropertyAttrs::DATA_DEFAULT,
    );
    rt.define_own_data_property(
        dr,
        SYM_CONFIGURABLE,
        JsValue::from_bool(info.configurable),
        PropertyAttrs::DATA_DEFAULT,
    );
    rt.shadow.pop_to(saved);
    Ok(d)
}

/// `O.[[GetOwnProperty]](P)` returning a descriptor object or `undefined`.
pub fn mop_get_own_property_descriptor(
    rt: &mut Runtime,
    obj_ref: GcRef,
    key: SymId,
) -> JsResult<JsValue> {
    if !matches!(rt.heap.get_object(obj_ref).kind, ObjectKind::Proxy(_)) {
        if let ObjectKind::HostObject(data) = rt.heap.get_object(obj_ref).kind
            && let Some(desc) = rt.host_own_property_descriptor(obj_ref, data, key)?
        {
            return Ok(desc);
        }
        return Ok(rt.get_own_property_descriptor(obj_ref, key));
    }
    let (target, handler) = proxy_target_handler(rt, obj_ref)?;
    let saved = rt.shadow.sp();
    let res = (|| -> JsResult<JsValue> {
        let target_val = JsValue::from_object(target);
        let handler_val = JsValue::from_object(handler);
        root_push(rt, target_val)?;
        root_push(rt, handler_val)?;
        let Some(trap) = get_trap(rt, handler, "getOwnPropertyDescriptor")? else {
            return mop_get_own_property_descriptor(rt, target, key);
        };
        let key_val = sym_to_js_key(rt, key);
        root_push(rt, key_val)?;
        let trap_res = rt.call_value(trap, handler_val, &[target_val, key_val])?;
        if !trap_res.is_undefined() && !trap_res.is_object() {
            rt.throw_type_error(
                "'getOwnPropertyDescriptor' on proxy: trap returned neither object nor undefined",
            );
            return Err(JsThrow);
        }
        root_push(rt, trap_res)?;
        let target_desc_val = mop_get_own_property_descriptor(rt, target, key)?;
        root_push(rt, target_desc_val)?;
        let target_info = read_desc_info(rt, target_desc_val)?;

        if trap_res.is_undefined() {
            if let Some(ti) = target_info {
                if !ti.configurable {
                    rt.throw_type_error(
                        "'getOwnPropertyDescriptor' on proxy: trap returned undefined for property which is non-configurable in the proxy target",
                    );
                    return Err(JsThrow);
                }
                if !mop_is_extensible(rt, target)? {
                    rt.throw_type_error(
                        "'getOwnPropertyDescriptor' on proxy: trap returned undefined for property which exists in the non-extensible proxy target",
                    );
                    return Err(JsThrow);
                }
            }
            return Ok(JsValue::UNDEFINED);
        }

        let extensible_target = mop_is_extensible(rt, target)?;
        let Some(res_info) = read_desc_info(rt, trap_res)? else {
            return Ok(JsValue::UNDEFINED);
        };
        // Validate compatibility with target descriptor.
        if let Some(ti) = target_info {
            if !ti.configurable {
                if res_info.configurable || res_info.enumerable != ti.enumerable {
                    rt.throw_type_error(
                        "'getOwnPropertyDescriptor' on proxy: trap reported incompatible descriptor",
                    );
                    return Err(JsThrow);
                }
                if res_info.is_accessor != ti.is_accessor {
                    rt.throw_type_error(
                        "'getOwnPropertyDescriptor' on proxy: trap reported incompatible descriptor",
                    );
                    return Err(JsThrow);
                }
                if ti.is_accessor {
                    if !rt.same_value(res_info.getter, ti.getter)
                        || !rt.same_value(res_info.setter, ti.setter)
                    {
                        rt.throw_type_error(
                            "'getOwnPropertyDescriptor' on proxy: trap reported incompatible accessor",
                        );
                        return Err(JsThrow);
                    }
                } else if !ti.writable
                    && (res_info.writable || !rt.same_value(res_info.value, ti.value))
                {
                    rt.throw_type_error(
                        "'getOwnPropertyDescriptor' on proxy: trap reported incompatible non-writable value",
                    );
                    return Err(JsThrow);
                }
            }
            if !res_info.configurable && ti.configurable {
                rt.throw_type_error(
                    "'getOwnPropertyDescriptor' on proxy: trap reported non-configurability for property which is configurable in the proxy target",
                );
                return Err(JsThrow);
            }
            if !res_info.configurable && !res_info.is_accessor && !res_info.writable && ti.writable
            {
                rt.throw_type_error(
                    "'getOwnPropertyDescriptor' on proxy: trap reported non-writable for writable target property",
                );
                return Err(JsThrow);
            }
        } else {
            if !extensible_target {
                rt.throw_type_error(
                    "'getOwnPropertyDescriptor' on proxy: trap returned descriptor for property that does not exist on non-extensible target",
                );
                return Err(JsThrow);
            }
            if !res_info.configurable {
                rt.throw_type_error(
                    "'getOwnPropertyDescriptor' on proxy: trap reported non-configurability for non-existent property",
                );
                return Err(JsThrow);
            }
        }

        build_complete_desc_object(rt, res_info)
    })();
    rt.shadow.pop_to(saved);
    res
}

/// `O.[[DefineOwnProperty]](P, Desc)` returning `bool` (false on rejection without throwing,
/// throwing only on invalid descriptor or Proxy invariant violation).
pub fn mop_define_own_property(
    rt: &mut Runtime,
    obj_ref: GcRef,
    key: SymId,
    desc: JsValue,
) -> JsResult<bool> {
    if !matches!(rt.heap.get_object(obj_ref).kind, ObjectKind::Proxy(_)) {
        return rt.ordinary_define_own_property(obj_ref, key, desc);
    }
    let (target, handler) = proxy_target_handler(rt, obj_ref)?;
    let saved = rt.shadow.sp();
    let res = (|| -> JsResult<bool> {
        let target_val = JsValue::from_object(target);
        let handler_val = JsValue::from_object(handler);
        root_push(rt, target_val)?;
        root_push(rt, handler_val)?;
        root_push(rt, desc)?;
        // Validate descriptor upfront per ToPropertyDescriptor.
        let desc_info = read_desc_info(rt, desc)?;
        let Some(trap) = get_trap(rt, handler, "defineProperty")? else {
            return mop_define_own_property(rt, target, key, desc);
        };
        let key_val = sym_to_js_key(rt, key);
        root_push(rt, key_val)?;
        let trap_res = rt.call_value(trap, handler_val, &[target_val, key_val, desc])?;
        if !rt.to_boolean(trap_res) {
            return Ok(false);
        }
        let target_desc_val = mop_get_own_property_descriptor(rt, target, key)?;
        root_push(rt, target_desc_val)?;
        let target_info = read_desc_info(rt, target_desc_val)?;
        let extensible_target = mop_is_extensible(rt, target)?;

        let Some(desc_ref) = desc.as_object_ref() else {
            return Ok(true);
        };
        let setting_config_false = mop_has_property(rt, desc_ref, SYM_CONFIGURABLE)?
            && !desc_info.is_some_and(|d| d.configurable);

        if target_info.is_none() {
            if !extensible_target {
                rt.throw_type_error(
                    "'defineProperty' on proxy: trap returned truish for defining non-existent property on non-extensible target",
                );
                return Err(JsThrow);
            }
            if setting_config_false {
                rt.throw_type_error(
                    "'defineProperty' on proxy: trap returned truish for defining non-configurable property which is non-existent in target",
                );
                return Err(JsThrow);
            }
        } else if let Some(ti) = target_info {
            if setting_config_false && ti.configurable {
                rt.throw_type_error(
                    "'defineProperty' on proxy: trap returned truish for defining non-configurable property which is configurable in target",
                );
                return Err(JsThrow);
            }
            if !ti.configurable
                && let Some(di) = desc_info
            {
                if mop_has_property(rt, desc_ref, SYM_CONFIGURABLE)? && di.configurable {
                    rt.throw_type_error(
                        "'defineProperty' on proxy: trap returned truish for redefining non-configurable property",
                    );
                    return Err(JsThrow);
                }
                if mop_has_property(rt, desc_ref, SYM_ENUMERABLE)? && di.enumerable != ti.enumerable
                {
                    rt.throw_type_error(
                        "'defineProperty' on proxy: trap returned truish for changing enumerability of non-configurable property",
                    );
                    return Err(JsThrow);
                }
                if !ti.is_accessor
                    && !ti.writable
                    && mop_has_property(rt, desc_ref, SYM_VALUE)?
                    && !rt.same_value(di.value, ti.value)
                {
                    rt.throw_type_error(
                        "'defineProperty' on proxy: trap returned truish for changing value of non-writable non-configurable property",
                    );
                    return Err(JsThrow);
                }
            }
        }
        Ok(true)
    })();
    rt.shadow.pop_to(saved);
    res
}

/// `O.[[HasProperty]](P)`
pub fn mop_has_property(rt: &mut Runtime, obj_ref: GcRef, key: SymId) -> JsResult<bool> {
    if !matches!(rt.heap.get_object(obj_ref).kind, ObjectKind::Proxy(_)) {
        if let ObjectKind::HostObject(data) = rt.heap.get_object(obj_ref).kind
            && let Some(has_fn) = rt.host_class_ops(data.class_id).and_then(|c| c.has)
        {
            let saved = rt.shadow.sp();
            root_push(rt, JsValue::from_object(obj_ref))?;
            let res = has_fn(rt, obj_ref, data.payload, key);
            rt.shadow.pop_to(saved);
            match res? {
                crate::ext::HostPropResult::Handled(b) => return Ok(b),
                crate::ext::HostPropResult::NotHandled => {}
            }
        }
        if rt.has_own_property(obj_ref, key) {
            return Ok(true);
        }
        if let Some(proto) = rt.heap.get_object(obj_ref).proto {
            return mop_has_property(rt, proto, key);
        }
        return Ok(false);
    }
    let (target, handler) = proxy_target_handler(rt, obj_ref)?;
    let saved = rt.shadow.sp();
    let res = (|| -> JsResult<bool> {
        let target_val = JsValue::from_object(target);
        let handler_val = JsValue::from_object(handler);
        root_push(rt, target_val)?;
        root_push(rt, handler_val)?;
        let Some(trap) = get_trap(rt, handler, "has")? else {
            return mop_has_property(rt, target, key);
        };
        let key_val = sym_to_js_key(rt, key);
        root_push(rt, key_val)?;
        let trap_res = rt.call_value(trap, handler_val, &[target_val, key_val])?;
        let bool_res = rt.to_boolean(trap_res);
        if !bool_res {
            let td = mop_get_own_property_descriptor(rt, target, key)?;
            if !td.is_undefined() {
                root_push(rt, td)?;
                if let Some(ti) = read_desc_info(rt, td)? {
                    if !ti.configurable {
                        rt.throw_type_error(
                            "'has' on proxy: trap returned falsish for property which exists in the proxy target as non-configurable",
                        );
                        return Err(JsThrow);
                    }
                    if !mop_is_extensible(rt, target)? {
                        rt.throw_type_error(
                            "'has' on proxy: trap returned falsish for property but the proxy target is not extensible",
                        );
                        return Err(JsThrow);
                    }
                }
            }
        }
        Ok(bool_res)
    })();
    rt.shadow.pop_to(saved);
    res
}

/// `Proxy.[[Get]](P, Receiver)` (ECMA-262 10.5.8).
pub fn proxy_get(
    rt: &mut Runtime,
    proxy_ref: GcRef,
    key: SymId,
    receiver: JsValue,
) -> JsResult<JsValue> {
    let (target, handler) = proxy_target_handler(rt, proxy_ref)?;
    let saved = rt.shadow.sp();
    let res = (|| -> JsResult<JsValue> {
        let target_val = JsValue::from_object(target);
        let handler_val = JsValue::from_object(handler);
        root_push(rt, target_val)?;
        root_push(rt, handler_val)?;
        root_push(rt, receiver)?;
        let Some(trap) = get_trap(rt, handler, "get")? else {
            return rt.get_property_sym_with_receiver(target_val, key, receiver);
        };
        let key_val = sym_to_js_key(rt, key);
        root_push(rt, key_val)?;
        let trap_res = rt.call_value(trap, handler_val, &[target_val, key_val, receiver])?;
        root_push(rt, trap_res)?;
        let td = mop_get_own_property_descriptor(rt, target, key)?;
        if !td.is_undefined() {
            root_push(rt, td)?;
            if let Some(ti) = read_desc_info(rt, td)?
                && !ti.configurable
            {
                if !ti.is_accessor && !ti.writable && !rt.same_value(trap_res, ti.value) {
                    rt.throw_type_error(
                        "'get' on proxy: property is a read-only and non-configurable data property on the proxy target but the proxy did not return its actual value",
                    );
                    return Err(JsThrow);
                }
                if ti.is_accessor && ti.getter.is_undefined() && !trap_res.is_undefined() {
                    rt.throw_type_error(
                        "'get' on proxy: property is a non-configurable accessor property with undefined getter on the proxy target",
                    );
                    return Err(JsThrow);
                }
            }
        }
        Ok(trap_res)
    })();
    rt.shadow.pop_to(saved);
    res
}

/// `Proxy.[[Set]](P, V, Receiver)` (ECMA-262 10.5.9).
pub fn proxy_set(
    rt: &mut Runtime,
    proxy_ref: GcRef,
    key: SymId,
    val: JsValue,
    receiver: JsValue,
) -> JsResult<bool> {
    let (target, handler) = proxy_target_handler(rt, proxy_ref)?;
    let saved = rt.shadow.sp();
    let res = (|| -> JsResult<bool> {
        let target_val = JsValue::from_object(target);
        let handler_val = JsValue::from_object(handler);
        root_push(rt, target_val)?;
        root_push(rt, handler_val)?;
        root_push(rt, val)?;
        root_push(rt, receiver)?;
        let Some(trap) = get_trap(rt, handler, "set")? else {
            return rt.set_property_sym_with_receiver(target_val, key, val, receiver, false);
        };
        let key_val = sym_to_js_key(rt, key);
        root_push(rt, key_val)?;
        let trap_res = rt.call_value(trap, handler_val, &[target_val, key_val, val, receiver])?;
        if !rt.to_boolean(trap_res) {
            return Ok(false);
        }
        let td = mop_get_own_property_descriptor(rt, target, key)?;
        if !td.is_undefined() {
            root_push(rt, td)?;
            if let Some(ti) = read_desc_info(rt, td)?
                && !ti.configurable
            {
                if !ti.is_accessor && !ti.writable && !rt.same_value(val, ti.value) {
                    rt.throw_type_error(
                        "'set' on proxy: trap returned truish for property which exists in the proxy target as a non-configurable and non-writable data property with a different value",
                    );
                    return Err(JsThrow);
                }
                if ti.is_accessor && ti.setter.is_undefined() {
                    rt.throw_type_error(
                        "'set' on proxy: trap returned truish for property which exists in the proxy target as a non-configurable accessor property without a setter",
                    );
                    return Err(JsThrow);
                }
            }
        }
        Ok(true)
    })();
    rt.shadow.pop_to(saved);
    res
}

/// `Proxy.[[Delete]](P)` (ECMA-262 10.5.10).
pub fn proxy_delete(rt: &mut Runtime, proxy_ref: GcRef, key: SymId) -> JsResult<bool> {
    let (target, handler) = proxy_target_handler(rt, proxy_ref)?;
    let saved = rt.shadow.sp();
    let res = (|| -> JsResult<bool> {
        let target_val = JsValue::from_object(target);
        let handler_val = JsValue::from_object(handler);
        root_push(rt, target_val)?;
        root_push(rt, handler_val)?;
        let Some(trap) = get_trap(rt, handler, "deleteProperty")? else {
            return rt.delete_property_sym(target_val, key, false);
        };
        let key_val = sym_to_js_key(rt, key);
        root_push(rt, key_val)?;
        let trap_res = rt.call_value(trap, handler_val, &[target_val, key_val])?;
        if !rt.to_boolean(trap_res) {
            return Ok(false);
        }
        let td = mop_get_own_property_descriptor(rt, target, key)?;
        if !td.is_undefined() {
            root_push(rt, td)?;
            if let Some(ti) = read_desc_info(rt, td)? {
                if !ti.configurable {
                    rt.throw_type_error(
                        "'deleteProperty' on proxy: trap returned truish for property which is non-configurable in the proxy target",
                    );
                    return Err(JsThrow);
                }
                if !mop_is_extensible(rt, target)? {
                    rt.throw_type_error(
                        "'deleteProperty' on proxy: trap returned truish for property but the proxy target is non-extensible",
                    );
                    return Err(JsThrow);
                }
            }
        }
        Ok(true)
    })();
    rt.shadow.pop_to(saved);
    res
}

/// `O.[[OwnPropertyKeys]]()` (ECMA-262 10.5.11 + OrdinaryOwnPropertyKeys).
pub fn mop_own_property_keys(rt: &mut Runtime, obj_ref: GcRef) -> JsResult<Vec<SymId>> {
    if !matches!(rt.heap.get_object(obj_ref).kind, ObjectKind::Proxy(_)) {
        return rt.ordinary_own_property_keys(obj_ref);
    }
    let (target, handler) = proxy_target_handler(rt, obj_ref)?;
    let saved = rt.shadow.sp();
    let res = (|| -> JsResult<Vec<SymId>> {
        let target_val = JsValue::from_object(target);
        let handler_val = JsValue::from_object(handler);
        root_push(rt, target_val)?;
        root_push(rt, handler_val)?;
        let Some(trap) = get_trap(rt, handler, "ownKeys")? else {
            return mop_own_property_keys(rt, target);
        };
        let trap_res = rt.call_value(trap, handler_val, &[target_val])?;
        if !trap_res.is_object() {
            rt.throw_type_error("'ownKeys' on proxy: trap returned non-object");
            return Err(JsThrow);
        }
        root_push(rt, trap_res)?;
        let raw_list = create_list_from_array_like(rt, trap_res)?;
        let mut trap_keys = Vec::with_capacity(raw_list.len());
        let mut seen: HashSet<SymId> = HashSet::with_capacity(raw_list.len());
        for item in raw_list {
            let sym = if item.is_string() {
                let s = rt.heap.get_string(item.as_string_ref().unwrap()).clone();
                rt.interner.intern_js_string(&s)
            } else if let Some(sym_id) = item.as_symbol_id() {
                SymId::from_js_symbol(sym_id)
            } else {
                rt.throw_type_error("'ownKeys' on proxy: trap returned non-string/non-symbol key");
                return Err(JsThrow);
            };
            if !seen.insert(sym) {
                rt.throw_type_error("'ownKeys' on proxy: trap returned duplicate entries");
                return Err(JsThrow);
            }
            trap_keys.push(sym);
        }

        let extensible_target = mop_is_extensible(rt, target)?;
        let target_keys = mop_own_property_keys(rt, target)?;
        let mut target_nonconfig = Vec::new();
        let mut target_config = Vec::new();
        for tk in target_keys {
            let td = mop_get_own_property_descriptor(rt, target, tk)?;
            if !td.is_undefined() {
                root_push(rt, td)?;
                if let Some(ti) = read_desc_info(rt, td)? {
                    if !ti.configurable {
                        target_nonconfig.push(tk);
                    } else {
                        target_config.push(tk);
                    }
                }
            }
        }
        if extensible_target && target_nonconfig.is_empty() {
            return Ok(trap_keys);
        }
        let mut unchecked = seen;
        for nk in target_nonconfig {
            if !unchecked.remove(&nk) {
                rt.throw_type_error(
                    "'ownKeys' on proxy: trap result did not include non-configurable property",
                );
                return Err(JsThrow);
            }
        }
        if extensible_target {
            return Ok(trap_keys);
        }
        for ck in target_config {
            if !unchecked.remove(&ck) {
                rt.throw_type_error(
                    "'ownKeys' on proxy: trap result did not include property of non-extensible target",
                );
                return Err(JsThrow);
            }
        }
        if !unchecked.is_empty() {
            rt.throw_type_error(
                "'ownKeys' on proxy: trap returned extra keys but proxy target is non-extensible",
            );
            return Err(JsThrow);
        }
        Ok(trap_keys)
    })();
    rt.shadow.pop_to(saved);
    res
}

/// `Proxy.[[Call]](thisArgument, argumentsList)` (ECMA-262 10.5.12).
pub fn proxy_call(
    rt: &mut Runtime,
    proxy_ref: GcRef,
    this_arg: JsValue,
    args: &[JsValue],
) -> JsResult<JsValue> {
    let (target, handler) = proxy_target_handler(rt, proxy_ref)?;
    let saved = rt.shadow.sp();
    let res = (|| -> JsResult<JsValue> {
        let target_val = JsValue::from_object(target);
        let handler_val = JsValue::from_object(handler);
        root_push(rt, target_val)?;
        root_push(rt, handler_val)?;
        root_push(rt, this_arg)?;
        for &a in args {
            root_push(rt, a)?;
        }
        let Some(trap) = get_trap(rt, handler, "apply")? else {
            return rt.call_value(target_val, this_arg, args);
        };
        let arg_arr = rt.alloc_array(args.to_vec());
        root_push(rt, arg_arr)?;
        rt.call_value(trap, handler_val, &[target_val, this_arg, arg_arr])
    })();
    rt.shadow.pop_to(saved);
    res
}

/// `Proxy.[[Construct]](argumentsList, newTarget)` (ECMA-262 10.5.13).
pub fn proxy_construct(
    rt: &mut Runtime,
    proxy_ref: GcRef,
    args: &[JsValue],
    new_target: JsValue,
) -> JsResult<JsValue> {
    let (target, handler) = proxy_target_handler(rt, proxy_ref)?;
    let saved = rt.shadow.sp();
    let res = (|| -> JsResult<JsValue> {
        let target_val = JsValue::from_object(target);
        let handler_val = JsValue::from_object(handler);
        root_push(rt, target_val)?;
        root_push(rt, handler_val)?;
        root_push(rt, new_target)?;
        for &a in args {
            root_push(rt, a)?;
        }
        let Some(trap) = get_trap(rt, handler, "construct")? else {
            return rt.construct_value_with_new_target(target_val, args, new_target);
        };
        let arg_arr = rt.alloc_array(args.to_vec());
        root_push(rt, arg_arr)?;
        let out = rt.call_value(trap, handler_val, &[target_val, arg_arr, new_target])?;
        if !out.is_object() {
            rt.throw_type_error("'construct' on proxy: trap returned non-object");
            return Err(JsThrow);
        }
        Ok(out)
    })();
    rt.shadow.pop_to(saved);
    res
}

// ---------------------------------------------------------------------------
// Native function dispatcher for `Proxy` and `Reflect`
// ---------------------------------------------------------------------------

pub fn call_proxy_or_reflect(
    rt: &mut Runtime,
    func: NativeFn,
    args: &[JsValue],
    is_construct: bool,
) -> JsResult<JsValue> {
    let arg = |i: usize| args.get(i).copied().unwrap_or(JsValue::UNDEFINED);
    match func {
        NativeFn::ProxyCtor => {
            if !is_construct {
                rt.throw_type_error("Constructor Proxy requires 'new'");
                return Err(JsThrow);
            }
            let p = proxy_create(rt, arg(0), arg(1))?;
            Ok(JsValue::from_object(p))
        }
        NativeFn::ProxyRevocable => {
            let p = proxy_create(rt, arg(0), arg(1))?;
            let p_val = JsValue::from_object(p);
            let saved = rt.shadow.sp();
            let res = (|| -> JsResult<JsValue> {
                root_push(rt, p_val)?;
                let revoke_fn = rt.heap.alloc_object(JsObject::new_function(
                    Some(rt.intrinsics.function_proto),
                    JsFunction::ProxyRevoke { proxy: p },
                ));
                rt.define_own_data_property(
                    revoke_fn,
                    SYM_LENGTH,
                    JsValue::from_i32(0),
                    PropertyAttrs::new(false, false, true),
                );
                let revoke_val = JsValue::from_object(revoke_fn);
                root_push(rt, revoke_val)?;
                let out = rt.alloc_ordinary_object();
                let out_ref = out.as_object_ref().unwrap();
                let sym_proxy = rt.interner.intern("proxy");
                let sym_revoke = rt.interner.intern("revoke");
                rt.define_own_data_property(out_ref, sym_proxy, p_val, PropertyAttrs::DATA_DEFAULT);
                rt.define_own_data_property(
                    out_ref,
                    sym_revoke,
                    revoke_val,
                    PropertyAttrs::DATA_DEFAULT,
                );
                Ok(out)
            })();
            rt.shadow.pop_to(saved);
            res
        }

        // ---- Reflect.* ----
        NativeFn::ReflectApply => {
            let target = arg(0);
            if !rt.is_callable(target) {
                rt.throw_type_error("Reflect.apply called on non-callable target");
                return Err(JsThrow);
            }
            let arg_list = create_list_from_array_like(rt, arg(2))?;
            rt.call_value(target, arg(1), &arg_list)
        }
        NativeFn::ReflectConstruct => {
            let target = arg(0);
            if !rt.is_constructor(target) {
                rt.throw_type_error("Reflect.construct target is not a constructor");
                return Err(JsThrow);
            }
            let new_target = if args.len() >= 3 { arg(2) } else { target };
            if !rt.is_constructor(new_target) {
                rt.throw_type_error("Reflect.construct newTarget is not a constructor");
                return Err(JsThrow);
            }
            let arg_list = create_list_from_array_like(rt, arg(1))?;
            rt.construct_value_with_new_target(target, &arg_list, new_target)
        }
        NativeFn::ReflectDefineProperty => {
            let Some(target_ref) = arg(0).as_object_ref() else {
                rt.throw_type_error("Reflect.defineProperty called on non-object");
                return Err(JsThrow);
            };
            let key = rt.to_property_key(arg(1))?;
            let ok = mop_define_own_property(rt, target_ref, key, arg(2))?;
            Ok(JsValue::from_bool(ok))
        }
        NativeFn::ReflectDeleteProperty => {
            if !arg(0).is_object() {
                rt.throw_type_error("Reflect.deleteProperty called on non-object");
                return Err(JsThrow);
            }
            let key = rt.to_property_key(arg(1))?;
            let ok = rt.delete_property_sym(arg(0), key, false)?;
            Ok(JsValue::from_bool(ok))
        }
        NativeFn::ReflectGet => {
            if !arg(0).is_object() {
                rt.throw_type_error("Reflect.get called on non-object");
                return Err(JsThrow);
            }
            let key = rt.to_property_key(arg(1))?;
            let receiver = if args.len() >= 3 { arg(2) } else { arg(0) };
            rt.get_property_sym_with_receiver(arg(0), key, receiver)
        }
        NativeFn::ReflectGetOwnPropertyDescriptor => {
            let Some(target_ref) = arg(0).as_object_ref() else {
                rt.throw_type_error("Reflect.getOwnPropertyDescriptor called on non-object");
                return Err(JsThrow);
            };
            let key = rt.to_property_key(arg(1))?;
            mop_get_own_property_descriptor(rt, target_ref, key)
        }
        NativeFn::ReflectGetPrototypeOf => {
            let Some(target_ref) = arg(0).as_object_ref() else {
                rt.throw_type_error("Reflect.getPrototypeOf called on non-object");
                return Err(JsThrow);
            };
            let proto = mop_get_prototype_of(rt, target_ref)?;
            Ok(proto.map_or(JsValue::NULL, JsValue::from_object))
        }
        NativeFn::ReflectHas => {
            let Some(target_ref) = arg(0).as_object_ref() else {
                rt.throw_type_error("Reflect.has called on non-object");
                return Err(JsThrow);
            };
            let key = rt.to_property_key(arg(1))?;
            let ok = mop_has_property(rt, target_ref, key)?;
            Ok(JsValue::from_bool(ok))
        }
        NativeFn::ReflectIsExtensible => {
            let Some(target_ref) = arg(0).as_object_ref() else {
                rt.throw_type_error("Reflect.isExtensible called on non-object");
                return Err(JsThrow);
            };
            let ok = mop_is_extensible(rt, target_ref)?;
            Ok(JsValue::from_bool(ok))
        }
        NativeFn::ReflectOwnKeys => {
            let Some(target_ref) = arg(0).as_object_ref() else {
                rt.throw_type_error("Reflect.ownKeys called on non-object");
                return Err(JsThrow);
            };
            let keys = mop_own_property_keys(rt, target_ref)?;
            let (saved, out_val, out_ref) = alloc_rooted_empty_array(rt)?;
            for sym in keys {
                let kv = sym_to_js_key(rt, sym);
                push_array_elem(rt, out_ref, kv);
            }
            rt.shadow.pop_to(saved);
            Ok(out_val)
        }
        NativeFn::ReflectPreventExtensions => {
            let Some(target_ref) = arg(0).as_object_ref() else {
                rt.throw_type_error("Reflect.preventExtensions called on non-object");
                return Err(JsThrow);
            };
            let ok = mop_prevent_extensions(rt, target_ref)?;
            Ok(JsValue::from_bool(ok))
        }
        NativeFn::ReflectSet => {
            if !arg(0).is_object() {
                rt.throw_type_error("Reflect.set called on non-object");
                return Err(JsThrow);
            }
            let key = rt.to_property_key(arg(1))?;
            let receiver = if args.len() >= 4 { arg(3) } else { arg(0) };
            let ok = rt.set_property_sym_with_receiver(arg(0), key, arg(2), receiver, false)?;
            Ok(JsValue::from_bool(ok))
        }
        NativeFn::ReflectSetPrototypeOf => {
            let Some(target_ref) = arg(0).as_object_ref() else {
                rt.throw_type_error("Reflect.setPrototypeOf called on non-object");
                return Err(JsThrow);
            };
            let proto = if arg(1).is_null() {
                None
            } else if let Some(p) = arg(1).as_object_ref() {
                Some(p)
            } else {
                rt.throw_type_error("Object prototype may only be an Object or null");
                return Err(JsThrow);
            };
            let ok = mop_set_prototype_of(rt, target_ref, proto)?;
            Ok(JsValue::from_bool(ok))
        }
        _ => unreachable!("unexpected NativeFn in call_proxy_or_reflect"),
    }
}
