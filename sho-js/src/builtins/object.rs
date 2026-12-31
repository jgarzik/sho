//! `Object`, `Error`, and `JSON` built-in dispatch.

use crate::gc::{JsObject, ObjectFn, ObjectKind, PropertyAttrs};
use crate::intern::{SYM_LENGTH, SYM_MESSAGE, SYM_NAME, SYM_WK_TO_STRING_TAG};
use crate::js_string::JsString;
use crate::json;
use crate::runtime::{MAX_ITER_ELEMS, Runtime};
use crate::value::{GcRef, JsResult, JsThrow, JsValue};

use super::array::{alloc_rooted_empty_array, push_array_elem};
use super::{
    define_data, define_to_string_tag, install_global_ctor, install_method, install_methods,
    link_ctor_proto, to_object_for_array_method,
};

pub(super) fn install_object_builtins(rt: &mut Runtime, global: GcRef) {
    let obj_proto = rt.intrinsics.object_proto;
    let obj_ctor = install_global_ctor(rt, global, ObjectFn::ObjectCtor, obj_proto);
    install_methods(
        rt,
        obj_ctor,
        &[
            ObjectFn::Create,
            ObjectFn::DefineProperty,
            ObjectFn::DefineProperties,
            ObjectFn::GetOwnPropertyDescriptor,
            ObjectFn::GetOwnPropertyNames,
            ObjectFn::GetOwnPropertySymbols,
            ObjectFn::GetPrototypeOf,
            ObjectFn::SetPrototypeOf,
            ObjectFn::Keys,
            ObjectFn::Values,
            ObjectFn::Entries,
            ObjectFn::FromEntries,
            ObjectFn::Assign,
            ObjectFn::Freeze,
            ObjectFn::IsFrozen,
            ObjectFn::Seal,
            ObjectFn::IsSealed,
            ObjectFn::PreventExtensions,
            ObjectFn::IsExtensible,
            ObjectFn::HasOwn,
            ObjectFn::Is,
            ObjectFn::GroupBy,
        ],
    );
    install_methods(
        rt,
        obj_proto,
        &[
            ObjectFn::ProtoHasOwnProperty,
            ObjectFn::ProtoIsPrototypeOf,
            ObjectFn::ProtoPropertyIsEnumerable,
            ObjectFn::ProtoToString,
            ObjectFn::ProtoToLocaleString,
            ObjectFn::ProtoValueOf,
            ObjectFn::ProtoDefineGetter,
            ObjectFn::ProtoDefineSetter,
            ObjectFn::ProtoLookupGetter,
            ObjectFn::ProtoLookupSetter,
        ],
    );
}

pub(super) fn install_json_and_error_builtins(rt: &mut Runtime, global: GcRef) {
    let obj_proto = rt.intrinsics.object_proto;
    let json_obj = rt.alloc_object_with_proto(Some(obj_proto));
    install_methods(
        rt,
        json_obj,
        &[ObjectFn::JsonStringify, ObjectFn::JsonParse],
    );
    define_to_string_tag(rt, json_obj, "JSON");
    define_data(
        rt,
        global,
        "JSON",
        JsValue::from_object(json_obj),
        PropertyAttrs::METHOD_DEFAULT,
    );

    let err_proto = rt.intrinsics.error_proto;
    install_method(rt, err_proto, ObjectFn::ErrorProtoToString);
    let err_ctor = install_global_ctor(rt, global, ObjectFn::ErrorCtor, err_proto);
    install_method(rt, err_ctor, ObjectFn::ErrorIsError);
    let err_name_val = rt.alloc_string("Error".to_owned());
    rt.define_own_data_property(
        err_proto,
        SYM_NAME,
        err_name_val,
        PropertyAttrs::METHOD_DEFAULT,
    );
    let err_empty_val = rt.alloc_string(String::new());
    rt.define_own_data_property(
        err_proto,
        SYM_MESSAGE,
        err_empty_val,
        PropertyAttrs::METHOD_DEFAULT,
    );
    for (func, proto) in [
        (ObjectFn::TypeErrorCtor, rt.intrinsics.type_error_proto),
        (
            ObjectFn::ReferenceErrorCtor,
            rt.intrinsics.reference_error_proto,
        ),
        (ObjectFn::SyntaxErrorCtor, rt.intrinsics.syntax_error_proto),
        (ObjectFn::RangeErrorCtor, rt.intrinsics.range_error_proto),
        (ObjectFn::UriErrorCtor, rt.intrinsics.uri_error_proto),
        (ObjectFn::EvalErrorCtor, rt.intrinsics.eval_error_proto),
        (
            ObjectFn::AggregateErrorCtor,
            rt.intrinsics.aggregate_error_proto,
        ),
    ] {
        let name = func.meta().name;
        let ctor = rt.alloc_native_builtin(func);
        rt.set_object_proto(ctor, Some(err_ctor));
        link_ctor_proto(rt, ctor, proto);
        let name_val = rt.alloc_string(name.to_owned());
        let empty_val = rt.alloc_string(String::new());
        rt.define_own_data_property(proto, SYM_NAME, name_val, PropertyAttrs::METHOD_DEFAULT);
        rt.define_own_data_property(proto, SYM_MESSAGE, empty_val, PropertyAttrs::METHOD_DEFAULT);
        define_data(
            rt,
            global,
            name,
            JsValue::from_object(ctor),
            PropertyAttrs::METHOD_DEFAULT,
        );
    }
}

pub(super) fn call_object_native(
    rt: &mut Runtime,
    func: ObjectFn,
    this_arg: JsValue,
    args: &[JsValue],
    _is_construct: bool,
) -> JsResult<JsValue> {
    let arg = |i: usize| args.get(i).copied().unwrap_or(JsValue::UNDEFINED);
    match func {
        ObjectFn::ObjectCtor => {
            let v = arg(0);
            if v.is_nullish() {
                Ok(rt.alloc_ordinary_object())
            } else if v.is_object() {
                Ok(v)
            } else {
                let proto = if v.is_number() {
                    rt.intrinsics.number_proto
                } else if v.is_string() {
                    rt.intrinsics.string_proto
                } else if v.is_bool() {
                    rt.intrinsics.boolean_proto
                } else if v.is_bigint() {
                    rt.intrinsics.bigint_proto
                } else if v.is_symbol() {
                    rt.intrinsics.symbol_proto
                } else {
                    rt.intrinsics.object_proto
                };
                let mut obj = JsObject::new_ordinary(Some(proto));
                obj.kind = ObjectKind::BoxedPrimitive(v);
                Ok(JsValue::from_object(rt.heap.alloc_object(obj)))
            }
        }
        ObjectFn::Create => {
            let proto_arg = arg(0);
            let proto = if proto_arg.is_null() {
                None
            } else if let Some(r) = proto_arg.as_object_ref() {
                Some(r)
            } else {
                rt.throw_type_error("Object prototype may only be an Object or null");
                return Err(JsThrow);
            };
            let mut rt = rt.shadow_scope();
            let obj_ref = rt.alloc_object_with_proto(proto);
            let obj_val = JsValue::from_object(obj_ref);
            rt.root(obj_val)?;
            let props = arg(1);
            if !props.is_undefined() {
                if let Some(props_ref) = props.as_object_ref() {
                    let keys = rt.own_enumerable_property_keys(props_ref)?;
                    for sym in keys {
                        let desc = rt.get_property_sym(props, sym)?;
                        let desc_sp = rt.shadow.sp();
                        rt.root(desc)?;
                        let def_res = rt.define_property_from_desc(obj_ref, sym, desc);
                        rt.pop_to(desc_sp);
                        def_res?;
                    }
                } else {
                    rt.throw_type_error("Properties argument must be an object");
                    return Err(JsThrow);
                }
            }
            Ok(obj_val)
        }
        ObjectFn::DefineProperty => {
            let Some(obj_ref) = arg(0).as_object_ref() else {
                rt.throw_type_error("Object.defineProperty called on non-object");
                return Err(JsThrow);
            };
            let sym = rt.to_property_key(arg(1))?;
            rt.define_property_from_desc(obj_ref, sym, arg(2))?;
            Ok(arg(0))
        }
        ObjectFn::DefineProperties => {
            let Some(obj_ref) = arg(0).as_object_ref() else {
                rt.throw_type_error("Object.defineProperties called on non-object");
                return Err(JsThrow);
            };
            let props_val = arg(1);
            if props_val.is_nullish() {
                rt.throw_type_error("Cannot convert undefined or null to object");
                return Err(JsThrow);
            }
            if let Some(props_ref) = props_val.as_object_ref() {
                let keys = rt.own_enumerable_property_keys(props_ref)?;
                let res = rt.with_shadow_scope(|rt| -> JsResult<()> {
                    let mut pairs: Vec<(crate::value::SymId, JsValue)> =
                        Vec::with_capacity(keys.len());

                    for k in keys {
                        let desc = rt.get_property_sym(props_val, k)?;
                        rt.root_push(desc)?;
                        pairs.push((k, desc));
                    }
                    for (k, desc) in pairs {
                        rt.define_property_from_desc(obj_ref, k, desc)?;
                    }
                    Ok(())
                });
                res?;
            }
            Ok(arg(0))
        }
        ObjectFn::GetOwnPropertyDescriptor => {
            let Some(obj_ref) = arg(0).as_object_ref() else {
                return Ok(JsValue::UNDEFINED);
            };
            let sym = rt.to_property_key(arg(1))?;
            crate::proxy::mop_get_own_property_descriptor(rt, obj_ref, sym)
        }
        ObjectFn::GetOwnPropertyNames => {
            let Some(obj_ref) = arg(0).as_object_ref() else {
                rt.throw_type_error("Cannot convert undefined or null to object");
                return Err(JsThrow);
            };
            let keys = crate::proxy::mop_own_property_keys(rt, obj_ref)?;
            let (out_val, out_ref) = alloc_rooted_empty_array(rt)?;
            for sym in keys {
                if let Some(s) = rt.interner.try_get_js_string(sym) {
                    let sv = rt.alloc_string(s);
                    push_array_elem(rt, out_ref, sv);
                }
            }
            Ok(out_val)
        }
        ObjectFn::GetOwnPropertySymbols => {
            let v = arg(0);
            if v.is_nullish() {
                rt.throw_type_error("Cannot convert undefined or null to object");
                return Err(JsThrow);
            }
            let syms: Vec<u32> = if let Some(obj_ref) = v.as_object_ref() {
                crate::proxy::mop_own_property_keys(rt, obj_ref)?
                    .into_iter()
                    .filter_map(|sym| sym.as_js_symbol())
                    .collect()
            } else {
                Vec::new()
            };
            let elems: Vec<JsValue> = syms.into_iter().map(JsValue::from_symbol).collect();
            Ok(rt.alloc_array(elems))
        }
        ObjectFn::GetPrototypeOf => {
            let v = arg(0);
            if v.is_nullish() {
                rt.throw_type_error("Cannot convert undefined or null to object");
                return Err(JsThrow);
            }
            if let Some(obj_ref) = v.as_object_ref() {
                let p = crate::proxy::mop_get_prototype_of(rt, obj_ref)?;
                Ok(p.map_or(JsValue::NULL, JsValue::from_object))
            } else if v.is_string() {
                Ok(JsValue::from_object(rt.intrinsics.string_proto))
            } else if v.is_number() {
                Ok(JsValue::from_object(rt.intrinsics.number_proto))
            } else if v.is_bool() {
                Ok(JsValue::from_object(rt.intrinsics.boolean_proto))
            } else if v.is_bigint() {
                Ok(JsValue::from_object(rt.intrinsics.bigint_proto))
            } else if v.is_symbol() {
                Ok(JsValue::from_object(rt.intrinsics.symbol_proto))
            } else {
                Ok(JsValue::NULL)
            }
        }
        ObjectFn::SetPrototypeOf => {
            let target = arg(0);
            let proto = arg(1);
            if target.is_nullish() {
                rt.throw_type_error("Object.setPrototypeOf called on non-object");
                return Err(JsThrow);
            }
            let new_proto = if proto.is_null() {
                None
            } else if let Some(p) = proto.as_object_ref() {
                Some(p)
            } else {
                rt.throw_type_error("Object prototype may only be an Object or null");
                return Err(JsThrow);
            };
            let Some(obj_ref) = target.as_object_ref() else {
                return Ok(target);
            };
            if !crate::proxy::mop_set_prototype_of(rt, obj_ref, new_proto)? {
                rt.throw_type_error("Cannot set prototype of object");
                return Err(JsThrow);
            }
            Ok(target)
        }
        ObjectFn::Keys => {
            let v = arg(0);
            if v.is_nullish() {
                rt.throw_type_error("Cannot convert undefined or null to object");
                return Err(JsThrow);
            }
            let keys = if let Some(obj_ref) = v.as_object_ref() {
                rt.own_enumerable_keys(obj_ref)?
            } else if let Some(s_ref) = v.as_string_ref() {
                (0..rt.heap.get_string(s_ref).utf16_len())
                    .map(|i| JsString::from(i.to_string()))
                    .collect()
            } else {
                Vec::new()
            };
            let (out_val, out_ref) = alloc_rooted_empty_array(rt)?;
            for k in keys {
                let sv = rt.alloc_string(k);
                push_array_elem(rt, out_ref, sv);
            }
            Ok(out_val)
        }
        ObjectFn::Values => {
            let v = arg(0);
            let Some(obj_ref) = v.as_object_ref() else {
                return Ok(rt.alloc_array(Vec::new()));
            };
            let keys = rt.own_enumerable_keys(obj_ref)?;
            let (out_val, out_ref) = alloc_rooted_empty_array(rt)?;
            for k in keys {
                let sym = rt.interner.intern_js_string(&k);
                let val = rt.get_property_sym(v, sym)?;
                push_array_elem(rt, out_ref, val);
            }
            Ok(out_val)
        }
        ObjectFn::FromEntries => object_from_entries(rt, arg(0)),
        ObjectFn::Entries => {
            let v = arg(0);
            let Some(obj_ref) = v.as_object_ref() else {
                return Ok(rt.alloc_array(Vec::new()));
            };
            let keys = rt.own_enumerable_keys(obj_ref)?;
            let (out_val, out_ref) = alloc_rooted_empty_array(rt)?;
            for k in keys {
                let sym = rt.interner.intern_js_string(&k);
                let prop_val = rt.get_property_sym(v, sym)?;
                let p_sp = rt.shadow.sp();
                rt.root_push(prop_val)?;
                let key_val = rt.alloc_string(k);
                let pair = rt.alloc_array(vec![key_val, prop_val]);
                rt.shadow.pop_to(p_sp);
                push_array_elem(rt, out_ref, pair);
            }
            Ok(out_val)
        }
        ObjectFn::Assign => {
            let target = to_object_for_array_method(rt, arg(0))?;
            rt.root_push(target)?;
            for &raw_src in args.iter().skip(1) {
                if raw_src.is_nullish() {
                    continue;
                }
                let src = to_object_for_array_method(rt, raw_src)?;
                let src_ref = src.as_object_ref().unwrap();
                rt.with_shadow_scope(|rt| -> JsResult<()> {
                    rt.root_push(src)?;
                    let keys = rt.own_enumerable_property_keys(src_ref)?;
                    for sym in keys {
                        let val = rt.get_property_sym(src, sym)?;
                        rt.set_property_sym(target, sym, val, true)?;
                    }
                    Ok(())
                })?;
            }
            Ok(target)
        }
        ObjectFn::Freeze => {
            let v = arg(0);
            if let Some(obj_ref) = v.as_object_ref() {
                let is_proto = rt.heap.get_object(obj_ref).is_proto;
                if rt.heap.get_object(obj_ref).is_dict() {
                    let obj = rt.heap.get_object_mut(obj_ref);
                    if let Some(dict) = obj.dict.as_deref_mut() {
                        dict.freeze_or_seal(true);
                    }
                    obj.extensible = false;
                    obj.sealed_elements = true;
                    obj.frozen_elements = true;
                } else {
                    let shape = rt.heap.get_object(obj_ref).shape;
                    let frozen_shape = rt.shapes.transition_freeze_or_seal(shape, true);
                    let obj = rt.heap.get_object_mut(obj_ref);
                    obj.shape = frozen_shape;
                    obj.extensible = false;
                    obj.sealed_elements = true;
                    obj.frozen_elements = true;
                }
                if is_proto {
                    rt.bump_proto_epoch();
                }
            }
            Ok(v)
        }
        ObjectFn::IsFrozen => {
            let Some(obj_ref) = arg(0).as_object_ref() else {
                return Ok(JsValue::TRUE);
            };
            let obj = rt.heap.get_object(obj_ref);
            if obj.extensible {
                return Ok(JsValue::FALSE);
            }
            if obj.is_array() && !obj.frozen_elements {
                return Ok(JsValue::FALSE);
            }
            let all_frozen = obj.all_props_match(&rt.shapes, |p| {
                !p.attrs.configurable() && (p.attrs.is_accessor() || !p.attrs.writable())
            });
            Ok(JsValue::from_bool(all_frozen))
        }
        ObjectFn::Seal => {
            let v = arg(0);
            if let Some(obj_ref) = v.as_object_ref() {
                let is_proto = rt.heap.get_object(obj_ref).is_proto;
                if rt.heap.get_object(obj_ref).is_dict() {
                    let obj = rt.heap.get_object_mut(obj_ref);
                    if let Some(dict) = obj.dict.as_deref_mut() {
                        dict.freeze_or_seal(false);
                    }
                    obj.extensible = false;
                    obj.sealed_elements = true;
                } else {
                    let shape = rt.heap.get_object(obj_ref).shape;
                    let sealed_shape = rt.shapes.transition_freeze_or_seal(shape, false);
                    let obj = rt.heap.get_object_mut(obj_ref);
                    obj.shape = sealed_shape;
                    obj.extensible = false;
                    obj.sealed_elements = true;
                }
                if is_proto {
                    rt.bump_proto_epoch();
                }
            }
            Ok(v)
        }
        ObjectFn::IsSealed => {
            let Some(obj_ref) = arg(0).as_object_ref() else {
                return Ok(JsValue::TRUE);
            };
            let obj = rt.heap.get_object(obj_ref);
            if obj.extensible {
                return Ok(JsValue::FALSE);
            }
            if let ObjectKind::Array(elems) = &obj.kind
                && !obj.sealed_elements
                && !obj.frozen_elements
                && elems.iter_vals().any(|v| !v.is_empty())
            {
                return Ok(JsValue::FALSE);
            }
            let all_sealed = obj.all_props_match(&rt.shapes, |p| !p.attrs.configurable());
            Ok(JsValue::from_bool(all_sealed))
        }
        ObjectFn::PreventExtensions => {
            let v = arg(0);
            if let Some(obj_ref) = v.as_object_ref()
                && !crate::proxy::mop_prevent_extensions(rt, obj_ref)?
            {
                rt.throw_type_error("Cannot prevent extensions on object");
                return Err(JsThrow);
            }
            Ok(v)
        }
        ObjectFn::IsExtensible => {
            let Some(obj_ref) = arg(0).as_object_ref() else {
                return Ok(JsValue::FALSE);
            };
            Ok(JsValue::from_bool(crate::proxy::mop_is_extensible(
                rt, obj_ref,
            )?))
        }
        ObjectFn::HasOwn => {
            let Some(obj_ref) = arg(0).as_object_ref() else {
                rt.throw_type_error("Cannot convert undefined or null to object");
                return Err(JsThrow);
            };
            let sym = rt.to_property_key(arg(1))?;
            let desc = crate::proxy::mop_get_own_property_descriptor(rt, obj_ref, sym)?;
            Ok(JsValue::from_bool(!desc.is_undefined()))
        }
        ObjectFn::Is => Ok(JsValue::from_bool(rt.same_value(arg(0), arg(1)))),
        ObjectFn::GroupBy => object_group_by(rt, arg(0), arg(1)),
        ObjectFn::ProtoHasOwnProperty => {
            if this_arg.is_nullish() {
                rt.throw_type_error("Cannot convert undefined or null to object");
                return Err(JsThrow);
            }
            let sym = rt.to_property_key(arg(0))?;
            if let Some(obj_ref) = this_arg.as_object_ref() {
                let desc = crate::proxy::mop_get_own_property_descriptor(rt, obj_ref, sym)?;
                Ok(JsValue::from_bool(!desc.is_undefined()))
            } else if let Some(s_ref) = this_arg.as_string_ref() {
                if sym == SYM_LENGTH {
                    return Ok(JsValue::TRUE);
                }
                if let Some(idx) = rt.interner.array_index(sym)
                    && idx < rt.heap.get_string(s_ref).utf16_len()
                {
                    return Ok(JsValue::TRUE);
                }
                Ok(JsValue::FALSE)
            } else {
                Ok(JsValue::FALSE)
            }
        }
        ObjectFn::ProtoIsPrototypeOf => {
            if this_arg.is_nullish() {
                rt.throw_type_error("Cannot convert undefined or null to object");
                return Err(JsThrow);
            }
            let Some(target) = this_arg.as_object_ref() else {
                return Ok(JsValue::FALSE);
            };
            let Some(mut cur) = arg(0)
                .as_object_ref()
                .and_then(|r| rt.heap.get_object(r).proto())
            else {
                return Ok(JsValue::FALSE);
            };
            for _ in 0..512 {
                if cur == target {
                    return Ok(JsValue::TRUE);
                }
                let Some(next) = rt.heap.get_object(cur).proto() else {
                    break;
                };
                cur = next;
            }
            Ok(JsValue::FALSE)
        }
        ObjectFn::ProtoPropertyIsEnumerable => {
            if this_arg.is_nullish() {
                rt.throw_type_error("Cannot convert undefined or null to object");
                return Err(JsThrow);
            }
            let sym = rt.to_property_key(arg(0))?;
            if let Some(obj_ref) = this_arg.as_object_ref() {
                let obj = rt.heap.get_object(obj_ref);
                if let ObjectKind::Array(elems) = &obj.kind {
                    if sym == SYM_LENGTH {
                        return Ok(JsValue::FALSE);
                    }
                    if let Some(idx) = rt.interner.array_index(sym)
                        && elems.get_val(idx).is_some_and(|v| !v.is_empty())
                    {
                        return Ok(JsValue::TRUE);
                    }
                }
                if let Some(prop) = obj.lookup_prop(&rt.shapes, sym) {
                    return Ok(JsValue::from_bool(prop.attrs.enumerable()));
                }
                Ok(JsValue::FALSE)
            } else if let Some(s_ref) = this_arg.as_string_ref() {
                if let Some(idx) = rt.interner.array_index(sym)
                    && idx < rt.heap.get_string(s_ref).utf16_len()
                {
                    return Ok(JsValue::TRUE);
                }
                Ok(JsValue::FALSE)
            } else {
                Ok(JsValue::FALSE)
            }
        }
        ObjectFn::ProtoToString => {
            if this_arg.is_undefined() {
                return Ok(rt.alloc_string("[object Undefined]".to_owned()));
            }
            if this_arg.is_null() {
                return Ok(rt.alloc_string("[object Null]".to_owned()));
            }
            rt.root_push(this_arg)?;
            let custom_tag = rt.get_property_sym(this_arg, SYM_WK_TO_STRING_TAG)?;
            let tag = if let Some(s_ref) = custom_tag.as_string_ref() {
                rt.heap.get_string(s_ref).to_rust_string_lossy()
            } else if this_arg.is_bool() {
                "Boolean".to_owned()
            } else if this_arg.is_number() {
                "Number".to_owned()
            } else if this_arg.is_string() {
                "String".to_owned()
            } else if this_arg.is_symbol() {
                "Symbol".to_owned()
            } else if let Some(r) = this_arg.as_object_ref() {
                match &rt.heap.get_object(r).kind {
                    ObjectKind::Array(_) => "Array".to_owned(),
                    ObjectKind::Arguments => "Arguments".to_owned(),
                    ObjectKind::Function(_) => "Function".to_owned(),
                    ObjectKind::Error { .. } => "Error".to_owned(),
                    ObjectKind::Map(_) => "Map".to_owned(),
                    ObjectKind::Set(_) => "Set".to_owned(),
                    ObjectKind::RegExp(_) => "RegExp".to_owned(),
                    ObjectKind::Date(_) => "Date".to_owned(),
                    ObjectKind::BoxedPrimitive(v) => {
                        if v.is_bool() {
                            "Boolean".to_owned()
                        } else if v.is_number() {
                            "Number".to_owned()
                        } else if v.is_string() {
                            "String".to_owned()
                        } else if v.is_bigint() {
                            "BigInt".to_owned()
                        } else if v.is_symbol() {
                            "Symbol".to_owned()
                        } else {
                            "Object".to_owned()
                        }
                    }
                    _ => "Object".to_owned(),
                }
            } else {
                "Object".to_owned()
            };
            Ok(rt.alloc_string(format!("[object {tag}]")))
        }
        ObjectFn::ProtoValueOf => Ok(this_arg),
        ObjectFn::JsonStringify => match json::stringify(rt, arg(0))? {
            Some(s) => Ok(rt.alloc_string(s)),
            None => Ok(JsValue::UNDEFINED),
        },
        ObjectFn::JsonParse => {
            let s = rt.to_string_rust(arg(0))?;
            json::parse(rt, &s)
        }
        ObjectFn::ErrorCtor => {
            make_error_instance(rt, rt.intrinsics.error_proto, "Error", arg(0), arg(1))
        }
        ObjectFn::TypeErrorCtor => make_error_instance(
            rt,
            rt.intrinsics.type_error_proto,
            "TypeError",
            arg(0),
            arg(1),
        ),
        ObjectFn::ReferenceErrorCtor => make_error_instance(
            rt,
            rt.intrinsics.reference_error_proto,
            "ReferenceError",
            arg(0),
            arg(1),
        ),
        ObjectFn::SyntaxErrorCtor => make_error_instance(
            rt,
            rt.intrinsics.syntax_error_proto,
            "SyntaxError",
            arg(0),
            arg(1),
        ),
        ObjectFn::RangeErrorCtor => make_error_instance(
            rt,
            rt.intrinsics.range_error_proto,
            "RangeError",
            arg(0),
            arg(1),
        ),
        ObjectFn::EvalErrorCtor => make_error_instance(
            rt,
            rt.intrinsics.eval_error_proto,
            "EvalError",
            arg(0),
            arg(1),
        ),
        ObjectFn::UriErrorCtor => make_error_instance(
            rt,
            rt.intrinsics.uri_error_proto,
            "URIError",
            arg(0),
            arg(1),
        ),
        ObjectFn::AggregateErrorCtor => aggregate_error_ctor(rt, args),
        ObjectFn::ErrorIsError => Ok(error_is_error(rt, arg(0))),
        ObjectFn::ErrorProtoToString => {
            if !this_arg.is_object() {
                rt.throw_type_error("Error.prototype.toString requires an object");
                return Err(JsThrow);
            }
            let name_v = rt.get_property_sym(this_arg, SYM_NAME)?;
            let name = if name_v.is_undefined() {
                "Error".to_owned()
            } else {
                rt.to_string_rust(name_v)?
            };
            let msg_v = rt.get_property_sym(this_arg, SYM_MESSAGE)?;
            let msg = if msg_v.is_undefined() {
                String::new()
            } else {
                rt.to_string_rust(msg_v)?
            };
            let s = if name.is_empty() {
                msg
            } else if msg.is_empty() {
                name
            } else {
                format!("{name}: {msg}")
            };
            Ok(rt.alloc_string(s))
        }
        ObjectFn::ProtoToLocaleString => {
            let obj = to_object_for_array_method(rt, this_arg)?;
            rt.root_push(obj)?;
            let sym_to_str = rt.interner.intern("toString");
            let fn_val = rt.get_property_sym(obj, sym_to_str)?;
            rt.call_value(fn_val, obj, &[])
        }
        ObjectFn::ProtoDefineGetter | ObjectFn::ProtoDefineSetter => {
            let is_getter = func == ObjectFn::ProtoDefineGetter;
            let obj = to_object_for_array_method(rt, this_arg)?;
            let obj_ref = obj.as_object_ref().unwrap();
            rt.root_push(obj)?;
            let cb = arg(1);
            if !rt.is_callable(cb) {
                rt.throw_type_error("Accessor must be a function");
                return Err(JsThrow);
            }
            let sym = rt.to_property_key(arg(0))?;
            let desc = rt.alloc_ordinary_object();
            let desc_ref = desc.as_object_ref().unwrap();
            rt.root_push(desc)?;
            let sym_acc = rt.interner.intern(if is_getter { "get" } else { "set" });
            let sym_enum = rt.interner.intern("enumerable");
            let sym_conf = rt.interner.intern("configurable");
            rt.define_own_data_property(desc_ref, sym_acc, cb, PropertyAttrs::DATA_DEFAULT);
            rt.define_own_data_property(
                desc_ref,
                sym_enum,
                JsValue::TRUE,
                PropertyAttrs::DATA_DEFAULT,
            );
            rt.define_own_data_property(
                desc_ref,
                sym_conf,
                JsValue::TRUE,
                PropertyAttrs::DATA_DEFAULT,
            );
            if !crate::proxy::mop_define_own_property(rt, obj_ref, sym, desc)? {
                rt.throw_type_error("Cannot define property");
                return Err(JsThrow);
            }
            Ok(JsValue::UNDEFINED)
        }
        ObjectFn::ProtoLookupGetter | ObjectFn::ProtoLookupSetter => {
            let is_getter = func == ObjectFn::ProtoLookupGetter;
            let obj = to_object_for_array_method(rt, this_arg)?;
            rt.root_push(obj)?;
            let sym = rt.to_property_key(arg(0))?;
            let sym_acc = rt.interner.intern(if is_getter { "get" } else { "set" });
            let cur_slot = rt.shadow.sp();
            rt.root_push(obj)?;
            let mut cur = obj.as_object_ref();
            let mut hops = 0usize;
            while let Some(r) = cur {
                if hops > 512 {
                    break;
                }
                hops += 1;
                rt.shadow.set(cur_slot, JsValue::from_object(r));
                let desc = crate::proxy::mop_get_own_property_descriptor(rt, r, sym)?;
                if !desc.is_undefined() {
                    rt.root_push(desc)?;
                    return rt.get_property_sym(desc, sym_acc);
                }
                cur = crate::proxy::mop_get_prototype_of(rt, r)?;
            }
            Ok(JsValue::UNDEFINED)
        }
    }
}

/// ECMA-262 20.5.8.1 `InstallErrorCause(O, options)`.
fn install_error_cause(rt: &mut Runtime, err_ref: GcRef, options: JsValue) -> JsResult<()> {
    if !options.is_object() {
        return Ok(());
    }
    let sym_cause = rt.interner.intern("cause");
    rt.with_shadow_scope(|rt| -> JsResult<()> {
        rt.root_push_all(&[JsValue::from_object(err_ref), options])?;
        let opt_ref = options.as_object_ref().unwrap();
        if crate::proxy::mop_has_property(rt, opt_ref, sym_cause)? {
            let cause = rt.get_property_sym(options, sym_cause)?;
            rt.define_own_data_property(err_ref, sym_cause, cause, PropertyAttrs::METHOD_DEFAULT);
        }
        Ok(())
    })
}

/// ECMA-262 `Error` / native error constructor with optional `options.cause`.
pub(crate) fn make_error_instance(
    rt: &mut Runtime,
    proto: GcRef,
    name: &str,
    msg_arg: JsValue,
    options_arg: JsValue,
) -> JsResult<JsValue> {
    rt.with_shadow_scope(|rt| -> JsResult<JsValue> {
        rt.root_push_all(&[msg_arg, options_arg])?;

        let name_sym = rt.interner.intern(name);
        let mut obj = JsObject::new_ordinary(Some(proto));
        obj.kind = ObjectKind::Error { name: name_sym };
        let err_ref = rt.heap.alloc_object(obj);
        let err_val = JsValue::from_object(err_ref);
        rt.root_push(err_val)?;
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
        capture_error_stack(rt, err_val)?;
        Ok(err_val)
    })
}

fn capture_error_stack(rt: &mut Runtime, error: JsValue) -> JsResult<()> {
    if crate::node::node_state(rt).is_some() {
        crate::node::ensure_node_globals_loaded(rt)?;
        if let Some(hook) = crate::node::node_state(rt).and_then(|n| n.root("captureStackTrace")) {
            rt.call_value(hook, JsValue::UNDEFINED, &[error])?;
        }
    }
    Ok(())
}

/// ECMA-262 20.5.7.1.1 `AggregateError(errors, message [, options])`.
fn aggregate_error_ctor(rt: &mut Runtime, args: &[JsValue]) -> JsResult<JsValue> {
    let errors_arg = args.first().copied().unwrap_or(JsValue::UNDEFINED);
    let msg_arg = args.get(1).copied().unwrap_or(JsValue::UNDEFINED);
    let options_arg = args.get(2).copied().unwrap_or(JsValue::UNDEFINED);

    rt.root_push_all(&[errors_arg, msg_arg, options_arg])?;
    let name_sym = rt.interner.intern("AggregateError");
    let mut obj = JsObject::new_ordinary(Some(rt.intrinsics.aggregate_error_proto));
    obj.kind = ObjectKind::Error { name: name_sym };
    let err_ref = rt.heap.alloc_object(obj);
    let err_val = JsValue::from_object(err_ref);
    rt.root_push(err_val)?;
    if !msg_arg.is_undefined() {
        let msg = rt.to_string_rust(msg_arg)?;
        let msg_val = rt.alloc_string(msg);
        rt.define_own_data_property(err_ref, SYM_MESSAGE, msg_val, PropertyAttrs::METHOD_DEFAULT);
    }
    install_error_cause(rt, err_ref, options_arg)?;
    let (iter, next_fn) = rt.get_iterator(errors_arg)?;
    rt.root_push_all(&[iter, next_fn])?;
    let errors_arr = rt.alloc_array(Vec::new());
    let arr_ref = errors_arr.as_object_ref().unwrap();
    rt.root_push(errors_arr)?;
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
    capture_error_stack(rt, err_val)?;
    Ok(err_val)
}

/// ES2025 `Error.isError(arg)` — checks `[[ErrorData]]` internal slot (never unwraps Proxy).
fn error_is_error(rt: &Runtime, val: JsValue) -> JsValue {
    let is_err = val
        .as_object_ref()
        .is_some_and(|r| matches!(rt.heap.get_object(r).kind, ObjectKind::Error { .. }));
    JsValue::from_bool(is_err)
}

fn object_from_entries(rt: &mut Runtime, items: JsValue) -> JsResult<JsValue> {
    let out = rt.alloc_ordinary_object();
    rt.root_push(out)?;
    let object = out.as_object_ref().unwrap();
    let (iter, next) = rt.get_iterator(items)?;
    rt.root_push_all(&[iter, next])?;
    let mut count = 0;
    while let Some(pair) = rt.iterator_step(iter, next)? {
        let result = rt.with_shadow_scope(|rt| {
            rt.root_push(pair)?;
            if count >= MAX_ITER_ELEMS {
                rt.throw_range_error("Object.fromEntries iterable limit exceeded");
                return Err(JsThrow);
            }
            if !pair.is_object() {
                rt.throw_type_error("Iterator value is not an entry object");
                return Err(JsThrow);
            }
            let key = rt.get_property_val(pair, JsValue::from_number(0.0))?;
            rt.root_push(key)?;
            let value = rt.get_property_val(pair, JsValue::from_number(1.0))?;
            rt.root_push(value)?;
            let name = rt.to_property_key(key)?;
            rt.define_own_data_property(object, name, value, PropertyAttrs::DATA_DEFAULT);
            Ok(())
        });
        if result.is_err() {
            let _ = rt.iterator_close(iter, true);
            return Err(JsThrow);
        }
        count += 1;
    }
    Ok(out)
}

/// ES2024 `Object.groupBy(items, callbackfn)`.
fn object_group_by(rt: &mut Runtime, items: JsValue, callbackfn: JsValue) -> JsResult<JsValue> {
    if items.is_nullish() {
        rt.throw_type_error("Object.groupBy called on null or undefined");
        return Err(JsThrow);
    }
    if !rt.is_callable(callbackfn) {
        rt.throw_type_error("Object.groupBy callback is not a function");
        return Err(JsThrow);
    }
    rt.root_push_all(&[items, callbackfn])?;
    let (iter, next_fn) = rt.get_iterator(items)?;
    rt.root_push_all(&[iter, next_fn])?;
    let out_ref = rt.alloc_object_with_proto(None);
    let out_val = JsValue::from_object(out_ref);
    rt.root_push(out_val)?;
    let mut k = 0usize;
    while let Some(val) = rt.iterator_step(iter, next_fn)? {
        if k >= MAX_ITER_ELEMS {
            let _ = rt.iterator_close(iter, true);
            rt.throw_range_error("Object.groupBy iterable limit exceeded");
            return Err(JsThrow);
        }
        let step_sp = rt.shadow.sp();
        if rt.root_push(val).is_err() {
            let _ = rt.iterator_close(iter, true);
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
}
