//! `Object`, `Error`, and `JSON` built-in dispatch.

use crate::gc::{JsObject, NativeFn, ObjectKind, PropertyAttrs};
use crate::intern::{SYM_LENGTH, SYM_MESSAGE, SYM_NAME, SYM_WK_TO_STRING_TAG};
use crate::js_string::JsString;
use crate::json;
use crate::runtime::Runtime;
use crate::value::{JsResult, JsThrow, JsValue};

use super::array::{alloc_rooted_empty_array, push_array_elem};
use super::{root_value, to_object_for_array_method};

pub(super) fn call_object_native(
    rt: &mut Runtime,
    func: NativeFn,
    this_arg: JsValue,
    args: &[JsValue],
    _is_construct: bool,
) -> JsResult<JsValue> {
    let arg = |i: usize| args.get(i).copied().unwrap_or(JsValue::UNDEFINED);
    match func {
        NativeFn::ObjectCtor => {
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
        NativeFn::ObjectCreate => {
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
        NativeFn::ObjectDefineProperty => {
            let Some(obj_ref) = arg(0).as_object_ref() else {
                rt.throw_type_error("Object.defineProperty called on non-object");
                return Err(JsThrow);
            };
            let sym = rt.to_property_key(arg(1))?;
            rt.define_property_from_desc(obj_ref, sym, arg(2))?;
            Ok(arg(0))
        }
        NativeFn::ObjectDefineProperties => {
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
                let saved = rt.shadow.sp();
                let mut pairs: Vec<(crate::value::SymId, JsValue)> = Vec::with_capacity(keys.len());
                let res = (|| -> JsResult<()> {
                    for k in keys {
                        let desc = rt.get_property_sym(props_val, k)?;
                        if rt.shadow.push(desc).is_none() {
                            rt.throw_range_error("Maximum call stack size exceeded");
                            return Err(JsThrow);
                        }
                        pairs.push((k, desc));
                    }
                    for (k, desc) in pairs {
                        rt.define_property_from_desc(obj_ref, k, desc)?;
                    }
                    Ok(())
                })();
                rt.shadow.pop_to(saved);
                res?;
            }
            Ok(arg(0))
        }
        NativeFn::ObjectGetOwnPropertyDescriptor => {
            let Some(obj_ref) = arg(0).as_object_ref() else {
                return Ok(JsValue::UNDEFINED);
            };
            let sym = rt.to_property_key(arg(1))?;
            crate::proxy::mop_get_own_property_descriptor(rt, obj_ref, sym)
        }
        NativeFn::ObjectGetOwnPropertyNames => {
            let Some(obj_ref) = arg(0).as_object_ref() else {
                rt.throw_type_error("Cannot convert undefined or null to object");
                return Err(JsThrow);
            };
            let keys = crate::proxy::mop_own_property_keys(rt, obj_ref)?;
            let (saved_sp, out_val, out_ref) = alloc_rooted_empty_array(rt)?;
            for sym in keys {
                if let Some(s) = rt.interner.try_get_js_string(sym) {
                    let sv = rt.alloc_string(s);
                    push_array_elem(rt, out_ref, sv);
                }
            }
            rt.shadow.pop_to(saved_sp);
            Ok(out_val)
        }
        NativeFn::ObjectGetOwnPropertySymbols => {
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
        NativeFn::ObjectGetPrototypeOf => {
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
        NativeFn::ObjectSetPrototypeOf => {
            let target = arg(0);
            let proto = arg(1);
            let Some(obj_ref) = target.as_object_ref() else {
                rt.throw_type_error("Object.setPrototypeOf called on non-object");
                return Err(JsThrow);
            };
            let new_proto = if proto.is_null() {
                None
            } else if let Some(p) = proto.as_object_ref() {
                Some(p)
            } else {
                rt.throw_type_error("Object prototype may only be an Object or null");
                return Err(JsThrow);
            };
            if !crate::proxy::mop_set_prototype_of(rt, obj_ref, new_proto)? {
                rt.throw_type_error("Cannot set prototype of object");
                return Err(JsThrow);
            }
            Ok(target)
        }
        NativeFn::ObjectKeys => {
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
            let (saved_sp, out_val, out_ref) = alloc_rooted_empty_array(rt)?;
            for k in keys {
                let sv = rt.alloc_string(k);
                push_array_elem(rt, out_ref, sv);
            }
            rt.shadow.pop_to(saved_sp);
            Ok(out_val)
        }
        NativeFn::ObjectValues => {
            let v = arg(0);
            let Some(obj_ref) = v.as_object_ref() else {
                return Ok(rt.alloc_array(Vec::new()));
            };
            let keys = rt.own_enumerable_keys(obj_ref)?;
            let (saved_sp, out_val, out_ref) = alloc_rooted_empty_array(rt)?;
            for k in keys {
                let sym = rt.interner.intern_js_string(&k);
                let val = match rt.get_property_sym(v, sym) {
                    Ok(x) => x,
                    Err(JsThrow) => {
                        rt.shadow.pop_to(saved_sp);
                        return Err(JsThrow);
                    }
                };
                push_array_elem(rt, out_ref, val);
            }
            rt.shadow.pop_to(saved_sp);
            Ok(out_val)
        }
        NativeFn::ObjectEntries => {
            let v = arg(0);
            let Some(obj_ref) = v.as_object_ref() else {
                return Ok(rt.alloc_array(Vec::new()));
            };
            let keys = rt.own_enumerable_keys(obj_ref)?;
            let (saved_sp, out_val, out_ref) = alloc_rooted_empty_array(rt)?;
            for k in keys {
                let sym = rt.interner.intern_js_string(&k);
                let prop_val = match rt.get_property_sym(v, sym) {
                    Ok(x) => x,
                    Err(JsThrow) => {
                        rt.shadow.pop_to(saved_sp);
                        return Err(JsThrow);
                    }
                };
                let p_sp = rt.shadow.sp();
                if rt.shadow.push(prop_val).is_none() {
                    rt.shadow.pop_to(saved_sp);
                    rt.throw_range_error("Maximum call stack size exceeded");
                    return Err(JsThrow);
                }
                let key_val = rt.alloc_string(k);
                let pair = rt.alloc_array(vec![key_val, prop_val]);
                rt.shadow.pop_to(p_sp);
                push_array_elem(rt, out_ref, pair);
            }
            rt.shadow.pop_to(saved_sp);
            Ok(out_val)
        }
        NativeFn::ObjectAssign => {
            let target = to_object_for_array_method(rt, arg(0))?;
            let saved = root_value(rt, target)?;
            let res = (|| -> JsResult<JsValue> {
                for &raw_src in args.iter().skip(1) {
                    if raw_src.is_nullish() {
                        continue;
                    }
                    let src = to_object_for_array_method(rt, raw_src)?;
                    let src_ref = src.as_object_ref().unwrap();
                    let s_sp = root_value(rt, src)?;
                    let keys_res = rt.own_enumerable_property_keys(src_ref);
                    let keys = match keys_res {
                        Ok(k) => k,
                        Err(e) => {
                            rt.shadow.pop_to(s_sp);
                            return Err(e);
                        }
                    };
                    for sym in keys {
                        let val = match rt.get_property_sym(src, sym) {
                            Ok(v) => v,
                            Err(e) => {
                                rt.shadow.pop_to(s_sp);
                                return Err(e);
                            }
                        };
                        if let Err(e) = rt.set_property_sym(target, sym, val, true) {
                            rt.shadow.pop_to(s_sp);
                            return Err(e);
                        }
                    }
                    rt.shadow.pop_to(s_sp);
                }
                Ok(target)
            })();
            rt.shadow.pop_to(saved);
            res
        }
        NativeFn::ObjectFreeze => {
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
        NativeFn::ObjectIsFrozen => {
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
        NativeFn::ObjectSeal => {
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
        NativeFn::ObjectIsSealed => {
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
        NativeFn::ObjectPreventExtensions => {
            let v = arg(0);
            if let Some(obj_ref) = v.as_object_ref()
                && !crate::proxy::mop_prevent_extensions(rt, obj_ref)?
            {
                rt.throw_type_error("Cannot prevent extensions on object");
                return Err(JsThrow);
            }
            Ok(v)
        }
        NativeFn::ObjectIsExtensible => {
            let Some(obj_ref) = arg(0).as_object_ref() else {
                return Ok(JsValue::FALSE);
            };
            Ok(JsValue::from_bool(crate::proxy::mop_is_extensible(
                rt, obj_ref,
            )?))
        }
        NativeFn::ObjectHasOwn => {
            let Some(obj_ref) = arg(0).as_object_ref() else {
                rt.throw_type_error("Cannot convert undefined or null to object");
                return Err(JsThrow);
            };
            let sym = rt.to_property_key(arg(1))?;
            let desc = crate::proxy::mop_get_own_property_descriptor(rt, obj_ref, sym)?;
            Ok(JsValue::from_bool(!desc.is_undefined()))
        }
        NativeFn::ObjectIs => Ok(JsValue::from_bool(rt.same_value(arg(0), arg(1)))),
        NativeFn::ObjectGroupBy => crate::es_modern::object_group_by(rt, arg(0), arg(1)),
        NativeFn::ObjectProtoHasOwnProperty => {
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
                if let Some(ks) = rt.interner.try_get(sym)
                    && let Some(idx) = crate::value::parse_array_index_str(ks)
                    && idx < rt.heap.get_string(s_ref).utf16_len()
                {
                    return Ok(JsValue::TRUE);
                }
                Ok(JsValue::FALSE)
            } else {
                Ok(JsValue::FALSE)
            }
        }
        NativeFn::ObjectProtoIsPrototypeOf => {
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
        NativeFn::ObjectProtoPropertyIsEnumerable => {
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
                    if let Some(ks) = rt.interner.try_get(sym)
                        && let Some(idx) = crate::value::parse_array_index_str(ks)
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
                if let Some(ks) = rt.interner.try_get(sym)
                    && let Some(idx) = crate::value::parse_array_index_str(ks)
                    && idx < rt.heap.get_string(s_ref).utf16_len()
                {
                    return Ok(JsValue::TRUE);
                }
                Ok(JsValue::FALSE)
            } else {
                Ok(JsValue::FALSE)
            }
        }
        NativeFn::ObjectProtoToString => {
            if this_arg.is_undefined() {
                return Ok(rt.alloc_string("[object Undefined]".to_owned()));
            }
            if this_arg.is_null() {
                return Ok(rt.alloc_string("[object Null]".to_owned()));
            }
            let saved_sp = rt.shadow.sp();
            if rt.shadow.push(this_arg).is_none() {
                rt.throw_range_error("Maximum call stack size exceeded");
                return Err(JsThrow);
            }
            let custom_tag = match rt.get_property_sym(this_arg, SYM_WK_TO_STRING_TAG) {
                Ok(v) => v,
                Err(JsThrow) => {
                    rt.shadow.pop_to(saved_sp);
                    return Err(JsThrow);
                }
            };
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
            rt.shadow.pop_to(saved_sp);
            Ok(rt.alloc_string(format!("[object {tag}]")))
        }
        NativeFn::ObjectProtoValueOf => Ok(this_arg),
        NativeFn::JsonStringify => match json::stringify(rt, arg(0))? {
            Some(s) => Ok(rt.alloc_string(s)),
            None => Ok(JsValue::UNDEFINED),
        },
        NativeFn::JsonParse => {
            let s = rt.to_string_rust(arg(0))?;
            json::parse(rt, &s)
        }
        NativeFn::ErrorCtor => crate::es_modern::make_error_instance(
            rt,
            rt.intrinsics.error_proto,
            "Error",
            arg(0),
            arg(1),
        ),
        NativeFn::TypeErrorCtor => crate::es_modern::make_error_instance(
            rt,
            rt.intrinsics.type_error_proto,
            "TypeError",
            arg(0),
            arg(1),
        ),
        NativeFn::ReferenceErrorCtor => crate::es_modern::make_error_instance(
            rt,
            rt.intrinsics.reference_error_proto,
            "ReferenceError",
            arg(0),
            arg(1),
        ),
        NativeFn::SyntaxErrorCtor => crate::es_modern::make_error_instance(
            rt,
            rt.intrinsics.syntax_error_proto,
            "SyntaxError",
            arg(0),
            arg(1),
        ),
        NativeFn::RangeErrorCtor => crate::es_modern::make_error_instance(
            rt,
            rt.intrinsics.range_error_proto,
            "RangeError",
            arg(0),
            arg(1),
        ),
        NativeFn::EvalErrorCtor => crate::es_modern::make_error_instance(
            rt,
            rt.intrinsics.eval_error_proto,
            "EvalError",
            arg(0),
            arg(1),
        ),
        NativeFn::AggregateErrorCtor => crate::es_modern::aggregate_error_ctor(rt, args),
        NativeFn::ErrorIsError => Ok(crate::es_modern::error_is_error(rt, arg(0))),
        NativeFn::ErrorProtoToString => {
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
        NativeFn::ObjectProtoToLocaleString => {
            let obj = to_object_for_array_method(rt, this_arg)?;
            let saved = root_value(rt, obj)?;
            let res = (|| -> JsResult<JsValue> {
                let sym_to_str = rt.interner.intern("toString");
                let fn_val = rt.get_property_sym(obj, sym_to_str)?;
                rt.call_value(fn_val, obj, &[])
            })();
            rt.shadow.pop_to(saved);
            res
        }
        NativeFn::ObjectProtoDefineGetter | NativeFn::ObjectProtoDefineSetter => {
            let is_getter = func == NativeFn::ObjectProtoDefineGetter;
            let obj = to_object_for_array_method(rt, this_arg)?;
            let obj_ref = obj.as_object_ref().unwrap();
            let saved = root_value(rt, obj)?;
            let res = (|| -> JsResult<JsValue> {
                let cb = arg(1);
                if !rt.is_callable(cb) {
                    rt.throw_type_error("Accessor must be a function");
                    return Err(JsThrow);
                }
                let sym = rt.to_property_key(arg(0))?;
                let desc = rt.alloc_ordinary_object();
                let desc_ref = desc.as_object_ref().unwrap();
                if rt.shadow.push(desc).is_none() {
                    rt.throw_range_error("Maximum call stack size exceeded");
                    return Err(JsThrow);
                }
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
            })();
            rt.shadow.pop_to(saved);
            res
        }
        NativeFn::ObjectProtoLookupGetter | NativeFn::ObjectProtoLookupSetter => {
            let is_getter = func == NativeFn::ObjectProtoLookupGetter;
            let obj = to_object_for_array_method(rt, this_arg)?;
            let saved = root_value(rt, obj)?;
            let res = (|| -> JsResult<JsValue> {
                let sym = rt.to_property_key(arg(0))?;
                let sym_acc = rt.interner.intern(if is_getter { "get" } else { "set" });
                let cur_slot = rt.shadow.sp();
                if rt.shadow.push(obj).is_none() {
                    rt.throw_range_error("Maximum call stack size exceeded");
                    return Err(JsThrow);
                }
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
                        let d_sp = root_value(rt, desc)?;
                        let got = rt.get_property_sym(desc, sym_acc);
                        rt.shadow.pop_to(d_sp);
                        return got;
                    }
                    cur = crate::proxy::mop_get_prototype_of(rt, r)?;
                }
                Ok(JsValue::UNDEFINED)
            })();
            rt.shadow.pop_to(saved);
            res
        }

        _ => unreachable!("unexpected NativeFn in object"),
    }
}
