//! `String`, `StringIterator`, and URI encoding/decoding built-in dispatch.

use crate::gc::{BuiltinIterator, IterKind, JsObject, ObjectKind, PropertyAttrs, StringFn};
use crate::intern::{SYM_LENGTH, SYM_WK_ITERATOR};
use crate::runtime::Runtime;
use crate::value::{GcRef, JsResult, JsThrow, JsValue, to_int32, to_integer_or_infinity};

use super::array::bounded_alloc_len;
use super::{install_global_ctor, install_method_alias, install_methods, install_sym_method};

pub(super) fn install_global_uri_fns(rt: &mut Runtime, global: GcRef) {
    install_methods(
        rt,
        global,
        &[
            StringFn::Escape,
            StringFn::Unescape,
            StringFn::EncodeURI,
            StringFn::EncodeURIComponent,
            StringFn::DecodeURI,
            StringFn::DecodeURIComponent,
        ],
    );
}

pub(super) fn install_string_builtins(rt: &mut Runtime, global: GcRef) {
    let str_proto = rt.intrinsics.string_proto;
    let str_ctor = install_global_ctor(rt, global, StringFn::Ctor, str_proto);
    install_methods(
        rt,
        str_ctor,
        &[
            StringFn::FromCharCode,
            StringFn::FromCodePoint,
            StringFn::Raw,
        ],
    );
    install_methods(
        rt,
        str_proto,
        &[
            StringFn::ProtoCharAt,
            StringFn::ProtoCharCodeAt,
            StringFn::ProtoCodePointAt,
            StringFn::ProtoConcat,
            StringFn::ProtoSlice,
            StringFn::ProtoSubstr,
            StringFn::ProtoSubstring,
            StringFn::ProtoIndexOf,
            StringFn::ProtoLastIndexOf,
            StringFn::ProtoIncludes,
            StringFn::ProtoStartsWith,
            StringFn::ProtoEndsWith,
            StringFn::ProtoMatch,
            StringFn::ProtoMatchAll,
            StringFn::ProtoSearch,
            StringFn::ProtoSplit,
            StringFn::ProtoNormalize,
            StringFn::ProtoTrim,
            StringFn::ProtoTrimStart,
            StringFn::ProtoTrimEnd,
            StringFn::ProtoToUpperCase,
            StringFn::ProtoToLowerCase,
            StringFn::ProtoRepeat,
            StringFn::ProtoReplace,
            StringFn::ProtoReplaceAll,
            StringFn::ProtoPadStart,
            StringFn::ProtoPadEnd,
            StringFn::ProtoAt,
            StringFn::ProtoIsWellFormed,
            StringFn::ProtoToWellFormed,
            StringFn::ProtoToString,
        ],
    );
    for (alias, method) in [("trimLeft", "trimStart"), ("trimRight", "trimEnd")] {
        let key = rt.interner.intern(method);
        let value = rt
            .get_property_sym(JsValue::from_object(str_proto), key)
            .expect("installed string method");
        let name = rt.interner.intern(alias);
        rt.define_own_data_property(str_proto, name, value, PropertyAttrs::METHOD_DEFAULT);
    }
    install_method_alias(
        rt,
        str_proto,
        "toLocaleLowerCase",
        StringFn::ProtoToLowerCase,
        0,
    );
    install_method_alias(
        rt,
        str_proto,
        "toLocaleUpperCase",
        StringFn::ProtoToUpperCase,
        0,
    );
    install_method_alias(rt, str_proto, "valueOf", StringFn::ProtoToString, 0);
    install_sym_method(
        rt,
        str_proto,
        SYM_WK_ITERATOR,
        StringFn::ProtoIterator,
        PropertyAttrs::METHOD_DEFAULT,
    );
}

pub(super) fn call_string_native(
    rt: &mut Runtime,
    func: StringFn,
    this_arg: JsValue,
    args: &[JsValue],
    is_construct: bool,
) -> JsResult<JsValue> {
    let arg = |i: usize| args.get(i).copied().unwrap_or(JsValue::UNDEFINED);
    match func {
        StringFn::Ctor => {
            let s = if args.is_empty() {
                crate::js_string::JsString::empty()
            } else if !is_construct && let Some(sym_id) = arg(0).as_symbol_id() {
                crate::js_string::JsString::from(rt.symbol_descriptive_string(sym_id))
            } else {
                rt.to_js_string(arg(0))?
            };
            let u16_len = s.utf16_len();
            let sv = rt.alloc_string(s);
            if is_construct {
                let mut obj = JsObject::new_ordinary(Some(rt.intrinsics.string_proto));
                obj.kind = ObjectKind::BoxedPrimitive(sv);
                let obj_ref = rt.heap.alloc_object(obj);
                rt.define_own_data_property(
                    obj_ref,
                    SYM_LENGTH,
                    JsValue::from_number(u16_len as f64),
                    PropertyAttrs::CONST_HIDDEN,
                );
                Ok(JsValue::from_object(obj_ref))
            } else {
                Ok(sv)
            }
        }
        StringFn::FromCharCode => {
            let mut units = Vec::with_capacity(args.len());
            for &a in args {
                units.push((to_int32(rt.to_number(a)?) & 0xffff) as u16);
            }
            Ok(rt.alloc_string(crate::js_string::JsString::from_utf16(units)))
        }
        StringFn::Raw => {
            let template = arg(0);
            if template.is_nullish() {
                rt.throw_type_error("Cannot convert undefined or null to object");
                return Err(JsThrow);
            }
            rt.with_shadow_scope(|rt| -> JsResult<JsValue> {
                rt.root_push(template)?;
                let sym_raw = rt.interner.intern("raw");
                let raw = rt.get_property_sym(template, sym_raw)?;
                if raw.is_nullish() {
                    rt.throw_type_error("Cannot convert undefined or null to object");
                    return Err(JsThrow);
                }
                rt.root_push(raw)?;
                let len_v = rt.get_property_sym(raw, SYM_LENGTH)?;
                let len_f = to_integer_or_infinity(rt.to_number(len_v)?);
                if len_f <= 0.0 {
                    return Ok(rt.alloc_string(crate::js_string::JsString::empty()));
                }
                let literal_segs = len_f.min(1_000_000.0) as usize;
                let mut out: Vec<u16> = Vec::new();
                for next_index in 0..literal_segs {
                    let seg_v =
                        rt.get_property_val(raw, JsValue::from_number(next_index as f64))?;
                    let seg = rt.to_js_string(seg_v)?;
                    seg.push_units_to(&mut out);
                    if next_index + 1 == literal_segs {
                        break;
                    }
                    if let Some(&sub_v) = args.get(next_index + 1) {
                        let sub = rt.to_js_string(sub_v)?;
                        sub.push_units_to(&mut out);
                    }
                }
                Ok(rt.alloc_string(crate::js_string::JsString::from_utf16(out)))
            })
        }
        StringFn::FromCodePoint => {
            let mut units = Vec::with_capacity(args.len());
            for &a in args {
                let n = rt.to_number(a)?;
                if !n.is_finite() || n.trunc() != n || !(0.0..=1_114_111.0).contains(&n) {
                    rt.throw_range_error(&format!("Invalid code point {n}"));
                    return Err(JsThrow);
                }
                let cp = n as u32;
                if cp <= 0xFFFF {
                    units.push(cp as u16);
                } else {
                    let v = cp - 0x1_0000;
                    units.push((0xD800 + (v >> 10)) as u16);
                    units.push((0xDC00 + (v & 0x3FF)) as u16);
                }
            }
            Ok(rt.alloc_string(crate::js_string::JsString::from_utf16(units)))
        }
        StringFn::ProtoCharAt => {
            let s_val = coerce_to_string_val(rt, this_arg)?;
            rt.root_push(s_val)?;
            let n = rt.to_number(arg(0))?;
            let s_ref = s_val.as_string_ref().unwrap();
            let idx = to_integer_or_infinity(n);
            let ch = if idx >= 0.0 && idx.is_finite() {
                rt.heap
                    .get_string(s_ref)
                    .code_unit_at(idx as usize)
                    .map(crate::js_string::JsString::from_code_unit)
            } else {
                None
            };
            Ok(rt.alloc_string(ch.unwrap_or_else(crate::js_string::JsString::empty)))
        }
        StringFn::ProtoCharCodeAt => {
            let s_val = coerce_to_string_val(rt, this_arg)?;
            rt.root_push(s_val)?;
            let n = rt.to_number(arg(0))?;
            let s_ref = s_val.as_string_ref().unwrap();
            let idx = to_integer_or_infinity(n);
            let code = if idx >= 0.0 && idx.is_finite() {
                rt.heap
                    .get_string(s_ref)
                    .code_unit_at(idx as usize)
                    .map(f64::from)
            } else {
                None
            };
            Ok(JsValue::from_number(code.unwrap_or(f64::NAN)))
        }
        StringFn::ProtoConcat => {
            if this_arg.is_nullish() {
                rt.throw_type_error("String.prototype.concat called on null or undefined");
                return Err(JsThrow);
            }
            let mut cur = rt.to_js_string(this_arg)?;
            for &a in args {
                let piece = rt.to_js_string(a)?;
                cur = cur.concat(&piece);
            }
            Ok(rt.alloc_string(cur))
        }
        StringFn::ProtoCodePointAt => {
            if this_arg.is_nullish() {
                rt.throw_type_error("String.prototype.codePointAt called on null or undefined");
                return Err(JsThrow);
            }
            let s_val = coerce_to_string_val(rt, this_arg)?;
            rt.root_push(s_val)?;
            let n = rt.to_number(arg(0))?;
            let s_ref = s_val.as_string_ref().unwrap();
            let idx = to_integer_or_infinity(n);
            let cp = if idx >= 0.0 && idx.is_finite() {
                rt.heap.get_string(s_ref).code_point_at(idx as usize)
            } else {
                None
            };
            Ok(match cp {
                Some(c) => JsValue::from_number(f64::from(c)),
                None => JsValue::UNDEFINED,
            })
        }
        StringFn::ProtoSlice | StringFn::ProtoSubstr => {
            let s_val = coerce_to_string_val(rt, this_arg)?;
            rt.root_push(s_val)?;
            let s_ref = s_val.as_string_ref().unwrap();
            let len = rt.heap.get_string(s_ref).utf16_len() as isize;
            let start = if arg(0).is_undefined() {
                0
            } else {
                to_integer_or_infinity(rt.to_number(arg(0))?) as isize
            };
            let end = if arg(1).is_undefined() {
                len
            } else {
                to_integer_or_infinity(rt.to_number(arg(1))?) as isize
            };
            let a = normalize_idx(start, len);
            let b = if matches!(func, StringFn::ProtoSubstr) {
                a.saturating_add(end.max(0) as usize).min(len as usize)
            } else {
                normalize_idx(end, len)
            };
            let slice_str = rt.heap.get_string(s_ref).slice_u16(a, b);
            Ok(rt.alloc_string(slice_str))
        }
        StringFn::ProtoSubstring => {
            let s_val = coerce_to_string_val(rt, this_arg)?;
            rt.root_push(s_val)?;
            let s_ref = s_val.as_string_ref().unwrap();
            let ulen = rt.heap.get_string(s_ref).utf16_len();
            let clamp = |v: f64| -> usize {
                let i = to_integer_or_infinity(v);
                if i <= 0.0 {
                    0
                } else if i >= ulen as f64 {
                    ulen
                } else {
                    i as usize
                }
            };
            let a = if arg(0).is_undefined() {
                0
            } else {
                clamp(rt.to_number(arg(0))?)
            };
            let b = if arg(1).is_undefined() {
                ulen
            } else {
                clamp(rt.to_number(arg(1))?)
            };
            let (lo, hi) = if a <= b { (a, b) } else { (b, a) };
            let sub = rt.heap.get_string(s_ref).slice_u16(lo, hi);
            Ok(rt.alloc_string(sub))
        }
        StringFn::ProtoIndexOf => {
            let s_val = coerce_to_string_val(rt, this_arg)?;
            rt.root_push(s_val)?;
            let pat_val = coerce_to_string_val(rt, arg(0))?;
            rt.root_push(pat_val)?;
            let from_raw = if args.len() > 1 {
                rt.to_number(arg(1))?
            } else {
                0.0
            };
            let s = rt.heap.get_string(s_val.as_string_ref().unwrap());
            let pat = rt.heap.get_string(pat_val.as_string_ref().unwrap());
            let slen = s.utf16_len();
            let start = if from_raw.is_nan() || from_raw <= 0.0 {
                0
            } else if from_raw >= slen as f64 {
                slen
            } else {
                from_raw as usize
            };
            let pos = s.index_of_u16(pat, start);
            Ok(JsValue::from_number(pos.map_or(-1.0, |i| i as f64)))
        }
        StringFn::ProtoLastIndexOf => {
            let s_val = coerce_to_string_val(rt, this_arg)?;
            rt.root_push(s_val)?;
            let pat_val = coerce_to_string_val(rt, arg(0))?;
            rt.root_push(pat_val)?;
            let from_num = if args.len() > 1 {
                Some(rt.to_number(arg(1))?)
            } else {
                None
            };
            let s = rt.heap.get_string(s_val.as_string_ref().unwrap());
            let pat = rt.heap.get_string(pat_val.as_string_ref().unwrap());
            let slen = s.utf16_len();
            let max_pos = match from_num {
                Some(n) if !n.is_nan() => (n.max(0.0) as usize).min(slen),
                _ => slen,
            };
            let pos = s.last_index_of_u16(pat, max_pos);
            Ok(JsValue::from_number(pos.map_or(-1.0, |i| i as f64)))
        }
        StringFn::ProtoIncludes => {
            let s_val = coerce_to_string_val(rt, this_arg)?;
            rt.root_push(s_val)?;
            let pat_val = coerce_to_string_val(rt, arg(0))?;
            rt.root_push(pat_val)?;
            let pos_raw = if args.len() > 1 && !arg(1).is_undefined() {
                to_integer_or_infinity(rt.to_number(arg(1))?)
            } else {
                0.0
            };
            let s = rt.heap.get_string(s_val.as_string_ref().unwrap());
            let pat = rt.heap.get_string(pat_val.as_string_ref().unwrap());
            let slen = s.utf16_len();
            let start = if pos_raw <= 0.0 {
                0
            } else if pos_raw >= slen as f64 {
                slen
            } else {
                pos_raw as usize
            };
            Ok(JsValue::from_bool(s.index_of_u16(pat, start).is_some()))
        }
        StringFn::ProtoStartsWith => {
            let s_val = coerce_to_string_val(rt, this_arg)?;
            rt.root_push(s_val)?;
            let pat_val = coerce_to_string_val(rt, arg(0))?;
            rt.root_push(pat_val)?;
            let pos_raw = if args.len() > 1 && !arg(1).is_undefined() {
                to_integer_or_infinity(rt.to_number(arg(1))?)
            } else {
                0.0
            };
            let s = rt.heap.get_string(s_val.as_string_ref().unwrap());
            let pat = rt.heap.get_string(pat_val.as_string_ref().unwrap());
            let slen = s.utf16_len();
            let start = if pos_raw <= 0.0 {
                0
            } else if pos_raw >= slen as f64 {
                slen
            } else {
                pos_raw as usize
            };
            Ok(JsValue::from_bool(s.starts_with_u16(pat, start)))
        }
        StringFn::ProtoEndsWith => {
            let s_val = coerce_to_string_val(rt, this_arg)?;
            rt.root_push(s_val)?;
            let pat_val = coerce_to_string_val(rt, arg(0))?;
            rt.root_push(pat_val)?;
            let slen = rt
                .heap
                .get_string(s_val.as_string_ref().unwrap())
                .utf16_len();
            let end_raw = if args.len() > 1 && !arg(1).is_undefined() {
                to_integer_or_infinity(rt.to_number(arg(1))?)
            } else {
                slen as f64
            };
            let s = rt.heap.get_string(s_val.as_string_ref().unwrap());
            let pat = rt.heap.get_string(pat_val.as_string_ref().unwrap());
            let end_pos = if end_raw <= 0.0 {
                0
            } else if end_raw >= slen as f64 {
                slen
            } else {
                end_raw as usize
            };
            Ok(JsValue::from_bool(s.ends_with_u16(pat, end_pos)))
        }
        StringFn::ProtoMatch => crate::regexp_builtins::string_proto_match(rt, this_arg, arg(0)),
        StringFn::ProtoMatchAll => {
            crate::regexp_builtins::string_proto_match_all(rt, this_arg, arg(0))
        }
        StringFn::ProtoSearch => crate::regexp_builtins::string_proto_search(rt, this_arg, arg(0)),
        StringFn::ProtoSplit => {
            crate::regexp_builtins::string_proto_split(rt, this_arg, arg(0), arg(1))
        }
        StringFn::ProtoNormalize => {
            if this_arg.is_null() || this_arg.is_undefined() {
                rt.throw_type_error("String.prototype.normalize requires a receiver");
                return Err(JsThrow);
            }
            let input = rt.to_js_string(this_arg)?;
            let form = if arg(0).is_undefined() {
                String::from("NFC")
            } else {
                rt.to_string_rust(arg(0))?
            };
            if !matches!(form.as_str(), "NFC" | "NFD" | "NFKC" | "NFKD") {
                rt.throw_range_error("Invalid normalization form");
                return Err(JsThrow);
            }
            let units = normalize_units(input.to_utf16_vec(), &form);
            Ok(rt.alloc_string(crate::js_string::JsString::from_utf16(units)))
        }
        StringFn::ProtoTrim => {
            let s = rt.to_string_rust(this_arg)?;
            Ok(rt.alloc_string(s.trim().to_owned()))
        }
        StringFn::ProtoTrimStart => {
            let s = rt.to_string_rust(this_arg)?;
            Ok(rt.alloc_string(s.trim_start().to_owned()))
        }
        StringFn::ProtoTrimEnd => {
            let s = rt.to_string_rust(this_arg)?;
            Ok(rt.alloc_string(s.trim_end().to_owned()))
        }
        StringFn::ProtoToUpperCase => {
            let s = rt.to_string_rust(this_arg)?;
            Ok(rt.alloc_string(s.to_uppercase()))
        }
        StringFn::ProtoToLowerCase => {
            let s = rt.to_string_rust(this_arg)?;
            Ok(rt.alloc_string(s.to_lowercase()))
        }
        StringFn::ProtoRepeat => {
            let s = rt.to_string_rust(this_arg)?;
            let n = to_integer_or_infinity(rt.to_number(arg(0))?);
            if n < 0.0 || !n.is_finite() || n > 1_000_000.0 {
                rt.throw_range_error("Invalid count value for String.prototype.repeat");
                return Err(JsThrow);
            }
            Ok(rt.alloc_string(s.repeat(n as usize)))
        }
        StringFn::ProtoReplace => {
            crate::regexp_builtins::string_proto_replace(rt, this_arg, arg(0), arg(1))
        }
        StringFn::ProtoReplaceAll => {
            crate::regexp_builtins::string_proto_replace_all(rt, this_arg, arg(0), arg(1))
        }
        StringFn::ProtoPadStart => {
            let s = rt.to_string_rust(this_arg)?;
            let target_f = to_integer_or_infinity(rt.to_number(arg(0))?);
            let target = bounded_alloc_len(rt, target_f)?;
            let cur_len = s.chars().count();
            if target <= cur_len {
                return Ok(rt.alloc_string(s));
            }
            let pad = if arg(1).is_undefined() {
                " ".to_owned()
            } else {
                rt.to_string_rust(arg(1))?
            };
            if pad.is_empty() {
                return Ok(rt.alloc_string(s));
            }
            let needed = target - cur_len;
            let prefix: String = pad.chars().cycle().take(needed).collect();
            Ok(rt.alloc_string(format!("{prefix}{s}")))
        }
        StringFn::ProtoPadEnd => {
            let s = rt.to_string_rust(this_arg)?;
            let target_f = to_integer_or_infinity(rt.to_number(arg(0))?);
            let target = bounded_alloc_len(rt, target_f)?;
            let cur_len = s.chars().count();
            if target <= cur_len {
                return Ok(rt.alloc_string(s));
            }
            let pad = if arg(1).is_undefined() {
                " ".to_owned()
            } else {
                rt.to_string_rust(arg(1))?
            };
            if pad.is_empty() {
                return Ok(rt.alloc_string(s));
            }
            let needed = target - cur_len;
            let suffix: String = pad.chars().cycle().take(needed).collect();
            Ok(rt.alloc_string(format!("{s}{suffix}")))
        }
        StringFn::ProtoToString => {
            if let Some(s_ref) = this_arg.as_string_ref() {
                return Ok(JsValue::from_string(s_ref));
            }
            if let Some(r) = this_arg.as_object_ref()
                && let ObjectKind::BoxedPrimitive(v) = rt.heap.get_object(r).kind
                && v.is_string()
            {
                return Ok(v);
            }
            rt.throw_type_error("String.prototype.toString requires a String");
            Err(JsThrow)
        }
        StringFn::ProtoIterator => {
            if this_arg.is_nullish() {
                rt.throw_type_error("Cannot convert undefined or null to object");
                return Err(JsThrow);
            }
            let sv = coerce_to_string_val(rt, this_arg)?;
            let s_ref = sv.as_string_ref().unwrap();
            let mut obj = JsObject::new_ordinary(Some(rt.intrinsics.string_iterator_proto));
            obj.kind = ObjectKind::BuiltinIterator(BuiltinIterator {
                target: Some(s_ref),
                index: 0,
                kind: IterKind::StringChars,
            });
            Ok(JsValue::from_object(rt.heap.alloc_object(obj)))
        }
        StringFn::IterProtoNext => string_iterator_next(rt, this_arg),
        StringFn::Escape => legacy_escape(rt, arg(0)),
        StringFn::Unescape => legacy_unescape(rt, arg(0)),
        StringFn::EncodeURI => uri_encode(rt, arg(0), true),
        StringFn::EncodeURIComponent => uri_encode(rt, arg(0), false),
        StringFn::DecodeURI => uri_decode(rt, arg(0), true),
        StringFn::DecodeURIComponent => uri_decode(rt, arg(0), false),
        StringFn::ProtoAt => {
            if this_arg.is_nullish() {
                rt.throw_type_error("String.prototype.at called on null or undefined");
                return Err(JsThrow);
            }
            let s = rt.to_js_string(this_arg)?;
            let len = s.utf16_len() as isize;
            let rel = to_integer_or_infinity(rt.to_number(arg(0))?);
            let k = if rel < 0.0 { (len as f64) + rel } else { rel };
            if k < 0.0 || k >= (len as f64) {
                return Ok(JsValue::UNDEFINED);
            }
            let cu = s.code_unit_at(k as usize).unwrap_or(0);
            Ok(rt.alloc_string(crate::js_string::JsString::from_code_unit(cu)))
        }
        StringFn::ProtoIsWellFormed => {
            if this_arg.is_nullish() {
                rt.throw_type_error("String.prototype.isWellFormed called on null or undefined");
                return Err(JsThrow);
            }
            let s = rt.to_js_string(this_arg)?;
            let units = s.to_utf16_vec();
            Ok(JsValue::from_bool(is_utf16_well_formed(&units)))
        }
        StringFn::ProtoToWellFormed => {
            if this_arg.is_nullish() {
                rt.throw_type_error("String.prototype.toWellFormed called on null or undefined");
                return Err(JsThrow);
            }
            let s = rt.to_js_string(this_arg)?;
            let units = s.to_utf16_vec();
            let fixed = to_utf16_well_formed(&units);
            Ok(rt.alloc_string(crate::js_string::JsString::from_utf16(fixed)))
        }
    }
}

/// Returns `val` directly if it is already a `TAG_STRING`, avoiding a heap
/// `String` clone on hot `String.prototype.*` methods; otherwise coerces via
/// `to_string_rust` and allocates a GC string.
#[inline]
fn normalize_units(units: Vec<u16>, form: &str) -> Vec<u16> {
    use unicode_normalization::UnicodeNormalization;

    // Lone surrogates separate scalar runs and survive unchanged.
    let mut output = Vec::with_capacity(units.len());
    let mut run = String::new();
    let flush = |run: &str, output: &mut Vec<u16>| {
        let normalized: String = match form {
            "NFD" => run.nfd().collect(),
            "NFKD" => run.nfkd().collect(),
            "NFKC" => run.nfkc().collect(),
            _ => run.nfc().collect(),
        };
        output.extend(normalized.encode_utf16());
    };
    for scalar in char::decode_utf16(units) {
        match scalar {
            Ok(ch) => run.push(ch),
            Err(err) => {
                flush(&run, &mut output);
                run.clear();
                output.push(err.unpaired_surrogate());
            }
        }
    }
    flush(&run, &mut output);
    output
}

fn coerce_to_string_val(rt: &mut Runtime, val: JsValue) -> JsResult<JsValue> {
    if val.is_string() {
        return Ok(val);
    }
    let s = rt.to_js_string(val)?;
    Ok(rt.alloc_string(s))
}

pub(super) fn normalize_idx(idx: isize, len: isize) -> usize {
    if idx < 0 {
        (len + idx).max(0) as usize
    } else {
        idx.min(len) as usize
    }
}

fn string_iterator_next(rt: &mut Runtime, this_arg: JsValue) -> JsResult<JsValue> {
    let Some(iter_ref) = this_arg.as_object_ref() else {
        rt.throw_type_error("String Iterator.prototype.next requires a String Iterator");
        return Err(JsThrow);
    };
    let (target_opt, byte_idx) = match rt.heap.get_object(iter_ref).kind {
        ObjectKind::BuiltinIterator(it) if it.kind == IterKind::StringChars => {
            (it.target, it.index)
        }
        _ => {
            rt.throw_type_error("String Iterator.prototype.next requires a String Iterator");
            return Err(JsThrow);
        }
    };
    let Some(s_ref) = target_opt else {
        return rt.alloc_iter_result(JsValue::UNDEFINED, true);
    };
    let next_elem = {
        let s = rt.heap.get_string(s_ref);
        s.next_iter_element(byte_idx)
    };
    let Some((elem_str, step)) = next_elem else {
        if let ObjectKind::BuiltinIterator(it) = &mut rt.heap.get_object_mut(iter_ref).kind {
            it.target = None;
        }
        return rt.alloc_iter_result(JsValue::UNDEFINED, true);
    };
    if let ObjectKind::BuiltinIterator(it) = &mut rt.heap.get_object_mut(iter_ref).kind {
        it.index = byte_idx + step;
    }
    let ch_val = rt.alloc_string(elem_str);
    rt.alloc_iter_result(ch_val, false)
}

fn throw_uri_error(rt: &mut Runtime, msg: &str) -> JsThrow {
    rt.pending_exception = rt.alloc_error(rt.intrinsics.uri_error_proto, "URIError", msg);
    JsThrow
}

fn is_uri_unescaped(b: u8, include_reserved: bool) -> bool {
    if b.is_ascii_alphanumeric()
        || matches!(
            b,
            b'-' | b'_' | b'.' | b'!' | b'~' | b'*' | b'\'' | b'(' | b')'
        )
    {
        return true;
    }
    include_reserved
        && matches!(
            b,
            b';' | b'/' | b'?' | b':' | b'@' | b'&' | b'=' | b'+' | b'$' | b',' | b'#'
        )
}

fn is_uri_reserved_or_hash(b: u8) -> bool {
    matches!(
        b,
        b';' | b'/' | b'?' | b':' | b'@' | b'&' | b'=' | b'+' | b'$' | b',' | b'#'
    )
}

// Annex B escape operates on UTF-16 units, including isolated surrogates.
fn legacy_escape(rt: &mut Runtime, value: JsValue) -> JsResult<JsValue> {
    use std::fmt::Write;

    let mut out = String::new();
    for unit in rt.to_js_string(value)?.to_utf16_vec() {
        if let Ok(byte) = u8::try_from(unit) {
            if byte.is_ascii_alphanumeric() || b"@*_+-./".contains(&byte) {
                out.push(char::from(byte));
            } else {
                write!(out, "%{byte:02X}").unwrap();
            }
        } else {
            write!(out, "%u{unit:04X}").unwrap();
        }
    }
    Ok(rt.alloc_string(out))
}

fn legacy_unescape(rt: &mut Runtime, value: JsValue) -> JsResult<JsValue> {
    let units = rt.to_js_string(value)?.to_utf16_vec();
    let mut out = Vec::with_capacity(units.len());
    let mut i = 0;
    while i < units.len() {
        if let Some(byte) = decode_pct_byte(&units, i) {
            out.push(u16::from(byte));
            i += 3;
        } else if units[i] == u16::from(b'%')
            && units.get(i + 1) == Some(&u16::from(b'u'))
            && let Some(digits) = units.get(i + 2..i + 6)
            && let Some(unit) = digits.iter().try_fold(0u16, |acc, &c| {
                Some((acc << 4) | u16::from(hex_nibble_u16(c)?))
            })
        {
            out.push(unit);
            i += 6;
        } else {
            out.push(units[i]);
            i += 1;
        }
    }
    Ok(rt.alloc_string(crate::js_string::JsString::from_utf16(out)))
}

fn uri_encode(rt: &mut Runtime, val: JsValue, include_reserved: bool) -> JsResult<JsValue> {
    const HEX: &[u8; 16] = b"0123456789ABCDEF";
    let s = rt.to_js_string(val)?;
    let units = s.to_utf16_vec();
    let mut out = String::with_capacity(units.len());
    let mut i = 0usize;
    while i < units.len() {
        let cu = units[i];
        if cu < 0x80 && is_uri_unescaped(cu as u8, include_reserved) {
            out.push(cu as u8 as char);
            i += 1;
            continue;
        }
        let cp: u32 = if (0xDC00..=0xDFFF).contains(&cu) {
            return Err(throw_uri_error(rt, "URI malformed"));
        } else if (0xD800..=0xDBFF).contains(&cu) {
            if i + 1 >= units.len() {
                return Err(throw_uri_error(rt, "URI malformed"));
            }
            let lo = units[i + 1];
            if !(0xDC00..=0xDFFF).contains(&lo) {
                return Err(throw_uri_error(rt, "URI malformed"));
            }
            i += 2;
            0x10000 + ((u32::from(cu) - 0xD800) << 10) + (u32::from(lo) - 0xDC00)
        } else {
            i += 1;
            u32::from(cu)
        };
        let ch = char::from_u32(cp).ok_or_else(|| throw_uri_error(rt, "URI malformed"))?;
        let mut utf8 = [0u8; 4];
        for &b in ch.encode_utf8(&mut utf8).as_bytes() {
            out.push('%');
            out.push(HEX[(b >> 4) as usize] as char);
            out.push(HEX[(b & 0x0F) as usize] as char);
        }
    }
    Ok(rt.alloc_string(out))
}

fn hex_nibble_u16(cu: u16) -> Option<u8> {
    match cu {
        0x30..=0x39 => Some((cu - 0x30) as u8),
        0x41..=0x46 => Some((cu - 0x41 + 10) as u8),
        0x61..=0x66 => Some((cu - 0x61 + 10) as u8),
        _ => None,
    }
}

fn decode_pct_byte(units: &[u16], pos: usize) -> Option<u8> {
    if pos + 2 >= units.len() || units[pos] != u16::from(b'%') {
        return None;
    }
    let hi = hex_nibble_u16(units[pos + 1])?;
    let lo = hex_nibble_u16(units[pos + 2])?;
    Some((hi << 4) | lo)
}

fn uri_decode(rt: &mut Runtime, val: JsValue, preserve_reserved: bool) -> JsResult<JsValue> {
    let s = rt.to_js_string(val)?;
    let units = s.to_utf16_vec();
    let mut out: Vec<u16> = Vec::with_capacity(units.len());
    let mut i = 0usize;
    while i < units.len() {
        let cu = units[i];
        if cu != u16::from(b'%') {
            out.push(cu);
            i += 1;
            continue;
        }
        let start = i;
        let Some(b0) = decode_pct_byte(&units, i) else {
            return Err(throw_uri_error(rt, "URI malformed"));
        };
        i += 3;
        if (b0 & 0x80) == 0 {
            if preserve_reserved && is_uri_reserved_or_hash(b0) {
                out.extend_from_slice(&units[start..start + 3]);
            } else {
                out.push(u16::from(b0));
            }
            continue;
        }
        let n = b0.leading_ones() as usize;
        if !(2..=4).contains(&n) {
            return Err(throw_uri_error(rt, "URI malformed"));
        }
        let mut bytes = [0u8; 4];
        bytes[0] = b0;
        for b in &mut bytes[1..n] {
            let Some(bx) = decode_pct_byte(&units, i) else {
                return Err(throw_uri_error(rt, "URI malformed"));
            };
            if (bx & 0xC0) != 0x80 {
                return Err(throw_uri_error(rt, "URI malformed"));
            }
            *b = bx;
            i += 3;
        }
        let v: u32 = match n {
            2 => ((u32::from(bytes[0] & 0x1F)) << 6) | u32::from(bytes[1] & 0x3F),
            3 => {
                ((u32::from(bytes[0] & 0x0F)) << 12)
                    | ((u32::from(bytes[1] & 0x3F)) << 6)
                    | u32::from(bytes[2] & 0x3F)
            }
            4 => {
                ((u32::from(bytes[0] & 0x07)) << 18)
                    | ((u32::from(bytes[1] & 0x3F)) << 12)
                    | ((u32::from(bytes[2] & 0x3F)) << 6)
                    | u32::from(bytes[3] & 0x3F)
            }
            _ => unreachable!(),
        };
        let valid = match n {
            2 => v >= 0x80,
            3 => v >= 0x800 && !(0xD800..=0xDFFF).contains(&v),
            4 => (0x10000..=0x10FFFF).contains(&v),
            _ => false,
        };
        if !valid {
            return Err(throw_uri_error(rt, "URI malformed"));
        }
        if v < 0x10000 {
            out.push(v as u16);
        } else {
            let off = v - 0x10000;
            out.push((0xD800 + (off >> 10)) as u16);
            out.push((0xDC00 + (off & 0x3FF)) as u16);
        }
    }
    Ok(rt.alloc_string(crate::js_string::JsString::from_utf16(out)))
}

fn is_utf16_well_formed(units: &[u16]) -> bool {
    let mut i = 0;
    while i < units.len() {
        let cu = units[i];
        if (0xD800..=0xDBFF).contains(&cu) {
            if i + 1 >= units.len() || !(0xDC00..=0xDFFF).contains(&units[i + 1]) {
                return false;
            }
            i += 2;
        } else if (0xDC00..=0xDFFF).contains(&cu) {
            return false;
        } else {
            i += 1;
        }
    }
    true
}

fn to_utf16_well_formed(units: &[u16]) -> Vec<u16> {
    let mut out = Vec::with_capacity(units.len());
    let mut i = 0;
    while i < units.len() {
        let cu = units[i];
        if (0xD800..=0xDBFF).contains(&cu) {
            if i + 1 < units.len() && (0xDC00..=0xDFFF).contains(&units[i + 1]) {
                out.push(cu);
                out.push(units[i + 1]);
                i += 2;
            } else {
                out.push(0xFFFD);
                i += 1;
            }
        } else if (0xDC00..=0xDFFF).contains(&cu) {
            out.push(0xFFFD);
            i += 1;
        } else {
            out.push(cu);
            i += 1;
        }
    }
    out
}
