//! ECMAScript ES2022 `RegExp` constructor, `RegExp.prototype` accessors and
//! methods, `RegExp.prototype[@@match/@@matchAll/@@replace/@@search/@@split]`,
//! `%RegExpStringIteratorPrototype%`, `GetSubstitution`, and full ES2022
//! `String.prototype.{match, matchAll, replace, replaceAll, search, split}`.

use crate::builtins::{
    alloc_rooted_empty_array, define_data, define_method, define_to_string_tag, link_ctor_proto,
    push_array_elem,
};
use crate::gc::{JsObject, NativeFn, ObjectKind, PropertyAttrs, RegExpStringIterData};
use crate::intern::{
    SYM_CONSTRUCTOR, SYM_DOT_ALL, SYM_EXEC, SYM_FLAGS, SYM_GLOBAL, SYM_GROUPS, SYM_HAS_INDICES,
    SYM_IGNORE_CASE, SYM_INDEX, SYM_INDICES, SYM_INPUT, SYM_LAST_INDEX, SYM_LENGTH, SYM_MULTILINE,
    SYM_SOURCE, SYM_STICKY, SYM_UNICODE, SYM_UNICODE_SETS, SYM_WK_MATCH, SYM_WK_MATCH_ALL,
    SYM_WK_REPLACE, SYM_WK_SEARCH, SYM_WK_SPECIES, SYM_WK_SPLIT,
};
use crate::js_string::JsString;
use crate::regexp_bridge::{
    FLAG_GLOBAL, FLAG_HAS_INDICES, FLAG_STICKY, advance_js_string_index, escape_regexp_pattern,
    flags_to_string,
};
use crate::runtime::{MAX_ITER_ELEMS, Runtime};
use crate::value::{JsResult, JsThrow, JsValue, to_integer_or_infinity, to_uint32};

/// Installs `RegExp`, `RegExp.prototype`, and `%RegExpStringIteratorPrototype%`
/// onto `rt`.
pub fn install_regexp_builtins(rt: &mut Runtime) {
    let global = rt.global_obj;
    let re_proto = rt.intrinsics.regexp_proto;
    let re_ctor = rt.alloc_native_fn("RegExp", NativeFn::RegExpCtor, 2, true);
    rt.intrinsics.regexp_ctor = re_ctor;
    link_ctor_proto(rt, re_ctor, re_proto);
    define_method(rt, re_ctor, "escape", NativeFn::RegExpEscape, 1);

    // `RegExp[Symbol.species]` getter
    let species_getter =
        rt.alloc_native_fn("get [Symbol.species]", NativeFn::RegExpSpecies, 0, false);
    rt.define_own_accessor_property(
        re_ctor,
        SYM_WK_SPECIES,
        JsValue::from_object(species_getter),
        JsValue::UNDEFINED,
        PropertyAttrs::accessor(false, true),
    );

    // `RegExp.prototype` methods
    define_method(rt, re_proto, "exec", NativeFn::RegExpProtoExec, 1);
    define_method(rt, re_proto, "test", NativeFn::RegExpProtoTest, 1);
    define_method(rt, re_proto, "toString", NativeFn::RegExpProtoToString, 0);

    // `RegExp.prototype` getters
    for (sym, getter_name, func) in [
        (SYM_SOURCE, "get source", NativeFn::RegExpProtoSource),
        (SYM_FLAGS, "get flags", NativeFn::RegExpProtoFlags),
        (
            SYM_HAS_INDICES,
            "get hasIndices",
            NativeFn::RegExpProtoHasIndices,
        ),
        (SYM_GLOBAL, "get global", NativeFn::RegExpProtoGlobal),
        (
            SYM_IGNORE_CASE,
            "get ignoreCase",
            NativeFn::RegExpProtoIgnoreCase,
        ),
        (
            SYM_MULTILINE,
            "get multiline",
            NativeFn::RegExpProtoMultiline,
        ),
        (SYM_DOT_ALL, "get dotAll", NativeFn::RegExpProtoDotAll),
        (SYM_UNICODE, "get unicode", NativeFn::RegExpProtoUnicode),
        (
            SYM_UNICODE_SETS,
            "get unicodeSets",
            NativeFn::RegExpProtoUnicodeSets,
        ),
        (SYM_STICKY, "get sticky", NativeFn::RegExpProtoSticky),
    ] {
        let g = rt.alloc_native_fn(getter_name, func, 0, false);
        rt.define_own_accessor_property(
            re_proto,
            sym,
            JsValue::from_object(g),
            JsValue::UNDEFINED,
            PropertyAttrs::accessor(false, true),
        );
    }

    // `RegExp.prototype` well-known Symbol hooks
    for (sym, fn_name, func, arity) in [
        (
            SYM_WK_MATCH,
            "[Symbol.match]",
            NativeFn::RegExpProtoMatch,
            1,
        ),
        (
            SYM_WK_MATCH_ALL,
            "[Symbol.matchAll]",
            NativeFn::RegExpProtoMatchAll,
            1,
        ),
        (
            SYM_WK_REPLACE,
            "[Symbol.replace]",
            NativeFn::RegExpProtoReplace,
            2,
        ),
        (
            SYM_WK_SEARCH,
            "[Symbol.search]",
            NativeFn::RegExpProtoSearch,
            1,
        ),
        (
            SYM_WK_SPLIT,
            "[Symbol.split]",
            NativeFn::RegExpProtoSplit,
            2,
        ),
    ] {
        let f = rt.alloc_native_fn(fn_name, func, arity, false);
        rt.define_own_data_property(
            re_proto,
            sym,
            JsValue::from_object(f),
            PropertyAttrs::METHOD_DEFAULT,
        );
    }

    // `%RegExpStringIteratorPrototype%`
    let iter_proto = rt.intrinsics.regexp_string_iterator_proto;
    define_method(
        rt,
        iter_proto,
        "next",
        NativeFn::RegExpStringIterProtoNext,
        0,
    );
    define_to_string_tag(rt, iter_proto, "RegExp String Iterator");

    // Global `RegExp`
    define_data(
        rt,
        global,
        "RegExp",
        JsValue::from_object(re_ctor),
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

#[inline]
fn to_length_u64(rt: &mut Runtime, v: JsValue) -> JsResult<u64> {
    let n = to_integer_or_infinity(rt.to_number(v)?);
    if n <= 0.0 {
        Ok(0)
    } else if n >= 9_007_199_254_740_991.0 {
        Ok(9_007_199_254_740_991)
    } else {
        Ok(n as u64)
    }
}

#[inline]
fn require_object_coercible(rt: &mut Runtime, v: JsValue, method: &str) -> JsResult<()> {
    if v.is_nullish() {
        rt.throw_type_error(&format!("{method} called on null or undefined"));
        return Err(JsThrow);
    }
    Ok(())
}

/// ECMA-262 22.2.3.1 `RegExp(pattern, flags)`.
pub fn regexp_ctor(
    rt: &mut Runtime,
    pattern: JsValue,
    flags: JsValue,
    is_construct: bool,
) -> JsResult<JsValue> {
    let pattern_is_regexp = rt.is_regexp(pattern)?;

    if !is_construct && pattern_is_regexp && flags.is_undefined() {
        let pat_ctor = rt.get_property_sym(pattern, SYM_CONSTRUCTOR)?;
        if rt.same_value(pat_ctor, JsValue::from_object(rt.intrinsics.regexp_ctor)) {
            return Ok(pattern);
        }
    }

    let (pat_str, flags_str) = if let Some(pat_ref) = pattern.as_object_ref()
        && let ObjectKind::RegExp(re) = &rt.heap.get_object(pat_ref).kind
    {
        let p = re.source.clone();
        let f_existing = flags_to_string(re.flags);
        let f = if flags.is_undefined() {
            f_existing
        } else {
            rt.to_string_rust(flags)?
        };
        (p, f)
    } else if pattern_is_regexp {
        let p_val = rt.get_property_sym(pattern, SYM_SOURCE)?;
        let saved = rt.shadow.sp();
        root_push(rt, p_val)?;
        let f_val = if flags.is_undefined() {
            let r = rt.get_property_sym(pattern, SYM_FLAGS);
            if r.is_err() {
                rt.shadow.pop_to(saved);
                return Err(JsThrow);
            }
            r?
        } else {
            flags
        };
        let p_res = if p_val.is_undefined() {
            Ok(String::new())
        } else {
            rt.to_string_rust(p_val)
        };
        let f_res = match p_res {
            Ok(p) => {
                if f_val.is_undefined() {
                    Ok((p, String::new()))
                } else {
                    rt.to_string_rust(f_val).map(|f| (p, f))
                }
            }
            Err(e) => Err(e),
        };
        rt.shadow.pop_to(saved);
        f_res?
    } else {
        let p = if pattern.is_undefined() {
            String::new()
        } else {
            rt.to_string_rust(pattern)?
        };
        let f = if flags.is_undefined() {
            String::new()
        } else {
            rt.to_string_rust(flags)?
        };
        (p, f)
    };

    let re_ref = rt.alloc_regexp(&pat_str, &flags_str, None)?;
    Ok(JsValue::from_object(re_ref))
}

/// Helper for `RegExp.prototype.<flag>` getters (`hasIndices`, `global`, etc.).
pub fn regexp_flag_getter(rt: &mut Runtime, this_arg: JsValue, flag_bit: u8) -> JsResult<JsValue> {
    let Some(obj_ref) = this_arg.as_object_ref() else {
        rt.throw_type_error("RegExp.prototype flag getter called on non-object");
        return Err(JsThrow);
    };
    if let ObjectKind::RegExp(re) = &rt.heap.get_object(obj_ref).kind {
        return Ok(JsValue::from_bool((re.flags & flag_bit) != 0));
    }
    if obj_ref == rt.intrinsics.regexp_proto {
        return Ok(JsValue::UNDEFINED);
    }
    rt.throw_type_error("RegExp.prototype flag getter called on incompatible receiver");
    Err(JsThrow)
}

/// `get RegExp.prototype.source` (ECMA-262 22.2.5.12).
pub fn regexp_proto_source(rt: &mut Runtime, this_arg: JsValue) -> JsResult<JsValue> {
    let Some(obj_ref) = this_arg.as_object_ref() else {
        rt.throw_type_error("get RegExp.prototype.source called on non-object");
        return Err(JsThrow);
    };
    if let ObjectKind::RegExp(re) = &rt.heap.get_object(obj_ref).kind {
        let escaped = escape_regexp_pattern(&re.source);
        return Ok(rt.alloc_string(escaped));
    }
    if obj_ref == rt.intrinsics.regexp_proto {
        return Ok(rt.alloc_string("(?:)".to_owned()));
    }
    rt.throw_type_error("get RegExp.prototype.source called on incompatible receiver");
    Err(JsThrow)
}

/// `get RegExp.prototype.flags` (ECMA-262 22.2.5.4 — generic over any Object).
pub fn regexp_proto_flags(rt: &mut Runtime, this_arg: JsValue) -> JsResult<JsValue> {
    if !this_arg.is_object() {
        rt.throw_type_error("get RegExp.prototype.flags called on non-object");
        return Err(JsThrow);
    }
    let mut out = String::with_capacity(8);
    for (sym, ch) in [
        (SYM_HAS_INDICES, 'd'),
        (SYM_GLOBAL, 'g'),
        (SYM_IGNORE_CASE, 'i'),
        (SYM_MULTILINE, 'm'),
        (SYM_DOT_ALL, 's'),
        (SYM_UNICODE, 'u'),
        (SYM_UNICODE_SETS, 'v'),
        (SYM_STICKY, 'y'),
    ] {
        let v = rt.get_property_sym(this_arg, sym)?;
        if rt.to_boolean(v) {
            out.push(ch);
        }
    }
    Ok(rt.alloc_string(out))
}

/// `RegExp.prototype.toString()` (ECMA-262 22.2.5.16 — generic over any Object).
pub fn regexp_proto_to_string(rt: &mut Runtime, this_arg: JsValue) -> JsResult<JsValue> {
    if !this_arg.is_object() {
        rt.throw_type_error("RegExp.prototype.toString requires an object receiver");
        return Err(JsThrow);
    }
    let src_val = rt.get_property_sym(this_arg, SYM_SOURCE)?;
    let pattern = rt.to_string_rust(src_val)?;
    let flg_val = rt.get_property_sym(this_arg, SYM_FLAGS)?;
    let flags = rt.to_string_rust(flg_val)?;
    Ok(rt.alloc_string(format!("/{pattern}/{flags}")))
}

/// ECMA-262 22.2.5.2.2 `RegExpBuiltinExec(R, S)`.
///
/// `s_val` must be a GC string (`JsValue::is_string()`); it is shared directly
/// as `result.input` with zero cloning across global match/replace loops.
pub fn regexp_builtin_exec(rt: &mut Runtime, rx_val: JsValue, s_val: JsValue) -> JsResult<JsValue> {
    let Some(rx_ref) = rx_val.as_object_ref() else {
        rt.throw_type_error("RegExp.prototype.exec called on incompatible receiver");
        return Err(JsThrow);
    };
    let (handle, flags, capture_count, named_groups) = match &rt.heap.get_object(rx_ref).kind {
        ObjectKind::RegExp(re) => (
            re.handle,
            re.flags,
            re.capture_count,
            re.named_groups.clone(),
        ),
        _ => {
            rt.throw_type_error("RegExp.prototype.exec called on incompatible receiver");
            return Err(JsThrow);
        }
    };
    let s_ref = s_val
        .as_string_ref()
        .expect("regexp_builtin_exec expects string");

    let saved_sp = rt.shadow.sp();
    let res = (|| -> JsResult<JsValue> {
        root_push(rt, s_val)?;
        let length = rt.heap.get_string(s_ref).utf16_len() as u64;
        let last_index_val = rt.get_property_sym(rx_val, SYM_LAST_INDEX)?;
        let mut last_index = to_length_u64(rt, last_index_val)?;

        let global = (flags & FLAG_GLOBAL) != 0;
        let sticky = (flags & FLAG_STICKY) != 0;
        let has_indices = (flags & FLAG_HAS_INDICES) != 0;
        if !global && !sticky {
            last_index = 0;
        }

        if last_index > length {
            if global || sticky {
                rt.set_property_sym(rx_val, SYM_LAST_INDEX, JsValue::from_i32(0), true)?;
            }
            return Ok(JsValue::NULL);
        }

        let groups = match rt.heap.regexp.exec_js_string(
            handle,
            usize::from(capture_count) + 1,
            rt.heap.get_string(s_ref),
            last_index as usize,
            sticky,
        ) {
            Ok(Some(g)) => g,
            Ok(None) => {
                if global || sticky {
                    rt.set_property_sym(rx_val, SYM_LAST_INDEX, JsValue::from_i32(0), true)?;
                }
                return Ok(JsValue::NULL);
            }
            Err(crate::regexp_bridge::RegExpBridgeError::LimitExceeded(msg)) => {
                rt.throw_range_error(&msg);
                return Err(JsThrow);
            }
            Err(crate::regexp_bridge::RegExpBridgeError::InvalidHandle) => {
                rt.throw_range_error("Invalid or stale RegExp handle");
                return Err(JsThrow);
            }
            Err(crate::regexp_bridge::RegExpBridgeError::Syntax(msg)) => {
                rt.throw_syntax_error(&msg);
                return Err(JsThrow);
            }
        };

        let match_start = groups[0].0 as usize;
        let match_end = groups[0].1 as usize;
        if global || sticky {
            rt.set_property_sym(
                rx_val,
                SYM_LAST_INDEX,
                JsValue::from_number(match_end as f64),
                true,
            )?;
        }

        let (_, arr_val, arr_ref) = alloc_rooted_empty_array(rt)?;
        rt.define_own_data_property(
            arr_ref,
            SYM_INDEX,
            JsValue::from_number(match_start as f64),
            PropertyAttrs::DATA_DEFAULT,
        );
        rt.define_own_data_property(arr_ref, SYM_INPUT, s_val, PropertyAttrs::DATA_DEFAULT);

        let full_slice = rt.heap.get_string(s_ref).slice_u16(match_start, match_end);
        let full_match = rt.alloc_string(full_slice);
        push_array_elem(rt, arr_ref, full_match);

        for &(gs, ge) in &groups[1..] {
            let elem = if gs < 0 || ge < 0 {
                JsValue::UNDEFINED
            } else {
                let cap_slice = rt
                    .heap
                    .get_string(s_ref)
                    .slice_u16(gs as usize, ge as usize);
                rt.alloc_string(cap_slice)
            };
            push_array_elem(rt, arr_ref, elem);
        }

        // `groups` object (`Object.create(null)` when pattern has named groups, else `undefined`)
        let groups_val = if named_groups.is_empty() {
            JsValue::UNDEFINED
        } else {
            let g_obj = rt.heap.alloc_object(JsObject::new_ordinary(None));
            let gv = JsValue::from_object(g_obj);
            root_push(rt, gv)?;
            for (g_idx, name) in &named_groups {
                let captured = match &rt.heap.get_object(arr_ref).kind {
                    ObjectKind::Array(elems) => elems
                        .get(usize::from(*g_idx))
                        .copied()
                        .unwrap_or(JsValue::UNDEFINED),
                    _ => JsValue::UNDEFINED,
                };
                let sym = rt.interner.intern(name);
                if !captured.is_undefined() || !rt.has_own_property(g_obj, sym) {
                    rt.define_own_data_property(g_obj, sym, captured, PropertyAttrs::DATA_DEFAULT);
                }
            }
            gv
        };
        rt.define_own_data_property(arr_ref, SYM_GROUPS, groups_val, PropertyAttrs::DATA_DEFAULT);

        // `indices` array (`MakeIndicesArray` for ES2022 `d` flag)
        if has_indices {
            let (_, ind_val, ind_ref) = alloc_rooted_empty_array(rt)?;
            for &(gs, ge) in &groups {
                let pair_val = if gs < 0 || ge < 0 {
                    JsValue::UNDEFINED
                } else {
                    rt.alloc_array(vec![
                        JsValue::from_number(gs as f64),
                        JsValue::from_number(ge as f64),
                    ])
                };
                push_array_elem(rt, ind_ref, pair_val);
            }
            let ind_groups_val = if named_groups.is_empty() {
                JsValue::UNDEFINED
            } else {
                let ig_obj = rt.heap.alloc_object(JsObject::new_ordinary(None));
                let igv = JsValue::from_object(ig_obj);
                root_push(rt, igv)?;
                for (g_idx, name) in &named_groups {
                    let pair = match &rt.heap.get_object(ind_ref).kind {
                        ObjectKind::Array(elems) => elems
                            .get(usize::from(*g_idx))
                            .copied()
                            .unwrap_or(JsValue::UNDEFINED),
                        _ => JsValue::UNDEFINED,
                    };
                    let sym = rt.interner.intern(name);
                    if !pair.is_undefined() || !rt.has_own_property(ig_obj, sym) {
                        rt.define_own_data_property(ig_obj, sym, pair, PropertyAttrs::DATA_DEFAULT);
                    }
                }
                igv
            };
            rt.define_own_data_property(
                ind_ref,
                SYM_GROUPS,
                ind_groups_val,
                PropertyAttrs::DATA_DEFAULT,
            );
            rt.define_own_data_property(arr_ref, SYM_INDICES, ind_val, PropertyAttrs::DATA_DEFAULT);
        }

        Ok(arr_val)
    })();
    rt.shadow.pop_to(saved_sp);
    res
}

/// ECMA-262 22.2.5.2.1 `RegExpExec(R, S)`.
pub fn regexp_exec(rt: &mut Runtime, rx_val: JsValue, s_val: JsValue) -> JsResult<JsValue> {
    let exec_fn = rt.get_property_sym(rx_val, SYM_EXEC)?;
    if rt.is_callable(exec_fn) {
        let result = rt.call_value(exec_fn, rx_val, &[s_val])?;
        if !result.is_object() && !result.is_null() {
            rt.throw_type_error("RegExp exec method returned non-object non-null value");
            return Err(JsThrow);
        }
        return Ok(result);
    }
    let s_js = if s_val.is_string() {
        s_val
    } else {
        let s = rt.to_js_string(s_val)?;
        rt.alloc_string(s)
    };
    regexp_builtin_exec(rt, rx_val, s_js)
}

/// `RegExp.prototype.exec(string)` (ECMA-262 22.2.5.2).
pub fn regexp_proto_exec(rt: &mut Runtime, this_arg: JsValue, arg0: JsValue) -> JsResult<JsValue> {
    let Some(rx_ref) = this_arg.as_object_ref() else {
        rt.throw_type_error("RegExp.prototype.exec called on incompatible receiver");
        return Err(JsThrow);
    };
    if !matches!(rt.heap.get_object(rx_ref).kind, ObjectKind::RegExp(_)) {
        rt.throw_type_error("RegExp.prototype.exec called on incompatible receiver");
        return Err(JsThrow);
    }
    let s_js = if arg0.is_string() {
        arg0
    } else {
        let s = rt.to_js_string(arg0)?;
        rt.alloc_string(s)
    };
    regexp_builtin_exec(rt, this_arg, s_js)
}

/// `RegExp.prototype.test(S)` (ECMA-262 22.2.5.15).
pub fn regexp_proto_test(rt: &mut Runtime, this_arg: JsValue, arg0: JsValue) -> JsResult<JsValue> {
    if !this_arg.is_object() {
        rt.throw_type_error("RegExp.prototype.test called on non-object");
        return Err(JsThrow);
    }
    let s_val = if arg0.is_string() {
        arg0
    } else {
        let s = rt.to_js_string(arg0)?;
        rt.alloc_string(s)
    };
    let saved = rt.shadow.sp();
    root_push(rt, s_val)?;
    let res = regexp_exec(rt, this_arg, s_val);
    rt.shadow.pop_to(saved);
    Ok(JsValue::from_bool(!res?.is_null()))
}

/// `RegExp.prototype[Symbol.match](string)` (ECMA-262 22.2.5.6).
pub fn regexp_proto_match(rt: &mut Runtime, this_arg: JsValue, arg0: JsValue) -> JsResult<JsValue> {
    if !this_arg.is_object() {
        rt.throw_type_error("RegExp.prototype[Symbol.match] called on non-object");
        return Err(JsThrow);
    }
    let s_str = rt.to_js_string(arg0)?;
    let saved = rt.shadow.sp();
    let res = (|| -> JsResult<JsValue> {
        let s_val = rt.alloc_string(s_str.clone());
        root_push(rt, s_val)?;
        let flags_v = rt.get_property_sym(this_arg, SYM_FLAGS)?;
        let flags_str = rt.to_string_rust(flags_v)?;
        let global = flags_str.contains('g');
        if !global {
            return regexp_exec(rt, this_arg, s_val);
        }
        let full_unicode = flags_str.contains('u') || flags_str.contains('v');
        rt.set_property_sym(this_arg, SYM_LAST_INDEX, JsValue::from_i32(0), true)?;

        let (_, out_val, out_ref) = alloc_rooted_empty_array(rt)?;
        let mut count = 0usize;
        loop {
            let result = regexp_exec(rt, this_arg, s_val)?;
            if result.is_null() {
                return Ok(if count == 0 { JsValue::NULL } else { out_val });
            }
            if count >= MAX_ITER_ELEMS {
                rt.throw_range_error("RegExp match exceeded maximum result count");
                return Err(JsThrow);
            }
            let r_sp = rt.shadow.sp();
            root_push(rt, result)?;
            let m0 = rt.get_property_val(result, JsValue::from_i32(0));
            let m0_val = match m0 {
                Ok(v) => v,
                Err(e) => {
                    rt.shadow.pop_to(r_sp);
                    return Err(e);
                }
            };
            let match_str = match rt.to_js_string(m0_val) {
                Ok(s) => s,
                Err(e) => {
                    rt.shadow.pop_to(r_sp);
                    return Err(e);
                }
            };
            rt.shadow.pop_to(r_sp);
            let is_empty = match_str.is_empty();
            let mv = rt.alloc_string(match_str);
            push_array_elem(rt, out_ref, mv);
            count += 1;
            if is_empty {
                let li_val = rt.get_property_sym(this_arg, SYM_LAST_INDEX)?;
                let this_idx = to_length_u64(rt, li_val)?;
                let next_idx = advance_js_string_index(&s_str, this_idx, full_unicode);
                rt.set_property_sym(
                    this_arg,
                    SYM_LAST_INDEX,
                    JsValue::from_number(next_idx as f64),
                    true,
                )?;
            }
        }
    })();
    rt.shadow.pop_to(saved);
    res
}

/// `RegExp.prototype[Symbol.matchAll](string)` (ECMA-262 22.2.5.7).
pub fn regexp_proto_match_all(
    rt: &mut Runtime,
    this_arg: JsValue,
    arg0: JsValue,
) -> JsResult<JsValue> {
    if !this_arg.is_object() {
        rt.throw_type_error("RegExp.prototype[Symbol.matchAll] called on non-object");
        return Err(JsThrow);
    }
    let s_str = rt.to_js_string(arg0)?;
    let saved = rt.shadow.sp();
    let res = (|| -> JsResult<JsValue> {
        let s_val = rt.alloc_string(s_str);
        root_push(rt, s_val)?;
        let species = rt.species_constructor(this_arg, rt.intrinsics.regexp_ctor)?;
        root_push(rt, species)?;
        let flags_v = rt.get_property_sym(this_arg, SYM_FLAGS)?;
        let flags_str = rt.to_string_rust(flags_v)?;
        let flags_val = rt.alloc_string(flags_str.clone());
        root_push(rt, flags_val)?;
        let matcher = rt.construct_value(species, &[this_arg, flags_val])?;
        root_push(rt, matcher)?;
        let Some(matcher_ref) = matcher.as_object_ref() else {
            rt.throw_type_error("Species constructor did not return an object");
            return Err(JsThrow);
        };
        let li_val = rt.get_property_sym(this_arg, SYM_LAST_INDEX)?;
        let last_index = to_length_u64(rt, li_val)?;
        rt.set_property_sym(
            matcher,
            SYM_LAST_INDEX,
            JsValue::from_number(last_index as f64),
            true,
        )?;
        let global = flags_str.contains('g');
        let unicode = flags_str.contains('u') || flags_str.contains('v');
        let s_ref = s_val.as_string_ref().expect("string ref");
        let mut obj = JsObject::new_ordinary(Some(rt.intrinsics.regexp_string_iterator_proto));
        obj.kind = ObjectKind::RegExpStringIterator(RegExpStringIterData {
            regexp: matcher_ref,
            string: s_ref,
            global,
            unicode,
            done: false,
        });
        let iter_ref = rt.heap.alloc_object(obj);
        Ok(JsValue::from_object(iter_ref))
    })();
    rt.shadow.pop_to(saved);
    res
}

/// `%RegExpStringIteratorPrototype%.next()` (ECMA-262 22.2.7.2.1).
pub fn regexp_string_iter_next(rt: &mut Runtime, this_arg: JsValue) -> JsResult<JsValue> {
    let Some(iter_ref) = this_arg.as_object_ref() else {
        rt.throw_type_error("%RegExpStringIteratorPrototype%.next called on non-object");
        return Err(JsThrow);
    };
    let data = match rt.heap.get_object(iter_ref).kind {
        ObjectKind::RegExpStringIterator(d) => d,
        _ => {
            rt.throw_type_error(
                "%RegExpStringIteratorPrototype%.next called on incompatible receiver",
            );
            return Err(JsThrow);
        }
    };
    if data.done {
        return rt.alloc_iter_result(JsValue::UNDEFINED, true);
    }
    let rx_val = JsValue::from_object(data.regexp);
    let s_val = JsValue::from_string(data.string);
    let saved = rt.shadow.sp();
    let res = (|| -> JsResult<JsValue> {
        let m = regexp_exec(rt, rx_val, s_val)?;
        if m.is_null() {
            if let ObjectKind::RegExpStringIterator(d) = &mut rt.heap.get_object_mut(iter_ref).kind
            {
                d.done = true;
            }
            return rt.alloc_iter_result(JsValue::UNDEFINED, true);
        }
        root_push(rt, m)?;
        if data.global {
            let m0 = rt.get_property_val(m, JsValue::from_i32(0))?;
            let m0_str = rt.to_string_rust(m0)?;
            if m0_str.is_empty() {
                let li_val = rt.get_property_sym(rx_val, SYM_LAST_INDEX)?;
                let this_idx = to_length_u64(rt, li_val)?;
                let next_idx = crate::regexp_bridge::advance_js_string_index(
                    rt.heap.get_string(data.string),
                    this_idx,
                    data.unicode,
                );
                rt.set_property_sym(
                    rx_val,
                    SYM_LAST_INDEX,
                    JsValue::from_number(next_idx as f64),
                    true,
                )?;
            }
        } else if let ObjectKind::RegExpStringIterator(d) =
            &mut rt.heap.get_object_mut(iter_ref).kind
        {
            d.done = true;
        }
        rt.alloc_iter_result(m, false)
    })();
    rt.shadow.pop_to(saved);
    res
}

/// `RegExp.prototype[Symbol.search](string)` (ECMA-262 22.2.5.11).
pub fn regexp_proto_search(
    rt: &mut Runtime,
    this_arg: JsValue,
    arg0: JsValue,
) -> JsResult<JsValue> {
    if !this_arg.is_object() {
        rt.throw_type_error("RegExp.prototype[Symbol.search] called on non-object");
        return Err(JsThrow);
    }
    let s_str = rt.to_js_string(arg0)?;
    let saved = rt.shadow.sp();
    let res = (|| -> JsResult<JsValue> {
        let s_val = rt.alloc_string(s_str);
        root_push(rt, s_val)?;
        let prev_li = rt.get_property_sym(this_arg, SYM_LAST_INDEX)?;
        root_push(rt, prev_li)?;
        let zero = JsValue::from_i32(0);
        if !rt.same_value(prev_li, zero) {
            rt.set_property_sym(this_arg, SYM_LAST_INDEX, zero, true)?;
        }
        let result = regexp_exec(rt, this_arg, s_val)?;
        root_push(rt, result)?;
        let cur_li = rt.get_property_sym(this_arg, SYM_LAST_INDEX)?;
        if !rt.same_value(cur_li, prev_li) {
            rt.set_property_sym(this_arg, SYM_LAST_INDEX, prev_li, true)?;
        }
        if result.is_null() {
            Ok(JsValue::from_i32(-1))
        } else {
            rt.get_property_sym(result, SYM_INDEX)
        }
    })();
    rt.shadow.pop_to(saved);
    res
}

/// `RegExp.prototype[Symbol.replace](string, replaceValue)` (ECMA-262 22.2.5.10).
pub fn regexp_proto_replace(
    rt: &mut Runtime,
    this_arg: JsValue,
    arg0: JsValue,
    arg1: JsValue,
) -> JsResult<JsValue> {
    if !this_arg.is_object() {
        rt.throw_type_error("RegExp.prototype[Symbol.replace] called on non-object");
        return Err(JsThrow);
    }
    let s_str = rt.to_js_string(arg0)?;
    let length_s = s_str.utf16_len();
    let functional_replace = rt.is_callable(arg1);
    let replace_str = if !functional_replace {
        rt.to_js_string(arg1)?
    } else {
        JsString::empty()
    };

    let saved = rt.shadow.sp();
    let res = (|| -> JsResult<JsValue> {
        let s_val = rt.alloc_string(s_str.clone());
        root_push(rt, s_val)?;
        let flags_v = rt.get_property_sym(this_arg, SYM_FLAGS)?;
        let flags_str = rt.to_string_rust(flags_v)?;
        let global = flags_str.contains('g');
        let full_unicode = if global {
            let u = flags_str.contains('u') || flags_str.contains('v');
            rt.set_property_sym(this_arg, SYM_LAST_INDEX, JsValue::from_i32(0), true)?;
            u
        } else {
            false
        };

        // Root collected matches in a single GC-traced array (1 shadow slot) so
        // strings with >16,384 matches never exhaust SHADOW_STACK_CAPACITY.
        let (_, _results_val, results_ref) = alloc_rooted_empty_array(rt)?;
        let mut results_count = 0usize;
        loop {
            let result = regexp_exec(rt, this_arg, s_val)?;
            if result.is_null() {
                break;
            }
            if results_count >= MAX_ITER_ELEMS {
                rt.throw_range_error("RegExp replace exceeded maximum match count");
                return Err(JsThrow);
            }
            push_array_elem(rt, results_ref, result);
            results_count += 1;
            if !global {
                break;
            }
            let m0 = rt.get_property_val(result, JsValue::from_i32(0))?;
            let m0_str = rt.to_js_string(m0)?;
            if m0_str.is_empty() {
                let li_val = rt.get_property_sym(this_arg, SYM_LAST_INDEX)?;
                let this_idx = to_length_u64(rt, li_val)?;
                let next_idx = advance_js_string_index(&s_str, this_idx, full_unicode);
                rt.set_property_sym(
                    this_arg,
                    SYM_LAST_INDEX,
                    JsValue::from_number(next_idx as f64),
                    true,
                )?;
            }
        }

        let mut accumulated: Vec<u16> = Vec::new();
        let mut next_source_pos = 0usize;
        for r_idx in 0..results_count {
            let result = match &rt.heap.get_object(results_ref).kind {
                ObjectKind::Array(elems) => elems[r_idx],
                _ => JsValue::UNDEFINED,
            };
            let iter_sp = rt.shadow.sp();
            let step_res = (|| -> JsResult<()> {
                let len_val = rt.get_property_sym(result, SYM_LENGTH)?;
                let n_captures = (to_length_u64(rt, len_val)? as usize).saturating_sub(1);
                let m0_val = rt.get_property_val(result, JsValue::from_i32(0))?;
                let matched = rt.to_js_string(m0_val)?;
                let match_length = matched.utf16_len();
                let idx_val = rt.get_property_sym(result, SYM_INDEX)?;
                let pos_f = to_integer_or_infinity(rt.to_number(idx_val)?);
                let position = if pos_f <= 0.0 {
                    0usize
                } else if pos_f >= length_s as f64 {
                    length_s
                } else {
                    pos_f as usize
                };

                let mut captures: Vec<Option<JsString>> = Vec::with_capacity(n_captures);
                for n in 1..=n_captures {
                    let cap_v = rt.get_property_val(result, JsValue::from_number(n as f64))?;
                    if cap_v.is_undefined() {
                        captures.push(None);
                    } else {
                        captures.push(Some(rt.to_js_string(cap_v)?));
                    }
                }
                let named_captures = rt.get_property_sym(result, SYM_GROUPS)?;
                root_push(rt, named_captures)?;

                let replacement = if functional_replace {
                    let mut call_args: Vec<JsValue> = Vec::with_capacity(captures.len() + 4);
                    let mv = rt.alloc_string(matched.clone());
                    root_push(rt, mv)?;
                    call_args.push(mv);
                    for cap in &captures {
                        let cv = match cap {
                            Some(cs) => {
                                let v = rt.alloc_string(cs.clone());
                                root_push(rt, v)?;
                                v
                            }
                            None => JsValue::UNDEFINED,
                        };
                        call_args.push(cv);
                    }
                    call_args.push(JsValue::from_number(position as f64));
                    call_args.push(s_val);
                    if !named_captures.is_undefined() {
                        call_args.push(named_captures);
                    }
                    let rv = rt.call_value(arg1, JsValue::UNDEFINED, &call_args)?;
                    rt.to_js_string(rv)?
                } else {
                    let nc_obj = if named_captures.is_undefined() {
                        JsValue::UNDEFINED
                    } else if named_captures.is_null() {
                        rt.throw_type_error("Cannot convert null to object");
                        return Err(JsThrow);
                    } else {
                        named_captures
                    };
                    get_substitution(
                        rt,
                        &matched,
                        &s_str,
                        position,
                        &captures,
                        nc_obj,
                        &replace_str,
                    )?
                };

                if position >= next_source_pos {
                    s_str
                        .slice_u16(next_source_pos, position)
                        .push_units_to(&mut accumulated);
                    replacement.push_units_to(&mut accumulated);
                    next_source_pos = position + match_length;
                }
                Ok(())
            })();
            rt.shadow.pop_to(iter_sp);
            step_res?;
        }
        if next_source_pos < length_s {
            s_str
                .slice_u16(next_source_pos, length_s)
                .push_units_to(&mut accumulated);
        }
        Ok(rt.alloc_string(JsString::from_utf16(accumulated)))
    })();
    rt.shadow.pop_to(saved);
    res
}

/// `RegExp.prototype[Symbol.split](string, limit)` (ECMA-262 22.2.5.13).
pub fn regexp_proto_split(
    rt: &mut Runtime,
    this_arg: JsValue,
    arg0: JsValue,
    arg1: JsValue,
) -> JsResult<JsValue> {
    if !this_arg.is_object() {
        rt.throw_type_error("RegExp.prototype[Symbol.split] called on non-object");
        return Err(JsThrow);
    }
    let s_str = rt.to_js_string(arg0)?;
    let saved = rt.shadow.sp();
    let res = (|| -> JsResult<JsValue> {
        let s_val = rt.alloc_string(s_str.clone());
        root_push(rt, s_val)?;
        let species = rt.species_constructor(this_arg, rt.intrinsics.regexp_ctor)?;
        root_push(rt, species)?;
        let flags_v = rt.get_property_sym(this_arg, SYM_FLAGS)?;
        let flags_str = rt.to_string_rust(flags_v)?;
        let unicode_matching = flags_str.contains('u') || flags_str.contains('v');
        let new_flags = if flags_str.contains('y') {
            flags_str
        } else {
            format!("{flags_str}y")
        };
        let new_flags_val = rt.alloc_string(new_flags);
        root_push(rt, new_flags_val)?;
        let splitter = rt.construct_value(species, &[this_arg, new_flags_val])?;
        root_push(rt, splitter)?;

        let (_, out_val, out_ref) = alloc_rooted_empty_array(rt)?;
        let lim = if arg1.is_undefined() {
            u32::MAX
        } else {
            to_uint32(rt.to_number(arg1)?)
        };
        if lim == 0 {
            return Ok(out_val);
        }
        let size = s_str.utf16_len();
        if size == 0 {
            let z = regexp_exec(rt, splitter, s_val)?;
            if z.is_null() {
                push_array_elem(rt, out_ref, s_val);
            }
            return Ok(out_val);
        }

        let mut p = 0usize;
        let mut q = 0usize;
        let mut len_a = 0u32;
        while q < size {
            rt.set_property_sym(
                splitter,
                SYM_LAST_INDEX,
                JsValue::from_number(q as f64),
                true,
            )?;
            let z = regexp_exec(rt, splitter, s_val)?;
            if z.is_null() {
                q = advance_js_string_index(&s_str, q as u64, unicode_matching) as usize;
                continue;
            }
            let z_sp = rt.shadow.sp();
            root_push(rt, z)?;
            let e_res = (|| -> JsResult<usize> {
                let li_val = rt.get_property_sym(splitter, SYM_LAST_INDEX)?;
                let e = (to_length_u64(rt, li_val)? as usize).min(size);
                Ok(e)
            })();
            let e = match e_res {
                Ok(v) => v,
                Err(err) => {
                    rt.shadow.pop_to(z_sp);
                    return Err(err);
                }
            };
            if e == p {
                rt.shadow.pop_to(z_sp);
                q = advance_js_string_index(&s_str, q as u64, unicode_matching) as usize;
                continue;
            }
            let t = rt.alloc_string(s_str.slice_u16(p, q));
            push_array_elem(rt, out_ref, t);
            len_a += 1;
            if len_a == lim {
                rt.shadow.pop_to(z_sp);
                return Ok(out_val);
            }
            p = e;
            let num_caps_res = (|| -> JsResult<usize> {
                let l_val = rt.get_property_sym(z, SYM_LENGTH)?;
                Ok((to_length_u64(rt, l_val)? as usize).saturating_sub(1))
            })();
            let num_caps = match num_caps_res {
                Ok(n) => n,
                Err(err) => {
                    rt.shadow.pop_to(z_sp);
                    return Err(err);
                }
            };
            for i in 1..=num_caps {
                let next_cap = match rt.get_property_val(z, JsValue::from_number(i as f64)) {
                    Ok(v) => v,
                    Err(err) => {
                        rt.shadow.pop_to(z_sp);
                        return Err(err);
                    }
                };
                push_array_elem(rt, out_ref, next_cap);
                len_a += 1;
                if len_a == lim {
                    rt.shadow.pop_to(z_sp);
                    return Ok(out_val);
                }
            }
            rt.shadow.pop_to(z_sp);
            q = p;
        }
        let tail = rt.alloc_string(s_str.slice_u16(p, size));
        push_array_elem(rt, out_ref, tail);
        Ok(out_val)
    })();
    rt.shadow.pop_to(saved);
    res
}

/// ECMA-262 22.1.3.18.1 `GetSubstitution(matched, str, position, captures, namedCaptures, replacementTemplate)`.
pub fn get_substitution(
    rt: &mut Runtime,
    matched: &JsString,
    full_str: &JsString,
    position_u16: usize,
    captures: &[Option<JsString>],
    named_captures: JsValue,
    template: &JsString,
) -> JsResult<JsString> {
    let tpl_units = template.to_utf16_vec();
    if !tpl_units.contains(&(b'$' as u16)) {
        return Ok(template.clone());
    }
    let len = tpl_units.len();
    let match_len = matched.utf16_len();
    let str_len = full_str.utf16_len();
    let tail_pos = position_u16 + match_len;
    let m = captures.len();

    let mut out: Vec<u16> = Vec::with_capacity(len + 16);
    let mut i = 0usize;
    while i < len {
        if tpl_units[i] != u16::from(b'$') {
            let next_dollar = tpl_units[i..]
                .iter()
                .position(|&u| u == u16::from(b'$'))
                .map_or(len, |off| i + off);
            out.extend_from_slice(&tpl_units[i..next_dollar]);
            i = next_dollar;
            continue;
        }
        if i + 1 >= len {
            out.push(u16::from(b'$'));
            break;
        }
        match tpl_units[i + 1] {
            0x24 /* '$' */ => {
                out.push(u16::from(b'$'));
                i += 2;
            }
            0x26 /* '&' */ => {
                matched.push_units_to(&mut out);
                i += 2;
            }
            0x60 /* '`' */ => {
                full_str.slice_u16(0, position_u16).push_units_to(&mut out);
                i += 2;
            }
            0x27 /* '\'' */ => {
                if tail_pos < str_len {
                    full_str.slice_u16(tail_pos, str_len).push_units_to(&mut out);
                }
                i += 2;
            }
            0x30..=0x39 /* '0'..='9' */ => {
                let d1 = (tpl_units[i + 1] - 0x30) as usize;
                let has_d2 = i + 2 < len && (0x30..=0x39).contains(&tpl_units[i + 2]);
                if has_d2 {
                    let d2 = (tpl_units[i + 2] - 0x30) as usize;
                    let nn = d1 * 10 + d2;
                    if nn >= 1 && nn <= m {
                        if let Some(cap) = &captures[nn - 1] {
                            cap.push_units_to(&mut out);
                        }
                        i += 3;
                        continue;
                    }
                }
                if d1 >= 1 && d1 <= m {
                    if let Some(cap) = &captures[d1 - 1] {
                        cap.push_units_to(&mut out);
                    }
                    i += 2;
                } else {
                    out.push(u16::from(b'$'));
                    i += 1;
                }
            }
            0x3C /* '<' */ => {
                if named_captures.is_undefined() {
                    out.push(u16::from(b'$'));
                    out.push(u16::from(b'<'));
                    i += 2;
                } else if let Some(gt_rel) =
                    tpl_units[i + 2..].iter().position(|&u| u == u16::from(b'>'))
                {
                    let group_name =
                        JsString::from_utf16(tpl_units[i + 2..i + 2 + gt_rel].to_vec())
                            .to_property_key_string();
                    let sym = rt.interner.intern(&group_name);
                    let cap_v = rt.get_property_sym(named_captures, sym)?;
                    if !cap_v.is_undefined() {
                        rt.to_js_string(cap_v)?.push_units_to(&mut out);
                    }
                    i = i + 2 + gt_rel + 1;
                } else {
                    out.push(u16::from(b'$'));
                    out.push(u16::from(b'<'));
                    i += 2;
                }
            }
            _ => {
                out.push(u16::from(b'$'));
                i += 1;
            }
        }
    }
    Ok(JsString::from_utf16(out))
}

// ---------------------------------------------------------------------------
// ES2022 String.prototype.{match, matchAll, search, replace, replaceAll, split}
// ---------------------------------------------------------------------------

/// Helper for ES2020 `String.prototype.matchAll` and `replaceAll` global-flag guard.
fn assert_global_if_regexp(rt: &mut Runtime, arg: JsValue, method: &str) -> JsResult<()> {
    if rt.is_regexp(arg)? {
        let flags_v = rt.get_property_sym(arg, SYM_FLAGS)?;
        require_object_coercible(rt, flags_v, method)?;
        let flags_s = rt.to_string_rust(flags_v)?;
        if !flags_s.contains('g') {
            rt.throw_type_error(&format!(
                "{method} called with a non-global RegExp argument"
            ));
            return Err(JsThrow);
        }
    }
    Ok(())
}

/// `String.prototype.match(regexp)` (ECMA-262 22.1.3.12).
pub fn string_proto_match(rt: &mut Runtime, this_arg: JsValue, arg0: JsValue) -> JsResult<JsValue> {
    require_object_coercible(rt, this_arg, "String.prototype.match")?;
    if arg0.is_object()
        && let Some(matcher) = rt.get_method(arg0, SYM_WK_MATCH)?
    {
        return rt.call_value(matcher, arg0, &[this_arg]);
    }
    let s = rt.to_string_rust(this_arg)?;
    let pat = if arg0.is_undefined() {
        String::new()
    } else {
        rt.to_string_rust(arg0)?
    };
    let saved = rt.shadow.sp();
    let res = (|| -> JsResult<JsValue> {
        let s_val = rt.alloc_string(s);
        root_push(rt, s_val)?;
        let rx_ref = rt.alloc_regexp(&pat, "", None)?;
        let rx_val = JsValue::from_object(rx_ref);
        root_push(rt, rx_val)?;
        let match_fn = rt.get_property_sym(rx_val, SYM_WK_MATCH)?;
        rt.call_value(match_fn, rx_val, &[s_val])
    })();
    rt.shadow.pop_to(saved);
    res
}

/// `String.prototype.matchAll(regexp)` (ECMA-262 22.1.3.13).
pub fn string_proto_match_all(
    rt: &mut Runtime,
    this_arg: JsValue,
    arg0: JsValue,
) -> JsResult<JsValue> {
    require_object_coercible(rt, this_arg, "String.prototype.matchAll")?;
    if arg0.is_object() {
        assert_global_if_regexp(rt, arg0, "String.prototype.matchAll")?;
        if let Some(matcher) = rt.get_method(arg0, SYM_WK_MATCH_ALL)? {
            return rt.call_value(matcher, arg0, &[this_arg]);
        }
    }
    let s = rt.to_string_rust(this_arg)?;
    let pat = if arg0.is_undefined() {
        String::new()
    } else {
        rt.to_string_rust(arg0)?
    };
    let saved = rt.shadow.sp();
    let res = (|| -> JsResult<JsValue> {
        let s_val = rt.alloc_string(s);
        root_push(rt, s_val)?;
        let rx_ref = rt.alloc_regexp(&pat, "g", None)?;
        let rx_val = JsValue::from_object(rx_ref);
        root_push(rt, rx_val)?;
        let match_all_fn = rt.get_property_sym(rx_val, SYM_WK_MATCH_ALL)?;
        rt.call_value(match_all_fn, rx_val, &[s_val])
    })();
    rt.shadow.pop_to(saved);
    res
}

/// `String.prototype.search(regexp)` (ECMA-262 22.1.3.20).
pub fn string_proto_search(
    rt: &mut Runtime,
    this_arg: JsValue,
    arg0: JsValue,
) -> JsResult<JsValue> {
    require_object_coercible(rt, this_arg, "String.prototype.search")?;
    if arg0.is_object()
        && let Some(searcher) = rt.get_method(arg0, SYM_WK_SEARCH)?
    {
        return rt.call_value(searcher, arg0, &[this_arg]);
    }
    let s = rt.to_string_rust(this_arg)?;
    let pat = if arg0.is_undefined() {
        String::new()
    } else {
        rt.to_string_rust(arg0)?
    };
    let saved = rt.shadow.sp();
    let res = (|| -> JsResult<JsValue> {
        let s_val = rt.alloc_string(s);
        root_push(rt, s_val)?;
        let rx_ref = rt.alloc_regexp(&pat, "", None)?;
        let rx_val = JsValue::from_object(rx_ref);
        root_push(rt, rx_val)?;
        let search_fn = rt.get_property_sym(rx_val, SYM_WK_SEARCH)?;
        rt.call_value(search_fn, rx_val, &[s_val])
    })();
    rt.shadow.pop_to(saved);
    res
}

/// `String.prototype.replace(searchValue, replaceValue)` (ECMA-262 22.1.3.18).
pub fn string_proto_replace(
    rt: &mut Runtime,
    this_arg: JsValue,
    arg0: JsValue,
    arg1: JsValue,
) -> JsResult<JsValue> {
    require_object_coercible(rt, this_arg, "String.prototype.replace")?;
    if arg0.is_object()
        && let Some(replacer) = rt.get_method(arg0, SYM_WK_REPLACE)?
    {
        return rt.call_value(replacer, arg0, &[this_arg, arg1]);
    }
    let s = rt.to_js_string(this_arg)?;
    let search_str = rt.to_js_string(arg0)?;
    let functional = rt.is_callable(arg1);
    let replace_str = if !functional {
        rt.to_js_string(arg1)?
    } else {
        JsString::empty()
    };
    let Some(pos) = s.index_of_u16(&search_str, 0) else {
        return Ok(rt.alloc_string(s));
    };
    let replacement = if functional {
        let saved = rt.shadow.sp();
        let res = (|| -> JsResult<JsString> {
            let mv = rt.alloc_string(search_str.clone());
            root_push(rt, mv)?;
            let sv = rt.alloc_string(s.clone());
            root_push(rt, sv)?;
            let rv = rt.call_value(
                arg1,
                JsValue::UNDEFINED,
                &[mv, JsValue::from_number(pos as f64), sv],
            )?;
            rt.to_js_string(rv)
        })();
        rt.shadow.pop_to(saved);
        res?
    } else {
        get_substitution(
            rt,
            &search_str,
            &s,
            pos,
            &[],
            JsValue::UNDEFINED,
            &replace_str,
        )?
    };
    let s_len = s.utf16_len();
    let end = pos + search_str.utf16_len();
    let mut out = Vec::with_capacity(s_len + replacement.utf16_len());
    s.slice_u16(0, pos).push_units_to(&mut out);
    replacement.push_units_to(&mut out);
    s.slice_u16(end, s_len).push_units_to(&mut out);
    Ok(rt.alloc_string(JsString::from_utf16(out)))
}

/// `String.prototype.replaceAll(searchValue, replaceValue)` (ECMA-262 22.1.3.19).
pub fn string_proto_replace_all(
    rt: &mut Runtime,
    this_arg: JsValue,
    arg0: JsValue,
    arg1: JsValue,
) -> JsResult<JsValue> {
    require_object_coercible(rt, this_arg, "String.prototype.replaceAll")?;
    if arg0.is_object() {
        assert_global_if_regexp(rt, arg0, "String.prototype.replaceAll")?;
        if let Some(replacer) = rt.get_method(arg0, SYM_WK_REPLACE)? {
            return rt.call_value(replacer, arg0, &[this_arg, arg1]);
        }
    }
    let s = rt.to_js_string(this_arg)?;
    let search_str = rt.to_js_string(arg0)?;
    let functional = rt.is_callable(arg1);
    let replace_str = if !functional {
        rt.to_js_string(arg1)?
    } else {
        JsString::empty()
    };

    let s_len = s.utf16_len();
    let search_len = search_str.utf16_len();
    let advance = search_len.max(1);
    let mut positions: Vec<usize> = Vec::new();
    let mut cur = s.index_of_u16(&search_str, 0);
    while let Some(pos) = cur {
        positions.push(pos);
        let next_from = pos + advance;
        cur = if next_from <= s_len {
            s.index_of_u16(&search_str, next_from)
        } else {
            None
        };
    }

    let saved = rt.shadow.sp();
    let res = (|| -> JsResult<JsValue> {
        let s_val = rt.alloc_string(s.clone());
        root_push(rt, s_val)?;
        let search_val = rt.alloc_string(search_str.clone());
        root_push(rt, search_val)?;
        let mut out: Vec<u16> = Vec::new();
        let mut end_of_last = 0usize;
        for pos in positions {
            let replacement = if functional {
                let rv = rt.call_value(
                    arg1,
                    JsValue::UNDEFINED,
                    &[search_val, JsValue::from_number(pos as f64), s_val],
                )?;
                rt.to_js_string(rv)?
            } else {
                get_substitution(
                    rt,
                    &search_str,
                    &s,
                    pos,
                    &[],
                    JsValue::UNDEFINED,
                    &replace_str,
                )?
            };
            s.slice_u16(end_of_last, pos).push_units_to(&mut out);
            replacement.push_units_to(&mut out);
            end_of_last = pos + search_len;
        }
        if end_of_last < s_len {
            s.slice_u16(end_of_last, s_len).push_units_to(&mut out);
        }
        Ok(rt.alloc_string(JsString::from_utf16(out)))
    })();
    rt.shadow.pop_to(saved);
    res
}

/// `String.prototype.split(separator, limit)` (ECMA-262 22.1.3.23).
pub fn string_proto_split(
    rt: &mut Runtime,
    this_arg: JsValue,
    arg0: JsValue,
    arg1: JsValue,
) -> JsResult<JsValue> {
    require_object_coercible(rt, this_arg, "String.prototype.split")?;
    if arg0.is_object()
        && let Some(splitter) = rt.get_method(arg0, SYM_WK_SPLIT)?
    {
        return rt.call_value(splitter, arg0, &[this_arg, arg1]);
    }
    let s = rt.to_js_string(this_arg)?;
    let lim = if arg1.is_undefined() {
        u32::MAX
    } else {
        to_uint32(rt.to_number(arg1)?)
    };
    let r = rt.to_js_string(arg0)?;
    let (saved_sp, out_val, out_ref) = alloc_rooted_empty_array(rt)?;
    if lim == 0 {
        rt.shadow.pop_to(saved_sp);
        return Ok(out_val);
    }
    if arg0.is_undefined() {
        let sv = rt.alloc_string(s);
        push_array_elem(rt, out_ref, sv);
        rt.shadow.pop_to(saved_sp);
        return Ok(out_val);
    }
    let s_len = s.utf16_len();
    let r_len = r.utf16_len();
    if s_len == 0 {
        if r_len != 0 {
            let sv = rt.alloc_string(s);
            push_array_elem(rt, out_ref, sv);
        }
        rt.shadow.pop_to(saved_sp);
        return Ok(out_val);
    }
    if r_len == 0 {
        let count = s_len.min(lim as usize);
        for i in 0..count {
            let sv = rt.alloc_string(s.slice_u16(i, i + 1));
            push_array_elem(rt, out_ref, sv);
        }
        rt.shadow.pop_to(saved_sp);
        return Ok(out_val);
    }
    let mut len_a = 0u32;
    let mut p = 0usize;
    let mut q = 0usize;
    while let Some(pos) = s.index_of_u16(&r, q) {
        let sv = rt.alloc_string(s.slice_u16(p, pos));
        push_array_elem(rt, out_ref, sv);
        len_a += 1;
        if len_a == lim {
            rt.shadow.pop_to(saved_sp);
            return Ok(out_val);
        }
        p = pos + r_len;
        q = p;
    }
    let tail = rt.alloc_string(s.slice_u16(p, s_len));
    push_array_elem(rt, out_ref, tail);
    rt.shadow.pop_to(saved_sp);
    Ok(out_val)
}

/// ES2025 `RegExp.escape(S)` following `EncodeForRegExpEscape`.
pub fn regexp_escape(rt: &mut Runtime, arg: JsValue) -> JsResult<JsValue> {
    let Some(s_ref) = arg.as_string_ref() else {
        rt.throw_type_error("RegExp.escape requires a string argument");
        return Err(JsThrow);
    };
    let units: Vec<u16> = rt.heap.get_string(s_ref).to_utf16_vec();
    let mut out = String::with_capacity(units.len() * 2);
    let mut i = 0usize;
    let mut is_first = true;
    while i < units.len() {
        let u = units[i];
        let (cp, step) = if (0xD800..=0xDBFF).contains(&u)
            && i + 1 < units.len()
            && (0xDC00..=0xDFFF).contains(&units[i + 1])
        {
            let hi = u32::from(u - 0xD800);
            let lo = u32::from(units[i + 1] - 0xDC00);
            (0x10000 + ((hi << 10) | lo), 2usize)
        } else {
            (u32::from(u), 1usize)
        };
        i += step;

        let first = is_first;
        is_first = false;

        if first && matches!(cp, 0x30..=0x39 | 0x41..=0x5A | 0x61..=0x7A) {
            out.push_str(&format!("\\x{cp:02x}"));
            continue;
        }
        match cp {
            // SyntaxCharacters + `/`
            0x5E | 0x24 | 0x5C | 0x2E | 0x2A | 0x2B | 0x3F | 0x28 | 0x29 | 0x5B | 0x5D | 0x7B
            | 0x7D | 0x7C | 0x2F => {
                out.push('\\');
                out.push(char::from_u32(cp).unwrap());
            }
            // Control escapes
            0x09 => out.push_str("\\t"),
            0x0A => out.push_str("\\n"),
            0x0B => out.push_str("\\v"),
            0x0C => out.push_str("\\f"),
            0x0D => out.push_str("\\r"),
            // OtherPunctuators: , - = < > # & ! % : ; @ ~ ' ` "
            0x2C | 0x2D | 0x3D | 0x3C | 0x3E | 0x23 | 0x26 | 0x21 | 0x25 | 0x3A | 0x3B | 0x40
            | 0x7E | 0x27 | 0x60 | 0x22 => {
                out.push_str(&format!("\\x{cp:02x}"));
            }
            // WhiteSpace / LineTerminator / lone surrogates
            0x20 | 0xA0 => out.push_str(&format!("\\x{cp:02x}")),
            0x1680
            | 0x2000..=0x200A
            | 0x2028
            | 0x2029
            | 0x202F
            | 0x205F
            | 0x3000
            | 0xFEFF
            | 0xD800..=0xDFFF => {
                out.push_str(&format!("\\u{cp:04x}"));
            }
            _ => {
                if let Some(ch) = char::from_u32(cp) {
                    out.push(ch);
                }
            }
        }
    }
    Ok(rt.alloc_string(out))
}
