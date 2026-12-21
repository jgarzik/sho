//! ECMAScript standard built-in constructors, prototypes, and global functions.

pub(crate) mod array;
mod collections;
mod function_symbol;
mod number_math;
mod object;
mod promise;
mod string;

pub(crate) use array::{alloc_rooted_empty_array, push_array_elem};
pub(crate) use collections::{map_delete, map_get, map_has, map_set, set_add, set_delete, set_has};

pub(super) const MAX_SAFE_ARRAY_LENGTH: u64 = (1u64 << 53) - 1;
pub(super) const MAX_ARRAY_ALLOC_LEN: usize = 2_097_152;

use crate::gc::{JsFunction, JsObject, NativeFn, ObjectKind, PropertyAttrs};
use crate::intern::{
    SYM_CONSTRUCTOR, SYM_DESCRIPTION, SYM_LENGTH, SYM_MESSAGE, SYM_NAME, SYM_PROTOTYPE,
    SYM_WK_ASYNC_ITERATOR, SYM_WK_HAS_INSTANCE, SYM_WK_ITERATOR, SYM_WK_SPECIES,
    SYM_WK_TO_PRIMITIVE, SYM_WK_TO_STRING_TAG, WELL_KNOWN_SYMBOLS,
};
use crate::runtime::Runtime;
use crate::value::{GcRef, JsResult, JsThrow, JsValue};

/// Installs all standard realm globals, constructors, and prototype methods onto `rt`.
pub fn install_realm_builtins(rt: &mut Runtime) {
    let mut rt_guard = rt.inhibit_gc();
    let rt: &mut Runtime = &mut rt_guard;
    let global = rt.global_obj;

    // `globalThis`, `undefined`, `NaN`, `Infinity`
    define_data(
        rt,
        global,
        "globalThis",
        JsValue::from_object(global),
        PropertyAttrs::METHOD_DEFAULT,
    );
    define_data(
        rt,
        global,
        "undefined",
        JsValue::UNDEFINED,
        PropertyAttrs::CONST_HIDDEN,
    );
    define_data(
        rt,
        global,
        "NaN",
        JsValue::from_number(f64::NAN),
        PropertyAttrs::CONST_HIDDEN,
    );
    define_data(
        rt,
        global,
        "Infinity",
        JsValue::from_number(f64::INFINITY),
        PropertyAttrs::CONST_HIDDEN,
    );

    // Global functions
    let parse_int_fn = rt.alloc_native_fn("parseInt", NativeFn::ParseInt, 2, false);
    define_data(
        rt,
        global,
        "parseInt",
        JsValue::from_object(parse_int_fn),
        PropertyAttrs::METHOD_DEFAULT,
    );
    let parse_float_fn = rt.alloc_native_fn("parseFloat", NativeFn::ParseFloat, 1, false);
    define_data(
        rt,
        global,
        "parseFloat",
        JsValue::from_object(parse_float_fn),
        PropertyAttrs::METHOD_DEFAULT,
    );
    define_method(rt, global, "isNaN", NativeFn::IsNaN, 1);
    define_method(rt, global, "isFinite", NativeFn::IsFinite, 1);
    define_method(rt, global, "encodeURI", NativeFn::EncodeURI, 1);
    define_method(
        rt,
        global,
        "encodeURIComponent",
        NativeFn::EncodeURIComponent,
        1,
    );
    define_method(rt, global, "decodeURI", NativeFn::DecodeURI, 1);
    define_method(
        rt,
        global,
        "decodeURIComponent",
        NativeFn::DecodeURIComponent,
        1,
    );
    let eval_fn = rt.alloc_native_fn("eval", NativeFn::Eval, 1, false);
    rt.intrinsics.eval_fn = eval_fn;
    define_data(
        rt,
        global,
        "eval",
        JsValue::from_object(eval_fn),
        PropertyAttrs::METHOD_DEFAULT,
    );

    // `console`
    let console = rt.alloc_object_with_proto(Some(rt.intrinsics.object_proto));
    define_method(rt, console, "log", NativeFn::ConsoleLog, 0);
    define_data(
        rt,
        global,
        "console",
        JsValue::from_object(console),
        PropertyAttrs::METHOD_DEFAULT,
    );

    // `ipc`
    let ipc = rt.alloc_object_with_proto(Some(rt.intrinsics.object_proto));
    define_method(rt, ipc, "send", NativeFn::IpcSend, 2);
    define_method(rt, ipc, "recv", NativeFn::IpcRecv, 1);
    define_data(
        rt,
        global,
        "ipc",
        JsValue::from_object(ipc),
        PropertyAttrs::METHOD_DEFAULT,
    );

    // Host timer & microtask globals (`OP_TIMEOUT` + event loop)
    define_method(rt, global, "setTimeout", NativeFn::SetTimeout, 1);
    define_method(rt, global, "clearTimeout", NativeFn::ClearTimeout, 1);
    define_method(rt, global, "setInterval", NativeFn::SetInterval, 1);
    define_method(rt, global, "clearInterval", NativeFn::ClearInterval, 1);
    define_method(rt, global, "queueMicrotask", NativeFn::QueueMicrotask, 1);

    // `Object` & `Object.prototype`
    let obj_proto = rt.intrinsics.object_proto;
    let obj_ctor = rt.alloc_native_fn("Object", NativeFn::ObjectCtor, 1, true);
    link_ctor_proto(rt, obj_ctor, obj_proto);
    define_method(rt, obj_ctor, "create", NativeFn::ObjectCreate, 2);
    define_methods(
        rt,
        obj_ctor,
        &[
            ("defineProperty", NativeFn::ObjectDefineProperty, 3),
            ("defineProperties", NativeFn::ObjectDefineProperties, 2),
            (
                "getOwnPropertyDescriptor",
                NativeFn::ObjectGetOwnPropertyDescriptor,
                2,
            ),
            (
                "getOwnPropertyNames",
                NativeFn::ObjectGetOwnPropertyNames,
                1,
            ),
            (
                "getOwnPropertySymbols",
                NativeFn::ObjectGetOwnPropertySymbols,
                1,
            ),
            ("getPrototypeOf", NativeFn::ObjectGetPrototypeOf, 1),
            ("setPrototypeOf", NativeFn::ObjectSetPrototypeOf, 2),
        ],
    );
    define_method(rt, obj_ctor, "keys", NativeFn::ObjectKeys, 1);
    define_method(rt, obj_ctor, "values", NativeFn::ObjectValues, 1);
    define_method(rt, obj_ctor, "entries", NativeFn::ObjectEntries, 1);
    define_method(rt, obj_ctor, "assign", NativeFn::ObjectAssign, 2);
    define_method(rt, obj_ctor, "freeze", NativeFn::ObjectFreeze, 1);
    define_method(rt, obj_ctor, "isFrozen", NativeFn::ObjectIsFrozen, 1);
    define_method(rt, obj_ctor, "seal", NativeFn::ObjectSeal, 1);
    define_method(rt, obj_ctor, "isSealed", NativeFn::ObjectIsSealed, 1);
    define_method(
        rt,
        obj_ctor,
        "preventExtensions",
        NativeFn::ObjectPreventExtensions,
        1,
    );
    define_method(
        rt,
        obj_ctor,
        "isExtensible",
        NativeFn::ObjectIsExtensible,
        1,
    );
    define_method(rt, obj_ctor, "hasOwn", NativeFn::ObjectHasOwn, 2);
    define_method(rt, obj_ctor, "is", NativeFn::ObjectIs, 2);
    define_method(rt, obj_ctor, "groupBy", NativeFn::ObjectGroupBy, 2);
    define_methods(
        rt,
        obj_proto,
        &[
            ("hasOwnProperty", NativeFn::ObjectProtoHasOwnProperty, 1),
            ("isPrototypeOf", NativeFn::ObjectProtoIsPrototypeOf, 1),
            (
                "propertyIsEnumerable",
                NativeFn::ObjectProtoPropertyIsEnumerable,
                1,
            ),
        ],
    );
    define_method(rt, obj_proto, "toString", NativeFn::ObjectProtoToString, 0);
    define_method(
        rt,
        obj_proto,
        "toLocaleString",
        NativeFn::ObjectProtoToLocaleString,
        0,
    );
    define_method(rt, obj_proto, "valueOf", NativeFn::ObjectProtoValueOf, 0);
    define_methods(
        rt,
        obj_proto,
        &[
            ("__defineGetter__", NativeFn::ObjectProtoDefineGetter, 2),
            ("__defineSetter__", NativeFn::ObjectProtoDefineSetter, 2),
            ("__lookupGetter__", NativeFn::ObjectProtoLookupGetter, 1),
            ("__lookupSetter__", NativeFn::ObjectProtoLookupSetter, 1),
        ],
    );
    define_data(
        rt,
        global,
        "Object",
        JsValue::from_object(obj_ctor),
        PropertyAttrs::METHOD_DEFAULT,
    );

    // `Function` & `Function.prototype`
    let fn_proto = rt.intrinsics.function_proto;
    let fn_ctor = rt.alloc_native_fn("Function", NativeFn::FunctionCtor, 1, true);
    rt.intrinsics.function_ctor = fn_ctor;
    link_ctor_proto(rt, fn_ctor, fn_proto);
    define_method(rt, fn_proto, "call", NativeFn::FunctionProtoCall, 1);
    define_method(rt, fn_proto, "apply", NativeFn::FunctionProtoApply, 2);
    define_method(rt, fn_proto, "bind", NativeFn::FunctionProtoBind, 1);
    define_method(rt, fn_proto, "toString", NativeFn::FunctionProtoToString, 0);
    // %ThrowTypeError% intrinsic installed as `{ get, set }` for `caller` & `arguments`
    let throw_te = rt.heap.alloc_object(JsObject::new_function(
        Some(fn_proto),
        JsFunction::Native {
            func: NativeFn::ThrowTypeError,
            arity: 0,
            is_constructor: false,
            name: crate::intern::SYM_EMPTY,
        },
    ));
    let throw_te_val = JsValue::from_object(throw_te);
    for prop in ["caller", "arguments"] {
        let sym = rt.interner.intern(prop);
        rt.define_own_accessor_property(
            fn_proto,
            sym,
            throw_te_val,
            throw_te_val,
            PropertyAttrs::accessor(false, true),
        );
    }
    let empty_s = rt.alloc_string(String::new());
    rt.define_own_data_property(
        throw_te,
        SYM_LENGTH,
        JsValue::from_number(0.0),
        PropertyAttrs::CONST_HIDDEN,
    );
    rt.define_own_data_property(throw_te, SYM_NAME, empty_s, PropertyAttrs::CONST_HIDDEN);
    rt.heap.get_object_mut(throw_te).extensible = false;
    let has_inst_fn = rt.alloc_native_fn(
        "[Symbol.hasInstance]",
        NativeFn::FunctionProtoHasInstance,
        1,
        false,
    );
    rt.define_own_data_property(
        fn_proto,
        SYM_WK_HAS_INSTANCE,
        JsValue::from_object(has_inst_fn),
        PropertyAttrs::CONST_HIDDEN,
    );
    define_data(
        rt,
        global,
        "Function",
        JsValue::from_object(fn_ctor),
        PropertyAttrs::METHOD_DEFAULT,
    );

    // `Array` & `Array.prototype`
    let arr_proto = rt.intrinsics.array_proto;
    let arr_ctor = rt.alloc_native_fn("Array", NativeFn::ArrayCtor, 1, true);
    link_ctor_proto(rt, arr_ctor, arr_proto);
    define_method(rt, arr_ctor, "isArray", NativeFn::ArrayIsArray, 1);
    define_method(rt, arr_ctor, "from", NativeFn::ArrayFrom, 1);
    define_method(rt, arr_ctor, "of", NativeFn::ArrayOf, 0);
    let arr_species =
        rt.alloc_native_fn("get [Symbol.species]", NativeFn::PromiseSpecies, 0, false);
    rt.define_own_accessor_property(
        arr_ctor,
        SYM_WK_SPECIES,
        JsValue::from_object(arr_species),
        JsValue::UNDEFINED,
        PropertyAttrs::accessor(false, true),
    );
    for (name, func, arity) in [
        ("push", NativeFn::ArrayProtoPush, 1),
        ("pop", NativeFn::ArrayProtoPop, 0),
        ("shift", NativeFn::ArrayProtoShift, 0),
        ("unshift", NativeFn::ArrayProtoUnshift, 1),
        ("slice", NativeFn::ArrayProtoSlice, 2),
        ("splice", NativeFn::ArrayProtoSplice, 2),
        ("concat", NativeFn::ArrayProtoConcat, 1),
        ("join", NativeFn::ArrayProtoJoin, 1),
        ("indexOf", NativeFn::ArrayProtoIndexOf, 1),
        ("lastIndexOf", NativeFn::ArrayProtoLastIndexOf, 1),
        ("includes", NativeFn::ArrayProtoIncludes, 1),
        ("reverse", NativeFn::ArrayProtoReverse, 0),
        ("sort", NativeFn::ArrayProtoSort, 1),
        ("map", NativeFn::ArrayProtoMap, 1),
        ("filter", NativeFn::ArrayProtoFilter, 1),
        ("reduce", NativeFn::ArrayProtoReduce, 1),
        ("reduceRight", NativeFn::ArrayProtoReduceRight, 1),
        ("forEach", NativeFn::ArrayProtoForEach, 1),
        ("find", NativeFn::ArrayProtoFind, 1),
        ("findIndex", NativeFn::ArrayProtoFindIndex, 1),
        ("findLast", NativeFn::ArrayProtoFindLast, 1),
        ("findLastIndex", NativeFn::ArrayProtoFindLastIndex, 1),
        ("some", NativeFn::ArrayProtoSome, 1),
        ("every", NativeFn::ArrayProtoEvery, 1),
        ("flat", NativeFn::ArrayProtoFlat, 0),
        ("flatMap", NativeFn::ArrayProtoFlatMap, 1),
        ("fill", NativeFn::ArrayProtoFill, 1),
        ("copyWithin", NativeFn::ArrayProtoCopyWithin, 2),
        ("at", NativeFn::ArrayProtoAt, 1),
        ("toReversed", NativeFn::ArrayProtoToReversed, 0),
        ("toSorted", NativeFn::ArrayProtoToSorted, 1),
        ("toSpliced", NativeFn::ArrayProtoToSpliced, 2),
        ("with", NativeFn::ArrayProtoWith, 2),
        ("keys", NativeFn::ArrayProtoKeys, 0),
        ("entries", NativeFn::ArrayProtoEntries, 0),
        ("toString", NativeFn::ArrayProtoToString, 0),
        ("toLocaleString", NativeFn::ArrayProtoToLocaleString, 0),
    ] {
        define_method(rt, arr_proto, name, func, arity);
    }
    let arr_values_fn = rt.alloc_native_fn("values", NativeFn::ArrayProtoValues, 0, false);
    rt.intrinsics.array_proto_values = arr_values_fn;
    define_data(
        rt,
        arr_proto,
        "values",
        JsValue::from_object(arr_values_fn),
        PropertyAttrs::METHOD_DEFAULT,
    );
    rt.define_own_data_property(
        arr_proto,
        SYM_WK_ITERATOR,
        JsValue::from_object(arr_values_fn),
        PropertyAttrs::METHOD_DEFAULT,
    );
    define_data(
        rt,
        global,
        "Array",
        JsValue::from_object(arr_ctor),
        PropertyAttrs::METHOD_DEFAULT,
    );

    // `String` & `String.prototype`
    let str_proto = rt.intrinsics.string_proto;
    let str_ctor = rt.alloc_native_fn("String", NativeFn::StringCtor, 1, true);
    link_ctor_proto(rt, str_ctor, str_proto);
    define_method(
        rt,
        str_ctor,
        "fromCharCode",
        NativeFn::StringFromCharCode,
        1,
    );
    define_method(
        rt,
        str_ctor,
        "fromCodePoint",
        NativeFn::StringFromCodePoint,
        1,
    );
    define_method(rt, str_ctor, "raw", NativeFn::StringRaw, 1);
    for (name, func, arity) in [
        ("charAt", NativeFn::StringProtoCharAt, 1),
        ("charCodeAt", NativeFn::StringProtoCharCodeAt, 1),
        ("codePointAt", NativeFn::StringProtoCodePointAt, 1),
        ("concat", NativeFn::StringProtoConcat, 1),
        ("slice", NativeFn::StringProtoSlice, 2),
        ("substring", NativeFn::StringProtoSubstring, 2),
        ("indexOf", NativeFn::StringProtoIndexOf, 1),
        ("lastIndexOf", NativeFn::StringProtoLastIndexOf, 1),
        ("includes", NativeFn::StringProtoIncludes, 1),
        ("startsWith", NativeFn::StringProtoStartsWith, 1),
        ("endsWith", NativeFn::StringProtoEndsWith, 1),
        ("match", NativeFn::StringProtoMatch, 1),
        ("matchAll", NativeFn::StringProtoMatchAll, 1),
        ("search", NativeFn::StringProtoSearch, 1),
        ("split", NativeFn::StringProtoSplit, 2),
        ("trim", NativeFn::StringProtoTrim, 0),
        ("trimStart", NativeFn::StringProtoTrimStart, 0),
        ("trimEnd", NativeFn::StringProtoTrimEnd, 0),
        ("toUpperCase", NativeFn::StringProtoToUpperCase, 0),
        ("toLowerCase", NativeFn::StringProtoToLowerCase, 0),
        ("repeat", NativeFn::StringProtoRepeat, 1),
        ("replace", NativeFn::StringProtoReplace, 2),
        ("replaceAll", NativeFn::StringProtoReplaceAll, 2),
        ("padStart", NativeFn::StringProtoPadStart, 1),
        ("padEnd", NativeFn::StringProtoPadEnd, 1),
        ("at", NativeFn::StringProtoAt, 1),
        ("isWellFormed", NativeFn::StringProtoIsWellFormed, 0),
        ("toWellFormed", NativeFn::StringProtoToWellFormed, 0),
        ("localeCompare", NativeFn::StringProtoLocaleCompare, 1),
        ("toLocaleLowerCase", NativeFn::StringProtoToLowerCase, 0),
        ("toLocaleUpperCase", NativeFn::StringProtoToUpperCase, 0),
        ("toString", NativeFn::StringProtoToString, 0),
        ("valueOf", NativeFn::StringProtoToString, 0),
    ] {
        define_method(rt, str_proto, name, func, arity);
    }
    let str_iter_fn =
        rt.alloc_native_fn("[Symbol.iterator]", NativeFn::StringProtoIterator, 0, false);
    rt.define_own_data_property(
        str_proto,
        SYM_WK_ITERATOR,
        JsValue::from_object(str_iter_fn),
        PropertyAttrs::METHOD_DEFAULT,
    );
    define_data(
        rt,
        global,
        "String",
        JsValue::from_object(str_ctor),
        PropertyAttrs::METHOD_DEFAULT,
    );

    // `Number` & `Number.prototype`
    let num_proto = rt.intrinsics.number_proto;
    let num_ctor = rt.alloc_native_fn("Number", NativeFn::NumberCtor, 1, true);
    link_ctor_proto(rt, num_ctor, num_proto);
    define_method(rt, num_ctor, "isNaN", NativeFn::NumberIsNaN, 1);
    define_method(rt, num_ctor, "isFinite", NativeFn::NumberIsFinite, 1);
    define_method(rt, num_ctor, "isInteger", NativeFn::NumberIsInteger, 1);
    define_method(
        rt,
        num_ctor,
        "isSafeInteger",
        NativeFn::NumberIsSafeInteger,
        1,
    );
    define_data(
        rt,
        num_ctor,
        "parseInt",
        JsValue::from_object(parse_int_fn),
        PropertyAttrs::METHOD_DEFAULT,
    );
    define_data(
        rt,
        num_ctor,
        "parseFloat",
        JsValue::from_object(parse_float_fn),
        PropertyAttrs::METHOD_DEFAULT,
    );
    define_data(
        rt,
        num_ctor,
        "NaN",
        JsValue::from_number(f64::NAN),
        PropertyAttrs::CONST_HIDDEN,
    );
    define_data(
        rt,
        num_ctor,
        "POSITIVE_INFINITY",
        JsValue::from_number(f64::INFINITY),
        PropertyAttrs::CONST_HIDDEN,
    );
    define_data(
        rt,
        num_ctor,
        "NEGATIVE_INFINITY",
        JsValue::from_number(f64::NEG_INFINITY),
        PropertyAttrs::CONST_HIDDEN,
    );
    define_data(
        rt,
        num_ctor,
        "MAX_VALUE",
        JsValue::from_number(f64::MAX),
        PropertyAttrs::CONST_HIDDEN,
    );
    define_data(
        rt,
        num_ctor,
        "MIN_VALUE",
        JsValue::from_number(f64::from_bits(1)),
        PropertyAttrs::CONST_HIDDEN,
    );
    define_data(
        rt,
        num_ctor,
        "MAX_SAFE_INTEGER",
        JsValue::from_number(9_007_199_254_740_991.0),
        PropertyAttrs::CONST_HIDDEN,
    );
    define_data(
        rt,
        num_ctor,
        "MIN_SAFE_INTEGER",
        JsValue::from_number(-9_007_199_254_740_991.0),
        PropertyAttrs::CONST_HIDDEN,
    );
    define_data(
        rt,
        num_ctor,
        "EPSILON",
        JsValue::from_number(f64::EPSILON),
        PropertyAttrs::CONST_HIDDEN,
    );
    define_method(rt, num_proto, "toFixed", NativeFn::NumberProtoToFixed, 1);
    define_method(
        rt,
        num_proto,
        "toExponential",
        NativeFn::NumberProtoToExponential,
        1,
    );
    define_method(
        rt,
        num_proto,
        "toPrecision",
        NativeFn::NumberProtoToPrecision,
        1,
    );
    define_method(rt, num_proto, "toString", NativeFn::NumberProtoToString, 1);
    define_method(
        rt,
        num_proto,
        "toLocaleString",
        NativeFn::NumberProtoToLocaleString,
        0,
    );
    define_method(rt, num_proto, "valueOf", NativeFn::NumberProtoValueOf, 0);
    define_data(
        rt,
        global,
        "Number",
        JsValue::from_object(num_ctor),
        PropertyAttrs::METHOD_DEFAULT,
    );

    // `BigInt` & `BigInt.prototype`
    let bi_proto = rt.intrinsics.bigint_proto;
    let bi_ctor = rt.alloc_native_fn("BigInt", NativeFn::BigIntCtor, 1, true);
    link_ctor_proto(rt, bi_ctor, bi_proto);
    define_method(rt, bi_ctor, "asIntN", NativeFn::BigIntAsIntN, 2);
    define_method(rt, bi_ctor, "asUintN", NativeFn::BigIntAsUintN, 2);
    define_method(rt, bi_proto, "toString", NativeFn::BigIntProtoToString, 0);
    define_method(
        rt,
        bi_proto,
        "toLocaleString",
        NativeFn::BigIntProtoToString,
        0,
    );
    define_method(rt, bi_proto, "valueOf", NativeFn::BigIntProtoValueOf, 0);
    define_to_string_tag(rt, bi_proto, "BigInt");
    define_data(
        rt,
        global,
        "BigInt",
        JsValue::from_object(bi_ctor),
        PropertyAttrs::METHOD_DEFAULT,
    );

    // `Boolean` & `Boolean.prototype`
    let bool_proto = rt.intrinsics.boolean_proto;
    let bool_ctor = rt.alloc_native_fn("Boolean", NativeFn::BooleanCtor, 1, true);
    link_ctor_proto(rt, bool_ctor, bool_proto);
    define_method(
        rt,
        bool_proto,
        "toString",
        NativeFn::BooleanProtoToString,
        0,
    );
    define_method(rt, bool_proto, "valueOf", NativeFn::BooleanProtoValueOf, 0);
    define_data(
        rt,
        global,
        "Boolean",
        JsValue::from_object(bool_ctor),
        PropertyAttrs::METHOD_DEFAULT,
    );

    // `Math`
    let math = rt.alloc_object_with_proto(Some(obj_proto));
    for (name, val) in [
        ("E", std::f64::consts::E),
        ("LN10", std::f64::consts::LN_10),
        ("LN2", std::f64::consts::LN_2),
        ("LOG10E", std::f64::consts::LOG10_E),
        ("LOG2E", std::f64::consts::LOG2_E),
        ("PI", std::f64::consts::PI),
        ("SQRT1_2", std::f64::consts::FRAC_1_SQRT_2),
        ("SQRT2", std::f64::consts::SQRT_2),
    ] {
        define_data(
            rt,
            math,
            name,
            JsValue::from_number(val),
            PropertyAttrs::CONST_HIDDEN,
        );
    }
    for (name, func, arity) in [
        ("abs", NativeFn::MathAbs, 1),
        ("acos", NativeFn::MathAcos, 1),
        ("acosh", NativeFn::MathAcosh, 1),
        ("asin", NativeFn::MathAsin, 1),
        ("asinh", NativeFn::MathAsinh, 1),
        ("atan", NativeFn::MathAtan, 1),
        ("atan2", NativeFn::MathAtan2, 2),
        ("atanh", NativeFn::MathAtanh, 1),
        ("cbrt", NativeFn::MathCbrt, 1),
        ("ceil", NativeFn::MathCeil, 1),
        ("clz32", NativeFn::MathClz32, 1),
        ("cos", NativeFn::MathCos, 1),
        ("cosh", NativeFn::MathCosh, 1),
        ("exp", NativeFn::MathExp, 1),
        ("expm1", NativeFn::MathExpm1, 1),
        ("f16round", NativeFn::MathF16round, 1),
        ("floor", NativeFn::MathFloor, 1),
        ("fround", NativeFn::MathFround, 1),
        ("hypot", NativeFn::MathHypot, 2),
        ("imul", NativeFn::MathImul, 2),
        ("log", NativeFn::MathLog, 1),
        ("log1p", NativeFn::MathLog1p, 1),
        ("log10", NativeFn::MathLog10, 1),
        ("log2", NativeFn::MathLog2, 1),
        ("max", NativeFn::MathMax, 2),
        ("min", NativeFn::MathMin, 2),
        ("pow", NativeFn::MathPow, 2),
        ("random", NativeFn::MathRandom, 0),
        ("round", NativeFn::MathRound, 1),
        ("sign", NativeFn::MathSign, 1),
        ("sin", NativeFn::MathSin, 1),
        ("sinh", NativeFn::MathSinh, 1),
        ("sqrt", NativeFn::MathSqrt, 1),
        ("tan", NativeFn::MathTan, 1),
        ("tanh", NativeFn::MathTanh, 1),
        ("trunc", NativeFn::MathTrunc, 1),
    ] {
        define_method(rt, math, name, func, arity);
    }
    define_to_string_tag(rt, math, "Math");
    define_data(
        rt,
        global,
        "Math",
        JsValue::from_object(math),
        PropertyAttrs::METHOD_DEFAULT,
    );
    rt.intrinsics.math_obj = math;
    // Mark `Math` and `globalThis` as `is_proto` so inline SET ICs cannot bypass
    // `set_property_sym` -> `note_obj_mutated` invalidation of `fast_math_valid`.
    rt.heap.get_object_mut(math).is_proto = true;
    rt.heap.get_object_mut(global).is_proto = true;
    rt.math_intact = true;
    rt.fast_math_valid = 1;

    // `JSON`
    let json_obj = rt.alloc_object_with_proto(Some(obj_proto));
    define_method(rt, json_obj, "stringify", NativeFn::JsonStringify, 3);
    define_method(rt, json_obj, "parse", NativeFn::JsonParse, 2);
    define_to_string_tag(rt, json_obj, "JSON");
    define_data(
        rt,
        global,
        "JSON",
        JsValue::from_object(json_obj),
        PropertyAttrs::METHOD_DEFAULT,
    );

    // `Error` and standard subclasses
    let err_proto = rt.intrinsics.error_proto;
    define_method(rt, err_proto, "toString", NativeFn::ErrorProtoToString, 0);
    let err_ctor = rt.alloc_native_fn("Error", NativeFn::ErrorCtor, 1, true);
    link_ctor_proto(rt, err_ctor, err_proto);
    define_method(rt, err_ctor, "isError", NativeFn::ErrorIsError, 1);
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
    define_data(
        rt,
        global,
        "Error",
        JsValue::from_object(err_ctor),
        PropertyAttrs::METHOD_DEFAULT,
    );
    for (name, func, arity, proto) in [
        (
            "TypeError",
            NativeFn::TypeErrorCtor,
            1u32,
            rt.intrinsics.type_error_proto,
        ),
        (
            "ReferenceError",
            NativeFn::ReferenceErrorCtor,
            1,
            rt.intrinsics.reference_error_proto,
        ),
        (
            "SyntaxError",
            NativeFn::SyntaxErrorCtor,
            1,
            rt.intrinsics.syntax_error_proto,
        ),
        (
            "RangeError",
            NativeFn::RangeErrorCtor,
            1,
            rt.intrinsics.range_error_proto,
        ),
        (
            "URIError",
            NativeFn::UriErrorCtor,
            1,
            rt.intrinsics.uri_error_proto,
        ),
        (
            "EvalError",
            NativeFn::EvalErrorCtor,
            1,
            rt.intrinsics.eval_error_proto,
        ),
        (
            "AggregateError",
            NativeFn::AggregateErrorCtor,
            2,
            rt.intrinsics.aggregate_error_proto,
        ),
    ] {
        let ctor = rt.alloc_native_fn(name, func, arity, true);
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

    // `Map` & `Set`
    let map_proto = rt.intrinsics.map_proto;
    let map_ctor = rt.alloc_native_fn("Map", NativeFn::MapCtor, 0, true);
    link_ctor_proto(rt, map_ctor, map_proto);
    define_method(rt, map_ctor, "groupBy", NativeFn::MapGroupBy, 2);
    let map_species =
        rt.alloc_native_fn("get [Symbol.species]", NativeFn::PromiseSpecies, 0, false);
    rt.define_own_accessor_property(
        map_ctor,
        SYM_WK_SPECIES,
        JsValue::from_object(map_species),
        JsValue::UNDEFINED,
        PropertyAttrs::accessor(false, true),
    );
    for (name, func, arity) in [
        ("get", NativeFn::MapProtoGet, 1),
        ("set", NativeFn::MapProtoSet, 2),
        ("has", NativeFn::MapProtoHas, 1),
        ("delete", NativeFn::MapProtoDelete, 1),
        ("clear", NativeFn::MapProtoClear, 0),
        ("forEach", NativeFn::MapProtoForEach, 1),
        ("keys", NativeFn::MapProtoKeys, 0),
        ("values", NativeFn::MapProtoValues, 0),
    ] {
        define_method(rt, map_proto, name, func, arity);
    }
    let map_entries_fn = rt.alloc_native_fn("entries", NativeFn::MapProtoEntries, 0, false);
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
    define_getter(rt, map_proto, "size", NativeFn::MapProtoGetSize);
    define_to_string_tag(rt, map_proto, "Map");
    define_data(
        rt,
        global,
        "Map",
        JsValue::from_object(map_ctor),
        PropertyAttrs::METHOD_DEFAULT,
    );

    let set_proto = rt.intrinsics.set_proto;
    let set_ctor = rt.alloc_native_fn("Set", NativeFn::SetCtor, 0, true);
    link_ctor_proto(rt, set_ctor, set_proto);
    let set_species =
        rt.alloc_native_fn("get [Symbol.species]", NativeFn::PromiseSpecies, 0, false);
    rt.define_own_accessor_property(
        set_ctor,
        SYM_WK_SPECIES,
        JsValue::from_object(set_species),
        JsValue::UNDEFINED,
        PropertyAttrs::accessor(false, true),
    );
    for (name, func, arity) in [
        ("add", NativeFn::SetProtoAdd, 1),
        ("has", NativeFn::SetProtoHas, 1),
        ("delete", NativeFn::SetProtoDelete, 1),
        ("clear", NativeFn::SetProtoClear, 0),
        ("forEach", NativeFn::SetProtoForEach, 1),
        ("entries", NativeFn::SetProtoEntries, 0),
        ("union", NativeFn::SetProtoUnion, 1),
        ("intersection", NativeFn::SetProtoIntersection, 1),
        ("difference", NativeFn::SetProtoDifference, 1),
        (
            "symmetricDifference",
            NativeFn::SetProtoSymmetricDifference,
            1,
        ),
        ("isSubsetOf", NativeFn::SetProtoIsSubsetOf, 1),
        ("isSupersetOf", NativeFn::SetProtoIsSupersetOf, 1),
        ("isDisjointFrom", NativeFn::SetProtoIsDisjointFrom, 1),
    ] {
        define_method(rt, set_proto, name, func, arity);
    }
    let set_values_fn = rt.alloc_native_fn("values", NativeFn::SetProtoValues, 0, false);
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
    define_getter(rt, set_proto, "size", NativeFn::SetProtoGetSize);
    define_to_string_tag(rt, set_proto, "Set");
    define_data(
        rt,
        global,
        "Set",
        JsValue::from_object(set_ctor),
        PropertyAttrs::METHOD_DEFAULT,
    );

    // `WeakMap` & `WeakMap.prototype`
    let wm_proto = rt.intrinsics.weak_map_proto;
    let wm_ctor = rt.alloc_native_fn("WeakMap", NativeFn::WeakMapCtor, 0, true);
    link_ctor_proto(rt, wm_ctor, wm_proto);
    for (name, func, arity) in [
        ("get", NativeFn::WeakMapProtoGet, 1),
        ("set", NativeFn::WeakMapProtoSet, 2),
        ("has", NativeFn::WeakMapProtoHas, 1),
        ("delete", NativeFn::WeakMapProtoDelete, 1),
    ] {
        define_method(rt, wm_proto, name, func, arity);
    }
    define_to_string_tag(rt, wm_proto, "WeakMap");
    define_data(
        rt,
        global,
        "WeakMap",
        JsValue::from_object(wm_ctor),
        PropertyAttrs::METHOD_DEFAULT,
    );

    // `WeakSet` & `WeakSet.prototype`
    let ws_proto = rt.intrinsics.weak_set_proto;
    let ws_ctor = rt.alloc_native_fn("WeakSet", NativeFn::WeakSetCtor, 0, true);
    link_ctor_proto(rt, ws_ctor, ws_proto);
    for (name, func, arity) in [
        ("add", NativeFn::WeakSetProtoAdd, 1),
        ("has", NativeFn::WeakSetProtoHas, 1),
        ("delete", NativeFn::WeakSetProtoDelete, 1),
    ] {
        define_method(rt, ws_proto, name, func, arity);
    }
    define_to_string_tag(rt, ws_proto, "WeakSet");
    define_data(
        rt,
        global,
        "WeakSet",
        JsValue::from_object(ws_ctor),
        PropertyAttrs::METHOD_DEFAULT,
    );

    // `WeakRef` & `WeakRef.prototype`
    let wr_proto = rt.intrinsics.weak_ref_proto;
    let wr_ctor = rt.alloc_native_fn("WeakRef", NativeFn::WeakRefCtor, 1, true);
    link_ctor_proto(rt, wr_ctor, wr_proto);
    define_method(rt, wr_proto, "deref", NativeFn::WeakRefProtoDeref, 0);
    define_to_string_tag(rt, wr_proto, "WeakRef");
    define_data(
        rt,
        global,
        "WeakRef",
        JsValue::from_object(wr_ctor),
        PropertyAttrs::METHOD_DEFAULT,
    );

    // `FinalizationRegistry` & `FinalizationRegistry.prototype`
    let fr_proto = rt.intrinsics.finalization_registry_proto;
    let fr_ctor = rt.alloc_native_fn(
        "FinalizationRegistry",
        NativeFn::FinalizationRegistryCtor,
        1,
        true,
    );
    link_ctor_proto(rt, fr_ctor, fr_proto);
    define_method(
        rt,
        fr_proto,
        "register",
        NativeFn::FinalizationRegistryProtoRegister,
        2,
    );
    define_method(
        rt,
        fr_proto,
        "unregister",
        NativeFn::FinalizationRegistryProtoUnregister,
        1,
    );
    define_to_string_tag(rt, fr_proto, "FinalizationRegistry");
    define_data(
        rt,
        global,
        "FinalizationRegistry",
        JsValue::from_object(fr_ctor),
        PropertyAttrs::METHOD_DEFAULT,
    );

    // `Iterator`, `%IteratorPrototype%`, `%IteratorHelperPrototype%`,
    // `%WrapForValidIteratorPrototype%`, and built-in iterator prototypes
    let iter_proto = rt.intrinsics.iterator_proto;
    let iter_ctor = rt.alloc_native_fn("Iterator", NativeFn::IteratorCtor, 0, true);
    rt.intrinsics.iterator_ctor = iter_ctor;
    rt.define_own_data_property(
        iter_ctor,
        SYM_PROTOTYPE,
        JsValue::from_object(iter_proto),
        PropertyAttrs::CONST_HIDDEN,
    );
    define_method(rt, iter_ctor, "from", NativeFn::IteratorFrom, 1);
    define_data(
        rt,
        global,
        "Iterator",
        JsValue::from_object(iter_ctor),
        PropertyAttrs::METHOD_DEFAULT,
    );
    let iter_ctor_get = rt.alloc_native_fn(
        "get constructor",
        NativeFn::IteratorProtoConstructorGet,
        0,
        false,
    );
    let iter_ctor_set = rt.alloc_native_fn(
        "set constructor",
        NativeFn::IteratorProtoConstructorSet,
        1,
        false,
    );
    rt.define_own_accessor_property(
        iter_proto,
        SYM_CONSTRUCTOR,
        JsValue::from_object(iter_ctor_get),
        JsValue::from_object(iter_ctor_set),
        PropertyAttrs::accessor(false, true),
    );
    let iter_tag_get = rt.alloc_native_fn(
        "get [Symbol.toStringTag]",
        NativeFn::IteratorProtoToStringTagGet,
        0,
        false,
    );
    let iter_tag_set = rt.alloc_native_fn(
        "set [Symbol.toStringTag]",
        NativeFn::IteratorProtoToStringTagSet,
        1,
        false,
    );
    rt.define_own_accessor_property(
        iter_proto,
        SYM_WK_TO_STRING_TAG,
        JsValue::from_object(iter_tag_get),
        JsValue::from_object(iter_tag_set),
        PropertyAttrs::accessor(false, true),
    );
    let iter_self_fn = rt.alloc_native_fn(
        "[Symbol.iterator]",
        NativeFn::IteratorProtoIterator,
        0,
        false,
    );
    rt.define_own_data_property(
        iter_proto,
        SYM_WK_ITERATOR,
        JsValue::from_object(iter_self_fn),
        PropertyAttrs::METHOD_DEFAULT,
    );
    for (name, func, arity) in [
        ("map", NativeFn::IteratorProtoMap, 1),
        ("filter", NativeFn::IteratorProtoFilter, 1),
        ("take", NativeFn::IteratorProtoTake, 1),
        ("drop", NativeFn::IteratorProtoDrop, 1),
        ("flatMap", NativeFn::IteratorProtoFlatMap, 1),
        ("reduce", NativeFn::IteratorProtoReduce, 1),
        ("toArray", NativeFn::IteratorProtoToArray, 0),
        ("forEach", NativeFn::IteratorProtoForEach, 1),
        ("some", NativeFn::IteratorProtoSome, 1),
        ("every", NativeFn::IteratorProtoEvery, 1),
        ("find", NativeFn::IteratorProtoFind, 1),
    ] {
        define_method(rt, iter_proto, name, func, arity);
    }
    let iter_helper_proto = rt.intrinsics.iterator_helper_proto;
    define_method(
        rt,
        iter_helper_proto,
        "next",
        NativeFn::IteratorHelperProtoNext,
        0,
    );
    define_method(
        rt,
        iter_helper_proto,
        "return",
        NativeFn::IteratorHelperProtoReturn,
        0,
    );
    define_to_string_tag(rt, iter_helper_proto, "Iterator Helper");
    let wrap_iter_proto = rt.intrinsics.wrap_for_valid_iterator_proto;
    define_method(
        rt,
        wrap_iter_proto,
        "next",
        NativeFn::WrapForValidIterProtoNext,
        0,
    );
    define_method(
        rt,
        wrap_iter_proto,
        "return",
        NativeFn::WrapForValidIterProtoReturn,
        0,
    );
    for (proto, next_fn, tag) in [
        (
            rt.intrinsics.array_iterator_proto,
            NativeFn::ArrayIterProtoNext,
            "Array Iterator",
        ),
        (
            rt.intrinsics.string_iterator_proto,
            NativeFn::StringIterProtoNext,
            "String Iterator",
        ),
        (
            rt.intrinsics.map_iterator_proto,
            NativeFn::MapIterProtoNext,
            "Map Iterator",
        ),
        (
            rt.intrinsics.set_iterator_proto,
            NativeFn::SetIterProtoNext,
            "Set Iterator",
        ),
    ] {
        define_method(rt, proto, "next", next_fn, 0);
        define_to_string_tag(rt, proto, tag);
    }

    // `%GeneratorFunction%`, `%GeneratorFunction.prototype%`, `%GeneratorPrototype%`
    let gen_fn_proto = rt.intrinsics.generator_function_proto;
    let gen_proto = rt.intrinsics.generator_proto;
    let gen_fn_ctor = rt.alloc_native_fn(
        "GeneratorFunction",
        NativeFn::GeneratorFunctionCtor,
        1,
        true,
    );
    rt.set_object_proto(gen_fn_ctor, Some(fn_ctor));
    rt.define_own_data_property(
        gen_fn_ctor,
        SYM_PROTOTYPE,
        JsValue::from_object(gen_fn_proto),
        PropertyAttrs::CONST_HIDDEN,
    );
    rt.define_own_data_property(
        gen_fn_proto,
        SYM_CONSTRUCTOR,
        JsValue::from_object(gen_fn_ctor),
        PropertyAttrs::new(false, false, true),
    );
    rt.define_own_data_property(
        gen_fn_proto,
        SYM_PROTOTYPE,
        JsValue::from_object(gen_proto),
        PropertyAttrs::new(false, false, true),
    );
    define_to_string_tag(rt, gen_fn_proto, "GeneratorFunction");
    rt.define_own_data_property(
        gen_proto,
        SYM_CONSTRUCTOR,
        JsValue::from_object(gen_fn_proto),
        PropertyAttrs::new(false, false, true),
    );
    define_method(rt, gen_proto, "next", NativeFn::GeneratorProtoNext, 1);
    define_method(rt, gen_proto, "return", NativeFn::GeneratorProtoReturn, 1);
    define_method(rt, gen_proto, "throw", NativeFn::GeneratorProtoThrow, 1);
    define_to_string_tag(rt, gen_proto, "Generator");

    // `%AsyncFunction%`, `%AsyncFunction.prototype%` (ECMA-262 27.7)
    let async_fn_proto = rt.intrinsics.async_function_proto;
    let async_fn_ctor = rt.alloc_native_fn("AsyncFunction", NativeFn::AsyncFunctionCtor, 1, true);
    rt.set_object_proto(async_fn_ctor, Some(fn_ctor));
    rt.define_own_data_property(
        async_fn_ctor,
        SYM_PROTOTYPE,
        JsValue::from_object(async_fn_proto),
        PropertyAttrs::CONST_HIDDEN,
    );
    rt.define_own_data_property(
        async_fn_proto,
        SYM_CONSTRUCTOR,
        JsValue::from_object(async_fn_ctor),
        PropertyAttrs::new(false, false, true),
    );
    define_to_string_tag(rt, async_fn_proto, "AsyncFunction");

    // `%AsyncIteratorPrototype%` (ECMA-262 27.1.3)
    let async_iter_proto = rt.intrinsics.async_iterator_proto;
    let async_iter_sym_fn = rt.alloc_native_fn(
        "[Symbol.asyncIterator]",
        NativeFn::AsyncIteratorProtoAsyncIterator,
        0,
        false,
    );
    rt.define_own_data_property(
        async_iter_proto,
        SYM_WK_ASYNC_ITERATOR,
        JsValue::from_object(async_iter_sym_fn),
        PropertyAttrs::METHOD_DEFAULT,
    );

    // `%AsyncFromSyncIteratorPrototype%` (ECMA-262 27.1.4.2)
    let async_from_sync_proto = rt.intrinsics.async_from_sync_iterator_proto;
    define_methods(
        rt,
        async_from_sync_proto,
        &[
            ("next", NativeFn::AsyncFromSyncIteratorProtoNext, 1),
            ("return", NativeFn::AsyncFromSyncIteratorProtoReturn, 1),
            ("throw", NativeFn::AsyncFromSyncIteratorProtoThrow, 1),
        ],
    );

    // `%AsyncGeneratorFunction%`, `%AsyncGeneratorFunction.prototype%`, `%AsyncGeneratorPrototype%` (ECMA-262 27.4 & 27.6)
    let async_gen_fn_proto = rt.intrinsics.async_generator_function_proto;
    let async_gen_proto = rt.intrinsics.async_generator_proto;
    let async_gen_fn_ctor = rt.alloc_native_fn(
        "AsyncGeneratorFunction",
        NativeFn::AsyncGeneratorFunctionCtor,
        1,
        true,
    );
    rt.set_object_proto(async_gen_fn_ctor, Some(fn_ctor));
    rt.define_own_data_property(
        async_gen_fn_ctor,
        SYM_PROTOTYPE,
        JsValue::from_object(async_gen_fn_proto),
        PropertyAttrs::CONST_HIDDEN,
    );
    rt.define_own_data_property(
        async_gen_fn_proto,
        SYM_CONSTRUCTOR,
        JsValue::from_object(async_gen_fn_ctor),
        PropertyAttrs::new(false, false, true),
    );
    rt.define_own_data_property(
        async_gen_fn_proto,
        SYM_PROTOTYPE,
        JsValue::from_object(async_gen_proto),
        PropertyAttrs::new(false, false, true),
    );
    define_to_string_tag(rt, async_gen_fn_proto, "AsyncGeneratorFunction");
    rt.define_own_data_property(
        async_gen_proto,
        SYM_CONSTRUCTOR,
        JsValue::from_object(async_gen_fn_proto),
        PropertyAttrs::new(false, false, true),
    );
    define_methods(
        rt,
        async_gen_proto,
        &[
            ("next", NativeFn::AsyncGeneratorProtoNext, 1),
            ("return", NativeFn::AsyncGeneratorProtoReturn, 1),
            ("throw", NativeFn::AsyncGeneratorProtoThrow, 1),
        ],
    );
    define_to_string_tag(rt, async_gen_proto, "AsyncGenerator");

    // `Promise` & `Promise.prototype`
    let prom_proto = rt.intrinsics.promise_proto;
    let prom_ctor = rt.alloc_native_fn("Promise", NativeFn::PromiseCtor, 1, true);
    rt.intrinsics.promise_ctor = prom_ctor;
    link_ctor_proto(rt, prom_ctor, prom_proto);
    define_method(rt, prom_ctor, "resolve", NativeFn::PromiseResolve, 1);
    define_method(rt, prom_ctor, "reject", NativeFn::PromiseReject, 1);
    define_method(rt, prom_ctor, "all", NativeFn::PromiseAll, 1);
    define_method(rt, prom_ctor, "allSettled", NativeFn::PromiseAllSettled, 1);
    define_method(rt, prom_ctor, "any", NativeFn::PromiseAny, 1);
    define_method(rt, prom_ctor, "race", NativeFn::PromiseRace, 1);
    define_method(
        rt,
        prom_ctor,
        "withResolvers",
        NativeFn::PromiseWithResolvers,
        0,
    );
    define_method(rt, prom_ctor, "try", NativeFn::PromiseTry, 1);
    let prom_species =
        rt.alloc_native_fn("get [Symbol.species]", NativeFn::PromiseSpecies, 0, false);
    rt.define_own_accessor_property(
        prom_ctor,
        SYM_WK_SPECIES,
        JsValue::from_object(prom_species),
        JsValue::UNDEFINED,
        PropertyAttrs::accessor(false, true),
    );
    define_method(rt, prom_proto, "then", NativeFn::PromiseProtoThen, 2);
    define_method(rt, prom_proto, "catch", NativeFn::PromiseProtoCatch, 1);
    define_method(rt, prom_proto, "finally", NativeFn::PromiseProtoFinally, 1);
    define_to_string_tag(rt, prom_proto, "Promise");
    define_data(
        rt,
        global,
        "Promise",
        JsValue::from_object(prom_ctor),
        PropertyAttrs::METHOD_DEFAULT,
    );

    // `Symbol` & `Symbol.prototype`
    let sym_proto = rt.intrinsics.symbol_proto;
    let sym_ctor = rt.alloc_native_fn("Symbol", NativeFn::SymbolCtor, 0, true);
    link_ctor_proto(rt, sym_ctor, sym_proto);
    define_method(rt, sym_ctor, "for", NativeFn::SymbolFor, 1);
    define_method(rt, sym_ctor, "keyFor", NativeFn::SymbolKeyFor, 1);
    for &(id, prop_name, _) in WELL_KNOWN_SYMBOLS {
        define_data(
            rt,
            sym_ctor,
            prop_name,
            JsValue::from_symbol(id),
            PropertyAttrs::CONST_HIDDEN,
        );
    }
    define_method(rt, sym_proto, "toString", NativeFn::SymbolProtoToString, 0);
    define_method(rt, sym_proto, "valueOf", NativeFn::SymbolProtoValueOf, 0);
    let sym_to_prim = rt.alloc_native_fn(
        "[Symbol.toPrimitive]",
        NativeFn::SymbolProtoToPrimitive,
        1,
        false,
    );
    rt.define_own_data_property(
        sym_proto,
        SYM_WK_TO_PRIMITIVE,
        JsValue::from_object(sym_to_prim),
        PropertyAttrs::new(false, false, true),
    );
    let sym_desc_getter = rt.alloc_native_fn(
        "get description",
        NativeFn::SymbolProtoDescription,
        0,
        false,
    );
    rt.define_own_accessor_property(
        sym_proto,
        SYM_DESCRIPTION,
        JsValue::from_object(sym_desc_getter),
        JsValue::UNDEFINED,
        PropertyAttrs::accessor(false, true),
    );
    define_to_string_tag(rt, sym_proto, "Symbol");
    define_data(
        rt,
        global,
        "Symbol",
        JsValue::from_object(sym_ctor),
        PropertyAttrs::METHOD_DEFAULT,
    );

    crate::regexp_builtins::install_regexp_builtins(rt);
    crate::proxy::install_proxy_and_reflect(rt, global);
    crate::date::install_date_builtins(rt, global);
    crate::typed_array::install_typed_array_builtins(rt, global);
    crate::intl::install_intl_builtins(rt, global);
    crate::temporal::install_temporal_builtins(rt, global);
    crate::shadow_realm::install_shadow_realm(rt);
    crate::wasm_api::install_webassembly(rt);

    // Enable inline `Array.prototype.push` and `String.prototype.*` fast paths
    // now that all builtin prototype properties have been installed. Mark
    // `Object.prototype`, `Array.prototype`, and `String.prototype` as `is_proto`
    // so inline SET ICs cannot bypass `note_obj_mutated` invalidation.
    rt.heap.get_object_mut(rt.intrinsics.object_proto).is_proto = true;
    rt.heap.get_object_mut(rt.intrinsics.array_proto).is_proto = true;
    rt.heap.get_object_mut(rt.intrinsics.string_proto).is_proto = true;
    rt.fast_array_proto = rt.intrinsics.array_proto.0;
    rt.fast_string_valid = 1;
    rt.fast_map_proto = rt.intrinsics.map_proto.0;
    rt.fast_set_proto = rt.intrinsics.set_proto.0;
    rt.fast_promise_proto = rt.intrinsics.promise_proto.0;
}

pub(crate) fn define_to_string_tag(rt: &mut Runtime, obj: GcRef, tag: &str) {
    let val = rt.alloc_string(tag.to_owned());
    rt.define_own_data_property(
        obj,
        SYM_WK_TO_STRING_TAG,
        val,
        PropertyAttrs::new(false, false, true),
    );
}

pub(crate) fn define_data(
    rt: &mut Runtime,
    obj: GcRef,
    name: &str,
    val: JsValue,
    attrs: PropertyAttrs,
) {
    let sym = rt.interner.intern(name);
    rt.define_own_data_property(obj, sym, val, attrs);
}

pub(crate) fn define_method(rt: &mut Runtime, obj: GcRef, name: &str, func: NativeFn, arity: u32) {
    let fn_ref = rt.alloc_native_fn(name, func, arity, false);
    define_data(
        rt,
        obj,
        name,
        JsValue::from_object(fn_ref),
        PropertyAttrs::METHOD_DEFAULT,
    );
}

pub(crate) fn define_methods(rt: &mut Runtime, obj: GcRef, methods: &[(&str, NativeFn, u32)]) {
    for &(name, func, arity) in methods {
        define_method(rt, obj, name, func, arity);
    }
}

pub(crate) fn define_getter(rt: &mut Runtime, obj: GcRef, name: &str, func: NativeFn) {
    let getter = rt.alloc_native_fn(&format!("get {name}"), func, 0, false);
    let sym = rt.interner.intern(name);
    rt.define_own_accessor_property(
        obj,
        sym,
        JsValue::from_object(getter),
        JsValue::UNDEFINED,
        PropertyAttrs::accessor(false, true),
    );
}

pub(crate) fn link_ctor_proto(rt: &mut Runtime, ctor: GcRef, proto: GcRef) {
    rt.define_own_data_property(
        ctor,
        SYM_PROTOTYPE,
        JsValue::from_object(proto),
        PropertyAttrs::CONST_HIDDEN,
    );
    rt.define_own_data_property(
        proto,
        SYM_CONSTRUCTOR,
        JsValue::from_object(ctor),
        PropertyAttrs::METHOD_DEFAULT,
    );
}

/// Dispatches a built-in native function call inside an RAII [`ShadowScope`]
/// so any temporary roots pushed by native handlers are guaranteed to unwind on
/// every normal return or `?` exception path.
pub fn call_native(
    rt: &mut Runtime,
    func: NativeFn,
    this_arg: JsValue,
    args: &[JsValue],
    is_construct: bool,
) -> JsResult<JsValue> {
    rt.with_shadow_scope(|rt| call_native_inner(rt, func, this_arg, args, is_construct))
}

fn call_native_inner(
    rt: &mut Runtime,
    func: NativeFn,
    this_arg: JsValue,
    args: &[JsValue],
    is_construct: bool,
) -> JsResult<JsValue> {
    let arg = |i: usize| args.get(i).copied().unwrap_or(JsValue::UNDEFINED);
    match func {
        NativeFn::ObjectCtor
        | NativeFn::ObjectCreate
        | NativeFn::ObjectDefineProperty
        | NativeFn::ObjectDefineProperties
        | NativeFn::ObjectGetOwnPropertyDescriptor
        | NativeFn::ObjectGetOwnPropertyNames
        | NativeFn::ObjectGetOwnPropertySymbols
        | NativeFn::ObjectGetPrototypeOf
        | NativeFn::ObjectSetPrototypeOf
        | NativeFn::ObjectKeys
        | NativeFn::ObjectValues
        | NativeFn::ObjectEntries
        | NativeFn::ObjectAssign
        | NativeFn::ObjectFreeze
        | NativeFn::ObjectIsFrozen
        | NativeFn::ObjectSeal
        | NativeFn::ObjectIsSealed
        | NativeFn::ObjectPreventExtensions
        | NativeFn::ObjectIsExtensible
        | NativeFn::ObjectHasOwn
        | NativeFn::ObjectIs
        | NativeFn::ObjectGroupBy
        | NativeFn::ObjectProtoHasOwnProperty
        | NativeFn::ObjectProtoIsPrototypeOf
        | NativeFn::ObjectProtoPropertyIsEnumerable
        | NativeFn::ObjectProtoToString
        | NativeFn::ObjectProtoValueOf
        | NativeFn::JsonStringify
        | NativeFn::JsonParse
        | NativeFn::ErrorCtor
        | NativeFn::TypeErrorCtor
        | NativeFn::ReferenceErrorCtor
        | NativeFn::SyntaxErrorCtor
        | NativeFn::RangeErrorCtor
        | NativeFn::EvalErrorCtor
        | NativeFn::AggregateErrorCtor
        | NativeFn::ErrorIsError
        | NativeFn::ErrorProtoToString
        | NativeFn::ObjectProtoToLocaleString
        | NativeFn::ObjectProtoDefineGetter
        | NativeFn::ObjectProtoDefineSetter
        | NativeFn::ObjectProtoLookupGetter
        | NativeFn::ObjectProtoLookupSetter => {
            object::call_object_native(rt, func, this_arg, args, is_construct)
        }
        NativeFn::ArrayCtor
        | NativeFn::ArrayIsArray
        | NativeFn::ArrayOf
        | NativeFn::ArrayFrom
        | NativeFn::ArrayProtoPush
        | NativeFn::ArrayProtoPop
        | NativeFn::ArrayProtoShift
        | NativeFn::ArrayProtoUnshift
        | NativeFn::ArrayProtoSlice
        | NativeFn::ArrayProtoSplice
        | NativeFn::ArrayProtoConcat
        | NativeFn::ArrayProtoToString
        | NativeFn::ArrayProtoJoin
        | NativeFn::ArrayProtoIndexOf
        | NativeFn::ArrayProtoLastIndexOf
        | NativeFn::ArrayProtoIncludes
        | NativeFn::ArrayProtoReverse
        | NativeFn::ArrayProtoSort
        | NativeFn::ArrayProtoMap
        | NativeFn::ArrayProtoFilter
        | NativeFn::ArrayProtoReduce
        | NativeFn::ArrayProtoReduceRight
        | NativeFn::ArrayProtoForEach
        | NativeFn::ArrayProtoFind
        | NativeFn::ArrayProtoFindIndex
        | NativeFn::ArrayProtoFindLast
        | NativeFn::ArrayProtoFindLastIndex
        | NativeFn::ArrayProtoSome
        | NativeFn::ArrayProtoEvery
        | NativeFn::ArrayProtoFlat
        | NativeFn::ArrayProtoFlatMap
        | NativeFn::ArrayProtoFill
        | NativeFn::ArrayProtoCopyWithin
        | NativeFn::ArrayProtoAt
        | NativeFn::ArrayProtoToReversed
        | NativeFn::ArrayProtoToSorted
        | NativeFn::ArrayProtoToSpliced
        | NativeFn::ArrayProtoWith
        | NativeFn::ArrayProtoKeys
        | NativeFn::ArrayProtoValues
        | NativeFn::ArrayProtoEntries
        | NativeFn::ArrayIterProtoNext
        | NativeFn::ArrayProtoToLocaleString => {
            array::call_array_native(rt, func, this_arg, args, is_construct)
        }
        NativeFn::StringCtor
        | NativeFn::StringFromCharCode
        | NativeFn::StringRaw
        | NativeFn::StringFromCodePoint
        | NativeFn::StringProtoCharAt
        | NativeFn::StringProtoCharCodeAt
        | NativeFn::StringProtoConcat
        | NativeFn::StringProtoCodePointAt
        | NativeFn::StringProtoSlice
        | NativeFn::StringProtoSubstring
        | NativeFn::StringProtoIndexOf
        | NativeFn::StringProtoLastIndexOf
        | NativeFn::StringProtoIncludes
        | NativeFn::StringProtoStartsWith
        | NativeFn::StringProtoEndsWith
        | NativeFn::StringProtoMatch
        | NativeFn::StringProtoMatchAll
        | NativeFn::StringProtoSearch
        | NativeFn::StringProtoSplit
        | NativeFn::StringProtoTrim
        | NativeFn::StringProtoTrimStart
        | NativeFn::StringProtoTrimEnd
        | NativeFn::StringProtoToUpperCase
        | NativeFn::StringProtoToLowerCase
        | NativeFn::StringProtoRepeat
        | NativeFn::StringProtoReplace
        | NativeFn::StringProtoReplaceAll
        | NativeFn::StringProtoPadStart
        | NativeFn::StringProtoPadEnd
        | NativeFn::StringProtoToString
        | NativeFn::StringProtoIterator
        | NativeFn::StringIterProtoNext
        | NativeFn::EncodeURI
        | NativeFn::EncodeURIComponent
        | NativeFn::DecodeURI
        | NativeFn::DecodeURIComponent
        | NativeFn::StringProtoAt
        | NativeFn::StringProtoIsWellFormed
        | NativeFn::StringProtoToWellFormed
        | NativeFn::StringProtoLocaleCompare => {
            string::call_string_native(rt, func, this_arg, args, is_construct)
        }
        NativeFn::ParseInt
        | NativeFn::ParseFloat
        | NativeFn::IsNaN
        | NativeFn::IsFinite
        | NativeFn::NumberCtor
        | NativeFn::NumberIsNaN
        | NativeFn::NumberIsFinite
        | NativeFn::NumberIsInteger
        | NativeFn::NumberIsSafeInteger
        | NativeFn::NumberProtoToFixed
        | NativeFn::NumberProtoToString
        | NativeFn::NumberProtoValueOf
        | NativeFn::BooleanCtor
        | NativeFn::BooleanProtoToString
        | NativeFn::BooleanProtoValueOf
        | NativeFn::MathFloor
        | NativeFn::MathCeil
        | NativeFn::MathRound
        | NativeFn::MathTrunc
        | NativeFn::MathAbs
        | NativeFn::MathSqrt
        | NativeFn::MathPow
        | NativeFn::MathMin
        | NativeFn::MathMax
        | NativeFn::MathSign
        | NativeFn::MathClz32
        | NativeFn::MathImul
        | NativeFn::MathFround
        | NativeFn::MathF16round
        | NativeFn::MathSin
        | NativeFn::MathCos
        | NativeFn::MathTan
        | NativeFn::MathLog
        | NativeFn::MathExp
        | NativeFn::BigIntCtor
        | NativeFn::BigIntAsIntN
        | NativeFn::BigIntAsUintN
        | NativeFn::BigIntProtoToString
        | NativeFn::BigIntProtoValueOf
        | NativeFn::NumberProtoToExponential
        | NativeFn::NumberProtoToPrecision
        | NativeFn::NumberProtoToLocaleString
        | NativeFn::MathAcos
        | NativeFn::MathAcosh
        | NativeFn::MathAsin
        | NativeFn::MathAsinh
        | NativeFn::MathAtan
        | NativeFn::MathAtan2
        | NativeFn::MathAtanh
        | NativeFn::MathCbrt
        | NativeFn::MathCosh
        | NativeFn::MathExpm1
        | NativeFn::MathHypot
        | NativeFn::MathLog1p
        | NativeFn::MathLog10
        | NativeFn::MathLog2
        | NativeFn::MathRandom
        | NativeFn::MathSinh
        | NativeFn::MathTanh => {
            number_math::call_number_math_native(rt, func, this_arg, args, is_construct)
        }
        NativeFn::MapCtor
        | NativeFn::MapProtoGet
        | NativeFn::MapProtoSet
        | NativeFn::MapProtoHas
        | NativeFn::MapProtoDelete
        | NativeFn::MapProtoClear
        | NativeFn::MapProtoForEach
        | NativeFn::MapProtoKeys
        | NativeFn::MapProtoValues
        | NativeFn::MapProtoEntries
        | NativeFn::MapGroupBy
        | NativeFn::SetCtor
        | NativeFn::SetProtoAdd
        | NativeFn::SetProtoHas
        | NativeFn::SetProtoDelete
        | NativeFn::SetProtoClear
        | NativeFn::SetProtoForEach
        | NativeFn::SetProtoValues
        | NativeFn::SetProtoEntries
        | NativeFn::SetProtoUnion
        | NativeFn::SetProtoIntersection
        | NativeFn::SetProtoDifference
        | NativeFn::SetProtoSymmetricDifference
        | NativeFn::SetProtoIsSubsetOf
        | NativeFn::SetProtoIsSupersetOf
        | NativeFn::SetProtoIsDisjointFrom
        | NativeFn::MapIterProtoNext
        | NativeFn::SetIterProtoNext
        | NativeFn::WeakMapCtor
        | NativeFn::WeakMapProtoGet
        | NativeFn::WeakMapProtoSet
        | NativeFn::WeakMapProtoHas
        | NativeFn::WeakMapProtoDelete
        | NativeFn::WeakSetCtor
        | NativeFn::WeakSetProtoAdd
        | NativeFn::WeakSetProtoHas
        | NativeFn::WeakSetProtoDelete
        | NativeFn::WeakRefCtor
        | NativeFn::WeakRefProtoDeref
        | NativeFn::FinalizationRegistryCtor
        | NativeFn::FinalizationRegistryProtoRegister
        | NativeFn::FinalizationRegistryProtoUnregister
        | NativeFn::MapProtoGetSize
        | NativeFn::SetProtoGetSize => {
            collections::call_collections_native(rt, func, this_arg, args, is_construct)
        }
        NativeFn::Eval
        | NativeFn::FunctionCtor
        | NativeFn::GeneratorFunctionCtor
        | NativeFn::AsyncFunctionCtor
        | NativeFn::AsyncGeneratorFunctionCtor
        | NativeFn::ConsoleLog
        | NativeFn::IpcSend
        | NativeFn::IpcRecv
        | NativeFn::SetTimeout
        | NativeFn::SetInterval
        | NativeFn::ClearTimeout
        | NativeFn::ClearInterval
        | NativeFn::QueueMicrotask
        | NativeFn::FunctionProtoCall
        | NativeFn::FunctionProtoApply
        | NativeFn::FunctionProtoBind
        | NativeFn::FunctionProtoToString
        | NativeFn::FunctionProtoHasInstance
        | NativeFn::GeneratorProtoNext
        | NativeFn::GeneratorProtoReturn
        | NativeFn::GeneratorProtoThrow
        | NativeFn::AsyncGeneratorProtoNext
        | NativeFn::AsyncGeneratorProtoReturn
        | NativeFn::AsyncGeneratorProtoThrow
        | NativeFn::AsyncFromSyncIteratorProtoNext
        | NativeFn::AsyncFromSyncIteratorProtoReturn
        | NativeFn::AsyncFromSyncIteratorProtoThrow
        | NativeFn::Test262EvalScript
        | NativeFn::Test262DetachArrayBuffer
        | NativeFn::Test262Gc
        | NativeFn::ThrowTypeError
        | NativeFn::FunctionProtoNoop
        | NativeFn::SymbolCtor
        | NativeFn::SymbolFor
        | NativeFn::SymbolKeyFor
        | NativeFn::SymbolProtoToString
        | NativeFn::SymbolProtoValueOf
        | NativeFn::SymbolProtoToPrimitive
        | NativeFn::SymbolProtoDescription => {
            function_symbol::call_function_symbol_native(rt, func, this_arg, args, is_construct)
        }
        NativeFn::PromiseCtor
        | NativeFn::PromiseResolve
        | NativeFn::PromiseReject
        | NativeFn::PromiseSpecies
        | NativeFn::PromiseAll
        | NativeFn::PromiseAllSettled
        | NativeFn::PromiseAny
        | NativeFn::PromiseRace
        | NativeFn::PromiseWithResolvers
        | NativeFn::PromiseTry
        | NativeFn::PromiseProtoThen
        | NativeFn::PromiseProtoCatch
        | NativeFn::PromiseProtoFinally => {
            promise::call_promise_native(rt, func, this_arg, args, is_construct)
        }
        NativeFn::ShadowRealmCtor => crate::shadow_realm::shadow_realm_ctor(rt, is_construct),
        NativeFn::ShadowRealmProtoEvaluate => {
            crate::shadow_realm::shadow_realm_evaluate(rt, this_arg, arg(0))
        }
        NativeFn::ShadowRealmProtoImportValue => {
            crate::shadow_realm::shadow_realm_import_value(rt, this_arg, arg(0), arg(1))
        }
        NativeFn::WasmValidate => crate::wasm_api::wasm_validate(rt, arg(0)),
        NativeFn::WasmCompile => crate::wasm_api::wasm_compile(rt, arg(0)),
        NativeFn::WasmInstantiate => crate::wasm_api::wasm_instantiate(rt, arg(0), arg(1)),
        NativeFn::WasmCompileErrorCtor => crate::wasm_api::wasm_error_ctor(
            rt,
            rt.intrinsics.wasm_compile_error_proto,
            "CompileError",
            arg(0),
            arg(1),
        ),
        NativeFn::WasmLinkErrorCtor => crate::wasm_api::wasm_error_ctor(
            rt,
            rt.intrinsics.wasm_link_error_proto,
            "LinkError",
            arg(0),
            arg(1),
        ),
        NativeFn::WasmRuntimeErrorCtor => crate::wasm_api::wasm_error_ctor(
            rt,
            rt.intrinsics.wasm_runtime_error_proto,
            "RuntimeError",
            arg(0),
            arg(1),
        ),
        NativeFn::WasmModuleCtor => crate::wasm_api::wasm_module_ctor(rt, is_construct, arg(0)),
        NativeFn::WasmModuleExports => crate::wasm_api::wasm_module_exports(rt, arg(0)),
        NativeFn::WasmModuleImports => crate::wasm_api::wasm_module_imports(rt, arg(0)),
        NativeFn::WasmModuleCustomSections => {
            crate::wasm_api::wasm_module_custom_sections(rt, arg(0), arg(1))
        }
        NativeFn::WasmInstanceCtor => {
            crate::wasm_api::wasm_instance_ctor(rt, is_construct, arg(0), arg(1))
        }
        NativeFn::WasmMemoryCtor => crate::wasm_api::wasm_memory_ctor(rt, is_construct, arg(0)),
        NativeFn::WasmMemoryProtoGetBuffer => crate::wasm_api::wasm_memory_get_buffer(rt, this_arg),
        NativeFn::WasmMemoryProtoGrow => crate::wasm_api::wasm_memory_grow(rt, this_arg, arg(0)),
        NativeFn::WasmTableCtor => {
            crate::wasm_api::wasm_table_ctor(rt, is_construct, arg(0), args.get(1).copied())
        }
        NativeFn::WasmTableProtoGetLength => crate::wasm_api::wasm_table_get_length(rt, this_arg),
        NativeFn::WasmTableProtoGet => crate::wasm_api::wasm_table_get(rt, this_arg, arg(0)),
        NativeFn::WasmTableProtoSet => {
            crate::wasm_api::wasm_table_set(rt, this_arg, arg(0), args.get(1).copied())
        }
        NativeFn::WasmTableProtoGrow => {
            crate::wasm_api::wasm_table_grow(rt, this_arg, arg(0), args.get(1).copied())
        }
        NativeFn::WasmGlobalCtor => {
            crate::wasm_api::wasm_global_ctor(rt, is_construct, arg(0), args.get(1).copied())
        }
        NativeFn::WasmGlobalProtoGetValue => crate::wasm_api::wasm_global_get_value(rt, this_arg),
        NativeFn::WasmGlobalProtoSetValue => {
            crate::wasm_api::wasm_global_set_value(rt, this_arg, arg(0))
        }
        NativeFn::UriErrorCtor => crate::es_modern::make_error_instance(
            rt,
            rt.intrinsics.uri_error_proto,
            "URIError",
            arg(0),
            arg(1),
        ),
        NativeFn::IteratorCtor => crate::es_modern::iterator_ctor(rt, is_construct),
        NativeFn::IteratorFrom => crate::es_modern::iterator_from(rt, arg(0)),
        NativeFn::IteratorProtoConstructorGet => {
            Ok(crate::es_modern::iterator_proto_constructor_get(rt))
        }
        NativeFn::IteratorProtoConstructorSet => {
            crate::es_modern::iterator_proto_constructor_set(rt, this_arg, arg(0))
        }
        NativeFn::IteratorProtoToStringTagGet => {
            Ok(crate::es_modern::iterator_proto_to_string_tag_get(rt))
        }
        NativeFn::IteratorProtoToStringTagSet => {
            crate::es_modern::iterator_proto_to_string_tag_set(rt, this_arg, arg(0))
        }
        NativeFn::IteratorProtoIterator => Ok(this_arg),
        NativeFn::IteratorProtoMap => crate::es_modern::iterator_proto_map(rt, this_arg, arg(0)),
        NativeFn::IteratorProtoFilter => {
            crate::es_modern::iterator_proto_filter(rt, this_arg, arg(0))
        }
        NativeFn::IteratorProtoTake => crate::es_modern::iterator_proto_take(rt, this_arg, arg(0)),
        NativeFn::IteratorProtoDrop => crate::es_modern::iterator_proto_drop(rt, this_arg, arg(0)),
        NativeFn::IteratorProtoFlatMap => {
            crate::es_modern::iterator_proto_flat_map(rt, this_arg, arg(0))
        }
        NativeFn::IteratorProtoReduce => {
            crate::es_modern::iterator_proto_reduce(rt, this_arg, args)
        }
        NativeFn::IteratorProtoToArray => crate::es_modern::iterator_proto_to_array(rt, this_arg),
        NativeFn::IteratorProtoForEach => {
            crate::es_modern::iterator_proto_for_each(rt, this_arg, arg(0))
        }
        NativeFn::IteratorProtoSome => crate::es_modern::iterator_proto_predicate(
            rt,
            this_arg,
            arg(0),
            crate::es_modern::IterPredMode::Some,
        ),
        NativeFn::IteratorProtoEvery => crate::es_modern::iterator_proto_predicate(
            rt,
            this_arg,
            arg(0),
            crate::es_modern::IterPredMode::Every,
        ),
        NativeFn::IteratorProtoFind => crate::es_modern::iterator_proto_predicate(
            rt,
            this_arg,
            arg(0),
            crate::es_modern::IterPredMode::Find,
        ),
        NativeFn::IteratorHelperProtoNext => crate::es_modern::iterator_helper_next(rt, this_arg),
        NativeFn::IteratorHelperProtoReturn => {
            crate::es_modern::iterator_helper_return(rt, this_arg)
        }
        NativeFn::WrapForValidIterProtoNext => {
            crate::es_modern::wrap_for_valid_iter_next(rt, this_arg)
        }
        NativeFn::WrapForValidIterProtoReturn => {
            crate::es_modern::wrap_for_valid_iter_return(rt, this_arg)
        }
        NativeFn::AsyncIteratorProtoAsyncIterator => Ok(this_arg),
        NativeFn::ArrayBufferCtor
        | NativeFn::ArrayBufferIsView
        | NativeFn::ArrayBufferSpecies
        | NativeFn::ArrayBufferProtoByteLength
        | NativeFn::ArrayBufferProtoMaxByteLength
        | NativeFn::ArrayBufferProtoResizable
        | NativeFn::ArrayBufferProtoDetached
        | NativeFn::ArrayBufferProtoResize
        | NativeFn::ArrayBufferProtoTransfer
        | NativeFn::ArrayBufferProtoTransferToFixedLength
        | NativeFn::ArrayBufferProtoSlice
        | NativeFn::DataViewCtor
        | NativeFn::DataViewProtoBuffer
        | NativeFn::DataViewProtoByteLength
        | NativeFn::DataViewProtoByteOffset
        | NativeFn::DataViewGetInt8
        | NativeFn::DataViewGetUint8
        | NativeFn::DataViewGetInt16
        | NativeFn::DataViewGetUint16
        | NativeFn::DataViewGetInt32
        | NativeFn::DataViewGetUint32
        | NativeFn::DataViewGetFloat16
        | NativeFn::DataViewGetFloat32
        | NativeFn::DataViewGetFloat64
        | NativeFn::DataViewGetBigInt64
        | NativeFn::DataViewGetBigUint64
        | NativeFn::DataViewSetInt8
        | NativeFn::DataViewSetUint8
        | NativeFn::DataViewSetInt16
        | NativeFn::DataViewSetUint16
        | NativeFn::DataViewSetInt32
        | NativeFn::DataViewSetUint32
        | NativeFn::DataViewSetFloat16
        | NativeFn::DataViewSetFloat32
        | NativeFn::DataViewSetFloat64
        | NativeFn::DataViewSetBigInt64
        | NativeFn::DataViewSetBigUint64
        | NativeFn::TypedArrayBaseCtor
        | NativeFn::TypedArrayCtor(_)
        | NativeFn::TypedArrayFrom
        | NativeFn::TypedArrayOf
        | NativeFn::TypedArrayProtoBuffer
        | NativeFn::TypedArrayProtoByteLength
        | NativeFn::TypedArrayProtoByteOffset
        | NativeFn::TypedArrayProtoLength
        | NativeFn::TypedArrayProtoToStringTag
        | NativeFn::TypedArrayProtoSet
        | NativeFn::TypedArrayProtoSubarray
        | NativeFn::TypedArrayProtoSlice
        | NativeFn::TypedArrayProtoFill
        | NativeFn::TypedArrayProtoCopyWithin
        | NativeFn::TypedArrayProtoMap
        | NativeFn::TypedArrayProtoFilter
        | NativeFn::TypedArrayProtoForEach
        | NativeFn::TypedArrayProtoReduce
        | NativeFn::TypedArrayProtoReduceRight
        | NativeFn::TypedArrayProtoFind
        | NativeFn::TypedArrayProtoFindIndex
        | NativeFn::TypedArrayProtoFindLast
        | NativeFn::TypedArrayProtoFindLastIndex
        | NativeFn::TypedArrayProtoEvery
        | NativeFn::TypedArrayProtoSome
        | NativeFn::TypedArrayProtoIncludes
        | NativeFn::TypedArrayProtoIndexOf
        | NativeFn::TypedArrayProtoLastIndexOf
        | NativeFn::TypedArrayProtoJoin
        | NativeFn::TypedArrayProtoReverse
        | NativeFn::TypedArrayProtoToReversed
        | NativeFn::TypedArrayProtoSort
        | NativeFn::TypedArrayProtoToSorted
        | NativeFn::TypedArrayProtoWith
        | NativeFn::TypedArrayProtoAt
        | NativeFn::TypedArrayProtoKeys
        | NativeFn::TypedArrayProtoValues
        | NativeFn::TypedArrayProtoEntries
        | NativeFn::SharedArrayBufferCtor
        | NativeFn::SharedArrayBufferProtoByteLength
        | NativeFn::SharedArrayBufferProtoMaxByteLength
        | NativeFn::SharedArrayBufferProtoGrowable
        | NativeFn::SharedArrayBufferProtoGrow
        | NativeFn::SharedArrayBufferProtoSlice
        | NativeFn::AtomicsLoad
        | NativeFn::AtomicsStore
        | NativeFn::AtomicsAdd
        | NativeFn::AtomicsSub
        | NativeFn::AtomicsAnd
        | NativeFn::AtomicsOr
        | NativeFn::AtomicsXor
        | NativeFn::AtomicsExchange
        | NativeFn::AtomicsCompareExchange
        | NativeFn::AtomicsIsLockFree
        | NativeFn::AtomicsPause
        | NativeFn::AtomicsWait
        | NativeFn::AtomicsWaitAsync
        | NativeFn::AtomicsNotify => {
            crate::typed_array::call_typed_array_native(rt, func, this_arg, args, is_construct)
        }
        NativeFn::Intl(f) => crate::intl::call_intl_native(rt, f, this_arg, args, is_construct),
        NativeFn::Temporal(f) => {
            crate::temporal::call_temporal_native(rt, f, this_arg, args, is_construct)
        }
        NativeFn::DateCtor
        | NativeFn::DateNow
        | NativeFn::DateParse
        | NativeFn::DateUTC
        | NativeFn::DateProtoGetTime
        | NativeFn::DateProtoGetTimezoneOffset
        | NativeFn::DateProtoGetFullYear
        | NativeFn::DateProtoGetYear
        | NativeFn::DateProtoGetMonth
        | NativeFn::DateProtoGetDate
        | NativeFn::DateProtoGetDay
        | NativeFn::DateProtoGetHours
        | NativeFn::DateProtoGetMinutes
        | NativeFn::DateProtoGetSeconds
        | NativeFn::DateProtoGetMilliseconds
        | NativeFn::DateProtoSetTime
        | NativeFn::DateProtoSetFullYear
        | NativeFn::DateProtoSetMonth
        | NativeFn::DateProtoSetDate
        | NativeFn::DateProtoSetHours
        | NativeFn::DateProtoSetMinutes
        | NativeFn::DateProtoSetSeconds
        | NativeFn::DateProtoSetMilliseconds
        | NativeFn::DateProtoToISOString
        | NativeFn::DateProtoToUTCString
        | NativeFn::DateProtoToString
        | NativeFn::DateProtoToDateString
        | NativeFn::DateProtoToTimeString
        | NativeFn::DateProtoToJSON
        | NativeFn::DateProtoToPrimitive => {
            crate::date::call_date_native(rt, func, this_arg, args, is_construct)
        }
        NativeFn::ProxyCtor
        | NativeFn::ProxyRevocable
        | NativeFn::ReflectApply
        | NativeFn::ReflectConstruct
        | NativeFn::ReflectDefineProperty
        | NativeFn::ReflectDeleteProperty
        | NativeFn::ReflectGet
        | NativeFn::ReflectGetOwnPropertyDescriptor
        | NativeFn::ReflectGetPrototypeOf
        | NativeFn::ReflectHas
        | NativeFn::ReflectIsExtensible
        | NativeFn::ReflectOwnKeys
        | NativeFn::ReflectPreventExtensions
        | NativeFn::ReflectSet
        | NativeFn::ReflectSetPrototypeOf => {
            crate::proxy::call_proxy_or_reflect(rt, func, args, is_construct)
        }
        NativeFn::RegExpCtor => {
            crate::regexp_builtins::regexp_ctor(rt, arg(0), arg(1), is_construct)
        }
        NativeFn::RegExpEscape => crate::regexp_builtins::regexp_escape(rt, arg(0)),
        NativeFn::RegExpSpecies => Ok(this_arg),
        NativeFn::RegExpProtoExec => {
            crate::regexp_builtins::regexp_proto_exec(rt, this_arg, arg(0))
        }
        NativeFn::RegExpProtoTest => {
            crate::regexp_builtins::regexp_proto_test(rt, this_arg, arg(0))
        }
        NativeFn::RegExpProtoToString => {
            crate::regexp_builtins::regexp_proto_to_string(rt, this_arg)
        }
        NativeFn::RegExpProtoSource => crate::regexp_builtins::regexp_proto_source(rt, this_arg),
        NativeFn::RegExpProtoFlags => crate::regexp_builtins::regexp_proto_flags(rt, this_arg),
        NativeFn::RegExpProtoHasIndices => crate::regexp_builtins::regexp_flag_getter(
            rt,
            this_arg,
            crate::regexp_bridge::FLAG_HAS_INDICES,
        ),
        NativeFn::RegExpProtoGlobal => crate::regexp_builtins::regexp_flag_getter(
            rt,
            this_arg,
            crate::regexp_bridge::FLAG_GLOBAL,
        ),
        NativeFn::RegExpProtoIgnoreCase => crate::regexp_builtins::regexp_flag_getter(
            rt,
            this_arg,
            crate::regexp_bridge::FLAG_IGNORE_CASE,
        ),
        NativeFn::RegExpProtoMultiline => crate::regexp_builtins::regexp_flag_getter(
            rt,
            this_arg,
            crate::regexp_bridge::FLAG_MULTILINE,
        ),
        NativeFn::RegExpProtoDotAll => crate::regexp_builtins::regexp_flag_getter(
            rt,
            this_arg,
            crate::regexp_bridge::FLAG_DOT_ALL,
        ),
        NativeFn::RegExpProtoUnicode => crate::regexp_builtins::regexp_flag_getter(
            rt,
            this_arg,
            crate::regexp_bridge::FLAG_UNICODE,
        ),
        NativeFn::RegExpProtoUnicodeSets => crate::regexp_builtins::regexp_flag_getter(
            rt,
            this_arg,
            crate::regexp_bridge::FLAG_UNICODE_SETS,
        ),
        NativeFn::RegExpProtoSticky => crate::regexp_builtins::regexp_flag_getter(
            rt,
            this_arg,
            crate::regexp_bridge::FLAG_STICKY,
        ),
        NativeFn::RegExpProtoMatch => {
            crate::regexp_builtins::regexp_proto_match(rt, this_arg, arg(0))
        }
        NativeFn::RegExpProtoMatchAll => {
            crate::regexp_builtins::regexp_proto_match_all(rt, this_arg, arg(0))
        }
        NativeFn::RegExpProtoReplace => {
            crate::regexp_builtins::regexp_proto_replace(rt, this_arg, arg(0), arg(1))
        }
        NativeFn::RegExpProtoSearch => {
            crate::regexp_builtins::regexp_proto_search(rt, this_arg, arg(0))
        }
        NativeFn::RegExpProtoSplit => {
            crate::regexp_builtins::regexp_proto_split(rt, this_arg, arg(0), arg(1))
        }
        NativeFn::RegExpStringIterProtoNext => {
            crate::regexp_builtins::regexp_string_iter_next(rt, this_arg)
        }
    }
}

#[inline]
pub(super) fn root_value(rt: &mut Runtime, val: JsValue) -> JsResult<usize> {
    let saved_sp = rt.shadow.sp();
    rt.root_push(val)?;
    Ok(saved_sp)
}

/// ECMA-262 `ToObject(argument)` for generic `Array.prototype` methods.
pub(super) fn to_object_for_array_method(rt: &mut Runtime, val: JsValue) -> JsResult<JsValue> {
    if val.is_nullish() {
        rt.throw_type_error("Cannot convert undefined or null to object");
        return Err(JsThrow);
    }
    Ok(rt.box_primitive_object(val))
}

pub(super) fn extract_array_elems(rt: &Runtime, val: JsValue) -> Vec<JsValue> {
    if let Some(r) = val.as_object_ref()
        && let ObjectKind::Array(elems) = &rt.heap.get_object(r).kind
    {
        return elems.to_vec();
    }
    Vec::new()
}

/// Installs the opt-in Test262 `$262` host object on `globalThis` when
/// requested by the Test262 harness (`\0TEST262_HOST\n` / `\0RESET_TEST262\n`).
pub fn install_test262_host(rt: &mut Runtime) {
    let host_obj = rt.alloc_object_with_proto(Some(rt.intrinsics.object_proto));
    let saved = rt.shadow.sp();
    if rt.try_root_push(JsValue::from_object(host_obj)).is_none() {
        return;
    }

    let sym_global = rt.interner.intern("global");
    let global_val = JsValue::from_object(rt.global_obj);
    rt.define_own_data_property(
        host_obj,
        sym_global,
        global_val,
        PropertyAttrs::DATA_DEFAULT,
    );

    for (name, func, arity) in [
        ("evalScript", NativeFn::Test262EvalScript, 1),
        ("detachArrayBuffer", NativeFn::Test262DetachArrayBuffer, 1),
        ("gc", NativeFn::Test262Gc, 0),
    ] {
        let f = rt.alloc_native_fn(name, func, arity, false);
        let sym = rt.interner.intern(name);
        rt.define_own_data_property(
            host_obj,
            sym,
            JsValue::from_object(f),
            PropertyAttrs::METHOD_DEFAULT,
        );
    }

    let sym_262 = rt.interner.intern("$262");
    rt.define_own_data_property(
        rt.global_obj,
        sym_262,
        JsValue::from_object(host_obj),
        PropertyAttrs::DATA_DEFAULT,
    );
    rt.shadow.pop_to(saved);
}
