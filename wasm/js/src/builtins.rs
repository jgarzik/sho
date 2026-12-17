//! ECMAScript standard built-in constructors, prototypes, and global functions.

use crate::gc::{
    BuiltinIterator, COLLECTION_BUCKET_EMPTY, COLLECTION_BUCKET_TOMBSTONE, FinalizationCell,
    FinalizationRegistryData, GenResumeKind, IterKind, JsFunction, JsObject, MapData, NativeFn,
    ObjectKind, PropertyAttrs, SetData, WeakKey,
};
use crate::host::{host_ipc_recv, host_ipc_send, host_log};
use crate::intern::{
    SYM_CONSTRUCTOR, SYM_DESCRIPTION, SYM_LENGTH, SYM_MESSAGE, SYM_NAME, SYM_PROTOTYPE, SYM_THEN,
    SYM_WK_ASYNC_ITERATOR, SYM_WK_HAS_INSTANCE, SYM_WK_IS_CONCAT_SPREADABLE, SYM_WK_ITERATOR,
    SYM_WK_SPECIES, SYM_WK_TO_PRIMITIVE, SYM_WK_TO_STRING_TAG, WELL_KNOWN_SYMBOLS,
};
use crate::js_string::JsString;
use crate::json;
use crate::runtime::{MAX_ITER_ELEMS, Runtime};
use crate::value::{
    GcRef, JsResult, JsThrow, JsValue, format_number, js_parse_float, js_parse_int, to_int32,
    to_integer_or_infinity,
};

/// Installs all standard realm globals, constructors, and prototype methods onto `rt`.
pub fn install_realm_builtins(rt: &mut Runtime) {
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
    define_method(
        rt,
        obj_ctor,
        "defineProperty",
        NativeFn::ObjectDefineProperty,
        3,
    );
    define_method(
        rt,
        obj_ctor,
        "defineProperties",
        NativeFn::ObjectDefineProperties,
        2,
    );
    define_method(
        rt,
        obj_ctor,
        "getOwnPropertyDescriptor",
        NativeFn::ObjectGetOwnPropertyDescriptor,
        2,
    );
    define_method(
        rt,
        obj_ctor,
        "getOwnPropertyNames",
        NativeFn::ObjectGetOwnPropertyNames,
        1,
    );
    define_method(
        rt,
        obj_ctor,
        "getOwnPropertySymbols",
        NativeFn::ObjectGetOwnPropertySymbols,
        1,
    );
    define_method(
        rt,
        obj_ctor,
        "getPrototypeOf",
        NativeFn::ObjectGetPrototypeOf,
        1,
    );
    define_method(
        rt,
        obj_ctor,
        "setPrototypeOf",
        NativeFn::ObjectSetPrototypeOf,
        2,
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
    define_method(
        rt,
        obj_proto,
        "hasOwnProperty",
        NativeFn::ObjectProtoHasOwnProperty,
        1,
    );
    define_method(
        rt,
        obj_proto,
        "isPrototypeOf",
        NativeFn::ObjectProtoIsPrototypeOf,
        1,
    );
    define_method(
        rt,
        obj_proto,
        "propertyIsEnumerable",
        NativeFn::ObjectProtoPropertyIsEnumerable,
        1,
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
    define_method(
        rt,
        obj_proto,
        "__defineGetter__",
        NativeFn::ObjectProtoDefineGetter,
        2,
    );
    define_method(
        rt,
        obj_proto,
        "__defineSetter__",
        NativeFn::ObjectProtoDefineSetter,
        2,
    );
    define_method(
        rt,
        obj_proto,
        "__lookupGetter__",
        NativeFn::ObjectProtoLookupGetter,
        1,
    );
    define_method(
        rt,
        obj_proto,
        "__lookupSetter__",
        NativeFn::ObjectProtoLookupSetter,
        1,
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
        rt.heap.get_object_mut(ctor).proto = Some(err_ctor);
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
    let map_size_get = rt.alloc_native_fn("get size", NativeFn::MapProtoGetSize, 0, false);
    let sym_size = rt.interner.intern("size");
    rt.define_own_accessor_property(
        map_proto,
        sym_size,
        JsValue::from_object(map_size_get),
        JsValue::UNDEFINED,
        PropertyAttrs::accessor(false, true),
    );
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
    let set_size_get = rt.alloc_native_fn("get size", NativeFn::SetProtoGetSize, 0, false);
    rt.define_own_accessor_property(
        set_proto,
        sym_size,
        JsValue::from_object(set_size_get),
        JsValue::UNDEFINED,
        PropertyAttrs::accessor(false, true),
    );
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
    let saved_iter_acc = rt.shadow.sp();
    let _ = rt.shadow.push(JsValue::from_object(iter_ctor_get));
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
    rt.shadow.pop_to(saved_iter_acc);
    let iter_tag_get = rt.alloc_native_fn(
        "get [Symbol.toStringTag]",
        NativeFn::IteratorProtoToStringTagGet,
        0,
        false,
    );
    let _ = rt.shadow.push(JsValue::from_object(iter_tag_get));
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
    rt.shadow.pop_to(saved_iter_acc);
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
    rt.heap.get_object_mut(gen_fn_ctor).proto = Some(fn_ctor);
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
    rt.heap.get_object_mut(async_fn_ctor).proto = Some(fn_ctor);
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
    define_method(
        rt,
        async_from_sync_proto,
        "next",
        NativeFn::AsyncFromSyncIteratorProtoNext,
        1,
    );
    define_method(
        rt,
        async_from_sync_proto,
        "return",
        NativeFn::AsyncFromSyncIteratorProtoReturn,
        1,
    );
    define_method(
        rt,
        async_from_sync_proto,
        "throw",
        NativeFn::AsyncFromSyncIteratorProtoThrow,
        1,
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
    rt.heap.get_object_mut(async_gen_fn_ctor).proto = Some(fn_ctor);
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
    define_method(
        rt,
        async_gen_proto,
        "next",
        NativeFn::AsyncGeneratorProtoNext,
        1,
    );
    define_method(
        rt,
        async_gen_proto,
        "return",
        NativeFn::AsyncGeneratorProtoReturn,
        1,
    );
    define_method(
        rt,
        async_gen_proto,
        "throw",
        NativeFn::AsyncGeneratorProtoThrow,
        1,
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

/// Dispatches a built-in native function call.
pub fn call_native(
    rt: &mut Runtime,
    func: NativeFn,
    this_arg: JsValue,
    args: &[JsValue],
    is_construct: bool,
) -> JsResult<JsValue> {
    let arg = |i: usize| args.get(i).copied().unwrap_or(JsValue::UNDEFINED);
    match func {
        NativeFn::ParseInt => {
            let s = rt.to_string_rust(arg(0))?;
            let radix = rt.to_number(arg(1))?;
            Ok(JsValue::from_number(js_parse_int(&s, radix)))
        }
        NativeFn::ParseFloat => {
            let s = rt.to_string_rust(arg(0))?;
            Ok(JsValue::from_number(js_parse_float(&s)))
        }
        NativeFn::IsNaN => Ok(JsValue::from_bool(rt.to_number(arg(0))?.is_nan())),
        NativeFn::IsFinite => Ok(JsValue::from_bool(rt.to_number(arg(0))?.is_finite())),
        NativeFn::Eval => {
            let v = arg(0);
            let Some(s_ref) = v.as_string_ref() else {
                return Ok(v);
            };
            let src = rt.heap.get_string(s_ref).to_rust_string_lossy();
            if let Some(compiler) = rt.eval_compiler {
                compiler(rt, &src, false)
            } else {
                rt.throw_type_error("eval compiler not initialized");
                Err(JsThrow)
            }
        }
        NativeFn::FunctionCtor
        | NativeFn::GeneratorFunctionCtor
        | NativeFn::AsyncFunctionCtor
        | NativeFn::AsyncGeneratorFunctionCtor => {
            let mut params = Vec::new();
            let body = if args.is_empty() {
                String::new()
            } else {
                for a in &args[..args.len() - 1] {
                    params.push(rt.to_string_rust(*a)?);
                }
                rt.to_string_rust(*args.last().unwrap())?
            };
            let kw = match func {
                NativeFn::GeneratorFunctionCtor => "function*",
                NativeFn::AsyncFunctionCtor => "async function",
                NativeFn::AsyncGeneratorFunctionCtor => "async function*",
                _ => "function",
            };
            let params_src = params.join(", ");
            // Validate parameter list independently to reject injected `){...}` payloads.
            let param_check = format!("({kw}({params_src}\n) {{}})");
            if let Err(msg) = crate::parser::parse_program(&param_check, false) {
                let clean = msg.strip_prefix("SyntaxError: ").unwrap_or(&msg);
                rt.throw_syntax_error(clean);
                return Err(JsThrow);
            }
            let src = format!("({kw}({params_src}\n) {{\n{body}\n}})");
            if let Some(compiler) = rt.eval_compiler {
                let fn_val = compiler(rt, &src, false)?;
                if let Some(fn_ref) = fn_val.as_object_ref() {
                    let saved = root_value(rt, fn_val)?;
                    let anon = rt.alloc_string("anonymous".to_owned());
                    rt.define_own_data_property(
                        fn_ref,
                        SYM_NAME,
                        anon,
                        PropertyAttrs::new(false, false, true),
                    );
                    rt.shadow.pop_to(saved);
                }
                Ok(fn_val)
            } else {
                rt.throw_type_error("Function compiler not initialized");
                Err(JsThrow)
            }
        }
        NativeFn::ConsoleLog => {
            let mut parts = Vec::with_capacity(args.len());
            for &a in args {
                parts.push(rt.format_display(a));
            }
            host_log(&parts.join(" "));
            Ok(JsValue::UNDEFINED)
        }
        NativeFn::IpcSend => {
            let handle = to_int32(rt.to_number(arg(0))?);
            let msg = if args.len() > 1 {
                rt.to_string_rust(arg(1))?
            } else {
                String::new()
            };
            let rc = host_ipc_send(handle, msg.as_bytes());
            Ok(JsValue::from_number(f64::from(rc)))
        }
        NativeFn::IpcRecv => {
            let handle = to_int32(rt.to_number(arg(0))?);
            let mut buf = vec![0u8; 4096];
            let n = host_ipc_recv(handle, &mut buf);
            if n < 0 {
                return Ok(JsValue::NULL);
            }
            let s = String::from_utf8_lossy(&buf[..n as usize]).into_owned();
            Ok(rt.alloc_string(s))
        }
        NativeFn::SetTimeout | NativeFn::SetInterval => {
            let is_interval = func == NativeFn::SetInterval;
            let cb = arg(0);
            let delay_ms = if args.len() > 1 && !arg(1).is_undefined() {
                let n = rt.to_number(arg(1))?;
                if !n.is_finite() || n <= 0.0 {
                    0i64
                } else {
                    n.trunc().min(f64::from(i32::MAX)) as i64
                }
            } else {
                0i64
            };
            let cb_args: Vec<JsValue> = if args.len() > 2 {
                args[2..].to_vec()
            } else {
                Vec::new()
            };
            let id = rt.next_timer_id;
            rt.next_timer_id = rt.next_timer_id.wrapping_add(1).max(1);
            let now = crate::host::host_clock_now_ms();
            rt.timers.push(crate::runtime::TimerEntry {
                id,
                callback: cb,
                args: cb_args,
                due_ms: now.saturating_add(delay_ms),
                interval_ms: if is_interval { Some(delay_ms) } else { None },
                refed: true,
            });
            Ok(JsValue::from_i32(id as i32))
        }
        NativeFn::ClearTimeout | NativeFn::ClearInterval => {
            if !arg(0).is_undefined() {
                let id = to_int32(rt.to_number(arg(0))?);
                if id > 0 {
                    rt.timers.retain(|t| t.id != id as u32);
                }
            }
            Ok(JsValue::UNDEFINED)
        }
        NativeFn::QueueMicrotask => {
            let cb = arg(0);
            if !rt.is_callable(cb) {
                rt.throw_type_error("queueMicrotask callback must be a function");
                return Err(JsThrow);
            }
            rt.microtasks
                .push_back(crate::runtime::Microtask::Callback(cb));
            Ok(JsValue::UNDEFINED)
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

        // ---- Object ----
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
            let saved_sp = rt.shadow.sp();
            let obj_ref = rt.alloc_object_with_proto(proto);
            let obj_val = JsValue::from_object(obj_ref);
            if rt.shadow.push(obj_val).is_none() {
                rt.throw_range_error("Maximum call stack size exceeded");
                return Err(JsThrow);
            }
            let props = arg(1);
            if !props.is_undefined() {
                if let Some(props_ref) = props.as_object_ref() {
                    let keys = rt.own_enumerable_property_keys(props_ref)?;
                    for sym in keys {
                        let desc = match rt.get_property_sym(props, sym) {
                            Ok(d) => d,
                            Err(JsThrow) => {
                                rt.shadow.pop_to(saved_sp);
                                return Err(JsThrow);
                            }
                        };
                        let desc_sp = rt.shadow.sp();
                        if rt.shadow.push(desc).is_none() {
                            rt.shadow.pop_to(saved_sp);
                            rt.throw_range_error("Maximum call stack size exceeded");
                            return Err(JsThrow);
                        }
                        let def_res = rt.define_property_from_desc(obj_ref, sym, desc);
                        rt.shadow.pop_to(desc_sp);
                        if def_res.is_err() {
                            rt.shadow.pop_to(saved_sp);
                            return Err(JsThrow);
                        }
                    }
                } else {
                    rt.shadow.pop_to(saved_sp);
                    rt.throw_type_error("Properties argument must be an object");
                    return Err(JsThrow);
                }
            }
            rt.shadow.pop_to(saved_sp);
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
                let shape = rt.heap.get_object(obj_ref).shape;
                let props = rt.shapes.get(shape).props.clone();
                let mut cur_shape = shape;
                for p in props {
                    let frozen = if p.attrs.is_accessor() {
                        PropertyAttrs::accessor(p.attrs.enumerable(), false)
                    } else {
                        PropertyAttrs::new(false, p.attrs.enumerable(), false)
                    };
                    cur_shape = rt.shapes.transition_reconfigure(cur_shape, p.key, frozen);
                }
                let obj = rt.heap.get_object_mut(obj_ref);
                obj.shape = cur_shape;
                obj.extensible = false;
                obj.sealed_elements = true;
                obj.frozen_elements = true;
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
            let all_frozen =
                rt.shapes.get(obj.shape).props.iter().all(|p| {
                    !p.attrs.configurable() && (p.attrs.is_accessor() || !p.attrs.writable())
                });
            Ok(JsValue::from_bool(all_frozen))
        }
        NativeFn::ObjectSeal => {
            let v = arg(0);
            if let Some(obj_ref) = v.as_object_ref() {
                let shape = rt.heap.get_object(obj_ref).shape;
                let props = rt.shapes.get(shape).props.clone();
                let mut cur_shape = shape;
                for p in props {
                    let sealed = if p.attrs.is_accessor() {
                        PropertyAttrs::accessor(p.attrs.enumerable(), false)
                    } else {
                        PropertyAttrs::new(p.attrs.writable(), p.attrs.enumerable(), false)
                    };
                    cur_shape = rt.shapes.transition_reconfigure(cur_shape, p.key, sealed);
                }
                let obj = rt.heap.get_object_mut(obj_ref);
                obj.shape = cur_shape;
                obj.extensible = false;
                obj.sealed_elements = true;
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
                && elems.iter().any(|v| !v.is_empty())
            {
                return Ok(JsValue::FALSE);
            }
            let all_sealed = rt
                .shapes
                .get(obj.shape)
                .props
                .iter()
                .all(|p| !p.attrs.configurable());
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
                .and_then(|r| rt.heap.get_object(r).proto)
            else {
                return Ok(JsValue::FALSE);
            };
            for _ in 0..512 {
                if cur == target {
                    return Ok(JsValue::TRUE);
                }
                let Some(next) = rt.heap.get_object(cur).proto else {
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
                        && elems.get(idx).is_some_and(|v| !v.is_empty())
                    {
                        return Ok(JsValue::TRUE);
                    }
                }
                if let Some(prop) = rt.shapes.lookup(obj.shape, sym) {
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

        // ---- Function ----
        NativeFn::FunctionProtoCall => {
            let call_this = arg(0);
            let call_args = if args.len() > 1 { &args[1..] } else { &[] };
            rt.call_value(this_arg, call_this, call_args)
        }
        NativeFn::FunctionProtoApply => {
            let call_this = arg(0);
            let arg_arr = arg(1);
            let (saved_sp, _args_val, args_ref) = alloc_rooted_empty_array(rt)?;
            if !arg_arr.is_nullish() {
                if let Some(arr_ref) = arg_arr.as_object_ref() {
                    if let ObjectKind::Array(elems) = &rt.heap.get_object(arr_ref).kind {
                        let cloned: Vec<JsValue> = elems
                            .iter()
                            .map(|&v| if v.is_empty() { JsValue::UNDEFINED } else { v })
                            .collect();
                        if let ObjectKind::Array(dst) = &mut rt.heap.get_object_mut(args_ref).kind {
                            *dst = cloned;
                        }
                    } else {
                        let len_val = match rt.get_property_sym(arg_arr, crate::intern::SYM_LENGTH)
                        {
                            Ok(v) => v,
                            Err(JsThrow) => {
                                rt.shadow.pop_to(saved_sp);
                                return Err(JsThrow);
                            }
                        };
                        let len_f = match rt.to_number(len_val) {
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
                            let elem = match rt
                                .get_property_val(arg_arr, JsValue::from_number(i as f64))
                            {
                                Ok(v) => v,
                                Err(JsThrow) => {
                                    rt.shadow.pop_to(saved_sp);
                                    return Err(JsThrow);
                                }
                            };
                            push_array_elem(rt, args_ref, elem);
                        }
                    }
                } else {
                    rt.shadow.pop_to(saved_sp);
                    rt.throw_type_error("CreateListFromArrayLike called on non-object");
                    return Err(JsThrow);
                }
            }
            let call_args = extract_array_elems(rt, JsValue::from_object(args_ref));
            let res = rt.call_value(this_arg, call_this, &call_args);
            rt.shadow.pop_to(saved_sp);
            res
        }
        NativeFn::FunctionProtoBind => {
            let Some(target) = this_arg.as_object_ref() else {
                rt.throw_type_error("Function.prototype.bind called on non-function");
                return Err(JsThrow);
            };
            if !rt.heap.get_object(target).is_callable() {
                rt.throw_type_error("Function.prototype.bind called on non-function");
                return Err(JsThrow);
            }
            let bound_this = arg(0);
            let bound_args = if args.len() > 1 {
                args[1..].to_vec()
            } else {
                Vec::new()
            };
            let bound = rt.heap.alloc_object(JsObject::new_function(
                Some(rt.intrinsics.function_proto),
                JsFunction::Bound {
                    target,
                    bound_this,
                    bound_args,
                },
            ));
            Ok(JsValue::from_object(bound))
        }
        NativeFn::FunctionProtoToString => {
            Ok(rt.alloc_string("function () { [compiled] }".to_owned()))
        }

        NativeFn::FunctionProtoHasInstance => Ok(JsValue::from_bool(
            rt.ordinary_has_instance(this_arg, arg(0))?,
        )),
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
            if let Some(r) = is_plain_array(rt, obj) {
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
            if let Some(r) = is_plain_array(rt, obj) {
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
                        elems[a..b].to_vec()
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
                            let removed: Vec<JsValue> = elems
                                .splice(start..start + del_count, inserts.iter().copied())
                                .collect();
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
                                out_elems.extend_from_slice(&snapshot);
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
                    for (i, &item) in elems.iter().enumerate().take(end).skip(from) {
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
                            let item = elems[i];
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
                    for &v in &elems[from.min(end)..end] {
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
                let out_val = rt.alloc_array(vec![JsValue::EMPTY; len]);
                let out_ref = out_val.as_object_ref().unwrap();
                if rt.shadow.push(out_val).is_none() {
                    rt.throw_range_error("Maximum call stack size exceeded");
                    return Err(JsThrow);
                }
                let cb_this = arg(1);
                for i in 0..len {
                    if !array_like_has_index(rt, obj, i)? {
                        continue;
                    }
                    let item = array_like_get_index(rt, obj, i)?;
                    let v =
                        rt.call_value(cb, cb_this, &[item, JsValue::from_number(i as f64), obj])?;
                    array_set(rt, out_ref, i, v);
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
                for i in 0..len {
                    if !array_like_has_index(rt, obj, i)? {
                        continue;
                    }
                    let item = array_like_get_index(rt, obj, i)?;
                    let keep =
                        rt.call_value(cb, cb_this, &[item, JsValue::from_number(i as f64), obj])?;
                    if rt.to_boolean(keep) {
                        push_array_elem(rt, out_ref, item);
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

        // ---- String ----
        NativeFn::StringCtor => {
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
        NativeFn::StringFromCharCode => {
            let mut units = Vec::with_capacity(args.len());
            for &a in args {
                units.push((to_int32(rt.to_number(a)?) & 0xffff) as u16);
            }
            Ok(rt.alloc_string(crate::js_string::JsString::from_utf16(units)))
        }
        NativeFn::StringRaw => {
            let template = arg(0);
            if template.is_nullish() {
                rt.throw_type_error("Cannot convert undefined or null to object");
                return Err(JsThrow);
            }
            let saved = rt.shadow.sp();
            let res = (|| -> JsResult<JsValue> {
                if rt.shadow.push(template).is_none() {
                    rt.throw_range_error("Maximum call stack size exceeded");
                    return Err(JsThrow);
                }
                let sym_raw = rt.interner.intern("raw");
                let raw = rt.get_property_sym(template, sym_raw)?;
                if raw.is_nullish() {
                    rt.throw_type_error("Cannot convert undefined or null to object");
                    return Err(JsThrow);
                }
                if rt.shadow.push(raw).is_none() {
                    rt.throw_range_error("Maximum call stack size exceeded");
                    return Err(JsThrow);
                }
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
            })();
            rt.shadow.pop_to(saved);
            res
        }
        NativeFn::StringFromCodePoint => {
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
        NativeFn::StringProtoCharAt => {
            let s_val = coerce_to_string_val(rt, this_arg)?;
            let saved_sp = rt.shadow.sp();
            if rt.shadow.push(s_val).is_none() {
                rt.throw_range_error("Maximum call stack size exceeded");
                return Err(JsThrow);
            }
            let idx_res = rt.to_number(arg(0));
            let s_ref = s_val.as_string_ref().unwrap();
            let out = match idx_res {
                Ok(n) => {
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
                Err(JsThrow) => Err(JsThrow),
            };
            rt.shadow.pop_to(saved_sp);
            out
        }
        NativeFn::StringProtoCharCodeAt => {
            let s_val = coerce_to_string_val(rt, this_arg)?;
            let saved_sp = rt.shadow.sp();
            if rt.shadow.push(s_val).is_none() {
                rt.throw_range_error("Maximum call stack size exceeded");
                return Err(JsThrow);
            }
            let idx_res = rt.to_number(arg(0));
            let s_ref = s_val.as_string_ref().unwrap();
            let out = match idx_res {
                Ok(n) => {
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
                Err(JsThrow) => Err(JsThrow),
            };
            rt.shadow.pop_to(saved_sp);
            out
        }
        NativeFn::StringProtoConcat => {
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
        NativeFn::StringProtoCodePointAt => {
            if this_arg.is_nullish() {
                rt.throw_type_error("String.prototype.codePointAt called on null or undefined");
                return Err(JsThrow);
            }
            let s_val = coerce_to_string_val(rt, this_arg)?;
            let saved_sp = rt.shadow.sp();
            if rt.shadow.push(s_val).is_none() {
                rt.throw_range_error("Maximum call stack size exceeded");
                return Err(JsThrow);
            }
            let idx_res = rt.to_number(arg(0));
            let s_ref = s_val.as_string_ref().unwrap();
            let out = match idx_res {
                Ok(n) => {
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
                Err(JsThrow) => Err(JsThrow),
            };
            rt.shadow.pop_to(saved_sp);
            out
        }
        NativeFn::StringProtoSlice => {
            let s_val = coerce_to_string_val(rt, this_arg)?;
            let saved_sp = rt.shadow.sp();
            if rt.shadow.push(s_val).is_none() {
                rt.throw_range_error("Maximum call stack size exceeded");
                return Err(JsThrow);
            }
            let res = (|| {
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
                let b = normalize_idx(end, len);
                let slice_str = rt.heap.get_string(s_ref).slice_u16(a, b);
                Ok(rt.alloc_string(slice_str))
            })();
            rt.shadow.pop_to(saved_sp);
            res
        }
        NativeFn::StringProtoSubstring => {
            let s_val = coerce_to_string_val(rt, this_arg)?;
            let saved_sp = rt.shadow.sp();
            if rt.shadow.push(s_val).is_none() {
                rt.throw_range_error("Maximum call stack size exceeded");
                return Err(JsThrow);
            }
            let res = (|| {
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
            })();
            rt.shadow.pop_to(saved_sp);
            res
        }
        NativeFn::StringProtoIndexOf => {
            let s_val = coerce_to_string_val(rt, this_arg)?;
            let saved_sp = rt.shadow.sp();
            if rt.shadow.push(s_val).is_none() {
                rt.throw_range_error("Maximum call stack size exceeded");
                return Err(JsThrow);
            }
            let res = (|| {
                let pat_val = coerce_to_string_val(rt, arg(0))?;
                if rt.shadow.push(pat_val).is_none() {
                    rt.throw_range_error("Maximum call stack size exceeded");
                    return Err(JsThrow);
                }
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
            })();
            rt.shadow.pop_to(saved_sp);
            res
        }
        NativeFn::StringProtoLastIndexOf => {
            let s_val = coerce_to_string_val(rt, this_arg)?;
            let saved_sp = rt.shadow.sp();
            if rt.shadow.push(s_val).is_none() {
                rt.throw_range_error("Maximum call stack size exceeded");
                return Err(JsThrow);
            }
            let res = (|| {
                let pat_val = coerce_to_string_val(rt, arg(0))?;
                if rt.shadow.push(pat_val).is_none() {
                    rt.throw_range_error("Maximum call stack size exceeded");
                    return Err(JsThrow);
                }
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
            })();
            rt.shadow.pop_to(saved_sp);
            res
        }
        NativeFn::StringProtoIncludes => {
            let s_val = coerce_to_string_val(rt, this_arg)?;
            let saved_sp = rt.shadow.sp();
            if rt.shadow.push(s_val).is_none() {
                rt.throw_range_error("Maximum call stack size exceeded");
                return Err(JsThrow);
            }
            let res = (|| {
                let pat_val = coerce_to_string_val(rt, arg(0))?;
                if rt.shadow.push(pat_val).is_none() {
                    rt.throw_range_error("Maximum call stack size exceeded");
                    return Err(JsThrow);
                }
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
            })();
            rt.shadow.pop_to(saved_sp);
            res
        }
        NativeFn::StringProtoStartsWith => {
            let s_val = coerce_to_string_val(rt, this_arg)?;
            let saved_sp = rt.shadow.sp();
            if rt.shadow.push(s_val).is_none() {
                rt.throw_range_error("Maximum call stack size exceeded");
                return Err(JsThrow);
            }
            let res = (|| {
                let pat_val = coerce_to_string_val(rt, arg(0))?;
                if rt.shadow.push(pat_val).is_none() {
                    rt.throw_range_error("Maximum call stack size exceeded");
                    return Err(JsThrow);
                }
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
            })();
            rt.shadow.pop_to(saved_sp);
            res
        }
        NativeFn::StringProtoEndsWith => {
            let s_val = coerce_to_string_val(rt, this_arg)?;
            let saved_sp = rt.shadow.sp();
            if rt.shadow.push(s_val).is_none() {
                rt.throw_range_error("Maximum call stack size exceeded");
                return Err(JsThrow);
            }
            let res = (|| {
                let pat_val = coerce_to_string_val(rt, arg(0))?;
                if rt.shadow.push(pat_val).is_none() {
                    rt.throw_range_error("Maximum call stack size exceeded");
                    return Err(JsThrow);
                }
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
            })();
            rt.shadow.pop_to(saved_sp);
            res
        }
        NativeFn::StringProtoMatch => {
            crate::regexp_builtins::string_proto_match(rt, this_arg, arg(0))
        }
        NativeFn::StringProtoMatchAll => {
            crate::regexp_builtins::string_proto_match_all(rt, this_arg, arg(0))
        }
        NativeFn::StringProtoSearch => {
            crate::regexp_builtins::string_proto_search(rt, this_arg, arg(0))
        }
        NativeFn::StringProtoSplit => {
            crate::regexp_builtins::string_proto_split(rt, this_arg, arg(0), arg(1))
        }
        NativeFn::StringProtoTrim => {
            let s = rt.to_string_rust(this_arg)?;
            Ok(rt.alloc_string(s.trim().to_owned()))
        }
        NativeFn::StringProtoTrimStart => {
            let s = rt.to_string_rust(this_arg)?;
            Ok(rt.alloc_string(s.trim_start().to_owned()))
        }
        NativeFn::StringProtoTrimEnd => {
            let s = rt.to_string_rust(this_arg)?;
            Ok(rt.alloc_string(s.trim_end().to_owned()))
        }
        NativeFn::StringProtoToUpperCase => {
            let s = rt.to_string_rust(this_arg)?;
            Ok(rt.alloc_string(s.to_uppercase()))
        }
        NativeFn::StringProtoToLowerCase => {
            let s = rt.to_string_rust(this_arg)?;
            Ok(rt.alloc_string(s.to_lowercase()))
        }
        NativeFn::StringProtoRepeat => {
            let s = rt.to_string_rust(this_arg)?;
            let n = to_integer_or_infinity(rt.to_number(arg(0))?);
            if n < 0.0 || !n.is_finite() || n > 1_000_000.0 {
                rt.throw_range_error("Invalid count value for String.prototype.repeat");
                return Err(JsThrow);
            }
            Ok(rt.alloc_string(s.repeat(n as usize)))
        }
        NativeFn::StringProtoReplace => {
            crate::regexp_builtins::string_proto_replace(rt, this_arg, arg(0), arg(1))
        }
        NativeFn::StringProtoReplaceAll => {
            crate::regexp_builtins::string_proto_replace_all(rt, this_arg, arg(0), arg(1))
        }
        NativeFn::StringProtoPadStart => {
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
        NativeFn::StringProtoPadEnd => {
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
        NativeFn::StringProtoToString => {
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
        NativeFn::StringProtoIterator => {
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

        // ---- Number ----
        NativeFn::NumberCtor => {
            let n = if args.is_empty() {
                0.0
            } else {
                let prim = rt.to_primitive_hint(arg(0), crate::runtime::ToPrimitiveHint::Number)?;
                if let Some(br) = prim.as_bigint_ref() {
                    rt.heap.get_bigint(br).to_f64()
                } else {
                    rt.to_number(prim)?
                }
            };
            let nv = JsValue::from_number(n);
            if is_construct {
                let mut obj = JsObject::new_ordinary(Some(rt.intrinsics.number_proto));
                obj.kind = ObjectKind::BoxedPrimitive(nv);
                Ok(JsValue::from_object(rt.heap.alloc_object(obj)))
            } else {
                Ok(nv)
            }
        }
        NativeFn::NumberIsNaN => Ok(JsValue::from_bool(
            arg(0).as_number().is_some_and(f64::is_nan),
        )),
        NativeFn::NumberIsFinite => Ok(JsValue::from_bool(
            arg(0).as_number().is_some_and(f64::is_finite),
        )),
        NativeFn::NumberIsInteger => Ok(JsValue::from_bool(
            arg(0)
                .as_number()
                .is_some_and(|n| n.is_finite() && n.fract() == 0.0),
        )),
        NativeFn::NumberIsSafeInteger => {
            Ok(JsValue::from_bool(arg(0).as_number().is_some_and(|n| {
                n.is_finite() && n.fract() == 0.0 && n.abs() <= 9_007_199_254_740_991.0
            })))
        }
        NativeFn::NumberProtoToFixed => {
            let n = unbox_number(rt, this_arg)?;
            let digits = if arg(0).is_undefined() {
                0usize
            } else {
                let d = to_integer_or_infinity(rt.to_number(arg(0))?);
                if !(0.0..=100.0).contains(&d) {
                    rt.throw_range_error("toFixed() digits argument must be between 0 and 100");
                    return Err(JsThrow);
                }
                d as usize
            };
            if !n.is_finite() {
                return Ok(rt.alloc_string(format_number(n)));
            }
            Ok(rt.alloc_string(format!("{n:.digits$}")))
        }
        NativeFn::NumberProtoToString => {
            let n = unbox_number(rt, this_arg)?;
            let radix = if arg(0).is_undefined() {
                10
            } else {
                let r = to_integer_or_infinity(rt.to_number(arg(0))?) as i32;
                if !(2..=36).contains(&r) {
                    rt.throw_range_error("toString() radix must be between 2 and 36");
                    return Err(JsThrow);
                }
                r as u32
            };
            if radix == 10 || !n.is_finite() || n.fract() != 0.0 {
                return Ok(rt.alloc_string(format_number(n)));
            }
            Ok(rt.alloc_string(format_int_radix(n as i64, radix)))
        }
        NativeFn::NumberProtoValueOf => Ok(JsValue::from_number(unbox_number(rt, this_arg)?)),

        // ---- Boolean ----
        NativeFn::BooleanCtor => {
            let b = JsValue::from_bool(rt.to_boolean(arg(0)));
            if is_construct {
                let mut obj = JsObject::new_ordinary(Some(rt.intrinsics.boolean_proto));
                obj.kind = ObjectKind::BoxedPrimitive(b);
                Ok(JsValue::from_object(rt.heap.alloc_object(obj)))
            } else {
                Ok(b)
            }
        }
        NativeFn::BooleanProtoToString => {
            let b = unbox_bool(rt, this_arg)?;
            Ok(rt.alloc_string(if b { "true" } else { "false" }.to_owned()))
        }
        NativeFn::BooleanProtoValueOf => Ok(JsValue::from_bool(unbox_bool(rt, this_arg)?)),

        // ---- Math ----
        NativeFn::MathFloor => Ok(JsValue::from_number(rt.to_number(arg(0))?.floor())),
        NativeFn::MathCeil => Ok(JsValue::from_number(rt.to_number(arg(0))?.ceil())),
        NativeFn::MathRound => {
            let n = rt.to_number(arg(0))?;
            let r = if !n.is_finite() || n == 0.0 {
                n
            } else if (-0.5..0.0).contains(&n) {
                -0.0
            } else {
                (n + 0.5).floor()
            };
            Ok(JsValue::from_number(r))
        }
        NativeFn::MathTrunc => Ok(JsValue::from_number(rt.to_number(arg(0))?.trunc())),
        NativeFn::MathAbs => Ok(JsValue::from_number(rt.to_number(arg(0))?.abs())),
        NativeFn::MathSqrt => Ok(JsValue::from_number(rt.to_number(arg(0))?.sqrt())),
        NativeFn::MathPow => rt.op_pow(arg(0), arg(1)),
        NativeFn::MathMin => {
            let mut acc = f64::INFINITY;
            for &a in args {
                let n = rt.to_number(a)?;
                if n.is_nan() {
                    return Ok(JsValue::from_number(f64::NAN));
                }
                if n < acc || (n == 0.0 && acc == 0.0 && n.is_sign_negative()) {
                    acc = n;
                }
            }
            Ok(JsValue::from_number(acc))
        }
        NativeFn::MathMax => {
            let mut acc = f64::NEG_INFINITY;
            for &a in args {
                let n = rt.to_number(a)?;
                if n.is_nan() {
                    return Ok(JsValue::from_number(f64::NAN));
                }
                if n > acc || (n == 0.0 && acc == 0.0 && n.is_sign_positive()) {
                    acc = n;
                }
            }
            Ok(JsValue::from_number(acc))
        }
        NativeFn::MathSign => {
            let n = rt.to_number(arg(0))?;
            let res = if n.is_nan() || n == 0.0 {
                n
            } else if n > 0.0 {
                1.0
            } else {
                -1.0
            };
            Ok(JsValue::from_number(res))
        }
        NativeFn::MathClz32 => {
            let u = crate::value::to_uint32(rt.to_number(arg(0))?);
            Ok(JsValue::from_number(f64::from(u.leading_zeros())))
        }
        NativeFn::MathImul => {
            let a = to_int32(rt.to_number(arg(0))?);
            let b = to_int32(rt.to_number(arg(1))?);
            Ok(JsValue::from_i32(a.wrapping_mul(b)))
        }
        NativeFn::MathFround => Ok(JsValue::from_number(
            f64::from(rt.to_number(arg(0))? as f32),
        )),
        NativeFn::MathF16round => Ok(JsValue::from_number(crate::typed_array::f16_round(
            rt.to_number(arg(0))?,
        ))),
        NativeFn::MathSin => Ok(JsValue::from_number(rt.to_number(arg(0))?.sin())),
        NativeFn::MathCos => Ok(JsValue::from_number(rt.to_number(arg(0))?.cos())),
        NativeFn::MathTan => Ok(JsValue::from_number(rt.to_number(arg(0))?.tan())),
        NativeFn::MathLog => Ok(JsValue::from_number(rt.to_number(arg(0))?.ln())),
        NativeFn::MathExp => Ok(JsValue::from_number(rt.to_number(arg(0))?.exp())),

        // ---- JSON ----
        NativeFn::JsonStringify => match json::stringify(rt, arg(0))? {
            Some(s) => Ok(rt.alloc_string(s)),
            None => Ok(JsValue::UNDEFINED),
        },
        NativeFn::JsonParse => {
            let s = rt.to_string_rust(arg(0))?;
            json::parse(rt, &s)
        }

        // ---- Errors ----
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
        NativeFn::UriErrorCtor => crate::es_modern::make_error_instance(
            rt,
            rt.intrinsics.uri_error_proto,
            "URIError",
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

        // ---- Map & Set ----
        NativeFn::MapCtor => {
            if !is_construct {
                rt.throw_type_error("Constructor Map requires 'new'");
                return Err(JsThrow);
            }
            let saved_sp = rt.shadow.sp();
            let mut obj = JsObject::new_ordinary(Some(rt.intrinsics.map_proto));
            obj.kind = ObjectKind::Map(MapData::default());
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
            obj.kind = ObjectKind::Set(SetData::default());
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
        NativeFn::ArrayIterProtoNext => array_iterator_next(rt, this_arg),
        NativeFn::StringIterProtoNext => string_iterator_next(rt, this_arg),
        NativeFn::MapIterProtoNext => map_iterator_next(rt, this_arg),
        NativeFn::SetIterProtoNext => set_iterator_next(rt, this_arg),
        NativeFn::GeneratorProtoNext => rt.resume_generator(this_arg, GenResumeKind::Next, arg(0)),
        NativeFn::GeneratorProtoReturn => {
            rt.resume_generator(this_arg, GenResumeKind::Return, arg(0))
        }
        NativeFn::GeneratorProtoThrow => {
            rt.resume_generator(this_arg, GenResumeKind::Throw, arg(0))
        }
        NativeFn::AsyncIteratorProtoAsyncIterator => Ok(this_arg),
        NativeFn::AsyncGeneratorProtoNext => {
            rt.async_generator_enqueue(this_arg, GenResumeKind::Next, arg(0))
        }
        NativeFn::AsyncGeneratorProtoReturn => {
            rt.async_generator_enqueue(this_arg, GenResumeKind::Return, arg(0))
        }
        NativeFn::AsyncGeneratorProtoThrow => {
            rt.async_generator_enqueue(this_arg, GenResumeKind::Throw, arg(0))
        }
        NativeFn::AsyncFromSyncIteratorProtoNext => {
            rt.async_from_sync_iterator_method(this_arg, GenResumeKind::Next, args)
        }
        NativeFn::AsyncFromSyncIteratorProtoReturn => {
            rt.async_from_sync_iterator_method(this_arg, GenResumeKind::Return, args)
        }
        NativeFn::AsyncFromSyncIteratorProtoThrow => {
            rt.async_from_sync_iterator_method(this_arg, GenResumeKind::Throw, args)
        }
        NativeFn::WeakMapCtor => {
            if !is_construct {
                rt.throw_type_error("Constructor WeakMap requires 'new'");
                return Err(JsThrow);
            }
            let mut obj = JsObject::new_ordinary(Some(rt.intrinsics.weak_map_proto));
            obj.kind = ObjectKind::WeakMap(std::collections::HashMap::new());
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
            obj.kind = ObjectKind::WeakSet(std::collections::HashSet::new());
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
            obj.kind = ObjectKind::FinalizationRegistry(FinalizationRegistryData {
                cleanup_callback: cb,
                cells: Vec::new(),
            });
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
        NativeFn::BigIntCtor => {
            if is_construct {
                rt.throw_type_error("BigInt is not a constructor");
                return Err(JsThrow);
            }
            let prim = rt.to_primitive_hint(arg(0), crate::runtime::ToPrimitiveHint::Number)?;
            if let Some(n) = prim.as_number() {
                if let Some(bi) = crate::bigint::JsBigInt::from_f64_exact(n) {
                    return Ok(rt.alloc_bigint(bi));
                }
                rt.throw_range_error(&format!(
                    "The number {n} cannot be converted to a BigInt because it is not an integer"
                ));
                return Err(JsThrow);
            }
            let bi = rt.to_bigint(prim)?;
            Ok(rt.alloc_bigint(bi))
        }
        NativeFn::BigIntAsIntN => {
            let bits_f = to_integer_or_infinity(rt.to_number(arg(0))?);
            if bits_f < 0.0 || bits_f > 9_007_199_254_740_991.0 {
                rt.throw_range_error("Invalid index for BigInt.asIntN");
                return Err(JsThrow);
            }
            let bi = rt.to_bigint(arg(1))?;
            match bi.as_int_n(bits_f as u64) {
                Ok(v) => Ok(rt.alloc_bigint(v)),
                Err(msg) => {
                    rt.throw_range_error(msg);
                    Err(JsThrow)
                }
            }
        }
        NativeFn::BigIntAsUintN => {
            let bits_f = to_integer_or_infinity(rt.to_number(arg(0))?);
            if bits_f < 0.0 || bits_f > 9_007_199_254_740_991.0 {
                rt.throw_range_error("Invalid index for BigInt.asUintN");
                return Err(JsThrow);
            }
            let bi = rt.to_bigint(arg(1))?;
            match bi.as_uint_n(bits_f as u64) {
                Ok(v) => Ok(rt.alloc_bigint(v)),
                Err(msg) => {
                    rt.throw_range_error(msg);
                    Err(JsThrow)
                }
            }
        }
        NativeFn::BigIntProtoToString => {
            let bi_ref = if let Some(br) = this_arg.as_bigint_ref() {
                br
            } else if let Some(r) = this_arg.as_object_ref()
                && let ObjectKind::BoxedPrimitive(v) = rt.heap.get_object(r).kind
                && let Some(br) = v.as_bigint_ref()
            {
                br
            } else {
                rt.throw_type_error("BigInt.prototype.toString requires a BigInt");
                return Err(JsThrow);
            };
            let radix = if arg(0).is_undefined() {
                10u32
            } else {
                let r = to_integer_or_infinity(rt.to_number(arg(0))?);
                if !(2.0..=36.0).contains(&r) {
                    rt.throw_range_error("toString() radix argument must be between 2 and 36");
                    return Err(JsThrow);
                }
                r as u32
            };
            let s = rt.heap.get_bigint(bi_ref).to_radix_string(radix);
            Ok(rt.alloc_string(s))
        }
        NativeFn::BigIntProtoValueOf => {
            if let Some(br) = this_arg.as_bigint_ref() {
                return Ok(JsValue::from_bigint(br));
            }
            if let Some(r) = this_arg.as_object_ref()
                && let ObjectKind::BoxedPrimitive(v) = rt.heap.get_object(r).kind
                && v.is_bigint()
            {
                return Ok(v);
            }
            rt.throw_type_error("BigInt.prototype.valueOf requires a BigInt");
            Err(JsThrow)
        }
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
        NativeFn::Test262EvalScript => {
            let src = rt.to_string_rust(arg(0))?;
            let Some(hook) = rt.eval_compiler else {
                rt.throw_type_error("$262.evalScript unavailable");
                return Err(JsThrow);
            };
            hook(rt, &src, false)
        }
        NativeFn::Test262DetachArrayBuffer => {
            let ab_val = arg(0);
            let Some(r) = ab_val.as_object_ref() else {
                rt.throw_type_error("$262.detachArrayBuffer requires an ArrayBuffer");
                return Err(JsThrow);
            };
            if let ObjectKind::ArrayBuffer(ab) = &mut rt.heap.get_object_mut(r).kind {
                if ab.wasm_memory.is_some() {
                    rt.throw_type_error("Cannot detach a WebAssembly.Memory ArrayBuffer");
                    return Err(JsThrow);
                }
                ab.detached = true;
                ab.data = Vec::new();
                Ok(JsValue::UNDEFINED)
            } else {
                rt.throw_type_error("$262.detachArrayBuffer requires a non-shared ArrayBuffer");
                Err(JsThrow)
            }
        }
        NativeFn::Test262Gc => {
            rt.gc_collect();
            Ok(JsValue::UNDEFINED)
        }
        NativeFn::EncodeURI => uri_encode(rt, arg(0), true),
        NativeFn::EncodeURIComponent => uri_encode(rt, arg(0), false),
        NativeFn::DecodeURI => uri_decode(rt, arg(0), true),
        NativeFn::DecodeURIComponent => uri_decode(rt, arg(0), false),
        NativeFn::ThrowTypeError => {
            rt.throw_type_error("'caller', 'callee', and 'arguments' properties may not be accessed on strict mode functions or the arguments objects for calls to them");
            Err(JsThrow)
        }
        NativeFn::FunctionProtoNoop => Ok(JsValue::UNDEFINED),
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
        NativeFn::StringProtoAt => {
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
        NativeFn::StringProtoIsWellFormed => {
            if this_arg.is_nullish() {
                rt.throw_type_error("String.prototype.isWellFormed called on null or undefined");
                return Err(JsThrow);
            }
            let s = rt.to_js_string(this_arg)?;
            let units = s.to_utf16_vec();
            Ok(JsValue::from_bool(is_utf16_well_formed(&units)))
        }
        NativeFn::StringProtoToWellFormed => {
            if this_arg.is_nullish() {
                rt.throw_type_error("String.prototype.toWellFormed called on null or undefined");
                return Err(JsThrow);
            }
            let s = rt.to_js_string(this_arg)?;
            let units = s.to_utf16_vec();
            let fixed = to_utf16_well_formed(&units);
            Ok(rt.alloc_string(crate::js_string::JsString::from_utf16(fixed)))
        }
        NativeFn::StringProtoLocaleCompare => {
            if this_arg.is_nullish() {
                rt.throw_type_error("String.prototype.localeCompare called on null or undefined");
                return Err(JsThrow);
            }
            let a = rt.to_js_string(this_arg)?.to_utf16_vec();
            let b = rt.to_js_string(arg(0))?.to_utf16_vec();
            let ord = match a.cmp(&b) {
                std::cmp::Ordering::Less => -1.0,
                std::cmp::Ordering::Equal => 0.0,
                std::cmp::Ordering::Greater => 1.0,
            };
            Ok(JsValue::from_number(ord))
        }
        NativeFn::NumberProtoToExponential => {
            let n = unbox_number(rt, this_arg)?;
            let f_arg = arg(0);
            let f = if f_arg.is_undefined() {
                None
            } else {
                let v = to_integer_or_infinity(rt.to_number(f_arg)?);
                if !n.is_finite() {
                    return Ok(rt.alloc_string(crate::value::format_number(n)));
                }
                if !(0.0..=100.0).contains(&v) {
                    rt.throw_range_error("toExponential() argument must be between 0 and 100");
                    return Err(JsThrow);
                }
                Some(v as usize)
            };
            if !n.is_finite() {
                return Ok(rt.alloc_string(crate::value::format_number(n)));
            }
            Ok(rt.alloc_string(format_js_exponential(n, f)))
        }
        NativeFn::NumberProtoToPrecision => {
            let n = unbox_number(rt, this_arg)?;
            let p_arg = arg(0);
            if p_arg.is_undefined() {
                return Ok(rt.alloc_string(crate::value::format_number(n)));
            }
            let p = to_integer_or_infinity(rt.to_number(p_arg)?);
            if !n.is_finite() {
                return Ok(rt.alloc_string(crate::value::format_number(n)));
            }
            if !(1.0..=100.0).contains(&p) {
                rt.throw_range_error("toPrecision() argument must be between 1 and 100");
                return Err(JsThrow);
            }
            Ok(rt.alloc_string(format_js_precision(n, p as usize)))
        }
        NativeFn::NumberProtoToLocaleString => {
            let n = unbox_number(rt, this_arg)?;
            Ok(rt.alloc_string(crate::value::format_number(n)))
        }
        NativeFn::MathAcos => Ok(JsValue::from_number(rt.to_number(arg(0))?.acos())),
        NativeFn::MathAcosh => Ok(JsValue::from_number(rt.to_number(arg(0))?.acosh())),
        NativeFn::MathAsin => Ok(JsValue::from_number(rt.to_number(arg(0))?.asin())),
        NativeFn::MathAsinh => Ok(JsValue::from_number(rt.to_number(arg(0))?.asinh())),
        NativeFn::MathAtan => Ok(JsValue::from_number(rt.to_number(arg(0))?.atan())),
        NativeFn::MathAtan2 => {
            let y = rt.to_number(arg(0))?;
            let x = rt.to_number(arg(1))?;
            Ok(JsValue::from_number(y.atan2(x)))
        }
        NativeFn::MathAtanh => Ok(JsValue::from_number(rt.to_number(arg(0))?.atanh())),
        NativeFn::MathCbrt => Ok(JsValue::from_number(rt.to_number(arg(0))?.cbrt())),
        NativeFn::MathCosh => Ok(JsValue::from_number(rt.to_number(arg(0))?.cosh())),
        NativeFn::MathExpm1 => Ok(JsValue::from_number(rt.to_number(arg(0))?.exp_m1())),
        NativeFn::MathHypot => {
            let mut vals = Vec::with_capacity(args.len());
            for &a in args {
                vals.push(rt.to_number(a)?);
            }
            let mut max_abs = 0.0_f64;
            let mut has_nan = false;
            for &v in &vals {
                if v.is_infinite() {
                    return Ok(JsValue::from_number(f64::INFINITY));
                }
                if v.is_nan() {
                    has_nan = true;
                } else {
                    let a = v.abs();
                    if a > max_abs {
                        max_abs = a;
                    }
                }
            }
            if has_nan {
                return Ok(JsValue::from_number(f64::NAN));
            }
            if max_abs == 0.0 {
                return Ok(JsValue::from_number(0.0));
            }
            let mut sum = 0.0_f64;
            for v in vals {
                let s = v / max_abs;
                sum += s * s;
            }
            Ok(JsValue::from_number(max_abs * sum.sqrt()))
        }
        NativeFn::MathLog1p => Ok(JsValue::from_number(rt.to_number(arg(0))?.ln_1p())),
        NativeFn::MathLog10 => Ok(JsValue::from_number(rt.to_number(arg(0))?.log10())),
        NativeFn::MathLog2 => Ok(JsValue::from_number(rt.to_number(arg(0))?.log2())),
        NativeFn::MathRandom => {
            // SplitMix64 -> 53-bit uniform IEEE-754 double in [0, 1).
            rt.rng_state = rt.rng_state.wrapping_add(0x9e37_79b9_7f4a_7c15);
            let mut z = rt.rng_state;
            z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
            z ^= z >> 31;
            let unit = ((z >> 11) as f64) * (1.0 / ((1u64 << 53) as f64));
            Ok(JsValue::from_number(unit))
        }
        NativeFn::MathSinh => Ok(JsValue::from_number(rt.to_number(arg(0))?.sinh())),
        NativeFn::MathTanh => Ok(JsValue::from_number(rt.to_number(arg(0))?.tanh())),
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
        NativeFn::PromiseCtor => {
            if !is_construct {
                rt.throw_type_error("Promise constructor cannot be invoked without 'new'");
                return Err(JsThrow);
            }
            let executor = arg(0);
            if !rt.is_callable(executor) {
                rt.throw_type_error("Promise resolver is not a function");
                return Err(JsThrow);
            }
            let saved_sp = rt.shadow.sp();
            if rt.shadow.push(executor).is_none() {
                rt.throw_range_error("Maximum call stack size exceeded");
                return Err(JsThrow);
            }
            let p_ref = rt.alloc_promise(rt.intrinsics.promise_proto);
            let p_val = JsValue::from_object(p_ref);
            let (resolve_fn, reject_fn) = rt.create_resolving_functions(p_ref);
            if rt.shadow.push(p_val).is_none()
                || rt.shadow.push(resolve_fn).is_none()
                || rt.shadow.push(reject_fn).is_none()
            {
                rt.shadow.pop_to(saved_sp);
                rt.throw_range_error("Maximum call stack size exceeded");
                return Err(JsThrow);
            }
            if rt
                .call_value(executor, JsValue::UNDEFINED, &[resolve_fn, reject_fn])
                .is_err()
            {
                if rt.is_exiting() {
                    rt.shadow.pop_to(saved_sp);
                    return Err(JsThrow);
                }
                let exc = rt.pending_exception;
                rt.pending_exception = JsValue::UNDEFINED;
                if rt
                    .call_value(reject_fn, JsValue::UNDEFINED, &[exc])
                    .is_err()
                {
                    rt.shadow.pop_to(saved_sp);
                    return Err(JsThrow);
                }
            }
            rt.shadow.pop_to(saved_sp);
            Ok(p_val)
        }
        NativeFn::PromiseResolve => rt.promise_resolve_ctor(this_arg, arg(0)),
        NativeFn::PromiseReject => {
            let (promise, _resolve, reject) = rt.new_promise_capability(this_arg)?;
            let saved_sp = rt.shadow.sp();
            if rt.shadow.push(promise).is_none() || rt.shadow.push(reject).is_none() {
                rt.shadow.pop_to(saved_sp);
                rt.throw_range_error("Maximum call stack size exceeded");
                return Err(JsThrow);
            }
            let res = rt.call_value(reject, JsValue::UNDEFINED, &[arg(0)]);
            rt.shadow.pop_to(saved_sp);
            res?;
            Ok(promise)
        }
        NativeFn::PromiseSpecies => Ok(this_arg),
        NativeFn::PromiseAll => promise_all(rt, this_arg, arg(0)),
        NativeFn::PromiseAllSettled => crate::es_modern::promise_combinator(
            rt,
            this_arg,
            arg(0),
            crate::es_modern::CombinatorKind::AllSettled,
        ),
        NativeFn::PromiseAny => crate::es_modern::promise_combinator(
            rt,
            this_arg,
            arg(0),
            crate::es_modern::CombinatorKind::Any,
        ),
        NativeFn::PromiseRace => promise_race(rt, this_arg, arg(0)),
        NativeFn::PromiseWithResolvers => crate::es_modern::promise_with_resolvers(rt, this_arg),
        NativeFn::PromiseTry => crate::es_modern::promise_try(rt, this_arg, args),
        NativeFn::PromiseProtoThen => {
            let Some(p_ref) = this_arg.as_object_ref() else {
                rt.throw_type_error("Promise.prototype.then requires a Promise");
                return Err(JsThrow);
            };
            if !matches!(rt.heap.get_object(p_ref).kind, ObjectKind::Promise(_)) {
                rt.throw_type_error("Promise.prototype.then requires a Promise");
                return Err(JsThrow);
            }
            let species = rt.species_constructor(this_arg, rt.intrinsics.promise_ctor)?;
            let (child_val, resolve, reject) = rt.new_promise_capability(species)?;
            rt.perform_promise_then(p_ref, arg(0), arg(1), resolve, reject);
            Ok(child_val)
        }
        NativeFn::PromiseProtoCatch => {
            let then_fn = rt.get_property_sym(this_arg, SYM_THEN)?;
            rt.call_value(then_fn, this_arg, &[JsValue::UNDEFINED, arg(0)])
        }
        NativeFn::PromiseProtoFinally => {
            if !this_arg.is_object() {
                rt.throw_type_error("Promise.prototype.finally called on non-object");
                return Err(JsThrow);
            }
            let ctor = rt.species_constructor(this_arg, rt.intrinsics.promise_ctor)?;
            let on_finally = arg(0);
            let saved_sp = rt.shadow.sp();
            if rt.shadow.push(ctor).is_none() {
                rt.throw_range_error("Maximum call stack size exceeded");
                return Err(JsThrow);
            }
            let (then_fin, catch_fin) = if !rt.is_callable(on_finally) {
                (on_finally, on_finally)
            } else {
                let tf =
                    JsValue::from_object(rt.alloc_promise_finally_thunk(on_finally, ctor, false));
                if rt.shadow.push(tf).is_none() {
                    rt.shadow.pop_to(saved_sp);
                    rt.throw_range_error("Maximum call stack size exceeded");
                    return Err(JsThrow);
                }
                let cf =
                    JsValue::from_object(rt.alloc_promise_finally_thunk(on_finally, ctor, true));
                if rt.shadow.push(cf).is_none() {
                    rt.shadow.pop_to(saved_sp);
                    rt.throw_range_error("Maximum call stack size exceeded");
                    return Err(JsThrow);
                }
                (tf, cf)
            };
            let then_fn = match rt.get_property_sym(this_arg, SYM_THEN) {
                Ok(f) => f,
                Err(JsThrow) => {
                    rt.shadow.pop_to(saved_sp);
                    return Err(JsThrow);
                }
            };
            let res = rt.call_value(then_fn, this_arg, &[then_fin, catch_fin]);
            rt.shadow.pop_to(saved_sp);
            res
        }
        NativeFn::SymbolCtor => {
            if is_construct {
                rt.throw_type_error("Symbol is not a constructor");
                return Err(JsThrow);
            }
            let desc = if arg(0).is_undefined() {
                None
            } else {
                Some(rt.to_string_rust(arg(0))?)
            };
            let id = rt.alloc_symbol(desc)?;
            Ok(JsValue::from_symbol(id))
        }
        NativeFn::SymbolFor => {
            let key = rt.to_string_rust(arg(0))?;
            if let Some(&id) = rt.symbol_registry.get(&key) {
                return Ok(JsValue::from_symbol(id));
            }
            let id = rt.alloc_symbol(Some(key.clone()))?;
            rt.symbol_registry.insert(key.clone(), id);
            rt.symbol_registry_rev.insert(id, key);
            Ok(JsValue::from_symbol(id))
        }
        NativeFn::SymbolKeyFor => {
            let Some(sym_id) = arg(0).as_symbol_id() else {
                rt.throw_type_error("Symbol.keyFor requires a Symbol argument");
                return Err(JsThrow);
            };
            if let Some(key) = rt.symbol_registry_rev.get(&sym_id).cloned() {
                Ok(rt.alloc_string(key))
            } else {
                Ok(JsValue::UNDEFINED)
            }
        }
        NativeFn::SymbolProtoToString => {
            let id = unbox_symbol(rt, this_arg)?;
            let s = rt.symbol_descriptive_string(id);
            Ok(rt.alloc_string(s))
        }
        NativeFn::SymbolProtoValueOf | NativeFn::SymbolProtoToPrimitive => {
            let id = unbox_symbol(rt, this_arg)?;
            Ok(JsValue::from_symbol(id))
        }
        NativeFn::SymbolProtoDescription => {
            let id = unbox_symbol(rt, this_arg)?;
            match rt
                .symbol_descriptions
                .get(id as usize)
                .and_then(|d| d.as_ref())
                .cloned()
            {
                Some(s) => Ok(rt.alloc_string(s)),
                None => Ok(JsValue::UNDEFINED),
            }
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

fn unbox_bool(rt: &mut Runtime, val: JsValue) -> JsResult<bool> {
    if let Some(v) = val.as_bool() {
        return Ok(v);
    }
    if let Some(r) = val.as_object_ref()
        && let ObjectKind::BoxedPrimitive(v) = rt.heap.get_object(r).kind
        && let Some(bv) = v.as_bool()
    {
        return Ok(bv);
    }
    rt.throw_type_error("Boolean.prototype method requires a Boolean");
    Err(JsThrow)
}

fn unbox_symbol(rt: &mut Runtime, val: JsValue) -> JsResult<u32> {
    if let Some(id) = val.as_symbol_id() {
        return Ok(id);
    }
    if let Some(r) = val.as_object_ref()
        && let ObjectKind::BoxedPrimitive(v) = rt.heap.get_object(r).kind
        && let Some(id) = v.as_symbol_id()
    {
        return Ok(id);
    }
    rt.throw_type_error("Symbol.prototype method requires a Symbol");
    Err(JsThrow)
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

pub(crate) fn map_get(rt: &mut Runtime, r: GcRef, key: JsValue) -> Option<JsValue> {
    let (_, entry_idx) = map_find(rt, r, key)?;
    match &rt.heap.get_object(r).kind {
        ObjectKind::Map(m) => m.entries[entry_idx].map(|(_, v)| v),
        _ => None,
    }
}

fn map_delete(rt: &mut Runtime, r: GcRef, key: JsValue) -> bool {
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

pub(crate) fn map_set(rt: &mut Runtime, r: GcRef, mut key: JsValue, val: JsValue) {
    // Normalize -0.0 to +0.0 per ECMA-262 Map key semantics.
    if let Some(n) = key.as_number()
        && n == 0.0
    {
        key = JsValue::from_number(0.0);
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

pub(crate) fn set_add(rt: &mut Runtime, r: GcRef, mut val: JsValue) {
    if let Some(n) = val.as_number()
        && n == 0.0
    {
        val = JsValue::from_number(0.0);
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

const MAX_BUILTIN_ALLOC_LEN: usize = 1_000_000;
/// Memory-safe ceiling on dynamically grown `Array` outputs (16 MiB of 8-byte
/// `JsValue` slots), keeping >1M real arrays working while bounding OOM bombs
/// well within the 64 MiB default linear-memory limit.
const MAX_ARRAY_ALLOC_LEN: usize = 2_097_152;
const MAX_SAFE_ARRAY_LENGTH: u64 = (1u64 << 53) - 1;

fn bounded_alloc_len(rt: &mut Runtime, len: f64) -> JsResult<usize> {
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
fn root_value(rt: &mut Runtime, val: JsValue) -> JsResult<usize> {
    let saved_sp = rt.shadow.sp();
    if rt.shadow.push(val).is_none() {
        rt.throw_range_error("Maximum call stack size exceeded");
        return Err(JsThrow);
    }
    Ok(saved_sp)
}

/// ECMA-262 `ToObject(argument)` for generic `Array.prototype` methods.
fn to_object_for_array_method(rt: &mut Runtime, val: JsValue) -> JsResult<JsValue> {
    if val.is_nullish() {
        rt.throw_type_error("Cannot convert undefined or null to object");
        return Err(JsThrow);
    }
    if val.is_object() {
        return Ok(val);
    }
    let proto = if val.is_number() {
        rt.intrinsics.number_proto
    } else if val.is_string() {
        rt.intrinsics.string_proto
    } else if val.is_bool() {
        rt.intrinsics.boolean_proto
    } else if val.is_symbol() {
        rt.intrinsics.symbol_proto
    } else if val.is_bigint() {
        rt.intrinsics.bigint_proto
    } else {
        rt.intrinsics.object_proto
    };
    let mut boxed = JsObject::new_ordinary(Some(proto));
    boxed.kind = ObjectKind::BoxedPrimitive(val);
    let obj_ref = rt.heap.alloc_object(boxed);
    if let Some(s_ref) = val.as_string_ref() {
        let u16_len = rt.heap.get_string(s_ref).utf16_len();
        rt.define_own_data_property(
            obj_ref,
            SYM_LENGTH,
            JsValue::from_number(u16_len as f64),
            PropertyAttrs::CONST_HIDDEN,
        );
    }
    Ok(JsValue::from_object(obj_ref))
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
                return Ok(crate::typed_array::typed_array_effective_len(&rt.heap, *ta) as u64);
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
                return Ok(crate::typed_array::typed_array_effective_len(&rt.heap, *ta));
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
    let mut cur = rt.heap.get_object(obj_ref).proto;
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
        cur = o.proto;
    }
    false
}

/// Returns `true` if any prototype of `obj_ref` is a `Proxy` or `HostObject`
/// (which could intercept `HasProperty` for keys never yet interned).
#[inline]
fn proto_chain_has_proxy_or_host(rt: &Runtime, obj_ref: GcRef) -> bool {
    let mut cur = rt.heap.get_object(obj_ref).proto;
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
        cur = o.proto;
    }
    false
}

fn array_like_has_index(rt: &mut Runtime, obj: JsValue, idx: usize) -> JsResult<bool> {
    let Some(obj_ref) = obj.as_object_ref() else {
        return Ok(false);
    };
    match &rt.heap.get_object(obj_ref).kind {
        ObjectKind::Array(elems) => {
            if let Some(&v) = elems.get(idx)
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
            Ok(idx < crate::typed_array::typed_array_effective_len(&rt.heap, *ta))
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
        && let Some(&v) = elems.get(idx)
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
        let v = elems.get(idx).copied().unwrap_or(JsValue::UNDEFINED);
        if v.is_empty() { JsValue::UNDEFINED } else { v }
    } else {
        JsValue::UNDEFINED
    }
}

#[inline]
fn array_set(rt: &mut Runtime, arr_ref: GcRef, idx: usize, val: JsValue) {
    if let ObjectKind::Array(elems) = &mut rt.heap.get_object_mut(arr_ref).kind
        && let Some(slot) = elems.get_mut(idx)
    {
        *slot = val;
    }
}

fn extract_array_elems(rt: &Runtime, val: JsValue) -> Vec<JsValue> {
    if let Some(r) = val.as_object_ref()
        && let ObjectKind::Array(elems) = &rt.heap.get_object(r).kind
    {
        return elems.clone();
    }
    Vec::new()
}

/// Returns `val` directly if it is already a `TAG_STRING`, avoiding a heap
/// `String` clone on hot `String.prototype.*` methods; otherwise coerces via
/// `to_string_rust` and allocates a GC string.
#[inline]
fn coerce_to_string_val(rt: &mut Runtime, val: JsValue) -> JsResult<JsValue> {
    if val.is_string() {
        return Ok(val);
    }
    let s = rt.to_js_string(val)?;
    Ok(rt.alloc_string(s))
}

fn normalize_idx(idx: isize, len: isize) -> usize {
    if idx < 0 {
        (len + idx).max(0) as usize
    } else {
        idx.min(len) as usize
    }
}

fn unbox_number(rt: &mut Runtime, val: JsValue) -> JsResult<f64> {
    if let Some(n) = val.as_number() {
        return Ok(n);
    }
    if let Some(r) = val.as_object_ref()
        && let ObjectKind::BoxedPrimitive(inner) = rt.heap.get_object(r).kind
        && let Some(n) = inner.as_number()
    {
        return Ok(n);
    }
    rt.throw_type_error("Number.prototype method requires a Number");
    Err(JsThrow)
}

fn format_int_radix(n: i64, radix: u32) -> String {
    if n == 0 {
        return "0".to_owned();
    }
    let neg = n < 0;
    let mut u = n.unsigned_abs();
    const DIGITS: &[u8] = b"0123456789abcdefghijklmnopqrstuvwxyz";
    let mut buf = Vec::new();
    while u > 0 {
        buf.push(DIGITS[(u % u64::from(radix)) as usize] as char);
        u /= u64::from(radix);
    }
    if neg {
        buf.push('-');
    }
    buf.into_iter().rev().collect()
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
        ObjectKind::TypedArray(ta) => match crate::typed_array::typed_array_live_len(&rt.heap, *ta)
        {
            Some(n) => n,
            None => {
                rt.throw_type_error("TypedArray buffer is detached or out of bounds");
                return Err(JsThrow);
            }
        },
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
            let v = elems[idx];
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

fn reject_promise_cap(
    rt: &mut Runtime,
    promise: JsValue,
    reject: JsValue,
    err: JsValue,
    saved_sp: usize,
) -> JsResult<JsValue> {
    let res = rt.call_value(reject, JsValue::UNDEFINED, &[err]);
    rt.shadow.pop_to(saved_sp);
    res?;
    Ok(promise)
}

fn promise_all(rt: &mut Runtime, ctor: JsValue, iterable: JsValue) -> JsResult<JsValue> {
    if !ctor.is_object() {
        rt.throw_type_error("Promise.all called on non-object");
        return Err(JsThrow);
    }
    let (promise, resolve, reject) = rt.new_promise_capability(ctor)?;
    let saved_sp = rt.shadow.sp();
    if rt.shadow.push(promise).is_none()
        || rt.shadow.push(resolve).is_none()
        || rt.shadow.push(reject).is_none()
    {
        rt.shadow.pop_to(saved_sp);
        rt.throw_range_error("Maximum call stack size exceeded");
        return Err(JsThrow);
    }

    let resolve_sym = rt.interner.intern("resolve");
    let promise_resolve = match rt.get_property_sym(ctor, resolve_sym) {
        Ok(f) if rt.is_callable(f) => f,
        Ok(_) => {
            let err = rt.alloc_error(
                rt.intrinsics.type_error_proto,
                "TypeError",
                "Promise.resolve is not callable",
            );
            return reject_promise_cap(rt, promise, reject, err, saved_sp);
        }
        Err(JsThrow) => {
            let err = rt.pending_exception;
            rt.pending_exception = JsValue::UNDEFINED;
            return reject_promise_cap(rt, promise, reject, err, saved_sp);
        }
    };
    if rt.shadow.push(promise_resolve).is_none() {
        rt.shadow.pop_to(saved_sp);
        rt.throw_range_error("Maximum call stack size exceeded");
        return Err(JsThrow);
    }

    let (iter, next_fn) = match rt.get_iterator(iterable) {
        Ok(pair) => pair,
        Err(JsThrow) => {
            let err = rt.pending_exception;
            rt.pending_exception = JsValue::UNDEFINED;
            return reject_promise_cap(rt, promise, reject, err, saved_sp);
        }
    };
    if rt.shadow.push(iter).is_none() || rt.shadow.push(next_fn).is_none() {
        rt.shadow.pop_to(saved_sp);
        rt.throw_range_error("Maximum call stack size exceeded");
        return Err(JsThrow);
    }

    let values_val = rt.alloc_array(Vec::new());
    let values_ref = values_val.as_object_ref().unwrap();
    if rt.shadow.push(values_val).is_none() {
        rt.shadow.pop_to(saved_sp);
        rt.throw_range_error("Maximum call stack size exceeded");
        return Err(JsThrow);
    }
    let remaining_cell = rt.alloc_promise_all_counter(1);
    if rt
        .shadow
        .push(JsValue::from_object(remaining_cell))
        .is_none()
    {
        rt.shadow.pop_to(saved_sp);
        rt.throw_range_error("Maximum call stack size exceeded");
        return Err(JsThrow);
    }

    let mut index = 0usize;
    loop {
        let step = match rt.iterator_step(iter, next_fn) {
            Ok(s) => s,
            Err(JsThrow) => {
                let err = rt.pending_exception;
                rt.pending_exception = JsValue::UNDEFINED;
                return reject_promise_cap(rt, promise, reject, err, saved_sp);
            }
        };
        let Some(next_val) = step else {
            let rem = match &mut rt.heap.get_object_mut(remaining_cell).kind {
                ObjectKind::PromiseAllCounter(c) => {
                    *c = c.saturating_sub(1);
                    *c
                }
                _ => 1,
            };
            if rem == 0 {
                let res = rt.call_value(resolve, JsValue::UNDEFINED, &[values_val]);
                rt.shadow.pop_to(saved_sp);
                res?;
                return Ok(promise);
            }
            rt.shadow.pop_to(saved_sp);
            return Ok(promise);
        };
        if index >= MAX_ITER_ELEMS {
            let err = rt.alloc_error(
                rt.intrinsics.range_error_proto,
                "RangeError",
                "Promise.all iterable limit exceeded",
            );
            rt.pending_exception = err;
            let _ = rt.iterator_close(iter, true);
            let err = rt.pending_exception;
            rt.pending_exception = JsValue::UNDEFINED;
            return reject_promise_cap(rt, promise, reject, err, saved_sp);
        }

        if let ObjectKind::Array(elems) = &mut rt.heap.get_object_mut(values_ref).kind {
            elems.push(JsValue::UNDEFINED);
        }
        let next_promise = match rt.call_value(promise_resolve, ctor, &[next_val]) {
            Ok(p) => p,
            Err(JsThrow) => {
                let _ = rt.iterator_close(iter, true);
                let err = rt.pending_exception;
                rt.pending_exception = JsValue::UNDEFINED;
                return reject_promise_cap(rt, promise, reject, err, saved_sp);
            }
        };
        let iter_sp = rt.shadow.sp();
        if rt.shadow.push(next_promise).is_none() {
            rt.shadow.pop_to(saved_sp);
            rt.throw_range_error("Maximum call stack size exceeded");
            return Err(JsThrow);
        }
        let already_called = rt.alloc_bool_cell(false);
        let on_ful = rt.heap.alloc_object(JsObject::new_function(
            Some(rt.intrinsics.function_proto),
            JsFunction::PromiseAllElement {
                values: values_ref,
                remaining_cell,
                index,
                resolve,
                already_called,
                mode: crate::gc::PromiseCombinatorMode::All,
            },
        ));
        let on_ful_val = JsValue::from_object(on_ful);
        if rt.shadow.push(on_ful_val).is_none() {
            rt.shadow.pop_to(saved_sp);
            rt.throw_range_error("Maximum call stack size exceeded");
            return Err(JsThrow);
        }
        if let ObjectKind::PromiseAllCounter(c) = &mut rt.heap.get_object_mut(remaining_cell).kind {
            *c += 1;
        }
        let then_res = rt
            .get_property_sym(next_promise, SYM_THEN)
            .and_then(|then_fn| rt.call_value(then_fn, next_promise, &[on_ful_val, reject]));
        rt.shadow.pop_to(iter_sp);
        if then_res.is_err() {
            let _ = rt.iterator_close(iter, true);
            let err = rt.pending_exception;
            rt.pending_exception = JsValue::UNDEFINED;
            return reject_promise_cap(rt, promise, reject, err, saved_sp);
        }
        index += 1;
    }
}

fn promise_race(rt: &mut Runtime, ctor: JsValue, iterable: JsValue) -> JsResult<JsValue> {
    if !ctor.is_object() {
        rt.throw_type_error("Promise.race called on non-object");
        return Err(JsThrow);
    }
    let (promise, resolve, reject) = rt.new_promise_capability(ctor)?;
    let saved_sp = rt.shadow.sp();
    if rt.shadow.push(promise).is_none()
        || rt.shadow.push(resolve).is_none()
        || rt.shadow.push(reject).is_none()
    {
        rt.shadow.pop_to(saved_sp);
        rt.throw_range_error("Maximum call stack size exceeded");
        return Err(JsThrow);
    }

    let resolve_sym = rt.interner.intern("resolve");
    let promise_resolve = match rt.get_property_sym(ctor, resolve_sym) {
        Ok(f) if rt.is_callable(f) => f,
        Ok(_) => {
            let err = rt.alloc_error(
                rt.intrinsics.type_error_proto,
                "TypeError",
                "Promise.resolve is not callable",
            );
            return reject_promise_cap(rt, promise, reject, err, saved_sp);
        }
        Err(JsThrow) => {
            let err = rt.pending_exception;
            rt.pending_exception = JsValue::UNDEFINED;
            return reject_promise_cap(rt, promise, reject, err, saved_sp);
        }
    };
    if rt.shadow.push(promise_resolve).is_none() {
        rt.shadow.pop_to(saved_sp);
        rt.throw_range_error("Maximum call stack size exceeded");
        return Err(JsThrow);
    }

    let (iter, next_fn) = match rt.get_iterator(iterable) {
        Ok(pair) => pair,
        Err(JsThrow) => {
            let err = rt.pending_exception;
            rt.pending_exception = JsValue::UNDEFINED;
            return reject_promise_cap(rt, promise, reject, err, saved_sp);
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
                let err = rt.pending_exception;
                rt.pending_exception = JsValue::UNDEFINED;
                return reject_promise_cap(rt, promise, reject, err, saved_sp);
            }
        };
        let Some(next_val) = step else {
            rt.shadow.pop_to(saved_sp);
            return Ok(promise);
        };
        if count >= MAX_ITER_ELEMS {
            let err = rt.alloc_error(
                rt.intrinsics.range_error_proto,
                "RangeError",
                "Promise.race iterable limit exceeded",
            );
            rt.pending_exception = err;
            let _ = rt.iterator_close(iter, true);
            let err = rt.pending_exception;
            rt.pending_exception = JsValue::UNDEFINED;
            return reject_promise_cap(rt, promise, reject, err, saved_sp);
        }
        count += 1;
        let next_promise = match rt.call_value(promise_resolve, ctor, &[next_val]) {
            Ok(p) => p,
            Err(JsThrow) => {
                let _ = rt.iterator_close(iter, true);
                let err = rt.pending_exception;
                rt.pending_exception = JsValue::UNDEFINED;
                return reject_promise_cap(rt, promise, reject, err, saved_sp);
            }
        };
        let iter_sp = rt.shadow.sp();
        if rt.shadow.push(next_promise).is_none() {
            rt.shadow.pop_to(saved_sp);
            rt.throw_range_error("Maximum call stack size exceeded");
            return Err(JsThrow);
        }
        let then_res = rt
            .get_property_sym(next_promise, SYM_THEN)
            .and_then(|then_fn| rt.call_value(then_fn, next_promise, &[resolve, reject]));
        rt.shadow.pop_to(iter_sp);
        if then_res.is_err() {
            let _ = rt.iterator_close(iter, true);
            let err = rt.pending_exception;
            rt.pending_exception = JsValue::UNDEFINED;
            return reject_promise_cap(rt, promise, reject, err, saved_sp);
        }
    }
}

/// Installs the opt-in Test262 `$262` host object on `globalThis` when
/// requested by the Test262 harness (`\0TEST262_HOST\n` / `\0RESET_TEST262\n`).
pub fn install_test262_host(rt: &mut Runtime) {
    let host_obj = rt.alloc_object_with_proto(Some(rt.intrinsics.object_proto));
    let saved = rt.shadow.sp();
    if rt.shadow.push(JsValue::from_object(host_obj)).is_none() {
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

fn format_js_exponential(n: f64, frac_digits: Option<usize>) -> String {
    let neg = n < 0.0;
    let abs = if n == 0.0 { 0.0 } else { n.abs() };
    let sign = if neg { "-" } else { "" };
    let Some(f) = frac_digits else {
        let raw = format!("{abs:e}");
        let (mant, exp_str) = raw.split_once('e').unwrap_or((&raw, "0"));
        let exp: i32 = exp_str.parse().unwrap_or(0);
        let exp_sign = if exp >= 0 { "+" } else { "-" };
        return format!("{sign}{mant}e{exp_sign}{}", exp.unsigned_abs());
    };
    if abs == 0.0 {
        return if f == 0 {
            "0e+0".to_owned()
        } else {
            format!("0.{}e+0", "0".repeat(f))
        };
    }
    // Exact IEEE-754 decomposition (`abs = mant * 2^e2`) with half-up
    // (ties away from zero) decimal rounding per ECMA-262 §21.1.3.2 / §21.1.3.5.
    use crate::bigint::JsBigInt;
    let sig_digits = f + 1;
    let bits = abs.to_bits();
    let raw_exp = ((bits >> 52) & 0x7FF) as i32;
    let raw_frac = bits & 0x000F_FFFF_FFFF_FFFF;
    let (mant, e2) = if raw_exp == 0 {
        (raw_frac, -1074i32)
    } else {
        ((1u64 << 52) | raw_frac, raw_exp - 1075i32)
    };
    let ten = JsBigInt::from_u64(10);
    let five = JsBigInt::from_u64(5);
    let one = JsBigInt::from_u64(1);
    let low_bound = ten
        .pow(&JsBigInt::from_u64((sig_digits - 1) as u64))
        .unwrap();
    let high_bound = ten.pow(&JsBigInt::from_u64(sig_digits as u64)).unwrap();

    let mut e10 = abs.log10().floor() as i32;
    let (mut q, r, den) = loop {
        let s = (sig_digits as i32) - 1 - e10;
        let mut num = JsBigInt::from_u64(mant);
        let mut den = one.clone();
        let shift2 = e2 + s;
        if shift2 >= 0 {
            num = num.shl(&JsBigInt::from_u64(shift2 as u64)).unwrap();
        } else {
            den = den.shl(&JsBigInt::from_u64((-shift2) as u64)).unwrap();
        }
        if s >= 0 {
            let p5 = five.pow(&JsBigInt::from_u64(s as u64)).unwrap();
            num = num.mul(&p5).unwrap();
        } else {
            let p5 = five.pow(&JsBigInt::from_u64((-s) as u64)).unwrap();
            den = den.mul(&p5).unwrap();
        }
        let (q, r) = num.div_rem(&den).unwrap();
        if q < low_bound {
            e10 -= 1;
            continue;
        }
        if q >= high_bound {
            e10 += 1;
            continue;
        }
        break (q, r, den);
    };
    let two_r = r.shl(&one).unwrap();
    if two_r >= den {
        q = q.add(&one);
        if q >= high_bound {
            q = low_bound;
            e10 += 1;
        }
    }
    let digits = q.to_radix_string(10);
    let exp_sign = if e10 >= 0 { "+" } else { "-" };
    if f == 0 {
        format!("{sign}{digits}e{exp_sign}{}", e10.unsigned_abs())
    } else {
        format!(
            "{sign}{}.{}e{exp_sign}{}",
            &digits[..1],
            &digits[1..],
            e10.unsigned_abs()
        )
    }
}

fn format_js_precision(n: f64, precision: usize) -> String {
    let neg = n < 0.0;
    let abs = if n == 0.0 { 0.0 } else { n.abs() };
    let sign = if neg { "-" } else { "" };
    if abs == 0.0 {
        return if precision == 1 {
            "0".to_owned()
        } else {
            format!("0.{}", "0".repeat(precision - 1))
        };
    }
    let exp_str = format_js_exponential(abs, Some(precision - 1));
    let (mant, e_part) = exp_str.split_once('e').unwrap();
    let exp: i32 = e_part.parse().unwrap_or(0);
    if exp < -6 || exp >= precision as i32 {
        return format!("{sign}{exp_str}");
    }
    let digits: String = mant.chars().filter(|&c| c != '.').collect();
    if exp < 0 {
        let zeros = (-exp - 1) as usize;
        format!("{sign}0.{}{digits}", "0".repeat(zeros))
    } else {
        let int_len = (exp + 1) as usize;
        if int_len >= digits.len() {
            format!("{sign}{digits}{}", "0".repeat(int_len - digits.len()))
        } else {
            format!("{sign}{}.{}", &digits[..int_len], &digits[int_len..])
        }
    }
}
