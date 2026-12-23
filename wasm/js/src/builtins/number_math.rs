//! `Number`, `BigInt`, `Boolean`, `Math`, and numeric global built-in dispatch.

use crate::gc::{JsObject, NumberMathFn, ObjectKind, PropertyAttrs};
use crate::runtime::Runtime;
use crate::value::{
    GcRef, JsResult, JsThrow, JsValue, format_number, js_parse_float, js_parse_int, to_int32,
    to_integer_or_infinity,
};

use super::{define_data, define_to_string_tag, install_global_ctor, install_methods};

pub(super) fn install_global_numeric_fns(rt: &mut Runtime, global: GcRef) -> (GcRef, GcRef) {
    let parse_int_fn = rt.alloc_native_builtin(NumberMathFn::ParseInt);
    define_data(
        rt,
        global,
        "parseInt",
        JsValue::from_object(parse_int_fn),
        PropertyAttrs::METHOD_DEFAULT,
    );
    let parse_float_fn = rt.alloc_native_builtin(NumberMathFn::ParseFloat);
    define_data(
        rt,
        global,
        "parseFloat",
        JsValue::from_object(parse_float_fn),
        PropertyAttrs::METHOD_DEFAULT,
    );
    install_methods(rt, global, &[NumberMathFn::IsNaN, NumberMathFn::IsFinite]);
    (parse_int_fn, parse_float_fn)
}

pub(super) fn install_number_math_builtins(
    rt: &mut Runtime,
    global: GcRef,
    parse_int_fn: GcRef,
    parse_float_fn: GcRef,
) {
    // `Number` & `Number.prototype`
    let num_proto = rt.intrinsics.number_proto;
    let num_ctor = install_global_ctor(rt, global, NumberMathFn::NumberCtor, num_proto);
    install_methods(
        rt,
        num_ctor,
        &[
            NumberMathFn::NumberIsNaN,
            NumberMathFn::NumberIsFinite,
            NumberMathFn::NumberIsInteger,
            NumberMathFn::NumberIsSafeInteger,
        ],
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
    for (name, val) in [
        ("NaN", f64::NAN),
        ("POSITIVE_INFINITY", f64::INFINITY),
        ("NEGATIVE_INFINITY", f64::NEG_INFINITY),
        ("MAX_VALUE", f64::MAX),
        ("MIN_VALUE", f64::from_bits(1)),
        ("MAX_SAFE_INTEGER", 9_007_199_254_740_991.0),
        ("MIN_SAFE_INTEGER", -9_007_199_254_740_991.0),
        ("EPSILON", f64::EPSILON),
    ] {
        define_data(
            rt,
            num_ctor,
            name,
            JsValue::from_number(val),
            PropertyAttrs::CONST_HIDDEN,
        );
    }
    install_methods(
        rt,
        num_proto,
        &[
            NumberMathFn::NumberProtoToFixed,
            NumberMathFn::NumberProtoToExponential,
            NumberMathFn::NumberProtoToPrecision,
            NumberMathFn::NumberProtoToString,
            NumberMathFn::NumberProtoValueOf,
        ],
    );

    // `BigInt` & `BigInt.prototype`
    let bi_proto = rt.intrinsics.bigint_proto;
    let bi_ctor = install_global_ctor(rt, global, NumberMathFn::BigIntCtor, bi_proto);
    install_methods(
        rt,
        bi_ctor,
        &[NumberMathFn::BigIntAsIntN, NumberMathFn::BigIntAsUintN],
    );
    install_methods(
        rt,
        bi_proto,
        &[
            NumberMathFn::BigIntProtoToString,
            NumberMathFn::BigIntProtoValueOf,
        ],
    );
    define_to_string_tag(rt, bi_proto, "BigInt");

    // `Boolean` & `Boolean.prototype`
    let bool_proto = rt.intrinsics.boolean_proto;
    install_global_ctor(rt, global, NumberMathFn::BooleanCtor, bool_proto);
    install_methods(
        rt,
        bool_proto,
        &[
            NumberMathFn::BooleanProtoToString,
            NumberMathFn::BooleanProtoValueOf,
        ],
    );

    // `Math`
    let math = rt.alloc_object_with_proto(Some(rt.intrinsics.object_proto));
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
    install_methods(
        rt,
        math,
        &[
            NumberMathFn::MathAbs,
            NumberMathFn::MathAcos,
            NumberMathFn::MathAcosh,
            NumberMathFn::MathAsin,
            NumberMathFn::MathAsinh,
            NumberMathFn::MathAtan,
            NumberMathFn::MathAtan2,
            NumberMathFn::MathAtanh,
            NumberMathFn::MathCbrt,
            NumberMathFn::MathCeil,
            NumberMathFn::MathClz32,
            NumberMathFn::MathCos,
            NumberMathFn::MathCosh,
            NumberMathFn::MathExp,
            NumberMathFn::MathExpm1,
            NumberMathFn::MathF16round,
            NumberMathFn::MathFloor,
            NumberMathFn::MathFround,
            NumberMathFn::MathHypot,
            NumberMathFn::MathImul,
            NumberMathFn::MathLog,
            NumberMathFn::MathLog1p,
            NumberMathFn::MathLog10,
            NumberMathFn::MathLog2,
            NumberMathFn::MathMax,
            NumberMathFn::MathMin,
            NumberMathFn::MathPow,
            NumberMathFn::MathRandom,
            NumberMathFn::MathRound,
            NumberMathFn::MathSign,
            NumberMathFn::MathSin,
            NumberMathFn::MathSinh,
            NumberMathFn::MathSqrt,
            NumberMathFn::MathTan,
            NumberMathFn::MathTanh,
            NumberMathFn::MathTrunc,
        ],
    );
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
    let imul_sym = rt.interner.intern("imul");
    if let Some(prop) = rt.heap.get_object(math).lookup_prop(&rt.shapes, imul_sym)
        && let Some(r) = rt.heap.get_object(math).slots[prop.slot as usize].as_object_ref()
    {
        rt.fast_math_imul_fn = r.0;
    }
}

/// Cold fallback for inline intrinsic unary `Math.*(arg)` when `arg` is non-numeric.
pub(crate) fn rt_math_unary(rt: &mut Runtime, op: u32, arg_slot: u32, dst: u32) -> i32 {
    let arg = rt.shadow.get(arg_slot as usize);
    let Ok(n) = rt.to_number(arg) else {
        return 1;
    };
    let val = match op {
        crate::rt_abi::MATH_UNOP_SQRT => JsValue::from_number(n.sqrt()),
        crate::rt_abi::MATH_UNOP_ABS => JsValue::from_number(n.abs()),
        crate::rt_abi::MATH_UNOP_FLOOR => JsValue::from_number(n.floor()),
        crate::rt_abi::MATH_UNOP_CEIL => JsValue::from_number(n.ceil()),
        crate::rt_abi::MATH_UNOP_TRUNC => JsValue::from_number(n.trunc()),
        crate::rt_abi::MATH_UNOP_CLZ32 => {
            JsValue::from_i32(crate::value::to_uint32(n).leading_zeros() as i32)
        }
        crate::rt_abi::MATH_UNOP_FROUND => JsValue::from_number(f64::from(n as f32)),
        _ => JsValue::from_number(f64::NAN),
    };
    rt.shadow.set(dst as usize, val);
    0
}

/// Cold fallback for inline intrinsic binary `Math.{imul,min,max}(a, b)`.
pub(crate) fn rt_math_binary(
    rt: &mut Runtime,
    op: u32,
    lhs_slot: u32,
    rhs_slot: u32,
    dst: u32,
) -> i32 {
    let lhs = rt.shadow.get(lhs_slot as usize);
    let rhs = rt.shadow.get(rhs_slot as usize);
    let Ok(a) = rt.to_number(lhs) else {
        return 1;
    };
    let Ok(b) = rt.to_number(rhs) else {
        return 1;
    };
    let val = match op {
        crate::rt_abi::MATH_BINOP_IMUL => {
            JsValue::from_i32(to_int32(a).wrapping_mul(to_int32(b)))
        }
        crate::rt_abi::MATH_BINOP_MIN => {
            let out = if a.is_nan() || b.is_nan() {
                f64::NAN
            } else if a == 0.0 && b == 0.0 {
                if a.is_sign_negative() || b.is_sign_negative() {
                    -0.0
                } else {
                    0.0
                }
            } else if a < b {
                a
            } else {
                b
            };
            JsValue::from_number(out)
        }
        crate::rt_abi::MATH_BINOP_MAX => {
            let out = if a.is_nan() || b.is_nan() {
                f64::NAN
            } else if a == 0.0 && b == 0.0 {
                if a.is_sign_positive() || b.is_sign_positive() {
                    0.0
                } else {
                    -0.0
                }
            } else if a > b {
                a
            } else {
                b
            };
            JsValue::from_number(out)
        }
        _ => JsValue::from_number(f64::NAN),
    };
    rt.shadow.set(dst as usize, val);
    0
}

pub(super) fn call_number_math_native(
    rt: &mut Runtime,
    func: NumberMathFn,
    this_arg: JsValue,
    args: &[JsValue],
    is_construct: bool,
) -> JsResult<JsValue> {
    let arg = |i: usize| args.get(i).copied().unwrap_or(JsValue::UNDEFINED);
    match func {
        NumberMathFn::ParseInt => {
            let s = rt.to_string_rust(arg(0))?;
            let radix = rt.to_number(arg(1))?;
            Ok(JsValue::from_number(js_parse_int(&s, radix)))
        }
        NumberMathFn::ParseFloat => {
            let s = rt.to_string_rust(arg(0))?;
            Ok(JsValue::from_number(js_parse_float(&s)))
        }
        NumberMathFn::IsNaN => Ok(JsValue::from_bool(rt.to_number(arg(0))?.is_nan())),
        NumberMathFn::IsFinite => Ok(JsValue::from_bool(rt.to_number(arg(0))?.is_finite())),
        NumberMathFn::NumberCtor => {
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
        NumberMathFn::NumberIsNaN => Ok(JsValue::from_bool(
            arg(0).as_number().is_some_and(f64::is_nan),
        )),
        NumberMathFn::NumberIsFinite => Ok(JsValue::from_bool(
            arg(0).as_number().is_some_and(f64::is_finite),
        )),
        NumberMathFn::NumberIsInteger => Ok(JsValue::from_bool(
            arg(0)
                .as_number()
                .is_some_and(|n| n.is_finite() && n.fract() == 0.0),
        )),
        NumberMathFn::NumberIsSafeInteger => {
            Ok(JsValue::from_bool(arg(0).as_number().is_some_and(|n| {
                n.is_finite() && n.fract() == 0.0 && n.abs() <= 9_007_199_254_740_991.0
            })))
        }
        NumberMathFn::NumberProtoToFixed => {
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
        NumberMathFn::NumberProtoToString => {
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
        NumberMathFn::NumberProtoValueOf => Ok(JsValue::from_number(unbox_number(rt, this_arg)?)),
        NumberMathFn::BooleanCtor => {
            let b = JsValue::from_bool(rt.to_boolean(arg(0)));
            if is_construct {
                let mut obj = JsObject::new_ordinary(Some(rt.intrinsics.boolean_proto));
                obj.kind = ObjectKind::BoxedPrimitive(b);
                Ok(JsValue::from_object(rt.heap.alloc_object(obj)))
            } else {
                Ok(b)
            }
        }
        NumberMathFn::BooleanProtoToString => {
            let b = unbox_bool(rt, this_arg)?;
            Ok(rt.alloc_string(if b { "true" } else { "false" }.to_owned()))
        }
        NumberMathFn::BooleanProtoValueOf => Ok(JsValue::from_bool(unbox_bool(rt, this_arg)?)),
        NumberMathFn::MathFloor => Ok(JsValue::from_number(rt.to_number(arg(0))?.floor())),
        NumberMathFn::MathCeil => Ok(JsValue::from_number(rt.to_number(arg(0))?.ceil())),
        NumberMathFn::MathRound => {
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
        NumberMathFn::MathTrunc => Ok(JsValue::from_number(rt.to_number(arg(0))?.trunc())),
        NumberMathFn::MathAbs => Ok(JsValue::from_number(rt.to_number(arg(0))?.abs())),
        NumberMathFn::MathSqrt => Ok(JsValue::from_number(rt.to_number(arg(0))?.sqrt())),
        NumberMathFn::MathPow => rt.op_pow(arg(0), arg(1)),
        NumberMathFn::MathMin => {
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
        NumberMathFn::MathMax => {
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
        NumberMathFn::MathSign => {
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
        NumberMathFn::MathClz32 => {
            let u = crate::value::to_uint32(rt.to_number(arg(0))?);
            Ok(JsValue::from_number(f64::from(u.leading_zeros())))
        }
        NumberMathFn::MathImul => {
            let a = to_int32(rt.to_number(arg(0))?);
            let b = to_int32(rt.to_number(arg(1))?);
            Ok(JsValue::from_i32(a.wrapping_mul(b)))
        }
        NumberMathFn::MathFround => Ok(JsValue::from_number(f64::from(
            rt.to_number(arg(0))? as f32
        ))),
        NumberMathFn::MathF16round => Ok(JsValue::from_number(crate::typed_array::f16_round(
            rt.to_number(arg(0))?,
        ))),
        NumberMathFn::MathSin => Ok(JsValue::from_number(rt.to_number(arg(0))?.sin())),
        NumberMathFn::MathCos => Ok(JsValue::from_number(rt.to_number(arg(0))?.cos())),
        NumberMathFn::MathTan => Ok(JsValue::from_number(rt.to_number(arg(0))?.tan())),
        NumberMathFn::MathLog => Ok(JsValue::from_number(rt.to_number(arg(0))?.ln())),
        NumberMathFn::MathExp => Ok(JsValue::from_number(rt.to_number(arg(0))?.exp())),
        NumberMathFn::BigIntCtor => {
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
        NumberMathFn::BigIntAsIntN => {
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
        NumberMathFn::BigIntAsUintN => {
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
        NumberMathFn::BigIntProtoToString => {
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
        NumberMathFn::BigIntProtoValueOf => {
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
        NumberMathFn::NumberProtoToExponential => {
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
        NumberMathFn::NumberProtoToPrecision => {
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
        NumberMathFn::MathAcos => Ok(JsValue::from_number(rt.to_number(arg(0))?.acos())),
        NumberMathFn::MathAcosh => Ok(JsValue::from_number(rt.to_number(arg(0))?.acosh())),
        NumberMathFn::MathAsin => Ok(JsValue::from_number(rt.to_number(arg(0))?.asin())),
        NumberMathFn::MathAsinh => Ok(JsValue::from_number(rt.to_number(arg(0))?.asinh())),
        NumberMathFn::MathAtan => Ok(JsValue::from_number(rt.to_number(arg(0))?.atan())),
        NumberMathFn::MathAtan2 => {
            let y = rt.to_number(arg(0))?;
            let x = rt.to_number(arg(1))?;
            Ok(JsValue::from_number(y.atan2(x)))
        }
        NumberMathFn::MathAtanh => Ok(JsValue::from_number(rt.to_number(arg(0))?.atanh())),
        NumberMathFn::MathCbrt => Ok(JsValue::from_number(rt.to_number(arg(0))?.cbrt())),
        NumberMathFn::MathCosh => Ok(JsValue::from_number(rt.to_number(arg(0))?.cosh())),
        NumberMathFn::MathExpm1 => Ok(JsValue::from_number(rt.to_number(arg(0))?.exp_m1())),
        NumberMathFn::MathHypot => {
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
        NumberMathFn::MathLog1p => Ok(JsValue::from_number(rt.to_number(arg(0))?.ln_1p())),
        NumberMathFn::MathLog10 => Ok(JsValue::from_number(rt.to_number(arg(0))?.log10())),
        NumberMathFn::MathLog2 => Ok(JsValue::from_number(rt.to_number(arg(0))?.log2())),
        NumberMathFn::MathRandom => {
            // SplitMix64 -> 53-bit uniform IEEE-754 double in [0, 1).
            rt.rng_state = rt.rng_state.wrapping_add(0x9e37_79b9_7f4a_7c15);
            let mut z = rt.rng_state;
            z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
            z ^= z >> 31;
            let unit = ((z >> 11) as f64) * (1.0 / ((1u64 << 53) as f64));
            Ok(JsValue::from_number(unit))
        }
        NumberMathFn::MathSinh => Ok(JsValue::from_number(rt.to_number(arg(0))?.sinh())),
        NumberMathFn::MathTanh => Ok(JsValue::from_number(rt.to_number(arg(0))?.tanh())),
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
