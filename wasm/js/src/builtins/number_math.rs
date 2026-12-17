//! `Number`, `BigInt`, `Boolean`, `Math`, and numeric global built-in dispatch.

use crate::gc::{JsObject, NativeFn, ObjectKind};
use crate::runtime::Runtime;
use crate::value::{
    JsResult, JsThrow, JsValue, format_number, js_parse_float, js_parse_int, to_int32,
    to_integer_or_infinity,
};

pub(super) fn call_number_math_native(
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

        _ => unreachable!("unexpected NativeFn in number_math"),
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
