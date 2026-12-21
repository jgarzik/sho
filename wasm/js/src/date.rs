//! ECMAScript `Date` built-in object (ECMA-262 21.4) backed by `OP_CLOCK_NOW`
//! (`host_clock_now_ms()`) with deterministic UTC timezone offset `0`.

use crate::builtins::{define_data, define_method, link_ctor_proto};
use crate::gc::{JsObject, NativeFn, ObjectKind, PropertyAttrs};
use crate::host::host_clock_now_ms;
use crate::intern::{SYM_TO_STRING, SYM_VALUE_OF, SYM_WK_TO_PRIMITIVE};
use crate::runtime::Runtime;
use crate::value::{GcRef, JsResult, JsThrow, JsValue, to_integer_or_infinity};

const MS_PER_SECOND: f64 = 1_000.0;
const MS_PER_MINUTE: f64 = 60_000.0;
const MS_PER_HOUR: f64 = 3_600_000.0;
const MS_PER_DAY: f64 = 86_400_000.0;
const MAX_TIME_MS: f64 = 8.64e15;

const DAY_NAMES: [&str; 7] = ["Sun", "Mon", "Tue", "Wed", "Thu", "Fri", "Sat"];
const MONTH_NAMES: [&str; 12] = [
    "Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec",
];

// ---------------------------------------------------------------------------
// ECMA-262 21.4.1 Calendar Math
// ---------------------------------------------------------------------------

#[inline]
pub fn time_clip(t: f64) -> f64 {
    if !t.is_finite() || t.abs() > MAX_TIME_MS {
        return f64::NAN;
    }
    let tr = t.trunc();
    if tr == 0.0 { 0.0 } else { tr }
}

#[inline]
fn day(t: f64) -> i64 {
    (t / MS_PER_DAY).floor() as i64
}

#[inline]
fn time_within_day(t: f64) -> i64 {
    let r = (t % MS_PER_DAY) as i64;
    if r < 0 { r + 86_400_000 } else { r }
}

#[inline]
pub(crate) fn is_leap_year(y: i64) -> bool {
    (y % 4 == 0) && ((y % 100 != 0) || (y % 400 == 0))
}

#[inline]
fn day_from_year(y: i64) -> i64 {
    365 * (y - 1970) + (y - 1969).div_euclid(4) - (y - 1901).div_euclid(100)
        + (y - 1601).div_euclid(400)
}

fn year_from_day(d: i64) -> i64 {
    // Accurate initial estimate followed by exact adjustment.
    let mut y = 1970 + (d * 400).div_euclid(146_097);
    while day_from_year(y) > d {
        y -= 1;
    }
    while day_from_year(y + 1) <= d {
        y += 1;
    }
    y
}

fn month_starts(leap: bool) -> [i64; 13] {
    if leap {
        [0, 31, 60, 91, 121, 152, 182, 213, 244, 274, 305, 335, 366]
    } else {
        [0, 31, 59, 90, 120, 151, 181, 212, 243, 273, 304, 334, 365]
    }
}

/// Decomposes finite epoch-ms `t` into `(year, month 0..11, date 1..31, weekday 0..6, h, m, s, ms)`.
pub(crate) fn decompose(t: f64) -> (i64, i64, i64, i64, i64, i64, i64, i64) {
    let d = day(t);
    let y = year_from_day(d);
    let dwy = d - day_from_year(y);
    let starts = month_starts(is_leap_year(y));
    let mut m = 0usize;
    while m < 11 && dwy >= starts[m + 1] {
        m += 1;
    }
    let dom = dwy - starts[m] + 1;
    let wd = (d + 4).rem_euclid(7);
    let twd = time_within_day(t);
    let h = twd / 3_600_000;
    let min = (twd / 60_000) % 60;
    let sec = (twd / 1_000) % 60;
    let ms = twd % 1_000;
    (y, m as i64, dom, wd, h, min, sec, ms)
}

fn make_time(hour: f64, min: f64, sec: f64, ms: f64) -> f64 {
    if !hour.is_finite() || !min.is_finite() || !sec.is_finite() || !ms.is_finite() {
        return f64::NAN;
    }
    let h = to_integer_or_infinity(hour);
    let m = to_integer_or_infinity(min);
    let s = to_integer_or_infinity(sec);
    let milli = to_integer_or_infinity(ms);
    h * MS_PER_HOUR + m * MS_PER_MINUTE + s * MS_PER_SECOND + milli
}

fn make_day(year: f64, month: f64, date: f64) -> f64 {
    if !year.is_finite() || !month.is_finite() || !date.is_finite() {
        return f64::NAN;
    }
    let y = to_integer_or_infinity(year);
    let m = to_integer_or_infinity(month);
    let dt = to_integer_or_infinity(date);
    let ym = y + (m / 12.0).floor();
    if !ym.is_finite() || ym.abs() > 1e8 {
        return f64::NAN;
    }
    let mn = m.rem_euclid(12.0) as usize;
    let yi = ym as i64;
    let starts = month_starts(is_leap_year(yi));
    let base_day = day_from_year(yi) + starts[mn];
    (base_day as f64) + dt - 1.0
}

fn make_date(day_val: f64, time_val: f64) -> f64 {
    if !day_val.is_finite() || !time_val.is_finite() {
        return f64::NAN;
    }
    day_val * MS_PER_DAY + time_val
}

// ---------------------------------------------------------------------------
// Formatting & Parsing
// ---------------------------------------------------------------------------

fn format_year_iso(y: i64) -> String {
    if (0..=9999).contains(&y) {
        format!("{y:04}")
    } else if y < 0 {
        format!("-{:06}", -y)
    } else {
        format!("+{y:06}")
    }
}

fn format_year_4(y: i64) -> String {
    if y < 0 {
        format!("-{:04}", -y)
    } else {
        format!("{y:04}")
    }
}

pub fn format_iso_string(t: f64) -> Option<String> {
    if !t.is_finite() {
        return None;
    }
    let (y, m, dom, _, h, min, sec, ms) = decompose(t);
    let ys = format_year_iso(y);
    Some(format!(
        "{ys}-{:02}-{:02}T{h:02}:{min:02}:{sec:02}.{ms:03}Z",
        m + 1,
        dom
    ))
}

pub fn format_utc_string(t: f64) -> String {
    if !t.is_finite() {
        return "Invalid Date".to_owned();
    }
    let (y, m, dom, wd, h, min, sec, _) = decompose(t);
    let dn = DAY_NAMES[wd as usize];
    let mn = MONTH_NAMES[m as usize];
    let ys = format_year_4(y);
    format!("{dn}, {dom:02} {mn} {ys} {h:02}:{min:02}:{sec:02} GMT")
}

pub fn format_date_string(t: f64) -> String {
    if !t.is_finite() {
        return "Invalid Date".to_owned();
    }
    let (y, m, dom, wd, _, _, _, _) = decompose(t);
    let dn = DAY_NAMES[wd as usize];
    let mn = MONTH_NAMES[m as usize];
    let ys = format_year_4(y);
    format!("{dn} {mn} {dom:02} {ys}")
}

pub fn format_time_string(t: f64) -> String {
    if !t.is_finite() {
        return "Invalid Date".to_owned();
    }
    let (_, _, _, _, h, min, sec, _) = decompose(t);
    format!("{h:02}:{min:02}:{sec:02} GMT+0000 (Coordinated Universal Time)")
}

pub fn format_to_string(t: f64) -> String {
    if !t.is_finite() {
        return "Invalid Date".to_owned();
    }
    format!("{} {}", format_date_string(t), format_time_string(t))
}

/// Parses ISO-8601 and RFC 2822 / `Date.prototype.toString` date strings.
pub fn parse_date_string(input: &str) -> f64 {
    let s = input.trim();
    if s.is_empty() {
        return f64::NAN;
    }
    if let Some(t) = parse_iso8601(s) {
        return time_clip(t);
    }
    if let Some(t) = parse_rfc2822_like(s) {
        return time_clip(t);
    }
    f64::NAN
}

fn parse_digits(bytes: &[u8], pos: &mut usize, count: usize) -> Option<i64> {
    if *pos + count > bytes.len() {
        return None;
    }
    let mut v = 0i64;
    for &b in &bytes[*pos..*pos + count] {
        if !b.is_ascii_digit() {
            return None;
        }
        v = v * 10 + i64::from(b - b'0');
    }
    *pos += count;
    Some(v)
}

fn parse_iso8601(s: &str) -> Option<f64> {
    let bytes = s.as_bytes();
    let mut pos = 0usize;
    let year = if matches!(bytes.first(), Some(b'+' | b'-')) {
        let neg = bytes[0] == b'-';
        pos = 1;
        let y = parse_digits(bytes, &mut pos, 6)?;
        if neg && y == 0 {
            return None; // -000000 is invalid per ECMA-262
        }
        if neg { -y } else { y }
    } else {
        parse_digits(bytes, &mut pos, 4)?
    };
    let mut month = 1i64;
    let mut dom = 1i64;
    if pos < bytes.len() && bytes[pos] == b'-' {
        pos += 1;
        month = parse_digits(bytes, &mut pos, 2)?;
        if !(1..=12).contains(&month) {
            return None;
        }
        if pos < bytes.len() && bytes[pos] == b'-' {
            pos += 1;
            dom = parse_digits(bytes, &mut pos, 2)?;
            if !(1..=31).contains(&dom) {
                return None;
            }
        }
    }
    let mut hour = 0i64;
    let mut min = 0i64;
    let mut sec = 0i64;
    let mut ms = 0i64;
    let mut tz_offset_ms = 0i64;
    if pos < bytes.len() {
        if bytes[pos] != b'T' && bytes[pos] != b't' && bytes[pos] != b' ' {
            return None;
        }
        pos += 1;
        hour = parse_digits(bytes, &mut pos, 2)?;
        if pos >= bytes.len() || bytes[pos] != b':' {
            return None;
        }
        pos += 1;
        min = parse_digits(bytes, &mut pos, 2)?;
        if hour > 24 || min > 59 || (hour == 24 && min != 0) {
            return None;
        }
        if pos < bytes.len() && bytes[pos] == b':' {
            pos += 1;
            sec = parse_digits(bytes, &mut pos, 2)?;
            if sec > 59 || (hour == 24 && sec != 0) {
                return None;
            }
            if pos < bytes.len() && bytes[pos] == b'.' {
                pos += 1;
                let frac_start = pos;
                let mut frac_ms = 0i64;
                let mut scale = 100i64;
                while pos < bytes.len() && bytes[pos].is_ascii_digit() {
                    if scale > 0 {
                        frac_ms += i64::from(bytes[pos] - b'0') * scale;
                        scale /= 10;
                    }
                    pos += 1;
                }
                if pos == frac_start {
                    return None;
                }
                ms = frac_ms;
                if hour == 24 && ms != 0 {
                    return None;
                }
            }
        }
        if pos < bytes.len() {
            match bytes[pos] {
                b'Z' | b'z' => {
                    pos += 1;
                }
                b'+' | b'-' => {
                    let sign = if bytes[pos] == b'-' { -1i64 } else { 1i64 };
                    pos += 1;
                    let th = parse_digits(bytes, &mut pos, 2)?;
                    if pos < bytes.len() && bytes[pos] == b':' {
                        pos += 1;
                    }
                    let tm = parse_digits(bytes, &mut pos, 2)?;
                    if th > 23 || tm > 59 {
                        return None;
                    }
                    tz_offset_ms = sign * (th * 3_600_000 + tm * 60_000);
                }
                _ => return None,
            }
        }
    }
    if pos != bytes.len() {
        return None;
    }
    let d = make_day(year as f64, (month - 1) as f64, dom as f64);
    let t = make_time(hour as f64, min as f64, sec as f64, ms as f64);
    Some(make_date(d, t) - (tz_offset_ms as f64))
}

fn parse_month_name(tok: &str) -> Option<i64> {
    let low = tok.to_ascii_lowercase();
    for (i, m) in MONTH_NAMES.iter().enumerate() {
        if low.starts_with(&m.to_ascii_lowercase()) {
            return Some(i as i64);
        }
    }
    None
}

fn parse_rfc2822_like(s: &str) -> Option<f64> {
    // Strip parenthesized timezone comments e.g. `(Coordinated Universal Time)`.
    let cleaned = if let Some(idx) = s.find('(') {
        s[..idx].trim()
    } else {
        s
    };
    let tokens: Vec<&str> = cleaned
        .split(|c: char| c.is_whitespace() || c == ',')
        .filter(|t| !t.is_empty())
        .collect();
    if tokens.len() < 3 {
        return None;
    }
    // Skip optional weekday token.
    let mut i = 0;
    if DAY_NAMES.iter().any(|d| {
        tokens[0]
            .to_ascii_lowercase()
            .starts_with(&d.to_ascii_lowercase())
    }) {
        i = 1;
    }
    if tokens.len() < i + 3 {
        return None;
    }
    // Either `DD Mon YYYY` (RFC 2822 / toUTCString) or `Mon DD YYYY` (Date.prototype.toString).
    let (dom, month, year, next_i) = if let Some(m) = parse_month_name(tokens[i]) {
        let dom: i64 = tokens[i + 1].parse().ok()?;
        let year: i64 = tokens[i + 2].parse().ok()?;
        (dom, m, year, i + 3)
    } else {
        let dom: i64 = tokens[i].parse().ok()?;
        let m = parse_month_name(tokens[i + 1])?;
        let year: i64 = tokens[i + 2].parse().ok()?;
        (dom, m, year, i + 3)
    };
    let mut hour = 0i64;
    let mut min = 0i64;
    let mut sec = 0i64;
    let mut tz_offset_ms = 0i64;
    if next_i < tokens.len() && tokens[next_i].contains(':') {
        let parts: Vec<&str> = tokens[next_i].split(':').collect();
        if parts.len() < 2 || parts.len() > 3 {
            return None;
        }
        hour = parts[0].parse().ok()?;
        min = parts[1].parse().ok()?;
        if parts.len() == 3 {
            sec = parts[2].parse().ok()?;
        }
        if next_i + 1 < tokens.len() {
            let tz = tokens[next_i + 1];
            let tz_rest = tz
                .strip_prefix("GMT")
                .or_else(|| tz.strip_prefix("UTC"))
                .unwrap_or(tz);
            if tz_rest.len() >= 5 && matches!(tz_rest.as_bytes()[0], b'+' | b'-') {
                let sign = if tz_rest.as_bytes()[0] == b'-' {
                    -1i64
                } else {
                    1i64
                };
                let digits: String = tz_rest[1..]
                    .chars()
                    .filter(|c| c.is_ascii_digit())
                    .collect();
                if digits.len() == 4 {
                    let th: i64 = digits[0..2].parse().ok()?;
                    let tm: i64 = digits[2..4].parse().ok()?;
                    tz_offset_ms = sign * (th * 3_600_000 + tm * 60_000);
                }
            }
        }
    }
    let d = make_day(year as f64, month as f64, dom as f64);
    let t = make_time(hour as f64, min as f64, sec as f64, 0.0);
    Some(make_date(d, t) - (tz_offset_ms as f64))
}

// ---------------------------------------------------------------------------
// Installation & Built-in Dispatcher
// ---------------------------------------------------------------------------

pub fn install_date_builtins(rt: &mut Runtime, global: GcRef) {
    let date_proto = rt.intrinsics.date_proto;
    let date_ctor = rt.alloc_native_fn("Date", NativeFn::DateCtor, 7, true);
    link_ctor_proto(rt, date_ctor, date_proto);
    define_method(rt, date_ctor, "now", NativeFn::DateNow, 0);
    define_method(rt, date_ctor, "parse", NativeFn::DateParse, 1);
    define_method(rt, date_ctor, "UTC", NativeFn::DateUTC, 7);

    for (name, func, arity) in [
        ("getTime", NativeFn::DateProtoGetTime, 0),
        ("valueOf", NativeFn::DateProtoGetTime, 0),
        ("getTimezoneOffset", NativeFn::DateProtoGetTimezoneOffset, 0),
        ("getFullYear", NativeFn::DateProtoGetFullYear, 0),
        ("getUTCFullYear", NativeFn::DateProtoGetFullYear, 0),
        ("getYear", NativeFn::DateProtoGetYear, 0),
        ("getMonth", NativeFn::DateProtoGetMonth, 0),
        ("getUTCMonth", NativeFn::DateProtoGetMonth, 0),
        ("getDate", NativeFn::DateProtoGetDate, 0),
        ("getUTCDate", NativeFn::DateProtoGetDate, 0),
        ("getDay", NativeFn::DateProtoGetDay, 0),
        ("getUTCDay", NativeFn::DateProtoGetDay, 0),
        ("getHours", NativeFn::DateProtoGetHours, 0),
        ("getUTCHours", NativeFn::DateProtoGetHours, 0),
        ("getMinutes", NativeFn::DateProtoGetMinutes, 0),
        ("getUTCMinutes", NativeFn::DateProtoGetMinutes, 0),
        ("getSeconds", NativeFn::DateProtoGetSeconds, 0),
        ("getUTCSeconds", NativeFn::DateProtoGetSeconds, 0),
        ("getMilliseconds", NativeFn::DateProtoGetMilliseconds, 0),
        ("getUTCMilliseconds", NativeFn::DateProtoGetMilliseconds, 0),
        ("setTime", NativeFn::DateProtoSetTime, 1),
        ("setFullYear", NativeFn::DateProtoSetFullYear, 3),
        ("setUTCFullYear", NativeFn::DateProtoSetFullYear, 3),
        ("setMonth", NativeFn::DateProtoSetMonth, 2),
        ("setUTCMonth", NativeFn::DateProtoSetMonth, 2),
        ("setDate", NativeFn::DateProtoSetDate, 1),
        ("setUTCDate", NativeFn::DateProtoSetDate, 1),
        ("setHours", NativeFn::DateProtoSetHours, 4),
        ("setUTCHours", NativeFn::DateProtoSetHours, 4),
        ("setMinutes", NativeFn::DateProtoSetMinutes, 3),
        ("setUTCMinutes", NativeFn::DateProtoSetMinutes, 3),
        ("setSeconds", NativeFn::DateProtoSetSeconds, 2),
        ("setUTCSeconds", NativeFn::DateProtoSetSeconds, 2),
        ("setMilliseconds", NativeFn::DateProtoSetMilliseconds, 1),
        ("setUTCMilliseconds", NativeFn::DateProtoSetMilliseconds, 1),
        ("toISOString", NativeFn::DateProtoToISOString, 0),
        ("toUTCString", NativeFn::DateProtoToUTCString, 0),
        ("toGMTString", NativeFn::DateProtoToUTCString, 0),
        ("toString", NativeFn::DateProtoToString, 0),
        ("toDateString", NativeFn::DateProtoToDateString, 0),
        ("toTimeString", NativeFn::DateProtoToTimeString, 0),
        ("toJSON", NativeFn::DateProtoToJSON, 1),
    ] {
        define_method(rt, date_proto, name, func, arity);
    }
    let to_prim_fn = rt.alloc_native_fn(
        "[Symbol.toPrimitive]",
        NativeFn::DateProtoToPrimitive,
        1,
        false,
    );
    rt.define_own_data_property(
        date_proto,
        SYM_WK_TO_PRIMITIVE,
        JsValue::from_object(to_prim_fn),
        PropertyAttrs::new(false, false, true),
    );
    define_data(
        rt,
        global,
        "Date",
        JsValue::from_object(date_ctor),
        PropertyAttrs::METHOD_DEFAULT,
    );
}

fn require_date(rt: &mut Runtime, this_arg: JsValue) -> JsResult<(GcRef, f64)> {
    if let Some(r) = this_arg.as_object_ref()
        && let ObjectKind::Date(t) = rt.heap.get_object(r).kind
    {
        return Ok((r, t));
    }
    rt.throw_type_error("this is not a Date object");
    Err(JsThrow)
}

fn set_date_value(rt: &mut Runtime, r: GcRef, t: f64) -> JsValue {
    let clipped = time_clip(t);
    if let ObjectKind::Date(slot) = &mut rt.heap.get_object_mut(r).kind {
        *slot = clipped;
    }
    JsValue::from_number(clipped)
}

fn compute_date_from_fields(rt: &mut Runtime, args: &[JsValue]) -> JsResult<f64> {
    let y = rt.to_number(args[0])?;
    let m = if args.len() >= 2 {
        rt.to_number(args[1])?
    } else {
        0.0
    };
    let dt = if args.len() >= 3 {
        rt.to_number(args[2])?
    } else {
        1.0
    };
    let h = if args.len() >= 4 {
        rt.to_number(args[3])?
    } else {
        0.0
    };
    let min = if args.len() >= 5 {
        rt.to_number(args[4])?
    } else {
        0.0
    };
    let s = if args.len() >= 6 {
        rt.to_number(args[5])?
    } else {
        0.0
    };
    let ms = if args.len() >= 7 {
        rt.to_number(args[6])?
    } else {
        0.0
    };
    let yr = if y.is_nan() {
        f64::NAN
    } else {
        let yi = to_integer_or_infinity(y);
        if (0.0..=99.0).contains(&yi) {
            1900.0 + yi
        } else {
            y
        }
    };
    Ok(time_clip(make_date(
        make_day(yr, m, dt),
        make_time(h, min, s, ms),
    )))
}

pub fn call_date_native(
    rt: &mut Runtime,
    func: NativeFn,
    this_arg: JsValue,
    args: &[JsValue],
    is_construct: bool,
) -> JsResult<JsValue> {
    let arg = |i: usize| args.get(i).copied().unwrap_or(JsValue::UNDEFINED);
    match func {
        NativeFn::DateCtor => {
            if !is_construct {
                let now = host_clock_now_ms() as f64;
                return Ok(rt.alloc_string(format_to_string(now)));
            }
            let dv = if args.is_empty() {
                host_clock_now_ms() as f64
            } else if args.len() == 1 {
                let v = args[0];
                if let Some(r) = v.as_object_ref()
                    && let ObjectKind::Date(t) = rt.heap.get_object(r).kind
                {
                    time_clip(t)
                } else {
                    let prim = rt.to_primitive_hint(v, crate::runtime::ToPrimitiveHint::Default)?;
                    if let Some(sr) = prim.as_string_ref() {
                        let s = rt.heap.get_string(sr).to_rust_string_lossy();
                        parse_date_string(&s)
                    } else {
                        time_clip(rt.to_number(prim)?)
                    }
                }
            } else {
                compute_date_from_fields(rt, args)?
            };
            let mut obj = JsObject::new_ordinary(Some(rt.intrinsics.date_proto));
            obj.kind = ObjectKind::Date(dv);
            Ok(JsValue::from_object(rt.heap.alloc_object(obj)))
        }
        NativeFn::DateNow => Ok(JsValue::from_number(host_clock_now_ms() as f64)),
        NativeFn::DateParse => {
            let s = rt.to_string_rust(arg(0))?;
            Ok(JsValue::from_number(parse_date_string(&s)))
        }
        NativeFn::DateUTC => {
            if args.is_empty() {
                return Ok(JsValue::from_number(f64::NAN));
            }
            Ok(JsValue::from_number(compute_date_from_fields(rt, args)?))
        }
        NativeFn::DateProtoGetTime => {
            let (_, t) = require_date(rt, this_arg)?;
            Ok(JsValue::from_number(t))
        }
        NativeFn::DateProtoGetTimezoneOffset => {
            let (_, t) = require_date(rt, this_arg)?;
            Ok(JsValue::from_number(if t.is_nan() {
                f64::NAN
            } else {
                0.0
            }))
        }
        NativeFn::DateProtoGetFullYear => {
            let (_, t) = require_date(rt, this_arg)?;
            Ok(JsValue::from_number(if t.is_nan() {
                f64::NAN
            } else {
                decompose(t).0 as f64
            }))
        }
        NativeFn::DateProtoGetYear => {
            let (_, t) = require_date(rt, this_arg)?;
            Ok(JsValue::from_number(if t.is_nan() {
                f64::NAN
            } else {
                (decompose(t).0 - 1900) as f64
            }))
        }
        NativeFn::DateProtoGetMonth => {
            let (_, t) = require_date(rt, this_arg)?;
            Ok(JsValue::from_number(if t.is_nan() {
                f64::NAN
            } else {
                decompose(t).1 as f64
            }))
        }
        NativeFn::DateProtoGetDate => {
            let (_, t) = require_date(rt, this_arg)?;
            Ok(JsValue::from_number(if t.is_nan() {
                f64::NAN
            } else {
                decompose(t).2 as f64
            }))
        }
        NativeFn::DateProtoGetDay => {
            let (_, t) = require_date(rt, this_arg)?;
            Ok(JsValue::from_number(if t.is_nan() {
                f64::NAN
            } else {
                decompose(t).3 as f64
            }))
        }
        NativeFn::DateProtoGetHours => {
            let (_, t) = require_date(rt, this_arg)?;
            Ok(JsValue::from_number(if t.is_nan() {
                f64::NAN
            } else {
                decompose(t).4 as f64
            }))
        }
        NativeFn::DateProtoGetMinutes => {
            let (_, t) = require_date(rt, this_arg)?;
            Ok(JsValue::from_number(if t.is_nan() {
                f64::NAN
            } else {
                decompose(t).5 as f64
            }))
        }
        NativeFn::DateProtoGetSeconds => {
            let (_, t) = require_date(rt, this_arg)?;
            Ok(JsValue::from_number(if t.is_nan() {
                f64::NAN
            } else {
                decompose(t).6 as f64
            }))
        }
        NativeFn::DateProtoGetMilliseconds => {
            let (_, t) = require_date(rt, this_arg)?;
            Ok(JsValue::from_number(if t.is_nan() {
                f64::NAN
            } else {
                decompose(t).7 as f64
            }))
        }
        NativeFn::DateProtoSetTime => {
            let (r, _) = require_date(rt, this_arg)?;
            let v = rt.to_number(arg(0))?;
            Ok(set_date_value(rt, r, v))
        }
        NativeFn::DateProtoSetFullYear => {
            let (r, old_t) = require_date(rt, this_arg)?;
            let t = if old_t.is_nan() { 0.0 } else { old_t };
            let (_, old_m, old_d, _, _, _, _, _) = decompose(t);
            let y = rt.to_number(arg(0))?;
            let m = if args.len() >= 2 {
                rt.to_number(arg(1))?
            } else {
                old_m as f64
            };
            let dt = if args.len() >= 3 {
                rt.to_number(arg(2))?
            } else {
                old_d as f64
            };
            let new_t = make_date(make_day(y, m, dt), time_within_day(t) as f64);
            Ok(set_date_value(rt, r, new_t))
        }
        NativeFn::DateProtoSetMonth => {
            let (r, t) = require_date(rt, this_arg)?;
            let m = rt.to_number(arg(0))?;
            let has_dt = args.len() >= 2;
            let dt_arg = if has_dt { rt.to_number(arg(1))? } else { 0.0 };
            if t.is_nan() {
                return Ok(JsValue::from_number(f64::NAN));
            }
            let (y, _, old_d, _, _, _, _, _) = decompose(t);
            let dt = if has_dt { dt_arg } else { old_d as f64 };
            let new_t = make_date(make_day(y as f64, m, dt), time_within_day(t) as f64);
            Ok(set_date_value(rt, r, new_t))
        }
        NativeFn::DateProtoSetDate => {
            let (r, t) = require_date(rt, this_arg)?;
            let dt = rt.to_number(arg(0))?;
            if t.is_nan() {
                return Ok(JsValue::from_number(f64::NAN));
            }
            let (y, m, _, _, _, _, _, _) = decompose(t);
            let new_t = make_date(make_day(y as f64, m as f64, dt), time_within_day(t) as f64);
            Ok(set_date_value(rt, r, new_t))
        }
        NativeFn::DateProtoSetHours => {
            let (r, t) = require_date(rt, this_arg)?;
            let h = rt.to_number(arg(0))?;
            let has_min = args.len() >= 2;
            let min_a = if has_min { rt.to_number(arg(1))? } else { 0.0 };
            let has_s = args.len() >= 3;
            let s_a = if has_s { rt.to_number(arg(2))? } else { 0.0 };
            let has_ms = args.len() >= 4;
            let ms_a = if has_ms { rt.to_number(arg(3))? } else { 0.0 };
            if t.is_nan() {
                return Ok(JsValue::from_number(f64::NAN));
            }
            let (_, _, _, _, _, old_min, old_s, old_ms) = decompose(t);
            let new_t = make_date(
                day(t) as f64,
                make_time(
                    h,
                    if has_min { min_a } else { old_min as f64 },
                    if has_s { s_a } else { old_s as f64 },
                    if has_ms { ms_a } else { old_ms as f64 },
                ),
            );
            Ok(set_date_value(rt, r, new_t))
        }
        NativeFn::DateProtoSetMinutes => {
            let (r, t) = require_date(rt, this_arg)?;
            let min = rt.to_number(arg(0))?;
            let has_s = args.len() >= 2;
            let s_a = if has_s { rt.to_number(arg(1))? } else { 0.0 };
            let has_ms = args.len() >= 3;
            let ms_a = if has_ms { rt.to_number(arg(2))? } else { 0.0 };
            if t.is_nan() {
                return Ok(JsValue::from_number(f64::NAN));
            }
            let (_, _, _, _, h, _, old_s, old_ms) = decompose(t);
            let new_t = make_date(
                day(t) as f64,
                make_time(
                    h as f64,
                    min,
                    if has_s { s_a } else { old_s as f64 },
                    if has_ms { ms_a } else { old_ms as f64 },
                ),
            );
            Ok(set_date_value(rt, r, new_t))
        }
        NativeFn::DateProtoSetSeconds => {
            let (r, t) = require_date(rt, this_arg)?;
            let s = rt.to_number(arg(0))?;
            let has_ms = args.len() >= 2;
            let ms_a = if has_ms { rt.to_number(arg(1))? } else { 0.0 };
            if t.is_nan() {
                return Ok(JsValue::from_number(f64::NAN));
            }
            let (_, _, _, _, h, min, _, old_ms) = decompose(t);
            let new_t = make_date(
                day(t) as f64,
                make_time(
                    h as f64,
                    min as f64,
                    s,
                    if has_ms { ms_a } else { old_ms as f64 },
                ),
            );
            Ok(set_date_value(rt, r, new_t))
        }
        NativeFn::DateProtoSetMilliseconds => {
            let (r, t) = require_date(rt, this_arg)?;
            let ms = rt.to_number(arg(0))?;
            if t.is_nan() {
                return Ok(JsValue::from_number(f64::NAN));
            }
            let (_, _, _, _, h, min, s, _) = decompose(t);
            let new_t = make_date(day(t) as f64, make_time(h as f64, min as f64, s as f64, ms));
            Ok(set_date_value(rt, r, new_t))
        }
        NativeFn::DateProtoToISOString => {
            let (_, t) = require_date(rt, this_arg)?;
            let Some(s) = format_iso_string(t) else {
                rt.throw_range_error("Invalid time value");
                return Err(JsThrow);
            };
            Ok(rt.alloc_string(s))
        }
        NativeFn::DateProtoToUTCString => {
            let (_, t) = require_date(rt, this_arg)?;
            Ok(rt.alloc_string(format_utc_string(t)))
        }
        NativeFn::DateProtoToString => {
            let (_, t) = require_date(rt, this_arg)?;
            Ok(rt.alloc_string(format_to_string(t)))
        }
        NativeFn::DateProtoToDateString => {
            let (_, t) = require_date(rt, this_arg)?;
            Ok(rt.alloc_string(format_date_string(t)))
        }
        NativeFn::DateProtoToTimeString => {
            let (_, t) = require_date(rt, this_arg)?;
            Ok(rt.alloc_string(format_time_string(t)))
        }
        NativeFn::DateProtoToJSON => {
            if !this_arg.is_object() {
                rt.throw_type_error("Date.prototype.toJSON called on non-object");
                return Err(JsThrow);
            }
            let tv = rt.to_primitive_hint(this_arg, crate::runtime::ToPrimitiveHint::Number)?;
            if let Some(n) = tv.as_number()
                && !n.is_finite()
            {
                return Ok(JsValue::NULL);
            }
            let sym = rt.interner.intern("toISOString");
            let method = rt.get_property_sym(this_arg, sym)?;
            rt.call_value(method, this_arg, &[])
        }
        NativeFn::DateProtoToPrimitive => {
            if !this_arg.is_object() {
                rt.throw_type_error("Date.prototype[Symbol.toPrimitive] called on non-object");
                return Err(JsThrow);
            }
            let hint_s = if let Some(sr) = arg(0).as_string_ref() {
                rt.heap.get_string(sr).to_rust_string_lossy()
            } else {
                rt.throw_type_error("Invalid hint for Date.prototype[Symbol.toPrimitive]");
                return Err(JsThrow);
            };
            let methods = match hint_s.as_str() {
                "string" | "default" => [SYM_TO_STRING, SYM_VALUE_OF],
                "number" => [SYM_VALUE_OF, SYM_TO_STRING],
                _ => {
                    rt.throw_type_error("Invalid hint for Date.prototype[Symbol.toPrimitive]");
                    return Err(JsThrow);
                }
            };
            for sym in methods {
                let m = rt.get_property_sym(this_arg, sym)?;
                if rt.is_callable(m) {
                    let v = rt.call_value(m, this_arg, &[])?;
                    if !v.is_object() {
                        return Ok(v);
                    }
                }
            }
            rt.throw_type_error("Cannot convert Date object to primitive value");
            Err(JsThrow)
        }
        _ => unreachable!("unexpected NativeFn in call_date_native"),
    }
}
