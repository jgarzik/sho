//! Aligned 128-bit JavaScript value representation and core handle types.
//!
//! Every JavaScript value occupies an aligned 16-byte slot (`#[repr(C, align(16))]`)
//! matching linear-memory shadow-stack slots and `v128` alignment. IEEE-754 `f64`
//! bit patterns (`NaN`, `-0.0`, `±Infinity`, subnormals) are stored verbatim in
//! `payload` without NaN-boxing bit manipulation.

/// Index into the guest-managed tracing GC arena.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
#[repr(transparent)]
pub struct GcRef(pub u32);

/// Interned property-name or ES6 Symbol property-key identifier for O(1)
/// shape and property comparisons.
///
/// Bit 31 (`0x8000_0000`) distinguishes ES6 `Symbol` property keys (lower 31
/// bits hold the realm symbol id) from interned string property keys (bit 31 = 0).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
#[repr(transparent)]
pub struct SymId(pub u32);

impl SymId {
    pub const SYMBOL_BIT: u32 = 0x8000_0000;

    #[inline]
    pub const fn from_js_symbol(id: u32) -> Self {
        debug_assert!(id < Self::SYMBOL_BIT);
        Self(Self::SYMBOL_BIT | id)
    }

    #[inline]
    pub const fn is_symbol(self) -> bool {
        (self.0 & Self::SYMBOL_BIT) != 0
    }

    #[inline]
    pub const fn as_js_symbol(self) -> Option<u32> {
        if self.is_symbol() {
            Some(self.0 & !Self::SYMBOL_BIT)
        } else {
            None
        }
    }
}

/// Hidden-class / object-shape identifier.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
#[repr(transparent)]
pub struct ShapeId(pub u32);

/// Marker error returned when a JS exception has been stored in
/// `Runtime::pending_exception`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct JsThrow;

/// Result type for fallible ECMAScript runtime operations.
pub type JsResult<T> = Result<T, JsThrow>;

/// Discriminant tags stored in [`JsValue::tag`].
pub const TAG_UNDEFINED: u32 = 0;
pub const TAG_NULL: u32 = 1;
pub const TAG_BOOL: u32 = 2;
pub const TAG_NUMBER: u32 = 3;
pub const TAG_STRING: u32 = 4;
pub const TAG_OBJECT: u32 = 5;
pub const TAG_SYMBOL: u32 = 6;
/// Uninitialized lexical binding sentinel (Temporal Dead Zone).
pub const TAG_EMPTY: u32 = 7;
/// Internal GC-rooted closure environment reference stored on `ShadowStack`.
pub const TAG_ENV: u32 = 8;

/// Aligned 128-bit tagged JavaScript value.
///
/// Layout (`#[repr(C, align(16))]`, 16 bytes):
/// - offset `0..4`:  `tag: u32` (`TAG_*`)
/// - offset `4..8`:  `aux: u32` (reserved / auxiliary metadata)
/// - offset `8..16`: `payload: u64` (`f64::to_bits`, bool `0/1`, `GcRef.0`, or symbol id)
#[repr(C, align(16))]
#[derive(Clone, Copy, Debug)]
pub struct JsValue {
    pub tag: u32,
    pub aux: u32,
    pub payload: u64,
}

const _: () = {
    assert!(std::mem::size_of::<JsValue>() == 16);
    assert!(std::mem::align_of::<JsValue>() == 16);
    assert!(std::mem::offset_of!(JsValue, tag) == 0);
    assert!(std::mem::offset_of!(JsValue, aux) == 4);
    assert!(std::mem::offset_of!(JsValue, payload) == 8);
};

impl JsValue {
    pub const UNDEFINED: Self = Self {
        tag: TAG_UNDEFINED,
        aux: 0,
        payload: 0,
    };

    pub const NULL: Self = Self {
        tag: TAG_NULL,
        aux: 0,
        payload: 0,
    };

    pub const TRUE: Self = Self {
        tag: TAG_BOOL,
        aux: 0,
        payload: 1,
    };

    pub const FALSE: Self = Self {
        tag: TAG_BOOL,
        aux: 0,
        payload: 0,
    };

    pub const EMPTY: Self = Self {
        tag: TAG_EMPTY,
        aux: 0,
        payload: 0,
    };

    #[inline]
    pub const fn from_bool(b: bool) -> Self {
        if b { Self::TRUE } else { Self::FALSE }
    }

    #[inline]
    pub const fn from_number(n: f64) -> Self {
        Self {
            tag: TAG_NUMBER,
            aux: 0,
            payload: n.to_bits(),
        }
    }

    #[inline]
    pub const fn from_i32(n: i32) -> Self {
        Self::from_number(n as f64)
    }

    #[inline]
    pub const fn from_string(r: GcRef) -> Self {
        Self {
            tag: TAG_STRING,
            aux: 0,
            payload: r.0 as u64,
        }
    }

    #[inline]
    pub const fn from_object(r: GcRef) -> Self {
        Self {
            tag: TAG_OBJECT,
            aux: 0,
            payload: r.0 as u64,
        }
    }

    #[inline]
    pub const fn from_symbol(id: u32) -> Self {
        Self {
            tag: TAG_SYMBOL,
            aux: 0,
            payload: id as u64,
        }
    }

    #[inline]
    pub const fn from_env(r: GcRef) -> Self {
        Self {
            tag: TAG_ENV,
            aux: 0,
            payload: r.0 as u64,
        }
    }

    #[inline]
    pub const fn is_undefined(self) -> bool {
        self.tag == TAG_UNDEFINED
    }

    #[inline]
    pub const fn is_null(self) -> bool {
        self.tag == TAG_NULL
    }

    #[inline]
    pub const fn is_nullish(self) -> bool {
        self.tag == TAG_UNDEFINED || self.tag == TAG_NULL
    }

    #[inline]
    pub const fn is_bool(self) -> bool {
        self.tag == TAG_BOOL
    }

    #[inline]
    pub const fn is_number(self) -> bool {
        self.tag == TAG_NUMBER
    }

    #[inline]
    pub const fn is_string(self) -> bool {
        self.tag == TAG_STRING
    }

    #[inline]
    pub const fn is_object(self) -> bool {
        self.tag == TAG_OBJECT
    }

    #[inline]
    pub const fn is_symbol(self) -> bool {
        self.tag == TAG_SYMBOL
    }

    #[inline]
    pub const fn is_empty(self) -> bool {
        self.tag == TAG_EMPTY
    }

    #[inline]
    pub const fn as_bool(self) -> Option<bool> {
        if self.tag == TAG_BOOL {
            Some(self.payload != 0)
        } else {
            None
        }
    }

    #[inline]
    pub const fn as_number(self) -> Option<f64> {
        if self.tag == TAG_NUMBER {
            Some(f64::from_bits(self.payload))
        } else {
            None
        }
    }

    #[inline]
    pub const fn as_gc_ref(self) -> Option<GcRef> {
        if self.tag == TAG_STRING || self.tag == TAG_OBJECT || self.tag == TAG_ENV {
            Some(GcRef(self.payload as u32))
        } else {
            None
        }
    }

    #[inline]
    pub const fn as_string_ref(self) -> Option<GcRef> {
        if self.tag == TAG_STRING {
            Some(GcRef(self.payload as u32))
        } else {
            None
        }
    }

    #[inline]
    pub const fn as_object_ref(self) -> Option<GcRef> {
        if self.tag == TAG_OBJECT {
            Some(GcRef(self.payload as u32))
        } else {
            None
        }
    }

    #[inline]
    pub const fn as_symbol_id(self) -> Option<u32> {
        if self.tag == TAG_SYMBOL {
            Some(self.payload as u32)
        } else {
            None
        }
    }
}

/// ECMA-262 `ToInt32` abstract operation.
#[inline]
pub fn to_int32(n: f64) -> i32 {
    if !n.is_finite() || n == 0.0 {
        return 0;
    }
    let int = n.trunc();
    let two32 = 4_294_967_296.0_f64;
    let rem = int.rem_euclid(two32);
    let u = rem as u32;
    u as i32
}

/// ECMA-262 `ToUint32` abstract operation.
#[inline]
pub fn to_uint32(n: f64) -> u32 {
    to_int32(n) as u32
}

/// ECMA-262 `ToIntegerOrInfinity` clamped to a finite `f64`.
#[inline]
pub fn to_integer_or_infinity(n: f64) -> f64 {
    if n.is_nan() || n == 0.0 {
        0.0
    } else if !n.is_finite() {
        n
    } else {
        n.trunc()
    }
}

/// Formats an IEEE-754 `f64` according to ECMAScript `Number::toString(10)` rules.
pub fn format_number(n: f64) -> String {
    if n.is_nan() {
        return "NaN".to_owned();
    }
    if n == 0.0 {
        return "0".to_owned();
    }
    if n.is_infinite() {
        return if n.is_sign_positive() {
            "Infinity".to_owned()
        } else {
            "-Infinity".to_owned()
        };
    }
    if n.fract() == 0.0 && n.abs() < 1e15 {
        return format!("{}", n as i64);
    }
    if n.abs() >= 1e21 || n.abs() < 1e-6 {
        let s = format!("{n:e}");
        if let Some((mantissa, exp)) = s.split_once('e') {
            let exp_val: i32 = exp.parse().unwrap_or(0);
            let sign = if exp_val >= 0 { "+" } else { "" };
            return format!("{mantissa}e{sign}{exp_val}");
        }
        return s;
    }
    format!("{n}")
}

/// ECMA-262 `parseInt(string, radix)` numeric parser.
pub fn js_parse_int(input: &str, radix_arg: f64) -> f64 {
    let mut s = input.trim_start();
    let mut sign = 1.0_f64;
    if let Some(rest) = s.strip_prefix('-') {
        sign = -1.0;
        s = rest;
    } else if let Some(rest) = s.strip_prefix('+') {
        s = rest;
    }

    let radix_int = to_int32(radix_arg);
    let (radix, strip_prefix) = if radix_int == 0 {
        (10u32, true)
    } else if !(2..=36).contains(&radix_int) {
        return f64::NAN;
    } else {
        (radix_int as u32, radix_int == 16)
    };

    let (radix, s) = if strip_prefix {
        if let Some(rest) = s.strip_prefix("0x").or_else(|| s.strip_prefix("0X")) {
            (16u32, rest)
        } else {
            (radix, s)
        }
    } else {
        (radix, s)
    };

    let mut acc = 0.0_f64;
    let mut matched = false;
    for ch in s.chars() {
        let Some(digit) = ch.to_digit(radix) else {
            break;
        };
        acc = acc * f64::from(radix) + f64::from(digit);
        matched = true;
    }
    if matched { sign * acc } else { f64::NAN }
}

/// ECMA-262 `parseFloat(string)` numeric parser.
pub fn js_parse_float(input: &str) -> f64 {
    let s = input.trim_start();
    if s.is_empty() {
        return f64::NAN;
    }
    if s.starts_with("Infinity") || s.starts_with("+Infinity") {
        return f64::INFINITY;
    }
    if s.starts_with("-Infinity") {
        return f64::NEG_INFINITY;
    }
    let bytes = s.as_bytes();
    let mut i = 0;
    if i < bytes.len() && (bytes[i] == b'+' || bytes[i] == b'-') {
        i += 1;
    }
    let mut saw_digit = false;
    while i < bytes.len() && bytes[i].is_ascii_digit() {
        saw_digit = true;
        i += 1;
    }
    if i < bytes.len() && bytes[i] == b'.' {
        i += 1;
        while i < bytes.len() && bytes[i].is_ascii_digit() {
            saw_digit = true;
            i += 1;
        }
    }
    if !saw_digit {
        return f64::NAN;
    }
    let before_exp = i;
    if i < bytes.len() && (bytes[i] == b'e' || bytes[i] == b'E') {
        i += 1;
        if i < bytes.len() && (bytes[i] == b'+' || bytes[i] == b'-') {
            i += 1;
        }
        let exp_digits_start = i;
        while i < bytes.len() && bytes[i].is_ascii_digit() {
            i += 1;
        }
        if i == exp_digits_start {
            i = before_exp;
        }
    }
    s[..i].parse::<f64>().unwrap_or(f64::NAN)
}

/// Parses an ECMAScript string-to-number conversion (`ToNumber` on String).
pub fn string_to_number(s: &str) -> f64 {
    let t = s.trim();
    if t.is_empty() {
        return 0.0;
    }
    if t == "Infinity" || t == "+Infinity" {
        return f64::INFINITY;
    }
    if t == "-Infinity" {
        return f64::NEG_INFINITY;
    }
    if let Some(hex) = t.strip_prefix("0x").or_else(|| t.strip_prefix("0X")) {
        return parse_prefixed_radix(hex, 16);
    }
    if let Some(bin) = t.strip_prefix("0b").or_else(|| t.strip_prefix("0B")) {
        return parse_prefixed_radix(bin, 2);
    }
    if let Some(oct) = t.strip_prefix("0o").or_else(|| t.strip_prefix("0O")) {
        return parse_prefixed_radix(oct, 8);
    }
    // Reject Rust-accepted "inf"/"nan" spellings that ECMAScript rejects.
    let first = t.as_bytes()[0];
    if !(first.is_ascii_digit() || first == b'+' || first == b'-' || first == b'.') {
        return f64::NAN;
    }
    if t.contains("inf") || t.contains("Inf") || t.contains("nan") || t.contains("NaN") {
        return f64::NAN;
    }
    t.parse::<f64>().unwrap_or(f64::NAN)
}

fn parse_prefixed_radix(digits: &str, radix: u32) -> f64 {
    if digits.is_empty() {
        return f64::NAN;
    }
    let mut acc = 0.0_f64;
    for ch in digits.chars() {
        let Some(d) = ch.to_digit(radix) else {
            return f64::NAN;
        };
        acc = acc * f64::from(radix) + f64::from(d);
    }
    acc
}

/// Parses a string property key as a canonical ECMAScript array index (`< 2^32 - 1`).
pub fn parse_array_index_str(s: &str) -> Option<usize> {
    if s.is_empty() || (s.len() > 1 && s.starts_with('0')) || !s.bytes().all(|b| b.is_ascii_digit())
    {
        return None;
    }
    let n: u32 = s.parse().ok()?;
    if n == u32::MAX {
        None
    } else {
        Some(n as usize)
    }
}

/// Converts a numeric value to a canonical ECMAScript array index (`< 2^32 - 1`).
#[inline]
pub fn number_to_array_index(n: f64) -> Option<usize> {
    if n.is_finite() && n >= 0.0 && n.fract() == 0.0 && n < f64::from(u32::MAX) {
        Some(n as usize)
    } else {
        None
    }
}
