//! 64-bit NaN-boxed JavaScript value representation and core handle types.
//!
//! Every JavaScript value occupies a single aligned 8-byte word
//! (`#[repr(transparent)] pub struct JsValue(pub u64)`):
//!
//! - `0x0000_0000_0000_0000 ..= 0xFFF8_FFFF_FFFF_FFFF` (`hi32 < 0xFFF9_0000`):
//!   Unbiased IEEE-754 `f64` bit patterns — finite numbers, `-0.0`, `±Infinity`,
//!   subnormals, canonical `NaN` (`0x7FF8_0000_0000_0000`), and x86-64 hardware
//!   indefinite QNaN (`0xFFF8_0000_0000_0000`). Because x86-64 `f64` instructions
//!   never produce bit patterns `>= 0xFFF9_0000_0000_0000` from valid inputs, inline
//!   WASM `f64` arithmetic requires zero bias and zero post-op NaN canonicalization.
//! - `0xFFF9_0000_0000_0000 ..= 0xFFF9_FFFF_FFFF_FFFF` (`hi32 == TAG_*`):
//!   Tagged non-number values with a 32-bit low payload (`GcRef.0`, `bool`, symbol
//!   id, or generator internal `i32`).
//! - `0xFFFC_0000_0000_0000 ..= 0xFFFF_FFFF_FFFF_FFFF` (`bits >= V_INT_LO`):
//!   50-bit signed integer immediates (`Int50`, range `[-2^49, 2^49)`), stored with
//!   bias `V_INT_BIAS = 0xFFFE_0000_0000_0000`. Because the bias is monotonic and
//!   has zero low 32 bits, raw `u64` ordering matches signed integer ordering,
//!   `i++`/`i--` is raw `bits ± 1`, and `bits as i32` is already JS `ToInt32`.

/// Index into one of the guest-managed tracing GC arenas.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
#[repr(transparent)]
pub struct GcRef(pub u32);

/// Arena-tagged GC reference pointing into one of [`crate::gc::Heap`]'s dense typed arenas.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum GcRoot {
    Object(GcRef),
    String(GcRef),
    Env(GcRef),
    BigInt(GcRef),
    Accessor(GcRef),
}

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

/// Canonical quiet NaN bit pattern (positive QNaN, safely below `V_TAG_BASE`).
pub const V_CANON_NAN: u64 = 0x7FF8_0000_0000_0000;

/// Lower bound of the NaN-boxed tag space (`bits < V_TAG_BASE` => IEEE-754 `f64`).
pub const V_TAG_BASE: u64 = 0xFFF9_0000_0000_0000;

/// High-32-bit discriminant tags for non-number NaN-boxed [`JsValue`]s.
pub const TAG_UNDEFINED: u32 = 0xFFF9_0000;
pub const TAG_NULL: u32 = 0xFFF9_0001;
pub const TAG_BOOL: u32 = 0xFFF9_0002;
pub const TAG_SYMBOL: u32 = 0xFFF9_0003;
/// Generator internal `i32` state stored on `ShadowStack` (non-GC).
pub const TAG_INTERNAL_I32: u32 = 0xFFF9_0004;
/// Contiguous GC-reference tags (`TAG_STRING..=TAG_ACCESSOR`) for single-range checks.
pub const TAG_STRING: u32 = 0xFFF9_0005;
pub const TAG_BIGINT: u32 = 0xFFF9_0006;
pub const TAG_OBJECT: u32 = 0xFFF9_0007;
/// Internal GC-rooted closure environment reference stored on `ShadowStack`.
pub const TAG_ENV: u32 = 0xFFF9_0008;
/// Internal GC-rooted `(getter, setter)` accessor pair stored inside `JsObject.slots`.
/// Adjacent to `TAG_EMPTY` so `JsValue::is_special_slot` is a single range check.
pub const TAG_ACCESSOR: u32 = 0xFFF9_0009;
/// Lower bound of GC-reference NaN-boxed bit patterns (`TAG_STRING..=TAG_ACCESSOR`).
/// A `JsValue` `v` is a GC reference iff `v.wrapping_sub(V_GC_LO) < V_GC_RANGE`.
pub const V_GC_LO: u64 = (TAG_STRING as u64) << 32;
pub const V_GC_RANGE: u64 = ((TAG_ACCESSOR - TAG_STRING + 1) as u64) << 32;
/// Uninitialized lexical binding / deleted-property / array-hole sentinel (non-GC).
pub const TAG_EMPTY: u32 = 0xFFF9_000A;

/// Lower bound of 50-bit biased signed integer immediates (`[-2^49, 2^49)`).
pub const V_INT_LO: u64 = 0xFFFC_0000_0000_0000;
/// Bias added to signed 50-bit integers: `encoded = (i as u64).wrapping_add(V_INT_BIAS)`.
pub const V_INT_BIAS: u64 = 0xFFFE_0000_0000_0000;
/// Lowest NaN-boxed `Int50` bit pattern representing a signed `i32` (`i32::MIN`).
/// A `JsValue` `v` is an exact signed `i32` iff `v.wrapping_sub(V_I32_LO) < 0x1_0000_0000`.
pub const V_I32_LO: u64 = V_INT_BIAS.wrapping_sub(0x8000_0000);
/// Minimum representable `Int50` (`-2^49 = -562_949_953_421_312`).
pub const INT50_MIN: i64 = -(1i64 << 49);
/// Maximum representable `Int50` (`2^49 - 1 = +562_949_953_421_311`).
pub const INT50_MAX: i64 = (1i64 << 49) - 1;

/// Full 64-bit NaN-boxed constants for single-store emission in `compiler.rs`.
pub const V_UNDEFINED: u64 = (TAG_UNDEFINED as u64) << 32;
pub const V_NULL: u64 = (TAG_NULL as u64) << 32;
pub const V_BOOL_FALSE: u64 = (TAG_BOOL as u64) << 32;
pub const V_BOOL_TRUE: u64 = ((TAG_BOOL as u64) << 32) | 1;
pub const V_EMPTY: u64 = (TAG_EMPTY as u64) << 32;

/// Compact 64-bit NaN-boxed JavaScript value.
#[repr(transparent)]
#[derive(Clone, Copy, Debug)]
pub struct JsValue(pub u64);

const _: () = {
    assert!(std::mem::size_of::<JsValue>() == 8);
    assert!(std::mem::align_of::<JsValue>() == 8);
};

impl JsValue {
    pub const UNDEFINED: Self = Self(V_UNDEFINED);
    pub const NULL: Self = Self(V_NULL);
    pub const TRUE: Self = Self(V_BOOL_TRUE);
    pub const FALSE: Self = Self(V_BOOL_FALSE);
    pub const EMPTY: Self = Self(V_EMPTY);

    #[inline]
    pub const fn to_bits(self) -> u64 {
        self.0
    }

    #[inline]
    pub const fn from_bits(bits: u64) -> Self {
        Self(bits)
    }

    #[inline]
    pub const fn hi_tag(self) -> u32 {
        (self.0 >> 32) as u32
    }

    #[inline]
    pub const fn lo_u32(self) -> u32 {
        self.0 as u32
    }

    #[inline]
    pub const fn from_bool(b: bool) -> Self {
        if b { Self::TRUE } else { Self::FALSE }
    }

    #[inline]
    pub const fn as_i32_exact(self) -> Option<i32> {
        if self.0.wrapping_sub(V_I32_LO) < 0x1_0000_0000 {
            Some(self.0 as i32)
        } else {
            None
        }
    }

    #[inline]
    pub const fn from_i32(n: i32) -> Self {
        Self((n as i64 as u64).wrapping_add(V_INT_BIAS))
    }

    #[inline]
    pub const fn from_i64(n: i64) -> Self {
        if n >= INT50_MIN && n <= INT50_MAX {
            Self((n as u64).wrapping_add(V_INT_BIAS))
        } else {
            Self::from_f64_raw(n as f64)
        }
    }

    /// Encodes an `f64` directly in the unbiased `f64` space (purifying NaNs
    /// that would otherwise land in tag space).
    #[inline]
    pub const fn from_f64_raw(n: f64) -> Self {
        let bits = n.to_bits();
        if n.is_nan() || bits >= V_TAG_BASE {
            Self(V_CANON_NAN)
        } else {
            Self(bits)
        }
    }

    /// Encodes a JS Number, storing exact integers in `[-2^49, 2^49)` (except
    /// `-0.0`, which preserves its IEEE-754 negative zero sign bit) as `Int50`.
    #[inline]
    pub fn from_number(n: f64) -> Self {
        let bits = n.to_bits();
        if bits != (-0.0f64).to_bits() {
            let i = n as i64;
            if (i as f64) == n && (INT50_MIN..=INT50_MAX).contains(&i) {
                return Self((i as u64).wrapping_add(V_INT_BIAS));
            }
        }
        if n.is_nan() || bits >= V_TAG_BASE {
            Self(V_CANON_NAN)
        } else {
            Self(bits)
        }
    }

    #[inline]
    pub const fn from_string(r: GcRef) -> Self {
        Self(((TAG_STRING as u64) << 32) | (r.0 as u64))
    }

    #[inline]
    pub const fn from_bigint(r: GcRef) -> Self {
        Self(((TAG_BIGINT as u64) << 32) | (r.0 as u64))
    }

    #[inline]
    pub const fn from_object(r: GcRef) -> Self {
        Self(((TAG_OBJECT as u64) << 32) | (r.0 as u64))
    }

    #[inline]
    pub const fn from_symbol(id: u32) -> Self {
        Self(((TAG_SYMBOL as u64) << 32) | (id as u64))
    }

    #[inline]
    pub const fn from_env(r: GcRef) -> Self {
        Self(((TAG_ENV as u64) << 32) | (r.0 as u64))
    }

    #[inline]
    pub const fn from_accessor(r: GcRef) -> Self {
        Self(((TAG_ACCESSOR as u64) << 32) | (r.0 as u64))
    }

    #[inline]
    pub const fn is_undefined(self) -> bool {
        self.0 == V_UNDEFINED
    }

    #[inline]
    pub const fn is_null(self) -> bool {
        self.0 == V_NULL
    }

    #[inline]
    pub const fn is_nullish(self) -> bool {
        self.hi_tag().wrapping_sub(TAG_UNDEFINED) <= 1
    }

    #[inline]
    pub const fn is_bool(self) -> bool {
        self.hi_tag() == TAG_BOOL
    }

    #[inline]
    pub const fn is_int(self) -> bool {
        self.0 >= V_INT_LO
    }

    #[inline]
    pub const fn is_f64(self) -> bool {
        self.0 < V_TAG_BASE
    }

    #[inline]
    pub const fn is_number(self) -> bool {
        self.0 < V_TAG_BASE || self.0 >= V_INT_LO
    }

    #[inline]
    pub const fn is_string(self) -> bool {
        self.hi_tag() == TAG_STRING
    }

    #[inline]
    pub const fn is_bigint(self) -> bool {
        self.hi_tag() == TAG_BIGINT
    }

    #[inline]
    pub const fn is_object(self) -> bool {
        self.hi_tag() == TAG_OBJECT
    }

    #[inline]
    pub const fn is_symbol(self) -> bool {
        self.hi_tag() == TAG_SYMBOL
    }

    #[inline]
    pub const fn is_empty(self) -> bool {
        self.0 == V_EMPTY
    }

    /// Returns `true` if `self` is a special object-property slot (`TAG_ACCESSOR`
    /// or `TAG_EMPTY`), allowing hot data-property reads/writes to bypass both
    /// cold cases in a single unsigned range comparison.
    #[inline]
    pub const fn is_special_slot(self) -> bool {
        self.hi_tag().wrapping_sub(TAG_ACCESSOR) <= 1
    }

    #[inline]
    pub const fn as_bool(self) -> Option<bool> {
        if self.hi_tag() == TAG_BOOL {
            Some(self.lo_u32() != 0)
        } else {
            None
        }
    }

    #[inline]
    pub const fn as_int(self) -> Option<i64> {
        if self.0 >= V_INT_LO {
            Some(self.0.wrapping_sub(V_INT_BIAS) as i64)
        } else {
            None
        }
    }

    #[inline]
    pub const fn as_number(self) -> Option<f64> {
        if self.0 >= V_INT_LO {
            Some((self.0.wrapping_sub(V_INT_BIAS) as i64) as f64)
        } else if self.0 < V_TAG_BASE {
            Some(f64::from_bits(self.0))
        } else {
            None
        }
    }

    /// Extracts the arena-tagged GC root if this value references any heap arena.
    #[inline]
    pub const fn as_gc_root(self) -> Option<GcRoot> {
        let r = GcRef(self.lo_u32());
        match self.hi_tag() {
            TAG_OBJECT => Some(GcRoot::Object(r)),
            TAG_STRING => Some(GcRoot::String(r)),
            TAG_ENV => Some(GcRoot::Env(r)),
            TAG_BIGINT => Some(GcRoot::BigInt(r)),
            TAG_ACCESSOR => Some(GcRoot::Accessor(r)),
            _ => None,
        }
    }

    #[inline]
    pub const fn as_string_ref(self) -> Option<GcRef> {
        if self.hi_tag() == TAG_STRING {
            Some(GcRef(self.lo_u32()))
        } else {
            None
        }
    }

    #[inline]
    pub const fn as_bigint_ref(self) -> Option<GcRef> {
        if self.hi_tag() == TAG_BIGINT {
            Some(GcRef(self.lo_u32()))
        } else {
            None
        }
    }

    #[inline]
    pub const fn as_object_ref(self) -> Option<GcRef> {
        if self.hi_tag() == TAG_OBJECT {
            Some(GcRef(self.lo_u32()))
        } else {
            None
        }
    }

    #[inline]
    pub const fn as_env_ref(self) -> Option<GcRef> {
        if self.hi_tag() == TAG_ENV {
            Some(GcRef(self.lo_u32()))
        } else {
            None
        }
    }

    #[inline]
    pub const fn as_accessor_ref(self) -> Option<GcRef> {
        if self.hi_tag() == TAG_ACCESSOR {
            Some(GcRef(self.lo_u32()))
        } else {
            None
        }
    }

    #[inline]
    pub const fn as_symbol_id(self) -> Option<u32> {
        if self.hi_tag() == TAG_SYMBOL {
            Some(self.lo_u32())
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn nan_box_64bit_encoding_boundaries_and_invariants() {
        assert_eq!(std::mem::size_of::<JsValue>(), 8);
        assert_eq!(std::mem::align_of::<JsValue>(), 8);

        // Non-number tags are strictly disjoint from f64 and Int50.
        let special = [
            JsValue::UNDEFINED,
            JsValue::NULL,
            JsValue::TRUE,
            JsValue::FALSE,
            JsValue::EMPTY,
            JsValue::from_symbol(0),
            JsValue::from_symbol(0x7FFF_FFFF),
            JsValue::from_string(GcRef(1)),
            JsValue::from_object(GcRef(2)),
            JsValue::from_env(GcRef(3)),
        ];
        for v in special {
            assert!(!v.is_number(), "non-number tagged as number: {v:?}");
            assert!(!v.is_int());
            assert!(!v.is_f64());
        }
        assert!(JsValue::UNDEFINED.is_nullish());
        assert!(JsValue::NULL.is_nullish());
        assert!(!JsValue::FALSE.is_nullish());
        assert_eq!(
            JsValue::from_string(GcRef(7)).as_gc_root(),
            Some(GcRoot::String(GcRef(7)))
        );
        assert_eq!(
            JsValue::from_object(GcRef(8)).as_gc_root(),
            Some(GcRoot::Object(GcRef(8)))
        );
        assert_eq!(
            JsValue::from_env(GcRef(9)).as_gc_root(),
            Some(GcRoot::Env(GcRef(9)))
        );
        assert_eq!(
            JsValue::from_accessor(GcRef(11)).as_gc_root(),
            Some(GcRoot::Accessor(GcRef(11)))
        );
        assert!(JsValue::from_accessor(GcRef(11)).as_accessor_ref() == Some(GcRef(11)));
        assert!(JsValue::from_accessor(GcRef(11)).is_special_slot());
        assert!(JsValue::EMPTY.is_special_slot());
        assert!(!JsValue::UNDEFINED.is_special_slot());
        assert!(!JsValue::from_i32(42).is_special_slot());
        assert!(!JsValue::from_object(GcRef(8)).is_special_slot());
        assert!(!JsValue::from_env(GcRef(9)).is_special_slot());
        assert!(JsValue::from_symbol(10).as_gc_root().is_none());
        assert!(JsValue::EMPTY.as_gc_root().is_none());

        // Int50 exact boundaries: [-2^49, 2^49)
        for &n in &[
            INT50_MIN,
            INT50_MIN + 1,
            -1_000_000,
            -1,
            0,
            1,
            42,
            i32::MAX as i64,
            499_999_500_000,
            INT50_MAX - 1,
            INT50_MAX,
        ] {
            let v = JsValue::from_i64(n);
            assert!(v.is_int(), "expected Int50 for {n}");
            assert!(v.is_number());
            assert_eq!(v.as_int(), Some(n));
            assert_eq!(v.as_number(), Some(n as f64));
            assert_eq!(
                v.to_bits() as i32,
                n as i32,
                "low 32 bits must equal ToInt32"
            );
        }

        // Ordering of raw u64 words matches signed integer ordering on Int50!
        assert!(JsValue::from_i64(INT50_MIN).to_bits() < JsValue::from_i64(-1).to_bits());
        assert!(JsValue::from_i64(-1).to_bits() < JsValue::from_i64(0).to_bits());
        assert!(JsValue::from_i64(0).to_bits() < JsValue::from_i64(1).to_bits());
        assert!(JsValue::from_i64(1).to_bits() < JsValue::from_i64(INT50_MAX).to_bits());
        assert_eq!(JsValue::from_i64(INT50_MIN).to_bits(), V_INT_LO);
        assert_eq!(JsValue::from_i64(0).to_bits(), V_INT_BIAS);
        assert_eq!(JsValue::from_i64(INT50_MAX).to_bits(), u64::MAX);

        // Out-of-range integers promote to unbiased f64.
        for &n in &[INT50_MIN - 1, INT50_MAX + 1] {
            let v = JsValue::from_i64(n);
            assert!(v.is_f64());
            assert!(!v.is_int());
            assert_eq!(v.as_number(), Some(n as f64));
        }

        // -0.0 stays unbiased f64; +0.0 is Int50(0).
        let neg0 = JsValue::from_number(-0.0);
        let pos0 = JsValue::from_number(0.0);
        assert!(neg0.is_f64());
        assert_eq!(neg0.to_bits(), (-0.0f64).to_bits());
        assert!(pos0.is_int());
        assert_eq!(pos0.as_int(), Some(0));

        // Hardware x86-64 QNaN indefinite (0xFFF8_0000_0000_0000) is below V_TAG_BASE!
        let x86_qnan = JsValue(0xFFF8_0000_0000_0000);
        assert!(x86_qnan.is_f64());
        assert!(x86_qnan.as_number().unwrap().is_nan());

        // Tag-space NaNs are purified to V_CANON_NAN by from_number / from_f64_raw.
        for &raw in &[
            0x7FF8_0000_0000_0000u64,
            0xFFF8_0000_0000_0000,
            0xFFF9_0000_0000_0000,
            0xFFFF_FFFF_FFFF_FFFF,
        ] {
            let v = JsValue::from_number(f64::from_bits(raw));
            assert!(v.is_f64());
            assert_eq!(v.to_bits(), V_CANON_NAN);
        }

        // Non-NaN edge doubles stay verbatim.
        for &f in &[
            f64::INFINITY,
            f64::NEG_INFINITY,
            f64::MIN_POSITIVE,
            f64::from_bits(1),
            1.5,
            -3.25,
        ] {
            let v = JsValue::from_number(f);
            assert!(v.is_f64());
            assert_eq!(v.to_bits(), f.to_bits());
        }
    }
}
