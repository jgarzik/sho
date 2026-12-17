//! Zero-dependency pure-Rust arbitrary-precision signed integer (`JsBigInt`)
//! implementing ECMA-262 ES2020 `BigInt` arithmetic, two's-complement bitwise
//! operations, exact `Number` comparison/conversion, and radix formatting.

use std::cmp::Ordering;

/// Maximum bit length permitted for a single `JsBigInt` (~1M bits = 128 KiB)
/// to prevent guest OOM DoS via `2n ** 999999999n` or `1n << 999999999n`.
pub const MAX_BIGINT_BITS: u64 = 1_048_576;

/// Arbitrary-precision signed integer stored in sign-magnitude form with
/// little-endian base-`2^32` limbs.
///
/// Invariant: no trailing zero limbs; zero has `neg == false && limbs.is_empty()`.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct JsBigInt {
    neg: bool,
    limbs: Vec<u32>,
}

impl JsBigInt {
    #[inline]
    pub fn zero() -> Self {
        Self {
            neg: false,
            limbs: Vec::new(),
        }
    }

    #[inline]
    pub fn one() -> Self {
        Self {
            neg: false,
            limbs: vec![1],
        }
    }

    #[inline]
    pub fn is_zero(&self) -> bool {
        self.limbs.is_empty()
    }

    #[inline]
    pub fn is_negative(&self) -> bool {
        self.neg && !self.limbs.is_empty()
    }

    #[inline]
    pub fn to_parts(&self) -> (bool, &[u32]) {
        (self.neg, &self.limbs)
    }

    pub fn from_parts(neg: bool, limbs: Vec<u32>) -> Self {
        let mut out = Self { neg, limbs };
        out.normalize();
        out
    }

    fn normalize(&mut self) {
        while self.limbs.last() == Some(&0) {
            self.limbs.pop();
        }
        if self.limbs.is_empty() {
            self.neg = false;
        }
    }

    pub fn from_u64(v: u64) -> Self {
        if v == 0 {
            return Self::zero();
        }
        let lo = v as u32;
        let hi = (v >> 32) as u32;
        let limbs = if hi == 0 { vec![lo] } else { vec![lo, hi] };
        Self { neg: false, limbs }
    }

    pub fn from_i64(v: i64) -> Self {
        if v == 0 {
            return Self::zero();
        }
        let neg = v < 0;
        let mag = v.unsigned_abs();
        let mut bi = Self::from_u64(mag);
        bi.neg = neg;
        bi
    }

    pub fn from_u128(v: u128) -> Self {
        if v == 0 {
            return Self::zero();
        }
        let mut x = v;
        let mut limbs = Vec::with_capacity(4);
        while x != 0 {
            limbs.push(x as u32);
            x >>= 32;
        }
        Self { neg: false, limbs }
    }

    pub fn from_i128(v: i128) -> Self {
        if v == 0 {
            return Self::zero();
        }
        let neg = v < 0;
        let mut bi = Self::from_u128(v.unsigned_abs());
        bi.neg = neg;
        bi
    }

    /// Converts an integral finite `f64` losslessly into a [`JsBigInt`].
    /// Returns `None` if `n` is NaN, infinite, or non-integer.
    pub fn from_f64_exact(n: f64) -> Option<Self> {
        if !n.is_finite() || n.trunc() != n {
            return None;
        }
        if n == 0.0 {
            return Some(Self::zero());
        }
        let bits = n.to_bits();
        let neg = (bits >> 63) != 0;
        let exp = (((bits >> 52) & 0x7FF) as i32) - 1023;
        let frac = (bits & ((1u64 << 52) - 1)) | (1u64 << 52);
        let shift = exp - 52;
        let mut bi = if shift >= 0 {
            let mut m = Self::from_u64(frac);
            m = m.shl_bits(shift as u64).ok()?;
            m
        } else {
            Self::from_u64(frac >> (-shift))
        };
        if !bi.is_zero() {
            bi.neg = neg;
        }
        Some(bi)
    }

    /// Converts to IEEE-754 `f64` with round-to-nearest-even (ECMA-262 `Number(bigint)`).
    pub fn to_f64(&self) -> f64 {
        if self.is_zero() {
            return 0.0;
        }
        let bl = self.bit_len();
        if bl > 1024 {
            return if self.neg {
                f64::NEG_INFINITY
            } else {
                f64::INFINITY
            };
        }
        if bl <= 53 {
            let mut v = 0u64;
            for &l in self.limbs.iter().rev() {
                v = (v << 32) | u64::from(l);
            }
            let f = v as f64;
            return if self.neg { -f } else { f };
        }
        // Extract top 54 bits for round-to-nearest-even.
        let shift = bl - 54;
        let top54 = self.extract_u64_shifted(shift);
        let mut sig = top54 >> 1; // 53 bits with leading 1 at bit 52
        let round_bit = (top54 & 1) != 0;
        let sticky = self.any_low_bits_set(shift);
        if round_bit && (sticky || (sig & 1) != 0) {
            sig += 1;
        }
        let mut exp = (bl - 1) as i32;
        if sig >= (1u64 << 53) {
            sig >>= 1;
            exp += 1;
        }
        if exp > 1023 {
            return if self.neg {
                f64::NEG_INFINITY
            } else {
                f64::INFINITY
            };
        }
        let sign_bit = if self.neg { 1u64 << 63 } else { 0 };
        let exp_bits = ((exp + 1023) as u64) << 52;
        let mant_bits = sig & ((1u64 << 52) - 1);
        f64::from_bits(sign_bit | exp_bits | mant_bits)
    }

    fn extract_u64_shifted(&self, shift: usize) -> u64 {
        let limb_idx = shift / 32;
        let bit_off = shift % 32;
        let mut out = 0u64;
        for k in 0..3 {
            let l = self.limbs.get(limb_idx + k).copied().unwrap_or(0) as u64;
            let shifted = if k == 0 {
                l >> bit_off
            } else {
                let s = k * 32 - bit_off;
                if s < 64 { l << s } else { 0 }
            };
            out |= shifted;
        }
        out
    }

    fn any_low_bits_set(&self, count: usize) -> bool {
        let full = count / 32;
        let rem = count % 32;
        for &l in self.limbs.iter().take(full) {
            if l != 0 {
                return true;
            }
        }
        if rem > 0
            && let Some(&l) = self.limbs.get(full)
        {
            return (l & ((1u32 << rem) - 1)) != 0;
        }
        false
    }

    /// Low 64 bits in two's-complement wrapping representation (for `BigUint64Array`).
    pub fn to_u64_wrapping(&self) -> u64 {
        let lo = self.limbs.first().copied().unwrap_or(0) as u64;
        let hi = self.limbs.get(1).copied().unwrap_or(0) as u64;
        let mag = lo | (hi << 32);
        if self.neg { mag.wrapping_neg() } else { mag }
    }

    /// Low 64 bits signed two's-complement (for `BigInt64Array`).
    #[inline]
    pub fn to_i64_wrapping(&self) -> i64 {
        self.to_u64_wrapping() as i64
    }

    /// Bit length of the magnitude (`0` for `0n`).
    pub fn bit_len(&self) -> usize {
        let Some(&top) = self.limbs.last() else {
            return 0;
        };
        (self.limbs.len() - 1) * 32 + (32 - top.leading_zeros() as usize)
    }

    /// Exact mathematical comparison against an IEEE-754 `f64` (`None` if `n.is_nan()`).
    pub fn cmp_f64(&self, n: f64) -> Option<Ordering> {
        if n.is_nan() {
            return None;
        }
        if n.is_infinite() {
            return Some(if n.is_sign_positive() {
                Ordering::Less
            } else {
                Ordering::Greater
            });
        }
        if n == 0.0 {
            return Some(if self.is_zero() {
                Ordering::Equal
            } else if self.neg {
                Ordering::Less
            } else {
                Ordering::Greater
            });
        }
        let n_neg = n.is_sign_negative();
        if self.is_zero() {
            return Some(if n_neg {
                Ordering::Greater
            } else {
                Ordering::Less
            });
        }
        if self.neg != n_neg {
            return Some(if self.neg {
                Ordering::Less
            } else {
                Ordering::Greater
            });
        }
        // Same sign, finite, non-zero. Compare against trunc(n) and account for fraction.
        let trunc = n.trunc();
        let bi_trunc = Self::from_f64_exact(trunc).unwrap_or_else(Self::zero);
        let ord = self.cmp(&bi_trunc);
        if ord != Ordering::Equal {
            return Some(ord);
        }
        let frac = n - trunc;
        if frac == 0.0 {
            Some(Ordering::Equal)
        } else if frac > 0.0 {
            Some(Ordering::Less)
        } else {
            Some(Ordering::Greater)
        }
    }

    /// Parses an ECMAScript `StringToBigInt` string (supports whitespace, optional
    /// sign on decimal, `0x`/`0b`/`0o` prefixes without sign, empty -> `0n`).
    pub fn parse_js_string(s: &str) -> Option<Self> {
        let t = s.trim_matches(|c: char| {
            c.is_whitespace() || matches!(c, '\u{FEFF}' | '\u{2028}' | '\u{2029}')
        });
        if t.is_empty() {
            return Some(Self::zero());
        }
        if let Some(hex) = t.strip_prefix("0x").or_else(|| t.strip_prefix("0X")) {
            return Self::from_str_radix_unsigned(hex, 16);
        }
        if let Some(bin) = t.strip_prefix("0b").or_else(|| t.strip_prefix("0B")) {
            return Self::from_str_radix_unsigned(bin, 2);
        }
        if let Some(oct) = t.strip_prefix("0o").or_else(|| t.strip_prefix("0O")) {
            return Self::from_str_radix_unsigned(oct, 8);
        }
        let (neg, rest) = if let Some(r) = t.strip_prefix('-') {
            (true, r)
        } else if let Some(r) = t.strip_prefix('+') {
            (false, r)
        } else {
            (false, t)
        };
        let mut bi = Self::from_str_radix_unsigned(rest, 10)?;
        if !bi.is_zero() {
            bi.neg = neg;
        }
        Some(bi)
    }

    /// Parses a literal body from the lexer (supports `0x`/`0b`/`0o`/decimal and `_` stripped).
    pub fn parse_literal(raw: &str) -> Option<Self> {
        if let Some(hex) = raw.strip_prefix("0x").or_else(|| raw.strip_prefix("0X")) {
            Self::from_str_radix_unsigned(hex, 16)
        } else if let Some(bin) = raw.strip_prefix("0b").or_else(|| raw.strip_prefix("0B")) {
            Self::from_str_radix_unsigned(bin, 2)
        } else if let Some(oct) = raw.strip_prefix("0o").or_else(|| raw.strip_prefix("0O")) {
            Self::from_str_radix_unsigned(oct, 8)
        } else {
            Self::from_str_radix_unsigned(raw, 10)
        }
    }

    fn from_str_radix_unsigned(digits: &str, radix: u32) -> Option<Self> {
        if digits.is_empty() {
            return None;
        }
        let mut limbs: Vec<u32> = Vec::new();
        for b in digits.bytes() {
            let d = match b {
                b'0'..=b'9' => u32::from(b - b'0'),
                b'a'..=b'z' => u32::from(b - b'a') + 10,
                b'A'..=b'Z' => u32::from(b - b'A') + 10,
                _ => return None,
            };
            if d >= radix {
                return None;
            }
            // Multiply limbs by radix and add d.
            let mut carry = u64::from(d);
            for limb in &mut limbs {
                let prod = u64::from(*limb) * u64::from(radix) + carry;
                *limb = prod as u32;
                carry = prod >> 32;
            }
            if carry != 0 {
                limbs.push(carry as u32);
            }
        }
        let mut bi = Self { neg: false, limbs };
        bi.normalize();
        Some(bi)
    }

    /// Formats `self` in `radix` (`2..=36`) using lowercase digits.
    pub fn to_radix_string(&self, radix: u32) -> String {
        debug_assert!((2..=36).contains(&radix));
        if self.is_zero() {
            return "0".to_owned();
        }
        const DIGITS: &[u8; 36] = b"0123456789abcdefghijklmnopqrstuvwxyz";
        let mut cur = self.limbs.clone();
        let mut rev = Vec::new();
        let rad = u64::from(radix);
        while !cur.is_empty() {
            let mut rem = 0u64;
            for limb in cur.iter_mut().rev() {
                let val = (rem << 32) | u64::from(*limb);
                *limb = (val / rad) as u32;
                rem = val % rad;
            }
            while cur.last() == Some(&0) {
                cur.pop();
            }
            rev.push(DIGITS[rem as usize] as char);
        }
        let mut out = String::with_capacity(rev.len() + usize::from(self.neg));
        if self.neg {
            out.push('-');
        }
        for ch in rev.into_iter().rev() {
            out.push(ch);
        }
        out
    }

    pub fn negate(&self) -> Self {
        if self.is_zero() {
            Self::zero()
        } else {
            Self {
                neg: !self.neg,
                limbs: self.limbs.clone(),
            }
        }
    }

    pub fn add(&self, rhs: &Self) -> Self {
        if self.neg == rhs.neg {
            let mut out = Self {
                neg: self.neg,
                limbs: add_mag(&self.limbs, &rhs.limbs),
            };
            out.normalize();
            out
        } else {
            match cmp_mag(&self.limbs, &rhs.limbs) {
                Ordering::Equal => Self::zero(),
                Ordering::Greater => {
                    let mut out = Self {
                        neg: self.neg,
                        limbs: sub_mag(&self.limbs, &rhs.limbs),
                    };
                    out.normalize();
                    out
                }
                Ordering::Less => {
                    let mut out = Self {
                        neg: rhs.neg,
                        limbs: sub_mag(&rhs.limbs, &self.limbs),
                    };
                    out.normalize();
                    out
                }
            }
        }
    }

    pub fn sub(&self, rhs: &Self) -> Self {
        self.add(&rhs.negate())
    }

    pub fn mul(&self, rhs: &Self) -> Result<Self, &'static str> {
        if self.is_zero() || rhs.is_zero() {
            return Ok(Self::zero());
        }
        if (self.bit_len() as u64) + (rhs.bit_len() as u64) > MAX_BIGINT_BITS {
            return Err("Maximum BigInt size exceeded");
        }
        let n = self.limbs.len();
        let m = rhs.limbs.len();
        let mut out = vec![0u32; n + m];
        for i in 0..n {
            let a = u64::from(self.limbs[i]);
            let mut carry = 0u64;
            for j in 0..m {
                let prod = a * u64::from(rhs.limbs[j]) + u64::from(out[i + j]) + carry;
                out[i + j] = prod as u32;
                carry = prod >> 32;
            }
            out[i + m] = carry as u32;
        }
        let mut bi = Self {
            neg: self.neg ^ rhs.neg,
            limbs: out,
        };
        bi.normalize();
        Ok(bi)
    }

    /// Truncating division and remainder (`self = q * rhs + r`, `r` has sign of `self`).
    pub fn div_rem(&self, rhs: &Self) -> Result<(Self, Self), &'static str> {
        if rhs.is_zero() {
            return Err("Division by zero");
        }
        if self.is_zero() {
            return Ok((Self::zero(), Self::zero()));
        }
        match cmp_mag(&self.limbs, &rhs.limbs) {
            Ordering::Less => return Ok((Self::zero(), self.clone())),
            Ordering::Equal => {
                let mut q = Self::one();
                q.neg = self.neg ^ rhs.neg;
                return Ok((q, Self::zero()));
            }
            Ordering::Greater => {}
        }
        let (q_limbs, r_limbs) = div_rem_mag(&self.limbs, &rhs.limbs);
        let mut q = Self {
            neg: self.neg ^ rhs.neg,
            limbs: q_limbs,
        };
        q.normalize();
        let mut r = Self {
            neg: self.neg,
            limbs: r_limbs,
        };
        r.normalize();
        Ok((q, r))
    }

    /// Exponentiation (`self ** exp`; negative exponent returns error per ECMA-262).
    pub fn pow(&self, exp: &Self) -> Result<Self, &'static str> {
        if exp.is_negative() {
            return Err("Exponent must be positive");
        }
        if exp.is_zero() {
            return Ok(Self::one());
        }
        if self.is_zero() {
            return Ok(Self::zero());
        }
        if self.limbs.len() == 1 && self.limbs[0] == 1 {
            let odd = (exp.limbs[0] & 1) != 0;
            return Ok(if self.neg && odd {
                Self::one().negate()
            } else {
                Self::one()
            });
        }
        // Any |base| >= 2 with exp > MAX_BIGINT_BITS overflows our cap immediately.
        if exp.limbs.len() > 1 || u64::from(exp.limbs[0]) > MAX_BIGINT_BITS {
            return Err("Maximum BigInt size exceeded");
        }
        let mut e = exp.limbs[0];
        let mut base = self.clone();
        let mut acc = Self::one();
        while e > 0 {
            if (e & 1) != 0 {
                acc = acc.mul(&base)?;
            }
            e >>= 1;
            if e > 0 {
                base = base.mul(&base)?;
            }
        }
        Ok(acc)
    }

    /// Infinite two's-complement bitwise NOT: `~x == -(x + 1)`.
    pub fn bit_not(&self) -> Self {
        self.add(&Self::one()).negate()
    }

    /// Two's-complement representation `(limbs, sign_ext_word)` of length `len`.
    fn to_twos_complement(&self, len: usize) -> (Vec<u32>, u32) {
        let mut out = vec![0u32; len];
        if !self.neg {
            for (dst, &src) in out.iter_mut().zip(&self.limbs) {
                *dst = src;
            }
            (out, 0u32)
        } else {
            let mut carry = 1u64;
            for (i, dst) in out.iter_mut().enumerate() {
                let src = self.limbs.get(i).copied().unwrap_or(0);
                let v = u64::from(!src) + carry;
                *dst = v as u32;
                carry = v >> 32;
            }
            (out, u32::MAX)
        }
    }

    fn from_twos_complement(mut limbs: Vec<u32>, sign_ext: u32) -> Self {
        let neg = sign_ext != 0;
        if neg {
            let mut carry = 1u64;
            for l in &mut limbs {
                let v = u64::from(!*l) + carry;
                *l = v as u32;
                carry = v >> 32;
            }
            if carry != 0 {
                limbs.push(carry as u32);
            }
        }
        let mut bi = Self { neg, limbs };
        bi.normalize();
        bi
    }

    pub fn bit_and(&self, rhs: &Self) -> Self {
        let len = self.limbs.len().max(rhs.limbs.len()) + 1;
        let (a, sa) = self.to_twos_complement(len);
        let (b, sb) = rhs.to_twos_complement(len);
        let out: Vec<u32> = a.iter().zip(&b).map(|(&x, &y)| x & y).collect();
        Self::from_twos_complement(out, sa & sb)
    }

    pub fn bit_or(&self, rhs: &Self) -> Self {
        let len = self.limbs.len().max(rhs.limbs.len()) + 1;
        let (a, sa) = self.to_twos_complement(len);
        let (b, sb) = rhs.to_twos_complement(len);
        let out: Vec<u32> = a.iter().zip(&b).map(|(&x, &y)| x | y).collect();
        Self::from_twos_complement(out, sa | sb)
    }

    pub fn bit_xor(&self, rhs: &Self) -> Self {
        let len = self.limbs.len().max(rhs.limbs.len()) + 1;
        let (a, sa) = self.to_twos_complement(len);
        let (b, sb) = rhs.to_twos_complement(len);
        let out: Vec<u32> = a.iter().zip(&b).map(|(&x, &y)| x ^ y).collect();
        Self::from_twos_complement(out, sa ^ sb)
    }

    /// Left shift (`self << rhs`; negative `rhs` shifts right per ECMA-262).
    pub fn shl(&self, rhs: &Self) -> Result<Self, &'static str> {
        if rhs.is_zero() || self.is_zero() {
            return Ok(self.clone());
        }
        if rhs.neg {
            return self.shr_pos(&rhs.negate());
        }
        if rhs.limbs.len() > 1 || u64::from(rhs.limbs[0]) > MAX_BIGINT_BITS {
            return Err("Maximum BigInt size exceeded");
        }
        self.shl_bits(u64::from(rhs.limbs[0]))
    }

    /// Arithmetic right shift (`self >> rhs`; negative `rhs` shifts left per ECMA-262).
    pub fn shr(&self, rhs: &Self) -> Result<Self, &'static str> {
        if rhs.is_zero() {
            return Ok(self.clone());
        }
        if rhs.neg {
            return self.shl(&rhs.negate());
        }
        self.shr_pos(rhs)
    }

    fn shl_bits(&self, bits: u64) -> Result<Self, &'static str> {
        if bits == 0 || self.is_zero() {
            return Ok(self.clone());
        }
        if (self.bit_len() as u64).saturating_add(bits) > MAX_BIGINT_BITS {
            return Err("Maximum BigInt size exceeded");
        }
        let word_shift = (bits / 32) as usize;
        let bit_shift = (bits % 32) as u32;
        let mut out = vec![0u32; word_shift + self.limbs.len() + 1];
        if bit_shift == 0 {
            out[word_shift..word_shift + self.limbs.len()].copy_from_slice(&self.limbs);
        } else {
            let mut carry = 0u32;
            for (i, &l) in self.limbs.iter().enumerate() {
                out[word_shift + i] = (l << bit_shift) | carry;
                carry = l >> (32 - bit_shift);
            }
            out[word_shift + self.limbs.len()] = carry;
        }
        let mut bi = Self {
            neg: self.neg,
            limbs: out,
        };
        bi.normalize();
        Ok(bi)
    }

    fn shr_pos(&self, rhs: &Self) -> Result<Self, &'static str> {
        if self.is_zero() {
            return Ok(Self::zero());
        }
        let bl = self.bit_len() as u64;
        if rhs.limbs.len() > 2 {
            return Ok(if self.neg {
                Self::one().negate()
            } else {
                Self::zero()
            });
        }
        let shift = rhs.to_u64_wrapping();
        if shift >= bl {
            return Ok(if self.neg {
                Self::one().negate()
            } else {
                Self::zero()
            });
        }
        let word_shift = (shift / 32) as usize;
        let bit_shift = (shift % 32) as u32;
        let mut out = Vec::with_capacity(self.limbs.len() - word_shift);
        if bit_shift == 0 {
            out.extend_from_slice(&self.limbs[word_shift..]);
        } else {
            let mut prev = 0u32;
            out.resize(self.limbs.len() - word_shift, 0);
            for i in (word_shift..self.limbs.len()).rev() {
                let l = self.limbs[i];
                out[i - word_shift] = (l >> bit_shift) | prev;
                prev = l << (32 - bit_shift);
            }
        }
        let mut bi = Self {
            neg: self.neg,
            limbs: out,
        };
        bi.normalize();
        // Arithmetic floor right shift for negative numbers: subtract 1 if any shifted-out bit was 1.
        if self.neg && self.any_low_bits_set(shift as usize) {
            bi = bi.sub(&Self::one());
        }
        Ok(bi)
    }

    /// ECMA-262 `BigInt.asUintN(bits, bigint)`.
    pub fn as_uint_n(&self, bits: u64) -> Result<Self, &'static str> {
        if bits == 0 || self.is_zero() {
            return Ok(Self::zero());
        }
        if !self.neg && (self.bit_len() as u64) <= bits {
            return Ok(self.clone());
        }
        if bits > MAX_BIGINT_BITS {
            return Err("Maximum BigInt size exceeded");
        }
        let n_limbs = bits.div_ceil(32) as usize;
        let (mut tc, _) = self.to_twos_complement(n_limbs);
        let rem = (bits % 32) as u32;
        if rem != 0
            && let Some(last) = tc.last_mut()
        {
            *last &= (1u32 << rem) - 1;
        }
        let mut bi = Self {
            neg: false,
            limbs: tc,
        };
        bi.normalize();
        Ok(bi)
    }

    /// ECMA-262 `BigInt.asIntN(bits, bigint)`.
    pub fn as_int_n(&self, bits: u64) -> Result<Self, &'static str> {
        if bits == 0 || self.is_zero() {
            return Ok(Self::zero());
        }
        // Fast path: `self` already fits in signed `bits`-bit range `[-2^(bits-1), 2^(bits-1) - 1]`.
        if !self.neg {
            if (self.bit_len() as u64) < bits {
                return Ok(self.clone());
            }
        } else {
            // `-2^(bits-1) <= self < 0` iff `(|self| - 1).bit_len() < bits`.
            let abs_minus_one = Self {
                neg: false,
                limbs: self.limbs.clone(),
            }
            .sub(&Self::one());
            if (abs_minus_one.bit_len() as u64) < bits {
                return Ok(self.clone());
            }
        }
        let u = self.as_uint_n(bits)?;
        let sign_bit_idx = (bits - 1) as usize;
        let sign_limb = sign_bit_idx / 32;
        let sign_mask = 1u32 << (sign_bit_idx % 32);
        let is_neg = u
            .limbs
            .get(sign_limb)
            .is_some_and(|&l| (l & sign_mask) != 0);
        if !is_neg {
            return Ok(u);
        }
        // Negative result `u - 2^bits = -(2^bits - u)`. Computing `2^bits - u` via
        // masked two's complement avoids ever forming `2^bits` (which would exceed
        // `MAX_BIGINT_BITS` at `bits == MAX_BIGINT_BITS`).
        let n_limbs = bits.div_ceil(32) as usize;
        let mut mag = vec![0u32; n_limbs];
        let mut carry = 1u64;
        for (i, slot) in mag.iter_mut().enumerate() {
            let limb = u.limbs.get(i).copied().unwrap_or(0);
            let sum = u64::from(!limb) + carry;
            *slot = sum as u32;
            carry = sum >> 32;
        }
        let rem = (bits % 32) as u32;
        if rem != 0
            && let Some(last) = mag.last_mut()
        {
            *last &= (1u32 << rem) - 1;
        }
        let mut res = Self {
            neg: true,
            limbs: mag,
        };
        res.normalize();
        Ok(res)
    }

    pub fn hash_fnv1a(&self) -> u64 {
        let mut h = 0xcbf2_9ce4_8422_2325u64 ^ u64::from(self.neg);
        for &l in &self.limbs {
            h ^= u64::from(l);
            h = h.wrapping_mul(0x0000_0100_0000_01b3);
        }
        h
    }
}

impl PartialOrd for JsBigInt {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl Ord for JsBigInt {
    fn cmp(&self, other: &Self) -> Ordering {
        if self.is_zero() && other.is_zero() {
            return Ordering::Equal;
        }
        match (self.neg, other.neg) {
            (true, false) => Ordering::Less,
            (false, true) => Ordering::Greater,
            (false, false) => cmp_mag(&self.limbs, &other.limbs),
            (true, true) => cmp_mag(&other.limbs, &self.limbs),
        }
    }
}

fn cmp_mag(a: &[u32], b: &[u32]) -> Ordering {
    a.len().cmp(&b.len()).then_with(|| {
        for (&x, &y) in a.iter().rev().zip(b.iter().rev()) {
            match x.cmp(&y) {
                Ordering::Equal => continue,
                ord => return ord,
            }
        }
        Ordering::Equal
    })
}

fn add_mag(a: &[u32], b: &[u32]) -> Vec<u32> {
    let n = a.len().max(b.len());
    let mut out = Vec::with_capacity(n + 1);
    let mut carry = 0u64;
    for i in 0..n {
        let s = u64::from(a.get(i).copied().unwrap_or(0))
            + u64::from(b.get(i).copied().unwrap_or(0))
            + carry;
        out.push(s as u32);
        carry = s >> 32;
    }
    if carry != 0 {
        out.push(carry as u32);
    }
    out
}

/// Assumes `a >= b`.
fn sub_mag(a: &[u32], b: &[u32]) -> Vec<u32> {
    let mut out = Vec::with_capacity(a.len());
    let mut borrow = 0i64;
    for (i, &ai) in a.iter().enumerate() {
        let diff = i64::from(ai) - i64::from(b.get(i).copied().unwrap_or(0)) - borrow;
        if diff < 0 {
            out.push((diff + (1i64 << 32)) as u32);
            borrow = 1;
        } else {
            out.push(diff as u32);
            borrow = 0;
        }
    }
    out
}

/// Unsigned magnitude division returning `(quotient, remainder)`.
fn div_rem_mag(a: &[u32], b: &[u32]) -> (Vec<u32>, Vec<u32>) {
    if b.len() == 1 {
        let d = u64::from(b[0]);
        let mut q = vec![0u32; a.len()];
        let mut rem = 0u64;
        for i in (0..a.len()).rev() {
            let cur = (rem << 32) | u64::from(a[i]);
            q[i] = (cur / d) as u32;
            rem = cur % d;
        }
        let r = if rem == 0 {
            Vec::new()
        } else {
            vec![rem as u32]
        };
        return (q, r);
    }
    // General binary long division over bits of `a` (simple, exact, zero edge-case bugs).
    let top = *a.last().unwrap();
    let total_bits = (a.len() - 1) * 32 + (32 - top.leading_zeros() as usize);
    let mut q = vec![0u32; a.len()];
    let mut r: Vec<u32> = Vec::with_capacity(b.len() + 1);
    for bit_idx in (0..total_bits).rev() {
        // r = (r << 1) | bit(a, bit_idx)
        let bit = (a[bit_idx / 32] >> (bit_idx % 32)) & 1;
        let mut carry = bit;
        for limb in &mut r {
            let next_carry = *limb >> 31;
            *limb = (*limb << 1) | carry;
            carry = next_carry;
        }
        if carry != 0 {
            r.push(carry);
        }
        if cmp_mag(&r, b) != Ordering::Less {
            r = sub_mag(&r, b);
            while r.last() == Some(&0) {
                r.pop();
            }
            q[bit_idx / 32] |= 1u32 << (bit_idx % 32);
        }
    }
    (q, r)
}
