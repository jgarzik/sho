//! ECMAScript ES2022 Unicode helpers, `Canonicalize`, character class sets,
//! and line/word boundary predicates.

/// Maximum valid Unicode scalar / code point.
pub const MAX_CODE_POINT: u32 = 0x10_FFFF;
/// Maximum UTF-16 code unit (non-`u` mode domain).
pub const MAX_CODE_UNIT: u32 = 0xFFFF;

/// Returns true if `cp` is an ECMAScript `LineTerminator` (`\n`, `\r`, `\u2028`, `\u2029`).
#[inline]
pub fn is_line_terminator(cp: u32) -> bool {
    matches!(cp, 0x000A | 0x000D | 0x2028 | 0x2029)
}

/// Returns true if `cp` is an ECMAScript `\s` (`WhiteSpace` or `LineTerminator`).
#[inline]
pub fn is_ecma_whitespace(cp: u32) -> bool {
    matches!(
        cp,
        0x0009..=0x000D
            | 0x0020
            | 0x00A0
            | 0x1680
            | 0x2000..=0x200A
            | 0x2028
            | 0x2029
            | 0x202F
            | 0x205F
            | 0x3000
            | 0xFEFF
    )
}

/// Returns true if `cp` is an ASCII digit (`0..=9`).
#[inline]
pub fn is_ecma_digit(cp: u32) -> bool {
    (0x30..=0x39).contains(&cp)
}

/// Returns true if `cp` is a basic ASCII word character (`[A-Za-z0-9_]`).
#[inline]
pub fn is_ascii_word(cp: u32) -> bool {
    matches!(cp, 0x30..=0x39 | 0x41..=0x5A | 0x5F | 0x61..=0x7A)
}

/// Returns true if `cp` is a `WordCharacters` member under the given `ignore_case`
/// and `unicode` flags (ECMA-262 22.2.2.9.1: in `iu` mode, `U+017F` and `U+212A`
/// also belong to `WordCharacters` because they simple-case-fold to `'s'` and `'k'`).
#[inline]
pub fn is_word_char(cp: u32, ignore_case: bool, unicode: bool) -> bool {
    is_ascii_word(cp) || (ignore_case && unicode && matches!(cp, 0x017F | 0x212A))
}

/// Returns true if `cp` is a valid `RegExpIdentifierStart` character.
#[inline]
pub fn is_id_start(cp: u32) -> bool {
    if cp < 0x80 {
        matches!(cp, 0x41..=0x5A | 0x61..=0x7A | 0x24 | 0x5F)
    } else if let Some(ch) = char::from_u32(cp) {
        ch.is_alphabetic()
    } else {
        false
    }
}

/// Returns true if `cp` is a valid `RegExpIdentifierPart` character.
#[inline]
pub fn is_id_continue(cp: u32) -> bool {
    if cp < 0x80 {
        matches!(cp, 0x30..=0x39 | 0x41..=0x5A | 0x61..=0x7A | 0x24 | 0x5F)
    } else if matches!(cp, 0x200C | 0x200D) {
        // ZWNJ / ZWJ are valid IdentifierPart characters in ECMAScript.
        true
    } else if let Some(ch) = char::from_u32(cp) {
        ch.is_alphanumeric() || is_combining_or_connector(ch)
    } else {
        false
    }
}

/// Conservative helper for Unicode combining marks / connector punctuation in
/// `RegExpIdentifierPart` (without needing an external Unicode crate).
fn is_combining_or_connector(ch: char) -> bool {
    let cp = ch as u32;
    matches!(
        cp,
        0x0300..=0x036F
            | 0x1AB0..=0x1AFF
            | 0x1DC0..=0x1DFF
            | 0x203F..=0x2040
            | 0x2054
            | 0x20D0..=0x20FF
            | 0xFE20..=0xFE2F
            | 0xFE33..=0xFE34
            | 0xFE4D..=0xFE4F
            | 0xFF3F
    )
}

/// Returns true if `u` is a UTF-16 high (lead) surrogate (`0xD800..=0xDBFF`).
#[inline]
pub fn is_lead_surrogate(u: u16) -> bool {
    (0xD800..=0xDBFF).contains(&u)
}

/// Returns true if `u` is a UTF-16 low (trail) surrogate (`0xDC00..=0xDFFF`).
#[inline]
pub fn is_trail_surrogate(u: u16) -> bool {
    (0xDC00..=0xDFFF).contains(&u)
}

/// Combines a valid UTF-16 surrogate pair into its supplementary Unicode code point.
#[inline]
pub fn combine_surrogates(hi: u16, lo: u16) -> u32 {
    0x10000 + ((u32::from(hi) - 0xD800) << 10) + (u32::from(lo) - 0xDC00)
}

/// Supplementary Unicode blocks that contain cased code points (everything above
/// `0xFFFF` outside these blocks is invariant under Simple Case Folding).
const SUPPLEMENTARY_CASED_BLOCKS: &[(u32, u32)] = &[
    (0x10400, 0x1044F),
    (0x104B0, 0x104FB),
    (0x10570, 0x105BC),
    (0x10C80, 0x10CF2),
    (0x10D50, 0x10D85),
    (0x118A0, 0x118DF),
    (0x16E40, 0x16ED3),
    (0x1E900, 0x1E943),
];

/// ECMA-262 22.2.2.8.2 `Canonicalize(rer, ch)`.
#[inline]
pub fn canonicalize(ch: u32, unicode: bool) -> u32 {
    if unicode {
        // Unicode mode: exact Unicode 17.0.0 Simple Case Folding via `shomado_unicode.wasm`.
        crate::unicode_bridge::simple_case_fold(ch)
    } else {
        // Non-Unicode mode: single-code-unit `toUpperCase`, rejecting non-ASCII -> ASCII folds.
        if ch < 0x80 {
            return if (0x61..=0x7A).contains(&ch) {
                ch - 32
            } else {
                ch
            };
        }
        let Some(c) = char::from_u32(ch) else {
            return ch;
        };
        let mut iter = c.to_uppercase();
        let first = iter.next();
        if let Some(f) = first
            && iter.next().is_none()
        {
            let u = f as u32;
            if (0x80..=0xFFFF).contains(&u) {
                return u;
            }
        }
        ch
    }
}

/// Sorted, coalesced inclusive code-point/code-unit range set for character classes.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct CharSet {
    pub ranges: Vec<(u32, u32)>,
}

impl CharSet {
    pub fn new() -> Self {
        Self { ranges: Vec::new() }
    }

    pub fn from_ranges(mut ranges: Vec<(u32, u32)>) -> Self {
        coalesce_ranges(&mut ranges);
        Self { ranges }
    }

    pub fn push_char(&mut self, c: u32) {
        self.ranges.push((c, c));
    }

    pub fn push_range(&mut self, lo: u32, hi: u32) {
        if lo <= hi {
            self.ranges.push((lo, hi));
        }
    }

    pub fn extend_set(&mut self, other: &CharSet) {
        self.ranges.extend_from_slice(&other.ranges);
    }

    pub fn normalize(&mut self) {
        coalesce_ranges(&mut self.ranges);
    }

    /// Returns the complement of `self` over `0..=max_val`.
    pub fn complement(&self, max_val: u32) -> Self {
        let mut out = Vec::new();
        let mut cur: u32 = 0;
        for &(lo, hi) in &self.ranges {
            if lo > max_val {
                break;
            }
            let clamped_hi = hi.min(max_val);
            if cur < lo {
                out.push((cur, lo - 1));
            }
            if clamped_hi == max_val {
                return Self { ranges: out };
            }
            cur = clamped_hi + 1;
        }
        if cur <= max_val {
            out.push((cur, max_val));
        }
        Self { ranges: out }
    }

    /// Binary-searches `ch` in this normalized range set.
    #[inline]
    pub fn contains(&self, ch: u32) -> bool {
        self.ranges
            .binary_search_by(|&(lo, hi)| {
                if ch < lo {
                    std::cmp::Ordering::Greater
                } else if ch > hi {
                    std::cmp::Ordering::Less
                } else {
                    std::cmp::Ordering::Equal
                }
            })
            .is_ok()
    }

    /// Returns the canonicalized image `{ canonicalize(c, unicode) | c in self }`.
    pub fn canonicalize_set(&self, unicode: bool) -> Self {
        let mut out: Vec<(u32, u32)> = Vec::with_capacity(self.ranges.len() * 2);
        for &(lo, hi) in &self.ranges {
            push_canonicalized_range(&mut out, lo, hi, unicode);
        }
        coalesce_ranges(&mut out);
        Self { ranges: out }
    }

    /// Returns the set union `self ∪ other` of two normalized range sets.
    pub fn union(&self, other: &CharSet) -> Self {
        let mut ranges = Vec::with_capacity(self.ranges.len() + other.ranges.len());
        ranges.extend_from_slice(&self.ranges);
        ranges.extend_from_slice(&other.ranges);
        coalesce_ranges(&mut ranges);
        Self { ranges }
    }

    /// Returns the set intersection `self ∩ other` of two normalized range sets.
    pub fn intersect(&self, other: &CharSet) -> Self {
        let mut out = Vec::new();
        let (mut i, mut j) = (0usize, 0usize);
        while i < self.ranges.len() && j < other.ranges.len() {
            let (a0, a1) = self.ranges[i];
            let (b0, b1) = other.ranges[j];
            let lo = a0.max(b0);
            let hi = a1.min(b1);
            if lo <= hi {
                out.push((lo, hi));
            }
            if a1 < b1 {
                i += 1;
            } else {
                j += 1;
            }
        }
        Self { ranges: out }
    }

    /// Returns the set difference `self \ other` of two normalized range sets.
    pub fn subtract(&self, other: &CharSet) -> Self {
        if self.ranges.is_empty() || other.ranges.is_empty() {
            return self.clone();
        }
        let mut out = Vec::new();
        let mut j = 0usize;
        for &(mut a0, a1) in &self.ranges {
            while j < other.ranges.len() && other.ranges[j].1 < a0 {
                j += 1;
            }
            let mut k = j;
            while k < other.ranges.len() && other.ranges[k].0 <= a1 {
                let (b0, b1) = other.ranges[k];
                if b0 > a0 {
                    out.push((a0, b0 - 1));
                }
                if b1 >= a1 {
                    a0 = a1 + 1;
                    break;
                }
                a0 = b1 + 1;
                k += 1;
            }
            if a0 <= a1 {
                out.push((a0, a1));
            }
        }
        Self { ranges: out }
    }
}

/// Appends `{ canonicalize(c, unicode) | c in lo..=hi }` into `out`.
fn push_canonicalized_range(out: &mut Vec<(u32, u32)>, lo: u32, hi: u32, unicode: bool) {
    if lo > hi {
        return;
    }
    // Fast path for pure ASCII ranges: emit the exact canonicalized image.
    if hi < 0x80 {
        let (fold_lo, fold_hi, delta_add): (u32, u32, bool) = if unicode {
            // Uppercase A-Z folds to a-z (+32).
            (0x41, 0x5A, true)
        } else {
            // Lowercase a-z folds to A-Z (-32).
            (0x61, 0x7A, false)
        };
        if lo < fold_lo {
            out.push((lo, hi.min(fold_lo - 1)));
        }
        let a = lo.max(fold_lo);
        let b = hi.min(fold_hi);
        if a <= b {
            if delta_add {
                out.push((a + 32, b + 32));
            } else {
                out.push((a - 32, b - 32));
            }
        }
        if hi > fold_hi {
            out.push((lo.max(fold_hi + 1), hi));
        }
        return;
    }

    // Handle BMP portion (0..=0xFFFF) directly; skip non-cased surrogate range 0xD800..=0xDFFF.
    let bmp_hi = hi.min(0xFFFF);
    if lo <= bmp_hi {
        let mut cur_lo: Option<u32> = None;
        let mut cur_hi: u32 = 0;
        let mut c = lo;
        while c <= bmp_hi {
            if c == 0xD800 && bmp_hi >= 0xD800 {
                // Flush pending run, emit surrogate subrange unchanged in O(1).
                if let Some(rl) = cur_lo.take() {
                    out.push((rl, cur_hi));
                }
                let sur_hi = bmp_hi.min(0xDFFF);
                out.push((0xD800, sur_hi));
                c = sur_hi + 1;
                continue;
            }
            let fc = canonicalize(c, unicode);
            match cur_lo {
                Some(_) if fc == cur_hi + 1 => {
                    cur_hi = fc;
                }
                Some(rl) => {
                    out.push((rl, cur_hi));
                    cur_lo = Some(fc);
                    cur_hi = fc;
                }
                None => {
                    cur_lo = Some(fc);
                    cur_hi = fc;
                }
            }
            c += 1;
        }
        if let Some(rl) = cur_lo {
            out.push((rl, cur_hi));
        }
    }

    // Handle supplementary portion (0x10000..=0x10FFFF): only 8 tiny blocks are cased!
    if hi > 0xFFFF {
        let mut cur = lo.max(0x10000);
        for &(blk_lo, blk_hi) in SUPPLEMENTARY_CASED_BLOCKS {
            if cur > hi {
                break;
            }
            if hi < blk_lo {
                out.push((cur, hi));
                return;
            }
            if cur < blk_lo {
                out.push((cur, blk_lo - 1));
                cur = blk_lo;
            }
            if cur <= blk_hi {
                let seg_hi = hi.min(blk_hi);
                for c in cur..=seg_hi {
                    let fc = canonicalize(c, unicode);
                    out.push((fc, fc));
                }
                cur = seg_hi + 1;
            }
        }
        if cur <= hi {
            out.push((cur, hi));
        }
    }
}

/// Sorts and merges overlapping or adjacent inclusive ranges in-place.
pub fn coalesce_ranges(ranges: &mut Vec<(u32, u32)>) {
    if ranges.len() <= 1 {
        return;
    }
    ranges.sort_unstable();
    let mut write = 0;
    for read in 1..ranges.len() {
        let (lo, hi) = ranges[read];
        let prev_hi = ranges[write].1;
        if lo <= prev_hi.saturating_add(1) {
            if hi > prev_hi {
                ranges[write].1 = hi;
            }
        } else {
            write += 1;
            ranges[write] = (lo, hi);
        }
    }
    ranges.truncate(write + 1);
}

/// Built-in `\d` character set (`0-9`).
pub fn charset_digit() -> CharSet {
    CharSet {
        ranges: vec![(0x30, 0x39)],
    }
}

/// Built-in `\w` character set (`WordCharacters` per ECMA-262 22.2.2.9.1).
pub fn charset_word(ignore_case: bool, unicode: bool) -> CharSet {
    let mut ranges = vec![(0x30, 0x39), (0x41, 0x5A), (0x5F, 0x5F), (0x61, 0x7A)];
    if ignore_case && unicode {
        ranges.push((0x017F, 0x017F));
        ranges.push((0x212A, 0x212A));
    }
    CharSet { ranges }
}

/// Built-in `\s` character set (`WhiteSpace` + `LineTerminator`).
pub fn charset_space() -> CharSet {
    CharSet {
        ranges: vec![
            (0x0009, 0x000D),
            (0x0020, 0x0020),
            (0x00A0, 0x00A0),
            (0x1680, 0x1680),
            (0x2000, 0x200A),
            (0x2028, 0x2029),
            (0x202F, 0x202F),
            (0x205F, 0x205F),
            (0x3000, 0x3000),
            (0xFEFF, 0xFEFF),
        ],
    }
}
