//! ECMAScript WTF-16 string representation (`JsString`).
//!
//! Stores pure-ASCII strings compactly as UTF-8 `String` (`1` byte per code
//! unit) and non-ASCII or lone-surrogate strings losslessly as `Vec<u16>`,
//! providing O(1) UTF-16 `.length`, O(1) code-unit indexing, exact UTF-16
//! lexicographic ordering, and ES2019 well-formed JSON escaping.

use std::cmp::Ordering;

/// Maximum byte length of a pure-ASCII string stored inline inside [`JsString`]
/// (zero heap allocation, zero `free` on GC sweep; keeps `size_of::<JsString>() == 32`
/// and `size_of::<StringArenaSlot>() == 64`).
pub const INLINE_ASCII_MAX: usize = 30;

/// Heap-stored ECMAScript string value.
#[derive(Clone, Debug)]
pub enum JsString {
    /// Zero-allocation inline fast path: every byte in `buf[..len]` is `< 0x80`.
    InlineAscii {
        len: u8,
        buf: [u8; INLINE_ASCII_MAX],
    },
    /// Heap-allocated pure-ASCII fast path: every byte is `< 0x80`.
    Ascii(String),
    /// Exact WTF-16 code units (may contain astral surrogate pairs or lone surrogates).
    Utf16(Vec<u16>),
}

const _: () = assert!(std::mem::size_of::<JsString>() == 32);

impl JsString {
    #[inline]
    pub fn empty() -> Self {
        Self::InlineAscii {
            len: 0,
            buf: [0; INLINE_ASCII_MAX],
        }
    }

    /// Constructs a pure-ASCII [`JsString`] from ASCII bytes (`b < 0x80`),
    /// storing inline when `bytes.len() <= INLINE_ASCII_MAX`.
    #[inline]
    pub fn from_ascii_bytes(bytes: &[u8]) -> Self {
        debug_assert!(bytes.is_ascii());
        if bytes.len() <= INLINE_ASCII_MAX {
            let mut buf = [0u8; INLINE_ASCII_MAX];
            buf[..bytes.len()].copy_from_slice(bytes);
            Self::InlineAscii {
                len: bytes.len() as u8,
                buf,
            }
        } else {
            // SAFETY: caller/debug_assert guarantees pure ASCII bytes, which are valid UTF-8.
            let s = unsafe { String::from_utf8_unchecked(bytes.to_vec()) };
            Self::Ascii(s)
        }
    }

    #[inline]
    pub fn from_rust(s: String) -> Self {
        if s.is_ascii() {
            if s.len() <= INLINE_ASCII_MAX {
                Self::from_ascii_bytes(s.as_bytes())
            } else {
                Self::Ascii(s)
            }
        } else {
            Self::Utf16(s.encode_utf16().collect())
        }
    }

    #[inline]
    pub fn from_str_slice(s: &str) -> Self {
        if s.is_ascii() {
            Self::from_ascii_bytes(s.as_bytes())
        } else {
            Self::Utf16(s.encode_utf16().collect())
        }
    }

    pub fn from_utf16(units: Vec<u16>) -> Self {
        if units.iter().all(|&u| u < 0x80) {
            if units.len() <= INLINE_ASCII_MAX {
                let mut buf = [0u8; INLINE_ASCII_MAX];
                for (dst, &u) in buf.iter_mut().zip(units.iter()) {
                    *dst = u as u8;
                }
                Self::InlineAscii {
                    len: units.len() as u8,
                    buf,
                }
            } else {
                let mut s = String::with_capacity(units.len());
                for u in units {
                    s.push(u as u8 as char);
                }
                Self::Ascii(s)
            }
        } else {
            Self::Utf16(units)
        }
    }

    #[inline]
    pub fn from_code_unit(u: u16) -> Self {
        if u < 0x80 {
            let mut buf = [0u8; INLINE_ASCII_MAX];
            buf[0] = u as u8;
            Self::InlineAscii { len: 1, buf }
        } else {
            Self::Utf16(vec![u])
        }
    }

    pub fn from_code_point(cp: u32) -> Self {
        if cp < 0x80 {
            let mut buf = [0u8; INLINE_ASCII_MAX];
            buf[0] = cp as u8;
            Self::InlineAscii { len: 1, buf }
        } else if cp <= 0xFFFF {
            Self::Utf16(vec![cp as u16])
        } else {
            let v = cp - 0x1_0000;
            let hi = (0xD800 + (v >> 10)) as u16;
            let lo = (0xDC00 + (v & 0x3FF)) as u16;
            Self::Utf16(vec![hi, lo])
        }
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.utf16_len() == 0
    }

    #[inline]
    pub fn is_ascii(&self) -> bool {
        matches!(self, Self::InlineAscii { .. } | Self::Ascii(_))
    }

    #[inline]
    pub fn utf16_len(&self) -> usize {
        match self {
            Self::InlineAscii { len, .. } => usize::from(*len),
            Self::Ascii(s) => s.len(),
            Self::Utf16(u) => u.len(),
        }
    }

    #[inline]
    pub fn as_ascii_bytes(&self) -> Option<&[u8]> {
        match self {
            Self::InlineAscii { len, buf } => Some(&buf[..usize::from(*len)]),
            Self::Ascii(s) => Some(s.as_bytes()),
            Self::Utf16(_) => None,
        }
    }

    #[inline]
    pub fn as_ascii_str(&self) -> Option<&str> {
        match self {
            Self::InlineAscii { len, buf } => {
                // SAFETY: Every `InlineAscii` constructor guarantees `len <= INLINE_ASCII_MAX`
                // and every byte in `buf[..len]` is pure ASCII (`< 0x80`, valid UTF-8).
                Some(unsafe { std::str::from_utf8_unchecked(&buf[..usize::from(*len)]) })
            }
            Self::Ascii(s) => Some(s.as_str()),
            Self::Utf16(_) => None,
        }
    }

    #[inline]
    pub fn code_unit_at(&self, idx: usize) -> Option<u16> {
        match self {
            Self::InlineAscii { len, buf } => {
                buf[..usize::from(*len)].get(idx).map(|&b| u16::from(b))
            }
            Self::Ascii(s) => s.as_bytes().get(idx).map(|&b| u16::from(b)),
            Self::Utf16(u) => u.get(idx).copied(),
        }
    }

    /// ECMA-262 11.1.4 `CodePointAt(string, position)`.
    pub fn code_point_at(&self, idx: usize) -> Option<u32> {
        let first = self.code_unit_at(idx)?;
        if (0xD800..=0xDBFF).contains(&first)
            && let Some(second) = self.code_unit_at(idx + 1)
            && (0xDC00..=0xDFFF).contains(&second)
        {
            let cp =
                0x1_0000 + (((u32::from(first) - 0xD800) << 10) | (u32::from(second) - 0xDC00));
            return Some(cp);
        }
        Some(u32::from(first))
    }

    /// Returns `(code_point_string, units_consumed)` for `StringIterator` (ECMA-262 22.1.5.2.1).
    pub fn next_iter_element(&self, idx: usize) -> Option<(Self, usize)> {
        let first = self.code_unit_at(idx)?;
        if (0xD800..=0xDBFF).contains(&first)
            && let Some(second) = self.code_unit_at(idx + 1)
            && (0xDC00..=0xDFFF).contains(&second)
        {
            return Some((Self::Utf16(vec![first, second]), 2));
        }
        Some((Self::from_code_unit(first), 1))
    }

    pub fn slice_u16(&self, start: usize, end: usize) -> Self {
        let len = self.utf16_len();
        let s = start.min(len);
        let e = end.min(len);
        if s >= e {
            return Self::empty();
        }
        if let Some(bytes) = self.as_ascii_bytes() {
            Self::from_ascii_bytes(&bytes[s..e])
        } else if let Self::Utf16(u) = self {
            Self::from_utf16(u[s..e].to_vec())
        } else {
            unreachable!()
        }
    }

    /// Returns `(data_ptr, utf16_len, is_utf16)` for `#[repr(C)] StringArenaSlot`
    /// inline `String.length` and `String.prototype.charCodeAt` fast paths.
    #[inline]
    pub fn raw_header(&self) -> (usize, u32, u8) {
        match self {
            Self::InlineAscii { len, buf } => (buf.as_ptr() as usize, u32::from(*len), 0),
            Self::Ascii(s) => (s.as_ptr() as usize, s.len() as u32, 0),
            Self::Utf16(u) => (u.as_ptr() as usize, u.len() as u32, 1),
        }
    }

    /// Concatenates two pure-ASCII byte slices, keeping inline when `total <= INLINE_ASCII_MAX`.
    #[inline]
    fn concat_ascii_pair(a: &[u8], b: &[u8]) -> Self {
        let total = a.len() + b.len();
        if total <= INLINE_ASCII_MAX {
            let mut buf = [0u8; INLINE_ASCII_MAX];
            buf[..a.len()].copy_from_slice(a);
            buf[a.len()..total].copy_from_slice(b);
            Self::InlineAscii {
                len: total as u8,
                buf,
            }
        } else {
            let mut out = Vec::with_capacity(total);
            out.extend_from_slice(a);
            out.extend_from_slice(b);
            // SAFETY: both slices are guaranteed pure ASCII (`< 0x80`).
            Self::Ascii(unsafe { String::from_utf8_unchecked(out) })
        }
    }

    /// Concatenates an ASCII `&str` suffix without allocating a temporary `JsString`.
    #[inline]
    pub fn concat_ascii_str(&self, rhs: &str) -> Self {
        debug_assert!(rhs.is_ascii());
        if rhs.is_empty() {
            return self.clone();
        }
        if let Some(a) = self.as_ascii_bytes() {
            Self::concat_ascii_pair(a, rhs.as_bytes())
        } else if let Self::Utf16(u) = self {
            let mut out = Vec::with_capacity(u.len() + rhs.len());
            out.extend_from_slice(u);
            out.extend(rhs.bytes().map(u16::from));
            Self::Utf16(out)
        } else {
            unreachable!()
        }
    }

    /// Prepends an ASCII `&str` prefix without allocating a temporary `JsString`.
    #[inline]
    pub fn prepend_ascii_str(lhs: &str, rhs: &Self) -> Self {
        debug_assert!(lhs.is_ascii());
        if lhs.is_empty() {
            return rhs.clone();
        }
        if let Some(b) = rhs.as_ascii_bytes() {
            Self::concat_ascii_pair(lhs.as_bytes(), b)
        } else if let Self::Utf16(u) = rhs {
            let mut out = Vec::with_capacity(lhs.len() + u.len());
            out.extend(lhs.bytes().map(u16::from));
            out.extend_from_slice(u);
            Self::Utf16(out)
        } else {
            unreachable!()
        }
    }

    pub fn concat(&self, other: &Self) -> Self {
        if self.is_empty() {
            return other.clone();
        }
        if other.is_empty() {
            return self.clone();
        }
        if let (Some(a), Some(b)) = (self.as_ascii_bytes(), other.as_ascii_bytes()) {
            Self::concat_ascii_pair(a, b)
        } else {
            let mut out = Vec::with_capacity(self.utf16_len() + other.utf16_len());
            self.push_units_to(&mut out);
            other.push_units_to(&mut out);
            Self::Utf16(out)
        }
    }

    #[inline]
    pub fn push_units_to(&self, out: &mut Vec<u16>) {
        if let Some(bytes) = self.as_ascii_bytes() {
            out.extend(bytes.iter().map(|&b| u16::from(b)));
        } else if let Self::Utf16(u) = self {
            out.extend_from_slice(u);
        }
    }

    pub fn to_utf16_vec(&self) -> Vec<u16> {
        if let Some(bytes) = self.as_ascii_bytes() {
            bytes.iter().map(|&b| u16::from(b)).collect()
        } else if let Self::Utf16(u) = self {
            u.clone()
        } else {
            unreachable!()
        }
    }

    pub fn to_rust_string_lossy(&self) -> String {
        if let Some(s) = self.as_ascii_str() {
            s.to_owned()
        } else if let Self::Utf16(u) = self {
            String::from_utf16_lossy(u)
        } else {
            unreachable!()
        }
    }

    /// Encodes `self` into an unambiguous key string for the property interner:
    /// Encodes this WTF-16 string into canonical WTF-8 bytes.
    ///
    /// Valid UTF-8 sequences are encoded identically to standard UTF-8; unpaired
    /// surrogates (`0xD800..=0xDFFF`) use their unique 3-byte CESU-8/WTF-8
    /// representation so every WTF-16 string maps bijectively without collisions.
    pub fn to_wtf8_bytes(&self) -> Vec<u8> {
        if let Some(bytes) = self.as_ascii_bytes() {
            return bytes.to_vec();
        }
        let Self::Utf16(u) = self else { unreachable!() };
        let mut out = Vec::with_capacity(u.len() * 2);
        let mut i = 0;
        while i < u.len() {
            let c = u[i];
            if (0xD800..=0xDBFF).contains(&c)
                && i + 1 < u.len()
                && (0xDC00..=0xDFFF).contains(&u[i + 1])
            {
                let cp =
                    0x1_0000 + (((u32::from(c) - 0xD800) << 10) | (u32::from(u[i + 1]) - 0xDC00));
                let mut buf = [0u8; 4];
                if let Some(ch) = char::from_u32(cp) {
                    out.extend_from_slice(ch.encode_utf8(&mut buf).as_bytes());
                }
                i += 2;
            } else if c < 0x80 {
                out.push(c as u8);
                i += 1;
            } else if c < 0x800 {
                out.push(0xC0 | ((c >> 6) as u8));
                out.push(0x80 | ((c & 0x3F) as u8));
                i += 1;
            } else {
                out.push(0xE0 | ((c >> 12) as u8));
                out.push(0x80 | (((c >> 6) & 0x3F) as u8));
                out.push(0x80 | ((c & 0x3F) as u8));
                i += 1;
            }
        }
        out
    }

    /// Decodes canonical WTF-8 bytes losslessly back into a [`JsString`].
    pub fn from_wtf8_bytes(bytes: &[u8]) -> Self {
        if bytes.is_ascii() {
            return Self::from_ascii_bytes(bytes);
        }
        let mut units = Vec::with_capacity(bytes.len());
        let mut i = 0;
        while i < bytes.len() {
            let b0 = bytes[i];
            if b0 < 0x80 {
                units.push(u16::from(b0));
                i += 1;
            } else if (b0 & 0xE0) == 0xC0 && i + 1 < bytes.len() {
                let cp = ((u32::from(b0 & 0x1F)) << 6) | u32::from(bytes[i + 1] & 0x3F);
                units.push(cp as u16);
                i += 2;
            } else if (b0 & 0xF0) == 0xE0 && i + 2 < bytes.len() {
                let cp = ((u32::from(b0 & 0x0F)) << 12)
                    | ((u32::from(bytes[i + 1] & 0x3F)) << 6)
                    | u32::from(bytes[i + 2] & 0x3F);
                units.push(cp as u16);
                i += 3;
            } else if (b0 & 0xF8) == 0xF0 && i + 3 < bytes.len() {
                let cp = ((u32::from(b0 & 0x07)) << 18)
                    | ((u32::from(bytes[i + 1] & 0x3F)) << 12)
                    | ((u32::from(bytes[i + 2] & 0x3F)) << 6)
                    | u32::from(bytes[i + 3] & 0x3F);
                if let Some(v) = cp.checked_sub(0x1_0000) {
                    units.push((0xD800 + (v >> 10)) as u16);
                    units.push((0xDC00 + (v & 0x3FF)) as u16);
                } else {
                    units.push(0xFFFD);
                }
                i += 4;
            } else {
                units.push(0xFFFD);
                i += 1;
            }
        }
        Self::from_utf16(units)
    }

    /// Converts to a lossy Rust UTF-8 string (replacing lone surrogates with U+FFFD)
    /// for non-key contexts such as diagnostics or RegExp identifier names.
    pub fn to_property_key_string(&self) -> String {
        self.to_rust_string_lossy()
    }

    pub fn index_of_u16(&self, needle: &Self, from: usize) -> Option<usize> {
        let h_len = self.utf16_len();
        let n_len = needle.utf16_len();
        if n_len == 0 {
            return Some(from.min(h_len));
        }
        if from > h_len || n_len > h_len - from {
            return None;
        }
        if let (Some(h), Some(n)) = (self.as_ascii_str(), needle.as_ascii_str()) {
            return h[from..].find(n).map(|p| from + p);
        }
        let end = h_len - n_len;
        let first = needle.code_unit_at(0).unwrap();
        for pos in from..=end {
            if self.code_unit_at(pos) == Some(first) {
                let mut matched = true;
                for j in 1..n_len {
                    if self.code_unit_at(pos + j) != needle.code_unit_at(j) {
                        matched = false;
                        break;
                    }
                }
                if matched {
                    return Some(pos);
                }
            }
        }
        None
    }

    pub fn last_index_of_u16(&self, needle: &Self, max_pos: usize) -> Option<usize> {
        let h_len = self.utf16_len();
        let n_len = needle.utf16_len();
        if n_len > h_len {
            return None;
        }
        let start = max_pos.min(h_len - n_len);
        if n_len == 0 {
            return Some(start);
        }
        if let (Some(h), Some(n)) = (self.as_ascii_str(), needle.as_ascii_str()) {
            return h[..start + n_len].rfind(n);
        }
        let first = needle.code_unit_at(0).unwrap();
        for pos in (0..=start).rev() {
            if self.code_unit_at(pos) == Some(first) {
                let mut matched = true;
                for j in 1..n_len {
                    if self.code_unit_at(pos + j) != needle.code_unit_at(j) {
                        matched = false;
                        break;
                    }
                }
                if matched {
                    return Some(pos);
                }
            }
        }
        None
    }

    pub fn starts_with_u16(&self, needle: &Self, pos: usize) -> bool {
        let h_len = self.utf16_len();
        let n_len = needle.utf16_len();
        if pos > h_len || n_len > h_len - pos {
            return false;
        }
        if let (Some(h), Some(n)) = (self.as_ascii_bytes(), needle.as_ascii_bytes()) {
            return h[pos..pos + n_len] == *n;
        }
        for j in 0..n_len {
            if self.code_unit_at(pos + j) != needle.code_unit_at(j) {
                return false;
            }
        }
        true
    }

    pub fn ends_with_u16(&self, needle: &Self, end_pos: usize) -> bool {
        let end = end_pos.min(self.utf16_len());
        let n_len = needle.utf16_len();
        if n_len > end {
            return false;
        }
        self.starts_with_u16(needle, end - n_len)
    }

    /// 64-bit FNV-1a hash over UTF-16 code units (identical for `Ascii` and `Utf16`).
    #[inline]
    pub fn hash_fnv1a(&self) -> u64 {
        let mut h = 0xcbf2_9ce4_8422_2325u64;
        if let Some(bytes) = self.as_ascii_bytes() {
            for &b in bytes {
                h ^= u64::from(b);
                h = h.wrapping_mul(0x0000_0100_0000_01b3);
            }
        } else if let Self::Utf16(u) = self {
            for &cu in u {
                h ^= u64::from(cu);
                h = h.wrapping_mul(0x0000_0100_0000_01b3);
            }
        }
        h
    }

    /// ES2019 well-formed `QuoteJSONString`: escapes control chars, quotes,
    /// backslashes, and unpaired UTF-16 surrogates (`\ud800`..`\udfff`).
    pub fn write_json_quoted(&self, out: &mut String) {
        if let Some(s) = self.as_ascii_str() {
            write_json_quoted_ascii(s, out);
            return;
        }
        let Self::Utf16(u) = self else { unreachable!() };
        out.push('"');
        let mut i = 0;
        while i < u.len() {
            let cu = u[i];
            if cu < 0x80 {
                write_json_ascii_byte(cu as u8, out);
                i += 1;
            } else if (0xD800..=0xDBFF).contains(&cu) {
                if i + 1 < u.len() && (0xDC00..=0xDFFF).contains(&u[i + 1]) {
                    let cp = 0x1_0000
                        + (((u32::from(cu) - 0xD800) << 10) | (u32::from(u[i + 1]) - 0xDC00));
                    out.push(char::from_u32(cp).unwrap_or('\u{FFFD}'));
                    i += 2;
                } else {
                    write_json_u16_escape(cu, out);
                    i += 1;
                }
            } else if (0xDC00..=0xDFFF).contains(&cu) {
                write_json_u16_escape(cu, out);
                i += 1;
            } else {
                out.push(char::from_u32(u32::from(cu)).unwrap_or('\u{FFFD}'));
                i += 1;
            }
        }
        out.push('"');
    }
}

/// Fast-path `QuoteJSONString` for pure-ASCII strings: copies clean runs in
/// bulk via `push_str` instead of per-character pushes.
pub fn write_json_quoted_ascii(s: &str, out: &mut String) {
    out.push('"');
    let bytes = s.as_bytes();
    let mut run_start = 0;
    for (i, &b) in bytes.iter().enumerate() {
        if b < 0x20 || b == b'"' || b == b'\\' {
            if run_start < i {
                out.push_str(&s[run_start..i]);
            }
            write_json_ascii_byte(b, out);
            run_start = i + 1;
        }
    }
    if run_start < bytes.len() {
        out.push_str(&s[run_start..]);
    }
    out.push('"');
}

fn write_json_ascii_byte(b: u8, out: &mut String) {
    match b {
        b'"' => out.push_str("\\\""),
        b'\\' => out.push_str("\\\\"),
        0x08 => out.push_str("\\b"),
        0x0C => out.push_str("\\f"),
        b'\n' => out.push_str("\\n"),
        b'\r' => out.push_str("\\r"),
        b'\t' => out.push_str("\\t"),
        0x00..=0x1F => write_json_u16_escape(u16::from(b), out),
        _ => out.push(b as char),
    }
}

fn write_json_u16_escape(cu: u16, out: &mut String) {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    out.push_str("\\u");
    out.push(HEX[((cu >> 12) & 0xF) as usize] as char);
    out.push(HEX[((cu >> 8) & 0xF) as usize] as char);
    out.push(HEX[((cu >> 4) & 0xF) as usize] as char);
    out.push(HEX[(cu & 0xF) as usize] as char);
}

impl PartialEq for JsString {
    fn eq(&self, other: &Self) -> bool {
        if self.utf16_len() != other.utf16_len() {
            return false;
        }
        match (self.as_ascii_bytes(), other.as_ascii_bytes()) {
            (Some(a), Some(b)) => a == b,
            (Some(a), None) => {
                let Self::Utf16(b) = other else {
                    unreachable!()
                };
                a.iter()
                    .copied()
                    .zip(b.iter().copied())
                    .all(|(x, y)| u16::from(x) == y)
            }
            (None, Some(b)) => {
                let Self::Utf16(a) = self else { unreachable!() };
                a.iter()
                    .copied()
                    .zip(b.iter().copied())
                    .all(|(x, y)| x == u16::from(y))
            }
            (None, None) => {
                let (Self::Utf16(a), Self::Utf16(b)) = (self, other) else {
                    unreachable!()
                };
                a == b
            }
        }
    }
}

impl Eq for JsString {}

impl PartialEq<str> for JsString {
    fn eq(&self, other: &str) -> bool {
        if let Some(a) = self.as_ascii_str() {
            a == other
        } else if let Self::Utf16(u) = self {
            let mut it = other.encode_utf16();
            for &cu in u {
                if it.next() != Some(cu) {
                    return false;
                }
            }
            it.next().is_none()
        } else {
            unreachable!()
        }
    }
}

impl PartialEq<&str> for JsString {
    fn eq(&self, other: &&str) -> bool {
        *self == **other
    }
}

impl PartialOrd for JsString {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl Ord for JsString {
    fn cmp(&self, other: &Self) -> Ordering {
        match (self.as_ascii_bytes(), other.as_ascii_bytes()) {
            (Some(a), Some(b)) => a.cmp(b),
            (Some(a), None) => {
                let Self::Utf16(b) = other else {
                    unreachable!()
                };
                for (&x, &y) in a.iter().zip(b.iter()) {
                    let ord = u16::from(x).cmp(&y);
                    if ord != Ordering::Equal {
                        return ord;
                    }
                }
                a.len().cmp(&b.len())
            }
            (None, Some(b)) => {
                let Self::Utf16(a) = self else { unreachable!() };
                for (&x, &y) in a.iter().zip(b.iter()) {
                    let ord = x.cmp(&u16::from(y));
                    if ord != Ordering::Equal {
                        return ord;
                    }
                }
                a.len().cmp(&b.len())
            }
            (None, None) => {
                let (Self::Utf16(a), Self::Utf16(b)) = (self, other) else {
                    unreachable!()
                };
                a.cmp(b)
            }
        }
    }
}

impl std::hash::Hash for JsString {
    #[inline]
    fn hash<H: std::hash::Hasher>(&self, state: &mut H) {
        // Hash length + UTF-16 code units identically across InlineAscii, Ascii, and Utf16
        // so `a == b => hash(a) == hash(b)` holds unconditionally.
        self.utf16_len().hash(state);
        if let Some(bytes) = self.as_ascii_bytes() {
            for &b in bytes {
                u16::from(b).hash(state);
            }
        } else if let Self::Utf16(units) = self {
            for &u in units {
                u.hash(state);
            }
        }
    }
}

impl From<String> for JsString {
    #[inline]
    fn from(s: String) -> Self {
        Self::from_rust(s)
    }
}

impl From<&str> for JsString {
    #[inline]
    fn from(s: &str) -> Self {
        Self::from_str_slice(s)
    }
}

#[cfg(test)]
mod tests {
    use super::{INLINE_ASCII_MAX, JsString};
    use std::collections::hash_map::DefaultHasher;
    use std::hash::{Hash, Hasher};

    fn hash_of(s: &JsString) -> u64 {
        let mut h = DefaultHasher::new();
        s.hash(&mut h);
        h.finish()
    }

    #[test]
    fn inline_ascii_boundary_equality_ordering_and_hashing() {
        let s30 = "a".repeat(INLINE_ASCII_MAX);
        let s31 = "a".repeat(INLINE_ASCII_MAX + 1);
        let inl = JsString::from_str_slice(&s30);
        let heap = JsString::Ascii(s30.clone());
        let u16s = JsString::Utf16(s30.bytes().map(u16::from).collect());
        let long = JsString::from_str_slice(&s31);

        assert!(matches!(inl, JsString::InlineAscii { len: 30, .. }));
        assert!(matches!(long, JsString::Ascii(_)));
        assert_eq!(inl, heap);
        assert_eq!(inl, u16s);
        assert_eq!(inl, s30.as_str());
        assert_eq!(hash_of(&inl), hash_of(&heap));
        assert_eq!(hash_of(&inl), hash_of(&u16s));
        assert_eq!(inl.hash_fnv1a(), heap.hash_fnv1a());
        assert_eq!(inl.hash_fnv1a(), u16s.hash_fnv1a());
        assert!(inl < long);

        let cat_inl = JsString::from_str_slice("sho-bench-").concat_ascii_str("255");
        assert!(matches!(cat_inl, JsString::InlineAscii { len: 13, .. }));
        assert_eq!(cat_inl.as_ascii_str(), Some("sho-bench-255"));
        assert_eq!(cat_inl.slice_u16(4, 9).as_ascii_str(), Some("bench"));
        assert_eq!(
            cat_inl.index_of_u16(&JsString::from_str_slice("bench"), 0),
            Some(4)
        );
        let cat_long = inl.concat_ascii_str("z");
        assert!(matches!(cat_long, JsString::Ascii(_)));
        assert_eq!(cat_long.utf16_len(), INLINE_ASCII_MAX + 1);
    }
}
