//! ECMAScript WTF-16 string representation (`JsString`).
//!
//! Stores pure-ASCII strings compactly as UTF-8 `String` (`1` byte per code
//! unit) and non-ASCII or lone-surrogate strings losslessly as `Vec<u16>`,
//! providing O(1) UTF-16 `.length`, O(1) code-unit indexing, exact UTF-16
//! lexicographic ordering, and ES2019 well-formed JSON escaping.

use std::cmp::Ordering;

/// Heap-stored ECMAScript string value.
#[derive(Clone, Debug)]
pub enum JsString {
    /// Compact fast path: every byte is `< 0x80` (identical to UTF-16 code units).
    Ascii(String),
    /// Exact WTF-16 code units (may contain astral surrogate pairs or lone surrogates).
    Utf16(Vec<u16>),
}

impl JsString {
    #[inline]
    pub fn empty() -> Self {
        Self::Ascii(String::new())
    }

    #[inline]
    pub fn from_rust(s: String) -> Self {
        if s.is_ascii() {
            Self::Ascii(s)
        } else {
            Self::Utf16(s.encode_utf16().collect())
        }
    }

    #[inline]
    pub fn from_str_slice(s: &str) -> Self {
        if s.is_ascii() {
            Self::Ascii(s.to_owned())
        } else {
            Self::Utf16(s.encode_utf16().collect())
        }
    }

    pub fn from_utf16(units: Vec<u16>) -> Self {
        if units.iter().all(|&u| u < 0x80) {
            let mut s = String::with_capacity(units.len());
            for u in units {
                s.push(u as u8 as char);
            }
            Self::Ascii(s)
        } else {
            Self::Utf16(units)
        }
    }

    #[inline]
    pub fn from_code_unit(u: u16) -> Self {
        if u < 0x80 {
            let mut s = String::with_capacity(1);
            s.push(u as u8 as char);
            Self::Ascii(s)
        } else {
            Self::Utf16(vec![u])
        }
    }

    pub fn from_code_point(cp: u32) -> Self {
        if cp < 0x80 {
            let mut s = String::with_capacity(1);
            s.push(cp as u8 as char);
            Self::Ascii(s)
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
        matches!(self, Self::Ascii(_))
    }

    #[inline]
    pub fn utf16_len(&self) -> usize {
        match self {
            Self::Ascii(s) => s.len(),
            Self::Utf16(u) => u.len(),
        }
    }

    #[inline]
    pub fn as_ascii_str(&self) -> Option<&str> {
        match self {
            Self::Ascii(s) => Some(s.as_str()),
            Self::Utf16(_) => None,
        }
    }

    #[inline]
    pub fn code_unit_at(&self, idx: usize) -> Option<u16> {
        match self {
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
        match self {
            Self::Ascii(st) => Self::Ascii(st[s..e].to_owned()),
            Self::Utf16(u) => Self::from_utf16(u[s..e].to_vec()),
        }
    }

    /// Returns `(data_ptr, utf16_len, is_utf16)` for `#[repr(C)] StringArenaSlot`
    /// inline `String.length` and `String.prototype.charCodeAt` fast paths.
    #[inline]
    pub fn raw_header(&self) -> (u32, u32, u8) {
        match self {
            Self::Ascii(s) => (s.as_ptr() as usize as u32, s.len() as u32, 0),
            Self::Utf16(u) => (u.as_ptr() as usize as u32, u.len() as u32, 1),
        }
    }

    /// Concatenates an ASCII `&str` suffix without allocating a temporary `JsString`.
    #[inline]
    pub fn concat_ascii_str(&self, rhs: &str) -> Self {
        debug_assert!(rhs.is_ascii());
        if rhs.is_empty() {
            return self.clone();
        }
        match self {
            Self::Ascii(a) => {
                let mut out = String::with_capacity(a.len() + rhs.len());
                out.push_str(a);
                out.push_str(rhs);
                Self::Ascii(out)
            }
            Self::Utf16(u) => {
                let mut out = Vec::with_capacity(u.len() + rhs.len());
                out.extend_from_slice(u);
                out.extend(rhs.bytes().map(u16::from));
                Self::Utf16(out)
            }
        }
    }

    /// Prepends an ASCII `&str` prefix without allocating a temporary `JsString`.
    #[inline]
    pub fn prepend_ascii_str(lhs: &str, rhs: &Self) -> Self {
        debug_assert!(lhs.is_ascii());
        if lhs.is_empty() {
            return rhs.clone();
        }
        match rhs {
            Self::Ascii(b) => {
                let mut out = String::with_capacity(lhs.len() + b.len());
                out.push_str(lhs);
                out.push_str(b);
                Self::Ascii(out)
            }
            Self::Utf16(u) => {
                let mut out = Vec::with_capacity(lhs.len() + u.len());
                out.extend(lhs.bytes().map(u16::from));
                out.extend_from_slice(u);
                Self::Utf16(out)
            }
        }
    }

    pub fn concat(&self, other: &Self) -> Self {
        if self.is_empty() {
            return other.clone();
        }
        if other.is_empty() {
            return self.clone();
        }
        match (self, other) {
            (Self::Ascii(a), Self::Ascii(b)) => {
                let mut out = String::with_capacity(a.len() + b.len());
                out.push_str(a);
                out.push_str(b);
                Self::Ascii(out)
            }
            _ => {
                let mut out = Vec::with_capacity(self.utf16_len() + other.utf16_len());
                self.push_units_to(&mut out);
                other.push_units_to(&mut out);
                Self::Utf16(out)
            }
        }
    }

    #[inline]
    pub fn push_units_to(&self, out: &mut Vec<u16>) {
        match self {
            Self::Ascii(s) => out.extend(s.bytes().map(u16::from)),
            Self::Utf16(u) => out.extend_from_slice(u),
        }
    }

    pub fn to_utf16_vec(&self) -> Vec<u16> {
        match self {
            Self::Ascii(s) => s.bytes().map(u16::from).collect(),
            Self::Utf16(u) => u.clone(),
        }
    }

    pub fn to_rust_string_lossy(&self) -> String {
        match self {
            Self::Ascii(s) => s.clone(),
            Self::Utf16(u) => String::from_utf16_lossy(u),
        }
    }

    /// Encodes `self` into an unambiguous key string for the property interner:
    /// Encodes this WTF-16 string into canonical WTF-8 bytes.
    ///
    /// Valid UTF-8 sequences are encoded identically to standard UTF-8; unpaired
    /// surrogates (`0xD800..=0xDFFF`) use their unique 3-byte CESU-8/WTF-8
    /// representation so every WTF-16 string maps bijectively without collisions.
    pub fn to_wtf8_bytes(&self) -> Vec<u8> {
        match self {
            Self::Ascii(s) => s.as_bytes().to_vec(),
            Self::Utf16(u) => {
                let mut out = Vec::with_capacity(u.len() * 2);
                let mut i = 0;
                while i < u.len() {
                    let c = u[i];
                    if (0xD800..=0xDBFF).contains(&c)
                        && i + 1 < u.len()
                        && (0xDC00..=0xDFFF).contains(&u[i + 1])
                    {
                        let cp = 0x1_0000
                            + (((u32::from(c) - 0xD800) << 10) | (u32::from(u[i + 1]) - 0xDC00));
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
        }
    }

    /// Decodes canonical WTF-8 bytes losslessly back into a [`JsString`].
    pub fn from_wtf8_bytes(bytes: &[u8]) -> Self {
        if bytes.is_ascii() {
            return Self::Ascii(String::from_utf8(bytes.to_vec()).unwrap_or_default());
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
        if let (Self::Ascii(h), Self::Ascii(n)) = (self, needle) {
            return h[from..].find(n.as_str()).map(|p| from + p);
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
        if let (Self::Ascii(h), Self::Ascii(n)) = (self, needle) {
            return h[..start + n_len].rfind(n.as_str());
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
        if let (Self::Ascii(h), Self::Ascii(n)) = (self, needle) {
            return h.as_bytes()[pos..pos + n_len] == *n.as_bytes();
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
        match self {
            Self::Ascii(s) => {
                for &b in s.as_bytes() {
                    h ^= u64::from(b);
                    h = h.wrapping_mul(0x0000_0100_0000_01b3);
                }
            }
            Self::Utf16(u) => {
                for &cu in u {
                    h ^= u64::from(cu);
                    h = h.wrapping_mul(0x0000_0100_0000_01b3);
                }
            }
        }
        h
    }

    /// ES2019 well-formed `QuoteJSONString`: escapes control chars, quotes,
    /// backslashes, and unpaired UTF-16 surrogates (`\ud800`..`\udfff`).
    pub fn write_json_quoted(&self, out: &mut String) {
        match self {
            Self::Ascii(s) => write_json_quoted_ascii(s, out),
            Self::Utf16(u) => {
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
                                + (((u32::from(cu) - 0xD800) << 10)
                                    | (u32::from(u[i + 1]) - 0xDC00));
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
        match (self, other) {
            (Self::Ascii(a), Self::Ascii(b)) => a == b,
            (Self::Utf16(a), Self::Utf16(b)) => a == b,
            (Self::Ascii(a), Self::Utf16(b)) | (Self::Utf16(b), Self::Ascii(a)) => a
                .bytes()
                .zip(b.iter().copied())
                .all(|(x, y)| u16::from(x) == y),
        }
    }
}

impl Eq for JsString {}

impl PartialEq<str> for JsString {
    fn eq(&self, other: &str) -> bool {
        match self {
            Self::Ascii(a) => a == other,
            Self::Utf16(u) => {
                let mut it = other.encode_utf16();
                for &cu in u {
                    if it.next() != Some(cu) {
                        return false;
                    }
                }
                it.next().is_none()
            }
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
        match (self, other) {
            (Self::Ascii(a), Self::Ascii(b)) => a.as_bytes().cmp(b.as_bytes()),
            (Self::Utf16(a), Self::Utf16(b)) => a.cmp(b),
            (Self::Ascii(a), Self::Utf16(b)) => {
                for (&x, &y) in a.as_bytes().iter().zip(b.iter()) {
                    let ord = u16::from(x).cmp(&y);
                    if ord != Ordering::Equal {
                        return ord;
                    }
                }
                a.len().cmp(&b.len())
            }
            (Self::Utf16(a), Self::Ascii(b)) => {
                for (&x, &y) in a.iter().zip(b.as_bytes().iter()) {
                    let ord = x.cmp(&u16::from(y));
                    if ord != Ordering::Equal {
                        return ord;
                    }
                }
                a.len().cmp(&b.len())
            }
        }
    }
}

impl std::hash::Hash for JsString {
    #[inline]
    fn hash<H: std::hash::Hasher>(&self, state: &mut H) {
        // Hash length + UTF-16 code units identically across Ascii and Utf16
        // so `a == b => hash(a) == hash(b)` holds unconditionally.
        self.utf16_len().hash(state);
        match self {
            Self::Ascii(s) => {
                for &b in s.as_bytes() {
                    u16::from(b).hash(state);
                }
            }
            Self::Utf16(units) => {
                for &u in units {
                    u.hash(state);
                }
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
