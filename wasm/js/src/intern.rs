//! String interning table for ECMAScript property names and identifiers.
//!
//! Pre-interns well-known property names at deterministic [`SymId`] constants
//! so hot runtime paths (`length`, `prototype`, `constructor`, `toString`,
//! `valueOf`, `message`, `name`) avoid string hashing and comparisons.

use std::borrow::Cow;
use std::rc::Rc;

use crate::fxhash::FxHashMap;
use crate::js_string::JsString;
use crate::value::SymId;

pub const SYM_EMPTY: SymId = SymId(0);
pub const SYM_LENGTH: SymId = SymId(1);
pub const SYM_PROTOTYPE: SymId = SymId(2);
pub const SYM_CONSTRUCTOR: SymId = SymId(3);
pub const SYM_NAME: SymId = SymId(4);
pub const SYM_MESSAGE: SymId = SymId(5);
pub const SYM_TO_STRING: SymId = SymId(6);
pub const SYM_VALUE_OF: SymId = SymId(7);
pub const SYM_PROTO: SymId = SymId(8);
pub const SYM_VALUE: SymId = SymId(9);
pub const SYM_WRITABLE: SymId = SymId(10);
pub const SYM_ENUMERABLE: SymId = SymId(11);
pub const SYM_CONFIGURABLE: SymId = SymId(12);
pub const SYM_GET: SymId = SymId(13);
pub const SYM_SET: SymId = SymId(14);
pub const SYM_SIZE: SymId = SymId(15);
pub const SYM_TO_JSON: SymId = SymId(16);
pub const SYM_NEXT: SymId = SymId(17);
pub const SYM_DONE: SymId = SymId(18);
pub const SYM_RETURN: SymId = SymId(19);
pub const SYM_THROW: SymId = SymId(20);
pub const SYM_THEN: SymId = SymId(21);
pub const SYM_DESCRIPTION: SymId = SymId(22);
pub const SYM_LAST_INDEX: SymId = SymId(23);
pub const SYM_INDEX: SymId = SymId(24);
pub const SYM_INPUT: SymId = SymId(25);
pub const SYM_GROUPS: SymId = SymId(26);
pub const SYM_INDICES: SymId = SymId(27);
pub const SYM_FLAGS: SymId = SymId(28);
pub const SYM_SOURCE: SymId = SymId(29);
pub const SYM_EXEC: SymId = SymId(30);
pub const SYM_GLOBAL: SymId = SymId(31);
pub const SYM_IGNORE_CASE: SymId = SymId(32);
pub const SYM_MULTILINE: SymId = SymId(33);
pub const SYM_DOT_ALL: SymId = SymId(34);
pub const SYM_UNICODE: SymId = SymId(35);
pub const SYM_STICKY: SymId = SymId(36);
pub const SYM_HAS_INDICES: SymId = SymId(37);
pub const SYM_UNICODE_SETS: SymId = SymId(38);
pub const SYM_MATH: SymId = SymId(39);

/// Realm-stable well-known ES6 Symbol IDs (`JsValue::from_symbol(JS_SYM_*)`).
pub const JS_SYM_ITERATOR: u32 = 1;
pub const JS_SYM_TO_PRIMITIVE: u32 = 2;
pub const JS_SYM_TO_STRING_TAG: u32 = 3;
pub const JS_SYM_HAS_INSTANCE: u32 = 4;
pub const JS_SYM_IS_CONCAT_SPREADABLE: u32 = 5;
pub const JS_SYM_SPECIES: u32 = 6;
pub const JS_SYM_UNSCOPABLES: u32 = 7;
pub const JS_SYM_MATCH: u32 = 8;
pub const JS_SYM_MATCH_ALL: u32 = 9;
pub const JS_SYM_REPLACE: u32 = 10;
pub const JS_SYM_SEARCH: u32 = 11;
pub const JS_SYM_SPLIT: u32 = 12;
pub const JS_SYM_ASYNC_ITERATOR: u32 = 13;
pub const FIRST_USER_SYMBOL_ID: u32 = 14;

/// Well-known ES6 Symbol property keys (`SymId` with `SYMBOL_BIT` set).
pub const SYM_WK_ITERATOR: SymId = SymId::from_js_symbol(JS_SYM_ITERATOR);
pub const SYM_WK_TO_PRIMITIVE: SymId = SymId::from_js_symbol(JS_SYM_TO_PRIMITIVE);
pub const SYM_WK_TO_STRING_TAG: SymId = SymId::from_js_symbol(JS_SYM_TO_STRING_TAG);
pub const SYM_WK_HAS_INSTANCE: SymId = SymId::from_js_symbol(JS_SYM_HAS_INSTANCE);
pub const SYM_WK_IS_CONCAT_SPREADABLE: SymId = SymId::from_js_symbol(JS_SYM_IS_CONCAT_SPREADABLE);
pub const SYM_WK_SPECIES: SymId = SymId::from_js_symbol(JS_SYM_SPECIES);
pub const SYM_WK_MATCH: SymId = SymId::from_js_symbol(JS_SYM_MATCH);
pub const SYM_WK_MATCH_ALL: SymId = SymId::from_js_symbol(JS_SYM_MATCH_ALL);
pub const SYM_WK_REPLACE: SymId = SymId::from_js_symbol(JS_SYM_REPLACE);
pub const SYM_WK_SEARCH: SymId = SymId::from_js_symbol(JS_SYM_SEARCH);
pub const SYM_WK_SPLIT: SymId = SymId::from_js_symbol(JS_SYM_SPLIT);
pub const SYM_WK_ASYNC_ITERATOR: SymId = SymId::from_js_symbol(JS_SYM_ASYNC_ITERATOR);

pub const WELL_KNOWN_SYMBOLS: &[(u32, &str, &str)] = &[
    (JS_SYM_ITERATOR, "iterator", "Symbol.iterator"),
    (JS_SYM_TO_PRIMITIVE, "toPrimitive", "Symbol.toPrimitive"),
    (JS_SYM_TO_STRING_TAG, "toStringTag", "Symbol.toStringTag"),
    (JS_SYM_HAS_INSTANCE, "hasInstance", "Symbol.hasInstance"),
    (
        JS_SYM_IS_CONCAT_SPREADABLE,
        "isConcatSpreadable",
        "Symbol.isConcatSpreadable",
    ),
    (JS_SYM_SPECIES, "species", "Symbol.species"),
    (JS_SYM_UNSCOPABLES, "unscopables", "Symbol.unscopables"),
    (JS_SYM_MATCH, "match", "Symbol.match"),
    (JS_SYM_MATCH_ALL, "matchAll", "Symbol.matchAll"),
    (JS_SYM_REPLACE, "replace", "Symbol.replace"),
    (JS_SYM_SEARCH, "search", "Symbol.search"),
    (JS_SYM_SPLIT, "split", "Symbol.split"),
    (
        JS_SYM_ASYNC_ITERATOR,
        "asyncIterator",
        "Symbol.asyncIterator",
    ),
];

const WELL_KNOWN: &[&str] = &[
    "",
    "length",
    "prototype",
    "constructor",
    "name",
    "message",
    "toString",
    "valueOf",
    "__proto__",
    "value",
    "writable",
    "enumerable",
    "configurable",
    "get",
    "set",
    "size",
    "toJSON",
    "next",
    "done",
    "return",
    "throw",
    "then",
    "description",
    "lastIndex",
    "index",
    "input",
    "groups",
    "indices",
    "flags",
    "source",
    "exec",
    "global",
    "ignoreCase",
    "multiline",
    "dotAll",
    "unicode",
    "sticky",
    "hasIndices",
    "unicodeSets",
    "Math",
];

/// Arena-backed string interner mapping canonical WTF-8 bytes (UTF-8 superset
/// preserving lone UTF-16 surrogates losslessly) to dense [`SymId`]s.
pub struct Interner {
    entries: Vec<Rc<[u8]>>,
    /// Cached canonical ECMAScript array index (`< 2^32 - 1`), or `u32::MAX` if not an index.
    array_indices: Vec<u32>,
    map: FxHashMap<Rc<[u8]>, SymId>,
}

impl Default for Interner {
    fn default() -> Self {
        Self::new()
    }
}

impl Interner {
    pub fn new() -> Self {
        let mut this = Self {
            entries: Vec::with_capacity(256),
            array_indices: Vec::with_capacity(256),
            map: FxHashMap::with_capacity_and_hasher(256, Default::default()),
        };
        for &s in WELL_KNOWN {
            this.intern(s);
        }
        debug_assert_eq!(this.get(SYM_LENGTH), "length");
        debug_assert_eq!(this.get(SYM_DESCRIPTION), "description");
        debug_assert_eq!(this.get(SYM_HAS_INDICES), "hasIndices");
        this
    }

    /// Looks up UTF-8 string `s` without inserting into the interner.
    #[inline]
    pub fn lookup(&self, s: &str) -> Option<SymId> {
        self.map.get(s.as_bytes()).copied()
    }

    /// Looks up decimal integer index `idx` without allocating or interning.
    #[inline]
    pub fn lookup_usize(&self, idx: usize) -> Option<SymId> {
        let mut buf = [0u8; 20];
        let mut n = idx;
        let mut pos = buf.len();
        if n == 0 {
            pos -= 1;
            buf[pos] = b'0';
        } else {
            while n > 0 {
                pos -= 1;
                buf[pos] = b'0' + (n % 10) as u8;
                n /= 10;
            }
        }
        self.map.get(&buf[pos..]).copied()
    }

    /// Interns UTF-8 string `s` and returns its unique [`SymId`].
    pub fn intern(&mut self, s: &str) -> SymId {
        let bytes = s.as_bytes();
        if let Some(&id) = self.map.get(bytes) {
            return id;
        }
        let id = SymId(self.entries.len() as u32);
        debug_assert!(!id.is_symbol());
        let rc: Rc<[u8]> = Rc::from(bytes);
        self.entries.push(Rc::clone(&rc));
        self.array_indices.push(
            crate::value::parse_array_index_str(s).map_or(u32::MAX, |n| n as u32),
        );
        self.map.insert(rc, id);
        id
    }

    /// Losslessly interns a WTF-16 [`JsString`] (preserving lone surrogates) and
    /// returns its unique [`SymId`].
    pub fn intern_js_string(&mut self, s: &JsString) -> SymId {
        if let Some(ascii) = s.as_ascii_str() {
            return self.intern(ascii);
        }
        let wtf8 = s.to_wtf8_bytes();
        if let Some(&id) = self.map.get(wtf8.as_slice()) {
            return id;
        }
        let id = SymId(self.entries.len() as u32);
        debug_assert!(!id.is_symbol());
        let rc: Rc<[u8]> = Rc::from(wtf8.into_boxed_slice());
        self.entries.push(Rc::clone(&rc));
        self.array_indices.push(u32::MAX);
        self.map.insert(rc, id);
        id
    }

    /// O(1) lookup of the canonical ECMAScript array index (`< 2^32 - 1`) for
    /// interned property key `id`, or `None` for non-indices and ES6 Symbols.
    #[inline]
    pub fn array_index(&self, id: SymId) -> Option<usize> {
        if id.is_symbol() {
            return None;
        }
        let v = *self.array_indices.get(id.0 as usize)?;
        (v != u32::MAX).then_some(v as usize)
    }

    /// Losslessly decodes string `id` back into a WTF-16 [`JsString`].
    pub fn get_js_string(&self, id: SymId) -> JsString {
        debug_assert!(!id.is_symbol());
        JsString::from_wtf8_bytes(&self.entries[id.0 as usize])
    }

    /// Losslessly decodes `id` if it is a string property key, returning `None`
    /// for ES6 Symbol keys.
    pub fn try_get_js_string(&self, id: SymId) -> Option<JsString> {
        if id.is_symbol() {
            None
        } else {
            self.entries
                .get(id.0 as usize)
                .map(|b| JsString::from_wtf8_bytes(b))
        }
    }

    /// Returns the raw WTF-8 bytes for non-symbol `id`.
    #[inline]
    pub fn raw_bytes(&self, id: SymId) -> &[u8] {
        debug_assert!(!id.is_symbol());
        &self.entries[id.0 as usize]
    }

    /// Resolves string `id` to a Rust UTF-8 string (borrowing when valid UTF-8,
    /// lossily decoding lone surrogates for diagnostic messages).
    #[inline]
    pub fn get(&self, id: SymId) -> Cow<'_, str> {
        debug_assert!(!id.is_symbol());
        let bytes = &self.entries[id.0 as usize];
        match std::str::from_utf8(bytes) {
            Ok(s) => Cow::Borrowed(s),
            Err(_) => Cow::Owned(JsString::from_wtf8_bytes(bytes).to_rust_string_lossy()),
        }
    }

    /// Resolves `id` if it is a valid UTF-8 string property key (used for ASCII
    /// array-index fast paths); returns `None` for ES6 Symbol keys or lone-surrogate keys.
    #[inline]
    pub fn try_get(&self, id: SymId) -> Option<&str> {
        if id.is_symbol() {
            None
        } else {
            self.entries
                .get(id.0 as usize)
                .and_then(|b| std::str::from_utf8(b).ok())
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn interner_caches_canonical_array_indices() {
        let mut interner = Interner::new();
        let s0 = interner.intern("0");
        let s42 = interner.intern("42");
        let smax = interner.intern("4294967294");
        let s_oob = interner.intern("4294967295");
        let s_lead0 = interner.intern("01");
        let s_neg = interner.intern("-1");
        let s_word = interner.intern("length");
        let s_utf16 = interner.intern_js_string(&JsString::from_utf16(vec![0xD800]));

        assert_eq!(interner.array_index(s0), Some(0));
        assert_eq!(interner.array_index(s42), Some(42));
        assert_eq!(interner.array_index(smax), Some(u32::MAX as usize - 1));
        assert_eq!(interner.array_index(s_oob), None);
        assert_eq!(interner.array_index(s_lead0), None);
        assert_eq!(interner.array_index(s_neg), None);
        assert_eq!(interner.array_index(s_word), None);
        assert_eq!(interner.array_index(s_utf16), None);
        assert_eq!(interner.array_index(SYM_WK_ITERATOR), None);
    }
}
