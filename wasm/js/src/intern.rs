//! String interning table for ECMAScript property names and identifiers.
//!
//! Pre-interns well-known property names at deterministic [`SymId`] constants
//! so hot runtime paths (`length`, `prototype`, `constructor`, `toString`,
//! `valueOf`, `message`, `name`) avoid string hashing and comparisons.

use std::collections::HashMap;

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
pub const SYM_ARGUMENTS: SymId = SymId(15);
pub const SYM_SIZE: SymId = SymId(16);
pub const SYM_DONE: SymId = SymId(17);
pub const SYM_NEXT: SymId = SymId(18);
pub const SYM_TO_JSON: SymId = SymId(19);
pub const SYM_STACK: SymId = SymId(20);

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
    "arguments",
    "size",
    "done",
    "next",
    "toJSON",
    "stack",
];

/// Arena-backed string interner mapping UTF-8 strings to dense [`SymId`]s.
pub struct Interner {
    strings: Vec<String>,
    map: HashMap<String, SymId>,
}

impl Default for Interner {
    fn default() -> Self {
        Self::new()
    }
}

impl Interner {
    pub fn new() -> Self {
        let mut this = Self {
            strings: Vec::with_capacity(64),
            map: HashMap::with_capacity(64),
        };
        for &s in WELL_KNOWN {
            this.intern(s);
        }
        debug_assert_eq!(this.get(SYM_LENGTH), "length");
        debug_assert_eq!(this.get(SYM_STACK), "stack");
        this
    }

    /// Interns `s` and returns its unique [`SymId`].
    pub fn intern(&mut self, s: &str) -> SymId {
        if let Some(&id) = self.map.get(s) {
            return id;
        }
        let id = SymId(self.strings.len() as u32);
        let owned = s.to_owned();
        self.strings.push(owned.clone());
        self.map.insert(owned, id);
        id
    }

    /// Looks up an already-interned string without allocating.
    #[inline]
    pub fn lookup(&self, s: &str) -> Option<SymId> {
        self.map.get(s).copied()
    }

    /// Resolves `id` back to its UTF-8 string slice.
    #[inline]
    pub fn get(&self, id: SymId) -> &str {
        &self.strings[id.0 as usize]
    }
}
