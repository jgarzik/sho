//! Native pure-Rust ES2022 RegExp bridge backed by per-`Runtime` isolated
//! `shomado_regexp::RegExpStore` instances.

/// Flag bitmask constants matching `shomado_regexp::Flags`.
pub const FLAG_HAS_INDICES: u8 = 1 << 0; // d
pub const FLAG_GLOBAL: u8 = 1 << 1; // g
pub const FLAG_IGNORE_CASE: u8 = 1 << 2; // i
pub const FLAG_MULTILINE: u8 = 1 << 3; // m
pub const FLAG_DOT_ALL: u8 = 1 << 4; // s
pub const FLAG_UNICODE: u8 = 1 << 5; // u
pub const FLAG_STICKY: u8 = 1 << 6; // y
pub const FLAG_UNICODE_SETS: u8 = 1 << 7; // v

/// Metadata returned when compiling a pattern in `shomado_regexp`.
#[derive(Clone, Debug)]
pub struct CompiledHandle {
    pub handle: i64,
    pub flags: u8,
    pub capture_count: u16,
    pub named_groups: Vec<(u16, String)>,
}

/// Structured error returned across the RegExp bridge so resource limits and
/// stale handles are never confused with normal non-matches or syntax errors.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum RegExpBridgeError {
    Syntax(String),
    LimitExceeded(String),
    InvalidHandle,
}

/// Per-`Heap` isolated RegExp handle manager.
#[derive(Default)]
pub struct RegExpEngine {
    store: shomado_regexp::RegExpStore,
}

/// Validates a RegExp literal pattern and flags at parse time (ECMA-262 early error).
pub fn validate(pattern: &str, flags: &str) -> Result<(), String> {
    shomado_regexp::compile_str(pattern, flags)
        .map(|_| ())
        .map_err(|msg| format!("SyntaxError: {msg}"))
}

impl RegExpEngine {
    pub fn new() -> Self {
        Self::default()
    }

    /// Compiles `pattern` + `flags` and returns an owned positive `i64` generational handle.
    pub fn compile(
        &mut self,
        pattern: &str,
        flags: &str,
    ) -> Result<CompiledHandle, RegExpBridgeError> {
        let handle = self
            .store
            .compile_str(pattern, flags)
            .map_err(|err| match err {
                shomado_regexp::RegExpError::Syntax(msg) => RegExpBridgeError::Syntax(msg),
                shomado_regexp::RegExpError::LimitExceeded(msg) => {
                    RegExpBridgeError::LimitExceeded(msg.to_owned())
                }
                shomado_regexp::RegExpError::InvalidHandle => RegExpBridgeError::InvalidHandle,
                shomado_regexp::RegExpError::InvalidArgument(msg) => {
                    RegExpBridgeError::Syntax(msg.to_owned())
                }
            })?;
        let re = self
            .store
            .get(handle)
            .ok_or(RegExpBridgeError::InvalidHandle)?;
        Ok(CompiledHandle {
            handle: handle.raw(),
            flags: re.flags.0,
            capture_count: re.capture_count,
            named_groups: re.named_groups.clone(),
        })
    }

    /// Frees a compiled generational handle (invoked during GC sweep and `Heap::drop`).
    #[inline]
    pub fn free(&mut self, handle: i64) {
        if handle <= 0 {
            return;
        }
        if let Some(h) = shomado_regexp::RegExpHandle::from_raw(handle) {
            let _ = self.store.free(h);
        }
    }

    /// Returns the number of live handles currently retained in the RegExp store.
    #[inline]
    pub fn live_count(&self) -> usize {
        self.store.live_count()
    }

    /// Executes compiled `handle` against a WTF-16 [`crate::js_string::JsString`] starting at
    /// UTF-16 code-unit offset `start_utf16`.
    pub fn exec_js_string(
        &self,
        handle: i64,
        _group_count: usize,
        input: &crate::js_string::JsString,
        start_utf16: usize,
        sticky_override: bool,
    ) -> Result<Option<Vec<(i32, i32)>>, RegExpBridgeError> {
        let h = shomado_regexp::RegExpHandle::from_raw(handle)
            .ok_or(RegExpBridgeError::InvalidHandle)?;
        let res = if let Some(bytes) = input.as_ascii_bytes() {
            let units: Vec<u16> = bytes.iter().map(|&b| u16::from(b)).collect();
            self.store.exec(h, &units, start_utf16, sticky_override)
        } else if let crate::js_string::JsString::Utf16(units) = input {
            self.store.exec(h, units, start_utf16, sticky_override)
        } else {
            unreachable!()
        };
        match res {
            Ok(Some(m)) => Ok(Some(m.groups)),
            Ok(None) => Ok(None),
            Err(shomado_regexp::RegExpError::InvalidHandle) => {
                Err(RegExpBridgeError::InvalidHandle)
            }
            Err(shomado_regexp::RegExpError::LimitExceeded(msg)) => {
                Err(RegExpBridgeError::LimitExceeded(msg.to_owned()))
            }
            Err(shomado_regexp::RegExpError::Syntax(msg)) => Err(RegExpBridgeError::Syntax(msg)),
            Err(shomado_regexp::RegExpError::InvalidArgument(msg)) => {
                Err(RegExpBridgeError::LimitExceeded(msg.to_owned()))
            }
        }
    }
}

/// ECMA-262 22.2.5.2.3 `AdvanceStringIndex(S, index, unicode)` on WTF-16 [`crate::js_string::JsString`].
pub fn advance_js_string_index(s: &crate::js_string::JsString, index: u64, unicode: bool) -> u64 {
    if !unicode {
        return index.saturating_add(1);
    }
    let len = s.utf16_len() as u64;
    if index.saturating_add(1) >= len {
        return index.saturating_add(1);
    }
    let idx = index as usize;
    if let Some(first) = s.code_unit_at(idx)
        && (0xD800..=0xDBFF).contains(&first)
        && let Some(second) = s.code_unit_at(idx + 1)
        && (0xDC00..=0xDFFF).contains(&second)
    {
        return index.saturating_add(2);
    }
    index.saturating_add(1)
}

/// Canonical alphabetical ES2022 flags string (`dgimsuy`) from bitmask.
pub fn flags_to_string(flags: u8) -> String {
    let mut out = String::with_capacity(7);
    if (flags & FLAG_HAS_INDICES) != 0 {
        out.push('d');
    }
    if (flags & FLAG_GLOBAL) != 0 {
        out.push('g');
    }
    if (flags & FLAG_IGNORE_CASE) != 0 {
        out.push('i');
    }
    if (flags & FLAG_MULTILINE) != 0 {
        out.push('m');
    }
    if (flags & FLAG_DOT_ALL) != 0 {
        out.push('s');
    }
    if (flags & FLAG_UNICODE) != 0 {
        out.push('u');
    }
    if (flags & FLAG_UNICODE_SETS) != 0 {
        out.push('v');
    }
    if (flags & FLAG_STICKY) != 0 {
        out.push('y');
    }
    out
}

/// ECMA-262 22.2.3.2.4 `EscapeRegExpPattern(P, F)`.
pub fn escape_regexp_pattern(pattern: &str) -> String {
    if pattern.is_empty() {
        return "(?:)".to_owned();
    }
    let mut out = String::with_capacity(pattern.len());
    let mut chars = pattern.chars().peekable();
    let mut in_class = false;
    while let Some(ch) = chars.next() {
        match ch {
            '\\' => {
                if let Some(next) = chars.next() {
                    match next {
                        '\n' => out.push_str("\\n"),
                        '\r' => out.push_str("\\r"),
                        '\u{2028}' => out.push_str("\\u{2028}"),
                        '\u{2029}' => out.push_str("\\u{2029}"),
                        other => {
                            out.push('\\');
                            out.push(other);
                        }
                    }
                } else {
                    out.push('\\');
                }
            }
            '[' => {
                in_class = true;
                out.push('[');
            }
            ']' => {
                in_class = false;
                out.push(']');
            }
            '/' if !in_class => out.push_str("\\/"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\u{2028}' => out.push_str("\\u{2028}"),
            '\u{2029}' => out.push_str("\\u{2029}"),
            other => out.push(other),
        }
    }
    out
}
