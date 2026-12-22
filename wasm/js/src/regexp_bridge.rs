//! Cross-module WebAssembly ABI bridge to `shomado_regexp.wasm`.
//!
//! On `wasm32-unknown-unknown`, [`RegExpEngine`] is a zero-sized handle calling
//! imported `"regexp"::*` Core 1.0 functions with positive `i64` generational
//! handles linked inside the same `Store` (isolated linear memories, shared fuel).
//! On native host targets, [`RegExpEngine`] directly owns a
//! `shomado_regexp::RegExpStore` with zero `thread_local!` state and full
//! per-`Runtime` isolation.

/// Flag bitmask constants matching `shomado_regexp::Flags`.
pub const FLAG_HAS_INDICES: u8 = 1 << 0; // d
pub const FLAG_GLOBAL: u8 = 1 << 1; // g
pub const FLAG_IGNORE_CASE: u8 = 1 << 2; // i
pub const FLAG_MULTILINE: u8 = 1 << 3; // m
pub const FLAG_DOT_ALL: u8 = 1 << 4; // s
pub const FLAG_UNICODE: u8 = 1 << 5; // u
pub const FLAG_STICKY: u8 = 1 << 6; // y
pub const FLAG_UNICODE_SETS: u8 = 1 << 7; // v

#[cfg(target_arch = "wasm32")]
const ERR_INVALID_HANDLE: i32 = -1;
#[cfg(target_arch = "wasm32")]
const ERR_LIMIT: i32 = -2;

#[cfg(target_arch = "wasm32")]
#[link(wasm_import_module = "regexp")]
unsafe extern "C" {
    fn rx_buf_reset(which: i32, cap_u16: i32) -> i32;
    fn rx_buf_write_u64(which: i32, word: i64, count_u16: i32) -> i32;
    fn rx_compile() -> i64;
    fn rx_free(handle: i64) -> i32;
    fn rx_live_count() -> i32;
    fn rx_flags(handle: i64) -> i32;
    fn rx_exec(handle: i64, start_pos: i32, sticky_override: i32) -> i32;
    fn rx_group_count(handle: i64) -> i32;
    fn rx_group_start(group_idx: i32) -> i32;
    fn rx_group_end(group_idx: i32) -> i32;
    fn rx_named_group_count(handle: i64) -> i32;
    fn rx_named_group_index(handle: i64, nth: i32) -> i32;
    fn rx_named_group_name_len(handle: i64, nth: i32) -> i32;
    fn rx_named_group_name_u64(handle: i64, nth: i32, byte_off: i32) -> i64;
    fn rx_error_len() -> i32;
    fn rx_error_u64(byte_off: i32) -> i64;
}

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

/// Per-`Heap` RegExp handle manager.
///
/// Zero-sized on `wasm32` (backed by the linked `"regexp"` module instance);
/// owns an isolated `shomado_regexp::RegExpStore` on native targets.
#[cfg(target_arch = "wasm32")]
#[derive(Default)]
pub struct RegExpEngine;

#[cfg(not(target_arch = "wasm32"))]
#[derive(Default)]
pub struct RegExpEngine {
    store: shomado_regexp::RegExpStore,
}

#[cfg(target_arch = "wasm32")]
fn stage_str_utf16(which: i32, s: &str) -> Result<(), RegExpBridgeError> {
    if s.is_ascii() {
        let bytes = s.as_bytes();
        let cap = i32::try_from(bytes.len())
            .map_err(|_| RegExpBridgeError::LimitExceeded("RegExp input too large".to_owned()))?;
        // SAFETY: `rx_buf_reset` is a pure scalar `shomado-regexp` WASM staging import.
        let rc = unsafe { rx_buf_reset(which, cap) };
        if rc < 0 {
            return Err(RegExpBridgeError::LimitExceeded(
                "RegExp staging buffer limit exceeded".to_owned(),
            ));
        }
        for chunk in bytes.chunks(4) {
            let mut word = 0u64;
            for (i, &b) in chunk.iter().enumerate() {
                word |= u64::from(b) << (i * 16);
            }
            // SAFETY: `rx_buf_write_u64` is a scalar `shomado-regexp` staging import (`chunk.len() <= 4`).
            let rc = unsafe { rx_buf_write_u64(which, word as i64, chunk.len() as i32) };
            if rc < 0 {
                return Err(RegExpBridgeError::LimitExceeded(
                    "RegExp staging buffer limit exceeded".to_owned(),
                ));
            }
        }
        return Ok(());
    }

    let cap = i32::try_from(s.len())
        .map_err(|_| RegExpBridgeError::LimitExceeded("RegExp input too large".to_owned()))?;
    // SAFETY: `rx_buf_reset` is a pure scalar `shomado-regexp` WASM staging import.
    let rc = unsafe { rx_buf_reset(which, cap) };
    if rc < 0 {
        return Err(RegExpBridgeError::LimitExceeded(
            "RegExp staging buffer limit exceeded".to_owned(),
        ));
    }
    let mut word = 0u64;
    let mut count = 0i32;
    for u in s.encode_utf16() {
        word |= u64::from(u) << ((count as u32) * 16);
        count += 1;
        if count == 4 {
            // SAFETY: `rx_buf_write_u64` is a scalar `shomado-regexp` staging import (`count == 4`).
            let rc = unsafe { rx_buf_write_u64(which, word as i64, 4) };
            if rc < 0 {
                return Err(RegExpBridgeError::LimitExceeded(
                    "RegExp staging buffer limit exceeded".to_owned(),
                ));
            }
            word = 0;
            count = 0;
        }
    }
    if count > 0 {
        // SAFETY: `rx_buf_write_u64` is a scalar `shomado-regexp` staging import (`count` in `1..=3`).
        let rc = unsafe { rx_buf_write_u64(which, word as i64, count) };
        if rc < 0 {
            return Err(RegExpBridgeError::LimitExceeded(
                "RegExp staging buffer limit exceeded".to_owned(),
            ));
        }
    }
    Ok(())
}

#[cfg(target_arch = "wasm32")]
fn stage_u16_slice(which: i32, units: &[u16]) -> Result<(), RegExpBridgeError> {
    let cap = i32::try_from(units.len())
        .map_err(|_| RegExpBridgeError::LimitExceeded("RegExp input too large".to_owned()))?;
    // SAFETY: `rx_buf_reset` is a pure scalar `shomado-regexp` WASM staging import.
    let rc = unsafe { rx_buf_reset(which, cap) };
    if rc < 0 {
        return Err(RegExpBridgeError::LimitExceeded(
            "RegExp staging buffer limit exceeded".to_owned(),
        ));
    }
    for chunk in units.chunks(4) {
        let mut word = 0u64;
        for (i, &u) in chunk.iter().enumerate() {
            word |= u64::from(u) << (i * 16);
        }
        // SAFETY: `rx_buf_write_u64` is a scalar `shomado-regexp` staging import (`chunk.len() <= 4`).
        let rc = unsafe { rx_buf_write_u64(which, word as i64, chunk.len() as i32) };
        if rc < 0 {
            return Err(RegExpBridgeError::LimitExceeded(
                "RegExp staging buffer limit exceeded".to_owned(),
            ));
        }
    }
    Ok(())
}

#[cfg(target_arch = "wasm32")]
fn stage_js_string(which: i32, s: &crate::js_string::JsString) -> Result<(), RegExpBridgeError> {
    match s {
        crate::js_string::JsString::Ascii(st) => stage_str_utf16(which, st),
        crate::js_string::JsString::Utf16(units) => stage_u16_slice(which, units),
    }
}

#[cfg(target_arch = "wasm32")]
fn read_last_error() -> String {
    // SAFETY: `rx_error_len` is a pure scalar `shomado-regexp` WASM import.
    let len = unsafe { rx_error_len() }.max(0) as usize;
    let mut bytes = Vec::with_capacity(len);
    let mut off = 0usize;
    while off < len {
        // SAFETY: `rx_error_u64` is a scalar `shomado-regexp` import reading within `0..len`.
        let word = unsafe { rx_error_u64(off as i32) } as u64;
        let chunk = word.to_le_bytes();
        let take = (len - off).min(8);
        bytes.extend_from_slice(&chunk[..take]);
        off += take;
    }
    String::from_utf8(bytes).unwrap_or_else(|_| "Invalid regular expression".to_owned())
}

#[cfg(target_arch = "wasm32")]
fn decode_abi_error(code: i32) -> RegExpBridgeError {
    match code {
        ERR_INVALID_HANDLE => RegExpBridgeError::InvalidHandle,
        ERR_LIMIT => RegExpBridgeError::LimitExceeded(read_last_error()),
        _ => RegExpBridgeError::Syntax(read_last_error()),
    }
}

/// Validates a RegExp literal pattern and flags at parse time (ECMA-262 early error).
pub fn validate(pattern: &str, flags: &str) -> Result<(), String> {
    #[cfg(target_arch = "wasm32")]
    {
        stage_str_utf16(0, pattern).map_err(|e| match e {
            RegExpBridgeError::LimitExceeded(m) => format!("RangeError: {m}"),
            RegExpBridgeError::Syntax(m) => format!("SyntaxError: {m}"),
            RegExpBridgeError::InvalidHandle => "RangeError: invalid RegExp handle".to_owned(),
        })?;
        stage_str_utf16(1, flags).map_err(|e| match e {
            RegExpBridgeError::LimitExceeded(m) => format!("RangeError: {m}"),
            RegExpBridgeError::Syntax(m) => format!("SyntaxError: {m}"),
            RegExpBridgeError::InvalidHandle => "RangeError: invalid RegExp handle".to_owned(),
        })?;
        // SAFETY: Pattern and flags were staged above; `rx_compile` is a scalar WASM import.
        let h = unsafe { rx_compile() };
        if h <= 0 {
            let err = decode_abi_error(h as i32);
            match err {
                RegExpBridgeError::LimitExceeded(m) => Err(format!("RangeError: {m}")),
                RegExpBridgeError::Syntax(m) => Err(format!("SyntaxError: {m}")),
                RegExpBridgeError::InvalidHandle => {
                    Err("RangeError: invalid RegExp handle".to_owned())
                }
            }
        } else {
            // SAFETY: `h > 0` is a freshly allocated handle returned by `rx_compile`.
            unsafe {
                let _ = rx_free(h);
            }
            Ok(())
        }
    }
    #[cfg(not(target_arch = "wasm32"))]
    {
        shomado_regexp::compile_str(pattern, flags)
            .map(|_| ())
            .map_err(|msg| format!("SyntaxError: {msg}"))
    }
}

impl RegExpEngine {
    pub fn new() -> Self {
        #[cfg(target_arch = "wasm32")]
        {
            Self
        }
        #[cfg(not(target_arch = "wasm32"))]
        {
            Self::default()
        }
    }

    /// Compiles `pattern` + `flags` and returns an owned positive `i64` generational handle.
    pub fn compile(
        &mut self,
        pattern: &str,
        flags: &str,
    ) -> Result<CompiledHandle, RegExpBridgeError> {
        #[cfg(target_arch = "wasm32")]
        {
            stage_str_utf16(0, pattern)?;
            stage_str_utf16(1, flags)?;
            // SAFETY: Pattern and flags were staged above; `rx_compile` is a scalar WASM import.
            let handle = unsafe { rx_compile() };
            if handle <= 0 {
                return Err(decode_abi_error(handle as i32));
            }
            // SAFETY: `handle > 0` is a live handle returned by `rx_compile` above.
            let flags_bits = unsafe { rx_flags(handle) }.max(0) as u8;
            // SAFETY: `handle > 0` is a live handle returned by `rx_compile` above.
            let total_groups = unsafe { rx_group_count(handle) }.max(1) as u16;
            let capture_count = total_groups - 1;
            // SAFETY: `handle > 0` is a live handle returned by `rx_compile` above.
            let named_count = unsafe { rx_named_group_count(handle) }.max(0);
            let mut named_groups = Vec::with_capacity(named_count as usize);
            for nth in 0..named_count {
                // SAFETY: `handle` is live and `nth` is in `0..named_count`.
                let group_idx = unsafe { rx_named_group_index(handle, nth) } as u16;
                // SAFETY: `handle` is live and `nth` is in `0..named_count`.
                let name_len = unsafe { rx_named_group_name_len(handle, nth) }.max(0) as usize;
                let mut bytes = Vec::with_capacity(name_len);
                let mut off = 0usize;
                while off < name_len {
                    // SAFETY: `handle` is live, `nth` is in `0..named_count`, and `off < name_len`.
                    let word = unsafe { rx_named_group_name_u64(handle, nth, off as i32) } as u64;
                    let chunk = word.to_le_bytes();
                    let take = (name_len - off).min(8);
                    bytes.extend_from_slice(&chunk[..take]);
                    off += take;
                }
                let name = String::from_utf8(bytes).unwrap_or_default();
                named_groups.push((group_idx, name));
            }
            Ok(CompiledHandle {
                handle,
                flags: flags_bits,
                capture_count,
                named_groups,
            })
        }
        #[cfg(not(target_arch = "wasm32"))]
        {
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
    }

    /// Frees a compiled generational handle (invoked during GC sweep and `Heap::drop`).
    #[inline]
    pub fn free(&mut self, handle: i64) {
        if handle <= 0 {
            return;
        }
        // SAFETY: `rx_free` validates generational handles and rejects stale IDs safely.
        #[cfg(target_arch = "wasm32")]
        unsafe {
            let _ = rx_free(handle);
        }
        #[cfg(not(target_arch = "wasm32"))]
        if let Some(h) = shomado_regexp::RegExpHandle::from_raw(handle) {
            let _ = self.store.free(h);
        }
    }

    /// Returns the number of live handles currently retained in the RegExp store.
    #[inline]
    pub fn live_count(&self) -> usize {
        #[cfg(target_arch = "wasm32")]
        {
            // SAFETY: `rx_live_count` is a pure scalar `shomado-regexp` query import.
            unsafe { rx_live_count() }.max(0) as usize
        }
        #[cfg(not(target_arch = "wasm32"))]
        {
            self.store.live_count()
        }
    }

    /// Executes compiled `handle` against a WTF-16 [`crate::js_string::JsString`] starting at
    /// UTF-16 code-unit offset `start_utf16`.
    pub fn exec_js_string(
        &self,
        handle: i64,
        group_count: usize,
        input: &crate::js_string::JsString,
        start_utf16: usize,
        sticky_override: bool,
    ) -> Result<Option<Vec<(i32, i32)>>, RegExpBridgeError> {
        #[cfg(target_arch = "wasm32")]
        {
            stage_js_string(2, input)?;
            let start = i32::try_from(start_utf16).map_err(|_| {
                RegExpBridgeError::LimitExceeded("RegExp start offset overflow".to_owned())
            })?;
            // SAFETY: Input was staged in buffer 2; `rx_exec` validates `handle` and `start`.
            let matched = unsafe { rx_exec(handle, start, i32::from(sticky_override)) };
            if matched == 0 {
                return Ok(None);
            }
            if matched < 0 {
                return Err(decode_abi_error(matched));
            }
            let mut groups = Vec::with_capacity(group_count);
            for i in 0..group_count {
                // SAFETY: `rx_exec` succeeded above; `i` is in `0..group_count`.
                let s = unsafe { rx_group_start(i as i32) };
                // SAFETY: `rx_exec` succeeded above; `i` is in `0..group_count`.
                let e = unsafe { rx_group_end(i as i32) };
                groups.push((s, e));
            }
            Ok(Some(groups))
        }
        #[cfg(not(target_arch = "wasm32"))]
        {
            let _ = group_count;
            let h = shomado_regexp::RegExpHandle::from_raw(handle)
                .ok_or(RegExpBridgeError::InvalidHandle)?;
            let res = match input {
                crate::js_string::JsString::Ascii(st) => {
                    let units: Vec<u16> = st.bytes().map(u16::from).collect();
                    self.store.exec(h, &units, start_utf16, sticky_override)
                }
                crate::js_string::JsString::Utf16(units) => {
                    self.store.exec(h, units, start_utf16, sticky_override)
                }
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
                Err(shomado_regexp::RegExpError::Syntax(msg)) => {
                    Err(RegExpBridgeError::Syntax(msg))
                }
                Err(shomado_regexp::RegExpError::InvalidArgument(msg)) => {
                    Err(RegExpBridgeError::LimitExceeded(msg.to_owned()))
                }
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
                        '\u{2028}' => out.push_str("\\u2028"),
                        '\u{2029}' => out.push_str("\\u2029"),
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
            '\u{2028}' => out.push_str("\\u2028"),
            '\u{2029}' => out.push_str("\\u2029"),
            other => out.push(other),
        }
    }
    out
}
