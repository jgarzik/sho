//! Cross-module WebAssembly ABI bridge to `sho_regexp.wasm`.
//!
//! On `wasm32-unknown-unknown`, calls imported `"regexp"::*` Core 1.0 functions
//! linked inside the same `Store` (isolated linear memories, shared fuel).
//! On native host targets (used by `cargo test --manifest-path wasm/js/Cargo.toml`),
//! delegates directly to the `sho_regexp` crate's identical `rx_*` functions.

/// Flag bitmask constants matching `sho_regexp::Flags`.
pub const FLAG_HAS_INDICES: u8 = 1 << 0; // d
pub const FLAG_GLOBAL: u8 = 1 << 1; // g
pub const FLAG_IGNORE_CASE: u8 = 1 << 2; // i
pub const FLAG_MULTILINE: u8 = 1 << 3; // m
pub const FLAG_DOT_ALL: u8 = 1 << 4; // s
pub const FLAG_UNICODE: u8 = 1 << 5; // u
pub const FLAG_STICKY: u8 = 1 << 6; // y

#[cfg(target_arch = "wasm32")]
#[link(wasm_import_module = "regexp")]
unsafe extern "C" {
    fn rx_buf_reset(which: i32, cap_u16: i32);
    fn rx_buf_write_u64(which: i32, word: i64, count_u16: i32);
    fn rx_compile() -> i32;
    fn rx_free(handle: i32);
    fn rx_live_count() -> i32;
    fn rx_flags(handle: i32) -> i32;
    fn rx_exec(handle: i32, start_pos: i32, sticky_override: i32) -> i32;
    fn rx_group_count(handle: i32) -> i32;
    fn rx_group_start(group_idx: i32) -> i32;
    fn rx_group_end(group_idx: i32) -> i32;
    fn rx_named_group_count(handle: i32) -> i32;
    fn rx_named_group_index(handle: i32, nth: i32) -> i32;
    fn rx_named_group_name_len(handle: i32, nth: i32) -> i32;
    fn rx_named_group_name_u64(handle: i32, nth: i32, byte_off: i32) -> i64;
    fn rx_error_len() -> i32;
    fn rx_error_u64(byte_off: i32) -> i64;
}

#[cfg(not(target_arch = "wasm32"))]
use sho_regexp::{
    rx_buf_reset, rx_buf_write_u64, rx_compile, rx_error_len, rx_error_u64, rx_exec, rx_flags,
    rx_free, rx_group_count, rx_group_end, rx_group_start, rx_live_count, rx_named_group_count,
    rx_named_group_index, rx_named_group_name_len, rx_named_group_name_u64,
};

#[cfg(target_arch = "wasm32")]
macro_rules! rx_call {
    ($expr:expr) => {
        unsafe { $expr }
    };
}

#[cfg(not(target_arch = "wasm32"))]
macro_rules! rx_call {
    ($expr:expr) => {
        $expr
    };
}

/// Metadata returned when compiling a pattern in `sho_regexp.wasm`.
#[derive(Clone, Debug)]
pub struct CompiledHandle {
    pub handle: i32,
    pub flags: u8,
    pub capture_count: u16,
    pub named_groups: Vec<(u16, String)>,
}

/// Stages a Rust `&str` into `sho_regexp.wasm`'s UTF-16 buffer `which` (`0=pat, 1=flags, 2=input`).
fn stage_str_utf16(which: i32, s: &str) {
    if s.is_ascii() {
        let bytes = s.as_bytes();
        rx_call!(rx_buf_reset(which, bytes.len() as i32));
        for chunk in bytes.chunks(4) {
            let mut word = 0u64;
            for (i, &b) in chunk.iter().enumerate() {
                word |= u64::from(b) << (i * 16);
            }
            rx_call!(rx_buf_write_u64(which, word as i64, chunk.len() as i32));
        }
        return;
    }

    let cap = s.len(); // UTF-16 length <= UTF-8 byte length for BMP+supp? Actually UTF-16 units <= UTF-8 bytes always!
    rx_call!(rx_buf_reset(which, cap as i32));
    let mut word = 0u64;
    let mut count = 0i32;
    for u in s.encode_utf16() {
        word |= u64::from(u) << ((count as u32) * 16);
        count += 1;
        if count == 4 {
            rx_call!(rx_buf_write_u64(which, word as i64, 4));
            word = 0;
            count = 0;
        }
    }
    if count > 0 {
        rx_call!(rx_buf_write_u64(which, word as i64, count));
    }
}

/// Stages a UTF-16 slice directly into `sho_regexp.wasm`'s buffer `which`.
fn stage_u16_slice(which: i32, units: &[u16]) {
    rx_call!(rx_buf_reset(which, units.len() as i32));
    for chunk in units.chunks(4) {
        let mut word = 0u64;
        for (i, &u) in chunk.iter().enumerate() {
            word |= u64::from(u) << (i * 16);
        }
        rx_call!(rx_buf_write_u64(which, word as i64, chunk.len() as i32));
    }
}

fn read_last_error() -> String {
    let len = rx_call!(rx_error_len()).max(0) as usize;
    let mut bytes = Vec::with_capacity(len);
    let mut off = 0usize;
    while off < len {
        let word = rx_call!(rx_error_u64(off as i32)) as u64;
        let chunk = word.to_le_bytes();
        let take = (len - off).min(8);
        bytes.extend_from_slice(&chunk[..take]);
        off += take;
    }
    String::from_utf8(bytes).unwrap_or_else(|_| "Invalid regular expression".to_owned())
}

/// Validates a RegExp literal pattern and flags at parse time (ECMA-262 early error).
pub fn validate(pattern: &str, flags: &str) -> Result<(), String> {
    stage_str_utf16(0, pattern);
    stage_str_utf16(1, flags);
    let h = rx_call!(rx_compile());
    if h < 0 {
        Err(format!("SyntaxError: {}", read_last_error()))
    } else {
        rx_call!(rx_free(h));
        Ok(())
    }
}

/// Compiles `pattern` + `flags` in `sho_regexp.wasm` and returns an owned handle.
pub fn compile(pattern: &str, flags: &str) -> Result<CompiledHandle, String> {
    stage_str_utf16(0, pattern);
    stage_str_utf16(1, flags);
    let handle = rx_call!(rx_compile());
    if handle < 0 {
        return Err(read_last_error());
    }
    let flags_bits = rx_call!(rx_flags(handle)).max(0) as u8;
    let total_groups = rx_call!(rx_group_count(handle)).max(1) as u16;
    let capture_count = total_groups - 1;
    let named_count = rx_call!(rx_named_group_count(handle)).max(0);
    let mut named_groups = Vec::with_capacity(named_count as usize);
    for nth in 0..named_count {
        let group_idx = rx_call!(rx_named_group_index(handle, nth)) as u16;
        let name_len = rx_call!(rx_named_group_name_len(handle, nth)).max(0) as usize;
        let mut bytes = Vec::with_capacity(name_len);
        let mut off = 0usize;
        while off < name_len {
            let word = rx_call!(rx_named_group_name_u64(handle, nth, off as i32)) as u64;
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

/// Frees a compiled handle in `sho_regexp.wasm` (invoked during GC sweep).
#[inline]
pub fn free(handle: i32) {
    if handle > 0 {
        rx_call!(rx_free(handle));
    }
}

/// Returns the number of live handles currently retained in `sho_regexp.wasm`.
#[inline]
pub fn live_count() -> i32 {
    rx_call!(rx_live_count())
}

/// Executes compiled `handle` against Rust `&str` `input` starting at UTF-16
/// code-unit offset `start_utf16`. Returns `Some(groups)` where each entry is
/// `(start_utf16, end_utf16)` (or `(-1, -1)` for unmatched groups).
pub fn exec_str(
    handle: i32,
    group_count: usize,
    input: &str,
    start_utf16: usize,
    sticky_override: bool,
) -> Option<Vec<(i32, i32)>> {
    stage_str_utf16(2, input);
    let matched = rx_call!(rx_exec(
        handle,
        start_utf16 as i32,
        i32::from(sticky_override)
    ));
    if matched != 1 {
        return None;
    }
    let mut groups = Vec::with_capacity(group_count);
    for i in 0..group_count {
        let s = rx_call!(rx_group_start(i as i32));
        let e = rx_call!(rx_group_end(i as i32));
        groups.push((s, e));
    }
    Some(groups)
}

/// Executes compiled `handle` against pre-encoded UTF-16 `units` starting at
/// `start_utf16`.
pub fn exec_utf16(
    handle: i32,
    group_count: usize,
    units: &[u16],
    start_utf16: usize,
    sticky_override: bool,
) -> Option<Vec<(i32, i32)>> {
    stage_u16_slice(2, units);
    let matched = rx_call!(rx_exec(
        handle,
        start_utf16 as i32,
        i32::from(sticky_override)
    ));
    if matched != 1 {
        return None;
    }
    let mut groups = Vec::with_capacity(group_count);
    for i in 0..group_count {
        let s = rx_call!(rx_group_start(i as i32));
        let e = rx_call!(rx_group_end(i as i32));
        groups.push((s, e));
    }
    Some(groups)
}

/// Returns the UTF-16 code-unit length of `s` (O(1) for ASCII).
#[inline]
pub fn utf16_len(s: &str) -> usize {
    if s.is_ascii() {
        s.len()
    } else {
        s.encode_utf16().count()
    }
}

/// Slices `s` by UTF-16 code-unit range `[start_u16..end_u16]` (O(1) for ASCII).
pub fn slice_by_utf16(s: &str, start_u16: usize, end_u16: usize) -> String {
    if start_u16 >= end_u16 {
        return String::new();
    }
    if s.is_ascii() {
        let a = start_u16.min(s.len());
        let b = end_u16.min(s.len());
        return s[a..b].to_owned();
    }
    let mut out = String::new();
    let mut u16_pos = 0usize;
    for ch in s.chars() {
        let ch_u16 = ch.len_utf16();
        let next_pos = u16_pos + ch_u16;
        if u16_pos >= start_u16 && next_pos <= end_u16 {
            out.push(ch);
        } else if u16_pos < end_u16 && next_pos > start_u16 {
            // Partial surrogate slice (only possible in non-`u` mode on supplementary char).
            let mut buf = [0u16; 2];
            let units = ch.encode_utf16(&mut buf);
            for (k, &u) in units.iter().enumerate() {
                let p = u16_pos + k;
                if p >= start_u16 && p < end_u16 {
                    out.push(char::from_u32(u32::from(u)).unwrap_or('\u{FFFD}'));
                }
            }
        }
        u16_pos = next_pos;
        if u16_pos >= end_u16 {
            break;
        }
    }
    out
}

/// ECMA-262 22.2.5.2.3 `AdvanceStringIndex(S, index, unicode)`.
pub fn advance_string_index(s: &str, index: u64, unicode: bool) -> u64 {
    if !unicode {
        return index.saturating_add(1);
    }
    let len = utf16_len(s) as u64;
    if index.saturating_add(1) >= len {
        return index.saturating_add(1);
    }
    if s.is_ascii() {
        return index.saturating_add(1);
    }
    let idx = index as usize;
    let mut u16_pos = 0usize;
    for ch in s.chars() {
        let ch_u16 = ch.len_utf16();
        if u16_pos == idx {
            return index.saturating_add(ch_u16 as u64);
        }
        if u16_pos > idx {
            return index.saturating_add(1);
        }
        u16_pos += ch_u16;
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
