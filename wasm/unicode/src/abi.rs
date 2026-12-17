//! Core 1.0 WebAssembly scalar ABI (`u_*` exports) for `shomado_unicode.wasm`.
//!
//! Compiled exclusively for `wasm32-unknown-unknown` so native `rlib` callers
//! have zero `thread_local!` state or emulated marshalling overhead.

use std::cell::RefCell;

use crate::{
    MAX_NAME_BYTES, PropertyId, is_id_continue_checked, is_id_start_checked, lookup_property,
    prop_range_count_checked, prop_range_packed_checked, simple_case_fold_checked,
    str_prop_cp_range_count_checked, str_prop_cp_range_packed_checked, str_prop_seq_count_checked,
    str_prop_seq_cp_checked, str_prop_seq_len_checked,
};

struct NameStage {
    buf: Vec<u8>,
    overflowed: bool,
}

impl NameStage {
    const fn new() -> Self {
        Self {
            buf: Vec::new(),
            overflowed: false,
        }
    }
}

thread_local! {
    static NAME_STAGE: RefCell<NameStage> = const { RefCell::new(NameStage::new()) };
}

#[unsafe(no_mangle)]
pub extern "C" fn u_name_reset(cap_bytes: i32) {
    NAME_STAGE.with(|s| {
        let mut stage = s.borrow_mut();
        stage.buf.clear();
        let Ok(cap) = usize::try_from(cap_bytes) else {
            stage.overflowed = true;
            return;
        };
        if cap > MAX_NAME_BYTES {
            stage.overflowed = true;
            return;
        }
        stage.overflowed = false;
        if stage.buf.capacity() < cap {
            stage.buf.reserve(cap);
        }
    });
}

#[unsafe(no_mangle)]
pub extern "C" fn u_name_write_u64(word: u64, count_bytes: i32) {
    NAME_STAGE.with(|s| {
        let mut stage = s.borrow_mut();
        if stage.overflowed {
            return;
        }
        if !(0..=8).contains(&count_bytes) {
            stage.overflowed = true;
            return;
        }
        let count = count_bytes as usize;
        if stage.buf.len().saturating_add(count) > MAX_NAME_BYTES {
            stage.overflowed = true;
            return;
        }
        for i in 0..count {
            stage.buf.push(((word >> (i * 8)) & 0xFF) as u8);
        }
    });
}

/// Resolves the staged property name.
///
/// Returns:
/// - `>= 0`: code-point property ID
/// - `<= -2`: ES2024 string property ID encoded as `-(sid + 2)`
/// - `-1`: invalid / unknown / oversized property expression
#[unsafe(no_mangle)]
pub extern "C" fn u_lookup_staged(v_mode: i32) -> i32 {
    NAME_STAGE.with(|s| {
        let stage = s.borrow();
        if stage.overflowed {
            return -1;
        }
        let Ok(expr) = std::str::from_utf8(&stage.buf) else {
            return -1;
        };
        match lookup_property(expr, v_mode != 0) {
            Some(PropertyId::CodePoint(id)) => i32::from(id),
            Some(PropertyId::Strings(sid)) => -(i32::from(sid) + 2),
            None => -1,
        }
    })
}

#[unsafe(no_mangle)]
pub extern "C" fn u_prop_range_count(id: i32) -> i32 {
    prop_range_count_checked(id)
}

#[unsafe(no_mangle)]
pub extern "C" fn u_prop_range_packed(id: i32, idx: i32) -> i64 {
    prop_range_packed_checked(id, idx)
}

#[unsafe(no_mangle)]
pub extern "C" fn u_str_prop_cp_range_count(sid: i32) -> i32 {
    str_prop_cp_range_count_checked(sid)
}

#[unsafe(no_mangle)]
pub extern "C" fn u_str_prop_cp_range_packed(sid: i32, idx: i32) -> i64 {
    str_prop_cp_range_packed_checked(sid, idx)
}

#[unsafe(no_mangle)]
pub extern "C" fn u_str_prop_seq_count(sid: i32) -> i32 {
    str_prop_seq_count_checked(sid)
}

#[unsafe(no_mangle)]
pub extern "C" fn u_str_prop_seq_len(sid: i32, idx: i32) -> i32 {
    str_prop_seq_len_checked(sid, idx)
}

#[unsafe(no_mangle)]
pub extern "C" fn u_str_prop_seq_cp(sid: i32, idx: i32, pos: i32) -> i32 {
    str_prop_seq_cp_checked(sid, idx, pos)
}

#[unsafe(no_mangle)]
pub extern "C" fn u_simple_case_fold(cp: i32) -> i32 {
    simple_case_fold_checked(cp)
}

/// Returns `1` if `cp` has the Unicode `ID_Start` binary property, else `0`.
#[unsafe(no_mangle)]
pub extern "C" fn u_is_id_start(cp: i32) -> i32 {
    is_id_start_checked(cp)
}

/// Returns `1` if `cp` has the Unicode `ID_Continue` binary property, else `0`.
#[unsafe(no_mangle)]
pub extern "C" fn u_is_id_continue(cp: i32) -> i32 {
    is_id_continue_checked(cp)
}
