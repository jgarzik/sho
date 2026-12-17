//! Cross-module WebAssembly ABI bridge to `shomado_unicode.wasm`.
//!
//! When compiled for `wasm32-unknown-unknown`, functions are imported directly
//! from the peer `"unicode"` module linked in the same `shoken` `Store`. When
//! compiled natively (for unit tests), this module delegates directly to the
//! `shomado-unicode` crate's identical `u_*` functions.

use crate::unicode::CharSet;

/// Resolved Unicode property result from `shomado_unicode.wasm`.
#[derive(Clone, Debug)]
pub enum UnicodeProp {
    CodePoints(CharSet),
    Strings {
        chars: CharSet,
        strings: Vec<Vec<u32>>,
    },
}

#[cfg(target_arch = "wasm32")]
#[link(wasm_import_module = "unicode")]
unsafe extern "C" {
    fn u_name_reset(cap_bytes: i32);
    fn u_name_write_u64(word: u64, count_bytes: i32);
    fn u_lookup_staged(v_mode: i32) -> i32;
    fn u_prop_range_count(id: i32) -> i32;
    fn u_prop_range_packed(id: i32, idx: i32) -> i64;
    fn u_str_prop_cp_range_count(sid: i32) -> i32;
    fn u_str_prop_cp_range_packed(sid: i32, idx: i32) -> i64;
    fn u_str_prop_seq_count(sid: i32) -> i32;
    fn u_str_prop_seq_len(sid: i32, idx: i32) -> i32;
    fn u_str_prop_seq_cp(sid: i32, idx: i32, pos: i32) -> i32;
    fn u_simple_case_fold(cp: i32) -> i32;
}

#[cfg(not(target_arch = "wasm32"))]
use shomado_unicode::{
    u_lookup_staged, u_name_reset, u_name_write_u64, u_prop_range_count, u_prop_range_packed,
    u_simple_case_fold, u_str_prop_cp_range_count, u_str_prop_cp_range_packed,
    u_str_prop_seq_count, u_str_prop_seq_cp, u_str_prop_seq_len,
};

#[inline]
pub fn simple_case_fold(cp: u32) -> u32 {
    if cp < 0x80 {
        return if (0x41..=0x5A).contains(&cp) {
            cp + 32
        } else {
            cp
        };
    }
    #[cfg(target_arch = "wasm32")]
    unsafe {
        u_simple_case_fold(cp as i32) as u32
    }
    #[cfg(not(target_arch = "wasm32"))]
    {
        u_simple_case_fold(cp as i32) as u32
    }
}

fn stage_name(expr: &str) {
    let bytes = expr.as_bytes();
    #[cfg(target_arch = "wasm32")]
    unsafe {
        u_name_reset(bytes.len() as i32);
        for chunk in bytes.chunks(8) {
            let mut word: u64 = 0;
            for (i, &b) in chunk.iter().enumerate() {
                word |= u64::from(b) << (i * 8);
            }
            u_name_write_u64(word, chunk.len() as i32);
        }
    }
    #[cfg(not(target_arch = "wasm32"))]
    {
        u_name_reset(bytes.len() as i32);
        for chunk in bytes.chunks(8) {
            let mut word: u64 = 0;
            for (i, &b) in chunk.iter().enumerate() {
                word |= u64::from(b) << (i * 8);
            }
            u_name_write_u64(word, chunk.len() as i32);
        }
    }
}

/// Resolves an ECMAScript `\p{...}` / `\P{...}` property expression via `shomado_unicode.wasm`.
pub fn lookup_unicode_property(expr: &str, v_mode: bool) -> Option<UnicodeProp> {
    if expr.is_empty() || !expr.is_ascii() {
        return None;
    }
    stage_name(expr);
    #[cfg(target_arch = "wasm32")]
    let raw_id = unsafe { u_lookup_staged(i32::from(v_mode)) };
    #[cfg(not(target_arch = "wasm32"))]
    let raw_id = u_lookup_staged(i32::from(v_mode));

    if raw_id == -1 {
        return None;
    }
    if raw_id >= 0 {
        #[cfg(target_arch = "wasm32")]
        let count = unsafe { u_prop_range_count(raw_id) };
        #[cfg(not(target_arch = "wasm32"))]
        let count = u_prop_range_count(raw_id);
        let mut ranges = Vec::with_capacity(count.max(0) as usize);
        for i in 0..count {
            #[cfg(target_arch = "wasm32")]
            let packed = unsafe { u_prop_range_packed(raw_id, i) } as u64;
            #[cfg(not(target_arch = "wasm32"))]
            let packed = u_prop_range_packed(raw_id, i) as u64;
            let lo = (packed & 0xFFFF_FFFF) as u32;
            let hi = (packed >> 32) as u32;
            ranges.push((lo, hi));
        }
        return Some(UnicodeProp::CodePoints(CharSet { ranges }));
    }

    // String property (raw_id <= -2 -> sid = -(raw_id + 2)).
    let sid = -(raw_id + 2);
    #[cfg(target_arch = "wasm32")]
    let cp_count = unsafe { u_str_prop_cp_range_count(sid) };
    #[cfg(not(target_arch = "wasm32"))]
    let cp_count = u_str_prop_cp_range_count(sid);
    let mut ranges = Vec::with_capacity(cp_count.max(0) as usize);
    for i in 0..cp_count {
        #[cfg(target_arch = "wasm32")]
        let packed = unsafe { u_str_prop_cp_range_packed(sid, i) } as u64;
        #[cfg(not(target_arch = "wasm32"))]
        let packed = u_str_prop_cp_range_packed(sid, i) as u64;
        ranges.push(((packed & 0xFFFF_FFFF) as u32, (packed >> 32) as u32));
    }

    #[cfg(target_arch = "wasm32")]
    let seq_count = unsafe { u_str_prop_seq_count(sid) };
    #[cfg(not(target_arch = "wasm32"))]
    let seq_count = u_str_prop_seq_count(sid);
    let mut strings = Vec::with_capacity(seq_count.max(0) as usize);
    for i in 0..seq_count {
        #[cfg(target_arch = "wasm32")]
        let slen = unsafe { u_str_prop_seq_len(sid, i) };
        #[cfg(not(target_arch = "wasm32"))]
        let slen = u_str_prop_seq_len(sid, i);
        let mut seq = Vec::with_capacity(slen.max(0) as usize);
        for p in 0..slen {
            #[cfg(target_arch = "wasm32")]
            let cp = unsafe { u_str_prop_seq_cp(sid, i, p) };
            #[cfg(not(target_arch = "wasm32"))]
            let cp = u_str_prop_seq_cp(sid, i, p);
            if cp >= 0 {
                seq.push(cp as u32);
            }
        }
        strings.push(seq);
    }

    Some(UnicodeProp::Strings {
        chars: CharSet { ranges },
        strings,
    })
}
