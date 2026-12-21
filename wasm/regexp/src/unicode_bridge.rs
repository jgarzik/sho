//! Cross-module WebAssembly ABI bridge to `shomado_unicode.wasm`.
//!
//! On `wasm32-unknown-unknown`, functions are imported directly from the peer
//! `"unicode"` module linked in the same `shoken` `Store`. On native targets,
//! this module calls `shomado_unicode`'s pure Rust query functions directly
//! with zero `thread_local!` state or staging marshalling.

use crate::unicode::CharSet;

/// Resolved Unicode property result from `shomado_unicode`.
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

#[inline]
pub fn simple_case_fold(cp: u32) -> u32 {
    if cp < 0x80 {
        return if (0x41..=0x5A).contains(&cp) {
            cp + 32
        } else {
            cp
        };
    }
    // SAFETY: `u_simple_case_fold` is a pure scalar `shomado-unicode` WASM import.
    #[cfg(target_arch = "wasm32")]
    unsafe {
        let Ok(cp_i32) = i32::try_from(cp) else {
            return cp;
        };
        u_simple_case_fold(cp_i32) as u32
    }
    #[cfg(not(target_arch = "wasm32"))]
    {
        shomado_unicode::simple_case_fold(cp)
    }
}

#[cfg(target_arch = "wasm32")]
fn stage_name(expr: &str) -> bool {
    let bytes = expr.as_bytes();
    let Ok(cap) = i32::try_from(bytes.len()) else {
        return false;
    };
    // SAFETY: `u_name_reset` and `u_name_write_u64` are scalar `shomado-unicode`
    // staging imports; `chunk.len()` is in `1..=8` and `cap` fits in `i32`.
    unsafe {
        u_name_reset(cap);
        for chunk in bytes.chunks(8) {
            let mut word: u64 = 0;
            for (i, &b) in chunk.iter().enumerate() {
                word |= u64::from(b) << (i * 8);
            }
            u_name_write_u64(word, chunk.len() as i32);
        }
    }
    true
}

/// Resolves an ECMAScript `\p{...}` / `\P{...}` property expression.
#[cfg(target_arch = "wasm32")]
pub fn lookup_unicode_property(expr: &str, v_mode: bool) -> Option<UnicodeProp> {
    if expr.is_empty() || !expr.is_ascii() || !stage_name(expr) {
        return None;
    }
    // SAFETY: `u_lookup_staged` queries the property name staged above via scalar WASM FFI.
    let raw_id = unsafe { u_lookup_staged(i32::from(v_mode)) };
    if raw_id == -1 {
        return None;
    }
    if raw_id >= 0 {
        // SAFETY: `raw_id >= 0` is a valid code-point property ID returned by `u_lookup_staged`.
        let count = unsafe { u_prop_range_count(raw_id) };
        let mut ranges = Vec::with_capacity(count.max(0) as usize);
        for i in 0..count {
            // SAFETY: `i` is in `0..count` for valid property `raw_id`.
            let packed = unsafe { u_prop_range_packed(raw_id, i) } as u64;
            let lo = (packed & 0xFFFF_FFFF) as u32;
            let hi = (packed >> 32) as u32;
            ranges.push((lo, hi));
        }
        return Some(UnicodeProp::CodePoints(CharSet { ranges }));
    }

    // String property (raw_id <= -2 -> sid = -(raw_id + 2)).
    let sid = -(raw_id + 2);
    // SAFETY: `sid` is a valid string-property ID decoded from `raw_id <= -2`.
    let cp_count = unsafe { u_str_prop_cp_range_count(sid) };
    let mut ranges = Vec::with_capacity(cp_count.max(0) as usize);
    for i in 0..cp_count {
        // SAFETY: `i` is in `0..cp_count` for valid string property `sid`.
        let packed = unsafe { u_str_prop_cp_range_packed(sid, i) } as u64;
        ranges.push(((packed & 0xFFFF_FFFF) as u32, (packed >> 32) as u32));
    }

    // SAFETY: `sid` is a valid string-property ID returned by `u_lookup_staged`.
    let seq_count = unsafe { u_str_prop_seq_count(sid) };
    let mut strings = Vec::with_capacity(seq_count.max(0) as usize);
    for i in 0..seq_count {
        // SAFETY: `i` is in `0..seq_count` for valid string property `sid`.
        let slen = unsafe { u_str_prop_seq_len(sid, i) };
        let mut seq = Vec::with_capacity(slen.max(0) as usize);
        for p in 0..slen {
            // SAFETY: `p` is in `0..slen` for sequence `i` of string property `sid`.
            let cp = unsafe { u_str_prop_seq_cp(sid, i, p) };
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

/// Resolves an ECMAScript `\p{...}` / `\P{...}` property expression directly via `shomado_unicode`.
#[cfg(not(target_arch = "wasm32"))]
pub fn lookup_unicode_property(expr: &str, v_mode: bool) -> Option<UnicodeProp> {
    match shomado_unicode::lookup_property(expr, v_mode)? {
        shomado_unicode::PropertyId::CodePoint(id) => Some(UnicodeProp::CodePoints(CharSet {
            ranges: shomado_unicode::prop_ranges(id).to_vec(),
        })),
        shomado_unicode::PropertyId::Strings(sid) => {
            let ranges = shomado_unicode::str_prop_cp_ranges(sid).to_vec();
            let seq_count = shomado_unicode::str_prop_seq_count(sid);
            let mut strings = Vec::with_capacity(seq_count);
            for idx in 0..seq_count {
                strings.push(shomado_unicode::str_prop_seq(sid, idx).to_vec());
            }
            Some(UnicodeProp::Strings {
                chars: CharSet { ranges },
                strings,
            })
        }
    }
}
