//! `shomado-unicode`: standalone zero-dependency pure-Rust Unicode 17.0.0 property
//! and simple case-folding component compiled to `shomado_unicode.wasm` and linked
//! into `shomado_regexp.wasm` via `shoken`'s same-`Store` library linking.
//!
//! All exported `u_*` functions use Core 1.0 WebAssembly scalar (`i32`/`i64`)
//! signatures over isolated linear memory with zero ambient imports.

mod tables;

use std::cell::RefCell;

const MAX_NAME_BYTES: usize = 256;

/// Result of looking up an ECMAScript `\p{...}` / `\P{...}` Unicode property expression.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PropertyId {
    /// Code-point property (General_Category, Binary property, Script, or Script_Extensions).
    CodePoint(u16),
    /// ES2024 property of strings (`v`-flag only; index into `STR_PROP_DESCS`).
    Strings(u16),
}

fn binary_lookup(table: &[(&str, u16)], key: &str) -> Option<u16> {
    table
        .binary_search_by(|(k, _)| (*k).cmp(key))
        .ok()
        .map(|i| table[i].1)
}

/// Parses and resolves an ECMAScript Unicode property expression (`value` or
/// `name=value`, case-sensitive, no surrounding whitespace).
///
/// String properties (`Basic_Emoji`, `RGI_Emoji`, etc.) are only accepted when
/// `unicode_sets` (`v`-flag) is `true`.
pub fn lookup_property(expr: &str, unicode_sets: bool) -> Option<PropertyId> {
    if expr.is_empty() || !expr.is_ascii() {
        return None;
    }
    if let Some((name, value)) = expr.split_once('=') {
        if value.contains('=') || name.is_empty() || value.is_empty() {
            return None;
        }
        match name {
            "General_Category" | "gc" => {
                binary_lookup(tables::GC_PROPS, value).map(PropertyId::CodePoint)
            }
            "Script" | "sc" => binary_lookup(tables::SC_PROPS, value).map(PropertyId::CodePoint),
            "Script_Extensions" | "scx" => {
                binary_lookup(tables::SCX_PROPS, value).map(PropertyId::CodePoint)
            }
            _ => None,
        }
    } else {
        // Lone property name: Binary property of code points, General_Category
        // value, or (in `v`-mode only) Binary property of strings.
        if let Some(id) = binary_lookup(tables::BIN_PROPS, expr) {
            return Some(PropertyId::CodePoint(id));
        }
        if let Some(id) = binary_lookup(tables::GC_PROPS, expr) {
            return Some(PropertyId::CodePoint(id));
        }
        if unicode_sets
            && let Some(idx) = tables::STR_PROP_DESCS
                .iter()
                .position(|(name, ..)| *name == expr)
        {
            return Some(PropertyId::Strings(idx as u16));
        }
        None
    }
}

/// Returns the sorted, coalesced inclusive `(lo, hi)` code-point ranges for a
/// code-point property ID.
pub fn prop_ranges(id: u16) -> &'static [(u32, u32)] {
    let Some(&(off, len)) = tables::PROP_DESCS.get(usize::from(id)) else {
        return &[];
    };
    &tables::RANGES[off as usize..(off + len) as usize]
}

/// Returns the sorted inclusive single-code-point ranges belonging to ES2024
/// string property `sid`.
pub fn str_prop_cp_ranges(sid: u16) -> &'static [(u32, u32)] {
    let Some(&(_, ro, rl, _, _)) = tables::STR_PROP_DESCS.get(usize::from(sid)) else {
        return &[];
    };
    &tables::RANGES[ro as usize..(ro + rl) as usize]
}

/// Returns the number of multi-code-point sequences in ES2024 string property `sid`.
pub fn str_prop_seq_count(sid: u16) -> usize {
    tables::STR_PROP_DESCS
        .get(usize::from(sid))
        .map_or(0, |&(_, _, _, _, sl)| sl as usize)
}

/// Returns the `idx`-th multi-code-point sequence of ES2024 string property `sid`.
pub fn str_prop_seq(sid: u16, idx: usize) -> &'static [u32] {
    let Some(&(_, _, _, so, sl)) = tables::STR_PROP_DESCS.get(usize::from(sid)) else {
        return &[];
    };
    if idx >= sl as usize {
        return &[];
    }
    let (cp_off, cp_len) = tables::STR_SEQ_DESCS[so as usize + idx];
    &tables::STR_CP_POOL[cp_off as usize..cp_off as usize + usize::from(cp_len)]
}

/// Unicode 17.0.0 Simple Case Folding (`CaseFolding.txt` status `C` + `S`).
#[inline]
pub fn simple_case_fold(cp: u32) -> u32 {
    if cp < 0x80 {
        if (0x41..=0x5A).contains(&cp) {
            return cp + 32;
        }
        return cp;
    }
    match tables::SIMPLE_CASE_FOLD.binary_search_by_key(&cp, |&(src, _)| src) {
        Ok(idx) => tables::SIMPLE_CASE_FOLD[idx].1,
        Err(_) => cp,
    }
}

/// Returns `true` if code point `cp` belongs to sorted inclusive `ranges`.
#[inline]
pub fn ranges_contain(ranges: &[(u32, u32)], cp: u32) -> bool {
    ranges
        .binary_search_by(|&(lo, hi)| {
            if cp < lo {
                std::cmp::Ordering::Greater
            } else if cp > hi {
                std::cmp::Ordering::Less
            } else {
                std::cmp::Ordering::Equal
            }
        })
        .is_ok()
}

// ---------------------------------------------------------------------------
// Core 1.0 WebAssembly scalar ABI (`u_*` exports)
// ---------------------------------------------------------------------------

thread_local! {
    static NAME_BUF: RefCell<Vec<u8>> = const { RefCell::new(Vec::new()) };
}

#[unsafe(no_mangle)]
pub extern "C" fn u_name_reset(cap_bytes: i32) {
    NAME_BUF.with(|b| {
        let mut buf = b.borrow_mut();
        buf.clear();
        let cap = (cap_bytes.max(0) as usize).min(MAX_NAME_BYTES);
        if buf.capacity() < cap {
            buf.reserve(cap);
        }
    });
}

#[unsafe(no_mangle)]
pub extern "C" fn u_name_write_u64(word: u64, count_bytes: i32) {
    let count = count_bytes.clamp(0, 8) as usize;
    NAME_BUF.with(|b| {
        let mut buf = b.borrow_mut();
        if buf.len().saturating_add(count) > MAX_NAME_BYTES {
            return;
        }
        for i in 0..count {
            buf.push(((word >> (i * 8)) & 0xFF) as u8);
        }
    });
}

/// Resolves the staged property name.
///
/// Returns:
/// - `>= 0`: code-point property ID
/// - `<= -2`: ES2024 string property ID encoded as `-(sid + 2)`
/// - `-1`: invalid / unknown property expression
#[unsafe(no_mangle)]
pub extern "C" fn u_lookup_staged(v_mode: i32) -> i32 {
    NAME_BUF.with(|b| {
        let buf = b.borrow();
        let Ok(expr) = std::str::from_utf8(&buf) else {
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
    if id < 0 {
        return 0;
    }
    prop_ranges(id as u16).len() as i32
}

#[unsafe(no_mangle)]
pub extern "C" fn u_prop_range_packed(id: i32, idx: i32) -> i64 {
    if id < 0 || idx < 0 {
        return -1;
    }
    let Some(&(lo, hi)) = prop_ranges(id as u16).get(idx as usize) else {
        return -1;
    };
    (u64::from(lo) | (u64::from(hi) << 32)) as i64
}

#[unsafe(no_mangle)]
pub extern "C" fn u_str_prop_cp_range_count(sid: i32) -> i32 {
    if sid < 0 {
        return 0;
    }
    str_prop_cp_ranges(sid as u16).len() as i32
}

#[unsafe(no_mangle)]
pub extern "C" fn u_str_prop_cp_range_packed(sid: i32, idx: i32) -> i64 {
    if sid < 0 || idx < 0 {
        return -1;
    }
    let Some(&(lo, hi)) = str_prop_cp_ranges(sid as u16).get(idx as usize) else {
        return -1;
    };
    (u64::from(lo) | (u64::from(hi) << 32)) as i64
}

#[unsafe(no_mangle)]
pub extern "C" fn u_str_prop_seq_count(sid: i32) -> i32 {
    if sid < 0 {
        return 0;
    }
    str_prop_seq_count(sid as u16) as i32
}

#[unsafe(no_mangle)]
pub extern "C" fn u_str_prop_seq_len(sid: i32, idx: i32) -> i32 {
    if sid < 0 || idx < 0 {
        return 0;
    }
    str_prop_seq(sid as u16, idx as usize).len() as i32
}

#[unsafe(no_mangle)]
pub extern "C" fn u_str_prop_seq_cp(sid: i32, idx: i32, pos: i32) -> i32 {
    if sid < 0 || idx < 0 || pos < 0 {
        return -1;
    }
    str_prop_seq(sid as u16, idx as usize)
        .get(pos as usize)
        .map_or(-1, |&cp| cp as i32)
}

#[unsafe(no_mangle)]
pub extern "C" fn u_simple_case_fold(cp: i32) -> i32 {
    if cp < 0 {
        return cp;
    }
    simple_case_fold(cp as u32) as i32
}

/// Returns `1` if `cp` has the Unicode `ID_Start` binary property, else `0`.
#[unsafe(no_mangle)]
pub extern "C" fn u_is_id_start(cp: i32) -> i32 {
    if cp < 0 {
        return 0;
    }
    let Some(id) = binary_lookup(tables::BIN_PROPS, "ID_Start") else {
        return 0;
    };
    i32::from(ranges_contain(prop_ranges(id), cp as u32))
}

/// Returns `1` if `cp` has the Unicode `ID_Continue` binary property, else `0`.
#[unsafe(no_mangle)]
pub extern "C" fn u_is_id_continue(cp: i32) -> i32 {
    if cp < 0 {
        return 0;
    }
    let Some(id) = binary_lookup(tables::BIN_PROPS, "ID_Continue") else {
        return 0;
    };
    i32::from(ranges_contain(prop_ranges(id), cp as u32))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn binary_gc_script_and_string_property_lookups() {
        // Binary properties & aliases
        let ascii = match lookup_property("ASCII", false) {
            Some(PropertyId::CodePoint(id)) => id,
            other => panic!("expected ASCII, got {other:?}"),
        };
        assert_eq!(prop_ranges(ascii), &[(0x00, 0x7F)]);

        let alpha = match lookup_property("Alpha", false) {
            Some(PropertyId::CodePoint(id)) => id,
            other => panic!("expected Alpha, got {other:?}"),
        };
        assert!(ranges_contain(prop_ranges(alpha), 'A' as u32));
        assert!(ranges_contain(prop_ranges(alpha), 'Ω' as u32));
        assert!(!ranges_contain(prop_ranges(alpha), '5' as u32));

        // General_Category short, long, and composite forms
        let letter = match lookup_property("L", false) {
            Some(PropertyId::CodePoint(id)) => id,
            other => panic!("expected L, got {other:?}"),
        };
        let gc_letter = match lookup_property("General_Category=Letter", false) {
            Some(PropertyId::CodePoint(id)) => id,
            other => panic!("expected General_Category=Letter, got {other:?}"),
        };
        assert_eq!(letter, gc_letter);
        assert!(ranges_contain(prop_ranges(letter), 'é' as u32));
        assert!(!ranges_contain(prop_ranges(letter), '9' as u32));

        // Script vs Script_Extensions
        let sc_greek = match lookup_property("sc=Greek", false) {
            Some(PropertyId::CodePoint(id)) => id,
            other => panic!("expected sc=Greek, got {other:?}"),
        };
        assert!(ranges_contain(prop_ranges(sc_greek), 'π' as u32));
        assert!(!ranges_contain(prop_ranges(sc_greek), 'a' as u32));

        let scx_han = match lookup_property("scx=Hani", false) {
            Some(PropertyId::CodePoint(id)) => id,
            other => panic!("expected scx=Hani, got {other:?}"),
        };
        // U+3001 IDEOGRAPHIC COMMA has Script=Common, Script_Extensions={Bopo, Hang, Hani, Hira, Kana, Yiii}
        assert!(ranges_contain(prop_ranges(scx_han), 0x3001));

        // Invalid forms must be rejected strictly
        assert_eq!(lookup_property("gc=Any", false), None);
        assert_eq!(lookup_property("gc=ASCII", false), None);
        assert_eq!(lookup_property(" Letter ", false), None);
        assert_eq!(lookup_property("letter", false), None);
        assert_eq!(lookup_property("Basic_Emoji", false), None);

        // ES2024 string properties require v-mode
        let rgi_flag = match lookup_property("RGI_Emoji_Flag_Sequence", true) {
            Some(PropertyId::Strings(sid)) => sid,
            other => panic!("expected RGI_Emoji_Flag_Sequence, got {other:?}"),
        };
        assert!(str_prop_seq_count(rgi_flag) > 200);
        // US flag U+1F1FA U+1F1F8
        let has_us = (0..str_prop_seq_count(rgi_flag))
            .any(|i| str_prop_seq(rgi_flag, i) == [0x1F1FA, 0x1F1F8]);
        assert!(has_us);

        // Simple Case Folding (Kelvin sign U+212A -> 'k', Long S U+017F -> 's', Greek Sigma)
        assert_eq!(simple_case_fold(0x212A), 'k' as u32);
        assert_eq!(simple_case_fold(0x017F), 's' as u32);
        assert_eq!(simple_case_fold('Ω' as u32), 'ω' as u32);

        // Unicode ID_Start / ID_Continue exports (ECMA-262 identifier lexing)
        assert_eq!(u_is_id_start('π' as i32), 1);
        assert_eq!(u_is_id_start(0x0AFD), 0); // Gujarati sign (combining mark -> ID_Continue only)
        assert_eq!(u_is_id_continue(0x0AFD), 1);
        assert_eq!(u_is_id_start(-1), 0);
        assert_eq!(u_is_id_continue(-1), 0);
    }
}
