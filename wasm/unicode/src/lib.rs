//! `shomado-unicode`: standalone zero-dependency pure-Rust Unicode 17.0.0 property
//! and simple case-folding component compiled to `shomado_unicode.wasm` and linked
//! into peer `shomado` modules via `shoken`'s same-`Store` library linking.
//!
//! Native `rlib` callers invoke the pure Rust query functions directly with zero
//! `thread_local!` state or staging overhead. The Core 1.0 WebAssembly scalar
//! ABI (`u_*` exports) is compiled exclusively under `#[cfg(target_arch = "wasm32")]`.

#[cfg(target_arch = "wasm32")]
mod abi;
mod tables;

#[cfg(target_arch = "wasm32")]
pub use abi::*;

use std::sync::OnceLock;

#[cfg(target_arch = "wasm32")]
pub(crate) const MAX_NAME_BYTES: usize = 256;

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
            && let Ok(sid) = u16::try_from(idx)
        {
            return Some(PropertyId::Strings(sid));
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

/// Returns `true` if `cp` has the Unicode `ID_Start` binary property.
#[inline]
pub fn is_id_start(cp: u32) -> bool {
    static ID_START_RANGES: OnceLock<&'static [(u32, u32)]> = OnceLock::new();
    let ranges = *ID_START_RANGES
        .get_or_init(|| binary_lookup(tables::BIN_PROPS, "ID_Start").map_or(&[], prop_ranges));
    ranges_contain(ranges, cp)
}

/// Returns `true` if `cp` has the Unicode `ID_Continue` binary property.
#[inline]
pub fn is_id_continue(cp: u32) -> bool {
    static ID_CONTINUE_RANGES: OnceLock<&'static [(u32, u32)]> = OnceLock::new();
    let ranges = *ID_CONTINUE_RANGES
        .get_or_init(|| binary_lookup(tables::BIN_PROPS, "ID_Continue").map_or(&[], prop_ranges));
    ranges_contain(ranges, cp)
}

// ---------------------------------------------------------------------------
// Checked ABI boundary adapters (validated narrowing conversions)
// ---------------------------------------------------------------------------

#[cfg(any(target_arch = "wasm32", test))]
pub(crate) fn prop_range_count_checked(id: i32) -> i32 {
    let Ok(id) = u16::try_from(id) else {
        return 0;
    };
    i32::try_from(prop_ranges(id).len()).unwrap_or(0)
}

#[cfg(any(target_arch = "wasm32", test))]
pub(crate) fn prop_range_packed_checked(id: i32, idx: i32) -> i64 {
    let (Ok(id), Ok(idx)) = (u16::try_from(id), usize::try_from(idx)) else {
        return -1;
    };
    let Some(&(lo, hi)) = prop_ranges(id).get(idx) else {
        return -1;
    };
    (u64::from(lo) | (u64::from(hi) << 32)) as i64
}

#[cfg(any(target_arch = "wasm32", test))]
pub(crate) fn str_prop_cp_range_count_checked(sid: i32) -> i32 {
    let Ok(sid) = u16::try_from(sid) else {
        return 0;
    };
    i32::try_from(str_prop_cp_ranges(sid).len()).unwrap_or(0)
}

#[cfg(any(target_arch = "wasm32", test))]
pub(crate) fn str_prop_cp_range_packed_checked(sid: i32, idx: i32) -> i64 {
    let (Ok(sid), Ok(idx)) = (u16::try_from(sid), usize::try_from(idx)) else {
        return -1;
    };
    let Some(&(lo, hi)) = str_prop_cp_ranges(sid).get(idx) else {
        return -1;
    };
    (u64::from(lo) | (u64::from(hi) << 32)) as i64
}

#[cfg(any(target_arch = "wasm32", test))]
pub(crate) fn str_prop_seq_count_checked(sid: i32) -> i32 {
    let Ok(sid) = u16::try_from(sid) else {
        return 0;
    };
    i32::try_from(str_prop_seq_count(sid)).unwrap_or(0)
}

#[cfg(any(target_arch = "wasm32", test))]
pub(crate) fn str_prop_seq_len_checked(sid: i32, idx: i32) -> i32 {
    let (Ok(sid), Ok(idx)) = (u16::try_from(sid), usize::try_from(idx)) else {
        return 0;
    };
    i32::try_from(str_prop_seq(sid, idx).len()).unwrap_or(0)
}

#[cfg(any(target_arch = "wasm32", test))]
pub(crate) fn str_prop_seq_cp_checked(sid: i32, idx: i32, pos: i32) -> i32 {
    let (Ok(sid), Ok(idx), Ok(pos)) = (
        u16::try_from(sid),
        usize::try_from(idx),
        usize::try_from(pos),
    ) else {
        return -1;
    };
    str_prop_seq(sid, idx)
        .get(pos)
        .and_then(|&cp| i32::try_from(cp).ok())
        .unwrap_or(-1)
}

#[cfg(any(target_arch = "wasm32", test))]
pub(crate) fn simple_case_fold_checked(cp: i32) -> i32 {
    let Ok(cp_u32) = u32::try_from(cp) else {
        return cp;
    };
    i32::try_from(simple_case_fold(cp_u32)).unwrap_or(cp)
}

#[cfg(any(target_arch = "wasm32", test))]
pub(crate) fn is_id_start_checked(cp: i32) -> i32 {
    let Ok(cp_u32) = u32::try_from(cp) else {
        return 0;
    };
    i32::from(is_id_start(cp_u32))
}

#[cfg(any(target_arch = "wasm32", test))]
pub(crate) fn is_id_continue_checked(cp: i32) -> i32 {
    let Ok(cp_u32) = u32::try_from(cp) else {
        return 0;
    };
    i32::from(is_id_continue(cp_u32))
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

        // White_Space uses ECMA-262 Table 66 alias `space` (not UCD short name `WSpace`).
        let ws = lookup_property("White_Space", false);
        assert!(ws.is_some());
        assert_eq!(lookup_property("space", false), ws);
        assert_eq!(lookup_property("WSpace", false), None);
        if let Some(PropertyId::CodePoint(id)) = ws {
            assert!(ranges_contain(prop_ranges(id), 0x20));
            assert!(ranges_contain(prop_ranges(id), 0x00A0));
            assert!(!ranges_contain(prop_ranges(id), 'A' as u32));
        }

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

        // Native ID_Start / ID_Continue helpers (ECMA-262 identifier lexing)
        assert!(is_id_start('π' as u32));
        assert!(!is_id_start(0x0AFD)); // Gujarati sign (combining mark -> ID_Continue only)
        assert!(is_id_continue(0x0AFD));
        assert!(!is_id_start(0x11_0000));
        assert!(!is_id_continue(0x11_0000));
    }

    #[test]
    fn checked_abi_rejects_narrowing_truncation_and_negative_ids() {
        // ID 0 is a valid property; `0x1_0000` (65536) must NOT wrap to 0!
        let valid_id = match lookup_property("ASCII", false) {
            Some(PropertyId::CodePoint(id)) => i32::from(id),
            other => panic!("expected ASCII, got {other:?}"),
        };
        assert!(prop_range_count_checked(valid_id) > 0);
        assert_eq!(prop_range_count_checked(valid_id + 0x1_0000), 0);
        assert_eq!(prop_range_packed_checked(valid_id + 0x1_0000, 0), -1);
        assert_eq!(prop_range_count_checked(-1), 0);
        assert_eq!(prop_range_packed_checked(valid_id, -1), -1);
        assert_eq!(prop_range_count_checked(i32::MAX), 0);
        assert_eq!(prop_range_count_checked(i32::MIN), 0);

        // Same for string property IDs (`0` is valid, `0x1_0000` must NOT wrap to `0`).
        let valid_sid = match lookup_property("Basic_Emoji", true) {
            Some(PropertyId::Strings(sid)) => i32::from(sid),
            other => panic!("expected Basic_Emoji, got {other:?}"),
        };
        assert!(
            str_prop_cp_range_count_checked(valid_sid) > 0
                || str_prop_seq_count_checked(valid_sid) > 0
        );
        assert_eq!(str_prop_cp_range_count_checked(valid_sid + 0x1_0000), 0);
        assert_eq!(
            str_prop_cp_range_packed_checked(valid_sid + 0x1_0000, 0),
            -1
        );
        assert_eq!(str_prop_seq_count_checked(valid_sid + 0x1_0000), 0);
        assert_eq!(str_prop_seq_len_checked(valid_sid + 0x1_0000, 0), 0);
        assert_eq!(str_prop_seq_cp_checked(valid_sid + 0x1_0000, 0, 0), -1);
        assert_eq!(str_prop_seq_cp_checked(valid_sid, -1, 0), -1);
        assert_eq!(str_prop_seq_cp_checked(valid_sid, 0, -1), -1);

        // Negative code points rejected cleanly.
        assert_eq!(is_id_start_checked('π' as i32), 1);
        assert_eq!(is_id_start_checked(-1), 0);
        assert_eq!(is_id_continue_checked(-1), 0);
        assert_eq!(simple_case_fold_checked(-5), -5);
    }
}
