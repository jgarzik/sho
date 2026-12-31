//! English collation weights and comparison for Intl.Collator.

use super::IntlCollatorData;

fn strip_ascii_punct(s: &str) -> String {
    s.chars()
        .filter(|c| !c.is_ascii_punctuation() && !c.is_whitespace())
        .collect()
}

/// Maps a Latin character (ASCII, Latin-1 Supplement, Latin Extended-A) to
/// `(base_lowercase, accent_weight, is_uppercase)` for multi-level UCA collation.
fn latin_collation_weights(ch: char) -> (char, u16, bool) {
    if ch.is_ascii_uppercase() {
        return (ch.to_ascii_lowercase(), 0, true);
    }
    if ch.is_ascii_lowercase() {
        return (ch, 0, false);
    }
    match ch {
        'À' => ('a', 2, true),
        'Á' => ('a', 1, true),
        'Â' => ('a', 3, true),
        'Ã' => ('a', 5, true),
        'Ä' => ('a', 4, true),
        'Å' => ('a', 6, true),
        'à' => ('a', 2, false),
        'á' => ('a', 1, false),
        'â' => ('a', 3, false),
        'ã' => ('a', 5, false),
        'ä' => ('a', 4, false),
        'å' => ('a', 6, false),
        'Ç' => ('c', 1, true),
        'ç' => ('c', 1, false),
        'È' => ('e', 2, true),
        'É' => ('e', 1, true),
        'Ê' => ('e', 3, true),
        'Ë' => ('e', 4, true),
        'è' => ('e', 2, false),
        'é' => ('e', 1, false),
        'ê' => ('e', 3, false),
        'ë' => ('e', 4, false),
        'Ì' => ('i', 2, true),
        'Í' => ('i', 1, true),
        'Î' => ('i', 3, true),
        'Ï' => ('i', 4, true),
        'ì' => ('i', 2, false),
        'í' => ('i', 1, false),
        'î' => ('i', 3, false),
        'ï' => ('i', 4, false),
        'Ñ' => ('n', 5, true),
        'ñ' => ('n', 5, false),
        'Ò' => ('o', 2, true),
        'Ó' => ('o', 1, true),
        'Ô' => ('o', 3, true),
        'Õ' => ('o', 5, true),
        'Ö' => ('o', 4, true),
        'Ø' => ('o', 7, true),
        'ò' => ('o', 2, false),
        'ó' => ('o', 1, false),
        'ô' => ('o', 3, false),
        'õ' => ('o', 5, false),
        'ö' => ('o', 4, false),
        'ø' => ('o', 7, false),
        'Ù' => ('u', 2, true),
        'Ú' => ('u', 1, true),
        'Û' => ('u', 3, true),
        'Ü' => ('u', 4, true),
        'ù' => ('u', 2, false),
        'ú' => ('u', 1, false),
        'û' => ('u', 3, false),
        'ü' => ('u', 4, false),
        'Ý' => ('y', 1, true),
        'ý' => ('y', 1, false),
        'ÿ' => ('y', 4, false),
        'Ÿ' => ('y', 4, true),
        'Ā' => ('a', 8, true),
        'ā' => ('a', 8, false),
        'Ă' => ('a', 9, true),
        'ă' => ('a', 9, false),
        'Ą' => ('a', 10, true),
        'ą' => ('a', 10, false),
        'Ć' => ('c', 2, true),
        'ć' => ('c', 2, false),
        'Č' => ('c', 3, true),
        'č' => ('c', 3, false),
        'Ď' => ('d', 1, true),
        'ď' => ('d', 1, false),
        'Ē' => ('e', 8, true),
        'ē' => ('e', 8, false),
        'Ě' => ('e', 9, true),
        'ě' => ('e', 9, false),
        'Ę' => ('e', 10, true),
        'ę' => ('e', 10, false),
        'Ł' => ('l', 1, true),
        'ł' => ('l', 1, false),
        'Ń' => ('n', 1, true),
        'ń' => ('n', 1, false),
        'Ň' => ('n', 2, true),
        'ň' => ('n', 2, false),
        'Ō' => ('o', 8, true),
        'ō' => ('o', 8, false),
        'Ő' => ('o', 9, true),
        'ő' => ('o', 9, false),
        'Ŕ' => ('r', 1, true),
        'ŕ' => ('r', 1, false),
        'Ř' => ('r', 2, true),
        'ř' => ('r', 2, false),
        'Ś' => ('s', 1, true),
        'ś' => ('s', 1, false),
        'Ş' => ('s', 2, true),
        'ş' => ('s', 2, false),
        'Š' => ('s', 3, true),
        'š' => ('s', 3, false),
        'Ť' => ('t', 1, true),
        'ť' => ('t', 1, false),
        'Ū' => ('u', 8, true),
        'ū' => ('u', 8, false),
        'Ů' => ('u', 9, true),
        'ů' => ('u', 9, false),
        'Ű' => ('u', 10, true),
        'ű' => ('u', 10, false),
        'Ź' => ('z', 1, true),
        'ź' => ('z', 1, false),
        'Ż' => ('z', 2, true),
        'ż' => ('z', 2, false),
        'Ž' => ('z', 3, true),
        'ž' => ('z', 3, false),
        _ => (ch, 0, ch.is_uppercase()),
    }
}

fn combining_diacritic_weight(ch: char) -> Option<u16> {
    let cp = ch as u32;
    if !(0x0300..=0x036F).contains(&cp) {
        return None;
    }
    Some(match cp {
        0x0301 => 1, // acute
        0x0300 => 2, // grave
        0x0302 => 3, // circumflex
        0x0308 => 4, // diaeresis
        0x0303 => 5, // tilde
        0x030A => 6, // ring above
        0x0327 => 1, // cedilla
        _ => (cp - 0x0300 + 20) as u16,
    })
}

enum CollationElem {
    Char {
        base: char,
        accent: u16,
        is_upper: bool,
        raw: char,
    },
    Number(String),
}

fn tokenize_collation(s: &str, numeric: bool) -> Vec<CollationElem> {
    let chars: Vec<char> = s.chars().collect();
    let mut elems = Vec::with_capacity(chars.len());
    let mut i = 0usize;
    while i < chars.len() {
        if numeric && chars[i].is_ascii_digit() {
            let start = i;
            while i < chars.len() && chars[i].is_ascii_digit() {
                i += 1;
            }
            let digits: String = chars[start..i].iter().collect();
            let trimmed = digits.trim_start_matches('0');
            elems.push(CollationElem::Number(trimmed.to_owned()));
            continue;
        }
        let c = chars[i];
        i += 1;
        let (base, mut accent, is_upper) = latin_collation_weights(c);
        while i < chars.len()
            && let Some(dw) = combining_diacritic_weight(chars[i])
        {
            if accent == 0 {
                accent = dw;
            } else {
                accent = accent.saturating_mul(31).saturating_add(dw);
            }
            i += 1;
        }
        elems.push(CollationElem::Char {
            base,
            accent,
            is_upper,
            raw: c,
        });
    }
    elems
}

// English primary order for printable ASCII, with punctuation before
// digits. Keep the ordinary letter and non-ASCII paths allocation free.
fn primary_weight(base: char) -> (char, usize) {
    const PUNCTUATION: &str = r#"_-,;:!?.'"()[]{}@*/\&#%`^+<=>|~$"#;
    if base.is_ascii_punctuation() {
        ('!', PUNCTUATION.find(base).unwrap())
    } else {
        (base, 0)
    }
}

pub(super) fn collate_strings(cfg: &IntlCollatorData, a: &str, b: &str) -> i32 {
    let a_owned;
    let b_owned;
    let (sa, sb) = if cfg.ignore_punctuation {
        a_owned = strip_ascii_punct(a);
        b_owned = strip_ascii_punct(b);
        (a_owned.as_str(), b_owned.as_str())
    } else {
        (a, b)
    };
    let ea = tokenize_collation(sa, cfg.numeric);
    let eb = tokenize_collation(sb, cfg.numeric);

    // Pass 1 (Primary): base letters and numeric runs across the whole string.
    let min_len = ea.len().min(eb.len());
    for i in 0..min_len {
        let ord = match (&ea[i], &eb[i]) {
            (CollationElem::Number(na), CollationElem::Number(nb)) => {
                na.len().cmp(&nb.len()).then_with(|| na.cmp(nb))
            }
            (CollationElem::Number(_), CollationElem::Char { base, .. }) => {
                primary_weight('0').cmp(&primary_weight(*base))
            }
            (CollationElem::Char { base, .. }, CollationElem::Number(_)) => {
                primary_weight(*base).cmp(&primary_weight('0'))
            }
            (CollationElem::Char { base: ba, .. }, CollationElem::Char { base: bb, .. }) => {
                primary_weight(*ba).cmp(&primary_weight(*bb))
            }
        };
        if ord != std::cmp::Ordering::Equal {
            return if ord.is_lt() { -1 } else { 1 };
        }
    }
    if ea.len() != eb.len() {
        return if ea.len() < eb.len() { -1 } else { 1 };
    }
    if cfg.sensitivity == "base" {
        return 0;
    }

    // Pass 2 (Secondary): diacritics / accents across the whole string.
    if cfg.sensitivity == "accent" || cfg.sensitivity == "variant" {
        for i in 0..min_len {
            if let (CollationElem::Char { accent: aa, .. }, CollationElem::Char { accent: ab, .. }) =
                (&ea[i], &eb[i])
                && aa != ab
            {
                return if aa < ab { -1 } else { 1 };
            }
        }
        if cfg.sensitivity == "accent" {
            return 0;
        }
    }

    // Pass 3 (Tertiary): case differences across the whole string.
    if cfg.sensitivity == "case" || cfg.sensitivity == "variant" {
        for i in 0..min_len {
            if let (
                CollationElem::Char { is_upper: ua, .. },
                CollationElem::Char { is_upper: ub, .. },
            ) = (&ea[i], &eb[i])
                && ua != ub
            {
                if cfg.case_first == "upper" {
                    return if *ua { -1 } else { 1 };
                }
                // Default / "lower": lowercase before uppercase (UCA en-US default)
                return if *ua { 1 } else { -1 };
            }
        }
    }

    if cfg.sensitivity == "variant" {
        for i in 0..min_len {
            if let (CollationElem::Char { raw: ra, .. }, CollationElem::Char { raw: rb, .. }) =
                (&ea[i], &eb[i])
                && ra != rb
            {
                return if ra < rb { -1 } else { 1 };
            }
        }
    }
    0
}
