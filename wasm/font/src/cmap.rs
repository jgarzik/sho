//! Character to glyph mapping (`cmap` formats 0, 4, 6, 12, 13, and 14).

use crate::reader::{sub16, u8_at, u16_at, u32_at, uint_at};

/// How code points are translated before the subtable lookup.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Encoding {
    Unicode,
    /// Microsoft symbol: ASCII and Latin-1 also live at U+F000.
    Symbol,
    MacRoman,
}

/// Preferred subtables, stored as offsets into the `cmap` table.
#[derive(Clone, Copy)]
pub struct Cmap {
    base: usize,
    encoding: Encoding,
    /// Format 14 variation sequences.
    variations: Option<usize>,
}

/// Mac OS Roman code points for bytes `0x80..=0xFF`.
const MAC_ROMAN: [u16; 128] = [
    0xC4, 0xC5, 0xC7, 0xC9, 0xD1, 0xD6, 0xDC, 0xE1, 0xE0, 0xE2, 0xE4, 0xE3, 0xE5, 0xE7, 0xE9, 0xE8,
    0xEA, 0xEB, 0xED, 0xEC, 0xEE, 0xEF, 0xF1, 0xF3, 0xF2, 0xF4, 0xF6, 0xF5, 0xFA, 0xF9, 0xFB, 0xFC,
    0x2020, 0xB0, 0xA2, 0xA3, 0xA7, 0x2022, 0xB6, 0xDF, 0xAE, 0xA9, 0x2122, 0xB4, 0xA8, 0x2260,
    0xC6, 0xD8, 0x221E, 0xB1, 0x2264, 0x2265, 0xA5, 0xB5, 0x2202, 0x2211, 0x220F, 0x03C0, 0x222B,
    0xAA, 0xBA, 0x03A9, 0xE6, 0xF8, 0xBF, 0xA1, 0xAC, 0x221A, 0x0192, 0x2248, 0x2206, 0xAB, 0xBB,
    0x2026, 0xA0, 0xC0, 0xC3, 0xD5, 0x0152, 0x0153, 0x2013, 0x2014, 0x201C, 0x201D, 0x2018, 0x2019,
    0xF7, 0x25CA, 0xFF, 0x0178, 0x2044, 0x20AC, 0x2039, 0x203A, 0xFB01, 0xFB02, 0x2021, 0xB7,
    0x201A, 0x201E, 0x2030, 0xC2, 0xCA, 0xC1, 0xCB, 0xC8, 0xCD, 0xCE, 0xCF, 0xCC, 0xD3, 0xD4,
    0xF8FF, 0xD2, 0xDA, 0xDB, 0xD9, 0x0131, 0x02C6, 0x02DC, 0xAF, 0x02D8, 0x02D9, 0x02DA, 0xB8,
    0x02DD, 0x02DB, 0x02C7,
];

impl Cmap {
    /// Picks the subtables to use, in HarfBuzz's order of preference.
    pub fn parse(t: &[u8]) -> Option<Self> {
        let count = usize::from(u16_at(t, 2)?);
        let mut best: Option<(usize, usize, Encoding)> = None;
        let mut variations = None;
        for rec in t.get(4..)?.as_chunks::<8>().0.iter().take(count) {
            let (Some(p), Some(e), Some(off)) = (u16_at(rec, 0), u16_at(rec, 2), u32_at(rec, 4))
            else {
                continue;
            };
            let base = off as usize;
            let Some(format) = u16_at(t, base) else {
                continue;
            };
            if format == 14 {
                variations = Some(base);
                continue;
            }
            let (rank, encoding) = match (p, e) {
                (3, 0) => (0, Encoding::Symbol),
                (3, 10) => (1, Encoding::Unicode),
                (0, 6) => (2, Encoding::Unicode),
                (0, 4) => (3, Encoding::Unicode),
                (3, 1) => (4, Encoding::Unicode),
                (0, 0..=3) => (8 - usize::from(e), Encoding::Unicode),
                (1, 0) => (9, Encoding::MacRoman),
                _ => continue,
            };
            if matches!(format, 0 | 4 | 6 | 12 | 13) && best.is_none_or(|b| rank < b.0) {
                best = Some((rank, base, encoding));
            }
        }
        let (_, base, encoding) = best?;
        Some(Self {
            base,
            encoding,
            variations,
        })
    }

    /// Nominal glyph for `cp`, or 0.
    pub fn glyph(&self, t: &[u8], cp: u32) -> u16 {
        let raw = |cp| lookup(t.get(self.base..).unwrap_or(&[]), cp).unwrap_or(0);
        match self.encoding {
            Encoding::Unicode => raw(cp),
            Encoding::Symbol => match raw(cp) {
                0 if cp <= 0xFF => raw(0xF000 + cp),
                g => g,
            },
            Encoding::MacRoman if cp < 0x80 => raw(cp),
            Encoding::MacRoman => MAC_ROMAN
                .iter()
                .position(|&m| u32::from(m) == cp)
                .map_or(0, |i| raw(0x80 + i as u32)),
        }
    }

    /// Glyph for `cp` followed by variation selector `vs`, or `None` when the
    /// font does not support the sequence.
    pub fn variant(&self, t: &[u8], cp: u32, vs: u32) -> Option<u16> {
        let v = t.get(self.variations?..)?;
        let count = u32_at(v, 6)? as usize;
        let rec = v.get(10..)?;
        let i = search(count, |i| uint_at(rec, i.checked_mul(11)?, 3), vs as usize)?;
        let rec = rec.get(i * 11..)?;
        let (default, custom) = (u32_at(rec, 3)? as usize, u32_at(rec, 7)? as usize);
        if custom != 0 {
            let m = v.get(custom..)?;
            let n = u32_at(m, 0)? as usize;
            let key = |i: usize| uint_at(m, i.checked_mul(5)?.checked_add(4)?, 3);
            if let Some(i) = search(n, key, cp as usize) {
                return u16_at(m, 4 + i * 5 + 3);
            }
        }
        if default != 0 {
            let m = v.get(default..)?;
            let n = u32_at(m, 0)? as usize;
            let key = |i: usize| uint_at(m, i.checked_mul(4)?.checked_add(4)?, 3);
            let i = upper(n, key, cp as usize)?.checked_sub(1)?;
            let extra = usize::from(u8_at(m, 4 + i * 4 + 3)?);
            if cp as usize <= key(i)? + extra {
                return Some(self.glyph(t, cp)).filter(|&g| g != 0);
            }
        }
        None
    }
}

/// Number of leading records whose key is `<= want`.
fn upper(n: usize, key: impl Fn(usize) -> Option<usize>, want: usize) -> Option<usize> {
    let (mut lo, mut hi) = (0, n);
    while lo < hi {
        let mid = lo + (hi - lo) / 2;
        if key(mid)? <= want {
            lo = mid + 1;
        } else {
            hi = mid;
        }
    }
    Some(lo)
}

fn search(n: usize, key: impl Fn(usize) -> Option<usize>, want: usize) -> Option<usize> {
    let i = upper(n, &key, want)?.checked_sub(1)?;
    (key(i)? == want).then_some(i)
}

fn lookup(s: &[u8], cp: u32) -> Option<u16> {
    match u16_at(s, 0)? {
        0 => u8_at(s, 6 + usize::from(u8::try_from(cp).ok()?)).map(u16::from),
        4 => format4(s, u16::try_from(cp).ok()?),
        6 => {
            let i = cp.checked_sub(u32::from(u16_at(s, 6)?))?;
            if i >= u32::from(u16_at(s, 8)?) {
                return None;
            }
            u16_at(s, 10 + 2 * i as usize)
        }
        f @ (12 | 13) => {
            let n = u32_at(s, 12)? as usize;
            let rec = s.get(16..)?;
            let key = |i: usize| u32_at(rec, i.checked_mul(12)?).map(|v| v as usize);
            let i = upper(n, key, cp as usize)?.checked_sub(1)?;
            let field = |k| u32_at(rec, i * 12 + k);
            if cp > field(4)? {
                return None;
            }
            let step = if f == 12 { cp - field(0)? } else { 0 };
            u16::try_from(field(8)?.checked_add(step)?).ok()
        }
        _ => None,
    }
}

fn format4(s: &[u8], cp: u16) -> Option<u16> {
    let segs = usize::from(u16_at(s, 6)? / 2);
    let (ends, starts) = (14, 16 + segs * 2);
    let (mut lo, mut hi) = (0, segs);
    while lo < hi {
        let mid = (lo + hi) / 2;
        if u16_at(s, ends + 2 * mid)? < cp {
            lo = mid + 1;
        } else {
            hi = mid;
        }
    }
    if lo == segs {
        return None;
    }
    let start = u16_at(s, starts + 2 * lo)?;
    let skip = cp.checked_sub(start)?;
    let delta = u16_at(s, starts + 2 * (segs + lo))?;
    let at = starts + 2 * (2 * segs + lo);
    match u16_at(s, at)? {
        0 => Some(cp.wrapping_add(delta)),
        off => match u16_at(s, at + usize::from(off) + 2 * usize::from(skip))? {
            0 => None,
            g => Some(g.wrapping_add(delta)),
        },
    }
}

/// Reads a `name` string: the typographic family, then the legacy family,
/// preferring Windows US English.
pub fn family_name(t: &[u8]) -> String {
    let find = || -> Option<String> {
        let count = usize::from(u16_at(t, 2)?);
        let store = sub16(t, 4)?;
        let mut best: Option<(usize, String)> = None;
        for rec in t.get(6..)?.as_chunks::<12>().0.iter().take(count) {
            let f = |i: usize| u16_at(rec, 2 * i).unwrap_or(0);
            let id_rank = match f(3) {
                16 => 0,
                1 => 8,
                _ => continue,
            };
            let rank = id_rank
                + match (f(0), f(2)) {
                    (3, 0x409) => 0,
                    (0, _) => 1,
                    (3, _) => 2,
                    (1, 0) => 3,
                    _ => continue,
                };
            if best.as_ref().is_some_and(|b| b.0 <= rank) {
                continue;
            }
            let start = usize::from(f(5));
            let Some(raw) = store.get(start..start + usize::from(f(4))) else {
                continue;
            };
            let text = if f(0) == 1 {
                raw.iter().map(|&b| mac_char(b)).collect()
            } else {
                let units = raw
                    .as_chunks::<2>()
                    .0
                    .iter()
                    .map(|p| u16::from_be_bytes(*p));
                char::decode_utf16(units)
                    .map(|c| c.unwrap_or('\u{FFFD}'))
                    .collect()
            };
            best = Some((rank, text));
        }
        best.map(|b| b.1)
    };
    find().unwrap_or_default()
}

fn mac_char(b: u8) -> char {
    let cp = match b.checked_sub(0x80) {
        Some(i) => u32::from(MAC_ROMAN[usize::from(i)]),
        None => u32::from(b),
    };
    char::from_u32(cp).unwrap_or('\u{FFFD}')
}
