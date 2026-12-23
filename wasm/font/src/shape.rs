//! Text shaping for scripts without reordering or joining: Latin, Greek,
//! Cyrillic, and everything else that maps characters to glyphs in order.
//!
//! Text that needs bidi, joining, or syllabic shaping still produces nominal
//! glyphs in logical order, and [`unsupported`] reports how much of it there is.

use std::iter::Peekable;
use std::str::CharIndices;

use sho_gfx::glyph::{Glyph, MAX_RUN_BYTES};

use crate::compositions::{BY_COMPOSED, PAIRS};
use crate::otl::{Budget, Item, position, substitute};
use crate::{Font, FontError};

/// Longest text shaped in one call.
pub const MAX_TEXT: usize = 1 << 20;
const _: () = assert!(MAX_TEXT <= MAX_RUN_BYTES);

/// Shaping switches; both are used for letter-spaced text.
pub const NO_KERNING: u32 = 1;
pub const NO_LIGATURES: u32 = 2;

/// Scripts with their own OpenType feature sets here. Other text uses the
/// default script.
pub const SCRIPTS: [&[u8; 4]; 4] = [b"DFLT", b"latn", b"grek", b"cyrl"];

/// Index into [`SCRIPTS`], or `None` for characters common to all scripts.
fn script(c: char) -> Option<usize> {
    Some(match u32::from(c) {
        0x41..=0x5A | 0x61..=0x7A | 0xAA | 0xBA => 1,
        0xC0..=0x2B8 if !matches!(c, '×' | '÷') => 1,
        0x2E0..=0x2E4 | 0x1D00..=0x1DBF | 0x1E00..=0x1EFF | 0x2C60..=0x2C7F => 1,
        0xA722..=0xA7FF | 0xAB30..=0xAB6F | 0xFB00..=0xFB06 => 1,
        0x37E | 0x385 | 0x387 => return None,
        0x370..=0x3FF | 0x1F00..=0x1FFF => 2,
        0x400..=0x52F | 0x1C80..=0x1C8F | 0x2DE0..=0x2DFF | 0xA640..=0xA69F => 3,
        0..=0x36F | 0x2000..=0x2BFF | 0xFE00..=0xFE2F | 0xE0000..=0xE0FFF => return None,
        _ => 0,
    })
}

/// Nonspacing marks of the supported scripts. Marks of other scripts are
/// recognized through the font's GDEF classes.
fn is_mark(c: char) -> bool {
    matches!(u32::from(c),
        0x300..=0x36F | 0x483..=0x489 | 0x1AB0..=0x1AFF | 0x1DC0..=0x1DFF
        | 0x20D0..=0x20F0 | 0x2DE0..=0x2DFF | 0xA66F..=0xA672 | 0xA674..=0xA67D
        | 0xA69E..=0xA69F | 0xFE20..=0xFE2F)
}

fn is_variation_selector(c: char) -> bool {
    matches!(u32::from(c), 0xFE00..=0xFE0F | 0xE0100..=0xE01EF)
}

/// Characters rendered as nothing unless a font feature consumes them.
fn is_ignorable(c: char) -> bool {
    is_variation_selector(c)
        || matches!(u32::from(c),
            0..=0x1F | 0x7F..=0x9F | 0xAD | 0x34F | 0x61C | 0x180B..=0x180F
            | 0x200B..=0x200F | 0x202A..=0x202E | 0x2060..=0x206F | 0xFEFF
            | 0xE0000..=0xE00FF)
}

/// Whether `c` belongs to a script that needs bidi, joining, or syllabic
/// shaping, none of which is implemented.
fn is_complex(c: char) -> bool {
    matches!(u32::from(c),
        0x590..=0x109F | 0x1100..=0x11FF | 0x1700..=0x18AF | 0x1900..=0x1AAF
        | 0x1B00..=0x1C4F | 0x1CD0..=0x1CFF | 0xA800..=0xA82F | 0xA840..=0xAADF
        | 0xABC0..=0xABFF | 0xD7B0..=0xD7FF | 0xFB1D..=0xFDFF | 0xFE70..=0xFEFE
        | 0x10800..=0x11FFF | 0x1E800..=0x1EFFF)
}

/// Canonical composition of `base` and `mark`.
fn composed(base: char, mark: char) -> Option<char> {
    let key = (u16::try_from(base).ok()?, u16::try_from(mark).ok()?);
    let i = PAIRS.binary_search_by_key(&key, |p| (p.0, p.1)).ok()?;
    char::from_u32(u32::from(PAIRS[i].2))
}

/// Canonical decomposition of `c`, with no mark for plain duplicates.
fn decomposed(c: char) -> Option<(char, Option<char>)> {
    let c = u16::try_from(c).ok()?;
    let pair = |&i: &u16| &PAIRS[usize::from(i)];
    let i = BY_COMPOSED.binary_search_by_key(&c, |i| pair(i).2).ok()?;
    let &(base, mark, _) = pair(&BY_COMPOSED[i]);
    let mark = char::from_u32(u32::from(mark)).filter(|&m| m != '\0');
    Some((char::from_u32(u32::from(base))?, mark))
}

/// Number of characters in `text` that [`Font::shape`] cannot shape properly.
pub fn unsupported(text: &str) -> usize {
    text.chars().filter(|&c| is_complex(c)).count()
}

/// Stand-in advance, as a fraction of the em, for space characters the font
/// lacks.
fn space_width(c: char, upem: i32) -> Option<i32> {
    Some(match u32::from(c) {
        0x2000 | 0x2002 => upem / 2,
        0x2001 | 0x2003 | 0x3000 => upem,
        0x2004 => upem / 3,
        0x2005 => upem / 4,
        0x2006 => upem / 6,
        0x2009 | 0x202F => upem / 5,
        0x200A => upem / 10,
        0x205F => upem * 4 / 18,
        _ => return None,
    })
}

impl Font {
    /// Joins `c` with following combining marks while the font has a glyph for
    /// the composed character. Marks are otherwise unpositioned, so composing
    /// is what makes decomposed text render properly.
    fn compose(&self, mut c: char, it: &mut Peekable<CharIndices>) -> char {
        while let Some(&(_, mark)) = it.peek()
            && is_mark(mark)
            && let Some(joined) = composed(c, mark)
            && self.glyph(joined) != 0
        {
            c = joined;
            it.next();
        }
        c
    }

    /// Splits `c` into characters the font has, or returns false.
    fn decompose(&self, c: char, out: &mut Vec<char>) -> bool {
        if self.glyph(c) != 0 {
            out.push(c);
            return true;
        }
        let Some((base, mark)) = decomposed(c) else {
            return false;
        };
        if mark.is_some_and(|m| self.glyph(m) == 0) || !self.decompose(base, out) {
            return false;
        }
        out.extend(mark);
        true
    }

    /// Glyph and synthesized advance standing in for a character the font
    /// lacks.
    fn substitute_missing(&self, c: char) -> (u16, Option<i32>) {
        let space = self.glyph(' ');
        match c {
            '\u{A0}' => (space, None),
            '\u{2011}' => (self.glyph('\u{2010}'), None),
            _ => match space_width(c, i32::from(self.units_per_em())) {
                Some(w) if space != 0 => (space, Some(w)),
                _ => (0, None),
            },
        }
    }

    /// Maps a script run to glyph items, resolving variation sequences and
    /// canonical equivalents.
    fn map_run(&self, text: &str, base: usize, cluster: &mut u32) -> Vec<Item> {
        let classes = self.gdef().has_classes();
        let item = |c: char, gid: u16, advance: Option<i32>, cluster: u32| {
            let (mark, ignorable) = (is_mark(c), is_ignorable(c));
            let class = if ignorable {
                0
            } else if classes {
                self.gdef().class(gid)
            } else {
                1 + 2 * u8::from(mark)
            };
            Item {
                gid,
                cluster,
                advance,
                class,
                ignorable,
                mark,
                blocks: c == '\u{200C}',
            }
        };
        let mut out = Vec::with_capacity(text.len());
        let mut parts = Vec::new();
        let mut it = text.char_indices().peekable();
        while let Some((i, c)) = it.next() {
            if !(is_mark(c) || is_ignorable(c)) || i + base == 0 {
                *cluster = (base + i) as u32;
            }
            if let Some(&(_, vs)) = it.peek()
                && is_variation_selector(vs)
                && let Some(gid) = self.variant(c, vs)
            {
                it.next();
                out.push(item(c, gid, None, *cluster));
                continue;
            }
            let c = self.compose(c, &mut it);
            let gid = self.glyph(c);
            if gid != 0 {
                out.push(item(c, gid, None, *cluster));
                continue;
            }
            parts.clear();
            if self.decompose(c, &mut parts) {
                out.extend(
                    parts
                        .iter()
                        .map(|&p| item(p, self.glyph(p), None, *cluster)),
                );
            } else {
                let (gid, advance) = self.substitute_missing(c);
                out.push(item(c, gid, advance, *cluster));
            }
        }
        out
    }

    fn shape_run(
        &self,
        mut items: Vec<Item>,
        script: usize,
        flags: u32,
        budget: &mut Budget,
    ) -> Result<Vec<Glyph>, FontError> {
        let limit = |_| FontError::Limit;
        let gdef = self.gdef();
        let plan = self.plan(script);
        let ligatures = flags & NO_LIGATURES == 0;
        substitute(
            self.table(b"GSUB"),
            &plan.gsub,
            gdef,
            ligatures,
            &mut items,
            budget,
        )
        .map_err(limit)?;
        let mut advances: Vec<i32> = items
            .iter()
            .map(|g| g.advance.unwrap_or_else(|| i32::from(self.advance(g.gid))))
            .collect();
        if flags & NO_KERNING == 0 {
            if plan.gpos.is_empty() {
                self.kern_table().apply(&items, &mut advances);
            } else {
                position(
                    self.table(b"GPOS"),
                    &plan.gpos,
                    gdef,
                    &items,
                    &mut advances,
                    budget,
                )
                .map_err(limit)?;
            }
        }
        let space = self.glyph(' ');
        // Like HarfBuzz, trust the font's own mark widths when it has GPOS.
        let zero_marks = self.table(b"GPOS").is_empty();
        Ok(items
            .iter()
            .zip(advances)
            .map(|(g, advance)| Glyph {
                gid: if g.ignorable { space } else { g.gid },
                advance: if g.ignorable || g.class == 3 || (g.mark && zero_marks) {
                    0
                } else {
                    advance
                },
                cluster: g.cluster,
            })
            .collect())
    }

    /// Shapes `text` left to right with `flags` ([`NO_KERNING`],
    /// [`NO_LIGATURES`]).
    pub fn shape(&self, text: &str, flags: u32) -> Result<Vec<Glyph>, FontError> {
        if text.len() > MAX_TEXT {
            return Err(FontError::Limit);
        }
        let mut out = Vec::with_capacity(text.len());
        let mut budget = Budget(500_000 + 256 * text.len());
        // Leading common characters join the first strong script.
        let mut current = text.chars().find_map(script).unwrap_or(0);
        let (mut start, mut cluster) = (0, 0);
        let ends = text
            .char_indices()
            .filter_map(|(i, c)| script(c).map(|s| (i, s)))
            .chain([(text.len(), usize::MAX)]);
        for (i, s) in ends {
            if s == current {
                continue;
            }
            let run = self.map_run(&text[start..i], start, &mut cluster);
            out.extend(self.shape_run(run, current, flags, &mut budget)?);
            (start, current) = (i, s);
        }
        Ok(out)
    }
}
