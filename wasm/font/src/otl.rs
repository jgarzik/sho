//! OpenType layout tables: script and feature selection, glyph classes, GSUB
//! substitution, and GPOS pair kerning.
//!
//! Contextual lookups (GSUB 5, 6, and 8; GPOS 7 and 8) and mark attachment are
//! not implemented and are left out of the collected lookups.

use crate::reader::{i16_at, sub16, u8_at, u16_at, u32_at};

/// Always-on substitution features.
const REQUIRED: [&[u8; 4]; 3] = [b"ccmp", b"locl", b"rlig"];
/// Substitution features disabled along with ligatures by letter-spacing.
const LIGATURES: [&[u8; 4]; 3] = [b"liga", b"clig", b"calt"];

/// Glyph being shaped.
#[derive(Clone, Copy, Debug)]
pub struct Item {
    pub gid: u16,
    pub cluster: u32,
    /// Width replacing the font's own, for synthesized spaces.
    pub advance: Option<i32>,
    /// GDEF class: 1 base, 2 ligature, 3 mark, 4 component, 0 unknown.
    pub class: u8,
    /// Default-ignorable code point (joiners, selectors, soft hyphen).
    pub ignorable: bool,
    /// Nonspacing mark by its character, whatever GDEF says.
    pub mark: bool,
    /// Zero-width non-joiner: blocks ligatures instead of being skipped.
    pub blocks: bool,
}

/// Approximate glyph set for rejecting lookups quickly.
#[derive(Clone, Copy, Default)]
struct Digest([u64; 2]);

impl Digest {
    fn add_range(&mut self, a: u16, b: u16) {
        for (word, shift) in self.0.iter_mut().zip([0, 6]) {
            let (lo, hi) = (a >> shift, b >> shift);
            if hi.wrapping_sub(lo) >= 63 {
                *word = u64::MAX;
            } else {
                for v in lo..=hi {
                    *word |= 1 << (v & 63);
                }
            }
        }
    }

    fn may_have(&self, g: u16) -> bool {
        self.0[0] >> (g & 63) & self.0[1] >> ((g >> 6) & 63) & 1 != 0
    }
}

struct Lookup {
    /// Offset of the lookup table within GSUB or GPOS.
    at: usize,
    flags: u16,
    digest: Digest,
    /// Runs only while ligatures are enabled.
    ligature: bool,
}

/// Lookups of the enabled features for one script, in application order.
#[derive(Default)]
pub struct Lookups {
    list: Vec<Lookup>,
}

impl Lookups {
    pub fn is_empty(&self) -> bool {
        self.list.is_empty()
    }
}

/// Remaining subtable probes for one shaping call.
pub struct Budget(pub usize);

impl Budget {
    #[inline]
    fn spend(&mut self) -> bool {
        self.0 = self.0.saturating_sub(1);
        self.0 != 0
    }
}

/// Index of `gid` in a Coverage table.
fn coverage(c: &[u8], gid: u16) -> Option<usize> {
    let count = usize::from(u16_at(c, 2)?);
    let format = u16_at(c, 0)?;
    let (mut lo, mut hi) = (0, count);
    while lo < hi {
        let mid = (lo + hi) / 2;
        let at = 4 + mid * if format == 1 { 2 } else { 6 };
        let first = u16_at(c, at)?;
        let last = if format == 1 {
            first
        } else {
            u16_at(c, at + 2)?
        };
        if gid < first {
            hi = mid;
        } else if gid > last {
            lo = mid + 1;
        } else if format == 1 {
            return Some(mid);
        } else {
            return Some(usize::from(u16_at(c, at + 4)?) + usize::from(gid - first));
        }
    }
    None
}

/// Adds the glyphs of a Coverage table to `out`. When the budget runs out the
/// digest accepts everything, which is slower but still correct.
fn digest_coverage(c: &[u8], out: &mut Digest, budget: &mut Budget) -> Option<()> {
    let count = usize::from(u16_at(c, 2)?);
    let size = if u16_at(c, 0)? == 1 { 2 } else { 6 };
    for rec in c.get(4..)?.chunks_exact(size).take(count) {
        if !budget.spend() {
            *out = Digest([u64::MAX; 2]);
            return None;
        }
        let first = u16_at(rec, 0)?;
        out.add_range(first, u16_at(rec, 2).unwrap_or(first).max(first));
    }
    Some(())
}

/// Class of `gid` in a ClassDef table, 0 when unlisted.
fn class_of(c: &[u8], gid: u16) -> u16 {
    let find = || match u16_at(c, 0)? {
        1 => {
            let i = gid.checked_sub(u16_at(c, 2)?)?;
            (i < u16_at(c, 4)?).then(|| u16_at(c, 6 + 2 * usize::from(i)))?
        }
        2 => {
            let (mut lo, mut hi) = (0, usize::from(u16_at(c, 2)?));
            while lo < hi {
                let mid = (lo + hi) / 2;
                let at = 4 + mid * 6;
                if gid < u16_at(c, at)? {
                    hi = mid;
                } else if gid > u16_at(c, at + 2)? {
                    lo = mid + 1;
                } else {
                    return u16_at(c, at + 4);
                }
            }
            None
        }
        _ => None,
    };
    find().unwrap_or(0)
}

/// Glyph classification from GDEF.
#[derive(Clone, Copy)]
pub struct Gdef<'a>(pub &'a [u8]);

impl Gdef<'_> {
    /// Whether the font classifies glyphs at all.
    pub fn has_classes(&self) -> bool {
        sub16(self.0, 4).is_some()
    }

    pub fn class(&self, gid: u16) -> u8 {
        sub16(self.0, 4).map_or(0, |c| class_of(c, gid) as u8)
    }

    fn mark_attach(&self, gid: u16) -> u16 {
        sub16(self.0, 10).map_or(0, |c| class_of(c, gid))
    }

    fn in_mark_set(&self, set: u16, gid: u16) -> bool {
        let find = || {
            let sets = sub16(self.0, 12)?;
            if set >= u16_at(sets, 2)? {
                return None;
            }
            let off = u32_at(sets, 4 + 4 * usize::from(set))?;
            coverage(sets.get(off as usize..)?, gid)
        };
        find().is_some()
    }
}

/// Script tags whose text needs no reordering, joining, or cluster shaping.
pub fn simple_script(tag: &[u8]) -> bool {
    matches!(
        tag,
        b"DFLT"
            | b"dflt"
            | b"latn"
            | b"grek"
            | b"cyrl"
            | b"armn"
            | b"geor"
            | b"hani"
            | b"kana"
            | b"bopo"
            | b"yi  "
            | b"cher"
            | b"cans"
            | b"ethi"
            | b"goth"
            | b"runr"
            | b"ogam"
            | b"copt"
            | b"glag"
            | b"tfng"
            | b"math"
            | b"musc"
            | b"brai"
            | b"ital"
            | b"dsrt"
            | b"osge"
            | b"vai "
            | b"lisu"
            | b"byzm"
    )
}

/// Script tags listed by a GSUB or GPOS table.
pub fn scripts(t: &[u8]) -> impl Iterator<Item = &[u8]> {
    let list = sub16(t, 4).unwrap_or(&[]);
    let count = usize::from(u16_at(list, 0).unwrap_or(0));
    list.get(2..)
        .unwrap_or(&[])
        .as_chunks::<6>()
        .0
        .iter()
        .take(count)
        .map(|r| &r[..4])
}

/// Feature indices of the default language system for `script`.
fn default_features(t: &[u8], script: &[u8; 4]) -> Option<Vec<u16>> {
    let list = sub16(t, 4)?;
    let find = |tag: &[u8]| {
        let i = scripts(t).position(|s| s == tag)?;
        sub16(list, 2 + 6 * i + 4)
    };
    let table = find(script)
        .or_else(|| find(b"DFLT"))
        .or_else(|| find(b"dflt"))
        .or_else(|| find(b"latn"))?;
    let sys = sub16(table, 0)?;
    let required = u16_at(sys, 2).filter(|&i| i != 0xFFFF);
    let count = usize::from(u16_at(sys, 4)?);
    let listed = (0..count).map_while(|i| u16_at(sys, 6 + 2 * i));
    Some(required.into_iter().chain(listed).collect())
}

/// Subtable `i` of the lookup at `l`, with extension lookups resolved to their
/// real type.
fn subtable(l: &[u8], i: usize, extension: u16) -> Option<(u16, &[u8])> {
    let kind = u16_at(l, 0)?;
    let s = sub16(l, 6 + 2 * i)?;
    if kind == extension {
        let kind = u16_at(s, 2)?;
        return Some((kind, s.get(u32_at(s, 4)? as usize..)?));
    }
    Some((kind, s))
}

/// Which table a lookup list belongs to.
#[derive(Clone, Copy, PartialEq, Eq)]
pub enum Kind {
    Gsub,
    Gpos,
}

impl Kind {
    const fn extension(self) -> u16 {
        match self {
            Self::Gsub => 7,
            Self::Gpos => 9,
        }
    }

    fn supports(self, lookup: u16) -> bool {
        match self {
            Self::Gsub => matches!(lookup, 1 | 2 | 4),
            Self::Gpos => matches!(lookup, 1 | 2),
        }
    }
}

/// Most table records visited while collecting lookups for one script; real
/// fonts need a few thousand.
const COLLECT_STEPS: usize = 1 << 18;

/// Collects the lookups to run for `script`.
pub fn collect(t: &[u8], kind: Kind, script: &[u8; 4]) -> Lookups {
    let mut budget = Budget(COLLECT_STEPS);
    let mut out = Lookups::default();
    let mut wanted: Vec<(u16, bool)> = Vec::new();
    let (Some(features), Some(lookups)) = (sub16(t, 6), sub16(t, 8)) else {
        return out;
    };
    let feature_count = u16_at(features, 0).unwrap_or(0);
    for f in default_features(t, script).unwrap_or_default() {
        let rec = 2 + 6 * usize::from(f);
        let Some(tag) = features.get(rec..rec + 4).filter(|_| f < feature_count) else {
            continue;
        };
        let has = |set: &[&[u8; 4]]| set.iter().any(|w| w.as_slice() == tag);
        let ligature = match kind {
            Kind::Gsub if has(&REQUIRED) => false,
            Kind::Gsub if has(&LIGATURES) => true,
            Kind::Gpos if tag == b"kern" => false,
            _ => continue,
        };
        let Some(table) = sub16(features, rec + 4).filter(|_| budget.spend()) else {
            continue;
        };
        let count = usize::from(u16_at(table, 2).unwrap_or(0));
        wanted.extend(
            (0..count)
                .take_while(|_| budget.spend())
                .map_while(|i| Some((u16_at(table, 4 + 2 * i)?, ligature))),
        );
    }
    // A lookup shared with an always-on feature sorts as always-on.
    wanted.sort_unstable();
    wanted.dedup_by_key(|w| w.0);
    let lookup_count = u16_at(lookups, 0).unwrap_or(0);
    for (i, ligature) in wanted {
        let at = 2 + 2 * usize::from(i);
        let Some(l) = sub16(lookups, at).filter(|_| i < lookup_count) else {
            continue;
        };
        let mut digest = Digest::default();
        let mut supported = false;
        for n in 0..subtables(l) {
            if !budget.spend() {
                digest = Digest([u64::MAX; 2]);
                break;
            }
            let Some((k, s)) = subtable(l, n, kind.extension()) else {
                continue;
            };
            if kind.supports(k) {
                supported = true;
                if let Some(c) = sub16(s, 2) {
                    // A truncated coverage simply matches fewer glyphs.
                    let _ = digest_coverage(c, &mut digest, &mut budget);
                }
            }
        }
        if supported {
            out.list.push(Lookup {
                at: t.len() - l.len(),
                flags: u16_at(l, 2).unwrap_or(0),
                digest,
                ligature,
            });
        }
    }
    out
}

fn subtables(l: &[u8]) -> usize {
    usize::from(u16_at(l, 4).unwrap_or(0))
}

/// Everything a lookup needs while it runs.
struct Pass<'a> {
    lookup: &'a [u8],
    flags: u16,
    /// Mark filtering set, when the lookup uses one.
    mark_set: Option<u16>,
    gdef: Gdef<'a>,
    kind: Kind,
}

impl<'a> Pass<'a> {
    fn new(t: &'a [u8], l: &Lookup, gdef: Gdef<'a>, kind: Kind) -> Option<Self> {
        let lookup = t.get(l.at..)?;
        let mark_set = if l.flags & 0x10 != 0 {
            u16_at(lookup, 6 + 2 * subtables(lookup))
        } else {
            None
        };
        Some(Self {
            lookup,
            flags: l.flags,
            mark_set,
            gdef,
            kind,
        })
    }

    /// Whether the lookup flags exclude `g`.
    fn ignores(&self, g: &Item) -> bool {
        match g.class {
            1 => self.flags & 2 != 0,
            2 => self.flags & 4 != 0,
            3 if self.flags & 8 != 0 => true,
            3 => match (self.mark_set, self.flags >> 8) {
                (Some(set), _) => !self.gdef.in_mark_set(set, g.gid),
                (None, 0) => false,
                (None, ty) => self.gdef.mark_attach(g.gid) != ty,
            },
            _ => false,
        }
    }

    /// Position of the next glyph after `i` that takes part in matching.
    fn next(&self, items: &[Item], i: usize) -> Option<usize> {
        let skip =
            |g: &Item| self.ignores(g) || (g.ignorable && !(g.blocks && self.kind == Kind::Gsub));
        (i + 1..items.len()).find(|&j| !skip(&items[j]))
    }
}

/// A run grew beyond its bound, or the font exhausted the work budget.
pub struct Exhausted;

/// Applies GSUB lookups to `items` in place.
pub fn substitute(
    t: &[u8],
    lookups: &Lookups,
    gdef: Gdef,
    ligatures: bool,
    items: &mut Vec<Item>,
    budget: &mut Budget,
) -> Result<(), Exhausted> {
    let max = items.len() * 8 + 1_024;
    for l in lookups.list.iter().filter(|l| ligatures || !l.ligature) {
        if !items.iter().any(|g| l.digest.may_have(g.gid)) {
            continue;
        }
        let Some(p) = Pass::new(t, l, gdef, Kind::Gsub) else {
            continue;
        };
        // Lookups never look backwards, so output accumulates separately and
        // substitution stays linear in the run length.
        let mut out = Vec::with_capacity(items.len());
        let mut i = 0;
        while i < items.len() {
            let mut used = 0;
            if l.digest.may_have(items[i].gid) && !p.ignores(&items[i]) {
                for n in 0..subtables(p.lookup) {
                    if !budget.spend() {
                        return Err(Exhausted);
                    }
                    let Some((k, s)) = subtable(p.lookup, n, 7) else {
                        continue;
                    };
                    if let Some(n) = substitute_at(&p, k, s, items, i, &mut out, budget) {
                        used = n;
                        break;
                    }
                }
            }
            if used == 0 {
                out.push(items[i]);
                used = 1;
            }
            i += used;
            if out.len() > max {
                return Err(Exhausted);
            }
        }
        *items = out;
    }
    Ok(())
}

/// Tries one subtable at `i`. On a match, appends the replacement glyphs to
/// `out` and returns how many input glyphs were consumed.
fn substitute_at(
    p: &Pass,
    kind: u16,
    s: &[u8],
    items: &[Item],
    i: usize,
    out: &mut Vec<Item>,
    budget: &mut Budget,
) -> Option<usize> {
    if !p.kind.supports(kind) {
        return None;
    }
    let from = items[i];
    let cov = coverage(sub16(s, 2)?, from.gid)?;
    let replace = |gid: u16, fallback: u8| Item {
        gid,
        class: if p.gdef.has_classes() {
            p.gdef.class(gid)
        } else {
            fallback
        },
        ignorable: false,
        ..from
    };
    match kind {
        1 => {
            let to = if u16_at(s, 0)? == 1 {
                from.gid.wrapping_add(u16_at(s, 4)?)
            } else if cov < usize::from(u16_at(s, 4)?) {
                u16_at(s, 6 + 2 * cov)?
            } else {
                return None;
            };
            out.push(replace(to, from.class));
            Some(1)
        }
        2 => {
            if cov >= usize::from(u16_at(s, 4)?) {
                return None;
            }
            let seq = sub16(s, 6 + 2 * cov)?;
            let gids = seq.get(2..2 + 2 * usize::from(u16_at(seq, 0)?))?;
            budget.0 = budget.0.saturating_sub(gids.len());
            // An empty sequence deletes the glyph.
            for g in gids.as_chunks::<2>().0 {
                out.push(replace(u16::from_be_bytes(*g), from.class));
            }
            Some(1)
        }
        _ => {
            if cov >= usize::from(u16_at(s, 4)?) {
                return None;
            }
            let ligs = sub16(s, 6 + 2 * cov)?;
            for n in 0..usize::from(u16_at(ligs, 0)?) {
                if !budget.spend() {
                    return None;
                }
                let Some(lig) = sub16(ligs, 2 + 2 * n) else {
                    continue;
                };
                let Some(matched) = match_ligature(p, lig, items, i) else {
                    continue;
                };
                let last = *matched.last()?;
                let span = &items[i..=last];
                let cluster = span.iter().map(|g| g.cluster).min()?;
                out.push(Item {
                    cluster,
                    mark: from.mark && span.iter().all(|g| g.mark),
                    ..replace(u16_at(lig, 0)?, 2)
                });
                // Glyphs skipped inside the ligature follow it.
                out.extend((i..=last).filter(|j| !matched.contains(j)).map(|j| Item {
                    cluster,
                    ..items[j]
                }));
                return Some(span.len());
            }
            None
        }
    }
}

/// Positions of the glyphs forming ligature `lig` starting at `i`.
fn match_ligature(p: &Pass, lig: &[u8], items: &[Item], i: usize) -> Option<Vec<usize>> {
    let mut matched = vec![i];
    let mut at = i;
    for c in 1..usize::from(u16_at(lig, 2)?) {
        let want = u16_at(lig, 2 + 2 * c)?;
        at = p.next(items, at).filter(|&j| items[j].gid == want)?;
        matched.push(at);
    }
    Some(matched)
}

/// Horizontal advance adjustment of a ValueRecord in `format` at `at`.
fn x_advance(s: &[u8], at: usize, format: u16) -> i32 {
    if format & 4 == 0 {
        return 0;
    }
    let before = (format & 3).count_ones() as usize;
    i16_at(s, at + 2 * before).map_or(0, i32::from)
}

/// Applies GPOS single and pair adjustments to advances.
pub fn position(
    t: &[u8],
    lookups: &Lookups,
    gdef: Gdef,
    items: &[Item],
    advances: &mut [i32],
    budget: &mut Budget,
) -> Result<(), Exhausted> {
    for l in &lookups.list {
        let Some(p) = Pass::new(t, l, gdef, Kind::Gpos) else {
            continue;
        };
        let mut i = 0;
        while i < items.len() {
            let mut next = i + 1;
            if l.digest.may_have(items[i].gid) && !p.ignores(&items[i]) {
                for n in 0..subtables(p.lookup) {
                    if !budget.spend() {
                        return Err(Exhausted);
                    }
                    let Some((k, s)) = subtable(p.lookup, n, 9) else {
                        continue;
                    };
                    let hit = match k {
                        1 => single(s, items[i].gid).map(|v| {
                            advances[i] += v;
                            i + 1
                        }),
                        2 => pair(&p, s, items, i, advances),
                        _ => None,
                    };
                    if let Some(to) = hit {
                        next = to;
                        break;
                    }
                }
            }
            i = next;
        }
    }
    Ok(())
}

/// Advance adjustment for `gid` from a SinglePos subtable.
fn single(s: &[u8], gid: u16) -> Option<i32> {
    let cov = coverage(sub16(s, 2)?, gid)?;
    let format = u16_at(s, 4)?;
    let at = if u16_at(s, 0)? == 1 {
        6
    } else if cov < usize::from(u16_at(s, 6)?) {
        8 + cov * 2 * format.count_ones() as usize
    } else {
        return None;
    };
    Some(x_advance(s, at, format))
}

/// Applies a PairPos subtable, returning the next index to visit.
fn pair(p: &Pass, s: &[u8], items: &[Item], i: usize, advances: &mut [i32]) -> Option<usize> {
    let cov = coverage(sub16(s, 2)?, items[i].gid)?;
    let j = p.next(items, i)?;
    let (f1, f2) = (u16_at(s, 4)?, u16_at(s, 6)?);
    let size = |f: u16| 2 * f.count_ones() as usize;
    let right = items[j].gid;
    let at = if u16_at(s, 0)? == 1 {
        if cov >= usize::from(u16_at(s, 8)?) {
            return None;
        }
        let set = sub16(s, 10 + 2 * cov)?;
        let rec = 2 + size(f1) + size(f2);
        let (mut lo, mut hi) = (0, usize::from(u16_at(set, 0)?));
        loop {
            if lo >= hi {
                return None;
            }
            let mid = (lo + hi) / 2;
            let g = u16_at(set, 2 + mid * rec)?;
            if g == right {
                break s.len() - set.len() + 2 + mid * rec + 2;
            } else if g < right {
                lo = mid + 1;
            } else {
                hi = mid;
            }
        }
    } else {
        let (n1, n2) = (u16_at(s, 12)?, u16_at(s, 14)?);
        let c1 = sub16(s, 8).map_or(0, |c| class_of(c, items[i].gid));
        let c2 = sub16(s, 10).map_or(0, |c| class_of(c, right));
        if c1 >= n1 || c2 >= n2 {
            return None;
        }
        let index = usize::from(c1) * usize::from(n2) + usize::from(c2);
        16 + index * (size(f1) + size(f2))
    };
    advances[i] += x_advance(s, at, f1);
    advances[j] += x_advance(s, at + size(f1), f2);
    Some(if f2 != 0 { j + 1 } else { j })
}

/// Pair lookup in a legacy `kern` table (format 0, horizontal).
pub struct KernTable<'a>(Vec<&'a [u8]>);

impl<'a> KernTable<'a> {
    pub fn parse(t: &'a [u8]) -> Self {
        // Version 0 is Microsoft's 16-bit header, 1.0 Apple's 32-bit one.
        let apple = u32_at(t, 0) == Some(0x0001_0000);
        let count = if apple {
            u32_at(t, 4).unwrap_or(0) as usize
        } else {
            usize::from(u16_at(t, 2).unwrap_or(0))
        };
        let mut rest = t.get(if apple { 8 } else { 4 }..).unwrap_or(&[]);
        let mut out = Vec::new();
        for i in 0..count.min(64) {
            let header = if apple { 8 } else { 6 };
            let (len, format, horizontal) = if apple {
                (
                    u32_at(rest, 0).unwrap_or(0) as usize,
                    u8_at(rest, 5),
                    u8_at(rest, 4).is_some_and(|c| c & 0xE0 == 0),
                )
            } else {
                (
                    usize::from(u16_at(rest, 2).unwrap_or(0)),
                    u8_at(rest, 4),
                    u8_at(rest, 5).is_some_and(|c| c & 7 == 1),
                )
            };
            let Some(body) = rest.get(header..) else {
                break;
            };
            if format == Some(0) && horizontal {
                out.push(body);
            }
            // The 16-bit length overflows on large tables; the last subtable
            // always extends to the end.
            match rest.get(len..) {
                Some(next) if len >= header && i + 1 < count => rest = next,
                _ => break,
            }
        }
        Self(out)
    }

    fn get(&self, left: u16, right: u16) -> i32 {
        let want = (u32::from(left) << 16) | u32::from(right);
        self.0
            .iter()
            .filter_map(|s| {
                let (mut lo, mut hi) = (0, usize::from(u16_at(s, 0)?));
                while lo < hi {
                    let mid = (lo + hi) / 2;
                    // A 16-bit pair count can exceed the data actually present.
                    let Some(key) = u32_at(s, 8 + mid * 6) else {
                        hi = mid;
                        continue;
                    };
                    match key.cmp(&want) {
                        std::cmp::Ordering::Equal => {
                            return i16_at(s, 8 + mid * 6 + 4);
                        }
                        std::cmp::Ordering::Less => lo = mid + 1,
                        std::cmp::Ordering::Greater => hi = mid,
                    }
                }
                None
            })
            .map(i32::from)
            .sum()
    }

    /// Kerns neighboring non-mark glyphs.
    pub fn apply(&self, items: &[Item], advances: &mut [i32]) {
        if self.0.is_empty() {
            return;
        }
        let mut left: Option<usize> = None;
        for j in 0..items.len() {
            if items[j].class == 3 || items[j].ignorable {
                continue;
            }
            if let Some(i) = left {
                advances[i] += self.get(items[i].gid, items[j].gid);
            }
            left = Some(j);
        }
    }
}
