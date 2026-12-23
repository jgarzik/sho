//! WOFF2 (W3C Recommendation): shared Brotli stream, compact directory, and
//! the `glyf`/`loca`/`hmtx` transforms.
//!
//! Transformed glyphs are rebuilt in an uncompacted but equivalent `glyf`
//! encoding. TrueType instructions are dropped because nothing executes them.

use crate::FontError;
use crate::brotli::{BrotliError, decompress};
use crate::container::{MAX_DECOMPRESSED, MAX_TABLES, Tables, Tag, known_flavor};
use crate::reader::{Cursor, i16_at, u16_at, u32_at};

const KNOWN_TAGS: [&Tag; 63] = [
    b"cmap", b"head", b"hhea", b"hmtx", b"maxp", b"name", b"OS/2", b"post", b"cvt ", b"fpgm",
    b"glyf", b"loca", b"prep", b"CFF ", b"VORG", b"EBDT", b"EBLC", b"gasp", b"hdmx", b"kern",
    b"LTSH", b"PCLT", b"VDMX", b"vhea", b"vmtx", b"BASE", b"GDEF", b"GPOS", b"GSUB", b"EBSC",
    b"JSTF", b"MATH", b"CBDT", b"CBLC", b"COLR", b"CPAL", b"SVG ", b"sbix", b"acnt", b"avar",
    b"bdat", b"bloc", b"bsln", b"cvar", b"fdsc", b"feat", b"fmtx", b"fvar", b"gvar", b"hsty",
    b"just", b"lcar", b"mort", b"morx", b"opbd", b"prop", b"trak", b"Zapf", b"Silf", b"Glat",
    b"Gloc", b"Feat", b"Sill",
];

const BAD: FontError = FontError::Malformed;

/// `UIntBase128`: up to five 7-bit groups without leading zeros.
fn base128(c: &mut Cursor) -> Option<usize> {
    let mut v = 0u32;
    for i in 0..5 {
        let b = c.u8()?;
        if (i == 0 && b == 0x80) || v & 0xFE00_0000 != 0 {
            return None;
        }
        v = (v << 7) | u32::from(b & 0x7F);
        if b & 0x80 == 0 {
            return Some(v as usize);
        }
    }
    None
}

/// `255UInt16`.
fn short255(c: &mut Cursor) -> Option<usize> {
    Some(match c.u8()? {
        253 => usize::from(c.u16()?),
        255 => usize::from(c.u8()?) + 253,
        254 => usize::from(c.u8()?) + 506,
        v => usize::from(v),
    })
}

struct Entry {
    tag: Tag,
    transformed: bool,
    start: usize,
    len: usize,
}

fn directory(c: &mut Cursor, count: usize) -> Option<(Vec<Entry>, usize)> {
    let mut entries = Vec::with_capacity(count);
    let mut total = 0usize;
    for _ in 0..count {
        let flags = c.u8()?;
        let tag = match KNOWN_TAGS.get(usize::from(flags & 63)) {
            Some(t) => **t,
            None => *c.take(4)?.first_chunk::<4>()?,
        };
        let orig = base128(c)?;
        // `glyf` and `loca` use version 3 for "not transformed", others 0.
        let transformed = if matches!(&tag, b"glyf" | b"loca") {
            flags >> 6 != 3
        } else {
            flags >> 6 != 0
        };
        let len = if transformed { base128(c)? } else { orig };
        entries.push(Entry {
            tag,
            transformed,
            start: total,
            len,
        });
        total = total.checked_add(len)?;
    }
    Some((entries, total))
}

/// Table indices of face `index` within a collection header.
fn collection(c: &mut Cursor, index: usize) -> Result<Vec<usize>, FontError> {
    c.u32().ok_or(BAD)?;
    let fonts = short255(c).ok_or(BAD)?;
    if index >= fonts {
        return Err(FontError::Missing);
    }
    let mut chosen = Vec::new();
    for i in 0..fonts {
        let n = short255(c).ok_or(BAD)?;
        c.u32().ok_or(BAD)?;
        for _ in 0..n {
            let t = short255(c).ok_or(BAD)?;
            if i == index {
                chosen.push(t);
            }
        }
    }
    Ok(chosen)
}

pub fn unpack(data: &[u8], index: usize) -> Result<Tables, FontError> {
    let flavor = data
        .get(4..8)
        .and_then(|f| f.first_chunk::<4>())
        .ok_or(BAD)?;
    let count = usize::from(u16_at(data, 12).ok_or(BAD)?);
    let packed = u32_at(data, 20).ok_or(BAD)? as usize;
    let mut c = Cursor {
        d: data.get(48..).ok_or(BAD)?,
    };
    let (entries, total) = directory(&mut c, count).ok_or(BAD)?;
    if total > MAX_DECOMPRESSED {
        return Err(FontError::Limit);
    }
    let picked = if flavor == b"ttcf" {
        collection(&mut c, index)?
    } else if index != 0 {
        return Err(FontError::Missing);
    } else if known_flavor(flavor) {
        (0..entries.len()).collect()
    } else {
        return Err(FontError::Unsupported);
    };
    let stream = decompress(c.take(packed).ok_or(BAD)?, total).map_err(|e| match e {
        BrotliError::Limit => FontError::Limit,
        BrotliError::Truncated | BrotliError::Corrupt => BAD,
    })?;

    // The first entry for a tag wins, so duplicates cannot multiply work.
    let mut face: Vec<(&Entry, &[u8])> = Vec::new();
    for i in picked {
        let e = entries.get(i).ok_or(BAD)?;
        if !face.iter().any(|(f, _)| f.tag == e.tag) {
            if face.len() == MAX_TABLES {
                return Err(BAD);
            }
            face.push((e, stream.get(e.start..e.start + e.len).ok_or(BAD)?));
        }
    }
    let find = |tag: &Tag| face.iter().find(|(e, _)| &e.tag == tag);
    let mut out = Tables::default();
    let mut x_mins = Vec::new();
    for (e, bytes) in &face {
        match (&e.tag, e.transformed) {
            (_, false) => out.add(e.tag, bytes),
            (b"glyf", true) => {
                let g = rebuild_glyf(bytes).ok_or(BAD)?;
                out.add(*b"glyf", &g.glyf);
                out.add(*b"loca", &g.loca);
                out.rebuilt_loca = true;
                x_mins = g.x_mins;
            }
            // Rebuilt with `glyf` above, or after it below.
            (b"loca" | b"hmtx", true) => {}
            _ => return Err(BAD),
        }
        if out.data.len() > MAX_DECOMPRESSED {
            return Err(FontError::Limit);
        }
    }
    if let Some((_, bytes)) = find(b"hmtx").filter(|(e, _)| e.transformed) {
        let long = find(b"hhea").and_then(|(_, t)| u16_at(t, 34)).ok_or(BAD)?;
        let hmtx = rebuild_hmtx(bytes, usize::from(long), &x_mins).ok_or(BAD)?;
        out.add(*b"hmtx", &hmtx);
    }
    Ok(out)
}

struct Rebuilt {
    glyf: Vec<u8>,
    /// Always 32-bit offsets.
    loca: Vec<u8>,
    x_mins: Vec<i16>,
}

/// Decodes one coordinate delta from the triplet encoding (section 5.2).
fn triplet(flag: u8, c: &mut Cursor) -> Option<(i32, i32)> {
    let f = i32::from(flag & 0x7F);
    let neg = |bit: i32, v: i32| if f & bit != 0 { v } else { -v };
    let mut byte = || c.u8().map(i32::from);
    Some(match f {
        0..10 => (0, neg(1, ((f & 14) << 7) + byte()?)),
        10..20 => (neg(1, (((f - 10) & 14) << 7) + byte()?), 0),
        20..84 => {
            let (k, b) = (f - 20, byte()?);
            (
                neg(1, 1 + (k & 0x30) + (b >> 4)),
                neg(2, 1 + ((k & 0x0C) << 2) + (b & 15)),
            )
        }
        84..120 => {
            let k = f - 84;
            let x = 1 + ((k / 12) << 8) + byte()?;
            (neg(1, x), neg(2, 1 + (((k % 12) >> 2) << 8) + byte()?))
        }
        120..124 => {
            let (a, b, d) = (byte()?, byte()?, byte()?);
            (neg(1, (a << 4) + (b >> 4)), neg(2, ((b & 15) << 8) + d))
        }
        _ => {
            let x = (byte()? << 8) + byte()?;
            (neg(1, x), neg(2, (byte()? << 8) + byte()?))
        }
    })
}

fn put(out: &mut Vec<u8>, v: i16) {
    out.extend_from_slice(&v.to_be_bytes());
}

fn rebuild_glyf(d: &[u8]) -> Option<Rebuilt> {
    let mut c = Cursor { d };
    c.u16()?;
    let options = c.u16()?;
    let count = usize::from(c.u16()?);
    c.u16()?;
    let mut sizes = [0usize; 7];
    for s in &mut sizes {
        *s = c.u32()? as usize;
    }
    let mut stream = |i: usize| {
        Some(Cursor {
            d: c.take(sizes[i])?,
        })
    };
    let mut contours = stream(0)?;
    let mut points = stream(1)?;
    let mut flags = stream(2)?;
    let mut glyphs = stream(3)?;
    let mut composites = stream(4)?;
    let mut boxes = stream(5)?;
    stream(6)?;
    if options & 1 != 0 {
        c.take(count.div_ceil(8))?;
    }
    let box_bits = boxes.take(count.div_ceil(32) * 4)?;

    let mut out = Rebuilt {
        glyf: Vec::new(),
        loca: Vec::with_capacity(count * 4 + 4),
        x_mins: Vec::with_capacity(count),
    };
    for i in 0..count {
        out.loca
            .extend_from_slice(&u32::try_from(out.glyf.len()).ok()?.to_be_bytes());
        let explicit = box_bits[i / 8] & (0x80 >> (i % 8)) != 0;
        let n = contours.u16()?;
        if n == 0 {
            if explicit {
                return None;
            }
            out.x_mins.push(0);
            continue;
        }
        let g = &mut out.glyf;
        let start = g.len();
        put(g, n as i16);
        g.extend_from_slice(if explicit { boxes.take(8)? } else { &[0; 8] });
        if n == 0xFFFF {
            if !explicit {
                return None;
            }
            composite(g, &mut composites, &mut glyphs)?;
        } else {
            let bounds = simple(g, n, &mut points, &mut flags, &mut glyphs)?;
            if !explicit {
                for (k, v) in bounds.into_iter().enumerate() {
                    g[start + 2 + 2 * k..][..2].copy_from_slice(&v.to_be_bytes());
                }
            }
        }
        if !g.len().is_multiple_of(2) {
            g.push(0);
        }
        out.x_mins.push(i16_at(g, start + 2)?);
        if out.glyf.len() > MAX_DECOMPRESSED {
            return None;
        }
    }
    out.loca
        .extend_from_slice(&u32::try_from(out.glyf.len()).ok()?.to_be_bytes());
    Some(out)
}

/// Copies component records, skipping any instructions.
fn composite(g: &mut Vec<u8>, comps: &mut Cursor, glyphs: &mut Cursor) -> Option<()> {
    let mut instructions = false;
    loop {
        let flags = u16_at(comps.d, 0)?;
        let args = if flags & 1 != 0 { 4 } else { 2 };
        let scale = match flags & 0xC8 {
            f if f & 0x08 != 0 => 2,
            f if f & 0x40 != 0 => 4,
            f if f & 0x80 != 0 => 8,
            _ => 0,
        };
        g.extend_from_slice(comps.take(4 + args + scale)?);
        instructions |= flags & 0x100 != 0;
        if flags & 0x20 == 0 {
            break;
        }
    }
    if instructions {
        short255(glyphs)?;
    }
    Some(())
}

/// Rebuilds a simple glyph body and returns `[xMin, yMin, xMax, yMax]`.
fn simple(
    g: &mut Vec<u8>,
    contours: u16,
    points: &mut Cursor,
    flags: &mut Cursor,
    glyphs: &mut Cursor,
) -> Option<[i16; 4]> {
    let mut total = 0usize;
    for _ in 0..contours {
        total += short255(points)?;
        let last = u16::try_from(total.checked_sub(1)?).ok()?;
        g.extend_from_slice(&last.to_be_bytes());
    }
    put(g, 0);
    let flags = flags.take(total)?;
    let (mut xs, mut ys) = (Vec::new(), Vec::new());
    let (mut x, mut y) = (0i16, 0i16);
    let mut b = [i16::MAX, i16::MAX, i16::MIN, i16::MIN];
    for &f in flags {
        let (dx, dy) = triplet(f, glyphs)?;
        let (dx, dy) = (dx as i16, dy as i16);
        // On-curve bit, plus "same as previous" when a delta is zero.
        let mut flag = u8::from(f & 0x80 == 0);
        if dx == 0 {
            flag |= 0x10;
        } else {
            put(&mut xs, dx);
        }
        if dy == 0 {
            flag |= 0x20;
        } else {
            put(&mut ys, dy);
        }
        g.push(flag);
        (x, y) = (x.wrapping_add(dx), y.wrapping_add(dy));
        b = [b[0].min(x), b[1].min(y), b[2].max(x), b[3].max(y)];
    }
    g.extend_from_slice(&xs);
    g.extend_from_slice(&ys);
    short255(glyphs)?;
    Some(if flags.is_empty() { [0; 4] } else { b })
}

fn rebuild_hmtx(d: &[u8], long: usize, x_mins: &[i16]) -> Option<Vec<u8>> {
    let mut c = Cursor { d };
    let flags = c.u8()?;
    if flags & 0xFC != 0 || flags & 3 == 0 || long == 0 || long > x_mins.len() {
        return None;
    }
    let advances = c.take(long * 2)?;
    let mut out = Vec::with_capacity(long * 2 + x_mins.len() * 2);
    for (i, &x) in x_mins.iter().enumerate() {
        if i < long {
            out.extend_from_slice(&advances[2 * i..2 * i + 2]);
        }
        let omitted = flags & if i < long { 1 } else { 2 } != 0;
        put(&mut out, if omitted { x } else { c.u16()? as i16 });
    }
    Some(out)
}
