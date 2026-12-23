//! WebP lossless (VP8L) bitstream decoding.

use crate::ImageError;
use crate::canvas::alloc;
use crate::vp8l_transform::Transform;

const LENGTH_CODES: usize = 24;
const DISTANCE_CODES: usize = 40;
/// Primary lookup width; longer codes use a second level.
const TABLE_BITS: u32 = 8;
/// Total prefix-table entries per image, bounding memory for hostile groups.
const MAX_TABLE_ENTRIES: usize = 1 << 24;

/// Nearby-pixel distances: high nibble is rows up, low nibble is `8 - dx`.
const NEAR: [u8; 120] = [
    0x18, 0x07, 0x17, 0x19, 0x28, 0x06, 0x27, 0x29, 0x16, 0x1a, 0x26, 0x2a, 0x38, 0x05, 0x37, 0x39,
    0x15, 0x1b, 0x36, 0x3a, 0x25, 0x2b, 0x48, 0x04, 0x47, 0x49, 0x14, 0x1c, 0x35, 0x3b, 0x46, 0x4a,
    0x24, 0x2c, 0x58, 0x45, 0x4b, 0x34, 0x3c, 0x03, 0x57, 0x59, 0x13, 0x1d, 0x56, 0x5a, 0x23, 0x2d,
    0x44, 0x4c, 0x55, 0x5b, 0x33, 0x3d, 0x68, 0x02, 0x67, 0x69, 0x12, 0x1e, 0x66, 0x6a, 0x22, 0x2e,
    0x54, 0x5c, 0x43, 0x4d, 0x65, 0x6b, 0x32, 0x3e, 0x78, 0x01, 0x77, 0x79, 0x53, 0x5d, 0x11, 0x1f,
    0x64, 0x6c, 0x42, 0x4e, 0x76, 0x7a, 0x21, 0x2f, 0x75, 0x7b, 0x31, 0x3f, 0x63, 0x6d, 0x52, 0x5e,
    0x00, 0x74, 0x7c, 0x41, 0x4f, 0x10, 0x20, 0x62, 0x6e, 0x30, 0x73, 0x7d, 0x51, 0x5f, 0x40, 0x72,
    0x7e, 0x61, 0x6f, 0x50, 0x71, 0x7f, 0x60, 0x70,
];

/// LSB-first bit reader yielding zeros past the end.
struct Bits<'a> {
    src: &'a [u8],
    pos: usize,
    buf: u64,
    n: u32,
    overrun: bool,
}

impl Bits<'_> {
    /// Tops up to at least 32 bits while input remains.
    #[inline]
    fn refill(&mut self) {
        if self.n >= 32 {
            return;
        }
        if let Some(b) = self.src.get(self.pos..).and_then(|s| s.first_chunk::<4>()) {
            self.buf |= u64::from(u32::from_le_bytes(*b)) << self.n;
            self.pos += 4;
            self.n += 32;
        } else {
            while let (true, Some(&b)) = (self.n < 32, self.src.get(self.pos)) {
                self.buf |= u64::from(b) << self.n;
                self.pos += 1;
                self.n += 8;
            }
        }
    }

    #[inline]
    fn skip(&mut self, k: u32) {
        self.overrun |= k > self.n;
        self.buf >>= k;
        self.n = self.n.saturating_sub(k);
    }

    #[inline]
    fn take(&mut self, k: u32) -> usize {
        self.refill();
        let v = self.buf & ((1 << k) - 1);
        self.skip(k);
        v as usize
    }

    #[inline]
    fn symbol(&mut self, t: &Prefix) -> usize {
        self.refill();
        let mut e = t.table[(self.buf as usize) & t.mask];
        if e.bits > TABLE_BITS as u8 {
            let sub = (self.buf >> TABLE_BITS) as usize & ((1 << (e.bits - TABLE_BITS as u8)) - 1);
            e = t.table[usize::from(e.value) + sub];
        }
        self.skip(u32::from(e.bits));
        usize::from(e.value)
    }
}

/// Leaf (`bits <= 8` at the first level, or any at the second) or, at the
/// first level, a link to a subtable indexed by `bits - 8` more bits.
#[derive(Clone, Copy, Default)]
struct Entry {
    bits: u8,
    value: u16,
}

struct Prefix {
    table: Vec<Entry>,
    mask: usize,
}

impl Prefix {
    /// Zero-length code for a single symbol.
    fn constant(symbol: usize) -> Self {
        Self {
            table: vec![Entry {
                bits: 0,
                value: symbol as u16,
            }],
            mask: 0,
        }
    }

    fn new(lens: &[u8], budget: &mut usize) -> Result<Self, ImageError> {
        let mut count = [0u32; 16];
        for &l in lens {
            count[usize::from(l)] += 1;
        }
        count[0] = 0;
        let total: u32 = count.iter().sum();
        if total == 1 {
            let symbol = lens.iter().position(|&l| l != 0).unwrap_or(0);
            return Ok(Self::constant(symbol));
        }
        let mut next = [0u32; 16];
        let mut code = 0;
        for l in 1..16 {
            code = (code + count[l - 1]) << 1;
            next[l] = code;
        }
        // Only complete, non-oversubscribed codes are legal.
        let kraft: u32 = (1..16).map(|l| count[l] << (15 - l)).sum();
        if kraft != 1 << 15 {
            return Err(ImageError::Corrupt);
        }
        let longest = (1..16u32).rfind(|&l| count[l as usize] != 0).unwrap_or(1);
        let primary = longest.min(TABLE_BITS);
        let mut table = vec![Entry::default(); 1 << primary];
        let mut codes = Vec::with_capacity(total as usize);
        for (sym, &l) in lens.iter().enumerate().filter(|(_, l)| **l != 0) {
            let len = u32::from(l);
            let rev = (next[len as usize].reverse_bits() >> (32 - len)) as usize;
            next[len as usize] += 1;
            codes.push((sym as u16, rev, l));
            if len > TABLE_BITS {
                let e = &mut table[rev & 0xFF];
                e.bits = e.bits.max(l);
            }
        }
        for i in 0..table.len() {
            if table[i].bits > 0 {
                table[i].value = table.len() as u16;
                let extra = 1 << (u32::from(table[i].bits) - TABLE_BITS);
                table.resize(table.len() + extra, Entry::default());
            }
        }
        *budget = budget.checked_sub(table.len()).ok_or(ImageError::Limit)?;
        for (value, rev, l) in codes {
            let len = u32::from(l);
            let (start, step, end, bits) = if len <= TABLE_BITS {
                (rev, 1 << len, 1 << primary, l)
            } else {
                let link = table[rev & 0xFF];
                let at = usize::from(link.value);
                (
                    at + (rev >> TABLE_BITS),
                    1 << (len - TABLE_BITS),
                    at + (1 << (u32::from(link.bits) - TABLE_BITS)),
                    l,
                )
            };
            for e in table[start..end].iter_mut().step_by(step) {
                *e = Entry { bits, value };
            }
        }
        Ok(Self {
            table,
            mask: (1 << primary) - 1,
        })
    }
}

/// Prefix codes for green/length/cache, red, blue, alpha, and distance.
type Group = [Prefix; 5];

struct ColorCache {
    colors: Vec<u32>,
    shift: u32,
}

impl ColorCache {
    #[inline]
    fn insert(&mut self, argb: u32) {
        let at = argb.wrapping_mul(0x1E35_A7BD) >> self.shift;
        self.colors[at as usize] = argb;
    }
}

struct Stream<'a> {
    bits: Bits<'a>,
    budget: usize,
}

/// Decoded ARGB pixels; rows at and after `rows` were lost to truncation.
pub struct Pixels {
    pub argb: Vec<u32>,
    pub rows: usize,
}

/// Parses the 5-byte header: `(width, height, alpha_used)`.
pub fn header(src: &[u8]) -> Option<(usize, usize, bool)> {
    let [0x2F, b @ ..] = src.first_chunk::<5>()? else {
        return None;
    };
    let v = u32::from_le_bytes(*b);
    (v >> 29 == 0).then_some((
        (v & 0x3FFF) as usize + 1,
        (v >> 14 & 0x3FFF) as usize + 1,
        v >> 28 & 1 != 0,
    ))
}

/// Decodes an image stream without header (`src` starts at the transforms).
pub fn decode(src: &[u8], w: usize, h: usize) -> Result<Pixels, ImageError> {
    let mut s = Stream {
        bits: Bits {
            src,
            pos: 0,
            buf: 0,
            n: 0,
            overrun: false,
        },
        budget: MAX_TABLE_ENTRIES,
    };
    let mut transforms: Vec<Transform> = Vec::new();
    let mut coded_w = w;
    let mut seen = 0u32;
    while s.bits.take(1) == 1 {
        let kind = s.bits.take(2);
        if seen & 1 << kind != 0 {
            return Err(ImageError::Corrupt);
        }
        seen |= 1 << kind;
        transforms.push(match kind {
            0 | 1 => {
                let bits = s.bits.take(3) as u32 + 2;
                let (tw, th) = (blocks(coded_w, bits), blocks(h, bits));
                let data = s.sub_image(tw, th)?;
                if kind == 0 {
                    Transform::Predictor { bits, modes: data }
                } else {
                    Transform::CrossColor {
                        bits,
                        multipliers: data,
                    }
                }
            }
            2 => Transform::AddGreen,
            _ => {
                let n = s.bits.take(8) + 1;
                let mut palette = s.sub_image(n, 1)?;
                for i in 1..n {
                    palette[i] = crate::vp8l_transform::add(palette[i], palette[i - 1]);
                }
                let bits = match n {
                    0..=2 => 3,
                    3..=4 => 2,
                    5..=16 => 1,
                    _ => 0,
                };
                coded_w = blocks(w, bits);
                Transform::Palette { bits, palette }
            }
        });
    }
    let (mut argb, done) = s.entropy_image(coded_w, h, true)?;
    let rows = done / coded_w;
    if rows == 0 {
        return Err(ImageError::Corrupt);
    }
    for t in transforms.iter().rev() {
        t.invert(&mut argb, &mut coded_w, w, rows)?;
    }
    Ok(Pixels { argb, rows })
}

/// Number of `1 << bits` sized blocks covering `n` pixels.
fn blocks(n: usize, bits: u32) -> usize {
    n.div_ceil(1 << bits)
}

impl Stream<'_> {
    /// Decodes auxiliary data, which must be complete to be usable.
    fn sub_image(&mut self, w: usize, h: usize) -> Result<Vec<u32>, ImageError> {
        let (px, done) = self.entropy_image(w, h, false)?;
        if done < w * h {
            return Err(ImageError::Corrupt);
        }
        Ok(px)
    }

    fn prefix(&mut self, alphabet: usize) -> Result<Prefix, ImageError> {
        const ORDER: [usize; 19] = [
            17, 18, 0, 1, 2, 3, 4, 5, 16, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15,
        ];
        let b = &mut self.bits;
        let mut lens = vec![0u8; alphabet.max(256)];
        if b.take(1) == 1 {
            let two = b.take(1) == 1;
            let width = if b.take(1) == 1 { 8 } else { 1 };
            let first = b.take(width);
            if !two {
                return if first < alphabet {
                    Ok(Prefix::constant(first))
                } else {
                    Err(ImageError::Corrupt)
                };
            }
            lens[first] = 1;
            lens[b.take(8)] = 1;
        } else {
            let mut code_lens = [0u8; 19];
            let n = b.take(4) + 4;
            for &i in &ORDER[..n] {
                code_lens[i] = b.take(3) as u8;
            }
            let table = Prefix::new(&code_lens, &mut self.budget)?;
            let mut left = alphabet;
            if b.take(1) == 1 {
                let width = 2 + 2 * b.take(3) as u32;
                left = 2 + b.take(width);
                if left > alphabet {
                    return Err(ImageError::Corrupt);
                }
            }
            let (mut i, mut prev) = (0, 8u8);
            while i < alphabet && left > 0 {
                left -= 1;
                let (value, run) = match b.symbol(&table) {
                    16 => (prev, 3 + b.take(2)),
                    17 => (0, 3 + b.take(3)),
                    18 => (0, 11 + b.take(7)),
                    l => {
                        if l != 0 {
                            prev = l as u8;
                        }
                        (l as u8, 1)
                    }
                };
                if i + run > alphabet {
                    return Err(ImageError::Corrupt);
                }
                lens[i..i + run].fill(value);
                i += run;
            }
        }
        if b.overrun || lens[alphabet..].iter().any(|&l| l != 0) {
            return Err(ImageError::Corrupt);
        }
        Prefix::new(&lens[..alphabet], &mut self.budget)
    }

    /// LZ77-style length or distance value for prefix symbol `sym`.
    #[inline]
    fn extended(&mut self, sym: usize) -> usize {
        if sym < 4 {
            return sym + 1;
        }
        let extra = (sym as u32 - 2) >> 1;
        ((2 + (sym & 1)) << extra) + self.bits.take(extra) + 1
    }

    /// Decodes `w * h` entropy-coded pixels, returning them with the number
    /// actually decoded before the input ran out.
    fn entropy_image(
        &mut self,
        w: usize,
        h: usize,
        main: bool,
    ) -> Result<(Vec<u32>, usize), ImageError> {
        let mut cache_bits = 0;
        let mut cache = None;
        if self.bits.take(1) == 1 {
            cache_bits = self.bits.take(4) as u32;
            if !(1..=11).contains(&cache_bits) {
                return Err(ImageError::Corrupt);
            }
            cache = Some(ColorCache {
                colors: vec![0; 1 << cache_bits],
                shift: 32 - cache_bits,
            });
        }
        let mut group_bits = 0;
        let mut group_map = Vec::new();
        let mut group_count = 1;
        if main && self.bits.take(1) == 1 {
            group_bits = self.bits.take(3) as u32 + 2;
            group_map = self.sub_image(blocks(w, group_bits), blocks(h, group_bits))?;
            for g in &mut group_map {
                *g = *g >> 8 & 0xFFFF;
                group_count = group_count.max(*g as usize + 1);
            }
        }
        let green = 256 + LENGTH_CODES + if cache.is_some() { 1 << cache_bits } else { 0 };
        let mut groups: Vec<Group> = Vec::new();
        for _ in 0..group_count {
            groups.push([
                self.prefix(green)?,
                self.prefix(256)?,
                self.prefix(256)?,
                self.prefix(256)?,
                self.prefix(DISTANCE_CODES)?,
            ]);
        }

        let total = w * h;
        let mut px = alloc(total, 0u32)?;
        let map_w = blocks(w, group_bits);
        let block_mask = (1 << group_bits) - 1;
        let (mut at, mut x, mut y) = (0, 0, 0);
        let mut group = &groups[0];
        let mut jumped = false;
        while at < total {
            if !group_map.is_empty() && (jumped || x & block_mask == 0) {
                let g = group_map[(y >> group_bits) * map_w + (x >> group_bits)];
                group = &groups[g as usize];
            }
            let sym = self.bits.symbol(&group[0]);
            let run = if sym < 256 {
                let r = self.bits.symbol(&group[1]);
                let b = self.bits.symbol(&group[2]);
                let a = self.bits.symbol(&group[3]);
                let argb = (a << 24 | r << 16 | sym << 8 | b) as u32;
                px[at] = argb;
                if let Some(c) = &mut cache {
                    c.insert(argb);
                }
                1
            } else if sym < 256 + LENGTH_CODES {
                let len = self.extended(sym - 256);
                let code = self.bits.symbol(&group[4]);
                let dist = self.extended(code);
                let dist = match NEAR.get(dist - 1) {
                    Some(&p) => {
                        let (rows, dx) = (usize::from(p >> 4), 8 - i64::from(p & 15));
                        (((rows * w) as i64 + dx).max(1)) as usize
                    }
                    None => dist - NEAR.len(),
                };
                if self.bits.overrun {
                    break;
                }
                if dist > at {
                    return Err(ImageError::Corrupt);
                }
                let len = len.min(total - at);
                if dist >= len {
                    px.copy_within(at - dist..at - dist + len, at);
                } else {
                    for i in at..at + len {
                        px[i] = px[i - dist];
                    }
                }
                if let Some(c) = &mut cache {
                    px[at..at + len].iter().for_each(|&p| c.insert(p));
                }
                len
            } else {
                let c = cache.as_mut().ok_or(ImageError::Corrupt)?;
                let argb = c.colors[sym - 256 - LENGTH_CODES];
                c.insert(argb);
                px[at] = argb;
                1
            };
            if self.bits.overrun {
                break;
            }
            at += run;
            x += run;
            y += x / w;
            x %= w;
            // A copy may land inside a block with a different group.
            jumped = run > 1;
        }
        Ok((px, at))
    }
}
