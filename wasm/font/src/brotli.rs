//! Bounded Brotli (RFC 7932) decompression for WOFF2.
//!
//! The output buffer doubles as the sliding window, so there is no ring buffer
//! and no copy at the end. Output is capped by the caller.

use sho_gfx::inflate::copy_match;

use crate::brotli_tables::{TRANSFORMS, UTF8_P1, UTF8_P2};

/// RFC 7932 Appendix A static dictionary, verified by a unit test.
const DICTIONARY: &[u8; 122_784] = include_bytes!("brotli_dictionary.bin");

/// Why decompression stopped.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BrotliError {
    Truncated,
    Corrupt,
    Limit,
}

type Res<T> = Result<T, BrotliError>;

/// Index bits of the first-level prefix table.
const ROOT_BITS: u32 = 8;
const SUBTABLE: u32 = 1 << 31;

const INSERT_BASE: [u16; 24] = [
    0, 1, 2, 3, 4, 5, 6, 8, 10, 14, 18, 26, 34, 50, 66, 98, 130, 194, 322, 578, 1090, 2114, 6210,
    22594,
];
const INSERT_EXTRA: [u8; 24] = [
    0, 0, 0, 0, 0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 7, 8, 9, 10, 12, 14, 24,
];
const COPY_BASE: [u16; 24] = [
    2, 3, 4, 5, 6, 7, 8, 9, 10, 12, 14, 18, 22, 30, 38, 54, 70, 102, 134, 198, 326, 582, 1094, 2118,
];
const COPY_EXTRA: [u8; 24] = [
    0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 7, 8, 9, 10, 24,
];
/// `(insert, copy)` code bases per 64-symbol cell of the command alphabet.
const CELLS: [(u8, u8); 11] = [
    (0, 0),
    (0, 8),
    (0, 0),
    (0, 8),
    (8, 0),
    (8, 8),
    (0, 16),
    (16, 0),
    (8, 16),
    (16, 8),
    (16, 16),
];
const COUNT_BASE: [u16; 26] = [
    1, 5, 9, 13, 17, 25, 33, 41, 49, 65, 81, 97, 113, 145, 177, 209, 241, 305, 369, 497, 753, 1265,
    2289, 4337, 8433, 16625,
];
const COUNT_EXTRA: [u8; 26] = [
    2, 2, 2, 2, 3, 3, 3, 3, 4, 4, 4, 4, 5, 5, 5, 5, 6, 6, 7, 8, 9, 10, 11, 12, 13, 24,
];
/// log2 of the number of dictionary words of each length.
const WORD_BITS: [u8; 25] = [
    0, 0, 0, 0, 10, 10, 11, 11, 10, 10, 10, 10, 10, 9, 9, 8, 7, 7, 8, 7, 7, 6, 6, 5, 5,
];

struct Bits<'a> {
    src: &'a [u8],
    pos: usize,
    buf: u64,
    n: u32,
}

impl Bits<'_> {
    /// Tops the buffer up to at least 56 bits while input remains.
    #[inline]
    fn refill(&mut self) {
        if let Some(word) = self.src.get(self.pos..).and_then(|s| s.first_chunk::<8>()) {
            self.buf |= u64::from_le_bytes(*word) << self.n;
            let take = (63 - self.n) >> 3;
            self.pos += take as usize;
            self.n += take * 8;
        } else {
            while self.n <= 56 && self.pos < self.src.len() {
                self.buf |= u64::from(self.src[self.pos]) << self.n;
                self.pos += 1;
                self.n += 8;
            }
        }
    }

    #[inline]
    fn drop(&mut self, k: u32) -> Res<()> {
        if k > self.n {
            return Err(BrotliError::Truncated);
        }
        self.buf >>= k;
        self.n -= k;
        Ok(())
    }

    /// Reads `k <= 24` bits, refilling first.
    #[inline]
    fn take(&mut self, k: u32) -> Res<usize> {
        if self.n < k {
            self.refill();
        }
        let v = self.buf & ((1 << k) - 1);
        self.drop(k)?;
        Ok(v as usize)
    }

    #[inline]
    fn symbol(&mut self, table: &[u32]) -> Res<usize> {
        if self.n < 15 {
            self.refill();
        }
        let mut e = table[(self.buf & ((1 << ROOT_BITS) - 1)) as usize];
        if e & SUBTABLE != 0 {
            let sub = (self.buf >> ROOT_BITS) & ((1 << (e & 0xFF)) - 1);
            e = table[((e & !SUBTABLE) >> 8) as usize + sub as usize];
        }
        self.drop(e & 0xFF)?;
        Ok((e >> 8) as usize)
    }

    /// Discards padding up to a byte boundary; padding must be zero.
    fn align(&mut self) -> Res<()> {
        let pad = self.n % 8;
        if self.take(pad)? != 0 {
            return Err(BrotliError::Corrupt);
        }
        Ok(())
    }

    /// Returns buffered whole bytes to the input and takes `len` raw bytes.
    fn raw(&mut self, len: usize) -> Res<&[u8]> {
        self.pos -= (self.n / 8) as usize;
        (self.buf, self.n) = (0, 0);
        let end = self.pos.checked_add(len).ok_or(BrotliError::Truncated)?;
        let out = self.src.get(self.pos..end).ok_or(BrotliError::Truncated)?;
        self.pos = end;
        Ok(out)
    }

    /// Variable-length count in `1..=256` (block types and trees).
    fn count(&mut self) -> Res<usize> {
        if self.take(1)? == 0 {
            return Ok(1);
        }
        let n = self.take(3)? as u32;
        Ok((1 << n) + 1 + self.take(n)?)
    }
}

/// Builds a two-level table of `symbol << 8 | length` entries from code lengths
/// that form a complete prefix code (checked by the callers).
fn build(lens: &[u8]) -> Vec<u32> {
    let mut count = [0u32; 16];
    for &l in lens {
        count[usize::from(l)] += 1;
    }
    count[0] = 0;
    let mut next = [0u32; 16];
    for l in 1..16 {
        next[l] = (next[l - 1] + count[l - 1]) << 1;
    }
    let root = 1usize << ROOT_BITS;
    let mut table = vec![0u32; root];
    let mut codes = Vec::with_capacity(lens.len());
    for (sym, &l) in lens.iter().enumerate().filter(|(_, l)| **l != 0) {
        let l = u32::from(l);
        let rev = (next[l as usize].reverse_bits() >> (32 - l)) as usize;
        next[l as usize] += 1;
        codes.push((sym as u32, rev, l));
        if l > ROOT_BITS {
            let e = &mut table[rev & (root - 1)];
            *e = (*e).max(l - ROOT_BITS);
        }
    }
    for i in 0..root {
        let bits = table[i];
        if bits != 0 {
            table[i] = SUBTABLE | ((table.len() as u32) << 8) | bits;
            table.resize(table.len() + (1 << bits), 0);
        }
    }
    for (sym, rev, l) in codes {
        let (start, step, end) = if l <= ROOT_BITS {
            (rev, 1usize << l, root)
        } else {
            let e = table[rev & (root - 1)];
            let off = ((e & !SUBTABLE) >> 8) as usize;
            let step = 1usize << (l - ROOT_BITS);
            (off + (rev >> ROOT_BITS), step, off + (1 << (e & 0xFF)))
        };
        for slot in table[start..end].iter_mut().step_by(step) {
            *slot = (sym << 8) | l;
        }
    }
    table
}

/// Table for a code with a single symbol, which consumes no bits.
fn single(sym: usize) -> Vec<u32> {
    vec![(sym as u32) << 8; 1 << ROOT_BITS]
}

/// Reads one prefix code over `alphabet` symbols (RFC 7932 section 3).
fn prefix_code(b: &mut Bits, alphabet: usize) -> Res<Vec<u32>> {
    let skip = b.take(2)?;
    let mut lens = vec![0u8; alphabet];
    if skip == 1 {
        let n = b.take(2)? + 1;
        let bits = usize::BITS - (alphabet - 1).leading_zeros();
        let mut syms = [0usize; 4];
        for i in 0..n {
            syms[i] = b.take(bits)?;
            if syms[i] >= alphabet || syms[..i].contains(&syms[i]) {
                return Err(BrotliError::Corrupt);
            }
        }
        let shape: [u8; 4] = match n {
            1 => return Ok(single(syms[0])),
            2 => [1, 1, 0, 0],
            3 => [1, 2, 2, 0],
            _ if b.take(1)? == 0 => [2; 4],
            _ => [1, 2, 3, 3],
        };
        for (&s, &l) in syms[..n].iter().zip(&shape) {
            lens[s] = l;
        }
        return Ok(build(&lens));
    }

    const ORDER: [usize; 18] = [1, 2, 3, 4, 0, 5, 17, 6, 16, 7, 8, 9, 10, 11, 12, 13, 14, 15];
    let mut cl = [0u8; 18];
    let (mut space, mut used, mut last) = (32i32, 0, 0);
    for &i in &ORDER[skip..] {
        b.refill();
        let v = b.buf & 15;
        let (len, bits) = match (v & 3, v >> 2) {
            (0, _) => (0, 2),
            (1, _) => (4, 2),
            (2, _) => (3, 2),
            (_, h) if h & 1 == 0 => (2, 3),
            (_, h) if h & 2 == 0 => (1, 4),
            _ => (5, 4),
        };
        b.drop(bits)?;
        cl[i] = len;
        if len != 0 {
            space -= 32 >> len;
            used += 1;
            last = i;
            if space <= 0 {
                break;
            }
        }
    }
    let table = match (used, space) {
        (1, _) => single(last),
        (_, 0) => build(&cl),
        _ => return Err(BrotliError::Corrupt),
    };

    let (mut at, mut space, mut prev) = (0usize, 32_768i32, 8u8);
    let (mut repeat, mut repeat_code) = (0usize, 0usize);
    while at < alphabet && space > 0 {
        let code = b.symbol(&table)?;
        if code < 16 {
            lens[at] = code as u8;
            at += 1;
            repeat = 0;
            if code != 0 {
                prev = code as u8;
                space -= 32_768 >> code;
            }
            continue;
        }
        // Consecutive repeat codes of one kind extend each other's count.
        if code != repeat_code {
            repeat = 0;
        }
        repeat_code = code;
        let bits = code as u32 - 14;
        let old = repeat;
        if repeat > 0 {
            repeat = (repeat - 2) << bits;
        }
        repeat += b.take(bits)? + 3;
        let run = repeat - old;
        if run > alphabet - at {
            return Err(BrotliError::Corrupt);
        }
        if code == 16 {
            lens[at..at + run].fill(prev);
            space -= (run as i32) << (15 - prev);
        }
        at += run;
    }
    if space != 0 {
        return Err(BrotliError::Corrupt);
    }
    Ok(build(&lens))
}

fn context_map(b: &mut Bits, size: usize) -> Res<(Vec<u8>, usize)> {
    let trees = b.count()?;
    let mut map = vec![0u8; size];
    if trees == 1 {
        return Ok((map, 1));
    }
    let rle = if b.take(1)? == 1 { b.take(4)? + 1 } else { 0 };
    let table = prefix_code(b, trees + rle)?;
    let mut at = 0;
    while at < size {
        let sym = b.symbol(&table)?;
        if sym == 0 || sym > rle {
            map[at] = sym.saturating_sub(rle) as u8;
            at += 1;
        } else {
            at += (1 << sym) + b.take(sym as u32)?;
            if at > size {
                return Err(BrotliError::Corrupt);
            }
        }
    }
    if b.take(1)? == 1 {
        let mut mtf: [u8; 256] = std::array::from_fn(|i| i as u8);
        for v in &mut map {
            let i = usize::from(*v);
            *v = mtf[i];
            mtf.copy_within(0..i, 1);
            mtf[0] = *v;
        }
    }
    Ok((map, trees))
}

/// Block-switching state of one category (literals, commands, or distances).
struct Blocks {
    types: usize,
    current: usize,
    previous: usize,
    left: usize,
    type_code: Vec<u32>,
    count_code: Vec<u32>,
}

impl Blocks {
    fn read(b: &mut Bits) -> Res<Self> {
        let types = b.count()?;
        let mut s = Self {
            types,
            current: 0,
            previous: 1,
            left: usize::MAX,
            type_code: Vec::new(),
            count_code: Vec::new(),
        };
        if types > 1 {
            s.type_code = prefix_code(b, types + 2)?;
            s.count_code = prefix_code(b, 26)?;
            s.left = s.block_len(b)?;
        }
        Ok(s)
    }

    fn block_len(&self, b: &mut Bits) -> Res<usize> {
        let c = b.symbol(&self.count_code)?;
        Ok(usize::from(COUNT_BASE[c]) + b.take(u32::from(COUNT_EXTRA[c]))?)
    }

    /// Accounts for one symbol and returns the block type it belongs to.
    #[inline]
    fn step(&mut self, b: &mut Bits) -> Res<usize> {
        if self.left == 0 {
            let next = match b.symbol(&self.type_code)? {
                0 => self.previous,
                1 => (self.current + 1) % self.types,
                c => c - 2,
            };
            self.previous = std::mem::replace(&mut self.current, next);
            self.left = self.block_len(b)?;
        }
        self.left -= 1;
        Ok(self.current)
    }
}

/// Appends dictionary word `index` of length `len` after applying `transform`.
fn dictionary_word(out: &mut Vec<u8>, len: usize, id: usize) -> Res<()> {
    let bits = match WORD_BITS.get(len) {
        Some(&b) if b != 0 => u32::from(b),
        _ => return Err(BrotliError::Corrupt),
    };
    let (prefix, op, suffix) = *TRANSFORMS.get(id >> bits).ok_or(BrotliError::Corrupt)?;
    let base: usize = (4..len).map(|l| l << WORD_BITS[l]).sum();
    let start = base + (id & ((1 << bits) - 1)) * len;
    let mut word = &DICTIONARY[start..start + len];
    let op = usize::from(op);
    match op {
        1..=9 => word = &word[..len.saturating_sub(op)],
        12.. => word = &word[(op - 11).min(len)..],
        _ => {}
    }
    out.extend_from_slice(prefix);
    let at = out.len();
    out.extend_from_slice(word);
    if op == 10 || op == 11 {
        let mut rest = &mut out[at..];
        while let Some(&lead) = rest.first() {
            // Approximate UTF-8 uppercasing defined by RFC 7932 section 8.
            let (step, flip, applies) = match lead {
                0..0xC0 => (1, 32, lead.is_ascii_lowercase()),
                0xC0..0xE0 => (2, 32, true),
                _ => (3, 5, true),
            };
            if applies && let Some(b) = rest.get_mut(step - 1) {
                *b ^= flip;
            }
            if op == 10 {
                break;
            }
            let step = step.min(rest.len());
            rest = &mut rest[step..];
        }
    }
    out.extend_from_slice(suffix);
    Ok(())
}

#[inline]
fn literal_context(mode: u8, p1: u8, p2: u8) -> usize {
    let signed = |b: u8| match b {
        0 => 0,
        1..=15 => 1,
        16..=63 => 2,
        64..=127 => 3,
        128..=191 => 4,
        192..=239 => 5,
        240..=254 => 6,
        255 => 7,
    };
    usize::from(match mode {
        0 => p1 & 63,
        1 => p1 >> 2,
        2 => UTF8_P1[usize::from(p1)] | UTF8_P2[usize::from(p2)],
        _ => (signed(p1) << 3) | signed(p2),
    })
}

/// Last four distances, newest first.
struct Distances([usize; 4]);

impl Distances {
    /// Resolves a short code (`0..16`) against recent distances.
    fn short(&self, code: usize) -> Res<usize> {
        const DELTA: [isize; 6] = [-1, 1, -2, 2, -3, 3];
        let d = match code {
            0..=3 => self.0[code],
            4..=9 => self.0[0].saturating_add_signed(DELTA[code - 4]),
            _ => self.0[1].saturating_add_signed(DELTA[code - 10]),
        };
        if d == 0 {
            return Err(BrotliError::Corrupt);
        }
        Ok(d)
    }

    fn push(&mut self, d: usize) {
        self.0.copy_within(0..3, 1);
        self.0[0] = d;
    }
}

/// Decodes the commands of one compressed meta-block of `len` bytes.
fn compressed_block(
    b: &mut Bits,
    out: &mut Vec<u8>,
    len: usize,
    window: usize,
    recent: &mut Distances,
) -> Res<()> {
    let end = out.len() + len;
    let mut lit_blocks = Blocks::read(b)?;
    let mut cmd_blocks = Blocks::read(b)?;
    let mut dist_blocks = Blocks::read(b)?;
    let postfix = b.take(2)? as u32;
    let direct = b.take(4)? << postfix;
    let mut modes = vec![0u8; lit_blocks.types];
    for m in &mut modes {
        *m = b.take(2)? as u8;
    }
    let (lit_map, lit_trees) = context_map(b, lit_blocks.types * 64)?;
    let (dist_map, dist_trees) = context_map(b, dist_blocks.types * 4)?;
    let mut codes = |n: usize, alphabet: usize| -> Res<Vec<Vec<u32>>> {
        (0..n).map(|_| prefix_code(b, alphabet)).collect()
    };
    let lit_codes = codes(lit_trees, 256)?;
    let cmd_codes = codes(cmd_blocks.types, 704)?;
    let dist_codes = codes(dist_trees, 16 + direct + (48 << postfix))?;

    while out.len() < end {
        let ty = cmd_blocks.step(b)?;
        let cmd = b.symbol(&cmd_codes[ty])?;
        let (ins, copy) = CELLS[cmd >> 6];
        let (ins, copy) = (
            usize::from(ins) + ((cmd >> 3) & 7),
            usize::from(copy) + (cmd & 7),
        );
        let insert = usize::from(INSERT_BASE[ins]) + b.take(u32::from(INSERT_EXTRA[ins]))?;
        let copy = usize::from(COPY_BASE[copy]) + b.take(u32::from(COPY_EXTRA[copy]))?;
        if insert > end - out.len() {
            return Err(BrotliError::Corrupt);
        }
        for _ in 0..insert {
            let ty = lit_blocks.step(b)?;
            let mut recent = out.iter().rev().copied();
            let (p1, p2) = (recent.next().unwrap_or(0), recent.next().unwrap_or(0));
            let ctx = literal_context(modes[ty], p1, p2);
            let tree = usize::from(*lit_map.get(ty * 64 + ctx).ok_or(BrotliError::Corrupt)?);
            let code = lit_codes.get(tree).ok_or(BrotliError::Corrupt)?;
            out.push(b.symbol(code)? as u8);
        }
        if out.len() >= end {
            break;
        }
        let code = if cmd < 128 {
            0
        } else {
            let ty = dist_blocks.step(b)?;
            let tree = usize::from(dist_map[ty * 4 + (copy - 2).min(3)]);
            b.symbol(dist_codes.get(tree).ok_or(BrotliError::Corrupt)?)?
        };
        let distance = if code < 16 {
            recent.short(code)?
        } else if code < 16 + direct {
            code - 15
        } else {
            let v = code - direct - 16;
            let bits = 1 + (v >> (postfix + 1)) as u32;
            let offset = ((2 + ((v >> postfix) & 1)) << bits) - 4;
            let low = v & ((1 << postfix) - 1);
            ((offset + b.take(bits)?) << postfix) + low + direct + 1
        };
        let max = window.min(out.len());
        if distance > max {
            dictionary_word(out, copy, distance - max - 1)?;
            if out.len() > end {
                return Err(BrotliError::Corrupt);
            }
        } else {
            if copy > end - out.len() {
                return Err(BrotliError::Corrupt);
            }
            copy_match(out, distance, copy);
            if code != 0 {
                recent.push(distance);
            }
        }
    }
    Ok(())
}

/// Decompresses a complete Brotli stream of at most `max` output bytes.
pub fn decompress(src: &[u8], max: usize) -> Res<Vec<u8>> {
    let mut b = Bits {
        src,
        pos: 0,
        buf: 0,
        n: 0,
    };
    let wbits = if b.take(1)? == 0 {
        16
    } else {
        match b.take(3)? {
            0 => match b.take(3)? {
                0 => 17,
                1 => return Err(BrotliError::Corrupt),
                n => 8 + n,
            },
            n => 17 + n,
        }
    };
    let window = (1usize << wbits) - 16;
    let mut out = Vec::new();
    let mut recent = Distances([4, 11, 15, 16]);
    loop {
        let last = b.take(1)? == 1;
        if last && b.take(1)? == 1 {
            return Ok(out);
        }
        let nibbles = b.take(2)?;
        if nibbles == 3 {
            if last || b.take(1)? != 0 {
                return Err(BrotliError::Corrupt);
            }
            let bytes = b.take(2)?;
            let mut skip = 0;
            for i in 0..bytes {
                let v = b.take(8)?;
                if v == 0 && i > 0 && i + 1 == bytes {
                    return Err(BrotliError::Corrupt);
                }
                skip |= v << (8 * i);
            }
            b.align()?;
            if bytes > 0 {
                b.raw(skip + 1)?;
            }
            continue;
        }
        let mut len = 0;
        for i in 0..nibbles + 4 {
            let v = b.take(4)?;
            if v == 0 && i > 3 && i == nibbles + 3 {
                return Err(BrotliError::Corrupt);
            }
            len |= v << (4 * i);
        }
        len += 1;
        if len > max - out.len() {
            return Err(BrotliError::Limit);
        }
        if !last && b.take(1)? == 1 {
            b.align()?;
            out.extend_from_slice(b.raw(len)?);
        } else {
            compressed_block(&mut b, &mut out, len, window, &mut recent)?;
        }
        if last {
            return Ok(out);
        }
    }
}
