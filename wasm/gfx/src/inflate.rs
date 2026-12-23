//! Bounded RFC 1951 (DEFLATE) and RFC 1950 (zlib) decompression.
//!
//! Two-level canonical Huffman tables, a 64-bit bit buffer refilled eight
//! bytes at a time, and an explicit output cap so a small hostile stream can
//! never expand without limit.

/// Why decompression stopped. Bytes decoded before the error stay available.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum InflateError {
    /// Input ended before the final block completed.
    Truncated,
    /// Bitstream violates RFC 1950 or RFC 1951.
    Corrupt,
    /// Output would exceed the caller's limit.
    Limit,
}

const LIT_BITS: u32 = 10;
const DIST_BITS: u32 = 8;
const SUBTABLE: u32 = 1 << 31;

const LEN_BASE: [u16; 29] = [
    3, 4, 5, 6, 7, 8, 9, 10, 11, 13, 15, 17, 19, 23, 27, 31, 35, 43, 51, 59, 67, 83, 99, 115, 131,
    163, 195, 227, 258,
];
const LEN_EXTRA: [u8; 29] = [
    0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3, 4, 4, 4, 4, 5, 5, 5, 5, 0,
];
const DIST_BASE: [u16; 30] = [
    1, 2, 3, 4, 5, 7, 9, 13, 17, 25, 33, 49, 65, 97, 129, 193, 257, 385, 513, 769, 1025, 1537,
    2049, 3073, 4097, 6145, 8193, 12289, 16385, 24577,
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
    fn drop(&mut self, k: u32) -> Result<(), InflateError> {
        if k > self.n {
            return Err(InflateError::Truncated);
        }
        self.buf >>= k;
        self.n -= k;
        Ok(())
    }

    #[inline]
    fn take(&mut self, k: u32) -> Result<u32, InflateError> {
        let v = (self.buf & ((1 << k) - 1)) as u32;
        self.drop(k)?;
        Ok(v)
    }

    #[inline]
    fn symbol(&mut self, table: &[u32], bits: u32) -> Result<usize, InflateError> {
        let mut e = table[(self.buf & ((1 << bits) - 1)) as usize];
        if e & SUBTABLE != 0 {
            let sub = (self.buf >> bits) & ((1 << (e & 0xFF)) - 1);
            e = table[((e & !SUBTABLE) >> 8) as usize + sub as usize];
        }
        if e == 0 {
            return Err(if self.n < 15 {
                InflateError::Truncated
            } else {
                InflateError::Corrupt
            });
        }
        self.drop(e & 0xFF)?;
        Ok((e >> 8) as usize)
    }
}

/// Builds a decode table whose entries are `symbol << 8 | code_length`, or
/// `SUBTABLE | offset << 8 | index_bits` for codes longer than `bits`.
fn build(lens: &[u8], bits: u32) -> Result<Vec<u32>, InflateError> {
    let mut count = [0u32; 16];
    for &l in lens {
        count[l as usize] += 1;
    }
    count[0] = 0;
    let mut next = [0u32; 16];
    let mut code = 0u32;
    for l in 1..16 {
        code = (code + count[l - 1]) << 1;
        next[l] = code;
        if code + count[l] > 1 << l {
            return Err(InflateError::Corrupt);
        }
    }
    // Only a lone one-bit code (or no codes at all) may be incomplete.
    let total: u32 = count.iter().sum();
    if next[15] + count[15] != 1 << 15 && !(total == 0 || (total == 1 && count[1] == 1)) {
        return Err(InflateError::Corrupt);
    }

    let primary = 1usize << bits;
    let mut table = vec![0u32; primary];
    let mut codes = [(0usize, 0u32); 288];
    for (slot, &l) in codes.iter_mut().zip(lens) {
        if l != 0 {
            let l = u32::from(l);
            let rev = next[l as usize].reverse_bits() >> (32 - l);
            next[l as usize] += 1;
            *slot = (rev as usize, l);
            if l > bits {
                let e = &mut table[rev as usize & (primary - 1)];
                *e = (*e).max(l - bits);
            }
        }
    }
    for i in 0..primary {
        if table[i] != 0 {
            let sub_bits = table[i];
            table[i] = SUBTABLE | ((table.len() as u32) << 8) | sub_bits;
            table.resize(table.len() + (1 << sub_bits), 0);
        }
    }
    for (sym, &(rev, l)) in codes.iter().enumerate().filter(|(_, c)| c.1 != 0) {
        let entry = ((sym as u32) << 8) | l;
        let (start, step, end) = if l <= bits {
            (rev, 1usize << l, primary)
        } else {
            let e = table[rev & (primary - 1)];
            let off = ((e & !SUBTABLE) >> 8) as usize;
            let sub_bits = e & 0xFF;
            (off + (rev >> bits), 1 << (l - bits), off + (1 << sub_bits))
        };
        for slot in table[start..end].iter_mut().step_by(step) {
            *slot = entry;
        }
    }
    Ok(table)
}

fn fixed_tables() -> Result<(Vec<u32>, Vec<u32>), InflateError> {
    let mut lens = [8u8; 288];
    lens[144..256].fill(9);
    lens[256..280].fill(7);
    Ok((build(&lens, LIT_BITS)?, build(&[5; 32], DIST_BITS)?))
}

fn dynamic_tables(b: &mut Bits) -> Result<(Vec<u32>, Vec<u32>), InflateError> {
    const ORDER: [usize; 19] = [
        16, 17, 18, 0, 8, 7, 9, 6, 10, 5, 11, 4, 12, 3, 13, 2, 14, 1, 15,
    ];
    let lit = b.take(5)? as usize + 257;
    let dist = b.take(5)? as usize + 1;
    let clen = b.take(4)? as usize + 4;
    if lit > 286 || dist > 30 {
        return Err(InflateError::Corrupt);
    }
    let mut cl = [0u8; 19];
    for &i in &ORDER[..clen] {
        b.refill();
        cl[i] = b.take(3)? as u8;
    }
    let table = build(&cl, 7)?;
    let mut lens = [0u8; 316];
    let mut i = 0;
    while i < lit + dist {
        b.refill();
        let (value, run) = match b.symbol(&table, 7)? {
            16 if i == 0 => return Err(InflateError::Corrupt),
            16 => (lens[i - 1], 3 + b.take(2)? as usize),
            17 => (0, 3 + b.take(3)? as usize),
            18 => (0, 11 + b.take(7)? as usize),
            l => (l as u8, 1),
        };
        if i + run > lit + dist {
            return Err(InflateError::Corrupt);
        }
        lens[i..i + run].fill(value);
        i += run;
    }
    if lens[256] == 0 {
        return Err(InflateError::Corrupt);
    }
    Ok((
        build(&lens[..lit], LIT_BITS)?,
        build(&lens[lit..lit + dist], DIST_BITS)?,
    ))
}

/// Decompresses a raw DEFLATE stream, appending to `out` until it holds at most
/// `max` bytes. Returns the number of input bytes consumed. On error, `out`
/// keeps everything decoded so far.
pub fn inflate(src: &[u8], max: usize, out: &mut Vec<u8>) -> Result<usize, InflateError> {
    let start = out.len();
    let mut b = Bits {
        src,
        pos: 0,
        buf: 0,
        n: 0,
    };
    loop {
        b.refill();
        let last = b.take(1)? == 1;
        let (lit, dist) = match b.take(2)? {
            0 => {
                let pad = b.n % 8;
                b.drop(pad)?;
                b.refill();
                let len = b.take(16)?;
                if len ^ 0xFFFF != b.take(16)? {
                    return Err(InflateError::Corrupt);
                }
                // Return buffered whole bytes to the input before copying.
                b.pos -= (b.n / 8) as usize;
                (b.buf, b.n) = (0, 0);
                let avail = &b.src[b.pos..];
                let take = avail.len().min(len as usize);
                if out.len() + take > max {
                    return Err(InflateError::Limit);
                }
                out.extend_from_slice(&avail[..take]);
                b.pos += take;
                if take < len as usize {
                    return Err(InflateError::Truncated);
                }
                if last {
                    return Ok(b.pos);
                }
                continue;
            }
            1 => fixed_tables()?,
            2 => dynamic_tables(&mut b)?,
            _ => return Err(InflateError::Corrupt),
        };
        loop {
            // One refill covers a whole match: 15 + 5 + 15 + 13 = 48 bits.
            b.refill();
            let sym = b.symbol(&lit, LIT_BITS)?;
            if sym < 256 {
                if out.len() >= max {
                    return Err(InflateError::Limit);
                }
                out.push(sym as u8);
                continue;
            }
            if sym == 256 {
                break;
            }
            let l = sym - 257;
            let (&base, &extra) = LEN_BASE
                .get(l)
                .zip(LEN_EXTRA.get(l))
                .ok_or(InflateError::Corrupt)?;
            let len = base as usize + b.take(u32::from(extra))? as usize;
            let d = b.symbol(&dist, DIST_BITS)?;
            let base = *DIST_BASE.get(d).ok_or(InflateError::Corrupt)? as usize;
            let distance = base + b.take((d as u32 / 2).saturating_sub(1))? as usize;
            if distance > out.len() - start {
                return Err(InflateError::Corrupt);
            }
            if out.len() + len > max {
                return Err(InflateError::Limit);
            }
            copy_match(out, distance, len);
        }
        if last {
            return Ok(b.pos - (b.n / 8) as usize);
        }
    }
}

/// Appends `len` bytes starting `distance` back, replicating overlaps.
pub fn copy_match(out: &mut Vec<u8>, distance: usize, len: usize) {
    let from = out.len() - distance;
    if distance == 1 {
        let byte = out[from];
        out.resize(out.len() + len, byte);
        return;
    }
    // Each pass doubles the available period, so overlaps finish in O(log n).
    let mut left = len;
    while left > 0 {
        let n = left.min(out.len() - from);
        out.extend_from_within(from..from + n);
        left -= n;
    }
}

/// Adler-32 checksum (RFC 1950).
pub fn adler32(data: &[u8]) -> u32 {
    let (mut a, mut b) = (1u32, 0u32);
    for chunk in data.chunks(5552) {
        for &x in chunk {
            a += u32::from(x);
            b += a;
        }
        a %= 65_521;
        b %= 65_521;
    }
    (b << 16) | a
}

/// Decompresses a zlib stream into `out`. A missing or wrong checksum is
/// ignored, as in every browser: the pixels are already decoded.
pub fn zlib(src: &[u8], max: usize, out: &mut Vec<u8>) -> Result<usize, InflateError> {
    let &[cmf, flg, ..] = src else {
        return Err(InflateError::Truncated);
    };
    if cmf & 15 != 8
        || cmf >> 4 > 7
        || flg & 32 != 0
        || !(u32::from(cmf) << 8 | u32::from(flg)).is_multiple_of(31)
    {
        return Err(InflateError::Corrupt);
    }
    Ok(inflate(&src[2..], max, out)? + 2)
}

#[cfg(test)]
mod tests {
    use super::{InflateError, adler32, inflate, zlib};

    // zlib.compress(b"".join(b"line %d of text\n" % (i * i) for i in range(40)), 9)
    const DYNAMIC: &str = include_str!("../testdata/lines.zlib.hex");

    fn unhex(s: &str) -> Vec<u8> {
        let s = s.trim();
        (0..s.len() / 2)
            .map(|i| u8::from_str_radix(&s[2 * i..2 * i + 2], 16).unwrap())
            .collect()
    }

    #[test]
    fn dynamic_block_decodes_and_every_truncation_fails_cleanly() {
        let src = unhex(DYNAMIC);
        let want: String = (0..40)
            .map(|i| format!("line {} of text\n", i * i))
            .collect();
        let mut out = Vec::new();
        assert_eq!(zlib(&src, 1 << 20, &mut out), Ok(src.len() - 4));
        assert_eq!(out, want.as_bytes());
        assert_eq!(
            adler32(&out).to_be_bytes(),
            src[src.len() - 4..],
            "trailer matches"
        );
        for cut in 0..src.len() - 4 {
            let mut part = Vec::new();
            assert_eq!(
                zlib(&src[..cut], 1 << 20, &mut part),
                Err(InflateError::Truncated),
                "cut at {cut}"
            );
            assert!(want.as_bytes().starts_with(&part));
        }
        let mut capped = Vec::new();
        assert_eq!(zlib(&src, 100, &mut capped), Err(InflateError::Limit));
        assert!(capped.len() <= 100);
    }

    #[test]
    fn stored_and_fixed_blocks_decode() {
        let mut out = Vec::new();
        assert_eq!(inflate(&[1, 3, 0, 252, 255, 7, 8, 9], 9, &mut out), Ok(8));
        assert_eq!(out, [7, 8, 9]);
        // Fixed Huffman: literals then a 258-byte match at distance 1.
        out.clear();
        assert_eq!(
            inflate(&[0x4b, 0x4c, 0x1c, 0xf1, 0x00, 0x00], 1000, &mut out),
            Ok(6)
        );
        assert_eq!(out, [b'a'; 259]);
    }

    #[test]
    fn corrupt_streams_never_panic() {
        let base = unhex(DYNAMIC);
        let mut seed = 0x9E37_79B9_7F4A_7C15_u64;
        for _ in 0..20_000 {
            let mut src = base.clone();
            for _ in 0..3 {
                seed ^= seed << 13;
                seed ^= seed >> 7;
                seed ^= seed << 17;
                let at = 2 + (seed >> 8) as usize % (src.len() - 2);
                src[at] = seed as u8;
            }
            let mut out = Vec::new();
            let _ = zlib(&src, 4096, &mut out);
            assert!(out.len() <= 4096);
        }
        // Back-reference before the start of output.
        assert_eq!(
            inflate(&[0x03, 0x02, 0x00], 10, &mut Vec::new()),
            Err(InflateError::Corrupt)
        );
    }
}
