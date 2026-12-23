//! JPEG Huffman entropy decoding for sequential and progressive scans.

use crate::ImageError;

/// Zigzag order; the tail absorbs out-of-range runs in corrupt data.
pub const ZIGZAG: [u8; 80] = [
    0, 1, 8, 16, 9, 2, 3, 10, 17, 24, 32, 25, 18, 11, 4, 5, 12, 19, 26, 33, 40, 48, 41, 34, 27, 20,
    13, 6, 7, 14, 21, 28, 35, 42, 49, 56, 57, 50, 43, 36, 29, 22, 15, 23, 30, 37, 44, 51, 58, 59,
    52, 45, 38, 31, 39, 46, 53, 60, 61, 54, 47, 55, 62, 63, 63, 63, 63, 63, 63, 63, 63, 63, 63, 63,
    63, 63, 63, 63, 63, 63,
];

const FAST_BITS: u32 = 9;

/// Huffman table with a direct lookup for codes up to [`FAST_BITS`].
pub struct Huffman {
    /// `length << 8 | symbol`, or 0 for longer codes.
    fast: [u16; 1 << FAST_BITS],
    /// One past the last code of each length, left-aligned to 16 bits.
    limit: [u32; 17],
    /// Symbol index minus first code, per length.
    offset: [i32; 17],
    symbols: Vec<u8>,
}

impl Huffman {
    pub fn new(counts: &[u8; 16], symbols: &[u8]) -> Result<Self, ImageError> {
        let mut t = Self {
            fast: [0; 1 << FAST_BITS],
            limit: [0; 17],
            offset: [0; 17],
            symbols: symbols.to_vec(),
        };
        let (mut code, mut k) = (0u32, 0usize);
        for len in 1..=16u32 {
            let n = usize::from(counts[len as usize - 1]);
            t.offset[len as usize] = k as i32 - code as i32;
            if code + n as u32 > 1 << len {
                return Err(ImageError::Corrupt);
            }
            for &sym in &symbols[k..k + n] {
                if len <= FAST_BITS {
                    let shift = FAST_BITS - len;
                    let at = (code << shift) as usize;
                    t.fast[at..at + (1 << shift)].fill((len as u16) << 8 | u16::from(sym));
                }
                code += 1;
            }
            k += n;
            t.limit[len as usize] = code << (16 - len);
            code <<= 1;
        }
        Ok(t)
    }
}

/// MSB-first bit reader that removes byte stuffing and stops at markers.
pub struct Bits<'a> {
    src: &'a [u8],
    /// Offset of the next unread byte; stops on the `FF` of a marker.
    pub pos: usize,
    buf: u64,
    n: u32,
    /// Set once decoding consumed bits past the end of the segment.
    pub exhausted: bool,
}

impl<'a> Bits<'a> {
    pub const fn new(src: &'a [u8], pos: usize) -> Self {
        Self {
            src,
            pos,
            buf: 0,
            n: 0,
            exhausted: false,
        }
    }

    /// Ensures at least 32 buffered bits, zero-filling past the end.
    #[inline]
    fn refill(&mut self) {
        if self.n >= 32 {
            return;
        }
        if let Some(b) = self.src.get(self.pos..).and_then(|s| s.first_chunk::<4>()) {
            let word = u32::from_be_bytes(*b);
            // No byte is FF exactly when no byte of the complement is zero.
            let inv = !word;
            if inv.wrapping_sub(0x0101_0101) & !inv & 0x8080_8080 == 0 {
                self.buf |= u64::from(word) << (32 - self.n);
                self.n += 32;
                self.pos += 4;
                return;
            }
        }
        self.refill_slow();
    }

    #[cold]
    fn refill_slow(&mut self) {
        while self.n <= 56 {
            let byte = match (self.src.get(self.pos), self.src.get(self.pos + 1)) {
                (Some(0xFF), Some(0)) => {
                    self.pos += 2;
                    0xFF
                }
                (Some(0xFF), _) | (None, _) => return,
                (Some(&b), _) => {
                    self.pos += 1;
                    b
                }
            };
            self.buf |= u64::from(byte) << (56 - self.n);
            self.n += 8;
        }
    }

    #[inline]
    fn skip(&mut self, k: u32) {
        self.buf <<= k;
        if k > self.n {
            self.exhausted = true;
            self.n = 0;
        } else {
            self.n -= k;
        }
    }

    /// Reads `k <= 16` bits.
    #[inline]
    pub fn take(&mut self, k: u32) -> i32 {
        self.refill();
        let v = (self.buf >> 32 >> (32 - k)) as i32;
        self.skip(k);
        v
    }

    #[inline]
    fn symbol(&mut self, t: &Huffman) -> u8 {
        self.refill();
        let e = t.fast[(self.buf >> (64 - FAST_BITS)) as usize];
        if e != 0 {
            self.skip(u32::from(e >> 8));
            return e as u8;
        }
        let top = (self.buf >> 48) as u32;
        for len in FAST_BITS + 1..=16 {
            if top < t.limit[len as usize] {
                self.skip(len);
                let i = (top >> (16 - len)) as i32 + t.offset[len as usize];
                return t.symbols.get(i as usize).copied().unwrap_or(0);
            }
        }
        // Not a code: treat the segment as finished rather than resynchronize.
        self.skip(16);
        self.exhausted = true;
        0
    }

    /// Reads a `s`-bit magnitude in JPEG's sign-extended form.
    #[inline]
    fn magnitude(&mut self, s: u32) -> i32 {
        if s == 0 {
            return 0;
        }
        // `symbol` left at least 16 bits buffered, or the segment is over.
        let v = self.take(s);
        if v < 1 << (s - 1) {
            v - (1 << s) + 1
        } else {
            v
        }
    }

    /// Discards partial bits and consumes an expected restart marker. Returns
    /// false if the scan data ended instead.
    pub fn restart(&mut self) -> bool {
        (self.buf, self.n) = (0, 0);
        self.exhausted = false;
        while let Some(&[a, b]) = self.src.get(self.pos..).and_then(|s| s.first_chunk()) {
            match (a, b) {
                (0xFF, 0xD0..=0xD7) => {
                    self.pos += 2;
                    return true;
                }
                (0xFF, 1..=0xFE) => return false,
                _ => self.pos += 1,
            }
        }
        self.pos = self.src.len();
        false
    }
}

/// Spectral and approximation parameters of a progressive scan.
#[derive(Clone, Copy)]
pub struct Band {
    pub start: usize,
    pub end: usize,
    pub high: u32,
    pub low: u32,
}

/// Decodes one sequential block into natural-order coefficients. Returns the
/// zigzag index of the last coefficient.
#[inline]
pub fn sequential(
    b: &mut Bits,
    dc: &Huffman,
    ac: &Huffman,
    pred: &mut i32,
    out: &mut [i16; 64],
) -> usize {
    let s = u32::from(b.symbol(dc) & 15);
    *pred = pred.wrapping_add(b.magnitude(s));
    out[0] = *pred as i16;
    let (mut k, mut last) = (1usize, 0);
    while k < 64 {
        let rs = b.symbol(ac);
        let (r, s) = (usize::from(rs >> 4), u32::from(rs & 15));
        if s == 0 {
            if r != 15 {
                break;
            }
            k += 16;
            continue;
        }
        k += r;
        out[usize::from(ZIGZAG[k])] = b.magnitude(s) as i16;
        last = k.min(63);
        k += 1;
    }
    last
}

pub fn dc_first(b: &mut Bits, dc: &Huffman, pred: &mut i32, low: u32, out: &mut [i16; 64]) {
    let s = u32::from(b.symbol(dc) & 15);
    *pred = pred.wrapping_add(b.magnitude(s));
    out[0] = pred.wrapping_shl(low) as i16;
}

pub fn dc_refine(b: &mut Bits, low: u32, out: &mut [i16; 64]) {
    if b.take(1) != 0 {
        out[0] |= 1 << low;
    }
}

pub fn ac_first(b: &mut Bits, ac: &Huffman, eob: &mut u32, band: Band, out: &mut [i16; 64]) {
    if *eob > 0 {
        *eob -= 1;
        return;
    }
    let mut k = band.start;
    while k <= band.end {
        let rs = b.symbol(ac);
        let (r, s) = (u32::from(rs >> 4), u32::from(rs & 15));
        if s == 0 {
            if r != 15 {
                *eob = (1 << r) - 1;
                if r > 0 {
                    *eob += b.take(r) as u32;
                }
                break;
            }
            k += 16;
            continue;
        }
        k += r as usize;
        out[usize::from(ZIGZAG[k])] = b.magnitude(s).wrapping_shl(band.low) as i16;
        k += 1;
    }
}

pub fn ac_refine(b: &mut Bits, ac: &Huffman, eob: &mut u32, band: Band, out: &mut [i16; 64]) {
    let bit = 1i16 << band.low;
    // Applies a correction bit to an already nonzero coefficient.
    let refine = |b: &mut Bits, c: &mut i16| {
        if b.take(1) != 0 && *c & bit == 0 {
            *c = c.wrapping_add(if *c >= 0 { bit } else { -bit });
        }
    };
    let mut k = band.start;
    if *eob == 0 {
        while k <= band.end {
            let rs = b.symbol(ac);
            let (mut r, s) = (i32::from(rs >> 4), rs & 15);
            let mut value = 0;
            if s == 0 {
                if r != 15 {
                    *eob = 1 << r;
                    if r > 0 {
                        *eob += b.take(r as u32) as u32;
                    }
                    break;
                }
            } else {
                value = if b.take(1) != 0 { bit } else { -bit };
            }
            while k <= band.end {
                let c = &mut out[usize::from(ZIGZAG[k])];
                if *c != 0 {
                    refine(b, c);
                } else {
                    if r == 0 {
                        *c = value;
                        k += 1;
                        break;
                    }
                    r -= 1;
                }
                k += 1;
            }
            if b.exhausted {
                return;
            }
        }
    }
    if *eob > 0 {
        while k <= band.end {
            let c = &mut out[usize::from(ZIGZAG[k])];
            if *c != 0 {
                refine(b, c);
            }
            k += 1;
        }
        *eob -= 1;
    }
}
