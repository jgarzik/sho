//! Windows and OS/2 bitmaps, plus the headerless variant used by ICO.

use crate::canvas::{alloc, rgba};
use crate::{Format, ImageError, Info, MAX_SIDE};

#[derive(Clone, Copy, PartialEq, Eq)]
enum Coding {
    Raw,
    Rle4,
    Rle8,
}

/// One channel of a bit-field pixel.
#[derive(Clone, Copy, Default)]
struct Field {
    shift: u32,
    max: u32,
}

impl Field {
    fn new(mask: u32) -> Self {
        if mask == 0 {
            return Self::default();
        }
        let shift = mask.trailing_zeros();
        Self {
            shift,
            max: mask >> shift,
        }
    }

    fn get(self, px: u32) -> u8 {
        if self.max == 0 {
            return 0;
        }
        (u64::from(px >> self.shift & self.max) * 255 / u64::from(self.max)) as u8
    }
}

pub struct Bmp {
    w: usize,
    h: usize,
    top_down: bool,
    bits: usize,
    coding: Coding,
    fields: [Field; 4],
    palette: Vec<[u8; 4]>,
    /// Offset of pixel data.
    data: usize,
}

fn le16(d: &[u8], at: usize) -> Option<u32> {
    d.get(at..)?
        .first_chunk()
        .map(|b| u32::from(u16::from_le_bytes(*b)))
}

fn le32(d: &[u8], at: usize) -> Option<u32> {
    d.get(at..)?.first_chunk().map(|b| u32::from_le_bytes(*b))
}

impl Bmp {
    pub fn open(src: &[u8]) -> Result<(Self, Info), ImageError> {
        let offset = le32(src, 10).ok_or(ImageError::Corrupt)? as usize;
        let mut bmp = Self::parse(src, 14)?;
        // A zero offset means the pixels directly follow the palette.
        if offset != 0 {
            bmp.data = offset;
        }
        let info = Info {
            format: Format::Bmp,
            width: bmp.w as u32,
            height: bmp.h as u32,
            frames: 1,
            plays: 1,
            has_alpha: bmp.fields[3].max != 0 || bmp.coding != Coding::Raw,
        };
        Ok((bmp, info))
    }

    /// Parses the information header at `at`; pixel data is assumed to follow
    /// the palette.
    pub fn parse(src: &[u8], at: usize) -> Result<Self, ImageError> {
        let bad = ImageError::Corrupt;
        let hdr = src.get(at..).ok_or(bad)?;
        let size = le32(hdr, 0).ok_or(bad)? as usize;
        let core = size == 12;
        let (w, h, bits, compression, used) = if core {
            let bits = le16(hdr, 10).ok_or(bad)?;
            let (w, h) = (le16(hdr, 4).ok_or(bad)?, le16(hdr, 6).ok_or(bad)?);
            (w as i32, h as i32, bits, 0, 0)
        } else if (40..=1024).contains(&size) {
            (
                le32(hdr, 4).ok_or(bad)? as i32,
                le32(hdr, 8).ok_or(bad)? as i32,
                le16(hdr, 14).ok_or(bad)?,
                le32(hdr, 16).ok_or(bad)?,
                le32(hdr, 32).ok_or(bad)?,
            )
        } else {
            return Err(ImageError::Unsupported);
        };
        if w <= 0 || h == 0 {
            return Err(bad);
        }
        if w.unsigned_abs().max(h.unsigned_abs()) > MAX_SIDE {
            return Err(ImageError::Limit);
        }
        let coding = match (compression, bits) {
            (0, 1 | 4 | 8 | 16 | 24 | 32) | (3 | 6, 16 | 32) => Coding::Raw,
            (1, 8) => Coding::Rle8,
            (2, 4) => Coding::Rle4,
            _ => return Err(ImageError::Unsupported),
        };
        let mut data = at + size;
        let mut masks = match bits {
            16 => [0x7C00, 0x03E0, 0x001F, 0],
            _ => [0xFF_0000, 0xFF00, 0xFF, 0],
        };
        if compression == 3 || compression == 6 {
            // V2+ headers contain the masks; a V1 header is followed by them.
            let alpha = size >= 56 || compression == 6;
            for (i, m) in masks.iter_mut().enumerate().take(3 + usize::from(alpha)) {
                *m = le32(hdr, 40 + i * 4).ok_or(bad)?;
            }
            if size == 40 {
                data += 12 + 4 * usize::from(alpha);
            }
        }
        let mut palette = Vec::new();
        if bits <= 8 {
            let limit = 1usize << bits;
            let count = if used == 0 { limit } else { used as usize };
            let entry = if core { 3 } else { 4 };
            let table = src.get(data..).ok_or(bad)?;
            palette.extend(
                table
                    .chunks_exact(entry)
                    .take(count.min(limit))
                    .map(|c| [c[2], c[1], c[0], 255]),
            );
            data = data.saturating_add(count.saturating_mul(entry));
            palette.resize(256, [0, 0, 0, 255]);
        }
        Ok(Self {
            w: w as usize,
            h: h.unsigned_abs() as usize,
            top_down: h < 0,
            bits: bits as usize,
            coding,
            fields: masks.map(Field::new),
            palette,
            data,
        })
    }

    pub const fn size(&self) -> (usize, usize) {
        (self.w, self.h)
    }

    /// Reinterprets the bitmap as an ICO entry, whose stored height counts a
    /// trailing 1-bit mask and whose 32-bit pixels carry alpha. Returns the
    /// offset of the mask.
    pub fn make_icon(&mut self) -> usize {
        self.h /= 2;
        if self.bits == 32 {
            self.fields[3] = Field::new(0xFF00_0000);
        }
        self.data
            .saturating_add((self.w * self.bits).div_ceil(32).saturating_mul(4 * self.h))
    }

    pub fn decode(&self, src: &[u8], out: &mut Vec<u8>) -> Result<u32, ImageError> {
        *out = rgba(self.w, self.h)?;
        let data = src.get(self.data..).unwrap_or(&[]);
        if data.is_empty() {
            return Err(ImageError::Corrupt);
        }
        if self.coding != Coding::Raw {
            self.run_length(data, out)?;
            return Ok(0);
        }
        let stride = (self.w * self.bits).div_ceil(32) * 4;
        for (i, row) in data.chunks(stride).take(self.h).enumerate() {
            // The final row may lack its padding, or be cut short.
            let y = if self.top_down { i } else { self.h - 1 - i };
            let line = &mut out[y * self.w * 4..(y + 1) * self.w * 4];
            self.expand(row, line.as_chunks_mut::<4>().0);
        }
        // Many writers leave a declared alpha channel zeroed.
        let (px, _) = out.as_chunks_mut::<4>();
        if self.fields[3].max != 0 && px.iter().all(|p| p[3] == 0) {
            px.iter_mut().for_each(|p| p[3] = 255);
        }
        Ok(0)
    }

    fn expand(&self, row: &[u8], out: &mut [[u8; 4]]) {
        match self.bits {
            24 => {
                for (o, s) in out.iter_mut().zip(row.as_chunks::<3>().0) {
                    *o = [s[2], s[1], s[0], 255];
                }
            }
            16 | 32 => {
                let bytes = self.bits / 8;
                for (o, s) in out.iter_mut().zip(row.chunks_exact(bytes)) {
                    let px = s.iter().rev().fold(0, |v, &b| v << 8 | u32::from(b));
                    *o = self.fields.map(|f| f.get(px));
                    if self.fields[3].max == 0 {
                        o[3] = 255;
                    }
                }
            }
            bits => {
                let mask = (1usize << bits) - 1;
                for (group, &byte) in out.chunks_mut(8 / bits).zip(row) {
                    for (i, o) in group.iter_mut().enumerate() {
                        let index = usize::from(byte) >> (8 - bits * (i + 1)) & mask;
                        *o = self.palette[index];
                    }
                }
            }
        }
    }

    /// Decodes RLE4/RLE8. Pixels skipped by delta codes stay transparent.
    fn run_length(&self, data: &[u8], out: &mut [u8]) -> Result<(), ImageError> {
        let nibbles = self.coding == Coding::Rle4;
        let mut line = alloc(self.w, [0u8; 4])?;
        let (mut x, mut y) = (0usize, 0usize);
        let mut it = data.iter().copied();
        let mut flush = |line: &mut [[u8; 4]], y: usize| {
            if y < self.h {
                let row = if self.top_down { y } else { self.h - 1 - y };
                let at = row * self.w * 4;
                out[at..at + self.w * 4].copy_from_slice(line.as_flattened());
            }
            line.fill([0; 4]);
        };
        while y < self.h {
            let (Some(count), Some(value)) = (it.next(), it.next()) else {
                break;
            };
            let mut put = |byte: u8, i: usize| {
                let index = match (nibbles, i % 2) {
                    (false, _) => byte,
                    (true, 0) => byte >> 4,
                    (true, _) => byte & 15,
                };
                if let Some(px) = line.get_mut(x) {
                    *px = self.palette[usize::from(index)];
                }
                x += 1;
            };
            match (count, value) {
                (0, 0) => {
                    flush(&mut line, y);
                    (x, y) = (0, y + 1);
                }
                (0, 1) => break,
                (0, 2) => {
                    let (Some(dx), Some(dy)) = (it.next(), it.next()) else {
                        break;
                    };
                    x += usize::from(dx);
                    for _ in 0..dy {
                        flush(&mut line, y);
                        y += 1;
                    }
                }
                (0, n) => {
                    let n = usize::from(n);
                    let bytes = if nibbles { n.div_ceil(2) } else { n };
                    let mut left = n;
                    for _ in 0..bytes {
                        let Some(byte) = it.next() else { break };
                        for i in 0..left.min(1 + usize::from(nibbles)) {
                            put(byte, i);
                            left -= 1;
                        }
                    }
                    if bytes % 2 == 1 {
                        it.next();
                    }
                }
                (n, byte) => (0..usize::from(n)).for_each(|i| put(byte, i)),
            }
        }
        flush(&mut line, y);
        Ok(())
    }
}
