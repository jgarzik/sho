//! GIF87a and GIF89a, including animation.

use crate::canvas::{Canvas, Dispose, Region, alloc};
use crate::{Format, ImageError, Info};

const MAX_CODES: usize = 4096;

type Palette<'a> = &'a [[u8; 3]];

/// Graphic control extension state for the next image.
#[derive(Clone, Copy, Default)]
struct Control {
    delay: u32,
    dispose: Dispose,
    transparent: Option<u8>,
}

struct Image<'a> {
    region: Region,
    interlaced: bool,
    palette: Option<Palette<'a>>,
    /// Offset of the LZW minimum code size byte.
    data: usize,
}

enum Block<'a> {
    Control(Control),
    Loops(u32),
    Image(Image<'a>),
}

pub struct Gif {
    canvas: Canvas,
    global: Option<(usize, usize)>,
    pos: usize,
}

fn le16(d: &[u8], at: usize) -> Option<usize> {
    d.get(at..)?
        .first_chunk()
        .map(|b| usize::from(u16::from_le_bytes(*b)))
}

/// Offset just past the sub-block chain at `pos`.
fn skip_blocks(src: &[u8], mut pos: usize) -> usize {
    while let Some(&n) = src.get(pos) {
        pos += 1 + usize::from(n);
        if n == 0 {
            break;
        }
    }
    pos
}

fn palette(src: &[u8], at: usize, entries: usize) -> Option<Palette<'_>> {
    Some(src.get(at..at + entries * 3)?.as_chunks::<3>().0)
}

/// Parses the next meaningful block, advancing `pos`. For images, `pos` stops
/// at the pixel data.
fn next_block<'a>(src: &'a [u8], pos: &mut usize) -> Option<Block<'a>> {
    loop {
        match *src.get(*pos)? {
            0x21 => {
                let label = *src.get(*pos + 1)?;
                let body = *pos + 2;
                *pos = skip_blocks(src, body);
                match (label, src.get(body..)?) {
                    (0xF9, [4, flags, _, _, index, ..]) => {
                        return Some(Block::Control(Control {
                            delay: le16(src, body + 2)? as u32 * 10,
                            dispose: match flags >> 2 & 7 {
                                2 => Dispose::Clear,
                                // 4 is a historical misencoding of 3.
                                3 | 4 => Dispose::Restore,
                                _ => Dispose::Keep,
                            },
                            transparent: (flags & 1 != 0).then_some(*index),
                        }));
                    }
                    (0xFF, [11, app @ ..])
                        if app.starts_with(b"NETSCAPE2.0") || app.starts_with(b"ANIMEXTS1.0") =>
                    {
                        if let Some([3, 1, lo, hi]) = app.get(11..15) {
                            let n = u32::from(u16::from_le_bytes([*lo, *hi]));
                            // The field counts repeats after the first play.
                            return Some(Block::Loops(if n == 0 { 0 } else { n + 1 }));
                        }
                    }
                    _ => {}
                }
            }
            0x2C => {
                let at = *pos + 1;
                let flags = *src.get(at + 8)?;
                let mut data = at + 9;
                let mut local = None;
                if flags & 0x80 != 0 {
                    let n = 2 << (flags & 7);
                    local = Some(palette(src, data, n)?);
                    data += n * 3;
                }
                *pos = data;
                return Some(Block::Image(Image {
                    region: Region {
                        x: le16(src, at)?,
                        y: le16(src, at + 2)?,
                        w: le16(src, at + 4)?,
                        h: le16(src, at + 6)?,
                    },
                    interlaced: flags & 0x40 != 0,
                    palette: local,
                    data,
                }));
            }
            0x3B => return None,
            // Tolerate stray padding between blocks.
            _ => *pos += 1,
        }
    }
}

impl Gif {
    pub fn open(src: &[u8]) -> Result<(Self, Info), ImageError> {
        let bad = ImageError::Corrupt;
        let (mut w, mut h) = (le16(src, 6).ok_or(bad)?, le16(src, 8).ok_or(bad)?);
        let flags = *src.get(10).ok_or(bad)?;
        let mut start = 13;
        let mut global = None;
        if flags & 0x80 != 0 {
            let n = 2 << (flags & 7);
            global = Some((start, n));
            start += n * 3;
        }
        let (mut frames, mut plays, mut see_through) = (0u32, 1, false);
        let mut pos = start;
        let mut control = Control::default();
        while let Some(block) = next_block(src, &mut pos) {
            match block {
                Block::Control(c) => control = c,
                Block::Loops(n) => plays = n,
                Block::Image(img) => {
                    let r = img.region;
                    if frames == 0 {
                        if w == 0 || h == 0 {
                            (w, h) = (r.x + r.w, r.y + r.h);
                        }
                        see_through = r.x > 0 || r.y > 0 || r.w < w || r.h < h;
                    }
                    see_through |=
                        control.transparent.is_some() || control.dispose != Dispose::Keep;
                    control = Control::default();
                    frames += 1;
                    pos = skip_blocks(src, img.data + 1);
                }
            }
        }
        if frames == 0 {
            return Err(bad);
        }
        let info = Info {
            format: Format::Gif,
            width: w as u32,
            height: h as u32,
            frames,
            plays,
            // Truncated pixel data leaves holes, which only decoding reveals.
            has_alpha: see_through || src.last() != Some(&0x3B),
        };
        let gif = Self {
            canvas: Canvas::new(w, h),
            global,
            pos: start,
        };
        Ok((gif, info))
    }

    pub fn next_frame(&mut self, src: &[u8], out: &mut Vec<u8>) -> Result<Option<u32>, ImageError> {
        let mut control = Control::default();
        let img = loop {
            match next_block(src, &mut self.pos) {
                Some(Block::Control(c)) => control = c,
                Some(Block::Loops(_)) => {}
                Some(Block::Image(img)) => break img,
                None => return Ok(None),
            }
        };
        let Some(&min_bits) = src.get(img.data) else {
            return Err(ImageError::Corrupt);
        };
        self.pos = skip_blocks(src, img.data + 1);
        let full = img.region;
        // Only the part of the frame inside the canvas is visible.
        let visible = Region {
            x: full.x.min(self.canvas.w),
            y: full.y.min(self.canvas.h),
            w: full.w.min(self.canvas.w.saturating_sub(full.x)),
            h: full.h.min(self.canvas.h.saturating_sub(full.y)),
        };
        self.canvas.begin(visible, control.dispose)?;
        if full.w > 0 && full.h > 0 && (1..=11).contains(&min_bits) {
            // Rows below the canvas still consume codes but never show.
            let limit = full.w * full.h;
            if limit as u64 > crate::MAX_PIXELS {
                return Err(ImageError::Limit);
            }
            let indices = lzw(src, img.data + 1, min_bits, limit)?;
            let colors = img
                .palette
                .or_else(|| self.global.and_then(|(at, n)| palette(src, at, n)))
                .unwrap_or(&[]);
            let mut lut = [[0u8; 4]; 256];
            for (slot, c) in lut.iter_mut().zip(colors) {
                *slot = [c[0], c[1], c[2], 255];
            }
            if let Some(t) = control.transparent {
                lut[usize::from(t)] = [0; 4];
            }
            for (i, line) in indices.chunks(full.w).enumerate() {
                let y = if img.interlaced {
                    interlaced_row(i, full.h)
                } else {
                    i
                };
                if y >= visible.h {
                    continue;
                }
                let dst = self.canvas.row(&visible, y).as_chunks_mut::<4>().0;
                for (d, &s) in dst.iter_mut().zip(line) {
                    let c = lut[usize::from(s)];
                    if c[3] != 0 {
                        *d = c;
                    }
                }
            }
        }
        self.canvas.emit(out)?;
        Ok(Some(control.delay))
    }
}

/// Maps the `i`th stored row of an interlaced image to its display row.
fn interlaced_row(i: usize, h: usize) -> usize {
    let mut i = i;
    for (start, step) in [(0, 8), (4, 8), (2, 4), (1, 2)] {
        let rows = h.saturating_sub(start).div_ceil(step);
        if i < rows {
            return start + i * step;
        }
        i -= rows;
    }
    h
}

/// Decodes up to `limit` color indices, stopping quietly at damaged data.
fn lzw(src: &[u8], mut pos: usize, min_bits: u8, limit: usize) -> Result<Vec<u8>, ImageError> {
    let clear = 1usize << min_bits;
    let end = clear + 1;
    let mut prefix = [0u16; MAX_CODES];
    let mut suffix = [0u8; MAX_CODES];
    let mut length = [0u16; MAX_CODES];
    for i in 0..clear {
        suffix[i] = i as u8;
        length[i] = 1;
    }
    // A code expands to at most 4096 indices, so output tracks input size.
    let input = skip_blocks(src, pos).min(src.len()).saturating_sub(pos);
    let mut out: Vec<u8> = alloc(0, 0)?;
    out.try_reserve(limit.min(input.saturating_mul(16)))
        .map_err(|_| ImageError::Limit)?;

    let (mut buf, mut have) = (0u64, 0u32);
    let mut block: &[u8] = &[];
    let mut width = u32::from(min_bits) + 1;
    let mut next = end + 1;
    let mut prev: Option<usize> = None;
    while out.len() < limit {
        while have < width {
            if let Some((&byte, rest)) = block.split_first() {
                buf |= u64::from(byte) << have;
                have += 8;
                block = rest;
                continue;
            }
            let n = src.get(pos).map_or(0, |&n| usize::from(n));
            if n == 0 {
                return Ok(out);
            }
            block = &src[pos + 1..src.len().min(pos + 1 + n)];
            pos += 1 + n;
        }
        let code = (buf & ((1 << width) - 1)) as usize;
        buf >>= width;
        have -= width;
        if code == clear {
            width = u32::from(min_bits) + 1;
            next = end + 1;
            prev = None;
            continue;
        }
        if code == end || code > next || (code == next && prev.is_none()) {
            return Ok(out);
        }
        let Some(before) = prev else {
            if code >= clear {
                return Ok(out);
            }
            out.push(suffix[code]);
            prev = Some(code);
            continue;
        };
        // `next` itself means "previous string plus its own first index".
        let base = if code == next { before } else { code };
        let len = usize::from(length[base]);
        let start = out.len();
        out.resize(start + len, 0);
        let mut walk = base;
        for slot in out[start..].iter_mut().rev() {
            *slot = suffix[walk];
            walk = usize::from(prefix[walk]);
        }
        let first = out[start];
        if code == next {
            out.push(first);
        }
        if next < MAX_CODES {
            prefix[next] = before as u16;
            suffix[next] = first;
            length[next] = length[before] + 1;
            next += 1;
            if next == 1 << width && width < 12 {
                width += 1;
            }
        }
        prev = Some(code);
    }
    out.truncate(limit);
    Ok(out)
}
