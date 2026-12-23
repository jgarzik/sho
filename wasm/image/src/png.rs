//! PNG and APNG.

use std::borrow::Cow;

use sho_gfx::inflate;

use crate::canvas::{Canvas, Dispose, Region, blend, rgba};
use crate::{Format, ImageError, Info};

const ADAM7: [(usize, usize, usize, usize); 7] = [
    (0, 0, 8, 8),
    (4, 0, 8, 8),
    (0, 4, 4, 8),
    (2, 0, 4, 4),
    (0, 2, 2, 4),
    (1, 0, 2, 2),
    (0, 1, 1, 2),
];

#[derive(Clone, Copy, PartialEq, Eq)]
enum Kind {
    Gray,
    Rgb,
    Palette,
    GrayAlpha,
    Rgba,
}

struct FrameControl {
    region: Region,
    delay: u32,
    dispose: Dispose,
    over: bool,
}

pub struct Png {
    w: usize,
    h: usize,
    kind: Kind,
    depth: usize,
    interlaced: bool,
    palette: [[u8; 4]; 256],
    /// Color key (`tRNS`) in source sample units.
    key: Option<[u16; 3]>,
    /// Offset of the next unread chunk.
    pos: usize,
    animation: Option<Canvas>,
    first: bool,
}

struct Chunk<'a> {
    tag: [u8; 4],
    data: &'a [u8],
    next: usize,
}

/// Reads the chunk at `pos`, clipping its payload if the file is truncated.
fn chunk(src: &[u8], pos: usize) -> Option<Chunk<'_>> {
    let head = src.get(pos..)?.first_chunk::<8>()?;
    let len = u32::from_be_bytes([head[0], head[1], head[2], head[3]]) as usize;
    let start = pos + 8;
    let end = start.saturating_add(len).min(src.len());
    Some(Chunk {
        tag: [head[4], head[5], head[6], head[7]],
        data: &src[start..end],
        next: end.saturating_add(4),
    })
}

fn be32(d: &[u8], at: usize) -> Option<u32> {
    d.get(at..)?.first_chunk().map(|b| u32::from_be_bytes(*b))
}

fn be16(d: &[u8], at: usize) -> Option<u16> {
    d.get(at..)?.first_chunk().map(|b| u16::from_be_bytes(*b))
}

impl Png {
    pub fn open(src: &[u8]) -> Result<(Self, Info), ImageError> {
        let bad = ImageError::Corrupt;
        let ihdr = chunk(src, 8).filter(|c| &c.tag == b"IHDR").ok_or(bad)?;
        let &[
            _,
            _,
            _,
            _,
            _,
            _,
            _,
            _,
            depth,
            color,
            0,
            0,
            interlace @ 0..=1,
        ] = ihdr.data
        else {
            return Err(bad);
        };
        let (w, h) = (
            be32(ihdr.data, 0).ok_or(bad)?,
            be32(ihdr.data, 4).ok_or(bad)?,
        );
        let kind = match (color, depth) {
            (0, 1 | 2 | 4 | 8 | 16) => Kind::Gray,
            (2, 8 | 16) => Kind::Rgb,
            (3, 1 | 2 | 4 | 8) => Kind::Palette,
            (4, 8 | 16) => Kind::GrayAlpha,
            (6, 8 | 16) => Kind::Rgba,
            _ => return Err(bad),
        };
        let mut png = Self {
            w: w as usize,
            h: h as usize,
            kind,
            depth: usize::from(depth),
            interlaced: interlace == 1,
            palette: [[0, 0, 0, 255]; 256],
            key: None,
            pos: ihdr.next,
            animation: None,
            first: true,
        };
        let mut info = Info {
            format: Format::Png,
            width: w,
            height: h,
            frames: 1,
            plays: 1,
            has_alpha: matches!(kind, Kind::GrayAlpha | Kind::Rgba),
        };
        let mut have_palette = false;
        loop {
            let c = chunk(src, png.pos).ok_or(bad)?;
            match &c.tag {
                b"PLTE" => {
                    have_palette = true;
                    for (slot, rgb) in png.palette.iter_mut().zip(c.data.as_chunks::<3>().0) {
                        slot[..3].copy_from_slice(rgb);
                    }
                }
                b"tRNS" => {
                    info.has_alpha = true;
                    match kind {
                        Kind::Palette => {
                            for (slot, &a) in png.palette.iter_mut().zip(c.data) {
                                slot[3] = a;
                            }
                        }
                        Kind::Gray => png.key = be16(c.data, 0).map(|g| [g; 3]),
                        Kind::Rgb => {
                            png.key =
                                (|| Some([be16(c.data, 0)?, be16(c.data, 2)?, be16(c.data, 4)?]))();
                        }
                        _ => {}
                    }
                }
                b"acTL" => {
                    if let (Some(n @ 1..), Some(plays)) = (be32(c.data, 0), be32(c.data, 4)) {
                        info.frames = n;
                        info.plays = plays;
                        png.animation = Some(Canvas::new(png.w, png.h));
                    }
                }
                b"fcTL" | b"IDAT" => break,
                b"IEND" => return Err(bad),
                _ => {}
            }
            png.pos = c.next;
        }
        if kind == Kind::Palette && !have_palette {
            return Err(bad);
        }
        if info.frames == 1 {
            // One declared frame may still use fcTL; the default image is it.
            png.animation = None;
        }
        info.has_alpha |= png.animation.is_some();
        Ok((png, info))
    }

    /// Collects consecutive data chunks starting at `pos`.
    fn data<'a>(&mut self, src: &'a [u8], tag: [u8; 4], skip: usize) -> Cow<'a, [u8]> {
        let mut out = Cow::Borrowed(&[][..]);
        while let Some(c) = chunk(src, self.pos).filter(|c| c.tag == tag) {
            let part = c.data.get(skip..).unwrap_or(&[]);
            if out.is_empty() {
                out = Cow::Borrowed(part);
            } else {
                out.to_mut().extend_from_slice(part);
            }
            self.pos = c.next;
        }
        out
    }

    pub fn next_frame(&mut self, src: &[u8], out: &mut Vec<u8>) -> Result<Option<u32>, ImageError> {
        let Some(mut canvas) = self.animation.take() else {
            while let Some(c) = chunk(src, self.pos).filter(|c| &c.tag != b"IDAT") {
                self.pos = c.next;
            }
            let data = self.data(src, *b"IDAT", 0);
            *out = self.pixels(&data, self.w, self.h)?;
            return Ok(Some(0));
        };
        let res = self.next_animated(src, &mut canvas);
        if matches!(res, Ok(Some(_))) {
            canvas.emit(out)?;
        }
        self.animation = Some(canvas);
        res
    }

    fn next_animated(
        &mut self,
        src: &[u8],
        canvas: &mut Canvas,
    ) -> Result<Option<u32>, ImageError> {
        let mut control = None;
        while let Some(c) = chunk(src, self.pos) {
            let data = match &c.tag {
                b"fcTL" => {
                    control = frame_control(c.data);
                    self.pos = c.next;
                    continue;
                }
                b"IDAT" if control.is_some() => self.data(src, *b"IDAT", 0),
                b"fdAT" if control.is_some() => self.data(src, *b"fdAT", 4),
                b"IEND" => break,
                _ => {
                    self.pos = c.next;
                    continue;
                }
            };
            let Some(mut fc) = control.take().filter(|f| f.region.fits(self.w, self.h)) else {
                return Err(ImageError::Corrupt);
            };
            let region = fc.region;
            if self.first && fc.dispose == Dispose::Restore {
                fc.dispose = Dispose::Clear;
            }
            self.first = false;
            let px = self.pixels(&data, region.w, region.h)?;
            canvas.begin(region, fc.dispose)?;
            for (y, line) in px.chunks_exact(region.w * 4).enumerate() {
                let dst = canvas.row(&region, y);
                if fc.over {
                    let (dst, _) = dst.as_chunks_mut::<4>();
                    for (d, s) in dst.iter_mut().zip(line.as_chunks::<4>().0) {
                        blend(d, *s);
                    }
                } else {
                    dst.copy_from_slice(line);
                }
            }
            return Ok(Some(fc.delay));
        }
        Ok(None)
    }

    /// Decompresses and converts a `w` by `h` image. Rows missing from
    /// truncated data stay transparent.
    fn pixels(&self, data: &[u8], w: usize, h: usize) -> Result<Vec<u8>, ImageError> {
        let channels = match self.kind {
            Kind::Gray | Kind::Palette => 1,
            Kind::GrayAlpha => 2,
            Kind::Rgb => 3,
            Kind::Rgba => 4,
        };
        let bits = channels * self.depth;
        let passes: &[_] = if self.interlaced {
            &ADAM7
        } else {
            &[(0, 0, 1, 1)]
        };
        let size = |&(x0, y0, dx, dy): &(usize, usize, usize, usize)| {
            (
                w.saturating_sub(x0).div_ceil(dx),
                h.saturating_sub(y0).div_ceil(dy),
            )
        };
        let total: usize = passes
            .iter()
            .map(size)
            .filter(|s| s.0 > 0)
            .map(|(pw, ph)| ((pw * bits).div_ceil(8) + 1) * ph)
            .sum();
        let mut raw = Vec::new();
        // DEFLATE expands at most 1032:1, so tiny files cannot reserve much.
        raw.try_reserve_exact(total.min(data.len().saturating_mul(1032)))
            .map_err(|_| ImageError::Limit)?;
        // Every error leaves the decoded prefix behind; surplus output is fine.
        let status = inflate::zlib(data, total, &mut raw);
        if raw.is_empty() && status.is_err() {
            return Err(ImageError::Corrupt);
        }

        let mut out = rgba(w, h)?;
        let bpp = bits.div_ceil(8);
        let mut rest = raw.as_mut_slice();
        let mut line = vec![0u8; if self.interlaced { w * 4 } else { 0 }];
        for pass in passes {
            let (pw, ph) = size(pass);
            if pw == 0 {
                continue;
            }
            let stride = (pw * bits).div_ceil(8);
            let mut prev: &[u8] = &[];
            for y in 0..ph {
                if rest.len() < stride + 1 {
                    return Ok(out);
                }
                let (cur, tail) = rest.split_at_mut(stride + 1);
                rest = tail;
                let (filter, cur) = cur.split_at_mut(1);
                if !unfilter(filter[0], bpp, prev, cur) {
                    return Ok(out);
                }
                let (x0, y0, dx, dy) = *pass;
                let at = (y0 + y * dy) * w * 4;
                let dst = &mut out[at..at + w * 4];
                if dx == 1 {
                    self.expand(cur, dst);
                } else {
                    self.expand(cur, &mut line[..pw * 4]);
                    for (px, d) in line
                        .as_chunks::<4>()
                        .0
                        .iter()
                        .zip(dst[x0 * 4..].chunks_mut(dx * 4))
                    {
                        d[..4].copy_from_slice(px);
                    }
                }
                prev = cur;
            }
        }
        Ok(out)
    }

    /// Converts one unfiltered scanline to RGBA8.
    fn expand(&self, row: &[u8], out: &mut [u8]) {
        let (out, _) = out.as_chunks_mut::<4>();
        let wide = self.depth == 16;
        match self.kind {
            Kind::Rgba if !wide => out.as_flattened_mut().copy_from_slice(row),
            Kind::Rgba => {
                for (o, s) in out.iter_mut().zip(row.as_chunks::<8>().0) {
                    *o = [s[0], s[2], s[4], s[6]];
                }
            }
            Kind::GrayAlpha => {
                let step = self.depth / 8;
                for (o, s) in out.iter_mut().zip(row.chunks_exact(2 * step)) {
                    *o = [s[0], s[0], s[0], s[step]];
                }
            }
            Kind::Rgb if wide => {
                for (o, s) in out.iter_mut().zip(row.as_chunks::<6>().0) {
                    let full = [0, 2, 4].map(|i| u16::from_be_bytes([s[i], s[i + 1]]));
                    let alpha = if self.key == Some(full) { 0 } else { 255 };
                    *o = [s[0], s[2], s[4], alpha];
                }
            }
            Kind::Rgb => {
                // An 8-bit key only uses the low byte of each sample.
                let key = self.key.map(|k| k.map(|v| v as u8));
                for (o, s) in out.iter_mut().zip(row.as_chunks::<3>().0) {
                    let alpha = if key == Some(*s) { 0 } else { 255 };
                    *o = [s[0], s[1], s[2], alpha];
                }
            }
            Kind::Gray if wide => {
                for (o, s) in out.iter_mut().zip(row.as_chunks::<2>().0) {
                    let hit = self.key.is_some_and(|k| k[0] == u16::from_be_bytes(*s));
                    *o = [s[0], s[0], s[0], if hit { 0 } else { 255 }];
                }
            }
            Kind::Gray | Kind::Palette => {
                let max = (1u32 << self.depth) - 1;
                let mut lut = self.palette;
                if self.kind == Kind::Gray {
                    let key = self.key.map(|k| u32::from(k[0]) & max);
                    for (i, slot) in (0..=max).zip(&mut lut) {
                        let v = (i * 255 / max) as u8;
                        *slot = [v, v, v, if key == Some(i) { 0 } else { 255 }];
                    }
                }
                if self.depth == 8 {
                    for (o, &s) in out.iter_mut().zip(row) {
                        *o = lut[usize::from(s)];
                    }
                    return;
                }
                let per = 8 / self.depth;
                for (group, &byte) in out.chunks_mut(per).zip(row) {
                    for (i, o) in group.iter_mut().enumerate() {
                        let shift = 8 - self.depth * (i + 1);
                        *o = lut[usize::from(byte >> shift) & max as usize];
                    }
                }
            }
        }
    }
}

fn frame_control(d: &[u8]) -> Option<FrameControl> {
    let field = |at| be32(d, at).map(|v| v as usize);
    let region = Region {
        w: field(4)?,
        h: field(8)?,
        x: field(12)?,
        y: field(16)?,
    };
    let (num, den) = (u32::from(be16(d, 20)?), u32::from(be16(d, 22)?));
    Some(FrameControl {
        region,
        delay: num * 1000 / if den == 0 { 100 } else { den },
        dispose: match d.get(24)? {
            1 => Dispose::Clear,
            2 => Dispose::Restore,
            _ => Dispose::Keep,
        },
        over: *d.get(25)? == 1,
    })
    .filter(|f| region.w > 0 && region.h > 0 && f.delay < u32::MAX)
}

/// Reverses one scanline filter in place. `prev` is empty for the first row.
fn unfilter(filter: u8, bpp: usize, prev: &[u8], cur: &mut [u8]) -> bool {
    match (filter, prev.is_empty()) {
        (0, _) | (2, true) => {}
        (1, _) | (4, true) => match bpp {
            3 => sub::<3>(cur),
            4 => sub::<4>(cur),
            _ => {
                for i in bpp..cur.len() {
                    cur[i] = cur[i].wrapping_add(cur[i - bpp]);
                }
            }
        },
        (2, false) => {
            for (c, p) in cur.iter_mut().zip(prev) {
                *c = c.wrapping_add(*p);
            }
        }
        (3, first) => {
            for i in 0..cur.len() {
                let left = if i >= bpp { cur[i - bpp] } else { 0 };
                let up = if first { 0 } else { prev[i] };
                cur[i] = cur[i].wrapping_add(((u16::from(left) + u16::from(up)) / 2) as u8);
            }
        }
        (4, false) => match bpp {
            1 => paeth::<1>(prev, cur),
            2 => paeth::<2>(prev, cur),
            3 => paeth::<3>(prev, cur),
            4 => paeth::<4>(prev, cur),
            6 => paeth::<6>(prev, cur),
            _ => paeth::<8>(prev, cur),
        },
        _ => return false,
    }
    true
}

fn sub<const N: usize>(cur: &mut [u8]) {
    let mut left = [0u8; N];
    for px in cur.as_chunks_mut::<N>().0 {
        for i in 0..N {
            left[i] = left[i].wrapping_add(px[i]);
        }
        *px = left;
    }
}

fn paeth<const N: usize>(prev: &[u8], cur: &mut [u8]) {
    let (mut left, mut diag) = ([0u8; N], [0u8; N]);
    for (px, up) in cur
        .as_chunks_mut::<N>()
        .0
        .iter_mut()
        .zip(prev.as_chunks::<N>().0)
    {
        for i in 0..N {
            let (a, b, c) = (i16::from(left[i]), i16::from(up[i]), i16::from(diag[i]));
            let (pa, pb, pc) = ((b - c).abs(), (a - c).abs(), (a + b - 2 * c).abs());
            let pred = if pa <= pb && pa <= pc {
                a
            } else if pb <= pc {
                b
            } else {
                c
            };
            left[i] = px[i].wrapping_add(pred as u8);
        }
        diag = *up;
        *px = left;
    }
}
