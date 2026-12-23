//! WebP container: still, alpha, and animated images.

use crate::canvas::{Canvas, Dispose, Region, blend};
use crate::{Format, ImageError, Info, vp8, vp8l};

pub struct WebP {
    w: usize,
    h: usize,
    /// Offset of the next chunk to consider.
    pos: usize,
    animation: Option<Animation>,
}

struct Animation {
    canvas: Canvas,
    previous: Option<Frame>,
    /// Whether the previous frame did not depend on earlier ones.
    previous_key: bool,
}

#[derive(Clone, Copy)]
struct Frame {
    region: Region,
    delay: u32,
    clear: bool,
    over: bool,
}

struct Chunk<'a> {
    tag: &'a [u8; 4],
    data: &'a [u8],
    next: usize,
}

/// Reads the RIFF chunk at `pos`, clipping its payload to the file.
fn chunk(src: &[u8], pos: usize) -> Option<Chunk<'_>> {
    let (tag, rest) = src.get(pos..)?.split_first_chunk::<4>()?;
    let len = u32::from_le_bytes(*rest.first_chunk()?) as usize;
    let start = pos + 8;
    let end = start.saturating_add(len).min(src.len());
    Some(Chunk {
        tag,
        data: &src[start..end],
        next: end.saturating_add(len & 1),
    })
}

fn le24(d: &[u8], at: usize) -> Option<usize> {
    let b = d.get(at..at + 3)?;
    Some(u32::from_le_bytes([b[0], b[1], b[2], 0]) as usize)
}

impl WebP {
    pub fn open(src: &[u8]) -> Result<(Self, Info), ImageError> {
        let bad = ImageError::Corrupt;
        let first = chunk(src, 12).ok_or(bad)?;
        let mut webp = Self {
            w: 0,
            h: 0,
            pos: 12,
            animation: None,
        };
        let mut info = Info {
            format: Format::WebP,
            width: 0,
            height: 0,
            frames: 1,
            plays: 1,
            has_alpha: false,
        };
        match first.tag {
            b"VP8 " => (webp.w, webp.h) = vp8::size(first.data).ok_or(bad)?,
            b"VP8L" => {
                (webp.w, webp.h, info.has_alpha) = vp8l::header(first.data).ok_or(bad)?;
            }
            b"VP8X" => {
                let flags = *first.data.first().ok_or(bad)?;
                webp.w = le24(first.data, 4).ok_or(bad)? + 1;
                webp.h = le24(first.data, 7).ok_or(bad)? + 1;
                webp.pos = first.next;
                info.has_alpha = flags & 0x10 != 0;
                if flags & 2 != 0 {
                    info.frames = 0;
                    let mut pos = webp.pos;
                    while let Some(c) = chunk(src, pos) {
                        match c.tag {
                            b"ANIM" => {
                                let n = c.data.get(4..6).ok_or(bad)?;
                                info.plays = u32::from(u16::from_le_bytes([n[0], n[1]]));
                            }
                            b"ANMF" => info.frames += 1,
                            _ => {}
                        }
                        pos = c.next;
                    }
                    if info.frames == 0 {
                        return Err(bad);
                    }
                    info.has_alpha = true;
                    webp.animation = Some(Animation {
                        canvas: Canvas::new(webp.w, webp.h),
                        previous: None,
                        previous_key: false,
                    });
                }
            }
            _ => return Err(bad),
        }
        (info.width, info.height) = (webp.w as u32, webp.h as u32);
        Ok((webp, info))
    }

    pub fn next_frame(&mut self, src: &[u8], out: &mut Vec<u8>) -> Result<Option<u32>, ImageError> {
        let (w, h) = (self.w, self.h);
        let Some(anim) = &mut self.animation else {
            *out = picture(src, self.pos, w, h)?;
            return Ok(Some(0));
        };
        while let Some(c) = chunk(src, self.pos) {
            self.pos = c.next;
            if c.tag != b"ANMF" {
                continue;
            }
            let frame = Frame::parse(c.data)
                .filter(|f| f.region.fits(w, h))
                .ok_or(ImageError::Corrupt)?;
            let r = frame.region;
            let px = picture(c.data, 16, r.w, r.h)?;
            anim.draw(frame, &px)?;
            anim.canvas.emit(out)?;
            return Ok(Some(frame.delay));
        }
        Ok(None)
    }
}

impl Frame {
    fn parse(d: &[u8]) -> Option<Self> {
        let flags = *d.get(15)?;
        Some(Self {
            region: Region {
                x: le24(d, 0)? * 2,
                y: le24(d, 3)? * 2,
                w: le24(d, 6)? + 1,
                h: le24(d, 9)? + 1,
            },
            delay: le24(d, 12)? as u32,
            clear: flags & 1 != 0,
            over: flags & 2 == 0,
        })
    }
}

impl Animation {
    fn draw(&mut self, f: Frame, px: &[u8]) -> Result<(), ImageError> {
        let (w, h) = (self.canvas.w, self.canvas.h);
        let full = |r: &Region| r.w == w && r.h == h;
        let r = f.region;
        // A key frame starts from an empty canvas and copies pixels verbatim.
        let key = match &self.previous {
            None => true,
            Some(p) => {
                let opaque = px.as_chunks::<4>().0.iter().all(|p| p[3] == 255);
                ((opaque || !f.over) && full(&r))
                    || (p.clear && (full(&p.region) || self.previous_key))
            }
        };
        let dispose = if f.clear {
            Dispose::Clear
        } else {
            Dispose::Keep
        };
        let previous = self.previous.replace(f);
        self.canvas.begin(r, dispose)?;
        if key {
            self.canvas.px.fill(0);
        }
        // Pixels just cleared by disposal are copied, not blended, so that
        // colors under full transparency survive as libwebp keeps them.
        let cleared = previous.filter(|p| p.clear).map(|p| p.region);
        for (y, line) in px.chunks_exact(r.w * 4).enumerate() {
            let dst = self.canvas.row(&r, y);
            if key || !f.over {
                dst.copy_from_slice(line);
                continue;
            }
            let dst = dst.as_chunks_mut::<4>().0;
            for (x, (d, s)) in dst.iter_mut().zip(line.as_chunks::<4>().0).enumerate() {
                if cleared.is_some_and(|c| c.contains(r.x + x, r.y + y)) {
                    *d = *s;
                } else {
                    blend(d, *s);
                }
            }
        }
        self.previous_key = key;
        Ok(())
    }
}

/// Decodes the bitstream chunks starting at `pos` into a `w` by `h` image.
fn picture(src: &[u8], mut pos: usize, w: usize, h: usize) -> Result<Vec<u8>, ImageError> {
    let mut alpha = None;
    while let Some(c) = chunk(src, pos) {
        pos = c.next;
        match c.tag {
            b"ALPH" => alpha = Some(c.data),
            b"VP8 " => {
                if vp8::size(c.data) != Some((w, h)) {
                    return Err(ImageError::Corrupt);
                }
                let mut px = vp8::decode(c.data)?;
                if let Some(data) = alpha {
                    apply_alpha(data, w, h, &mut px)?;
                }
                return Ok(px);
            }
            b"VP8L" => {
                let (_, _, has_alpha) = vp8l::header(c.data)
                    .filter(|&(lw, lh, _)| (lw, lh) == (w, h))
                    .ok_or(ImageError::Corrupt)?;
                let lossless = vp8l::decode(&c.data[5..], w, h)?;
                let mut px = crate::canvas::rgba(w, h)?;
                let done = lossless.rows * w;
                let opaque = if has_alpha { 0 } else { 255 };
                for (o, argb) in px
                    .as_chunks_mut::<4>()
                    .0
                    .iter_mut()
                    .zip(&lossless.argb[..done])
                {
                    let [b, g, r, a] = argb.to_le_bytes();
                    *o = [r, g, b, a | opaque];
                }
                return Ok(px);
            }
            _ => {}
        }
    }
    Err(ImageError::Corrupt)
}

/// Decodes an `ALPH` payload into the alpha channel of `px`.
fn apply_alpha(data: &[u8], w: usize, h: usize, px: &mut [u8]) -> Result<(), ImageError> {
    let (&head, body) = data.split_first().ok_or(ImageError::Corrupt)?;
    let mut plane = match head & 3 {
        0 => body.get(..w * h).ok_or(ImageError::Corrupt)?.to_vec(),
        1 => {
            let img = vp8l::decode(body, w, h)?;
            if img.rows < h {
                return Err(ImageError::Corrupt);
            }
            img.argb.iter().map(|&p| (p >> 8) as u8).collect()
        }
        _ => return Err(ImageError::Corrupt),
    };
    let filter = head >> 2 & 3;
    if filter != 0 {
        for y in 0..h {
            let (above, row) = plane.split_at_mut(y * w);
            let row = &mut row[..w];
            let above = above.len().checked_sub(w).map(|at| &above[at..]);
            // The first column always predicts from above, the first row left.
            let mut left = above.map_or(0, |a| a[0]);
            let mut corner = left;
            for (x, p) in row.iter_mut().enumerate() {
                let up = above.map_or(left, |a| a[x]);
                let pred = match filter {
                    1 => left,
                    2 => up,
                    _ if x == 0 || above.is_none() => left,
                    _ => {
                        let v = i16::from(left) + i16::from(up) - i16::from(corner);
                        v.clamp(0, 255) as u8
                    }
                };
                *p = p.wrapping_add(pred);
                (left, corner) = (*p, up);
            }
        }
    }
    for (p, a) in px.as_chunks_mut::<4>().0.iter_mut().zip(plane) {
        // Rows lost to truncation are already transparent.
        p[3] &= a;
    }
    Ok(())
}
