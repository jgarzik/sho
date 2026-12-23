//! Decoded images and resampling.
//!
//! Axis-aligned draws resample separably with exact area averaging when
//! shrinking and bilinear interpolation when enlarging. Other transforms
//! average the source down by whole factors and then sample bilinearly.

use std::rc::Rc;

use sho_gfx::color::Color;
use sho_gfx::geom::{Affine, Rect};
use sho_guest::dom_client::{DomError, PeerResult};

use crate::paint::pack;
use crate::pixel::{IRect, filled, premultiply};

/// Premultiplied source image.
#[derive(Debug)]
pub struct Image {
    pub width: usize,
    pub height: usize,
    pub pixels: Vec<u32>,
}

impl Image {
    /// Takes straight-alpha RGBA8 pixels, which must match the size exactly.
    pub fn new(width: usize, height: usize, rgba: &[u8]) -> PeerResult<Self> {
        let count = width.checked_mul(height).ok_or(DomError::Invalid)?;
        let (source, rest) = rgba.as_chunks::<4>();
        if count == 0 || source.len() != count || !rest.is_empty() {
            return Err(DomError::Invalid);
        }
        let mut pixels = filled(count, 0)?;
        for (px, s) in pixels.iter_mut().zip(source) {
            *px = premultiply(Color(u32::from_le_bytes(*s)));
        }
        Ok(Self {
            width,
            height,
            pixels,
        })
    }

    fn row(&self, y: usize) -> &[u32] {
        &self.pixels[y * self.width..(y + 1) * self.width]
    }
}

/// Source samples and weights contributing to each destination pixel.
struct Axis {
    /// First destination pixel covered by `spans`.
    origin: i32,
    /// `(first source index, first weight index, count)`.
    spans: Vec<(u32, u32, u32)>,
    weights: Vec<f32>,
}

impl Axis {
    /// Maps destination pixels `d0..d1` through `src = pos * step + offset`,
    /// reading only source samples `lo..hi`.
    fn new((d0, d1): (i32, i32), step: f64, offset: f64, (lo, hi): (i64, i64)) -> Self {
        let mut axis = Self {
            origin: d0,
            spans: Vec::with_capacity((d1 - d0).max(0) as usize),
            weights: Vec::new(),
        };
        let clamp = |i: f64| (i as i64).clamp(lo, hi - 1);
        for d in d0..d1 {
            let start = axis.weights.len() as u32;
            let first;
            if step > 1.0 {
                let a = (f64::from(d) * step + offset).clamp(lo as f64, hi as f64);
                let b = (f64::from(d + 1) * step + offset).clamp(lo as f64, hi as f64);
                first = clamp(a.floor());
                let last = clamp(b.ceil() - 1.0).max(first);
                let total = b - a;
                for i in first..=last {
                    let w = (b.min(i as f64 + 1.0) - a.max(i as f64)) / total;
                    // A pixel entirely outside the source repeats its edge.
                    axis.weights.push(if total > 0.0 { w as f32 } else { 1.0 });
                }
            } else {
                let c = (f64::from(d) + 0.5) * step + offset - 0.5;
                let f = c - c.floor();
                first = clamp(c.floor());
                if f == 0.0 || clamp(c.floor() + 1.0) == first {
                    axis.weights.push(1.0);
                } else {
                    axis.weights.extend([1.0 - f as f32, f as f32]);
                }
            }
            let n = axis.weights.len() as u32 - start;
            axis.spans.push((first as u32, start, n));
        }
        axis
    }

    fn at(&self, d: i32) -> (usize, &[f32]) {
        let (first, start, n) = self.spans[(d - self.origin) as usize];
        (
            first as usize,
            &self.weights[start as usize..(start + n) as usize],
        )
    }
}

fn unpack(px: u32) -> [f32; 4] {
    px.to_le_bytes().map(f32::from)
}

fn add(acc: &mut [f32; 4], px: [f32; 4], w: f32) {
    for (a, p) in acc.iter_mut().zip(px) {
        *a += p * w;
    }
}

enum Sampler {
    Separable {
        x: Axis,
        y: Axis,
        /// Recently resampled source rows, newest last.
        rows: Vec<(usize, Vec<[f32; 4]>)>,
    },
    Affine {
        /// Device space to `image` pixels.
        inverse: Affine,
        /// Readable region of `image`.
        region: IRect,
    },
}

pub struct ImagePaint {
    image: Rc<Image>,
    sampler: Sampler,
}

/// Integer source pixels touched by `src`, or `None` if it misses the image.
fn source_region(image: &Image, src: &Rect) -> Option<IRect> {
    let r = IRect {
        x0: src.x.floor().max(0.0) as i32,
        y0: src.y.floor().max(0.0) as i32,
        x1: src.right().ceil().min(image.width as f32) as i32,
        y1: src.bottom().ceil().min(image.height as f32) as i32,
    };
    (!src.is_empty() && !r.is_empty()).then_some(r)
}

impl ImagePaint {
    /// Prepares drawing `src` into `dst` under `m` over device pixels `area`.
    /// Returns the paint and the number of source pixels it must read.
    pub fn new(
        image: &Rc<Image>,
        src: &Rect,
        dst: &Rect,
        m: &Affine,
        area: &IRect,
    ) -> Option<(Self, u64)> {
        let region = source_region(image, src)?;
        if m.is_scale_translate() {
            let [sx, _, _, sy, tx, ty] = m.0.map(f64::from);
            let axis = |d: (i32, i32), s: f64, t: f64, dst: (f32, f32), src: (f32, f32), lim| {
                let step = f64::from(src.1) / (f64::from(dst.1) * s);
                let start = f64::from(dst.0) * s + t;
                Axis::new(d, step, f64::from(src.0) - start * step, lim)
            };
            let x = axis(
                (area.x0, area.x1),
                sx,
                tx,
                (dst.x, dst.w),
                (src.x, src.w),
                (i64::from(region.x0), i64::from(region.x1)),
            );
            let y = axis(
                (area.y0, area.y1),
                sy,
                ty,
                (dst.y, dst.h),
                (src.y, src.h),
                (i64::from(region.y0), i64::from(region.y1)),
            );
            let reads = x.weights.len() as u64 * y.weights.len() as u64;
            let paint = Self {
                image: Rc::clone(image),
                sampler: Sampler::Separable {
                    x,
                    y,
                    rows: Vec::new(),
                },
            };
            return Some((paint, reads));
        }
        let to_src = Affine::translate(src.x, src.y)
            .then_inner(&Affine::scale(src.w / dst.w, src.h / dst.h))
            .then_inner(&Affine::translate(-dst.x, -dst.y))
            .then_inner(&m.invert()?);
        let [a, b, c, d, ..] = to_src.0;
        // Source pixels stepped per device pixel along each source axis.
        let factor = |u: f32, v: f32, len: i32| (u.hypot(v) as i32).clamp(1, len) as usize;
        let (kx, ky) = (
            factor(a, c, region.x1 - region.x0),
            factor(b, d, region.y1 - region.y0),
        );
        if (kx, ky) == (1, 1) {
            let paint = Self {
                image: Rc::clone(image),
                sampler: Sampler::Affine {
                    inverse: to_src,
                    region,
                },
            };
            return Some((paint, 0));
        }
        let small = shrink(image, &region, kx, ky);
        let inverse = Affine::scale(1.0 / kx as f32, 1.0 / ky as f32)
            .then_inner(&Affine::translate(-region.x0 as f32, -region.y0 as f32))
            .then_inner(&to_src);
        let paint = Self {
            sampler: Sampler::Affine {
                inverse,
                region: IRect {
                    x0: 0,
                    y0: 0,
                    x1: small.width as i32,
                    y1: small.height as i32,
                },
            },
            image: Rc::new(small),
        };
        Some((paint, region.area() as u64))
    }

    pub fn cost(&self) -> u64 {
        match self.sampler {
            Sampler::Separable { .. } => 4,
            Sampler::Affine { .. } => 12,
        }
    }

    pub fn row(&mut self, x0: i32, y0: i32, out: &mut [u32]) {
        match &mut self.sampler {
            Sampler::Separable { x, y, rows } => {
                let (first, wy) = y.at(y0);
                if let [1.0] = wy
                    && x.weights.len() == x.spans.len()
                {
                    // Neither axis blends: copy source pixels directly.
                    let row = self.image.row(first);
                    for (i, px) in out.iter_mut().enumerate() {
                        *px = row[x.at(x0 + i as i32).0];
                    }
                    return;
                }
                let base = (x0 - x.origin) as usize;
                let mut acc = vec![[0.0f32; 4]; out.len()];
                for (i, w) in wy.iter().enumerate() {
                    let row = resampled(&self.image, x, rows, first + i);
                    for (a, p) in acc.iter_mut().zip(&row[base..]) {
                        add(a, *p, *w);
                    }
                }
                for (px, a) in out.iter_mut().zip(acc) {
                    *px = pack(a);
                }
            }
            Sampler::Affine { inverse, region } => {
                for (i, px) in out.iter_mut().enumerate() {
                    let (u, v) = inverse.apply((x0 + i as i32) as f32 + 0.5, y0 as f32 + 0.5);
                    *px = bilinear(&self.image, region, u - 0.5, v - 0.5);
                }
            }
        }
    }
}

/// Returns source row `y` resampled horizontally, reusing the last two rows.
fn resampled<'a>(
    image: &Image,
    x: &Axis,
    rows: &'a mut Vec<(usize, Vec<[f32; 4]>)>,
    y: usize,
) -> &'a [[f32; 4]] {
    if let Some(i) = rows.iter().position(|r| r.0 == y) {
        return &rows[i].1;
    }
    let mut buf = if rows.len() < 2 {
        Vec::new()
    } else {
        rows.remove(0).1
    };
    let src = image.row(y);
    buf.clear();
    buf.extend(x.spans.iter().map(|&(first, start, n)| {
        let mut acc = [0.0; 4];
        let px = &src[first as usize..(first + n) as usize];
        let ws = &x.weights[start as usize..(start + n) as usize];
        for (p, w) in px.iter().zip(ws) {
            add(&mut acc, unpack(*p), *w);
        }
        acc
    }));
    rows.push((y, buf));
    &rows[rows.len() - 1].1
}

fn bilinear(image: &Image, r: &IRect, u: f32, v: f32) -> u32 {
    let (fu, fv) = (u.floor(), v.floor());
    let col = |i: f32| i.clamp(r.x0 as f32, (r.x1 - 1) as f32) as usize;
    let row = |i: f32| i.clamp(r.y0 as f32, (r.y1 - 1) as f32) as usize;
    let (x0, x1, y0, y1) = (col(fu), col(fu + 1.0), row(fv), row(fv + 1.0));
    let (a, b) = (u - fu, v - fv);
    let mut acc = [0.0; 4];
    for (y, wy) in [(y0, 1.0 - b), (y1, b)] {
        let src = image.row(y);
        add(&mut acc, unpack(src[x0]), (1.0 - a) * wy);
        add(&mut acc, unpack(src[x1]), a * wy);
    }
    pack(acc)
}

/// Averages `kx` by `ky` blocks of `region`.
fn shrink(image: &Image, region: &IRect, kx: usize, ky: usize) -> Image {
    let (w, h) = (region.width().div_ceil(kx), region.height().div_ceil(ky));
    let mut pixels = Vec::with_capacity(w * h);
    let mut sums = vec![[0u32; 5]; w];
    for by in 0..h {
        sums.fill([0; 5]);
        let y0 = region.y0 as usize + by * ky;
        for y in y0..(y0 + ky).min(region.y1 as usize) {
            let row = &image.row(y)[region.x0 as usize..region.x1 as usize];
            for (block, s) in row.chunks(kx).zip(&mut sums) {
                for px in block {
                    for (a, c) in s.iter_mut().zip(px.to_le_bytes()) {
                        *a += u32::from(c);
                    }
                }
                s[4] += block.len() as u32;
            }
        }
        pixels.extend(sums.iter().map(|&[r, g, b, a, n]| {
            u32::from_le_bytes([r, g, b, a].map(|c| ((c + n / 2) / n) as u8))
        }));
    }
    Image {
        width: w,
        height: h,
        pixels,
    }
}

#[cfg(test)]
mod tests {
    use super::{Image, ImagePaint};
    use crate::pixel::IRect;
    use sho_gfx::geom::{Affine, Rect};
    use std::rc::Rc;

    fn gray(w: usize, h: usize, f: impl Fn(usize, usize) -> u8) -> Rc<Image> {
        let px: Vec<u8> = (0..w * h)
            .flat_map(|i| {
                let v = f(i % w, i / w);
                [v, v, v, 255]
            })
            .collect();
        Rc::new(Image::new(w, h, &px).unwrap())
    }

    fn draw(img: &Rc<Image>, src: Rect, dst: Rect, m: &Affine, area: IRect) -> Vec<u8> {
        let (mut p, _) = ImagePaint::new(img, &src, &dst, m, &area).unwrap();
        let mut out = Vec::new();
        for y in area.y0..area.y1 {
            let mut row = vec![0u32; area.width()];
            p.row(area.x0, y, &mut row);
            out.extend(row.iter().map(|px| *px as u8));
        }
        out
    }

    const fn area(w: i32, h: i32) -> IRect {
        IRect {
            x0: 0,
            y0: 0,
            x1: w,
            y1: h,
        }
    }

    #[test]
    fn unscaled_images_copy_exactly_and_downscale_averages() {
        let img = gray(8, 8, |x, y| (x * 16 + y * 16) as u8);
        let full = Rect::new(0.0, 0.0, 8.0, 8.0);
        let same = draw(&img, full, full, &Affine::IDENTITY, area(8, 8));
        assert_eq!(same[9], 32);
        assert!(same.iter().zip(&img.pixels).all(|(a, b)| *a == *b as u8));
        let checker = gray(9, 9, |x, y| if (x + y) % 2 == 0 { 255 } else { 0 });
        let dst = Rect::new(0.0, 0.0, 3.0, 3.0);
        let src = Rect::new(0.0, 0.0, 9.0, 9.0);
        // Each 3x3 block holds five or four white pixels.
        assert_eq!(
            draw(&checker, src, dst, &Affine::IDENTITY, area(3, 3))[..2],
            [142, 113]
        );
    }

    #[test]
    fn upscale_interpolates_and_never_reads_outside_the_source_rect() {
        let img = gray(4, 1, |x, _| [9, 100, 200, 9][x]);
        let src = Rect::new(1.0, 0.0, 2.0, 1.0);
        let dst = Rect::new(0.0, 0.0, 8.0, 1.0);
        assert_eq!(
            draw(&img, src, dst, &Affine::IDENTITY, area(8, 1)),
            [100, 100, 113, 138, 163, 188, 200, 200]
        );
    }

    #[test]
    fn rotated_draws_sample_and_minify() {
        let img = gray(64, 64, |x, _| if x < 32 { 0 } else { 200 });
        // Quarter turn: the left half ends up on top.
        let m = Affine([0.0, 1.0, -1.0, 0.0, 16.0, 0.0]);
        let src = Rect::new(0.0, 0.0, 64.0, 64.0);
        let out = draw(&img, src, Rect::new(0.0, 0.0, 16.0, 16.0), &m, area(16, 16));
        assert_eq!((out[0], out[16 * 15]), (0, 200));
    }

    #[test]
    fn mismatched_or_missing_sources_are_rejected() {
        assert!(Image::new(2, 2, &[0; 15]).is_err());
        assert!(Image::new(0, 0, &[]).is_err());
        assert!(Image::new(usize::MAX, 2, &[]).is_err());
        let img = gray(2, 2, |_, _| 0);
        let r = Rect::new(5.0, 5.0, 1.0, 1.0);
        assert!(ImagePaint::new(&img, &r, &r, &Affine::IDENTITY, &area(1, 1)).is_none());
    }
}
