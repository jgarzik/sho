//! Gaussian-blurred rounded rectangles.
//!
//! Coverage at a point is integrated directly instead of blurring a bitmap:
//! exactly across x and across the straight middle, and by thin horizontal
//! slices through the corner bands. Every pixel is therefore independent of
//! its neighbours and of tiling.

use sho_gfx::display::Radii;
use sho_gfx::geom::{Affine, Rect};

/// Gaussian support, in standard deviations.
const REACH: f32 = 3.5;
const TABLE: usize = 512;
/// Upper bound on slices per corner band.
const MAX_SLICES: f32 = 2048.0;

/// Horizontal slab `y0..y1` whose blurred source spans `x0..x1`.
#[derive(Clone, Copy)]
struct Slice {
    y0: f32,
    y1: f32,
    x0: f32,
    x1: f32,
}

pub struct Shadow {
    inverse: Affine,
    /// Reciprocal of the standard deviation.
    k: f32,
    slices: Vec<Slice>,
    inset: bool,
    /// Normal CDF sampled over `-REACH..=REACH`.
    cdf: Vec<f32>,
    /// Slices near the current row with their vertical weights.
    active: Vec<(f32, f32, f32)>,
    /// Most slices that can be active at once.
    max_active: u64,
}

/// Abramowitz and Stegun 7.1.26, absolute error below 1.5e-7.
fn normal_cdf(z: f32) -> f32 {
    let x = f64::from(z.abs()) / std::f64::consts::SQRT_2;
    let t = 1.0 / (1.0 + 0.327_591_1 * x);
    let poly = t
        * (0.254_829_592
            + t * (-0.284_496_736
                + t * (1.421_413_741 + t * (-1.453_152_027 + t * 1.061_405_429))));
    let tail = 0.5 * poly * (-x * x).exp();
    (if z < 0.0 { tail } else { 1.0 - tail }) as f32
}

/// Horizontal inset of an elliptical corner at distance `d` from its edge.
fn corner_inset(rx: f32, ry: f32, d: f32) -> f32 {
    if d >= ry {
        return 0.0;
    }
    let v = 1.0 - d / ry;
    rx * (1.0 - (1.0 - v * v).max(0.0).sqrt())
}

/// Distance beyond which a blur of CSS radius `blur` contributes nothing.
pub fn reach(blur: f32) -> f32 {
    blur * 0.5 * REACH
}

impl Shadow {
    /// `radii` must be fitted to `rect`; `inverse` maps device space back to
    /// shadow space. The CSS blur radius is twice the standard deviation.
    pub fn new(rect: &Rect, radii: &Radii, blur: f32, inset: bool, inverse: Affine) -> Self {
        let sigma = blur * 0.5;
        let (x0, y0, x1, y1) = (rect.x, rect.y, rect.right(), rect.bottom());
        let top = radii[1].max(radii[3]);
        let bottom = radii[5].max(radii[7]).min(rect.h - top);
        let mut slices = Vec::new();
        let thickness = (sigma * 0.25).clamp(0.125, 8.0);
        let band = |from: f32, size: f32, slices: &mut Vec<Slice>| {
            if size <= 0.0 {
                return;
            }
            let n = (size / thickness).ceil().clamp(1.0, MAX_SLICES);
            for i in 0..n as u32 {
                let a = from + size * (i as f32 / n);
                let b = from + size * ((i + 1) as f32 / n);
                let mid = (a + b) * 0.5;
                let (t, u) = (mid - y0, y1 - mid);
                let left =
                    corner_inset(radii[0], radii[1], t).max(corner_inset(radii[6], radii[7], u));
                let right =
                    corner_inset(radii[2], radii[3], t).max(corner_inset(radii[4], radii[5], u));
                slices.push(Slice {
                    y0: a,
                    y1: b,
                    x0: x0 + left,
                    x1: x1 - right,
                });
            }
        };
        if !rect.is_empty() {
            band(y0, top, &mut slices);
            slices.push(Slice {
                y0: y0 + top,
                y1: y1 - bottom,
                x0,
                x1,
            });
            band(y1 - bottom, bottom, &mut slices);
        }
        let max_active =
            (slices.len() as u64).min(((2.0 * REACH * sigma / thickness) as u64).saturating_add(3));
        Self {
            inverse,
            k: 1.0 / sigma,
            slices,
            inset,
            cdf: (0..=TABLE)
                .map(|i| {
                    let z = (i as f32 / TABLE as f32 * 2.0 - 1.0) * REACH;
                    // Rescale so the truncated tails still reach 0 and 1.
                    let lost = normal_cdf(-REACH);
                    (normal_cdf(z) - lost) / (1.0 - 2.0 * lost)
                })
                .collect(),
            active: Vec::new(),
            max_active,
        }
    }

    pub fn cost(&self) -> u64 {
        4 + 2 * self.max_active
    }

    fn cdf(&self, z: f32) -> f32 {
        let p = (z / REACH + 1.0) * (TABLE / 2) as f32;
        if p <= 0.0 {
            return 0.0;
        }
        if p >= TABLE as f32 {
            return 1.0;
        }
        let i = p as usize;
        self.cdf[i] + (self.cdf[i + 1] - self.cdf[i]) * (p - i as f32)
    }

    /// Collects slices whose blurred weight at height `y` is nonzero, and
    /// returns the columns between which the blur is horizontally constant.
    fn prepare(&mut self, y: f32) -> (f32, f32) {
        let reach = REACH / self.k;
        let from = self.slices.partition_point(|s| s.y1 <= y - reach);
        let mut active = std::mem::take(&mut self.active);
        active.clear();
        let (mut lo, mut hi) = (f32::MIN, f32::MAX);
        for s in &self.slices[from..] {
            if s.y0 >= y + reach {
                break;
            }
            let w = self.cdf((s.y1 - y) * self.k) - self.cdf((s.y0 - y) * self.k);
            if w > 0.0 {
                active.push((s.x0, s.x1, w));
                lo = lo.max(s.x0 + reach);
                hi = hi.min(s.x1 - reach);
            }
        }
        self.active = active;
        (lo, hi)
    }

    fn at(&self, x: f32) -> u32 {
        let mut sum = 0.0;
        for (x0, x1, w) in &self.active {
            sum += w * (self.cdf((x1 - x) * self.k) - self.cdf((x0 - x) * self.k));
        }
        let a = (sum * 255.0 + 0.5) as u8;
        u32::from(if self.inset { 255 - a } else { a })
    }

    /// Writes 8-bit coverage (in the low byte) for row `y` from column `x`.
    pub fn row(&mut self, x: i32, y: i32, out: &mut [u32]) {
        let m = self.inverse;
        let center = |i: usize| ((x + i as i32) as f32 + 0.5, y as f32 + 0.5);
        if !m.is_scale_translate() {
            for (i, px) in out.iter_mut().enumerate() {
                let c = center(i);
                let (lx, ly) = m.apply(c.0, c.1);
                self.prepare(ly);
                *px = self.at(lx);
            }
            return;
        }
        let (lo, hi) = self.prepare(m.apply(0.0, y as f32 + 0.5).1);
        let mut flat = None;
        for (i, px) in out.iter_mut().enumerate() {
            let c = center(i);
            let lx = m.apply(c.0, c.1).0;
            *px = if lx > lo && lx < hi {
                *flat.get_or_insert_with(|| self.at((lo + hi) * 0.5))
            } else {
                self.at(lx)
            };
        }
    }
}

#[cfg(test)]
mod tests {
    use super::{Shadow, normal_cdf};
    use sho_gfx::geom::{Affine, Rect};

    #[test]
    fn cdf_matches_known_values() {
        for (z, want) in [(0.0, 0.5), (1.0, 0.841_344_7), (-2.0, 0.022_750_13)] {
            assert!((normal_cdf(z) - want).abs() < 1e-6);
        }
    }

    /// Reference: brute-force 2D integration over a finely sampled shape.
    #[test]
    fn rounded_blur_matches_numeric_convolution() {
        let rect = Rect::new(20.0, 20.0, 60.0, 40.0);
        let (radius, sigma) = (12.0f32, 5.0f32);
        let mut s = Shadow::new(&rect, &[radius; 8], sigma * 2.0, false, Affine::IDENTITY);
        let inside = |x: f32, y: f32| {
            let dx = (rect.x + radius - x)
                .max(x - rect.right() + radius)
                .max(0.0);
            let dy = (rect.y + radius - y)
                .max(y - rect.bottom() + radius)
                .max(0.0);
            x > rect.x
                && x < rect.right()
                && y > rect.y
                && y < rect.bottom()
                && dx * dx + dy * dy <= radius * radius
        };
        for (px, py) in [(20, 20), (24, 25), (50, 20), (50, 40), (12, 40), (79, 59)] {
            let mut out = [0u32];
            s.row(px, py, &mut out);
            let (cx, cy) = (px as f32 + 0.5, py as f32 + 0.5);
            let (mut sum, mut total) = (0.0f64, 0.0f64);
            let step = 0.25f32;
            let n = (4.0 * sigma / step) as i32;
            for j in -n..n {
                for i in -n..n {
                    let (dx, dy) = ((i as f32 + 0.5) * step, (j as f32 + 0.5) * step);
                    let g = f64::from((-(dx * dx + dy * dy) / (2.0 * sigma * sigma)).exp());
                    total += g;
                    if inside(cx + dx, cy + dy) {
                        sum += g;
                    }
                }
            }
            let want = sum / total * 255.0;
            assert!(
                (f64::from(out[0]) - want).abs() < 1.5,
                "({px},{py}): {} vs {want}",
                out[0]
            );
        }
    }

    #[test]
    fn flat_interior_shortcut_equals_direct_evaluation() {
        let rect = Rect::new(0.0, 0.0, 200.0, 50.0);
        let mut s = Shadow::new(&rect, &[8.0; 8], 10.0, false, Affine::IDENTITY);
        let mut whole = [0u32; 260];
        for y in -20..70 {
            s.row(-30, y, &mut whole);
            for (i, want) in whole.iter().enumerate() {
                let mut one = [0u32];
                s.row(i as i32 - 30, y, &mut one);
                assert_eq!(one[0], *want, "({i},{y})");
            }
        }
    }
}
