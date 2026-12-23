//! Pixel sources: each paint is a pure function of absolute device position.

use sho_gfx::color::Color;
use sho_gfx::geom::Affine;

use crate::border::Sides;
use crate::image::ImagePaint;
use crate::pixel::{Mask, Pixel, mul8, paint_over, premultiply, scale};
use crate::shadow::Shadow;

/// Color source for a covered region.
pub enum Paint {
    /// Premultiplied constant.
    Solid(u32),
    Gradient(Gradient),
    /// Premultiplied color modulated by blurred coverage.
    Shadow(u32, Box<Shadow>),
    Image(Box<ImagePaint>),
    /// Border side colors selected by mitred region.
    Sides(Box<Sides>),
}

impl Paint {
    /// Relative cost of shading one pixel, for the work budget.
    pub fn cost(&self) -> u64 {
        match self {
            Self::Solid(_) => 1,
            Self::Gradient(_) => 4,
            Self::Shadow(_, s) => s.cost(),
            Self::Image(i) => i.cost(),
            Self::Sides(_) => 8,
        }
    }

    /// Writes premultiplied pixels for row `y` starting at column `x`.
    fn shade(&mut self, x: i32, y: i32, out: &mut [u32]) {
        match self {
            Self::Solid(c) => out.fill(*c),
            Self::Gradient(g) => g.row(x, y, out),
            Self::Shadow(color, s) => {
                s.row(x, y, out);
                for px in out {
                    *px = scale(*color, *px as u8);
                }
            }
            Self::Image(i) => i.row(x, y, out),
            Self::Sides(s) => s.row(x, y, out),
        }
    }

    /// Composites one row through `cov` and the optional clip mask.
    /// `scratch` must be at least as long as `dst`.
    pub fn blend(
        &mut self,
        (x, y): (i32, i32),
        cov: &mut [u8],
        clip: Option<&Mask>,
        dst: &mut [Pixel],
        scratch: &mut [u32],
    ) {
        if let Some(m) = clip {
            let row = &m.data[m.rect.row(y, x, x + cov.len() as i32)];
            for (c, m) in cov.iter_mut().zip(row) {
                *c = mul8(*c, *m);
            }
        }
        if let Self::Solid(color) = *self {
            blend_solid(color, cov, dst);
            return;
        }
        let src = &mut scratch[..dst.len()];
        self.shade(x, y, src);
        for ((d, s), c) in dst.iter_mut().zip(src).zip(cov) {
            match c {
                0 => {}
                255 => paint_over(d, *s),
                _ => paint_over(d, scale(*s, *c)),
            }
        }
    }
}

pub fn blend_solid(color: u32, cov: &[u8], dst: &mut [Pixel]) {
    let opaque = color >> 24 == 255;
    for (d, c) in dst.iter_mut().zip(cov) {
        match c {
            0 => {}
            255 if opaque => *d = color.to_le_bytes(),
            255 => paint_over(d, color),
            _ => paint_over(d, scale(color, *c)),
        }
    }
}

/// Linear gradient interpolated in premultiplied sRGB.
pub struct Gradient {
    /// `t = a x + b y + c` at device position `(x, y)`.
    coef: [f32; 3],
    stops: Vec<(f32, [f32; 4])>,
}

impl Gradient {
    /// `inverse` maps device space back to the gradient's space.
    pub fn new(p0: (f32, f32), p1: (f32, f32), stops: &[(f32, Color)], inverse: &Affine) -> Self {
        let mut last = f32::MIN;
        let stops = stops
            .iter()
            .map(|(at, color)| {
                last = last.max(*at);
                let a = f32::from(color.alpha()) / 255.0;
                let [r, g, b, _] = color.channels().map(f32::from);
                (last, [r * a, g * a, b * a, a * 255.0])
            })
            .collect();
        let d = (p1.0 - p0.0, p1.1 - p0.1);
        let len2 = d.0 * d.0 + d.1 * d.1;
        let [a, b, c, dd, e, f] = inverse.0;
        let coef = [
            (a * d.0 + b * d.1) / len2,
            (c * d.0 + dd * d.1) / len2,
            ((e - p0.0) * d.0 + (f - p0.1) * d.1) / len2,
        ];
        // A zero-length gradient line paints the last color everywhere.
        let coef = if coef.iter().all(|v| v.is_finite()) {
            coef
        } else {
            [0.0, 0.0, f32::MAX]
        };
        Self { coef, stops }
    }

    fn at(&self, t: f32) -> u32 {
        let i = self.stops.partition_point(|s| s.0 <= t);
        let (Some(b), Some(a)) = (self.stops.get(i), i.checked_sub(1).map(|j| self.stops[j]))
        else {
            let edge = if i == 0 { 0 } else { self.stops.len() - 1 };
            return pack(self.stops[edge].1);
        };
        let f = (t - a.0) / (b.0 - a.0);
        pack(std::array::from_fn(|k| a.1[k] + (b.1[k] - a.1[k]) * f))
    }

    fn row(&self, x: i32, y: i32, out: &mut [u32]) {
        let [a, b, c] = self.coef;
        let base = b * (y as f32 + 0.5) + c;
        if a == 0.0 {
            out.fill(self.at(base));
            return;
        }
        for (i, px) in out.iter_mut().enumerate() {
            *px = self.at(a * ((x + i as i32) as f32 + 0.5) + base);
        }
    }
}

/// Rounds premultiplied float channels, keeping color at or below alpha.
pub fn pack(c: [f32; 4]) -> u32 {
    let a = (c[3] + 0.5) as u8;
    let f = |v: f32| ((v + 0.5) as u8).min(a);
    u32::from_le_bytes([f(c[0]), f(c[1]), f(c[2]), a])
}

/// Solid paint for a straight-alpha color.
pub fn solid(c: Color) -> Paint {
    Paint::Solid(premultiply(c))
}

#[cfg(test)]
mod tests {
    use super::Gradient;
    use sho_gfx::color::Color;
    use sho_gfx::geom::Affine;

    fn row(stops: &[(f32, Color)], p1: f32) -> [u32; 4] {
        let g = Gradient::new((0.0, 0.0), (p1, 0.0), stops, &Affine::IDENTITY);
        let mut out = [0; 4];
        g.row(0, 0, &mut out);
        out
    }

    #[test]
    fn gradients_interpolate_premultiplied() {
        let stops = [
            (0.0, Color::rgba(255, 0, 0, 0)),
            (1.0, Color::rgba(0, 0, 255, 255)),
        ];
        // Transparent red contributes no red anywhere.
        assert!(row(&stops, 4.0).iter().all(|px| px & 0xFF == 0));
        assert_eq!(row(&stops, 4.0)[0], u32::from_le_bytes([0, 0, 32, 32]));
    }

    #[test]
    fn degenerate_and_unordered_stops_are_defined() {
        let (r, b) = (Color::rgba(255, 0, 0, 255), Color::rgba(0, 0, 255, 255));
        assert_eq!(row(&[(0.0, r), (1.0, b)], 0.0), [b.0; 4]);
        // A stop placed before its predecessor is moved up to it.
        assert_eq!(row(&[(0.5, r), (0.2, b)], 4.0), [r.0, r.0, b.0, b.0]);
    }
}
