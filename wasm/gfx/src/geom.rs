//! Rectangles and 2D affine transforms in CSS pixels.

/// Axis-aligned rectangle.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Rect {
    pub x: f32,
    pub y: f32,
    pub w: f32,
    pub h: f32,
}

impl Rect {
    pub const fn new(x: f32, y: f32, w: f32, h: f32) -> Self {
        Self { x, y, w, h }
    }

    pub fn right(&self) -> f32 {
        self.x + self.w
    }

    pub fn bottom(&self) -> f32 {
        self.y + self.h
    }

    /// True when the rectangle covers no area (or is not a number).
    pub fn is_empty(&self) -> bool {
        !(self.w > 0.0 && self.h > 0.0)
    }

    /// Overlap of both rectangles, empty when disjoint.
    pub fn intersect(&self, o: &Self) -> Self {
        let (x, y) = (self.x.max(o.x), self.y.max(o.y));
        Self::new(
            x,
            y,
            (self.right().min(o.right()) - x).max(0.0),
            (self.bottom().min(o.bottom()) - y).max(0.0),
        )
    }

    /// Smallest rectangle containing both.
    pub fn union(&self, o: &Self) -> Self {
        let (x, y) = (self.x.min(o.x), self.y.min(o.y));
        Self::new(
            x,
            y,
            self.right().max(o.right()) - x,
            self.bottom().max(o.bottom()) - y,
        )
    }

    /// Moves each edge inward by `[top, right, bottom, left]`, never inverting.
    pub fn inset(&self, [t, r, b, l]: [f32; 4]) -> Self {
        Self::new(
            self.x + l,
            self.y + t,
            (self.w - l - r).max(0.0),
            (self.h - t - b).max(0.0),
        )
    }
}

/// CSS `matrix(a, b, c, d, e, f)`: `x' = ax + cy + e`, `y' = bx + dy + f`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Affine(pub [f32; 6]);

impl Default for Affine {
    fn default() -> Self {
        Self::IDENTITY
    }
}

impl Affine {
    pub const IDENTITY: Self = Self([1.0, 0.0, 0.0, 1.0, 0.0, 0.0]);

    pub const fn translate(x: f32, y: f32) -> Self {
        Self([1.0, 0.0, 0.0, 1.0, x, y])
    }

    pub const fn scale(x: f32, y: f32) -> Self {
        Self([x, 0.0, 0.0, y, 0.0, 0.0])
    }

    /// Composition applying `inner` first, then `self`.
    pub fn then_inner(&self, inner: &Self) -> Self {
        let ([a, b, c, d, e, f], [g, h, i, j, k, l]) = (self.0, inner.0);
        Self([
            a * g + c * h,
            b * g + d * h,
            a * i + c * j,
            b * i + d * j,
            a * k + c * l + e,
            b * k + d * l + f,
        ])
    }

    pub fn apply(&self, x: f32, y: f32) -> (f32, f32) {
        let [a, b, c, d, e, f] = self.0;
        (a * x + c * y + e, b * x + d * y + f)
    }

    /// Inverse, or `None` for a singular or non-finite matrix.
    pub fn invert(&self) -> Option<Self> {
        let [a, b, c, d, e, f] = self.0;
        let k = 1.0 / (a * d - b * c);
        let m = [
            d * k,
            -b * k,
            -c * k,
            a * k,
            (c * f - d * e) * k,
            (b * e - a * f) * k,
        ];
        m.iter().all(|v| v.is_finite()).then_some(Self(m))
    }

    /// True when axis-aligned rectangles stay axis-aligned and unflipped.
    pub fn is_scale_translate(&self) -> bool {
        self.0[1] == 0.0 && self.0[2] == 0.0 && self.0[0] > 0.0 && self.0[3] > 0.0
    }

    /// Axis-aligned bounds of the transformed rectangle.
    pub fn bounds(&self, r: &Rect) -> Rect {
        let pts = [
            self.apply(r.x, r.y),
            self.apply(r.right(), r.y),
            self.apply(r.x, r.bottom()),
            self.apply(r.right(), r.bottom()),
        ];
        let fold = |f: fn(f32, f32) -> f32, k: fn(&(f32, f32)) -> f32| {
            pts.iter().map(k).reduce(f).unwrap_or(0.0)
        };
        let (x0, y0) = (fold(f32::min, |p| p.0), fold(f32::min, |p| p.1));
        let (x1, y1) = (fold(f32::max, |p| p.0), fold(f32::max, |p| p.1));
        Rect::new(x0, y0, x1 - x0, y1 - y0)
    }
}

#[cfg(test)]
mod tests {
    use super::{Affine, Rect};

    #[test]
    fn affine_composes_inverts_and_bounds() {
        let m = Affine::translate(10.0, 5.0).then_inner(&Affine([0.0, 1.0, -1.0, 0.0, 0.0, 0.0]));
        assert_eq!(m.apply(2.0, 0.0), (10.0, 7.0));
        assert_eq!(m.invert().unwrap().apply(10.0, 7.0), (2.0, 0.0));
        assert_eq!(
            m.bounds(&Rect::new(0.0, 0.0, 4.0, 2.0)),
            Rect::new(8.0, 5.0, 2.0, 4.0)
        );
        assert!(Affine::scale(0.0, 1.0).invert().is_none());
    }

    #[test]
    fn rect_intersection_and_inset_never_invert() {
        let a = Rect::new(0.0, 0.0, 10.0, 10.0);
        assert!(a.intersect(&Rect::new(20.0, 0.0, 5.0, 5.0)).is_empty());
        assert_eq!(a.inset([6.0, 0.0, 6.0, 0.0]).h, 0.0);
        assert!(Rect::new(0.0, 0.0, f32::NAN, 1.0).is_empty());
    }
}
