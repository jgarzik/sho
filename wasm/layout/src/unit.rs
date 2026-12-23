//! Fixed-point layout units.
//!
//! One [`Au`] is 1/64 CSS pixel, the resolution Chromium uses, so geometry is
//! deterministic and comparable with it bit for bit. Arithmetic saturates:
//! hostile sizes clamp instead of wrapping or panicking.

use std::iter::Sum;
use std::ops::{Add, AddAssign, Neg, Sub, SubAssign};

/// Length in 1/64 CSS pixels.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct Au(pub i32);

impl Au {
    pub const ZERO: Self = Self(0);
    /// Practical infinity that still leaves headroom for additions.
    pub const MAX: Self = Self(i32::MAX / 4);

    pub const fn px(v: i32) -> Self {
        Self(v.saturating_mul(64))
    }

    /// Converts CSS pixels, truncating toward zero as Chromium does.
    pub fn from_px(v: f64) -> Self {
        let max = f64::from(Self::MAX.0);
        Self((v * 64.0).clamp(-max, max) as i32)
    }

    /// Converts CSS pixels, rounding up so measured text always fits its box.
    pub fn from_px_ceil(v: f64) -> Self {
        Self::from_px((v * 64.0).ceil() / 64.0)
    }

    pub fn to_px(self) -> f64 {
        f64::from(self.0) / 64.0
    }

    pub fn to_f32(self) -> f32 {
        self.to_px() as f32
    }

    /// Nearest whole pixel, as CSSOM integer properties report.
    pub const fn round(self) -> i32 {
        (self.0.saturating_add(32)) >> 6
    }

    pub const fn floor(self) -> Self {
        Self(self.0 & !63)
    }

    pub fn clamp0(self) -> Self {
        self.max(Self::ZERO)
    }

    pub fn half(self) -> Self {
        Self(self.0 / 2)
    }

    /// `self * num / den` without intermediate overflow.
    pub fn ratio(self, num: f64, den: f64) -> Self {
        if den == 0.0 {
            return Self::ZERO;
        }
        Self::from_px(self.to_px() * num / den)
    }
}

impl Add for Au {
    type Output = Self;
    fn add(self, o: Self) -> Self {
        Self(self.0.saturating_add(o.0))
    }
}

impl Sub for Au {
    type Output = Self;
    fn sub(self, o: Self) -> Self {
        Self(self.0.saturating_sub(o.0))
    }
}

impl Neg for Au {
    type Output = Self;
    fn neg(self) -> Self {
        Self(self.0.saturating_neg())
    }
}

impl AddAssign for Au {
    fn add_assign(&mut self, o: Self) {
        *self = *self + o;
    }
}

impl SubAssign for Au {
    fn sub_assign(&mut self, o: Self) {
        *self = *self - o;
    }
}

impl Sum for Au {
    fn sum<I: Iterator<Item = Self>>(iter: I) -> Self {
        iter.fold(Self::ZERO, Add::add)
    }
}

/// Per-side lengths.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Sides {
    pub top: Au,
    pub right: Au,
    pub bottom: Au,
    pub left: Au,
}

impl Sides {
    pub const ZERO: Self = Self::all(Au::ZERO);

    pub const fn all(v: Au) -> Self {
        Self {
            top: v,
            right: v,
            bottom: v,
            left: v,
        }
    }

    pub const fn from_array([top, right, bottom, left]: [Au; 4]) -> Self {
        Self {
            top,
            right,
            bottom,
            left,
        }
    }

    /// Left plus right.
    pub fn h(&self) -> Au {
        self.left + self.right
    }

    /// Top plus bottom.
    pub fn v(&self) -> Au {
        self.top + self.bottom
    }

    pub fn px(&self) -> [f32; 4] {
        [self.top, self.right, self.bottom, self.left].map(Au::to_f32)
    }
}

impl Add for Sides {
    type Output = Self;
    fn add(self, o: Self) -> Self {
        Self {
            top: self.top + o.top,
            right: self.right + o.right,
            bottom: self.bottom + o.bottom,
            left: self.left + o.left,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::Au;

    #[test]
    fn conversions_truncate_and_saturate() {
        assert_eq!(Au::from_px(1.999), Au(127));
        assert_eq!(Au::from_px(-1.999), Au(-127));
        assert_eq!(Au::from_px_ceil(1.001), Au(65));
        assert_eq!(Au::from_px(f64::NAN), Au::ZERO);
        assert_eq!(Au::from_px(1e300), Au::MAX);
        assert_eq!(Au(i32::MAX) + Au(1), Au(i32::MAX));
        assert_eq!((Au::px(3).half().round(), Au(-33).round()), (2, -1));
        assert_eq!(Au::px(10).ratio(1.0, 0.0), Au::ZERO);
    }
}
