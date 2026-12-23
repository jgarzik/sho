//! Integer pixel rectangles and premultiplied 8-bit compositing.

use sho_gfx::color::Color;
use sho_guest::dom_client::{DomError, PeerResult};

/// Premultiplied pixel as stored in a layer. Byte-aligned so a finished layer
/// becomes the output buffer without copying.
pub type Pixel = [u8; 4];

/// Allocates `n` copies of `value`, reporting exhaustion instead of aborting.
pub fn filled<T: Copy>(n: usize, value: T) -> PeerResult<Vec<T>> {
    let mut v = Vec::new();
    v.try_reserve_exact(n).map_err(|_| DomError::Limit)?;
    v.resize(n, value);
    Ok(v)
}

/// Half-open device pixel rectangle.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct IRect {
    pub x0: i32,
    pub y0: i32,
    pub x1: i32,
    pub y1: i32,
}

impl IRect {
    pub const fn is_empty(&self) -> bool {
        self.x0 >= self.x1 || self.y0 >= self.y1
    }

    pub fn intersect(&self, o: &Self) -> Self {
        Self {
            x0: self.x0.max(o.x0),
            y0: self.y0.max(o.y0),
            x1: self.x1.min(o.x1),
            y1: self.y1.min(o.y1),
        }
    }

    pub const fn width(&self) -> usize {
        if self.is_empty() {
            0
        } else {
            (self.x1 - self.x0) as usize
        }
    }

    pub const fn height(&self) -> usize {
        if self.is_empty() {
            0
        } else {
            (self.y1 - self.y0) as usize
        }
    }

    pub const fn area(&self) -> usize {
        self.width() * self.height()
    }

    /// Index range of pixels `x0..x1` of row `y` in a buffer covering `self`.
    pub const fn row(&self, y: i32, x0: i32, x1: i32) -> std::ops::Range<usize> {
        let start = (y - self.y0) as usize * self.width();
        start + (x0 - self.x0) as usize..start + (x1 - self.x0) as usize
    }
}

/// 8-bit coverage over a pixel rectangle.
#[derive(Debug, Default)]
pub struct Mask {
    pub rect: IRect,
    pub data: Vec<u8>,
}

impl Mask {
    /// Multiplies by `outer`, which must cover this mask's rectangle.
    pub fn intersect(&mut self, outer: &Self) {
        let r = self.rect;
        for y in r.y0..r.y1 {
            let row = &mut self.data[r.row(y, r.x0, r.x1)];
            let outer = &outer.data[outer.rect.row(y, r.x0, r.x1)];
            for (c, o) in row.iter_mut().zip(outer) {
                *c = mul8(*c, *o);
            }
        }
    }
}

/// Rounded `a * b / 255`.
pub const fn mul8(a: u8, b: u8) -> u8 {
    let v = a as u32 * b as u32 + 128;
    ((v + (v >> 8)) >> 8) as u8
}

/// Multiplies all four channels of a packed pixel by `a / 255`.
#[inline]
pub const fn scale(px: u32, a: u8) -> u32 {
    const LANES: u64 = 0x00FF_00FF_00FF_00FF;
    const HALF: u64 = 0x0080_0080_0080_0080;
    // Spread bytes 0,2 and 1,3 into four 16-bit lanes.
    let wide = (px & 0x00FF_00FF) as u64 | ((px >> 8 & 0x00FF_00FF) as u64) << 32;
    let v = wide * a as u64 + HALF;
    let v = ((v + ((v >> 8) & LANES)) >> 8) & LANES;
    v as u32 | ((v >> 32) as u32) << 8
}

/// Source-over for premultiplied pixels.
#[inline]
pub const fn over(src: u32, dst: u32) -> u32 {
    // Channels never exceed alpha, so the sum cannot carry between bytes.
    src.wrapping_add(scale(dst, 255 - (src >> 24) as u8))
}

/// Composites `src` onto a stored pixel.
#[inline]
pub const fn paint_over(dst: &mut Pixel, src: u32) {
    *dst = over(src, u32::from_le_bytes(*dst)).to_le_bytes();
}

pub fn premultiply(c: Color) -> u32 {
    let a = c.alpha();
    scale(c.0 | 0xFF00_0000, a)
}

/// Converts a premultiplied pixel back to straight alpha.
pub fn unpremultiply([r, g, b, a]: Pixel) -> Pixel {
    if a == 0 {
        return [0; 4];
    }
    let f = |c: u8| ((u32::from(c) * 255 + u32::from(a) / 2) / u32::from(a)).min(255) as u8;
    [f(r), f(g), f(b), a]
}

#[cfg(test)]
mod tests {
    use super::{mul8, over, premultiply, scale, unpremultiply};
    use sho_gfx::color::Color;

    #[test]
    fn packed_scaling_matches_scalar_rounding_for_all_inputs() {
        for a in 0..=255u8 {
            for c in 0..=255u8 {
                let want = ((f64::from(a) * f64::from(c)) / 255.0).round() as u8;
                assert_eq!(mul8(c, a), want);
                let px = u32::from_le_bytes([c, 255 - c, c / 2, 255]);
                let got = scale(px, a).to_le_bytes();
                assert_eq!(got, [mul8(c, a), mul8(255 - c, a), mul8(c / 2, a), a]);
            }
        }
    }

    #[test]
    fn compositing_is_bounded_and_opaque_is_lossless() {
        for a in 0..=255u8 {
            let s = premultiply(Color::rgba(255, 255, 255, a));
            assert_eq!(over(s, 0xFFFF_FFFF), 0xFFFF_FFFF, "white over white");
            assert_eq!(over(s, 0xFF00_0000) >> 24, 255);
        }
        assert_eq!(unpremultiply([1, 2, 3, 255]), [1, 2, 3, 255]);
        assert_eq!(unpremultiply([0; 4]), [0; 4]);
        assert_eq!(
            unpremultiply(premultiply(Color::rgba(255, 0, 255, 7)).to_le_bytes()),
            [255, 0, 255, 7]
        );
    }
}
