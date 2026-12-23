//! RGBA8 canvas allocation and animation compositing shared by all codecs.

use crate::ImageError;

/// Allocates `len` copies of `fill`, reporting exhaustion instead of aborting.
pub fn alloc<T: Clone>(len: usize, fill: T) -> Result<Vec<T>, ImageError> {
    let mut v = Vec::new();
    v.try_reserve_exact(len).map_err(|_| ImageError::Limit)?;
    v.resize(len, fill);
    Ok(v)
}

/// Allocates a transparent RGBA8 buffer.
pub fn rgba(w: usize, h: usize) -> Result<Vec<u8>, ImageError> {
    let len = w.checked_mul(h).and_then(|n| n.checked_mul(4));
    alloc(len.ok_or(ImageError::Limit)?, 0)
}

/// Sub-rectangle of a canvas in pixels.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Region {
    pub x: usize,
    pub y: usize,
    pub w: usize,
    pub h: usize,
}

impl Region {
    pub fn contains(&self, x: usize, y: usize) -> bool {
        (self.x..self.x + self.w).contains(&x) && (self.y..self.y + self.h).contains(&y)
    }

    pub fn fits(&self, w: usize, h: usize) -> bool {
        self.w <= w && self.h <= h && self.x <= w - self.w && self.y <= h - self.h
    }
}

/// What happens to a frame's region before the next frame draws.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Dispose {
    #[default]
    Keep,
    Clear,
    Restore,
}

/// Persistent animation canvas applying disposal between frames.
#[derive(Default)]
pub struct Canvas {
    pub w: usize,
    pub h: usize,
    pub px: Vec<u8>,
    pending: (Region, Dispose),
    saved: Vec<u8>,
}

impl Canvas {
    pub fn new(w: usize, h: usize) -> Self {
        Self {
            w,
            h,
            ..Self::default()
        }
    }

    /// Applies the previous frame's disposal and records this frame's.
    /// `region` must fit the canvas.
    pub fn begin(&mut self, region: Region, dispose: Dispose) -> Result<(), ImageError> {
        if self.px.is_empty() {
            self.px = rgba(self.w, self.h)?;
        }
        let (old, how) = self.pending;
        match how {
            Dispose::Keep => {}
            Dispose::Clear => {
                for y in old.y..old.y + old.h {
                    let at = (y * self.w + old.x) * 4;
                    self.px[at..at + old.w * 4].fill(0);
                }
            }
            Dispose::Restore => self.px.copy_from_slice(&self.saved),
        }
        if dispose == Dispose::Restore {
            self.saved.resize(self.px.len(), 0);
            self.saved.copy_from_slice(&self.px);
        }
        self.pending = (region, dispose);
        Ok(())
    }

    /// Row `y` of `region` as RGBA bytes.
    pub fn row(&mut self, region: &Region, y: usize) -> &mut [u8] {
        let at = ((region.y + y) * self.w + region.x) * 4;
        &mut self.px[at..at + region.w * 4]
    }

    /// Copies the canvas into `out`.
    pub fn emit(&self, out: &mut Vec<u8>) -> Result<(), ImageError> {
        out.try_reserve_exact(self.px.len())
            .map_err(|_| ImageError::Limit)?;
        out.extend_from_slice(&self.px);
        Ok(())
    }
}

/// Source-over for straight-alpha pixels, matching libwebp's integer math.
pub fn blend(dst: &mut [u8; 4], src: [u8; 4]) {
    let sa = u32::from(src[3]);
    if sa == 0 {
        return;
    }
    if sa == 255 {
        *dst = src;
        return;
    }
    let da = (u32::from(dst[3]) * (256 - sa)) >> 8;
    let a = sa + da;
    let scale = (1 << 24) / a;
    for i in 0..3 {
        let sum = u32::from(src[i]) * sa + u32::from(dst[i]) * da;
        dst[i] = ((u64::from(sum) * u64::from(scale)) >> 24) as u8;
    }
    dst[3] = a as u8;
}
