//! Sandboxed software rasterizer for [`sho_gfx::display`] lists.
//!
//! Rendering is a pure function of the display list, the images and fonts it
//! names, a scale, and a device-pixel tile. Coverage is computed in absolute
//! fixed-point coordinates and every paint is evaluated per pixel, so a page
//! can be split into tiles rendered by independent instances and the results
//! are byte-identical to one large render.
//!
//! On `wasm32-unknown-unknown` the crate exports the `raster_*` scalar ABI and
//! imports glyph outlines from the peer `"font"` module. Native callers use
//! [`Raster`] with any [`OutlineSource`].

#[cfg(target_arch = "wasm32")]
mod abi;
mod border;
mod canvas;
pub mod deflate;
#[cfg(target_arch = "wasm32")]
mod font_bridge;
mod glyph;
mod image;
mod paint;
mod path;
mod pixel;
pub mod png;
mod shadow;

use std::rc::Rc;

use sho_gfx::arena::Arena;
use sho_gfx::color::Color;
use sho_guest::dom_client::{DomError, PeerResult};

pub use canvas::MAX_WORK;
pub use glyph::OutlineSource;
pub use sho_gfx;

use canvas::{Canvas, Resources};
use glyph::GlyphCache;
use image::Image;
use pixel::{IRect, unpremultiply};

/// Most pixels in one rendered tile.
pub const MAX_PIXELS: usize = 1 << 25;
/// Most live images.
pub const MAX_IMAGES: usize = 4096;
/// Most bytes held by live images.
pub const MAX_IMAGE_BYTES: usize = 256 << 20;
/// Largest device scale factor.
pub const MAX_SCALE: f32 = 64.0;

/// Region of the scaled page to render, in device pixels.
#[derive(Clone, Copy, Debug)]
pub struct Tile {
    pub x: i32,
    pub y: i32,
    pub width: i32,
    pub height: i32,
    /// Device pixels per CSS pixel.
    pub scale: f32,
    /// Color beneath everything else.
    pub background: Color,
}

/// Rendered straight-alpha RGBA8 pixels.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Frame {
    pub width: usize,
    pub height: usize,
    pub pixels: Vec<u8>,
    /// Commands left partly or wholly unpainted because the tile needed a
    /// font, glyph, or image that does not exist.
    pub missing: u32,
}

/// Image store and glyph cache reused across renders.
pub struct Raster {
    images: Arena<Rc<Image>>,
    image_bytes: usize,
    glyphs: GlyphCache,
}

impl Default for Raster {
    fn default() -> Self {
        Self {
            images: Arena::new(MAX_IMAGES),
            image_bytes: 0,
            glyphs: GlyphCache::default(),
        }
    }
}

impl Raster {
    /// Stores straight-alpha RGBA8 pixels and returns their handle.
    pub fn add_image(&mut self, width: usize, height: usize, rgba: &[u8]) -> PeerResult<i64> {
        if self.image_bytes + rgba.len() > MAX_IMAGE_BYTES {
            return Err(DomError::Limit);
        }
        let image = Image::new(width, height, rgba)?;
        let handle = self.images.insert(Rc::new(image)).ok_or(DomError::Limit)?;
        self.image_bytes += rgba.len();
        Ok(handle)
    }

    pub fn free_image(&mut self, handle: i64) -> PeerResult<()> {
        let image = self.images.remove(handle).ok_or(DomError::Stale)?;
        self.image_bytes -= image.pixels.len() * 4;
        Ok(())
    }

    pub fn live_images(&self) -> usize {
        self.images.len()
    }

    /// Renders one tile of an encoded display list.
    ///
    /// Fails with `Invalid` for malformed lists or tiles and with `Limit` when
    /// the pixel, scratch memory, or work budget is exhausted.
    pub fn render(
        &mut self,
        list: &[u8],
        fonts: &mut impl OutlineSource,
        tile: &Tile,
    ) -> PeerResult<Frame> {
        let origin = -path::MAX_COORD..=path::MAX_COORD;
        let scale_ok = tile.scale > 0.0 && tile.scale <= MAX_SCALE;
        if tile.width <= 0
            || tile.height <= 0
            || !scale_ok
            || !origin.contains(&tile.x)
            || !origin.contains(&tile.y)
        {
            return Err(DomError::Invalid);
        }
        let (width, height) = (tile.width as usize, tile.height as usize);
        if width.checked_mul(height).is_none_or(|n| n > MAX_PIXELS) {
            return Err(DomError::Limit);
        }
        let rect = IRect {
            x0: tile.x,
            y0: tile.y,
            x1: tile.x + tile.width,
            y1: tile.y + tile.height,
        };
        let mut canvas = Canvas::new(rect, tile.scale, tile.background)?;
        canvas.run(
            list,
            &mut Resources {
                images: &self.images,
                glyphs: &mut self.glyphs,
                fonts,
            },
        )?;
        let missing = canvas.missing;
        let mut pixels = canvas.finish();
        // Compositing over an opaque base stays opaque.
        if tile.background.alpha() != 255 {
            pixels.iter_mut().for_each(|px| *px = unpremultiply(*px));
        }
        Ok(Frame {
            width,
            height,
            pixels: pixels.into_flattened(),
            missing,
        })
    }
}

#[cfg(test)]
mod tests;
