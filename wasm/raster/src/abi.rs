//! Core 1.0 scalar ABI (`raster_*` exports) for `shomado_raster.wasm`.

use std::cell::RefCell;

use sho_gfx::color::Color;
use sho_gfx::display::MAX_BYTES;
use sho_guest::dom_client::{DomError, PeerResult};
use sho_guest::staging::Staging;

use crate::font_bridge::WasmFonts;
use crate::{Raster, Tile, png};

/// Fixed-point denominator of the `raster_render` scale argument.
const SCALE_ONE: f32 = 1024.0;

#[derive(Default)]
struct Guest {
    raster: Raster,
    staging: Staging<1>,
    /// Size of the RGBA8 frame currently in the output buffer.
    frame: Option<(usize, usize)>,
    missing: u32,
}

thread_local! {
    static GUEST: RefCell<Guest> = RefCell::new(Guest::default());
}

fn run(detail: &'static str, f: impl FnOnce(&mut Guest) -> PeerResult<i64>) -> i64 {
    GUEST.with_borrow_mut(|g| match f(g) {
        Ok(v) => {
            g.staging.clear_error();
            v
        }
        Err(e) => g.staging.set_error(e, detail),
    })
}

sho_guest::define_staging_exports!(
    single_slot,
    guest = GUEST,
    field = staging,
    max_bytes = MAX_BYTES,
    stage_reset = raster_stage_reset,
    push_u64 = raster_push_u64,
    pull_u64 = raster_pull_u64,
    stage = raster_stage,
    byte = raster_byte,
    read_len = raster_read_len,
    last_error_len = raster_last_error_len,
    last_error_byte = raster_last_error_byte,
);

/// Creates an image from staged straight-alpha RGBA8 pixels, consuming them.
#[unsafe(no_mangle)]
pub extern "C" fn raster_image(width: i32, height: i32) -> i64 {
    run("raster_image failed", |g| {
        let dim = |v: i32| usize::try_from(v).map_err(|_| DomError::Invalid);
        let pixels = std::mem::take(&mut g.staging.input[0]);
        g.raster.add_image(dim(width)?, dim(height)?, &pixels)
    })
}

/// Releases an image handle.
#[unsafe(no_mangle)]
pub extern "C" fn raster_image_free(handle: i64) -> i64 {
    run("raster_image_free failed", |g| {
        g.raster.free_image(handle).map(|()| 0)
    })
}

/// Returns the number of live images.
#[unsafe(no_mangle)]
pub extern "C" fn raster_live_count() -> i64 {
    GUEST.with_borrow(|g| g.raster.live_images() as i64)
}

/// Renders the staged display list for one device-pixel tile and leaves its
/// RGBA8 pixels in the output buffer. `scale` is in 1/1024ths; `background` is
/// a packed `Color`. The list stays staged, so further tiles need no copy.
#[unsafe(no_mangle)]
pub extern "C" fn raster_render(
    x: i32,
    y: i32,
    width: i32,
    height: i32,
    scale: i32,
    background: i32,
) -> i64 {
    run("raster_render failed", |g| {
        // Drop the previous frame first to bound peak memory.
        g.staging.output = Vec::new();
        g.frame = None;
        g.missing = 0;
        let tile = Tile {
            x,
            y,
            width,
            height,
            scale: scale as f32 / SCALE_ONE,
            background: Color(background as u32),
        };
        let list = &g.staging.input[0];
        let frame = g.raster.render(list, &mut WasmFonts, &tile)?;
        g.frame = Some((frame.width, frame.height));
        g.missing = frame.missing;
        g.staging.output = frame.pixels;
        Ok(g.staging.read_len())
    })
}

/// Commands of the last render left unpainted for want of a font, glyph, or
/// image.
#[unsafe(no_mangle)]
pub extern "C" fn raster_missing() -> i64 {
    GUEST.with_borrow(|g| i64::from(g.missing))
}

/// Replaces the last rendered frame in the output buffer with its PNG encoding
/// and returns its byte length. Fails with `Missing` if there is no frame.
#[unsafe(no_mangle)]
pub extern "C" fn raster_png() -> i64 {
    run("raster_png failed", |g| {
        let (width, height) = g.frame.ok_or(DomError::Missing)?;
        g.staging.output = png::encode(width, height, &g.staging.output)?;
        g.frame = None;
        Ok(g.staging.read_len())
    })
}
