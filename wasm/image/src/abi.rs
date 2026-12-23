//! Core 1.0 scalar exports (`image_*`) for `shomado_image.wasm`.
//!
//! Stage the encoded file, call [`image_open`], then call [`image_next`] until
//! it returns `0`, pulling RGBA8 pixels from the output buffer each time.

use std::cell::RefCell;

use sho_abi::dom::DomError;
use sho_guest::staging::Staging;

use crate::{Decoder, ImageError, MAX_INPUT_BYTES};

#[derive(Default)]
struct Guest {
    staging: Staging<1>,
    decoder: Option<Decoder>,
}

thread_local! {
    static GUEST: RefCell<Guest> = RefCell::new(Guest::default());
}

sho_guest::define_staging_exports!(
    single_slot,
    guest = GUEST,
    field = staging,
    max_bytes = MAX_INPUT_BYTES,
    stage_reset = image_stage_reset,
    push_u64 = image_push_u64,
    pull_u64 = image_pull_u64,
    stage = image_stage,
    byte = image_byte,
    read_len = image_read_len,
    last_error_len = image_last_error_len,
    last_error_byte = image_last_error_byte,
);

fn fail(g: &mut Guest, err: ImageError) -> i64 {
    let code = match err {
        ImageError::Unsupported => DomError::Missing,
        ImageError::Corrupt => DomError::Invalid,
        ImageError::Limit => DomError::Limit,
    };
    g.staging.set_error(code, err.message())
}

/// Opens the staged bytes, replacing any previous image, and returns
/// `format << 48 | width << 24 | height`. Decodes no pixels.
#[unsafe(no_mangle)]
pub extern "C" fn image_open(max_pixels: i64) -> i64 {
    GUEST.with_borrow_mut(|g| {
        g.decoder = None;
        g.staging.output = Vec::new();
        let src = core::mem::take(&mut g.staging.input[0]);
        match Decoder::open(src, u64::try_from(max_pixels).unwrap_or(0)) {
            Ok(d) => {
                let i = *d.info();
                g.decoder = Some(d);
                g.staging.clear_error();
                (i.format as i64) << 48 | i64::from(i.width) << 24 | i64::from(i.height)
            }
            Err(e) => fail(g, e),
        }
    })
}

/// Decodes the next frame into the output buffer and returns its duration in
/// milliseconds plus one, or `0` after the last frame.
#[unsafe(no_mangle)]
pub extern "C" fn image_next() -> i64 {
    GUEST.with_borrow_mut(|g| {
        let Some(d) = g.decoder.as_mut() else {
            return g.staging.set_error(DomError::Missing, "no image is open");
        };
        match d.next_frame(&mut g.staging.output) {
            Ok(delay) => {
                g.staging.clear_error();
                delay.map_or(0, |ms| i64::from(ms) + 1)
            }
            Err(e) => fail(g, e),
        }
    })
}

/// Header facts: `0` width, `1` height, `2` frame count, `3` play count (`0`
/// repeats forever), `4` may have alpha, `5` format (`1` PNG, `2` JPEG, `3`
/// GIF, `4` WebP, `5` BMP, `6` ICO).
#[unsafe(no_mangle)]
pub extern "C" fn image_info(key: i32) -> i64 {
    GUEST.with_borrow_mut(|g| {
        let Some(i) = g.decoder.as_ref().map(|d| *d.info()) else {
            return g.staging.set_error(DomError::Missing, "no image is open");
        };
        match key {
            0 => i64::from(i.width),
            1 => i64::from(i.height),
            2 => i64::from(i.frames),
            3 => i64::from(i.plays),
            4 => i64::from(i.has_alpha),
            5 => i.format as i64,
            _ => g
                .staging
                .set_error(DomError::Invalid, "unknown image_info key"),
        }
    })
}
