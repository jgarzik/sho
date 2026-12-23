//! Core 1.0 WebAssembly exports (`font_*`) for `shomado_font.wasm`.
//!
//! Stage a font file and call `font_open`, or stage UTF-8 text and call
//! `font_shape`. Array results are little-endian 64-bit words in the output
//! buffer, read with `font_pull_u64(byte_offset)`.

use std::cell::RefCell;

use sho_abi::dom::DomError;
use sho_gfx::outline;
use sho_guest::staging::Staging;

use crate::{Font, FontError, FontStore, MAX_FILE_BYTES, unsupported};

struct Guest {
    store: FontStore,
    staging: Staging<1>,
    /// Characters of the last shaped text that needed complex shaping.
    unsupported: usize,
}

thread_local! {
    static GUEST: RefCell<Guest> = RefCell::new(Guest {
        store: FontStore::new(),
        staging: Staging::default(),
        unsupported: 0,
    });
}

const fn code(e: FontError) -> DomError {
    match e {
        FontError::Stale => DomError::Stale,
        FontError::Limit => DomError::Limit,
        FontError::Missing => DomError::Missing,
        FontError::Malformed | FontError::Unsupported => DomError::Invalid,
    }
}

fn run(f: impl FnOnce(&mut Guest) -> Result<i64, FontError>) -> i64 {
    GUEST.with_borrow_mut(|g| match f(g) {
        Ok(v) => {
            g.staging.clear_error();
            v
        }
        Err(e) => g.staging.set_error(code(e), e.message()),
    })
}

fn put_words(g: &mut Guest, words: impl Iterator<Item = u64>) -> i64 {
    let out = &mut g.staging.output;
    out.clear();
    for w in words {
        out.extend_from_slice(&w.to_le_bytes());
    }
    (out.len() / 8) as i64
}

sho_guest::define_staging_exports!(
    single_slot,
    guest = GUEST,
    field = staging,
    max_bytes = MAX_FILE_BYTES,
    stage_reset = font_stage_reset,
    push_u64 = font_push_u64,
    pull_u64 = font_pull_u64,
    stage = font_stage,
    byte = font_byte,
    read_len = font_read_len,
    last_error_len = font_last_error_len,
    last_error_byte = font_last_error_byte,
);

/// Opens face `face_index` of the staged font file, consuming the staged bytes.
#[unsafe(no_mangle)]
pub extern "C" fn font_open(face_index: i32) -> i64 {
    run(|g| {
        let index = usize::try_from(face_index).map_err(|_| FontError::Missing)?;
        let data = std::mem::take(&mut g.staging.input[0]);
        g.store.open(data, index)
    })
}

#[unsafe(no_mangle)]
pub extern "C" fn font_free(font: i64) -> i64 {
    run(|g| g.store.free(font).map(|()| 0))
}

#[unsafe(no_mangle)]
pub extern "C" fn font_live_count() -> i64 {
    GUEST.with_borrow(|g| g.store.live_count() as i64)
}

fn info(font: &Font, key: i32) -> Option<i64> {
    let m = font.metrics();
    Some(match key {
        0 => i64::from(m.units_per_em),
        1 => i64::from(m.ascent),
        2 => i64::from(m.descent),
        3 => i64::from(m.line_gap),
        4 => i64::from(font.glyph_count()),
        5 => i64::from(m.x_height),
        6 => i64::from(m.cap_height),
        7 => i64::from(m.weight),
        8 => {
            i64::from(m.italic)
                | i64::from(m.bold) << 1
                | i64::from(m.monospace) << 2
                | i64::from(m.complex_scripts) << 3
        }
        9 => i64::from(m.underline_position),
        10 => i64::from(m.underline_thickness),
        11 => i64::from(m.average_width),
        12 => i64::from(m.max_width),
        _ => return None,
    })
}

/// Returns metric `key` in font units. Keys 2 (descent) and 9 (underline
/// position) can be negative, so validate the handle with key 0 first.
#[unsafe(no_mangle)]
pub extern "C" fn font_info(font: i64, key: i32) -> i64 {
    run(|g| info(g.store.get(font)?, key).ok_or(FontError::Missing))
}

/// Copies the family name to the output buffer and returns its length.
#[unsafe(no_mangle)]
pub extern "C" fn font_name(font: i64) -> i64 {
    run(|g| {
        g.staging.output = g.store.get(font)?.family().into_bytes();
        Ok(g.staging.output.len() as i64)
    })
}

/// Returns the glyph for `codepoint`, or 0 when the font lacks it.
#[unsafe(no_mangle)]
pub extern "C" fn font_glyph(font: i64, codepoint: i32) -> i64 {
    run(|g| {
        let f = g.store.get(font)?;
        let c = u32::try_from(codepoint).ok().and_then(char::from_u32);
        Ok(c.map_or(0, |c| i64::from(f.glyph(c))))
    })
}

/// Shapes the staged UTF-8 text and returns the number of
/// `sho_gfx::glyph` words written. `flags`: 1 no kerning, 2 no ligatures.
#[unsafe(no_mangle)]
pub extern "C" fn font_shape(font: i64, flags: i32) -> i64 {
    run(|g| {
        let text = g.staging.staged_str(0).map_err(|_| FontError::Malformed)?;
        let glyphs = g.store.get(font)?.shape(text, flags as u32)?;
        g.unsupported = unsupported(text);
        Ok(put_words(g, glyphs.into_iter().map(|v| v.pack())))
    })
}

/// Number of characters in the last shaped text that belong to scripts needing
/// bidi, joining, or syllabic shaping, which this module does not implement.
#[unsafe(no_mangle)]
pub extern "C" fn font_shape_unsupported() -> i64 {
    GUEST.with_borrow(|g| g.unsupported as i64)
}

/// Returns the number of `sho_gfx::outline` words written for glyph `gid`.
#[unsafe(no_mangle)]
pub extern "C" fn font_outline(font: i64, gid: i32) -> i64 {
    run(|g| {
        let gid = u16::try_from(gid).map_err(|_| FontError::Missing)?;
        let mut words = Vec::new();
        for s in g.store.get(font)?.outline(gid)? {
            outline::push(&mut words, s);
        }
        Ok(put_words(g, words.into_iter()))
    })
}
