//! Glyph outlines from the peer `"font"` WebAssembly module.

use sho_gfx::outline::{Segment, decode};

use crate::glyph::OutlineSource;

/// Largest accepted outline, in words.
const MAX_WORDS: usize = 1 << 20;
const UNITS_PER_EM: i32 = 0;

#[link(wasm_import_module = "font")]
unsafe extern "C" {
    fn font_info(font: i64, key: i32) -> i64;
    fn font_outline(font: i64, gid: i32) -> i64;
    fn font_pull_u64(offset: i32) -> i64;
}

/// Forwards to the linked `"font"` instance.
pub struct WasmFonts;

impl OutlineSource for WasmFonts {
    fn units_per_em(&mut self, font: i64) -> Option<f32> {
        // SAFETY: scalar-only peer WASM import.
        let units = unsafe { font_info(font, UNITS_PER_EM) };
        (units > 0).then_some(units as f32)
    }

    fn outline(&mut self, font: i64, gid: u16) -> Option<Vec<Segment>> {
        // SAFETY: scalar-only peer WASM import.
        let len = unsafe { font_outline(font, i32::from(gid)) };
        let len = usize::try_from(len).ok().filter(|n| *n <= MAX_WORDS)?;
        let words: Vec<u64> = (0..len)
            // SAFETY: scalar-only peer WASM import.
            .map(|i| unsafe { font_pull_u64((i * 8) as i32) } as u64)
            .collect();
        decode(&words)
    }
}
