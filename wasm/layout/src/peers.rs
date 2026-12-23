//! Peer services layout depends on: computed styles and font metrics.
//!
//! On `wasm32` both are linked `shoken` peers; native callers implement the
//! traits over the `shomado-css` and `shomado-font` crates directly.

use sho_gfx::glyph::Glyph;
use sho_guest::dom_client::{NodeId, PeerResult};

/// Computed styles in the canonical record format of `css_styles`.
pub trait Styles {
    /// Writes the records for `node`, or for its pseudo-element (`1` before,
    /// `2` after), returning false when no rule styles that pseudo-element.
    fn styles(&mut self, node: NodeId, pseudo: i32, out: &mut Vec<u8>) -> PeerResult<bool>;
}

/// `font_info` keys layout reads.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(i32)]
pub enum FontKey {
    UnitsPerEm = 0,
    Ascent = 1,
    Descent = 2,
    LineGap = 3,
    XHeight = 5,
    AverageWidth = 11,
    MaxWidth = 12,
}

/// Disable kerning in [`Fonts::shape`].
pub const SHAPE_NO_KERNING: i32 = 1;
/// Disable ligatures in [`Fonts::shape`].
pub const SHAPE_NO_LIGATURES: i32 = 2;

/// Font metrics and shaping, all in font units.
pub trait Fonts {
    fn info(&mut self, font: i64, key: FontKey) -> PeerResult<i64>;

    /// Shapes `text`, appending one glyph per output position.
    fn shape(&mut self, font: i64, text: &str, flags: i32, out: &mut Vec<Glyph>) -> PeerResult<()>;
}

#[cfg(target_arch = "wasm32")]
pub use wasm::{WasmFonts, WasmStyles};

#[cfg(target_arch = "wasm32")]
mod wasm {
    use sho_gfx::glyph::Glyph;
    use sho_guest::dom_client::{DomError, NodeId, PeerResult};

    use super::{FontKey, Fonts, Styles};
    use crate::style::PROPERTIES;

    #[link(wasm_import_module = "css")]
    unsafe extern "C" {
        fn css_stage_reset(cap: i32) -> i64;
        fn css_push_u64(word: i64, len: i32) -> i64;
        fn css_pull_u64(offset: i32) -> i64;
        fn css_property_set() -> i64;
        fn css_styles(sheet: i64, node: i64, pseudo: i32, set: i64) -> i64;
    }

    #[link(wasm_import_module = "font")]
    unsafe extern "C" {
        fn font_stage_reset(cap: i32) -> i64;
        fn font_push_u64(word: i64, len: i32) -> i64;
        fn font_pull_u64(offset: i32) -> i64;
        fn font_info(font: i64, key: i32) -> i64;
        fn font_shape(font: i64, flags: i32) -> i64;
    }

    fn check(rc: i64) -> PeerResult<i64> {
        if rc < 0 {
            Err(DomError::from_i64(rc))
        } else {
            Ok(rc)
        }
    }

    /// Splits `bytes` into little-endian words for a peer staging buffer.
    fn stage(
        bytes: &[u8],
        reset: unsafe extern "C" fn(i32) -> i64,
        push: unsafe extern "C" fn(i64, i32) -> i64,
    ) -> PeerResult<()> {
        let cap = i32::try_from(bytes.len()).map_err(|_| DomError::Limit)?;
        // SAFETY: scalar-only peer WASM import; no memory is shared.
        check(unsafe { reset(cap) })?;
        for chunk in bytes.chunks(8) {
            let mut word = [0u8; 8];
            word[..chunk.len()].copy_from_slice(chunk);
            // SAFETY: scalar-only peer WASM import; no memory is shared.
            check(unsafe { push(i64::from_le_bytes(word), chunk.len() as i32) })?;
        }
        Ok(())
    }

    /// Computed styles from stylesheet `sheet` of the peer `"css"` module.
    pub struct WasmStyles {
        pub sheet: i64,
        set: i64,
    }

    impl WasmStyles {
        /// Registers [`PROPERTIES`] with the peer.
        pub fn new() -> PeerResult<Self> {
            stage(PROPERTIES.as_bytes(), css_stage_reset, css_push_u64)?;
            // SAFETY: scalar-only peer WASM import; no memory is shared.
            let set = check(unsafe { css_property_set() })?;
            Ok(Self { sheet: 0, set })
        }
    }

    impl Styles for WasmStyles {
        fn styles(&mut self, node: NodeId, pseudo: i32, out: &mut Vec<u8>) -> PeerResult<bool> {
            // SAFETY: scalar-only peer WASM import; no memory is shared.
            let rc = unsafe { css_styles(self.sheet, node, pseudo, self.set) };
            if pseudo != 0 && rc == DomError::Missing as i64 {
                return Ok(false);
            }
            let len = usize::try_from(check(rc)?).map_err(|_| DomError::Limit)?;
            for off in (0..len).step_by(8) {
                // SAFETY: scalar-only peer WASM import; no memory is shared.
                let word = unsafe { css_pull_u64(off as i32) }.to_le_bytes();
                out.extend_from_slice(&word[..(len - off).min(8)]);
            }
            Ok(true)
        }
    }

    /// Metrics and shaping from the peer `"font"` module.
    pub struct WasmFonts;

    impl Fonts for WasmFonts {
        fn info(&mut self, font: i64, key: FontKey) -> PeerResult<i64> {
            // Metrics such as the descent are legitimately negative, so probe
            // the handle with a key that never is.
            // SAFETY: scalar-only peer WASM import; no memory is shared.
            check(unsafe { font_info(font, FontKey::UnitsPerEm as i32) })?;
            // SAFETY: scalar-only peer WASM import; no memory is shared.
            Ok(unsafe { font_info(font, key as i32) })
        }

        fn shape(
            &mut self,
            font: i64,
            text: &str,
            flags: i32,
            out: &mut Vec<Glyph>,
        ) -> PeerResult<()> {
            stage(text.as_bytes(), font_stage_reset, font_push_u64)?;
            // SAFETY: scalar-only peer WASM import; no memory is shared.
            let count = check(unsafe { font_shape(font, flags) })?;
            for i in 0..count {
                let off = i32::try_from(i * 8).map_err(|_| DomError::Limit)?;
                // SAFETY: scalar-only peer WASM import; no memory is shared.
                out.push(Glyph::unpack(unsafe { font_pull_u64(off) } as u64));
            }
            Ok(())
        }
    }
}
