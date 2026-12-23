//! Shaped glyph wire format: one 64-bit word per glyph, in visual order.
//!
//! `gid:16 | advance:20 (signed font units) | cluster:28 (UTF-8 byte offset)`.

/// Largest encodable text run in bytes.
pub const MAX_RUN_BYTES: usize = (1 << 28) - 1;

/// One positioned glyph in font units.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Glyph {
    pub gid: u16,
    /// Horizontal advance including kerning.
    pub advance: i32,
    /// Byte offset of the source character that starts this glyph's cluster.
    pub cluster: u32,
}

impl Glyph {
    /// Packs into one word, saturating `advance` to 20 signed bits.
    pub fn pack(self) -> u64 {
        let adv = self.advance.clamp(-(1 << 19), (1 << 19) - 1);
        u64::from(self.gid)
            | (u64::from(adv as u32 & 0xF_FFFF) << 16)
            | (u64::from(self.cluster & 0xFFF_FFFF) << 36)
    }

    pub const fn unpack(word: u64) -> Self {
        Self {
            gid: word as u16,
            advance: ((((word >> 16) as u32) & 0xF_FFFF) << 12) as i32 >> 12,
            cluster: (word >> 36) as u32,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::Glyph;

    #[test]
    fn glyph_words_roundtrip_signed_advances() {
        for (gid, advance, cluster) in [(0, 0, 0), (65535, -524_288, 0xFFF_FFFF), (7, 524_287, 9)] {
            let g = Glyph {
                gid,
                advance,
                cluster,
            };
            assert_eq!(Glyph::unpack(g.pack()), g);
        }
    }
}
