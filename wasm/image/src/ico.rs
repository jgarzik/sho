//! Windows icons and cursors: decodes the best entry.

use crate::bmp::Bmp;
use crate::png::Png;
use crate::{Format, ImageError, Info};

enum Entry {
    Png(Box<Png>),
    Bmp { bmp: Bmp, mask: usize },
}

pub struct Ico {
    entry: Entry,
    /// Bounds of the chosen entry within the file.
    range: (usize, usize),
}

impl Ico {
    pub fn open(src: &[u8]) -> Result<(Self, Info), ImageError> {
        let bad = ImageError::Corrupt;
        let count = usize::from(u16::from_le_bytes([
            *src.get(4).ok_or(bad)?,
            *src.get(5).ok_or(bad)?,
        ]));
        let cursor = src[2] == 2;
        let table = src.get(6..).ok_or(bad)?;
        let mut entries: Vec<_> = table.as_chunks::<16>().0.iter().take(count).collect();
        let side = |v: u8| if v == 0 { 256 } else { u32::from(v) };
        // Largest first, then deepest. Cursors store a hotspot, not a depth.
        entries.sort_by_key(|e| {
            let depth = if cursor {
                0
            } else {
                u16::from_le_bytes([e[6], e[7]])
            };
            std::cmp::Reverse((side(e[0]) * side(e[1]), depth))
        });
        let mut err = bad;
        for e in entries {
            let word =
                |at: usize| u32::from_le_bytes([e[at], e[at + 1], e[at + 2], e[at + 3]]) as usize;
            let start = word(12);
            let end = start.saturating_add(word(8)).min(src.len());
            match src.get(start..end).ok_or(bad).and_then(Self::entry) {
                Ok((entry, info)) => {
                    let range = (start, end);
                    return Ok((Self { entry, range }, info));
                }
                Err(e) => err = e,
            }
        }
        Err(err)
    }

    fn entry(data: &[u8]) -> Result<(Entry, Info), ImageError> {
        if data.starts_with(b"\x89PNG") {
            let (png, info) = Png::open(data)?;
            let info = Info {
                format: Format::Ico,
                frames: 1,
                plays: 1,
                ..info
            };
            return Ok((Entry::Png(Box::new(png)), info));
        }
        let mut bmp = Bmp::parse(data, 0)?;
        let mask = bmp.make_icon();
        let (w, h) = bmp.size();
        let info = Info {
            format: Format::Ico,
            width: w as u32,
            height: h as u32,
            frames: 1,
            plays: 1,
            has_alpha: true,
        };
        Ok((Entry::Bmp { bmp, mask }, info))
    }

    pub fn decode(&mut self, src: &[u8], out: &mut Vec<u8>) -> Result<u32, ImageError> {
        let data = src.get(self.range.0..self.range.1).unwrap_or(&[]);
        match &mut self.entry {
            Entry::Png(png) => png.next_frame(data, out).map(|d| d.unwrap_or(0)),
            Entry::Bmp { bmp, mask } => {
                bmp.decode(data, out)?;
                let (w, h) = bmp.size();
                // Real alpha wins; the mask only matters for opaque icons.
                let (px, _) = out.as_chunks_mut::<4>();
                if px.iter().any(|p| p[3] != 255) {
                    return Ok(0);
                }
                let stride = w.div_ceil(32) * 4;
                let rows = data.get(*mask..).unwrap_or(&[]).chunks(stride);
                for (row, line) in rows.zip(px.chunks_mut(w).rev()).take(h) {
                    for (x, p) in line.iter_mut().enumerate() {
                        if row.get(x / 8).is_some_and(|b| b << (x % 8) & 0x80 != 0) {
                            p[3] = 0;
                        }
                    }
                }
                Ok(0)
            }
        }
    }
}
