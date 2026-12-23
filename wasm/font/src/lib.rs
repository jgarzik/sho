//! Sandboxed pure-Rust font engine (`shomado-font`).
//!
//! Reads TrueType, OpenType/CFF, TTC, WOFF, and WOFF2; maps characters to
//! glyphs; shapes simple scripts with GSUB ligatures and GPOS or `kern`
//! kerning; and extracts unhinted outlines. The module imports nothing.
//!
//! Font files are hostile input. Parsing is bounds-checked and budgeted, so a
//! malformed font yields an error or missing glyphs, never a panic.

#[cfg(target_arch = "wasm32")]
mod abi;
mod brotli;
mod brotli_tables;
mod cff;
mod cmap;
mod compositions;
mod container;
mod glyf;
mod otl;
mod reader;
mod shape;
mod woff2;

#[cfg(test)]
mod tests;

use sho_gfx::arena::Arena;
use sho_gfx::outline::Segment;

use cff::Cff;
use cmap::Cmap;
use container::{Tables, Tag};
use glyf::Glyf;
use otl::{Gdef, KernTable, Kind, Lookups};
use reader::{i16_at, u16_at, u32_at};

pub use shape::{MAX_TEXT, NO_KERNING, NO_LIGATURES, unsupported};

/// Largest accepted font file.
pub const MAX_FILE_BYTES: usize = 32 << 20;
/// Most fonts open at once.
pub const MAX_FONTS: usize = 256;
/// Most decompressed table bytes held by one [`FontStore`].
pub const MAX_STORE_BYTES: usize = 256 << 20;

/// Why a font operation failed.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FontError {
    /// Handle was freed or never existed.
    Stale,
    /// Size, count, or work budget exceeded.
    Limit,
    /// No such face or glyph.
    Missing,
    /// Data violates the font format.
    Malformed,
    /// Valid data in a form this module does not implement.
    Unsupported,
}

impl FontError {
    pub const fn message(self) -> &'static str {
        match self {
            Self::Stale => "stale or freed font handle",
            Self::Limit => "font resource limit exceeded",
            Self::Missing => "font face or glyph not found",
            Self::Malformed => "malformed font data",
            Self::Unsupported => "unsupported font format",
        }
    }
}

/// Face-wide metrics in font units, y up.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Metrics {
    pub units_per_em: u16,
    pub ascent: i32,
    /// Negative below the baseline.
    pub descent: i32,
    pub line_gap: i32,
    pub x_height: i32,
    pub cap_height: i32,
    /// CSS weight, `1..=1000`.
    pub weight: u16,
    pub italic: bool,
    pub bold: bool,
    pub monospace: bool,
    /// The font carries layout rules for scripts this module cannot shape.
    pub complex_scripts: bool,
    pub underline_position: i32,
    pub underline_thickness: i32,
    /// OS/2 average character width.
    pub average_width: i32,
    /// Width of the box around all glyphs.
    pub max_width: i32,
}

/// Layout lookups resolved for one script.
struct Plan {
    gsub: Lookups,
    gpos: Lookups,
}

/// One opened face.
pub struct Font {
    tables: Tables,
    metrics: Metrics,
    glyphs: u16,
    /// Entries in `hmtx` with their own advance.
    long_metrics: u16,
    long_loca: bool,
    cmap: Option<Cmap>,
    /// Glyphs of U+0000..U+007F.
    ascii: [u16; 128],
    cff: Option<Cff>,
    plans: [Plan; shape::SCRIPTS.len()],
}

impl Font {
    /// Opens face `index` of a font file (0 unless it is a collection).
    pub fn parse(data: Vec<u8>, index: usize) -> Result<Self, FontError> {
        if data.len() > MAX_FILE_BYTES {
            return Err(FontError::Limit);
        }
        let tables = container::unpack(data, index)?;
        let head = tables.get(b"head");
        let units_per_em = u16_at(head, 18).ok_or(FontError::Malformed)?;
        if !(16..=16_384).contains(&units_per_em) {
            return Err(FontError::Malformed);
        }
        let cff_data = tables.get(b"CFF ");
        let cff = if cff_data.is_empty() {
            None
        } else {
            Some(Cff::parse(cff_data).ok_or(FontError::Malformed)?)
        };
        if cff.is_none() && tables.get(b"glyf").is_empty() && !tables.get(b"CFF2").is_empty() {
            return Err(FontError::Unsupported);
        }
        let glyphs = u16_at(tables.get(b"maxp"), 4)
            .or_else(|| u16::try_from(cff.as_ref()?.glyph_count()).ok())
            .ok_or(FontError::Malformed)?;
        let gsub = tables.get(b"GSUB");
        let gpos = tables.get(b"GPOS");
        let plans = shape::SCRIPTS.map(|s| Plan {
            gsub: otl::collect(gsub, Kind::Gsub, s),
            gpos: otl::collect(gpos, Kind::Gpos, s),
        });
        let mut font = Self {
            metrics: Metrics {
                units_per_em,
                ..Metrics::default()
            },
            glyphs,
            long_metrics: u16_at(tables.get(b"hhea"), 34).unwrap_or(0),
            long_loca: tables.rebuilt_loca || u16_at(head, 50).is_some_and(|v| v != 0),
            cmap: Cmap::parse(tables.get(b"cmap")),
            ascii: [0; 128],
            cff,
            plans,
            tables,
        };
        font.ascii = std::array::from_fn(|c| font.lookup(c as u32));
        font.metrics = font.read_metrics();
        Ok(font)
    }

    fn table(&self, tag: &Tag) -> &[u8] {
        self.tables.get(tag)
    }

    fn gdef(&self) -> Gdef<'_> {
        Gdef(self.table(b"GDEF"))
    }

    fn plan(&self, script: usize) -> &Plan {
        &self.plans[script]
    }

    fn kern_table(&self) -> KernTable<'_> {
        KernTable::parse(self.table(b"kern"))
    }

    fn read_metrics(&self) -> Metrics {
        let (head, hhea) = (self.table(b"head"), self.table(b"hhea"));
        let (os2, post) = (self.table(b"OS/2"), self.table(b"post"));
        let upem = i32::from(self.metrics.units_per_em);
        let get = |t: &[u8], off| i16_at(t, off).map_or(0, i32::from);
        let os2_version = u16_at(os2, 0).filter(|&v| v != 0xFFFF);
        let selection = os2_version.and_then(|_| u16_at(os2, 62)).unwrap_or(0);

        // Same choice as FreeType and Skia: OS/2 typographic metrics when
        // USE_TYPO_METRICS is set, else hhea, else whatever OS/2 provides.
        let typo = (get(os2, 68), get(os2, 70), get(os2, 72));
        let hhea = (get(hhea, 4), get(hhea, 6), get(hhea, 8));
        let (ascent, descent, line_gap) = if selection & 0x80 != 0 {
            typo
        } else if hhea.0 != 0 || hhea.1 != 0 || os2_version.is_none() {
            hhea
        } else if typo.0 != 0 || typo.1 != 0 {
            typo
        } else {
            let win = |off| i32::from(u16_at(os2, off).unwrap_or(0));
            (win(74), -win(76), 0)
        };

        let mac_style = u16_at(head, 44).unwrap_or(0);
        let bold = selection & 0x20 != 0 || mac_style & 1 != 0;
        let italic = if os2_version.is_some() {
            selection & 0x201 != 0
        } else {
            mac_style & 2 != 0
        };
        let weight = match u16_at(os2, 4).filter(|_| os2_version.is_some()) {
            None | Some(0) if bold => 700,
            None | Some(0) => 400,
            // Ancient fonts number the nine weights 1 to 9.
            Some(w @ 1..=9) => w * 100,
            Some(w) => w.min(1000),
        };
        let height = |off, sample| {
            let stored = os2_version.filter(|&v| v >= 2).map_or(0, |_| get(os2, off));
            if stored > 0 {
                stored
            } else {
                self.top_of(sample)
            }
        };
        Metrics {
            units_per_em: self.metrics.units_per_em,
            ascent,
            descent,
            line_gap,
            x_height: height(86, 'x'),
            cap_height: height(88, 'H'),
            weight,
            italic,
            bold,
            monospace: u32_at(post, 12).is_some_and(|v| v != 0),
            complex_scripts: [b"GSUB", b"GPOS"]
                .iter()
                .any(|t| otl::scripts(self.table(t)).any(|s| !otl::simple_script(s))),
            underline_position: i16_at(post, 8).map_or(-upem / 10, i32::from),
            underline_thickness: match get(post, 10) {
                n if n > 0 => n,
                _ => upem / 20,
            },
            average_width: match get(os2, 2) {
                n if n > 0 => n,
                _ => i32::from(self.advance(self.glyph('x'))),
            },
            max_width: (get(head, 40) - get(head, 36)).max(0),
        }
    }

    /// Highest point of the glyph for `c`, or 0.
    fn top_of(&self, c: char) -> i32 {
        let gid = self.glyph(c);
        if gid == 0 {
            return 0;
        }
        let top = |s: &Segment| match *s {
            Segment::Move(_, y) | Segment::Line(_, y) => y,
            Segment::Quad(_, _, _, y) | Segment::Cubic(_, _, _, _, _, y) => y,
        };
        let segs = self.outline(gid).unwrap_or_default();
        segs.iter().map(top).fold(0.0, f32::max).round() as i32
    }

    pub fn metrics(&self) -> &Metrics {
        &self.metrics
    }

    pub fn units_per_em(&self) -> u16 {
        self.metrics.units_per_em
    }

    pub fn glyph_count(&self) -> u16 {
        self.glyphs
    }

    /// Family name, empty when the font has none.
    pub fn family(&self) -> String {
        cmap::family_name(self.table(b"name"))
    }

    fn lookup(&self, cp: u32) -> u16 {
        let gid = self.cmap.map_or(0, |c| c.glyph(self.table(b"cmap"), cp));
        if gid < self.glyphs { gid } else { 0 }
    }

    /// Glyph for `c`, or 0 when the font lacks it.
    pub fn glyph(&self, c: char) -> u16 {
        match self.ascii.get(c as usize) {
            Some(&g) => g,
            None => self.lookup(u32::from(c)),
        }
    }

    /// Glyph for `c` with variation selector `selector`, if supported.
    fn variant(&self, c: char, selector: char) -> Option<u16> {
        self.cmap?
            .variant(self.table(b"cmap"), u32::from(c), u32::from(selector))
            .filter(|&g| g < self.glyphs)
    }

    /// Horizontal advance in font units, 0 for glyphs out of range.
    pub fn advance(&self, gid: u16) -> u16 {
        if gid >= self.glyphs || self.long_metrics == 0 {
            return 0;
        }
        let i = usize::from(gid.min(self.long_metrics - 1));
        u16_at(self.table(b"hmtx"), i * 4).unwrap_or(0)
    }

    fn left_bearing(&self, gid: u16) -> Option<i16> {
        let long = usize::from(self.long_metrics);
        let i = usize::from(gid);
        let at = if i < long {
            i * 4 + 2
        } else {
            long * 2 + i * 2
        };
        i16_at(self.table(b"hmtx"), at)
    }

    /// Unhinted outline in font units with the origin on the baseline. Fill
    /// with the nonzero winding rule. Blank glyphs return no segments.
    pub fn outline(&self, gid: u16) -> Result<Vec<Segment>, FontError> {
        if gid >= self.glyphs {
            return Err(FontError::Missing);
        }
        if let Some(cff) = &self.cff {
            let upem = f32::from(self.units_per_em());
            return cff
                .outline(self.table(b"CFF "), gid, upem)
                .ok_or(FontError::Malformed);
        }
        let glyf = self.table(b"glyf");
        if glyf.is_empty() {
            return Err(FontError::Unsupported);
        }
        Glyf {
            glyf,
            loca: self.table(b"loca"),
            long_loca: self.long_loca,
            lsb: &|g| self.left_bearing(g),
        }
        .outline(gid)
        .ok_or(FontError::Malformed)
    }

    /// Bytes held by the decompressed tables.
    pub fn byte_size(&self) -> usize {
        self.tables.data.len()
    }
}

/// Handle to a font in a [`FontStore`].
pub type FontId = i64;

/// Bounded collection of open fonts addressed by generational handles.
pub struct FontStore {
    fonts: Arena<Font>,
    bytes: usize,
}

impl Default for FontStore {
    fn default() -> Self {
        Self::new()
    }
}

impl FontStore {
    pub const fn new() -> Self {
        Self {
            fonts: Arena::new(MAX_FONTS),
            bytes: 0,
        }
    }

    /// Opens face `index` of `data`.
    pub fn open(&mut self, data: Vec<u8>, index: usize) -> Result<FontId, FontError> {
        if self.fonts.len() >= MAX_FONTS {
            return Err(FontError::Limit);
        }
        let font = Font::parse(data, index)?;
        let size = font.byte_size();
        if size > MAX_STORE_BYTES - self.bytes {
            return Err(FontError::Limit);
        }
        let id = self.fonts.insert(font).ok_or(FontError::Limit)?;
        self.bytes += size;
        Ok(id)
    }

    pub fn get(&self, id: FontId) -> Result<&Font, FontError> {
        self.fonts.get(id).ok_or(FontError::Stale)
    }

    pub fn free(&mut self, id: FontId) -> Result<(), FontError> {
        let font = self.fonts.remove(id).ok_or(FontError::Stale)?;
        self.bytes -= font.byte_size();
        Ok(())
    }

    pub fn live_count(&self) -> usize {
        self.fonts.len()
    }
}
