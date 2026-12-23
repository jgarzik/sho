//! Font registry, face matching, per-glyph fallback, and scaled metrics.

use std::collections::HashMap;

use sho_gfx::display::{SYNTH_BOLD, SYNTH_OBLIQUE};
use sho_gfx::glyph::Glyph;

use crate::peers::{FontKey, Fonts, SHAPE_NO_KERNING, SHAPE_NO_LIGATURES};
use crate::style::Text;
use crate::unit::Au;

/// Glyph id that takes up space but never paints.
pub const INVISIBLE: u16 = u16::MAX;

/// Most fallback faces tried for one missing character.
const MAX_FALLBACKS: usize = 16;

#[derive(Clone, Debug)]
struct Face {
    family: String,
    weight: u16,
    italic: bool,
    handle: i64,
}

#[derive(Clone, Copy, Debug)]
struct Design {
    units: f64,
    ascent: f64,
    descent: f64,
    gap: f64,
    x_height: f64,
    average: f64,
    widest: f64,
}

/// A face selected and scaled for one computed style.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Scaled {
    /// `font` module handle, or `0` when nothing is registered.
    pub handle: i64,
    pub synth: u32,
    pub size: f64,
    pub ascent: Au,
    pub descent: Au,
    pub gap: Au,
    pub x_height: f64,
    /// Average and largest character widths.
    pub average: f64,
    pub widest: f64,
    /// Pixels per font unit.
    scale: f64,
}

impl Scaled {
    /// Height of `line-height: normal`.
    pub fn line(&self) -> Au {
        self.ascent + self.descent + self.gap
    }
}

/// Shaped glyph with its advance in pixels, before letter spacing.
#[derive(Clone, Copy, Debug)]
pub struct Shaped {
    /// Index into [`FontSet::used`].
    pub font: u16,
    pub gid: u16,
    pub cluster: u32,
    pub advance: f64,
}

/// Selection key: families, weight, italic, size bits.
type Key = (Vec<String>, u16, bool, u64);

/// Registered faces plus everything derived from them.
#[derive(Default)]
pub struct FontSet {
    faces: Vec<Face>,
    designs: HashMap<i64, Design>,
    chosen: HashMap<Key, u16>,
    /// Every scaled face any glyph refers to.
    pub used: Vec<Scaled>,
}

/// Characters that never render and never trigger fallback.
fn is_ignorable(c: char) -> bool {
    c.is_control()
        || matches!(c, '\u{AD}' | '\u{200B}'..='\u{200F}' | '\u{2028}'..='\u{202E}'
            | '\u{2060}'..='\u{206F}' | '\u{FE00}'..='\u{FE0F}' | '\u{FEFF}' | '\u{FFFC}')
}

impl FontSet {
    /// Registers a face under `family`, compared case-insensitively. Register
    /// `serif`, `sans-serif`, and `monospace` to define the generics.
    pub fn add(&mut self, family: &str, weight: u16, italic: bool, handle: i64) {
        self.faces.push(Face {
            family: family.trim().to_ascii_lowercase(),
            weight,
            italic,
            handle,
        });
        self.chosen.clear();
        self.used.clear();
    }

    /// Drops scaled faces from earlier layouts.
    pub fn reset(&mut self) {
        self.chosen.clear();
        self.used.clear();
    }

    fn matching(&self, family: &str, t: &Text) -> Option<&Face> {
        // CSS Fonts 4 section 5.2: heavier requests prefer heavier faces.
        let distance = |w: u16| {
            let (have, want) = (i32::from(w), i32::from(t.weight));
            let wrong_way = if want >= 500 {
                have < want
            } else {
                have > want
            };
            (have - want).abs() * 2 + i32::from(wrong_way)
        };
        self.faces
            .iter()
            .filter(|f| f.family == family)
            .min_by_key(|f| (f.italic != t.italic, distance(f.weight)))
    }

    fn design(&mut self, fonts: &mut dyn Fonts, handle: i64) -> Design {
        *self.designs.entry(handle).or_insert_with(|| {
            let mut get = |key| fonts.info(handle, key).unwrap_or(0) as f64;
            let units = get(FontKey::UnitsPerEm);
            if units <= 0.0 {
                // Unusable handle: plausible metrics keep text measurable.
                return Design {
                    units: 1000.0,
                    ascent: 800.0,
                    descent: 200.0,
                    gap: 0.0,
                    x_height: 500.0,
                    average: 500.0,
                    widest: 1000.0,
                };
            }
            Design {
                units,
                ascent: get(FontKey::Ascent),
                descent: -get(FontKey::Descent),
                gap: get(FontKey::LineGap),
                x_height: get(FontKey::XHeight),
                average: get(FontKey::AverageWidth),
                widest: get(FontKey::MaxWidth),
            }
        })
    }

    fn scaled(&mut self, fonts: &mut dyn Fonts, face: Option<Face>, t: &Text) -> Scaled {
        let handle = face.as_ref().map_or(0, |f| f.handle);
        let d = self.design(fonts, handle);
        // Skia scales outlines to a size in whole 1/64 px, rounded down.
        let scale = (t.size * 64.0).floor() / 64.0 / d.units;
        // Chromium rounds each metric to whole pixels before adding them.
        let round = |v: f64| Au::from_px((v * scale).round());
        let mut synth = 0;
        if let Some(f) = &face {
            if t.weight >= 600 && f.weight < 600 {
                synth |= SYNTH_BOLD;
            }
            if t.italic && !f.italic {
                synth |= SYNTH_OBLIQUE;
            }
        }
        Scaled {
            handle,
            synth,
            size: t.size,
            ascent: round(d.ascent),
            descent: round(d.descent),
            gap: round(d.gap),
            x_height: d.x_height * scale,
            average: d.average * scale,
            widest: d.widest * scale,
            scale,
        }
    }

    fn intern(&mut self, s: Scaled) -> u16 {
        if let Some(i) = self.used.iter().position(|u| *u == s) {
            return i as u16;
        }
        // Index 0 stands in once the table is full.
        let Ok(i) = u16::try_from(self.used.len()) else {
            return 0;
        };
        self.used.push(s);
        i
    }

    /// First available face for `t`, as an index into [`FontSet::used`].
    pub fn primary(&mut self, fonts: &mut dyn Fonts, t: &Text) -> u16 {
        let key = (t.families.clone(), t.weight, t.italic, t.size.to_bits());
        if let Some(&i) = self.chosen.get(&key) {
            return i;
        }
        let face = t
            .families
            .iter()
            .map(String::as_str)
            .chain(["serif", "sans-serif"])
            .find_map(|f| self.matching(f, t))
            .or(self.faces.first())
            .cloned();
        let s = self.scaled(fonts, face, t);
        let i = self.intern(s);
        self.chosen.insert(key, i);
        i
    }

    /// Shapes `text` in style `t`, replacing missing glyphs from other
    /// registered faces. Glyphs come back in text order.
    pub fn shape(&mut self, fonts: &mut dyn Fonts, t: &Text, text: &str, out: &mut Vec<Shaped>) {
        let font = self.primary(fonts, t);
        let start = out.len();
        self.shape_with(fonts, t, font, text, 0, out);
        if self.faces.len() < 2 || !missing(&out[start..], text) {
            return;
        }
        let mut candidates: Vec<Face> = Vec::new();
        let own = self.used[usize::from(font)].handle;
        let families = t.families.iter().map(String::as_str);
        let listed = families.filter_map(|f| self.matching(f, t).cloned());
        for face in listed.chain(self.faces.iter().cloned()) {
            if face.handle != own && !candidates.iter().any(|c| c.handle == face.handle) {
                candidates.push(face);
            }
        }
        for face in candidates.into_iter().take(MAX_FALLBACKS) {
            let s = self.scaled(fonts, Some(face), t);
            let font = self.intern(s);
            let shaped = out.split_off(start);
            let mut i = 0;
            while i < shaped.len() {
                if !is_missing(&shaped[i], text) {
                    out.push(shaped[i]);
                    i += 1;
                    continue;
                }
                let from = i;
                while i < shaped.len() && is_missing(&shaped[i], text) {
                    i += 1;
                }
                let a = shaped[from].cluster as usize;
                let b = shaped.get(i).map_or(text.len(), |g| g.cluster as usize);
                let mark = out.len();
                if let Some(part) = text.get(a..b) {
                    self.shape_with(fonts, t, font, part, a as u32, out);
                }
                // Keep the original boxes when this face has nothing better.
                if out[mark..].iter().all(|g| is_missing(g, text)) {
                    out.truncate(mark);
                    out.extend_from_slice(&shaped[from..i]);
                }
            }
            if !missing(&out[start..], text) {
                return;
            }
        }
    }

    fn shape_with(
        &mut self,
        fonts: &mut dyn Fonts,
        t: &Text,
        font: u16,
        text: &str,
        base: u32,
        out: &mut Vec<Shaped>,
    ) {
        let s = self.used[usize::from(font)];
        let flags = if t.letter_spacing == 0.0 {
            0
        } else {
            SHAPE_NO_LIGATURES
        };
        // Preserved code-like text in Chromium still kerns; only spacing opts out.
        debug_assert_eq!(flags & SHAPE_NO_KERNING, 0);
        let mut glyphs: Vec<Glyph> = Vec::new();
        let shaped = s.handle != 0 && fonts.shape(s.handle, text, flags, &mut glyphs).is_ok();
        if !shaped {
            glyphs = text
                .char_indices()
                .map(|(i, _)| Glyph {
                    gid: 0,
                    advance: 500,
                    cluster: i as u32,
                })
                .collect();
        }
        let scale = if shaped { s.scale } else { t.size / 1000.0 };
        for g in glyphs {
            let c = text
                .get(g.cluster as usize..)
                .and_then(|s| s.chars().next())
                .unwrap_or(' ');
            let hidden = is_ignorable(c);
            out.push(Shaped {
                font,
                gid: if hidden || !shaped { INVISIBLE } else { g.gid },
                cluster: base + g.cluster,
                advance: if hidden {
                    0.0
                } else {
                    f64::from(g.advance) * scale
                },
            });
        }
    }
}

fn is_missing(g: &Shaped, text: &str) -> bool {
    g.gid == 0
        && text
            .get(g.cluster as usize..)
            .and_then(|s| s.chars().next())
            .is_some_and(|c| !c.is_whitespace())
}

fn missing(glyphs: &[Shaped], text: &str) -> bool {
    glyphs.iter().any(|g| is_missing(g, text))
}
