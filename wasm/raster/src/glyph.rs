//! Glyph outlines, synthetic styles, and the coverage cache.

use std::collections::HashMap;
use std::rc::Rc;

use sho_gfx::display::{SYNTH_BOLD, SYNTH_OBLIQUE};
use sho_gfx::geom::Affine;
use sho_gfx::outline::Segment;
use sho_guest::dom_client::PeerResult;

use crate::path::{Path, flatten_cubic, flatten_quad};
use crate::pixel::{IRect, Mask, filled};

/// Glyphs larger than this in device pixels are drawn as paths.
const MAX_CACHED_PX: f32 = 128.0;
/// Largest cached coverage bitmap, guarding against outlines outside the em.
const MAX_MASK_AREA: usize = 1 << 18;
/// Cached bytes before the cache is dropped and rebuilt.
const MAX_CACHE_BYTES: usize = 16 << 20;
/// Horizontal subpixel positions per pixel.
const SUBPIXELS: f32 = 4.0;
/// Horizontal shear of a synthesized oblique face.
const SHEAR: f32 = 0.25;

/// Provides glyph geometry for font handles found in display lists.
pub trait OutlineSource {
    /// Font design units per em, or `None` for an unknown font.
    fn units_per_em(&mut self, font: i64) -> Option<f32>;
    /// Outline of `gid` in font units, y up, or `None` if it does not exist.
    fn outline(&mut self, font: i64, gid: u16) -> Option<Vec<Segment>>;
}

#[derive(Clone, Copy, PartialEq, Eq, Hash)]
struct Key {
    font: i64,
    gid: u16,
    synth: u8,
    sub: u8,
    /// Device pixels per em on each axis, as bits.
    size: (u32, u32),
}

/// Coverage and outline cache shared by successive renders.
#[derive(Default)]
pub struct GlyphCache {
    outlines: HashMap<(i64, u16), Option<Rc<[Segment]>>>,
    masks: HashMap<Key, Rc<Mask>>,
    bytes: usize,
}

/// How to paint one glyph.
pub enum Drawn {
    /// Coverage positioned relative to device pixel `(x, y)`.
    Mask(Rc<Mask>, i32, i32),
    Path(Path),
    /// The font has no such glyph.
    Missing,
}

/// Run-wide parameters.
#[derive(Clone, Copy)]
pub struct Run {
    pub font: i64,
    pub size: f32,
    pub synth: u32,
    pub units_per_em: f32,
}

impl GlyphCache {
    fn charge(&mut self, bytes: usize) {
        self.bytes += bytes;
        if self.bytes > MAX_CACHE_BYTES {
            self.outlines.clear();
            self.masks.clear();
            self.bytes = bytes;
        }
    }

    fn outline(
        &mut self,
        fonts: &mut impl OutlineSource,
        font: i64,
        gid: u16,
    ) -> Option<Rc<[Segment]>> {
        if let Some(o) = self.outlines.get(&(font, gid)) {
            return o.clone();
        }
        let o: Option<Rc<[Segment]>> = fonts.outline(font, gid).map(Rc::from);
        self.charge(64 + o.as_ref().map_or(0, |o| size_of_val(&**o)));
        self.outlines.insert((font, gid), o.clone());
        o
    }

    /// Resolves glyph `gid` with its baseline origin at `at` under `m`.
    pub fn glyph(
        &mut self,
        fonts: &mut impl OutlineSource,
        run: &Run,
        gid: u16,
        at: (f32, f32),
        m: &Affine,
    ) -> PeerResult<Drawn> {
        let shear = if run.synth & SYNTH_OBLIQUE != 0 {
            SHEAR
        } else {
            0.0
        };
        let bold = run.synth & SYNTH_BOLD != 0;
        let k = run.size / run.units_per_em;
        // Font space (y up) to device space, relative to the glyph origin.
        let local = Affine([m.0[0], m.0[1], m.0[2], m.0[3], 0.0, 0.0]).then_inner(&Affine([
            k,
            0.0,
            k * shear,
            -k,
            0.0,
            0.0,
        ]));
        let (ox, oy) = m.apply(at.0, at.1);
        let place = |x: f32, y: f32| Affine::translate(x, y).then_inner(&local);

        let size = (run.size * m.0[0], run.size * m.0[3]);
        let cached = m.is_scale_translate() && size.0.max(size.1) <= MAX_CACHED_PX;
        if !cached {
            return Ok(match self.outline(fonts, run.font, gid) {
                Some(o) => Drawn::Path(glyph_path(&o, &place(ox, oy), run.size, m, bold)),
                None => Drawn::Missing,
            });
        }
        // Subpixel in x, whole pixels in y, as Chromium positions text.
        let q = (ox * SUBPIXELS + 0.5).floor();
        let cell = (q / SUBPIXELS).floor();
        let sub = q - cell * SUBPIXELS;
        let (x, y) = (cell as i32, (oy + 0.5).floor() as i32);
        let key = Key {
            font: run.font,
            gid,
            synth: (run.synth & (SYNTH_BOLD | SYNTH_OBLIQUE)) as u8,
            sub: sub as u8,
            size: (size.0.to_bits(), size.1.to_bits()),
        };
        if let Some(mask) = self.masks.get(&key) {
            return Ok(Drawn::Mask(Rc::clone(mask), x, y));
        }
        let Some(o) = self.outline(fonts, run.font, gid) else {
            return Ok(Drawn::Missing);
        };
        let path = glyph_path(&o, &place(sub / SUBPIXELS, 0.0), run.size, m, bold);
        let rect = path.bounds();
        if rect.area() > MAX_MASK_AREA {
            let at = place(x as f32 + sub / SUBPIXELS, y as f32);
            return Ok(Drawn::Path(glyph_path(&o, &at, run.size, m, bold)));
        }
        let mask = Rc::new(rasterize(&path, rect)?);
        self.charge(64 + mask.data.len());
        self.masks.insert(key, Rc::clone(&mask));
        Ok(Drawn::Mask(mask, x, y))
    }
}

/// Renders the coverage of `path` over `rect`.
pub fn rasterize(path: &Path, rect: IRect) -> PeerResult<Mask> {
    let mut data = filled(rect.area(), 0)?;
    let mut row = vec![0; rect.width()];
    let mut scan = path.scan(&rect);
    for y in rect.y0..rect.y1 {
        let (range, _) = scan.row(y, &mut row);
        let start = rect.row(y, rect.x0, rect.x0).start;
        data[start + range.start..start + range.end].copy_from_slice(&row[range]);
    }
    Ok(Mask { rect, data })
}

fn glyph_path(segments: &[Segment], at: &Affine, size: f32, m: &Affine, bold: bool) -> Path {
    if bold {
        let [a, b, c, d, ..] = m.0;
        // Skia grows strokes by 1/24 em at 9px, easing to 1/32 em at 36px.
        let t = ((size - 9.0) / 27.0).clamp(0.0, 1.0);
        let extra = size * (1.0 / 24.0 + t * (1.0 / 32.0 - 1.0 / 24.0));
        return embolden(segments, at, 0.5 * extra * (a * d - b * c).abs().sqrt());
    }
    let mut p = Path::new(*at);
    for s in segments {
        match *s {
            Segment::Move(x, y) => p.move_to(x, y),
            Segment::Line(x, y) => p.line_to(x, y),
            Segment::Quad(a, b, x, y) => p.quad_to((a, b), (x, y)),
            Segment::Cubic(a, b, c, d, x, y) => p.cubic_to((a, b), (c, d), (x, y)),
        }
    }
    p.close();
    p
}

/// Moves every flattened contour outward by `by` device pixels.
fn embolden(segments: &[Segment], at: &Affine, by: f32) -> Path {
    let mut contours: Vec<Vec<(f32, f32)>> = Vec::new();
    for s in segments {
        if let Segment::Move(x, y) = *s {
            contours.push(vec![at.apply(x, y)]);
            continue;
        }
        let Some(c) = contours.last_mut() else {
            continue;
        };
        let from = c[c.len() - 1];
        match *s {
            Segment::Move(..) => {}
            Segment::Line(x, y) => c.push(at.apply(x, y)),
            Segment::Quad(a, b, x, y) => {
                flatten_quad([from, at.apply(a, b), at.apply(x, y)], |p| c.push(p));
            }
            Segment::Cubic(a, b, cx, d, x, y) => {
                let pts = [from, at.apply(a, b), at.apply(cx, d), at.apply(x, y)];
                flatten_cubic(pts, |p| c.push(p));
            }
        }
    }
    let mut area = 0.0;
    for c in &mut contours {
        c.dedup();
        while c.len() > 1 && c.first() == c.last() {
            c.pop();
        }
        for i in 0..c.len() {
            let (p, q) = (c[i], c[(i + 1) % c.len()]);
            area += p.0 * q.1 - q.0 * p.1;
        }
    }
    // Outer contours dominate the signed area and fix the outward direction;
    // counters wind the other way, so the same offset shrinks them.
    let by = if area < 0.0 { -by } else { by };
    let mut path = Path::new(Affine::IDENTITY);
    for c in contours.iter().filter(|c| c.len() > 2) {
        let n = c.len();
        let normal = |i: usize| {
            let (p, q) = (c[i % n], c[(i + 1) % n]);
            let (dx, dy) = (q.0 - p.0, q.1 - p.1);
            let l = dx.hypot(dy).max(f32::MIN_POSITIVE);
            (dy / l, -dx / l)
        };
        let moved: Vec<(f32, f32)> = (0..n)
            .map(|i| {
                let (a, b) = (normal(i + n - 1), normal(i));
                // Mitre join, limited where the outline doubles back.
                let k = by / (1.0 + a.0 * b.0 + a.1 * b.1).max(0.5);
                (c[i].0 + (a.0 + b.0) * k, c[i].1 + (a.1 + b.1) * k)
            })
            .collect();
        path.polygon(&moved);
    }
    path
}

#[cfg(test)]
mod tests {
    use super::embolden;
    use sho_gfx::geom::Affine;
    use sho_gfx::outline::Segment::{Line, Move};

    #[test]
    fn embolden_grows_strokes_and_shrinks_counters_for_either_winding() {
        let ring = [
            Move(0.0, 0.0),
            Line(20.0, 0.0),
            Line(20.0, 20.0),
            Line(0.0, 20.0),
            Move(5.0, 5.0),
            Line(5.0, 15.0),
            Line(15.0, 15.0),
            Line(15.0, 5.0),
        ];
        for flip in [1.0, -1.0] {
            let m = Affine([1.0, 0.0, 0.0, flip, 10.0, 30.0]);
            let p = embolden(&ring, &m, 1.0);
            let r = p.bounds();
            assert_eq!((r.width(), r.height()), (22, 22));
            let mask = super::rasterize(&p, r).unwrap();
            let row = &mask.data[11 * 22..12 * 22];
            let run = row.iter().take_while(|c| **c == 255).count();
            assert_eq!(run, 7, "5px stem grows by 1px on each side");
        }
    }
}
