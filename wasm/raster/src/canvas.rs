//! Display list execution onto a stack of premultiplied layers.

use std::rc::Rc;

use sho_gfx::arena::Arena;
use sho_gfx::color::Color;
use sho_gfx::display::{Command, Radii, Reader};
use sho_gfx::geom::{Affine, Rect};
use sho_guest::dom_client::{DomError, PeerResult};

use crate::border::Border;
use crate::glyph::{Drawn, GlyphCache, OutlineSource, Run, rasterize};
use crate::image::{Image, ImagePaint};
use crate::paint::{Gradient, Paint, blend_solid, solid};
use crate::path::{Path, fit_radii};
use crate::pixel::{IRect, Mask, Pixel, filled, mul8, paint_over, premultiply, scale};
use crate::shadow::{Shadow, reach};

/// Abstract work units (roughly pixels touched) allowed per render.
pub const MAX_WORK: u64 = 1 << 32;
/// Bytes of simultaneously live layers and clip masks.
const MAX_SCRATCH_BYTES: usize = 512 << 20;
/// Blurs below this CSS radius are drawn as sharp shapes.
const MIN_BLUR: f32 = 0.1;

#[derive(Clone, Default)]
struct Clip {
    rect: IRect,
    mask: Option<Rc<Mask>>,
}

struct Layer {
    rect: IRect,
    /// Allocated on first use so unused layers cost nothing.
    pixels: Vec<Pixel>,
    /// Rows that have been painted.
    dirty: (i32, i32),
}

enum Scope {
    Clip { saved: Clip, bytes: usize },
    Layer { saved: Clip, alpha: u8 },
    Transform(Affine),
}

/// Everything one render reads or updates besides the canvas itself.
pub struct Resources<'a, F> {
    pub images: &'a Arena<Rc<Image>>,
    pub glyphs: &'a mut GlyphCache,
    pub fonts: &'a mut F,
}

pub struct Canvas {
    layers: Vec<Layer>,
    scopes: Vec<Scope>,
    clip: Clip,
    transform: Affine,
    work: u64,
    scratch_bytes: usize,
    cov: Vec<u8>,
    row: Vec<u32>,
    /// Commands that could not be fully painted because a font, glyph, or
    /// image handle was unknown.
    pub missing: u32,
}

impl Canvas {
    pub fn new(tile: IRect, scale: f32, background: Color) -> PeerResult<Self> {
        let background = premultiply(background).to_le_bytes();
        Ok(Self {
            layers: vec![Layer {
                rect: tile,
                pixels: filled(tile.area(), background)?,
                dirty: (tile.y0, tile.y1),
            }],
            scopes: Vec::new(),
            clip: Clip {
                rect: tile,
                mask: None,
            },
            transform: Affine::scale(scale, scale),
            work: MAX_WORK,
            scratch_bytes: 0,
            cov: vec![0; tile.width()],
            row: vec![0; tile.width()],
            missing: 0,
        })
    }

    /// The finished premultiplied pixels.
    pub fn finish(mut self) -> Vec<Pixel> {
        self.layers.swap_remove(0).pixels
    }

    fn charge(&mut self, units: u64) -> PeerResult<()> {
        self.work = self.work.checked_sub(units).ok_or(DomError::Limit)?;
        Ok(())
    }

    fn reserve(&mut self, bytes: usize) -> PeerResult<()> {
        self.scratch_bytes += bytes;
        if self.scratch_bytes > MAX_SCRATCH_BYTES {
            return Err(DomError::Limit);
        }
        Ok(())
    }

    /// Runs a whole display list.
    pub fn run<F: OutlineSource>(&mut self, list: &[u8], res: &mut Resources<F>) -> PeerResult<()> {
        for cmd in Reader::new(list) {
            self.charge(1)?;
            self.execute(cmd.map_err(|_| DomError::Invalid)?, res)?;
        }
        Ok(())
    }

    fn execute<F: OutlineSource>(
        &mut self,
        cmd: Command,
        res: &mut Resources<F>,
    ) -> PeerResult<()> {
        match cmd {
            Command::Fill { rect, radii, color } => {
                if color.alpha() != 0 {
                    self.draw(&self.shape(&rect, &radii), &mut solid(color))?;
                }
            }
            Command::Border {
                rect,
                radii,
                widths,
                colors,
                styles,
            } => {
                let border = Border {
                    rect,
                    radii,
                    widths: widths.map(|w| w.max(0.0)),
                    colors,
                    styles,
                };
                if !rect.is_empty() {
                    let m = self.transform;
                    border.paint(&m, |path, paint| {
                        let area = path.bounds().intersect(&self.clip.rect);
                        if area.is_empty() {
                            return Ok(());
                        }
                        self.draw(path, &mut paint(&area))
                    })?;
                }
            }
            Command::Gradient {
                rect,
                radii,
                p0,
                p1,
                stops,
            } => {
                if let Some(inverse) = self.transform.invert() {
                    let g = Gradient::new(p0, p1, &stops, &inverse);
                    self.draw(&self.shape(&rect, &radii), &mut Paint::Gradient(g))?;
                }
            }
            Command::Shadow {
                rect,
                radii,
                hole,
                hole_radii,
                blur,
                inset,
                color,
            } => self.shadow((rect, radii), (hole, hole_radii), blur, inset, color)?,
            Command::Glyphs {
                font,
                size,
                synth,
                color,
                glyphs,
            } => {
                let Some(units_per_em) = res.fonts.units_per_em(font).filter(|u| *u > 0.0) else {
                    self.missing += 1;
                    return Ok(());
                };
                if size <= 0.0 || color.alpha() == 0 || self.clip.rect.is_empty() {
                    return Ok(());
                }
                let run = Run {
                    font,
                    size,
                    synth,
                    units_per_em,
                };
                let color = premultiply(color);
                let mut complete = true;
                for g in glyphs {
                    self.charge(16)?;
                    let m = self.transform;
                    match res.glyphs.glyph(res.fonts, &run, g.gid, (g.x, g.y), &m)? {
                        Drawn::Mask(mask, x, y) => self.draw_mask(&mask, x, y, color)?,
                        Drawn::Path(path) => self.draw(&path, &mut Paint::Solid(color))?,
                        Drawn::Missing => complete = false,
                    }
                }
                self.missing += u32::from(!complete);
            }
            Command::Image { image, src, dst } => {
                let Some(image) = res.images.get(image) else {
                    self.missing += 1;
                    return Ok(());
                };
                let path = self.shape(&dst, &[0.0; 8]);
                let area = path.bounds().intersect(&self.clip.rect);
                if area.is_empty() {
                    return Ok(());
                }
                if let Some((paint, reads)) =
                    ImagePaint::new(image, &src, &dst, &self.transform, &area)
                {
                    self.charge(reads)?;
                    self.draw(&path, &mut Paint::Image(Box::new(paint)))?;
                }
            }
            Command::PushClip { rect, radii } => self.push_clip(&rect, &radii)?,
            Command::PushLayer { opacity } => {
                let saved = self.clip.clone();
                let alpha = (opacity.clamp(0.0, 1.0) * 255.0).round() as u8;
                if alpha == 0 {
                    self.clip = Clip::default();
                }
                if alpha == 0 || alpha == 255 {
                    // Nothing to composite: paint straight through, or not at all.
                    self.scopes.push(Scope::Clip { saved, bytes: 0 });
                } else {
                    // The clip applies once, when the layer is composited.
                    self.clip.mask = None;
                    let rect = self.clip.rect;
                    self.layers.push(Layer {
                        rect,
                        pixels: Vec::new(),
                        dirty: (i32::MAX, i32::MIN),
                    });
                    self.scopes.push(Scope::Layer { saved, alpha });
                }
            }
            Command::PushTransform(m) => {
                self.scopes.push(Scope::Transform(self.transform));
                self.transform = self.transform.then_inner(&m);
            }
            Command::Pop => self.pop()?,
        }
        Ok(())
    }

    fn shape(&self, rect: &Rect, radii: &Radii) -> Path {
        let mut p = Path::new(self.transform);
        if !rect.is_empty() {
            p.round_rect(rect, &fit_radii(rect, radii), false);
        }
        p
    }

    fn push_clip(&mut self, rect: &Rect, radii: &Radii) -> PeerResult<()> {
        let path = self.shape(rect, radii);
        let area = path.bounds().intersect(&self.clip.rect);
        let saved = self.clip.clone();
        let mut bytes = 0;
        self.clip.rect = area;
        if area.is_empty() {
            self.clip = Clip::default();
        } else if path.as_pixel_rect().is_none() {
            bytes = area.area();
            self.charge(bytes as u64)?;
            self.reserve(bytes)?;
            let mut mask = rasterize(&path, area)?;
            if let Some(outer) = &saved.mask {
                mask.intersect(outer);
            }
            self.clip.mask = Some(Rc::new(mask));
        }
        self.scopes.push(Scope::Clip { saved, bytes });
        Ok(())
    }

    fn pop(&mut self) -> PeerResult<()> {
        match self.scopes.pop().ok_or(DomError::Invalid)? {
            Scope::Transform(m) => self.transform = m,
            Scope::Clip { saved, bytes } => {
                self.clip = saved;
                self.scratch_bytes -= bytes;
            }
            Scope::Layer { saved, alpha } => {
                self.clip = saved;
                let layer = self.layers.pop().ok_or(DomError::Invalid)?;
                if !layer.pixels.is_empty() {
                    self.scratch_bytes -= layer.pixels.len() * 4;
                    self.composite(&layer, alpha)?;
                }
            }
        }
        Ok(())
    }

    fn composite(&mut self, layer: &Layer, alpha: u8) -> PeerResult<()> {
        let (y0, y1) = layer.dirty;
        let r = layer.rect;
        self.charge((y1 - y0) as u64 * r.width() as u64)?;
        let mask = self.clip.mask.clone();
        let target = self.target((y0, y1))?;
        for y in y0..y1 {
            let src = &layer.pixels[r.row(y, r.x0, r.x1)];
            let dst = &mut target.pixels[target.rect.row(y, r.x0, r.x1)];
            let clip = mask.as_ref().map(|m| &m.data[m.rect.row(y, r.x0, r.x1)]);
            for (i, (d, s)) in dst.iter_mut().zip(src).enumerate() {
                if *s != [0; 4] {
                    let a = clip.map_or(alpha, |c| mul8(alpha, c[i]));
                    paint_over(d, scale(u32::from_le_bytes(*s), a));
                }
            }
        }
        Ok(())
    }

    /// The layer being painted, allocated and marked dirty over `rows`.
    fn target(&mut self, rows: (i32, i32)) -> PeerResult<&mut Layer> {
        let top = self.layers.len() - 1;
        if self.layers[top].pixels.is_empty() {
            let area = self.layers[top].rect.area();
            self.reserve(area * 4)?;
            self.charge(area as u64)?;
            self.layers[top].pixels = filled(area, [0; 4])?;
        }
        let layer = &mut self.layers[top];
        layer.dirty = (layer.dirty.0.min(rows.0), layer.dirty.1.max(rows.1));
        Ok(layer)
    }

    /// Fills `path` with `paint` through the current clip.
    fn draw(&mut self, path: &Path, paint: &mut Paint) -> PeerResult<()> {
        let area = path.bounds().intersect(&self.clip.rect);
        if area.is_empty() {
            return Ok(());
        }
        self.charge(64 + path.len() as u64 + area.area() as u64 * paint.cost())?;
        let mask = self.clip.mask.clone();
        if let (Paint::Solid(color), None, Some(_)) = (&*paint, &mask, path.as_pixel_rect()) {
            let color = *color;
            let target = self.target((area.y0, area.y1))?;
            for y in area.y0..area.y1 {
                let dst = &mut target.pixels[target.rect.row(y, area.x0, area.x1)];
                if color >> 24 == 255 {
                    dst.fill(color.to_le_bytes());
                } else {
                    dst.iter_mut().for_each(|d| paint_over(d, color));
                }
            }
            return Ok(());
        }
        let mut scan = path.scan(&area);
        let (mut cov, mut row) = (std::mem::take(&mut self.cov), std::mem::take(&mut self.row));
        let mut left = self.work;
        let target = self.target((area.y0, area.y1))?;
        for y in area.y0..area.y1 {
            let (range, n) = scan.row(y, &mut cov[..area.width()]);
            left = left.checked_sub(n).ok_or(DomError::Limit)?;
            if range.is_empty() {
                continue;
            }
            let (x0, x1) = (area.x0 + range.start as i32, area.x0 + range.end as i32);
            let dst = &mut target.pixels[target.rect.row(y, x0, x1)];
            paint.blend((x0, y), &mut cov[range], mask.as_deref(), dst, &mut row);
        }
        (self.cov, self.row, self.work) = (cov, row, left);
        Ok(())
    }

    /// Paints glyph coverage offset by whole pixels.
    fn draw_mask(&mut self, mask: &Mask, dx: i32, dy: i32, color: u32) -> PeerResult<()> {
        let r = mask.rect;
        let area = IRect {
            x0: r.x0.saturating_add(dx),
            y0: r.y0.saturating_add(dy),
            x1: r.x1.saturating_add(dx),
            y1: r.y1.saturating_add(dy),
        }
        .intersect(&self.clip.rect);
        if area.is_empty() {
            return Ok(());
        }
        self.charge(area.area() as u64)?;
        let clip = self.clip.mask.clone();
        let mut cov = std::mem::take(&mut self.cov);
        let target = self.target((area.y0, area.y1))?;
        for y in area.y0..area.y1 {
            let src = &mask.data[r.row(y - dy, area.x0 - dx, area.x1 - dx)];
            let dst = &mut target.pixels[target.rect.row(y, area.x0, area.x1)];
            if let Some(m) = &clip {
                let row = &m.data[m.rect.row(y, area.x0, area.x1)];
                for ((c, s), k) in cov.iter_mut().zip(src).zip(row) {
                    *c = mul8(*s, *k);
                }
                blend_solid(color, &cov[..src.len()], dst);
            } else {
                blend_solid(color, src, dst);
            }
        }
        self.cov = cov;
        Ok(())
    }

    fn shadow(
        &mut self,
        (rect, radii): (Rect, Radii),
        (hole, hole_radii): (Rect, Radii),
        blur: f32,
        inset: bool,
        color: Color,
    ) -> PeerResult<()> {
        if color.alpha() == 0 || (rect.is_empty() && !inset) {
            return Ok(());
        }
        let Some(inverse) = self.transform.invert() else {
            return Ok(());
        };
        let sharp = blur < MIN_BLUR;
        let radii = fit_radii(&rect, &radii);
        let mut inner = Path::new(self.transform);
        if !hole.is_empty() {
            inner.round_rect(&hole, &fit_radii(&hole, &hole_radii), !inset);
        }
        let mut shape = Path::new(self.transform);
        if !rect.is_empty() {
            shape.round_rect(&rect, &radii, inset);
        }
        // Paint one contour cut out of a frame that strictly contains both.
        let frame = |path: &mut Path, of: &Rect| {
            path.round_rect(&of.inset([-2.0; 4]), &[0.0; 8], false);
        };
        let paint = |inset| {
            let s = Shadow::new(&rect, &radii, blur, inset, inverse);
            Paint::Shadow(premultiply(color), Box::new(s))
        };
        match (inset, sharp) {
            (true, true) => {
                frame(&mut shape, &rect.union(&hole));
                self.draw_through(&shape, &inner, &mut solid(color))
            }
            (true, false) => self.draw(&inner, &mut paint(true)),
            (false, true) => {
                frame(&mut inner, &rect.union(&hole));
                self.draw_through(&shape, &inner, &mut solid(color))
            }
            (false, false) => {
                let bounds = rect.inset([-reach(blur); 4]);
                frame(&mut inner, &bounds.union(&hole));
                self.draw_through(&self.shape(&bounds, &[0.0; 8]), &inner, &mut paint(false))
            }
        }
    }

    /// Draws `path` with coverage additionally multiplied by `through`.
    fn draw_through(&mut self, path: &Path, through: &Path, paint: &mut Paint) -> PeerResult<()> {
        let area = path.bounds().intersect(&self.clip.rect);
        if area.is_empty() {
            return Ok(());
        }
        let bytes = area.area();
        self.charge(bytes as u64)?;
        self.reserve(bytes)?;
        let mut mask = rasterize(through, area)?;
        if let Some(outer) = &self.clip.mask {
            mask.intersect(outer);
        }
        let clip = Clip {
            rect: area,
            mask: Some(Rc::new(mask)),
        };
        let saved = std::mem::replace(&mut self.clip, clip);
        self.draw(path, paint)?;
        self.clip = saved;
        self.scratch_bytes -= bytes;
        Ok(())
    }
}
