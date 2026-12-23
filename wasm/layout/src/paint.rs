//! Display list generation from a placed scene.

use std::collections::HashMap;

use sho_gfx::color::Color;
use sho_gfx::display::{
    Command, LineStyle, MAX_BYTES, MAX_DEPTH, MAX_STOPS, PlacedGlyph, Radii, Writer,
};
use sho_gfx::geom::Rect;
use sho_guest::dom_client::{DomError, PeerResult};

use crate::engine::{Bullet, Frag, FragKind};
use crate::fonts::FontSet;
use crate::inline::TextRun;
use crate::scene::{NodeIx, Scene, Step, escaped_opacity, inner_radii, px_rect, radii, snap};
use crate::style::{Display, ObjectFit, Style};
use crate::tree::{BoxNode, Control, Kind, Natural, Tree};
use crate::unit::{Au, Sides};
use crate::value::{Area, Background, BackgroundSize, Direction, Gradient, Image};

/// Most tiles painted for one background layer.
const MAX_TILES: f32 = 65_536.0;
/// Gradient stops lie within this many gradient lengths of the box.
const STOP_RANGE: f64 = 1e6;
const ACCENT: Color = Color::rgba(0, 117, 255, 255);
const CONTROL_GRAY: Color = Color::rgba(118, 118, 118, 255);

/// Everything painting reads.
pub struct Input<'a> {
    pub scene: &'a Scene,
    pub tree: &'a Tree,
    pub fonts: &'a FontSet,
    /// Background images by URL.
    pub images: &'a HashMap<String, Natural>,
}

/// Clip and context currently open in the output.
#[derive(Clone, Copy, PartialEq)]
enum Open {
    Clip(usize),
    /// Context node and the number of pushes it made.
    Context(NodeIx, usize),
}

struct Painter<'a> {
    input: &'a Input<'a>,
    out: Writer,
    stack: Vec<Open>,
    depth: usize,
}

/// Encodes the scene as a display list.
pub fn paint(input: &Input<'_>) -> PeerResult<Vec<u8>> {
    let mut p = Painter {
        input,
        out: Writer::default(),
        stack: Vec::new(),
        depth: 0,
    };
    p.canvas();
    let mut skip: Option<NodeIx> = None;
    for step in input.scene.order(input.tree) {
        match step {
            Step::Enter(ix) if skip.is_none() => {
                if !p.enter(ix) {
                    skip = Some(ix);
                }
            }
            Step::Leave(ix) => {
                if skip == Some(ix) {
                    skip = None;
                } else if skip.is_none() {
                    p.leave(ix);
                }
            }
            Step::Box(ix) if skip.is_none() && ix != 0 => p.decorations(ix),
            Step::Text(ix) if skip.is_none() => p.text(ix),
            _ => {}
        }
        if p.full() {
            return Err(DomError::Limit);
        }
    }
    p.close_to(0);
    Ok(p.out.bytes)
}

impl Painter<'_> {
    /// Whether the list reached the size its reader accepts.
    fn full(&self) -> bool {
        self.out.bytes.len() > MAX_BYTES
    }

    fn pop(&mut self) {
        self.out.push(&Command::Pop);
        self.depth -= 1;
    }

    fn close_to(&mut self, len: usize) {
        while self.stack.len() > len {
            let n = match self.stack.pop() {
                Some(Open::Context(_, n)) => n,
                Some(Open::Clip(_)) => 1,
                None => return,
            };
            for _ in 0..n {
                self.pop();
            }
        }
    }

    /// Adjusts open clips to exactly the chain ending at `clip`.
    fn sync(&mut self, clip: usize) {
        let base = self
            .stack
            .iter()
            .rposition(|o| matches!(o, Open::Context(..)))
            .map_or(0, |i| i + 1);
        // Clips outside the current context are already in effect.
        let mut chain = Vec::new();
        let mut at = clip;
        while at != 0 && !self.stack[..base].contains(&Open::Clip(at)) {
            chain.push(at);
            at = self.input.scene.clips[at - 1].parent;
        }
        chain.reverse();
        let open = &self.stack[base..];
        let same = open
            .iter()
            .zip(&chain)
            .take_while(|(o, c)| **o == Open::Clip(**c))
            .count();
        self.close_to(base + same);
        for &c in &chain[same..] {
            // Too deep to express: painting less is safer than painting more.
            if self.depth + 1 >= MAX_DEPTH {
                break;
            }
            let c_ref = &self.input.scene.clips[c - 1];
            let clip = Command::PushClip {
                rect: snap(c_ref.rect),
                radii: c_ref.radii,
            };
            if !self.out.push(&clip) {
                break;
            }
            self.depth += 1;
            self.stack.push(Open::Clip(c));
        }
    }

    /// Opens the effects of a stacking context, or returns false when nothing
    /// in it can be visible.
    fn enter(&mut self, ix: NodeIx) -> bool {
        let scene = self.input.scene;
        let n = &scene.nodes[ix];
        let style = &self.input.tree.boxes[n.frag.id].style;
        if ix == 0 {
            return true;
        }
        let opacity = style.opacity * escaped_opacity(scene, self.input.tree, ix);
        let parent_space = scene.nodes[n.parent].space;
        if opacity <= 0.0 || self.depth + 3 >= MAX_DEPTH {
            return false;
        }
        self.sync(n.clip);
        let mut pushes = 0;
        if n.space != parent_space {
            let Some(outer) = scene.spaces[parent_space].invert() else {
                return false;
            };
            let local = outer.then_inner(&scene.spaces[n.space]);
            // A transform too extreme to express hides its box.
            if !self.out.push(&Command::PushTransform(local)) {
                return false;
            }
            pushes += 1;
        }
        if opacity < 1.0 && self.out.push(&Command::PushLayer { opacity }) {
            pushes += 1;
        }
        self.depth += pushes;
        self.stack.push(Open::Context(ix, pushes));
        true
    }

    fn leave(&mut self, ix: NodeIx) {
        let at = self
            .stack
            .iter()
            .rposition(|o| matches!(o, Open::Context(n, _) if *n == ix));
        if let Some(at) = at {
            self.close_to(at);
        }
    }

    /// Paints the root background over the whole canvas.
    fn canvas(&mut self) {
        let Some(owner) = self.canvas_owner() else {
            return;
        };
        let scene = self.input.scene;
        let n = &scene.nodes[owner];
        let view = &scene.nodes[0];
        let area = snap(px_rect(
            Au::ZERO,
            Au::ZERO,
            view.extent.0.max(view.frag.w),
            view.extent.1.max(view.frag.h),
        ));
        let style = &self.input.tree.boxes[n.frag.id].style;
        self.fill(area, &[0.0; 8], style.background);
        let root = scene.nodes[0].children.first().copied().unwrap_or(owner);
        let r = &scene.nodes[root];
        let origin = snap(px_rect(r.x, r.y, r.frag.w, r.frag.h));
        for layer in style.rare.backgrounds.iter().rev() {
            self.layer(layer, &origin, &area, &[0.0; 8]);
        }
    }

    /// Root element, or `<body>` when the root has no background.
    fn canvas_owner(&self) -> Option<NodeIx> {
        let scene = self.input.scene;
        let root = *scene.nodes.first()?.children.first()?;
        let has = |ix: NodeIx| {
            let s = &self.input.tree.boxes[scene.nodes[ix].frag.id].style;
            s.background.alpha() > 0 || s.rare.backgrounds.iter().any(|b| b.image.is_some())
        };
        if has(root) {
            return Some(root);
        }
        let body = self.input.tree.body?;
        let ix = *scene.nodes[root]
            .children
            .iter()
            .find(|&&c| scene.nodes[c].frag.id == body)?;
        has(ix).then_some(ix)
    }

    fn fill(&mut self, rect: Rect, radii: &Radii, color: Color) {
        if color.alpha() > 0 && !rect.is_empty() {
            self.out.push(&Command::Fill {
                rect,
                radii: *radii,
                color,
            });
        }
    }

    /// Shadows, backgrounds, borders, replaced content, and outline.
    fn decorations(&mut self, ix: NodeIx) {
        let scene = self.input.scene;
        let n = &scene.nodes[ix];
        let node = &self.input.tree.boxes[n.frag.id];
        let style = &*node.style;
        let frag = &*n.frag;
        if !style.text.visible {
            return;
        }
        let hides = node.display == Display::Cell
            && style.text.hide_empty_cells
            && !style.text.collapse_borders
            && frag.children.is_empty();
        if hides {
            return;
        }
        self.sync(n.clip);
        let (above, below) = frag.undecorated;
        let (y, h) = (n.y + above, frag.h - above - below);
        let rect = snap(px_rect(n.x, y, frag.w, h));
        let mut corners = radii(style, frag.w, h);
        let native = is_native(node);
        if native {
            corners = [2.0; 8];
        }
        if let FragKind::Inline { first, last } = frag.kind {
            if !first {
                (corners[0], corners[1], corners[6], corners[7]) = (0.0, 0.0, 0.0, 0.0);
            }
            if !last {
                (corners[2], corners[3], corners[4], corners[5]) = (0.0, 0.0, 0.0, 0.0);
            }
        }
        for s in style.rare.shadows.iter().rev().filter(|s| !s.inset) {
            let color = s.color.unwrap_or(style.text.color);
            self.shadow(&rect, &corners, s, color);
        }
        if self.canvas_owner() != Some(ix) {
            self.background(style, frag, &rect, &corners);
        }
        let inside = rect.inset(frag.border.px());
        let inside_radii = inner_radii(&corners, &frag.border);
        for s in style.rare.shadows.iter().rev().filter(|s| s.inset) {
            let color = s.color.unwrap_or(style.text.color);
            self.shadow(&inside, &inside_radii, s, color);
        }
        if native {
            self.out.push(&Command::Border {
                rect,
                radii: corners,
                widths: [1.0; 4],
                colors: [CONTROL_GRAY; 4],
                styles: [LineStyle::Solid; 4],
            });
        } else if frag.collapsed.is_some() {
            // Each cell owns half of a shared line but paints all of it, since
            // halves would fall between pixels.
            let half = frag.border.px();
            let lines = px_rect(n.x, n.y, frag.w, frag.h).inset(half.map(|w| -w));
            self.border(style, frag, &snap(lines), &corners);
        } else {
            self.sided_border(ix, style, frag, &rect, &corners);
        }
        if let Some(Control::Check { radio, checked }) = node.control {
            self.check(&rect, radio, checked);
        }
        if let Kind::Replaced(natural) = &node.kind {
            self.replaced(style, frag, natural, &rect, &corners);
        }
        if let Some((width, line, color)) = &style.rare.outline
            && *line != LineStyle::None
            && *width > Au::ZERO
        {
            let out = (*width + style.rare.outline_offset).to_f32();
            let grown = rect.inset([-out; 4]);
            let round = corners.map(|r| if r > 0.0 { r + out } else { 0.0 });
            self.out.push(&Command::Border {
                rect: grown,
                radii: round,
                widths: [width.to_f32(); 4],
                colors: [color.unwrap_or(style.text.color); 4],
                styles: [*line; 4],
            });
        }
    }

    /// Paints a checkbox or radio button.
    fn check(&mut self, rect: &Rect, radio: bool, checked: bool) {
        let round = |r: &Rect| [if radio { r.w.min(r.h) / 2.0 } else { 2.0 }; 8];
        let ring = if checked { ACCENT } else { CONTROL_GRAY };
        let inner = rect.inset([1.0; 4]);
        self.fill(*rect, &round(rect), ring);
        self.fill(inner, &round(&inner), Color::WHITE);
        if checked {
            let mark = rect.inset([rect.w.min(rect.h) * 0.23; 4]);
            self.fill(mark, &if radio { round(&mark) } else { [0.0; 8] }, ACCENT);
        }
    }

    fn shadow(&mut self, rect: &Rect, radii: &Radii, s: &crate::value::Shadow, color: Color) {
        if color.alpha() == 0 {
            return;
        }
        // Inset shadows are the area around a shrunken hole.
        let spread = if s.inset { s.spread } else { -s.spread };
        let mut shape = rect.inset([spread; 4]);
        (shape.x, shape.y) = (shape.x + s.x, shape.y + s.y);
        self.out.push(&Command::Shadow {
            rect: shape,
            radii: radii.map(|r| if r > 0.0 { (r - spread).max(0.0) } else { 0.0 }),
            hole: *rect,
            hole_radii: *radii,
            blur: s.blur,
            inset: s.inset,
            color,
        });
    }

    /// Paints the border, leaving a gap where a fieldset's legend sits.
    fn sided_border(&mut self, ix: NodeIx, style: &Style, frag: &Frag, rect: &Rect, radii: &Radii) {
        let scene = self.input.scene;
        let legend = self.input.tree.boxes[frag.id].legend.and_then(|l| {
            let children = &scene.nodes[ix].children;
            children.iter().find(|&&c| scene.nodes[c].frag.id == l)
        });
        let Some(&legend) = legend.filter(|_| self.depth + 1 < MAX_DEPTH) else {
            self.border(style, frag, rect, radii);
            return;
        };
        let l = &scene.nodes[legend];
        let gap = snap(px_rect(l.x, l.y, l.frag.w, l.frag.h));
        let below = gap.bottom().max(rect.y);
        let tall = rect.bottom() - rect.y;
        for part in [
            Rect::new(rect.x, rect.y, gap.x - rect.x, tall),
            Rect::new(gap.right(), rect.y, rect.right() - gap.right(), tall),
            Rect::new(gap.x, below, gap.w, rect.bottom() - below),
        ] {
            let clip = Command::PushClip {
                rect: part,
                radii: [0.0; 8],
            };
            if !part.is_empty() && self.out.push(&clip) {
                self.border(style, frag, rect, radii);
                self.out.push(&Command::Pop);
            }
        }
    }

    fn border(&mut self, style: &Style, frag: &Frag, rect: &Rect, radii: &Radii) {
        if frag.border == Sides::ZERO {
            return;
        }
        let (styles, colors) = match &frag.collapsed {
            Some(w) => (w.each_ref().map(|w| w.0), w.each_ref().map(|w| w.1)),
            None => (
                style.border_style,
                style.border_color.map(|c| c.unwrap_or(style.text.color)),
            ),
        };
        let collapsed_table = matches!(
            self.input.tree.boxes[frag.id].display,
            Display::Table | Display::InlineTable
        ) && style.text.collapse_borders;
        // Cells already painted the shared border.
        if collapsed_table || colors.iter().all(|c| c.alpha() == 0) {
            return;
        }
        let mut widths = frag.border.px();
        if frag.collapsed.is_some() {
            widths = widths.map(|w| w * 2.0);
        }
        self.out.push(&Command::Border {
            rect: *rect,
            radii: *radii,
            widths,
            colors,
            styles,
        });
    }

    fn background(&mut self, style: &Style, frag: &Frag, rect: &Rect, radii: &Radii) {
        let area = |a: Area| match a {
            Area::Border => (*rect, *radii),
            Area::Padding => (
                rect.inset(frag.border.px()),
                inner_radii(radii, &frag.border),
            ),
            Area::Content => {
                let edges = frag.border + frag.padding;
                (rect.inset(edges.px()), inner_radii(radii, &edges))
            }
        };
        let layers = &style.rare.backgrounds;
        let (clip, clip_radii) = area(layers.last().map_or(Area::Border, |b| b.clip));
        self.fill(clip, &clip_radii, style.background);
        for layer in layers.iter().rev() {
            let (origin, _) = area(layer.origin);
            let (clip, clip_radii) = area(layer.clip);
            self.layer(layer, &origin, &clip, &clip_radii);
        }
    }

    /// Paints one background image layer positioned in `origin`.
    fn layer(&mut self, layer: &Background, origin: &Rect, clip: &Rect, radii: &Radii) {
        let Some(image) = &layer.image else { return };
        let natural = match image {
            Image::Url(url) => match self.input.images.get(url) {
                Some(n) if n.image != 0 => Some(*n),
                _ => return,
            },
            Image::Linear(_) => None,
        };
        if clip.is_empty() || origin.is_empty() {
            return;
        }
        let size = natural.and_then(|n| Some((n.width? as f32, n.height? as f32)));
        let (w, h) = match (&layer.size, size) {
            (BackgroundSize::Auto, Some(s)) => s,
            (BackgroundSize::Cover, Some((w, h))) => {
                let k = (origin.w / w).max(origin.h / h);
                (w * k, h * k)
            }
            (BackgroundSize::Contain, Some((w, h))) => {
                let k = (origin.w / w).min(origin.h / h);
                (w * k, h * k)
            }
            (BackgroundSize::Exact(x, y), size) => {
                let x = x.as_ref().map(|c| c.resolve(f64::from(origin.w)) as f32);
                let y = y.as_ref().map(|c| c.resolve(f64::from(origin.h)) as f32);
                match (x, y, size) {
                    (Some(x), Some(y), _) => (x, y),
                    (Some(x), None, Some((w, h))) => (x, x * h / w),
                    (None, Some(y), Some((w, h))) => (y * w / h, y),
                    (None, None, Some(s)) => s,
                    (x, y, None) => (x.unwrap_or(origin.w), y.unwrap_or(origin.h)),
                }
            }
            (_, None) => (origin.w, origin.h),
        };
        if !(w > 0.0 && h > 0.0) {
            return;
        }
        let at = |c: &sho_gfx::calc::Calc, room: f32| c.resolve(f64::from(room)) as f32;
        let x0 = origin.x + at(&layer.position[0], origin.w - w);
        let y0 = origin.y + at(&layer.position[1], origin.h - h);
        // First tile and count on one axis so that tiles cover the clip.
        let axis = |repeat: bool, at: f32, size: f32, lo: f32, hi: f32| {
            if repeat {
                let first = at + ((lo - at) / size).floor() * size;
                (first, ((hi - first) / size).ceil().max(0.0))
            } else {
                (at, 1.0)
            }
        };
        let (fx, nx) = axis(layer.repeat[0], x0, w, clip.x, clip.right());
        let (fy, ny) = axis(layer.repeat[1], y0, h, clip.y, clip.bottom());
        if nx * ny > MAX_TILES || self.depth + 1 >= MAX_DEPTH {
            return;
        }
        let covered = Rect::new(fx, fy, w * nx, h * ny);
        let single = nx * ny == 1.0 && covered == *clip;
        let clipped = Command::PushClip {
            rect: *clip,
            radii: *radii,
        };
        if !single && !self.out.push(&clipped) {
            return;
        }
        let tile_radii = if single { *radii } else { [0.0; 8] };
        for row in 0..ny as u32 {
            for col in 0..nx as u32 {
                if self.full() {
                    break;
                }
                let tile = Rect::new(fx + col as f32 * w, fy + row as f32 * h, w, h);
                match image {
                    Image::Linear(g) => self.gradient(g, tile, &tile_radii),
                    Image::Url(_) => {
                        if let (Some(n), Some((iw, ih))) = (natural, size) {
                            self.out.push(&Command::Image {
                                image: n.image,
                                src: Rect::new(0.0, 0.0, iw, ih),
                                dst: tile,
                            });
                        }
                    }
                }
            }
        }
        if !single {
            self.out.push(&Command::Pop);
        }
    }

    fn gradient(&mut self, g: &Gradient, rect: Rect, radii: &Radii) {
        let (w, h) = (f64::from(rect.w), f64::from(rect.h));
        let (dx, dy) = match g.direction {
            Direction::Angle(a) => (a.sin(), -a.cos()),
            // The 50% line passes through the two neighboring corners.
            Direction::Corner(x, y) => {
                let len = w.hypot(h);
                (x * h / len, y * w / len)
            }
        };
        let length = (w * dx).abs() + (h * dy).abs();
        let stops = &g.stops[..g.stops.len().min(MAX_STOPS)];
        let mut at: Vec<Option<f64>> = stops
            .iter()
            .map(|(p, _)| {
                p.as_ref()
                    .map(|c| c.resolve(length) / length.max(f64::MIN_POSITIVE))
                    .map(|p| p.clamp(-STOP_RANGE, STOP_RANGE))
            })
            .collect();
        if let [first, .., last] = &mut at[..] {
            first.get_or_insert(0.0);
            last.get_or_insert(1.0);
        }
        // Positions never decrease; missing ones spread evenly.
        let mut high = f64::MIN;
        for p in at.iter_mut().flatten() {
            *p = p.max(high);
            high = *p;
        }
        let mut positions = Vec::with_capacity(at.len());
        for i in 0..at.len() {
            positions.push(match at[i] {
                Some(p) => p,
                None => {
                    let prev = i - 1;
                    let next = (i..at.len()).find(|&j| at[j].is_some()).unwrap_or(prev);
                    let (a, b): (f64, f64) = (positions[prev], at[next].unwrap_or(1.0));
                    a + (b - a) / (next - prev).max(1) as f64
                }
            });
        }
        let (cx, cy) = (f64::from(rect.x) + w / 2.0, f64::from(rect.y) + h / 2.0);
        let half = length / 2.0;
        self.out.push(&Command::Gradient {
            rect,
            radii: *radii,
            p0: ((cx - dx * half) as f32, (cy - dy * half) as f32),
            p1: ((cx + dx * half) as f32, (cy + dy * half) as f32),
            stops: positions
                .iter()
                .zip(stops)
                .map(|(p, (_, c))| (*p as f32, *c))
                .collect(),
        });
    }

    fn replaced(
        &mut self,
        style: &Style,
        frag: &Frag,
        natural: &Natural,
        rect: &Rect,
        radii: &Radii,
    ) {
        let edges = frag.border + frag.padding;
        let content = snap(rect.inset(edges.px()));
        let (Some(w), Some(h)) = (natural.width, natural.height) else {
            return;
        };
        let (w, h) = (w as f32, h as f32);
        if natural.image == 0 || content.is_empty() || w <= 0.0 || h <= 0.0 {
            return;
        }
        let (fit_x, fit_y) = (content.w / w, content.h / h);
        let (dw, dh) = match style.object_fit {
            ObjectFit::Fill => (content.w, content.h),
            ObjectFit::Contain => (w * fit_x.min(fit_y), h * fit_x.min(fit_y)),
            ObjectFit::Cover => (w * fit_x.max(fit_y), h * fit_x.max(fit_y)),
            ObjectFit::None => (w, h),
            ObjectFit::ScaleDown => {
                let k = fit_x.min(fit_y).min(1.0);
                (w * k, h * k)
            }
        };
        let (px, py) = match &style.rare.object_position {
            Some([x, y]) => (
                x.resolve(f64::from(content.w - dw)) as f32,
                y.resolve(f64::from(content.h - dh)) as f32,
            ),
            None => ((content.w - dw) / 2.0, (content.h - dh) / 2.0),
        };
        let dst = Rect::new(content.x + px, content.y + py, dw, dh);
        let round = inner_radii(radii, &edges);
        let clips = round.iter().any(|r| *r > 0.0) || dw > content.w || dh > content.h;
        let clip = Command::PushClip {
            rect: content,
            radii: round,
        };
        let clips = clips && self.depth + 1 < MAX_DEPTH && self.out.push(&clip);
        self.out.push(&Command::Image {
            image: natural.image,
            src: Rect::new(0.0, 0.0, w, h),
            dst,
        });
        if clips {
            self.out.push(&Command::Pop);
        }
    }

    fn text(&mut self, ix: NodeIx) {
        let n = &self.input.scene.nodes[ix];
        let node = &self.input.tree.boxes[n.frag.id];
        let t = &node.style.text;
        if !t.visible || t.size <= 0.0 {
            return;
        }
        self.sync(n.clip);
        let run = match &n.frag.kind {
            FragKind::Text(run) => run,
            FragKind::Bullet(shape, ascent) => {
                self.bullet(ix, *shape, *ascent);
                return;
            }
            _ => return,
        };
        let (x, y) = (n.x.to_f32(), (n.y + run.baseline).to_f32());
        // Blurred text shadows have no display-list form and are left out.
        for s in t.shadows.iter().rev().filter(|s| s.blur == 0.0) {
            self.glyphs(run, x + s.x, y + s.y, s.color.unwrap_or(t.color));
        }
        self.decorate(ix, x, y, run, false);
        self.glyphs(run, x, y, t.color);
        self.decorate(ix, x, y, run, true);
    }

    fn bullet(&mut self, ix: NodeIx, shape: Bullet, ascent: Au) {
        let n = &self.input.scene.nodes[ix];
        let text = &self.input.tree.boxes[n.frag.id].style.text;
        let side = Bullet::side(ascent);
        let ascent = ascent.round();
        let drop = Au::px(3 * (ascent - ascent * 2 / 3) / 2);
        let rect = snap(px_rect(n.x + Au::px(1), n.y + drop, side, side));
        let round = [if matches!(shape, Bullet::Square) {
            0.0
        } else {
            rect.w / 2.0
        }; 8];
        if matches!(shape, Bullet::Circle) {
            self.out.push(&Command::Border {
                rect,
                radii: round,
                widths: [1.0; 4],
                colors: [text.color; 4],
                styles: [LineStyle::Solid; 4],
            });
        } else {
            self.fill(rect, &round, text.color);
        }
    }

    fn glyphs(&mut self, run: &TextRun, x: f32, y: f32, color: Color) {
        if color.alpha() == 0 {
            return;
        }
        for part in run.glyphs.chunk_by(|a, b| a.font == b.font) {
            let Some(font) = self.input.fonts.used.get(usize::from(part[0].font)) else {
                continue;
            };
            self.out.push(&Command::Glyphs {
                font: font.handle,
                size: font.size as f32,
                synth: font.synth,
                color,
                glyphs: part
                    .iter()
                    .map(|g| PlacedGlyph {
                        gid: g.gid,
                        x: x + g.x,
                        y,
                    })
                    .collect(),
            });
        }
    }

    /// Paints decoration lines that ancestors apply to this text: those behind
    /// the glyphs, or `line-through` over them.
    fn decorate(&mut self, ix: NodeIx, x: f32, baseline: f32, run: &TextRun, over: bool) {
        let n = &self.input.scene.nodes[ix];
        let boxes = &self.input.tree.boxes;
        let width = n.frag.w.to_f32();
        let mut id = n.frag.id;
        while Some(id) != self.input.tree.root && width > 0.0 {
            id = boxes[id].parent;
            let node = &boxes[id];
            let d = &node.style.rare.decoration;
            if d.underline || d.overline || d.through {
                let size = node.style.text.size as f32;
                let color = d.color.unwrap_or(node.style.text.color);
                let thick = d.thickness.map_or(size / 10.0, |t| t as f32);
                // Whole pixels keep lines sharp, as in Chromium.
                let thick = thick.floor().max(1.0);
                let ascent = run.baseline.to_f32();
                let lines = [
                    (
                        d.underline && !over,
                        baseline + (thick / 2.0).ceil().max(1.0),
                    ),
                    (d.overline && !over, baseline - ascent),
                    (d.through && over, baseline - ascent / 3.0 - thick / 2.0),
                ];
                for (_, y) in lines.into_iter().filter(|l| l.0) {
                    let rect = Rect::new(x, (y + 0.5).floor(), width, thick);
                    if d.dashed {
                        self.out.push(&Command::Border {
                            rect,
                            radii: [0.0; 8],
                            widths: [thick, 0.0, 0.0, 0.0],
                            colors: [color; 4],
                            styles: [LineStyle::Dashed; 4],
                        });
                    } else {
                        self.fill(rect, &[0.0; 8], color);
                    }
                }
            }
            // Decorations do not reach into atomic inlines or other flows.
            if !node.in_flow() || (node.display.is_inline_level() && !node.is_inline_box()) {
                break;
            }
        }
    }
}

/// Whether a control still has the 3D border of the user-agent stylesheet,
/// which stands for the platform's own look.
fn is_native(node: &BoxNode) -> bool {
    matches!(node.control, Some(Control::Input { .. } | Control::Button))
        && node
            .style
            .border_style
            .iter()
            .all(|s| matches!(s, LineStyle::Inset | LineStyle::Outset))
}
