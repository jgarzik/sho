//! Layout engine core: fragments, constraint-keyed caching, box sizing, and
//! absolute positioning.
//!
//! Layout is a function from a box and its [`Space`] to an immutable
//! [`Frag`]. Caching results by constraint keeps nested flex and grid, which
//! measure children several times, linear instead of exponential in depth.

use std::collections::HashMap;
use std::rc::Rc;

use sho_gfx::calc::Calc;
use sho_gfx::color::Color;
use sho_gfx::display::LineStyle;

use crate::flow::Strut;
use crate::fonts::{FontSet, Scaled};
use crate::inline::{Ifc, TextRun};
use crate::peers::Fonts;
use crate::style::{Align, Display, Position, Size, Style, resolve};
use crate::tree::{BoxId, BoxNode, Control, Kind, Natural, Tree};
use crate::unit::{Au, Sides};

/// Constraints a parent imposes on an independently laid out box.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Space {
    /// Containing block width, the basis for percentages.
    pub cb_width: Au,
    /// Containing block height when definite.
    pub cb_height: Option<Au>,
    /// Width available to an automatic width, margins already removed.
    pub avail: Au,
    /// Shrink-to-fit instead of filling `avail`.
    pub fit: bool,
    /// Border-box size imposed by a flex, grid, or table parent.
    pub width: Option<Au>,
    pub height: Option<Au>,
    /// The box is being measured for its container, so percentage widths
    /// have nothing to resolve against yet and behave as `auto` or `none`.
    pub measuring: bool,
}

impl Space {
    /// Space for a block filling `width` of its containing block.
    pub fn fill(cb_width: Au, cb_height: Option<Au>, avail: Au) -> Self {
        Self {
            cb_width,
            cb_height,
            avail,
            fit: false,
            width: None,
            height: None,
            measuring: false,
        }
    }
}

#[derive(Clone, Debug)]
pub enum FragKind {
    Box,
    /// Slice of an inline box on one line; flags mark its real start and end.
    Inline {
        first: bool,
        last: bool,
    },
    /// Slice of an inline box around a block-level child; paints nothing.
    Wrapper,
    Text(Rc<TextRun>),
    /// List bullet drawn as a shape, for a font with this ascent.
    Bullet(Bullet, Au),
}

impl FragKind {
    /// Content painted with the text around it.
    pub fn is_text(&self) -> bool {
        matches!(self, Self::Text(_) | Self::Bullet(..))
    }
}

#[derive(Clone, Copy, Debug)]
pub enum Bullet {
    Disc,
    Circle,
    Square,
}

impl Bullet {
    pub fn of(list_type: &str) -> Option<Self> {
        Some(match list_type {
            "disc" => Self::Disc,
            "circle" => Self::Circle,
            "square" => Self::Square,
            _ => return None,
        })
    }

    /// Bullet box beside content `width` wide and its position there, sized
    /// and spaced like Chromium's.
    pub fn place(self, id: BoxId, ascent: Au, height: Au, width: Au, rtl: bool) -> (Au, Frag) {
        const GAP: Au = Au::px(9);
        let offset = Au::px(ascent.round() * 2 / 3);
        let kind = FragKind::Bullet(self, ascent);
        let frag = Frag::new(id, Self::side(ascent) + Au::px(2), height, kind);
        let x = if rtl {
            width + offset + GAP - frag.w
        } else {
            -offset - GAP
        };
        (x, frag)
    }

    /// Side of the shape for a font with this ascent.
    pub fn side(ascent: Au) -> Au {
        Au::px((ascent.round() * 2 / 3 + 1) / 2)
    }
}

#[derive(Clone, Debug)]
pub struct Child {
    pub x: Au,
    pub y: Au,
    pub frag: Rc<Frag>,
}

/// Out-of-flow descendant waiting for its containing block.
#[derive(Clone, Copy, Debug)]
pub struct Oof {
    pub id: BoxId,
    /// Static-position rectangle relative to the fragment holding this entry.
    pub x: Au,
    pub y: Au,
    pub w: Au,
    pub h: Au,
    /// Alignment within that rectangle on each axis.
    pub align: [Align; 2],
}

impl Oof {
    pub fn at(id: BoxId, x: Au, y: Au) -> Self {
        Self {
            id,
            x,
            y,
            w: Au::ZERO,
            h: Au::ZERO,
            align: [Align::Start; 2],
        }
    }

    pub fn shifted(mut self, x: Au, y: Au) -> Self {
        self.x += x;
        self.y += y;
        self
    }
}

/// Immutable layout result; offsets are relative to the border-box origin.
#[derive(Clone, Debug)]
pub struct Frag {
    pub id: BoxId,
    pub w: Au,
    pub h: Au,
    pub kind: FragKind,
    pub border: Sides,
    pub padding: Sides,
    pub children: Vec<Child>,
    /// First and last baselines below the top border edge.
    pub baselines: Option<(Au, Au)>,
    pub oofs: Vec<Oof>,
    /// Border winners of a cell in a collapsed-border table.
    pub collapsed: Option<Box<[(LineStyle, Color); 4]>>,
    /// Space above and below the area decorations paint on: table captions,
    /// or half of a fieldset's legend.
    pub undecorated: (Au, Au),
}

impl Frag {
    pub fn new(id: BoxId, w: Au, h: Au, kind: FragKind) -> Self {
        Self {
            id,
            w,
            h,
            kind,
            border: Sides::ZERO,
            padding: Sides::ZERO,
            children: Vec::new(),
            baselines: None,
            oofs: Vec::new(),
            collapsed: None,
            undecorated: (Au::ZERO, Au::ZERO),
        }
    }

    /// Moves the contents down without moving the box.
    pub fn shift_contents(&mut self, dy: Au) {
        for c in &mut self.children {
            c.y += dy;
        }
        for o in &mut self.oofs {
            o.y += dy;
        }
        self.baselines = self.baselines.map(|(a, b)| (a + dy, b + dy));
    }
}

/// Contents produced by one layout mode, relative to the border box.
#[derive(Default)]
pub struct Body {
    pub children: Vec<Child>,
    /// Content height, excluding padding and borders.
    pub height: Au,
    pub baselines: Option<(Au, Au)>,
    pub oofs: Vec<Oof>,
}

/// Everything a layout mode needs to know about the box it fills.
#[derive(Clone, Copy, Debug)]
pub struct Frame {
    pub id: BoxId,
    /// Content box origin inside the border box.
    pub x: Au,
    pub y: Au,
    pub width: Au,
    /// Definite content height.
    pub height: Option<Au>,
    pub min_height: Au,
    pub max_height: Au,
}

/// Results remembered per box; measuring rarely needs more than a few.
const CACHE_ENTRIES: usize = 6;

pub struct Engine<'a> {
    pub tree: &'a Tree,
    pub fonts: &'a mut FontSet,
    pub font_peer: &'a mut dyn Fonts,
    cache: HashMap<BoxId, Vec<(Space, Rc<Frag>)>>,
    intrinsic: HashMap<BoxId, (Au, Au)>,
    pub ifcs: HashMap<BoxId, Rc<Ifc>>,
    /// Collapsed top margins by box and containing block width.
    pub struts: HashMap<(BoxId, Au), (Strut, bool)>,
}

impl<'a> Engine<'a> {
    pub fn new(tree: &'a Tree, fonts: &'a mut FontSet, font_peer: &'a mut dyn Fonts) -> Self {
        Self {
            tree,
            fonts,
            font_peer,
            cache: HashMap::new(),
            intrinsic: HashMap::new(),
            ifcs: HashMap::new(),
            struts: HashMap::new(),
        }
    }

    pub fn node(&self, id: BoxId) -> &'a BoxNode {
        &self.tree.boxes[id]
    }

    pub fn style(&self, id: BoxId) -> &'a Style {
        &self.tree.boxes[id].style
    }

    /// Primary font of box `id`.
    pub fn font(&mut self, id: BoxId) -> Scaled {
        let i = self
            .fonts
            .primary(self.font_peer, &self.tree.boxes[id].style.text);
        self.fonts.used[usize::from(i)]
    }

    pub fn padding(&self, id: BoxId, cb_width: Au) -> Sides {
        let style = self.style(id);
        Sides::from_array(
            style
                .padding
                .each_ref()
                .map(|p| resolve(p, Some(cb_width)).unwrap_or(Au::ZERO).clamp0()),
        )
    }

    pub fn border(&self, id: BoxId) -> Sides {
        Sides::from_array(self.style(id).border)
    }

    /// Margins with `auto` as zero.
    pub fn margin(&self, id: BoxId, cb_width: Au) -> Sides {
        Sides::from_array(self.style(id).margin.each_ref().map(|m| {
            m.as_ref()
                .and_then(|m| resolve(m, Some(cb_width)))
                .unwrap_or(Au::ZERO)
        }))
    }

    /// Lays out the whole tree in a `width` by `height` viewport.
    pub fn run(&mut self, width: Au, height: Au) -> Option<Rc<Frag>> {
        let root = self.tree.root?;
        let m = self.margin(root, width);
        let space = Space::fill(width, Some(height), width - m.h());
        let frag = self.layout(root, &space);
        // The viewport is the containing block of last resort.
        let mut view = Frag::new(root, width, height, FragKind::Box);
        view.oofs
            .extend(frag.oofs.iter().map(|o| o.shifted(m.left, m.top)));
        view.children.push(Child {
            x: m.left,
            y: m.top,
            frag,
        });
        let mut depth = 0;
        while !view.oofs.is_empty() && depth < 64 {
            depth += 1;
            for oof in std::mem::take(&mut view.oofs) {
                let child = self.absolute(&oof, Au::ZERO, Au::ZERO, width, height);
                view.oofs
                    .extend(child.frag.oofs.iter().map(|o| o.shifted(child.x, child.y)));
                view.children.push(child);
            }
        }
        Some(Rc::new(view))
    }

    /// Lays out `id`, which establishes its own formatting context.
    pub fn layout(&mut self, id: BoxId, space: &Space) -> Rc<Frag> {
        if let Some((_, frag)) = self
            .cache
            .get(&id)
            .and_then(|v| v.iter().find(|(s, _)| s == space))
        {
            return Rc::clone(frag);
        }
        let frag = Rc::new(self.compute(id, space));
        let entries = self.cache.entry(id).or_default();
        if entries.len() >= CACHE_ENTRIES {
            entries.remove(0);
        }
        entries.push((*space, Rc::clone(&frag)));
        frag
    }

    fn compute(&mut self, id: BoxId, space: &Space) -> Frag {
        let node = self.node(id);
        if let Kind::Replaced(natural) = &node.kind {
            return self.replaced(id, natural, space);
        }
        if matches!(node.display, Display::Table | Display::InlineTable) {
            return self.table(id, space);
        }
        let (border, mut padding) = (self.border(id), self.padding(id, space.cb_width));
        let legend = node.legend.map(|l| {
            let avail = (space.avail - border.h() - padding.h()).clamp0();
            let mut inner = Space::fill(avail, None, avail);
            inner.fit = true;
            (self.layout(l, &inner), self.margin(l, avail))
        });
        // A legend taller than the border pushes the content down.
        let mut sunk = Au::ZERO;
        if let Some((frag, margin)) = &legend {
            let extra = (frag.h + margin.v() - border.top).clamp0();
            padding.top += extra;
            sunk = extra.half();
        }
        let edges = border + padding;
        let width = self.border_width(id, space, edges.h());
        let height = self.definite_height(id, space, width, &edges);
        let (min_height, max_height) = self.height_limits(id, space.cb_height, edges.v());
        let frame = Frame {
            id,
            x: edges.left,
            y: edges.top,
            width: (width - edges.h()).clamp0(),
            height: height.map(|h| (h - edges.v()).clamp0()),
            min_height: (min_height - edges.v()).clamp0(),
            max_height: (max_height - edges.v()).clamp0(),
        };
        let mut body = match node.display {
            Display::Flex | Display::InlineFlex => self.flex(&frame),
            Display::Grid | Display::InlineGrid => self.grid(&frame),
            _ => self.flow_root(&frame),
        };
        let auto_height = (body.height + edges.v()).min(max_height).max(min_height);
        if let Some((frag, margin)) = legend {
            body.oofs
                .extend(frag.oofs.iter().map(|o| o.shifted(edges.left, margin.top)));
            body.children.push(Child {
                x: edges.left + margin.left,
                y: margin.top,
                frag,
            });
        }
        let height = height.unwrap_or(auto_height);
        let mut frag = self.finish(id, width, height, border, padding, body);
        frag.undecorated.0 = sunk;
        frag
    }

    /// Assembles a fragment and positions the absolute descendants it contains.
    pub fn finish(
        &mut self,
        id: BoxId,
        w: Au,
        h: Au,
        border: Sides,
        padding: Sides,
        body: Body,
    ) -> Frag {
        let node = self.node(id);
        let mut frag = Frag::new(id, w, h.max(border.v() + padding.v()), FragKind::Box);
        (frag.border, frag.padding) = (border, padding);
        frag.children = body.children;
        frag.baselines = body.baselines;
        let mut pending = body.oofs;
        if let Some(Control::Button) = node.control {
            // Buttons center their content in any extra height.
            let extra = frag.h - border.v() - padding.v() - body.height;
            let dy = extra.clamp0().half();
            frag.shift_contents(dy);
            for o in &mut pending {
                o.y += dy;
            }
        }
        if !node.style.contains_absolute() {
            frag.oofs = pending;
            return frag;
        }
        let (cw, ch) = ((w - border.h()).clamp0(), (frag.h - border.v()).clamp0());
        let mut rounds = 0;
        while !pending.is_empty() && rounds < 64 {
            rounds += 1;
            for oof in std::mem::take(&mut pending) {
                if self.style(oof.id).position == Position::Fixed && !node.style.contains_fixed() {
                    frag.oofs.push(oof);
                    continue;
                }
                let child = self.absolute(&oof, border.left, border.top, cw, ch);
                pending.extend(child.frag.oofs.iter().map(|o| o.shifted(child.x, child.y)));
                frag.children.push(child);
            }
        }
        frag
    }

    /// Border-box width for `id` in `space`, where `edges` is horizontal
    /// padding plus border.
    pub fn border_width(&mut self, id: BoxId, space: &Space, edges: Au) -> Au {
        if let Some(w) = space.width {
            return w.max(edges);
        }
        let style = self.style(id);
        let basis = Some(space.cb_width);
        let width = match self.width_of(id, &style.width, basis, space.avail, edges) {
            Some(w) => w,
            None => {
                let from_ratio = style.aspect.and_then(|r| {
                    let h = self.border_height(style, &style.height, space.cb_height, Au::ZERO)?;
                    Some(h.ratio(r, 1.0) + if style.border_box { Au::ZERO } else { edges })
                });
                match from_ratio {
                    Some(w) => w,
                    None if space.fit || self.node(id).control.is_some() => {
                        let (min, max) = self.intrinsic(id);
                        (min + edges).max(space.avail).min(max + edges)
                    }
                    None => space.avail,
                }
            }
        };
        self.limit_width(id, width, Some(space.cb_width), space.avail, edges)
    }

    /// Clamps border-box `width` by `min-width` and `max-width`.
    pub fn limit_width(
        &mut self,
        id: BoxId,
        width: Au,
        cb: Option<Au>,
        avail: Au,
        edges: Au,
    ) -> Au {
        let style = self.style(id);
        let max = self.width_of(id, &style.max[0], cb, avail, edges);
        let min = self.width_of(id, &style.min[0], cb, avail, edges);
        let width = max.map_or(width, |m| width.min(m));
        min.map_or(width, |m| width.max(m)).max(edges)
    }

    /// Border-box pixels for a width-axis `size`; `None` for `auto` or an
    /// unresolvable percentage.
    pub fn width_of(
        &mut self,
        id: BoxId,
        size: &Size,
        basis: Option<Au>,
        avail: Au,
        edges: Au,
    ) -> Option<Au> {
        match size {
            Size::Auto => None,
            Size::Length(c) => {
                let w = resolve(c, basis)?.clamp0();
                Some(if self.style(id).border_box {
                    w.max(edges)
                } else {
                    w + edges
                })
            }
            Size::Stretch => Some(avail.max(edges)),
            Size::MinContent => Some(self.intrinsic(id).0 + edges),
            Size::MaxContent => Some(self.intrinsic(id).1 + edges),
            Size::FitContent => {
                let (min, max) = self.intrinsic(id);
                Some((min + edges).max(avail).min(max + edges))
            }
        }
    }

    /// Border-box pixels for a height-axis `size` when definite.
    pub fn border_height(
        &self,
        style: &Style,
        size: &Size,
        basis: Option<Au>,
        edges: Au,
    ) -> Option<Au> {
        let h = size.resolve(basis)?.clamp0();
        Some(if style.border_box {
            h.max(edges)
        } else {
            h + edges
        })
    }

    /// Minimum and maximum border-box heights.
    pub fn height_limits(&self, id: BoxId, basis: Option<Au>, edges: Au) -> (Au, Au) {
        let style = self.style(id);
        let min = self.border_height(style, &style.min[1], basis, edges);
        let max = self.border_height(style, &style.max[1], basis, edges);
        let min = min.unwrap_or(edges);
        (min, max.unwrap_or(Au::MAX).max(min))
    }

    pub fn definite_height(
        &self,
        id: BoxId,
        space: &Space,
        width: Au,
        edges: &Sides,
    ) -> Option<Au> {
        if let Some(h) = space.height {
            return Some(h.max(edges.v()));
        }
        let style = self.style(id);
        let h = self
            .border_height(style, &style.height, space.cb_height, edges.v())
            .or_else(|| {
                let r = style.aspect?;
                Some(if style.border_box {
                    width.ratio(1.0, r)
                } else {
                    (width - edges.h()).ratio(1.0, r) + edges.v()
                })
            })?;
        let (min, max) = self.height_limits(id, space.cb_height, edges.v());
        Some(h.min(max).max(min))
    }

    /// Lays out a replaced element (CSS 2.2 sections 10.3.2 and 10.4).
    fn replaced(&mut self, id: BoxId, natural: &Natural, space: &Space) -> Frag {
        let style = self.style(id);
        let (border, padding) = (self.border(id), self.padding(id, space.cb_width));
        let edges = border + padding;
        let content = |v: Au, e: Au| (v - e).clamp0();
        let to_px = |v: f64| Au::from_px(v);
        let ratio = style.aspect.or(match (natural.width, natural.height) {
            (Some(w), Some(h)) if w > 0.0 && h > 0.0 => Some(w / h),
            _ => None,
        });
        let basis = (!space.measuring).then_some(space.cb_width);
        let limit_w = |w: Au, e: &mut Self| {
            content(
                e.limit_width(id, w + edges.h(), basis, space.avail, edges.h()),
                edges.h(),
            )
        };
        let (min_h, max_h) = self.height_limits(id, space.cb_height, edges.v());
        let limit_h = |h: Au| content((h + edges.v()).min(max_h).max(min_h), edges.v());

        let fixed_w = space
            .width
            .or_else(|| match &style.width {
                Size::Stretch if space.measuring => None,
                Size::Length(_) | Size::Stretch => {
                    self.width_of(id, &style.width, basis, space.avail, edges.h())
                }
                _ => None,
            })
            .map(|w| content(w, edges.h()));
        let fixed_h = space
            .height
            .or_else(|| self.border_height(style, &style.height, space.cb_height, edges.v()))
            .map(|h| content(h, edges.v()));
        let nat_w = natural.width.map_or(Au::ZERO, to_px);
        let nat_h = natural.height.map_or(Au::ZERO, to_px);
        let (w, h) = match (fixed_w, fixed_h) {
            (Some(w), Some(h)) => {
                let w = if space.width.is_some() {
                    w
                } else {
                    limit_w(w, self)
                };
                (
                    w,
                    if space.height.is_some() {
                        h
                    } else {
                        limit_h(h)
                    },
                )
            }
            (Some(w), None) => {
                let w = if space.width.is_some() {
                    w
                } else {
                    limit_w(w, self)
                };
                (w, limit_h(ratio.map_or(nat_h, |r| w.ratio(1.0, r))))
            }
            (None, Some(h)) => {
                let h = if space.height.is_some() {
                    h
                } else {
                    limit_h(h)
                };
                (limit_w(ratio.map_or(nat_w, |r| h.ratio(r, 1.0)), self), h)
            }
            (None, None) => {
                let base_h = match ratio {
                    Some(r) if natural.height.is_none() => nat_w.ratio(1.0, r),
                    _ => nat_h,
                };
                let (w, h) = (limit_w(nat_w, self), limit_h(base_h));
                match ratio {
                    // One axis was clamped: follow it, then respect the other.
                    Some(r) if w != nat_w && h == base_h => (w, limit_h(w.ratio(1.0, r))),
                    Some(r) if w == nat_w && h != base_h => (limit_w(h.ratio(r, 1.0), self), h),
                    Some(r) if w < nat_w && h < base_h => {
                        // Both maxima bind; keep the ratio inside the smaller.
                        if w.ratio(1.0, r) <= h {
                            (w, limit_h(w.ratio(1.0, r)))
                        } else {
                            (limit_w(h.ratio(r, 1.0), self), h)
                        }
                    }
                    _ => (w, h),
                }
            }
        };
        let mut frag = Frag::new(id, w + edges.h(), h + edges.v(), FragKind::Box);
        (frag.border, frag.padding) = (border, padding);
        if let Some(Control::Check { .. }) = self.node(id).control {
            // Aligned by the box itself, ignoring its bottom margin.
            frag.baselines = Some((frag.h, frag.h));
        }
        frag
    }

    /// Min-content and max-content widths of the content box.
    pub fn intrinsic(&mut self, id: BoxId) -> (Au, Au) {
        if let Some(&v) = self.intrinsic.get(&id) {
            return v;
        }
        let node = self.node(id);
        // A size that refers to itself, as in `<img style="max-width:
        // min-content">`, sees the natural width instead of recursing.
        let own = match &node.kind {
            Kind::Replaced(natural) => natural.width.map_or(Au::ZERO, Au::from_px),
            _ => Au::ZERO,
        };
        self.intrinsic.insert(id, (own, own));
        let v = match (&node.kind, &node.control, node.display) {
            (Kind::Replaced(_), ..) => {
                // Lay out unconstrained so ratios and limits apply.
                let mut space = Space::fill(Au::ZERO, None, Au::MAX);
                (space.fit, space.measuring) = (true, true);
                let frag = self.layout(id, &space);
                let w = (frag.w - frag.border.h() - frag.padding.h()).clamp0();
                (w, w)
            }
            (_, Some(control), _) if !matches!(control, Control::Button) => {
                let w = self.control_width(id, control);
                (w, w)
            }
            (_, _, Display::Flex | Display::InlineFlex) => self.flex_intrinsic(id),
            (_, _, Display::Grid | Display::InlineGrid) => self.grid_intrinsic(id),
            (_, _, Display::Table | Display::InlineTable) => self.table_intrinsic(id),
            _ if node.inline_children => self.inline_intrinsic(id),
            _ => self.flow_intrinsic(id),
        };
        let v = (v.0, v.1.max(v.0));
        self.intrinsic.insert(id, v);
        v
    }

    /// Automatic content width of a text control.
    fn control_width(&mut self, id: BoxId, control: &Control) -> Au {
        let font = self.font(id);
        let mut measure = |text: &str| {
            let mut glyphs = Vec::new();
            let style = &self.tree.boxes[id].style.text;
            self.fonts.shape(self.font_peer, style, text, &mut glyphs);
            glyphs.iter().map(|g| g.advance).sum::<f64>()
        };
        match control {
            // Average characters plus room for one of the widest, as measured
            // in Chromium over many faces and sizes.
            Control::Input { size } => {
                let average = font.average.max(font.average.round());
                let rest = f64::from(size - 1) * average;
                Au::from_px((rest + font.widest.round()).ceil())
            }
            Control::TextArea { cols, .. } => {
                Au::from_px((measure("0") * f64::from(*cols)).round() + SCROLLBAR)
            }
            Control::Select { options } => {
                let widest = options.iter().map(|o| measure(o)).fold(0.0, f64::max);
                Au::from_px(widest.ceil() + SELECT_ARROW)
            }
            Control::Button | Control::Check { .. } => Au::ZERO,
        }
    }

    /// Margin-box contribution of child `id` to its parent's intrinsic widths.
    pub fn contribution(&mut self, id: BoxId) -> (Au, Au) {
        let margin = self.margin(id, Au::ZERO).h();
        let (min, max) = self.outer_intrinsic(id);
        ((min + margin), (max + margin))
    }

    /// Border-box intrinsic widths after `width`, `min-width`, and `max-width`.
    pub fn outer_intrinsic(&mut self, id: BoxId) -> (Au, Au) {
        let style = self.style(id);
        let edges = self.border(id).h() + self.padding(id, Au::ZERO).h();
        let fixed = match &style.width {
            Size::Length(c) if c.has_percent() => None,
            Size::Stretch => None,
            size => self.width_of(id, size, None, Au::MAX, edges),
        };
        let (mut min, mut max) = match fixed {
            Some(w) => (w, w),
            None => {
                let (min, max) = self.intrinsic(id);
                // Percentage-sized replaced boxes can shrink to nothing.
                let shrinks = matches!(self.node(id).kind, Kind::Replaced(_))
                    && (style.width.has_percent() || style.max[0].has_percent());
                (if shrinks { Au::ZERO } else { min } + edges, max + edges)
            }
        };
        if !style.max[0].has_percent()
            && let Some(m) = self.width_of(id, &style.max[0], None, Au::MAX, edges)
        {
            (min, max) = (min.min(m), max.min(m));
        }
        if !style.min[0].has_percent()
            && let Some(m) = self.width_of(id, &style.min[0], None, Au::MAX, edges)
        {
            (min, max) = (min.max(m), max.max(m));
        }
        (min, max)
    }

    /// Positions out-of-flow box `oof` in the containing block at (`x`, `y`)
    /// with padding-box size `w` by `h` (CSS 2.2 sections 10.3.7 and 10.6.4).
    pub fn absolute(&mut self, oof: &Oof, x: Au, y: Au, w: Au, h: Au) -> Child {
        let id = oof.id;
        let style = self.style(id);
        let inset = |i: usize, basis: Au| {
            style.inset[i]
                .as_ref()
                .and_then(|c| resolve(c, Some(basis)))
        };
        let (top, right, bottom, left) = (inset(0, h), inset(1, w), inset(2, h), inset(3, w));
        let margin = self.margin(id, w);
        let auto = style.margin.each_ref().map(Option::is_none);

        let taken_w = left.unwrap_or(Au::ZERO) + right.unwrap_or(Au::ZERO) + margin.h();
        let mut space = Space::fill(w, Some(h), (w - taken_w).clamp0());
        // With an automatic inset, the static position limits the space left.
        if left.is_none() && right.is_none() {
            space.avail = (w - (oof.x - x) - margin.h()).clamp0();
        }
        space.fit = left.is_none() || right.is_none();
        let replaced = matches!(self.node(id).kind, Kind::Replaced(_));
        if let (Some(t), Some(b), true) = (top, bottom, style.height.is_auto())
            && !replaced
            && style.aspect.is_none()
        {
            let edges = self.border(id).v() + self.padding(id, w).v();
            let (min, max) = self.height_limits(id, Some(h), edges);
            space.height = Some((h - t - b - margin.v()).min(max).max(min));
        }
        let frag = self.layout(id, &space);

        // One axis: insets, size, margins, and which margins are automatic.
        struct Axis {
            start: Option<Au>,
            end: Option<Au>,
            basis: Au,
            size: Au,
            before: Au,
            after: Au,
            auto: (bool, bool),
        }
        let place = |a: Axis, fixed: Au, extent: Au, align: Align| match (a.start, a.end) {
            (Some(s), Some(e)) => {
                let free = a.basis - s - e - a.size - a.before - a.after;
                let shift = match a.auto {
                    (true, true) => free.clamp0().half(),
                    (true, false) => free,
                    _ => Au::ZERO,
                };
                s + a.before + shift
            }
            (Some(s), None) => s + a.before,
            (None, Some(e)) => a.basis - e - a.after - a.size,
            (None, None) => {
                let free = extent - a.size - a.before - a.after;
                let shift = match align {
                    Align::Center => free.half(),
                    Align::End | Align::FlexEnd => free,
                    _ => Au::ZERO,
                };
                fixed + a.before + shift
            }
        };
        let px = place(
            Axis {
                start: left,
                end: right,
                basis: w,
                size: frag.w,
                before: margin.left,
                after: margin.right,
                auto: (auto[3], auto[1]),
            },
            oof.x - x,
            oof.w,
            oof.align[0],
        );
        let py = place(
            Axis {
                start: top,
                end: bottom,
                basis: h,
                size: frag.h,
                before: margin.top,
                after: margin.bottom,
                auto: (auto[0], auto[2]),
            },
            oof.y - y,
            oof.h,
            oof.align[1],
        );
        Child {
            x: x + px,
            y: y + py,
            frag,
        }
    }

    /// Offset of a relatively positioned box from its place in flow.
    pub fn relative_offset(&self, id: BoxId, cb_width: Au, cb_height: Option<Au>) -> (Au, Au) {
        let style = self.style(id);
        if style.position != Position::Relative {
            return (Au::ZERO, Au::ZERO);
        }
        let get = |i: usize, basis: Option<Au>| {
            let c: Option<&Calc> = style.inset[i].as_ref();
            c.and_then(|c| resolve(c, basis))
        };
        let pick = |start: Option<Au>, end: Option<Au>| match (start, end) {
            (Some(s), _) => s,
            (None, Some(e)) => -e,
            _ => Au::ZERO,
        };
        let (left, right) = (get(3, Some(cb_width)), get(1, Some(cb_width)));
        let x = if style.text.rtl && right.is_some() {
            -right.unwrap_or(Au::ZERO)
        } else {
            pick(left, right)
        };
        (x, pick(get(0, cb_height), get(2, cb_height)))
    }
}

/// Width Chromium reserves for a text area's vertical scroll bar.
const SCROLLBAR: f64 = 15.0;
/// Padding and arrow beside the text of a drop-down.
const SELECT_ARROW: f64 = 12.0;
