//! Block formatting contexts: block flow, margin collapsing, and floats
//! (CSS 2.2 chapters 8 to 10).

use std::rc::Rc;

use crate::engine::{Body, Bullet, Child, Engine, Frag, FragKind, Frame, Oof, Space};
use crate::inline::TextRun;
use crate::style::{Clear, Display, Float, TextAlign};
use crate::tree::{BoxId, Control, Kind};
use crate::unit::Au;

/// Floats kept for exact lookup before finished ones are pruned.
const MAX_ACTIVE_FLOATS: usize = 512;

#[derive(Clone, Copy, Debug)]
struct FloatRect {
    left: bool,
    x0: Au,
    x1: Au,
    y0: Au,
    y1: Au,
}

/// Margin boxes of the floats in one block formatting context.
#[derive(Debug, Default)]
pub struct Floats {
    rects: Vec<FloatRect>,
    /// Lowest bottom edge of left and right floats.
    bottoms: [Option<Au>; 2],
    /// Top of the latest float; later floats may not rise above it.
    last_top: Option<Au>,
}

impl Floats {
    /// Horizontal space left by floats between `x0` and `x1` over `h` from `y`.
    pub fn band(&self, y: Au, h: Au, x0: Au, x1: Au) -> (Au, Au) {
        let end = y + h.max(Au(1));
        let (mut lo, mut hi) = (x0, x1);
        for r in self.rects.iter().filter(|r| r.y0 < end && r.y1 > y) {
            if r.left {
                lo = lo.max(r.x1);
            } else {
                hi = hi.min(r.x0);
            }
        }
        (lo, hi.max(lo))
    }

    /// First float bottom below `y`, where more space may open up.
    pub fn next_bottom(&self, y: Au) -> Option<Au> {
        self.rects.iter().map(|r| r.y1).filter(|b| *b > y).min()
    }

    /// [`Self::next_bottom`] relative to a block at `by`. Always past `y`, so
    /// loops end even where coordinates saturate.
    pub fn below(&self, by: Au, y: Au) -> Option<Au> {
        self.next_bottom(by + y).map(|b| b - by).filter(|b| *b > y)
    }

    /// Lowest edge `clear` must pass.
    pub fn clear(&self, clear: Clear) -> Option<Au> {
        match clear {
            Clear::None => None,
            Clear::Left => self.bottoms[0],
            Clear::Right => self.bottoms[1],
            Clear::Both => self.bottom(),
        }
    }

    pub fn bottom(&self) -> Option<Au> {
        self.bottoms[0].max(self.bottoms[1])
    }

    /// Places a float at `y` or below and returns its margin-box corner.
    fn place(&mut self, left: bool, w: Au, h: Au, y: Au, x0: Au, x1: Au) -> (Au, Au) {
        let mut y = self.last_top.map_or(y, |top| y.max(top));
        let (lo, hi) = loop {
            let (lo, hi) = self.band(y, h, x0, x1);
            if w <= hi - lo || (lo == x0 && hi == x1) {
                break (lo, hi);
            }
            match self.next_bottom(y) {
                Some(b) => y = b,
                None => break (lo, hi),
            }
        };
        let x = if left { lo } else { hi - w };
        self.last_top = Some(y);
        if self.rects.len() >= MAX_ACTIVE_FLOATS {
            self.rects.retain(|r| r.y1 > y);
        }
        if h > Au::ZERO {
            self.rects.push(FloatRect {
                left,
                x0: x,
                x1: x + w,
                y0: y,
                y1: y + h,
            });
        }
        let bottom = &mut self.bottoms[usize::from(!left)];
        *bottom = (*bottom).max(Some(y + h));
        (x, y)
    }
}

/// Adjoining margins: the largest positive and most negative seen.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Strut {
    pos: Au,
    neg: Au,
}

impl Strut {
    fn of(m: Au) -> Self {
        Self {
            pos: m.max(Au::ZERO),
            neg: m.min(Au::ZERO),
        }
    }

    fn join(self, o: Self) -> Self {
        Self {
            pos: self.pos.max(o.pos),
            neg: self.neg.min(o.neg),
        }
    }

    pub fn sum(self) -> Au {
        self.pos + self.neg
    }
}

/// Block container whose in-flow children are being placed.
#[derive(Clone, Copy, Debug)]
pub struct Container {
    pub id: BoxId,
    pub width: Au,
    pub height: Option<Au>,
    /// Content origin in the coordinates of the block formatting context.
    pub bx: Au,
    pub by: Au,
}

/// Progress through a container; positions are relative to its content box.
#[derive(Default)]
pub struct Cursor {
    pub y: Au,
    pub strut: Strut,
    /// Margins so far already collapsed into the container's own top margin.
    pub at_top: bool,
    pub children: Vec<Child>,
    pub oofs: Vec<Oof>,
    pub baselines: Option<(Au, Au)>,
}

impl Cursor {
    /// Position of the next box that has no margin of its own.
    pub fn next_y(&self) -> Au {
        if self.at_top {
            self.y
        } else {
            self.y + self.strut.sum()
        }
    }

    /// Commits pending margins before content such as a line box.
    pub fn commit(&mut self) {
        self.y = self.next_y();
        self.strut = Strut::default();
        self.at_top = false;
    }

    pub fn add_baselines(&mut self, dy: Au, baselines: Option<(Au, Au)>) {
        if let Some((first, last)) = baselines {
            let first = self.baselines.map_or(first + dy, |b| b.0);
            self.baselines = Some((first, last + dy));
        }
    }

    pub fn push(&mut self, child: Child) {
        self.oofs
            .extend(child.frag.oofs.iter().map(|o| o.shifted(child.x, child.y)));
        self.children.push(child);
    }
}

impl Engine<'_> {
    /// Establishes its own formatting context, so floats and margins outside
    /// never interact with its contents.
    pub fn independent(&self, id: BoxId) -> bool {
        let node = self.node(id);
        !matches!(node.display, Display::Block | Display::ListItem)
            || node.kind != Kind::Normal
            || node.control.is_some()
            || node.style.scrolls()
            || !node.in_flow()
    }

    /// Lays out the contents of a block formatting context root.
    pub fn flow_root(&mut self, f: &Frame) -> Body {
        let mut floats = Floats::default();
        let container = Container {
            id: f.id,
            width: f.width,
            height: f.height,
            bx: Au::ZERO,
            by: Au::ZERO,
        };
        let mut cur = Cursor::default();
        self.contents(&container, &mut floats, &mut cur);
        let mut height = cur.y + cur.strut.sum();
        height = height.max(floats.bottom().unwrap_or(Au::ZERO));
        self.marker(f.id, f.width, &mut cur, &mut height);
        if let Some(Control::TextArea { rows, .. }) = &self.node(f.id).control {
            let line = self.line_height(f.id);
            height = Au::from_px(line.to_px() * f64::from(*rows));
        }
        self.build_body(f, cur, height)
    }

    /// Shifts results from content-box to border-box coordinates.
    fn build_body(&self, f: &Frame, cur: Cursor, height: Au) -> Body {
        let mut children = cur.children;
        for c in &mut children {
            c.x += f.x;
            c.y += f.y;
        }
        Body {
            children,
            height,
            baselines: cur.baselines.map(|(a, b)| (a + f.y, b + f.y)),
            oofs: cur.oofs.iter().map(|o| o.shifted(f.x, f.y)).collect(),
        }
    }

    fn contents(&mut self, c: &Container, floats: &mut Floats, cur: &mut Cursor) {
        let node = self.node(c.id);
        if node.inline_children {
            self.inline(c, floats, cur);
            return;
        }
        for &id in &node.children {
            let style = self.style(id);
            if style.is_out_of_flow() {
                cur.oofs.push(Oof::at(id, Au::ZERO, cur.next_y()));
            } else if style.is_floating() {
                let y = cur.next_y();
                let child = self.place_float(id, c, floats, y);
                cur.push(child);
            } else {
                let child = self.place_block(id, c, floats, cur);
                let baselines = child.frag.baselines;
                cur.add_baselines(child.y, baselines);
                cur.push(child);
            }
        }
    }

    /// Lays out and places float `id` no higher than `y` in container `c`.
    pub fn place_float(&mut self, id: BoxId, c: &Container, floats: &mut Floats, y: Au) -> Child {
        let style = self.style(id);
        let margin = self.margin(id, c.width);
        let mut space = Space::fill(c.width, c.height, (c.width - margin.h()).clamp0());
        space.fit = true;
        let frag = self.layout(id, &space);
        let mut top = c.by + y;
        if let Some(edge) = floats.clear(style.clear) {
            top = top.max(edge);
        }
        let (x, y) = floats.place(
            style.float == Float::Left,
            frag.w + margin.h(),
            frag.h + margin.v(),
            top,
            c.bx,
            c.bx + c.width,
        );
        let (dx, dy) = self.relative_offset(id, c.width, c.height);
        Child {
            x: x - c.bx + margin.left + dx,
            y: y - c.by + margin.top + dy,
            frag,
        }
    }

    /// Left offset of a block of width `w` between `lo` and `hi`, honoring
    /// `auto` margins and legacy `align` alignment.
    fn align_block(&self, id: BoxId, parent: BoxId, w: Au, lo: Au, hi: Au) -> Au {
        let free = (hi - lo - w).clamp0();
        let [_, right, _, left] = &self.style(id).margin;
        let text = &self.style(parent).text;
        lo + match (left.is_none(), right.is_none(), text.align) {
            (true, true, _) => free.half(),
            (true, false, _) => free,
            (false, true, _) => Au::ZERO,
            (_, _, TextAlign::BlockCenter) => free.half(),
            (_, _, TextAlign::BlockRight) => free,
            (_, _, TextAlign::BlockLeft) => Au::ZERO,
            _ if text.rtl => free,
            _ => Au::ZERO,
        }
    }

    /// Lays out in-flow block `id` at the cursor and advances past it.
    pub fn place_block(
        &mut self,
        id: BoxId,
        c: &Container,
        floats: &mut Floats,
        cur: &mut Cursor,
    ) -> Child {
        let style = self.style(id);
        let margin = self.margin(id, c.width);
        let (top, through) = self.top_strut(id, c.width);
        let joined = cur.strut.join(top);
        let mut y = if cur.at_top {
            cur.y
        } else {
            cur.y + joined.sum()
        };
        let mut cleared = false;
        if let Some(edge) = floats.clear(style.clear)
            && c.by + y < edge
        {
            y = edge - c.by;
            cleared = true;
        }

        let mut end = Strut::of(margin.bottom);
        let (x, frag) = if self.independent(id) {
            let (x, dy, frag) = self.beside_floats(id, c, floats, y);
            y = dy;
            (x, frag)
        } else {
            let space = Space::fill(c.width, c.height, (c.width - margin.h()).clamp0());
            let (border, padding) = (self.border(id), self.padding(id, c.width));
            let edges = border + padding;
            let width = self.border_width(id, &space, edges.h());
            let x = self.align_block(id, c.id, width, margin.left, c.width - margin.right);
            let height = self.definite_height(id, &space, width, &edges);
            let (min, max) = self.height_limits(id, c.height, edges.v());
            let inner = Container {
                id,
                width: (width - edges.h()).clamp0(),
                height: height.map(|h| (h - edges.v()).clamp0()),
                bx: c.bx + x + edges.left,
                by: c.by + y + edges.top,
            };
            let mut inside = Cursor {
                at_top: edges.top == Au::ZERO,
                ..Cursor::default()
            };
            self.contents(&inner, floats, &mut inside);
            let open_bottom = edges.bottom == Au::ZERO && height.is_none();
            let mut content = inside.y;
            let inner_strut = inside.strut;
            if !open_bottom {
                content += inner_strut.sum();
            }
            self.marker(id, inner.width, &mut inside, &mut content);
            let frame = Frame {
                id,
                x: edges.left,
                y: edges.top,
                width: inner.width,
                height: inner.height,
                min_height: Au::ZERO,
                max_height: Au::MAX,
            };
            let body = self.build_body(&frame, inside, content.clamp0());
            let auto = (body.height + edges.v()).min(max).max(min);
            let h = height.unwrap_or(auto);
            // Chromium drops the margin when a limit overrides the height.
            if open_bottom && h == body.height + edges.v() {
                end = end.join(inner_strut);
            }
            (x, Rc::new(self.finish(id, width, h, border, padding, body)))
        };

        if through && !cleared {
            if !cur.at_top {
                cur.strut = joined;
            }
        } else {
            cur.y = y + frag.h;
            cur.strut = if through { Strut::default() } else { end };
            cur.at_top = false;
        }
        let (dx, dy) = self.relative_offset(id, c.width, c.height);
        Child {
            x: x + dx,
            y: y + dy,
            frag,
        }
    }

    /// Lays out a formatting context root where floats leave room for it,
    /// returning its position in the container.
    fn beside_floats(
        &mut self,
        id: BoxId,
        c: &Container,
        floats: &Floats,
        mut y: Au,
    ) -> (Au, Au, Rc<Frag>) {
        let margin = self.margin(id, c.width);
        let (full_lo, full_hi) = (margin.left, c.width - margin.right);
        loop {
            let band = |h: Au| {
                let (lo, hi) = floats.band(c.by + y, h, c.bx, c.bx + c.width);
                // A negative margin still reaches out when no float is there.
                let lo = if lo > c.bx {
                    full_lo.max(lo - c.bx)
                } else {
                    full_lo
                };
                let right = hi - c.bx;
                (
                    lo,
                    if right < c.width {
                        full_hi.min(right)
                    } else {
                        full_hi
                    },
                )
            };
            let (mut lo, mut hi) = band(Au(1));
            let space = Space::fill(c.width, c.height, (hi - lo).clamp0());
            let frag = self.layout(id, &space);
            (lo, hi) = band(frag.h);
            let free = lo == full_lo && hi == full_hi;
            if free || frag.w <= hi - lo {
                return (self.align_block(id, c.id, frag.w, lo, hi), y, frag);
            }
            match floats.below(c.by, y) {
                Some(b) => y = b,
                None => return (lo, y, frag),
            }
        }
    }

    /// Margins that collapse with the top margin of `id`, and whether `id`
    /// collapses through, in which case its bottom margins are included.
    fn top_strut(&mut self, id: BoxId, cb_width: Au) -> (Strut, bool) {
        if let Some(&v) = self.struts.get(&(id, cb_width)) {
            return v;
        }
        let v = self.compute_strut(id, cb_width);
        self.struts.insert((id, cb_width), v);
        v
    }

    fn compute_strut(&mut self, id: BoxId, cb_width: Au) -> (Strut, bool) {
        let margin = self.margin(id, cb_width);
        let mut strut = Strut::of(margin.top);
        let edges = self.border(id) + self.padding(id, cb_width);
        if self.independent(id) || edges.top != Au::ZERO {
            return (strut, false);
        }
        let node = self.node(id);
        if node.inline_children {
            let ifc = self.ifc(id);
            if let Some(first) = ifc.leading_block() {
                let (inner, _) = self.top_strut(first, cb_width);
                return (strut.join(inner), false);
            }
            if !ifc.is_empty() {
                return (strut, false);
            }
        } else {
            let space = Space::fill(cb_width, None, (cb_width - margin.h()).clamp0());
            let width = self.border_width(id, &space, edges.h()) - edges.h();
            for &child in &node.children {
                if !self.node(child).in_flow() {
                    continue;
                }
                let (inner, through) = self.top_strut(child, width);
                strut = strut.join(inner);
                if !through {
                    return (strut, false);
                }
            }
        }
        let style = &node.style;
        let zero = |size| self.border_height(style, size, None, Au::ZERO);
        let flat = edges.v() == Au::ZERO
            && (style.height.is_auto() || zero(&style.height) == Some(Au::ZERO))
            && zero(&style.min[1]).unwrap_or(Au::ZERO) == Au::ZERO
            && style.aspect.is_none()
            && node.marker.is_none();
        if flat {
            strut = strut.join(Strut::of(margin.bottom));
        }
        (strut, flat)
    }

    /// Adds the outside list marker of `id`, whose content is `width` wide,
    /// beside its first line.
    fn marker(&mut self, id: BoxId, width: Au, cur: &mut Cursor, height: &mut Au) {
        let Some(text) = &self.node(id).marker else {
            return;
        };
        let font = self.font(id);
        let line = self.line_height(id);
        // An item without text is still one line tall for its marker.
        let (above, _) = half_leading(font.ascent, font.descent, line);
        let baseline = cur.baselines.map_or(above, |b| b.0);
        if cur.baselines.is_none() {
            *height = (*height).max(line);
            cur.baselines = Some((baseline, baseline));
        }
        let height = font.ascent + font.descent;
        let y = baseline - font.ascent;
        let text_style = &self.style(id).text;
        if let Some(shape) = Bullet::of(&text_style.list_type) {
            let (x, frag) = shape.place(id, font.ascent, height, width, text_style.rtl);
            let frag = Rc::new(frag);
            cur.children.push(Child { x, y, frag });
            return;
        }
        let run = self.text_run(id, text);

        let x = if self.style(id).text.rtl {
            width
        } else {
            -run.0
        };
        cur.children.push(Child {
            x,
            y,
            frag: Rc::new(Frag::new(
                id,
                run.0,
                height,
                FragKind::Text(Rc::new(TextRun {
                    glyphs: run.1,
                    baseline: font.ascent,
                })),
            )),
        });
    }

    /// Intrinsic widths of a container with block-level children.
    pub fn flow_intrinsic(&mut self, id: BoxId) -> (Au, Au) {
        let (mut min, mut max, mut floating) = (Au::ZERO, Au::ZERO, Au::ZERO);
        for &c in &self.node(id).children {
            let style = self.style(c);
            if style.is_out_of_flow() {
                continue;
            }
            let (lo, hi) = self.contribution(c);
            min = min.max(lo);
            if style.clear != Clear::None {
                max = max.max(floating);
                floating = Au::ZERO;
            }
            if style.is_floating() {
                floating += hi;
            } else if self.independent(c) {
                max = max.max(floating + hi);
                floating = Au::ZERO;
            } else {
                max = max.max(floating).max(hi);
                floating = Au::ZERO;
            }
        }
        (min, max.max(floating))
    }
}

/// Ascent and descent of a line box of height `line` around a font, splitting
/// the leading as Chromium does.
pub fn half_leading(ascent: Au, descent: Au, line: Au) -> (Au, Au) {
    let half = Au((line - ascent - descent).0.div_euclid(2)).floor();
    let above = ascent + half;
    (above, line - above)
}
