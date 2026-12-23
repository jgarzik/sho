//! Fragments placed on the page: absolute geometry, scrolling, transforms,
//! stacking order, and hit testing.

use std::collections::HashMap;
use std::rc::Rc;

use sho_gfx::display::Radii;
use sho_gfx::geom::{Affine, Rect};
use sho_guest::dom_client::NodeId;

use crate::engine::{Child, Frag, FragKind};
use crate::style::{Display, Float, Overflow, Position, Style, resolve};
use crate::tree::{BoxId, BoxNode, Tree};
use crate::unit::{Au, Sides};
use crate::value::TransformOp;

/// Index into [`Scene::nodes`].
pub type NodeIx = usize;

/// Fragment at its place on the page.
#[derive(Debug)]
pub struct Placed {
    pub frag: Rc<Frag>,
    pub parent: NodeIx,
    /// Border-box corner after scrolling, before transforms.
    pub x: Au,
    pub y: Au,
    /// Corner ignoring all scrolling, for `offsetTop` and friends.
    pub layout: (Au, Au),
    /// Transform from these coordinates to the viewport.
    pub space: usize,
    pub children: Vec<NodeIx>,
    /// Innermost clip that applies to this fragment, as an index plus one.
    pub clip: usize,
    /// Scrollable overflow extent below and right of the padding corner.
    pub extent: (Au, Au),
}

#[derive(Clone, Copy, Debug)]
pub struct Clip {
    pub rect: Rect,
    pub radii: Radii,
    pub space: usize,
    /// Enclosing clip, as an index plus one.
    pub parent: usize,
}

#[derive(Default)]
pub struct Scene {
    pub nodes: Vec<Placed>,
    pub spaces: Vec<Affine>,
    pub clips: Vec<Clip>,
    /// Fragments of each element, in document order.
    pub by_node: HashMap<NodeId, Vec<NodeIx>>,
}

/// Part of the painting order.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Step {
    /// Starts a stacking context that needs a transform or opacity layer.
    Enter(NodeIx),
    Leave(NodeIx),
    /// Decorations and replaced content of a box.
    Box(NodeIx),
    Text(NodeIx),
}

/// Offsets inherited while placing fragments.
#[derive(Clone, Copy)]
struct Origin {
    x: Au,
    y: Au,
    layout: (Au, Au),
    space: usize,
    clip: usize,
    /// Nearest scrollport as top and bottom edges, for sticky positioning.
    port: (Au, Au),
}

/// Scroll offsets by element; node `0` is the viewport.
pub type Scrolls = HashMap<NodeId, (Au, Au)>;

pub fn px_rect(x: Au, y: Au, w: Au, h: Au) -> Rect {
    Rect::new(x.to_f32(), y.to_f32(), w.to_f32(), h.to_f32())
}

/// Moves the edges of `r` to whole pixels, as Chromium does before painting a
/// box. Boxes with any extent stay at least a pixel wide.
pub fn snap(r: Rect) -> Rect {
    let axis = |at: f32, len: f32| {
        let from = (at + 0.5).floor();
        let size = (at + len + 0.5).floor() - from;
        (
            from,
            if size == 0.0 && len > 1.0 / 16.0 {
                1.0
            } else {
                size
            },
        )
    };
    let ((x, w), (y, h)) = (axis(r.x, r.w), axis(r.y, r.h));
    Rect::new(x, y, w, h)
}

/// Used corner radii for a `w` by `h` border box, scaled down so adjacent
/// corners never overlap.
pub fn radii(style: &Style, w: Au, h: Au) -> Radii {
    let Some(corners) = &style.radius else {
        return [0.0; 8];
    };
    let mut out = [0.0f32; 8];
    for (i, [x, y]) in corners.iter().enumerate() {
        out[i * 2] = x.resolve(w.to_px()).max(0.0) as f32;
        out[i * 2 + 1] = y.resolve(h.to_px()).max(0.0) as f32;
    }
    let (w, h) = (w.to_f32(), h.to_f32());
    let mut scale = 1.0f32;
    for (sum, side) in [
        (out[0] + out[2], w),
        (out[4] + out[6], w),
        (out[3] + out[5], h),
        (out[1] + out[7], h),
    ] {
        if sum > side && sum > 0.0 {
            scale = scale.min(side / sum);
        }
    }
    out.map(|r| r * scale)
}

/// Radii of the edge `inset` inside a border box.
pub fn inner_radii(outer: &Radii, inset: &Sides) -> Radii {
    let [t, r, b, l] = inset.px();
    let sides = [l, t, r, t, r, b, l, b];
    std::array::from_fn(|i| (outer[i] - sides[i]).max(0.0))
}

/// Transform of `style` about its origin for the border box at (`x`, `y`).
fn local_transform(style: &Style, x: Au, y: Au, w: Au, h: Au) -> Affine {
    let half = |v: Au| v.to_px() / 2.0;
    let (ox, oy) = match &style.rare.transform_origin {
        Some([ox, oy]) => (ox.resolve(w.to_px()), oy.resolve(h.to_px())),
        None => (half(w), half(h)),
    };
    let (ox, oy) = ((x.to_px() + ox) as f32, (y.to_px() + oy) as f32);
    let mut m = Affine::translate(ox, oy);
    for op in &style.rare.transform {
        m = m.then_inner(&match op {
            TransformOp::Translate(x, y) => {
                Affine::translate(x.resolve(w.to_px()) as f32, y.resolve(h.to_px()) as f32)
            }
            TransformOp::Matrix(a) => *a,
        });
    }
    m.then_inner(&Affine::translate(-ox, -oy))
}

impl Scene {
    /// Places the fragment tree `root` of a viewport-sized layout.
    pub fn build(tree: &Tree, root: &Rc<Frag>, scrolls: &Scrolls) -> Self {
        let mut s = Self {
            spaces: vec![Affine::IDENTITY],
            ..Self::default()
        };
        let origin = Origin {
            x: Au::ZERO,
            y: Au::ZERO,
            layout: (Au::ZERO, Au::ZERO),
            space: 0,
            clip: 0,
            port: (Au::ZERO, root.h),
        };
        s.nodes.push(Placed {
            frag: Rc::clone(root),
            parent: 0,
            x: Au::ZERO,
            y: Au::ZERO,
            layout: (Au::ZERO, Au::ZERO),
            space: 0,
            children: Vec::new(),
            clip: 0,
            extent: (Au::ZERO, Au::ZERO),
        });
        let (sx, sy) = scrolls.get(&0).copied().unwrap_or_default();
        let mut extent = (root.w, root.h);
        for c in &root.children {
            let fixed = tree.boxes[c.frag.id].style.position == Position::Fixed;
            let mut o = origin;
            if !fixed {
                (o.x, o.y) = (-sx, -sy);
            }
            (o.x, o.y) = (o.x + c.x, o.y + c.y);
            o.layout = (c.x, c.y);
            let ix = s.place(tree, &c.frag, 0, o, None, scrolls);
            if !fixed {
                let n = &s.nodes[ix];
                extent.0 = extent.0.max(c.x + n.frag.w).max(c.x + n.extent.0);
                extent.1 = extent.1.max(c.y + n.frag.h).max(c.y + n.extent.1);
            }
            s.nodes[0].children.push(ix);
        }
        s.nodes[0].extent = extent;
        s
    }

    /// Distance a sticky box moves from its place in flow.
    fn sticky(style: &Style, o: &Origin, frag: &Frag, container: (Au, Au)) -> Au {
        let port_h = o.port.1 - o.port.0;
        let inset = |i: usize| {
            style.inset[i]
                .as_ref()
                .and_then(|c| resolve(c, Some(port_h)))
        };
        let mut dy = Au::ZERO;
        if let Some(bottom) = inset(2) {
            let limit = o.port.1 - bottom - frag.h;
            dy = (limit - o.y)
                .min(Au::ZERO)
                .max((container.0 - o.y).min(Au::ZERO));
        }
        if let Some(top) = inset(0) {
            let limit = o.port.0 + top;
            let room = (container.1 - frag.h - o.y).clamp0();
            dy = dy.max((limit - o.y).clamp0().min(room));
        }
        dy
    }

    fn place(
        &mut self,
        tree: &Tree,
        frag: &Rc<Frag>,
        parent: NodeIx,
        mut o: Origin,
        container: Option<(Au, Au)>,
        scrolls: &Scrolls,
    ) -> NodeIx {
        let node = &tree.boxes[frag.id];
        let style = &node.style;
        // Text belongs to its parent element, but only its own box matters.
        let is_box = matches!(frag.kind, FragKind::Box);
        if style.position == Position::Sticky
            && is_box
            && let Some(container) = container
        {
            o.y += Self::sticky(style, &o, frag, container);
        }
        if is_box && style.has_transform() {
            let local = local_transform(style, o.x, o.y, frag.w, frag.h);
            self.spaces.push(self.spaces[o.space].then_inner(&local));
            o.space = self.spaces.len() - 1;
        }
        let ix = self.nodes.len();
        // A list marker is text without being its item's box.
        if node.node != 0 && (node.is_text() || !frag.kind.is_text()) {
            self.by_node.entry(node.node).or_default().push(ix);
        }
        let mut inner = o;
        if is_box && style.clips() && !node.is_viewport {
            let b = frag.border;
            let (w, h) = (frag.w - b.h(), frag.h - b.v());
            let mut rect = px_rect(o.x + b.left, o.y + b.top, w, h);
            // `clip` on one axis leaves the other unbounded.
            if style.overflow[0] == Overflow::Visible {
                (rect.x, rect.w) = (-1e7, 2e7);
            }
            if style.overflow[1] == Overflow::Visible {
                (rect.y, rect.h) = (-1e7, 2e7);
            }
            self.clips.push(Clip {
                rect,
                radii: inner_radii(&radii(style, frag.w, frag.h), &b),
                space: o.space,
                parent: o.clip,
            });
            inner.clip = self.clips.len();
            if style.scrolls() {
                inner.port = (o.y + b.top, o.y + b.top + h);
                let (sx, sy) = scrolls.get(&node.node).copied().unwrap_or_default();
                (inner.x, inner.y) = (inner.x - sx, inner.y - sy);
            }
        }
        self.nodes.push(Placed {
            frag: Rc::clone(frag),
            parent,
            x: o.x,
            y: o.y,
            layout: o.layout,
            space: o.space,
            children: Vec::with_capacity(frag.children.len()),
            clip: o.clip,
            extent: (Au::ZERO, Au::ZERO),
        });
        let mut extent = (Au::ZERO, Au::ZERO);
        let edges = frag.border + frag.padding;
        let content = (
            inner.y + edges.top,
            inner.y + frag.h.max(edges.v()) - edges.bottom,
        );
        for c in &frag.children {
            let mut at = inner;
            (at.x, at.y) = (at.x + c.x, at.y + c.y);
            at.layout = (at.layout.0 + c.x, at.layout.1 + c.y);
            let child = self.place(tree, &c.frag, ix, at, Some(content), scrolls);
            self.nodes[ix].children.push(child);
            let n = &self.nodes[child];
            let (mut w, mut h) = (c.frag.w, c.frag.h);
            let child_style = &tree.boxes[c.frag.id].style;
            let holds = c.frag.kind.is_text() || !child_style.clips();
            if holds {
                (w, h) = (w.max(n.extent.0), h.max(n.extent.1));
            }
            let (mut right, mut bottom) = (c.x + w, c.y + h);
            if n.space != inner.space {
                // Transforms move what can be scrolled to.
                let local = local_transform(child_style, c.x, c.y, c.frag.w, c.frag.h);
                let r = local.bounds(&px_rect(c.x, c.y, w, h));
                right = Au::from_px(f64::from(r.right()));
                bottom = Au::from_px(f64::from(r.bottom()));
            }
            if child_style.position != Position::Fixed {
                extent = (extent.0.max(right), extent.1.max(bottom));
            }
        }
        if is_box && style.scrolls() {
            // End padding is part of the scrollable area.
            let in_flow = |c: &&Child| !tree.boxes[c.frag.id].style.is_out_of_flow();
            for c in frag.children.iter().filter(in_flow) {
                extent.0 = extent.0.max(c.x + c.frag.w + frag.padding.right);
                extent.1 = extent.1.max(c.y + c.frag.h + frag.padding.bottom);
            }
        }
        self.nodes[ix].extent = extent;
        ix
    }

    /// Viewport rectangle of `rect`, given in the space of node `ix`.
    pub fn to_viewport(&self, ix: NodeIx, rect: &Rect) -> Rect {
        let m = &self.spaces[self.nodes[ix].space];
        if *m == Affine::IDENTITY {
            *rect
        } else {
            m.bounds(rect)
        }
    }

    /// Painting order (CSS 2.2 appendix E) from back to front.
    pub fn order(&self, tree: &Tree) -> Vec<Step> {
        let mut out = Vec::with_capacity(self.nodes.len());
        if self.nodes.is_empty() {
            return out;
        }
        let v = Order { scene: self, tree };
        v.context(0, &mut out);
        out
    }

    /// Topmost element at a viewport point.
    pub fn hit(&self, tree: &Tree, x: f32, y: f32) -> Option<NodeIx> {
        self.hit_collect(tree, x, y, true).into_iter().next()
    }

    /// Every hit-testable fragment at a viewport point, topmost first.
    pub fn hits(&self, tree: &Tree, x: f32, y: f32) -> Vec<NodeIx> {
        self.hit_collect(tree, x, y, false)
    }

    fn hit_collect(&self, tree: &Tree, x: f32, y: f32, first_only: bool) -> Vec<NodeIx> {
        let mut out = Vec::new();
        let mut inverse: HashMap<usize, Option<Affine>> = HashMap::new();
        let mut local = |space: usize| {
            let m = inverse
                .entry(space)
                .or_insert_with(|| self.spaces[space].invert());
            m.map(|m| m.apply(x, y))
        };
        let inside = |(px, py): (f32, f32), r: &Rect, radii: &Radii| {
            // Like Chromium, a point covers the pixel to its lower right.
            px + 1.0 > r.x && px < r.right() && py + 1.0 > r.y && py < r.bottom() && {
                // Outside a corner ellipse is outside the box.
                let corners = [
                    (r.x, r.y, 1.0, 1.0),
                    (r.right(), r.y, -1.0, 1.0),
                    (r.right(), r.bottom(), -1.0, -1.0),
                    (r.x, r.bottom(), 1.0, -1.0),
                ];
                corners.iter().enumerate().all(|(i, (cx, cy, sx, sy))| {
                    let (rx, ry) = (radii[i * 2], radii[i * 2 + 1]);
                    let (dx, dy) = ((px - cx) * sx, (py - cy) * sy);
                    if dx >= rx || dy >= ry {
                        return true;
                    }
                    let (u, v) = ((rx - dx) / rx, (ry - dy) / ry);
                    u * u + v * v <= 1.0
                })
            }
        };
        for step in self.order(tree).into_iter().rev() {
            let (Step::Box(ix) | Step::Text(ix)) = step else {
                continue;
            };
            let n = &self.nodes[ix];
            let node = &tree.boxes[n.frag.id];
            // Table rows only group cells; the gaps belong to the table.
            let row = matches!(
                node.display,
                Display::Row | Display::Column | Display::ColumnGroup
            ) || node.display.is_row_group();

            if ix == 0 || row || !node.style.text.hit_testable || !node.style.text.visible {
                continue;
            }
            let Some(p) = local(n.space) else { continue };
            let corner = if matches!(n.frag.kind, FragKind::Box) {
                radii(&node.style, n.frag.w, n.frag.h)
            } else {
                [0.0; 8]
            };
            if !inside(p, &px_rect(n.x, n.y, n.frag.w, n.frag.h), &corner) {
                continue;
            }
            let mut clip = n.clip;
            let visible = loop {
                let Some(c) = clip.checked_sub(1).map(|i| &self.clips[i]) else {
                    break true;
                };
                if !local(c.space).is_some_and(|p| inside(p, &c.rect, &c.radii)) {
                    break false;
                }
                clip = c.parent;
            };
            if visible {
                out.push(ix);
                if first_only {
                    break;
                }
            }
        }
        out
    }
}

struct Order<'a> {
    scene: &'a Scene,
    tree: &'a Tree,
}

/// Positioned descendants of a stacking context by z-order.
#[derive(Default)]
struct Layers {
    /// Z-index, node, and whether it is a full stacking context.
    entries: Vec<(i32, NodeIx, bool)>,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Phase {
    Blocks,
    Floats,
    Inlines,
}

impl Order<'_> {
    fn info(&self, ix: NodeIx) -> (&Placed, &BoxNode) {
        let n = &self.scene.nodes[ix];
        (n, &self.tree.boxes[n.frag.id])
    }

    fn is_item(&self, ix: NodeIx) -> bool {
        let (_, parent) = self.info(self.scene.nodes[ix].parent);
        matches!(
            parent.display,
            Display::Flex | Display::InlineFlex | Display::Grid | Display::InlineGrid
        )
    }

    /// `Some(true)` for a stacking context, `Some(false)` for a positioned
    /// box that only paints atomically.
    fn layer(&self, ix: NodeIx) -> Option<(i32, bool)> {
        let (n, node) = self.info(ix);
        if n.frag.kind.is_text() || matches!(n.frag.kind, FragKind::Wrapper) {
            return None;
        }
        let s = &node.style;
        let positioned = s.is_positioned();
        let z = s
            .z_index
            .filter(|_| positioned || (ix != 0 && self.is_item(ix)));
        let context = z.is_some()
            || s.opacity < 1.0
            || s.contains_fixed()
            || s.isolate
            || matches!(s.position, Position::Fixed | Position::Sticky);
        if context {
            Some((z.unwrap_or(0), true))
        } else if positioned {
            Some((0, false))
        } else {
            None
        }
    }

    /// Collects positioned descendants belonging to the current context.
    fn gather(&self, ix: NodeIx, layers: &mut Layers) {
        for &c in &self.scene.nodes[ix].children {
            match self.layer(c) {
                Some((z, true)) => layers.entries.push((z, c, true)),
                Some((z, false)) => {
                    layers.entries.push((z, c, false));
                    self.gather(c, layers);
                }
                None => self.gather(c, layers),
            }
        }
    }

    fn context(&self, ix: NodeIx, out: &mut Vec<Step>) {
        let mut layers = Layers::default();
        self.gather(ix, &mut layers);
        // Stable: equal z-indexes stay in document order. Fragments of
        // out-of-flow boxes come after their siblings, so order by box.
        layers
            .entries
            .sort_by_key(|&(z, n, _)| (z, self.scene.nodes[n].frag.id));
        out.push(Step::Enter(ix));
        self.own_box(ix, out);
        let paint = |out: &mut Vec<Step>, range: &dyn Fn(i32) -> bool| {
            for &(z, n, context) in &layers.entries {
                if range(z) {
                    if context {
                        self.context(n, out);
                    } else {
                        self.atomic(n, out);
                    }
                }
            }
        };
        paint(out, &|z| z < 0);
        self.phases(ix, out);
        paint(out, &|z| z >= 0);
        out.push(Step::Leave(ix));
    }

    fn own_box(&self, ix: NodeIx, out: &mut Vec<Step>) {
        if !matches!(self.scene.nodes[ix].frag.kind, FragKind::Wrapper) {
            out.push(Step::Box(ix));
        }
    }

    /// Paints a box as if it were a stacking context, leaving positioned
    /// descendants to the real one.
    fn atomic(&self, ix: NodeIx, out: &mut Vec<Step>) {
        self.own_box(ix, out);
        self.phases(ix, out);
    }

    fn phases(&self, ix: NodeIx, out: &mut Vec<Step>) {
        for phase in [Phase::Blocks, Phase::Floats, Phase::Inlines] {
            self.walk(ix, phase, out);
        }
    }

    fn walk(&self, ix: NodeIx, phase: Phase, out: &mut Vec<Step>) {
        for &c in &self.scene.nodes[ix].children {
            if self.layer(c).is_some() {
                continue;
            }
            let (n, node) = self.info(c);
            match n.frag.kind {
                FragKind::Text(_) | FragKind::Bullet(..) => {
                    if phase == Phase::Inlines {
                        out.push(Step::Text(c));
                    }
                }
                FragKind::Inline { .. } => {
                    if phase == Phase::Inlines {
                        out.push(Step::Box(c));
                    }
                    self.walk(c, phase, out);
                }
                FragKind::Wrapper => self.walk(c, phase, out),
                FragKind::Box => {
                    if node.style.float != Float::None && !self.is_item(c) {
                        if phase == Phase::Floats {
                            self.atomic(c, out);
                        }
                    } else if node.display.is_inline_level() || self.is_item(c) {
                        if phase == Phase::Inlines {
                            self.atomic(c, out);
                        }
                    } else {
                        if phase == Phase::Blocks {
                            out.push(Step::Box(c));
                        }
                        self.walk(c, phase, out);
                    }
                }
            }
        }
    }
}

/// Opacity of box-tree ancestors that are not fragment ancestors of `ix`: an
/// absolutely positioned box escapes them in geometry but not in effect.
pub fn escaped_opacity(scene: &Scene, tree: &Tree, ix: NodeIx) -> f32 {
    let n = &scene.nodes[ix];
    let mut id: BoxId = n.frag.id;
    if ix == 0 || !tree.boxes[id].style.is_out_of_flow() {
        return 1.0;
    }
    let stop = scene.nodes[n.parent].frag.id;
    let mut opacity = 1.0;
    while Some(id) != tree.root {
        id = tree.boxes[id].parent;
        if id == stop && n.parent != 0 {
            break;
        }
        opacity *= tree.boxes[id].style.opacity;
    }
    opacity
}
