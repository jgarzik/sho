//! Sandboxed CSS layout for `shomado` (`shomado-layout`).
//!
//! [`Layout::update`] builds a box tree from the DOM and its computed styles,
//! lays it out, and places the resulting fragments. Everything else is a query
//! on that result: CSSOM rectangles and metrics, scroll offsets, hit testing,
//! and a display list for the rasterizer.
//!
//! Layout is a pure function of the document, styles, fonts, natural image
//! sizes, and viewport. Scrolling only re-places existing fragments.
//!
//! On `wasm32-unknown-unknown` the crate exports the `layout_*` scalar ABI and
//! imports its peers `"dom"`, `"css"`, and `"font"`. Native callers pass their
//! own [`peers::Styles`] and [`peers::Fonts`].

#[cfg(target_arch = "wasm32")]
mod abi;
mod engine;
mod flex;
mod flow;
mod fonts;
mod grid;
mod inline;
mod linebreak;
mod paint;
pub mod peers;
mod scene;
mod style;
mod table;
mod tree;
mod unit;
mod value;

use std::collections::{HashMap, HashSet};
use std::rc::Rc;

use sho_gfx::geom::Rect;
use sho_guest::dom_client::{DomError, DomRead, NodeId, PeerResult};

pub use sho_gfx;
pub use style::PROPERTIES;
pub use tree::Natural;

use engine::{Engine, Frag, FragKind};
use fonts::FontSet;
use peers::{Fonts, Styles};
use scene::{NodeIx, Scene, Scrolls, px_rect};
use style::{Display, Position};
use tree::{Control, Source, StyleCache, Tree};
use unit::Au;
use value::Image;

/// Largest viewport side in CSS pixels.
pub const MAX_VIEWPORT: i32 = 1 << 20;

/// Which boxes [`Layout::rects`] reports.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(i32)]
pub enum RectKind {
    /// `getBoundingClientRect`: one viewport rectangle.
    Bounding = 0,
    /// `getClientRects`: one viewport rectangle per fragment.
    Client = 1,
    /// Padding box, untransformed and relative to the viewport.
    Padding = 2,
    /// Content box, untransformed and relative to the viewport.
    Content = 3,
}

impl RectKind {
    pub const fn from_i32(v: i32) -> Option<Self> {
        Some(match v {
            0 => Self::Bounding,
            1 => Self::Client,
            2 => Self::Padding,
            3 => Self::Content,
            _ => return None,
        })
    }
}

/// CSSOM View integer metrics of one element.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Metrics {
    /// Element that `offset_left` and `offset_top` are relative to, or `0`.
    pub offset_parent: NodeId,
    pub offset_left: i32,
    pub offset_top: i32,
    pub offset_width: i32,
    pub offset_height: i32,
    pub client_left: i32,
    pub client_top: i32,
    pub client_width: i32,
    pub client_height: i32,
    pub scroll_left: i32,
    pub scroll_top: i32,
    pub scroll_width: i32,
    pub scroll_height: i32,
}

impl Metrics {
    /// Fields in declaration order, as the wasm ABI returns them.
    pub fn words(&self) -> [i64; 13] {
        [
            self.offset_parent,
            self.offset_left.into(),
            self.offset_top.into(),
            self.offset_width.into(),
            self.offset_height.into(),
            self.client_left.into(),
            self.client_top.into(),
            self.client_width.into(),
            self.client_height.into(),
            self.scroll_left.into(),
            self.scroll_top.into(),
            self.scroll_width.into(),
            self.scroll_height.into(),
        ]
    }
}

/// Layout of one document in one viewport.
#[derive(Default)]
pub struct Layout {
    size: (Au, Au),
    fonts: FontSet,
    cache: StyleCache,
    naturals: HashMap<NodeId, Natural>,
    images: HashMap<String, Natural>,
    control_values: HashMap<NodeId, String>,
    control_checked: HashMap<NodeId, bool>,
    scrolls: Scrolls,
    /// Document and DOM revision of the current result.
    current: Option<(NodeId, u64)>,
    tree: Tree,
    root: Option<Rc<Frag>>,
    scene: Scene,
}

impl Layout {
    /// Creates a layout for a viewport in CSS pixels.
    pub fn new(width: i32, height: i32) -> Self {
        let mut out = Self::default();
        out.set_viewport(width, height);
        out
    }

    pub fn set_viewport(&mut self, width: i32, height: i32) {
        let side = |v: i32| Au::px(v.clamp(0, MAX_VIEWPORT));
        self.size = (side(width), side(height));
        self.current = None;
    }

    /// Makes `font` available as `family`. Registering `serif`, `sans-serif`,
    /// or `monospace` defines that generic family.
    pub fn add_font(&mut self, family: &str, weight: u16, italic: bool, font: i64) {
        self.fonts.add(family, weight, italic, font);
        self.current = None;
    }

    /// Sets the natural size of a replaced element and its image handle.
    pub fn set_natural(&mut self, node: NodeId, natural: Natural) {
        if self.naturals.insert(node, natural) != Some(natural) {
            self.current = None;
        }
    }

    /// Provides the image behind a CSS `url()`, spelled as in the stylesheet.
    pub fn set_image(&mut self, url: &str, natural: Natural) {
        self.images.insert(url.to_owned(), natural);
    }

    /// Sets or clears a form control's live value override (e.g. `input.value`).
    pub fn set_control_value(&mut self, node: NodeId, value: Option<String>) {
        let changed = match value {
            Some(v) => {
                if self.control_values.get(&node) == Some(&v) {
                    false
                } else {
                    self.control_values.insert(node, v);
                    true
                }
            }
            None => self.control_values.remove(&node).is_some(),
        };
        if changed {
            self.current = None;
        }
    }

    /// Sets or clears a checkbox/radio control's live checked state override.
    pub fn set_control_checked(&mut self, node: NodeId, checked: Option<bool>) {
        let changed = match checked {
            Some(v) => self.control_checked.insert(node, v) != Some(v),
            None => self.control_checked.remove(&node).is_some(),
        };
        if changed {
            self.current = None;
        }
    }

    /// Forces the next [`Self::update`] to run, as after a stylesheet change.
    pub fn invalidate(&mut self) {
        self.current = None;
    }

    /// Brings the layout up to date with `doc`, returning whether anything had
    /// to be recomputed.
    pub fn update(
        &mut self,
        dom: &dyn DomRead,
        doc: NodeId,
        styles: &mut dyn Styles,
        fonts: &mut dyn Fonts,
    ) -> PeerResult<bool> {
        let revision = dom.revision()?;
        if self.current == Some((doc, revision)) {
            return Ok(false);
        }
        self.current = None;
        self.fonts.reset();
        let src = Source {
            dom,
            styles,
            cache: &mut self.cache,
            naturals: &self.naturals,
            control_values: &self.control_values,
            control_checked: &self.control_checked,
        };
        self.tree = tree::build(src, doc)?;
        self.root = Engine::new(&self.tree, &mut self.fonts, fonts).run(self.size.0, self.size.1);
        // Forget state of elements that no longer have boxes.
        let live = &self.tree.by_node;
        self.scrolls.retain(|n, _| *n == 0 || live.contains_key(n));
        self.place();
        // New sizes may leave less to scroll.
        let clamped: Vec<_> = self
            .scrolls
            .iter()
            .map(|(&n, &at)| (n, self.clamp_scroll(n, at)))
            .collect();
        let changed = clamped.iter().any(|(n, at)| self.scrolls[n] != *at);
        if changed {
            self.scrolls = clamped.into_iter().collect();
            self.place();
        }
        self.current = Some((doc, revision));
        Ok(true)
    }

    fn place(&mut self) {
        self.scene = match &self.root {
            Some(root) => Scene::build(&self.tree, root, &self.scrolls),
            None => Scene::default(),
        };
    }

    fn placed(&self, node: NodeId) -> PeerResult<&[NodeIx]> {
        self.scene
            .by_node
            .get(&node)
            .map(Vec::as_slice)
            .ok_or(DomError::Missing)
    }

    /// Document size: at least the viewport, plus everything overflowing it.
    pub fn page_size(&self) -> (f64, f64) {
        let extent = self.scene.nodes.first().map_or(self.size, |n| n.extent);
        (extent.0.to_px(), extent.1.to_px())
    }

    /// Rectangles of `node`; fails with `Missing` when it has no box.
    pub fn rects(&self, node: NodeId, kind: RectKind) -> PeerResult<Vec<Rect>> {
        let frags = self.placed(node)?;
        let border_box = |ix: NodeIx| {
            let n = &self.scene.nodes[ix];
            self.scene
                .to_viewport(ix, &px_rect(n.x, n.y, n.frag.w, n.frag.h))
        };
        Ok(match kind {
            RectKind::Client => frags.iter().map(|&ix| border_box(ix)).collect(),
            RectKind::Bounding => {
                let first = border_box(frags[0]);
                let all = frags.iter().map(|&ix| border_box(ix));
                // Empty rectangles count only when there is nothing else.
                let union = all.filter(|r| !r.is_empty()).reduce(|a, b| a.union(&b));
                vec![union.unwrap_or(first)]
            }
            RectKind::Padding | RectKind::Content => {
                let n = &self.scene.nodes[frags[0]];
                let mut edges = n.frag.border;
                if kind == RectKind::Content {
                    edges = edges + n.frag.padding;
                }
                vec![px_rect(
                    n.x + edges.left,
                    n.y + edges.top,
                    (n.frag.w - edges.h()).clamp0(),
                    (n.frag.h - edges.v()).clamp0(),
                )]
            }
        })
    }

    /// CSSOM View metrics of `node`; fails with `Missing` when it has no box.
    pub fn metrics(&self, node: NodeId) -> PeerResult<Metrics> {
        let frags = self.placed(node)?;
        let n = &self.scene.nodes[frags[0]];
        let id = n.frag.id;
        let boxes = &self.tree.boxes;
        let is_root = self.tree.root == Some(id);
        let mut m = Metrics::default();

        // Union of fragments in layout coordinates, for wrapped inlines.
        let (first_left, first_top) = n.layout;
        let (mut left, mut top) = n.layout;
        let (mut right, mut bottom) = (left + n.frag.w, top + n.frag.h);
        for &ix in &frags[1..] {
            let f = &self.scene.nodes[ix];
            left = left.min(f.layout.0);
            top = top.min(f.layout.1);
            right = right.max(f.layout.0 + f.frag.w);
            bottom = bottom.max(f.layout.1 + f.frag.h);
        }
        let mut origin = (Au::ZERO, Au::ZERO);
        let is_body = self.tree.body == Some(id);
        if !is_root && !is_body && boxes[id].style.position != Position::Fixed {
            let mut at = id;
            while Some(at) != self.tree.root {
                at = boxes[at].parent;
                let b = &boxes[at];
                let holds = b.style.contains_absolute()
                    || self.tree.body == Some(at)
                    || (b.is_table_element && !boxes[id].style.is_positioned());
                if b.node == 0 || !holds {
                    continue;
                }
                m.offset_parent = b.node;
                if self.tree.body != Some(at) || b.style.contains_absolute() {
                    let p = &self.scene.nodes[self.placed(b.node)?[0]];
                    origin = (
                        p.layout.0 + p.frag.border.left,
                        p.layout.1 + p.frag.border.top,
                    );
                }
                break;
            }
        }
        if boxes[id].is_text() {
            // `<br>` has rectangles but no metrics.
            return Ok(m);
        }
        m.offset_width = (right - left).round();
        m.offset_height = (bottom - top).round();
        if !is_body {
            m.offset_left = (first_left - origin.0).round();
            m.offset_top = (first_top - origin.1).round();
        }

        let scroll = self.scroll_of(node);
        (m.scroll_left, m.scroll_top) = (scroll.0.round(), scroll.1.round());
        if is_root {
            // The root reports the viewport and the whole page.
            let extent = self.scene.nodes[0].extent;
            (m.client_width, m.client_height) = (self.size.0.round(), self.size.1.round());
            (m.scroll_width, m.scroll_height) = (extent.0.round(), extent.1.round());
        } else if matches!(n.frag.kind, FragKind::Box) {
            let b = n.frag.border;
            (m.client_left, m.client_top) = (b.left.round(), b.top.round());
            let (w, h) = self.scroll_size(frags[0]);
            m.client_width = (n.frag.w - b.h()).clamp0().round();
            m.client_height = (n.frag.h - b.v()).clamp0().round();
            (m.scroll_width, m.scroll_height) = (w.round(), h.round());
            if let Some(Control::Input { .. }) = boxes[id].control {
                // Chromium reports the inner editor of text fields.
                m.client_left += n.frag.padding.left.round();
                m.client_width -= n.frag.padding.h().round();
                m.scroll_width -= n.frag.padding.h().round();
            }
            if matches!(boxes[id].display, Display::Table | Display::InlineTable) {
                (m.client_width, m.client_height) = (m.offset_width, m.offset_height);
            }
        }
        Ok(m)
    }

    /// Scrollable size of a box, at least its padding box.
    fn scroll_size(&self, ix: NodeIx) -> (Au, Au) {
        let n = &self.scene.nodes[ix];
        let b = n.frag.border;
        (
            (n.extent.0 - b.left).max(n.frag.w - b.h()).clamp0(),
            (n.extent.1 - b.top).max(n.frag.h - b.v()).clamp0(),
        )
    }

    fn is_root(&self, node: NodeId) -> bool {
        let root = self.tree.root.map(|r| self.tree.boxes[r].node);
        node == 0 || root == Some(node)
    }

    fn scroll_of(&self, node: NodeId) -> (Au, Au) {
        let key = if self.is_root(node) { 0 } else { node };
        self.scrolls.get(&key).copied().unwrap_or_default()
    }

    fn clamp_scroll(&self, node: NodeId, at: (Au, Au)) -> (Au, Au) {
        let room = if node == 0 {
            let extent = self.scene.nodes.first().map_or(self.size, |n| n.extent);
            (extent.0 - self.size.0, extent.1 - self.size.1)
        } else {
            let Some(&ix) = self.scene.by_node.get(&node).and_then(|v| v.first()) else {
                return (Au::ZERO, Au::ZERO);
            };
            let n = &self.scene.nodes[ix];
            if !self.tree.boxes[n.frag.id].style.scrolls() {
                return (Au::ZERO, Au::ZERO);
            }
            let (w, h) = self.scroll_size(ix);
            let b = n.frag.border;
            (w - (n.frag.w - b.h()), h - (n.frag.h - b.v()))
        };
        (at.0.min(room.0).clamp0(), at.1.min(room.1).clamp0())
    }

    /// Scrolls `node`, or the viewport for `0` or the root element, to an
    /// offset in CSS pixels. Returns whether the position changed.
    pub fn scroll_to(&mut self, node: NodeId, x: f64, y: f64) -> bool {
        let key = if self.is_root(node) { 0 } else { node };
        let at = self.clamp_scroll(key, (Au::from_px(x), Au::from_px(y)));
        if at == self.scroll_of(key) {
            return false;
        }
        self.scrolls.insert(key, at);
        self.place();
        true
    }

    /// Topmost element at a viewport point, or `0` outside the viewport.
    pub fn hit(&self, x: f64, y: f64) -> NodeId {
        let inside = |v: f64, side: Au| v >= 0.0 && v < side.to_px();
        let Some(root) = self.tree.root else { return 0 };
        if !inside(x, self.size.0) || !inside(y, self.size.1) {
            return 0;
        }
        let hit = self.scene.hit(&self.tree, x as f32, y as f32);
        let mut id = hit.map_or(root, |ix| self.scene.nodes[ix].frag.id);
        // Text and anonymous boxes report the element around them.
        while id != root && (self.tree.boxes[id].is_text() || self.tree.boxes[id].node == 0) {
            id = self.tree.boxes[id].parent;
        }
        self.tree.boxes[id].node
    }

    /// All elements at a viewport point in paint order (topmost first),
    /// ending with the root element when inside the viewport.
    pub fn hits(&self, x: f64, y: f64) -> Vec<NodeId> {
        let inside = |v: f64, side: Au| v >= 0.0 && v < side.to_px();
        let Some(root) = self.tree.root else {
            return Vec::new();
        };
        if !inside(x, self.size.0) || !inside(y, self.size.1) {
            return Vec::new();
        }
        let mut seen = HashSet::new();
        let mut out = Vec::new();
        for ix in self.scene.hits(&self.tree, x as f32, y as f32) {
            let mut id = self.scene.nodes[ix].frag.id;
            while id != root && (self.tree.boxes[id].is_text() || self.tree.boxes[id].node == 0) {
                id = self.tree.boxes[id].parent;
            }
            let node = self.tree.boxes[id].node;
            if node != 0 && seen.insert(node) {
                out.push(node);
            }
        }
        let root_node = self.tree.boxes[root].node;
        if root_node != 0 && seen.insert(root_node) {
            out.push(root_node);
        }
        out
    }

    /// Stylesheet image URLs in use that have no image yet, sorted.
    pub fn missing_images(&self) -> Vec<&str> {
        let mut urls: Vec<&str> = self
            .tree
            .boxes
            .iter()
            .flat_map(|b| &b.style.rare.backgrounds)
            .filter_map(|b| match &b.image {
                Some(Image::Url(url)) if !self.images.contains_key(url) => Some(url.as_str()),
                _ => None,
            })
            .collect::<HashSet<_>>()
            .into_iter()
            .collect();
        urls.sort_unstable();
        urls
    }

    /// Encodes the current page as a `sho_gfx::display` list.
    pub fn paint(&self) -> PeerResult<Vec<u8>> {
        paint::paint(&paint::Input {
            scene: &self.scene,
            tree: &self.tree,
            fonts: &self.fonts,
            images: &self.images,
        })
    }
}

#[cfg(test)]
mod tests;
