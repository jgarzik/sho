//! Box tree construction: flat DOM tree plus computed styles in, boxes with
//! every anonymous wrapper CSS requires out.

use std::collections::HashMap;
use std::rc::Rc;

use sho_guest::dom_client::{DomRead, GetKey, Namespace, NodeId, NodeKind, PeerResult};

use crate::peers::Styles;
use crate::style::{Display, Overflow, PROPERTIES, Style};

/// Index into [`Tree::boxes`]. Order is document order, so it doubles as the
/// paint-order tie breaker.
pub type BoxId = usize;

/// Boxes beyond this depth are not generated; it bounds layout recursion.
const MAX_DEPTH: usize = 128;
/// Maximum boxes in one document.
const MAX_BOXES: usize = 1 << 19;

/// Natural dimensions of a replaced element in CSS pixels.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Natural {
    pub width: Option<f64>,
    pub height: Option<f64>,
    /// Embedder image handle to paint, or `0`.
    pub image: i64,
}

/// Form control whose automatic size comes from its attributes.
#[derive(Clone, Debug, PartialEq)]
pub enum Control {
    /// Single-line field `size` average characters wide.
    Input {
        size: u32,
    },
    TextArea {
        cols: u32,
        rows: u32,
    },
    /// Drop-down as wide as its widest option.
    Select {
        options: Vec<String>,
    },
    /// Centers its content vertically.
    Button,
    /// Checkbox or radio button.
    Check {
        radio: bool,
        checked: bool,
    },
}

#[derive(Clone, Debug, PartialEq)]
pub enum Kind {
    /// Box whose layout mode follows `display`.
    Normal,
    /// Character data, before white-space processing.
    Text(Rc<str>),
    /// `<br>`.
    Break,
    Replaced(Natural),
}

#[derive(Debug)]
pub struct BoxNode {
    /// Originating DOM node, or `0` for an anonymous box.
    pub node: NodeId,
    pub parent: BoxId,
    pub style: Rc<Style>,
    pub display: Display,
    pub kind: Kind,
    pub children: Vec<BoxId>,
    /// Children form an inline formatting context.
    pub inline_children: bool,
    pub control: Option<Control>,
    /// Outside list marker text.
    pub marker: Option<String>,
    pub col_span: u32,
    pub row_span: u32,
    /// Its `overflow` applies to the viewport instead of the box.
    pub is_viewport: bool,
    /// `<table>`, `<td>`, or `<th>`, which can be an `offsetParent`.
    pub is_table_element: bool,
    /// `<legend>` set into the top border of this `<fieldset>`.
    pub legend: Option<BoxId>,
}

impl BoxNode {
    pub fn is_text(&self) -> bool {
        matches!(self.kind, Kind::Text(_) | Kind::Break)
    }

    /// Takes part in normal flow.
    pub fn in_flow(&self) -> bool {
        !self.style.is_out_of_flow() && !self.style.is_floating()
    }

    fn is_inline_level(&self) -> bool {
        self.is_text() || self.display.is_inline_level()
    }

    fn is_blank(&self) -> bool {
        let t = &self.style.text;
        matches!(&self.kind, Kind::Text(s)
            if t.collapse_spaces
                && s.bytes().all(|b| b.is_ascii_whitespace() && !(t.keep_newlines && b == b'\n')))
    }

    /// Inline box whose content flows in the surrounding lines.
    pub fn is_inline_box(&self) -> bool {
        self.kind == Kind::Normal && self.display == Display::Inline && self.in_flow()
    }
}

#[derive(Debug, Default)]
pub struct Tree {
    pub boxes: Vec<BoxNode>,
    /// Principal box of each element that generated one.
    pub by_node: HashMap<NodeId, BoxId>,
    pub root: Option<BoxId>,
    /// `<body>` child of the root, whose background covers the canvas.
    pub body: Option<BoxId>,
}

/// Builds [`Tree`]s, interning parsed styles across builds.
#[derive(Default)]
pub struct StyleCache {
    parsed: HashMap<Vec<u8>, Rc<Style>>,
}

impl StyleCache {
    fn intern(&mut self, records: &[u8], names: &[&str]) -> Rc<Style> {
        if let Some(s) = self.parsed.get(records) {
            return Rc::clone(s);
        }
        // Styles animate through many values; restart rather than grow forever.
        if self.parsed.len() >= 16_384 {
            self.parsed.clear();
        }
        let style = Rc::new(Style::parse(records, names));
        self.parsed.insert(records.to_vec(), Rc::clone(&style));
        style
    }
}

/// Inputs to tree construction.
pub struct Source<'a> {
    pub dom: &'a dyn DomRead,
    pub styles: &'a mut dyn Styles,
    pub cache: &'a mut StyleCache,
    /// Natural sizes registered per element.
    pub naturals: &'a HashMap<NodeId, Natural>,
    /// Live dirty form-control text values overriding `value` attribute / text children.
    pub control_values: &'a HashMap<NodeId, String>,
    /// Live dirty form-control checkedness overriding `checked` attribute.
    pub control_checked: &'a HashMap<NodeId, bool>,
}

struct Builder<'a> {
    src: Source<'a>,
    names: Vec<&'static str>,
    tree: Tree,
    records: Vec<u8>,
    depth: usize,
}

/// Builds the box tree for document `doc`.
pub fn build(src: Source<'_>, doc: NodeId) -> PeerResult<Tree> {
    let mut b = Builder {
        src,
        names: PROPERTIES.split('\n').collect(),
        tree: Tree::default(),
        records: Vec::new(),
        depth: 0,
    };
    let mut child = b.src.dom.get_scalar(doc, GetKey::FirstChild)?;
    while child != 0 {
        if b.kind(child)? == NodeKind::Element as i64 {
            let mut out = Vec::new();
            let initial = Rc::new(Style::default());
            b.element(child, &initial, true, &mut 0, &mut out)?;
            b.tree.root = out.first().copied();
            b.adopt_viewport()?;
            break;
        }
        child = b.src.dom.get_scalar(child, GetKey::NextSibling)?;
    }
    b.link_parents();
    Ok(b.tree)
}

impl Builder<'_> {
    /// Propagates `overflow` of the root, or else of `<body>`, to the viewport.
    fn adopt_viewport(&mut self) -> PeerResult<()> {
        let Some(root) = self.tree.root else {
            return Ok(());
        };
        for &c in &self.tree.boxes[root].children {
            let node = self.tree.boxes[c].node;
            if node != 0 && self.src.dom.read_name(node)?.eq_ignore_ascii_case("body") {
                self.tree.body = Some(c);
                break;
            }
        }
        let owner = if self.tree.boxes[root].style.clips() {
            Some(root)
        } else {
            self.tree.body
        };
        if let Some(b) = owner.map(|id| &mut self.tree.boxes[id])
            && b.style.clips()
        {
            Rc::make_mut(&mut b.style).overflow = [Overflow::Visible; 2];
            b.is_viewport = true;
        }
        Ok(())
    }

    fn kind(&self, node: NodeId) -> PeerResult<i64> {
        self.src.dom.get_scalar(node, GetKey::Kind)
    }

    fn attr(&self, node: NodeId, name: &str) -> PeerResult<Option<String>> {
        self.src.dom.read_attr(node, name)
    }

    fn number(&self, node: NodeId, name: &str) -> PeerResult<Option<u32>> {
        Ok(self
            .attr(node, name)?
            .and_then(|v| v.trim().parse().ok())
            .filter(|v| *v > 0))
    }

    fn push(&mut self, node: NodeId, style: Rc<Style>, display: Display, kind: Kind) -> BoxId {
        let id = self.tree.boxes.len();
        self.tree.boxes.push(BoxNode {
            node,
            parent: 0,
            style,
            display,
            kind,
            children: Vec::new(),
            inline_children: false,
            control: None,
            marker: None,
            col_span: 1,
            row_span: 1,
            is_viewport: false,
            is_table_element: false,
            legend: None,
        });
        id
    }

    fn text(&mut self, node: NodeId, style: &Rc<Style>, text: &str) -> BoxId {
        let anon = Rc::new(Style::anonymous(style, Display::Inline));
        self.push(node, anon, Display::Inline, Kind::Text(text.into()))
    }

    fn anonymous(&mut self, style: &Style, display: Display, children: Vec<BoxId>) -> BoxId {
        let anon = Rc::new(Style::anonymous(style, display));
        let id = self.push(0, anon, display, Kind::Normal);
        self.tree.boxes[id].children = children;
        id
    }

    /// Parents are assigned last because fixups move boxes between them.
    fn link_parents(&mut self) {
        for id in 0..self.tree.boxes.len() {
            if let Some(legend) = self.tree.boxes[id].legend {
                self.tree.boxes[legend].parent = id;
            }
            for i in 0..self.tree.boxes[id].children.len() {
                let child = self.tree.boxes[id].children[i];
                self.tree.boxes[child].parent = id;
            }
        }
    }

    fn style(&mut self, node: NodeId, pseudo: i32) -> PeerResult<Option<Rc<Style>>> {
        self.records.clear();
        if !self.src.styles.styles(node, pseudo, &mut self.records)? {
            return Ok(None);
        }
        Ok(Some(self.src.cache.intern(&self.records, &self.names)))
    }

    /// Flat-tree children: shadow content instead of light children, and
    /// assigned nodes instead of slot fallback.
    fn flat_children(&self, node: NodeId) -> PeerResult<Vec<NodeId>> {
        let dom = self.src.dom;
        let list = |parent: NodeId| -> PeerResult<Vec<NodeId>> {
            let mut out = Vec::new();
            let mut cur = dom.get_scalar(parent, GetKey::FirstChild)?;
            while cur != 0 {
                out.push(cur);
                cur = dom.get_scalar(cur, GetKey::NextSibling)?;
            }
            Ok(out)
        };
        let shadow = dom.get_scalar(node, GetKey::ShadowRoot)?;
        if shadow != 0 {
            return list(shadow);
        }
        if dom.read_name(node)?.eq_ignore_ascii_case("slot") {
            let mut root = node;
            while root != 0 && self.kind(root)? != NodeKind::ShadowRoot as i64 {
                root = dom.get_scalar(root, GetKey::Parent)?;
            }
            if root != 0 {
                let host = dom.get_scalar(root, GetKey::Host)?;
                let mut assigned = list(host)?;
                let mut keep = Vec::with_capacity(assigned.len());
                for n in &assigned {
                    keep.push(dom.get_scalar(*n, GetKey::AssignedSlot)? == node);
                }
                let mut it = keep.into_iter();
                assigned.retain(|_| it.next().unwrap_or(false));
                if !assigned.is_empty() {
                    return Ok(assigned);
                }
            }
        }
        list(node)
    }

    /// Generates boxes for `node` into `out`. `block` forces a block-level box.
    fn element(
        &mut self,
        node: NodeId,
        parent: &Rc<Style>,
        block: bool,
        ordinal: &mut i32,
        out: &mut Vec<BoxId>,
    ) -> PeerResult<()> {
        let kind = self.kind(node)?;
        if kind == NodeKind::Text as i64 || kind == NodeKind::Cdata as i64 {
            let data = self.src.dom.read_data(node)?;
            if !data.is_empty() && self.tree.boxes.len() < MAX_BOXES {
                out.push(self.text(node, parent, &data));
            }
            return Ok(());
        }
        if kind != NodeKind::Element as i64 || self.tree.boxes.len() >= MAX_BOXES {
            return Ok(());
        }
        let Some(style) = self.style(node, 0)? else {
            return Ok(());
        };
        if style.display == Display::None || self.depth >= MAX_DEPTH {
            return Ok(());
        }
        if style.display == Display::Contents {
            self.depth += 1;
            let res = self.children(node, &style, block, out);
            self.depth -= 1;
            return res;
        }

        let html = self.src.dom.get_scalar(node, GetKey::Namespace)? == Namespace::Html as i64;
        let tag = self.src.dom.read_name(node)?.to_ascii_lowercase();
        let mut display = style.display;
        if block || style.is_out_of_flow() || style.is_floating() {
            display = display.blockify();
        }
        let id = self.push(node, Rc::clone(&style), display, Kind::Normal);
        self.tree.by_node.insert(node, id);
        self.tree.boxes[id].is_table_element =
            html && matches!(tag.as_str(), "table" | "td" | "th");
        out.push(id);

        if let Some(kind) = self.replaced(node, &tag, html)? {
            let b = &mut self.tree.boxes[id];
            b.kind = kind;
            if b.kind != Kind::Break && display == Display::Inline {
                b.display = Display::InlineBlock;
            }
            if html && tag == "input" {
                let kind = self.input_type(node)?;
                if matches!(kind.as_str(), "checkbox" | "radio") {
                    let checked = match self.src.control_checked.get(&node) {
                        Some(&v) => v,
                        None => self.attr(node, "checked")?.is_some(),
                    };
                    self.tree.boxes[id].control = Some(Control::Check {
                        radio: kind == "radio",
                        checked,
                    });
                }
            }
            return Ok(());
        }
        if display == Display::ListItem {
            *ordinal = match self.attr(node, "value")?.map(|v| v.trim().parse()) {
                Some(Ok(v)) => v,
                _ => ordinal.saturating_add(1),
            };
        }
        if html && matches!(tag.as_str(), "td" | "th") {
            self.tree.boxes[id].col_span = self.number(node, "colspan")?.unwrap_or(1).min(1000);
            self.tree.boxes[id].row_span = self.number(node, "rowspan")?.unwrap_or(1).min(65_534);
        }
        if html && matches!(tag.as_str(), "col" | "colgroup") {
            self.tree.boxes[id].col_span = self.number(node, "span")?.unwrap_or(1).min(1000);
        }

        let mut children = Vec::new();
        if display == Display::ListItem
            && let Some(marker) = marker_text(&style.text.list_type, *ordinal)
        {
            if style.text.list_inside {
                children.push(self.text(0, &style, &marker));
            } else {
                self.tree.boxes[id].marker = Some(marker);
            }
        }
        if !(html && self.control(node, &tag, id, &style, &mut children)?) {
            self.depth += 1;
            let blockify = matches!(
                display,
                Display::Flex | Display::InlineFlex | Display::Grid | Display::InlineGrid
            );
            let res = self.children(node, &style, blockify, &mut children);
            self.depth -= 1;
            res?;
        }
        if html && tag == "fieldset" && display != Display::Inline {
            if display == Display::Block {
                self.tree.boxes[id].display = Display::FlowRoot;
            }
            self.legend(id, &mut children)?;
        }
        self.finish(id, &style, children);
        Ok(())
    }

    /// Takes the first in-flow `<legend>` child out of a fieldset's content.
    fn legend(&mut self, id: BoxId, children: &mut Vec<BoxId>) -> PeerResult<()> {
        for (i, &c) in children.iter().enumerate() {
            let b = &self.tree.boxes[c];
            if b.node != 0
                && !b.is_text()
                && b.in_flow()
                && self
                    .src
                    .dom
                    .read_name(b.node)?
                    .eq_ignore_ascii_case("legend")
            {
                self.tree.boxes[c].display = b.display.blockify();
                self.tree.boxes[id].legend = Some(c);
                children.remove(i);
                break;
            }
        }
        Ok(())
    }

    /// Children with `::before` and `::after`.
    fn children(
        &mut self,
        node: NodeId,
        style: &Rc<Style>,
        block: bool,
        out: &mut Vec<BoxId>,
    ) -> PeerResult<()> {
        let mut ordinal = match self.attr(node, "start")?.map(|v| v.trim().parse::<i32>()) {
            Some(Ok(v)) => v.saturating_sub(1),
            _ => 0,
        };
        self.pseudo(node, 1, block, out)?;
        for child in self.flat_children(node)? {
            self.element(child, style, block, &mut ordinal, out)?;
        }
        self.pseudo(node, 2, block, out)
    }

    fn pseudo(
        &mut self,
        node: NodeId,
        which: i32,
        block: bool,
        out: &mut Vec<BoxId>,
    ) -> PeerResult<()> {
        let Some(style) = self.style(node, which)? else {
            return Ok(());
        };
        let Some(content) = &style.rare.content else {
            return Ok(());
        };
        if matches!(style.display, Display::None | Display::Contents) {
            return Ok(());
        }
        let mut display = style.display;
        if block || style.is_out_of_flow() || style.is_floating() {
            display = display.blockify();
        }
        let children = if content.is_empty() {
            Vec::new()
        } else {
            vec![self.text(0, &style, content)]
        };
        // Geometry queries and hits on generated content report its element.
        let id = self.push(node, Rc::clone(&style), display, Kind::Normal);
        self.finish(id, &style, children);
        out.push(id);
        Ok(())
    }

    fn replaced(&self, node: NodeId, tag: &str, html: bool) -> PeerResult<Option<Kind>> {
        let attrs = |w: f64, h: f64| -> PeerResult<Natural> {
            let get = |name| -> PeerResult<Option<f64>> {
                Ok(self
                    .attr(node, name)?
                    .and_then(|v| v.trim().trim_end_matches("px").parse::<f64>().ok())
                    .filter(|v| v.is_finite() && *v >= 0.0))
            };
            Ok(Natural {
                width: Some(get("width")?.unwrap_or(w)),
                height: Some(get("height")?.unwrap_or(h)),
                image: 0,
            })
        };
        let known = self.src.naturals.get(&node).copied();
        if !html {
            return Ok(if tag == "svg" {
                Some(Kind::Replaced(match known {
                    Some(n) => n,
                    None => attrs(300.0, 150.0)?,
                }))
            } else {
                None
            });
        }
        Ok(match tag {
            "br" => Some(Kind::Break),
            "img" => Some(Kind::Replaced(known.unwrap_or(Natural {
                width: Some(0.0),
                height: Some(0.0),
                image: 0,
            }))),
            "canvas" => Some(Kind::Replaced(match known {
                Some(n) => n,
                None => attrs(300.0, 150.0)?,
            })),
            "video" | "iframe" | "embed" | "object" => {
                Some(Kind::Replaced(known.unwrap_or(Natural {
                    width: Some(300.0),
                    height: Some(150.0),
                    image: 0,
                })))
            }
            "input" => match self.input_type(node)?.as_str() {
                "checkbox" | "radio" | "range" | "color" => {
                    Some(Kind::Replaced(Natural::default()))
                }
                "image" => Some(Kind::Replaced(known.unwrap_or_default())),
                _ => None,
            },
            "progress" | "meter" => Some(Kind::Replaced(Natural::default())),
            _ => None,
        })
    }

    fn input_type(&self, node: NodeId) -> PeerResult<String> {
        Ok(self
            .attr(node, "type")?
            .unwrap_or_default()
            .trim()
            .to_ascii_lowercase())
    }

    /// Builds the internal content of a form control. Returns false when the
    /// element's own children should be used.
    fn control(
        &mut self,
        node: NodeId,
        tag: &str,
        id: BoxId,
        style: &Rc<Style>,
        out: &mut Vec<BoxId>,
    ) -> PeerResult<bool> {
        let (control, text) = match tag {
            "button" => {
                self.tree.boxes[id].control = Some(Control::Button);
                return Ok(false);
            }
            "input" => {
                let kind = self.input_type(node)?;
                let value = match self.src.control_values.get(&node) {
                    Some(v) => Some(v.clone()),
                    None => self.attr(node, "value")?,
                };
                match kind.as_str() {
                    "submit" => (
                        Control::Button,
                        value.unwrap_or_else(|| "Submit".to_owned()),
                    ),
                    "reset" => (Control::Button, value.unwrap_or_else(|| "Reset".to_owned())),
                    "button" => (Control::Button, value.unwrap_or_default()),
                    _ => {
                        let size = self.number(node, "size")?.unwrap_or(20);
                        let mut text = value.unwrap_or_default();
                        if text.is_empty() {
                            text = self.attr(node, "placeholder")?.unwrap_or_default();
                        } else if kind == "password" {
                            text = "\u{2022}".repeat(text.chars().count());
                        }
                        (Control::Input { size }, text)
                    }
                }
            }
            "textarea" => {
                let cols = self.number(node, "cols")?.unwrap_or(20);
                let rows = self.number(node, "rows")?.unwrap_or(2);
                let text = if let Some(v) = self.src.control_values.get(&node) {
                    v.clone()
                } else {
                    let mut text = String::new();
                    for child in self.flat_children(node)? {
                        if self.kind(child)? == NodeKind::Text as i64 {
                            text.push_str(&self.src.dom.read_data(child)?);
                        }
                    }
                    text
                };
                (Control::TextArea { cols, rows }, text)
            }
            "select" => {
                let (mut options, mut selected) = (Vec::new(), None);
                self.options(node, 0, &mut options, &mut selected)?;
                let text = selected
                    .or_else(|| options.first().cloned())
                    .unwrap_or_default();
                (Control::Select { options }, text)
            }
            _ => return Ok(false),
        };
        // Keep one line of height even when the control is empty.
        let text = if text.is_empty() && !matches!(control, Control::Button) {
            "\u{200B}".to_owned()
        } else {
            text
        };
        if !text.is_empty() {
            out.push(self.text(0, style, &text));
        }
        self.tree.boxes[id].control = Some(control);
        Ok(true)
    }

    fn options(
        &self,
        node: NodeId,
        depth: u8,
        out: &mut Vec<String>,
        selected: &mut Option<String>,
    ) -> PeerResult<()> {
        for child in self.flat_children(node)? {
            if self.kind(child)? != NodeKind::Element as i64 {
                continue;
            }
            match self.src.dom.read_name(child)?.to_ascii_lowercase().as_str() {
                "option" => {
                    let mut text = String::new();
                    for t in self.flat_children(child)? {
                        if self.kind(t)? == NodeKind::Text as i64 {
                            text.push_str(&self.src.dom.read_data(t)?);
                        }
                    }
                    let text = text.split_ascii_whitespace().collect::<Vec<_>>().join(" ");
                    if self.attr(child, "selected")?.is_some() {
                        *selected = Some(text.clone());
                    }
                    out.push(text);
                }
                "optgroup" if depth < 4 => self.options(child, depth + 1, out, selected)?,
                _ => {}
            }
        }
        Ok(())
    }

    /// Installs `children` under `id`, inserting anonymous boxes as needed.
    fn finish(&mut self, id: BoxId, style: &Rc<Style>, children: Vec<BoxId>) {
        let display = self.tree.boxes[id].display;
        let children = match display {
            Display::Table | Display::InlineTable => self.table_children(style, children),
            _ if display.is_row_group() => {
                self.wrap_improper(style, children, Display::Row, |d| d == Display::Row)
            }
            Display::Row => {
                self.wrap_improper(style, children, Display::Cell, |d| d == Display::Cell)
            }
            Display::Column | Display::ColumnGroup => children
                .into_iter()
                .filter(|&c| self.tree.boxes[c].display == Display::Column)
                .collect(),
            _ => self.wrap_table_parts(style, display, children),
        };
        let children = match display {
            Display::Flex | Display::InlineFlex | Display::Grid | Display::InlineGrid => {
                self.wrap_text_items(style, children)
            }
            Display::Inline => children,
            _ if display.is_table_part()
                && !matches!(display, Display::Cell | Display::Caption) =>
            {
                children
            }
            Display::Table | Display::InlineTable => children,
            _ => self.block_children(id, style, children),
        };
        self.tree.boxes[id].children = children;
    }

    /// Wraps each run of children failing `proper` in one anonymous `wrapper`.
    /// Runs of only white space disappear.
    fn wrap_improper(
        &mut self,
        style: &Rc<Style>,
        children: Vec<BoxId>,
        wrapper: Display,
        proper: fn(Display) -> bool,
    ) -> Vec<BoxId> {
        let (mut out, mut run) = (Vec::new(), Vec::new());
        for c in children {
            let b = &self.tree.boxes[c];
            if !b.is_text() && proper(b.display) {
                self.flush_wrapper(style, wrapper, &mut run, &mut out);
                out.push(c);
            } else {
                run.push(c);
            }
        }
        self.flush_wrapper(style, wrapper, &mut run, &mut out);
        out
    }

    fn flush_wrapper(
        &mut self,
        style: &Rc<Style>,
        wrapper: Display,
        run: &mut Vec<BoxId>,
        out: &mut Vec<BoxId>,
    ) {
        let run = std::mem::take(run);
        if run.iter().all(|&c| self.tree.boxes[c].is_blank()) {
            return;
        }
        let id = self.anonymous(style, wrapper, Vec::new());
        let anon = Rc::clone(&self.tree.boxes[id].style);
        self.finish(id, &anon, run);
        out.push(id);
    }

    /// Gives a table only captions, columns, and row groups as children.
    fn table_children(&mut self, style: &Rc<Style>, children: Vec<BoxId>) -> Vec<BoxId> {
        self.wrap_improper(style, children, Display::RowGroup, |d| {
            d.is_row_group()
                || matches!(d, Display::Caption | Display::Column | Display::ColumnGroup)
        })
    }

    /// Wraps stray table parts in an anonymous table.
    fn wrap_table_parts(
        &mut self,
        style: &Rc<Style>,
        display: Display,
        children: Vec<BoxId>,
    ) -> Vec<BoxId> {
        let is_part = |b: &BoxNode| !b.is_text() && b.display.is_table_part();
        if !children.iter().any(|&c| is_part(&self.tree.boxes[c])) {
            return children;
        }
        let table = if display == Display::Inline {
            Display::InlineTable
        } else {
            Display::Table
        };
        let (mut out, mut run) = (Vec::new(), Vec::new());
        for c in children {
            let b = &self.tree.boxes[c];
            if is_part(b) || (!run.is_empty() && b.is_blank()) {
                run.push(c);
            } else {
                self.flush_wrapper(style, table, &mut run, &mut out);
                out.push(c);
            }
        }
        self.flush_wrapper(style, table, &mut run, &mut out);
        out
    }

    /// Flex and grid items: text runs become anonymous blocks.
    fn wrap_text_items(&mut self, style: &Rc<Style>, children: Vec<BoxId>) -> Vec<BoxId> {
        let mut out = Vec::with_capacity(children.len());
        for c in children {
            let b = &self.tree.boxes[c];
            if b.is_blank() {
                continue;
            }
            if b.is_text() {
                let id = self.anonymous(style, Display::Block, vec![c]);
                self.tree.boxes[id].inline_children = true;
                out.push(id);
            } else {
                out.push(c);
            }
        }
        out
    }

    /// Makes the children of a block container all inline-level or all
    /// block-level.
    fn block_children(&mut self, id: BoxId, style: &Rc<Style>, children: Vec<BoxId>) -> Vec<BoxId> {
        let boxes = &self.tree.boxes;
        let has_block = children
            .iter()
            .any(|&c| boxes[c].in_flow() && !boxes[c].is_inline_level());
        let has_inline = |boxes: &[BoxNode], run: &[BoxId]| {
            run.iter()
                .any(|&c| boxes[c].in_flow() && boxes[c].is_inline_level() && !boxes[c].is_blank())
        };
        if !has_block {
            self.tree.boxes[id].inline_children = has_inline(boxes, &children);
            if self.tree.boxes[id].inline_children {
                return children;
            }
            return self.drop_blank(children);
        }
        let (mut out, mut run) = (Vec::new(), Vec::new());
        for c in children.into_iter().map(Some).chain([None]) {
            let ends_run = c.is_none_or(|c| {
                let b = &self.tree.boxes[c];
                b.in_flow() && !b.is_inline_level()
            });
            if !ends_run {
                run.extend(c);
                continue;
            }
            let pending = std::mem::take(&mut run);
            if has_inline(&self.tree.boxes, &pending) {
                let anon = self.anonymous(style, Display::Block, pending);
                self.tree.boxes[anon].inline_children = true;
                out.push(anon);
            } else {
                out.extend(self.drop_blank(pending));
            }
            out.extend(c);
        }
        out
    }

    fn drop_blank(&self, mut children: Vec<BoxId>) -> Vec<BoxId> {
        children.retain(|&c| !self.tree.boxes[c].in_flow() || !self.tree.boxes[c].is_blank());
        children
    }
}

/// Marker text including its trailing space, or `None` for `none`.
fn marker_text(kind: &str, n: i32) -> Option<String> {
    let numbered = |s: String| Some(format!("{s}. "));
    match kind {
        "none" => None,
        "disc" => Some("\u{2022} ".to_owned()),
        "circle" => Some("\u{25E6} ".to_owned()),
        "square" => Some("\u{25AA} ".to_owned()),
        "disclosure-open" => Some("\u{25BE} ".to_owned()),
        "disclosure-closed" => Some("\u{25B8} ".to_owned()),
        "decimal-leading-zero" => numbered(format!("{n:02}")),
        "lower-alpha" | "lower-latin" => numbered(alphabetic(n)),
        "upper-alpha" | "upper-latin" => numbered(alphabetic(n).to_ascii_uppercase()),
        "lower-roman" => numbered(roman(n)),
        "upper-roman" => numbered(roman(n).to_ascii_uppercase()),
        _ => match kind.strip_prefix('"').and_then(|s| s.strip_suffix('"')) {
            Some(text) => Some(text.to_owned()),
            None => numbered(n.to_string()),
        },
    }
}

fn alphabetic(n: i32) -> String {
    if n <= 0 {
        return n.to_string();
    }
    let (mut n, mut out) = (n as u32, Vec::new());
    while n > 0 {
        n -= 1;
        out.push(b'a' + (n % 26) as u8);
        n /= 26;
    }
    out.iter().rev().map(|&b| char::from(b)).collect()
}

fn roman(n: i32) -> String {
    if !(1..4000).contains(&n) {
        return n.to_string();
    }
    let mut n = n;
    let mut out = String::new();
    for (v, s) in [
        (1000, "m"),
        (900, "cm"),
        (500, "d"),
        (400, "cd"),
        (100, "c"),
        (90, "xc"),
        (50, "l"),
        (40, "xl"),
        (10, "x"),
        (9, "ix"),
        (5, "v"),
        (4, "iv"),
        (1, "i"),
    ] {
        while n >= v {
            out.push_str(s);
            n -= v;
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::marker_text;

    #[test]
    fn list_markers_cover_counter_styles_and_fallbacks() {
        for (kind, n, want) in [
            ("decimal", -3, "-3. "),
            ("lower-alpha", 28, "ab. "),
            ("lower-alpha", 0, "0. "),
            ("upper-roman", 1994, "MCMXCIV. "),
            ("lower-roman", 4000, "4000. "),
            ("\"> \"", 1, "> "),
            ("disc", 1, "\u{2022} "),
        ] {
            assert_eq!(marker_text(kind, n).as_deref(), Some(want), "{kind}");
        }
        assert_eq!(marker_text("none", 1), None);
    }
}
