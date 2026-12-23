//! Inline formatting contexts: white-space processing, line breaking, and
//! line box construction (CSS Text 3, CSS Inline 3).

use std::collections::{HashMap, HashSet};
use std::rc::Rc;

use crate::engine::{Child, Engine, Frag, FragKind, Oof, Space};
use crate::flow::{Container, Cursor, Floats, half_leading};
use crate::fonts::{INVISIBLE, Shaped};
use crate::linebreak::{is_cjk, opportunities};
use crate::style::{
    LineHeight, Overflow, Style, Text, TextAlign, TextTransform, VerticalAlign, resolve,
};
use crate::tree::{BoxId, Control, Kind};
use crate::unit::{Au, Sides};

#[derive(Clone, Copy, Debug)]
pub struct RunGlyph {
    /// Index into [`crate::fonts::FontSet::used`].
    pub font: u16,
    pub gid: u16,
    /// Pen position in pixels from the start of the run.
    pub x: f32,
}

/// Glyphs of one text fragment.
#[derive(Clone, Debug)]
pub struct TextRun {
    pub glyphs: Vec<RunGlyph>,
    /// Baseline below the top of the fragment.
    pub baseline: Au,
}

#[derive(Clone, Copy, Debug)]
enum Item {
    Open(BoxId),
    Close(BoxId),
    /// Glyph range of character data from one box.
    Text {
        id: BoxId,
        start: usize,
        end: usize,
    },
    Tab(BoxId),
    Newline(BoxId),
    Atomic(BoxId),
    Block(BoxId),
    Float(BoxId),
    Oof(BoxId),
}

/// Flattened inline content of one block container, independent of width.
#[derive(Debug, Default)]
pub struct Ifc {
    items: Vec<Item>,
    /// Text offset of each item.
    offsets: Vec<usize>,
    text: String,
    /// Advances here include letter and word spacing.
    glyphs: Vec<Shaped>,
    /// Bit set of byte offsets where a line may wrap.
    breaks: Vec<u64>,
    has_content: bool,
}

/// Point between glyphs: an item and, inside text, a glyph index.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
struct Pos {
    item: usize,
    glyph: usize,
}

impl Ifc {
    fn can_break(&self, offset: usize) -> bool {
        self.breaks
            .get(offset / 64)
            .is_some_and(|w| w >> (offset % 64) & 1 == 1)
    }

    fn set_break(&mut self, offset: usize, on: bool) {
        if let Some(w) = self.breaks.get_mut(offset / 64) {
            let bit = 1 << (offset % 64);
            *w = if on { *w | bit } else { *w & !bit };
        }
    }

    fn start_of(&self, item: usize) -> Pos {
        let glyph = match self.items.get(item) {
            Some(Item::Text { start, .. }) => *start,
            _ => 0,
        };
        Pos { item, glyph }
    }

    /// Generates no line boxes at all.
    pub fn is_empty(&self) -> bool {
        !self.has_content
    }

    /// Block-level child that precedes any line content.
    pub fn leading_block(&self) -> Option<BoxId> {
        self.items.iter().find_map(|i| match i {
            Item::Block(id) => Some(Some(*id)),
            Item::Open(_) | Item::Close(_) | Item::Float(_) | Item::Oof(_) => None,
            _ => Some(None),
        })?
    }

    fn is_space(&self, g: &Shaped) -> bool {
        self.text.as_bytes().get(g.cluster as usize) == Some(&b' ')
    }
}

/// Text accumulated while flattening.
struct Collector {
    ifc: Ifc,
    /// Text ranges still to be shaped, by item index.
    pending: Vec<(usize, BoxId, usize)>,
    /// The previous character was a collapsible space or a line start.
    after_space: bool,
    /// The previous character continues a word, for `capitalize`.
    in_word: bool,
}

impl Collector {
    fn item(&mut self, item: Item) {
        self.ifc.items.push(item);
        self.ifc.offsets.push(self.ifc.text.len());
    }

    fn atomic(&mut self, item: Item) {
        self.item(item);
        self.ifc.text.push('\u{FFFC}');
        self.after_space = false;
        self.in_word = false;
        self.ifc.has_content = true;
    }

    fn flush(&mut self, id: BoxId, start: usize) {
        if self.ifc.text.len() > start {
            self.pending.push((self.ifc.items.len(), id, start));
            self.ifc.items.push(Item::Text {
                id,
                start: 0,
                end: 0,
            });
            self.ifc.offsets.push(start);
        }
    }

    fn text(&mut self, id: BoxId, data: &str, style: &Text) {
        let mut start = self.ifc.text.len();
        for c in data.chars() {
            match c {
                '\n' if style.keep_newlines => {
                    self.flush(id, start);
                    self.item(Item::Newline(id));
                    self.ifc.text.push('\n');
                    start = self.ifc.text.len();
                    self.after_space = true;
                    self.in_word = false;
                    self.ifc.has_content = true;
                }
                ' ' | '\n' | '\t' | '\r' | '\u{C}' if style.collapse_spaces => {
                    if !self.after_space {
                        self.ifc.text.push(' ');
                    }
                    self.after_space = true;
                    self.in_word = false;
                }
                '\t' => {
                    self.flush(id, start);
                    self.item(Item::Tab(id));
                    self.ifc.text.push('\t');
                    start = self.ifc.text.len();
                    self.after_space = false;
                    self.in_word = false;
                    self.ifc.has_content = true;
                }
                '\r' => {}
                _ => {
                    let word = c.is_alphanumeric();
                    match style.transform {
                        TextTransform::Upper => self.ifc.text.extend(c.to_uppercase()),
                        TextTransform::Lower => self.ifc.text.extend(c.to_lowercase()),
                        TextTransform::Capitalize if word && !self.in_word => {
                            self.ifc.text.extend(c.to_uppercase());
                        }
                        _ => self.ifc.text.push(c),
                    }
                    // An apostrophe does not start a new word.
                    self.in_word = word || (self.in_word && matches!(c, '\'' | '\u{2019}'));
                    self.after_space = false;
                    self.ifc.has_content = true;
                }
            }
        }
        self.flush(id, start);
    }
}

/// One line found by [`Engine::scan`].
struct Line {
    end: Pos,
    /// Used width without trailing collapsible space.
    width: Au,
    /// Ended by a forced break or the end of the content.
    last: bool,
    has_content: bool,
}

enum Scan {
    Line(Line),
    /// Not even the first word fits beside the floats here.
    TooNarrow,
}

/// Vertical placement of one inline box or atomic on a line.
#[derive(Clone, Copy, Debug)]
struct Shift {
    /// Baseline below the baseline of its alignment group.
    y: Au,
    group: usize,
}

/// Extent of a set of boxes aligned to a common baseline.
#[derive(Clone, Copy, Debug)]
struct Group {
    ascent: Au,
    descent: Au,
    bottom: bool,
}

struct Metrics {
    shifts: HashMap<BoxId, Shift>,
    /// Baseline of each group below the line top.
    baselines: Vec<Au>,
    height: Au,
}

/// Inline box being filled on the current line.
struct Open {
    id: BoxId,
    x: Au,
    first: bool,
    children: Vec<Child>,
    oofs: Vec<Oof>,
}

struct LineBox<'l> {
    ifc: &'l Ifc,
    start: Pos,
    end: Pos,
    /// Left edge, top, and width of the line in the container.
    x: Au,
    y: Au,
    /// Justification space and the number of spaces sharing it.
    expand: (Au, usize),
    /// Hide glyphs past this container offset and add an ellipsis.
    cut: Option<Au>,
}

impl Engine<'_> {
    /// Used line height of box `id`.
    pub fn line_height(&mut self, id: BoxId) -> Au {
        match self.style(id).text.line_height {
            LineHeight::Normal => self.font(id).line(),
            LineHeight::Number(n) => Au::from_px(self.style(id).text.size * n),
            LineHeight::Px(v) => v,
        }
    }

    /// Shapes `text` on its own in the style of `id`, returning its width.
    pub fn text_run(&mut self, id: BoxId, text: &str) -> (Au, Vec<RunGlyph>) {
        let mut shaped = Vec::new();
        self.fonts.shape(
            self.font_peer,
            &self.tree.boxes[id].style.text,
            text,
            &mut shaped,
        );
        let mut x = 0.0;
        let glyphs = shaped
            .iter()
            .map(|g| {
                let at = x;
                x += g.advance;
                RunGlyph {
                    font: g.font,
                    gid: g.gid,
                    x: at as f32,
                }
            })
            .collect();
        (Au::from_px_ceil(x), glyphs)
    }

    /// Flattened inline content of `id`, computed once.
    pub fn ifc(&mut self, id: BoxId) -> Rc<Ifc> {
        if let Some(ifc) = self.ifcs.get(&id) {
            return Rc::clone(ifc);
        }
        let mut c = Collector {
            ifc: Ifc::default(),
            pending: Vec::new(),
            after_space: true,
            in_word: false,
        };
        for &child in &self.node(id).children {
            self.collect(child, &mut c);
        }
        let mut ifc = c.ifc;
        ifc.breaks = vec![0; ifc.text.len() / 64 + 1];
        let text = std::mem::take(&mut ifc.text);
        opportunities(&text, |i| ifc.set_break(i, true));
        for (item, id, start) in c.pending {
            let end = ifc.offsets.get(item + 1).copied().unwrap_or(text.len());
            let piece = &text[start..end];
            let style = &self.tree.boxes[id].style.text;
            if style.break_all || style.keep_all {
                let mut prev = text[..start].chars().next_back();
                for (i, ch) in piece.char_indices() {
                    if style.break_all && prev.is_some_and(|p| p != ' ') && ch != ' ' {
                        ifc.set_break(start + i, true);
                    } else if style.keep_all && is_cjk(ch) && prev.is_some_and(is_cjk) {
                        ifc.set_break(start + i, false);
                    }
                    prev = Some(ch);
                }
            }
            let from = ifc.glyphs.len();
            self.fonts
                .shape(self.font_peer, style, piece, &mut ifc.glyphs);
            let to = ifc.glyphs.len();
            for g in from..to {
                let cluster = ifc.glyphs[g].cluster;
                let ends = ifc.glyphs.get(g + 1).is_none_or(|n| n.cluster != cluster);
                let glyph = &mut ifc.glyphs[g];
                if ends && glyph.gid != INVISIBLE {
                    glyph.advance += style.letter_spacing;
                }
                if style.word_spacing != 0.0
                    && piece[cluster as usize..].starts_with([' ', '\u{A0}'])
                {
                    glyph.advance += style.word_spacing;
                }
                glyph.cluster += start as u32;
            }
            ifc.items[item] = Item::Text {
                id,
                start: from,
                end: to,
            };
        }
        ifc.text = text;
        let ifc = Rc::new(ifc);
        self.ifcs.insert(id, Rc::clone(&ifc));
        ifc
    }

    fn collect(&self, id: BoxId, c: &mut Collector) {
        let node = self.node(id);
        match &node.kind {
            Kind::Text(data) => c.text(id, data, &node.style.text),
            Kind::Break => {
                c.item(Item::Newline(id));
                c.ifc.text.push('\n');
                c.after_space = true;
                c.in_word = false;
                c.ifc.has_content = true;
            }
            _ if node.style.is_out_of_flow() => c.item(Item::Oof(id)),
            _ if node.style.is_floating() => c.item(Item::Float(id)),
            _ if node.is_inline_box() => {
                let edges = self.inline_edges(id, Au::px(100));
                c.ifc.has_content |= edges != Sides::ZERO;
                c.item(Item::Open(id));
                for &child in &node.children {
                    self.collect(child, c);
                }
                c.item(Item::Close(id));
            }
            _ if node.display.is_inline_level() => c.atomic(Item::Atomic(id)),
            _ => {
                c.atomic(Item::Block(id));
                c.after_space = true;
            }
        }
    }

    /// Margin, border, and padding around an inline box.
    fn inline_edges(&self, id: BoxId, cb_width: Au) -> Sides {
        self.margin(id, cb_width) + self.border(id) + self.padding(id, cb_width)
    }

    /// Lays out an inline-level box that behaves as a single glyph.
    fn atomic(&mut self, id: BoxId, c: &Container) -> (Rc<Frag>, Sides) {
        let margin = self.margin(id, c.width);
        let mut space = Space::fill(c.width, c.height, (c.width - margin.h()).clamp0());
        space.fit = true;
        (self.layout(id, &space), margin)
    }

    /// Width of a tab starting `x` from the line start.
    fn tab(&mut self, id: BoxId, x: Au) -> Au {
        let style = &self.tree.boxes[id].style.text;
        let mut space = Vec::new();
        self.fonts.shape(self.font_peer, style, " ", &mut space);
        let stop = space.iter().map(|g| g.advance).sum::<f64>() * style.tab_size;
        if stop <= 0.0 {
            return Au::ZERO;
        }
        let next = ((x.to_px() / stop).floor() + 1.0) * stop;
        Au::from_px(next) - x
    }

    /// Finds the end of the line starting at `start`.
    #[expect(clippy::too_many_arguments, reason = "one call site, plain inputs")]
    fn scan(
        &mut self,
        ifc: &Ifc,
        start: Pos,
        c: &Container,
        floats: &mut Floats,
        y: Au,
        indent: Au,
        cur: &mut Cursor,
        placed: &mut HashSet<BoxId>,
    ) -> Scan {
        let whole = (c.bx, c.bx + c.width);
        let mut band = floats.band(c.by + y, Au(1), whole.0, whole.1);
        let mut avail = band.1 - band.0;
        // Width through the last visible content, and including spaces.
        let (mut solid, mut used) = (indent, indent);
        let mut best: Option<Line> = None;
        let mut has_content = false;
        let mut overflow = false;
        let container_wrap = self.style(c.id).text.wrap;
        let mut prev_wrap = container_wrap;
        let mut depth_wrap = vec![container_wrap];
        let first_offset = match ifc.items.get(start.item) {
            // A font may shape text to no glyphs at all.
            Some(Item::Text { end, .. }) if start.glyph < *end => {
                ifc.glyphs[start.glyph].cluster as usize
            }
            _ => ifc.offsets.get(start.item).copied().unwrap_or(0),
        };
        let mut last_offset = first_offset;
        let mut i = start.item;

        while let Some(&item) = ifc.items.get(i) {
            let here = if i == start.item {
                start
            } else {
                ifc.start_of(i)
            };
            let offset = ifc.offsets[i];
            // A wrap opportunity at an item boundary precedes opening boxes.
            let opens = !matches!(item, Item::Close(_) | Item::Text { .. });
            let wraps = prev_wrap || depth_wrap.last().copied().unwrap_or(true);
            if opens && offset > last_offset && ifc.can_break(offset) && wraps {
                let line = Line {
                    end: here,
                    width: solid,
                    last: false,
                    has_content,
                };
                if overflow {
                    return Scan::Line(line);
                }
                best = Some(line);
                last_offset = offset;
            }
            match item {
                Item::Open(id) => {
                    let e = self.inline_edges(id, c.width);
                    used += e.left;
                    if e != Sides::ZERO {
                        has_content = true;
                        if e.left != Au::ZERO {
                            solid = used;
                        }
                    }
                    depth_wrap.push(self.style(id).text.wrap);
                }
                Item::Close(id) => {
                    let e = self.inline_edges(id, c.width);
                    used += e.right;
                    if e.right != Au::ZERO {
                        solid = used;
                    }
                    if depth_wrap.len() > 1 {
                        depth_wrap.pop();
                    }
                }
                Item::Text {
                    id,
                    end,
                    start: first,
                } => {
                    let style = &self.tree.boxes[id].style.text;
                    let base = used;
                    let mut run = 0.0f64;
                    let from = if i == start.item { start.glyph } else { first };
                    for g in from..end {
                        let glyph = &ifc.glyphs[g];
                        let o = glyph.cluster as usize;
                        if o > last_offset && ifc.can_break(o) && (style.wrap || g == from && wraps)
                        {
                            let line = Line {
                                end: Pos { item: i, glyph: g },
                                width: solid,
                                last: false,
                                has_content,
                            };
                            if overflow {
                                return Scan::Line(line);
                            }
                            best = Some(line);
                            last_offset = o;
                        }
                        run += glyph.advance;
                        used = base + Au::from_px_ceil(run);
                        if ifc.is_space(glyph) && !style.break_spaces {
                            // Spaces hang past the edge instead of wrapping.
                            has_content |= !style.collapse_spaces;
                            continue;
                        }
                        if glyph.gid != INVISIBLE || glyph.advance != 0.0 {
                            has_content = true;
                        }
                        if used > avail && !overflow && (style.wrap || best.is_some()) {
                            if let Some(line) = best {
                                return Scan::Line(line);
                            }
                            if avail < c.width {
                                return Scan::TooNarrow;
                            }
                            let here = Pos { item: i, glyph: g };
                            if style.break_word && here > start && o > first_offset {
                                return Scan::Line(Line {
                                    end: here,
                                    width: solid,
                                    last: false,
                                    has_content,
                                });
                            }
                            overflow = !style.break_word;
                        }
                        solid = used;
                    }
                    // Zero-width controls still make a line, as in empty inputs.
                    has_content |= from < end && ifc.glyphs[from].gid == INVISIBLE;
                    prev_wrap = style.wrap;
                }
                Item::Tab(id) => {
                    used += self.tab(id, used);
                    has_content = true;
                    prev_wrap = self.style(id).text.wrap;
                }
                Item::Newline(_) => {
                    return Scan::Line(Line {
                        end: ifc.start_of(i + 1),
                        width: solid,
                        last: true,
                        has_content: true,
                    });
                }
                Item::Atomic(id) => {
                    let (frag, margin) = self.atomic(id, c);
                    used += frag.w + margin.h();
                    if used > avail && !overflow {
                        if let Some(line) = best {
                            return Scan::Line(line);
                        }
                        if avail < c.width {
                            return Scan::TooNarrow;
                        }
                        overflow = true;
                    }
                    solid = used;
                    has_content = true;
                    prev_wrap = depth_wrap.last().copied().unwrap_or(true);
                }
                // The caller places blocks between lines.
                Item::Block(_) => {
                    return Scan::Line(Line {
                        end: here,
                        width: solid,
                        last: true,
                        has_content,
                    });
                }
                Item::Float(id) => {
                    if placed.insert(id) {
                        let style = self.style(id);
                        let (frag, margin) = self.atomic(id, c);
                        // Beside this line when it fits, otherwise below it.
                        let fits = solid + frag.w + margin.h() <= avail || !has_content;
                        let top = if fits { y } else { y + self.line_height(c.id) };
                        let child = self.place_float(id, c, floats, top);
                        // Floats take their place in the innermost block.
                        cur.push(child);
                        if fits || style.clear == crate::style::Clear::None {
                            band = floats.band(c.by + y, Au(1), whole.0, whole.1);
                            avail = band.1 - band.0;
                        }
                    }
                }
                Item::Oof(_) => {}
            }
            i += 1;
        }
        Scan::Line(Line {
            end: ifc.start_of(ifc.items.len()),
            width: solid,
            last: true,
            has_content,
        })
    }

    /// Lays out the inline contents of `c`.
    pub fn inline(&mut self, c: &Container, floats: &mut Floats, cur: &mut Cursor) {
        let ifc = self.ifc(c.id);
        let style = self.style(c.id);
        let indent = resolve(&style.text.indent, Some(c.width)).unwrap_or(Au::ZERO);
        let clips = style.overflow[0] != Overflow::Visible;
        let clamp = style.rare.line_clamp.filter(|_| clips);
        let mut placed = HashSet::new();
        // Boxes left open by earlier lines.
        let mut open: Vec<BoxId> = Vec::new();
        let mut pos = ifc.start_of(0);
        let mut first = true;
        let mut lines = 0;
        while pos.item < ifc.items.len() {
            if let Item::Block(id) = ifc.items[pos.item] {
                let mut child = self.place_block(id, c, floats, cur);
                let baselines = child.frag.baselines;
                cur.add_baselines(child.y, baselines);
                for &wrapper in open.iter().rev() {
                    let mut around =
                        Frag::new(wrapper, child.frag.w, child.frag.h, FragKind::Wrapper);
                    around.oofs.clone_from(&child.frag.oofs);
                    let (x, y) = (child.x, child.y);
                    (child.x, child.y) = (Au::ZERO, Au::ZERO);
                    around.children.push(child);
                    child = Child {
                        x,
                        y,
                        frag: Rc::new(around),
                    };
                }
                cur.push(child);
                pos = ifc.start_of(pos.item + 1);
                continue;
            }
            let start_indent = if first { indent } else { Au::ZERO };
            let mut y = cur.next_y();
            let line = loop {
                match self.scan(&ifc, pos, c, floats, y, start_indent, cur, &mut placed) {
                    Scan::Line(line) => break line,
                    Scan::TooNarrow => match floats.below(c.by, y) {
                        Some(b) => y = b,
                        // Unreachable while a float narrows the band.
                        None => {
                            break Line {
                                end: ifc.start_of(pos.item + 1),
                                width: c.width,
                                last: false,
                                has_content: true,
                            };
                        }
                    },
                }
            };
            if !line.has_content {
                // Only collapsed content: no line box, but boxes still open.
                self.empty_line(&ifc, pos, line.end, c, cur, &mut open);
                pos = line.end;
                continue;
            }
            cur.commit();
            cur.y = cur.y.max(y);
            lines += 1;
            let (lo, hi) = floats.band(c.by + cur.y, Au(1), c.bx, c.bx + c.width);
            let avail = hi - lo;
            let free = avail - line.width;
            let text = &style.text;
            let mut expand = (Au::ZERO, 0);
            let mut x = lo - c.bx + start_indent;
            match text.align {
                TextAlign::Center | TextAlign::BlockCenter => x += free.clamp0().half(),
                TextAlign::Right | TextAlign::BlockRight => x += free.clamp0(),
                TextAlign::End if !text.rtl => x += free.clamp0(),
                TextAlign::Start if text.rtl => x += free,
                TextAlign::Justify if !line.last && free > Au::ZERO => {
                    let spaces = self.count_spaces(&ifc, pos, line.end);
                    expand = (free, spaces);
                }
                TextAlign::Justify if text.rtl => x += free,
                _ => {}
            }
            let clamped = clamp == Some(lines) && line.end.item < ifc.items.len();
            let cut = (clamped || (clips && style.ellipsis && line.width > avail)).then(|| {
                let (w, _) = self.text_run(c.id, "\u{2026}");
                lo - c.bx + (avail - w).clamp0()
            });
            let b = LineBox {
                ifc: &ifc,
                start: pos,
                end: line.end,
                x,
                y: cur.y,
                expand,
                cut,
            };
            let height = self.line(&b, c, cur, &mut open);
            cur.y += height;
            pos = line.end;
            first = false;
            if clamped {
                break;
            }
        }
    }

    /// Records boxes that open, close, or leave the flow without any line.
    fn empty_line(
        &mut self,
        ifc: &Ifc,
        start: Pos,
        end: Pos,
        c: &Container,
        cur: &mut Cursor,
        open: &mut Vec<BoxId>,
    ) {
        let y = cur.next_y();
        for item in &ifc.items[start.item..end.item] {
            match *item {
                Item::Open(id) => {
                    open.push(id);
                    let kind = FragKind::Inline {
                        first: true,
                        last: true,
                    };
                    cur.children.push(Child {
                        x: Au::ZERO,
                        y,
                        frag: Rc::new(Frag::new(id, Au::ZERO, Au::ZERO, kind)),
                    });
                }
                Item::Close(_) => {
                    open.pop();
                }
                Item::Oof(id) => {
                    let oof = self.static_oof(id, c, Au::ZERO, y, Au::ZERO);
                    cur.oofs.push(oof);
                }
                _ => {}
            }
        }
    }

    /// Static position of an out-of-flow box at `x` on a line; block-level
    /// boxes would have started below it.
    fn static_oof(&self, id: BoxId, c: &Container, x: Au, y: Au, line: Au) -> Oof {
        if self.style(id).display.is_inline_level() {
            Oof::at(id, x, y)
        } else {
            let below = if x > Au::ZERO { line } else { Au::ZERO };
            let mut oof = Oof::at(id, Au::ZERO, y + below);
            oof.w = c.width;
            oof
        }
    }

    /// Index of the first trailing collapsible glyph of a line, per item.
    fn trailing(&self, ifc: &Ifc, start: Pos, end: Pos) -> Pos {
        let mut i = end.item;
        let mut limit = end.glyph;
        loop {
            if let Some(Item::Text {
                id,
                start: s,
                end: e,
            }) = ifc.items.get(i)
            {
                let from = if i == start.item { start.glyph } else { *s };
                let to = if i == end.item { limit } else { *e };
                let mut g = to;
                while g > from
                    && ifc.is_space(&ifc.glyphs[g - 1])
                    && self.style(*id).text.collapse_spaces
                {
                    g -= 1;
                }
                if g > from {
                    return Pos { item: i, glyph: g };
                }
            } else if i < end.item
                && matches!(
                    ifc.items[i],
                    Item::Atomic(_) | Item::Tab(_) | Item::Block(_)
                )
            {
                return Pos {
                    item: i + 1,
                    glyph: 0,
                };
            }
            if i <= start.item {
                return start;
            }
            i -= 1;
            limit = usize::MAX;
        }
    }

    fn count_spaces(&self, ifc: &Ifc, start: Pos, end: Pos) -> usize {
        let trim = self.trailing(ifc, start, end);
        let mut n = 0;
        for i in start.item..=trim.item {
            if let Some(Item::Text {
                start: s, end: e, ..
            }) = ifc.items.get(i)
            {
                let from = if i == start.item { start.glyph } else { *s };
                let to = if i == trim.item { trim.glyph } else { *e };
                n += ifc
                    .glyphs
                    .get(from..to)
                    .map_or(0, |g| g.iter().filter(|g| ifc.is_space(g)).count());
            }
        }
        n
    }

    /// Offset of the baseline of a box below its parent's baseline.
    /// `ascent` and `descent` are the box's own extents.
    fn baseline_shift(&mut self, id: BoxId, parent: BoxId, ascent: Au, descent: Au) -> Au {
        let size = self.style(parent).text.size;
        match &self.style(id).vertical_align {
            VerticalAlign::Baseline | VerticalAlign::Top | VerticalAlign::Bottom => Au::ZERO,
            VerticalAlign::Sub => Au::from_px(size / 5.0 + 1.0),
            VerticalAlign::Super => -Au::from_px(size / 3.0 + 1.0),
            VerticalAlign::TextTop => ascent - self.font(parent).ascent,
            VerticalAlign::TextBottom => self.font(parent).descent - descent,
            VerticalAlign::Middle => {
                let x_height = Au::from_px(self.font(parent).x_height / 2.0);
                (ascent - descent).half() - x_height
            }
            VerticalAlign::Length(v) => {
                let line = self.line_height(id);
                -resolve(v, Some(line)).unwrap_or(Au::ZERO)
            }
        }
    }

    /// Computes baselines for every box on the line.
    fn metrics(&mut self, b: &LineBox<'_>, c: &Container, open: &[BoxId]) -> Metrics {
        let mut m = Metrics {
            shifts: HashMap::new(),
            baselines: Vec::new(),
            height: Au::ZERO,
        };
        let strut = |e: &mut Self, id: BoxId| {
            let (font, line) = (e.font(id), e.line_height(id));
            half_leading(font.ascent, font.descent, line)
        };
        let (ascent, descent) = strut(self, c.id);
        let mut groups = vec![Group {
            ascent,
            descent,
            bottom: false,
        }];
        m.shifts.insert(
            c.id,
            Shift {
                y: Au::ZERO,
                group: 0,
            },
        );
        let mut stack = vec![c.id];
        let mut add = |e: &mut Self, id: BoxId, parent: BoxId, ascent: Au, descent: Au| {
            let up = m.shifts.get(&parent).copied().unwrap_or(Shift {
                y: Au::ZERO,
                group: 0,
            });
            let align = &e.style(id).vertical_align;
            if matches!(align, VerticalAlign::Top | VerticalAlign::Bottom) {
                m.shifts.insert(
                    id,
                    Shift {
                        y: Au::ZERO,
                        group: groups.len(),
                    },
                );
                groups.push(Group {
                    ascent,
                    descent,
                    bottom: *align == VerticalAlign::Bottom,
                });
                return;
            }
            let y = up.y + e.baseline_shift(id, parent, ascent, descent);
            m.shifts.insert(id, Shift { y, group: up.group });
            let g = &mut groups[up.group];
            g.ascent = g.ascent.max(ascent - y);
            g.descent = g.descent.max(descent + y);
        };
        for &id in open {
            let (ascent, descent) = strut(self, id);
            let parent = stack.last().copied().unwrap_or(c.id);
            add(self, id, parent, ascent, descent);
            stack.push(id);
        }
        for i in b.start.item..=b.end.item.min(b.ifc.items.len().saturating_sub(1)) {
            // An end inside an item means that item contributes its start.
            if i == b.end.item && b.end == b.ifc.start_of(i) {
                break;
            }
            let parent = stack.last().copied().unwrap_or(c.id);
            match b.ifc.items[i] {
                Item::Open(id) => {
                    let (ascent, descent) = strut(self, id);
                    add(self, id, parent, ascent, descent);
                    stack.push(id);
                }
                Item::Close(_) if stack.len() > 1 => {
                    stack.pop();
                }
                Item::Atomic(id) => {
                    let (frag, margin) = self.atomic(id, c);
                    let ascent = margin.top + self.atomic_baseline(id, &frag, margin.bottom);
                    let descent = frag.h + margin.v() - ascent;
                    add(self, id, parent, ascent, descent);
                }
                _ => {}
            }
        }
        let root = groups[0];
        let tallest = groups
            .iter()
            .map(|g| g.ascent + g.descent)
            .max()
            .unwrap_or(Au::ZERO);
        // Top-aligned boxes extend the line downward, bottom-aligned upward.
        let extra = (tallest - root.ascent - root.descent).clamp0();
        let up = if groups
            .iter()
            .any(|g| g.bottom && g.ascent + g.descent == tallest)
        {
            extra
        } else {
            Au::ZERO
        };
        m.height = tallest;
        m.baselines = groups
            .iter()
            .enumerate()
            .map(|(i, g)| match (i, g.bottom) {
                (0, _) => root.ascent + up,
                (_, false) => g.ascent,
                (_, true) => tallest - g.descent,
            })
            .collect();
        m
    }

    /// Baseline of an atomic inline below its top border edge.
    fn atomic_baseline(&self, id: BoxId, frag: &Frag, margin_bottom: Au) -> Au {
        let node = self.node(id);
        let bottom_edge = frag.h + margin_bottom;
        let flows = !matches!(
            node.display,
            crate::style::Display::InlineFlex
                | crate::style::Display::InlineGrid
                | crate::style::Display::InlineTable
        );
        match frag.baselines {
            // Scroll containers align by their margin edge; controls do not.
            Some(_) if flows && node.style.scrolls() && node.control.is_none() => bottom_edge,
            Some((first, last)) => {
                if flows && !matches!(node.control, Some(Control::TextArea { .. })) {
                    last
                } else if flows {
                    bottom_edge
                } else {
                    first
                }
            }
            None => bottom_edge,
        }
    }

    /// Builds the fragments of one line and returns its height.
    fn line(
        &mut self,
        b: &LineBox<'_>,
        c: &Container,
        cur: &mut Cursor,
        open: &mut Vec<BoxId>,
    ) -> Au {
        let m = self.metrics(b, c, open);
        let baseline = |id: BoxId| {
            m.shifts
                .get(&id)
                .map_or(Au::ZERO, |s| m.baselines[s.group] + s.y)
        };
        let trim = self.trailing(b.ifc, b.start, b.end);
        let mut x = b.x;
        let mut hidden = false;
        let (mut expand, mut spaces) = b.expand;
        let mut stack = vec![Open {
            id: c.id,
            x,
            first: false,
            children: Vec::new(),
            oofs: Vec::new(),
        }];
        for &id in open.iter() {
            stack.push(Open {
                id,
                x,
                first: false,
                children: Vec::new(),
                oofs: Vec::new(),
            });
        }
        for i in b.start.item..b.ifc.items.len() {
            if i > b.end.item || (i == b.end.item && b.end == b.ifc.start_of(i)) {
                break;
            }
            let Some(top) = stack.last_mut() else { break };
            match b.ifc.items[i] {
                Item::Open(id) => {
                    let margin = self.margin(id, c.width);
                    let edge = self.border(id).left + self.padding(id, c.width).left;
                    x += margin.left;
                    stack.push(Open {
                        id,
                        x,
                        first: true,
                        children: Vec::new(),
                        oofs: Vec::new(),
                    });
                    x += edge;
                    open.push(id);
                }
                Item::Close(id) => {
                    x += self.border(id).right + self.padding(id, c.width).right;
                    open.pop();
                    self.close(&mut stack, x, true, c, b.y, baseline(id));
                    x += self.margin(id, c.width).right;
                }
                Item::Text {
                    id,
                    start: s,
                    end: e,
                } => {
                    let from = if i == b.start.item { b.start.glyph } else { s };
                    let mut to = if i == b.end.item { b.end.glyph } else { e };
                    match i.cmp(&trim.item) {
                        std::cmp::Ordering::Greater => to = from,
                        std::cmp::Ordering::Equal => to = to.min(trim.glyph).max(from),
                        std::cmp::Ordering::Less => {}
                    }
                    if to == from {
                        continue;
                    }
                    let mut pen = 0.0f64;
                    let mut glyphs = Vec::with_capacity(to - from);
                    for g in &b.ifc.glyphs[from..to] {
                        let at = pen;
                        pen += g.advance;
                        if spaces > 0 && b.ifc.is_space(g) {
                            // Whole units each; the last space takes the rest.
                            let part = Au(expand.0 / spaces as i32);
                            (expand, spaces) = (expand - part, spaces - 1);
                            pen += part.to_px();
                        }
                        if b.cut.is_some_and(|cut| x + Au::from_px(pen) > cut) {
                            if !hidden {
                                hidden = true;
                                self.ellipsis(top, c, x + Au::from_px(at), b.y + baseline(top.id));
                            }
                            continue;
                        }
                        if !hidden && g.gid != INVISIBLE && !b.ifc.is_space(g) {
                            glyphs.push(RunGlyph {
                                font: g.font,
                                gid: g.gid,
                                x: at as f32,
                            });
                        }
                    }
                    let font = self.font(id);
                    let w = Au::from_px_ceil(pen);
                    let kind = FragKind::Text(Rc::new(TextRun {
                        glyphs,
                        baseline: font.ascent,
                    }));
                    top.children.push(Child {
                        x,
                        y: b.y + baseline(top.id) - font.ascent,
                        frag: Rc::new(Frag::new(id, w, font.ascent + font.descent, kind)),
                    });
                    x += w;
                }
                Item::Tab(id) => x += self.tab(id, x - b.x),
                Item::Newline(id) => {
                    let font = self.font(id);
                    if self.node(id).kind == Kind::Break {
                        let kind = FragKind::Text(Rc::new(TextRun {
                            glyphs: Vec::new(),
                            baseline: font.ascent,
                        }));
                        top.children.push(Child {
                            x,
                            y: b.y + baseline(top.id) - font.ascent,
                            frag: Rc::new(Frag::new(
                                id,
                                Au::ZERO,
                                font.ascent + font.descent,
                                kind,
                            )),
                        });
                    }
                }
                Item::Atomic(id) => {
                    let (frag, margin) = self.atomic(id, c);
                    let ascent = self.atomic_baseline(id, &frag, margin.bottom);
                    let (dx, dy) = self.relative_offset(id, c.width, c.height);
                    let w = frag.w;
                    let child = Child {
                        x: x + margin.left + dx,
                        y: b.y + baseline(id) - ascent + dy,
                        frag,
                    };
                    let oofs = &child.frag.oofs;
                    top.oofs
                        .extend(oofs.iter().map(|o| o.shifted(child.x, child.y)));
                    top.children.push(child);
                    x += w + margin.h();
                }
                Item::Oof(id) => {
                    let mut oof = self.static_oof(id, c, x - b.x, b.y, m.height);
                    if self.style(id).display.is_inline_level() {
                        oof.x += b.x;
                    }
                    top.oofs.push(oof);
                }
                Item::Block(_) | Item::Float(_) => {}
            }
        }
        if b.cut.is_some()
            && !hidden
            && let Some(top) = stack.last_mut()
        {
            self.ellipsis(top, c, x, b.y + baseline(c.id));
        }
        while stack.len() > 1 {
            let id = stack[stack.len() - 1].id;
            self.close(&mut stack, x, false, c, b.y, baseline(id));
        }
        if let Some(root) = stack.pop() {
            cur.children.extend(root.children);
            cur.oofs.extend(root.oofs);
        }
        let base = b.y + m.baselines[0];
        let first = cur.baselines.map_or(base, |v| v.0);
        cur.baselines = Some((first, base));
        m.height
    }

    fn ellipsis(&mut self, top: &mut Open, c: &Container, x: Au, baseline: Au) {
        let (w, glyphs) = self.text_run(c.id, "\u{2026}");
        let font = self.font(c.id);
        let kind = FragKind::Text(Rc::new(TextRun {
            glyphs,
            baseline: font.ascent,
        }));
        top.children.push(Child {
            x,
            y: baseline - font.ascent,
            frag: Rc::new(Frag::new(c.id, w, font.ascent + font.descent, kind)),
        });
    }

    /// Finishes the innermost open box, whose border box ends at `x`.
    /// Its children are in container coordinates until now.
    fn close(
        &mut self,
        stack: &mut Vec<Open>,
        x: Au,
        last: bool,
        c: &Container,
        line_y: Au,
        baseline: Au,
    ) {
        if stack.len() < 2 {
            return;
        }
        let Some(done) = stack.pop() else { return };
        let font = self.font(done.id);
        let (mut border, mut padding) = (self.border(done.id), self.padding(done.id, c.width));
        if !done.first {
            (border.left, padding.left) = (Au::ZERO, Au::ZERO);
        }
        if !last {
            (border.right, padding.right) = (Au::ZERO, Au::ZERO);
        }
        let y = line_y + baseline - font.ascent - border.top - padding.top;
        let height = font.ascent + font.descent + border.v() + padding.v();
        let kind = FragKind::Inline {
            first: done.first,
            last,
        };
        let mut f = Frag::new(done.id, (x - done.x).clamp0(), height, kind);
        (f.border, f.padding) = (border, padding);
        f.children = done.children;
        for child in &mut f.children {
            child.x -= done.x;
            child.y -= y;
        }
        let style: &Style = self.style(done.id);
        for oof in &done.oofs {
            let oof = oof.shifted(-done.x, -y);
            if style.contains_absolute() {
                let (w, h) = (f.w - border.h(), f.h - border.v());
                let child = self.absolute(&oof, border.left, border.top, w, h);
                f.oofs
                    .extend(child.frag.oofs.iter().map(|o| o.shifted(child.x, child.y)));
                f.children.push(child);
            } else {
                f.oofs.push(oof);
            }
        }
        let (dx, dy) = self.relative_offset(done.id, c.width, c.height);
        let child = Child {
            x: done.x + dx,
            y: y + dy,
            frag: Rc::new(f),
        };
        if let Some(parent) = stack.last_mut() {
            parent
                .oofs
                .extend(child.frag.oofs.iter().map(|o| o.shifted(child.x, child.y)));
            parent.children.push(child);
        }
    }

    /// Intrinsic widths of a container with inline-level children.
    pub fn inline_intrinsic(&mut self, id: BoxId) -> (Au, Au) {
        let ifc = self.ifc(id);
        let indent = resolve(&self.style(id).text.indent, None).unwrap_or(Au::ZERO);
        let (mut min, mut max) = (Au::ZERO, Au::ZERO);
        // Current unbreakable piece, line without trailing space, and line.
        let (mut word, mut solid, mut line) = (indent, indent, indent);
        let mut floating = Au::ZERO;
        let mut prev_wrap = self.style(id).text.wrap;
        for (i, item) in ifc.items.iter().enumerate() {
            let offset = ifc.offsets[i];
            if !matches!(item, Item::Close(_) | Item::Text { .. })
                && ifc.can_break(offset)
                && prev_wrap
            {
                min = min.max(word);
                word = Au::ZERO;
            }
            match *item {
                Item::Open(id) => {
                    let e = self.inline_edges(id, Au::ZERO);
                    word += e.left;
                    line += e.left;
                    solid = solid.max(line);
                }
                Item::Close(id) => {
                    let e = self.inline_edges(id, Au::ZERO);
                    word += e.right;
                    line += e.right;
                    if e.right != Au::ZERO {
                        solid = line;
                    }
                }
                Item::Text { id, start, end } => {
                    let style = &self.tree.boxes[id].style.text;
                    let (base_line, mut run) = (line, 0.0f64);
                    let (mut base_word, mut piece) = (word, 0.0f64);
                    for g in &ifc.glyphs[start..end] {
                        let o = g.cluster as usize;
                        if style.wrap && (ifc.can_break(o) || style.break_anywhere) {
                            min = min.max(word);
                            (base_word, piece, word) = (Au::ZERO, 0.0, Au::ZERO);
                        }
                        run += g.advance;
                        piece += g.advance;
                        line = base_line + Au::from_px_ceil(run);
                        if !(ifc.is_space(g) && style.collapse_spaces) {
                            word = base_word + Au::from_px_ceil(piece);
                            solid = line;
                        } else if !style.wrap {
                            word = base_word + Au::from_px_ceil(piece);
                        }
                    }
                    prev_wrap = style.wrap;
                }
                Item::Tab(id) => {
                    let w = self.tab(id, line);
                    line += w;
                    word += w;
                }
                Item::Newline(_) => {
                    max = max.max(solid);
                    min = min.max(word);
                    (word, solid, line) = (Au::ZERO, Au::ZERO, Au::ZERO);
                }
                Item::Atomic(id) => {
                    let (lo, hi) = self.contribution(id);
                    line += hi;
                    solid = line;
                    if prev_wrap {
                        min = min.max(word).max(lo);
                        word = Au::ZERO;
                    } else {
                        word += lo;
                    }
                }
                Item::Block(id) => {
                    let (lo, hi) = self.contribution(id);
                    max = max.max(solid).max(hi);
                    min = min.max(word).max(lo);
                    (word, solid, line) = (Au::ZERO, Au::ZERO, Au::ZERO);
                }
                Item::Float(id) => {
                    let (lo, hi) = self.contribution(id);
                    min = min.max(lo);
                    floating += hi;
                }
                Item::Oof(_) => {}
            }
        }
        // Without wrapping, trailing spaces still belong to the last word.
        (
            min.max(word.min(solid.max(word))),
            max.max(solid) + floating,
        )
    }
}
