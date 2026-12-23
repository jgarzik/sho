//! Flexible box layout (CSS Flexbox 1, section 9).

use std::rc::Rc;

use crate::engine::{Body, Child, Engine, Frag, Frame, Oof, Space};
use crate::style::{Align, Size};
use crate::tree::{BoxId, Kind};
use crate::unit::{Au, Sides};

struct Item {
    id: BoxId,
    margin: Sides,
    /// Flex base size, limits, and result, all border-box main sizes.
    base: Au,
    min: Au,
    max: Au,
    main: Au,
    /// Border-box cross size once known.
    cross: Au,
    align: Align,
    frag: Rc<Frag>,
}

/// Splits `free` space into an offset before the first item and extra space
/// between items.
pub fn distribute(align: Align, free: Au, count: usize, reverse: bool) -> (Au, Au) {
    let n = i32::try_from(count).unwrap_or(i32::MAX).max(1);
    let share = |parts: i32| Au(free.0 / parts.max(1));
    match align {
        Align::Center => (free.half(), Au::ZERO),
        Align::FlexEnd => (free, Au::ZERO),
        // `start` and `end` ignore a reversed axis.
        Align::End if !reverse => (free, Au::ZERO),
        Align::Start if reverse => (free, Au::ZERO),
        // Distributed alignment falls back to a safe edge when overfull.
        Align::SpaceBetween if free > Au::ZERO && n > 1 => (Au::ZERO, share(n - 1)),
        Align::SpaceAround if free > Au::ZERO => (share(n).half(), share(n)),
        Align::SpaceEvenly if free > Au::ZERO => (share(n.saturating_add(1)), share(n + 1)),
        _ => (Au::ZERO, Au::ZERO),
    }
}

impl Engine<'_> {
    /// In-flow children by `order`, and out-of-flow children.
    pub fn ordered_children(&self, id: BoxId) -> (Vec<BoxId>, Vec<BoxId>) {
        let children = &self.node(id).children;
        let (oof, mut items): (Vec<_>, Vec<_>) = children
            .iter()
            .partition(|&&c| self.style(c).is_out_of_flow());
        items.sort_by_key(|&c| self.style(c).order);
        (items, oof)
    }

    /// Alignment of `item` in its container's cross or inline axis.
    pub fn self_align(own: Align, container: Align) -> Align {
        let align = if own == Align::Auto { container } else { own };
        if align == Align::Normal {
            Align::Stretch
        } else {
            align
        }
    }

    /// Lays out flex item `id` with border-box sizes where given.
    fn flex_item(
        &mut self,
        id: BoxId,
        f: &Frame,
        avail: Au,
        width: Option<Au>,
        height: Option<Au>,
    ) -> Rc<Frag> {
        let space = Space {
            cb_width: f.width,
            cb_height: f.height,
            avail,
            fit: true,
            width,
            height,
            measuring: false,
        };
        self.layout(id, &space)
    }

    pub fn flex(&mut self, f: &Frame) -> Body {
        let style = self.style(f.id);
        let column = style.column;
        let gap = |i: usize, basis| {
            crate::style::resolve(&style.gap[i], basis)
                .unwrap_or(Au::ZERO)
                .clamp0()
        };
        let (gap_x, gap_y) = (gap(0, Some(f.width)), gap(1, f.height));
        let (main_gap, cross_gap) = if column {
            (gap_y, gap_x)
        } else {
            (gap_x, gap_y)
        };
        let (ids, oof_ids) = self.ordered_children(f.id);
        let mut items: Vec<Item> = Vec::with_capacity(ids.len());
        for id in ids {
            items.push(self.flex_base(id, f));
        }
        let main_margin = |i: &Item| if column { i.margin.v() } else { i.margin.h() };
        let cross_margin = |i: &Item| if column { i.margin.h() } else { i.margin.v() };

        // Collect lines.
        let main_limit = if column {
            f.height
                .or((f.max_height < Au::MAX).then_some(f.max_height))
        } else {
            Some(f.width)
        };
        let mut lines: Vec<std::ops::Range<usize>> = Vec::new();
        let (mut from, mut used) = (0, Au::ZERO);
        for (i, item) in items.iter().enumerate() {
            let outer = item.base.min(item.max).max(item.min) + main_margin(item);
            let gap = if i > from { main_gap } else { Au::ZERO };
            if style.wrap && i > from && main_limit.is_some_and(|m| used + gap + outer > m) {
                lines.push(from..i);
                (from, used) = (i, outer);
            } else {
                used += gap + outer;
            }
        }
        if from < items.len() {
            lines.push(from..items.len());
        }

        // Main size of the container.
        let content_main = |items: &[Item]| {
            let gaps = Au(main_gap
                .0
                .saturating_mul(items.len().saturating_sub(1) as i32));
            items
                .iter()
                .map(|i| i.base.min(i.max).max(i.min) + main_margin(i))
                .sum::<Au>()
                + gaps
        };
        let main_size = if column {
            f.height.unwrap_or_else(|| {
                let content = lines.iter().map(|l| content_main(&items[l.clone()])).max();
                let content = content.unwrap_or(Au::ZERO);
                content.min(f.max_height).max(f.min_height)
            })
        } else {
            f.width
        };

        // Resolve flexible lengths and lay out each item at its main size.
        for line in &lines {
            let line = &mut items[line.clone()];
            let gaps = Au(main_gap
                .0
                .saturating_mul(line.len().saturating_sub(1) as i32));
            let margins = line.iter().map(main_margin).sum::<Au>();
            self.resolve_flexible(line, main_size - gaps - margins);
            for item in line {
                item.frag = if column {
                    let w = self.column_width(item, f);
                    self.flex_item(item.id, f, w, Some(w), Some(item.main))
                } else {
                    self.flex_item(item.id, f, f.width, Some(item.main), None)
                };
                item.cross = if column { item.frag.w } else { item.frag.h };
            }
        }

        // Cross sizes of the lines.
        let cross_size = if column { Some(f.width) } else { f.height };
        let mut line_cross = Vec::with_capacity(lines.len());
        let mut line_ascent = Vec::with_capacity(lines.len());
        for line in &lines {
            let (mut size, mut above, mut below) = (Au::ZERO, Au::ZERO, Au::ZERO);
            for item in &items[line.clone()] {
                size = size.max(item.cross + cross_margin(item));
                if !column && item.align == Align::Baseline {
                    let ascent = item.margin.top + baseline(&item.frag);
                    above = above.max(ascent);
                    below = below.max(item.cross + cross_margin(item) - ascent);
                }
            }
            line_cross.push(size.max(above + below));
            line_ascent.push(above);
        }
        if !style.wrap {
            if let (Some(size), [only]) = (cross_size, &mut line_cross[..]) {
                *only = size;
            } else if let [only] = &mut line_cross[..] {
                *only = (*only).min(f.max_height).max(f.min_height);
            }
        }
        let gaps = Au(cross_gap
            .0
            .saturating_mul(lines.len().saturating_sub(1) as i32));
        let total = line_cross.iter().copied().sum::<Au>() + gaps;
        let cross = cross_size.unwrap_or_else(|| total.min(f.max_height).max(f.min_height));
        let content_align = match style.align_content {
            Align::Normal | Align::Auto => Align::Stretch,
            a => a,
        };
        let free = cross - total;
        if style.wrap && content_align == Align::Stretch && free > Au::ZERO {
            let share = Au(free.0 / i32::try_from(lines.len()).unwrap_or(i32::MAX).max(1));
            line_cross.iter_mut().for_each(|c| *c += share);
        }
        // Offsets count from the cross-start edge, which may be reversed.
        let (mut cross_at, between) = if style.wrap {
            distribute(content_align, free, lines.len(), style.wrap_reverse)
        } else {
            (Au::ZERO, Au::ZERO)
        };

        let mut body = Body::default();
        // Row containers in right-to-left text start from the right.
        let mirror_main = style.reverse != (!column && style.text.rtl);
        for (n, line) in lines.iter().enumerate() {
            let size = line_cross[n];
            let range = line.clone();
            let gaps = Au(main_gap
                .0
                .saturating_mul(range.len().saturating_sub(1) as i32));
            let used = items[range.clone()]
                .iter()
                .map(|i| i.main + main_margin(i))
                .sum::<Au>()
                + gaps;
            let mut free = main_size - used;
            let autos: usize = items[range.clone()]
                .iter()
                .map(|i| {
                    let (a, b) = self.auto_margins(i.id, column);
                    usize::from(a) + usize::from(b)
                })
                .sum();
            let auto_share = if autos > 0 && free > Au::ZERO {
                let share = Au(free.0 / autos as i32);
                free = Au::ZERO;
                share
            } else {
                Au::ZERO
            };
            let (lead, extra) = distribute(style.justify_content, free, range.len(), style.reverse);
            let mut main_at = lead;
            for item in &mut items[range] {
                self.stretch(item, f, size - cross_margin(item));
                let (auto_before, auto_after) = self.auto_margins(item.id, column);
                let (cross_before, cross_after) = self.auto_margins(item.id, !column);
                let (m_start, c_start) = if column {
                    (item.margin.top, item.margin.left)
                } else if mirror_main {
                    (item.margin.right, item.margin.top)
                } else {
                    (item.margin.left, item.margin.top)
                };
                let (auto_start, auto_end) = if mirror_main {
                    (auto_after, auto_before)
                } else {
                    (auto_before, auto_after)
                };
                if auto_start {
                    main_at += auto_share;
                }
                let main_pos = if mirror_main {
                    let start = if column { item.margin.bottom } else { m_start };
                    main_size - main_at - start - item.main
                } else {
                    main_at + m_start
                };
                let room = size - item.cross - cross_margin(item);
                let cross_offset = match (cross_before, cross_after) {
                    (true, true) if room > Au::ZERO => room.half(),
                    (true, false) if room > Au::ZERO => room,
                    (true, _) | (_, true) => Au::ZERO,
                    _ => match item.align {
                        Align::Center => room.half(),
                        Align::End => room,
                        Align::FlexEnd if !style.wrap_reverse => room,
                        Align::FlexStart | Align::Stretch if style.wrap_reverse => room,
                        Align::Baseline if !column => {
                            line_ascent[n] - item.margin.top - baseline(&item.frag)
                        }
                        _ => Au::ZERO,
                    },
                };
                let line_at = if style.wrap_reverse {
                    cross - cross_at - size
                } else {
                    cross_at
                };
                let cross_pos = line_at + c_start + cross_offset;
                let (x, y) = if column {
                    (cross_pos, main_pos)
                } else {
                    (main_pos, cross_pos)
                };
                let (dx, dy) = self.relative_offset(item.id, f.width, f.height);
                let child = Child {
                    x: f.x + x + dx,
                    y: f.y + y + dy,
                    frag: Rc::clone(&item.frag),
                };
                body.oofs
                    .extend(child.frag.oofs.iter().map(|o| o.shifted(child.x, child.y)));
                if n == 0 && (body.baselines.is_none() || item.align == Align::Baseline) {
                    let b = child.y + baseline(&child.frag);
                    body.baselines = Some((b, b));
                }
                body.children.push(child);
                main_at += item.main + main_margin(item) + main_gap + extra;
                if auto_end {
                    main_at += auto_share;
                }
            }
            cross_at += size + cross_gap + between;
        }
        body.height = if column { main_size } else { cross };
        for id in oof_ids {
            let align = Self::self_align(self.style(id).align_self, style.align_items);
            let main = match (style.justify_content, style.reverse) {
                (Align::Center | Align::SpaceAround | Align::SpaceEvenly, _) => Align::Center,
                (Align::FlexEnd, false) | (Align::End, _) => Align::End,
                (Align::FlexEnd | Align::Start, true) => Align::Start,
                (_, true) => Align::End,
                _ => Align::Start,
            };
            let height = f.height.unwrap_or(body.height);
            body.oofs.push(Oof {
                id,
                x: f.x,
                y: f.y,
                w: f.width,
                h: height,
                align: if column { [align, main] } else { [main, align] },
            });
        }
        body
    }

    /// Whether the margins before and after are `auto` in the given axis.
    fn auto_margins(&self, id: BoxId, vertical: bool) -> (bool, bool) {
        let [top, right, bottom, left] = self.style(id).margin.each_ref().map(Option::is_none);
        if vertical {
            (top, bottom)
        } else {
            (left, right)
        }
    }

    /// Border-box width of an item in a column container.
    fn column_width(&mut self, item: &Item, f: &Frame) -> Au {
        let style = self.style(item.id);
        let (before, after) = self.auto_margins(item.id, false);
        let edges = self.border(item.id).h() + self.padding(item.id, f.width).h();
        let avail = (f.width - item.margin.h()).clamp0();
        // Wrapped columns size to content first; one line fills the container.
        if style.width.is_auto()
            && item.align == Align::Stretch
            && !(before || after)
            && !self.style(f.id).wrap
        {
            return self.limit_width(item.id, avail, Some(f.width), avail, edges);
        }
        if matches!(self.node(item.id).kind, Kind::Replaced(_)) {
            return self.flex_item(item.id, f, avail, None, None).w;
        }
        let mut space = Space::fill(f.width, f.height, avail);
        space.fit = true;
        self.border_width(item.id, &space, edges)
    }

    /// Determines the flex base size and automatic minimum of `id`.
    fn flex_base(&mut self, id: BoxId, f: &Frame) -> Item {
        let container = self.style(f.id);
        let column = container.column;
        let style = self.style(id);
        let margin = self.margin(id, f.width);
        let edges = self.border(id) + self.padding(id, f.width);
        let mut item = Item {
            id,
            margin,
            base: Au::ZERO,
            min: Au::ZERO,
            max: Au::MAX,
            main: Au::ZERO,
            cross: Au::ZERO,
            align: Self::self_align(style.align_self, container.align_items),
            frag: Rc::new(Frag::new(
                id,
                Au::ZERO,
                Au::ZERO,
                crate::engine::FragKind::Box,
            )),
        };
        let avail = (f.width - margin.h()).clamp0();
        let auto_basis = style.basis.is_auto();
        if column {
            let size = if auto_basis {
                &style.height
            } else {
                &style.basis
            };
            let definite = self.border_height(style, size, f.height, edges.v());
            let auto_min = style.min[1].is_auto() && !style.scrolls();
            // The content height is needed for the base or the minimum.
            let content = if definite.is_none() || auto_min {
                let w = self.column_width(&item, f);
                Some(self.content_height(id, f, w, edges.v()))
            } else {
                None
            };
            item.base = definite.or(content).unwrap_or(edges.v());
            let (min, max) = self.height_limits(id, f.height, edges.v());
            item.max = max;
            item.min = if auto_min {
                let specified = self.border_height(style, &style.height, f.height, edges.v());
                let content = content.unwrap_or(edges.v());
                specified.map_or(content, |s| content.min(s)).min(max)
            } else {
                min
            };
        } else {
            let size = if auto_basis {
                &style.width
            } else {
                &style.basis
            };
            let basis = Some(f.width);
            let definite = self.width_of(id, size, basis, avail, edges.h());
            let replaced = matches!(self.node(id).kind, Kind::Replaced(_));
            item.base = match definite {
                Some(w) => w,
                None if replaced || style.aspect.is_some() => {
                    self.flex_item(id, f, Au::MAX, None, None).w
                }
                None => self.intrinsic(id).1 + edges.h(),
            };
            item.max = self
                .width_of(id, &style.max[0], basis, avail, edges.h())
                .unwrap_or(Au::MAX);
            let min = self.width_of(id, &style.min[0], basis, avail, edges.h());
            item.min = match min {
                Some(m) => m,
                None if style.scrolls() => edges.h(),
                None => {
                    let content = self.intrinsic(id).0 + edges.h();
                    let specified = self.width_of(id, &style.width, basis, avail, edges.h());
                    specified.map_or(content, |s| content.min(s)).min(item.max)
                }
            };
        }
        item.min = item.min.max(if column { edges.v() } else { edges.h() });
        item.max = item.max.max(item.min);
        item
    }

    /// Border-box height of `id` at width `w` ignoring its own `height`.
    fn content_height(&mut self, id: BoxId, f: &Frame, w: Au, edges: Au) -> Au {
        let node = self.node(id);
        if node.style.height.is_auto() || matches!(node.kind, Kind::Replaced(_)) {
            return self.flex_item(id, f, w, Some(w), None).h;
        }
        // Measure the content extent inside the fixed-height box.
        let frag = self.flex_item(id, f, w, Some(w), None);
        let bottom = frag
            .children
            .iter()
            .map(|c| c.y + c.frag.h)
            .max()
            .unwrap_or(Au::ZERO);
        (bottom + frag.border.bottom + frag.padding.bottom).max(edges)
    }

    /// Resolves flexible lengths (section 9.7). `space` excludes margins and
    /// gaps.
    fn resolve_flexible(&self, items: &mut [Item], space: Au) {
        let hypothetical = |i: &Item| i.base.min(i.max).max(i.min);
        let total = items.iter().map(hypothetical).sum::<Au>();
        let grow = total < space;
        let factor = |i: &Item| {
            let s = self.style(i.id);
            if grow { s.grow } else { s.shrink }
        };
        let mut frozen: Vec<bool> = items
            .iter()
            .map(|i| {
                let h = hypothetical(i);
                factor(i) == 0.0 || if grow { i.base > h } else { i.base < h }
            })
            .collect();
        for i in items.iter_mut() {
            i.main = hypothetical(i);
        }
        let free_space = |items: &[Item], frozen: &[bool]| {
            space
                - items
                    .iter()
                    .zip(frozen)
                    .map(|(i, f)| if *f { i.main } else { i.base })
                    .sum::<Au>()
        };
        let initial = free_space(items, &frozen).to_px();
        while frozen.iter().any(|f| !f) {
            let mut free = free_space(items, &frozen).to_px();
            let live = || items.iter().zip(&frozen).filter(|(_, f)| !**f);
            let factors: f64 = live().map(|(i, _)| factor(i)).sum();
            if factors < 1.0 && (initial * factors).abs() < free.abs() {
                free = initial * factors;
            }
            let scaled: f64 = live().map(|(i, _)| factor(i) * i.base.to_px()).sum();
            // Cumulative rounding spreads leftover units over the items.
            let (mut share, mut given) = (0.0, Au::ZERO);
            let mut violation = Au::ZERO;
            let mut clamped = vec![Au::ZERO; items.len()];
            for (n, item) in items.iter_mut().enumerate() {
                if frozen[n] {
                    continue;
                }
                let s = self.style(item.id);
                share += if grow {
                    free * s.grow / factors
                } else if scaled > 0.0 {
                    free * s.shrink * item.base.to_px() / scaled
                } else {
                    0.0
                };
                let part = Au::from_px(share) - given;
                given += part;
                let target = item.base + part;
                item.main = target.min(item.max).max(item.min);
                clamped[n] = item.main - target;
                violation += clamped[n];
            }
            let mut progress = false;
            for (n, c) in clamped.iter().enumerate() {
                let freeze = match violation.cmp(&Au::ZERO) {
                    std::cmp::Ordering::Equal => true,
                    std::cmp::Ordering::Greater => *c > Au::ZERO,
                    std::cmp::Ordering::Less => *c < Au::ZERO,
                };
                if freeze && !frozen[n] {
                    frozen[n] = true;
                    progress = true;
                }
            }
            if !progress {
                break;
            }
        }
    }

    /// Stretches `item` to cross size `size` when its style asks for it.
    fn stretch(&mut self, item: &mut Item, f: &Frame, size: Au) {
        let column = self.style(f.id).column;
        let style = self.style(item.id);
        let cross_auto = if column {
            style.width.is_auto()
        } else {
            style.height.is_auto()
        };
        let (before, after) = self.auto_margins(item.id, !column);
        if item.align != Align::Stretch || !cross_auto || before || after {
            return;
        }
        let edges = self.border(item.id) + self.padding(item.id, f.width);
        let size = if column {
            self.limit_width(item.id, size, Some(f.width), size, edges.h())
        } else {
            let (min, max) = self.height_limits(item.id, f.height, edges.v());
            size.min(max).max(min)
        };
        if size == item.cross && (column || !self.percent_children(item.id)) {
            return;
        }
        item.cross = size;
        item.frag = if column {
            self.flex_item(item.id, f, size, Some(size), Some(item.main))
        } else {
            self.flex_item(item.id, f, f.width, Some(item.main), Some(size))
        };
    }

    /// Whether a definite height could change the children of `id`.
    fn percent_children(&self, id: BoxId) -> bool {
        self.node(id).children.iter().any(|&c| {
            let s = self.style(c);
            matches!(&s.height, Size::Length(h) if h.has_percent())
                || s.min[1].has_percent()
                || s.max[1].has_percent()
        })
    }

    pub fn flex_intrinsic(&mut self, id: BoxId) -> (Au, Au) {
        let style = self.style(id);
        let gap = crate::style::resolve(&style.gap[0], None)
            .unwrap_or(Au::ZERO)
            .clamp0();
        let (items, _) = self.ordered_children(id);
        let (mut min, mut max) = (Au::ZERO, Au::ZERO);
        for (n, item) in items.into_iter().enumerate() {
            let (lo, hi) = self.contribution(item);
            let gap = if n > 0 { gap } else { Au::ZERO };
            if style.column {
                (min, max) = (min.max(lo), max.max(hi));
            } else {
                max += hi + gap;
                min = if style.wrap {
                    min.max(lo)
                } else {
                    min + lo + gap
                };
            }
        }
        (min, max)
    }
}

/// First baseline of `frag`, synthesized from its bottom edge if missing.
pub fn baseline(frag: &Frag) -> Au {
    frag.baselines.map_or(frag.h, |b| b.0)
}
