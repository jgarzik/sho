//! Table layout (CSS 2.2 chapter 17, CSS Tables 3).

use std::collections::HashMap;
use std::rc::Rc;

use sho_gfx::color::Color;
use sho_gfx::display::LineStyle;

use crate::engine::{Body, Child, Engine, Frag, FragKind, Frame, Space};
use crate::flex::baseline;
use crate::style::{Display, Size, VerticalAlign};
use crate::tree::BoxId;
use crate::unit::{Au, Sides};

/// Most columns in one table.
const MAX_COLUMNS: usize = 1000;

struct Cell {
    id: BoxId,
    row: usize,
    col: usize,
    rows: usize,
    cols: usize,
}

struct Row {
    /// Row and row group boxes.
    id: BoxId,
    group: usize,
}

/// Table structure, independent of sizes.
#[derive(Default)]
struct Grid {
    captions: Vec<BoxId>,
    groups: Vec<BoxId>,
    rows: Vec<Row>,
    cells: Vec<Cell>,
    columns: usize,
    /// `<col>` boxes by column.
    cols: Vec<Option<BoxId>>,
}

#[derive(Clone, Copy, Debug, Default)]
struct Column {
    min: Au,
    max: Au,
    fixed: bool,
    percent: f64,
}

type Edge = (Au, LineStyle, Color);

/// Resolved borders of one cell.
#[derive(Clone, Debug)]
struct CellBorder {
    widths: Sides,
    winners: Option<Box<[(LineStyle, Color); 4]>>,
}

/// Sum of `sizes` with `spacing` between them.
fn span_sum(sizes: &[Au], spacing: Au) -> Au {
    sizes.iter().copied().sum::<Au>()
        + Au(spacing
            .0
            .saturating_mul(sizes.len().saturating_sub(1) as i32))
}

/// Adds `extra` to `sizes` in proportion to `weights`, or evenly without any.
fn share(sizes: &mut [Au], extra: Au, weights: &[f64]) {
    let total: f64 = weights.iter().sum();
    let count = sizes.len() as f64;
    let (mut sum, mut given) = (0.0, Au::ZERO);
    for (s, w) in sizes.iter_mut().zip(weights) {
        sum += if total > 0.0 { w / total } else { 1.0 / count };
        let upto = extra.ratio(sum, 1.0);
        *s += upto - given;
        given = upto;
    }
}

impl Grid {
    /// Gives the next `span` columns the style of box `id`.
    fn add_columns(&mut self, id: BoxId, span: u32) {
        let len = (self.cols.len() + span as usize).min(MAX_COLUMNS);
        self.cols.resize(len, Some(id));
    }
}

impl Engine<'_> {
    fn table_grid(&self, id: BoxId) -> Grid {
        let mut g = Grid::default();
        let (mut head, mut body, mut foot) = (Vec::new(), Vec::new(), Vec::new());
        for &c in &self.node(id).children {
            let node = self.node(c);
            match node.display {
                Display::Caption => g.captions.push(c),
                Display::HeaderGroup if head.is_empty() => head.push(c),
                Display::FooterGroup if foot.is_empty() => foot.push(c),
                d if d.is_row_group() => body.push(c),
                Display::Column => g.add_columns(c, node.col_span),
                Display::ColumnGroup if node.children.is_empty() => {
                    g.add_columns(c, node.col_span);
                }
                Display::ColumnGroup => {
                    for &col in &node.children {
                        g.add_columns(col, self.node(col).col_span);
                    }
                }
                _ => {}
            }
        }

        g.columns = g.cols.len();
        for group in head.into_iter().chain(body).chain(foot) {
            let first = g.rows.len();
            let rows = &self.node(group).children;
            // Last row each column is still occupied through.
            let mut busy: Vec<usize> = Vec::new();
            for (r, &row) in rows.iter().enumerate() {
                let mut col = 0;
                for &cell in &self.node(row).children {
                    if !self.node(cell).in_flow() {
                        continue;
                    }
                    while busy.get(col).is_some_and(|&b| b > r) {
                        col += 1;
                    }
                    if col >= MAX_COLUMNS {
                        break;
                    }
                    let node = self.node(cell);
                    let cols = (node.col_span as usize).min(MAX_COLUMNS - col);
                    let span = (node.row_span as usize).min(rows.len() - r);
                    if busy.len() < col + cols {
                        busy.resize(col + cols, 0);
                    }
                    busy[col..col + cols].fill(r + span);
                    g.cells.push(Cell {
                        id: cell,
                        row: first + r,
                        col,
                        rows: span,
                        cols,
                    });
                    col += cols;
                    g.columns = g.columns.max(col);
                }
                g.rows.push(Row {
                    id: row,
                    group: g.groups.len(),
                });
            }
            g.groups.push(group);
        }
        g.cols.resize(g.columns, None);
        g
    }

    fn edge(&self, id: BoxId, side: usize) -> Edge {
        let s = self.style(id);
        let color = s.border_color[side].unwrap_or(s.text.color);
        (s.border[side], s.border_style[side], color)
    }

    /// Resolves the borders of every cell and of the table itself.
    fn table_borders(&self, id: BoxId, g: &Grid) -> (Vec<CellBorder>, Sides) {
        if !self.style(id).text.collapse_borders {
            let cells = g.cells.iter().map(|c| CellBorder {
                widths: self.border(c.id),
                winners: None,
            });
            return (cells.collect(), self.border(id));
        }
        // Wider borders win, then stronger styles, then the earlier candidate.
        let rank = |e: &Edge| {
            let style = match e.1 {
                LineStyle::None => 0,
                LineStyle::Inset => 1,
                LineStyle::Groove => 2,
                LineStyle::Outset => 3,
                LineStyle::Ridge => 4,
                LineStyle::Dotted => 5,
                LineStyle::Dashed => 6,
                LineStyle::Solid => 7,
                LineStyle::Double => 8,
            };
            (e.0, style)
        };
        let better = |a: Edge, b: Edge| if rank(&b) > rank(&a) { b } else { a };
        let mut owner: HashMap<(usize, usize), usize> = HashMap::new();
        for (n, c) in g.cells.iter().enumerate() {
            // Interior slots of huge spans never touch a neighbor.
            for r in c.row..c.row + c.rows {
                owner.insert((r, c.col), n);
                owner.insert((r, c.col + c.cols - 1), n);
            }
            for col in c.col..c.col + c.cols {
                owner.insert((c.row, col), n);
                owner.insert((c.row + c.rows - 1, col), n);
            }
        }
        let mut outer = Sides::ZERO;
        let cells = g
            .cells
            .iter()
            .map(|c| {
                let neighbors = [
                    c.row.checked_sub(1).map(|r| (r, c.col)),
                    Some((c.row, c.col + c.cols)),
                    Some((c.row + c.rows, c.col)),
                    c.col.checked_sub(1).map(|col| (c.row, col)),
                ];
                let at_edge = [
                    c.row == 0,
                    c.col + c.cols == g.columns,
                    c.row + c.rows == g.rows.len(),
                    c.col == 0,
                ];
                let mut widths = [Au::ZERO; 4];
                let mut winners = [(LineStyle::None, Color::TRANSPARENT); 4];
                for side in 0..4 {
                    let mut e = self.edge(c.id, side);
                    if let Some(&n) = neighbors[side].and_then(|k| owner.get(&k)) {
                        // The cell above or to the left wins ties.
                        let other = self.edge(g.cells[n].id, (side + 2) % 4);
                        e = if side == 0 || side == 3 {
                            better(other, e)
                        } else {
                            better(e, other)
                        };
                    }
                    if side % 2 == 0 {
                        let row = if side == 0 { c.row } else { c.row + c.rows - 1 };
                        e = better(e, self.edge(g.rows[row].id, side));
                    }
                    if at_edge[side] {
                        e = better(e, self.edge(id, side));
                    }
                    let half = e.0.half();
                    widths[side] = half;
                    winners[side] = (e.1, e.2);
                    if at_edge[side] {
                        let o = match side {
                            0 => &mut outer.top,
                            1 => &mut outer.right,
                            2 => &mut outer.bottom,
                            _ => &mut outer.left,
                        };
                        *o = (*o).max(half);
                    }
                }
                CellBorder {
                    widths: Sides::from_array(widths),
                    winners: Some(Box::new(winners)),
                }
            })
            .collect();
        (cells, outer)
    }

    fn spacing(&self, id: BoxId) -> (Au, Au) {
        let text = &self.style(id).text;
        if text.collapse_borders {
            (Au::ZERO, Au::ZERO)
        } else {
            text.border_spacing
        }
    }

    /// Intrinsic and specified widths of every column.
    fn columns(&mut self, g: &Grid, borders: &[CellBorder], spacing: Au) -> Vec<Column> {
        let mut out = vec![Column::default(); g.columns];
        for (i, col) in g.cols.iter().enumerate() {
            let Some(col) = col else { continue };
            match &self.style(*col).width {
                Size::Length(c) if c.has_percent() => out[i].percent = c.resolve(100.0).max(0.0),
                size => {
                    if let Some(w) = size.resolve(None) {
                        out[i].max = w.clamp0();
                        out[i].fixed = true;
                    }
                }
            }
        }
        let mut order: Vec<usize> = (0..g.cells.len()).collect();
        order.sort_by_key(|&n| g.cells[n].cols);
        for n in order {
            let cell = &g.cells[n];
            let style = self.style(cell.id);
            let edges = borders[n].widths.h() + self.padding(cell.id, Au::ZERO).h();
            let (min, max) = self.intrinsic(cell.id);
            let (mut min, mut max) = (min + edges, max + edges);
            if let Some(m) = style.min[0].resolve(None) {
                min = min.max(m + if style.border_box { Au::ZERO } else { edges });
                max = max.max(min);
            }
            let mut percent = 0.0;
            let mut fixed = false;
            match &style.width {
                Size::Length(c) if c.has_percent() => percent = c.resolve(100.0).max(0.0),
                size => {
                    if let Some(w) = size.resolve(None) {
                        let w = w.clamp0() + if style.border_box { Au::ZERO } else { edges };
                        max = w.max(min);
                        fixed = true;
                    }
                }
            }
            let range = cell.col..cell.col + cell.cols;
            if cell.cols == 1 {
                let c = &mut out[cell.col];
                c.min = c.min.max(min);
                c.max = if fixed && !c.fixed {
                    max.max(c.min)
                } else if fixed == c.fixed {
                    c.max.max(max)
                } else {
                    c.max.max(min)
                };
                c.fixed |= fixed;
                c.percent = c.percent.max(percent);
                continue;
            }
            // Spanning cells widen their columns in proportion to content.
            let gaps = Au(spacing.0.saturating_mul(cell.cols as i32 - 1));
            let spanned = &mut out[range];
            let weights: Vec<f64> = spanned.iter().map(|c| c.max.to_px()).collect();
            let widen = |mut sizes: Vec<Au>, want: Au| {
                let extra = want - gaps - sizes.iter().copied().sum::<Au>();
                if extra > Au::ZERO {
                    share(&mut sizes, extra, &weights);
                }
                sizes
            };
            let mins = widen(spanned.iter().map(|c| c.min).collect(), min);
            let maxes = widen(spanned.iter().map(|c| c.max).collect(), max);
            for ((c, lo), hi) in spanned.iter_mut().zip(mins).zip(maxes) {
                (c.min, c.max) = (lo, hi);
            }
            for c in spanned.iter_mut() {
                c.max = c.max.max(c.min);
            }
            let known: f64 = spanned.iter().map(|c| c.percent).sum();
            let open = spanned.iter().filter(|c| c.percent == 0.0).count();
            if percent > known && open > 0 {
                for c in spanned.iter_mut().filter(|c| c.percent == 0.0) {
                    c.percent = (percent - known) / open as f64;
                }
            }
        }
        let mut left = 100.0;
        for c in &mut out {
            c.max = c.max.max(c.min);
            c.percent = c.percent.min(left);
            left -= c.percent;
        }
        out
    }

    /// Minimum and preferred widths of the table grid without borders.
    fn grid_widths(columns: &[Column], gaps: Au) -> (Au, Au) {
        let min = columns.iter().map(|c| c.min).sum::<Au>();
        let mut max = columns.iter().map(|c| c.max).sum::<Au>();
        let percent: f64 = columns.iter().map(|c| c.percent).sum();
        if percent > 0.0 {
            // Wide enough for percentages to satisfy every column's content.
            for c in columns.iter().filter(|c| c.percent > 0.0) {
                max = max.max(c.max.ratio(100.0, c.percent));
            }
            let rest: Au = columns
                .iter()
                .filter(|c| c.percent == 0.0)
                .map(|c| c.max)
                .sum();
            if rest > Au::ZERO && percent < 100.0 {
                max = max.max(rest.ratio(100.0, 100.0 - percent));
            }
        }
        (min + gaps, max + gaps)
    }

    pub fn table_intrinsic(&mut self, id: BoxId) -> (Au, Au) {
        let g = self.table_grid(id);
        let (borders, outer) = self.table_borders(id, &g);
        let (spacing, _) = self.spacing(id);
        let columns = self.columns(&g, &borders, spacing);
        let gaps = Au(spacing.0.saturating_mul(g.columns as i32 + 1));
        let (mut min, mut max) = Self::grid_widths(&columns, gaps);
        // Callers add the specified border; a collapsed one differs.
        let correction = outer.h() - self.border(id).h();
        min += correction;
        max += correction;
        for &c in &g.captions {
            min = min.max(self.contribution(c).0);
        }
        (min.clamp0(), max.clamp0())
    }

    /// Distributes `width` over the columns (CSS Tables 3 section 3.9.3).
    fn column_widths(columns: &[Column], width: Au) -> Vec<Au> {
        let min: Vec<Au> = columns.iter().map(|c| c.min).collect();
        let with_percent: Vec<Au> = columns
            .iter()
            .map(|c| {
                if c.percent > 0.0 {
                    width.ratio(c.percent, 100.0).max(c.min)
                } else {
                    c.min
                }
            })
            .collect();
        let pick = |f: fn(&Column) -> bool| -> Vec<Au> {
            columns
                .iter()
                .zip(&with_percent)
                .map(|(c, p)| if c.percent == 0.0 && f(c) { c.max } else { *p })
                .collect()
        };
        let guesses = [min, with_percent.clone(), pick(|c| c.fixed), pick(|_| true)];
        let sums: Vec<Au> = guesses.iter().map(|g| g.iter().copied().sum()).collect();
        for i in 1..guesses.len() {
            if width < sums[i] {
                let (low, high) = (&guesses[i - 1], &guesses[i]);
                let mut out = low.clone();
                let weights: Vec<f64> = low
                    .iter()
                    .zip(high)
                    .map(|(a, b)| (*b - *a).to_px())
                    .collect();
                share(&mut out, (width - sums[i - 1]).clamp0(), &weights);
                return out;
            }
        }
        let mut out = guesses[3].clone();
        let extra = width - sums[3];
        let weigh = |f: &dyn Fn(&Column) -> f64| columns.iter().map(f).collect::<Vec<f64>>();
        let auto = weigh(&|c| {
            if c.fixed || c.percent > 0.0 {
                0.0
            } else {
                c.max.to_px()
            }
        });
        let empty = weigh(&|c| f64::from(u8::from(!c.fixed && c.percent == 0.0)));
        let fixed = weigh(&|c| if c.fixed { c.max.to_px() } else { 0.0 });
        let percent = weigh(&|c| c.percent);
        for w in [auto, empty, fixed, percent] {
            if w.iter().sum::<f64>() > 0.0 {
                share(&mut out, extra, &w);
                return out;
            }
        }
        share(&mut out, extra, &vec![0.0; columns.len()]);
        out
    }

    /// Column widths under `table-layout: fixed`: only the first row counts.
    fn fixed_widths(&self, g: &Grid, borders: &[CellBorder], width: Au, spacing: Au) -> Vec<Au> {
        let mut widths: Vec<Option<Au>> = g
            .cols
            .iter()
            .map(|c| c.and_then(|c| self.style(c).width.resolve(Some(width))))
            .collect();
        for (n, cell) in g.cells.iter().enumerate().filter(|(_, c)| c.row == 0) {
            let style = self.style(cell.id);
            let Some(w) = style.width.resolve(Some(width)) else {
                continue;
            };
            let edges = borders[n].widths.h() + self.padding(cell.id, width).h();
            let percent = style.width.has_percent();
            let w = if style.border_box || percent {
                w
            } else {
                w + edges
            };
            let gaps = Au(spacing.0.saturating_mul(cell.cols as i32 - 1));
            let each = Au((w - gaps).clamp0().0 / cell.cols as i32);
            for slot in &mut widths[cell.col..cell.col + cell.cols] {
                slot.get_or_insert(each);
            }
        }
        let used: Au = widths.iter().flatten().copied().sum();
        let open = widths.iter().filter(|w| w.is_none()).count();
        let mut out: Vec<Au> = widths.iter().map(|w| w.unwrap_or(Au::ZERO)).collect();
        let extra = (width - used).clamp0();
        let weights: Vec<f64> = widths
            .iter()
            .map(|w| match w {
                None => 1.0,
                Some(w) if open == 0 => w.to_px(),
                Some(_) => 0.0,
            })
            .collect();
        share(&mut out, extra, &weights);
        out
    }

    pub fn table(&mut self, id: BoxId, space: &Space) -> Frag {
        let style = self.style(id);
        let g = self.table_grid(id);
        let (cell_borders, border) = self.table_borders(id, &g);
        let collapse = style.text.collapse_borders;
        let padding = if collapse {
            Sides::ZERO
        } else {
            self.padding(id, space.cb_width)
        };
        let edges = border + padding;
        let (gap_x, gap_y) = self.spacing(id);
        let columns = self.columns(&g, &cell_borders, gap_x);
        let gaps = if g.columns == 0 {
            Au::ZERO
        } else {
            Au(gap_x.0.saturating_mul(g.columns as i32 + 1))
        };
        let (min, max) = Self::grid_widths(&columns, gaps);
        let (min, max) = (min + edges.h(), max + edges.h());
        let basis = Some(space.cb_width);
        let specified = space
            .width
            .or_else(|| self.width_of(id, &style.width, basis, space.avail, edges.h()));
        let fixed = style.table_fixed && specified.is_some();
        let mut width = match specified {
            Some(w) => w,
            // Tables shrink to fit even when a block would fill.
            None => max.min(space.avail),
        };
        if space.width.is_none() {
            width = self.limit_width(id, width, Some(space.cb_width), space.avail, edges.h());
        }
        if !fixed {
            width = width.max(min);
        }
        for &c in &g.captions {
            width = width.max(self.contribution(c).0);
        }
        let inner = (width - edges.h() - gaps).clamp0();
        let widths = if fixed {
            self.fixed_widths(&g, &cell_borders, inner, gap_x)
        } else {
            Self::column_widths(&columns, inner)
        };
        let mut x_at = Vec::with_capacity(g.columns);
        let mut x = gap_x;
        for w in &widths {
            x_at.push(x);
            x += *w + gap_x;
        }

        // Natural cell heights at their final widths.
        let mut frags: Vec<Frag> = Vec::with_capacity(g.cells.len());
        for (n, cell) in g.cells.iter().enumerate() {
            let w = span_sum(&widths[cell.col..cell.col + cell.cols], gap_x);
            frags.push(self.table_cell(cell.id, w, &cell_borders[n]));
        }
        let mut heights = vec![Au::ZERO; g.rows.len()];
        let mut ascents = vec![Au::ZERO; g.rows.len()];
        let mut descents = vec![Au::ZERO; g.rows.len()];
        let on_baseline = |e: &Self, id: BoxId| {
            !matches!(
                e.style(id).vertical_align,
                VerticalAlign::Top | VerticalAlign::Middle | VerticalAlign::Bottom
            )
        };
        for (r, row) in g.rows.iter().enumerate() {
            heights[r] = self.style(row.id).height.resolve(None).unwrap_or(Au::ZERO);
        }
        for (cell, frag) in g.cells.iter().zip(&frags) {
            if on_baseline(self, cell.id) && frag.baselines.is_some() {
                let up = baseline(frag);
                ascents[cell.row] = ascents[cell.row].max(up);
                if cell.rows == 1 {
                    descents[cell.row] = descents[cell.row].max(frag.h - up);
                }
            }
            if cell.rows == 1 {
                heights[cell.row] = heights[cell.row].max(frag.h);
            }
        }
        for r in 0..heights.len() {
            heights[r] = heights[r].max(ascents[r] + descents[r]);
        }
        let mut spanning: Vec<usize> = (0..g.cells.len())
            .filter(|&n| g.cells[n].rows > 1)
            .collect();
        spanning.sort_by_key(|&n| g.cells[n].rows);
        for n in spanning {
            let cell = &g.cells[n];
            let rows = &mut heights[cell.row..cell.row + cell.rows];
            let extra = frags[n].h - span_sum(rows, gap_y);
            if extra > Au::ZERO {
                let weights: Vec<f64> = rows.iter().map(|h| h.to_px()).collect();
                share(rows, extra, &weights);
            }
        }

        // Captions, then the grid, then bottom captions.
        let mut children = Vec::new();
        let mut oofs = Vec::new();
        let (mut above, mut below) = (Au::ZERO, Au::ZERO);
        let mut caption_frags = Vec::new();
        for &c in &g.captions {
            let margin = self.margin(c, width);
            let s = Space::fill(width, None, (width - margin.h()).clamp0());
            let frag = self.layout(c, &s);
            let total = frag.h + margin.v();
            let bottom = self.style(c).text.caption_bottom;
            let at = if bottom { &mut below } else { &mut above };
            caption_frags.push((bottom, margin.left, *at + margin.top, frag));
            *at += total;
        }

        let rows_gap = if g.rows.is_empty() {
            Au::ZERO
        } else {
            Au(gap_y.0.saturating_mul(g.rows.len() as i32 + 1))
        };
        let natural = heights.iter().copied().sum::<Au>() + rows_gap + edges.v();
        let wanted = space
            .height
            .map(|h| h - above - below)
            .or_else(|| self.border_height(style, &style.height, space.cb_height, edges.v()));
        let floor = self.height_limits(id, space.cb_height, edges.v()).0;
        let height = natural.max(wanted.unwrap_or(Au::ZERO)).max(floor);
        if height > natural && !heights.is_empty() {
            // Rows with a specified height keep it while others can grow.
            let auto: Vec<f64> = g
                .rows
                .iter()
                .zip(&heights)
                .map(|(row, h)| {
                    if self.style(row.id).height.is_auto() {
                        h.to_px()
                    } else {
                        0.0
                    }
                })
                .collect();
            share(&mut heights, height - natural, &auto);
        }
        let mut y_at = Vec::with_capacity(heights.len());
        let mut y = gap_y;
        for h in &heights {
            y_at.push(y);
            y += *h + gap_y;
        }

        // Nest cells in rows in groups, all relative to their parents.
        let grid_x = edges.left;
        let grid_y = above + edges.top;
        let row_width = (width - edges.h() - Au(gap_x.0.saturating_mul(2))).clamp0();
        let mut row_cells: Vec<Vec<Child>> = Vec::new();
        row_cells.resize_with(g.rows.len(), Vec::new);
        for (cell, mut frag) in g.cells.iter().zip(frags) {
            let h = span_sum(&heights[cell.row..cell.row + cell.rows], gap_y);
            let free = (h - frag.h).clamp0();
            let dy = match self.style(cell.id).vertical_align {
                VerticalAlign::Middle => free.half(),
                VerticalAlign::Bottom => free,
                VerticalAlign::Top => Au::ZERO,
                _ if frag.baselines.is_some() => ascents[cell.row] - baseline(&frag),
                _ => Au::ZERO,
            };
            frag.h = h;
            frag.shift_contents(dy);
            let mut cell_x = x_at[cell.col];
            if style.text.rtl {
                cell_x = width - edges.h() - cell_x - frag.w;
            }
            let (dx, dy) = self.relative_offset(cell.id, row_width, None);
            row_cells[cell.row].push(Child {
                x: cell_x - gap_x + dx,
                y: dy,
                frag: Rc::new(frag),
            });
        }
        let mut groups: Vec<Vec<Child>> = Vec::new();
        groups.resize_with(g.groups.len(), Vec::new);
        for (r, cells) in row_cells.into_iter().enumerate() {
            let row = &g.rows[r];
            let frag = self.table_part(row.id, row_width, heights[r], cells);
            groups[row.group].push(Child {
                x: Au::ZERO,
                y: y_at[r],
                frag: Rc::new(frag),
            });
        }
        let mut baselines = None;
        // Column boxes span all rows, beneath the cells.
        let rows_height = match (y_at.first(), y_at.last(), heights.last()) {
            (Some(a), Some(b), Some(h)) => *b + *h - *a,
            _ => Au::ZERO,
        };
        let mut next = 0;
        for &c in &self.node(id).children {
            let node = self.node(c);
            if !matches!(node.display, Display::Column | Display::ColumnGroup) {
                continue;
            }
            let from = next;
            let mut parts = Vec::new();
            let mut column = |id: BoxId, span: u32, base: usize| {
                let start = next;
                next = (next + span as usize).min(g.columns);
                let left = |i: usize| x_at.get(i).copied().unwrap_or(x);
                let w = span_sum(&widths[start..next], gap_x);
                let frag = Frag::new(id, w, rows_height, FragKind::Box);
                parts.push(Child {
                    x: left(start) - left(base),
                    y: Au::ZERO,
                    frag: Rc::new(frag),
                });
            };
            if node.children.is_empty() {
                column(c, node.col_span, from);
            }
            for &col in &node.children {
                column(col, self.node(col).col_span, from);
            }
            let frag = if node.children.is_empty() {
                parts.pop().map(|p| p.frag)
            } else {
                let w = span_sum(&widths[from..next], gap_x);
                let mut frag = Frag::new(c, w, rows_height, FragKind::Box);
                frag.children = parts;
                Some(Rc::new(frag))
            };
            if let Some(frag) = frag {
                children.push(Child {
                    x: grid_x + x_at.get(from).copied().unwrap_or(x),
                    y: grid_y + gap_y,
                    frag,
                });
            }
        }
        for (n, mut rows) in groups.into_iter().enumerate() {
            let Some(top) = rows.first().map(|r| r.y) else {
                continue;
            };
            let bottom = rows.last().map_or(top, |r| r.y + r.frag.h);
            for r in &mut rows {
                r.y -= top;
            }
            let frag = self.table_part(g.groups[n], row_width, bottom - top, rows);
            let child = Child {
                x: grid_x + gap_x,
                y: grid_y + top,
                frag: Rc::new(frag),
            };
            oofs.extend(child.frag.oofs.iter().map(|o| o.shifted(child.x, child.y)));
            children.push(child);
        }
        if let Some(&ascent) = ascents.first() {
            let b = grid_y
                + y_at[0]
                + if ascent > Au::ZERO {
                    ascent
                } else {
                    heights[0]
                };
            baselines = Some((b, b));
        }
        for (bottom, x, y, frag) in caption_frags {
            let y = if bottom { above + height + y } else { y };
            oofs.extend(frag.oofs.iter().map(|o| o.shifted(x, y)));
            children.push(Child { x, y, frag });
        }
        let body = Body {
            children,
            height: Au::ZERO,
            baselines,
            oofs,
        };
        let mut frag = self.finish(id, width, above + height + below, border, padding, body);
        frag.undecorated = (above, below);
        frag
    }

    /// Lays out one cell at border-box width `w` and its natural height.
    fn table_cell(&mut self, id: BoxId, w: Au, borders: &CellBorder) -> Frag {
        let style = self.style(id);
        let padding = self.padding(id, w);
        let edges = borders.widths + padding;
        let specified = self.border_height(style, &style.height, None, edges.v());
        let frame = Frame {
            id,
            x: edges.left,
            y: edges.top,
            width: (w - edges.h()).clamp0(),
            height: None,
            min_height: Au::ZERO,
            max_height: Au::MAX,
        };
        let body = self.flow_root(&frame);
        let h = (body.height + edges.v()).max(specified.unwrap_or(Au::ZERO));
        // `height` leaves room that vertical alignment distributes.
        let slack = h - body.height - edges.v();
        let mut frag = self.finish(id, w, h, borders.widths, padding, body);
        let dy = match style.vertical_align {
            VerticalAlign::Middle => slack.half(),
            VerticalAlign::Bottom => slack,
            _ => Au::ZERO,
        };
        frag.shift_contents(dy);
        frag.collapsed.clone_from(&borders.winners);
        frag
    }

    /// Fragment of a row or row group; neither has borders or padding.
    fn table_part(&mut self, id: BoxId, w: Au, h: Au, children: Vec<Child>) -> Frag {
        let oofs = children
            .iter()
            .flat_map(|c| c.frag.oofs.iter().map(|o| o.shifted(c.x, c.y)))
            .collect();
        let body = Body {
            children,
            height: h,
            baselines: None,
            oofs,
        };
        self.finish(id, w, h, Sides::ZERO, Sides::ZERO, body)
    }
}

#[cfg(test)]
mod tests {
    use super::{Column, Engine, Grid, MAX_COLUMNS};
    use crate::unit::Au;

    #[test]
    fn column_widths_interpolate_between_guesses_and_fill_exactly() {
        let col = |min, max, fixed, percent| Column {
            min: Au::px(min),
            max: Au::px(max),
            fixed,
            percent,
        };
        let columns = [
            col(10, 100, false, 0.0),
            col(20, 50, true, 0.0),
            col(10, 30, false, 25.0),
        ];
        for total in [40, 100, 160, 333, 1000] {
            let w = Engine::column_widths(&columns, Au::px(total));
            assert_eq!(w.iter().copied().sum::<Au>(), Au::px(total), "{total}");
            assert!(w.iter().zip(&columns).all(|(w, c)| *w >= c.min));
        }
        // Percentages and fixed widths are met; the rest goes to `auto`.
        let w = Engine::column_widths(&columns, Au::px(400));
        assert_eq!(w, [Au::px(250), Au::px(50), Au::px(100)]);
    }

    #[test]
    fn column_spans_never_exceed_the_column_limit() {
        let mut g = Grid::default();
        for id in 0..5 {
            g.add_columns(id, 700);
            assert!(g.cols.len() <= MAX_COLUMNS);
        }
        assert_eq!(g.cols.len(), MAX_COLUMNS);
        assert_eq!((g.cols[699], g.cols[700]), (Some(0), Some(1)));
    }
}
