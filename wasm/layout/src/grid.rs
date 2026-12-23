//! Grid layout (CSS Grid 1): templates, placement, and track sizing.

use std::collections::HashMap;
use std::rc::Rc;

use sho_gfx::calc::{Calc, Units};

use crate::engine::{Body, Child, Engine, Frag, Frame, Oof, Space};
use crate::flex::{baseline, distribute};
use crate::style::{Align, resolve};
use crate::tree::{BoxId, Kind};
use crate::unit::{Au, Sides};
use crate::value::{split_commas, split_ws};

/// Most tracks on one axis and largest accepted line number.
const MAX_TRACKS: usize = 1000;
/// Memory for the line names of one track list, counting repetitions.
const MAX_NAME_BYTES: usize = 1 << 18;

#[derive(Clone, Debug, PartialEq)]
enum Breadth {
    Length(Calc),
    Fr(f64),
    MinContent,
    MaxContent,
    Auto,
}

/// Track sizing function: `minmax(min, max)`, with an optional
/// `fit-content()` limit.
#[derive(Clone, Debug, PartialEq)]
pub struct TrackSize {
    min: Breadth,
    max: Breadth,
    limit: Option<Calc>,
}

const AUTO_TRACK: TrackSize = TrackSize {
    min: Breadth::Auto,
    max: Breadth::Auto,
    limit: None,
};

/// Track list with integer repetitions already expanded.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Template {
    /// Names of the line before each track, then the track.
    tracks: Vec<(Vec<String>, TrackSize)>,
    /// Names of the final line.
    tail: Vec<String>,
    /// Memory charged for line names, against [`MAX_NAME_BYTES`].
    name_bytes: usize,
    /// Range of `tracks` repeated to fill the container, and whether empty
    /// repetitions collapse (`auto-fit`).
    auto: Option<(usize, usize, bool)>,
}

fn breadth(s: &str) -> Option<Breadth> {
    Some(match s {
        "auto" => Breadth::Auto,
        "min-content" => Breadth::MinContent,
        "max-content" => Breadth::MaxContent,
        _ => match s.strip_suffix("fr").and_then(|n| n.parse::<f64>().ok()) {
            Some(n) if n.is_finite() && n >= 0.0 => Breadth::Fr(n),
            _ => Breadth::Length(Calc::parse(s, &Units::COMPUTED).filter(Calc::is_length)?),
        },
    })
}

fn track(s: &str) -> Option<TrackSize> {
    if let Some(args) = s.strip_prefix("minmax(").and_then(|s| s.strip_suffix(')')) {
        let [min, max] = split_commas(args)[..] else {
            return None;
        };
        // A flexible minimum is invalid and behaves as `auto`.
        let min = breadth(min).filter(|b| !matches!(b, Breadth::Fr(_)));
        return Some(TrackSize {
            min: min.unwrap_or(Breadth::Auto),
            max: breadth(max)?,
            limit: None,
        });
    }
    if let Some(arg) = s
        .strip_prefix("fit-content(")
        .and_then(|s| s.strip_suffix(')'))
    {
        return Some(TrackSize {
            limit: Calc::parse(arg, &Units::COMPUTED).filter(Calc::is_length),
            ..AUTO_TRACK
        });
    }
    let b = breadth(s)?;
    Some(TrackSize {
        min: match b {
            Breadth::Fr(_) => Breadth::Auto,
            _ => b.clone(),
        },
        max: b,
        limit: None,
    })
}

impl Template {
    pub fn parse(s: &str) -> Self {
        let mut out = Self::default();
        out.extend(s, true);
        out
    }

    fn extend(&mut self, s: &str, top: bool) {
        for token in split_brackets(s) {
            if self.full() {
                return;
            }
            if let Some(names) = token.strip_prefix('[') {
                for name in names.trim_end_matches(']').split_ascii_whitespace() {
                    self.name(name);
                }
            } else if let Some(args) = token
                .strip_prefix("repeat(")
                .and_then(|t| t.strip_suffix(')'))
                && top
            {
                let Some((count, list)) = args.split_once(',') else {
                    continue;
                };
                let mut unit = Self::default();
                unit.extend(list, false);
                // A repetition without a track size is invalid.
                if unit.tracks.is_empty() {
                    continue;
                }
                let from = self.tracks.len();
                let count = count.trim();
                if matches!(count, "auto-fill" | "auto-fit") {
                    self.append(&unit);
                    // The list may have filled up partway through.
                    let to = self.tracks.len();
                    self.auto = (from < to).then_some((from, to, count == "auto-fit"));
                    continue;
                }
                for _ in 0..count.parse().unwrap_or(0) {
                    if !self.append(&unit) {
                        return;
                    }
                }
            } else if let Some(t) = track(token) {
                self.tracks.push((std::mem::take(&mut self.tail), t));
            }
        }
    }

    fn full(&self) -> bool {
        self.tracks.len() >= MAX_TRACKS || self.name_bytes >= MAX_NAME_BYTES
    }

    /// Names the line after the last track.
    fn name(&mut self, name: &str) {
        self.name_bytes += name.len() + size_of::<String>();
        if self.name_bytes < MAX_NAME_BYTES {
            self.tail.push(name.to_owned());
        }
    }

    /// Adds the tracks of `unit`, or returns false once the list is full.
    fn append(&mut self, unit: &Self) -> bool {
        for (names, size) in &unit.tracks {
            if self.full() {
                return false;
            }
            names.iter().for_each(|n| self.name(n));
            self.tracks
                .push((std::mem::take(&mut self.tail), size.clone()));
        }
        unit.tail.iter().for_each(|n| self.name(n));
        true
    }

    pub fn is_empty(&self) -> bool {
        self.tracks.is_empty()
    }
}

/// Splits a track list on white space, keeping `[name lists]` together.
fn split_brackets(s: &str) -> Vec<&str> {
    let mut out = Vec::new();
    let mut rest = s;
    while let Some(open) = rest.find('[') {
        out.extend(split_ws(&rest[..open]));
        let Some(close) = rest[open..].find(']') else {
            return out;
        };
        // Brackets inside `repeat()` belong to its argument.
        let depth = rest[..open].matches('(').count() > rest[..open].matches(')').count();
        if depth {
            return split_ws_brackets(s);
        }
        out.push(&rest[open..=open + close]);
        rest = &rest[open + close + 1..];
    }
    out.extend(split_ws(rest));
    out
}

/// Slow path of [`split_brackets`] for names nested in functions.
fn split_ws_brackets(s: &str) -> Vec<&str> {
    let (mut out, mut depth, mut start) = (Vec::new(), 0i32, 0);
    for (i, c) in s.char_indices() {
        match c {
            '(' | '[' => depth += 1,
            ')' | ']' => depth -= 1,
            _ if c.is_ascii_whitespace() && depth <= 0 => {
                out.push(s[start..i].trim());
                start = i;
            }
            _ => {}
        }
    }
    out.push(s[start..].trim());
    out.retain(|p| !p.is_empty());
    out
}

/// One `grid-*-start` or `grid-*-end` value.
#[derive(Clone, Debug, Default, PartialEq)]
pub enum Placement {
    #[default]
    Auto,
    Line(i32, Option<String>),
    Span(u32, Option<String>),
    Area(String),
}

impl Placement {
    pub fn parse(s: &str) -> Self {
        let (mut span, mut number, mut name) = (false, None, None);
        for t in s.split_ascii_whitespace() {
            if t == "span" {
                span = true;
            } else if let Ok(n) = t.parse::<i32>() {
                number = Some(n.clamp(-(MAX_TRACKS as i32), MAX_TRACKS as i32));
            } else if t != "auto" {
                name = Some(t.to_owned());
            }
        }
        match (span, number, name) {
            (true, n, name) => Self::Span(n.unwrap_or(1).max(1) as u32, name),
            (false, Some(0), _) | (false, None, None) => Self::Auto,
            (false, Some(n), name) => Self::Line(n, name),
            (false, None, Some(name)) => Self::Area(name),
        }
    }
}

/// Resolved tracks and line names of one axis.
struct Axis {
    tracks: Vec<TrackSize>,
    names: HashMap<String, Vec<i32>>,
    /// Tracks created by `auto-fit` that collapse when empty.
    fit: std::ops::Range<usize>,
}

impl Axis {
    fn explicit(&self) -> i32 {
        self.tracks.len() as i32
    }

    /// Zero-based line for a numbered or named placement.
    fn line(&self, p: &Placement, end: bool) -> Option<i32> {
        let named = |name: &str, n: i32| -> i32 {
            let lines = self.names.get(name).map_or(&[][..], Vec::as_slice);
            let k = n.unsigned_abs() as usize;
            if n > 0 {
                lines
                    .get(k - 1)
                    .copied()
                    // Implicit lines all carry the missing name.
                    .unwrap_or(self.explicit() + (k - lines.len().min(k - 1)) as i32)
            } else {
                lines
                    .len()
                    .checked_sub(k)
                    .map_or(-((k - lines.len()) as i32), |i| lines[i])
            }
        };
        match p {
            Placement::Auto | Placement::Span(..) => None,
            Placement::Line(n, Some(name)) => Some(named(name, *n)),
            Placement::Line(n, None) if *n > 0 => Some(n - 1),
            Placement::Line(n, None) => Some(self.explicit() + 1 + n),
            Placement::Area(name) => {
                let edge = format!("{name}-{}", if end { "end" } else { "start" });
                let lines = self.names.get(&edge).or_else(|| self.names.get(name));
                Some(match lines {
                    Some(l) => l[0],
                    None => named(name, 1),
                })
            }
        }
    }

    /// Start line, if definite, and span of an item.
    fn resolve(&self, start: &Placement, end: &Placement) -> (Option<i32>, i32) {
        let span = |p: &Placement| match p {
            Placement::Span(n, _) => (*n as i32).min(MAX_TRACKS as i32),
            _ => 1,
        };
        match (self.line(start, false), self.line(end, true)) {
            (Some(a), Some(b)) if a == b => (Some(a), 1),
            (Some(a), Some(b)) => (Some(a.min(b)), (a - b).abs()),
            (Some(a), None) => (Some(a), span(end)),
            (None, Some(b)) => {
                let n = span(start);
                (Some(b - n), n)
            }
            (None, None) => (None, span(start).max(span(end))),
        }
    }
}

/// Item with its grid area in zero-based tracks: `[row, column]`.
struct Item {
    id: BoxId,
    start: [i32; 2],
    span: [i32; 2],
    margin: Sides,
}

#[derive(Clone, Debug)]
struct Track {
    size: TrackSize,
    base: Au,
    limit: Au,
    collapsed: bool,
}

/// Outer size contributions of one item to the tracks it spans.
struct Contribution {
    start: usize,
    span: usize,
    /// Automatic minimum, min-content, and max-content.
    auto_min: Au,
    min: Au,
    max: Au,
}

/// Occupied cells, indexed by the auto-placement major axis.
#[derive(Default)]
struct Occupancy {
    lanes: HashMap<i32, Vec<(i32, i32)>>,
}

impl Occupancy {
    fn add(&mut self, major: i32, major_span: i32, minor: i32, minor_span: i32) {
        for m in major..major + major_span {
            self.lanes
                .entry(m)
                .or_default()
                .push((minor, minor + minor_span));
        }
    }

    /// End of an item overlapping the area, or `None` when it is free.
    fn conflict(&self, major: i32, major_span: i32, minor: i32, minor_span: i32) -> Option<i32> {
        (major..major + major_span)
            .filter_map(|m| self.lanes.get(&m))
            .flatten()
            .filter(|(a, b)| *a < minor + minor_span && *b > minor)
            .map(|(_, b)| *b)
            .max()
    }
}

impl Engine<'_> {
    /// Expands the template of one axis for a container of size `avail`.
    fn grid_axis(&self, id: BoxId, row: bool, avail: Option<Au>, gap: Au) -> Axis {
        let rare = &self.style(id).rare;
        let template = if row { &rare.rows } else { &rare.columns };
        let mut list: Vec<&(Vec<String>, TrackSize)> = Vec::new();
        let mut fit = 0..0;
        match template.auto {
            None => list.extend(&template.tracks),
            Some((from, to, collapse)) => {
                let fixed = |t: &TrackSize| {
                    let get = |b: &Breadth| match b {
                        Breadth::Length(c) => resolve(c, avail),
                        _ => None,
                    };
                    get(&t.max).or_else(|| get(&t.min)).unwrap_or(Au::ZERO)
                };
                let sum = |r: &[(Vec<String>, TrackSize)]| {
                    r.iter().map(|(_, t)| fixed(t) + gap).sum::<Au>()
                };
                let unit = sum(&template.tracks[from..to]);
                let rest = sum(&template.tracks[..from]) + sum(&template.tracks[to..]);
                let room = avail.map_or(Au::ZERO, |a| a + gap - rest);
                let count = if unit > Au::ZERO {
                    (room.0 / unit.0).max(1) as usize
                } else {
                    1
                };
                let count = count.min(MAX_TRACKS / (to - from).max(1)).max(1);
                list.extend(&template.tracks[..from]);
                for _ in 0..count {
                    list.extend(&template.tracks[from..to]);
                }
                if collapse {
                    fit = from..list.len();
                }
                list.extend(&template.tracks[to..]);
            }
        }
        let mut names: HashMap<String, Vec<i32>> = HashMap::new();
        for (i, (lines, _)) in list.iter().enumerate() {
            for n in lines {
                names.entry(n.clone()).or_default().push(i as i32);
            }
        }
        for n in &template.tail {
            names.entry(n.clone()).or_default().push(list.len() as i32);
        }
        let mut tracks: Vec<TrackSize> = list.into_iter().map(|(_, t)| t.clone()).collect();
        // Named areas define lines and may extend the explicit grid.
        let areas = &rare.areas;
        for (r, line) in areas.iter().enumerate().take(MAX_TRACKS) {
            for (c, name) in line.iter().enumerate().take(MAX_TRACKS) {
                if name.starts_with('.') {
                    continue;
                }
                let at = if row { r } else { c } as i32;
                let start = names.entry(format!("{name}-start")).or_default();
                match start.first_mut() {
                    Some(v) => *v = (*v).min(at),
                    None => start.push(at),
                }
                let end = names.entry(format!("{name}-end")).or_default();
                match end.first_mut() {
                    Some(v) => *v = (*v).max(at + 1),
                    None => end.push(at + 1),
                }
            }
        }
        let count = if row {
            areas.len()
        } else {
            areas.iter().map(Vec::len).max().unwrap_or(0)
        };
        let auto = if row {
            &rare.auto_rows
        } else {
            &rare.auto_columns
        };
        while tracks.len() < count.min(MAX_TRACKS) {
            let i = tracks.len();
            tracks.push(auto_track(auto, i));
        }
        Axis { tracks, names, fit }
    }

    /// Places every item and returns the tracks of `[rows, columns]`.
    fn grid_place(
        &self,
        id: BoxId,
        axes: &[Axis; 2],
        children: &[BoxId],
        cb_width: Au,
    ) -> (Vec<Item>, [Vec<Track>; 2]) {
        let style = self.style(id);
        // Auto placement advances along `minor`, then to the next `major`.
        let (major, minor) = if style.rare.flow_column {
            (1, 0)
        } else {
            (0, 1)
        };
        let mut items = Vec::with_capacity(children.len());
        let mut wants = Vec::with_capacity(children.len());
        for &child in children {
            let [rs, re, cs, ce] = &self.style(child).rare.placement;
            let (r, c) = (axes[0].resolve(rs, re), axes[1].resolve(cs, ce));
            wants.push([r.0, c.0]);
            items.push(Item {
                id: child,
                start: [r.0.unwrap_or(0), c.0.unwrap_or(0)],
                span: [r.1.max(1), c.1.max(1)],
                margin: self.margin(child, cb_width),
            });
        }
        let mut low = [0i32; 2];
        let mut minor_end = axes[minor].explicit();
        for (item, want) in items.iter().zip(&wants) {
            for a in 0..2 {
                if want[a].is_some() {
                    low[a] = low[a].min(item.start[a]);
                }
            }
            minor_end = minor_end.max(item.start[minor] + item.span[minor]);
        }
        let mut taken = Occupancy::default();
        let put = |taken: &mut Occupancy, i: &Item| {
            taken.add(i.start[major], i.span[major], i.start[minor], i.span[minor]);
        };
        for (item, want) in items.iter().zip(&wants) {
            if want[0].is_some() && want[1].is_some() {
                put(&mut taken, item);
            }
        }
        // Items locked to a major track fill it from its start.
        for (item, want) in items.iter_mut().zip(&wants) {
            if want[major].is_some() && want[minor].is_none() {
                let mut at = low[minor];
                while let Some(end) =
                    taken.conflict(item.start[major], item.span[major], at, item.span[minor])
                {
                    at = end;
                }
                item.start[minor] = at;
                minor_end = minor_end.max(at + item.span[minor]);
                put(&mut taken, item);
            }
        }
        let (mut row, mut col) = (low[major], low[minor]);
        for (item, want) in items.iter_mut().zip(&wants) {
            if want[major].is_some() {
                continue;
            }
            if style.rare.flow_dense {
                (row, col) = (low[major], low[minor]);
            }
            let (span_major, span_minor) = (item.span[major], item.span[minor]);
            if let Some(at) = want[minor] {
                if at < col {
                    row += 1;
                }
                col = at;
                while taken.conflict(row, span_major, at, span_minor).is_some() {
                    row += 1;
                }
            } else {
                loop {
                    if col + span_minor > minor_end && col > low[minor] {
                        row += 1;
                        col = low[minor];
                    }
                    match taken.conflict(row, span_major, col, span_minor) {
                        Some(end) => col = end,
                        None => break,
                    }
                }
            }
            item.start[major] = row;
            item.start[minor] = col;
            put(&mut taken, item);
            col += span_minor;
        }

        let rare = &style.rare;
        let tracks = [0, 1].map(|a| {
            let end = items
                .iter()
                .map(|i| i.start[a] + i.span[a])
                .max()
                .unwrap_or(0)
                .max(axes[a].explicit())
                .min(low[a] + 4 * MAX_TRACKS as i32);
            let auto = if a == 0 {
                &rare.auto_rows
            } else {
                &rare.auto_columns
            };
            (low[a]..end)
                .map(|t| {
                    let size = match usize::try_from(t) {
                        Ok(i) if i < axes[a].tracks.len() => axes[a].tracks[i].clone(),
                        Ok(i) => auto_track(auto, i - axes[a].tracks.len()),
                        Err(_) => {
                            let n = auto.tracks.len().max(1);
                            auto_track(auto, (n - (t.unsigned_abs() as usize - 1) % n) - 1)
                        }
                    };
                    let collapsed = usize::try_from(t).is_ok_and(|i| axes[a].fit.contains(&i))
                        && !items
                            .iter()
                            .any(|i| i.start[a] <= t && t < i.start[a] + i.span[a]);
                    Track {
                        size,
                        base: Au::ZERO,
                        limit: Au::MAX,
                        collapsed,
                    }
                })
                .collect::<Vec<_>>()
        });
        for item in &mut items {
            for a in 0..2 {
                item.start[a] = (item.start[a] - low[a]).min(tracks[a].len() as i32 - 1);
                item.span[a] = item.span[a].min(tracks[a].len() as i32 - item.start[a]);
            }
        }
        (items, tracks)
    }

    fn grid_gaps(&self, id: BoxId, width: Option<Au>, height: Option<Au>) -> [Au; 2] {
        let g = &self.style(id).gap;
        [resolve(&g[1], height), resolve(&g[0], width)].map(|v| v.unwrap_or(Au::ZERO).clamp0())
    }

    /// Column contributions of each item.
    fn column_contributions(&mut self, items: &[Item]) -> Vec<Contribution> {
        items
            .iter()
            .map(|i| {
                let (min, max) = self.outer_intrinsic(i.id);
                let style = self.style(i.id);
                let edges = self.border(i.id).h() + self.padding(i.id, Au::ZERO).h();
                let m = i.margin.h();
                let auto_min = if style.scrolls() && style.min[0].is_auto() {
                    if style.width.is_auto() { edges } else { min }
                } else {
                    min
                };
                Contribution {
                    start: i.start[1] as usize,
                    span: i.span[1] as usize,
                    auto_min: (auto_min + m).clamp0(),
                    min: (min + m).clamp0(),
                    max: (max + m).clamp0(),
                }
            })
            .collect()
    }

    pub fn grid(&mut self, f: &Frame) -> Body {
        let style = self.style(f.id);
        let gaps = self.grid_gaps(f.id, Some(f.width), f.height);
        let row_room = f
            .height
            .or((f.max_height < Au::MAX).then_some(f.max_height));
        let axes = [
            self.grid_axis(f.id, true, row_room, gaps[0]),
            self.grid_axis(f.id, false, Some(f.width), gaps[1]),
        ];
        let (children, oof_ids) = self.ordered_children(f.id);
        let (items, [mut rows, mut columns]) = self.grid_place(f.id, &axes, &children, f.width);

        let contributions = self.column_contributions(&items);
        let stretch = |a: Align| matches!(a, Align::Normal | Align::Stretch);
        size_tracks(
            &mut columns,
            &contributions,
            Some(f.width),
            f.width,
            gaps[1],
            stretch(style.justify_content),
        );
        let (x_at, _) = place_tracks(&columns, f.width, gaps[1], style.justify_content);
        let column_width = |i: &Item| {
            let (a, b) = (i.start[1] as usize, (i.start[1] + i.span[1]) as usize);
            x_at[b - 1].1 - x_at[a].0
        };

        // Row sizes depend on item heights at their final column widths.
        let mut frags: Vec<Rc<Frag>> = Vec::with_capacity(items.len());
        let mut contributions = Vec::with_capacity(items.len());
        for item in &items {
            let frag = self.grid_item(item, column_width(item), None);
            let h = (frag.h + item.margin.v()).clamp0();
            contributions.push(Contribution {
                start: item.start[0] as usize,
                span: item.span[0] as usize,
                auto_min: h,
                min: h,
                max: h,
            });
            frags.push(frag);
        }
        size_tracks(
            &mut rows,
            &contributions,
            f.height,
            f.min_height,
            gaps[0],
            stretch(style.align_content),
        );
        let total = track_sum(&rows, gaps[0]);
        let height = f
            .height
            .unwrap_or_else(|| total.min(f.max_height).max(f.min_height));
        let (y_at, _) = place_tracks(&rows, height, gaps[0], style.align_content);

        // Baseline-aligned items share a baseline with their row.
        let align_of =
            |e: &Self, id: BoxId| Self::self_align(e.style(id).align_self, style.align_items);
        let mut ascents: HashMap<i32, Au> = HashMap::new();
        for (item, frag) in items.iter().zip(&frags) {
            if align_of(self, item.id) == Align::Baseline {
                let up = item.margin.top + baseline(frag);
                let e = ascents.entry(item.start[0]).or_default();
                *e = (*e).max(up);
            }
        }

        let mut body = Body {
            height,
            ..Body::default()
        };
        for (item, natural) in items.iter().zip(frags) {
            let width = column_width(item);
            let (a, b) = (
                item.start[0] as usize,
                (item.start[0] + item.span[0]) as usize,
            );
            let (top, bottom) = (y_at[a].0, y_at[b - 1].1);
            let area_h = bottom - top;
            let align = align_of(self, item.id);
            let item_style = self.style(item.id);
            let [auto_top, auto_right, auto_bottom, auto_left] =
                item_style.margin.each_ref().map(Option::is_none);
            let stretches = align == Align::Stretch
                && item_style.height.is_auto()
                && item_style.aspect.is_none()
                && !matches!(self.node(item.id).kind, Kind::Replaced(_))
                && !(auto_top || auto_bottom);
            let frag = if stretches || item_style.height.has_percent() {
                self.grid_item(item, width, Some((area_h, stretches)))
            } else {
                natural
            };
            let place = |align: Align, room: Au, before: bool, after: bool| match (before, after) {
                (true, true) => room.clamp0().half(),
                (true, false) => room.clamp0(),
                (false, true) => Au::ZERO,
                _ => match align {
                    Align::Center => room.half(),
                    Align::End | Align::FlexEnd => room,
                    _ => Au::ZERO,
                },
            };
            let justify = Self::self_align(item_style.justify_self, style.justify_items);
            let free_x = width - frag.w - item.margin.h();
            let dx = place(justify, free_x, auto_left, auto_right);
            let dy = match (align, ascents.get(&item.start[0])) {
                (Align::Baseline, Some(up)) => *up - item.margin.top - baseline(&frag),
                _ => place(
                    align,
                    area_h - frag.h - item.margin.v(),
                    auto_top,
                    auto_bottom,
                ),
            };
            let (rx, ry) = self.relative_offset(item.id, width, Some(area_h));
            let left = if style.text.rtl {
                f.width - x_at[item.start[1] as usize].0 - width
            } else {
                x_at[item.start[1] as usize].0
            };
            let child = Child {
                x: f.x + left + item.margin.left + dx + rx,
                y: f.y + top + item.margin.top + dy + ry,
                frag,
            };
            body.oofs
                .extend(child.frag.oofs.iter().map(|o| o.shifted(child.x, child.y)));
            if item.start[0] == 0 && body.baselines.is_none() {
                let b = child.y + baseline(&child.frag);
                body.baselines = Some((b, b));
            }
            body.children.push(child);
        }
        for id in oof_ids {
            let s = self.style(id);
            let align = [
                Self::self_align(s.justify_self, style.justify_items),
                Self::self_align(s.align_self, style.align_items),
            ];
            body.oofs.push(Oof {
                id,
                x: f.x,
                y: f.y,
                w: f.width,
                h: height,
                align,
            });
        }
        body
    }

    /// Lays out an item in a column area of `width`; `row` gives the area
    /// height once known and whether the item stretches to it.
    fn grid_item(&mut self, item: &Item, width: Au, row: Option<(Au, bool)>) -> Rc<Frag> {
        let id = item.id;
        let style = self.style(id);
        let container = self.style(self.node(id).parent);
        let justify = Self::self_align(style.justify_self, container.justify_items);
        let autos = style.margin[1].is_none() || style.margin[3].is_none();
        let mut space = Space::fill(width, row.map(|r| r.0), (width - item.margin.h()).clamp0());
        space.fit = justify != Align::Stretch || autos;
        if let Some((area, true)) = row {
            let edges = self.border(id).v() + self.padding(id, width).v();
            let (min, max) = self.height_limits(id, Some(area), edges);
            space.height = Some((area - item.margin.v()).min(max).max(min));
        }
        self.layout(id, &space)
    }

    pub fn grid_intrinsic(&mut self, id: BoxId) -> (Au, Au) {
        let gaps = self.grid_gaps(id, None, None);
        let axes = [
            self.grid_axis(id, true, None, gaps[0]),
            self.grid_axis(id, false, None, gaps[1]),
        ];
        let (children, _) = self.ordered_children(id);
        let (items, [_, columns]) = self.grid_place(id, &axes, &children, Au::ZERO);
        let mut contributions = self.column_contributions(&items);
        let mut widest = columns.clone();
        size_tracks(&mut widest, &contributions, None, Au::ZERO, gaps[1], false);
        for c in &mut contributions {
            c.max = c.min;
        }
        let mut narrowest = columns;
        size_tracks(
            &mut narrowest,
            &contributions,
            None,
            Au::ZERO,
            gaps[1],
            false,
        );
        (track_sum(&narrowest, gaps[1]), track_sum(&widest, gaps[1]))
    }
}

/// Implicit track `i`, cycling through `grid-auto-rows` or `-columns`.
fn auto_track(auto: &Template, i: usize) -> TrackSize {
    if auto.is_empty() {
        return AUTO_TRACK;
    }
    auto.tracks[i % auto.tracks.len()].1.clone()
}

/// Total track size including gaps between tracks that did not collapse.
fn track_sum(tracks: &[Track], gap: Au) -> Au {
    let live = tracks.iter().filter(|t| !t.collapsed).count();
    tracks.iter().map(|t| t.base).sum::<Au>()
        + Au(gap.0.saturating_mul(live.saturating_sub(1) as i32))
}

/// Start and end of each track after content alignment, and the used size.
fn place_tracks(tracks: &[Track], size: Au, gap: Au, align: Align) -> (Vec<(Au, Au)>, Au) {
    let live = tracks.iter().filter(|t| !t.collapsed).count();
    let free = size - track_sum(tracks, gap);
    let (mut at, between) = distribute(align, free, live, false);
    let mut out = Vec::with_capacity(tracks.len());
    for t in tracks {
        out.push((at, at + t.base));
        if !t.collapsed {
            at += t.base + gap + between;
        }
    }
    (out, at)
}

/// Runs the track sizing algorithm (section 11). `avail` is the definite
/// container size and `floor` the size flexible tracks fill at least.
fn size_tracks(
    tracks: &mut [Track],
    items: &[Contribution],
    avail: Option<Au>,
    floor: Au,
    gap: Au,
    stretch: bool,
) {
    let is_fr = |t: &Track| matches!(t.size.max, Breadth::Fr(_));
    for t in tracks.iter_mut() {
        if t.collapsed {
            (t.base, t.limit) = (Au::ZERO, Au::ZERO);
            continue;
        }
        t.base = match &t.size.min {
            Breadth::Length(c) => resolve(c, avail).unwrap_or(Au::ZERO).clamp0(),
            _ => Au::ZERO,
        };
        t.limit = match &t.size.max {
            Breadth::Length(c) => resolve(c, avail).unwrap_or(Au::MAX),
            _ => Au::MAX,
        }
        .max(t.base);
    }

    // Intrinsic contributions, narrowest spans first.
    let mut order: Vec<&Contribution> = items.iter().filter(|c| c.span > 0).collect();
    order.sort_by_key(|c| c.span);
    let mut group = 0;
    while group < order.len() {
        let span = order[group].span;
        let end = group + order[group..].iter().take_while(|c| c.span == span).count();
        // Within one span size, increases do not depend on item order.
        let mut grown: Vec<Au> = tracks.iter().map(|t| t.base).collect();
        let mut limits: Vec<Option<Au>> = vec![None; tracks.len()];
        for c in &order[group..end] {
            let range = c.start..(c.start + c.span).min(tracks.len());
            let spanned = &tracks[range.clone()];
            let gaps = Au(gap.0.saturating_mul(spanned.len().saturating_sub(1) as i32));
            let flexible = spanned.iter().any(is_fr);
            if flexible && span > 1 {
                // Flexible tracks absorb spanning items on their own later.
                let min = c.auto_min - gaps - spanned.iter().map(|t| t.base).sum::<Au>();
                let targets: Vec<usize> = range
                    .filter(|&i| {
                        is_fr(&tracks[i]) && !matches!(tracks[i].size.min, Breadth::Length(_))
                    })
                    .collect();
                spread(&mut grown, tracks, &targets, min);
                continue;
            }
            // Minimums.
            let want = |b: &Breadth| match b {
                Breadth::Auto => Some(c.auto_min),
                Breadth::MinContent => Some(c.min),
                Breadth::MaxContent => Some(c.max),
                _ => None,
            };
            let targets: Vec<usize> = range
                .clone()
                .filter(|&i| want(&tracks[i].size.min).is_some())
                .collect();
            let need = targets
                .iter()
                .filter_map(|&i| want(&tracks[i].size.min))
                .max()
                .unwrap_or(Au::ZERO);
            let used = spanned.iter().map(|t| t.base).sum::<Au>() + gaps;
            spread(&mut grown, tracks, &targets, need - used);
            // Growth limits.
            let targets: Vec<usize> = range
                .clone()
                .filter(|&i| {
                    matches!(
                        tracks[i].size.max,
                        Breadth::Auto | Breadth::MinContent | Breadth::MaxContent
                    )
                })
                .collect();
            if targets.is_empty() {
                continue;
            }
            // Limits still unset take all of the growth before others share it.
            let known = |t: &Track| if t.limit == Au::MAX { t.base } else { t.limit };
            let held = spanned.iter().map(known).sum::<Au>() + gaps;
            let unset: Vec<usize> = targets
                .iter()
                .copied()
                .filter(|&i| tracks[i].limit == Au::MAX)
                .collect();
            let targets = if unset.is_empty() { targets } else { unset };
            for &i in &targets {
                let t = &tracks[i];
                let mut size = if t.size.max == Breadth::MinContent {
                    c.min
                } else {
                    c.max
                };
                if let Some(limit) = t.size.limit.as_ref().and_then(|l| resolve(l, avail)) {
                    size = size.min(limit.max(c.min));
                }
                let share = Au((size - held).clamp0().0 / targets.len() as i32);
                limits[i] = Some(limits[i].unwrap_or(Au::ZERO).max(known(t) + share));
            }
        }
        for (i, t) in tracks.iter_mut().enumerate() {
            t.base = grown[i];
            if let Some(l) = limits[i] {
                t.limit = if t.limit == Au::MAX {
                    l
                } else {
                    t.limit.max(l)
                };
            }
            t.limit = t.limit.max(t.base);
        }
        group = end;
    }
    for t in tracks.iter_mut() {
        if t.limit == Au::MAX && !is_fr(t) {
            t.limit = t.base;
        }
    }

    // Maximize up to the growth limits.
    match avail {
        Some(avail) => {
            let mut free = avail - track_sum(tracks, gap);
            loop {
                let open: Vec<usize> = (0..tracks.len())
                    .filter(|&i| !is_fr(&tracks[i]) && tracks[i].base < tracks[i].limit)
                    .collect();
                if free <= Au::ZERO || open.is_empty() {
                    break;
                }
                let share = Au((free.0 / open.len() as i32).max(1));
                for i in open {
                    let t = &mut tracks[i];
                    let add = share.min(t.limit - t.base).min(free.clamp0());
                    t.base += add;
                    free -= add;
                }
            }
        }
        None => {
            for t in tracks.iter_mut().filter(|t| !is_fr(t)) {
                t.base = t.limit;
            }
        }
    }

    // Expand flexible tracks.
    let factor = |t: &Track| match t.size.max {
        Breadth::Fr(n) if !t.collapsed => n,
        _ => 0.0,
    };
    if tracks.iter().any(|t| factor(t) > 0.0) {
        let live = tracks.iter().filter(|t| !t.collapsed).count();
        let gaps = Au(gap.0.saturating_mul(live.saturating_sub(1) as i32));
        let fill = |tracks: &[Track], space: Au| {
            let mut inflexible = vec![false; tracks.len()];
            loop {
                let fixed: Au = tracks
                    .iter()
                    .zip(&inflexible)
                    .filter(|(t, f)| factor(t) == 0.0 || **f)
                    .map(|(t, _)| t.base)
                    .sum();
                let sum: f64 = tracks
                    .iter()
                    .zip(&inflexible)
                    .filter(|(_, f)| !**f)
                    .map(|(t, _)| factor(t))
                    .sum();
                if sum <= 0.0 {
                    return 0.0;
                }
                let fr = (space - gaps - fixed).clamp0().to_px() / sum.max(1.0);
                let mut again = false;
                for (t, f) in tracks.iter().zip(&mut inflexible) {
                    if !*f && factor(t) > 0.0 && t.base.to_px() > fr * factor(t) {
                        *f = true;
                        again = true;
                    }
                }
                if !again {
                    return fr;
                }
            }
        };
        let fr = match avail {
            Some(a) => fill(tracks, a),
            None => {
                // Largest fraction any flexible content asks for.
                let mut fr = tracks
                    .iter()
                    .filter(|t| factor(t) > 0.0)
                    .map(|t| t.base.to_px() / factor(t).max(1.0))
                    .fold(0.0, f64::max);
                for c in items {
                    let range = c.start..(c.start + c.span).min(tracks.len());
                    if tracks[range.clone()].iter().any(|t| factor(t) > 0.0) {
                        fr = fr.max(fill(&tracks[range], c.max));
                    }
                }
                fr.max(fill(tracks, floor))
            }
        };
        // Cumulative rounding keeps the tracks filling the container exactly.
        let (mut exact, mut given) = (0.0, Au::ZERO);
        for t in tracks.iter_mut() {
            let size = fr * factor(t);
            if factor(t) > 0.0 && size >= t.base.to_px() {
                exact += size;
                let part = Au::from_px(exact) - given;
                given += part;
                t.base = part.max(t.base);
            }
        }
    }

    // Stretch `auto` tracks over what is left.
    let size = avail.unwrap_or(floor);
    let free = size - track_sum(tracks, gap);
    if stretch && free > Au::ZERO {
        let auto: Vec<usize> = (0..tracks.len())
            .filter(|&i| {
                let t = &tracks[i];
                t.size.max == Breadth::Auto && t.size.limit.is_none() && !t.collapsed
            })
            .collect();
        let mut given = Au::ZERO;
        for (n, &i) in auto.iter().enumerate() {
            let upto = free.ratio((n + 1) as f64, auto.len() as f64);
            tracks[i].base += upto - given;
            given = upto;
        }
    }
}

/// Raises the planned sizes of `targets` to absorb `extra`, filling tracks up
/// to their growth limits before exceeding them.
fn spread(grown: &mut [Au], tracks: &[Track], targets: &[usize], extra: Au) {
    if extra <= Au::ZERO || targets.is_empty() {
        return;
    }
    let mut add: Vec<Au> = vec![Au::ZERO; targets.len()];
    let mut left = extra;
    loop {
        let open: Vec<usize> = (0..targets.len())
            .filter(|&n| {
                let t = &tracks[targets[n]];
                t.base + add[n] < t.limit
            })
            .collect();
        if open.is_empty() || left <= Au::ZERO {
            break;
        }
        let share = Au((left.0 / open.len() as i32).max(1));
        for n in open {
            let t = &tracks[targets[n]];
            let part = share.min(t.limit - t.base - add[n]).min(left.clamp0());
            add[n] += part;
            left -= part;
        }
    }
    if left > Au::ZERO {
        let share = Au(left.0 / targets.len() as i32);
        let mut rest = left - Au(share.0 * targets.len() as i32);
        for a in &mut add {
            *a += share + Au(rest.0.min(1));
            rest = (rest - Au(1)).clamp0();
        }
    }
    for (n, &i) in targets.iter().enumerate() {
        grown[i] = grown[i].max(tracks[i].base + add[n]);
    }
}

#[cfg(test)]
mod tests {
    use super::{Breadth, Placement, Template};

    #[test]
    fn templates_expand_repeats_and_keep_line_names() {
        let t = Template::parse("[a] 10px [b c] repeat(2, [r] minmax(20px, 1fr) auto) [end]");
        assert_eq!(t.tracks.len(), 5);
        assert_eq!(t.tracks[1].0, ["b", "c", "r"]);
        assert_eq!(t.tracks[1].1.max, Breadth::Fr(1.0));
        assert_eq!(t.tail, ["end"]);
        let t = Template::parse("50px repeat(auto-fit, minmax(100px, 1fr))");
        assert_eq!(t.auto, Some((1, 2, true)));
        assert_eq!(
            Template::parse("repeat(999999999, 1px 1px)").tracks.len(),
            1000
        );
    }

    #[test]
    fn placements_parse_lines_spans_and_areas() {
        for (s, want) in [
            ("auto", Placement::Auto),
            ("-1", Placement::Line(-1, None)),
            ("0", Placement::Auto),
            ("span 3", Placement::Span(3, None)),
            ("2 main", Placement::Line(2, Some("main".to_owned()))),
            ("header", Placement::Area("header".to_owned())),
        ] {
            assert_eq!(Placement::parse(s), want, "{s}");
        }
    }

    #[test]
    fn repetitions_cannot_multiply_line_names() {
        let names = "[abcdefgh] ".repeat(2000);
        // A repetition without a track size is invalid.
        let t = Template::parse(&format!("repeat(1000, {names})"));
        assert!(t.is_empty() && t.tail.is_empty());
        let t = Template::parse(&format!("repeat(1000, {names} 1px)"));
        let count: usize = t.tracks.iter().map(|(n, _)| n.len()).sum();
        assert!((2000..20_000).contains(&count), "{count}");
    }

    #[test]
    fn auto_repetition_cut_short_covers_only_real_tracks() {
        // The outer names leave room for some of the repeated tracks only.
        let name = format!("[{}] 1px ", "n".repeat(60_000));
        let list = format!("{} repeat(auto-fill, {})", name.repeat(3), name.repeat(8));
        let t = Template::parse(&list);
        let (from, to, _) = t.auto.unwrap();
        assert_eq!((from, to), (3, t.tracks.len()));
        assert!(to > from);
    }
}
