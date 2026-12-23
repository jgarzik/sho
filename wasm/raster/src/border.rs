//! CSS border geometry: rings, mitred joins, dashes, and dots.

use sho_gfx::color::Color;
use sho_gfx::display::{LineStyle, Radii};
use sho_gfx::geom::{Affine, Rect};

use crate::paint::{Paint, solid};
use crate::path::{Path, Scan, fit_radii, inner_radii};
use crate::pixel::{IRect, premultiply};

/// Dash counts beyond this are visually solid.
const MAX_DASHES: f32 = 65_536.0;
/// Chords per half corner arc when stroking along a curve.
const ARC_STEPS: u32 = 16;

/// Resolved border command.
pub struct Border {
    pub rect: Rect,
    pub radii: Radii,
    pub widths: [f32; 4],
    pub colors: [Color; 4],
    pub styles: [LineStyle; 4],
}

/// Ring fragment painted by one pass on each side: the covered fraction of the
/// border width, measured from the outer edge, and its color.
type Pass = [(f32, f32, Color); 4];

/// Paint that selects a side's color by its mitred region.
pub struct Sides {
    scans: [Scan; 4],
    colors: [u32; 4],
    x0: i32,
    row: [Vec<u8>; 4],
}

impl Sides {
    /// Writes premultiplied colors for row `y`. Rows must be visited in order.
    pub fn row(&mut self, x: i32, y: i32, out: &mut [u32]) {
        for (scan, row) in self.scans.iter_mut().zip(&mut self.row) {
            row.fill(0);
            scan.row(y, row);
        }
        let base = (x - self.x0) as usize;
        for (i, px) in out.iter_mut().enumerate() {
            let w: [u32; 4] = std::array::from_fn(|s| u32::from(self.row[s][base + i]));
            let total: u32 = w.iter().sum();
            *px = match w.iter().position(|v| *v == total) {
                Some(side) => self.colors[side],
                None => {
                    let mut c = [total / 2; 4];
                    for (color, w) in self.colors.iter().zip(w) {
                        for (acc, v) in c.iter_mut().zip(color.to_le_bytes()) {
                            *acc += u32::from(v) * w;
                        }
                    }
                    u32::from_le_bytes(c.map(|v| (v / total) as u8))
                }
            };
        }
    }
}

/// Partitions a border box into the regions owned by each side. Every side
/// moves inward in proportion to its width until opposite sides meet.
fn side_regions(r: &Rect, [t, rt, b, l]: [f32; 4]) -> [[(f32, f32); 4]; 4] {
    let meet = |len: f32, sum: f32| if sum > 0.0 { len / sum } else { f32::MAX };
    let k = meet(r.w, l + rt).min(meet(r.h, t + b));
    let (x0, y0, x1, y1) = (r.x, r.y, r.right(), r.bottom());
    let (tl, tr) = ((x0 + l * k, y0 + t * k), (x1 - rt * k, y0 + t * k));
    let (bl, br) = ((x0 + l * k, y1 - b * k), (x1 - rt * k, y1 - b * k));
    [
        [(x0, y0), (x1, y0), tr, tl],
        [(x1, y0), (x1, y1), br, tr],
        [(x1, y1), (x0, y1), bl, br],
        [(x0, y1), (x0, y0), tl, bl],
    ]
}

/// How far 3D border styles move a color's brightest channel.
const SHADE_STEP: f32 = 0.33;
/// Darkening must reach at least this contrast ratio to be worthwhile.
const MIN_SHADE_CONTRAST: f32 = 1.3;

/// Moves the brightest channel by `step`, scaling the others to match.
fn shift(c: Color, step: f32) -> Color {
    let [r, g, b, a] = c.channels();
    let max = f32::from(r.max(g).max(b)) / 255.0;
    let to = (max + step).clamp(0.0, 1.0);
    if max == 0.0 {
        let v = (to * 255.0).round() as u8;
        return Color::rgba(v, v, v, a);
    }
    let f = |v: u8| (f32::from(v) * to / max).round() as u8;
    Color::rgba(f(r), f(g), f(b), a)
}

/// WCAG relative luminance.
fn luminance(c: Color) -> f32 {
    let [r, g, b, _] = c.channels().map(|v| {
        let v = f32::from(v) / 255.0;
        if v <= 0.04045 {
            v / 12.92
        } else {
            ((v + 0.055) / 1.055).powf(2.4)
        }
    });
    0.2126 * r + 0.7152 * g + 0.0722 * b
}

/// Shaded and lit variants of a 3D border color, as Chromium derives them.
/// Colors too dark to shade visibly are lightened on both sides instead.
fn shades(c: Color) -> (Color, Color) {
    let (dark, light) = (shift(c, -SHADE_STEP), shift(c, SHADE_STEP));
    if (luminance(c) + 0.05) / (luminance(dark) + 0.05) < MIN_SHADE_CONTRAST {
        (light, shift(light, SHADE_STEP))
    } else {
        (dark, light)
    }
}

impl Border {
    fn passes(&self) -> [Pass; 2] {
        let none = (1.0, 1.0, Color::TRANSPARENT);
        let mut out = [[none; 4]; 2];
        for side in 0..4 {
            let (c, w) = (self.colors[side], self.widths[side]);
            // Light falls from the top left.
            let (dark, light) = shades(c);
            let top_left = side == 0 || side == 3;
            let lit = |sunken: bool| if sunken == top_left { dark } else { light };
            // Odd widths give the extra pixel to the half nearer the light.
            let half = if top_left {
                ((w * 0.5).ceil() / w).min(1.0)
            } else {
                (w * 0.5).floor() / w
            };
            let (first, second) = match self.styles[side] {
                LineStyle::Solid => ((0.0, 1.0, c), none),
                LineStyle::Double if w < 3.0 => ((0.0, 1.0, c), none),
                LineStyle::Double => {
                    let line = (w / 3.0).round() / w;
                    ((0.0, line, c), (1.0 - line, 1.0, c))
                }
                LineStyle::Inset => ((0.0, 1.0, lit(true)), none),
                LineStyle::Outset => ((0.0, 1.0, lit(false)), none),
                LineStyle::Groove => ((0.0, half, lit(true)), (half, 1.0, lit(false))),
                LineStyle::Ridge => ((0.0, half, lit(false)), (half, 1.0, lit(true))),
                LineStyle::None | LineStyle::Dashed | LineStyle::Dotted => (none, none),
            };
            if w > 0.0 {
                out[0][side] = first;
                out[1][side] = second;
            }
        }
        out
    }

    /// Calls `draw` with each path to fill and a constructor for its paint over
    /// the device area that will actually be painted.
    pub fn paint<E>(
        &self,
        m: &Affine,
        mut draw: impl FnMut(&Path, &dyn Fn(&IRect) -> Paint) -> Result<(), E>,
    ) -> Result<(), E> {
        let radii = fit_radii(&self.rect, &self.radii);
        for pass in self.passes() {
            let visible = |s: &usize| pass[*s].2.alpha() != 0 && pass[*s].0 < pass[*s].1;
            let Some(lead) = (0..4).find(visible) else {
                continue;
            };
            let from: [f32; 4] = std::array::from_fn(|s| self.widths[s] * pass[s].0);
            let to: [f32; 4] = std::array::from_fn(|s| self.widths[s] * pass[s].1);
            let mut ring = Path::new(*m);
            ring.round_rect(&self.rect.inset(from), &inner_radii(&radii, from), false);
            let hole = self.rect.inset(to);
            if !hole.is_empty() {
                ring.round_rect(&hole, &inner_radii(&radii, to), true);
            }
            let color = pass[lead].2;
            if (0..4).all(|s| self.widths[s] == 0.0 || (visible(&s) && pass[s].2 == color)) {
                draw(&ring, &|_| solid(color))?;
                continue;
            }
            let regions = side_regions(&self.rect, self.widths).map(|quad| {
                let mut p = Path::new(*m);
                p.polygon(&quad);
                p
            });
            let colors: [u32; 4] = std::array::from_fn(|s| premultiply(pass[s].2));
            draw(&ring, &|area| {
                Paint::Sides(Box::new(Sides {
                    scans: std::array::from_fn(|s| regions[s].scan(area)),
                    colors,
                    x0: area.x0,
                    row: std::array::from_fn(|_| vec![0; area.width()]),
                }))
            })?;
        }

        // Stroked sides sharing a color form one path, so translucent corners
        // are not painted twice.
        let stroked = |s: usize| {
            matches!(self.styles[s], LineStyle::Dashed | LineStyle::Dotted)
                && self.widths[s] > 0.0
                && self.colors[s].alpha() != 0
        };
        for lead in 0..4 {
            let color = self.colors[lead];
            if !stroked(lead) || (0..lead).any(|s| stroked(s) && self.colors[s] == color) {
                continue;
            }
            let mut path = Path::new(*m);
            if radii.iter().any(|r| *r > 0.0)
                && self.widths == [self.widths[0]; 4]
                && self.colors == [color; 4]
                && self.styles == [self.styles[0]; 4]
            {
                // A uniform rounded border is dashed as one continuous loop
                // starting after the top left corner.
                let mut loop_: Vec<_> = (0..4)
                    .flat_map(|s| {
                        let line = self.center_line(s, &radii);
                        let skip = if s == 0 && radii[0] > 0.0 {
                            ARC_STEPS as usize
                        } else {
                            0
                        };
                        line.into_iter().skip(skip)
                    })
                    .collect();
                if radii[0] > 0.0 {
                    let first = self.center_line(0, &radii);
                    loop_.extend(&first[..=ARC_STEPS as usize]);
                }
                self.dash(&mut path, 0, &Polyline::new(loop_), true, m);
                draw(&path, &|_| solid(color))?;
                return Ok(());
            }
            for s in (lead..4).filter(|s| stroked(*s) && self.colors[*s] == color) {
                let line = Polyline::new(self.center_line(s, &radii));
                self.dash(&mut path, s, &line, false, m);
            }
            draw(&path, &|_| solid(color))?;
        }
        Ok(())
    }

    /// Center line of a side, from the middle of one corner to the next.
    fn center_line(&self, side: usize, radii: &Radii) -> Vec<(f32, f32)> {
        let half = self.widths.map(|w| w * 0.5);
        let r = self.rect.inset(half);
        let rad = inner_radii(radii, half);
        // Corners clockwise: position, then signs toward the box center.
        let corners = [
            (r.x, r.y, 1.0, 1.0),
            (r.right(), r.y, -1.0, 1.0),
            (r.right(), r.bottom(), -1.0, -1.0),
            (r.x, r.bottom(), 1.0, -1.0),
        ];
        let horizontal = side.is_multiple_of(2);
        // Point on corner `c` at angle `a` away from the side's straight part.
        let arc = |c: usize, a: f32| {
            let (x, y, sx, sy) = corners[c];
            let (rx, ry) = (rad[c * 2], rad[c * 2 + 1]);
            let (sin, cos) = a.sin_cos();
            let (u, v) = if horizontal { (sin, cos) } else { (cos, sin) };
            (x + sx * rx * (1.0 - u), y + sy * ry * (1.0 - v))
        };
        let step = std::f32::consts::FRAC_PI_4 / ARC_STEPS as f32;
        let (start, end) = (side, (side + 1) % 4);
        let mut pts = Vec::with_capacity(2 * ARC_STEPS as usize + 2);
        if rad[start * 2] > 0.0 {
            pts.extend((0..=ARC_STEPS).rev().map(|i| arc(start, i as f32 * step)));
        } else {
            // Square corners extend to the outer edge.
            let (x, y, sx, sy) = corners[start];
            pts.push(if horizontal {
                (x - sx * half[if start == 0 { 3 } else { 1 }], y)
            } else {
                (x, y - sy * half[if start == 1 { 0 } else { 2 }])
            });
        }
        if rad[end * 2] > 0.0 {
            pts.extend((0..=ARC_STEPS).map(|i| arc(end, i as f32 * step)));
        } else {
            let (x, y, sx, sy) = corners[end];
            pts.push(if horizontal {
                (x - sx * half[if end == 1 { 1 } else { 3 }], y)
            } else {
                (x, y - sy * half[if end == 2 { 2 } else { 0 }])
            });
        }
        pts
    }

    /// Adds the dashes or dots of `side` along `line`.
    fn dash(&self, path: &mut Path, side: usize, line: &Polyline, closed: bool, m: &Affine) {
        let w = self.widths[side];
        let len = line.length();
        // Thin dots are indistinguishable from squares and drawn as such.
        let round = self.styles[side] == LineStyle::Dotted && w > 3.0;
        let (dash, gap) = match self.styles[side] {
            LineStyle::Dotted => (w, w),
            _ if w >= 3.0 => (2.0 * w, w),
            _ => (3.0 * w, 2.0 * w),
        };
        let Some((count, gap)) = fit_dashes(len, dash, gap, closed) else {
            line.stroke(path, 0.0, dash.min(len), w);
            return;
        };
        if count > MAX_DASHES {
            line.stroke(path, 0.0, len, w);
            return;
        }
        // Hairline dashes blur into gray unless they land on whole pixels.
        let device = m.0[0];
        let hairline = m.is_scale_translate() && w * device < 1.5;
        // One-pixel dots keep an even rhythm, anchored at the right or bottom.
        let (gap, lead) = if hairline && self.styles[side] == LineStyle::Dotted {
            let slack = (len - dash).rem_euclid(2.0 * w);
            (w, if side < 2 { slack } else { 0.0 })
        } else {
            (gap, 0.0)
        };
        for i in 0..count as u32 {
            let mut from = lead + i as f32 * (dash + gap);
            if round {
                let (x, y) = line.at(from + if closed { 0.0 } else { w * 0.5 });
                let dot = Rect::new(x - w * 0.5, y - w * 0.5, w, w);
                path.round_rect(&dot, &[w * 0.5; 8], false);
                continue;
            }
            if hairline {
                from = (from * device).round() / device;
            }
            line.stroke(path, from, (from + dash).min(len), w);
        }
    }
}

/// Number of dashes and the gap closest to `gap` that make whole dashes fill
/// `len`: ending exactly at both ends, or repeating seamlessly when `closed`.
/// `None` means there is room for only one dash.
fn fit_dashes(len: f32, dash: f32, gap: f32, closed: bool) -> Option<(f32, f32)> {
    let ends = if closed { 0.0 } else { 1.0 };
    let fewer = ((len + ends * gap) / (dash + gap)).floor();
    let fit = |n: f32| (n > ends).then(|| (n, (len - n * dash) / (n - ends)));
    let tight = fit(fewer + 1.0).filter(|t| t.1 > 0.0);
    match (fit(fewer), tight) {
        (Some(a), Some(b)) if (a.1 - gap).abs() < (b.1 - gap).abs() => Some(a),
        (a, b) => b.or(a),
    }
}

struct Polyline {
    points: Vec<(f32, f32)>,
    /// Arc length from the start to each point.
    at: Vec<f32>,
}

impl Polyline {
    fn new(mut points: Vec<(f32, f32)>) -> Self {
        points.dedup();
        let mut at = vec![0.0];
        for w in points.windows(2) {
            let step = (w[1].0 - w[0].0).hypot(w[1].1 - w[0].1);
            at.push(at[at.len() - 1] + step);
        }
        Self { points, at }
    }

    fn length(&self) -> f32 {
        self.at[self.at.len() - 1]
    }

    fn segment(&self, s: f32) -> Option<(usize, f32)> {
        let last = self.points.len().checked_sub(2)?;
        let i = self.at[1..].partition_point(|v| *v < s).min(last);
        Some((
            i,
            ((s - self.at[i]) / (self.at[i + 1] - self.at[i])).clamp(0.0, 1.0),
        ))
    }

    fn at(&self, s: f32) -> (f32, f32) {
        let Some((i, t)) = self.segment(s) else {
            return self.points[0];
        };
        let (a, b) = (self.points[i], self.points[i + 1]);
        (a.0 + (b.0 - a.0) * t, a.1 + (b.1 - a.1) * t)
    }

    /// Adds the strip of width `w` between arc lengths `from` and `to`.
    fn stroke(&self, path: &mut Path, from: f32, to: f32, w: f32) {
        let (Some((i, _)), Some((j, _))) = (self.segment(from), self.segment(to)) else {
            return;
        };
        let mut center = vec![self.at(from)];
        center.extend(
            (i + 1..=j)
                .filter(|k| self.at[*k] > from && self.at[*k] < to)
                .map(|k| self.points[k]),
        );
        center.push(self.at(to));
        let n = center.len();
        let mut outline = vec![(0.0, 0.0); 2 * n];
        for k in 0..n {
            let (a, b) = (center[k.saturating_sub(1)], center[(k + 1).min(n - 1)]);
            let d = (b.0 - a.0, b.1 - a.1);
            let l = d.0.hypot(d.1).max(f32::MIN_POSITIVE);
            let off = (-d.1 / l * w * 0.5, d.0 / l * w * 0.5);
            outline[k] = (center[k].0 - off.0, center[k].1 - off.1);
            outline[2 * n - 1 - k] = (center[k].0 + off.0, center[k].1 + off.1);
        }
        path.polygon(&outline);
    }
}

#[cfg(test)]
mod tests {
    use super::{Polyline, fit_dashes, shades, side_regions};
    use sho_gfx::color::Color;
    use sho_gfx::geom::Rect;

    #[test]
    fn side_regions_partition_the_box() {
        let area = |q: &[(f32, f32); 4]| {
            (0..4)
                .map(|i| {
                    let (a, b) = (q[i], q[(i + 1) % 4]);
                    a.0 * b.1 - b.0 * a.1
                })
                .sum::<f32>()
                * 0.5
        };
        let r = Rect::new(0.0, 0.0, 40.0, 30.0);
        for widths in [[1.0; 4], [4.0, 0.0, 2.0, 9.0], [90.0, 1.0, 90.0, 1.0]] {
            let regions = side_regions(&r, widths);
            let sum: f32 = regions.iter().map(area).sum();
            assert!((sum - 1200.0).abs() < 0.01, "{widths:?}: {sum}");
            assert!(regions.iter().all(|q| area(q) >= -0.001));
        }
    }

    #[test]
    fn dashes_fill_the_line_exactly() {
        for len in [10.0f32, 30.0, 31.0, 200.0, 1000.5] {
            for (closed, gaps) in [(false, -1.0), (true, 0.0)] {
                let Some((n, gap)) = fit_dashes(len, 4.0, 2.0, closed) else {
                    panic!("{len} has room for dashes");
                };
                assert!((n * 4.0 + (n + gaps) * gap - len).abs() < 0.01, "{len}");
            }
        }
        assert_eq!(fit_dashes(3.0, 4.0, 2.0, false), None);
    }

    #[test]
    fn three_d_colors_match_chromium() {
        let gray = |v| Color::rgba(v, v, v, 255);
        for (color, dark, light) in [
            (Color::WHITE, gray(171), Color::WHITE),
            (Color::BLACK, gray(84), gray(168)),
            (gray(32), gray(116), gray(200)),
            (gray(64), gray(0), gray(148)),
            (
                Color::rgba(20, 20, 60, 255),
                Color::rgba(48, 48, 144, 255),
                Color::rgba(76, 76, 228, 255),
            ),
            (
                Color::rgba(0, 40, 0, 255),
                Color::BLACK,
                Color::rgba(0, 124, 0, 255),
            ),
        ] {
            assert_eq!(shades(color), (dark, light), "{color:?}");
        }
    }

    #[test]
    fn polyline_positions_follow_arc_length() {
        let p = Polyline::new(vec![(0.0, 0.0), (0.0, 0.0), (3.0, 0.0), (3.0, 4.0)]);
        assert_eq!((p.length(), p.at(5.0)), (7.0, (3.0, 2.0)));
        assert_eq!(Polyline::new(vec![(1.0, 1.0); 3]).at(9.0), (1.0, 1.0));
    }
}
