//! Exact-area scan conversion.
//!
//! Points are snapped once to absolute 24.8 fixed point; everything after that
//! is integer arithmetic. Edge positions are evaluated from the original
//! endpoints instead of being stepped incrementally, so clipping to a tile
//! never changes the coverage of a pixel inside it.

use sho_gfx::display::Radii;
use sho_gfx::geom::{Affine, Rect};

use crate::pixel::IRect;

/// Subpixel positions per pixel.
const ONE: i32 = 256;
/// Largest device coordinate, in pixels. Differences of two fixed-point
/// coordinates must fit in an `i32`.
pub const MAX_COORD: i32 = 1 << 21;
/// Accumulator value of a fully covered pixel (twice the cell area).
const FULL: i32 = 1 << 17;
/// Bezier control distance approximating a quarter ellipse.
const KAPPA: f32 = 0.552_284_8;

#[derive(Clone, Copy, Debug)]
struct Edge {
    x0: i32,
    y0: i32,
    x1: i32,
    y1: i32,
    /// `1` for downward edges, `-1` for upward ones.
    sign: i32,
}

impl Edge {
    fn x_at(&self, y: i32) -> i32 {
        if y == self.y1 {
            return self.x1;
        }
        lerp(self.x0, self.x1, y - self.y0, self.y1 - self.y0)
    }
}

/// `a + (b - a) * num / den`, rounded toward negative infinity.
fn lerp(a: i32, b: i32, num: i32, den: i32) -> i32 {
    let v = (i64::from(b) - i64::from(a)) * i64::from(num);
    a + v.div_euclid(i64::from(den)) as i32
}

fn fixed(v: f32) -> i32 {
    let max = (MAX_COORD * ONE) as f32;
    (v * ONE as f32).round().clamp(-max, max) as i32
}

/// Calls `emit` with the points that follow `p[0]` on a flattened quadratic.
pub fn flatten_quad(p: [(f32, f32); 3], mut emit: impl FnMut((f32, f32))) {
    let bend = (p[0].0 - 2.0 * p[1].0 + p[2].0).hypot(p[0].1 - 2.0 * p[1].1 + p[2].1);
    // Deviation of n chords is bend / (4 n^2); keep it under 1/20 pixel.
    let n = (bend * 5.0).sqrt().ceil().clamp(1.0, 256.0) as u32;
    for i in 1..n {
        let t = i as f32 / n as f32;
        let u = 1.0 - t;
        let f = |a: f32, b: f32, c: f32| u * u * a + 2.0 * u * t * b + t * t * c;
        emit((f(p[0].0, p[1].0, p[2].0), f(p[0].1, p[1].1, p[2].1)));
    }
    emit(p[2]);
}

/// Calls `emit` with the points that follow `p[0]` on a flattened cubic.
pub fn flatten_cubic(p: [(f32, f32); 4], mut emit: impl FnMut((f32, f32))) {
    let bend = |a: (f32, f32), b: (f32, f32), c: (f32, f32)| {
        (a.0 - 2.0 * b.0 + c.0).hypot(a.1 - 2.0 * b.1 + c.1)
    };
    // Deviation of n chords is at most 3/4 bend / n^2.
    let n = (bend(p[0], p[1], p[2]).max(bend(p[1], p[2], p[3])) * 15.0)
        .sqrt()
        .ceil()
        .clamp(1.0, 256.0) as u32;
    for i in 1..n {
        let t = i as f32 / n as f32;
        let u = 1.0 - t;
        let f = |a: f32, b: f32, c: f32, d: f32| {
            u * u * u * a + 3.0 * u * u * t * b + 3.0 * u * t * t * c + t * t * t * d
        };
        emit((
            f(p[0].0, p[1].0, p[2].0, p[3].0),
            f(p[0].1, p[1].1, p[2].1, p[3].1),
        ));
    }
    emit(p[3]);
}

/// Closed contours in absolute device space.
#[derive(Debug)]
pub struct Path {
    transform: Affine,
    edges: Vec<Edge>,
    start: (i32, i32),
    cur: (i32, i32),
    /// Device position of the current point before snapping, for curves.
    cur_f: (f32, f32),
    min: (i32, i32),
    max: (i32, i32),
}

impl Path {
    /// Creates an empty path whose points are mapped through `transform`.
    pub const fn new(transform: Affine) -> Self {
        Self {
            transform,
            edges: Vec::new(),
            start: (0, 0),
            cur: (0, 0),
            cur_f: (0.0, 0.0),
            min: (i32::MAX, i32::MAX),
            max: (i32::MIN, i32::MIN),
        }
    }

    fn snap(&mut self, p: (f32, f32)) -> (i32, i32) {
        let q = (fixed(p.0), fixed(p.1));
        self.min = (self.min.0.min(q.0), self.min.1.min(q.1));
        self.max = (self.max.0.max(q.0), self.max.1.max(q.1));
        q
    }

    fn edge_to(&mut self, to: (i32, i32)) {
        let from = std::mem::replace(&mut self.cur, to);
        if from.1 != to.1 {
            let (a, b, sign) = if from.1 < to.1 {
                (from, to, 1)
            } else {
                (to, from, -1)
            };
            self.edges.push(Edge {
                x0: a.0,
                y0: a.1,
                x1: b.0,
                y1: b.1,
                sign,
            });
        }
    }

    fn device_line(&mut self, p: (f32, f32)) {
        self.cur_f = p;
        let q = self.snap(p);
        self.edge_to(q);
    }

    pub fn move_to(&mut self, x: f32, y: f32) {
        self.close();
        self.cur_f = self.transform.apply(x, y);
        self.cur = self.snap(self.cur_f);
        self.start = self.cur;
    }

    pub fn line_to(&mut self, x: f32, y: f32) {
        let p = self.transform.apply(x, y);
        self.device_line(p);
    }

    pub fn quad_to(&mut self, a: (f32, f32), b: (f32, f32)) {
        let m = self.transform;
        flatten_quad([self.cur_f, m.apply(a.0, a.1), m.apply(b.0, b.1)], |p| {
            self.device_line(p);
        });
    }

    pub fn cubic_to(&mut self, a: (f32, f32), b: (f32, f32), c: (f32, f32)) {
        let m = self.transform;
        let pts = [
            self.cur_f,
            m.apply(a.0, a.1),
            m.apply(b.0, b.1),
            m.apply(c.0, c.1),
        ];
        flatten_cubic(pts, |p| self.device_line(p));
    }

    /// Closes the current contour. Rasterization requires closed contours.
    pub fn close(&mut self) {
        self.edge_to(self.start);
    }

    pub fn polygon(&mut self, points: &[(f32, f32)]) {
        if let Some((first, rest)) = points.split_first() {
            self.move_to(first.0, first.1);
            for p in rest {
                self.line_to(p.0, p.1);
            }
            self.close();
        }
    }

    /// Adds a rounded rectangle, clockwise on screen unless `reverse`.
    /// `radii` must already be normalized by [`fit_radii`].
    pub fn round_rect(&mut self, r: &Rect, radii: &Radii, reverse: bool) {
        let (x0, y0, x1, y1) = (r.x, r.y, r.right(), r.bottom());
        if radii.iter().all(|v| *v == 0.0) {
            let mut pts = [(x0, y0), (x1, y0), (x1, y1), (x0, y1)];
            if reverse {
                pts.reverse();
            }
            self.polygon(&pts);
            return;
        }
        // (corner, unit vector along the incoming edge, radii) clockwise.
        let corners = [
            ((x0, y0), (0.0, -1.0), (radii[0], radii[1])),
            ((x1, y0), (1.0, 0.0), (radii[2], radii[3])),
            ((x1, y1), (0.0, 1.0), (radii[4], radii[5])),
            ((x0, y1), (-1.0, 0.0), (radii[6], radii[7])),
        ];
        // Each arc runs from the end of the incoming edge to the start of the
        // outgoing one; the outgoing direction is the incoming one turned right.
        let arcs = corners.map(|(c, d, rad): (_, (f32, f32), _)| {
            let out = (-d.1, d.0);
            let len = |v: (f32, f32)| (v.0 * rad.0, v.1 * rad.1);
            let (i, o) = (len(d), len(out));
            let k = 1.0 - KAPPA;
            [
                (c.0 - i.0, c.1 - i.1),
                (c.0 - i.0 * k, c.1 - i.1 * k),
                (c.0 + o.0 * k, c.1 + o.1 * k),
                (c.0 + o.0, c.1 + o.1),
            ]
        });
        let mut order = arcs;
        if reverse {
            order.reverse();
            order.iter_mut().for_each(|a| a.reverse());
        }
        for (i, a) in order.iter().enumerate() {
            if i == 0 {
                self.move_to(a[0].0, a[0].1);
            } else {
                self.line_to(a[0].0, a[0].1);
            }
            if a[0] != a[3] {
                self.cubic_to(a[1], a[2], a[3]);
            }
        }
        self.close();
    }

    /// Number of edges to scan.
    pub fn len(&self) -> usize {
        self.edges.len()
    }

    /// Device pixels that may have nonzero coverage.
    pub fn bounds(&self) -> IRect {
        if self.edges.is_empty() {
            return IRect::default();
        }
        IRect {
            x0: self.min.0.div_euclid(ONE),
            y0: self.min.1.div_euclid(ONE),
            x1: (self.max.0 + ONE - 1).div_euclid(ONE),
            y1: (self.max.1 + ONE - 1).div_euclid(ONE),
        }
    }

    /// The covered pixels if the path is exactly one pixel-aligned rectangle.
    pub fn as_pixel_rect(&self) -> Option<IRect> {
        let [a, b] = self.edges.as_slice() else {
            return None;
        };
        let aligned = [a.x0, b.x0, a.y0, a.y1].iter().all(|v| v % ONE == 0);
        let upright = a.x0 == a.x1 && b.x0 == b.x1 && (a.y0, a.y1) == (b.y0, b.y1);
        (aligned && upright && a.sign != b.sign).then(|| self.bounds())
    }

    /// Prepares row-by-row coverage over columns `x0..x1` starting at `y0`.
    pub fn scan(&self, area: &IRect) -> Scan {
        let mut edges: Vec<Edge> = self
            .edges
            .iter()
            .filter(|e| {
                e.y1 > area.y0 * ONE
                    && e.y0 < area.y1 * ONE
                    && (e.x0 < area.x1 * ONE || e.x1 < area.x1 * ONE)
            })
            .copied()
            .collect();
        edges.sort_unstable_by_key(|e| e.y0);
        Scan {
            edges,
            next: 0,
            active: Vec::new(),
            x0: area.x0,
            acc: vec![0; area.width() + 1],
        }
    }
}

/// Coverage iterator over consecutive rows.
#[derive(Debug)]
pub struct Scan {
    edges: Vec<Edge>,
    next: usize,
    active: Vec<Edge>,
    x0: i32,
    acc: Vec<i32>,
}

impl Scan {
    /// Computes coverage of row `y` into `out` and returns the column range
    /// (relative to the scan area) outside which coverage is zero, plus the
    /// number of accumulator cells visited. Rows must be visited in order.
    pub fn row(&mut self, y: i32, out: &mut [u8]) -> (std::ops::Range<usize>, u64) {
        let (top, bottom) = (y * ONE, (y + 1) * ONE);
        while let Some(e) = self.edges.get(self.next).filter(|e| e.y0 < bottom) {
            self.active.push(*e);
            self.next += 1;
        }
        self.active.retain(|e| e.y1 > top);

        let w = self.acc.len() - 1;
        let mut touched = (w, 0usize);
        let mut cells = 0u64;
        for e in &self.active {
            let (ya, yb) = (e.y0.max(top), e.y1.min(bottom));
            let span = accumulate(
                &mut self.acc,
                self.x0,
                (e.x_at(ya), ya - top),
                (e.x_at(yb), yb - top),
                e.sign,
            );
            cells += 1 + span.1.saturating_sub(span.0) as u64;
            touched = (touched.0.min(span.0), touched.1.max(span.1));
        }
        let (lo, hi) = (touched.0, touched.1.min(w));
        if lo >= hi {
            self.acc[lo.min(w)..].fill(0);
            return (0..0, cells);
        }
        let mut sum = 0i32;
        for (a, o) in self.acc[lo..hi].iter_mut().zip(&mut out[lo..hi]) {
            sum = sum.wrapping_add(std::mem::take(a));
            *o = coverage(sum);
        }
        // Past the last edge coverage is constant (zero for closed paths that
        // end inside the area).
        sum = sum.wrapping_add(std::mem::take(&mut self.acc[hi]));
        let tail = if hi < w { coverage(sum) } else { 0 };
        if tail != 0 {
            out[hi..w].fill(tail);
            return (lo..w, cells);
        }
        (lo..hi, cells)
    }
}

fn coverage(sum: i32) -> u8 {
    let c = sum.unsigned_abs().min(FULL as u32);
    ((c * 255 + (FULL as u32 >> 1)) >> 17) as u8
}

/// Adds one edge fragment lying inside a single row. `y` is relative to the
/// row. Returns the touched accumulator range.
fn accumulate(
    acc: &mut [i32],
    left: i32,
    a: (i32, i32),
    b: (i32, i32),
    sign: i32,
) -> (usize, usize) {
    let w = (acc.len() - 1) as i32;
    let ((xl, yl), (xr, yr)) = if a.0 <= b.0 { (a, b) } else { (b, a) };
    let y_at = |x: i32| {
        if x >= xr {
            yr
        } else if x <= xl {
            yl
        } else {
            lerp(yl, yr, x - xl, xr - xl)
        }
    };
    let first = xl.div_euclid(ONE).max(left);
    let last = xr.div_euclid(ONE).min(left + w - 1);
    let mut y = yl;
    if xl < left * ONE {
        // Everything left of the area covers its first column fully.
        y = y_at(left * ONE);
        acc[0] = acc[0].wrapping_add(sign * (y - yl).abs() * 2 * ONE);
    }
    if first > last {
        let hit = xl < left * ONE;
        return if hit { (0, 1) } else { (w as usize, 0) };
    }
    for c in first..=last {
        let (x0, x1) = (xl.max(c * ONE), xr.min((c + 1) * ONE));
        let next = y_at(x1);
        let h = (next - y).abs() * sign;
        y = next;
        let area = h * (2 * ONE - (x0 - c * ONE) - (x1 - c * ONE));
        let i = (c - left) as usize;
        acc[i] = acc[i].wrapping_add(area);
        acc[i + 1] = acc[i + 1].wrapping_add(h * 2 * ONE - area);
    }
    let start = if xl < left * ONE { 0 } else { first - left };
    (start as usize, (last - left + 2) as usize)
}

/// Scales radii down so adjacent corners never overlap (CSS Backgrounds 5.5).
pub fn fit_radii(r: &Rect, radii: &Radii) -> Radii {
    let mut out = radii.map(|v| v.max(0.0));
    // A corner with one zero radius is square.
    for pair in out.as_chunks_mut::<2>().0 {
        if pair[0] == 0.0 || pair[1] == 0.0 {
            pair.fill(0.0);
        }
    }
    let sums = [
        (r.w, out[0] + out[2]),
        (r.w, out[4] + out[6]),
        (r.h, out[3] + out[5]),
        (r.h, out[1] + out[7]),
    ];
    let k = sums
        .iter()
        .filter(|(_, sum)| *sum > 0.0)
        .map(|(side, sum)| side / sum)
        .fold(1.0f32, f32::min);
    out.map(|v| v * k)
}

/// Radii of the curve `widths` (top, right, bottom, left) inside `radii`.
pub fn inner_radii(radii: &Radii, [t, r, b, l]: [f32; 4]) -> Radii {
    let shrink = [l, t, r, t, r, b, l, b];
    let mut out: Radii = std::array::from_fn(|i| (radii[i] - shrink[i]).max(0.0));
    for pair in out.as_chunks_mut::<2>().0 {
        if pair[0] == 0.0 || pair[1] == 0.0 {
            pair.fill(0.0);
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::{Path, fit_radii, inner_radii};
    use crate::pixel::IRect;
    use sho_gfx::geom::{Affine, Rect};

    fn render(p: &Path, area: IRect) -> Vec<Vec<u8>> {
        let mut scan = p.scan(&area);
        (area.y0..area.y1)
            .map(|y| {
                let mut row = vec![0; area.width()];
                let (range, _) = scan.row(y, &mut row);
                let mut out = vec![0; area.width()];
                out[range.clone()].copy_from_slice(&row[range]);
                out
            })
            .collect()
    }

    const fn area(x0: i32, y0: i32, x1: i32, y1: i32) -> IRect {
        IRect { x0, y0, x1, y1 }
    }

    #[test]
    fn coverage_is_exact_area() {
        let mut p = Path::new(Affine::IDENTITY);
        p.round_rect(&Rect::new(1.5, 0.25, 2.0, 1.0), &[0.0; 8], false);
        assert_eq!(
            render(&p, area(0, 0, 5, 3)),
            [[0, 96, 191, 96, 0], [0, 32, 64, 32, 0], [0; 5]]
        );
        // A diagonal halves its pixel; winding direction is irrelevant.
        for pts in [
            [(0.0, 0.0), (2.0, 0.0), (0.0, 2.0)],
            [(0.0, 2.0), (2.0, 0.0), (0.0, 0.0)],
        ] {
            let mut t = Path::new(Affine::IDENTITY);
            t.polygon(&pts);
            assert_eq!(render(&t, area(0, 0, 2, 2)), [[255, 128], [128, 0]]);
        }
    }

    #[test]
    fn overlapping_and_hole_contours_follow_nonzero_winding() {
        let mut p = Path::new(Affine::IDENTITY);
        let r = Rect::new(0.0, 0.0, 4.0, 1.0);
        p.round_rect(&r, &[0.0; 8], false);
        p.round_rect(&r, &[0.0; 8], false);
        assert_eq!(render(&p, area(0, 0, 4, 1)), [[255; 4]]);
        p = Path::new(Affine::IDENTITY);
        p.round_rect(&r, &[0.0; 8], false);
        p.round_rect(&Rect::new(1.0, 0.0, 2.0, 1.0), &[0.0; 8], true);
        assert_eq!(render(&p, area(0, 0, 4, 1)), [[255, 0, 0, 255]]);
    }

    #[test]
    fn any_window_equals_the_same_window_of_a_full_scan() {
        let mut p = Path::new(Affine([0.9, 0.31, -0.4, 1.1, 20.3, 3.7]));
        p.round_rect(
            &Rect::new(0.0, 0.0, 50.0, 40.0),
            &[20.0, 9.0, 3.0, 3.0, 12.0, 20.0, 0.0, 0.0],
            false,
        );
        p.polygon(&[(-900.0, 11.0), (3000.0, 12.5), (4.0, 13.0)]);
        let full = render(&p, area(0, 0, 80, 70));
        for (x0, y0, w, h) in [
            (0, 0, 7, 70),
            (13, 21, 1, 9),
            (40, 30, 40, 1),
            (79, 0, 1, 70),
        ] {
            let part = render(&p, area(x0, y0, x0 + w, y0 + h));
            for (dy, row) in part.iter().enumerate() {
                let want = &full[y0 as usize + dy][x0 as usize..(x0 + w) as usize];
                assert_eq!(row, want, "window {x0},{y0} row {dy}");
            }
        }
    }

    #[test]
    fn huge_coordinates_saturate_without_overflow() {
        let mut p = Path::new(Affine::scale(1e30, 1e30));
        p.polygon(&[(-1e8, -1e8), (1e8, -1e8), (1e8, 1e8), (-1e8, 1e8)]);
        assert_eq!(render(&p, area(-1, 0, 1, 1)), [[255, 255]]);
    }

    #[test]
    fn radii_fit_and_shrink() {
        let r = Rect::new(0.0, 0.0, 100.0, 50.0);
        assert_eq!(fit_radii(&r, &[50.0; 8]), [25.0; 8]);
        assert_eq!(
            fit_radii(&r, &[5.0, 0.0, -1.0, 3.0, 1.0, 1.0, 1.0, 1.0])[..4],
            [0.0; 4]
        );
        assert_eq!(
            inner_radii(&[10.0; 8], [10.0, 2.0, 3.0, 4.0]),
            [0.0, 0.0, 0.0, 0.0, 8.0, 7.0, 6.0, 7.0]
        );
    }
}
