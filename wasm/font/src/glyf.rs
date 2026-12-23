//! TrueType outlines (`glyf`/`loca`), simple and composite.

use sho_gfx::outline::Segment;

use crate::reader::{Cursor, i16_at, u16_at, u32_at};

/// Deepest composite nesting.
const MAX_DEPTH: u8 = 16;
/// Most points in one flattened glyph.
const MAX_POINTS: usize = 1 << 17;
/// Most component references followed for one glyph.
const MAX_COMPONENTS: usize = 4_096;

#[derive(Clone, Copy)]
struct Point {
    x: f32,
    y: f32,
    on: bool,
    /// Last point of its contour.
    end: bool,
}

pub struct Glyf<'a> {
    pub glyf: &'a [u8],
    pub loca: &'a [u8],
    pub long_loca: bool,
    /// Left side bearing lookup; `None` when the font has no `hmtx`.
    pub lsb: &'a dyn Fn(u16) -> Option<i16>,
}

struct Loader<'a> {
    font: &'a Glyf<'a>,
    points: Vec<Point>,
    components: usize,
}

impl Glyf<'_> {
    /// Glyph record, empty for blank glyphs, `None` when out of range.
    fn record(&self, gid: u16) -> Option<&[u8]> {
        let i = usize::from(gid);
        let (start, end) = if self.long_loca {
            (
                u32_at(self.loca, i * 4)? as usize,
                u32_at(self.loca, i * 4 + 4)? as usize,
            )
        } else {
            (
                usize::from(u16_at(self.loca, i * 2)?) * 2,
                usize::from(u16_at(self.loca, i * 2 + 2)?) * 2,
            )
        };
        if end <= start {
            return Some(&[]);
        }
        self.glyf.get(start..end.min(self.glyf.len()))
    }

    /// Flattened outline of `gid`, or `None` if the data is malformed or
    /// exceeds a budget.
    pub fn outline(&self, gid: u16) -> Option<Vec<Segment>> {
        let mut l = Loader {
            font: self,
            points: Vec::new(),
            components: 0,
        };
        let origin = l.load(gid, 0)?;
        for p in &mut l.points {
            p.x -= origin;
        }
        Some(to_segments(&l.points))
    }
}

impl Loader<'_> {
    /// Appends the points of `gid` and returns its phantom origin
    /// (`xMin - leftSideBearing`), which maps to x = 0.
    fn load(&mut self, gid: u16, depth: u8) -> Option<f32> {
        let d = self.font.record(gid)?;
        if d.is_empty() {
            return Some(0.0);
        }
        let contours = i16_at(d, 0)?;
        let x_min = f32::from(i16_at(d, 2)?);
        let origin = (self.font.lsb)(gid).map_or(0.0, |l| x_min - f32::from(l));
        let body = Cursor { d: d.get(10..)? };
        match usize::try_from(contours) {
            Ok(n) => self.simple(n, body).map(|()| origin),
            Err(_) if depth < MAX_DEPTH => self.composite(body, depth, origin),
            Err(_) => None,
        }
    }

    fn simple(&mut self, contours: usize, mut c: Cursor) -> Option<()> {
        if contours == 0 {
            return Some(());
        }
        let ends = c.take(contours * 2)?;
        let count = usize::from(u16_at(ends, contours * 2 - 2)?) + 1;
        if self.points.len() + count > MAX_POINTS {
            return None;
        }
        let skip = usize::from(c.u16()?);
        c.take(skip)?;
        let mut flags = Vec::with_capacity(count);
        while flags.len() < count {
            let f = c.u8()?;
            let run = if f & 8 != 0 { usize::from(c.u8()?) } else { 0 };
            flags.resize((flags.len() + 1 + run).min(count), f);
        }
        let xs = axis(&mut c, &flags, 2, 16)?;
        let ys = axis(&mut c, &flags, 4, 32)?;
        let base = self.points.len();
        self.points.extend(
            flags
                .iter()
                .zip(xs.iter().zip(&ys))
                .map(|(f, (&x, &y))| Point {
                    x: f32::from(x),
                    y: f32::from(y),
                    on: f & 1 != 0,
                    end: false,
                }),
        );
        let mut previous = None;
        for k in 0..contours {
            let end = u16_at(ends, k * 2)?;
            if previous.is_some_and(|p| end < p) {
                return None;
            }
            previous = Some(end);
            self.points.get_mut(base + usize::from(end))?.end = true;
        }
        Some(())
    }

    fn composite(&mut self, mut c: Cursor, depth: u8, mut origin: f32) -> Option<f32> {
        let base = self.points.len();
        loop {
            self.components += 1;
            if self.components > MAX_COMPONENTS {
                return None;
            }
            let (flags, gid) = (c.u16()?, c.u16()?);
            let args = if flags & 1 != 0 {
                (c.u16()?, c.u16()?)
            } else {
                (u16::from(c.u8()?), u16::from(c.u8()?))
            };
            let mut f2dot14 = || c.u16().map(|v| f32::from(v as i16) / 16_384.0);
            let [xx, yx, xy, yy] = if flags & 0x08 != 0 {
                let s = f2dot14()?;
                [s, 0.0, 0.0, s]
            } else if flags & 0x40 != 0 {
                [f2dot14()?, 0.0, 0.0, f2dot14()?]
            } else if flags & 0x80 != 0 {
                [f2dot14()?, f2dot14()?, f2dot14()?, f2dot14()?]
            } else {
                [1.0, 0.0, 0.0, 1.0]
            };
            let start = self.points.len();
            let child_origin = self.load(gid, depth + 1)?;
            if flags & 0x200 != 0 {
                origin = child_origin;
            }
            for p in &mut self.points[start..] {
                (p.x, p.y) = (xx * p.x + xy * p.y, yx * p.x + yy * p.y);
            }
            let (dx, dy) = if flags & 2 != 0 {
                let signed = |v: u16| {
                    f32::from(if flags & 1 != 0 {
                        v as i16
                    } else {
                        i16::from(v as u8 as i8)
                    })
                };
                let (x, y) = (signed(args.0), signed(args.1));
                // SCALED_COMPONENT_OFFSET without UNSCALED_COMPONENT_OFFSET.
                if flags & 0x1800 == 0x800 {
                    (x * xx.hypot(xy), y * yy.hypot(yx))
                } else {
                    (x, y)
                }
            } else {
                // Align a child point with an already placed parent point.
                let parent = self.points[base..start].get(usize::from(args.0))?;
                let child = self.points[start..].get(usize::from(args.1))?;
                (parent.x - child.x, parent.y - child.y)
            };
            for p in &mut self.points[start..] {
                p.x += dx;
                p.y += dy;
            }
            if flags & 0x20 == 0 {
                return Some(origin);
            }
        }
    }
}

/// Decodes one delta-coded coordinate array.
fn axis(c: &mut Cursor, flags: &[u8], short: u8, same: u8) -> Option<Vec<i16>> {
    let mut v = 0i16;
    flags
        .iter()
        .map(|f| {
            let delta = match (f & short != 0, f & same != 0) {
                (true, true) => i16::from(c.u8()?),
                (true, false) => -i16::from(c.u8()?),
                (false, true) => 0,
                (false, false) => c.u16()? as i16,
            };
            v = v.wrapping_add(delta);
            Some(v)
        })
        .collect()
}

fn to_segments(points: &[Point]) -> Vec<Segment> {
    let mut out = Vec::new();
    for contour in points.split_inclusive(|p| p.end) {
        contour_segments(contour, &mut out);
    }
    out
}

fn contour_segments(pts: &[Point], out: &mut Vec<Segment>) {
    let (Some(first), Some(last)) = (pts.first(), pts.last()) else {
        return;
    };
    let mid = |a: (f32, f32), b: (f32, f32)| ((a.0 + b.0) / 2.0, (a.1 + b.1) / 2.0);
    // Start on the curve: at the first point, the last, or their midpoint.
    let (start, rest) = if first.on {
        ((first.x, first.y), &pts[1..])
    } else if last.on {
        ((last.x, last.y), &pts[..pts.len() - 1])
    } else {
        (mid((first.x, first.y), (last.x, last.y)), pts)
    };
    out.push(Segment::Move(start.0, start.1));
    let mut ctrl: Option<(f32, f32)> = None;
    for p in rest {
        let at = (p.x, p.y);
        match (ctrl, p.on) {
            (None, true) => out.push(Segment::Line(at.0, at.1)),
            (None, false) => ctrl = Some(at),
            (Some(c), true) => {
                out.push(Segment::Quad(c.0, c.1, at.0, at.1));
                ctrl = None;
            }
            (Some(c), false) => {
                let m = mid(c, at);
                out.push(Segment::Quad(c.0, c.1, m.0, m.1));
                ctrl = Some(at);
            }
        }
    }
    if let Some(c) = ctrl {
        out.push(Segment::Quad(c.0, c.1, start.0, start.1));
    }
}
