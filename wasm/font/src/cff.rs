//! CFF version 1 outlines: container structures and the Type 2 charstring
//! interpreter. Hints are parsed only as far as needed to skip them.

use sho_gfx::geom::Affine;
use sho_gfx::outline::Segment;

use crate::reader::{Cursor, u8_at, u16_at, uint_at};

/// Deepest subroutine nesting (the specification requires 10).
const MAX_CALLS: usize = 16;
/// Operand stack size.
const MAX_STACK: usize = 192;
/// Most operators and operands executed for one glyph.
const MAX_STEPS: usize = 1 << 19;

/// INDEX structure located by absolute offsets into the table.
#[derive(Clone, Copy, Default)]
struct Index {
    count: usize,
    off_size: usize,
    /// Position of the offset array.
    offsets: usize,
    /// Position that offset 0 would refer to (data starts at offset 1).
    data: usize,
}

impl Index {
    /// Parses the INDEX at `at`, returning it and the position after it.
    fn parse(t: &[u8], at: usize) -> Option<(Self, usize)> {
        let count = usize::from(u16_at(t, at)?);
        if count == 0 {
            return Some((Self::default(), at + 2));
        }
        let off_size = usize::from(u8_at(t, at + 2)?);
        if !(1..=4).contains(&off_size) {
            return None;
        }
        let offsets = at + 3;
        let idx = Self {
            count,
            off_size,
            offsets,
            data: offsets + (count + 1) * off_size - 1,
        };
        let end = idx.data + uint_at(t, offsets + count * off_size, off_size)?;
        (end <= t.len()).then_some((idx, end))
    }

    fn get<'a>(&self, t: &'a [u8], i: usize) -> Option<&'a [u8]> {
        if i >= self.count {
            return None;
        }
        let off = |i: usize| uint_at(t, self.offsets + i * self.off_size, self.off_size);
        t.get(self.data + off(i)?..self.data + off(i + 1)?)
    }
}

/// Private subroutines and matrix of one font DICT.
#[derive(Clone, Copy)]
struct FontDict {
    subrs: Index,
    matrix: Option<Affine>,
}

enum Select {
    One,
    /// Format 0: one byte per glyph at this offset.
    Bytes(usize),
    /// Format 3: range count and offset of the first range.
    Ranges(usize, usize),
}

/// Parsed top-level structure; offsets refer to the `CFF ` table.
pub struct Cff {
    charstrings: Index,
    global: Index,
    /// Offset of the charset, or a predefined identifier below 3.
    charset: usize,
    dicts: Vec<FontDict>,
    select: Select,
    matrix: Option<Affine>,
}

/// Last operands of each DICT operator of interest.
#[derive(Default)]
struct Dict {
    charset: usize,
    charstrings: usize,
    private: (usize, usize),
    subrs: usize,
    fd_array: usize,
    fd_select: usize,
    matrix: Option<Affine>,
    cid: bool,
}

fn real(c: &mut Cursor) -> Option<f64> {
    let mut s = String::new();
    loop {
        let b = c.u8()?;
        for n in [b >> 4, b & 15] {
            match n {
                0..=9 => s.push((b'0' + n) as char),
                10 => s.push('.'),
                11 => s.push('E'),
                12 => s.push_str("E-"),
                14 => s.push('-'),
                15 => return s.parse().ok(),
                _ => return None,
            }
        }
        if s.len() > 64 {
            return None;
        }
    }
}

fn dict(d: &[u8]) -> Option<Dict> {
    let mut out = Dict::default();
    let mut c = Cursor { d };
    let mut ops: Vec<f64> = Vec::new();
    while let Some(b) = c.u8() {
        let v = match b {
            0..=21 => {
                let op = if b == 12 {
                    0x0C00 | u16::from(c.u8()?)
                } else {
                    u16::from(b)
                };
                let arg = |i: usize| ops.get(i).map_or(0, |&v| v as usize);
                match op {
                    15 => out.charset = arg(0),
                    17 => out.charstrings = arg(0),
                    18 => out.private = (arg(0), arg(1)),
                    19 => out.subrs = arg(0),
                    0x0C07 => {
                        let m: [f64; 6] = ops.get(..6)?.try_into().ok()?;
                        out.matrix = Some(Affine(m.map(|v| v as f32)));
                    }
                    0x0C1E => out.cid = true,
                    0x0C24 => out.fd_array = arg(0),
                    0x0C25 => out.fd_select = arg(0),
                    _ => {}
                }
                ops.clear();
                continue;
            }
            28 => f64::from(c.u16()? as i16),
            29 => f64::from(c.u32()? as i32),
            30 => real(&mut c)?,
            32..=246 => f64::from(b) - 139.0,
            247..=250 => (f64::from(b) - 247.0) * 256.0 + f64::from(c.u8()?) + 108.0,
            251..=254 => -(f64::from(b) - 251.0) * 256.0 - f64::from(c.u8()?) - 108.0,
            _ => return None,
        };
        if ops.len() >= 513 {
            return None;
        }
        ops.push(v);
    }
    Some(out)
}

/// Loads the private DICT referenced by `d` and its local subroutines.
fn font_dict(t: &[u8], d: &Dict) -> Option<FontDict> {
    let (size, at) = d.private;
    let private = dict(t.get(at..at.checked_add(size)?)?)?;
    let subrs = if private.subrs == 0 {
        Index::default()
    } else {
        Index::parse(t, at.checked_add(private.subrs)?)?.0
    };
    Some(FontDict {
        subrs,
        matrix: d.matrix,
    })
}

impl Cff {
    pub fn parse(t: &[u8]) -> Option<Self> {
        if u8_at(t, 0)? != 1 {
            return None;
        }
        let (_, at) = Index::parse(t, usize::from(u8_at(t, 2)?))?;
        let (tops, at) = Index::parse(t, at)?;
        let (_, at) = Index::parse(t, at)?;
        let (global, _) = Index::parse(t, at)?;
        let top = dict(tops.get(t, 0)?)?;
        let (charstrings, _) = Index::parse(t, top.charstrings)?;
        let (dicts, select) = if top.cid {
            let (array, _) = Index::parse(t, top.fd_array)?;
            let dicts: Option<Vec<_>> = (0..array.count.min(256))
                .map(|i| font_dict(t, &dict(array.get(t, i)?)?))
                .collect();
            let at = top.fd_select;
            let select = match u8_at(t, at)? {
                0 => Select::Bytes(at + 1),
                3 => Select::Ranges(usize::from(u16_at(t, at + 1)?), at + 3),
                _ => return None,
            };
            (dicts?, select)
        } else {
            let fd = FontDict {
                matrix: None,
                ..font_dict(t, &top)?
            };
            (vec![fd], Select::One)
        };
        Some(Self {
            charstrings,
            global,
            charset: top.charset,
            dicts,
            select,
            matrix: top.matrix,
        })
    }

    pub fn glyph_count(&self) -> usize {
        self.charstrings.count
    }

    fn font_dict(&self, t: &[u8], gid: usize) -> Option<&FontDict> {
        let i = match self.select {
            Select::One => 0,
            Select::Bytes(at) => u8_at(t, at + gid)?,
            Select::Ranges(n, at) => {
                let first = |i: usize| u16_at(t, at + i * 3).map(usize::from);
                let (mut lo, mut hi) = (0, n);
                while lo < hi {
                    let mid = (lo + hi) / 2;
                    if first(mid)? <= gid {
                        lo = mid + 1;
                    } else {
                        hi = mid;
                    }
                }
                u8_at(t, at + lo.checked_sub(1)? * 3 + 2)?
            }
        };
        self.dicts.get(usize::from(i))
    }

    /// Glyph whose name is string `sid`, searching the charset.
    fn glyph_for_sid(&self, t: &[u8], sid: usize) -> Option<usize> {
        let count = self.charstrings.count;
        let at = self.charset;
        if at < 3 {
            // Predefined charsets; only ISOAdobe lists the accents in order.
            return (at == 0 && sid < count).then_some(sid);
        }
        let format = u8_at(t, at)?;
        if format == 0 {
            return (1..count).find(|g| u16_at(t, at + 2 * g - 1) == Some(sid as u16));
        }
        let (mut gid, mut at) = (1, at + 1);
        while gid < count {
            let first = usize::from(u16_at(t, at)?);
            let left = uint_at(t, at + 2, usize::from(format.min(2)))?;
            if (first..=first + left).contains(&sid) {
                return Some(gid + sid - first).filter(|&g| g < count);
            }
            gid += left + 1;
            at += 2 + usize::from(format.min(2));
        }
        None
    }

    /// Outline of `gid` in font units of an `upem` em square.
    pub fn outline(&self, t: &[u8], gid: u16, upem: f32) -> Option<Vec<Segment>> {
        let gid = usize::from(gid);
        let fd = self.font_dict(t, gid)?;
        let mut m = Machine {
            t,
            cff: self,
            local: fd.subrs,
            stack: Vec::with_capacity(48),
            transient: [0.0; 32],
            out: Vec::new(),
            x: 0.0,
            y: 0.0,
            stems: 0,
            width_seen: false,
            nested: false,
            steps: 0,
        };
        m.run(self.charstrings.get(t, gid)?, 0)?;
        let matrix = match (self.matrix, fd.matrix) {
            (Some(a), Some(b)) => Some(a.then_inner(&b)),
            (a, b) => a.or(b),
        };
        // The default matrix is 0.001; hmtx is always in 1/upem units.
        if let Some(mut k) = matrix {
            k.0 = k.0.map(|v| v * upem);
            transform(&mut m.out, &k);
        } else if upem != 1000.0 {
            transform(&mut m.out, &Affine::scale(upem / 1000.0, upem / 1000.0));
        }
        Some(m.out)
    }
}

fn transform(segs: &mut [Segment], m: &Affine) {
    let near = |v: f32, w: f32| (v - w).abs() < 1e-4;
    if m.0.iter().zip(Affine::IDENTITY.0).all(|(v, w)| near(*v, w)) {
        return;
    }
    for s in segs {
        *s = match *s {
            Segment::Move(x, y) => {
                let p = m.apply(x, y);
                Segment::Move(p.0, p.1)
            }
            Segment::Line(x, y) => {
                let p = m.apply(x, y);
                Segment::Line(p.0, p.1)
            }
            Segment::Quad(a, b, x, y) => {
                let (p, q) = (m.apply(a, b), m.apply(x, y));
                Segment::Quad(p.0, p.1, q.0, q.1)
            }
            Segment::Cubic(a, b, c, d, x, y) => {
                let (p, q, r) = (m.apply(a, b), m.apply(c, d), m.apply(x, y));
                Segment::Cubic(p.0, p.1, q.0, q.1, r.0, r.1)
            }
        };
    }
}

struct Machine<'a> {
    t: &'a [u8],
    cff: &'a Cff,
    local: Index,
    stack: Vec<f32>,
    transient: [f32; 32],
    out: Vec<Segment>,
    x: f32,
    y: f32,
    stems: usize,
    width_seen: bool,
    /// Inside a component of an accented character.
    nested: bool,
    steps: usize,
}

/// Whether the glyph is finished or the caller should continue.
#[derive(PartialEq, Eq)]
enum Flow {
    Return,
    End,
}

fn bias(count: usize) -> i32 {
    match count {
        0..1240 => 107,
        1240..33900 => 1131,
        _ => 32768,
    }
}

impl Machine<'_> {
    fn pop(&mut self) -> Option<f32> {
        self.stack.pop()
    }

    fn push(&mut self, v: f32) -> Option<()> {
        (self.stack.len() < MAX_STACK).then(|| self.stack.push(v))
    }

    /// Drops the optional leading width operand when `extra` says one exists.
    fn take_width(&mut self, extra: bool) {
        if !self.width_seen {
            self.width_seen = true;
            if extra && !self.stack.is_empty() {
                self.stack.remove(0);
            }
        }
    }

    fn move_by(&mut self, dx: f32, dy: f32) {
        self.x += dx;
        self.y += dy;
        self.out.push(Segment::Move(self.x, self.y));
    }

    fn line(&mut self, dx: f32, dy: f32) -> Option<()> {
        self.started()?;
        self.x += dx;
        self.y += dy;
        self.out.push(Segment::Line(self.x, self.y));
        Some(())
    }

    fn curve(&mut self, d: [f32; 6]) -> Option<()> {
        self.started()?;
        let (a, b) = (self.x + d[0], self.y + d[1]);
        let (c, e) = (a + d[2], b + d[3]);
        (self.x, self.y) = (c + d[4], e + d[5]);
        self.out.push(Segment::Cubic(a, b, c, e, self.x, self.y));
        Some(())
    }

    /// Drawing before the first moveto implies a contour at the origin.
    fn started(&mut self) -> Option<()> {
        if self.out.is_empty() {
            self.out.push(Segment::Move(self.x, self.y));
        }
        Some(())
    }

    fn stem_hints(&mut self) {
        self.take_width(self.stack.len() % 2 == 1);
        self.stems += self.stack.len() / 2;
        self.stack.clear();
    }

    fn call(&mut self, index: Index, depth: usize) -> Option<Flow> {
        let i = self.pop()? as i32 + bias(index.count);
        let code = index.get(self.t, usize::try_from(i).ok()?)?;
        if depth >= MAX_CALLS {
            return None;
        }
        self.run(code, depth + 1)
    }

    fn run(&mut self, code: &[u8], depth: usize) -> Option<Flow> {
        let mut c = Cursor { d: code };
        while let Some(b) = c.u8() {
            self.steps += 1;
            if self.steps > MAX_STEPS {
                return None;
            }
            let v = match b {
                28 => f32::from(c.u16()? as i16),
                32..=246 => f32::from(b) - 139.0,
                247..=250 => (f32::from(b) - 247.0) * 256.0 + f32::from(c.u8()?) + 108.0,
                251..=254 => -(f32::from(b) - 251.0) * 256.0 - f32::from(c.u8()?) - 108.0,
                255 => c.u32()? as i32 as f32 / 65_536.0,
                10 => {
                    if self.call(self.local, depth)? == Flow::End {
                        return Some(Flow::End);
                    }
                    continue;
                }
                29 => {
                    if self.call(self.cff.global, depth)? == Flow::End {
                        return Some(Flow::End);
                    }
                    continue;
                }
                11 => return Some(Flow::Return),
                14 => {
                    self.endchar(depth)?;
                    return Some(Flow::End);
                }
                19 | 20 => {
                    self.stem_hints();
                    c.take(self.stems.div_ceil(8))?;
                    continue;
                }
                12 => {
                    self.escape(c.u8()?)?;
                    continue;
                }
                op => {
                    self.path(op)?;
                    self.stack.clear();
                    continue;
                }
            };
            self.push(v)?;
        }
        Some(Flow::Return)
    }

    /// `endchar`, including the deprecated accented-character form.
    fn endchar(&mut self, depth: usize) -> Option<()> {
        self.take_width(matches!(self.stack.len(), 1 | 5));
        let &[dx, dy, base, accent] = self.stack.as_slice() else {
            return Some(());
        };
        // Components may not themselves be accented characters.
        if std::mem::replace(&mut self.nested, true) {
            return None;
        }
        for (code, x, y) in [(base, 0.0, 0.0), (accent, dx, dy)] {
            let gid = self.standard_glyph(code as usize)?;
            (self.x, self.y, self.stems) = (x, y, 0);
            self.width_seen = false;
            self.stack.clear();
            let charstring = self.cff.charstrings.get(self.t, gid)?;
            self.run(charstring, depth)?;
        }
        Some(())
    }

    /// Glyph for a StandardEncoding code (`seac` components).
    fn standard_glyph(&self, code: usize) -> Option<usize> {
        let sid = match code {
            32..=126 => code - 31,
            161..=175 => code - 65,
            177..=180 => code - 66,
            182..=189 => code - 67,
            191 => 123,
            193..=200 => code - 69,
            202..=203 => code - 70,
            205..=208 => code - 71,
            225 => 138,
            227 => 139,
            232..=235 => code - 92,
            241 => 144,
            245 => 145,
            248..=251 => code - 102,
            _ => return None,
        };
        self.cff.glyph_for_sid(self.t, sid)
    }

    fn path(&mut self, op: u8) -> Option<()> {
        match op {
            1 | 3 | 18 | 23 => {
                self.stem_hints();
                return Some(());
            }
            4 | 22 => {
                self.take_width(self.stack.len() > 1);
                let v = *self.stack.first()?;
                if op == 4 {
                    self.move_by(0.0, v);
                } else {
                    self.move_by(v, 0.0);
                }
                return Some(());
            }
            21 => {
                self.take_width(self.stack.len() > 2);
                let &[dx, dy, ..] = self.stack.as_slice() else {
                    return None;
                };
                self.move_by(dx, dy);
                return Some(());
            }
            _ => {}
        }
        let s = std::mem::take(&mut self.stack);
        match op {
            5 => {
                for p in s.as_chunks::<2>().0 {
                    self.line(p[0], p[1])?;
                }
            }
            6 | 7 => {
                for (i, &v) in s.iter().enumerate() {
                    if (i % 2 == 0) == (op == 6) {
                        self.line(v, 0.0)?;
                    } else {
                        self.line(0.0, v)?;
                    }
                }
            }
            8 => {
                for d in s.as_chunks::<6>().0 {
                    self.curve(*d)?;
                }
            }
            24 => {
                let (curves, line) = s.split_at_checked(s.len().checked_sub(2)?)?;
                for d in curves.as_chunks::<6>().0 {
                    self.curve(*d)?;
                }
                self.line(line[0], line[1])?;
            }
            25 => {
                let (lines, curve) = s.split_at_checked(s.len().checked_sub(6)?)?;
                for p in lines.as_chunks::<2>().0 {
                    self.line(p[0], p[1])?;
                }
                self.curve(curve.try_into().ok()?)?;
            }
            26 | 27 => {
                let (extra, rest) = s.split_at(s.len() % 4 % 2);
                let mut cross = extra.first().copied().unwrap_or(0.0);
                for &[a, b, c, d] in rest.as_chunks::<4>().0 {
                    if op == 26 {
                        self.curve([cross, a, b, c, 0.0, d])?;
                    } else {
                        self.curve([a, cross, b, c, d, 0.0])?;
                    }
                    cross = 0.0;
                }
            }
            30 | 31 => {
                let mut horizontal = op == 31;
                let (chunks, tail) = s.as_chunks::<4>();
                for (i, &[a, b, c, d]) in chunks.iter().enumerate() {
                    // A fifth operand bends the end of the final curve.
                    let last = match tail {
                        [e] if i + 1 == chunks.len() => *e,
                        _ => 0.0,
                    };
                    if horizontal {
                        self.curve([a, 0.0, b, c, last, d])?;
                    } else {
                        self.curve([0.0, a, b, c, d, last])?;
                    }
                    horizontal = !horizontal;
                }
            }
            _ => return None,
        }
        Some(())
    }

    fn flex(&mut self, op: u8) -> Option<()> {
        let s = std::mem::take(&mut self.stack);
        let (a, b) = match (op, s.as_slice()) {
            (34, &[x1, x2, y2, x3, x4, x5, x6, ..]) => {
                ([x1, 0.0, x2, y2, x3, 0.0], [x4, 0.0, x5, -y2, x6, 0.0])
            }
            (35, &[a, b, c, d, e, f, g, h, i, j, k, l, ..]) => {
                ([a, b, c, d, e, f], [g, h, i, j, k, l])
            }
            (36, &[x1, y1, x2, y2, x3, x4, x5, y5, x6, ..]) => (
                [x1, y1, x2, y2, x3, 0.0],
                [x4, 0.0, x5, y5, x6, -(y1 + y2 + y5)],
            ),
            (37, &[a, b, c, d, e, f, g, h, i, j, last, ..]) => {
                let (dx, dy) = (a + c + e + g + i, b + d + f + h + j);
                let end = if dx.abs() > dy.abs() {
                    (last, -dy)
                } else {
                    (-dx, last)
                };
                ([a, b, c, d, e, f], [g, h, i, j, end.0, end.1])
            }
            _ => return None,
        };
        self.curve(a)?;
        self.curve(b)
    }

    /// Two-byte operators: flex and arithmetic.
    fn escape(&mut self, op: u8) -> Option<()> {
        match op {
            34..=37 => self.flex(op),
            9 => {
                let a = self.pop()?;
                self.push(a.abs())
            }
            14 => {
                let a = self.pop()?;
                self.push(-a)
            }
            5 => {
                let a = self.pop()?;
                self.push(f32::from(a == 0.0))
            }
            26 => {
                let a = self.pop()?;
                self.push(a.max(0.0).sqrt())
            }
            3 | 4 | 10 | 11 | 12 | 15 | 24 => {
                let (b, a) = (self.pop()?, self.pop()?);
                self.push(match op {
                    3 => f32::from(a != 0.0 && b != 0.0),
                    4 => f32::from(a != 0.0 || b != 0.0),
                    10 => a + b,
                    11 => a - b,
                    12 if b == 0.0 => return None,
                    12 => a / b,
                    15 => f32::from(a == b),
                    _ => a * b,
                })
            }
            18 => self.pop().map(|_| ()),
            20 => {
                let (i, v) = (self.pop()?, self.pop()?);
                *self.transient.get_mut(i as usize)? = v;
                Some(())
            }
            21 => {
                let i = self.pop()?;
                self.push(*self.transient.get(i as usize)?)
            }
            22 => {
                let (v2, v1, s2, s1) = (self.pop()?, self.pop()?, self.pop()?, self.pop()?);
                self.push(if v1 <= v2 { s1 } else { s2 })
            }
            // `random`: any constant in (0, 1] is conforming and deterministic.
            23 => self.push(0.5),
            27 => self.push(*self.stack.last()?),
            28 => {
                let n = self.stack.len();
                self.stack.get_mut(n.checked_sub(2)?..)?.swap(0, 1);
                Some(())
            }
            29 => {
                let i = self.pop()?.max(0.0) as usize;
                let at = self.stack.len().checked_sub(1)?.checked_sub(i)?;
                self.push(self.stack[at])
            }
            30 => {
                let (j, n) = (self.pop()? as i32, self.pop()?.max(0.0) as usize);
                let at = self.stack.len().checked_sub(n)?;
                if n > 0 {
                    self.stack[at..].rotate_right(j.rem_euclid(n as i32) as usize);
                }
                Some(())
            }
            // `dotsection` and reserved operators clear the stack.
            _ => {
                self.stack.clear();
                Some(())
            }
        }
    }
}
