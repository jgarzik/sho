//! Glyph outline wire format: one 64-bit word per point.
//!
//! `verb:3 | x:30 | y:30`, coordinates in signed 1/64 font units, y up.

/// Point role. A quadratic is `QuadCtrl, CurveTo`; a cubic is
/// `CubicCtrl, CubicCtrl, CurveTo`. Every contour starts with `Move` and is
/// closed implicitly.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum Verb {
    Move = 0,
    Line = 1,
    QuadCtrl = 2,
    CubicCtrl = 3,
    CurveTo = 4,
}

/// Outline segment with coordinates in font units.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Segment {
    Move(f32, f32),
    Line(f32, f32),
    Quad(f32, f32, f32, f32),
    Cubic(f32, f32, f32, f32, f32, f32),
}

const COORD_MAX: f32 = (1 << 29) as f32 - 64.0;

fn fixed(v: f32) -> u64 {
    // NaN casts to 0; everything else saturates into 30 signed bits.
    let n = (v * 64.0).round().clamp(-COORD_MAX, COORD_MAX) as i32;
    u64::from(n as u32 & 0x3FFF_FFFF)
}

fn float(bits: u64) -> f32 {
    let n = ((bits as u32 & 0x3FFF_FFFF) << 2) as i32 >> 2;
    n as f32 / 64.0
}

fn point(verb: Verb, x: f32, y: f32) -> u64 {
    verb as u64 | (fixed(x) << 3) | (fixed(y) << 33)
}

/// Appends `seg` to `out`.
pub fn push(out: &mut Vec<u64>, seg: Segment) {
    match seg {
        Segment::Move(x, y) => out.push(point(Verb::Move, x, y)),
        Segment::Line(x, y) => out.push(point(Verb::Line, x, y)),
        Segment::Quad(a, b, x, y) => {
            out.extend([point(Verb::QuadCtrl, a, b), point(Verb::CurveTo, x, y)]);
        }
        Segment::Cubic(a, b, c, d, x, y) => out.extend([
            point(Verb::CubicCtrl, a, b),
            point(Verb::CubicCtrl, c, d),
            point(Verb::CurveTo, x, y),
        ]),
    }
}

/// Decodes words into segments, or `None` if the verb sequence is malformed.
pub fn decode(words: &[u64]) -> Option<Vec<Segment>> {
    let mut out = Vec::with_capacity(words.len());
    let mut it = words.iter().map(|w| (w & 7, float(w >> 3), float(w >> 33)));
    while let Some((verb, x, y)) = it.next() {
        if verb != Verb::Move as u64 && out.is_empty() {
            return None;
        }
        let mut expect = |want: Verb| it.next().filter(|p| p.0 == want as u64);
        out.push(match verb {
            0 => Segment::Move(x, y),
            1 => Segment::Line(x, y),
            2 => {
                let (_, ex, ey) = expect(Verb::CurveTo)?;
                Segment::Quad(x, y, ex, ey)
            }
            3 => {
                let (_, cx, cy) = expect(Verb::CubicCtrl)?;
                let (_, ex, ey) = expect(Verb::CurveTo)?;
                Segment::Cubic(x, y, cx, cy, ex, ey)
            }
            _ => return None,
        });
    }
    Some(out)
}

#[cfg(test)]
mod tests {
    use super::{Segment, decode, push};

    #[test]
    fn outline_roundtrips_and_rejects_malformed_verbs() {
        let segs = [
            Segment::Move(-5.5, 1000.0),
            Segment::Line(0.25, -32768.0),
            Segment::Quad(1.0, 2.0, 3.0, 4.0),
            Segment::Cubic(1.0, 2.0, 3.0, 4.0, 5.0, 6.0),
        ];
        let mut words = Vec::new();
        for s in segs {
            push(&mut words, s);
        }
        assert_eq!(decode(&words).unwrap(), segs);
        assert!(decode(&words[1..]).is_none(), "must start with Move");
        assert!(decode(&words[..words.len() - 1]).is_none(), "truncated");
        assert!(decode(&[7]).is_none());
        push(&mut words, Segment::Line(f32::NAN, f32::INFINITY));
        assert!(decode(&words).is_some());
    }
}
