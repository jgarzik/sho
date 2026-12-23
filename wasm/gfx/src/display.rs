//! Display list wire format produced by `layout` and consumed by `raster`.
//!
//! Commands are little-endian: a `u32` tag, then fixed `f32`/`u32`/`i64`
//! fields, then any counted payload. Coordinates are CSS pixels. [`Reader`]
//! validates tags, counts, finiteness, and scope nesting, so the rasterizer
//! can trust every [`Command`] it receives.

use crate::color::Color;
use crate::geom::{Affine, Rect};

/// Largest accepted display list.
pub const MAX_BYTES: usize = 64 << 20;
/// Deepest accepted nesting of clips, layers, and transforms.
pub const MAX_DEPTH: usize = 256;
/// Most color stops in one gradient.
pub const MAX_STOPS: usize = 64;

/// Corner radii as `[tl.x, tl.y, tr.x, tr.y, br.x, br.y, bl.x, bl.y]`.
pub type Radii = [f32; 8];

/// Border line style that survives to paint time.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[repr(u32)]
pub enum LineStyle {
    #[default]
    None = 0,
    Solid = 1,
    Dashed = 2,
    Dotted = 3,
    Double = 4,
    Groove = 5,
    Ridge = 6,
    Inset = 7,
    Outset = 8,
}

impl LineStyle {
    pub const fn from_u32(v: u32) -> Option<Self> {
        Some(match v {
            0 => Self::None,
            1 => Self::Solid,
            2 => Self::Dashed,
            3 => Self::Dotted,
            4 => Self::Double,
            5 => Self::Groove,
            6 => Self::Ridge,
            7 => Self::Inset,
            8 => Self::Outset,
            _ => return None,
        })
    }
}

/// Glyph positioned at its baseline origin in CSS pixels.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PlacedGlyph {
    pub gid: u16,
    pub x: f32,
    pub y: f32,
}

/// Synthesize a bold face by emboldening outlines.
pub const SYNTH_BOLD: u32 = 1;
/// Synthesize an oblique face by shearing outlines.
pub const SYNTH_OBLIQUE: u32 = 2;

/// One paint operation.
#[derive(Clone, Debug, PartialEq)]
pub enum Command {
    /// Solid rounded rectangle.
    Fill {
        rect: Rect,
        radii: Radii,
        color: Color,
    },
    /// Border ring between `rect` and `rect` inset by `widths`; per-side arrays
    /// are ordered top, right, bottom, left.
    Border {
        rect: Rect,
        radii: Radii,
        widths: [f32; 4],
        colors: [Color; 4],
        styles: [LineStyle; 4],
    },
    /// Linear gradient from `p0` to `p1` filling a rounded rectangle.
    Gradient {
        rect: Rect,
        radii: Radii,
        p0: (f32, f32),
        p1: (f32, f32),
        stops: Vec<(f32, Color)>,
    },
    /// Blurred rounded-rectangle shadow. `rect` already includes offset and
    /// spread. Outer shadows paint only outside `hole`; inset shadows only
    /// inside it.
    Shadow {
        rect: Rect,
        radii: Radii,
        hole: Rect,
        hole_radii: Radii,
        blur: f32,
        inset: bool,
        color: Color,
    },
    /// Glyph run in font `font` (a `font` module handle).
    Glyphs {
        font: i64,
        size: f32,
        synth: u32,
        color: Color,
        glyphs: Vec<PlacedGlyph>,
    },
    /// The `src` region of image `image` (in image pixels) scaled into `dst`.
    Image {
        image: i64,
        src: Rect,
        dst: Rect,
    },
    PushClip {
        rect: Rect,
        radii: Radii,
    },
    PushLayer {
        opacity: f32,
    },
    PushTransform(Affine),
    /// Closes the most recent push.
    Pop,
}

/// Appends encoded commands to a byte buffer.
#[derive(Default, Debug)]
pub struct Writer {
    pub bytes: Vec<u8>,
    /// The command being written holds a number the reader rejects.
    bad: bool,
}

impl Writer {
    fn u32(&mut self, v: u32) {
        self.bytes.extend_from_slice(&v.to_le_bytes());
    }

    fn i64(&mut self, v: i64) {
        self.bytes.extend_from_slice(&v.to_le_bytes());
    }

    fn floats(&mut self, vs: &[f32]) {
        for v in vs {
            self.bad |= !v.is_finite();
            self.bytes.extend_from_slice(&v.to_le_bytes());
        }
    }

    fn rect(&mut self, r: &Rect) {
        self.floats(&[r.x, r.y, r.w, r.h]);
    }

    /// Appends `cmd`, or returns false and appends nothing when it holds a
    /// number that is not finite, which no reader accepts.
    pub fn push(&mut self, cmd: &Command) -> bool {
        let start = self.bytes.len();
        self.bad = false;
        match cmd {
            Command::Pop => self.u32(0),
            Command::Fill { rect, radii, color } => {
                self.u32(1);
                self.rect(rect);
                self.floats(radii);
                self.u32(color.0);
            }
            Command::Border {
                rect,
                radii,
                widths,
                colors,
                styles,
            } => {
                self.u32(2);
                self.rect(rect);
                self.floats(radii);
                self.floats(widths);
                for c in colors {
                    self.u32(c.0);
                }
                for s in styles {
                    self.u32(*s as u32);
                }
            }
            Command::Gradient {
                rect,
                radii,
                p0,
                p1,
                stops,
            } => {
                self.u32(3);
                self.rect(rect);
                self.floats(radii);
                self.floats(&[p0.0, p0.1, p1.0, p1.1]);
                self.u32(stops.len() as u32);
                for (at, color) in stops {
                    self.floats(&[*at]);
                    self.u32(color.0);
                }
            }
            Command::Shadow {
                rect,
                radii,
                hole,
                hole_radii,
                blur,
                inset,
                color,
            } => {
                self.u32(4);
                self.rect(rect);
                self.floats(radii);
                self.rect(hole);
                self.floats(hole_radii);
                self.floats(&[*blur]);
                self.u32(u32::from(*inset));
                self.u32(color.0);
            }
            Command::Glyphs {
                font,
                size,
                synth,
                color,
                glyphs,
            } => {
                self.u32(5);
                self.i64(*font);
                self.floats(&[*size]);
                self.u32(*synth);
                self.u32(color.0);
                self.u32(glyphs.len() as u32);
                for g in glyphs {
                    self.u32(u32::from(g.gid));
                    self.floats(&[g.x, g.y]);
                }
            }
            Command::Image { image, src, dst } => {
                self.u32(6);
                self.i64(*image);
                self.rect(src);
                self.rect(dst);
            }
            Command::PushClip { rect, radii } => {
                self.u32(7);
                self.rect(rect);
                self.floats(radii);
            }
            Command::PushLayer { opacity } => {
                self.u32(8);
                self.floats(&[*opacity]);
            }
            Command::PushTransform(m) => {
                self.u32(9);
                self.floats(&m.0);
            }
        }
        if self.bad {
            self.bytes.truncate(start);
        }
        !self.bad
    }
}

/// Validating decoder. Iteration ends after the first error.
pub struct Reader<'a> {
    src: &'a [u8],
    depth: usize,
    failed: bool,
}

/// Malformed display list.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Malformed;

impl<'a> Reader<'a> {
    pub const fn new(src: &'a [u8]) -> Self {
        Self {
            src,
            depth: 0,
            failed: false,
        }
    }

    fn word(&mut self) -> Result<[u8; 4], Malformed> {
        let (head, tail) = self.src.split_first_chunk::<4>().ok_or(Malformed)?;
        self.src = tail;
        Ok(*head)
    }

    fn u32(&mut self) -> Result<u32, Malformed> {
        self.word().map(u32::from_le_bytes)
    }

    fn i64(&mut self) -> Result<i64, Malformed> {
        let (head, tail) = self.src.split_first_chunk::<8>().ok_or(Malformed)?;
        self.src = tail;
        Ok(i64::from_le_bytes(*head))
    }

    fn float(&mut self) -> Result<f32, Malformed> {
        let v = f32::from_le_bytes(self.word()?);
        if v.is_finite() { Ok(v) } else { Err(Malformed) }
    }

    fn floats<const N: usize>(&mut self) -> Result<[f32; N], Malformed> {
        let mut out = [0.0; N];
        for v in &mut out {
            *v = self.float()?;
        }
        Ok(out)
    }

    fn rect(&mut self) -> Result<Rect, Malformed> {
        let [x, y, w, h] = self.floats()?;
        Ok(Rect::new(x, y, w, h))
    }

    fn color(&mut self) -> Result<Color, Malformed> {
        self.u32().map(Color)
    }

    /// Reads an element count whose payload must fit in the remaining input.
    fn count(&mut self, elem_bytes: usize) -> Result<usize, Malformed> {
        let n = self.u32()? as usize;
        if n > self.src.len() / elem_bytes {
            return Err(Malformed);
        }
        Ok(n)
    }

    fn enter(&mut self, cmd: Command) -> Result<Command, Malformed> {
        self.depth += 1;
        if self.depth > MAX_DEPTH {
            return Err(Malformed);
        }
        Ok(cmd)
    }

    fn command(&mut self) -> Result<Command, Malformed> {
        Ok(match self.u32()? {
            0 => {
                self.depth = self.depth.checked_sub(1).ok_or(Malformed)?;
                Command::Pop
            }
            1 => Command::Fill {
                rect: self.rect()?,
                radii: self.floats()?,
                color: self.color()?,
            },
            2 => {
                let (rect, radii, widths) = (self.rect()?, self.floats()?, self.floats()?);
                let mut colors = [Color::TRANSPARENT; 4];
                for c in &mut colors {
                    *c = self.color()?;
                }
                let mut styles = [LineStyle::None; 4];
                for s in &mut styles {
                    *s = LineStyle::from_u32(self.u32()?).ok_or(Malformed)?;
                }
                Command::Border {
                    rect,
                    radii,
                    widths,
                    colors,
                    styles,
                }
            }
            3 => {
                let (rect, radii, [a, b, c, d]) = (self.rect()?, self.floats()?, self.floats()?);
                let n = self.count(8)?;
                if !(2..=MAX_STOPS).contains(&n) {
                    return Err(Malformed);
                }
                let mut stops = Vec::with_capacity(n);
                for _ in 0..n {
                    stops.push((self.float()?, self.color()?));
                }
                Command::Gradient {
                    rect,
                    radii,
                    p0: (a, b),
                    p1: (c, d),
                    stops,
                }
            }
            4 => Command::Shadow {
                rect: self.rect()?,
                radii: self.floats()?,
                hole: self.rect()?,
                hole_radii: self.floats()?,
                blur: self.float()?,
                inset: self.u32()? != 0,
                color: self.color()?,
            },
            5 => {
                let (font, size, synth) = (self.i64()?, self.float()?, self.u32()?);
                let color = self.color()?;
                let n = self.count(12)?;
                let mut glyphs = Vec::with_capacity(n);
                for _ in 0..n {
                    glyphs.push(PlacedGlyph {
                        gid: u16::try_from(self.u32()?).map_err(|_| Malformed)?,
                        x: self.float()?,
                        y: self.float()?,
                    });
                }
                Command::Glyphs {
                    font,
                    size,
                    synth,
                    color,
                    glyphs,
                }
            }
            6 => Command::Image {
                image: self.i64()?,
                src: self.rect()?,
                dst: self.rect()?,
            },
            7 => {
                let cmd = Command::PushClip {
                    rect: self.rect()?,
                    radii: self.floats()?,
                };
                self.enter(cmd)?
            }
            8 => {
                let opacity = self.float()?;
                self.enter(Command::PushLayer { opacity })?
            }
            9 => {
                let m = Affine(self.floats()?);
                self.enter(Command::PushTransform(m))?
            }
            _ => return Err(Malformed),
        })
    }
}

impl Iterator for Reader<'_> {
    type Item = Result<Command, Malformed>;

    fn next(&mut self) -> Option<Self::Item> {
        if self.failed {
            return None;
        }
        if self.src.is_empty() {
            self.failed = true;
            // Unclosed scopes are malformed.
            return (self.depth != 0).then_some(Err(Malformed));
        }
        let res = self.command();
        self.failed = res.is_err();
        Some(res)
    }
}

#[cfg(test)]
mod tests {
    use super::{Command, LineStyle, MAX_DEPTH, Malformed, PlacedGlyph, Reader, Writer};
    use crate::color::Color;
    use crate::geom::{Affine, Rect};

    fn samples() -> Vec<Command> {
        let rect = Rect::new(1.0, 2.0, 3.0, 4.0);
        let radii = [1.0; 8];
        let color = Color::rgba(1, 2, 3, 4);
        vec![
            Command::PushClip { rect, radii },
            Command::PushLayer { opacity: 0.5 },
            Command::PushTransform(Affine::translate(1.0, 2.0)),
            Command::Fill { rect, radii, color },
            Command::Border {
                rect,
                radii,
                widths: [1.0, 2.0, 3.0, 4.0],
                colors: [color; 4],
                styles: [
                    LineStyle::Solid,
                    LineStyle::Dashed,
                    LineStyle::None,
                    LineStyle::Outset,
                ],
            },
            Command::Gradient {
                rect,
                radii,
                p0: (0.0, 0.0),
                p1: (1.0, 1.0),
                stops: vec![(0.0, color), (1.0, color)],
            },
            Command::Shadow {
                rect,
                radii,
                hole: rect,
                hole_radii: radii,
                blur: 3.0,
                inset: true,
                color,
            },
            Command::Glyphs {
                font: 1 << 32,
                size: 16.0,
                synth: 1,
                color,
                glyphs: vec![PlacedGlyph {
                    gid: 7,
                    x: 1.5,
                    y: 2.5,
                }],
            },
            Command::Image {
                image: 5,
                src: rect,
                dst: rect,
            },
            Command::Pop,
            Command::Pop,
            Command::Pop,
        ]
    }

    fn encode(cmds: &[Command]) -> Vec<u8> {
        let mut w = Writer::default();
        assert!(cmds.iter().all(|c| w.push(c)));
        w.bytes
    }

    #[test]
    fn every_command_roundtrips_and_truncation_is_malformed() {
        let bytes = encode(&samples());
        let got: Result<Vec<_>, _> = Reader::new(&bytes).collect();
        assert_eq!(got.unwrap(), samples());
        for cut in 1..bytes.len() {
            assert!(
                Reader::new(&bytes[..cut]).any(|c| c == Err(Malformed)),
                "cut at {cut}"
            );
        }
    }

    #[test]
    fn hostile_nesting_counts_and_floats_are_rejected() {
        let bad = |bytes: &[u8]| Reader::new(bytes).last() == Some(Err(Malformed));
        assert!(bad(&encode(&[Command::Pop])));
        assert!(bad(&encode(&vec![
            Command::PushLayer { opacity: 1.0 };
            MAX_DEPTH + 1
        ])));
        // The writer refuses such a number, so patch one in.
        let mut layer = encode(&[Command::PushLayer { opacity: 1.0 }, Command::Pop]);
        layer[4..8].copy_from_slice(&f32::NAN.to_le_bytes());
        assert!(bad(&layer));
        // A glyph count far beyond the payload must not preallocate.
        let mut glyphs = encode(&samples()[7..8]);
        let at = glyphs.len() - 16;
        glyphs[at..at + 4].copy_from_slice(&u32::MAX.to_le_bytes());
        assert!(bad(&glyphs));
        assert!(bad(&[99, 0, 0, 0]));
    }

    #[test]
    fn commands_with_numbers_that_are_not_finite_are_not_written() {
        let mut w = Writer::default();
        let fill = |x: f32| Command::Fill {
            rect: Rect::new(x, 0.0, 1.0, 1.0),
            radii: [0.0; 8],
            color: Color(0),
        };
        assert!(w.push(&fill(1.0)));
        let len = w.bytes.len();
        for x in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
            assert!(!w.push(&fill(x)));
            assert!(!w.push(&Command::PushLayer { opacity: x }));
            assert_eq!(w.bytes.len(), len);
        }
        assert!(w.push(&Command::Pop), "the writer recovers");
        assert_eq!(Reader::new(&w.bytes[..len]).count(), 1);
    }
}
