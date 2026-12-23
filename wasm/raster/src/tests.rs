//! Whole-pipeline invariants: tiling, budgets, and hostile input.

use sho_gfx::color::Color;
use sho_gfx::display::{Command, LineStyle, PlacedGlyph, SYNTH_BOLD, SYNTH_OBLIQUE, Writer};
use sho_gfx::geom::{Affine, Rect};
use sho_gfx::outline::Segment;
use sho_guest::dom_client::DomError;

use crate::{Frame, OutlineSource, Raster, Tile};

const FONT: i64 = 1 << 32;

/// Synthetic 1000-unit font: glyph 1 is a ring with curved corners, glyph 2 a
/// cubic blob, glyph 3 far larger than its em, glyph 4 blank.
struct TestFont;

impl OutlineSource for TestFont {
    fn units_per_em(&mut self, font: i64) -> Option<f32> {
        (font == FONT).then_some(1000.0)
    }

    fn outline(&mut self, _: i64, gid: u16) -> Option<Vec<Segment>> {
        use Segment::{Cubic, Line, Move, Quad};
        Some(match gid {
            1 => vec![
                Move(50.0, 0.0),
                Line(500.0, 0.0),
                Quad(700.0, 0.0, 700.0, 350.0),
                Quad(700.0, 700.0, 400.0, 700.0),
                Line(50.0, 700.0),
                Move(200.0, 150.0),
                Line(200.0, 550.0),
                Line(500.0, 550.0),
                Line(500.0, 150.0),
            ],
            2 => vec![
                Move(0.0, 0.0),
                Cubic(200.0, 900.0, 700.0, -300.0, 600.0, 700.0),
                Line(610.0, 20.0),
            ],
            3 => vec![Move(-9e4, -9e4), Line(9e4, -8e4), Line(0.0, 9e4)],
            4 => vec![],
            _ => return None,
        })
    }
}

fn encode(cmds: &[Command]) -> Vec<u8> {
    let mut w = Writer::default();
    assert!(cmds.iter().all(|c| w.push(c)));
    w.bytes
}

fn tile(x: i32, y: i32, width: i32, height: i32, scale: f32) -> Tile {
    Tile {
        x,
        y,
        width,
        height,
        scale,
        background: Color::WHITE,
    }
}

fn raster() -> (Raster, i64) {
    let mut r = Raster::default();
    let px: Vec<u8> = (0..40 * 30)
        .flat_map(|i: u32| {
            [
                (i * 7) as u8,
                (i % 40 * 6) as u8,
                (i / 40 * 8) as u8,
                255 - (i % 97) as u8,
            ]
        })
        .collect();
    let image = r.add_image(40, 30, &px).unwrap();
    (r, image)
}

fn text(size: f32, synth: u32, x: f32, y: f32) -> Command {
    Command::Glyphs {
        font: FONT,
        size,
        synth,
        color: Color::rgba(20, 40, 160, 230),
        glyphs: (0..12)
            .map(|i| PlacedGlyph {
                gid: 1 + i % 2,
                x: x + f32::from(i) * size * 0.73,
                y,
            })
            .collect(),
    }
}

/// Exercises every command, paint, and scope at awkward fractional positions.
fn scene(image: i64) -> Vec<Command> {
    let red = Color::rgba(220, 30, 40, 255);
    let teal = Color::rgba(0, 128, 128, 140);
    let styles = [
        LineStyle::Solid,
        LineStyle::Dashed,
        LineStyle::Dotted,
        LineStyle::Double,
        LineStyle::Groove,
        LineStyle::Ridge,
        LineStyle::Inset,
        LineStyle::Outset,
    ];
    let mut out = vec![
        Command::Gradient {
            rect: Rect::new(3.3, 4.7, 180.0, 120.0),
            radii: [30.0, 20.0, 5.0, 5.0, 60.0, 60.0, 0.0, 0.0],
            p0: (0.0, 10.0),
            p1: (170.0, 90.0),
            stops: vec![(0.0, red), (0.4, Color::TRANSPARENT), (1.0, teal)],
        },
        Command::Shadow {
            rect: Rect::new(40.5, 30.25, 90.0, 60.0),
            radii: [14.0; 8],
            hole: Rect::new(36.0, 26.0, 90.0, 60.0),
            hole_radii: [10.0; 8],
            blur: 17.0,
            inset: false,
            color: Color::rgba(0, 0, 0, 180),
        },
        Command::Shadow {
            rect: Rect::new(150.0, 40.0, 70.0, 50.0),
            radii: [6.0, 9.0, 0.0, 0.0, 20.0, 20.0, 3.0, 3.0],
            hole: Rect::new(145.0, 35.0, 80.0, 60.0),
            hole_radii: [12.0; 8],
            blur: 9.0,
            inset: true,
            color: red,
        },
        Command::PushClip {
            rect: Rect::new(10.2, 60.6, 200.0, 90.0),
            radii: [25.0; 8],
        },
        Command::PushLayer { opacity: 0.6 },
        Command::Fill {
            rect: Rect::new(0.0, 70.0, 300.0, 33.3),
            radii: [0.0; 8],
            color: teal,
        },
        Command::Image {
            image,
            src: Rect::new(0.0, 0.0, 40.0, 30.0),
            dst: Rect::new(20.4, 65.5, 91.0, 71.0),
        },
        Command::Image {
            image,
            src: Rect::new(3.0, 2.0, 33.0, 27.0),
            dst: Rect::new(120.0, 80.0, 11.0, 9.5),
        },
        Command::Pop,
        Command::Pop,
        Command::PushTransform(Affine([0.94, 0.34, -0.34, 0.94, 60.0, -20.0])),
        text(22.0, SYNTH_BOLD, 90.0, 60.0),
        Command::Image {
            image,
            src: Rect::new(0.0, 0.0, 40.0, 30.0),
            dst: Rect::new(150.0, 70.0, 13.0, 9.0),
        },
        Command::Shadow {
            rect: Rect::new(100.0, 100.0, 50.0, 30.0),
            radii: [8.0; 8],
            hole: Rect::default(),
            hole_radii: [0.0; 8],
            blur: 6.0,
            inset: false,
            color: teal,
        },
        Command::Pop,
        text(13.0, 0, 5.3, 140.6),
        text(31.0, SYNTH_BOLD | SYNTH_OBLIQUE, 5.3, 175.2),
        text(300.0, 0, -100.0, 200.0),
    ];
    for (i, pair) in styles.windows(2).enumerate() {
        let c = |k: usize| [red, teal, Color::BLACK, Color::WHITE][(i + k) % 4];
        out.push(Command::Border {
            rect: Rect::new(6.0 + 33.7 * i as f32, 150.3, 31.0, 28.0),
            radii: [i as f32 * 2.0; 8],
            widths: [3.0, 5.0, 4.0, 2.5],
            colors: [c(0), c(1), c(0), c(2)],
            styles: [pair[0], pair[1], pair[1], pair[0]],
        });
    }
    out
}

fn render(r: &mut Raster, list: &[u8], t: &Tile) -> Frame {
    r.render(list, &mut TestFont, t).unwrap()
}

#[test]
fn tiles_from_fresh_instances_are_byte_identical_to_a_full_render() {
    let (mut r, image) = raster();
    let list = encode(&scene(image));
    for scale in [1.0f32, 1.5, 0.37] {
        for background in [Color::WHITE, Color::TRANSPARENT] {
            let (w, h) = ((250.0 * scale) as i32, (200.0 * scale) as i32);
            let with = |x, y, w, h| Tile {
                background,
                ..tile(x, y, w, h, scale)
            };
            let full = render(&mut r, &list, &with(0, 0, w, h));
            for (tw, th) in [(64, 64), (17, 41), (w, 1), (1, h), (97, 7)] {
                for y in (0..h).step_by(th as usize) {
                    let (mut fresh, _) = raster();
                    for x in (0..w).step_by(tw as usize) {
                        let (cw, ch) = (tw.min(w - x), th.min(h - y));
                        let part = render(&mut fresh, &list, &with(x, y, cw, ch));
                        for dy in 0..ch as usize {
                            let at = ((y as usize + dy) * w as usize + x as usize) * 4;
                            let row = cw as usize * 4;
                            assert!(
                                part.pixels[dy * row..(dy + 1) * row] == full.pixels[at..at + row],
                                "scale {scale} tile {x},{y} {tw}x{th} row {dy}"
                            );
                        }
                    }
                }
            }
        }
    }
}

fn pixel(f: &Frame, x: usize, y: usize) -> [u8; 4] {
    let at = (y * f.width + x) * 4;
    [
        f.pixels[at],
        f.pixels[at + 1],
        f.pixels[at + 2],
        f.pixels[at + 3],
    ]
}

#[test]
fn group_opacity_and_clip_apply_once_to_overlapping_content() {
    let fill = |x: f32| Command::Fill {
        rect: Rect::new(x, 0.0, 6.0, 10.0),
        radii: [0.0; 8],
        color: Color::BLACK,
    };
    let list = encode(&[
        Command::PushClip {
            rect: Rect::new(0.0, 0.5, 10.0, 9.5),
            radii: [0.0; 8],
        },
        Command::PushLayer { opacity: 0.5 },
        fill(0.0),
        fill(4.0),
        Command::Pop,
        Command::Pop,
    ]);
    let f = render(&mut Raster::default(), &list, &tile(0, 0, 10, 10, 1.0));
    assert_eq!(pixel(&f, 2, 5), pixel(&f, 5, 5), "overlap is not darker");
    assert_eq!(pixel(&f, 5, 5), [127, 127, 127, 255]);
    assert_eq!(
        pixel(&f, 5, 0),
        [191, 191, 191, 255],
        "half-covered clip row"
    );
}

#[test]
fn differently_colored_sides_join_without_seams() {
    let (red, blue) = (Color::rgba(255, 0, 0, 255), Color::rgba(0, 0, 255, 255));
    let list = encode(&[Command::Border {
        rect: Rect::new(0.0, 0.0, 40.0, 40.0),
        radii: [12.0; 8],
        widths: [8.0, 5.0, 8.0, 8.0],
        colors: [red, blue, red, blue],
        styles: [LineStyle::Solid; 4],
    }]);
    let f = render(&mut Raster::default(), &list, &tile(0, 0, 40, 40, 1.0));
    // On the mitre the two colors mix with no background showing through.
    for i in 5..9 {
        let [r, g, b, _] = pixel(&f, i, i);
        assert_eq!(
            (g, u16::from(r) + u16::from(b)),
            (0, 255 + u16::from(r == 128)),
            "at {i}"
        );
    }
    assert_eq!(pixel(&f, 0, 0), [255; 4], "outside the rounded corner");
    assert_eq!(pixel(&f, 20, 20), [255; 4], "inside the ring");
}

#[test]
fn unknown_handles_are_counted_not_fatal() {
    let (mut r, image) = raster();
    r.free_image(image).unwrap();
    assert_eq!(r.free_image(image), Err(DomError::Stale));
    assert_eq!(r.live_images(), 0);
    let mut cmds = vec![text(20.0, 0, 5.0, 20.0)];
    let rect = Rect::new(0.0, 0.0, 9.0, 9.0);
    cmds.push(Command::Image {
        image,
        src: rect,
        dst: rect,
    });
    for (font, gid) in [(FONT + 1, 1), (FONT, 999), (FONT, 4)] {
        cmds.push(Command::Glyphs {
            font,
            size: 10.0,
            synth: 0,
            color: Color::BLACK,
            glyphs: vec![PlacedGlyph {
                gid,
                x: 1.0,
                y: 9.0,
            }],
        });
    }
    let f = render(&mut r, &encode(&cmds), &tile(0, 0, 50, 50, 1.0));
    assert_eq!(f.missing, 3, "image, font, glyph; a blank glyph is fine");
}

#[test]
fn budgets_and_invalid_tiles_fail_cleanly() {
    let mut r = Raster::default();
    let mut go =
        |list: &[Command], t: Tile| r.render(&encode(list), &mut TestFont, &t).map(|f| f.width);
    for t in [
        tile(0, 0, 0, 5, 1.0),
        tile(0, 0, 5, -1, 1.0),
        tile(0, 0, 5, 5, 0.0),
        tile(0, 0, 5, 5, f32::NAN),
        tile(i32::MIN, 0, 5, 5, 1.0),
    ] {
        assert_eq!(go(&[], t), Err(DomError::Invalid), "{t:?}");
    }
    assert_eq!(
        go(&[], tile(0, 0, i32::MAX, i32::MAX, 1.0)),
        Err(DomError::Limit)
    );

    let big = tile(0, 0, 4096, 4096, 1.0);
    let everything = Rect::new(-1e9, -1e9, 2e9, 2e9);
    let clip = Command::PushClip {
        rect: Rect::new(0.5, 0.5, 4090.0, 4090.0),
        radii: [9.0; 8],
    };
    let mut nested = vec![clip; 60];
    nested.extend(vec![Command::Pop; 60]);
    assert_eq!(go(&nested, big), Err(DomError::Limit), "scratch memory");

    let shadow = Command::Shadow {
        rect: everything,
        radii: [500.0; 8],
        hole: Rect::default(),
        hole_radii: [0.0; 8],
        blur: 1e6,
        inset: false,
        color: Color::BLACK,
    };
    assert_eq!(go(&vec![shadow; 100], big), Err(DomError::Limit), "work");
    assert_eq!(r.add_image(2, 2, &[0; 9]), Err(DomError::Invalid));
}

#[test]
fn mutated_display_lists_never_panic() {
    let (mut r, image) = raster();
    let base = encode(&scene(image));
    let mut seed = 0x1234_5678_9ABC_DEF1_u64;
    let mut next = || {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        seed
    };
    let extremes = [
        0.0f32,
        -0.0,
        1e-40,
        -1.0,
        1e-6,
        3e9,
        -3e9,
        f32::MAX,
        f32::MIN,
        0.5,
    ];
    let mut rendered = 0;
    for round in 0..3_000 {
        let mut list = base.clone();
        for _ in 0..1 + next() % 6 {
            let at = (next() as usize % (list.len() / 4)) * 4;
            let word = if next() % 4 == 0 {
                next() as u32
            } else {
                extremes[next() as usize % extremes.len()].to_bits()
            };
            list[at..at + 4].copy_from_slice(&word.to_le_bytes());
        }
        let t = tile(
            next() as i32 % 100,
            next() as i32 % 100,
            48,
            40,
            1.0 + (round % 3) as f32,
        );
        match r.render(&list, &mut TestFont, &t) {
            Ok(f) => {
                rendered += 1;
                assert_eq!(f.pixels.len(), 48 * 40 * 4);
                assert!(f.pixels.as_chunks::<4>().0.iter().all(|p| p[3] == 255));
            }
            Err(e) => assert!(matches!(e, DomError::Invalid | DomError::Limit)),
        }
    }
    assert!(rendered > 1_000, "only {rendered} lists survived mutation");
}
