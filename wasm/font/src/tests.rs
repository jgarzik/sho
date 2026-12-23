use sho_gfx::outline::Segment;

use crate::brotli::{BrotliError, decompress};
use crate::{Font, FontError, FontStore, MAX_TEXT, NO_KERNING, NO_LIGATURES, unsupported};

const TTF: &[u8] = include_bytes!("../testdata/mini.ttf");
const OTF: &[u8] = include_bytes!("../testdata/mini.otf");
const WOFF: &[u8] = include_bytes!("../testdata/mini.woff");
const WOFF2: &[u8] = include_bytes!("../testdata/mini.woff2");
const PAIR: &[u8] = include_bytes!("../testdata/pair.woff2");
const SANS: &[u8] = include_bytes!("../fonts/LiberationSans-Regular.ttf");
const SERIF: &[u8] = include_bytes!("../fonts/LiberationSerif-Regular.ttf");
const MONO: &[u8] = include_bytes!("../fonts/LiberationMono-Regular.ttf");

fn open(data: &[u8]) -> Font {
    Font::parse(data.to_vec(), 0).expect("font opens")
}

fn shaped(f: &Font, text: &str, flags: u32) -> Vec<(u16, i32)> {
    let glyphs = f.shape(text, flags).expect("shapes");
    glyphs.iter().map(|g| (g.gid, g.advance)).collect()
}

struct Rng(u64);

impl Rng {
    fn below(&mut self, n: usize) -> usize {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        (self.0 >> 16) as usize % n
    }
}

#[test]
fn dictionary_matches_rfc_7932_crc() {
    let dict = include_bytes!("brotli_dictionary.bin");
    let mut crc = u32::MAX;
    for &b in dict {
        crc ^= u32::from(b);
        for _ in 0..8 {
            crc = (crc >> 1) ^ (0xEDB8_8320 & (crc & 1).wrapping_neg());
        }
    }
    assert_eq!((dict.len(), !crc), (122_784, 0x5136_CB04));
}

#[test]
fn brotli_decodes_dictionary_words_and_rejects_every_truncation() {
    // brotli.compress(TEXT, quality=11)
    const TEXT: &str = "International Time of the world, and the International Time.";
    const PACKED: &[u8] = &[
        0x1b, 0x3b, 0x00, 0x20, 0xa4, 0x5c, 0x92, 0x60, 0x22, 0x07, 0x0e, 0x59, 0x4a, 0xed, 0xf8,
        0x9e, 0x5c, 0x3e, 0x25, 0x83, 0xba, 0xe6, 0x10, 0x52, 0xcd, 0xef, 0x0a,
    ];
    assert_eq!(decompress(PACKED, 1024).as_deref(), Ok(TEXT.as_bytes()));
    assert_eq!(decompress(PACKED, 20), Err(BrotliError::Limit));
    for cut in 0..PACKED.len() {
        assert!(decompress(&PACKED[..cut], 1024).is_err(), "cut at {cut}");
    }
}

#[test]
fn every_container_yields_the_same_face() {
    let reference = open(TTF);
    for data in [WOFF, WOFF2, PAIR] {
        let f = open(data);
        assert_eq!(f.metrics(), reference.metrics());
        assert_eq!(f.family(), "Mini");
        for g in 0..reference.glyph_count() {
            assert_eq!(f.advance(g), reference.advance(g));
            assert_eq!(f.outline(g), reference.outline(g), "glyph {g}");
        }
    }
    let twin = Font::parse(PAIR.to_vec(), 1).expect("second face");
    assert_eq!(twin.family(), "Twin");
    assert_eq!(twin.outline(5), reference.outline(5));
    for data in [TTF, WOFF, WOFF2, PAIR] {
        let err = Font::parse(data.to_vec(), 2).err();
        assert_eq!(err, Some(FontError::Missing));
    }
}

#[test]
fn metrics_follow_hhea_unless_typo_metrics_are_requested() {
    let m = *open(TTF).metrics();
    assert_eq!((m.ascent, m.descent, m.line_gap), (800, -200, 0));
    assert_eq!((m.x_height, m.cap_height, m.weight), (500, 700, 400));
    assert_eq!((m.underline_position, m.underline_thickness), (-100, 50));
    assert!(m.average_width > 0 && m.max_width >= m.average_width);
    let sans = std::fs::read(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/fonts/LiberationSans-Regular.ttf"
    ));
    let m = *open(&sans.expect("bundled font")).metrics();
    assert_eq!((m.average_width, m.max_width), (1187, 3780));

    // Set fsSelection bit 7 in OS/2.
    let mut data = TTF.to_vec();
    let rec = data.windows(4).position(|w| w == b"OS/2").expect("OS/2");
    let at = u32::from_be_bytes(data[rec + 8..rec + 12].try_into().expect("offset")) as usize;
    data[at + 63] |= 0x80;
    let m = *open(&data).metrics();
    assert_eq!((m.ascent, m.descent, m.line_gap), (750, -250, 90));

    let (sans, mono) = (open(SANS), open(MONO));
    let m = sans.metrics();
    assert_eq!((m.ascent, m.descent, m.line_gap), (1854, -434, 67));
    assert_eq!(m.units_per_em, 2048);
    assert!(!m.monospace && mono.metrics().monospace);
    assert_eq!(sans.family(), "Liberation Sans");
}

#[test]
fn shaping_applies_substitutions_kerning_and_variations() {
    for data in [TTF, OTF] {
        let f = open(data);
        // Verified against HarfBuzz: pair kerning in both formats, a ligature,
        // a one-to-many substitution, composition, and format 14 selectors.
        assert_eq!(
            shaped(&f, "AVAfi\u{153}o\u{301}Vo A\u{FE00}V\u{FE00}", 0),
            [
                (5, 620),
                (6, 670),
                (5, 700),
                (4, 520),
                (7, 550),
                (2, 315),
                (9, 550),
                (6, 710),
                (7, 550),
                (1, 250),
                (11, 640),
                (6, 710)
            ]
        );
        assert_eq!(shaped(&f, "AV", NO_KERNING), [(5, 700), (6, 710)]);
        assert_eq!(shaped(&f, "fi", NO_LIGATURES)[0].0, 2);
        // A joiner is transparent to ligatures; a non-joiner prevents them.
        assert_eq!(shaped(&f, "f\u{200D}i", 0), [(4, 520), (1, 0)]);
        assert_eq!(shaped(&f, "f\u{200C}i", 0), [(2, 315), (1, 0), (3, 250)]);
        // Decomposition, and a synthesized em space.
        assert_eq!(shaped(&f, "V\u{301}", 0), [(6, 710), (8, 0)]);
        assert_eq!(shaped(&f, "\u{2003}", 0), [(1, 1000)]);
    }
}

#[test]
fn clusters_point_at_source_characters() {
    let f = open(TTF);
    let clusters = |t| -> Vec<u32> {
        let glyphs = f.shape(t, 0).expect("shapes");
        glyphs.iter().map(|g| g.cluster).collect()
    };
    assert_eq!(clusters("AfiV"), [0, 1, 3]);
    assert_eq!(clusters("\u{153}V\u{301}A"), [0, 0, 2, 2, 5]);
    assert_eq!(clusters("o\u{301}A"), [0, 3]);
    assert_eq!(clusters(""), []);
    // Script changes split runs without disturbing offsets.
    assert_eq!(clusters("AЖA"), [0, 1, 3]);
}

#[test]
fn liberation_matches_harfbuzz() {
    let sum = |f: &Font, t| shaped(f, t, 0).iter().map(|g| g.1).sum::<i32>();
    let fonts = [open(SANS), open(SERIF), open(MONO)];
    let fox = fonts.each_ref().map(|f| sum(f, "The quick brown fox"));
    assert_eq!(fox, [18_327, 17_233, 23_351]);
    assert_eq!(
        shaped(&fonts[0], "AVATAR To", 0),
        [
            (36, 1214),
            (57, 1214),
            (36, 1214),
            (55, 1099),
            (36, 1366),
            (53, 1479),
            (3, 532),
            (55, 1024),
            (82, 1139)
        ]
    );
}

#[test]
fn complex_text_is_reported_not_hidden() {
    assert_eq!(unsupported("Hello, мир, ἀρχή"), 0);
    assert_eq!(unsupported("a שלום नमस्ते"), 10);
}

#[test]
fn outlines_cover_simple_composite_and_cff() {
    let (ttf, otf) = (open(TTF), open(OTF));
    let square = [
        Segment::Move(40.0, 0.0),
        Segment::Line(40.0, 700.0),
        Segment::Line(660.0, 700.0),
        Segment::Line(660.0, 0.0),
    ];
    assert_eq!(ttf.outline(5).as_deref(), Ok(square.as_slice()));
    assert_eq!(otf.outline(5).as_deref(), Ok(square.as_slice()));
    assert_eq!(ttf.outline(1), Ok(vec![]));
    assert_eq!(ttf.outline(12), Err(FontError::Missing));

    // The accent is halved, then moved by (400, 300).
    let accented = ttf.outline(9).expect("composite");
    assert_eq!(accented[..5], ttf.outline(7).expect("base")[..]);
    assert_eq!(accented[5], Segment::Move(250.0, 575.0));
    // Two off-curve points in a row imply an on-curve midpoint.
    assert_eq!(accented[1], Segment::Quad(50.0, 500.0, 275.0, 500.0));
    let cubic = otf.outline(7).expect("cubic");
    assert_eq!(
        cubic[1],
        Segment::Cubic(50.0, 500.0, 500.0, 500.0, 500.0, 250.0)
    );
}

#[test]
fn store_reclaims_handles_and_enforces_limits() {
    let mut s = FontStore::new();
    let a = s.open(TTF.to_vec(), 0).expect("open");
    assert_eq!(s.free(a), Ok(()));
    assert_eq!(s.free(a), Err(FontError::Stale));
    assert!(matches!(s.get(a), Err(FontError::Stale)));
    for _ in 0..crate::MAX_FONTS {
        s.open(TTF.to_vec(), 0).expect("open");
    }
    assert!(matches!(s.open(TTF.to_vec(), 0), Err(FontError::Limit)));
    assert_eq!(s.live_count(), crate::MAX_FONTS);

    for bad in [
        &b""[..],
        b"OTTO",
        b"wOF2",
        b"wOFF",
        b"ttcf",
        b"\0\x01\0\0\0\0",
    ] {
        assert!(Font::parse(bad.to_vec(), 0).is_err(), "{bad:?}");
    }
    let err = Font::parse(b"%!PS-AdobeFont-1.0".to_vec(), 0).err();
    assert_eq!(err, Some(FontError::Unsupported));
    let long = "a".repeat(MAX_TEXT + 1);
    assert_eq!(open(TTF).shape(&long, 0), Err(FontError::Limit));
}

/// Touches every parser reachable from an opened font.
fn exercise(f: &Font) {
    f.family();
    for flags in 0..4 {
        // Budget errors are fine; panics are not.
        let _ = f.shape("AVAfi\u{153}o\u{301} V\u{FE00}ἀЖ\u{200D}f\u{2003}", flags);
    }
    for g in 0..f.glyph_count().min(64) {
        f.advance(g);
        let _ = f.outline(g);
    }
}

#[test]
fn mutated_fonts_never_panic() {
    let mut rng = Rng(0x9E37_79B9_7F4A_7C15);
    let mut opened = 0;
    for data in [TTF, OTF, WOFF, WOFF2, PAIR] {
        for round in 0..6_000 {
            let mut bad = data.to_vec();
            for _ in 0..1 + round % 6 {
                let at = rng.below(bad.len());
                bad[at] = match rng.below(4) {
                    0 => 0xFF,
                    1 => 0,
                    2 => bad[at] ^ (1 << rng.below(8)),
                    _ => rng.below(256) as u8,
                };
            }
            if round % 5 == 0 {
                bad.truncate(rng.below(bad.len()));
            }
            if let Ok(f) = Font::parse(bad, 0) {
                opened += 1;
                exercise(&f);
            }
        }
    }
    assert!(opened > 5_000, "only {opened} mutants reached the shaper");
}
