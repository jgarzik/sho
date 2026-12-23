//! Fixture, truncation, budget, and mutation tests. See `testdata/fixtures.py`
//! for how reference hashes are produced.

use std::fs;
use std::path::Path;

use crate::{Decoder, Format, ImageError, MAX_FRAMES, MAX_PIXELS};

fn read(name: &str) -> Vec<u8> {
    let path = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("testdata")
        .join(name);
    fs::read(&path).unwrap_or_else(|e| panic!("{}: {e}", path.display()))
}

fn manifest() -> Vec<Vec<String>> {
    let text = String::from_utf8(read("manifest")).unwrap();
    text.lines()
        .map(|l| l.split(' ').map(str::to_owned).collect())
        .collect()
}

fn first_frame(src: Vec<u8>) -> Result<Vec<u8>, ImageError> {
    let mut px = Vec::new();
    Decoder::open(src, MAX_PIXELS)?.next_frame(&mut px)?;
    Ok(px)
}

#[test]
fn fixtures_match_reference_decoders_bit_for_bit() {
    let mut failures = Vec::new();
    for case in manifest() {
        let mut d = Decoder::open(read(&case[0]), MAX_PIXELS).expect(&case[0]);
        let i = *d.info();
        let (mut delays, mut hash) = (Vec::new(), 0xCBF2_9CE4_8422_2325_u64);
        let mut px = Vec::new();
        while let Some(ms) = d.next_frame(&mut px).expect(&case[0]) {
            delays.push(ms.to_string());
            assert_eq!(px.len(), (i.width * i.height * 4) as usize);
            for p in px.as_chunks::<4>().0 {
                assert!(i.has_alpha || p[3] == 255, "{}: undeclared alpha", case[0]);
                for b in if p[3] == 0 { [0; 4] } else { *p } {
                    hash = (hash ^ u64::from(b)).wrapping_mul(0x100_0000_01B3);
                }
            }
        }
        let got = format!(
            "{} {} {} {} {} {hash:016x}",
            i.width,
            i.height,
            i.frames,
            i.plays,
            delays.join(",")
        );
        let want = case[1..].join(" ");
        if got != want {
            failures.push(format!("{}: got {got}, want {want}", case[0]));
        }
    }
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}

#[test]
fn every_truncation_is_safe_and_keeps_header_facts() {
    for case in manifest() {
        let src = read(&case[0]);
        for cut in (0..src.len()).step_by(1 + src.len() / 400) {
            let Ok(mut d) = Decoder::open(src[..cut].to_vec(), MAX_PIXELS) else {
                continue;
            };
            assert_eq!(d.info().width.to_string(), case[1], "{} at {cut}", case[0]);
            let mut px = Vec::new();
            while let Ok(Some(_)) = d.next_frame(&mut px) {}
        }
    }
}

#[test]
fn truncated_images_show_their_leading_rows() {
    for name in [
        "c2d8.png",
        "c0d16.png",
        "base444.jpg",
        "still.gif",
        "normal.webp",
        "lossless-fast.webp",
        "rgb.bmp",
    ] {
        let src = read(name);
        let whole = first_frame(src.clone()).unwrap();
        let part = first_frame(src[..src.len() * 3 / 4].to_vec()).expect(name);
        assert_eq!(part.len(), whole.len(), "{name}");
        // BMP stores rows bottom-up, so its surviving rows are the last ones.
        // Interlaced PNG and the loop-filtered, chroma-smoothed last rows of
        // WebP are why only a short run is compared.
        let run = whole.len() / 16;
        let same = if name == "rgb.bmp" {
            part[part.len() - run..] == whole[whole.len() - run..]
        } else if name == "c2d8.png" {
            part[..4] == whole[..4]
        } else {
            part[..run] == whole[..run]
        };
        assert!(same, "{name}: decoded prefix differs");
        assert_ne!(part, whole, "{name}: truncation had no effect");
    }
}

#[test]
fn open_reads_headers_only() {
    // Pixel data is absent entirely, yet sizing works.
    for (name, marker) in [("c6d8.png", &b"IDAT"[..]), ("base420.jpg", b"\xFF\xDA")] {
        let src = read(name);
        let at = src.windows(marker.len()).position(|w| w == marker).unwrap();
        let d = Decoder::open(src[..at + marker.len()].to_vec(), MAX_PIXELS).expect(name);
        assert!(d.info().width > 0);
    }
    let d = Decoder::open(read("exif6.jpg"), MAX_PIXELS).unwrap();
    assert_eq!((d.info().width, d.info().height), (6, 11), "upright size");
    assert_eq!(d.info().format, Format::Jpeg);
}

#[test]
fn unrecognized_and_damaged_headers_are_errors() {
    let open = |src: &[u8]| Decoder::open(src.to_vec(), MAX_PIXELS).err();
    for junk in [
        &b""[..],
        b"\x89PN",
        b"<svg/>",
        b"%PDF-1.7",
        b"RIFF\0\0\0\0WAVE",
    ] {
        assert_eq!(open(junk), Some(ImageError::Unsupported));
    }
    let mut png = read("c2d8.png");
    png[24] = 3; // Bit depth 3 does not exist.
    assert_eq!(open(&png), Some(ImageError::Corrupt));
    let mut jpeg = read("base444.jpg");
    let sof = jpeg.windows(2).position(|w| w == b"\xFF\xC0").unwrap();
    jpeg[sof + 1] = 0xC9; // Arithmetic coding.
    assert_eq!(open(&jpeg), Some(ImageError::Unsupported));
}

#[test]
fn pixel_budgets_apply_before_any_allocation() {
    let src = read("c6d8.png");
    assert_eq!(
        Decoder::open(src.clone(), 19 * 13 - 1).err(),
        Some(ImageError::Limit)
    );
    assert!(Decoder::open(src.clone(), 19 * 13).is_ok());
    // A tiny file claiming a gigantic canvas.
    let mut huge = src;
    huge[16..24].copy_from_slice(&[0x7F, 0xFF, 0xFF, 0xFF, 0x7F, 0xFF, 0xFF, 0xFF]);
    assert_eq!(Decoder::open(huge, u64::MAX).err(), Some(ImageError::Limit));
}

#[test]
fn oversized_icon_bitmaps_are_rejected_while_parsing() {
    let mut ico = read("bmp.ico");
    let at = u32::from_le_bytes(ico[18..22].try_into().unwrap()) as usize;
    // 32 bits per pixel times this width overflows a 32-bit `usize`.
    ico[at + 4..at + 8].copy_from_slice(&0x0800_0000_u32.to_le_bytes());
    assert_eq!(
        Decoder::open(ico, MAX_PIXELS).err(),
        Some(ImageError::Limit)
    );
}

#[test]
fn frame_bombs_stop_at_the_session_budget() {
    // Minimal 1x1 frames, each drawing one pixel.
    let mut src = b"GIF89a\x01\0\x01\0\x80\0\0\0\0\0\xFF\xFF\xFF".to_vec();
    for _ in 0..=MAX_FRAMES {
        src.extend_from_slice(b"\x2C\0\0\0\0\x01\0\x01\0\0\x02\x02\x44\x01\0");
    }
    src.push(b';');
    let mut d = Decoder::open(src, MAX_PIXELS).unwrap();
    assert_eq!(d.info().frames, MAX_FRAMES + 1);
    let (mut px, mut shown) = (Vec::new(), 0);
    let end = loop {
        match d.next_frame(&mut px) {
            Ok(Some(_)) => shown += 1,
            other => break other,
        }
    };
    assert_eq!((shown, end), (MAX_FRAMES, Err(ImageError::Limit)));
}

#[test]
fn mutated_files_never_panic() {
    let mut seed = 0x9E37_79B9_7F4A_7C15_u64;
    let mut next = move || {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        seed as usize
    };
    for case in manifest() {
        let src = read(&case[0]);
        for round in 0..150 {
            let mut bad = src.clone();
            // Alternate between header damage and damage anywhere.
            let span = if round % 2 == 0 { 64 } else { bad.len() };
            for _ in 0..1 + next() % 5 {
                let at = next() % span.min(bad.len());
                bad[at] = next() as u8;
            }
            let Ok(mut d) = Decoder::open(bad, 1 << 16) else {
                continue;
            };
            let mut px = Vec::new();
            for _ in 0..16 {
                if !matches!(d.next_frame(&mut px), Ok(Some(_))) {
                    break;
                }
            }
        }
    }
}
