//! EXIF orientation: the only metadata that changes how an image looks.

/// Reads the orientation tag (`1..=8`) from an APP1 payload, defaulting to 1.
pub fn orientation(app1: &[u8]) -> u8 {
    parse(app1).filter(|o| (1..=8).contains(o)).unwrap_or(1)
}

fn parse(app1: &[u8]) -> Option<u8> {
    let tiff = app1.strip_prefix(b"Exif\0\0")?;
    let little = match tiff.first_chunk::<4>()? {
        b"II*\0" => true,
        b"MM\0*" => false,
        _ => return None,
    };
    let u16_at = |at: usize| {
        let b = *tiff.get(at..)?.first_chunk::<2>()?;
        Some(if little {
            u16::from_le_bytes(b)
        } else {
            u16::from_be_bytes(b)
        })
    };
    let b = *tiff.get(4..)?.first_chunk::<4>()?;
    let ifd = if little {
        u32::from_le_bytes(b)
    } else {
        u32::from_be_bytes(b)
    } as usize;
    let count = usize::from(u16_at(ifd)?);
    (0..count)
        .map(|i| ifd + 2 + i * 12)
        .take_while(|&e| e < tiff.len())
        .find(|&e| u16_at(e) == Some(0x0112))
        .and_then(|e| u8::try_from(u16_at(e + 8)?).ok())
}

/// Applies `orientation` to a `w` by `h` RGBA8 image, which becomes `h` by `w`
/// for values 5 to 8.
pub fn apply(orientation: u8, w: usize, h: usize, src: &[u8], dst: &mut [u8]) {
    let (src, _) = src.as_chunks::<4>();
    let (dst, _) = dst.as_chunks_mut::<4>();
    let swap = orientation >= 5;
    let (dw, dh) = if swap { (h, w) } else { (w, h) };
    for (y, row) in dst.chunks_exact_mut(dw).enumerate().take(dh) {
        for (x, px) in row.iter_mut().enumerate() {
            let (sx, sy) = match orientation {
                2 => (w - 1 - x, y),
                3 => (w - 1 - x, h - 1 - y),
                4 => (x, h - 1 - y),
                5 => (y, x),
                6 => (y, h - 1 - x),
                7 => (w - 1 - y, h - 1 - x),
                8 => (w - 1 - y, x),
                _ => (x, y),
            };
            *px = src[sy * w + sx];
        }
    }
}
