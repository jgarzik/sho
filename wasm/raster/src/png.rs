//! PNG encoder.
//!
//! Images with few colors are indexed; others are stored as RGB or RGBA with
//! the row filter that leaves the least absolute residual.

use std::collections::HashMap;

use sho_guest::dom_client::{DomError, PeerResult};

use crate::deflate::zlib;

const CRC_TABLE: [u32; 256] = {
    let mut table = [0; 256];
    let mut i = 0;
    while i < 256 {
        let mut c = i as u32;
        let mut k = 0;
        while k < 8 {
            c = if c & 1 != 0 {
                0xEDB8_8320 ^ (c >> 1)
            } else {
                c >> 1
            };
            k += 1;
        }
        table[i] = c;
        i += 1;
    }
    table
};

fn chunk(out: &mut Vec<u8>, kind: &[u8; 4], data: &[u8]) {
    out.extend_from_slice(&(data.len() as u32).to_be_bytes());
    let start = out.len();
    out.extend_from_slice(kind);
    out.extend_from_slice(data);
    let crc = out[start..]
        .iter()
        .fold(!0u32, |c, b| CRC_TABLE[usize::from(c as u8 ^ b)] ^ (c >> 8));
    out.extend_from_slice(&(!crc).to_be_bytes());
}

/// Distinct pixels in first-use order, if there are at most 256.
fn palette(rgba: &[[u8; 4]]) -> Option<HashMap<[u8; 4], u8>> {
    let mut map = HashMap::new();
    let mut last = None;
    for px in rgba {
        if last != Some(px) {
            let next = map.len();
            if !map.contains_key(px) {
                map.insert(*px, u8::try_from(next).ok()?);
            }
            last = Some(px);
        }
    }
    Some(map)
}

const fn paeth(a: u8, b: u8, c: u8) -> u8 {
    let (ia, ib, ic) = (a as i32, b as i32, c as i32);
    let p = ia + ib - ic;
    let (pa, pb, pc) = ((p - ia).abs(), (p - ib).abs(), (p - ic).abs());
    if pa <= pb && pa <= pc {
        a
    } else if pb <= pc {
        b
    } else {
        c
    }
}

/// Reserves space for `rows` filtered rows of `stride` bytes.
fn row_buffer(stride: usize, rows: usize) -> PeerResult<Vec<u8>> {
    let mut v = Vec::new();
    v.try_reserve_exact((stride + 1) * rows)
        .map_err(|_| DomError::Limit)?;
    Ok(v)
}

/// Stores the first `BPP` channels of each pixel, prefixing each row with the
/// filter that leaves the least absolute residual.
fn filter_rows<const BPP: usize>(width: usize, pixels: &[[u8; 4]]) -> PeerResult<Vec<u8>> {
    let stride = width * BPP;
    let mut out = row_buffer(stride, pixels.len() / width)?;
    let mut trials = vec![vec![0u8; stride]; 5];
    let (mut row, mut up) = (vec![0u8; stride], vec![0u8; stride]);
    for line in pixels.chunks_exact(width) {
        for (to, px) in row.as_chunks_mut::<BPP>().0.iter_mut().zip(line) {
            to.copy_from_slice(&px[..BPP]);
        }
        let at = |r: &[u8], i: usize| if i >= BPP { r[i - BPP] } else { 0 };
        let predict: [&dyn Fn(usize) -> u8; 5] = [
            &|_| 0,
            &|i| at(&row, i),
            &|i| up[i],
            &|i| u16::midpoint(u16::from(at(&row, i)), u16::from(up[i])) as u8,
            &|i| paeth(at(&row, i), up[i], at(&up, i)),
        ];
        let mut best = (u64::MAX, 0);
        for (kind, trial) in trials.iter_mut().enumerate() {
            let mut cost = 0u64;
            for (i, (t, v)) in trial.iter_mut().zip(&row).enumerate() {
                *t = v.wrapping_sub(predict[kind](i));
                cost += u64::from((*t as i8).unsigned_abs());
            }
            if cost < best.0 {
                best = (cost, kind);
            }
        }
        out.push(best.1 as u8);
        out.extend_from_slice(&trials[best.1]);
        std::mem::swap(&mut row, &mut up);
    }
    Ok(out)
}

/// Compressed image data and how to interpret it.
struct Body {
    depth: u8,
    color_type: u8,
    /// Encoded chunks that precede the image data.
    tables: Vec<u8>,
    data: Vec<u8>,
}

fn indexed(width: usize, pixels: &[[u8; 4]], map: &HashMap<[u8; 4], u8>) -> PeerResult<Body> {
    // Translucent entries first keeps tRNS short.
    let mut entries: Vec<_> = map.iter().map(|(px, i)| (px[3] == 255, *i, *px)).collect();
    entries.sort_unstable();
    let mut remap = [0u8; 256];
    let (mut plte, mut trns) = (Vec::new(), Vec::new());
    for (i, (opaque, old, px)) in entries.iter().enumerate() {
        remap[*old as usize] = i as u8;
        plte.extend_from_slice(&px[..3]);
        if !opaque {
            trns.push(px[3]);
        }
    }
    let mut tables = Vec::new();
    chunk(&mut tables, b"PLTE", &plte);
    if !trns.is_empty() {
        chunk(&mut tables, b"tRNS", &trns);
    }
    let depth = match map.len() {
        0..=2 => 1,
        3..=4 => 2,
        5..=16 => 4,
        _ => 8,
    };
    let per_byte = 8 / depth;
    let mut data = row_buffer(width.div_ceil(per_byte), pixels.len() / width)?;
    for row in pixels.chunks_exact(width) {
        data.push(0);
        data.extend(row.chunks(per_byte).map(|group| {
            group.iter().enumerate().fold(0, |byte, (i, px)| {
                byte | remap[map[px] as usize] << (8 - depth * (i + 1))
            })
        }));
    }
    Ok(Body {
        depth: depth as u8,
        color_type: 3,
        tables,
        data: zlib(&data)?,
    })
}

fn truecolor(width: usize, pixels: &[[u8; 4]]) -> PeerResult<Body> {
    let (color_type, data) = if pixels.iter().all(|p| p[3] == 255) {
        (2, filter_rows::<3>(width, pixels)?)
    } else {
        (6, filter_rows::<4>(width, pixels)?)
    };
    Ok(Body {
        depth: 8,
        color_type,
        tables: Vec::new(),
        data: zlib(&data)?,
    })
}

/// Encodes straight-alpha RGBA8 pixels. `rgba` must hold `width * height`
/// pixels and neither dimension may be zero. Fails with `Limit` if working
/// memory cannot be allocated.
pub fn encode(width: usize, height: usize, rgba: &[u8]) -> PeerResult<Vec<u8>> {
    let pixels = &rgba.as_chunks::<4>().0[..width * height];
    let body = match palette(pixels) {
        Some(map) => {
            let small = indexed(width, pixels, &map)?;
            // Smooth gradients can have few colors yet filter far better.
            if map.len() > 16 {
                let full = truecolor(width, pixels)?;
                let size = |b: &Body| b.tables.len() + b.data.len();
                std::cmp::min_by_key(small, full, size)
            } else {
                small
            }
        }
        None => truecolor(width, pixels)?,
    };
    let mut header = Vec::with_capacity(13);
    header.extend_from_slice(&(width as u32).to_be_bytes());
    header.extend_from_slice(&(height as u32).to_be_bytes());
    header.extend([body.depth, body.color_type, 0, 0, 0]);
    let mut out = b"\x89PNG\r\n\x1a\n".to_vec();
    chunk(&mut out, b"IHDR", &header);
    out.extend_from_slice(&body.tables);
    chunk(&mut out, b"IDAT", &body.data);
    chunk(&mut out, b"IEND", &[]);
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::{encode, paeth};
    use sho_gfx::inflate::zlib;

    /// Minimal decoder for the formats this encoder emits.
    fn decode(png: &[u8]) -> (u8, Vec<[u8; 4]>) {
        assert_eq!(&png[..8], b"\x89PNG\r\n\x1a\n");
        let (mut at, mut head, mut plte, mut trns, mut idat) = (8, vec![], vec![], vec![], vec![]);
        while at < png.len() {
            let len = u32::from_be_bytes(*png[at..].first_chunk().unwrap()) as usize;
            let data = png[at + 8..at + 8 + len].to_vec();
            match &png[at + 4..at + 8] {
                b"IHDR" => head = data,
                b"PLTE" => plte = data,
                b"tRNS" => trns = data,
                b"IDAT" => idat = data,
                kind => assert_eq!(kind, b"IEND"),
            }
            at += len + 12;
        }
        let dim = |i: usize| u32::from_be_bytes(*head[i..].first_chunk().unwrap()) as usize;
        let (w, h, depth, kind) = (dim(0), dim(4), head[8] as usize, head[9]);
        let channels = [0, 0, 3, 1, 0, 0, 4][kind as usize];
        let (bpp, stride) = (
            (channels * depth).div_ceil(8),
            (w * channels * depth).div_ceil(8),
        );
        let mut raw = Vec::new();
        zlib(&idat, (stride + 1) * h, &mut raw).unwrap();
        let mut up = vec![0u8; stride];
        let mut out = Vec::new();
        for line in raw.chunks_exact(stride + 1) {
            let mut row = line[1..].to_vec();
            for i in 0..stride {
                let a = if i >= bpp { row[i - bpp] } else { 0 };
                let c = if i >= bpp { up[i - bpp] } else { 0 };
                let predicted = match line[0] {
                    0 => 0,
                    1 => a,
                    2 => up[i],
                    3 => ((u16::from(a) + u16::from(up[i])) / 2) as u8,
                    _ => paeth(a, up[i], c),
                };
                row[i] = row[i].wrapping_add(predicted);
            }
            out.extend((0..w).map(|x| match kind {
                2 => [row[x * 3], row[x * 3 + 1], row[x * 3 + 2], 255],
                6 => *row[x * 4..].first_chunk().unwrap(),
                _ => {
                    let shift = 8 - depth - x * depth % 8;
                    let mask = ((1u32 << depth) - 1) as u8;
                    let i = (row[x * depth / 8] >> shift & mask) as usize;
                    let alpha = trns.get(i).copied().unwrap_or(255);
                    [plte[i * 3], plte[i * 3 + 1], plte[i * 3 + 2], alpha]
                }
            }));
            up = row;
        }
        (kind, out)
    }

    #[test]
    fn every_pixel_format_roundtrips() {
        let (w, h) = (37, 23);
        let image = |f: &dyn Fn(usize, usize) -> [u8; 4]| -> Vec<[u8; 4]> {
            (0..w * h).map(|i| f(i % w, i / w)).collect()
        };
        let cases = [
            (3, image(&|_, _| [9, 8, 7, 0])),
            (
                3,
                image(&|x, y| [((x ^ y) % 3) as u8, 0, 0, 255 - (x % 2) as u8]),
            ),
            (3, image(&|x, y| [((x * y) % 13) as u8 * 19, 5, 0, 255])),
            (
                3,
                image(&|x, y| [((x * x * 31) ^ (y * 57)) as u8 % 100, 1, 2, 90]),
            ),
            (
                2,
                image(&|x, y| [(x * 6) as u8, (y * 9) as u8, (x * y) as u8, 255]),
            ),
            (
                6,
                image(&|x, y| [(x * 6) as u8, (y * 9) as u8, 0, (x * y) as u8]),
            ),
        ];
        for (i, (kind, px)) in cases.iter().enumerate() {
            let (got, back) = decode(&encode(w, h, px.as_flattened()).unwrap());
            assert!(back == *px, "case {i}");
            assert_eq!(got, *kind, "case {i}");
        }
    }
}
