//! Inverse VP8L transforms over packed ARGB pixels.

use crate::ImageError;
use crate::canvas::alloc;

const OPAQUE: u32 = 0xFF00_0000;

pub enum Transform {
    Predictor { bits: u32, modes: Vec<u32> },
    CrossColor { bits: u32, multipliers: Vec<u32> },
    AddGreen,
    Palette { bits: u32, palette: Vec<u32> },
}

/// Per-channel wrapping addition.
#[inline]
pub fn add(a: u32, b: u32) -> u32 {
    let ag = (a & 0xFF00_FF00).wrapping_add(b & 0xFF00_FF00) & 0xFF00_FF00;
    let rb = (a & 0x00FF_00FF).wrapping_add(b & 0x00FF_00FF) & 0x00FF_00FF;
    ag | rb
}

/// Per-channel floor average.
#[inline]
fn avg(a: u32, b: u32) -> u32 {
    ((a ^ b) & 0xFEFE_FEFE) / 2 + (a & b)
}

#[inline]
fn channels(f: impl Fn(u32) -> i32) -> u32 {
    [0, 8, 16, 24].into_iter().fold(0, |acc, shift| {
        acc | (f(shift).clamp(0, 255) as u32) << shift
    })
}

#[inline]
fn chan(v: u32, shift: u32) -> i32 {
    (v >> shift & 0xFF) as i32
}

#[inline]
fn select(l: u32, t: u32, tl: u32) -> u32 {
    let cost: i32 = [0, 8, 16, 24]
        .into_iter()
        .map(|s| (chan(t, s) - chan(tl, s)).abs() - (chan(l, s) - chan(tl, s)).abs())
        .sum();
    if cost < 0 { l } else { t }
}

#[inline]
fn predict(mode: u32, l: u32, t: u32, tr: u32, tl: u32) -> u32 {
    match mode {
        1 => l,
        2 => t,
        3 => tr,
        4 => tl,
        5 => avg(avg(l, tr), t),
        6 => avg(l, tl),
        7 => avg(l, t),
        8 => avg(tl, t),
        9 => avg(t, tr),
        10 => avg(avg(l, tl), avg(t, tr)),
        11 => select(l, t, tl),
        12 => channels(|s| chan(l, s) + chan(t, s) - chan(tl, s)),
        13 => {
            let a = avg(l, t);
            channels(|s| chan(a, s) + (chan(a, s) - chan(tl, s)) / 2)
        }
        _ => OPAQUE,
    }
}

impl Transform {
    /// Undoes this transform on the first `rows` rows. `width` is the current
    /// row width, which the palette transform expands back to `full`.
    pub fn invert(
        &self,
        px: &mut Vec<u32>,
        width: &mut usize,
        full: usize,
        rows: usize,
    ) -> Result<(), ImageError> {
        let w = *width;
        match self {
            Self::AddGreen => {
                for p in px.iter_mut() {
                    let g = *p >> 8 & 0xFF;
                    *p = add(*p, g << 16 | g);
                }
            }
            Self::CrossColor { bits, multipliers } => {
                let map_w = w.div_ceil(1 << bits);
                for (y, row) in px.chunks_exact_mut(w).take(rows).enumerate() {
                    let line = &multipliers[(y >> bits) * map_w..];
                    for (chunk, m) in row.chunks_mut(1 << bits).zip(line) {
                        let delta = |m: u32, c: u32| {
                            (i32::from(m as u8 as i8) * i32::from(c as u8 as i8)) >> 5
                        };
                        for p in chunk {
                            let green = *p >> 8;
                            let red = ((*p >> 16) as i32 + delta(*m, green)) as u32 & 0xFF;
                            let blue = (*p as i32)
                                .wrapping_add(delta(*m >> 8, green))
                                .wrapping_add(delta(*m >> 16, red))
                                as u32
                                & 0xFF;
                            *p = *p & 0xFF00_FF00 | red << 16 | blue;
                        }
                    }
                }
            }
            Self::Predictor { bits, modes } => {
                px[0] = add(px[0], OPAQUE);
                for x in 1..w {
                    px[x] = add(px[x], px[x - 1]);
                }
                let map_w = w.div_ceil(1 << bits);
                for y in 1..rows {
                    let at = y * w;
                    let (above, row) = px.split_at_mut(at);
                    let above = &above[at - w..];
                    row[0] = add(row[0], above[0]);
                    let line = &modes[(y >> bits) * map_w..];
                    let mut x = 1;
                    while x < w {
                        let mode = line[x >> bits] >> 8 & 15;
                        let end = (((x >> bits) + 1) << bits).min(w);
                        for i in x..end {
                            // Past the right edge, the top-right neighbor is
                            // this row's first pixel.
                            let tr = if i + 1 < w { above[i + 1] } else { row[0] };
                            let pred = predict(mode, row[i - 1], above[i], tr, above[i - 1]);
                            row[i] = add(row[i], pred);
                        }
                        x = end;
                    }
                }
            }
            Self::Palette { bits, palette } => {
                let look = |i: u32| palette.get(i as usize).copied().unwrap_or(0);
                if *bits == 0 {
                    for p in px.iter_mut() {
                        *p = look(*p >> 8 & 0xFF);
                    }
                    return Ok(());
                }
                let per = 1usize << bits;
                let depth = 8 >> bits;
                let mask = (1u32 << depth) - 1;
                let mut out = alloc(px.len() / w * full, 0u32)?;
                for (dst, src) in out
                    .chunks_exact_mut(full)
                    .zip(px.chunks_exact(w))
                    .take(rows)
                {
                    for (group, p) in dst.chunks_mut(per).zip(src) {
                        let packed = *p >> 8;
                        for (i, d) in group.iter_mut().enumerate() {
                            *d = look(packed >> (i as u32 * depth) & mask);
                        }
                    }
                }
                *px = out;
                *width = full;
            }
        }
        Ok(())
    }
}
