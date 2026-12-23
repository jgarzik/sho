//! WebP lossy (VP8 key frame) decoding per RFC 6386.

use crate::ImageError;
use crate::canvas::{alloc, rgba};
use crate::vp8_dsp::{
    Edges, Mode, Strength, convert_row, idct_add, iwht, normal, predict, predict_sub, simple,
};
use crate::vp8_tables::{AC_QUANT, BMODE_PROBS, COEFF_DEFAULT, COEFF_UPDATE, CoeffProbs, DC_QUANT};

const ZIGZAG: [u8; 16] = [0, 1, 4, 8, 5, 2, 3, 6, 9, 12, 13, 10, 7, 11, 14, 15];
const BANDS: [u8; 17] = [0, 1, 2, 3, 6, 4, 5, 6, 6, 6, 6, 6, 6, 6, 6, 7, 0];
/// Extra-bit probabilities and base values of large coefficient categories.
const CATEGORIES: [(i32, &[u8]); 6] = [
    (5, &[159]),
    (7, &[165, 145]),
    (11, &[173, 148, 140]),
    (19, &[176, 155, 140, 135]),
    (35, &[180, 157, 141, 134, 130]),
    (67, &[254, 254, 243, 230, 196, 177, 153, 140, 133, 130, 129]),
];
/// Subblock mode tree in RFC 6386 form: positive entries are next indices,
/// others are negated modes.
const BMODE_TREE: [i8; 18] = [
    0, 2, -1, 4, -2, 6, 8, 12, -3, 10, -5, -6, -4, 14, -7, 16, -8, -9,
];

/// Arithmetic decoder reading zeros past its partition.
struct Bool<'a> {
    src: &'a [u8],
    pos: usize,
    value: u64,
    /// Valid bits in `value` below the 8-bit comparison window.
    bits: i32,
    range: u32,
}

impl<'a> Bool<'a> {
    fn new(src: &'a [u8]) -> Self {
        Self {
            src,
            pos: 0,
            value: 0,
            bits: -8,
            range: 255,
        }
    }

    #[inline]
    fn fill(&mut self) {
        if let Some(b) = self.src.get(self.pos..).and_then(|s| s.first_chunk::<4>()) {
            self.value = self.value << 32 | u64::from(u32::from_be_bytes(*b));
            self.pos += 4;
            self.bits += 32;
        } else {
            let b = self.src.get(self.pos).copied().unwrap_or(0);
            self.value = self.value << 8 | u64::from(b);
            self.pos += 1;
            self.bits += 8;
        }
    }

    /// True once decoding relied on more than a couple of missing bytes.
    fn overrun(&self) -> bool {
        self.pos > self.src.len() + 2
    }

    #[inline]
    fn get(&mut self, prob: u8) -> bool {
        if self.bits < 0 {
            self.fill();
        }
        let split = 1 + (((self.range - 1) * u32::from(prob)) >> 8);
        let big = u64::from(split) << self.bits;
        let hit = self.value >= big;
        if hit {
            self.value -= big;
            self.range -= split;
        } else {
            self.range = split;
        }
        let shift = self.range.leading_zeros() as i32 - 24;
        self.range <<= shift;
        self.bits -= shift;
        hit
    }

    fn literal(&mut self, n: u32) -> u32 {
        (0..n).fold(0, |v, _| v << 1 | u32::from(self.get(128)))
    }

    fn flag(&mut self) -> bool {
        self.get(128)
    }

    /// Optional sign-magnitude value, 0 when absent.
    fn delta(&mut self, n: u32) -> i32 {
        if !self.flag() {
            return 0;
        }
        self.signed(n)
    }

    fn signed(&mut self, n: u32) -> i32 {
        let v = self.literal(n) as i32;
        if self.flag() { -v } else { v }
    }
}

/// `[dc, ac]` dequantization factors.
#[derive(Clone, Copy, Default)]
struct Quant {
    y1: [i32; 2],
    y2: [i32; 2],
    uv: [i32; 2],
}

#[derive(Default)]
struct Segments {
    enabled: bool,
    update_map: bool,
    absolute: bool,
    quant: [i32; 4],
    filter: [i32; 4],
    probs: [u8; 3],
}

/// Per-macroblock parse results.
#[derive(Clone, Copy)]
struct Macroblock {
    segment: u8,
    skip: bool,
    /// `None` selects per-subblock modes.
    luma: Option<Mode>,
    subs: [u8; 16],
    chroma: Mode,
}

struct Header {
    simple: bool,
    quants: [Quant; 4],
    /// Filter strengths by segment, then `[whole-block, per-subblock]` mode.
    filters: Option<[[Strength; 2]; 4]>,
    probs: Box<CoeffProbs>,
    skip_prob: Option<u8>,
    segments: Segments,
}

struct Planes {
    y: Vec<u8>,
    u: Vec<u8>,
    v: Vec<u8>,
    ys: usize,
    uvs: usize,
}

/// Parses the uncompressed frame header: `(width, height)`.
pub fn size(src: &[u8]) -> Option<(usize, usize)> {
    let &[t0, _, _, 0x9D, 0x01, 0x2A, w0, w1, h0, h1] = src.first_chunk::<10>()? else {
        return None;
    };
    let dim = |lo, hi| usize::from(u16::from_le_bytes([lo, hi]) & 0x3FFF);
    // Only visible key frames of known profiles exist in WebP.
    (t0 & 1 == 0 && t0 >> 1 & 7 <= 3 && t0 & 0x10 != 0).then_some((dim(w0, w1), dim(h0, h1)))
}

/// Decodes a key frame to opaque RGBA8. Rows lost to truncation stay
/// transparent.
pub fn decode(src: &[u8]) -> Result<Vec<u8>, ImageError> {
    let bad = ImageError::Corrupt;
    let (w, h) = size(src).filter(|s| s.0 > 0 && s.1 > 0).ok_or(bad)?;
    let tag = u32::from_le_bytes([src[0], src[1], src[2], 0]);
    let first_len = (tag >> 5) as usize;
    let body = &src[10..];
    let first = &body[..first_len.min(body.len())];
    let mut b = Bool::new(first);
    let (header, partitions) = Header::parse(&mut b)?;
    let mut tokens = split_partitions(&body[first.len()..], partitions).ok_or(bad)?;

    let (mbw, mbh) = (w.div_ceil(16), h.div_ceil(16));
    let mut px = Planes {
        y: alloc(mbw * mbh * 256, 0)?,
        u: alloc(mbw * mbh * 64, 0)?,
        v: alloc(mbw * mbh * 64, 0)?,
        ys: mbw * 16,
        uvs: mbw * 8,
    };
    let mut strengths = alloc(mbw * mbh, Strength::default())?;
    // Contexts carried along the frame edge above each macroblock.
    let mut top_modes = alloc(mbw * 4, 0u8)?;
    let mut top_nz = alloc(mbw, [0u8; 9])?;
    let mut rows = 0;
    'rows: for my in 0..mbh {
        let slot = my % partitions;
        let (mut left_modes, mut left_nz) = ([0u8; 4], [0u8; 9]);
        for mx in 0..mbw {
            let above = &mut top_modes[mx * 4..][..4];
            let mb = macroblock(&mut b, &header, above, &mut left_modes);
            let mut coef = [[0i32; 16]; 24];
            let q = &header.quants[usize::from(mb.segment)];
            let nz = if mb.skip {
                // Skipped blocks keep the Y2 context unless they carried one.
                let keep = |ctx: &mut [u8; 9]| {
                    let y2 = if mb.luma.is_some() { 0 } else { ctx[8] };
                    *ctx = [0, 0, 0, 0, 0, 0, 0, 0, y2];
                };
                keep(&mut top_nz[mx]);
                keep(&mut left_nz);
                false
            } else {
                residuals(
                    &mut tokens[slot],
                    &header.probs,
                    q,
                    mb.luma.is_some(),
                    &mut top_nz[mx],
                    &mut left_nz,
                    &mut coef,
                )
            };
            if b.overrun() || tokens[slot].overrun() {
                break 'rows;
            }
            reconstruct(&mb, &coef, nz, &mut px, mx, my, mbw);
            if let Some(f) = &header.filters {
                let mut s = f[usize::from(mb.segment)][usize::from(mb.luma.is_none())];
                s.inner |= nz;
                strengths[my * mbw + mx] = s;
            }
        }
        rows = my + 1;
    }
    if rows == 0 {
        return Err(bad);
    }
    if header.filters.is_some() {
        for (i, s) in strengths[..rows * mbw].iter().enumerate() {
            if s.limit > 0 {
                loop_filter(&mut px, i % mbw, i / mbw, s, header.simple);
            }
        }
    }

    let mut out = rgba(w, h)?;
    let half = w.div_ceil(2);
    let last = (rows * 16).min(h).div_ceil(2) - 1;
    for (y, line) in out.chunks_exact_mut(w * 4).take(rows * 16).enumerate() {
        let near = y / 2;
        let far = if y % 2 == 0 {
            near.saturating_sub(1)
        } else {
            (near + 1).min(last)
        };
        let uv = |r: usize| (&px.u[r * px.uvs..][..half], &px.v[r * px.uvs..][..half]);
        convert_row(&px.y[y * px.ys..][..w], uv(near), uv(far), line);
    }
    Ok(out)
}

/// Splits token data into its boolean-coded partitions.
fn split_partitions(data: &[u8], n: usize) -> Option<Vec<Bool<'_>>> {
    let (sizes, mut rest) = data.split_at_checked(3 * (n - 1))?;
    let mut out = Vec::with_capacity(n);
    for s in sizes.as_chunks::<3>().0 {
        let len = u32::from_le_bytes([s[0], s[1], s[2], 0]) as usize;
        let (part, tail) = rest.split_at(len.min(rest.len()));
        out.push(Bool::new(part));
        rest = tail;
    }
    out.push(Bool::new(rest));
    Some(out)
}

impl Header {
    /// Parses the compressed frame header, returning it with the number of
    /// token partitions.
    fn parse(b: &mut Bool) -> Result<(Self, usize), ImageError> {
        // Color space and clamping type do not affect WebP output.
        b.literal(2);
        let mut seg = Segments {
            enabled: b.flag(),
            probs: [255; 3],
            ..Segments::default()
        };
        if seg.enabled {
            seg.update_map = b.flag();
            if b.flag() {
                seg.absolute = b.flag();
                seg.quant = core::array::from_fn(|_| b.delta(7));
                seg.filter = core::array::from_fn(|_| b.delta(6));
            }
            if seg.update_map {
                for p in &mut seg.probs {
                    if b.flag() {
                        *p = b.literal(8) as u8;
                    }
                }
            }
        }
        let simple = b.flag();
        let level = b.literal(6) as i32;
        let sharpness = b.literal(3) as i32;
        let (mut ref_delta, mut mode_delta) = (0, 0);
        if b.flag() && b.flag() {
            // Only the intra reference and per-subblock mode deltas apply.
            let deltas: [i32; 8] = core::array::from_fn(|_| b.delta(6));
            (ref_delta, mode_delta) = (deltas[0], deltas[4]);
        }
        let partitions = 1 << b.literal(2);
        let base = b.literal(7) as i32;
        let d: [i32; 5] = core::array::from_fn(|_| b.delta(4));
        let quants = core::array::from_fn(|i| {
            let q = match (seg.enabled, seg.absolute) {
                (false, _) => base,
                (true, true) => seg.quant[i],
                (true, false) => base + seg.quant[i],
            };
            let dc = |delta: i32, max: i32| i32::from(DC_QUANT[(q + delta).clamp(0, max) as usize]);
            let ac = |delta: i32| i32::from(AC_QUANT[(q + delta).clamp(0, 127) as usize]);
            Quant {
                y1: [dc(d[0], 127), ac(0)],
                y2: [dc(d[1], 127) * 2, (ac(d[2]) * 155 / 100).max(8)],
                uv: [dc(d[3], 117), ac(d[4])],
            }
        });
        let filters = (level > 0).then(|| {
            core::array::from_fn(|i| {
                let l = match (seg.enabled, seg.absolute) {
                    (false, _) => level,
                    (true, true) => seg.filter[i],
                    (true, false) => level + seg.filter[i],
                };
                [0, mode_delta].map(|m| strength(l + ref_delta + m, sharpness))
            })
            .map(|[whole, sub]: [Strength; 2]| [whole, Strength { inner: true, ..sub }])
        });
        // "Refresh entropy" is meaningless for a single frame.
        b.flag();
        let mut probs = Box::new(COEFF_DEFAULT);
        let update = COEFF_UPDATE.as_flattened().as_flattened().as_flattened();
        let current = probs.as_flattened_mut().as_flattened_mut();
        for (p, &u) in current.as_flattened_mut().iter_mut().zip(update) {
            if b.get(u) {
                *p = b.literal(8) as u8;
            }
        }
        let skip_prob = b.flag().then(|| b.literal(8) as u8);
        if b.overrun() {
            return Err(ImageError::Corrupt);
        }
        let header = Self {
            simple,
            quants,
            filters,
            probs,
            skip_prob,
            segments: seg,
        };
        Ok((header, partitions))
    }
}

fn strength(level: i32, sharpness: i32) -> Strength {
    let level = level.clamp(0, 63);
    if level == 0 {
        return Strength::default();
    }
    let mut interior = level;
    if sharpness > 0 {
        interior >>= if sharpness > 4 { 2 } else { 1 };
        interior = interior.min(9 - sharpness);
    }
    let interior = interior.max(1);
    Strength {
        limit: 2 * level + interior,
        interior,
        hev: i32::from(level >= 15) + i32::from(level >= 40),
        inner: false,
    }
}

/// Parses one macroblock's modes, updating the neighboring mode contexts.
fn macroblock(b: &mut Bool, h: &Header, top: &mut [u8], left: &mut [u8; 4]) -> Macroblock {
    let mut segment = 0;
    if h.segments.update_map {
        let p = h.segments.probs;
        segment = if b.get(p[0]) {
            2 + u8::from(b.get(p[2]))
        } else {
            u8::from(b.get(p[1]))
        };
    }
    let skip = h.skip_prob.is_some_and(|p| b.get(p));
    let mut subs = [0u8; 16];
    let luma = b.get(145).then(|| {
        if b.get(156) {
            if b.get(128) {
                Mode::TrueMotion
            } else {
                Mode::Horizontal
            }
        } else if b.get(163) {
            Mode::Vertical
        } else {
            Mode::Dc
        }
    });
    if let Some(mode) = luma {
        // Equivalent subblock modes serve as context for neighbors.
        let ctx = match mode {
            Mode::Dc => 0,
            Mode::TrueMotion => 1,
            Mode::Vertical => 2,
            Mode::Horizontal => 3,
        };
        top.fill(ctx);
        left.fill(ctx);
    } else {
        for (i, sub) in subs.iter_mut().enumerate() {
            let (above, before) = (&mut top[i % 4], &mut left[i / 4]);
            let probs = &BMODE_PROBS[usize::from(*above)][usize::from(*before)];
            let mut at = 0usize;
            *sub = loop {
                let next = BMODE_TREE[at + usize::from(b.get(probs[at / 2]))];
                if next <= 0 {
                    break next.unsigned_abs();
                }
                at = next as usize;
            };
            (*above, *before) = (*sub, *sub);
        }
    }
    let chroma = if !b.get(142) {
        Mode::Dc
    } else if !b.get(114) {
        Mode::Vertical
    } else if b.get(183) {
        Mode::TrueMotion
    } else {
        Mode::Horizontal
    };
    Macroblock {
        segment,
        skip,
        luma,
        subs,
        chroma,
    }
}

/// Reads one block's tokens from position `first`, returning the index past the
/// last coefficient. Coefficients wrap to 16 bits as in libwebp.
#[inline]
fn block(
    b: &mut Bool,
    probs: &[[[u8; 11]; 3]; 8],
    ctx: u8,
    q: [i32; 2],
    first: usize,
    out: &mut [i32; 16],
) -> usize {
    let mut n = first;
    let mut p = &probs[usize::from(BANDS[n])][usize::from(ctx)];
    while n < 16 {
        if !b.get(p[0]) {
            return n;
        }
        while !b.get(p[1]) {
            n += 1;
            if n == 16 {
                return 16;
            }
            p = &probs[usize::from(BANDS[n])][0];
        }
        let next = &probs[usize::from(BANDS[n + 1])];
        let v = if !b.get(p[2]) {
            p = &next[1];
            1
        } else {
            let v = large(b, p);
            p = &next[2];
            v
        };
        let v = if b.get(128) { -v } else { v };
        out[usize::from(ZIGZAG[n])] = i32::from((v * q[usize::from(n > 0)]) as i16);
        n += 1;
    }
    16
}

fn large(b: &mut Bool, p: &[u8; 11]) -> i32 {
    if !b.get(p[3]) {
        return if !b.get(p[4]) {
            2
        } else {
            3 + i32::from(b.get(p[5]))
        };
    }
    let cat = if !b.get(p[6]) {
        usize::from(b.get(p[7]))
    } else {
        let hi = usize::from(b.get(p[8]));
        2 + 2 * hi + usize::from(b.get(p[9 + hi]))
    };
    let (base, extra) = CATEGORIES[cat];
    base + extra.iter().fold(0, |v, &p| v << 1 | i32::from(b.get(p)))
}

/// Decodes all coefficients of a macroblock. Returns whether any block has a
/// nonzero coefficient, which enables interior loop filtering.
fn residuals(
    b: &mut Bool,
    probs: &CoeffProbs,
    q: &Quant,
    has_y2: bool,
    top: &mut [u8; 9],
    left: &mut [u8; 9],
    coef: &mut [[i32; 16]; 24],
) -> bool {
    let (mut first, mut plane) = (0, 3);
    if has_y2 {
        let mut dc = [0i32; 16];
        let n = block(b, &probs[1], top[8] + left[8], q.y2, 0, &mut dc);
        (top[8], left[8]) = (u8::from(n > 0), u8::from(n > 0));
        for (c, v) in coef.iter_mut().zip(iwht(&dc)) {
            c[0] = v;
        }
        (first, plane) = (1, 0);
    }
    let mut any = false;
    for (i, c) in coef.iter_mut().enumerate() {
        // Context slots: 0-3 luma, 4-5 U, 6-7 V.
        let (t, l, set, q, first) = if i < 16 {
            (i % 4, i / 4, &probs[plane], q.y1, first)
        } else {
            let base = 4 + (i - 16) / 4 * 2;
            (base + i % 2, base + i / 2 % 2, &probs[2], q.uv, 0)
        };
        let n = block(b, set, top[t] + left[l], q, first, c);
        let nz = u8::from(n > first);
        (top[t], left[l]) = (nz, nz);
        any |= n > 1 || c[0] != 0;
    }
    any
}

/// Gathers neighbors of the `N` by `N` block at macroblock `(mx, my)`.
fn edges<const N: usize>(px: &[u8], stride: usize, mx: usize, my: usize) -> Edges<N> {
    let at = my * N * stride + mx * N;
    let mut e = Edges {
        top: [127; N],
        left: [129; N],
        corner: if my == 0 { 127 } else { 129 },
        has_top: my > 0,
        has_left: mx > 0,
    };
    if my > 0 {
        e.top.copy_from_slice(&px[at - stride..][..N]);
    }
    if mx > 0 {
        for (y, l) in e.left.iter_mut().enumerate() {
            *l = px[at + y * stride - 1];
        }
        if my > 0 {
            e.corner = px[at - stride - 1];
        }
    }
    e
}

fn reconstruct(
    mb: &Macroblock,
    coef: &[[i32; 16]; 24],
    nz: bool,
    px: &mut Planes,
    mx: usize,
    my: usize,
    mbw: usize,
) {
    let (ys, uvs) = (px.ys, px.uvs);
    let origin = (my * ys + mx) * 16;
    let e = edges::<16>(&px.y, ys, mx, my);
    if let Some(mode) = mb.luma {
        predict(mode, &e, &mut px.y, origin, ys);
        if nz {
            for (i, c) in coef[..16].iter().enumerate() {
                if c.iter().any(|&v| v != 0) {
                    idct_add(c, &mut px.y, origin + (i / 4 * ys + i % 4) * 4, ys);
                }
            }
        }
    } else {
        // The four pixels above and right of the macroblock serve every row.
        let mut right = [127u8; 4];
        if my > 0 {
            if mx + 1 < mbw {
                right.copy_from_slice(&px.y[origin - ys + 16..][..4]);
            } else {
                right = [e.top[15]; 4];
            }
        }
        for (i, (&mode, c)) in mb.subs.iter().zip(coef).enumerate() {
            let (bx, by) = (i % 4 * 4, i / 4 * 4);
            let at = origin + by * ys + bx;
            let mut edge = [0u8; 13];
            for y in 0..4 {
                edge[3 - y] = if bx == 0 {
                    e.left[by + y]
                } else {
                    px.y[at + y * ys - 1]
                };
            }
            edge[4] = match (bx, by) {
                (0, 0) => e.corner,
                (_, 0) => e.top[bx - 1],
                (0, _) => e.left[by - 1],
                _ => px.y[at - ys - 1],
            };
            for x in 0..8 {
                edge[5 + x] = if bx + x >= 16 {
                    right[bx + x - 16]
                } else if by == 0 {
                    e.top[bx + x]
                } else {
                    px.y[at - ys + x]
                };
            }
            predict_sub(mode, &edge, &mut px.y, at, ys);
            if c.iter().any(|&v| v != 0) {
                idct_add(c, &mut px.y, at, ys);
            }
        }
    }
    let at = (my * uvs + mx) * 8;
    for (plane, blocks) in [&mut px.u, &mut px.v].into_iter().zip(coef[16..].chunks(4)) {
        let e = edges::<8>(plane, uvs, mx, my);
        predict(mb.chroma, &e, plane, at, uvs);
        for (i, c) in blocks.iter().enumerate() {
            if c.iter().any(|&v| v != 0) {
                idct_add(c, plane, at + (i / 2 * uvs + i % 2) * 4, uvs);
            }
        }
    }
}

/// Filters the left, inner vertical, top, and inner horizontal edges of one
/// macroblock, in that order.
fn loop_filter(px: &mut Planes, mx: usize, my: usize, s: &Strength, simple_only: bool) {
    let (ys, uvs) = (px.ys, px.uvs);
    let y0 = (my * ys + mx) * 16;
    let c0 = (my * uvs + mx) * 8;
    for (has_edge, vertical) in [(mx > 0, true), (my > 0, false)] {
        let dirs = |stride: usize| if vertical { (1, stride) } else { (stride, 1) };
        let (step, along) = dirs(ys);
        let outer = s.limit + 4;
        if simple_only {
            if has_edge {
                simple(&mut px.y, y0, step, along, 16, outer);
            }
            if s.inner {
                for k in [4, 8, 12] {
                    simple(&mut px.y, y0 + k * step, step, along, 16, s.limit);
                }
            }
            continue;
        }
        if has_edge {
            normal(&mut px.y, y0, (step, along), 16, outer, s, true);
            normal(&mut px.u, c0, dirs(uvs), 8, outer, s, true);
            normal(&mut px.v, c0, dirs(uvs), 8, outer, s, true);
        }
        if s.inner {
            for k in [4, 8, 12] {
                normal(
                    &mut px.y,
                    y0 + k * step,
                    (step, along),
                    16,
                    s.limit,
                    s,
                    false,
                );
            }
            let (step, _) = dirs(uvs);
            normal(&mut px.u, c0 + 4 * step, dirs(uvs), 8, s.limit, s, false);
            normal(&mut px.v, c0 + 4 * step, dirs(uvs), 8, s.limit, s, false);
        }
    }
}
