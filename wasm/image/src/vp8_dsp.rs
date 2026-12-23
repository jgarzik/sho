//! VP8 inverse transforms, intra prediction, and loop filters.

/// Clamps to a byte.
#[inline]
fn clip(v: i32) -> u8 {
    v.clamp(0, 255) as u8
}

/// Adds the inverse DCT of `c` to the 4x4 block at `at`. Only corrupt data can
/// make the products wrap.
pub fn idct_add(c: &[i32; 16], px: &mut [u8], at: usize, stride: usize) {
    let mul1 = |a: i32| (a.wrapping_mul(20091) >> 16) + a;
    let mul2 = |a: i32| a.wrapping_mul(35468) >> 16;
    let pass = |i: [i32; 4]| {
        let (a, b) = (i[0] + i[2], i[0] - i[2]);
        let (c, d) = (mul2(i[1]) - mul1(i[3]), mul1(i[1]) + mul2(i[3]));
        [a + d, b + c, b - c, a - d]
    };
    let mut t = [[0i32; 4]; 4];
    for (i, col) in t.iter_mut().enumerate() {
        *col = pass([c[i], c[4 + i], c[8 + i], c[12 + i]]);
    }
    for y in 0..4 {
        let line = pass([t[0][y] + 4, t[1][y], t[2][y], t[3][y]]);
        let row = &mut px[at + y * stride..][..4];
        for (p, v) in row.iter_mut().zip(line) {
            *p = clip(i32::from(*p) + (v >> 3));
        }
    }
}

/// Inverse Walsh-Hadamard transform yielding the DC of each luma subblock.
pub fn iwht(c: &[i32; 16]) -> [i32; 16] {
    let mut t = [0i32; 16];
    for i in 0..4 {
        let (a0, a1) = (c[i] + c[12 + i], c[4 + i] + c[8 + i]);
        let (a2, a3) = (c[4 + i] - c[8 + i], c[i] - c[12 + i]);
        t[i] = a0 + a1;
        t[8 + i] = a0 - a1;
        t[4 + i] = a3 + a2;
        t[12 + i] = a3 - a2;
    }
    let mut out = [0i32; 16];
    for (o, r) in out
        .as_chunks_mut::<4>()
        .0
        .iter_mut()
        .zip(t.as_chunks::<4>().0)
    {
        let dc = r[0] + 3;
        let (a0, a1) = (dc + r[3], r[1] + r[2]);
        let (a2, a3) = (r[1] - r[2], dc - r[3]);
        *o = [a0 + a1, a3 + a2, a0 - a1, a3 - a2].map(|v| i32::from((v >> 3) as i16));
    }
    out
}

/// Whole-block prediction modes shared by luma and chroma.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Mode {
    Dc,
    Vertical,
    Horizontal,
    TrueMotion,
}

/// Neighbors of an `N` by `N` block, already filled with VP8's border values.
pub struct Edges<const N: usize> {
    pub top: [u8; N],
    pub left: [u8; N],
    pub corner: u8,
    pub has_top: bool,
    pub has_left: bool,
}

/// Predicts a 16x16 luma or 8x8 chroma block.
pub fn predict<const N: usize>(mode: Mode, e: &Edges<N>, px: &mut [u8], at: usize, stride: usize) {
    let sum = |v: &[u8; N]| v.iter().map(|&b| u32::from(b)).sum::<u32>();
    let n = N as u32;
    let dc = match (e.has_top, e.has_left) {
        (true, true) => (sum(&e.top) + sum(&e.left) + n) / (2 * n),
        (true, false) => (sum(&e.top) + n / 2) / n,
        (false, true) => (sum(&e.left) + n / 2) / n,
        (false, false) => 128,
    } as u8;
    for (y, &left) in e.left.iter().enumerate() {
        let row = &mut px[at + y * stride..][..N];
        match mode {
            Mode::Dc => row.fill(dc),
            Mode::Vertical => row.copy_from_slice(&e.top),
            Mode::Horizontal => row.fill(left),
            Mode::TrueMotion => {
                let base = i32::from(left) - i32::from(e.corner);
                for (p, &t) in row.iter_mut().zip(&e.top) {
                    *p = clip(base + i32::from(t));
                }
            }
        }
    }
}

/// Evaluates `f(x, y)` over a 4x4 block.
#[inline]
fn grid(f: impl Fn(usize, usize) -> u8) -> [[u8; 4]; 4] {
    core::array::from_fn(|y| core::array::from_fn(|x| f(x, y)))
}

/// Predicts a 4x4 luma subblock. `edge` runs from the bottom-left neighbor up
/// through the corner (index 4) and along the eight pixels above. `mode` uses
/// RFC 6386 numbering.
pub fn predict_sub(mode: u8, edge: &[u8; 13], px: &mut [u8], at: usize, stride: usize) {
    let e = |i: usize| u32::from(edge[i]);
    let avg3 = |i: usize| ((e(i - 1) + 2 * e(i) + e(i + 1) + 2) >> 2) as u8;
    let avg2 = |i: usize| ((e(i) + e(i + 1) + 1) >> 1) as u8;
    let last3 = |a: usize, b: usize| ((e(a) + 3 * e(b) + 2) >> 2) as u8;
    let out = match mode {
        0 => {
            let sum: u32 = (0..4).chain(5..9).map(e).sum();
            grid(|_, _| ((sum + 4) >> 3) as u8)
        }
        1 => grid(|x, y| clip(e(3 - y) as i32 + e(5 + x) as i32 - e(4) as i32)),
        2 => grid(|x, _| avg3(5 + x)),
        3 => grid(|_, y| if y == 3 { last3(1, 0) } else { avg3(3 - y) }),
        // Down-left.
        4 => grid(|x, y| match x + y {
            6 => last3(11, 12),
            k => avg3(6 + k),
        }),
        // Down-right.
        5 => grid(|x, y| avg3(4 + x - y)),
        // Vertical-right.
        6 => grid(|x, y| match (x, y) {
            (x, 0) => avg2(4 + x),
            (x, 1) => avg3(4 + x),
            (0, y) => avg3(5 - y),
            (x, 2) => avg2(3 + x),
            (x, _) => avg3(3 + x),
        }),
        // Vertical-left.
        7 => grid(|x, y| match (x, y) {
            (3, 2) => avg3(10),
            (3, 3) => avg3(11),
            (x, 0 | 2) => avg2(5 + x + y / 2),
            (x, _) => avg3(6 + x + y / 2),
        }),
        // Horizontal-down.
        8 => grid(|x, y| match (x, y) {
            (0, y) => avg2(3 - y),
            (1, y) => avg3(4 - y),
            (x, 0) => avg3(3 + x),
            (2, y) => avg2(4 - y),
            (_, y) => avg3(5 - y),
        }),
        // Horizontal-up.
        _ => grid(|x, y| match x + 2 * y {
            k @ (0 | 2 | 4) => avg2(2 - k / 2),
            k @ (1 | 3) => avg3(2 - k / 2),
            5 => last3(1, 0),
            _ => edge[0],
        }),
    };
    for (y, row) in out.iter().enumerate() {
        px[at + y * stride..][..4].copy_from_slice(row);
    }
}

/// Loop filter thresholds for one macroblock.
#[derive(Clone, Copy, Default)]
pub struct Strength {
    /// Edge limit before doubling; 0 disables filtering.
    pub limit: i32,
    pub interior: i32,
    pub hev: i32,
    pub inner: bool,
}

#[inline]
fn sc(v: i32) -> i32 {
    v.clamp(-128, 127)
}

/// Pixels across an edge, `p[4]` being the first past it.
#[inline]
fn tap(px: &[u8], at: usize, step: usize, i: usize) -> i32 {
    i32::from(px[at + i * step - 4 * step])
}

#[inline]
fn put(px: &mut [u8], at: usize, step: usize, i: usize, v: i32) {
    px[at + i * step - 4 * step] = clip(v);
}

/// Adjusts the two pixels nearest the edge.
#[inline]
fn filter2(px: &mut [u8], at: usize, step: usize) {
    let t = |i| tap(px, at, step, i);
    let (p1, p0, q0, q1) = (t(2), t(3), t(4), t(5));
    let a = 3 * (q0 - p0) + sc(p1 - q1);
    let (a1, a2) = (((a + 4) >> 3).clamp(-16, 15), ((a + 3) >> 3).clamp(-16, 15));
    put(px, at, step, 3, p0 + a2);
    put(px, at, step, 4, q0 - a1);
}

/// Simple filter along `n` pixels of an edge.
pub fn simple(px: &mut [u8], at: usize, step: usize, along: usize, n: usize, limit: i32) {
    for i in 0..n {
        let at = at + i * along;
        let t = |i| tap(px, at, step, i);
        if 4 * (t(3) - t(4)).abs() + (t(2) - t(5)).abs() <= 2 * limit + 1 {
            filter2(px, at, step);
        }
    }
}

/// Normal filter along `n` pixels. `wide` selects the macroblock-edge variant.
pub fn normal(
    px: &mut [u8],
    at: usize,
    (step, along): (usize, usize),
    n: usize,
    limit: i32,
    s: &Strength,
    wide: bool,
) {
    for i in 0..n {
        let at = at + i * along;
        let [p3, p2, p1, p0, q0, q1, q2, q3]: [i32; 8] =
            core::array::from_fn(|i| tap(px, at, step, i));
        if 4 * (p0 - q0).abs() + (p1 - q1).abs() > 2 * limit + 1
            || [p3 - p2, p2 - p1, p1 - p0, q3 - q2, q2 - q1, q1 - q0]
                .iter()
                .any(|d| d.abs() > s.interior)
        {
            continue;
        }
        if (p1 - p0).abs() > s.hev || (q1 - q0).abs() > s.hev {
            filter2(px, at, step);
        } else if wide {
            let a = sc(3 * (q0 - p0) + sc(p1 - q1));
            let (a1, a2, a3) = ((27 * a + 63) >> 7, (18 * a + 63) >> 7, (9 * a + 63) >> 7);
            let new = [p2 + a3, p1 + a2, p0 + a1, q0 - a1, q1 - a2, q2 - a3];
            for (i, v) in new.into_iter().enumerate() {
                put(px, at, step, i + 1, v);
            }
        } else {
            let a = 3 * (q0 - p0);
            let (a1, a2) = (((a + 4) >> 3).clamp(-16, 15), ((a + 3) >> 3).clamp(-16, 15));
            let a3 = (a1 + 1) >> 1;
            for (i, v) in [p1 + a3, p0 + a2, q0 - a1, q1 - a3].into_iter().enumerate() {
                put(px, at, step, i + 2, v);
            }
        }
    }
}

#[inline]
fn rgb(y: u8, u: u32, v: u32) -> [u8; 4] {
    let hi = |v: u32, k: u32| ((v * k) >> 8) as i32;
    let y = hi(u32::from(y), 19077);
    let out = |v: i32| (v >> 6).clamp(0, 255) as u8;
    [
        out(y + hi(v, 26149) - 14234),
        out(y - hi(u, 6419) - hi(v, 13320) + 8708),
        out(y + hi(u, 33050) - 17685),
        255,
    ]
}

/// Converts one luma row with triangle-filtered chroma. `near` and `far` are
/// the `(u, v)` rows closest and next closest to it.
pub fn convert_row(y: &[u8], near: (&[u8], &[u8]), far: (&[u8], &[u8]), out: &mut [u8]) {
    let (out, _) = out.as_chunks_mut::<4>();
    let n = out.len();
    let half = n.div_ceil(2);
    let edge = |a: &[u8], b: &[u8], i: usize| (3 * u32::from(a[i]) + u32::from(b[i]) + 2) >> 2;
    let at = |i: usize| (edge(near.0, far.0, i), edge(near.1, far.1, i));
    let (u, v) = at(0);
    out[0] = rgb(y[0], u, v);
    // Each step covers the two luma pixels between chroma samples i-1 and i.
    let mix = |a: &[u8], b: &[u8], i: usize| {
        let (n0, n1) = (u32::from(a[i - 1]), u32::from(a[i]));
        let (f0, f1) = (u32::from(b[i - 1]), u32::from(b[i]));
        let sum = n0 + n1 + f0 + f1 + 8;
        let (d0, d1) = ((sum + 2 * (n1 + f0)) >> 3, (sum + 2 * (n0 + f1)) >> 3);
        ((d0 + n0) >> 1, (d1 + n1) >> 1)
    };
    let pairs = out[1..].as_chunks_mut::<2>().0.iter_mut();
    for (i, (px, y)) in (1..half).zip(pairs.zip(y[1..].as_chunks::<2>().0)) {
        let ((u0, u1), (v0, v1)) = (mix(near.0, far.0, i), mix(near.1, far.1, i));
        *px = [rgb(y[0], u0, v0), rgb(y[1], u1, v1)];
    }
    if n > 1 && n.is_multiple_of(2) {
        let (u, v) = at(half - 1);
        out[n - 1] = rgb(y[n - 1], u, v);
    }
}
