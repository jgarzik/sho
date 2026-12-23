//! JPEG inverse DCT, chroma upsampling, and color conversion.
//!
//! Integer algorithms follow libjpeg-turbo's defaults (`JDCT_ISLOW`, fancy
//! upsampling) so output is bit-identical to mainstream browsers.

const CONST_BITS: i32 = 13;
const PASS1_BITS: i32 = 2;

const F_0_298: i32 = 2446;
const F_0_390: i32 = 3196;
const F_0_541: i32 = 4433;
const F_0_765: i32 = 6270;
const F_0_899: i32 = 7373;
const F_1_175: i32 = 9633;
const F_1_501: i32 = 12299;
const F_1_847: i32 = 15137;
const F_1_961: i32 = 16069;
const F_2_053: i32 = 16819;
const F_2_562: i32 = 20995;
const F_3_072: i32 = 25172;

/// One-dimensional 8-point inverse DCT scaled by `2^CONST_BITS`. Corrupt data
/// can overflow, so arithmetic wraps.
#[inline(always)]
fn idct_1d(v: [i32; 8]) -> [i32; 8] {
    let m = i32::wrapping_mul;
    let a = i32::wrapping_add;
    let s = i32::wrapping_sub;

    let z1 = m(a(v[2], v[6]), F_0_541);
    let t2 = s(z1, m(v[6], F_1_847));
    let t3 = a(z1, m(v[2], F_0_765));
    let t0 = a(v[0], v[4]).wrapping_shl(CONST_BITS as u32);
    let t1 = s(v[0], v[4]).wrapping_shl(CONST_BITS as u32);
    let (e0, e3) = (a(t0, t3), s(t0, t3));
    let (e1, e2) = (a(t1, t2), s(t1, t2));

    let (o0, o1, o2, o3) = (v[7], v[5], v[3], v[1]);
    let (z3, z4) = (a(o0, o2), a(o1, o3));
    let z5 = m(a(z3, z4), F_1_175);
    let z1 = m(a(o0, o3), -F_0_899);
    let z2 = m(a(o1, o2), -F_2_562);
    let z3 = a(m(z3, -F_1_961), z5);
    let z4 = a(m(z4, -F_0_390), z5);
    let o0 = a(m(o0, F_0_298), a(z1, z3));
    let o1 = a(m(o1, F_2_053), a(z2, z4));
    let o2 = a(m(o2, F_3_072), a(z2, z3));
    let o3 = a(m(o3, F_1_501), a(z1, z4));
    [
        a(e0, o3),
        a(e1, o2),
        a(e2, o1),
        a(e3, o0),
        s(e3, o0),
        s(e2, o1),
        s(e1, o2),
        s(e0, o3),
    ]
}

#[inline]
fn descale(v: i32, n: i32) -> i32 {
    v.wrapping_add(1 << (n - 1)) >> n
}

#[inline]
fn sample(v: i32) -> u8 {
    v.wrapping_add(128).clamp(0, 255) as u8
}

/// Dequantizes and inverse transforms one block into `out` at `at`. `last` is
/// the zigzag index of the final nonzero coefficient, or any upper bound.
pub fn idct(
    coef: &[i16; 64],
    quant: &[u16; 64],
    last: usize,
    out: &mut [u8],
    at: usize,
    stride: usize,
) {
    if last == 0 {
        let dc = (i32::from(coef[0]) * i32::from(quant[0])).wrapping_shl(PASS1_BITS as u32);
        let v = sample(descale(dc, PASS1_BITS + 3));
        for row in 0..8 {
            out[at + row * stride..][..8].fill(v);
        }
        return;
    }
    let mut ws = [0i32; 64];
    for x in 0..8 {
        let v: [i32; 8] =
            core::array::from_fn(|y| i32::from(coef[y * 8 + x]) * i32::from(quant[y * 8 + x]));
        if v[1..].iter().all(|&c| c == 0) {
            let dc = v[0].wrapping_shl(PASS1_BITS as u32);
            for y in 0..8 {
                ws[y * 8 + x] = dc;
            }
            continue;
        }
        for (y, r) in idct_1d(v).into_iter().enumerate() {
            ws[y * 8 + x] = descale(r, CONST_BITS - PASS1_BITS);
        }
    }
    for (y, row) in ws.as_chunks::<8>().0.iter().enumerate() {
        let line = idct_1d(*row).map(|r| sample(descale(r, CONST_BITS + PASS1_BITS + 3)));
        out[at + y * stride..][..8].copy_from_slice(&line);
    }
}

/// Triangle filter doubling a row of `n >= 2` samples, normalized by `shift`.
#[inline(always)]
fn widen(src: impl Fn(usize) -> i32, n: usize, out: &mut [u8], shift: u32, round: [i32; 2]) {
    let out = &mut out[..2 * n];
    let mut put = |i: usize, left: i32, right: i32| {
        let v = src(i) * 3;
        out[2 * i] = ((v + left + round[0]) >> shift) as u8;
        out[2 * i + 1] = ((v + right + round[1]) >> shift) as u8;
    };
    put(0, src(0), src(1));
    for i in 1..n - 1 {
        put(i, src(i - 1), src(i + 1));
    }
    put(n - 1, src(n - 2), src(n - 1));
}

/// How one component's samples map to full resolution.
#[derive(Clone, Copy, PartialEq, Eq)]
pub enum Upsample {
    None,
    /// 2:1 horizontally, triangle filter. Needs at least two samples per row,
    /// as does `H2V2`.
    H2,
    /// 2:1 vertically, triangle filter.
    V2,
    /// 2:1 both ways, triangle filter.
    H2V2,
    /// Nearest neighbor by `(h_max, h, v_max, v)`.
    Nearest(usize, usize, usize, usize),
}

/// Component plane; only `w` by `h` samples are real, the rest is padding.
pub struct Plane {
    pub px: Vec<u8>,
    pub stride: usize,
    pub w: usize,
    pub h: usize,
}

impl Plane {
    fn row(&self, y: usize) -> &[u8] {
        &self.px[y * self.stride..][..self.w]
    }

    /// Writes full-resolution row `y` into `out`, which has at least
    /// `2 * self.w` bytes of room.
    pub fn upsample(&self, how: Upsample, y: usize, out: &mut [u8]) {
        // The neighbor row closest to output row `y`, clamped to the image.
        let near = |y: usize| {
            let far = if y.is_multiple_of(2) {
                (y / 2).saturating_sub(1)
            } else {
                (y / 2 + 1).min(self.h - 1)
            };
            (self.row(y / 2), self.row(far))
        };
        match how {
            Upsample::None => out[..self.w].copy_from_slice(self.row(y)),
            Upsample::H2 => {
                let r = self.row(y);
                widen(|i| i32::from(r[i]), self.w, out, 2, [1, 2]);
            }
            Upsample::V2 => {
                let (r, far) = near(y);
                let bias = 1 + (y as u32 & 1);
                for ((o, &a), &b) in out.iter_mut().zip(r).zip(far) {
                    *o = ((u32::from(a) * 3 + u32::from(b) + bias) >> 2) as u8;
                }
            }
            Upsample::H2V2 => {
                let (r, far) = near(y);
                let sum = |i: usize| i32::from(r[i]) * 3 + i32::from(far[i]);
                widen(sum, self.w, out, 4, [8, 7]);
            }
            Upsample::Nearest(h_max, h, v_max, v) => {
                let r = self.row((y * v / v_max).min(self.h - 1));
                for (x, o) in out.iter_mut().enumerate() {
                    *o = r[(x * h / h_max).min(self.w - 1)];
                }
            }
        }
    }
}

/// Stored color model.
#[derive(Clone, Copy, PartialEq, Eq)]
pub enum Model {
    Gray,
    Rgb,
    YCbCr,
    Cmyk,
    Ycck,
}

#[inline]
fn ycc(y: u8, cb: u8, cr: u8) -> [u8; 3] {
    let (y, cb, cr) = (i32::from(y), i32::from(cb) - 128, i32::from(cr) - 128);
    let clamp = |v: i32| v.clamp(0, 255) as u8;
    [
        clamp(y + ((91881 * cr + 32768) >> 16)),
        clamp(y + ((-22554 * cb - 46802 * cr + 32768) >> 16)),
        clamp(y + ((116130 * cb + 32768) >> 16)),
    ]
}

/// Converts one row of full-resolution components to RGBA8.
pub fn convert(model: Model, rows: &[Vec<u8>], out: &mut [u8]) {
    let (out, _) = out.as_chunks_mut::<4>();
    let n = out.len();
    let row = |i: usize| &rows[i][..n];
    match model {
        Model::Gray => {
            for (o, &g) in out.iter_mut().zip(row(0)) {
                *o = [g, g, g, 255];
            }
        }
        Model::Rgb => {
            for (((o, &r), &g), &b) in out.iter_mut().zip(row(0)).zip(row(1)).zip(row(2)) {
                *o = [r, g, b, 255];
            }
        }
        Model::YCbCr => {
            for (((o, &y), &cb), &cr) in out.iter_mut().zip(row(0)).zip(row(1)).zip(row(2)) {
                let [r, g, b] = ycc(y, cb, cr);
                *o = [r, g, b, 255];
            }
        }
        Model::Cmyk | Model::Ycck => {
            for (i, o) in out.iter_mut().enumerate() {
                let c = [row(0)[i], row(1)[i], row(2)[i]];
                // Stored inks are inverted (Adobe convention): 255 is no ink.
                let light = if model == Model::Ycck {
                    ycc(c[0], c[1], c[2]).map(|v| 255 - v)
                } else {
                    c
                };
                let k = u32::from(row(3)[i]);
                let [r, g, b] = light.map(|v| {
                    let t = (255 - u32::from(v)) * k + 128;
                    (k - (((t >> 8) + t) >> 8)) as u8
                });
                *o = [r, g, b, 255];
            }
        }
    }
}
