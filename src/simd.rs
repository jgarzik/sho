//! WebAssembly Core 3.0 v128 SIMD and Relaxed SIMD (`0xFD`) runtime helpers
//! and x86-64-v3 code-generation utilities.
//!
//! Hot vector operations (~241 of 256 opcodes) lower directly to inline
//! x86-64-v3 SSE2/SSSE3/SSE4.1/SSE4.2/AVX2/FMA3 machine code. This module
//! supplies exact pure-Rust helpers for the remaining 15 operations with
//! subtle IEEE-754 NaN/signed-zero, saturating truncation, byte-shift, or
//! popcount semantics.

/// Unary helper opcodes dispatched through [`rt_simd_unary`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u32)]
pub(crate) enum SimdUnOp {
    I8x16Popcnt = 0,
    I32x4TruncSatF32x4S = 1,
    I32x4TruncSatF32x4U = 2,
    I32x4TruncSatF64x2SZero = 3,
    I32x4TruncSatF64x2UZero = 4,
    F32x4ConvertI32x4U = 5,
    F64x2ConvertLowI32x4U = 6,
}

impl TryFrom<u32> for SimdUnOp {
    type Error = u32;

    #[inline]
    fn try_from(v: u32) -> Result<Self, Self::Error> {
        match v {
            0 => Ok(Self::I8x16Popcnt),
            1 => Ok(Self::I32x4TruncSatF32x4S),
            2 => Ok(Self::I32x4TruncSatF32x4U),
            3 => Ok(Self::I32x4TruncSatF64x2SZero),
            4 => Ok(Self::I32x4TruncSatF64x2UZero),
            5 => Ok(Self::F32x4ConvertI32x4U),
            6 => Ok(Self::F64x2ConvertLowI32x4U),
            other => Err(other),
        }
    }
}

/// Binary helper opcodes dispatched through [`rt_simd_binary`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u32)]
pub(crate) enum SimdBinOp {
    F32x4Min = 0,
    F32x4Max = 1,
    F64x2Min = 2,
    F64x2Max = 3,
}

impl TryFrom<u32> for SimdBinOp {
    type Error = u32;

    #[inline]
    fn try_from(v: u32) -> Result<Self, Self::Error> {
        match v {
            0 => Ok(Self::F32x4Min),
            1 => Ok(Self::F32x4Max),
            2 => Ok(Self::F64x2Min),
            3 => Ok(Self::F64x2Max),
            other => Err(other),
        }
    }
}

/// Shift helper opcodes dispatched through [`rt_simd_shift`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u32)]
pub(crate) enum SimdShiftOp {
    I8x16Shl = 0,
    I8x16ShrS = 1,
    I8x16ShrU = 2,
    I64x2ShrS = 3,
}

impl TryFrom<u32> for SimdShiftOp {
    type Error = u32;

    #[inline]
    fn try_from(v: u32) -> Result<Self, Self::Error> {
        match v {
            0 => Ok(Self::I8x16Shl),
            1 => Ok(Self::I8x16ShrS),
            2 => Ok(Self::I8x16ShrU),
            3 => Ok(Self::I64x2ShrS),
            other => Err(other),
        }
    }
}

#[inline]
unsafe fn load_v128(ptr: *const u8) -> [u8; 16] {
    // SAFETY: Caller passes pointer to a live 16-byte stack operand slot.
    unsafe { ptr.cast::<[u8; 16]>().read_unaligned() }
}

#[inline]
unsafe fn store_v128(ptr: *mut u8, val: [u8; 16]) {
    // SAFETY: Caller passes pointer to a live writable 16-byte stack operand slot.
    unsafe { ptr.cast::<[u8; 16]>().write_unaligned(val) };
}

#[inline]
fn read_f32x4(bytes: [u8; 16]) -> [f32; 4] {
    [
        f32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]),
        f32::from_le_bytes([bytes[4], bytes[5], bytes[6], bytes[7]]),
        f32::from_le_bytes([bytes[8], bytes[9], bytes[10], bytes[11]]),
        f32::from_le_bytes([bytes[12], bytes[13], bytes[14], bytes[15]]),
    ]
}

#[inline]
fn write_f32x4(lanes: [f32; 4]) -> [u8; 16] {
    let mut out = [0u8; 16];
    for (i, v) in lanes.into_iter().enumerate() {
        out[i * 4..i * 4 + 4].copy_from_slice(&v.to_le_bytes());
    }
    out
}

#[inline]
fn read_f64x2(bytes: [u8; 16]) -> [f64; 2] {
    [
        f64::from_le_bytes([
            bytes[0], bytes[1], bytes[2], bytes[3], bytes[4], bytes[5], bytes[6], bytes[7],
        ]),
        f64::from_le_bytes([
            bytes[8], bytes[9], bytes[10], bytes[11], bytes[12], bytes[13], bytes[14], bytes[15],
        ]),
    ]
}

#[inline]
fn write_f64x2(lanes: [f64; 2]) -> [u8; 16] {
    let mut out = [0u8; 16];
    out[0..8].copy_from_slice(&lanes[0].to_le_bytes());
    out[8..16].copy_from_slice(&lanes[1].to_le_bytes());
    out
}

#[inline]
fn read_u32x4(bytes: [u8; 16]) -> [u32; 4] {
    [
        u32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]),
        u32::from_le_bytes([bytes[4], bytes[5], bytes[6], bytes[7]]),
        u32::from_le_bytes([bytes[8], bytes[9], bytes[10], bytes[11]]),
        u32::from_le_bytes([bytes[12], bytes[13], bytes[14], bytes[15]]),
    ]
}

#[inline]
fn write_u32x4(lanes: [u32; 4]) -> [u8; 16] {
    let mut out = [0u8; 16];
    for (i, v) in lanes.into_iter().enumerate() {
        out[i * 4..i * 4 + 4].copy_from_slice(&v.to_le_bytes());
    }
    out
}

#[inline]
fn wasm_f32_min(a: f32, b: f32) -> f32 {
    if a.is_nan() || b.is_nan() {
        f32::NAN
    } else if a == 0.0 && b == 0.0 {
        if a.is_sign_negative() || b.is_sign_negative() {
            -0.0
        } else {
            0.0
        }
    } else if a < b {
        a
    } else {
        b
    }
}

#[inline]
fn wasm_f32_max(a: f32, b: f32) -> f32 {
    if a.is_nan() || b.is_nan() {
        f32::NAN
    } else if a == 0.0 && b == 0.0 {
        if a.is_sign_positive() || b.is_sign_positive() {
            0.0
        } else {
            -0.0
        }
    } else if a > b {
        a
    } else {
        b
    }
}

#[inline]
fn wasm_f64_min(a: f64, b: f64) -> f64 {
    if a.is_nan() || b.is_nan() {
        f64::NAN
    } else if a == 0.0 && b == 0.0 {
        if a.is_sign_negative() || b.is_sign_negative() {
            -0.0
        } else {
            0.0
        }
    } else if a < b {
        a
    } else {
        b
    }
}

#[inline]
fn wasm_f64_max(a: f64, b: f64) -> f64 {
    if a.is_nan() || b.is_nan() {
        f64::NAN
    } else if a == 0.0 && b == 0.0 {
        if a.is_sign_positive() || b.is_sign_positive() {
            0.0
        } else {
            -0.0
        }
    } else if a > b {
        a
    } else {
        b
    }
}

#[inline]
fn trunc_sat_f32_s(x: f32) -> u32 {
    if x.is_nan() {
        0
    } else if x <= -2147483648.0_f32 {
        i32::MIN as u32
    } else if x >= 2147483648.0_f32 {
        i32::MAX as u32
    } else {
        (x.trunc() as i32) as u32
    }
}

#[inline]
fn trunc_sat_f32_u(x: f32) -> u32 {
    if x.is_nan() || x <= -1.0_f32 {
        0
    } else if x >= 4294967296.0_f32 {
        u32::MAX
    } else {
        x.trunc() as u32
    }
}

#[inline]
fn trunc_sat_f64_s(x: f64) -> u32 {
    if x.is_nan() {
        0
    } else if x <= -2147483648.0_f64 {
        i32::MIN as u32
    } else if x >= 2147483647.0_f64 {
        i32::MAX as u32
    } else {
        (x.trunc() as i32) as u32
    }
}

#[inline]
fn trunc_sat_f64_u(x: f64) -> u32 {
    if x.is_nan() || x <= -1.0_f64 {
        0
    } else if x >= 4294967295.0_f64 {
        u32::MAX
    } else {
        x.trunc() as u32
    }
}

/// Executes an exact unary v128 helper in-place or between two 16-byte slots.
///
/// # Safety
/// `src` and `dst` must point to valid 16-byte buffers (may alias).
pub(crate) unsafe extern "C" fn rt_simd_unary(op: u32, src: *const u8, dst: *mut u8) {
    let Ok(op) = SimdUnOp::try_from(op) else {
        // Never unwind across an `extern "C"` JIT ABI boundary.
        std::process::abort();
    };
    // SAFETY: Caller guarantees `src` points to a readable 16-byte operand slot.
    let a = unsafe { load_v128(src) };
    let res = match op {
        SimdUnOp::I8x16Popcnt => {
            let mut out = [0u8; 16];
            for i in 0..16 {
                out[i] = a[i].count_ones() as u8;
            }
            out
        }
        SimdUnOp::I32x4TruncSatF32x4S => {
            let f = read_f32x4(a);
            write_u32x4([
                trunc_sat_f32_s(f[0]),
                trunc_sat_f32_s(f[1]),
                trunc_sat_f32_s(f[2]),
                trunc_sat_f32_s(f[3]),
            ])
        }
        SimdUnOp::I32x4TruncSatF32x4U => {
            let f = read_f32x4(a);
            write_u32x4([
                trunc_sat_f32_u(f[0]),
                trunc_sat_f32_u(f[1]),
                trunc_sat_f32_u(f[2]),
                trunc_sat_f32_u(f[3]),
            ])
        }
        SimdUnOp::I32x4TruncSatF64x2SZero => {
            let f = read_f64x2(a);
            write_u32x4([trunc_sat_f64_s(f[0]), trunc_sat_f64_s(f[1]), 0, 0])
        }
        SimdUnOp::I32x4TruncSatF64x2UZero => {
            let f = read_f64x2(a);
            write_u32x4([trunc_sat_f64_u(f[0]), trunc_sat_f64_u(f[1]), 0, 0])
        }
        SimdUnOp::F32x4ConvertI32x4U => {
            let u = read_u32x4(a);
            write_f32x4([u[0] as f32, u[1] as f32, u[2] as f32, u[3] as f32])
        }
        SimdUnOp::F64x2ConvertLowI32x4U => {
            let u = read_u32x4(a);
            write_f64x2([u[0] as f64, u[1] as f64])
        }
    };
    // SAFETY: Caller guarantees `dst` points to a writable 16-byte operand slot.
    unsafe { store_v128(dst, res) };
}

/// Executes an exact binary v128 helper (`dst = op(a, b)`).
///
/// # Safety
/// `a`, `b`, and `dst` must point to valid 16-byte buffers (may alias).
pub(crate) unsafe extern "C" fn rt_simd_binary(
    op: u32,
    a_ptr: *const u8,
    b_ptr: *const u8,
    dst: *mut u8,
) {
    let Ok(op) = SimdBinOp::try_from(op) else {
        // Never unwind across an `extern "C"` JIT ABI boundary.
        std::process::abort();
    };
    // SAFETY: Caller guarantees `a_ptr` and `b_ptr` point to readable 16-byte slots.
    let a = unsafe { load_v128(a_ptr) };
    // SAFETY: JIT caller guarantees `b_ptr` points to a readable 16-byte `v128` operand slot.
    let b = unsafe { load_v128(b_ptr) };
    let res = match op {
        SimdBinOp::F32x4Min => {
            let fa = read_f32x4(a);
            let fb = read_f32x4(b);
            write_f32x4([
                wasm_f32_min(fa[0], fb[0]),
                wasm_f32_min(fa[1], fb[1]),
                wasm_f32_min(fa[2], fb[2]),
                wasm_f32_min(fa[3], fb[3]),
            ])
        }
        SimdBinOp::F32x4Max => {
            let fa = read_f32x4(a);
            let fb = read_f32x4(b);
            write_f32x4([
                wasm_f32_max(fa[0], fb[0]),
                wasm_f32_max(fa[1], fb[1]),
                wasm_f32_max(fa[2], fb[2]),
                wasm_f32_max(fa[3], fb[3]),
            ])
        }
        SimdBinOp::F64x2Min => {
            let fa = read_f64x2(a);
            let fb = read_f64x2(b);
            write_f64x2([wasm_f64_min(fa[0], fb[0]), wasm_f64_min(fa[1], fb[1])])
        }
        SimdBinOp::F64x2Max => {
            let fa = read_f64x2(a);
            let fb = read_f64x2(b);
            write_f64x2([wasm_f64_max(fa[0], fb[0]), wasm_f64_max(fa[1], fb[1])])
        }
    };
    // SAFETY: Caller guarantees `dst` points to a writable 16-byte operand slot.
    unsafe { store_v128(dst, res) };
}

/// Executes an exact lane shift helper (`dst = op(a, shift)`).
///
/// # Safety
/// `a` and `dst` must point to valid 16-byte buffers (may alias).
pub(crate) unsafe extern "C" fn rt_simd_shift(op: u32, a_ptr: *const u8, shift: u32, dst: *mut u8) {
    let Ok(op) = SimdShiftOp::try_from(op) else {
        // Never unwind across an `extern "C"` JIT ABI boundary.
        std::process::abort();
    };
    // SAFETY: Caller guarantees `a_ptr` points to a readable 16-byte operand slot.
    let a = unsafe { load_v128(a_ptr) };
    let res = match op {
        SimdShiftOp::I8x16Shl => {
            let s = shift & 7;
            let mut out = [0u8; 16];
            for i in 0..16 {
                out[i] = a[i].wrapping_shl(s);
            }
            out
        }
        SimdShiftOp::I8x16ShrS => {
            let s = shift & 7;
            let mut out = [0u8; 16];
            for i in 0..16 {
                out[i] = (a[i] as i8).wrapping_shr(s) as u8;
            }
            out
        }
        SimdShiftOp::I8x16ShrU => {
            let s = shift & 7;
            let mut out = [0u8; 16];
            for i in 0..16 {
                out[i] = a[i].wrapping_shr(s);
            }
            out
        }
        SimdShiftOp::I64x2ShrS => {
            let s = shift & 63;
            let lo = i64::from_le_bytes([a[0], a[1], a[2], a[3], a[4], a[5], a[6], a[7]]);
            let hi = i64::from_le_bytes([a[8], a[9], a[10], a[11], a[12], a[13], a[14], a[15]]);
            let mut out = [0u8; 16];
            out[0..8].copy_from_slice(&lo.wrapping_shr(s).to_le_bytes());
            out[8..16].copy_from_slice(&hi.wrapping_shr(s).to_le_bytes());
            out
        }
    };
    // SAFETY: Caller guarantees `dst` points to a writable 16-byte operand slot.
    unsafe { store_v128(dst, res) };
}
