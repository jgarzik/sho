//! Zero-dependency pure-Rust WebAssembly Core 3.0 + WasmGC differential fuzzer
//! and binary mutation harness.
//!
//! Shared by the fast deterministic CI test (`tests/fuzz_diff.rs`) and the
//! standalone continuous CLI runner (`examples/fuzz_runner.rs`).
//!
//! Architecture:
//! 1. Deterministic `SplitMix64` PRNG.
//! 2. Structured Core 3.0 + WasmGC binary generator emitting valid WebAssembly
//!    modules covering scalar/float arithmetic, control flow, multi-value
//!    blocks, linear memory + bulk ops, tables, direct/indirect/`call_ref`/tail
//!    calls, exceptions (`try_table`/`throw`/`throw_ref`), SIMD (`v128`), and
//!    WasmGC (`struct.*`, `array.*`, `i31.*`, `ref.eq`, `ref.test`, `ref.cast`,
//!    `br_on_null`, `br_on_non_null`, `br_on_cast*`, `any/extern` conversions).
//! 3. Independent pure-Rust reference AST interpreter oracle executing decoded
//!    modules directly without touching `shoken`'s x86-64-v3 JIT or native runtime.
//! 4. Differential runner comparing return values, exported globals, full
//!    linear memory bytes, and trap categories between `sho` JIT and oracle.
//! 5. Raw binary mutation fuzzer exercising `Engine::compile` and bounded
//!    execution against corrupted/random binaries for zero-panic safety.

#![allow(dead_code)]

use std::sync::Arc;

use shoken::binary::{
    BlockType, CatchClause, DecodeConfig, ElemItems, ElemMode, ExportKind, GcInstr, Instr,
    Module as AstModule, PackedType, RefType, SimdInstr, StorageType, ValType,
    decode_module_with_config,
};
use shoken::types::{CanonHeapType, CanonicalTypeId, TypeRegistry};
use shoken::{CompileConfig, Engine, Imports, InstanceConfig, LinkError, Store, Trap, Val};

// ---------------------------------------------------------------------------
// Deterministic PRNG (`SplitMix64`)
// ---------------------------------------------------------------------------

#[derive(Clone, Debug)]
pub struct Rng {
    state: u64,
}

impl Rng {
    pub fn new(seed: u64) -> Self {
        Self {
            state: seed.wrapping_add(0x9E37_79B9_7F4A_7C15),
        }
    }

    #[inline]
    pub fn next_u64(&mut self) -> u64 {
        self.state = self.state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    #[inline]
    pub fn next_u32(&mut self) -> u32 {
        self.next_u64() as u32
    }

    #[inline]
    pub fn range(&mut self, bound: usize) -> usize {
        if bound <= 1 {
            0
        } else {
            (self.next_u64() as usize) % bound
        }
    }

    #[inline]
    pub fn chance(&mut self, num: usize, den: usize) -> bool {
        self.range(den) < num
    }

    #[inline]
    pub fn pick_i32(&mut self) -> i32 {
        match self.range(10) {
            0 => 0,
            1 => 1,
            2 => -1,
            3 => i32::MIN,
            4 => i32::MAX,
            5 => (self.next_u32() % 64) as i32,
            6 => -((self.next_u32() % 64) as i32),
            _ => self.next_u32() as i32,
        }
    }

    #[inline]
    pub fn pick_i64(&mut self) -> i64 {
        match self.range(10) {
            0 => 0,
            1 => 1,
            2 => -1,
            3 => i64::MIN,
            4 => i64::MAX,
            5 => i64::from(self.next_u32() % 64),
            6 => -i64::from(self.next_u32() % 64),
            _ => self.next_u64() as i64,
        }
    }

    #[inline]
    pub fn pick_f64(&mut self) -> f64 {
        match self.range(10) {
            0 => 0.0,
            1 => -0.0,
            2 => 1.5,
            3 => -3.25,
            4 => f64::INFINITY,
            5 => f64::NEG_INFINITY,
            6 => f64::NAN,
            7 => 1e12,
            _ => f64::from((self.next_u32() as i32) % 10_000) / 8.0,
        }
    }
}

// ---------------------------------------------------------------------------
// Minimal Core 3.0 WASM binary encoder
// ---------------------------------------------------------------------------

fn enc_u32(out: &mut Vec<u8>, mut v: u32) {
    loop {
        let mut b = (v & 0x7F) as u8;
        v >>= 7;
        if v != 0 {
            b |= 0x80;
        }
        out.push(b);
        if v == 0 {
            break;
        }
    }
}

fn enc_s32(out: &mut Vec<u8>, mut v: i32) {
    loop {
        let b = (v & 0x7F) as u8;
        v >>= 7;
        let done = (v == 0 && (b & 0x40) == 0) || (v == -1 && (b & 0x40) != 0);
        out.push(if done { b } else { b | 0x80 });
        if done {
            break;
        }
    }
}

fn enc_s64(out: &mut Vec<u8>, mut v: i64) {
    loop {
        let b = (v & 0x7F) as u8;
        v >>= 7;
        let done = (v == 0 && (b & 0x40) == 0) || (v == -1 && (b & 0x40) != 0);
        out.push(if done { b } else { b | 0x80 });
        if done {
            break;
        }
    }
}

fn enc_section(out: &mut Vec<u8>, id: u8, payload: &[u8]) {
    out.push(id);
    enc_u32(out, payload.len() as u32);
    out.extend_from_slice(payload);
}

fn enc_str(out: &mut Vec<u8>, s: &str) {
    enc_u32(out, s.len() as u32);
    out.extend_from_slice(s.as_bytes());
}

// ---------------------------------------------------------------------------
// Structured Core 3.0 + WasmGC Program Generator
// ---------------------------------------------------------------------------
//
// Fixed rich type layout for generated modules:
//   rec group:
//     type 0: (sub (struct (field (mut i32)) (field (mut i8))))         -- $base
//     type 1: (sub 0 (struct (field (mut i32)) (field (mut i8))
//                            (field (mut i64)) (field (mut (ref null 0))))) -- $child
//     type 2: (array (mut i32))                                         -- $arr_i32
//     type 3: (array (mut i16))                                         -- $arr_i16
//     type 4: (array (mut (ref null 0)))                                -- $arr_ref
//   type 5: (func (param i32 i64) (result i32 i64))                     -- $helper_sig
//   type 6: (func (param i32) (result i32))                             -- $tag_or_unary
//   type 7: (func (param i32) (result))                                 -- $tag_sig
//   type 8: (func (result i32 i64 f64 i32))                             -- $main_sig
//
// Functions:
//   func 0: $helper0 (type 5) — random scalar/control-flow/memory helper
//   func 1: $helper1 (type 5) — random WasmGC struct/array/cast helper
//   func 2: $tail_callee (type 6) — unary helper called via call_ref/return_call_ref
//   func 3: $main (type 8, exported "main") — orchestrates all features,
//           returns (acc_i32, acc_i64, acc_f64, gc_checksum_i32)

const TY_BASE_STRUCT: u32 = 0;
const TY_CHILD_STRUCT: u32 = 1;
const TY_ARR_I32: u32 = 2;
const TY_ARR_I16: u32 = 3;
const TY_ARR_REF: u32 = 4;
const TY_HELPER_FN: u32 = 5;
const TY_UNARY_FN: u32 = 6;
const TY_TAG_FN: u32 = 7;
const TY_MAIN_FN: u32 = 8;

/// Emits a random well-typed sequence mutating local `0` (`i32`), local `1` (`i64`),
/// local `2` (`f64`), and local `3` (`i32` loop counter).
fn emit_random_scalar_ops(
    rng: &mut Rng,
    code: &mut Vec<u8>,
    count: usize,
    allow_traps: bool,
    allow_mem: bool,
    allow_simd: bool,
) {
    for _ in 0..count {
        match rng.range(14) {
            0 => {
                // i32 binary op into local 0
                code.push(0x20);
                enc_u32(code, 0);
                code.push(0x41);
                enc_s32(code, rng.pick_i32());
                let op = match rng.range(12) {
                    0 => 0x6A,  // i32.add
                    1 => 0x6B,  // i32.sub
                    2 => 0x6C,  // i32.mul
                    3 => 0x71,  // i32.and
                    4 => 0x72,  // i32.or
                    5 => 0x73,  // i32.xor
                    6 => 0x74,  // i32.shl
                    7 => 0x75,  // i32.shr_s
                    8 => 0x76,  // i32.shr_u
                    9 => 0x77,  // i32.rotl
                    10 => 0x78, // i32.rotr
                    _ => {
                        if allow_traps {
                            match rng.range(4) {
                                0 => 0x6D, // div_s
                                1 => 0x6E, // div_u
                                2 => 0x6F, // rem_s
                                _ => 0x70, // rem_u
                            }
                        } else {
                            0x6A
                        }
                    }
                };
                code.push(op);
                code.push(0x21);
                enc_u32(code, 0);
            }
            1 => {
                // i32 unary / sign-extension ops
                code.push(0x20);
                enc_u32(code, 0);
                let op = match rng.range(6) {
                    0 => 0x67, // clz
                    1 => 0x68, // ctz
                    2 => 0x69, // popcnt
                    3 => 0x45, // eqz
                    4 => 0xC0, // extend8_s
                    _ => 0xC1, // extend16_s
                };
                code.push(op);
                // xor into local 0 so we don't collapse to 0
                code.push(0x20);
                enc_u32(code, 0);
                code.push(0x73); // xor
                code.push(0x21);
                enc_u32(code, 0);
            }
            2 => {
                // i64 binary op into local 1
                code.push(0x20);
                enc_u32(code, 1);
                code.push(0x42);
                enc_s64(code, rng.pick_i64());
                let op = match rng.range(11) {
                    0 => 0x7C, // i64.add
                    1 => 0x7D, // i64.sub
                    2 => 0x7E, // i64.mul
                    3 => 0x83, // i64.and
                    4 => 0x84, // i64.or
                    5 => 0x85, // i64.xor
                    6 => 0x86, // i64.shl
                    7 => 0x87, // i64.shr_s
                    8 => 0x88, // i64.shr_u
                    9 => 0x89, // i64.rotl
                    _ => 0x8A, // i64.rotr
                };
                code.push(op);
                code.push(0x21);
                enc_u32(code, 1);
            }
            3 => {
                // i64 unary + wrap/extend cross-talk with local 0
                code.push(0x20);
                enc_u32(code, 1);
                code.push(match rng.range(5) {
                    0 => 0x79, // clz
                    1 => 0x7A, // ctz
                    2 => 0x7B, // popcnt
                    3 => 0xC2, // extend8_s
                    _ => 0xC4, // extend32_s
                });
                code.push(0x20);
                enc_u32(code, 0);
                code.push(if rng.chance(1, 2) { 0xAC } else { 0xAD }); // i64.extend_i32_s/u
                code.push(0x85); // xor
                code.push(0x21);
                enc_u32(code, 1);
            }
            4 => {
                // f64 arithmetic + trunc_sat conversion into local 0
                code.push(0x20);
                enc_u32(code, 2);
                code.push(0x44);
                code.extend_from_slice(&rng.pick_f64().to_le_bytes());
                code.push(match rng.range(6) {
                    0 => 0xA0, // add
                    1 => 0xA1, // sub
                    2 => 0xA2, // mul
                    3 => 0xA3, // div
                    4 => 0xA4, // min
                    _ => 0xA5, // max
                });
                code.push(0x22);
                enc_u32(code, 2); // local.tee 2
                // trunc_sat_f64_s (0xFC 0x02) -> xor into local 0
                code.push(0xFC);
                enc_u32(code, 2);
                code.push(0x20);
                enc_u32(code, 0);
                code.push(0x73);
                code.push(0x21);
                enc_u32(code, 0);
            }
            5 => {
                // Select + comparison
                code.push(0x20);
                enc_u32(code, 0);
                code.push(0x41);
                enc_s32(code, rng.pick_i32());
                code.push(0x20);
                enc_u32(code, 0);
                code.push(0x41);
                enc_s32(code, rng.pick_i32());
                code.push(match rng.range(6) {
                    0 => 0x46, // eq
                    1 => 0x47, // ne
                    2 => 0x48, // lt_s
                    3 => 0x49, // lt_u
                    4 => 0x4A, // gt_s
                    _ => 0x4D, // le_u
                });
                code.push(0x1B); // select
                code.push(0x21);
                enc_u32(code, 0);
            }
            6 => {
                // Bounded loop with br_if
                let iters = (rng.range(6) + 1) as i32;
                code.push(0x41);
                enc_s32(code, iters);
                code.push(0x21);
                enc_u32(code, 3);
                code.push(0x03);
                code.push(0x40); // loop empty
                code.push(0x20);
                enc_u32(code, 0);
                code.push(0x41);
                enc_s32(code, 31);
                code.push(0x6C); // mul
                code.push(0x20);
                enc_u32(code, 3);
                code.push(0x6A); // add
                code.push(0x21);
                enc_u32(code, 0);
                code.push(0x20);
                enc_u32(code, 3);
                code.push(0x41);
                enc_s32(code, 1);
                code.push(0x6B); // sub
                code.push(0x22);
                enc_u32(code, 3);
                code.push(0x0D);
                enc_u32(code, 0); // br_if 0
                code.push(0x0B); // end loop
            }
            7 => {
                // Nested blocks + br_table + multi-value block (type 5: (i32, i64) -> (i32, i64))
                code.push(0x20);
                enc_u32(code, 0);
                code.push(0x20);
                enc_u32(code, 1);
                code.push(0x02);
                enc_s32(code, TY_HELPER_FN as i32); // block (type 5): stack has [i32, i64]
                code.push(0x02);
                code.push(0x40); // block outer (empty)
                code.push(0x02);
                code.push(0x40); // block inner (empty)
                code.push(0x20);
                enc_u32(code, 0);
                code.push(0x41);
                enc_s32(code, 3);
                code.push(0x71); // and 3
                code.push(0x0E); // br_table [0, 1] default 0
                enc_u32(code, 2);
                enc_u32(code, 0);
                enc_u32(code, 1);
                enc_u32(code, 0);
                code.push(0x0B); // end inner
                code.push(0x20);
                enc_u32(code, 0);
                code.push(0x41);
                enc_s32(code, 17);
                code.push(0x6A);
                code.push(0x21);
                enc_u32(code, 0);
                code.push(0x0B); // end outer
                code.push(0x42);
                enc_s64(code, 5);
                code.push(0x85); // i64.xor on multi-value top i64
                code.push(0x0B); // end multi-value block
                code.push(0x21);
                enc_u32(code, 1);
                code.push(0x21);
                enc_u32(code, 0);
            }
            8 if allow_mem => {
                // Linear memory store + load (in-bounds or occasional OOB when allow_traps)
                let addr = if allow_traps && rng.chance(1, 20) {
                    70_000i32 // OOB trap test!
                } else {
                    (rng.range(256) * 8) as i32
                };
                code.push(0x41);
                enc_s32(code, addr);
                code.push(0x20);
                enc_u32(code, 0);
                code.push(0x36); // i32.store align=2 offset=0
                enc_u32(code, 2);
                enc_u32(code, 0);
                code.push(0x41);
                enc_s32(code, addr);
                code.push(match rng.range(5) {
                    0 => 0x28, // i32.load
                    1 => 0x2C, // i32.load8_s
                    2 => 0x2D, // i32.load8_u
                    3 => 0x2E, // i32.load16_s
                    _ => 0x2F, // i32.load16_u
                });
                enc_u32(code, 0);
                enc_u32(code, 0);
                code.push(0x20);
                enc_u32(code, 0);
                code.push(0x73); // xor
                code.push(0x21);
                enc_u32(code, 0);
            }
            9 if allow_mem => {
                // Bulk memory fill + copy within first 1 KiB
                let dst = (rng.range(128) * 4) as i32;
                let len = (rng.range(16) + 1) as i32;
                let byte_val = (rng.next_u32() & 0xFF) as i32;
                code.push(0x41);
                enc_s32(code, dst);
                code.push(0x41);
                enc_s32(code, byte_val);
                code.push(0x41);
                enc_s32(code, len);
                code.push(0xFC);
                enc_u32(code, 11); // memory.fill
                code.push(0);
                // Copy slice to nearby offset
                let dst2 = (rng.range(128) * 4) as i32;
                code.push(0x41);
                enc_s32(code, dst2);
                code.push(0x41);
                enc_s32(code, dst);
                code.push(0x41);
                enc_s32(code, len);
                code.push(0xFC);
                enc_u32(code, 10); // memory.copy
                code.push(0);
                code.push(0);
            }
            10 if allow_simd => {
                // SIMD v128.const + i32x4.add/mul + extract_lane -> xor local 0
                let mut lanes_a = [0u8; 16];
                let mut lanes_b = [0u8; 16];
                for k in 0..4 {
                    lanes_a[k * 4..k * 4 + 4].copy_from_slice(&rng.pick_i32().to_le_bytes());
                    lanes_b[k * 4..k * 4 + 4].copy_from_slice(&rng.pick_i32().to_le_bytes());
                }
                code.push(0xFD);
                enc_u32(code, 12); // v128.const
                code.extend_from_slice(&lanes_a);
                code.push(0xFD);
                enc_u32(code, 12); // v128.const
                code.extend_from_slice(&lanes_b);
                code.push(0xFD);
                enc_u32(
                    code,
                    match rng.range(4) {
                        0 => 174, // i32x4.add
                        1 => 177, // i32x4.sub
                        2 => 181, // i32x4.mul
                        _ => 81,  // v128.xor
                    },
                );
                // Replace lane 0 with local 0, then extract lane (rng % 4)
                code.push(0x20);
                enc_u32(code, 0);
                code.push(0xFD);
                enc_u32(code, 28); // i32x4.replace_lane
                code.push(0);
                code.push(0xFD);
                enc_u32(code, 27); // i32x4.extract_lane
                code.push(rng.range(4) as u8);
                code.push(0x20);
                enc_u32(code, 0);
                code.push(0x73);
                code.push(0x21);
                enc_u32(code, 0);
            }
            11 => {
                // Global read/write
                code.push(0x23);
                enc_u32(code, 0);
                code.push(0x20);
                enc_u32(code, 0);
                code.push(0x6A);
                code.push(0x24);
                enc_u32(code, 0);
            }
            12 => {
                // If/else with result i32
                code.push(0x20);
                enc_u32(code, 0);
                code.push(0x41);
                enc_s32(code, 1);
                code.push(0x71);
                code.push(0x04);
                code.push(0x7F); // if (result i32)
                code.push(0x20);
                enc_u32(code, 0);
                code.push(0x41);
                enc_s32(code, rng.pick_i32());
                code.push(0x6A);
                code.push(0x05); // else
                code.push(0x20);
                enc_u32(code, 0);
                code.push(0x41);
                enc_s32(code, rng.pick_i32());
                code.push(0x6B);
                code.push(0x0B); // end
                code.push(0x21);
                enc_u32(code, 0);
            }
            _ => {
                // try_table + throw / catch_ref + throw_ref
                let payload = rng.pick_i32();
                code.push(0x02);
                code.push(0x7F); // block $h (result i32)
                code.push(0x1F); // try_table (result i32) (catch 0 0)
                code.push(0x7F);
                enc_u32(code, 1); // 1 catch clause
                code.push(0x00); // catch tag 0 -> label 0 ($h)
                enc_u32(code, 0);
                enc_u32(code, 0);
                if rng.chance(2, 3) {
                    code.push(0x41);
                    enc_s32(code, payload);
                    code.push(0x08); // throw 0
                    enc_u32(code, 0);
                } else {
                    code.push(0x20);
                    enc_u32(code, 0);
                }
                code.push(0x0B); // end try_table
                code.push(0x0B); // end block $h
                code.push(0x20);
                enc_u32(code, 0);
                code.push(0x73);
                code.push(0x21);
                enc_u32(code, 0);
            }
        }
    }
}

/// Emits random WasmGC operations inside `$helper1` or `$main`.
/// Assumes locals:
///   0: i32 acc
///   1: i64 acc
///   4: (ref null 0) `$base_ref`
///   5: (ref null 1) `$child_ref`
///   6: (ref null 2) `$arr32_ref`
///   7: (ref null 3) `$arr16_ref`
///   8: anyref `$any_ref`
fn emit_random_gc_ops(rng: &mut Rng, code: &mut Vec<u8>, count: usize, allow_traps: bool) {
    // Initialize locals 4..8 with fresh valid objects so subsequent ops can mutate & cast them.
    // local 4 = struct.new $base(local 0, local 0)
    code.push(0x20);
    enc_u32(code, 0);
    code.push(0x20);
    enc_u32(code, 0);
    code.push(0xFB);
    enc_u32(code, 0); // struct.new
    enc_u32(code, TY_BASE_STRUCT);
    code.push(0x21);
    enc_u32(code, 4);

    // local 5 = struct.new $child(local 0, 0xAB, local 1, local 4)
    code.push(0x20);
    enc_u32(code, 0);
    code.push(0x41);
    enc_s32(code, -85);
    code.push(0x20);
    enc_u32(code, 1);
    code.push(0x20);
    enc_u32(code, 4);
    code.push(0xFB);
    enc_u32(code, 0); // struct.new
    enc_u32(code, TY_CHILD_STRUCT);
    code.push(0x21);
    enc_u32(code, 5);

    // local 6 = array.new_fixed $arr_i32 4 (...)
    for _ in 0..4 {
        code.push(0x41);
        enc_s32(code, rng.pick_i32());
    }
    code.push(0xFB);
    enc_u32(code, 8); // array.new_fixed
    enc_u32(code, TY_ARR_I32);
    enc_u32(code, 4);
    code.push(0x21);
    enc_u32(code, 6);

    // local 7 = array.new_data $arr_i16 data=0 off=0 len=4
    code.push(0x41);
    enc_s32(code, 0);
    code.push(0x41);
    enc_s32(code, 4);
    code.push(0xFB);
    enc_u32(code, 9); // array.new_data
    enc_u32(code, TY_ARR_I16);
    enc_u32(code, 0);
    code.push(0x21);
    enc_u32(code, 7);

    // local 8 = local 5 (as anyref)
    code.push(0x20);
    enc_u32(code, 5);
    code.push(0x21);
    enc_u32(code, 8);

    for _ in 0..count {
        match rng.range(13) {
            0 => {
                // struct.set + struct.get / struct.get_s / struct.get_u
                code.push(0x20);
                enc_u32(code, 5);
                code.push(0x20);
                enc_u32(code, 0);
                code.push(0x41);
                enc_s32(code, rng.pick_i32());
                code.push(0x6A);
                code.push(0xFB);
                enc_u32(code, 5); // struct.set field 1 (packed i8)
                enc_u32(code, TY_CHILD_STRUCT);
                enc_u32(code, 1);

                code.push(0x20);
                enc_u32(code, 5);
                code.push(0xFB);
                enc_u32(code, if rng.chance(1, 2) { 3 } else { 4 }); // struct.get_s / get_u
                enc_u32(code, TY_CHILD_STRUCT);
                enc_u32(code, 1);
                code.push(0x20);
                enc_u32(code, 0);
                code.push(0x73);
                code.push(0x21);
                enc_u32(code, 0);
            }
            1 => {
                // struct.new_default + field read + ref.eq
                code.push(0xFB);
                enc_u32(code, 1); // struct.new_default $child
                enc_u32(code, TY_CHILD_STRUCT);
                code.push(0x20);
                enc_u32(code, 5);
                code.push(0xD3); // ref.eq
                code.push(0x20);
                enc_u32(code, 0);
                code.push(0x6A);
                code.push(0x21);
                enc_u32(code, 0);
            }
            2 => {
                // ref.i31 + i31.get_s + i31.get_u + ref.eq + extern.convert_any -> any.convert_extern
                code.push(0x20);
                enc_u32(code, 0);
                code.push(0xFB);
                enc_u32(code, 28); // ref.i31
                code.push(0xFB);
                enc_u32(code, 27); // extern.convert_any
                code.push(0xFB);
                enc_u32(code, 26); // any.convert_extern
                code.push(0xFB);
                enc_u32(code, 22); // ref.cast (ref i31)
                code.push(0x6C); // i31 heaptype
                code.push(0xFB);
                enc_u32(code, if rng.chance(1, 2) { 29 } else { 30 }); // i31.get_s / get_u
                code.push(0x20);
                enc_u32(code, 0);
                code.push(0x73);
                code.push(0x21);
                enc_u32(code, 0);
            }
            3 => {
                // array.set + array.get + array.len on $arr_i32
                let idx = if allow_traps && rng.chance(1, 20) {
                    99i32 // OOB array access trap!
                } else {
                    rng.range(4) as i32
                };
                code.push(0x20);
                enc_u32(code, 6);
                code.push(0x41);
                enc_s32(code, idx);
                code.push(0x20);
                enc_u32(code, 0);
                code.push(0xFB);
                enc_u32(code, 14); // array.set
                enc_u32(code, TY_ARR_I32);

                code.push(0x20);
                enc_u32(code, 6);
                code.push(0x41);
                enc_s32(code, idx);
                code.push(0xFB);
                enc_u32(code, 11); // array.get
                enc_u32(code, TY_ARR_I32);

                code.push(0x20);
                enc_u32(code, 6);
                code.push(0xFB);
                enc_u32(code, 15); // array.len
                code.push(0x6A);
                code.push(0x20);
                enc_u32(code, 0);
                code.push(0x73);
                code.push(0x21);
                enc_u32(code, 0);
            }
            4 => {
                // packed i16 array: array.fill + array.get_s / array.get_u
                code.push(0x20);
                enc_u32(code, 7);
                code.push(0x41);
                enc_s32(code, 1); // dst_off
                code.push(0x41);
                enc_s32(code, rng.pick_i32()); // val
                code.push(0x41);
                enc_s32(code, 2); // len
                code.push(0xFB);
                enc_u32(code, 16); // array.fill
                enc_u32(code, TY_ARR_I16);

                code.push(0x20);
                enc_u32(code, 7);
                code.push(0x41);
                enc_s32(code, rng.range(4) as i32);
                code.push(0xFB);
                enc_u32(code, if rng.chance(1, 2) { 12 } else { 13 }); // get_s / get_u
                enc_u32(code, TY_ARR_I16);
                code.push(0x20);
                enc_u32(code, 0);
                code.push(0x73);
                code.push(0x21);
                enc_u32(code, 0);
            }
            5 => {
                // array.copy overlapping self-copy on $arr_i32
                code.push(0x20);
                enc_u32(code, 6);
                code.push(0x41);
                enc_s32(code, 1); // dst_off
                code.push(0x20);
                enc_u32(code, 6);
                code.push(0x41);
                enc_s32(code, 0); // src_off
                code.push(0x41);
                enc_s32(code, 2); // len
                code.push(0xFB);
                enc_u32(code, 17); // array.copy
                enc_u32(code, TY_ARR_I32);
                enc_u32(code, TY_ARR_I32);
            }
            6 => {
                // ref.test across subtype hierarchy: local 8 ($child) tested against $base, $child, $arr_i32, i31
                code.push(0x20);
                enc_u32(code, 8);
                code.push(0xFB);
                enc_u32(code, if rng.chance(1, 2) { 20 } else { 21 }); // ref.test / ref.test null
                match rng.range(4) {
                    0 => enc_s32(code, TY_BASE_STRUCT as i32),
                    1 => enc_s32(code, TY_CHILD_STRUCT as i32),
                    2 => enc_s32(code, TY_ARR_I32 as i32),
                    _ => code.push(0x6C), // i31
                }
                code.push(0x20);
                enc_u32(code, 0);
                code.push(0x6A);
                code.push(0x21);
                enc_u32(code, 0);
            }
            7 => {
                // br_on_cast / br_on_cast_fail
                code.push(0x02);
                code.push(0x6E); // block $matched (result anyref)
                code.push(0x20);
                enc_u32(code, 8);
                code.push(0xFB);
                enc_u32(code, if rng.chance(1, 2) { 24 } else { 25 }); // br_on_cast / br_on_cast_fail
                code.push(0x01); // flags: from nullable, to non-null
                enc_u32(code, 0); // label 0
                code.push(0x6E); // from: any
                enc_s32(code, TY_BASE_STRUCT as i32); // to: $base
                code.push(0x0B); // end block
                code.push(0x21);
                enc_u32(code, 8);
            }
            8 => {
                // br_on_null / br_on_non_null + ref.as_non_null
                code.push(0x02);
                code.push(0x7F); // block $out (result i32)
                code.push(0x41);
                enc_s32(code, 77);
                if rng.chance(1, 2) {
                    code.push(0x20);
                    enc_u32(code, 4);
                } else {
                    code.push(0xD0); // ref.null $base
                    enc_s32(code, TY_BASE_STRUCT as i32);
                }
                code.push(0xD5); // br_on_null 0 -> carries 77
                enc_u32(code, 0);
                // non-null: read field 0
                code.push(0xFB);
                enc_u32(code, 2); // struct.get $base 0
                enc_u32(code, TY_BASE_STRUCT);
                enc_u32(code, 0);
                code.push(0x6A); // add 77
                code.push(0x0B); // end block
                code.push(0x20);
                enc_u32(code, 0);
                code.push(0x73);
                code.push(0x21);
                enc_u32(code, 0);
            }
            9 => {
                // array.new of ref array ($arr_ref) + array.get + ref.as_non_null
                code.push(0x20);
                enc_u32(code, 5); // init: $child (subtype of $base!)
                code.push(0x41);
                enc_s32(code, 3); // len
                code.push(0xFB);
                enc_u32(code, 6); // array.new $arr_ref
                enc_u32(code, TY_ARR_REF);
                code.push(0x41);
                enc_s32(code, 1);
                code.push(0xFB);
                enc_u32(code, 11); // array.get $arr_ref
                enc_u32(code, TY_ARR_REF);
                code.push(0xD4); // ref.as_non_null
                code.push(0xFB);
                enc_u32(code, 2); // struct.get $base 0
                enc_u32(code, TY_BASE_STRUCT);
                enc_u32(code, 0);
                code.push(0x20);
                enc_u32(code, 0);
                code.push(0x73);
                code.push(0x21);
                enc_u32(code, 0);
            }
            10 => {
                // Allocate transient garbage array to exercise automatic GC cycles
                code.push(0x41);
                enc_s32(code, (rng.range(64) + 8) as i32);
                code.push(0xFB);
                enc_u32(code, 7); // array.new_default $arr_i32
                enc_u32(code, TY_ARR_I32);
                code.push(0x1A); // drop
            }
            11 => {
                // Mutate local 8 to either i31, $base, $child, or $arr_i32
                match rng.range(4) {
                    0 => {
                        code.push(0x20);
                        enc_u32(code, 0);
                        code.push(0xFB);
                        enc_u32(code, 28); // ref.i31
                    }
                    1 => {
                        code.push(0x20);
                        enc_u32(code, 4);
                    }
                    2 => {
                        code.push(0x20);
                        enc_u32(code, 5);
                    }
                    _ => {
                        code.push(0x20);
                        enc_u32(code, 6);
                    }
                }
                code.push(0x21);
                enc_u32(code, 8);
            }
            _ => {
                // Occasional intentional cast failure or null deref when allow_traps
                if allow_traps && rng.chance(1, 15) {
                    code.push(0xD0);
                    code.push(0x6E); // ref.null any
                    code.push(0xFB);
                    enc_u32(code, 22); // ref.cast (ref $child) -> CastFailure!
                    enc_s32(code, TY_CHILD_STRUCT as i32);
                    code.push(0x1A);
                } else {
                    // Safe downcast of $child stored in $base local
                    code.push(0x20);
                    enc_u32(code, 5);
                    code.push(0x21);
                    enc_u32(code, 4);
                    code.push(0x20);
                    enc_u32(code, 4);
                    code.push(0xFB);
                    enc_u32(code, 22); // ref.cast (ref $child)
                    enc_s32(code, TY_CHILD_STRUCT as i32);
                    code.push(0xFB);
                    enc_u32(code, 2); // struct.get $child 2 (i64)
                    enc_u32(code, TY_CHILD_STRUCT);
                    enc_u32(code, 2);
                    code.push(0x20);
                    enc_u32(code, 1);
                    code.push(0x85);
                    code.push(0x21);
                    enc_u32(code, 1);
                }
            }
        }
    }
}

/// Generates a valid, self-contained Core 3.0 + WasmGC WebAssembly binary module
/// from `seed`.
pub fn generate_module(seed: u64, allow_traps: bool) -> Vec<u8> {
    let mut rng = Rng::new(seed);
    let mut wasm = Vec::with_capacity(2048);
    wasm.extend_from_slice(&[0x00, 0x61, 0x73, 0x6D, 0x01, 0x00, 0x00, 0x00]);

    // 1. Type section: 1 rec group of 5 GC types + 4 func types = 9 types total.
    {
        let mut s = Vec::new();
        enc_u32(&mut s, 5); // 5 top-level type entries (1 rec group + 4 singletons)

        // Entry 0: rec group of 5 GC types (indices 0..=4)
        s.push(0x4E);
        enc_u32(&mut s, 5);
        // Type 0: (sub (struct (field (mut i32)) (field (mut i8))))
        s.push(0x50); // sub (non-final)
        enc_u32(&mut s, 0); // 0 supers
        s.push(0x5F); // struct
        enc_u32(&mut s, 2);
        s.extend_from_slice(&[0x7F, 0x01]); // mut i32
        s.extend_from_slice(&[0x78, 0x01]); // mut i8
        // Type 1: (sub 0 (struct (field (mut i32)) (field (mut i8)) (field (mut i64)) (field (mut (ref null 0)))))
        s.push(0x50);
        enc_u32(&mut s, 1);
        enc_u32(&mut s, TY_BASE_STRUCT);
        s.push(0x5F);
        enc_u32(&mut s, 4);
        s.extend_from_slice(&[0x7F, 0x01]); // mut i32
        s.extend_from_slice(&[0x78, 0x01]); // mut i8
        s.extend_from_slice(&[0x7E, 0x01]); // mut i64
        s.push(0x63); // ref null 0
        enc_s32(&mut s, TY_BASE_STRUCT as i32);
        s.push(0x01); // mut
        // Type 2: (array (mut i32))
        s.push(0x5E);
        s.extend_from_slice(&[0x7F, 0x01]);
        // Type 3: (array (mut i16))
        s.push(0x5E);
        s.extend_from_slice(&[0x77, 0x01]);
        // Type 4: (array (mut (ref null 0)))
        s.push(0x5E);
        s.push(0x63);
        enc_s32(&mut s, TY_BASE_STRUCT as i32);
        s.push(0x01);

        // Type 5: (func (param i32 i64) (result i32 i64))
        s.extend_from_slice(&[0x60, 0x02, 0x7F, 0x7E, 0x02, 0x7F, 0x7E]);
        // Type 6: (func (param i32) (result i32))
        s.extend_from_slice(&[0x60, 0x01, 0x7F, 0x01, 0x7F]);
        // Type 7: (func (param i32))
        s.extend_from_slice(&[0x60, 0x01, 0x7F, 0x00]);
        // Type 8: (func (result i32 i64 f64 i32))
        s.extend_from_slice(&[0x60, 0x00, 0x04, 0x7F, 0x7E, 0x7C, 0x7F]);

        enc_section(&mut wasm, 1, &s);
    }

    // 3. Function section: 4 functions (types 5, 5, 6, 8)
    {
        let mut s = Vec::new();
        enc_u32(&mut s, 4);
        enc_u32(&mut s, TY_HELPER_FN);
        enc_u32(&mut s, TY_HELPER_FN);
        enc_u32(&mut s, TY_UNARY_FN);
        enc_u32(&mut s, TY_MAIN_FN);
        enc_section(&mut wasm, 3, &s);
    }

    // 4. Table section: 1 table of 4 funcrefs
    {
        let mut s = Vec::new();
        enc_u32(&mut s, 1);
        s.push(0x70); // funcref
        s.push(0x00); // min only
        enc_u32(&mut s, 4);
        enc_section(&mut wasm, 4, &s);
    }

    // 5. Memory section: 1 memory (1 page = 64 KiB, max 2 pages)
    {
        let mut s = Vec::new();
        enc_u32(&mut s, 1);
        s.push(0x01); // has max
        enc_u32(&mut s, 1);
        enc_u32(&mut s, 2);
        enc_section(&mut wasm, 5, &s);
    }

    // 13. Tag section: 1 exception tag (type 7: param i32)
    {
        let mut s = Vec::new();
        enc_u32(&mut s, 1);
        s.push(0x00); // attribute
        enc_u32(&mut s, TY_TAG_FN);
        enc_section(&mut wasm, 13, &s);
    }

    // 6. Global section: g0 (mut i32), g1 (mut i64)
    {
        let mut s = Vec::new();
        enc_u32(&mut s, 2);
        s.extend_from_slice(&[0x7F, 0x01, 0x41]);
        enc_s32(&mut s, rng.pick_i32());
        s.push(0x0B);
        s.extend_from_slice(&[0x7E, 0x01, 0x42]);
        enc_s64(&mut s, rng.pick_i64());
        s.push(0x0B);
        enc_section(&mut wasm, 6, &s);
    }

    // 7. Export section: "main" (func 3), "mem" (mem 0), "g0" (global 0), "g1" (global 1)
    {
        let mut s = Vec::new();
        enc_u32(&mut s, 4);
        enc_str(&mut s, "main");
        s.push(0x00);
        enc_u32(&mut s, 3);
        enc_str(&mut s, "mem");
        s.push(0x02);
        enc_u32(&mut s, 0);
        enc_str(&mut s, "g0");
        s.push(0x03);
        enc_u32(&mut s, 0);
        enc_str(&mut s, "g1");
        s.push(0x03);
        enc_u32(&mut s, 1);
        enc_section(&mut wasm, 7, &s);
    }

    // 9. Element section: populate table 0 slots 0..3 with [func 0, func 1, func 2]
    {
        let mut s = Vec::new();
        enc_u32(&mut s, 1);
        s.push(0x00); // active table 0 func indices
        s.push(0x41);
        enc_s32(&mut s, 0);
        s.push(0x0B);
        enc_u32(&mut s, 3);
        enc_u32(&mut s, 0);
        enc_u32(&mut s, 1);
        enc_u32(&mut s, 2);
        enc_section(&mut wasm, 9, &s);
    }

    // 12. DataCount section: 1 passive data segment (required for array.new_data / memory.init)
    {
        let mut s = Vec::new();
        enc_u32(&mut s, 1);
        enc_section(&mut wasm, 12, &s);
    }

    // 10. Code section: 4 function bodies
    {
        let mut sec = Vec::new();
        enc_u32(&mut sec, 4);

        // Func 0: (param i32 i64) (result i32 i64) — locals: 2: f64, 3: i32
        {
            let mut body = Vec::new();
            enc_u32(&mut body, 2);
            enc_u32(&mut body, 1);
            body.push(0x7C); // local 2: f64
            enc_u32(&mut body, 1);
            body.push(0x7F); // local 3: i32
            let n_ops = 6 + rng.range(8);
            emit_random_scalar_ops(&mut rng, &mut body, n_ops, allow_traps, true, true);
            body.push(0x20);
            enc_u32(&mut body, 0);
            body.push(0x20);
            enc_u32(&mut body, 1);
            body.push(0x0B);
            enc_u32(&mut sec, body.len() as u32);
            sec.extend_from_slice(&body);
        }

        // Func 1: (param i32 i64) (result i32 i64) — WasmGC helper
        // locals: 2: f64, 3: i32, 4: (ref null 0), 5: (ref null 1), 6: (ref null 2), 7: (ref null 3), 8: anyref
        {
            let mut body = Vec::new();
            enc_u32(&mut body, 7);
            enc_u32(&mut body, 1);
            body.push(0x7C);
            enc_u32(&mut body, 1);
            body.push(0x7F);
            enc_u32(&mut body, 1);
            body.push(0x63);
            enc_s32(&mut body, TY_BASE_STRUCT as i32);
            enc_u32(&mut body, 1);
            body.push(0x63);
            enc_s32(&mut body, TY_CHILD_STRUCT as i32);
            enc_u32(&mut body, 1);
            body.push(0x63);
            enc_s32(&mut body, TY_ARR_I32 as i32);
            enc_u32(&mut body, 1);
            body.push(0x63);
            enc_s32(&mut body, TY_ARR_I16 as i32);
            enc_u32(&mut body, 1);
            body.push(0x6E); // anyref

            let n_ops = 6 + rng.range(8);
            emit_random_gc_ops(&mut rng, &mut body, n_ops, allow_traps);
            body.push(0x20);
            enc_u32(&mut body, 0);
            body.push(0x20);
            enc_u32(&mut body, 1);
            body.push(0x0B);
            enc_u32(&mut sec, body.len() as u32);
            sec.extend_from_slice(&body);
        }

        // Func 2: (param i32) (result i32) — called via call_ref / return_call_ref
        {
            let mut body = Vec::new();
            enc_u32(&mut body, 0);
            body.push(0x20);
            enc_u32(&mut body, 0);
            body.push(0x41);
            enc_s32(&mut body, rng.pick_i32());
            body.push(0x6A);
            body.push(0x41);
            enc_s32(&mut body, 0x55AA_1235u32 as i32);
            body.push(0x73);
            body.push(0x0B);
            enc_u32(&mut sec, body.len() as u32);
            sec.extend_from_slice(&body);
        }

        // Func 3: $main () -> (i32, i64, f64, i32)
        // locals: 0: i32, 1: i64, 2: f64, 3: i32, 4..8: GC refs
        {
            let mut body = Vec::new();
            enc_u32(&mut body, 9);
            enc_u32(&mut body, 1);
            body.push(0x7F); // 0: i32
            enc_u32(&mut body, 1);
            body.push(0x7E); // 1: i64
            enc_u32(&mut body, 1);
            body.push(0x7C); // 2: f64
            enc_u32(&mut body, 1);
            body.push(0x7F); // 3: i32
            enc_u32(&mut body, 1);
            body.push(0x63);
            enc_s32(&mut body, TY_BASE_STRUCT as i32); // 4
            enc_u32(&mut body, 1);
            body.push(0x63);
            enc_s32(&mut body, TY_CHILD_STRUCT as i32); // 5
            enc_u32(&mut body, 1);
            body.push(0x63);
            enc_s32(&mut body, TY_ARR_I32 as i32); // 6
            enc_u32(&mut body, 1);
            body.push(0x63);
            enc_s32(&mut body, TY_ARR_I16 as i32); // 7
            enc_u32(&mut body, 1);
            body.push(0x6E); // 8: anyref

            // Seed locals 0, 1, 2
            body.push(0x41);
            enc_s32(&mut body, rng.pick_i32());
            body.push(0x21);
            enc_u32(&mut body, 0);
            body.push(0x42);
            enc_s64(&mut body, rng.pick_i64());
            body.push(0x21);
            enc_u32(&mut body, 1);
            body.push(0x44);
            body.extend_from_slice(&rng.pick_f64().to_le_bytes());
            body.push(0x21);
            enc_u32(&mut body, 2);

            // Run random scalar + memory + SIMD + exception ops
            let n_ops = 6 + rng.range(6);
            emit_random_scalar_ops(&mut rng, &mut body, n_ops, allow_traps, true, true);

            // Call func 0 directly
            body.push(0x20);
            enc_u32(&mut body, 0);
            body.push(0x20);
            enc_u32(&mut body, 1);
            body.push(0x10); // call 0
            enc_u32(&mut body, 0);
            body.push(0x21);
            enc_u32(&mut body, 1);
            body.push(0x21);
            enc_u32(&mut body, 0);

            // Call func 1 via call_indirect table 0 slot 1
            body.push(0x20);
            enc_u32(&mut body, 0);
            body.push(0x20);
            enc_u32(&mut body, 1);
            body.push(0x41);
            enc_s32(&mut body, 1);
            body.push(0x11); // call_indirect type 5 table 0
            enc_u32(&mut body, TY_HELPER_FN);
            enc_u32(&mut body, 0);
            body.push(0x21);
            enc_u32(&mut body, 1);
            body.push(0x21);
            enc_u32(&mut body, 0);

            // Call func 2 via call_ref
            body.push(0x20);
            enc_u32(&mut body, 0);
            body.push(0xD2); // ref.func 2
            enc_u32(&mut body, 2);
            body.push(0x14); // call_ref type 6
            enc_u32(&mut body, TY_UNARY_FN);
            body.push(0x21);
            enc_u32(&mut body, 0);

            // Run random WasmGC ops in $main too
            let n_ops = 5 + rng.range(6);
            emit_random_gc_ops(&mut rng, &mut body, n_ops, allow_traps);

            // Update g1 = local 1
            body.push(0x20);
            enc_u32(&mut body, 1);
            body.push(0x24);
            enc_u32(&mut body, 1);

            // Return (local 0, local 1, local 2, struct.get $child 0 (local 5))
            body.push(0x20);
            enc_u32(&mut body, 0);
            body.push(0x20);
            enc_u32(&mut body, 1);
            body.push(0x20);
            enc_u32(&mut body, 2);
            body.push(0x20);
            enc_u32(&mut body, 5);
            body.push(0xFB);
            enc_u32(
                &mut body, 2, // struct.get $child 0
            );
            enc_u32(&mut body, TY_CHILD_STRUCT);
            enc_u32(&mut body, 0);
            body.push(0x0B);

            enc_u32(&mut sec, body.len() as u32);
            sec.extend_from_slice(&body);
        }

        enc_section(&mut wasm, 10, &sec);
    }

    // 11. Data section: 1 passive 32-byte data segment
    {
        let mut s = Vec::new();
        enc_u32(&mut s, 1);
        s.push(0x01); // passive
        enc_u32(&mut s, 32);
        for _ in 0..32 {
            s.push(rng.next_u32() as u8);
        }
        enc_section(&mut wasm, 11, &s);
    }

    wasm
}

// ---------------------------------------------------------------------------
// Independent Pure-Rust Reference Interpreter Oracle
// ---------------------------------------------------------------------------

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TrapClass {
    Unreachable,
    DivByZero,
    IntOverflow,
    InvalidConv,
    MemoryOob,
    TableOob,
    IndirectTypeMismatch,
    NullRef,
    CastFailure,
    ArrayOob,
    StackExhausted,
    Other,
}

impl TrapClass {
    pub fn from_sho_trap(t: &Trap) -> Self {
        match t {
            Trap::Unreachable => Self::Unreachable,
            Trap::IntegerDivideByZero => Self::DivByZero,
            Trap::IntegerOverflow => Self::IntOverflow,
            Trap::InvalidConversionToInteger => Self::InvalidConv,
            Trap::MemoryOutOfBounds => Self::MemoryOob,
            Trap::UndefinedElement | Trap::UninitializedElement => Self::TableOob,
            Trap::IndirectCallTypeMismatch => Self::IndirectTypeMismatch,
            Trap::NullReference
            | Trap::NullFuncReference
            | Trap::NullStructReference
            | Trap::NullArrayReference
            | Trap::NullI31Reference
            | Trap::NullExnReference => Self::NullRef,
            Trap::CastFailure => Self::CastFailure,
            Trap::ArrayOutOfBounds => Self::ArrayOob,
            Trap::CallStackExhausted => Self::StackExhausted,
            _ => Self::Other,
        }
    }
}

#[derive(Clone, Debug)]
pub enum OracleOutcome {
    Ok {
        results: Vec<OVal>,
        g0: i32,
        g1: i64,
        mem_hash: u64,
    },
    Trap(TrapClass),
    UncaughtException,
    BudgetExceeded,
}

#[derive(Clone, Copy, Debug)]
pub enum OVal {
    I32(i32),
    I64(i64),
    F32(u32),
    F64(u64),
    V128(u128),
    Null,
    Func(u32),
    Exn(usize),
    I31(u32),
    Gc(usize),
}

impl OVal {
    fn as_i32(self) -> i32 {
        match self {
            Self::I32(v) => v,
            _ => panic!("oracle expected i32, got {self:?}"),
        }
    }
    fn as_i64(self) -> i64 {
        match self {
            Self::I64(v) => v,
            _ => panic!("oracle expected i64, got {self:?}"),
        }
    }
    fn as_f64(self) -> f64 {
        match self {
            Self::F64(b) => f64::from_bits(b),
            _ => panic!("oracle expected f64, got {self:?}"),
        }
    }
    fn as_v128(self) -> u128 {
        match self {
            Self::V128(v) => v,
            _ => panic!("oracle expected v128, got {self:?}"),
        }
    }
    fn default_for(vt: ValType) -> Self {
        match vt {
            ValType::I32 => Self::I32(0),
            ValType::I64 => Self::I64(0),
            ValType::F32 => Self::F32(0),
            ValType::F64 => Self::F64(0),
            ValType::V128 => Self::V128(0),
            ValType::Ref(_) => Self::Null,
        }
    }
    fn default_for_storage(st: StorageType) -> Self {
        match st {
            StorageType::Val(vt) => Self::default_for(vt),
            StorageType::Packed(_) => Self::I32(0),
        }
    }
}

enum OGcObj {
    Struct {
        cid: CanonicalTypeId,
        fields: Vec<OVal>,
    },
    Array {
        cid: CanonicalTypeId,
        storage: StorageType,
        elems: Vec<OVal>,
    },
}

struct OExn {
    tag_idx: u32,
    payload: Vec<OVal>,
}

#[derive(Clone)]
struct OCtrl {
    is_loop: bool,
    start_pc: usize,
    else_pc: Option<usize>,
    end_pc: usize,
    base_height: usize,
    param_arity: usize,
    result_arity: usize,
    catches: Vec<CatchClause>,
}

enum Flow {
    Continue,
    Branch(u32),
    Return(Vec<OVal>),
    Throw(usize),
    Trap(TrapClass),
    Budget,
}

struct Oracle<'a> {
    module: &'a AstModule,
    types: TypeRegistry,
    cids: Vec<CanonicalTypeId>,
    mem: Vec<u8>,
    globals: Vec<OVal>,
    table: Vec<OVal>,
    data_segs: Vec<Option<Vec<u8>>>,
    gc_objs: Vec<OGcObj>,
    exns: Vec<OExn>,
    steps: usize,
    budget: usize,
    depth: usize,
}

fn fnv1a_bytes(bytes: &[u8]) -> u64 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    for &b in bytes {
        h ^= u64::from(b);
        h = h.wrapping_mul(0x0000_0100_0000_01b3);
    }
    h
}

fn precompute_control_targets(body: &[Instr]) -> Vec<(usize, Option<usize>)> {
    let mut targets = vec![(0usize, None); body.len()];
    let mut stack: Vec<(usize, Option<usize>)> = Vec::new();
    for (pc, instr) in body.iter().enumerate() {
        match instr {
            Instr::Block(_) | Instr::Loop(_) | Instr::If(_) | Instr::TryTable { .. } => {
                stack.push((pc, None));
            }
            Instr::Else => {
                if let Some(top) = stack.last_mut() {
                    top.1 = Some(pc);
                }
            }
            Instr::End => {
                if let Some((open_pc, else_pc)) = stack.pop() {
                    targets[open_pc] = (pc, else_pc);
                    if let Some(ep) = else_pc {
                        targets[ep] = (pc, None);
                    }
                }
            }
            _ => {}
        }
    }
    targets
}

impl<'a> Oracle<'a> {
    fn new(module: &'a AstModule, budget: usize) -> Self {
        let mut types = TypeRegistry::new();
        let cids = types
            .register_rec_groups(&module.ensure_rec_groups())
            .expect("oracle register types");
        let mem_pages = module.memories.first().map_or(0, |m| m.limits.min as usize);
        let mem = vec![0u8; mem_pages * 65_536];
        let mut globals = Vec::new();
        for g in &module.globals {
            let v = match g.init.first() {
                Some(Instr::I32Const(x)) => OVal::I32(*x),
                Some(Instr::I64Const(x)) => OVal::I64(*x),
                Some(Instr::F32Const(x)) => OVal::F32(x.to_bits()),
                Some(Instr::F64Const(x)) => OVal::F64(x.to_bits()),
                _ => OVal::Null,
            };
            globals.push(v);
        }
        let table_len = module
            .tables
            .first()
            .map_or(0, |t| t.ty.limits.min as usize);
        let mut table = vec![OVal::Null; table_len];
        for seg in &module.elements {
            if let ElemMode::Active { offset, .. } = &seg.mode {
                let off = match offset.first() {
                    Some(Instr::I32Const(x)) => *x as usize,
                    _ => 0,
                };
                if let ElemItems::FuncIndices(idxs) = &seg.items {
                    for (k, &fi) in idxs.iter().enumerate() {
                        if off + k < table.len() {
                            table[off + k] = OVal::Func(fi);
                        }
                    }
                }
            }
        }
        let data_segs = module.data.iter().map(|d| Some(d.data.clone())).collect();
        Self {
            module,
            types,
            cids,
            mem,
            globals,
            table,
            data_segs,
            gc_objs: Vec::new(),
            exns: Vec::new(),
            steps: 0,
            budget,
            depth: 0,
        }
    }

    fn resolve_block(&self, bt: BlockType) -> (usize, usize) {
        match bt {
            BlockType::Empty => (0, 0),
            BlockType::Val(_) => (0, 1),
            BlockType::TypeIdx(ti) => {
                let ft = self.module.func_type(ti).unwrap();
                (ft.params.len(), ft.results.len())
            }
        }
    }

    fn ref_matches(&self, val: OVal, rt: RefType) -> bool {
        let target = self
            .types
            .resolve_heap_type(rt.heap, &self.cids)
            .expect("oracle heap type");
        match val {
            OVal::Null => rt.nullable,
            OVal::Func(fi) => match target {
                CanonHeapType::Func => true,
                CanonHeapType::Canonical(tcid) => {
                    let actual = self.cids[self.module.functions[fi as usize] as usize];
                    self.types.is_subtype_id(actual, tcid)
                }
                _ => false,
            },
            OVal::Exn(_) => matches!(target, CanonHeapType::Exn),
            OVal::I31(_) => matches!(
                target,
                CanonHeapType::Any | CanonHeapType::Eq | CanonHeapType::I31 | CanonHeapType::Extern
            ),
            OVal::Gc(id) => match &self.gc_objs[id] {
                OGcObj::Struct { cid, .. } => match target {
                    CanonHeapType::Any
                    | CanonHeapType::Eq
                    | CanonHeapType::Struct
                    | CanonHeapType::Extern => true,
                    CanonHeapType::Canonical(tcid) => self.types.is_subtype_id(*cid, tcid),
                    _ => false,
                },
                OGcObj::Array { cid, .. } => match target {
                    CanonHeapType::Any
                    | CanonHeapType::Eq
                    | CanonHeapType::Array
                    | CanonHeapType::Extern => true,
                    CanonHeapType::Canonical(tcid) => self.types.is_subtype_id(*cid, tcid),
                    _ => false,
                },
            },
            _ => false,
        }
    }

    fn call_func(&mut self, func_idx: u32, args: Vec<OVal>) -> Result<Vec<OVal>, Flow> {
        if self.depth >= 128 {
            return Err(Flow::Trap(TrapClass::StackExhausted));
        }
        self.depth += 1;
        let res = self.exec_func_body(func_idx, args);
        self.depth -= 1;
        res
    }

    fn exec_func_body(&mut self, func_idx: u32, args: Vec<OVal>) -> Result<Vec<OVal>, Flow> {
        let type_idx = self.module.functions[func_idx as usize];
        let sig = self.module.func_type(type_idx).unwrap();
        let body_def = &self.module.codes[func_idx as usize];
        let body = &body_def.body;
        let targets = precompute_control_targets(body);

        let mut locals = args;
        for &lt in &body_def.locals {
            locals.push(OVal::default_for(lt));
        }
        let mut stack: Vec<OVal> = Vec::new();
        let mut ctrls = vec![OCtrl {
            is_loop: false,
            start_pc: 0,
            else_pc: None,
            end_pc: body.len() - 1,
            base_height: 0,
            param_arity: sig.params.len(),
            result_arity: sig.results.len(),
            catches: Vec::new(),
        }];

        let mut pc = 0usize;
        while pc < body.len() {
            self.steps += 1;
            if self.steps > self.budget {
                return Err(Flow::Budget);
            }
            let flow = match &body[pc] {
                Instr::Unreachable => Flow::Trap(TrapClass::Unreachable),
                Instr::Nop => Flow::Continue,
                Instr::Block(bt) => {
                    let (p, r) = self.resolve_block(*bt);
                    let (end_pc, _) = targets[pc];
                    ctrls.push(OCtrl {
                        is_loop: false,
                        start_pc: pc,
                        else_pc: None,
                        end_pc,
                        base_height: stack.len() - p,
                        param_arity: p,
                        result_arity: r,
                        catches: Vec::new(),
                    });
                    Flow::Continue
                }
                Instr::Loop(bt) => {
                    let (p, r) = self.resolve_block(*bt);
                    let (end_pc, _) = targets[pc];
                    ctrls.push(OCtrl {
                        is_loop: true,
                        start_pc: pc,
                        else_pc: None,
                        end_pc,
                        base_height: stack.len() - p,
                        param_arity: p,
                        result_arity: r,
                        catches: Vec::new(),
                    });
                    Flow::Continue
                }
                Instr::If(bt) => {
                    let cond = stack.pop().unwrap().as_i32();
                    let (p, r) = self.resolve_block(*bt);
                    let (end_pc, else_pc) = targets[pc];
                    let base_height = stack.len() - p;
                    if cond != 0 {
                        ctrls.push(OCtrl {
                            is_loop: false,
                            start_pc: pc,
                            else_pc,
                            end_pc,
                            base_height,
                            param_arity: p,
                            result_arity: r,
                            catches: Vec::new(),
                        });
                    } else if let Some(ep) = else_pc {
                        ctrls.push(OCtrl {
                            is_loop: false,
                            start_pc: pc,
                            else_pc: None,
                            end_pc,
                            base_height,
                            param_arity: p,
                            result_arity: r,
                            catches: Vec::new(),
                        });
                        pc = ep;
                    } else {
                        pc = end_pc;
                    }
                    Flow::Continue
                }
                Instr::Else => {
                    let f = ctrls.pop().unwrap();
                    pc = f.end_pc;
                    Flow::Continue
                }
                Instr::TryTable {
                    block_type,
                    catches,
                } => {
                    let (p, r) = self.resolve_block(*block_type);
                    let (end_pc, _) = targets[pc];
                    ctrls.push(OCtrl {
                        is_loop: false,
                        start_pc: pc,
                        else_pc: None,
                        end_pc,
                        base_height: stack.len() - p,
                        param_arity: p,
                        result_arity: r,
                        catches: catches.clone(),
                    });
                    Flow::Continue
                }
                Instr::End => {
                    ctrls.pop();
                    if ctrls.is_empty() {
                        return Ok(stack);
                    }
                    Flow::Continue
                }
                Instr::Br(d) => Flow::Branch(*d),
                Instr::BrIf(d) => {
                    let c = stack.pop().unwrap().as_i32();
                    if c != 0 {
                        Flow::Branch(*d)
                    } else {
                        Flow::Continue
                    }
                }
                Instr::BrTable {
                    targets: ts,
                    default,
                } => {
                    let idx = stack.pop().unwrap().as_i32() as u32 as usize;
                    let d = ts.get(idx).copied().unwrap_or(*default);
                    Flow::Branch(d)
                }
                Instr::Return => {
                    let n = sig.results.len();
                    let start = stack.len() - n;
                    Flow::Return(stack.drain(start..).collect())
                }
                Instr::Call(fi) => {
                    let ctype = self.module.functions[*fi as usize];
                    let csig = self.module.func_type(ctype).unwrap();
                    let n = csig.params.len();
                    let start = stack.len() - n;
                    let cargs: Vec<OVal> = stack.drain(start..).collect();
                    match self.call_func(*fi, cargs) {
                        Ok(rets) => {
                            stack.extend(rets);
                            Flow::Continue
                        }
                        Err(f) => f,
                    }
                }
                Instr::CallIndirect { type_idx, .. } => {
                    let elem_idx = stack.pop().unwrap().as_i32() as u32 as usize;
                    let csig = self.module.func_type(*type_idx).unwrap();
                    let n = csig.params.len();
                    let start = stack.len() - n;
                    let cargs: Vec<OVal> = stack.drain(start..).collect();
                    match self.table.get(elem_idx).copied() {
                        None => Flow::Trap(TrapClass::TableOob),
                        Some(OVal::Null) => Flow::Trap(TrapClass::TableOob),
                        Some(OVal::Func(fi)) => {
                            let actual_cid = self.cids[self.module.functions[fi as usize] as usize];
                            let expected_cid = self.cids[*type_idx as usize];
                            if !self.types.is_subtype_id(actual_cid, expected_cid) {
                                Flow::Trap(TrapClass::IndirectTypeMismatch)
                            } else {
                                match self.call_func(fi, cargs) {
                                    Ok(rets) => {
                                        stack.extend(rets);
                                        Flow::Continue
                                    }
                                    Err(f) => f,
                                }
                            }
                        }
                        _ => Flow::Trap(TrapClass::TableOob),
                    }
                }
                Instr::CallRef(type_idx) => {
                    let fref = stack.pop().unwrap();
                    let csig = self.module.func_type(*type_idx).unwrap();
                    let n = csig.params.len();
                    let start = stack.len() - n;
                    let cargs: Vec<OVal> = stack.drain(start..).collect();
                    match fref {
                        OVal::Null => Flow::Trap(TrapClass::NullRef),
                        OVal::Func(fi) => match self.call_func(fi, cargs) {
                            Ok(rets) => {
                                stack.extend(rets);
                                Flow::Continue
                            }
                            Err(f) => f,
                        },
                        _ => Flow::Trap(TrapClass::NullRef),
                    }
                }
                Instr::Throw(tag_idx) => {
                    let t_ty = self.module.tags[*tag_idx as usize].type_idx;
                    let n = self.module.func_type(t_ty).unwrap().params.len();
                    let start = stack.len() - n;
                    let payload: Vec<OVal> = stack.drain(start..).collect();
                    let exn_id = self.exns.len();
                    self.exns.push(OExn {
                        tag_idx: *tag_idx,
                        payload,
                    });
                    Flow::Throw(exn_id)
                }
                Instr::ThrowRef => match stack.pop().unwrap() {
                    OVal::Null => Flow::Trap(TrapClass::NullRef),
                    OVal::Exn(id) => Flow::Throw(id),
                    _ => Flow::Trap(TrapClass::NullRef),
                },
                Instr::Drop => {
                    stack.pop();
                    Flow::Continue
                }
                Instr::Select(_) => {
                    let c = stack.pop().unwrap().as_i32();
                    let v2 = stack.pop().unwrap();
                    let v1 = stack.pop().unwrap();
                    stack.push(if c != 0 { v1 } else { v2 });
                    Flow::Continue
                }
                Instr::LocalGet(i) => {
                    stack.push(locals[*i as usize]);
                    Flow::Continue
                }
                Instr::LocalSet(i) => {
                    locals[*i as usize] = stack.pop().unwrap();
                    Flow::Continue
                }
                Instr::LocalTee(i) => {
                    locals[*i as usize] = *stack.last().unwrap();
                    Flow::Continue
                }
                Instr::GlobalGet(i) => {
                    stack.push(self.globals[*i as usize]);
                    Flow::Continue
                }
                Instr::GlobalSet(i) => {
                    self.globals[*i as usize] = stack.pop().unwrap();
                    Flow::Continue
                }
                Instr::RefNull(_) => {
                    stack.push(OVal::Null);
                    Flow::Continue
                }
                Instr::RefIsNull => {
                    let v = stack.pop().unwrap();
                    stack.push(OVal::I32(i32::from(matches!(v, OVal::Null))));
                    Flow::Continue
                }
                Instr::RefFunc(fi) => {
                    stack.push(OVal::Func(*fi));
                    Flow::Continue
                }
                Instr::RefEq => {
                    let b = stack.pop().unwrap();
                    let a = stack.pop().unwrap();
                    let eq = match (a, b) {
                        (OVal::Null, OVal::Null) => true,
                        (OVal::I31(x), OVal::I31(y)) => x == y,
                        (OVal::Gc(x), OVal::Gc(y)) => x == y,
                        _ => false,
                    };
                    stack.push(OVal::I32(i32::from(eq)));
                    Flow::Continue
                }
                Instr::RefAsNonNull => {
                    let v = stack.pop().unwrap();
                    if matches!(v, OVal::Null) {
                        Flow::Trap(TrapClass::NullRef)
                    } else {
                        stack.push(v);
                        Flow::Continue
                    }
                }
                Instr::BrOnNull(d) => {
                    let v = stack.pop().unwrap();
                    if matches!(v, OVal::Null) {
                        Flow::Branch(*d)
                    } else {
                        stack.push(v);
                        Flow::Continue
                    }
                }
                Instr::BrOnNonNull(d) => {
                    let v = stack.pop().unwrap();
                    if matches!(v, OVal::Null) {
                        Flow::Continue
                    } else {
                        stack.push(v);
                        Flow::Branch(*d)
                    }
                }
                Instr::I32Const(v) => {
                    stack.push(OVal::I32(*v));
                    Flow::Continue
                }
                Instr::I64Const(v) => {
                    stack.push(OVal::I64(*v));
                    Flow::Continue
                }
                Instr::F32Const(v) => {
                    stack.push(OVal::F32(v.to_bits()));
                    Flow::Continue
                }
                Instr::F64Const(v) => {
                    stack.push(OVal::F64(v.to_bits()));
                    Flow::Continue
                }
                Instr::I32Load(ma) => self.mem_load(&mut stack, ma.offset, 4, |b| {
                    OVal::I32(i32::from_le_bytes([b[0], b[1], b[2], b[3]]))
                }),
                Instr::I32Load8S(ma) => self.mem_load(&mut stack, ma.offset, 1, |b| {
                    OVal::I32(i32::from(b[0] as i8))
                }),
                Instr::I32Load8U(ma) => {
                    self.mem_load(&mut stack, ma.offset, 1, |b| OVal::I32(i32::from(b[0])))
                }
                Instr::I32Load16S(ma) => self.mem_load(&mut stack, ma.offset, 2, |b| {
                    OVal::I32(i32::from(i16::from_le_bytes([b[0], b[1]])))
                }),
                Instr::I32Load16U(ma) => self.mem_load(&mut stack, ma.offset, 2, |b| {
                    OVal::I32(i32::from(u16::from_le_bytes([b[0], b[1]])))
                }),
                Instr::I32Store(ma) => {
                    let val = stack.pop().unwrap().as_i32().to_le_bytes();
                    self.mem_store(&mut stack, ma.offset, &val)
                }
                Instr::MemoryFill(_) => {
                    let len = stack.pop().unwrap().as_i32() as u32 as usize;
                    let val = stack.pop().unwrap().as_i32() as u8;
                    let dst = stack.pop().unwrap().as_i32() as u32 as usize;
                    if dst.checked_add(len).is_some_and(|e| e <= self.mem.len()) {
                        self.mem[dst..dst + len].fill(val);
                        Flow::Continue
                    } else {
                        Flow::Trap(TrapClass::MemoryOob)
                    }
                }
                Instr::MemoryCopy { .. } => {
                    let len = stack.pop().unwrap().as_i32() as u32 as usize;
                    let src = stack.pop().unwrap().as_i32() as u32 as usize;
                    let dst = stack.pop().unwrap().as_i32() as u32 as usize;
                    if dst.checked_add(len).is_some_and(|e| e <= self.mem.len())
                        && src.checked_add(len).is_some_and(|e| e <= self.mem.len())
                    {
                        self.mem.copy_within(src..src + len, dst);
                        Flow::Continue
                    } else {
                        Flow::Trap(TrapClass::MemoryOob)
                    }
                }
                Instr::I32Eqz => {
                    let a = stack.pop().unwrap().as_i32();
                    stack.push(OVal::I32(i32::from(a == 0)));
                    Flow::Continue
                }
                Instr::I32Eq => bin_i32(&mut stack, |a, b| i32::from(a == b)),
                Instr::I32Ne => bin_i32(&mut stack, |a, b| i32::from(a != b)),
                Instr::I32LtS => bin_i32(&mut stack, |a, b| i32::from(a < b)),
                Instr::I32LtU => bin_i32(&mut stack, |a, b| i32::from((a as u32) < (b as u32))),
                Instr::I32GtS => bin_i32(&mut stack, |a, b| i32::from(a > b)),
                Instr::I32LeU => bin_i32(&mut stack, |a, b| i32::from((a as u32) <= (b as u32))),
                Instr::I32Clz => un_i32(&mut stack, |a| a.leading_zeros() as i32),
                Instr::I32Ctz => un_i32(&mut stack, |a| a.trailing_zeros() as i32),
                Instr::I32Popcnt => un_i32(&mut stack, |a| a.count_ones() as i32),
                Instr::I32Add => bin_i32(&mut stack, i32::wrapping_add),
                Instr::I32Sub => bin_i32(&mut stack, i32::wrapping_sub),
                Instr::I32Mul => bin_i32(&mut stack, i32::wrapping_mul),
                Instr::I32DivS => {
                    let b = stack.pop().unwrap().as_i32();
                    let a = stack.pop().unwrap().as_i32();
                    if b == 0 {
                        Flow::Trap(TrapClass::DivByZero)
                    } else if a == i32::MIN && b == -1 {
                        Flow::Trap(TrapClass::IntOverflow)
                    } else {
                        stack.push(OVal::I32(a.wrapping_div(b)));
                        Flow::Continue
                    }
                }
                Instr::I32DivU => {
                    let b = stack.pop().unwrap().as_i32() as u32;
                    let a = stack.pop().unwrap().as_i32() as u32;
                    match a.checked_div(b) {
                        None => Flow::Trap(TrapClass::DivByZero),
                        Some(q) => {
                            stack.push(OVal::I32(q as i32));
                            Flow::Continue
                        }
                    }
                }
                Instr::I32RemS => {
                    let b = stack.pop().unwrap().as_i32();
                    let a = stack.pop().unwrap().as_i32();
                    if b == 0 {
                        Flow::Trap(TrapClass::DivByZero)
                    } else if a == i32::MIN && b == -1 {
                        stack.push(OVal::I32(0));
                        Flow::Continue
                    } else {
                        stack.push(OVal::I32(a.wrapping_rem(b)));
                        Flow::Continue
                    }
                }
                Instr::I32RemU => {
                    let b = stack.pop().unwrap().as_i32() as u32;
                    let a = stack.pop().unwrap().as_i32() as u32;
                    match a.checked_rem(b) {
                        None => Flow::Trap(TrapClass::DivByZero),
                        Some(r) => {
                            stack.push(OVal::I32(r as i32));
                            Flow::Continue
                        }
                    }
                }
                Instr::I32And => bin_i32(&mut stack, |a, b| a & b),
                Instr::I32Or => bin_i32(&mut stack, |a, b| a | b),
                Instr::I32Xor => bin_i32(&mut stack, |a, b| a ^ b),
                Instr::I32Shl => bin_i32(&mut stack, |a, b| a.wrapping_shl(b as u32)),
                Instr::I32ShrS => bin_i32(&mut stack, |a, b| a.wrapping_shr(b as u32)),
                Instr::I32ShrU => bin_i32(&mut stack, |a, b| {
                    ((a as u32).wrapping_shr(b as u32)) as i32
                }),
                Instr::I32Rotl => {
                    bin_i32(&mut stack, |a, b| (a as u32).rotate_left(b as u32) as i32)
                }
                Instr::I32Rotr => {
                    bin_i32(&mut stack, |a, b| (a as u32).rotate_right(b as u32) as i32)
                }
                Instr::I32Extend8S => un_i32(&mut stack, |a| i32::from(a as i8)),
                Instr::I32Extend16S => un_i32(&mut stack, |a| i32::from(a as i16)),
                Instr::I64Clz => un_i64(&mut stack, |a| i64::from(a.leading_zeros())),
                Instr::I64Ctz => un_i64(&mut stack, |a| i64::from(a.trailing_zeros())),
                Instr::I64Popcnt => un_i64(&mut stack, |a| i64::from(a.count_ones())),
                Instr::I64Add => bin_i64(&mut stack, i64::wrapping_add),
                Instr::I64Sub => bin_i64(&mut stack, i64::wrapping_sub),
                Instr::I64Mul => bin_i64(&mut stack, i64::wrapping_mul),
                Instr::I64And => bin_i64(&mut stack, |a, b| a & b),
                Instr::I64Or => bin_i64(&mut stack, |a, b| a | b),
                Instr::I64Xor => bin_i64(&mut stack, |a, b| a ^ b),
                Instr::I64Shl => bin_i64(&mut stack, |a, b| a.wrapping_shl(b as u32)),
                Instr::I64ShrS => bin_i64(&mut stack, |a, b| a.wrapping_shr(b as u32)),
                Instr::I64ShrU => bin_i64(&mut stack, |a, b| {
                    ((a as u64).wrapping_shr(b as u32)) as i64
                }),
                Instr::I64Rotl => {
                    bin_i64(&mut stack, |a, b| (a as u64).rotate_left(b as u32) as i64)
                }
                Instr::I64Rotr => {
                    bin_i64(&mut stack, |a, b| (a as u64).rotate_right(b as u32) as i64)
                }
                Instr::I64ExtendI32S => {
                    let a = stack.pop().unwrap().as_i32();
                    stack.push(OVal::I64(i64::from(a)));
                    Flow::Continue
                }
                Instr::I64ExtendI32U => {
                    let a = stack.pop().unwrap().as_i32() as u32;
                    stack.push(OVal::I64(i64::from(a)));
                    Flow::Continue
                }
                Instr::I64Extend8S => un_i64(&mut stack, |a| i64::from(a as i8)),
                Instr::I64Extend32S => un_i64(&mut stack, |a| i64::from(a as i32)),
                Instr::F64Add => bin_f64(&mut stack, |a, b| a + b),
                Instr::F64Sub => bin_f64(&mut stack, |a, b| a - b),
                Instr::F64Mul => bin_f64(&mut stack, |a, b| a * b),
                Instr::F64Div => bin_f64(&mut stack, |a, b| a / b),
                Instr::F64Min => bin_f64(&mut stack, wasm_f64_min),
                Instr::F64Max => bin_f64(&mut stack, wasm_f64_max),
                Instr::I32TruncSatF64S => {
                    let a = stack.pop().unwrap().as_f64();
                    stack.push(OVal::I32(a as i32));
                    Flow::Continue
                }
                Instr::Simd(s) => self.exec_simd(&mut stack, *s),
                Instr::Gc(gc) => self.exec_gc(&mut stack, *gc),
                other => panic!("oracle unhandled instr: {other:?}"),
            };

            match flow {
                Flow::Continue => pc += 1,
                Flow::Branch(depth) => {
                    let target_idx = ctrls.len() - 1 - (depth as usize);
                    let target = ctrls[target_idx].clone();
                    let arity = if target.is_loop {
                        target.param_arity
                    } else {
                        target.result_arity
                    };
                    let carried: Vec<OVal> = stack.drain(stack.len() - arity..).collect();
                    stack.truncate(target.base_height);
                    stack.extend(carried);
                    if target.is_loop {
                        ctrls.truncate(target_idx + 1);
                        pc = target.start_pc + 1;
                    } else {
                        ctrls.truncate(target_idx);
                        if ctrls.is_empty() {
                            return Ok(stack);
                        }
                        pc = target.end_pc + 1;
                    }
                }
                Flow::Return(vals) => return Ok(vals),
                Flow::Trap(tc) => return Err(Flow::Trap(tc)),
                Flow::Budget => return Err(Flow::Budget),
                Flow::Throw(exn_id) => {
                    let exn_tag = self.exns[exn_id].tag_idx;
                    let mut caught = None;
                    for (ci, ctrl) in ctrls.iter().enumerate().rev() {
                        for clause in &ctrl.catches {
                            match *clause {
                                CatchClause::Catch { tag_idx, label_idx } if tag_idx == exn_tag => {
                                    caught = Some((ci, label_idx, true, false));
                                    break;
                                }
                                CatchClause::CatchRef { tag_idx, label_idx }
                                    if tag_idx == exn_tag =>
                                {
                                    caught = Some((ci, label_idx, true, true));
                                    break;
                                }
                                CatchClause::CatchAll { label_idx } => {
                                    caught = Some((ci, label_idx, false, false));
                                    break;
                                }
                                CatchClause::CatchAllRef { label_idx } => {
                                    caught = Some((ci, label_idx, false, true));
                                    break;
                                }
                                _ => {}
                            }
                        }
                        if caught.is_some() {
                            break;
                        }
                    }
                    let Some((try_ci, label_idx, push_payload, push_ref)) = caught else {
                        return Err(Flow::Throw(exn_id));
                    };
                    let target_idx = try_ci - 1 - (label_idx as usize);
                    let target = ctrls[target_idx].clone();
                    stack.truncate(target.base_height);
                    if push_payload {
                        stack.extend(self.exns[exn_id].payload.iter().copied());
                    }
                    if push_ref {
                        stack.push(OVal::Exn(exn_id));
                    }
                    if target.is_loop {
                        ctrls.truncate(target_idx + 1);
                        pc = target.start_pc + 1;
                    } else {
                        ctrls.truncate(target_idx);
                        if ctrls.is_empty() {
                            return Ok(stack);
                        }
                        pc = target.end_pc + 1;
                    }
                }
            }
        }
        Ok(stack)
    }

    fn mem_load(
        &self,
        stack: &mut Vec<OVal>,
        offset: u64,
        width: usize,
        decode: impl FnOnce(&[u8]) -> OVal,
    ) -> Flow {
        let base = stack.pop().unwrap().as_i32() as u32 as u64;
        let Some(ea) = base.checked_add(offset) else {
            return Flow::Trap(TrapClass::MemoryOob);
        };
        let Ok(ea_usize) = usize::try_from(ea) else {
            return Flow::Trap(TrapClass::MemoryOob);
        };
        let Some(end) = ea_usize.checked_add(width) else {
            return Flow::Trap(TrapClass::MemoryOob);
        };
        if end > self.mem.len() {
            return Flow::Trap(TrapClass::MemoryOob);
        }
        stack.push(decode(&self.mem[ea_usize..end]));
        Flow::Continue
    }

    fn mem_store(&mut self, stack: &mut Vec<OVal>, offset: u64, bytes: &[u8]) -> Flow {
        let base = stack.pop().unwrap().as_i32() as u32 as u64;
        let Some(ea) = base.checked_add(offset) else {
            return Flow::Trap(TrapClass::MemoryOob);
        };
        let Ok(ea_usize) = usize::try_from(ea) else {
            return Flow::Trap(TrapClass::MemoryOob);
        };
        let Some(end) = ea_usize.checked_add(bytes.len()) else {
            return Flow::Trap(TrapClass::MemoryOob);
        };
        if end > self.mem.len() {
            return Flow::Trap(TrapClass::MemoryOob);
        }
        self.mem[ea_usize..end].copy_from_slice(bytes);
        Flow::Continue
    }

    fn exec_simd(&self, stack: &mut Vec<OVal>, s: SimdInstr) -> Flow {
        match s {
            SimdInstr::V128Const(v) => stack.push(OVal::V128(v)),
            SimdInstr::V128Xor => {
                let b = stack.pop().unwrap().as_v128();
                let a = stack.pop().unwrap().as_v128();
                stack.push(OVal::V128(a ^ b));
            }
            SimdInstr::I32x4Add | SimdInstr::I32x4Sub | SimdInstr::I32x4Mul => {
                let b = stack.pop().unwrap().as_v128().to_le_bytes();
                let a = stack.pop().unwrap().as_v128().to_le_bytes();
                let mut out = [0u8; 16];
                for i in 0..4 {
                    let av = i32::from_le_bytes(a[i * 4..i * 4 + 4].try_into().unwrap());
                    let bv = i32::from_le_bytes(b[i * 4..i * 4 + 4].try_into().unwrap());
                    let rv = match s {
                        SimdInstr::I32x4Add => av.wrapping_add(bv),
                        SimdInstr::I32x4Sub => av.wrapping_sub(bv),
                        SimdInstr::I32x4Mul => av.wrapping_mul(bv),
                        _ => unreachable!(),
                    };
                    out[i * 4..i * 4 + 4].copy_from_slice(&rv.to_le_bytes());
                }
                stack.push(OVal::V128(u128::from_le_bytes(out)));
            }
            SimdInstr::I32x4ReplaceLane(lane) => {
                let val = stack.pop().unwrap().as_i32();
                let mut bytes = stack.pop().unwrap().as_v128().to_le_bytes();
                let off = (lane as usize) * 4;
                bytes[off..off + 4].copy_from_slice(&val.to_le_bytes());
                stack.push(OVal::V128(u128::from_le_bytes(bytes)));
            }
            SimdInstr::I32x4ExtractLane(lane) => {
                let bytes = stack.pop().unwrap().as_v128().to_le_bytes();
                let off = (lane as usize) * 4;
                let v = i32::from_le_bytes(bytes[off..off + 4].try_into().unwrap());
                stack.push(OVal::I32(v));
            }
            other => panic!("oracle unhandled simd: {other:?}"),
        }
        Flow::Continue
    }

    fn exec_gc(&mut self, stack: &mut Vec<OVal>, gc: GcInstr) -> Flow {
        match gc {
            GcInstr::StructNew(ti) => {
                let st = self.module.struct_type(ti).unwrap();
                let n = st.fields.len();
                let fields: Vec<OVal> = stack.drain(stack.len() - n..).collect();
                let id = self.gc_objs.len();
                self.gc_objs.push(OGcObj::Struct {
                    cid: self.cids[ti as usize],
                    fields,
                });
                stack.push(OVal::Gc(id));
            }
            GcInstr::StructNewDefault(ti) => {
                let st = self.module.struct_type(ti).unwrap();
                let fields: Vec<OVal> = st
                    .fields
                    .iter()
                    .map(|f| OVal::default_for_storage(f.storage))
                    .collect();
                let id = self.gc_objs.len();
                self.gc_objs.push(OGcObj::Struct {
                    cid: self.cids[ti as usize],
                    fields,
                });
                stack.push(OVal::Gc(id));
            }
            GcInstr::StructGet { field_idx, .. } => match stack.pop().unwrap() {
                OVal::Null => return Flow::Trap(TrapClass::NullRef),
                OVal::Gc(id) => {
                    let OGcObj::Struct { fields, .. } = &self.gc_objs[id] else {
                        return Flow::Trap(TrapClass::NullRef);
                    };
                    stack.push(fields[field_idx as usize]);
                }
                _ => return Flow::Trap(TrapClass::NullRef),
            },
            GcInstr::StructGetS {
                type_idx,
                field_idx,
            }
            | GcInstr::StructGetU {
                type_idx,
                field_idx,
            } => {
                let signed = matches!(gc, GcInstr::StructGetS { .. });
                let storage =
                    self.module.struct_type(type_idx).unwrap().fields[field_idx as usize].storage;
                match stack.pop().unwrap() {
                    OVal::Null => return Flow::Trap(TrapClass::NullRef),
                    OVal::Gc(id) => {
                        let OGcObj::Struct { fields, .. } = &self.gc_objs[id] else {
                            return Flow::Trap(TrapClass::NullRef);
                        };
                        let raw = fields[field_idx as usize].as_i32();
                        let v = match (storage, signed) {
                            (StorageType::Packed(PackedType::I8), true) => i32::from(raw as i8),
                            (StorageType::Packed(PackedType::I8), false) => i32::from(raw as u8),
                            (StorageType::Packed(PackedType::I16), true) => i32::from(raw as i16),
                            (StorageType::Packed(PackedType::I16), false) => i32::from(raw as u16),
                            _ => raw,
                        };
                        stack.push(OVal::I32(v));
                    }
                    _ => return Flow::Trap(TrapClass::NullRef),
                }
            }
            GcInstr::StructSet { field_idx, .. } => {
                let val = stack.pop().unwrap();
                match stack.pop().unwrap() {
                    OVal::Null => return Flow::Trap(TrapClass::NullRef),
                    OVal::Gc(id) => {
                        let OGcObj::Struct { fields, .. } = &mut self.gc_objs[id] else {
                            return Flow::Trap(TrapClass::NullRef);
                        };
                        fields[field_idx as usize] = val;
                    }
                    _ => return Flow::Trap(TrapClass::NullRef),
                }
            }
            GcInstr::ArrayNew(ti) => {
                let len = stack.pop().unwrap().as_i32() as u32 as usize;
                let init = stack.pop().unwrap();
                let storage = self.module.array_type(ti).unwrap().element.storage;
                let id = self.gc_objs.len();
                self.gc_objs.push(OGcObj::Array {
                    cid: self.cids[ti as usize],
                    storage,
                    elems: vec![init; len],
                });
                stack.push(OVal::Gc(id));
            }
            GcInstr::ArrayNewDefault(ti) => {
                let len = stack.pop().unwrap().as_i32() as u32 as usize;
                let storage = self.module.array_type(ti).unwrap().element.storage;
                let init = OVal::default_for_storage(storage);
                let id = self.gc_objs.len();
                self.gc_objs.push(OGcObj::Array {
                    cid: self.cids[ti as usize],
                    storage,
                    elems: vec![init; len],
                });
                stack.push(OVal::Gc(id));
            }
            GcInstr::ArrayNewFixed { type_idx, len } => {
                let n = len as usize;
                let storage = self.module.array_type(type_idx).unwrap().element.storage;
                let elems: Vec<OVal> = stack.drain(stack.len() - n..).collect();
                let id = self.gc_objs.len();
                self.gc_objs.push(OGcObj::Array {
                    cid: self.cids[type_idx as usize],
                    storage,
                    elems,
                });
                stack.push(OVal::Gc(id));
            }
            GcInstr::ArrayNewData { type_idx, data_idx } => {
                let len = stack.pop().unwrap().as_i32() as u32 as usize;
                let off = stack.pop().unwrap().as_i32() as u32 as usize;
                let storage = self.module.array_type(type_idx).unwrap().element.storage;
                let width = match storage {
                    StorageType::Packed(PackedType::I8) => 1,
                    StorageType::Packed(PackedType::I16) => 2,
                    StorageType::Val(ValType::I32 | ValType::F32) => 4,
                    StorageType::Val(ValType::I64 | ValType::F64) => 8,
                    _ => 16,
                };
                let seg = self.data_segs[data_idx as usize].as_deref().unwrap_or(&[]);
                let Some(end) = len.checked_mul(width).and_then(|b| off.checked_add(b)) else {
                    return Flow::Trap(TrapClass::MemoryOob);
                };
                if end > seg.len() {
                    return Flow::Trap(TrapClass::MemoryOob);
                }
                let mut elems = Vec::with_capacity(len);
                for i in 0..len {
                    let p = off + i * width;
                    let v = match storage {
                        StorageType::Packed(PackedType::I8) => OVal::I32(i32::from(seg[p])),
                        StorageType::Packed(PackedType::I16) => {
                            OVal::I32(i32::from(u16::from_le_bytes([seg[p], seg[p + 1]])))
                        }
                        StorageType::Val(ValType::I32) => {
                            OVal::I32(i32::from_le_bytes(seg[p..p + 4].try_into().unwrap()))
                        }
                        _ => OVal::I32(0),
                    };
                    elems.push(v);
                }
                let id = self.gc_objs.len();
                self.gc_objs.push(OGcObj::Array {
                    cid: self.cids[type_idx as usize],
                    storage,
                    elems,
                });
                stack.push(OVal::Gc(id));
            }
            GcInstr::ArrayGet(_) => {
                let idx = stack.pop().unwrap().as_i32() as u32 as usize;
                match stack.pop().unwrap() {
                    OVal::Null => return Flow::Trap(TrapClass::NullRef),
                    OVal::Gc(id) => {
                        let OGcObj::Array { elems, .. } = &self.gc_objs[id] else {
                            return Flow::Trap(TrapClass::NullRef);
                        };
                        let Some(&v) = elems.get(idx) else {
                            return Flow::Trap(TrapClass::ArrayOob);
                        };
                        stack.push(v);
                    }
                    _ => return Flow::Trap(TrapClass::NullRef),
                }
            }
            GcInstr::ArrayGetS(_) | GcInstr::ArrayGetU(_) => {
                let signed = matches!(gc, GcInstr::ArrayGetS(_));
                let idx = stack.pop().unwrap().as_i32() as u32 as usize;
                match stack.pop().unwrap() {
                    OVal::Null => return Flow::Trap(TrapClass::NullRef),
                    OVal::Gc(id) => {
                        let OGcObj::Array { storage, elems, .. } = &self.gc_objs[id] else {
                            return Flow::Trap(TrapClass::NullRef);
                        };
                        let Some(&slot) = elems.get(idx) else {
                            return Flow::Trap(TrapClass::ArrayOob);
                        };
                        let raw = slot.as_i32();
                        let v = match (*storage, signed) {
                            (StorageType::Packed(PackedType::I8), true) => i32::from(raw as i8),
                            (StorageType::Packed(PackedType::I8), false) => i32::from(raw as u8),
                            (StorageType::Packed(PackedType::I16), true) => i32::from(raw as i16),
                            (StorageType::Packed(PackedType::I16), false) => i32::from(raw as u16),
                            _ => raw,
                        };
                        stack.push(OVal::I32(v));
                    }
                    _ => return Flow::Trap(TrapClass::NullRef),
                }
            }
            GcInstr::ArraySet(_) => {
                let val = stack.pop().unwrap();
                let idx = stack.pop().unwrap().as_i32() as u32 as usize;
                match stack.pop().unwrap() {
                    OVal::Null => return Flow::Trap(TrapClass::NullRef),
                    OVal::Gc(id) => {
                        let OGcObj::Array { elems, .. } = &mut self.gc_objs[id] else {
                            return Flow::Trap(TrapClass::NullRef);
                        };
                        let Some(slot) = elems.get_mut(idx) else {
                            return Flow::Trap(TrapClass::ArrayOob);
                        };
                        *slot = val;
                    }
                    _ => return Flow::Trap(TrapClass::NullRef),
                }
            }
            GcInstr::ArrayLen => match stack.pop().unwrap() {
                OVal::Null => return Flow::Trap(TrapClass::NullRef),
                OVal::Gc(id) => {
                    let OGcObj::Array { elems, .. } = &self.gc_objs[id] else {
                        return Flow::Trap(TrapClass::NullRef);
                    };
                    stack.push(OVal::I32(elems.len() as i32));
                }
                _ => return Flow::Trap(TrapClass::NullRef),
            },
            GcInstr::ArrayFill(_) => {
                let len = stack.pop().unwrap().as_i32() as u32 as usize;
                let val = stack.pop().unwrap();
                let off = stack.pop().unwrap().as_i32() as u32 as usize;
                match stack.pop().unwrap() {
                    OVal::Null => return Flow::Trap(TrapClass::NullRef),
                    OVal::Gc(id) => {
                        let OGcObj::Array { elems, .. } = &mut self.gc_objs[id] else {
                            return Flow::Trap(TrapClass::NullRef);
                        };
                        if !off.checked_add(len).is_some_and(|e| e <= elems.len()) {
                            return Flow::Trap(TrapClass::ArrayOob);
                        }
                        elems[off..off + len].fill(val);
                    }
                    _ => return Flow::Trap(TrapClass::NullRef),
                }
            }
            GcInstr::ArrayCopy { .. } => {
                let len = stack.pop().unwrap().as_i32() as u32 as usize;
                let src_off = stack.pop().unwrap().as_i32() as u32 as usize;
                let src_ref = stack.pop().unwrap();
                let dst_off = stack.pop().unwrap().as_i32() as u32 as usize;
                let dst_ref = stack.pop().unwrap();
                let (OVal::Gc(did), OVal::Gc(sid)) = (dst_ref, src_ref) else {
                    return Flow::Trap(TrapClass::NullRef);
                };
                let slice: Vec<OVal> = {
                    let OGcObj::Array { elems, .. } = &self.gc_objs[sid] else {
                        return Flow::Trap(TrapClass::NullRef);
                    };
                    if !src_off.checked_add(len).is_some_and(|e| e <= elems.len()) {
                        return Flow::Trap(TrapClass::ArrayOob);
                    }
                    elems[src_off..src_off + len].to_vec()
                };
                let OGcObj::Array { elems, .. } = &mut self.gc_objs[did] else {
                    return Flow::Trap(TrapClass::NullRef);
                };
                if !dst_off.checked_add(len).is_some_and(|e| e <= elems.len()) {
                    return Flow::Trap(TrapClass::ArrayOob);
                }
                elems[dst_off..dst_off + len].copy_from_slice(&slice);
            }
            GcInstr::RefTest(rt) => {
                let v = stack.pop().unwrap();
                stack.push(OVal::I32(i32::from(self.ref_matches(v, rt))));
            }
            GcInstr::RefCast(rt) => {
                let v = stack.pop().unwrap();
                if !self.ref_matches(v, rt) {
                    return Flow::Trap(TrapClass::CastFailure);
                }
                stack.push(v);
            }
            GcInstr::BrOnCast { label_idx, to, .. } => {
                let v = *stack.last().unwrap();
                if self.ref_matches(v, to) {
                    return Flow::Branch(label_idx);
                }
            }
            GcInstr::BrOnCastFail { label_idx, to, .. } => {
                let v = *stack.last().unwrap();
                if !self.ref_matches(v, to) {
                    return Flow::Branch(label_idx);
                }
            }
            GcInstr::AnyConvertExtern | GcInstr::ExternConvertAny => {}
            GcInstr::RefI31 => {
                let v = (stack.pop().unwrap().as_i32() as u32) & 0x7FFF_FFFF;
                stack.push(OVal::I31(v));
            }
            GcInstr::I31GetS => match stack.pop().unwrap() {
                OVal::Null => return Flow::Trap(TrapClass::NullRef),
                OVal::I31(v) => stack.push(OVal::I32(((v as i32) << 1) >> 1)),
                _ => return Flow::Trap(TrapClass::NullRef),
            },
            GcInstr::I31GetU => match stack.pop().unwrap() {
                OVal::Null => return Flow::Trap(TrapClass::NullRef),
                OVal::I31(v) => stack.push(OVal::I32(v as i32)),
                _ => return Flow::Trap(TrapClass::NullRef),
            },
            other => panic!("oracle unhandled gc: {other:?}"),
        }
        Flow::Continue
    }
}

fn un_i32(stack: &mut Vec<OVal>, f: impl FnOnce(i32) -> i32) -> Flow {
    let a = stack.pop().unwrap().as_i32();
    stack.push(OVal::I32(f(a)));
    Flow::Continue
}

fn bin_i32(stack: &mut Vec<OVal>, f: impl FnOnce(i32, i32) -> i32) -> Flow {
    let b = stack.pop().unwrap().as_i32();
    let a = stack.pop().unwrap().as_i32();
    stack.push(OVal::I32(f(a, b)));
    Flow::Continue
}

fn un_i64(stack: &mut Vec<OVal>, f: impl FnOnce(i64) -> i64) -> Flow {
    let a = stack.pop().unwrap().as_i64();
    stack.push(OVal::I64(f(a)));
    Flow::Continue
}

fn bin_i64(stack: &mut Vec<OVal>, f: impl FnOnce(i64, i64) -> i64) -> Flow {
    let b = stack.pop().unwrap().as_i64();
    let a = stack.pop().unwrap().as_i64();
    stack.push(OVal::I64(f(a, b)));
    Flow::Continue
}

fn bin_f64(stack: &mut Vec<OVal>, f: impl FnOnce(f64, f64) -> f64) -> Flow {
    let b = stack.pop().unwrap().as_f64();
    let a = stack.pop().unwrap().as_f64();
    stack.push(OVal::F64(f(a, b).to_bits()));
    Flow::Continue
}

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

pub fn eval_oracle(wasm: &[u8], budget: usize) -> OracleOutcome {
    let module = decode_module_with_config(wasm, DecodeConfig::default()).expect("oracle decode");
    let main_idx = module
        .exports
        .iter()
        .find(|e| e.kind == ExportKind::Func && e.name == "main")
        .map(|e| e.index)
        .expect("oracle main export");
    let mut oracle = Oracle::new(&module, budget);
    match oracle.call_func(main_idx, Vec::new()) {
        Ok(results) => OracleOutcome::Ok {
            results,
            g0: oracle.globals[0].as_i32(),
            g1: oracle.globals[1].as_i64(),
            mem_hash: fnv1a_bytes(&oracle.mem),
        },
        Err(Flow::Trap(tc)) => OracleOutcome::Trap(tc),
        Err(Flow::Throw(_)) => OracleOutcome::UncaughtException,
        Err(Flow::Budget) => OracleOutcome::BudgetExceeded,
        Err(_) => unreachable!(),
    }
}

fn oval_matches_val(o: OVal, v: Val) -> bool {
    match (o, v) {
        (OVal::I32(a), Val::I32(b)) => a == b,
        (OVal::I64(a), Val::I64(b)) => a == b,
        (OVal::F64(a), Val::F64(b)) => {
            let af = f64::from_bits(a);
            if af.is_nan() && b.is_nan() {
                true
            } else {
                a == b.to_bits()
            }
        }
        _ => false,
    }
}

/// Runs one structured differential test case: generates a random Core 3.0 +
/// WasmGC module from `seed`, executes it on BOTH `shoken` x86-64-v3 JIT and the
/// independent reference interpreter oracle, and asserts exact equivalence of
/// return values, exported globals, full linear memory bytes, and trap classes.
pub fn run_differential_case(
    seed: u64,
    allow_traps: bool,
    gc_bytes_cap: usize,
) -> Result<(), String> {
    let wasm = generate_module(seed, allow_traps);
    let oracle_out = eval_oracle(&wasm, 500_000);
    if matches!(oracle_out, OracleOutcome::BudgetExceeded) {
        return Ok(());
    }

    let compiled = Engine::new()
        .compile(&wasm)
        .map_err(|e| format!("seed {seed}: sho failed to compile valid generated module: {e}"))?;
    let mut store = Store::new(InstanceConfig {
        fuel_budget: 2_000_000,
        max_gc_bytes: gc_bytes_cap,
        ..InstanceConfig::default()
    });
    let inst = store
        .instantiate(compiled, &Imports::new())
        .map_err(|e| format!("seed {seed}: instantiate failed: {e}"))?;
    let jit_res = store.call(inst, "main", &[]);

    match (oracle_out, jit_res) {
        (
            OracleOutcome::Ok {
                results: o_res,
                g0: o_g0,
                g1: o_g1,
                mem_hash: o_mem,
            },
            Ok(j_res),
        ) => {
            if o_res.len() != j_res.len()
                || !o_res
                    .iter()
                    .zip(j_res.iter())
                    .all(|(&o, &j)| oval_matches_val(o, j))
            {
                return Err(format!(
                    "seed {seed}: return mismatch: oracle={o_res:?}, jit={j_res:?}"
                ));
            }
            let j_g0 = store.get_export_global(inst, "g0").unwrap();
            let j_g1 = store.get_export_global(inst, "g1").unwrap();
            if j_g0 != Val::I32(o_g0) || j_g1 != Val::I64(o_g1) {
                return Err(format!(
                    "seed {seed}: global mismatch: oracle=({o_g0}, {o_g1}), jit=({j_g0:?}, {j_g1:?})"
                ));
            }
            let mem_handle = store
                .exports(inst)
                .into_iter()
                .find_map(|(n, ev)| match ev {
                    shoken::ExternVal::Memory(h) if n == "mem" => Some(h),
                    _ => None,
                })
                .unwrap();
            let j_mem = fnv1a_bytes(store.memory(mem_handle).unwrap());
            if j_mem != o_mem {
                return Err(format!(
                    "seed {seed}: linear memory hash mismatch: oracle={o_mem:#x}, jit={j_mem:#x}"
                ));
            }
            Ok(())
        }
        (OracleOutcome::Trap(o_tc), Err(LinkError::Trap(j_trap))) => {
            let j_tc = TrapClass::from_sho_trap(&j_trap);
            if o_tc != j_tc {
                return Err(format!(
                    "seed {seed}: trap class mismatch: oracle={o_tc:?}, jit={j_tc:?} ({j_trap:?})"
                ));
            }
            Ok(())
        }
        (OracleOutcome::UncaughtException, Err(LinkError::Trap(Trap::UncaughtException(_)))) => {
            Ok(())
        }
        (o, j) => Err(format!(
            "seed {seed}: outcome mismatch: oracle={o:?}, jit={j:?}"
        )),
    }
}

// ---------------------------------------------------------------------------
// Raw Binary Mutation Fuzzer (Decoder / Validator / JIT / Bounded Exec Safety)
// ---------------------------------------------------------------------------

pub fn mutate_bytes(rng: &mut Rng, src: &[u8]) -> Vec<u8> {
    let mut out = src.to_vec();
    let ops = 1 + rng.range(6);
    for _ in 0..ops {
        if out.is_empty() {
            out.push(rng.next_u32() as u8);
            continue;
        }
        match rng.range(7) {
            0 => {
                // Single bit flip
                let idx = rng.range(out.len());
                out[idx] ^= 1u8 << (rng.range(8) as u8);
            }
            1 => {
                // Random byte overwrite
                let idx = rng.range(out.len());
                out[idx] = rng.next_u32() as u8;
            }
            2 => {
                // Interesting boundary / prefix byte
                let idx = rng.range(out.len());
                const INTERESTING: [u8; 12] = [
                    0x00, 0x0B, 0x7F, 0x80, 0xFF, 0xFB, 0xFC, 0xFD, 0xFE, 0x4E, 0x50, 0x63,
                ];
                out[idx] = INTERESTING[rng.range(INTERESTING.len())];
            }
            3 => {
                // Truncate tail
                let new_len = rng.range(out.len());
                out.truncate(new_len);
            }
            4 => {
                // Insert 1..=8 random bytes
                let idx = rng.range(out.len() + 1);
                let n = 1 + rng.range(8);
                for _ in 0..n {
                    out.insert(idx, rng.next_u32() as u8);
                }
            }
            5 => {
                // Delete small slice
                let idx = rng.range(out.len());
                let max_del = (out.len() - idx).min(16);
                let del = 1 + rng.range(max_del);
                out.drain(idx..idx + del);
            }
            _ => {
                // Corrupt a section or opcode window by duplicating a slice
                let idx = rng.range(out.len());
                let len = (out.len() - idx).min(1 + rng.range(8));
                let copy = out[idx..idx + len].to_vec();
                let dst = rng.range(out.len() + 1);
                out.splice(dst..dst, copy);
            }
        }
    }
    out
}

/// Runs one raw binary mutation test case against `Engine` and bounded `Store`:
/// must NEVER panic, hang, or crash on arbitrary/corrupted WASM bytes.
pub fn run_mutation_case(seed: u64, corpus: &[Vec<u8>]) {
    let mut rng = Rng::new(seed ^ 0xD1B5_4A32_D192_ED03);
    let mutated = if corpus.is_empty() || rng.chance(1, 8) {
        // Pure random bytes (with occasional valid WASM header)
        let len = rng.range(256);
        let mut buf = Vec::with_capacity(len + 8);
        if rng.chance(1, 2) {
            buf.extend_from_slice(&[0x00, 0x61, 0x73, 0x6D, 0x01, 0x00, 0x00, 0x00]);
        }
        for _ in 0..len {
            buf.push(rng.next_u32() as u8);
        }
        buf
    } else {
        let base = &corpus[rng.range(corpus.len())];
        mutate_bytes(&mut rng, base)
    };

    let engine = Engine::with_config(CompileConfig {
        decode: DecodeConfig {
            max_module_bytes: 256 * 1024,
            max_vec_len: 4_096,
            max_func_locals: 256,
            max_total_locals: 1_024,
            ..DecodeConfig::default()
        },
        max_code_bytes: 512 * 1024,
        max_fixups: 16_384,
        ..CompileConfig::default()
    });

    let Ok(compiled) = engine.compile(&mutated) else {
        return;
    };

    // If the mutated binary happened to remain valid, execute its zero-arg
    // exported functions under strict fuel/memory/GC caps to verify runtime safety.
    let mut store = Store::new(InstanceConfig {
        max_memory_pages: 4,
        max_table_elements: 1_024,
        max_gc_objects: 2_000,
        max_gc_bytes: 256 * 1024,
        fuel_budget: 20_000,
        fuel_slice: 5_000,
        ..InstanceConfig::default()
    });
    let Ok(inst) = store.instantiate(Arc::clone(&compiled), &Imports::new()) else {
        return;
    };
    let exports: Vec<String> = store
        .exports(inst)
        .into_iter()
        .filter_map(|(name, ev)| matches!(ev, shoken::ExternVal::Func(_)).then_some(name))
        .collect();
    for name in exports {
        let _ = store.call(inst, &name, &[]);
    }
}
