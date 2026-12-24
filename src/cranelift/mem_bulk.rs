//! Inline fast paths for small (`<= 64` bytes) in-bounds `memory.copy` and
//! `memory.fill` operations on 32-bit linear memory 0 in the Cranelift backend.

use std::mem::offset_of;

use cranelift_codegen::ir::condcodes::IntCC;
use cranelift_codegen::ir::types::{I8, I32, I64};
use cranelift_codegen::ir::{Block, BlockArg, InstBuilder, MemFlagsData, Value};
use cranelift_frontend::FunctionBuilder;

use crate::runtime::{MemoryView, RuntimeHelpers, VmCtx};

use super::translate::{Mf, Translator};

/// Maximum byte count handled inline before falling back to `RuntimeHelpers`.
const INLINE_BULK_MAX_BYTES: i64 = 64;

/// Loads the live byte length of linear memory 0 from `vmctx->memories[0]->byte_len`.
fn load_mem0_byte_len(builder: &mut FunctionBuilder<'_>, vmctx: Value, mf: Mf) -> Value {
    let mems_ptr = builder
        .ins()
        .load(I64, mf.readonly, vmctx, offset_of!(VmCtx, memories) as i32);
    let view0 = builder.ins().load(I64, mf.readonly, mems_ptr, 0);
    builder.ins().load(
        I64,
        mf.trusted,
        view0,
        offset_of!(MemoryView, byte_len) as i32,
    )
}

/// Emits an inline fast path for small (`<= 64` bytes), non-overlapping,
/// in-bounds `memory.copy 0 0` on 32-bit linear memory 0.
fn emit_mem0_copy_fast(
    builder: &mut FunctionBuilder<'_>,
    vmctx: Value,
    mem0_base: Value,
    mf: Mf,
    d64: Value,
    s64: Value,
    l64: Value,
) -> (Block, Block) {
    let byte_len = load_mem0_byte_len(builder, vmctx, mf);
    // `d64`, `s64`, `l64` are zero-extended `u32`, so `d64 + l64` and `s64 + l64`
    // cannot overflow `u64`.
    let d_end = builder.ins().iadd(d64, l64);
    let s_end = builder.ins().iadd(s64, l64);
    let in_d = builder
        .ins()
        .icmp(IntCC::UnsignedLessThanOrEqual, d_end, byte_len);
    let in_s = builder
        .ins()
        .icmp(IntCC::UnsignedLessThanOrEqual, s_end, byte_len);
    let small =
        builder
            .ins()
            .icmp_imm_s(IntCC::UnsignedLessThanOrEqual, l64, INLINE_BULK_MAX_BYTES);
    // Non-overlapping iff `|d64 - s64| >= l64`, i.e. both unsigned wrapping diffs >= l64.
    let diff_ds = builder.ins().isub(d64, s64);
    let diff_sd = builder.ins().isub(s64, d64);
    let non_ov_a = builder
        .ins()
        .icmp(IntCC::UnsignedGreaterThanOrEqual, diff_ds, l64);
    let non_ov_b = builder
        .ins()
        .icmp(IntCC::UnsignedGreaterThanOrEqual, diff_sd, l64);
    let non_ov = builder.ins().band(non_ov_a, non_ov_b);
    let is_zero = builder.ins().icmp_imm_s(IntCC::Equal, l64, 0);
    let ok_ov = builder.ins().bor(non_ov, is_zero);
    let in_bounds = builder.ins().band(in_d, in_s);
    let small_ok = builder.ins().band(small, ok_ov);
    let fast_ok = builder.ins().band(in_bounds, small_ok);

    let fast_blk = builder.create_block();
    let slow_blk = builder.create_block();
    let loop8_blk = builder.create_block();
    let body8_blk = builder.create_block();
    let loop1_blk = builder.create_block();
    let body1_blk = builder.create_block();
    let done_blk = builder.create_block();
    builder.set_cold_block(slow_blk);

    builder.append_block_param(loop8_blk, I64);
    builder.append_block_param(loop8_blk, I64);
    builder.append_block_param(loop8_blk, I64);
    builder.append_block_param(loop1_blk, I64);
    builder.append_block_param(loop1_blk, I64);
    builder.append_block_param(loop1_blk, I64);

    builder.ins().brif(fast_ok, fast_blk, &[], slow_blk, &[]);

    let unaligned_notrap = MemFlagsData::new().with_notrap();

    builder.switch_to_block(fast_blk);
    builder.seal_block(fast_blk);
    let dst0 = builder.ins().iadd(mem0_base, d64);
    let src0 = builder.ins().iadd(mem0_base, s64);
    builder.ins().jump(
        loop8_blk,
        &[
            BlockArg::Value(dst0),
            BlockArg::Value(src0),
            BlockArg::Value(l64),
        ],
    );

    builder.switch_to_block(loop8_blk);
    let d8 = builder.block_params(loop8_blk)[0];
    let s8 = builder.block_params(loop8_blk)[1];
    let r8 = builder.block_params(loop8_blk)[2];
    let has8 = builder
        .ins()
        .icmp_imm_s(IntCC::UnsignedGreaterThanOrEqual, r8, 8);
    builder.ins().brif(
        has8,
        body8_blk,
        &[],
        loop1_blk,
        &[
            BlockArg::Value(d8),
            BlockArg::Value(s8),
            BlockArg::Value(r8),
        ],
    );

    builder.switch_to_block(body8_blk);
    builder.seal_block(body8_blk);
    let word = builder.ins().load(I64, unaligned_notrap, s8, 0);
    builder.ins().store(unaligned_notrap, word, d8, 0);
    let d8_next = builder.ins().iadd_imm_s(d8, 8);
    let s8_next = builder.ins().iadd_imm_s(s8, 8);
    let r8_next = builder.ins().iadd_imm_s(r8, -8);
    builder.ins().jump(
        loop8_blk,
        &[
            BlockArg::Value(d8_next),
            BlockArg::Value(s8_next),
            BlockArg::Value(r8_next),
        ],
    );
    builder.seal_block(loop8_blk);

    builder.switch_to_block(loop1_blk);
    let d1 = builder.block_params(loop1_blk)[0];
    let s1 = builder.block_params(loop1_blk)[1];
    let r1 = builder.block_params(loop1_blk)[2];
    let has1 = builder.ins().icmp_imm_s(IntCC::NotEqual, r1, 0);
    builder.ins().brif(has1, body1_blk, &[], done_blk, &[]);

    builder.switch_to_block(body1_blk);
    builder.seal_block(body1_blk);
    let byte = builder.ins().load(I8, unaligned_notrap, s1, 0);
    builder.ins().store(unaligned_notrap, byte, d1, 0);
    let d1_next = builder.ins().iadd_imm_s(d1, 1);
    let s1_next = builder.ins().iadd_imm_s(s1, 1);
    let r1_next = builder.ins().iadd_imm_s(r1, -1);
    builder.ins().jump(
        loop1_blk,
        &[
            BlockArg::Value(d1_next),
            BlockArg::Value(s1_next),
            BlockArg::Value(r1_next),
        ],
    );
    builder.seal_block(loop1_blk);

    (slow_blk, done_blk)
}

/// Emits an inline fast path for small (`<= 64` bytes), in-bounds
/// `memory.fill 0` on 32-bit linear memory 0.
fn emit_mem0_fill_fast(
    builder: &mut FunctionBuilder<'_>,
    vmctx: Value,
    mem0_base: Value,
    mf: Mf,
    d64: Value,
    val32: Value,
    l64: Value,
) -> (Block, Block) {
    let byte_len = load_mem0_byte_len(builder, vmctx, mf);
    let d_end = builder.ins().iadd(d64, l64);
    let in_d = builder
        .ins()
        .icmp(IntCC::UnsignedLessThanOrEqual, d_end, byte_len);
    let small =
        builder
            .ins()
            .icmp_imm_s(IntCC::UnsignedLessThanOrEqual, l64, INLINE_BULK_MAX_BYTES);
    let fast_ok = builder.ins().band(in_d, small);

    let fast_blk = builder.create_block();
    let slow_blk = builder.create_block();
    let loop8_blk = builder.create_block();
    let body8_blk = builder.create_block();
    let loop1_blk = builder.create_block();
    let body1_blk = builder.create_block();
    let done_blk = builder.create_block();
    builder.set_cold_block(slow_blk);

    builder.append_block_param(loop8_blk, I64);
    builder.append_block_param(loop8_blk, I64);
    builder.append_block_param(loop1_blk, I64);
    builder.append_block_param(loop1_blk, I64);

    builder.ins().brif(fast_ok, fast_blk, &[], slow_blk, &[]);

    let unaligned_notrap = MemFlagsData::new().with_notrap();

    builder.switch_to_block(fast_blk);
    builder.seal_block(fast_blk);
    let dst0 = builder.ins().iadd(mem0_base, d64);
    let val64 = builder.ins().uextend(I64, val32);
    let mask_ff = builder.ins().iconst(I64, 0xFF);
    let val8 = builder.ins().band(val64, mask_ff);
    let splat_mul = builder.ins().iconst(I64, 0x0101_0101_0101_0101u64 as i64);
    let splat8 = builder.ins().imul(val8, splat_mul);
    builder
        .ins()
        .jump(loop8_blk, &[BlockArg::Value(dst0), BlockArg::Value(l64)]);

    builder.switch_to_block(loop8_blk);
    let d8 = builder.block_params(loop8_blk)[0];
    let r8 = builder.block_params(loop8_blk)[1];
    let has8 = builder
        .ins()
        .icmp_imm_s(IntCC::UnsignedGreaterThanOrEqual, r8, 8);
    builder.ins().brif(
        has8,
        body8_blk,
        &[],
        loop1_blk,
        &[BlockArg::Value(d8), BlockArg::Value(r8)],
    );

    builder.switch_to_block(body8_blk);
    builder.seal_block(body8_blk);
    builder.ins().store(unaligned_notrap, splat8, d8, 0);
    let d8_next = builder.ins().iadd_imm_s(d8, 8);
    let r8_next = builder.ins().iadd_imm_s(r8, -8);
    builder.ins().jump(
        loop8_blk,
        &[BlockArg::Value(d8_next), BlockArg::Value(r8_next)],
    );
    builder.seal_block(loop8_blk);

    builder.switch_to_block(loop1_blk);
    let d1 = builder.block_params(loop1_blk)[0];
    let r1 = builder.block_params(loop1_blk)[1];
    let has1 = builder.ins().icmp_imm_s(IntCC::NotEqual, r1, 0);
    builder.ins().brif(has1, body1_blk, &[], done_blk, &[]);

    builder.switch_to_block(body1_blk);
    builder.seal_block(body1_blk);
    builder.ins().istore8(unaligned_notrap, val8, d1, 0);
    let d1_next = builder.ins().iadd_imm_s(d1, 1);
    let r1_next = builder.ins().iadd_imm_s(r1, -1);
    builder.ins().jump(
        loop1_blk,
        &[BlockArg::Value(d1_next), BlockArg::Value(r1_next)],
    );
    builder.seal_block(loop1_blk);

    (slow_blk, done_blk)
}

impl<'a> Translator<'a> {
    pub(super) fn translate_memory_copy(&mut self, dst: u32, src: u32) {
        let len = self.pop();
        let src_off = self.pop();
        let dst_off = self.pop();
        let d64 = self.builder.ins().uextend(I64, dst_off);
        let s64 = self.builder.ins().uextend(I64, src_off);
        let l64 = self.builder.ins().uextend(I64, len);
        let done_blk = if dst == 0
            && src == 0
            && !self.validated.memories()[0].limits.is_64
            && let Some(base) = self.mem0_base
        {
            let (slow, done) =
                emit_mem0_copy_fast(&mut self.builder, self.vmctx, base, self.mf, d64, s64, l64);
            self.builder.switch_to_block(slow);
            self.builder.seal_block(slow);
            Some(done)
        } else {
            None
        };
        let dm = self.builder.ins().iconst(I32, i64::from(dst));
        let sm = self.builder.ins().iconst(I32, i64::from(src));
        self.call_runtime_helper(
            offset_of!(RuntimeHelpers, memory_copy),
            &[I64, I32, I32, I64, I64, I64],
            &[],
            &[self.vmctx, dm, sm, d64, s64, l64],
        );
        if let Some(done) = done_blk {
            self.builder.ins().jump(done, &[]);
            self.builder.switch_to_block(done);
            self.builder.seal_block(done);
        }
    }

    pub(super) fn translate_memory_fill(&mut self, mem_idx: u32) {
        let len = self.pop();
        let val = self.pop();
        let dst = self.pop();
        let d64 = self.builder.ins().uextend(I64, dst);
        let l64 = self.builder.ins().uextend(I64, len);
        let done_blk = if mem_idx == 0
            && !self.validated.memories()[0].limits.is_64
            && let Some(base) = self.mem0_base
        {
            let (slow, done) =
                emit_mem0_fill_fast(&mut self.builder, self.vmctx, base, self.mf, d64, val, l64);
            self.builder.switch_to_block(slow);
            self.builder.seal_block(slow);
            Some(done)
        } else {
            None
        };
        let mi = self.builder.ins().iconst(I32, i64::from(mem_idx));
        self.call_runtime_helper(
            offset_of!(RuntimeHelpers, memory_fill),
            &[I64, I32, I64, I32, I64],
            &[],
            &[self.vmctx, mi, d64, val, l64],
        );
        if let Some(done) = done_blk {
            self.builder.ins().jump(done, &[]);
            self.builder.switch_to_block(done);
            self.builder.seal_block(done);
        }
    }
}

#[cfg(test)]
mod tests {
    use crate::binary::{DecodeConfig, decode_module};
    use crate::compile::{CompileConfig, CompiledModule};
    use crate::runtime::{Imports, Instance, InstanceConfig, LinkError, Val};
    use crate::trap::Trap;
    use crate::validate::validate_module_with_config;

    fn wat_bytes(src: &str) -> Vec<u8> {
        let buf = wast::parser::ParseBuffer::new(src).expect("parse buffer");
        let mut wat = wast::parser::parse::<wast::Wat<'_>>(&buf).expect("parse wat");
        wat.encode().expect("encode wat")
    }

    #[test]
    fn cranelift_inline_memory_copy_and_fill_preserve_semantics_and_traps() {
        let wat = r#"
        (module
          (memory (export "mem") 1)
          (func (export "copy") (param i32 i32 i32)
            (memory.copy (local.get 0) (local.get 1) (local.get 2)))
          (func (export "fill") (param i32 i32 i32)
            (memory.fill (local.get 0) (local.get 1) (local.get 2)))
          (func (export "load8") (param i32) (result i32)
            (i32.load8_u (local.get 0))))
        "#;
        let validated = validate_module_with_config(
            decode_module(&wat_bytes(wat)).unwrap(),
            DecodeConfig::default(),
        )
        .unwrap();
        let compiled =
            CompiledModule::compile_optimized_with_config(validated, CompileConfig::default())
                .unwrap();
        let mut inst =
            Instance::instantiate(compiled, &Imports::new(), InstanceConfig::default()).unwrap();

        // Small inline fill (0, 1, 7, 13, 64 bytes) and large fallback fill (100 bytes).
        for &(off, val, len) in &[
            (0i32, 0xAAi32, 0i32),
            (1, 0x5A, 1),
            (3, 0x3C, 7),
            (17, 0xE7, 13),
            (64, 0x19, 64),
            (200, 0x77, 100),
        ] {
            inst.call("fill", &[Val::I32(off), Val::I32(val), Val::I32(len)])
                .unwrap();
            for i in 0..len {
                let b = inst.call("load8", &[Val::I32(off + i)]).unwrap()[0];
                assert_eq!(b, Val::I32(val));
            }
        }

        // Seed distinct pattern at offset 512..640.
        for i in 0..128i32 {
            inst.call(
                "fill",
                &[Val::I32(512 + i), Val::I32((i * 7 + 3) & 0xFF), Val::I32(1)],
            )
            .unwrap();
        }

        // Non-overlapping small inline copies (0, 5, 19, 64 bytes) and large copy (100 bytes).
        for &(dst, src, len) in &[
            (1024i32, 512i32, 0i32),
            (1025, 513, 5),
            (1100, 515, 19),
            (1200, 512, 64),
            (1400, 512, 100),
        ] {
            inst.call("copy", &[Val::I32(dst), Val::I32(src), Val::I32(len)])
                .unwrap();
            for i in 0..len {
                let got = inst.call("load8", &[Val::I32(dst + i)]).unwrap()[0];
                let exp = inst.call("load8", &[Val::I32(src + i)]).unwrap()[0];
                assert_eq!(got, exp);
            }
        }

        // Overlapping forward copy (must fall back to memmove and not clobber tail).
        inst.call("copy", &[Val::I32(1204), Val::I32(1200), Val::I32(32)])
            .unwrap();
        for i in 0..32i32 {
            let got = inst.call("load8", &[Val::I32(1204 + i)]).unwrap()[0];
            let exp = inst.call("load8", &[Val::I32(512 + i)]).unwrap()[0];
            assert_eq!(got, exp);
        }

        // OOB traps (including 0-length OOB per WebAssembly spec).
        assert_eq!(
            inst.call("copy", &[Val::I32(65537), Val::I32(0), Val::I32(0)]),
            Err(LinkError::Trap(Trap::MemoryOutOfBounds))
        );
        assert_eq!(
            inst.call("fill", &[Val::I32(65530), Val::I32(1), Val::I32(10)]),
            Err(LinkError::Trap(Trap::MemoryOutOfBounds))
        );
    }
}
