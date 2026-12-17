use super::*;

impl<'a> FuncCompiler<'a> {
    // -----------------------------------------------------------------------
    // Core 3.0 Fixed-Width SIMD & Relaxed SIMD (0xFD) native x86-64-v3 lowering
    // -----------------------------------------------------------------------

    #[inline]
    pub(super) fn emit_simd_un(&mut self, f: impl FnOnce(&mut Asm, Xmm, Xmm)) {
        self.pop_slot128(Xmm::Xmm0);
        f(self.asm, Xmm::Xmm0, Xmm::Xmm0);
        self.push_slot128(Xmm::Xmm0);
    }

    #[inline]
    pub(super) fn emit_simd_bin(&mut self, f: impl FnOnce(&mut Asm, Xmm, Xmm)) {
        self.pop_slot128(Xmm::Xmm1);
        self.pop_slot128(Xmm::Xmm0);
        f(self.asm, Xmm::Xmm0, Xmm::Xmm1);
        self.push_slot128(Xmm::Xmm0);
    }

    #[inline]
    pub(super) fn emit_simd_bin_swap(&mut self, f: impl FnOnce(&mut Asm, Xmm, Xmm)) {
        self.pop_slot128(Xmm::Xmm1);
        self.pop_slot128(Xmm::Xmm0);
        f(self.asm, Xmm::Xmm1, Xmm::Xmm0);
        self.push_slot128(Xmm::Xmm1);
    }

    #[inline]
    pub(super) fn emit_simd_bin_inv(&mut self, f: impl FnOnce(&mut Asm, Xmm, Xmm)) {
        self.pop_slot128(Xmm::Xmm1);
        self.pop_slot128(Xmm::Xmm0);
        f(self.asm, Xmm::Xmm0, Xmm::Xmm1);
        self.asm.pcmpeqd(Xmm::Xmm2, Xmm::Xmm2);
        self.asm.pxor(Xmm::Xmm0, Xmm::Xmm2);
        self.push_slot128(Xmm::Xmm0);
    }

    #[inline]
    pub(super) fn emit_simd_shift_imm_mask(
        &mut self,
        mask: i32,
        f: impl FnOnce(&mut Asm, Xmm, Xmm),
    ) {
        self.pop_slot32(Reg::Rax);
        self.pop_slot128(Xmm::Xmm0);
        self.asm.and_ri32(Reg::Rax, mask);
        self.asm.movd_xr(Xmm::Xmm1, Reg::Rax);
        f(self.asm, Xmm::Xmm0, Xmm::Xmm1);
        self.push_slot128(Xmm::Xmm0);
    }

    pub(super) fn emit_simd_un_helper(&mut self, op: SimdUnOp) {
        let off = self.stack_off(self.vstack.len() - 1);
        self.asm.mov_ri32(Reg::Rdi, op as u32);
        self.asm.lea_mem(Reg::Rsi, Reg::Rbp, off);
        self.asm.lea_mem(Reg::Rdx, Reg::Rbp, off);
        emit_call_helper(self.asm, offset_of!(RuntimeHelpers, simd_unary));
    }

    pub(super) fn emit_simd_bin_helper(&mut self, op: SimdBinOp) {
        let off_b = self.stack_off(self.vstack.len() - 1);
        let off_a = self.stack_off(self.vstack.len() - 2);
        self.asm.mov_ri32(Reg::Rdi, op as u32);
        self.asm.lea_mem(Reg::Rsi, Reg::Rbp, off_a);
        self.asm.lea_mem(Reg::Rdx, Reg::Rbp, off_b);
        self.asm.lea_mem(Reg::Rcx, Reg::Rbp, off_a);
        emit_call_helper(self.asm, offset_of!(RuntimeHelpers, simd_binary));
        let _ = self.pop_vslot();
    }

    pub(super) fn emit_simd_shift_helper(&mut self, op: SimdShiftOp) {
        self.pop_slot32(Reg::Rdx);
        let off_a = self.stack_off(self.vstack.len() - 1);
        self.asm.mov_ri32(Reg::Rdi, op as u32);
        self.asm.lea_mem(Reg::Rsi, Reg::Rbp, off_a);
        self.asm.lea_mem(Reg::Rcx, Reg::Rbp, off_a);
        emit_call_helper(self.asm, offset_of!(RuntimeHelpers, simd_shift));
    }

    pub(super) fn emit_simd(&mut self, s: SimdInstr) {
        self.flush_all();
        match s {
            // ---------------------------------------------------------------
            // Loads & stores
            // ---------------------------------------------------------------
            SimdInstr::V128Load(ma) => {
                let base = self.prep_mem_addr(ma, 16);
                self.asm.movdqu_xm_idx(Xmm::Xmm0, base, Reg::Rax);
                self.push_slot128(Xmm::Xmm0);
            }
            SimdInstr::V128Load8x8S(ma) => {
                let base = self.prep_mem_addr(ma, 8);
                self.asm.movq_xm_idx(Xmm::Xmm0, base, Reg::Rax);
                self.asm.pmovsxbw(Xmm::Xmm0, Xmm::Xmm0);
                self.push_slot128(Xmm::Xmm0);
            }
            SimdInstr::V128Load8x8U(ma) => {
                let base = self.prep_mem_addr(ma, 8);
                self.asm.movq_xm_idx(Xmm::Xmm0, base, Reg::Rax);
                self.asm.pmovzxbw(Xmm::Xmm0, Xmm::Xmm0);
                self.push_slot128(Xmm::Xmm0);
            }
            SimdInstr::V128Load16x4S(ma) => {
                let base = self.prep_mem_addr(ma, 8);
                self.asm.movq_xm_idx(Xmm::Xmm0, base, Reg::Rax);
                self.asm.pmovsxwd(Xmm::Xmm0, Xmm::Xmm0);
                self.push_slot128(Xmm::Xmm0);
            }
            SimdInstr::V128Load16x4U(ma) => {
                let base = self.prep_mem_addr(ma, 8);
                self.asm.movq_xm_idx(Xmm::Xmm0, base, Reg::Rax);
                self.asm.pmovzxwd(Xmm::Xmm0, Xmm::Xmm0);
                self.push_slot128(Xmm::Xmm0);
            }
            SimdInstr::V128Load32x2S(ma) => {
                let base = self.prep_mem_addr(ma, 8);
                self.asm.movq_xm_idx(Xmm::Xmm0, base, Reg::Rax);
                self.asm.pmovsxdq(Xmm::Xmm0, Xmm::Xmm0);
                self.push_slot128(Xmm::Xmm0);
            }
            SimdInstr::V128Load32x2U(ma) => {
                let base = self.prep_mem_addr(ma, 8);
                self.asm.movq_xm_idx(Xmm::Xmm0, base, Reg::Rax);
                self.asm.pmovzxdq(Xmm::Xmm0, Xmm::Xmm0);
                self.push_slot128(Xmm::Xmm0);
            }
            SimdInstr::V128Load8Splat(ma) => {
                let base = self.prep_mem_addr(ma, 1);
                self.asm.load_u8_idx(Reg::Rax, base, Reg::Rax, 0);
                self.asm.movd_xr(Xmm::Xmm0, Reg::Rax);
                self.asm.vpbroadcastb(Xmm::Xmm0, Xmm::Xmm0);
                self.push_slot128(Xmm::Xmm0);
            }
            SimdInstr::V128Load16Splat(ma) => {
                let base = self.prep_mem_addr(ma, 2);
                self.asm.load_u16_idx(Reg::Rax, base, Reg::Rax, 0);
                self.asm.movd_xr(Xmm::Xmm0, Reg::Rax);
                self.asm.vpbroadcastw(Xmm::Xmm0, Xmm::Xmm0);
                self.push_slot128(Xmm::Xmm0);
            }
            SimdInstr::V128Load32Splat(ma) => {
                let base = self.prep_mem_addr(ma, 4);
                self.asm.movd_xm_idx(Xmm::Xmm0, base, Reg::Rax);
                self.asm.vpbroadcastd(Xmm::Xmm0, Xmm::Xmm0);
                self.push_slot128(Xmm::Xmm0);
            }
            SimdInstr::V128Load64Splat(ma) => {
                let base = self.prep_mem_addr(ma, 8);
                self.asm.movq_xm_idx(Xmm::Xmm0, base, Reg::Rax);
                self.asm.vpbroadcastq(Xmm::Xmm0, Xmm::Xmm0);
                self.push_slot128(Xmm::Xmm0);
            }
            SimdInstr::V128Load32Zero(ma) => {
                let base = self.prep_mem_addr(ma, 4);
                self.asm.movd_xm_idx(Xmm::Xmm0, base, Reg::Rax);
                self.push_slot128(Xmm::Xmm0);
            }
            SimdInstr::V128Load64Zero(ma) => {
                let base = self.prep_mem_addr(ma, 8);
                self.asm.movq_xm_idx(Xmm::Xmm0, base, Reg::Rax);
                self.push_slot128(Xmm::Xmm0);
            }
            SimdInstr::V128Store(ma) => {
                self.pop_slot128(Xmm::Xmm0);
                let base = self.prep_mem_addr(ma, 16);
                self.asm.movdqu_mx_idx(base, Reg::Rax, Xmm::Xmm0);
            }
            SimdInstr::V128Load8Lane { memarg, lane } => {
                self.pop_slot128(Xmm::Xmm0);
                let base = self.prep_mem_addr(memarg, 1);
                self.asm.load_u8_idx(Reg::Rcx, base, Reg::Rax, 0);
                self.asm.pinsrb(Xmm::Xmm0, Reg::Rcx, lane);
                self.push_slot128(Xmm::Xmm0);
            }
            SimdInstr::V128Load16Lane { memarg, lane } => {
                self.pop_slot128(Xmm::Xmm0);
                let base = self.prep_mem_addr(memarg, 2);
                self.asm.load_u16_idx(Reg::Rcx, base, Reg::Rax, 0);
                self.asm.pinsrw(Xmm::Xmm0, Reg::Rcx, lane);
                self.push_slot128(Xmm::Xmm0);
            }
            SimdInstr::V128Load32Lane { memarg, lane } => {
                self.pop_slot128(Xmm::Xmm0);
                let base = self.prep_mem_addr(memarg, 4);
                self.asm.load32_idx(Reg::Rcx, base, Reg::Rax, 0);
                self.asm.pinsrd(Xmm::Xmm0, Reg::Rcx, lane);
                self.push_slot128(Xmm::Xmm0);
            }
            SimdInstr::V128Load64Lane { memarg, lane } => {
                self.pop_slot128(Xmm::Xmm0);
                let base = self.prep_mem_addr(memarg, 8);
                self.asm.load64_idx(Reg::Rcx, base, Reg::Rax, 0);
                self.asm.pinsrq(Xmm::Xmm0, Reg::Rcx, lane);
                self.push_slot128(Xmm::Xmm0);
            }
            SimdInstr::V128Store8Lane { memarg, lane } => {
                self.pop_slot128(Xmm::Xmm0);
                self.asm.pextrb(Reg::Rdx, Xmm::Xmm0, lane);
                let base = self.prep_mem_addr(memarg, 1);
                self.asm.store8_idx(base, Reg::Rax, 0, Reg::Rdx);
            }
            SimdInstr::V128Store16Lane { memarg, lane } => {
                self.pop_slot128(Xmm::Xmm0);
                self.asm.pextrw(Reg::Rdx, Xmm::Xmm0, lane);
                let base = self.prep_mem_addr(memarg, 2);
                self.asm.store16_idx(base, Reg::Rax, 0, Reg::Rdx);
            }
            SimdInstr::V128Store32Lane { memarg, lane } => {
                self.pop_slot128(Xmm::Xmm0);
                self.asm.pextrd(Reg::Rdx, Xmm::Xmm0, lane);
                let base = self.prep_mem_addr(memarg, 4);
                self.asm.store32_idx(base, Reg::Rax, 0, Reg::Rdx);
            }
            SimdInstr::V128Store64Lane { memarg, lane } => {
                self.pop_slot128(Xmm::Xmm0);
                self.asm.pextrq(Reg::Rdx, Xmm::Xmm0, lane);
                let base = self.prep_mem_addr(memarg, 8);
                self.asm.store64_idx(base, Reg::Rax, 0, Reg::Rdx);
            }

            // ---------------------------------------------------------------
            // Const, shuffle, swizzle, splats
            // ---------------------------------------------------------------
            SimdInstr::V128Const(v) => {
                self.load_v128_const(Xmm::Xmm0, v);
                self.push_slot128(Xmm::Xmm0);
            }
            SimdInstr::I8x16Shuffle(lanes) => {
                self.pop_slot128(Xmm::Xmm1); // b
                self.pop_slot128(Xmm::Xmm0); // a
                let mut mask_a = [0x80u8; 16];
                let mut mask_b = [0x80u8; 16];
                let mut uses_a = false;
                let mut uses_b = false;
                for i in 0..16 {
                    if lanes[i] < 16 {
                        mask_a[i] = lanes[i];
                        uses_a = true;
                    } else {
                        mask_b[i] = lanes[i] - 16;
                        uses_b = true;
                    }
                }
                if uses_a && uses_b {
                    self.load_v128_const(Xmm::Xmm2, u128::from_le_bytes(mask_a));
                    self.asm.pshufb(Xmm::Xmm0, Xmm::Xmm2);
                    self.load_v128_const(Xmm::Xmm2, u128::from_le_bytes(mask_b));
                    self.asm.pshufb(Xmm::Xmm1, Xmm::Xmm2);
                    self.asm.por(Xmm::Xmm0, Xmm::Xmm1);
                    self.push_slot128(Xmm::Xmm0);
                } else if uses_a {
                    self.load_v128_const(Xmm::Xmm2, u128::from_le_bytes(mask_a));
                    self.asm.pshufb(Xmm::Xmm0, Xmm::Xmm2);
                    self.push_slot128(Xmm::Xmm0);
                } else {
                    self.load_v128_const(Xmm::Xmm2, u128::from_le_bytes(mask_b));
                    self.asm.pshufb(Xmm::Xmm1, Xmm::Xmm2);
                    self.push_slot128(Xmm::Xmm1);
                }
            }
            SimdInstr::I8x16Swizzle => {
                // Clamp indices >= 16 to >= 128 via unsigned saturating add of 0x70 (7 * 16):
                // 0..15 -> 0x70..0x7f (bit 7 = 0, mod 16 preserved); 16..255 -> 0x80..0xff (bit 7 = 1 -> 0).
                self.pop_slot128(Xmm::Xmm1); // indices
                self.pop_slot128(Xmm::Xmm0); // table
                self.load_v128_const(Xmm::Xmm2, u128::from_le_bytes([0x70; 16]));
                self.asm.paddusb(Xmm::Xmm1, Xmm::Xmm2);
                self.asm.pshufb(Xmm::Xmm0, Xmm::Xmm1);
                self.push_slot128(Xmm::Xmm0);
            }
            SimdInstr::I8x16RelaxedSwizzle => {
                self.emit_simd_bin(Asm::pshufb);
            }
            SimdInstr::I8x16Splat => {
                self.pop_slot32(Reg::Rax);
                self.asm.movd_xr(Xmm::Xmm0, Reg::Rax);
                self.asm.vpbroadcastb(Xmm::Xmm0, Xmm::Xmm0);
                self.push_slot128(Xmm::Xmm0);
            }
            SimdInstr::I16x8Splat => {
                self.pop_slot32(Reg::Rax);
                self.asm.movd_xr(Xmm::Xmm0, Reg::Rax);
                self.asm.vpbroadcastw(Xmm::Xmm0, Xmm::Xmm0);
                self.push_slot128(Xmm::Xmm0);
            }
            SimdInstr::I32x4Splat | SimdInstr::F32x4Splat => {
                self.pop_slot32(Reg::Rax);
                self.asm.movd_xr(Xmm::Xmm0, Reg::Rax);
                self.asm.vpbroadcastd(Xmm::Xmm0, Xmm::Xmm0);
                self.push_slot128(Xmm::Xmm0);
            }
            SimdInstr::I64x2Splat | SimdInstr::F64x2Splat => {
                self.pop_slot64(Reg::Rax);
                self.asm.movq_xr(Xmm::Xmm0, Reg::Rax);
                self.asm.vpbroadcastq(Xmm::Xmm0, Xmm::Xmm0);
                self.push_slot128(Xmm::Xmm0);
            }

            // ---------------------------------------------------------------
            // Lane extract / replace
            // ---------------------------------------------------------------
            SimdInstr::I8x16ExtractLaneS(lane) => {
                self.pop_slot128(Xmm::Xmm0);
                self.asm.pextrb(Reg::Rax, Xmm::Xmm0, lane);
                self.asm.movsx_r8_32(Reg::Rax, Reg::Rax);
                self.push_slot(Reg::Rax);
            }
            SimdInstr::I8x16ExtractLaneU(lane) => {
                self.pop_slot128(Xmm::Xmm0);
                self.asm.pextrb(Reg::Rax, Xmm::Xmm0, lane);
                self.push_slot(Reg::Rax);
            }
            SimdInstr::I8x16ReplaceLane(lane) => {
                self.pop_slot32(Reg::Rax);
                self.pop_slot128(Xmm::Xmm0);
                self.asm.pinsrb(Xmm::Xmm0, Reg::Rax, lane);
                self.push_slot128(Xmm::Xmm0);
            }
            SimdInstr::I16x8ExtractLaneS(lane) => {
                self.pop_slot128(Xmm::Xmm0);
                self.asm.pextrw(Reg::Rax, Xmm::Xmm0, lane);
                self.asm.movsx_r16_32(Reg::Rax, Reg::Rax);
                self.push_slot(Reg::Rax);
            }
            SimdInstr::I16x8ExtractLaneU(lane) => {
                self.pop_slot128(Xmm::Xmm0);
                self.asm.pextrw(Reg::Rax, Xmm::Xmm0, lane);
                self.push_slot(Reg::Rax);
            }
            SimdInstr::I16x8ReplaceLane(lane) => {
                self.pop_slot32(Reg::Rax);
                self.pop_slot128(Xmm::Xmm0);
                self.asm.pinsrw(Xmm::Xmm0, Reg::Rax, lane);
                self.push_slot128(Xmm::Xmm0);
            }
            SimdInstr::I32x4ExtractLane(lane) | SimdInstr::F32x4ExtractLane(lane) => {
                self.pop_slot128(Xmm::Xmm0);
                self.asm.pextrd(Reg::Rax, Xmm::Xmm0, lane);
                self.push_slot(Reg::Rax);
            }
            SimdInstr::I32x4ReplaceLane(lane) | SimdInstr::F32x4ReplaceLane(lane) => {
                self.pop_slot32(Reg::Rax);
                self.pop_slot128(Xmm::Xmm0);
                self.asm.pinsrd(Xmm::Xmm0, Reg::Rax, lane);
                self.push_slot128(Xmm::Xmm0);
            }
            SimdInstr::I64x2ExtractLane(lane) | SimdInstr::F64x2ExtractLane(lane) => {
                self.pop_slot128(Xmm::Xmm0);
                self.asm.pextrq(Reg::Rax, Xmm::Xmm0, lane);
                self.push_slot(Reg::Rax);
            }
            SimdInstr::I64x2ReplaceLane(lane) | SimdInstr::F64x2ReplaceLane(lane) => {
                self.pop_slot64(Reg::Rax);
                self.pop_slot128(Xmm::Xmm0);
                self.asm.pinsrq(Xmm::Xmm0, Reg::Rax, lane);
                self.push_slot128(Xmm::Xmm0);
            }

            // ---------------------------------------------------------------
            // Bitwise & boolean
            // ---------------------------------------------------------------
            SimdInstr::V128Not => {
                self.pop_slot128(Xmm::Xmm0);
                self.asm.pcmpeqd(Xmm::Xmm1, Xmm::Xmm1);
                self.asm.pxor(Xmm::Xmm0, Xmm::Xmm1);
                self.push_slot128(Xmm::Xmm0);
            }
            SimdInstr::V128And => self.emit_simd_bin(Asm::pand),
            SimdInstr::V128AndNot => self.emit_simd_bin_swap(Asm::pandn),
            SimdInstr::V128Or => self.emit_simd_bin(Asm::por),
            SimdInstr::V128Xor => self.emit_simd_bin(Asm::pxor),
            SimdInstr::V128Bitselect
            | SimdInstr::I8x16RelaxedLaneselect
            | SimdInstr::I16x8RelaxedLaneselect
            | SimdInstr::I32x4RelaxedLaneselect
            | SimdInstr::I64x2RelaxedLaneselect => {
                self.pop_slot128(Xmm::Xmm2); // mask
                self.pop_slot128(Xmm::Xmm1); // b
                self.pop_slot128(Xmm::Xmm0); // a
                self.asm.pand(Xmm::Xmm0, Xmm::Xmm2);
                self.asm.pandn(Xmm::Xmm2, Xmm::Xmm1);
                self.asm.por(Xmm::Xmm0, Xmm::Xmm2);
                self.push_slot128(Xmm::Xmm0);
            }
            SimdInstr::V128AnyTrue => {
                self.pop_slot128(Xmm::Xmm0);
                self.asm.ptest(Xmm::Xmm0, Xmm::Xmm0);
                self.asm.setcc(Cc::Ne, Reg::Rax);
                self.asm.movzx_r8_32(Reg::Rax, Reg::Rax);
                self.push_slot(Reg::Rax);
            }

            // ---------------------------------------------------------------
            // Comparisons: i8x16, i16x8, i32x4, i64x2, f32x4, f64x2
            // ---------------------------------------------------------------
            SimdInstr::I8x16Eq => self.emit_simd_bin(Asm::pcmpeqb),
            SimdInstr::I8x16Ne => self.emit_simd_bin_inv(Asm::pcmpeqb),
            SimdInstr::I8x16LtS => self.emit_simd_bin_swap(Asm::pcmpgtb),
            SimdInstr::I8x16GtS => self.emit_simd_bin(Asm::pcmpgtb),
            SimdInstr::I8x16LeS => self.emit_simd_bin_inv(Asm::pcmpgtb),
            SimdInstr::I8x16GeS => {
                self.pop_slot128(Xmm::Xmm1);
                self.pop_slot128(Xmm::Xmm0);
                self.asm.pcmpgtb(Xmm::Xmm1, Xmm::Xmm0);
                self.asm.pcmpeqd(Xmm::Xmm2, Xmm::Xmm2);
                self.asm.pxor(Xmm::Xmm1, Xmm::Xmm2);
                self.push_slot128(Xmm::Xmm1);
            }
            SimdInstr::I8x16LeU => {
                self.pop_slot128(Xmm::Xmm1);
                self.pop_slot128(Xmm::Xmm0);
                self.asm.movdqa_xx(Xmm::Xmm2, Xmm::Xmm0);
                self.asm.pminub(Xmm::Xmm2, Xmm::Xmm1);
                self.asm.pcmpeqb(Xmm::Xmm2, Xmm::Xmm0);
                self.push_slot128(Xmm::Xmm2);
            }
            SimdInstr::I8x16GeU => {
                self.pop_slot128(Xmm::Xmm1);
                self.pop_slot128(Xmm::Xmm0);
                self.asm.movdqa_xx(Xmm::Xmm2, Xmm::Xmm0);
                self.asm.pmaxub(Xmm::Xmm2, Xmm::Xmm1);
                self.asm.pcmpeqb(Xmm::Xmm2, Xmm::Xmm0);
                self.push_slot128(Xmm::Xmm2);
            }
            SimdInstr::I8x16LtU => {
                self.pop_slot128(Xmm::Xmm1);
                self.pop_slot128(Xmm::Xmm0);
                self.asm.movdqa_xx(Xmm::Xmm2, Xmm::Xmm0);
                self.asm.pmaxub(Xmm::Xmm2, Xmm::Xmm1);
                self.asm.pcmpeqb(Xmm::Xmm2, Xmm::Xmm0);
                self.asm.pcmpeqd(Xmm::Xmm3, Xmm::Xmm3);
                self.asm.pxor(Xmm::Xmm2, Xmm::Xmm3);
                self.push_slot128(Xmm::Xmm2);
            }
            SimdInstr::I8x16GtU => {
                self.pop_slot128(Xmm::Xmm1);
                self.pop_slot128(Xmm::Xmm0);
                self.asm.movdqa_xx(Xmm::Xmm2, Xmm::Xmm0);
                self.asm.pminub(Xmm::Xmm2, Xmm::Xmm1);
                self.asm.pcmpeqb(Xmm::Xmm2, Xmm::Xmm0);
                self.asm.pcmpeqd(Xmm::Xmm3, Xmm::Xmm3);
                self.asm.pxor(Xmm::Xmm2, Xmm::Xmm3);
                self.push_slot128(Xmm::Xmm2);
            }

            SimdInstr::I16x8Eq => self.emit_simd_bin(Asm::pcmpeqw),
            SimdInstr::I16x8Ne => self.emit_simd_bin_inv(Asm::pcmpeqw),
            SimdInstr::I16x8LtS => self.emit_simd_bin_swap(Asm::pcmpgtw),
            SimdInstr::I16x8GtS => self.emit_simd_bin(Asm::pcmpgtw),
            SimdInstr::I16x8LeS => self.emit_simd_bin_inv(Asm::pcmpgtw),
            SimdInstr::I16x8GeS => {
                self.pop_slot128(Xmm::Xmm1);
                self.pop_slot128(Xmm::Xmm0);
                self.asm.pcmpgtw(Xmm::Xmm1, Xmm::Xmm0);
                self.asm.pcmpeqd(Xmm::Xmm2, Xmm::Xmm2);
                self.asm.pxor(Xmm::Xmm1, Xmm::Xmm2);
                self.push_slot128(Xmm::Xmm1);
            }
            SimdInstr::I16x8LeU => {
                self.pop_slot128(Xmm::Xmm1);
                self.pop_slot128(Xmm::Xmm0);
                self.asm.movdqa_xx(Xmm::Xmm2, Xmm::Xmm0);
                self.asm.pminuw(Xmm::Xmm2, Xmm::Xmm1);
                self.asm.pcmpeqw(Xmm::Xmm2, Xmm::Xmm0);
                self.push_slot128(Xmm::Xmm2);
            }
            SimdInstr::I16x8GeU => {
                self.pop_slot128(Xmm::Xmm1);
                self.pop_slot128(Xmm::Xmm0);
                self.asm.movdqa_xx(Xmm::Xmm2, Xmm::Xmm0);
                self.asm.pmaxuw(Xmm::Xmm2, Xmm::Xmm1);
                self.asm.pcmpeqw(Xmm::Xmm2, Xmm::Xmm0);
                self.push_slot128(Xmm::Xmm2);
            }
            SimdInstr::I16x8LtU => {
                self.pop_slot128(Xmm::Xmm1);
                self.pop_slot128(Xmm::Xmm0);
                self.asm.movdqa_xx(Xmm::Xmm2, Xmm::Xmm0);
                self.asm.pmaxuw(Xmm::Xmm2, Xmm::Xmm1);
                self.asm.pcmpeqw(Xmm::Xmm2, Xmm::Xmm0);
                self.asm.pcmpeqd(Xmm::Xmm3, Xmm::Xmm3);
                self.asm.pxor(Xmm::Xmm2, Xmm::Xmm3);
                self.push_slot128(Xmm::Xmm2);
            }
            SimdInstr::I16x8GtU => {
                self.pop_slot128(Xmm::Xmm1);
                self.pop_slot128(Xmm::Xmm0);
                self.asm.movdqa_xx(Xmm::Xmm2, Xmm::Xmm0);
                self.asm.pminuw(Xmm::Xmm2, Xmm::Xmm1);
                self.asm.pcmpeqw(Xmm::Xmm2, Xmm::Xmm0);
                self.asm.pcmpeqd(Xmm::Xmm3, Xmm::Xmm3);
                self.asm.pxor(Xmm::Xmm2, Xmm::Xmm3);
                self.push_slot128(Xmm::Xmm2);
            }

            SimdInstr::I32x4Eq => self.emit_simd_bin(Asm::pcmpeqd),
            SimdInstr::I32x4Ne => self.emit_simd_bin_inv(Asm::pcmpeqd),
            SimdInstr::I32x4LtS => self.emit_simd_bin_swap(Asm::pcmpgtd),
            SimdInstr::I32x4GtS => self.emit_simd_bin(Asm::pcmpgtd),
            SimdInstr::I32x4LeS => self.emit_simd_bin_inv(Asm::pcmpgtd),
            SimdInstr::I32x4GeS => {
                self.pop_slot128(Xmm::Xmm1);
                self.pop_slot128(Xmm::Xmm0);
                self.asm.pcmpgtd(Xmm::Xmm1, Xmm::Xmm0);
                self.asm.pcmpeqd(Xmm::Xmm2, Xmm::Xmm2);
                self.asm.pxor(Xmm::Xmm1, Xmm::Xmm2);
                self.push_slot128(Xmm::Xmm1);
            }
            SimdInstr::I32x4LeU => {
                self.pop_slot128(Xmm::Xmm1);
                self.pop_slot128(Xmm::Xmm0);
                self.asm.movdqa_xx(Xmm::Xmm2, Xmm::Xmm0);
                self.asm.pminud(Xmm::Xmm2, Xmm::Xmm1);
                self.asm.pcmpeqd(Xmm::Xmm2, Xmm::Xmm0);
                self.push_slot128(Xmm::Xmm2);
            }
            SimdInstr::I32x4GeU => {
                self.pop_slot128(Xmm::Xmm1);
                self.pop_slot128(Xmm::Xmm0);
                self.asm.movdqa_xx(Xmm::Xmm2, Xmm::Xmm0);
                self.asm.pmaxud(Xmm::Xmm2, Xmm::Xmm1);
                self.asm.pcmpeqd(Xmm::Xmm2, Xmm::Xmm0);
                self.push_slot128(Xmm::Xmm2);
            }
            SimdInstr::I32x4LtU => {
                self.pop_slot128(Xmm::Xmm1);
                self.pop_slot128(Xmm::Xmm0);
                self.asm.movdqa_xx(Xmm::Xmm2, Xmm::Xmm0);
                self.asm.pmaxud(Xmm::Xmm2, Xmm::Xmm1);
                self.asm.pcmpeqd(Xmm::Xmm2, Xmm::Xmm0);
                self.asm.pcmpeqd(Xmm::Xmm3, Xmm::Xmm3);
                self.asm.pxor(Xmm::Xmm2, Xmm::Xmm3);
                self.push_slot128(Xmm::Xmm2);
            }
            SimdInstr::I32x4GtU => {
                self.pop_slot128(Xmm::Xmm1);
                self.pop_slot128(Xmm::Xmm0);
                self.asm.movdqa_xx(Xmm::Xmm2, Xmm::Xmm0);
                self.asm.pminud(Xmm::Xmm2, Xmm::Xmm1);
                self.asm.pcmpeqd(Xmm::Xmm2, Xmm::Xmm0);
                self.asm.pcmpeqd(Xmm::Xmm3, Xmm::Xmm3);
                self.asm.pxor(Xmm::Xmm2, Xmm::Xmm3);
                self.push_slot128(Xmm::Xmm2);
            }

            SimdInstr::I64x2Eq => self.emit_simd_bin(Asm::pcmpeqq),
            SimdInstr::I64x2Ne => self.emit_simd_bin_inv(Asm::pcmpeqq),
            SimdInstr::I64x2LtS => self.emit_simd_bin_swap(Asm::pcmpgtq),
            SimdInstr::I64x2GtS => self.emit_simd_bin(Asm::pcmpgtq),
            SimdInstr::I64x2LeS => self.emit_simd_bin_inv(Asm::pcmpgtq),
            SimdInstr::I64x2GeS => {
                self.pop_slot128(Xmm::Xmm1);
                self.pop_slot128(Xmm::Xmm0);
                self.asm.pcmpgtq(Xmm::Xmm1, Xmm::Xmm0);
                self.asm.pcmpeqd(Xmm::Xmm2, Xmm::Xmm2);
                self.asm.pxor(Xmm::Xmm1, Xmm::Xmm2);
                self.push_slot128(Xmm::Xmm1);
            }

            SimdInstr::F32x4Eq => self.emit_simd_bin(|a, d, s| a.cmpps(d, s, 0)),
            SimdInstr::F32x4Ne => self.emit_simd_bin(|a, d, s| a.cmpps(d, s, 4)),
            SimdInstr::F32x4Lt => self.emit_simd_bin(|a, d, s| a.cmpps(d, s, 1)),
            SimdInstr::F32x4Le => self.emit_simd_bin(|a, d, s| a.cmpps(d, s, 2)),
            SimdInstr::F32x4Gt => self.emit_simd_bin_swap(|a, d, s| a.cmpps(d, s, 1)),
            SimdInstr::F32x4Ge => self.emit_simd_bin_swap(|a, d, s| a.cmpps(d, s, 2)),

            SimdInstr::F64x2Eq => self.emit_simd_bin(|a, d, s| a.cmppd(d, s, 0)),
            SimdInstr::F64x2Ne => self.emit_simd_bin(|a, d, s| a.cmppd(d, s, 4)),
            SimdInstr::F64x2Lt => self.emit_simd_bin(|a, d, s| a.cmppd(d, s, 1)),
            SimdInstr::F64x2Le => self.emit_simd_bin(|a, d, s| a.cmppd(d, s, 2)),
            SimdInstr::F64x2Gt => self.emit_simd_bin_swap(|a, d, s| a.cmppd(d, s, 1)),
            SimdInstr::F64x2Ge => self.emit_simd_bin_swap(|a, d, s| a.cmppd(d, s, 2)),

            // ---------------------------------------------------------------
            // i8x16 ops
            // ---------------------------------------------------------------
            SimdInstr::I8x16Abs => self.emit_simd_un(Asm::pabsb),
            SimdInstr::I8x16Neg => {
                self.pop_slot128(Xmm::Xmm1);
                self.asm.pxor(Xmm::Xmm0, Xmm::Xmm0);
                self.asm.psubb(Xmm::Xmm0, Xmm::Xmm1);
                self.push_slot128(Xmm::Xmm0);
            }
            SimdInstr::I8x16Popcnt => self.emit_simd_un_helper(SimdUnOp::I8x16Popcnt),
            SimdInstr::I8x16AllTrue => {
                self.pop_slot128(Xmm::Xmm0);
                self.asm.pxor(Xmm::Xmm1, Xmm::Xmm1);
                self.asm.pcmpeqb(Xmm::Xmm1, Xmm::Xmm0);
                self.asm.ptest(Xmm::Xmm1, Xmm::Xmm1);
                self.asm.setcc(Cc::E, Reg::Rax);
                self.asm.movzx_r8_32(Reg::Rax, Reg::Rax);
                self.push_slot(Reg::Rax);
            }
            SimdInstr::I8x16Bitmask => {
                self.pop_slot128(Xmm::Xmm0);
                self.asm.pmovmskb(Reg::Rax, Xmm::Xmm0);
                self.push_slot(Reg::Rax);
            }
            SimdInstr::I8x16NarrowI16x8S => self.emit_simd_bin(Asm::packsswb),
            SimdInstr::I8x16NarrowI16x8U => self.emit_simd_bin(Asm::packuswb),
            SimdInstr::I8x16Shl => self.emit_simd_shift_helper(SimdShiftOp::I8x16Shl),
            SimdInstr::I8x16ShrS => self.emit_simd_shift_helper(SimdShiftOp::I8x16ShrS),
            SimdInstr::I8x16ShrU => self.emit_simd_shift_helper(SimdShiftOp::I8x16ShrU),
            SimdInstr::I8x16Add => self.emit_simd_bin(Asm::paddb),
            SimdInstr::I8x16AddSatS => self.emit_simd_bin(Asm::paddsb),
            SimdInstr::I8x16AddSatU => self.emit_simd_bin(Asm::paddusb),
            SimdInstr::I8x16Sub => self.emit_simd_bin(Asm::psubb),
            SimdInstr::I8x16SubSatS => self.emit_simd_bin(Asm::psubsb),
            SimdInstr::I8x16SubSatU => self.emit_simd_bin(Asm::psubusb),
            SimdInstr::I8x16MinS => self.emit_simd_bin(Asm::pminsb),
            SimdInstr::I8x16MinU => self.emit_simd_bin(Asm::pminub),
            SimdInstr::I8x16MaxS => self.emit_simd_bin(Asm::pmaxsb),
            SimdInstr::I8x16MaxU => self.emit_simd_bin(Asm::pmaxub),
            SimdInstr::I8x16AvgrU => self.emit_simd_bin(Asm::pavgb),

            // ---------------------------------------------------------------
            // i16x8 ops
            // ---------------------------------------------------------------
            SimdInstr::I16x8ExtAddPairwiseI8x16S => {
                self.pop_slot128(Xmm::Xmm0);
                self.load_v128_const(Xmm::Xmm1, u128::from_le_bytes([1u8; 16]));
                self.asm.pmaddubsw(Xmm::Xmm1, Xmm::Xmm0);
                self.push_slot128(Xmm::Xmm1);
            }
            SimdInstr::I16x8ExtAddPairwiseI8x16U => {
                self.pop_slot128(Xmm::Xmm0);
                self.load_v128_const(Xmm::Xmm1, u128::from_le_bytes([1u8; 16]));
                self.asm.pmaddubsw(Xmm::Xmm0, Xmm::Xmm1);
                self.push_slot128(Xmm::Xmm0);
            }
            SimdInstr::I16x8Abs => self.emit_simd_un(Asm::pabsw),
            SimdInstr::I16x8Neg => {
                self.pop_slot128(Xmm::Xmm1);
                self.asm.pxor(Xmm::Xmm0, Xmm::Xmm0);
                self.asm.psubw(Xmm::Xmm0, Xmm::Xmm1);
                self.push_slot128(Xmm::Xmm0);
            }
            SimdInstr::I16x8Q15MulrSatS => {
                self.pop_slot128(Xmm::Xmm1);
                self.pop_slot128(Xmm::Xmm0);
                self.asm.pmulhrsw(Xmm::Xmm0, Xmm::Xmm1);
                // Clamp the sole wrapping case (-32768 * -32768 -> 0x8000) to 0x7fff via XOR 0xffff.
                self.load_v128_const(Xmm::Xmm2, 0x8000_8000_8000_8000_8000_8000_8000_8000u128);
                self.asm.pcmpeqw(Xmm::Xmm2, Xmm::Xmm0);
                self.asm.pxor(Xmm::Xmm0, Xmm::Xmm2);
                self.push_slot128(Xmm::Xmm0);
            }
            SimdInstr::I16x8RelaxedQ15MulrS => self.emit_simd_bin(Asm::pmulhrsw),
            SimdInstr::I16x8AllTrue => {
                self.pop_slot128(Xmm::Xmm0);
                self.asm.pxor(Xmm::Xmm1, Xmm::Xmm1);
                self.asm.pcmpeqw(Xmm::Xmm1, Xmm::Xmm0);
                self.asm.ptest(Xmm::Xmm1, Xmm::Xmm1);
                self.asm.setcc(Cc::E, Reg::Rax);
                self.asm.movzx_r8_32(Reg::Rax, Reg::Rax);
                self.push_slot(Reg::Rax);
            }
            SimdInstr::I16x8Bitmask => {
                self.pop_slot128(Xmm::Xmm0);
                self.asm.packsswb(Xmm::Xmm0, Xmm::Xmm0);
                self.asm.pmovmskb(Reg::Rax, Xmm::Xmm0);
                self.asm.and_ri32(Reg::Rax, 0xff);
                self.push_slot(Reg::Rax);
            }
            SimdInstr::I16x8NarrowI32x4S => self.emit_simd_bin(Asm::packssdw),
            SimdInstr::I16x8NarrowI32x4U => self.emit_simd_bin(Asm::packusdw),
            SimdInstr::I16x8ExtendLowI8x16S => self.emit_simd_un(Asm::pmovsxbw),
            SimdInstr::I16x8ExtendHighI8x16S => {
                self.pop_slot128(Xmm::Xmm0);
                self.asm.psrldq_i(Xmm::Xmm0, 8);
                self.asm.pmovsxbw(Xmm::Xmm0, Xmm::Xmm0);
                self.push_slot128(Xmm::Xmm0);
            }
            SimdInstr::I16x8ExtendLowI8x16U => self.emit_simd_un(Asm::pmovzxbw),
            SimdInstr::I16x8ExtendHighI8x16U => {
                self.pop_slot128(Xmm::Xmm0);
                self.asm.psrldq_i(Xmm::Xmm0, 8);
                self.asm.pmovzxbw(Xmm::Xmm0, Xmm::Xmm0);
                self.push_slot128(Xmm::Xmm0);
            }
            SimdInstr::I16x8Shl => self.emit_simd_shift_imm_mask(15, Asm::psllw),
            SimdInstr::I16x8ShrS => self.emit_simd_shift_imm_mask(15, Asm::psraw),
            SimdInstr::I16x8ShrU => self.emit_simd_shift_imm_mask(15, Asm::psrlw),
            SimdInstr::I16x8Add => self.emit_simd_bin(Asm::paddw),
            SimdInstr::I16x8AddSatS => self.emit_simd_bin(Asm::paddsw),
            SimdInstr::I16x8AddSatU => self.emit_simd_bin(Asm::paddusw),
            SimdInstr::I16x8Sub => self.emit_simd_bin(Asm::psubw),
            SimdInstr::I16x8SubSatS => self.emit_simd_bin(Asm::psubsw),
            SimdInstr::I16x8SubSatU => self.emit_simd_bin(Asm::psubusw),
            SimdInstr::I16x8Mul => self.emit_simd_bin(Asm::pmullw),
            SimdInstr::I16x8MinS => self.emit_simd_bin(Asm::pminsw),
            SimdInstr::I16x8MinU => self.emit_simd_bin(Asm::pminuw),
            SimdInstr::I16x8MaxS => self.emit_simd_bin(Asm::pmaxsw),
            SimdInstr::I16x8MaxU => self.emit_simd_bin(Asm::pmaxuw),
            SimdInstr::I16x8AvgrU => self.emit_simd_bin(Asm::pavgw),
            SimdInstr::I16x8ExtMulLowI8x16S => {
                self.pop_slot128(Xmm::Xmm1);
                self.pop_slot128(Xmm::Xmm0);
                self.asm.pmovsxbw(Xmm::Xmm0, Xmm::Xmm0);
                self.asm.pmovsxbw(Xmm::Xmm1, Xmm::Xmm1);
                self.asm.pmullw(Xmm::Xmm0, Xmm::Xmm1);
                self.push_slot128(Xmm::Xmm0);
            }
            SimdInstr::I16x8ExtMulHighI8x16S => {
                self.pop_slot128(Xmm::Xmm1);
                self.pop_slot128(Xmm::Xmm0);
                self.asm.psrldq_i(Xmm::Xmm0, 8);
                self.asm.psrldq_i(Xmm::Xmm1, 8);
                self.asm.pmovsxbw(Xmm::Xmm0, Xmm::Xmm0);
                self.asm.pmovsxbw(Xmm::Xmm1, Xmm::Xmm1);
                self.asm.pmullw(Xmm::Xmm0, Xmm::Xmm1);
                self.push_slot128(Xmm::Xmm0);
            }
            SimdInstr::I16x8ExtMulLowI8x16U => {
                self.pop_slot128(Xmm::Xmm1);
                self.pop_slot128(Xmm::Xmm0);
                self.asm.pmovzxbw(Xmm::Xmm0, Xmm::Xmm0);
                self.asm.pmovzxbw(Xmm::Xmm1, Xmm::Xmm1);
                self.asm.pmullw(Xmm::Xmm0, Xmm::Xmm1);
                self.push_slot128(Xmm::Xmm0);
            }
            SimdInstr::I16x8ExtMulHighI8x16U => {
                self.pop_slot128(Xmm::Xmm1);
                self.pop_slot128(Xmm::Xmm0);
                self.asm.psrldq_i(Xmm::Xmm0, 8);
                self.asm.psrldq_i(Xmm::Xmm1, 8);
                self.asm.pmovzxbw(Xmm::Xmm0, Xmm::Xmm0);
                self.asm.pmovzxbw(Xmm::Xmm1, Xmm::Xmm1);
                self.asm.pmullw(Xmm::Xmm0, Xmm::Xmm1);
                self.push_slot128(Xmm::Xmm0);
            }

            // ---------------------------------------------------------------
            // i32x4 ops
            // ---------------------------------------------------------------
            SimdInstr::I32x4ExtAddPairwiseI16x8S => {
                self.pop_slot128(Xmm::Xmm0);
                self.load_v128_const(Xmm::Xmm1, 0x0001_0001_0001_0001_0001_0001_0001_0001u128);
                self.asm.pmaddwd(Xmm::Xmm0, Xmm::Xmm1);
                self.push_slot128(Xmm::Xmm0);
            }
            SimdInstr::I32x4ExtAddPairwiseI16x8U => {
                self.pop_slot128(Xmm::Xmm0);
                self.asm.movdqa_xx(Xmm::Xmm1, Xmm::Xmm0);
                self.asm.psrld_i(Xmm::Xmm1, 16);
                self.asm.pslld_i(Xmm::Xmm0, 16);
                self.asm.psrld_i(Xmm::Xmm0, 16);
                self.asm.paddd(Xmm::Xmm0, Xmm::Xmm1);
                self.push_slot128(Xmm::Xmm0);
            }
            SimdInstr::I32x4Abs => self.emit_simd_un(Asm::pabsd),
            SimdInstr::I32x4Neg => {
                self.pop_slot128(Xmm::Xmm1);
                self.asm.pxor(Xmm::Xmm0, Xmm::Xmm0);
                self.asm.psubd(Xmm::Xmm0, Xmm::Xmm1);
                self.push_slot128(Xmm::Xmm0);
            }
            SimdInstr::I32x4AllTrue => {
                self.pop_slot128(Xmm::Xmm0);
                self.asm.pxor(Xmm::Xmm1, Xmm::Xmm1);
                self.asm.pcmpeqd(Xmm::Xmm1, Xmm::Xmm0);
                self.asm.ptest(Xmm::Xmm1, Xmm::Xmm1);
                self.asm.setcc(Cc::E, Reg::Rax);
                self.asm.movzx_r8_32(Reg::Rax, Reg::Rax);
                self.push_slot(Reg::Rax);
            }
            SimdInstr::I32x4Bitmask => {
                self.pop_slot128(Xmm::Xmm0);
                self.asm.movmskps(Reg::Rax, Xmm::Xmm0);
                self.push_slot(Reg::Rax);
            }
            SimdInstr::I32x4ExtendLowI16x8S => self.emit_simd_un(Asm::pmovsxwd),
            SimdInstr::I32x4ExtendHighI16x8S => {
                self.pop_slot128(Xmm::Xmm0);
                self.asm.psrldq_i(Xmm::Xmm0, 8);
                self.asm.pmovsxwd(Xmm::Xmm0, Xmm::Xmm0);
                self.push_slot128(Xmm::Xmm0);
            }
            SimdInstr::I32x4ExtendLowI16x8U => self.emit_simd_un(Asm::pmovzxwd),
            SimdInstr::I32x4ExtendHighI16x8U => {
                self.pop_slot128(Xmm::Xmm0);
                self.asm.psrldq_i(Xmm::Xmm0, 8);
                self.asm.pmovzxwd(Xmm::Xmm0, Xmm::Xmm0);
                self.push_slot128(Xmm::Xmm0);
            }
            SimdInstr::I32x4Shl => self.emit_simd_shift_imm_mask(31, Asm::pslld),
            SimdInstr::I32x4ShrS => self.emit_simd_shift_imm_mask(31, Asm::psrad),
            SimdInstr::I32x4ShrU => self.emit_simd_shift_imm_mask(31, Asm::psrld),
            SimdInstr::I32x4Add => self.emit_simd_bin(Asm::paddd),
            SimdInstr::I32x4Sub => self.emit_simd_bin(Asm::psubd),
            SimdInstr::I32x4Mul => self.emit_simd_bin(Asm::pmulld),
            SimdInstr::I32x4MinS => self.emit_simd_bin(Asm::pminsd),
            SimdInstr::I32x4MinU => self.emit_simd_bin(Asm::pminud),
            SimdInstr::I32x4MaxS => self.emit_simd_bin(Asm::pmaxsd),
            SimdInstr::I32x4MaxU => self.emit_simd_bin(Asm::pmaxud),
            SimdInstr::I32x4DotI16x8S => self.emit_simd_bin(Asm::pmaddwd),
            SimdInstr::I32x4ExtMulLowI16x8S => {
                self.pop_slot128(Xmm::Xmm1);
                self.pop_slot128(Xmm::Xmm0);
                self.asm.pmovsxwd(Xmm::Xmm0, Xmm::Xmm0);
                self.asm.pmovsxwd(Xmm::Xmm1, Xmm::Xmm1);
                self.asm.pmulld(Xmm::Xmm0, Xmm::Xmm1);
                self.push_slot128(Xmm::Xmm0);
            }
            SimdInstr::I32x4ExtMulHighI16x8S => {
                self.pop_slot128(Xmm::Xmm1);
                self.pop_slot128(Xmm::Xmm0);
                self.asm.psrldq_i(Xmm::Xmm0, 8);
                self.asm.psrldq_i(Xmm::Xmm1, 8);
                self.asm.pmovsxwd(Xmm::Xmm0, Xmm::Xmm0);
                self.asm.pmovsxwd(Xmm::Xmm1, Xmm::Xmm1);
                self.asm.pmulld(Xmm::Xmm0, Xmm::Xmm1);
                self.push_slot128(Xmm::Xmm0);
            }
            SimdInstr::I32x4ExtMulLowI16x8U => {
                self.pop_slot128(Xmm::Xmm1);
                self.pop_slot128(Xmm::Xmm0);
                self.asm.pmovzxwd(Xmm::Xmm0, Xmm::Xmm0);
                self.asm.pmovzxwd(Xmm::Xmm1, Xmm::Xmm1);
                self.asm.pmulld(Xmm::Xmm0, Xmm::Xmm1);
                self.push_slot128(Xmm::Xmm0);
            }
            SimdInstr::I32x4ExtMulHighI16x8U => {
                self.pop_slot128(Xmm::Xmm1);
                self.pop_slot128(Xmm::Xmm0);
                self.asm.psrldq_i(Xmm::Xmm0, 8);
                self.asm.psrldq_i(Xmm::Xmm1, 8);
                self.asm.pmovzxwd(Xmm::Xmm0, Xmm::Xmm0);
                self.asm.pmovzxwd(Xmm::Xmm1, Xmm::Xmm1);
                self.asm.pmulld(Xmm::Xmm0, Xmm::Xmm1);
                self.push_slot128(Xmm::Xmm0);
            }

            // ---------------------------------------------------------------
            // i64x2 ops
            // ---------------------------------------------------------------
            SimdInstr::I64x2Abs => {
                self.pop_slot128(Xmm::Xmm0);
                self.asm.pxor(Xmm::Xmm1, Xmm::Xmm1);
                self.asm.pcmpgtq(Xmm::Xmm1, Xmm::Xmm0);
                self.asm.pxor(Xmm::Xmm0, Xmm::Xmm1);
                self.asm.psubq(Xmm::Xmm0, Xmm::Xmm1);
                self.push_slot128(Xmm::Xmm0);
            }
            SimdInstr::I64x2Neg => {
                self.pop_slot128(Xmm::Xmm1);
                self.asm.pxor(Xmm::Xmm0, Xmm::Xmm0);
                self.asm.psubq(Xmm::Xmm0, Xmm::Xmm1);
                self.push_slot128(Xmm::Xmm0);
            }
            SimdInstr::I64x2AllTrue => {
                self.pop_slot128(Xmm::Xmm0);
                self.asm.pxor(Xmm::Xmm1, Xmm::Xmm1);
                self.asm.pcmpeqq(Xmm::Xmm1, Xmm::Xmm0);
                self.asm.ptest(Xmm::Xmm1, Xmm::Xmm1);
                self.asm.setcc(Cc::E, Reg::Rax);
                self.asm.movzx_r8_32(Reg::Rax, Reg::Rax);
                self.push_slot(Reg::Rax);
            }
            SimdInstr::I64x2Bitmask => {
                self.pop_slot128(Xmm::Xmm0);
                self.asm.movmskpd(Reg::Rax, Xmm::Xmm0);
                self.push_slot(Reg::Rax);
            }
            SimdInstr::I64x2ExtendLowI32x4S => self.emit_simd_un(Asm::pmovsxdq),
            SimdInstr::I64x2ExtendHighI32x4S => {
                self.pop_slot128(Xmm::Xmm0);
                self.asm.psrldq_i(Xmm::Xmm0, 8);
                self.asm.pmovsxdq(Xmm::Xmm0, Xmm::Xmm0);
                self.push_slot128(Xmm::Xmm0);
            }
            SimdInstr::I64x2ExtendLowI32x4U => self.emit_simd_un(Asm::pmovzxdq),
            SimdInstr::I64x2ExtendHighI32x4U => {
                self.pop_slot128(Xmm::Xmm0);
                self.asm.psrldq_i(Xmm::Xmm0, 8);
                self.asm.pmovzxdq(Xmm::Xmm0, Xmm::Xmm0);
                self.push_slot128(Xmm::Xmm0);
            }
            SimdInstr::I64x2Shl => self.emit_simd_shift_imm_mask(63, Asm::psllq),
            SimdInstr::I64x2ShrS => self.emit_simd_shift_helper(SimdShiftOp::I64x2ShrS),
            SimdInstr::I64x2ShrU => self.emit_simd_shift_imm_mask(63, Asm::psrlq),
            SimdInstr::I64x2Add => self.emit_simd_bin(Asm::paddq),
            SimdInstr::I64x2Sub => self.emit_simd_bin(Asm::psubq),
            SimdInstr::I64x2Mul => {
                self.pop_slot128(Xmm::Xmm1); // b
                self.pop_slot128(Xmm::Xmm0); // a
                self.asm.movdqa_xx(Xmm::Xmm2, Xmm::Xmm0);
                self.asm.psrlq_i(Xmm::Xmm2, 32); // hi(a)
                self.asm.movdqa_xx(Xmm::Xmm3, Xmm::Xmm1);
                self.asm.psrlq_i(Xmm::Xmm3, 32); // hi(b)
                self.asm.pmuludq(Xmm::Xmm2, Xmm::Xmm1); // hi(a) * lo(b)
                self.asm.pmuludq(Xmm::Xmm3, Xmm::Xmm0); // hi(b) * lo(a)
                self.asm.paddq(Xmm::Xmm2, Xmm::Xmm3);
                self.asm.psllq_i(Xmm::Xmm2, 32);
                self.asm.pmuludq(Xmm::Xmm0, Xmm::Xmm1); // lo(a) * lo(b)
                self.asm.paddq(Xmm::Xmm0, Xmm::Xmm2);
                self.push_slot128(Xmm::Xmm0);
            }
            SimdInstr::I64x2ExtMulLowI32x4S => {
                self.pop_slot128(Xmm::Xmm1);
                self.pop_slot128(Xmm::Xmm0);
                self.asm.pshufd(Xmm::Xmm0, Xmm::Xmm0, 0x50);
                self.asm.pshufd(Xmm::Xmm1, Xmm::Xmm1, 0x50);
                self.asm.pmuldq(Xmm::Xmm0, Xmm::Xmm1);
                self.push_slot128(Xmm::Xmm0);
            }
            SimdInstr::I64x2ExtMulHighI32x4S => {
                self.pop_slot128(Xmm::Xmm1);
                self.pop_slot128(Xmm::Xmm0);
                self.asm.pshufd(Xmm::Xmm0, Xmm::Xmm0, 0xfa);
                self.asm.pshufd(Xmm::Xmm1, Xmm::Xmm1, 0xfa);
                self.asm.pmuldq(Xmm::Xmm0, Xmm::Xmm1);
                self.push_slot128(Xmm::Xmm0);
            }
            SimdInstr::I64x2ExtMulLowI32x4U => {
                self.pop_slot128(Xmm::Xmm1);
                self.pop_slot128(Xmm::Xmm0);
                self.asm.pshufd(Xmm::Xmm0, Xmm::Xmm0, 0x50);
                self.asm.pshufd(Xmm::Xmm1, Xmm::Xmm1, 0x50);
                self.asm.pmuludq(Xmm::Xmm0, Xmm::Xmm1);
                self.push_slot128(Xmm::Xmm0);
            }
            SimdInstr::I64x2ExtMulHighI32x4U => {
                self.pop_slot128(Xmm::Xmm1);
                self.pop_slot128(Xmm::Xmm0);
                self.asm.pshufd(Xmm::Xmm0, Xmm::Xmm0, 0xfa);
                self.asm.pshufd(Xmm::Xmm1, Xmm::Xmm1, 0xfa);
                self.asm.pmuludq(Xmm::Xmm0, Xmm::Xmm1);
                self.push_slot128(Xmm::Xmm0);
            }

            // ---------------------------------------------------------------
            // f32x4 & f64x2 ops
            // ---------------------------------------------------------------
            SimdInstr::F32x4Ceil => self.emit_simd_un(|a, d, s| a.roundps(d, s, RoundMode::Ceil)),
            SimdInstr::F32x4Floor => self.emit_simd_un(|a, d, s| a.roundps(d, s, RoundMode::Floor)),
            SimdInstr::F32x4Trunc => self.emit_simd_un(|a, d, s| a.roundps(d, s, RoundMode::Trunc)),
            SimdInstr::F32x4Nearest => {
                self.emit_simd_un(|a, d, s| a.roundps(d, s, RoundMode::NearestEven));
            }
            SimdInstr::F32x4Abs => {
                self.pop_slot128(Xmm::Xmm0);
                self.load_v128_const(Xmm::Xmm1, 0x7fff_ffff_7fff_ffff_7fff_ffff_7fff_ffffu128);
                self.asm.pand(Xmm::Xmm0, Xmm::Xmm1);
                self.push_slot128(Xmm::Xmm0);
            }
            SimdInstr::F32x4Neg => {
                self.pop_slot128(Xmm::Xmm0);
                self.load_v128_const(Xmm::Xmm1, 0x8000_0000_8000_0000_8000_0000_8000_0000u128);
                self.asm.pxor(Xmm::Xmm0, Xmm::Xmm1);
                self.push_slot128(Xmm::Xmm0);
            }
            SimdInstr::F32x4Sqrt => self.emit_simd_un(Asm::sqrtps),
            SimdInstr::F32x4Add => self.emit_simd_bin(Asm::addps),
            SimdInstr::F32x4Sub => self.emit_simd_bin(Asm::subps),
            SimdInstr::F32x4Mul => self.emit_simd_bin(Asm::mulps),
            SimdInstr::F32x4Div => self.emit_simd_bin(Asm::divps),
            SimdInstr::F32x4Min => self.emit_simd_bin_helper(SimdBinOp::F32x4Min),
            SimdInstr::F32x4Max => self.emit_simd_bin_helper(SimdBinOp::F32x4Max),
            SimdInstr::F32x4PMin | SimdInstr::F32x4RelaxedMin => {
                self.emit_simd_bin_swap(Asm::minps)
            }
            SimdInstr::F32x4PMax | SimdInstr::F32x4RelaxedMax => {
                self.emit_simd_bin_swap(Asm::maxps)
            }

            SimdInstr::F64x2Ceil => self.emit_simd_un(|a, d, s| a.roundpd(d, s, RoundMode::Ceil)),
            SimdInstr::F64x2Floor => self.emit_simd_un(|a, d, s| a.roundpd(d, s, RoundMode::Floor)),
            SimdInstr::F64x2Trunc => self.emit_simd_un(|a, d, s| a.roundpd(d, s, RoundMode::Trunc)),
            SimdInstr::F64x2Nearest => {
                self.emit_simd_un(|a, d, s| a.roundpd(d, s, RoundMode::NearestEven));
            }
            SimdInstr::F64x2Abs => {
                self.pop_slot128(Xmm::Xmm0);
                self.load_v128_const(Xmm::Xmm1, 0x7fff_ffff_ffff_ffff_7fff_ffff_ffff_ffffu128);
                self.asm.pand(Xmm::Xmm0, Xmm::Xmm1);
                self.push_slot128(Xmm::Xmm0);
            }
            SimdInstr::F64x2Neg => {
                self.pop_slot128(Xmm::Xmm0);
                self.load_v128_const(Xmm::Xmm1, 0x8000_0000_0000_0000_8000_0000_0000_0000u128);
                self.asm.pxor(Xmm::Xmm0, Xmm::Xmm1);
                self.push_slot128(Xmm::Xmm0);
            }
            SimdInstr::F64x2Sqrt => self.emit_simd_un(Asm::sqrtpd),
            SimdInstr::F64x2Add => self.emit_simd_bin(Asm::addpd),
            SimdInstr::F64x2Sub => self.emit_simd_bin(Asm::subpd),
            SimdInstr::F64x2Mul => self.emit_simd_bin(Asm::mulpd),
            SimdInstr::F64x2Div => self.emit_simd_bin(Asm::divpd),
            SimdInstr::F64x2Min => self.emit_simd_bin_helper(SimdBinOp::F64x2Min),
            SimdInstr::F64x2Max => self.emit_simd_bin_helper(SimdBinOp::F64x2Max),
            SimdInstr::F64x2PMin | SimdInstr::F64x2RelaxedMin => {
                self.emit_simd_bin_swap(Asm::minpd)
            }
            SimdInstr::F64x2PMax | SimdInstr::F64x2RelaxedMax => {
                self.emit_simd_bin_swap(Asm::maxpd)
            }

            // ---------------------------------------------------------------
            // Conversions & Relaxed SIMD FMA / Dot
            // ---------------------------------------------------------------
            SimdInstr::I32x4TruncSatF32x4S | SimdInstr::I32x4RelaxedTruncF32x4S => {
                self.emit_simd_un_helper(SimdUnOp::I32x4TruncSatF32x4S);
            }
            SimdInstr::I32x4TruncSatF32x4U | SimdInstr::I32x4RelaxedTruncF32x4U => {
                self.emit_simd_un_helper(SimdUnOp::I32x4TruncSatF32x4U);
            }
            SimdInstr::I32x4TruncSatF64x2SZero | SimdInstr::I32x4RelaxedTruncF64x2SZero => {
                self.emit_simd_un_helper(SimdUnOp::I32x4TruncSatF64x2SZero);
            }
            SimdInstr::I32x4TruncSatF64x2UZero | SimdInstr::I32x4RelaxedTruncF64x2UZero => {
                self.emit_simd_un_helper(SimdUnOp::I32x4TruncSatF64x2UZero);
            }
            SimdInstr::F32x4ConvertI32x4S => self.emit_simd_un(Asm::cvtdq2ps),
            SimdInstr::F32x4ConvertI32x4U => self.emit_simd_un_helper(SimdUnOp::F32x4ConvertI32x4U),
            SimdInstr::F64x2ConvertLowI32x4S => self.emit_simd_un(Asm::cvtdq2pd),
            SimdInstr::F64x2ConvertLowI32x4U => {
                self.emit_simd_un_helper(SimdUnOp::F64x2ConvertLowI32x4U);
            }
            SimdInstr::F32x4DemoteF64x2Zero => self.emit_simd_un(Asm::cvtpd2ps),
            SimdInstr::F64x2PromoteLowF32x4 => self.emit_simd_un(Asm::cvtps2pd),

            // Native x86-64-v3 FMA3 relaxed madd / nmadd (`a * b + c` / `-(a * b) + c`)
            SimdInstr::F32x4RelaxedMadd => {
                self.pop_slot128(Xmm::Xmm2); // c
                self.pop_slot128(Xmm::Xmm1); // b
                self.pop_slot128(Xmm::Xmm0); // a
                self.asm.vfmadd231ps(Xmm::Xmm2, Xmm::Xmm0, Xmm::Xmm1);
                self.push_slot128(Xmm::Xmm2);
            }
            SimdInstr::F32x4RelaxedNmadd => {
                self.pop_slot128(Xmm::Xmm2); // c
                self.pop_slot128(Xmm::Xmm1); // b
                self.pop_slot128(Xmm::Xmm0); // a
                self.asm.vfnmadd231ps(Xmm::Xmm2, Xmm::Xmm0, Xmm::Xmm1);
                self.push_slot128(Xmm::Xmm2);
            }
            SimdInstr::F64x2RelaxedMadd => {
                self.pop_slot128(Xmm::Xmm2); // c
                self.pop_slot128(Xmm::Xmm1); // b
                self.pop_slot128(Xmm::Xmm0); // a
                self.asm.vfmadd231pd(Xmm::Xmm2, Xmm::Xmm0, Xmm::Xmm1);
                self.push_slot128(Xmm::Xmm2);
            }
            SimdInstr::F64x2RelaxedNmadd => {
                self.pop_slot128(Xmm::Xmm2); // c
                self.pop_slot128(Xmm::Xmm1); // b
                self.pop_slot128(Xmm::Xmm0); // a
                self.asm.vfnmadd231pd(Xmm::Xmm2, Xmm::Xmm0, Xmm::Xmm1);
                self.push_slot128(Xmm::Xmm2);
            }

            // Native x86 SSSE3 relaxed dot products (`pmaddubsw` takes unsigned in dst = b, signed in src = a)
            SimdInstr::I16x8RelaxedDotI8x16I7x16S => self.emit_simd_bin_swap(Asm::pmaddubsw),
            SimdInstr::I32x4RelaxedDotI8x16I7x16AddS => {
                self.pop_slot128(Xmm::Xmm2); // c (i32x4 accumulator)
                self.pop_slot128(Xmm::Xmm1); // b (i7x16)
                self.pop_slot128(Xmm::Xmm0); // a (i8x16)
                self.asm.pmaddubsw(Xmm::Xmm1, Xmm::Xmm0);
                self.load_v128_const(Xmm::Xmm3, 0x0001_0001_0001_0001_0001_0001_0001_0001u128);
                self.asm.pmaddwd(Xmm::Xmm1, Xmm::Xmm3);
                self.asm.paddd(Xmm::Xmm1, Xmm::Xmm2);
                self.push_slot128(Xmm::Xmm1);
            }
        }
    }
}
