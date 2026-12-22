use super::{
    CtrlEntry, CtrlKind, FuncCompiler, FusedBranch, IntBinOp, VMCTX, VSlot, emit_call_helper,
    reg_bit,
};
use crate::binary::Instr;
use crate::trap::TrapCode;
use crate::x64::{Asm, Cc, Reg, Xmm};

impl<'a> FuncCompiler<'a> {
    /// Checks whether the next instruction is a fusible `BrIf` (arity 0) or `If`.
    /// When fusing with `If`, flushes everything below the `arity_in` comparison operands
    /// BEFORE flags are generated so both `then` and `else` start with canonical slots.
    pub(super) fn try_prep_fused_branch(
        &mut self,
        arity_in: usize,
        next: Option<&Instr>,
    ) -> Option<FusedBranch> {
        match next {
            Some(&Instr::BrIf(depth)) => {
                let idx = self.ctrls.len() - 1 - (depth as usize);
                let (target_label, arity) = self.ctrls[idx].branch_target();
                if arity == 0 {
                    self.ctrls[idx].branched_to = true;
                    Some(FusedBranch::BrIf(target_label))
                } else {
                    None
                }
            }
            Some(&Instr::If(bt)) => {
                let (p, r) = self.resolve_block_arity(bt);
                self.flush_prefix(self.vstack.len() - arity_in);
                Some(FusedBranch::If {
                    block_type: bt,
                    else_lbl: self.asm.label(),
                    end_lbl: self.asm.label(),
                    param_arity: p,
                    result_arity: r,
                })
            }
            _ => None,
        }
    }

    pub(super) fn finish_fused_branch(&mut self, cc: Cc, fused: FusedBranch) -> bool {
        match fused {
            FusedBranch::BrIf(target_label) => {
                self.asm.jcc(cc, target_label);
            }
            FusedBranch::If {
                block_type,
                else_lbl,
                end_lbl,
                param_arity,
                result_arity,
            } => {
                self.asm.jcc(cc.invert(), else_lbl);
                let base_height = self.vstack.len() - param_arity;
                self.set_block_param_gc(base_height, block_type);
                self.ctrls.push(CtrlEntry {
                    kind: CtrlKind::If,
                    block_type,
                    param_arity,
                    result_arity,
                    base_height,
                    entry_label: end_lbl,
                    end_label: end_lbl,
                    else_label: Some(else_lbl),
                    try_state: None,
                    unreachable: false,
                    branched_to: false,
                });
            }
        }
        true
    }

    /// Returns `Some(imm32)` when `slot` is an integer constant representable as
    /// a signed 32-bit x86-64 immediate for width `is_64`.
    #[inline]
    fn slot_imm32(slot: VSlot, is_64: bool) -> Option<i32> {
        match (is_64, slot) {
            (false, VSlot::Imm32(imm)) => Some(imm),
            (true, VSlot::Imm64(imm)) => i32::try_from(imm).ok(),
            _ => None,
        }
    }

    pub(super) fn emit_eqz(&mut self, is_64: bool, next: Option<&Instr>) -> bool {
        let fused = self.try_prep_fused_branch(1, next);
        let (val, idx) = self.pop_vslot();
        if let VSlot::Local(l) = val
            && let Some(preg) = self.pinned_reg(l)
        {
            if is_64 {
                self.asm.test_rr64(preg, preg);
            } else {
                self.asm.test_rr32(preg, preg);
            }
            if let Some(f) = fused {
                return self.finish_fused_branch(Cc::E, f);
            }
            let dst = self.alloc_reg();
            self.asm.setcc(Cc::E, dst);
            self.asm.movzx_r8_32(dst, dst);
            self.push_reg(dst);
            return false;
        }
        let r = self.materialize_to_reg(val, idx, is_64);
        if is_64 {
            self.asm.test_rr64(r, r);
        } else {
            self.asm.test_rr32(r, r);
        }
        if let Some(f) = fused {
            self.free_reg(r);
            return self.finish_fused_branch(Cc::E, f);
        }
        self.asm.setcc(Cc::E, r);
        self.asm.movzx_r8_32(r, r);
        self.push_reg(r);
        false
    }

    fn emit_cmp_rhs(&mut self, is_64: bool, lhs_reg: Reg, rhs: VSlot, ri: usize) {
        if let Some(imm) = Self::slot_imm32(rhs, is_64) {
            if is_64 {
                self.asm.cmp_ri64(lhs_reg, imm);
            } else {
                self.asm.cmp_ri32(lhs_reg, imm);
            }
        } else if let VSlot::Local(rl) = rhs
            && let Some(rpreg) = self.pinned_reg(rl)
        {
            if is_64 {
                self.asm.cmp_rr64(lhs_reg, rpreg);
            } else {
                self.asm.cmp_rr32(lhs_reg, rpreg);
            }
        } else {
            let rr = self.materialize_to_reg(rhs, ri, is_64);
            if is_64 {
                self.asm.cmp_rr64(lhs_reg, rr);
            } else {
                self.asm.cmp_rr32(lhs_reg, rr);
            }
            self.free_reg(rr);
        }
    }

    pub(super) fn emit_cmp(&mut self, is_64: bool, cc: Cc, next: Option<&Instr>) -> bool {
        let fused = self.try_prep_fused_branch(2, next);
        let (rhs, ri) = self.pop_vslot();
        let (lhs, li) = self.pop_vslot();
        // Fast path: `lhs` is pinned in `r14`/`r15` — compare directly with zero moves.
        if let VSlot::Local(l) = lhs
            && let Some(lpreg) = self.pinned_reg(l)
        {
            self.emit_cmp_rhs(is_64, lpreg, rhs, ri);
            if let Some(f) = fused {
                return self.finish_fused_branch(cc, f);
            }
            let dst = self.alloc_reg();
            self.asm.setcc(cc, dst);
            self.asm.movzx_r8_32(dst, dst);
            self.push_reg(dst);
            return false;
        }
        let rl = self.materialize_to_reg(lhs, li, is_64);
        self.emit_cmp_rhs(is_64, rl, rhs, ri);
        if let Some(f) = fused {
            self.free_reg(rl);
            return self.finish_fused_branch(cc, f);
        }
        self.asm.setcc(cc, rl);
        self.asm.movzx_r8_32(rl, rl);
        self.push_reg(rl);
        false
    }

    pub(super) fn emit_fcmp_eq(&mut self, is_64: bool, negate: bool) {
        let (rhs, ri) = self.pop_vslot();
        let (lhs, li) = self.pop_vslot();
        let rl = self.materialize_to_reg(lhs, li, is_64);
        let rr = self.materialize_to_reg(rhs, ri, is_64);
        if is_64 {
            self.asm.movq_xr(Xmm::Xmm0, rl);
            self.asm.movq_xr(Xmm::Xmm1, rr);
            self.asm.ucomisd(Xmm::Xmm0, Xmm::Xmm1);
        } else {
            self.asm.movd_xr(Xmm::Xmm0, rl);
            self.asm.movd_xr(Xmm::Xmm1, rr);
            self.asm.ucomiss(Xmm::Xmm0, Xmm::Xmm1);
        }
        if negate {
            self.asm.setcc(Cc::Ne, rl);
            self.asm.setcc(Cc::P, rr);
            self.asm.or_rr32(rl, rr);
        } else {
            self.asm.setcc(Cc::E, rl);
            self.asm.setcc(Cc::Np, rr);
            self.asm.and_rr32(rl, rr);
        }
        self.free_reg(rr);
        self.asm.movzx_r8_32(rl, rl);
        self.push_reg(rl);
    }

    pub(super) fn emit_fcmp_ord(
        &mut self,
        is_64: bool,
        cc: Cc,
        swap: bool,
        next: Option<&Instr>,
    ) -> bool {
        let fused = self.try_prep_fused_branch(2, next);
        let (rhs, ri) = self.pop_vslot();
        let (lhs, li) = self.pop_vslot();
        let rl = self.materialize_to_reg(lhs, li, is_64);
        let rr = self.materialize_to_reg(rhs, ri, is_64);
        if is_64 {
            self.asm.movq_xr(Xmm::Xmm0, rl);
            self.asm.movq_xr(Xmm::Xmm1, rr);
        } else {
            self.asm.movd_xr(Xmm::Xmm0, rl);
            self.asm.movd_xr(Xmm::Xmm1, rr);
        }
        self.free_reg(rr);
        let (a, b) = if swap {
            (Xmm::Xmm1, Xmm::Xmm0)
        } else {
            (Xmm::Xmm0, Xmm::Xmm1)
        };
        if is_64 {
            self.asm.ucomisd(a, b);
        } else {
            self.asm.ucomiss(a, b);
        }
        if let Some(f) = fused {
            self.free_reg(rl);
            return self.finish_fused_branch(cc, f);
        }
        self.asm.setcc(cc, rl);
        self.asm.movzx_r8_32(rl, rl);
        self.push_reg(rl);
        false
    }

    fn emit_alu_rr(&mut self, is_64: bool, op: IntBinOp, dst: Reg, src: Reg) {
        match (is_64, op) {
            (false, IntBinOp::Add) => self.asm.add_rr32(dst, src),
            (false, IntBinOp::Sub) => self.asm.sub_rr32(dst, src),
            (false, IntBinOp::Mul) => self.asm.imul_rr32(dst, src),
            (false, IntBinOp::And) => self.asm.and_rr32(dst, src),
            (false, IntBinOp::Or) => self.asm.or_rr32(dst, src),
            (false, IntBinOp::Xor) => self.asm.xor_rr32(dst, src),
            (true, IntBinOp::Add) => self.asm.add_rr64(dst, src),
            (true, IntBinOp::Sub) => self.asm.sub_rr64(dst, src),
            (true, IntBinOp::Mul) => self.asm.imul_rr64(dst, src),
            (true, IntBinOp::And) => self.asm.and_rr64(dst, src),
            (true, IntBinOp::Or) => self.asm.or_rr64(dst, src),
            (true, IntBinOp::Xor) => self.asm.xor_rr64(dst, src),
            _ => unreachable!("shift handled separately"),
        }
    }

    fn emit_alu_ri(&mut self, is_64: bool, op: IntBinOp, dst: Reg, imm: i32) {
        let shift_mask = if is_64 { 63u8 } else { 31u8 };
        match op {
            IntBinOp::Add if imm != 0 => {
                if is_64 {
                    self.asm.add_ri64(dst, imm);
                } else {
                    self.asm.add_ri32(dst, imm);
                }
            }
            IntBinOp::Sub if imm != 0 => {
                if is_64 {
                    self.asm.sub_ri64(dst, imm);
                } else {
                    self.asm.sub_ri32(dst, imm);
                }
            }
            IntBinOp::Add | IntBinOp::Sub => {}
            IntBinOp::Mul => {
                if imm == 0 {
                    self.asm.xor_rr32(dst, dst);
                } else if imm == 1 {
                    // identity
                } else if (!is_64 || imm > 0) && (imm as u32).is_power_of_two() {
                    let s = (imm as u32).trailing_zeros() as u8;
                    if is_64 {
                        self.asm.shl_ri64(dst, s);
                    } else {
                        self.asm.shl_ri32(dst, s);
                    }
                } else if is_64 {
                    self.asm.imul_ri64(dst, dst, imm);
                } else {
                    self.asm.imul_ri32(dst, dst, imm);
                }
            }
            IntBinOp::And => {
                if is_64 {
                    self.asm.and_ri64(dst, imm);
                } else {
                    self.asm.and_ri32(dst, imm);
                }
            }
            IntBinOp::Or if imm != 0 => {
                if is_64 {
                    self.asm.or_ri64(dst, imm);
                } else {
                    self.asm.or_ri32(dst, imm);
                }
            }
            IntBinOp::Xor if imm != 0 => {
                if is_64 {
                    self.asm.xor_ri64(dst, imm);
                } else {
                    self.asm.xor_ri32(dst, imm);
                }
            }
            IntBinOp::Or | IntBinOp::Xor => {}
            IntBinOp::Shl | IntBinOp::ShrS | IntBinOp::ShrU | IntBinOp::Rotl | IntBinOp::Rotr => {
                let s = (imm as u8) & shift_mask;
                if s != 0 {
                    match (is_64, op) {
                        (false, IntBinOp::Shl) => self.asm.shl_ri32(dst, s),
                        (false, IntBinOp::ShrS) => self.asm.sar_ri32(dst, s),
                        (false, IntBinOp::ShrU) => self.asm.shr_ri32(dst, s),
                        (false, IntBinOp::Rotl) => self.asm.rol_ri32(dst, s),
                        (false, IntBinOp::Rotr) => self.asm.ror_ri32(dst, s),
                        (true, IntBinOp::Shl) => self.asm.shl_ri64(dst, s),
                        (true, IntBinOp::ShrS) => self.asm.sar_ri64(dst, s),
                        (true, IntBinOp::ShrU) => self.asm.shr_ri64(dst, s),
                        (true, IntBinOp::Rotl) => self.asm.rol_ri64(dst, s),
                        (true, IntBinOp::Rotr) => self.asm.ror_ri64(dst, s),
                        _ => unreachable!(),
                    }
                }
            }
        }
    }

    fn emit_shift_cl(&mut self, is_64: bool, op: IntBinOp, dst: Reg) {
        match (is_64, op) {
            (false, IntBinOp::Shl) => self.asm.shl_cl32(dst),
            (false, IntBinOp::ShrS) => self.asm.sar_cl32(dst),
            (false, IntBinOp::ShrU) => self.asm.shr_cl32(dst),
            (false, IntBinOp::Rotl) => self.asm.rol_cl32(dst),
            (false, IntBinOp::Rotr) => self.asm.ror_cl32(dst),
            (true, IntBinOp::Shl) => self.asm.shl_cl64(dst),
            (true, IntBinOp::ShrS) => self.asm.sar_cl64(dst),
            (true, IntBinOp::ShrU) => self.asm.shr_cl64(dst),
            (true, IntBinOp::Rotl) => self.asm.rol_cl64(dst),
            (true, IntBinOp::Rotr) => self.asm.ror_cl64(dst),
            _ => unreachable!("non-shift op"),
        }
    }

    fn emit_int_rhs(&mut self, is_64: bool, op: IntBinOp, dst: Reg, rhs: VSlot, ri: usize) {
        if is_64
            && op == IntBinOp::Mul
            && let VSlot::Imm64(imm) = rhs
            && (imm as u64).is_power_of_two()
        {
            let s = (imm as u64).trailing_zeros() as u8;
            if s != 0 {
                self.asm.shl_ri64(dst, s);
            }
        } else if let Some(imm) = Self::slot_imm32(rhs, is_64) {
            self.emit_alu_ri(is_64, op, dst, imm);
        } else if let VSlot::Local(rl) = rhs
            && let Some(rpreg) = self.pinned_reg(rl)
        {
            self.emit_alu_rr(is_64, op, dst, rpreg);
        } else {
            let rr = self.materialize_to_reg(rhs, ri, is_64);
            self.emit_alu_rr(is_64, op, dst, rr);
            self.free_reg(rr);
        }
    }

    pub(super) fn emit_int_bin(&mut self, is_64: bool, op: IntBinOp, next: Option<&Instr>) -> bool {
        let (mut rhs, mut ri) = self.pop_vslot();
        let (mut lhs, mut li) = self.pop_vslot();

        // Constant fold pure immediate expressions.
        match (is_64, lhs, rhs) {
            (false, VSlot::Imm32(a), VSlot::Imm32(b)) => {
                self.push_vslot(VSlot::Imm32(op.fold32(a, b)));
                return false;
            }
            (true, VSlot::Imm64(a), VSlot::Imm64(b)) => {
                self.push_vslot(VSlot::Imm64(op.fold64(a, b)));
                return false;
            }
            _ => {}
        }

        // In-place update of pinned local: `local.get x; <rhs>; op; local.set/tee x` -> 1 insn.
        if let Some(&Instr::LocalSet(dst_idx) | &Instr::LocalTee(dst_idx)) = next
            && lhs == VSlot::Local(dst_idx)
            && let Some(preg) = self.pinned_reg(dst_idx)
            && !self.vstack.contains(&VSlot::Local(dst_idx))
        {
            let is_tee = matches!(next, Some(Instr::LocalTee(_)));
            if op.is_shift() {
                match (is_64, rhs) {
                    (false, VSlot::Imm32(imm)) => self.emit_alu_ri(false, op, preg, imm),
                    (true, VSlot::Imm64(imm)) => self.emit_alu_ri(true, op, preg, imm as i32),
                    _ => {
                        if rhs != VSlot::Reg(Reg::Rcx) {
                            self.evict_reg(Reg::Rcx);
                        }
                        self.load_vslot_into(Reg::Rcx, rhs, ri, false);
                        self.free_vslot(rhs);
                        self.emit_shift_cl(is_64, op, preg);
                    }
                }
            } else {
                self.emit_int_rhs(is_64, op, preg, rhs, ri);
            }
            if is_tee {
                self.push_vslot(VSlot::Local(dst_idx));
            }
            return true;
        }

        // Canonicalize commutative ops: prefer immediate on RHS, else reuse a Reg on LHS.
        let lhs_is_imm = if is_64 {
            matches!(lhs, VSlot::Imm64(_))
        } else {
            matches!(lhs, VSlot::Imm32(_))
        };
        if op.is_commutative()
            && (lhs_is_imm || (!matches!(lhs, VSlot::Reg(_)) && matches!(rhs, VSlot::Reg(_))))
        {
            std::mem::swap(&mut lhs, &mut rhs);
            std::mem::swap(&mut li, &mut ri);
        }

        if op.is_shift() {
            match (is_64, rhs) {
                (false, VSlot::Imm32(imm)) => {
                    let dst = self.materialize_to_reg(lhs, li, false);
                    self.emit_alu_ri(false, op, dst, imm);
                    self.push_reg(dst);
                }
                (true, VSlot::Imm64(imm)) => {
                    let dst = self.materialize_to_reg(lhs, li, true);
                    self.emit_alu_ri(true, op, dst, imm as i32);
                    self.push_reg(dst);
                }
                _ => {
                    let dst = self.materialize_to_reg_avoiding(lhs, li, is_64, reg_bit(Reg::Rcx));
                    if rhs != VSlot::Reg(Reg::Rcx) {
                        self.evict_reg(Reg::Rcx);
                    }
                    self.load_vslot_into(Reg::Rcx, rhs, ri, false);
                    self.free_vslot(rhs);
                    self.emit_shift_cl(is_64, op, dst);
                    self.push_reg(dst);
                }
            }
            return false;
        }

        let dst = self.materialize_to_reg(lhs, li, is_64);
        self.emit_int_rhs(is_64, op, dst, rhs, ri);
        self.push_reg(dst);
        false
    }

    pub(super) fn emit_div_rem(&mut self, is_64: bool, signed: bool, is_rem: bool) {
        self.flush_all();
        self.pop_slot_addr(is_64, Reg::Rcx); // rhs
        self.pop_slot_addr(is_64, Reg::Rax); // lhs

        let ok_zero = self.asm.label();
        if is_64 {
            self.asm.test_rr64(Reg::Rcx, Reg::Rcx);
        } else {
            self.asm.test_rr32(Reg::Rcx, Reg::Rcx);
        }
        self.asm.jcc(Cc::Ne, ok_zero);
        self.emit_trap(TrapCode::IntegerDivideByZero);
        self.asm.bind(ok_zero);

        if signed {
            let do_div = self.asm.label();
            let done = self.asm.label();
            if is_64 {
                self.asm.cmp_ri64(Reg::Rcx, -1);
                self.asm.jcc(Cc::Ne, do_div);
                self.asm.mov_ri64(Reg::Rdx, i64::MIN as u64);
                self.asm.cmp_rr64(Reg::Rax, Reg::Rdx);
            } else {
                self.asm.cmp_ri32(Reg::Rcx, -1);
                self.asm.jcc(Cc::Ne, do_div);
                self.asm.cmp_ri32(Reg::Rax, i32::MIN);
            }
            self.asm.jcc(Cc::Ne, do_div);
            if is_rem {
                self.asm.xor_rr32(Reg::Rax, Reg::Rax);
                self.asm.jmp(done);
            } else {
                self.emit_trap(TrapCode::IntegerOverflow);
            }
            self.asm.bind(do_div);
            if is_64 {
                self.asm.cqo();
                self.asm.idiv_r64(Reg::Rcx);
                if is_rem {
                    self.asm.mov_rr64(Reg::Rax, Reg::Rdx);
                }
            } else {
                self.asm.cdq();
                self.asm.idiv_r32(Reg::Rcx);
                if is_rem {
                    self.asm.mov_rr32(Reg::Rax, Reg::Rdx);
                }
            }
            self.asm.bind(done);
        } else {
            self.asm.xor_rr32(Reg::Rdx, Reg::Rdx);
            if is_64 {
                self.asm.div_r64(Reg::Rcx);
                if is_rem {
                    self.asm.mov_rr64(Reg::Rax, Reg::Rdx);
                }
            } else {
                self.asm.div_r32(Reg::Rcx);
                if is_rem {
                    self.asm.mov_rr32(Reg::Rax, Reg::Rdx);
                }
            }
        }
        self.push_rax_result();
    }

    pub(super) fn emit_float_unop(&mut self, is_64: bool, op: impl FnOnce(&mut Asm)) {
        let (v, i) = self.pop_vslot();
        let r = self.materialize_to_reg(v, i, is_64);
        if is_64 {
            self.asm.movq_xr(Xmm::Xmm0, r);
            op(self.asm);
            self.asm.movq_rx(r, Xmm::Xmm0);
        } else {
            self.asm.movd_xr(Xmm::Xmm0, r);
            op(self.asm);
            self.asm.movd_rx(r, Xmm::Xmm0);
        }
        self.push_reg(r);
    }

    pub(super) fn emit_float_binop(&mut self, is_64: bool, op: impl FnOnce(&mut Asm)) {
        let (rhs, ri) = self.pop_vslot();
        let (lhs, li) = self.pop_vslot();
        let rl = self.materialize_to_reg(lhs, li, is_64);
        let rr = self.materialize_to_reg(rhs, ri, is_64);
        if is_64 {
            self.asm.movq_xr(Xmm::Xmm0, rl);
            self.asm.movq_xr(Xmm::Xmm1, rr);
            self.free_reg(rr);
            op(self.asm);
            self.asm.movq_rx(rl, Xmm::Xmm0);
        } else {
            self.asm.movd_xr(Xmm::Xmm0, rl);
            self.asm.movd_xr(Xmm::Xmm1, rr);
            self.free_reg(rr);
            op(self.asm);
            self.asm.movd_rx(rl, Xmm::Xmm0);
        }
        self.push_reg(rl);
    }

    pub(super) fn emit_helper_un(&mut self, is_64: bool, helper_offset: usize) {
        self.flush_all();
        self.pop_slot_addr(is_64, Reg::Rdi);
        emit_call_helper(self.asm, helper_offset);
        self.push_rax_result();
    }

    pub(super) fn emit_helper_bin(&mut self, is_64: bool, helper_offset: usize) {
        self.flush_all();
        self.pop_slot_addr(is_64, Reg::Rsi);
        self.pop_slot_addr(is_64, Reg::Rdi);
        emit_call_helper(self.asm, helper_offset);
        self.push_rax_result();
    }

    pub(super) fn emit_helper_ctx_u(&mut self, is_64: bool, helper_offset: usize) {
        self.flush_all();
        self.emit_sync_fuel_to_ctx();
        self.pop_slot_addr(is_64, Reg::Rsi);
        self.asm.mov_rr64(Reg::Rdi, VMCTX);
        emit_call_helper(self.asm, helper_offset);
        self.push_rax_result();
    }
}
