use super::*;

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

    pub(super) fn emit_cmp32(&mut self, cc: Cc, next: Option<&Instr>) -> bool {
        let fused = self.try_prep_fused_branch(2, next);
        let (rhs, ri) = self.pop_vslot();
        let (lhs, li) = self.pop_vslot();
        // Fast path: `lhs` is pinned in `r14`/`r15` — compare directly with zero moves!
        if let VSlot::Local(l) = lhs
            && let Some(lpreg) = self.pinned_reg(l)
        {
            match rhs {
                VSlot::Imm32(imm) => self.asm.cmp_ri32(lpreg, imm),
                VSlot::Local(rl) if self.pinned_reg(rl).is_some() => {
                    self.asm.cmp_rr32(lpreg, self.pinned_reg(rl).unwrap());
                }
                _ => {
                    let rr = self.materialize_to_reg(rhs, ri, false);
                    self.asm.cmp_rr32(lpreg, rr);
                    self.free_reg(rr);
                }
            }
            if let Some(f) = fused {
                return self.finish_fused_branch(cc, f);
            }
            let dst = self.alloc_reg();
            self.asm.setcc(cc, dst);
            self.asm.movzx_r8_32(dst, dst);
            self.push_reg(dst);
            return false;
        }
        let rl = self.materialize_to_reg(lhs, li, false);
        match rhs {
            VSlot::Imm32(imm) => self.asm.cmp_ri32(rl, imm),
            VSlot::Local(rl_idx) if self.pinned_reg(rl_idx).is_some() => {
                self.asm.cmp_rr32(rl, self.pinned_reg(rl_idx).unwrap());
            }
            _ => {
                let rr = self.materialize_to_reg(rhs, ri, false);
                self.asm.cmp_rr32(rl, rr);
                self.free_reg(rr);
            }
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

    pub(super) fn emit_cmp64(&mut self, cc: Cc, next: Option<&Instr>) -> bool {
        let fused = self.try_prep_fused_branch(2, next);
        let (rhs, ri) = self.pop_vslot();
        let (lhs, li) = self.pop_vslot();
        if let VSlot::Local(l) = lhs
            && let Some(lpreg) = self.pinned_reg(l)
        {
            match rhs {
                VSlot::Imm64(imm) if i32::try_from(imm).is_ok() => {
                    self.asm.cmp_ri64(lpreg, imm as i32);
                }
                VSlot::Local(rl) if self.pinned_reg(rl).is_some() => {
                    self.asm.cmp_rr64(lpreg, self.pinned_reg(rl).unwrap());
                }
                _ => {
                    let rr = self.materialize_to_reg(rhs, ri, true);
                    self.asm.cmp_rr64(lpreg, rr);
                    self.free_reg(rr);
                }
            }
            if let Some(f) = fused {
                return self.finish_fused_branch(cc, f);
            }
            let dst = self.alloc_reg();
            self.asm.setcc(cc, dst);
            self.asm.movzx_r8_32(dst, dst);
            self.push_reg(dst);
            return false;
        }
        let rl = self.materialize_to_reg(lhs, li, true);
        match rhs {
            VSlot::Imm64(imm) if i32::try_from(imm).is_ok() => {
                self.asm.cmp_ri64(rl, imm as i32);
            }
            VSlot::Local(rl_idx) if self.pinned_reg(rl_idx).is_some() => {
                self.asm.cmp_rr64(rl, self.pinned_reg(rl_idx).unwrap());
            }
            _ => {
                let rr = self.materialize_to_reg(rhs, ri, true);
                self.asm.cmp_rr64(rl, rr);
                self.free_reg(rr);
            }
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

    pub(super) fn emit_fcmp32_eq(&mut self, negate: bool) {
        let (rhs, ri) = self.pop_vslot();
        let (lhs, li) = self.pop_vslot();
        let rl = self.materialize_to_reg(lhs, li, false);
        let rr = self.materialize_to_reg(rhs, ri, false);
        self.asm.movd_xr(Xmm::Xmm0, rl);
        self.asm.movd_xr(Xmm::Xmm1, rr);
        self.asm.ucomiss(Xmm::Xmm0, Xmm::Xmm1);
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

    pub(super) fn emit_fcmp32_ord(&mut self, cc: Cc, swap: bool, next: Option<&Instr>) -> bool {
        let fused = self.try_prep_fused_branch(2, next);
        let (rhs, ri) = self.pop_vslot();
        let (lhs, li) = self.pop_vslot();
        let rl = self.materialize_to_reg(lhs, li, false);
        let rr = self.materialize_to_reg(rhs, ri, false);
        self.asm.movd_xr(Xmm::Xmm0, rl);
        self.asm.movd_xr(Xmm::Xmm1, rr);
        self.free_reg(rr);
        if swap {
            self.asm.ucomiss(Xmm::Xmm1, Xmm::Xmm0);
        } else {
            self.asm.ucomiss(Xmm::Xmm0, Xmm::Xmm1);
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

    pub(super) fn emit_fcmp64_eq(&mut self, negate: bool) {
        let (rhs, ri) = self.pop_vslot();
        let (lhs, li) = self.pop_vslot();
        let rl = self.materialize_to_reg(lhs, li, true);
        let rr = self.materialize_to_reg(rhs, ri, true);
        self.asm.movq_xr(Xmm::Xmm0, rl);
        self.asm.movq_xr(Xmm::Xmm1, rr);
        self.asm.ucomisd(Xmm::Xmm0, Xmm::Xmm1);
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

    pub(super) fn emit_fcmp64_ord(&mut self, cc: Cc, swap: bool, next: Option<&Instr>) -> bool {
        let fused = self.try_prep_fused_branch(2, next);
        let (rhs, ri) = self.pop_vslot();
        let (lhs, li) = self.pop_vslot();
        let rl = self.materialize_to_reg(lhs, li, true);
        let rr = self.materialize_to_reg(rhs, ri, true);
        self.asm.movq_xr(Xmm::Xmm0, rl);
        self.asm.movq_xr(Xmm::Xmm1, rr);
        self.free_reg(rr);
        if swap {
            self.asm.ucomisd(Xmm::Xmm1, Xmm::Xmm0);
        } else {
            self.asm.ucomisd(Xmm::Xmm0, Xmm::Xmm1);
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

    pub(super) fn emit_alu_rr32(&mut self, op: IntBinOp, dst: Reg, src: Reg) {
        match op {
            IntBinOp::Add => self.asm.add_rr32(dst, src),
            IntBinOp::Sub => self.asm.sub_rr32(dst, src),
            IntBinOp::Mul => self.asm.imul_rr32(dst, src),
            IntBinOp::And => self.asm.and_rr32(dst, src),
            IntBinOp::Or => self.asm.or_rr32(dst, src),
            IntBinOp::Xor => self.asm.xor_rr32(dst, src),
            _ => unreachable!("shift handled separately"),
        }
    }

    pub(super) fn emit_alu_ri32(&mut self, op: IntBinOp, dst: Reg, imm: i32) {
        match op {
            IntBinOp::Add => {
                if imm != 0 {
                    self.asm.add_ri32(dst, imm);
                }
            }
            IntBinOp::Sub => {
                if imm != 0 {
                    self.asm.sub_ri32(dst, imm);
                }
            }
            IntBinOp::Mul => {
                if imm == 0 {
                    self.asm.xor_rr32(dst, dst);
                } else if imm == 1 {
                    // identity
                } else if (imm as u32).is_power_of_two() {
                    self.asm.shl_ri32(dst, (imm as u32).trailing_zeros() as u8);
                } else {
                    self.asm.imul_ri32(dst, dst, imm);
                }
            }
            IntBinOp::And => self.asm.and_ri32(dst, imm),
            IntBinOp::Or => {
                if imm != 0 {
                    self.asm.or_ri32(dst, imm);
                }
            }
            IntBinOp::Xor => {
                if imm != 0 {
                    self.asm.xor_ri32(dst, imm);
                }
            }
            IntBinOp::Shl => {
                let s = (imm as u8) & 31;
                if s != 0 {
                    self.asm.shl_ri32(dst, s);
                }
            }
            IntBinOp::ShrS => {
                let s = (imm as u8) & 31;
                if s != 0 {
                    self.asm.sar_ri32(dst, s);
                }
            }
            IntBinOp::ShrU => {
                let s = (imm as u8) & 31;
                if s != 0 {
                    self.asm.shr_ri32(dst, s);
                }
            }
            IntBinOp::Rotl => {
                let s = (imm as u8) & 31;
                if s != 0 {
                    self.asm.rol_ri32(dst, s);
                }
            }
            IntBinOp::Rotr => {
                let s = (imm as u8) & 31;
                if s != 0 {
                    self.asm.ror_ri32(dst, s);
                }
            }
        }
    }

    pub(super) fn emit_shift_cl32(&mut self, op: IntBinOp, dst: Reg) {
        match op {
            IntBinOp::Shl => self.asm.shl_cl32(dst),
            IntBinOp::ShrS => self.asm.sar_cl32(dst),
            IntBinOp::ShrU => self.asm.shr_cl32(dst),
            IntBinOp::Rotl => self.asm.rol_cl32(dst),
            IntBinOp::Rotr => self.asm.ror_cl32(dst),
            _ => unreachable!("non-shift op"),
        }
    }

    pub(super) fn emit_alu_rr64(&mut self, op: IntBinOp, dst: Reg, src: Reg) {
        match op {
            IntBinOp::Add => self.asm.add_rr64(dst, src),
            IntBinOp::Sub => self.asm.sub_rr64(dst, src),
            IntBinOp::Mul => self.asm.imul_rr64(dst, src),
            IntBinOp::And => self.asm.and_rr64(dst, src),
            IntBinOp::Or => self.asm.or_rr64(dst, src),
            IntBinOp::Xor => self.asm.xor_rr64(dst, src),
            _ => unreachable!("shift handled separately"),
        }
    }

    pub(super) fn emit_alu_ri64(&mut self, op: IntBinOp, dst: Reg, imm: i32) {
        match op {
            IntBinOp::Add => {
                if imm != 0 {
                    self.asm.add_ri64(dst, imm);
                }
            }
            IntBinOp::Sub => {
                if imm != 0 {
                    self.asm.sub_ri64(dst, imm);
                }
            }
            IntBinOp::Mul => {
                if imm == 0 {
                    self.asm.xor_rr32(dst, dst);
                } else if imm == 1 {
                    // identity
                } else if imm > 0 && (imm as u32).is_power_of_two() {
                    self.asm.shl_ri64(dst, (imm as u32).trailing_zeros() as u8);
                } else {
                    self.asm.imul_ri64(dst, dst, imm);
                }
            }
            IntBinOp::And => self.asm.and_ri64(dst, imm),
            IntBinOp::Or => {
                if imm != 0 {
                    self.asm.or_ri64(dst, imm);
                }
            }
            IntBinOp::Xor => {
                if imm != 0 {
                    self.asm.xor_ri64(dst, imm);
                }
            }
            IntBinOp::Shl => {
                let s = (imm as u8) & 63;
                if s != 0 {
                    self.asm.shl_ri64(dst, s);
                }
            }
            IntBinOp::ShrS => {
                let s = (imm as u8) & 63;
                if s != 0 {
                    self.asm.sar_ri64(dst, s);
                }
            }
            IntBinOp::ShrU => {
                let s = (imm as u8) & 63;
                if s != 0 {
                    self.asm.shr_ri64(dst, s);
                }
            }
            IntBinOp::Rotl => {
                let s = (imm as u8) & 63;
                if s != 0 {
                    self.asm.rol_ri64(dst, s);
                }
            }
            IntBinOp::Rotr => {
                let s = (imm as u8) & 63;
                if s != 0 {
                    self.asm.ror_ri64(dst, s);
                }
            }
        }
    }

    pub(super) fn emit_shift_cl64(&mut self, op: IntBinOp, dst: Reg) {
        match op {
            IntBinOp::Shl => self.asm.shl_cl64(dst),
            IntBinOp::ShrS => self.asm.sar_cl64(dst),
            IntBinOp::ShrU => self.asm.shr_cl64(dst),
            IntBinOp::Rotl => self.asm.rol_cl64(dst),
            IntBinOp::Rotr => self.asm.ror_cl64(dst),
            _ => unreachable!("non-shift op"),
        }
    }

    pub(super) fn emit_int_bin32(&mut self, op: IntBinOp, next: Option<&Instr>) -> bool {
        let (mut rhs, mut ri) = self.pop_vslot();
        let (mut lhs, mut li) = self.pop_vslot();

        // Constant fold pure immediate expressions.
        if let (VSlot::Imm32(a), VSlot::Imm32(b)) = (lhs, rhs) {
            self.push_vslot(VSlot::Imm32(op.fold32(a, b)));
            return false;
        }

        // In-place update of pinned local: `local.get x; <rhs>; op; local.set/tee x` -> 1 insn!
        if let Some(&Instr::LocalSet(dst_idx) | &Instr::LocalTee(dst_idx)) = next
            && lhs == VSlot::Local(dst_idx)
            && let Some(preg) = self.pinned_reg(dst_idx)
            && !self.vstack.contains(&VSlot::Local(dst_idx))
        {
            let is_tee = matches!(next, Some(Instr::LocalTee(_)));
            if op.is_shift() {
                if let VSlot::Imm32(imm) = rhs {
                    self.emit_alu_ri32(op, preg, imm);
                } else {
                    if rhs != VSlot::Reg(Reg::Rcx) {
                        self.evict_reg(Reg::Rcx);
                    }
                    self.load_vslot_into(Reg::Rcx, rhs, ri, false);
                    self.free_vslot(rhs);
                    self.emit_shift_cl32(op, preg);
                }
            } else if let VSlot::Imm32(imm) = rhs {
                self.emit_alu_ri32(op, preg, imm);
            } else if let VSlot::Local(rl) = rhs
                && let Some(rpreg) = self.pinned_reg(rl)
            {
                self.emit_alu_rr32(op, preg, rpreg);
            } else {
                let rr = self.materialize_to_reg(rhs, ri, false);
                self.emit_alu_rr32(op, preg, rr);
                self.free_reg(rr);
            }
            if is_tee {
                self.push_vslot(VSlot::Local(dst_idx));
            }
            return true;
        }

        // Canonicalize commutative ops: prefer immediate on RHS, else reuse a Reg on LHS.
        if op.is_commutative()
            && (matches!(lhs, VSlot::Imm32(_))
                || (!matches!(lhs, VSlot::Reg(_)) && matches!(rhs, VSlot::Reg(_))))
        {
            std::mem::swap(&mut lhs, &mut rhs);
            std::mem::swap(&mut li, &mut ri);
        }

        if op.is_shift() {
            if let VSlot::Imm32(imm) = rhs {
                let dst = self.materialize_to_reg(lhs, li, false);
                self.emit_alu_ri32(op, dst, imm);
                self.push_reg(dst);
            } else {
                let dst = self.materialize_to_reg_avoiding(lhs, li, false, reg_bit(Reg::Rcx));
                if rhs != VSlot::Reg(Reg::Rcx) {
                    self.evict_reg(Reg::Rcx);
                }
                self.load_vslot_into(Reg::Rcx, rhs, ri, false);
                self.free_vslot(rhs);
                self.emit_shift_cl32(op, dst);
                self.push_reg(dst);
            }
            return false;
        }

        let dst = self.materialize_to_reg(lhs, li, false);
        match rhs {
            VSlot::Imm32(imm) => self.emit_alu_ri32(op, dst, imm),
            VSlot::Local(rl) if self.pinned_reg(rl).is_some() => {
                self.emit_alu_rr32(op, dst, self.pinned_reg(rl).unwrap());
            }
            _ => {
                let rr = self.materialize_to_reg(rhs, ri, false);
                self.emit_alu_rr32(op, dst, rr);
                self.free_reg(rr);
            }
        }
        self.push_reg(dst);
        false
    }

    pub(super) fn emit_int_bin64(&mut self, op: IntBinOp, next: Option<&Instr>) -> bool {
        let (mut rhs, mut ri) = self.pop_vslot();
        let (mut lhs, mut li) = self.pop_vslot();

        if let (VSlot::Imm64(a), VSlot::Imm64(b)) = (lhs, rhs) {
            self.push_vslot(VSlot::Imm64(op.fold64(a, b)));
            return false;
        }

        // In-place update of pinned local: `local.get x; <rhs>; op; local.set/tee x` -> 1 insn!
        if let Some(&Instr::LocalSet(dst_idx) | &Instr::LocalTee(dst_idx)) = next
            && lhs == VSlot::Local(dst_idx)
            && let Some(preg) = self.pinned_reg(dst_idx)
            && !self.vstack.contains(&VSlot::Local(dst_idx))
        {
            let is_tee = matches!(next, Some(Instr::LocalTee(_)));
            if op.is_shift() {
                if let VSlot::Imm64(imm) = rhs {
                    self.emit_alu_ri64(op, preg, imm as i32);
                } else {
                    if rhs != VSlot::Reg(Reg::Rcx) {
                        self.evict_reg(Reg::Rcx);
                    }
                    self.load_vslot_into(Reg::Rcx, rhs, ri, false);
                    self.free_vslot(rhs);
                    self.emit_shift_cl64(op, preg);
                }
            } else if let VSlot::Imm64(imm) = rhs
                && op == IntBinOp::Mul
                && (imm as u64).is_power_of_two()
            {
                let s = (imm as u64).trailing_zeros() as u8;
                if s != 0 {
                    self.asm.shl_ri64(preg, s);
                }
            } else if let VSlot::Imm64(imm) = rhs
                && i32::try_from(imm).is_ok()
            {
                self.emit_alu_ri64(op, preg, imm as i32);
            } else if let VSlot::Local(rl) = rhs
                && let Some(rpreg) = self.pinned_reg(rl)
            {
                self.emit_alu_rr64(op, preg, rpreg);
            } else {
                let rr = self.materialize_to_reg(rhs, ri, true);
                self.emit_alu_rr64(op, preg, rr);
                self.free_reg(rr);
            }
            if is_tee {
                self.push_vslot(VSlot::Local(dst_idx));
            }
            return true;
        }

        if op.is_commutative()
            && (matches!(lhs, VSlot::Imm64(_))
                || (!matches!(lhs, VSlot::Reg(_)) && matches!(rhs, VSlot::Reg(_))))
        {
            std::mem::swap(&mut lhs, &mut rhs);
            std::mem::swap(&mut li, &mut ri);
        }

        if op.is_shift() {
            if let VSlot::Imm64(imm) = rhs {
                let dst = self.materialize_to_reg(lhs, li, true);
                self.emit_alu_ri64(op, dst, imm as i32);
                self.push_reg(dst);
            } else {
                let dst = self.materialize_to_reg_avoiding(lhs, li, true, reg_bit(Reg::Rcx));
                if rhs != VSlot::Reg(Reg::Rcx) {
                    self.evict_reg(Reg::Rcx);
                }
                self.load_vslot_into(Reg::Rcx, rhs, ri, false);
                self.free_vslot(rhs);
                self.emit_shift_cl64(op, dst);
                self.push_reg(dst);
            }
            return false;
        }

        let dst = self.materialize_to_reg(lhs, li, true);
        match rhs {
            VSlot::Imm64(imm) if op == IntBinOp::Mul && (imm as u64).is_power_of_two() => {
                let s = (imm as u64).trailing_zeros() as u8;
                if s != 0 {
                    self.asm.shl_ri64(dst, s);
                }
            }
            VSlot::Imm64(imm) if i32::try_from(imm).is_ok() => {
                self.emit_alu_ri64(op, dst, imm as i32);
            }
            VSlot::Local(rl) if self.pinned_reg(rl).is_some() => {
                self.emit_alu_rr64(op, dst, self.pinned_reg(rl).unwrap());
            }
            _ => {
                let rr = self.materialize_to_reg(rhs, ri, true);
                self.emit_alu_rr64(op, dst, rr);
                self.free_reg(rr);
            }
        }
        self.push_reg(dst);
        false
    }

    pub(super) fn emit_div_rem_32(&mut self, signed: bool, is_rem: bool) {
        self.flush_all();
        self.pop_slot32(Reg::Rcx); // rhs
        self.pop_slot32(Reg::Rax); // lhs

        let ok_zero = self.asm.label();
        self.asm.test_rr32(Reg::Rcx, Reg::Rcx);
        self.asm.jcc(Cc::Ne, ok_zero);
        self.emit_trap(TrapCode::IntegerDivideByZero);
        self.asm.bind(ok_zero);

        if signed {
            let do_div = self.asm.label();
            let done = self.asm.label();
            self.asm.cmp_ri32(Reg::Rcx, -1);
            self.asm.jcc(Cc::Ne, do_div);
            self.asm.cmp_ri32(Reg::Rax, i32::MIN);
            self.asm.jcc(Cc::Ne, do_div);
            if is_rem {
                self.asm.xor_rr32(Reg::Rax, Reg::Rax);
                self.asm.jmp(done);
            } else {
                self.emit_trap(TrapCode::IntegerOverflow);
            }
            self.asm.bind(do_div);
            self.asm.cdq();
            self.asm.idiv_r32(Reg::Rcx);
            if is_rem {
                self.asm.mov_rr32(Reg::Rax, Reg::Rdx);
            }
            self.asm.bind(done);
        } else {
            self.asm.xor_rr32(Reg::Rdx, Reg::Rdx);
            self.asm.div_r32(Reg::Rcx);
            if is_rem {
                self.asm.mov_rr32(Reg::Rax, Reg::Rdx);
            }
        }
        self.push_rax_result();
    }

    pub(super) fn emit_div_rem_64(&mut self, signed: bool, is_rem: bool) {
        self.flush_all();
        self.pop_slot64(Reg::Rcx); // rhs
        self.pop_slot64(Reg::Rax); // lhs

        let ok_zero = self.asm.label();
        self.asm.test_rr64(Reg::Rcx, Reg::Rcx);
        self.asm.jcc(Cc::Ne, ok_zero);
        self.emit_trap(TrapCode::IntegerDivideByZero);
        self.asm.bind(ok_zero);

        if signed {
            let do_div = self.asm.label();
            let done = self.asm.label();
            self.asm.cmp_ri64(Reg::Rcx, -1);
            self.asm.jcc(Cc::Ne, do_div);
            self.asm.mov_ri64(Reg::Rdx, i64::MIN as u64);
            self.asm.cmp_rr64(Reg::Rax, Reg::Rdx);
            self.asm.jcc(Cc::Ne, do_div);
            if is_rem {
                self.asm.xor_rr32(Reg::Rax, Reg::Rax);
                self.asm.jmp(done);
            } else {
                self.emit_trap(TrapCode::IntegerOverflow);
            }
            self.asm.bind(do_div);
            self.asm.cqo();
            self.asm.idiv_r64(Reg::Rcx);
            if is_rem {
                self.asm.mov_rr64(Reg::Rax, Reg::Rdx);
            }
            self.asm.bind(done);
        } else {
            self.asm.xor_rr32(Reg::Rdx, Reg::Rdx);
            self.asm.div_r64(Reg::Rcx);
            if is_rem {
                self.asm.mov_rr64(Reg::Rax, Reg::Rdx);
            }
        }
        self.push_rax_result();
    }

    pub(super) fn emit_f32_unop(&mut self, op: impl FnOnce(&mut Asm)) {
        let (v, i) = self.pop_vslot();
        let r = self.materialize_to_reg(v, i, false);
        self.asm.movd_xr(Xmm::Xmm0, r);
        op(self.asm);
        self.asm.movd_rx(r, Xmm::Xmm0);
        self.push_reg(r);
    }

    pub(super) fn emit_f32_binop(&mut self, op: impl FnOnce(&mut Asm)) {
        let (rhs, ri) = self.pop_vslot();
        let (lhs, li) = self.pop_vslot();
        let rl = self.materialize_to_reg(lhs, li, false);
        let rr = self.materialize_to_reg(rhs, ri, false);
        self.asm.movd_xr(Xmm::Xmm0, rl);
        self.asm.movd_xr(Xmm::Xmm1, rr);
        self.free_reg(rr);
        op(self.asm);
        self.asm.movd_rx(rl, Xmm::Xmm0);
        self.push_reg(rl);
    }

    pub(super) fn emit_f64_unop(&mut self, op: impl FnOnce(&mut Asm)) {
        let (v, i) = self.pop_vslot();
        let r = self.materialize_to_reg(v, i, true);
        self.asm.movq_xr(Xmm::Xmm0, r);
        op(self.asm);
        self.asm.movq_rx(r, Xmm::Xmm0);
        self.push_reg(r);
    }

    pub(super) fn emit_f64_binop(&mut self, op: impl FnOnce(&mut Asm)) {
        let (rhs, ri) = self.pop_vslot();
        let (lhs, li) = self.pop_vslot();
        let rl = self.materialize_to_reg(lhs, li, true);
        let rr = self.materialize_to_reg(rhs, ri, true);
        self.asm.movq_xr(Xmm::Xmm0, rl);
        self.asm.movq_xr(Xmm::Xmm1, rr);
        self.free_reg(rr);
        op(self.asm);
        self.asm.movq_rx(rl, Xmm::Xmm0);
        self.push_reg(rl);
    }

    pub(super) fn emit_helper_un32(&mut self, helper_offset: usize) {
        self.flush_all();
        self.pop_slot32(Reg::Rdi);
        emit_call_helper(self.asm, helper_offset);
        self.push_rax_result();
    }

    pub(super) fn emit_helper_un64(&mut self, helper_offset: usize) {
        self.flush_all();
        self.pop_slot64(Reg::Rdi);
        emit_call_helper(self.asm, helper_offset);
        self.push_rax_result();
    }

    pub(super) fn emit_helper_bin32(&mut self, helper_offset: usize) {
        self.flush_all();
        self.pop_slot32(Reg::Rsi);
        self.pop_slot32(Reg::Rdi);
        emit_call_helper(self.asm, helper_offset);
        self.push_rax_result();
    }

    pub(super) fn emit_helper_bin64(&mut self, helper_offset: usize) {
        self.flush_all();
        self.pop_slot64(Reg::Rsi);
        self.pop_slot64(Reg::Rdi);
        emit_call_helper(self.asm, helper_offset);
        self.push_rax_result();
    }

    pub(super) fn emit_helper_ctx_u32(&mut self, helper_offset: usize) {
        self.flush_all();
        self.emit_sync_fuel_to_ctx();
        self.pop_slot32(Reg::Rsi);
        self.asm.mov_rr64(Reg::Rdi, VMCTX);
        emit_call_helper(self.asm, helper_offset);
        self.push_rax_result();
    }

    pub(super) fn emit_helper_ctx_u64(&mut self, helper_offset: usize) {
        self.flush_all();
        self.emit_sync_fuel_to_ctx();
        self.pop_slot64(Reg::Rsi);
        self.asm.mov_rr64(Reg::Rdi, VMCTX);
        emit_call_helper(self.asm, helper_offset);
        self.push_rax_result();
    }
}
