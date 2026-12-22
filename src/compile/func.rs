use super::{
    ALLOC_REGS, ARG_REGS, CatchKind, CompileError, CtrlEntry, CtrlKind, FRAME_OFF_MEM0,
    FRAME_OFF_R14, FRAME_OFF_R15, FRAME_OFF_VMCTX, FUEL, FuncCompiler, IntBinOp, MEM0, MemLoadKind,
    OsrLoopSite, PendingCatchClause, PendingStackMap, PendingTryTable, TryTableState, VMCTX, VSlot,
    check_compile_budget, emit_call_helper, reg_bit,
};
use crate::binary::{BlockType, CatchClause, Instr, MemArg, RefType, StorageType, ValType};
use crate::gc::storage_may_hold_gc_ref;
use crate::runtime::{MemoryView, NULL_REF, RuntimeHelpers, StoreRuntime, VmCtx};
use crate::trap::TrapCode;
use crate::types::CanonStorageType;
use crate::x64::{Cc, Label, Reg, RoundMode, Xmm};
use std::collections::HashMap;
use std::mem::offset_of;

impl<'a> FuncCompiler<'a> {
    #[inline]
    pub(super) fn mem_is_64(&self, mem_idx: u32) -> bool {
        self.validated.memories()[mem_idx as usize].limits.is_64
    }

    #[inline]
    pub(super) fn table_is_64(&self, table_idx: u32) -> bool {
        self.validated.tables()[table_idx as usize].limits.is_64
    }

    #[inline]
    pub(super) fn pop_slot_addr(&mut self, is_64: bool, reg: Reg) {
        if is_64 {
            self.pop_slot64(reg);
        } else {
            self.pop_slot32(reg);
        }
    }

    #[inline]
    pub(super) fn oob_trap_label(&mut self) -> Label {
        match self.oob_trap_lbl {
            Some(lbl) => lbl,
            None => {
                let lbl = self.asm.label();
                self.oob_trap_lbl = Some(lbl);
                lbl
            }
        }
    }

    /// Reserved header bytes below `rbp`:
    /// - `[rbp - 8]`: `VMCTX`
    /// - `[rbp - 16]`: `MEM0`
    /// - `[rbp - 24]`: caller `r14` (when `save_callee_regs`)
    /// - `[rbp - 32]`: caller `r15` (when `save_callee_regs`)
    #[inline]
    pub(super) fn saved_ctx_bytes(&self) -> usize {
        if self.save_callee_regs { 32 } else { 16 }
    }

    /// Per-function operand/local slot size: 8 bytes for scalar functions (0% overhead),
    /// 16 bytes (16-byte aligned) for functions that use `v128`.
    #[inline]
    pub(super) fn slot_bytes(&self) -> usize {
        if self.layout.uses_v128() { 16 } else { 8 }
    }

    #[inline]
    pub(super) fn local_ty(&self, idx: u32) -> ValType {
        let i = idx as usize;
        if i < self.sig.params.len() {
            self.sig.params[i]
        } else {
            self.declared_locals[i - self.sig.params.len()]
        }
    }

    #[inline]
    pub(super) fn val_is_gc(&self, ty: ValType) -> bool {
        if !self.layout.uses_gc() {
            return false;
        }
        let Some(cvt) = self
            .validated
            .type_registry()
            .resolve_val_type(ty, self.validated.canon_types())
        else {
            return false;
        };
        storage_may_hold_gc_ref(self.validated.type_registry(), CanonStorageType::Val(cvt))
    }

    #[inline]
    pub(super) fn storage_is_gc(&self, storage: StorageType) -> bool {
        match storage {
            StorageType::Val(vt) => self.val_is_gc(vt),
            StorageType::Packed(_) => false,
        }
    }

    #[inline]
    pub(super) fn local_is_gc(&self, idx: u32) -> bool {
        self.val_is_gc(self.local_ty(idx))
    }

    pub(super) fn record_safepoint(&mut self, ret_label: Label, live_stack_len: usize) {
        if !self.layout.uses_gc() {
            return;
        }
        let mut offsets = self.gc_local_offsets.clone();
        for s in 0..live_stack_len {
            if self.vstack.is_gc(s) {
                offsets.push(self.stack_off(s));
            }
        }
        if !offsets.is_empty() {
            self.pending_stack_maps
                .push(PendingStackMap { ret_label, offsets });
        }
    }

    /// Emits a GC-safepointed call to an allocating WasmGC runtime helper
    /// (saving `rbp`, PIC `after_call` PC, and `FUEL` into `StoreRuntime`,
    /// recording the precise stack map at `after_call`, and reloading `FUEL`).
    ///
    /// Preserves SysV argument registers `rdi..r9` across setup and `rax`
    /// across fuel reload.
    pub(super) fn emit_call_gc_alloc_helper(&mut self, helper_off: usize, live_stack_len: usize) {
        let after_call = self.asm.label();
        self.asm
            .load64(Reg::R10, VMCTX, offset_of!(VmCtx, store_rt) as i32);
        self.asm.store64(
            Reg::R10,
            offset_of!(StoreRuntime, fuel_remaining) as i32,
            FUEL,
        );
        self.asm.store64(
            Reg::R10,
            offset_of!(StoreRuntime, gc_safepoint_rbp) as i32,
            Reg::Rbp,
        );
        self.asm.lea_rip(Reg::R11, after_call);
        self.asm.store64(
            Reg::R10,
            offset_of!(StoreRuntime, gc_safepoint_pc) as i32,
            Reg::R11,
        );
        emit_call_helper(self.asm, helper_off);
        self.asm.bind(after_call);
        self.record_safepoint(after_call, live_stack_len);
        self.emit_reload_fuel_from_ctx();
    }

    pub(super) fn set_block_param_gc(&mut self, base_height: usize, bt: BlockType) {
        if !self.layout.uses_gc() {
            return;
        }
        if let BlockType::TypeIdx(ti) = bt {
            let ft = self
                .validated
                .module()
                .func_type(ti)
                .expect("validated block type is func");
            for (k, &ty) in ft.params.iter().enumerate() {
                let is_gc = self.val_is_gc(ty);
                self.vstack.set_gc(base_height + k, is_gc);
            }
        }
    }

    pub(super) fn reset_block_stack(
        &mut self,
        base_height: usize,
        arity: usize,
        kind: CtrlKind,
        bt: BlockType,
        is_else: bool,
    ) {
        if !self.layout.uses_gc() {
            self.vstack
                .reset_block(base_height, arity, std::iter::empty());
            self.reg_in_use = 0;
            return;
        }
        let tys: &[ValType] = if kind == CtrlKind::Func {
            if is_else {
                self.sig.params.as_slice()
            } else {
                self.sig.results.as_slice()
            }
        } else {
            match bt {
                BlockType::Empty => &[],
                BlockType::Val(ref vt) => {
                    if is_else {
                        &[]
                    } else {
                        std::slice::from_ref(vt)
                    }
                }
                BlockType::TypeIdx(ti) => {
                    let ft = self
                        .validated
                        .module()
                        .func_type(ti)
                        .expect("validated block type is func");
                    if is_else {
                        ft.params.as_slice()
                    } else {
                        ft.results.as_slice()
                    }
                }
            }
        };
        let mut flags = Vec::with_capacity(tys.len());
        for &ty in tys {
            flags.push(self.val_is_gc(ty));
        }
        self.vstack
            .reset_block(base_height, arity, flags.into_iter());
        self.reg_in_use = 0;
    }

    #[inline]
    pub(super) fn enter_unreachable(&mut self) {
        self.reg_in_use = 0;
        let frame = self.ctrls.last_mut().expect("active control frame");
        self.vstack.enter_unreachable(frame.base_height);
        frame.unreachable = true;
    }

    #[inline]
    pub(super) fn truncate_stack(&mut self, len: usize) {
        self.vstack.truncate(len);
    }

    #[inline]
    pub(super) fn pinned_reg(&self, idx: u32) -> Option<Reg> {
        if self.pinned_r14 == Some(idx) {
            Some(Reg::R14)
        } else if self.pinned_r15 == Some(idx) {
            Some(Reg::R15)
        } else {
            None
        }
    }

    #[inline]
    pub(super) fn local_off(&self, idx: u32) -> i32 {
        let sb = self.slot_bytes() as i32;
        -(self.saved_ctx_bytes() as i32) - sb * ((idx as i32) + 1)
    }

    #[inline]
    pub(super) fn stack_off(&self, slot: usize) -> i32 {
        let sb = self.slot_bytes() as i32;
        -(self.saved_ctx_bytes() as i32) - sb * ((self.layout.num_locals() + slot) as i32 + 1)
    }

    #[inline]
    pub(super) fn is_unreachable(&self) -> bool {
        self.ctrls.last().is_some_and(|c| c.unreachable)
    }

    /// Restores caller's `r14`/`r15` (when saved in prologue) and tears down `rsp`/`rbp`.
    #[inline]
    pub(super) fn emit_restore_frame(&mut self) {
        if self.save_callee_regs {
            self.asm.load64(Reg::R14, Reg::Rbp, FRAME_OFF_R14);
            self.asm.load64(Reg::R15, Reg::Rbp, FRAME_OFF_R15);
        }
        self.asm.mov_rr64(Reg::Rsp, Reg::Rbp);
        self.asm.pop(Reg::Rbp);
    }

    /// O(N) pre-scan: detects `try_table` and ranks scalar locals by loop-weighted
    /// access frequency to pick up to two hot locals to pin in callee-saved `r14`/`r15`.
    pub(super) fn analyze_locals(&self, body: &[Instr]) -> (bool, Option<u32>, Option<u32>) {
        let num_locals = self.layout.num_locals();
        let mut weights = vec![0u32; num_locals];
        let mut has_try_table = false;
        let mut loop_depth: u32 = 0;
        let mut block_is_loop: Vec<bool> = Vec::new();

        for instr in body {
            match *instr {
                Instr::Loop(_) => {
                    loop_depth += 1;
                    block_is_loop.push(true);
                }
                Instr::Block(_) | Instr::If(_) => {
                    block_is_loop.push(false);
                }
                Instr::TryTable { .. } => {
                    has_try_table = true;
                    block_is_loop.push(false);
                }
                Instr::End => {
                    if block_is_loop.pop() == Some(true) {
                        loop_depth -= 1;
                    }
                }
                Instr::LocalGet(idx) | Instr::LocalSet(idx) | Instr::LocalTee(idx) => {
                    let w = 1u32 << loop_depth.min(4);
                    weights[idx as usize] = weights[idx as usize].saturating_add(w);
                }
                _ => {}
            }
        }

        // Functions containing `try_table` save caller's `r14`/`r15` in their frame
        // so exception unwinding restores ancestors' pinned locals on return, and
        // refrain from pinning their own locals in `r14`/`r15` across catch handlers.
        if has_try_table {
            return (true, None, None);
        }

        let mut best1: Option<(u32, u32)> = None; // (weight, local_idx)
        let mut best2: Option<(u32, u32)> = None;
        for (i, &w) in weights.iter().enumerate() {
            let idx = i as u32;
            if w < 2 || self.local_ty(idx) == ValType::V128 || self.local_is_gc(idx) {
                continue;
            }
            if best1.is_none_or(|(bw, _)| w > bw) {
                best2 = best1;
                best1 = Some((w, idx));
            } else if best2.is_none_or(|(bw, _)| w > bw) {
                best2 = Some((w, idx));
            }
        }
        (false, best1.map(|(_, i)| i), best2.map(|(_, i)| i))
    }

    #[cfg(debug_assertions)]
    pub(super) fn check_reg_invariants(&self) -> bool {
        if self.is_unreachable() {
            return true;
        }
        if !self.vstack.is_synced() {
            return false;
        }
        let mut seen = 0u16;
        for &slot in self.vstack.slots() {
            if let VSlot::Reg(r) = slot {
                let bit = reg_bit(r);
                if (seen & bit) != 0 {
                    return false;
                }
                seen |= bit;
            }
        }
        seen == self.reg_in_use
    }

    #[inline]
    pub(super) fn free_reg(&mut self, r: Reg) {
        self.reg_in_use &= !reg_bit(r);
    }

    #[inline]
    pub(super) fn free_vslot(&mut self, slot: VSlot) {
        if let VSlot::Reg(r) = slot {
            self.free_reg(r);
        }
    }

    #[inline]
    pub(super) fn pop_vslot_gc(&mut self) -> (VSlot, usize, bool) {
        self.vstack.pop()
    }

    #[inline]
    pub(super) fn pop_vslot(&mut self) -> (VSlot, usize) {
        let (slot, idx, _) = self.pop_vslot_gc();
        (slot, idx)
    }

    #[inline]
    pub(super) fn push_reg_gc(&mut self, r: Reg, is_gc: bool) {
        debug_assert!((self.reg_in_use & reg_bit(r)) != 0);
        self.vstack.push(VSlot::Reg(r), is_gc);
    }

    #[inline]
    pub(super) fn push_reg(&mut self, r: Reg) {
        self.push_reg_gc(r, false);
    }

    #[inline]
    pub(super) fn push_vslot_gc(&mut self, slot: VSlot, is_gc: bool) {
        if let VSlot::Reg(r) = slot {
            debug_assert!((self.reg_in_use & reg_bit(r)) != 0);
        }
        self.vstack.push(slot, is_gc);
    }

    #[inline]
    pub(super) fn push_vslot(&mut self, slot: VSlot) {
        self.push_vslot_gc(slot, false);
    }

    pub(super) fn alloc_reg_avoiding(&mut self, avoid_mask: u16) -> Reg {
        for &r in &ALLOC_REGS {
            let bit = reg_bit(r);
            if ((self.reg_in_use | avoid_mask) & bit) == 0 {
                self.reg_in_use |= bit;
                return r;
            }
        }
        // Spill the deepest `VSlot::Reg` not in `avoid_mask` to its canonical stack slot.
        for i in 0..self.vstack.len() {
            if let VSlot::Reg(r) = self.vstack.get(i)
                && (avoid_mask & reg_bit(r)) == 0
            {
                self.asm.store64(Reg::Rbp, self.stack_off(i), r);
                self.vstack.set(i, VSlot::Slot);
                return r;
            }
        }
        unreachable!("no allocatable volatile register outside avoid_mask")
    }

    #[inline]
    pub(super) fn alloc_reg(&mut self) -> Reg {
        self.alloc_reg_avoiding(0)
    }

    pub(super) fn evict_reg(&mut self, reg: Reg) {
        let bit = reg_bit(reg);
        if (self.reg_in_use & bit) == 0 {
            return;
        }
        for i in 0..self.vstack.len() {
            if self.vstack.get(i) == VSlot::Reg(reg) {
                self.asm.store64(Reg::Rbp, self.stack_off(i), reg);
                self.vstack.set(i, VSlot::Slot);
                self.reg_in_use &= !bit;
                return;
            }
        }
        unreachable!("reg_in_use bit set without matching VSlot::Reg")
    }

    /// Loads `slot` (located at `stack_idx` if `VSlot::Slot`) into `dst`.
    /// When `is_64` is false, loads the low 32 bits (zero-extending for mem/imm/local).
    pub(super) fn load_vslot_into(&mut self, dst: Reg, slot: VSlot, stack_idx: usize, is_64: bool) {
        match slot {
            VSlot::Reg(r) => {
                if is_64 {
                    if r != dst {
                        self.asm.mov_rr64(dst, r);
                    }
                } else {
                    // Always emit 32-bit mov (even when `r == dst`) to guarantee
                    // zero-extension into 64-bit `dst` for table/memory/extend consumers.
                    self.asm.mov_rr32(dst, r);
                }
            }
            VSlot::Imm32(v) => {
                if v == 0 {
                    self.asm.xor_rr32(dst, dst);
                } else {
                    self.asm.mov_ri32(dst, v as u32);
                }
            }
            VSlot::Imm64(v) => {
                if !is_64 {
                    let lo = v as u32;
                    if lo == 0 {
                        self.asm.xor_rr32(dst, dst);
                    } else {
                        self.asm.mov_ri32(dst, lo);
                    }
                } else if v == 0 {
                    self.asm.xor_rr32(dst, dst);
                } else if (v as u64) <= u32::MAX as u64 {
                    self.asm.mov_ri32(dst, v as u32);
                } else {
                    self.asm.mov_ri64(dst, v as u64);
                }
            }
            VSlot::Local(idx) => {
                if let Some(preg) = self.pinned_reg(idx) {
                    if is_64 {
                        self.asm.mov_rr64(dst, preg);
                    } else {
                        self.asm.mov_rr32(dst, preg);
                    }
                } else if is_64 {
                    self.asm.load64(dst, Reg::Rbp, self.local_off(idx));
                } else {
                    self.asm.load32(dst, Reg::Rbp, self.local_off(idx));
                }
            }
            VSlot::Slot => {
                if is_64 {
                    self.asm.load64(dst, Reg::Rbp, self.stack_off(stack_idx));
                } else {
                    self.asm.load32(dst, Reg::Rbp, self.stack_off(stack_idx));
                }
            }
        }
    }

    pub(super) fn materialize_to_reg_avoiding(
        &mut self,
        slot: VSlot,
        stack_idx: usize,
        is_64: bool,
        avoid_mask: u16,
    ) -> Reg {
        if let VSlot::Reg(r) = slot
            && (avoid_mask & reg_bit(r)) == 0
        {
            return r;
        }
        let dst = self.alloc_reg_avoiding(avoid_mask);
        self.load_vslot_into(dst, slot, stack_idx, is_64);
        if let VSlot::Reg(r) = slot {
            self.free_reg(r);
        }
        dst
    }

    #[inline]
    pub(super) fn materialize_to_reg(&mut self, slot: VSlot, stack_idx: usize, is_64: bool) -> Reg {
        self.materialize_to_reg_avoiding(slot, stack_idx, is_64, 0)
    }

    /// Materializes any `VSlot::Local(idx)` entries currently sitting on `vstack`
    /// before `local.set` / `local.tee` overwrites local `idx`.
    pub(super) fn spill_local_refs(&mut self, idx: u32) {
        for i in 0..self.vstack.len() {
            if self.vstack.get(i) == VSlot::Local(idx) {
                if let Some(preg) = self.pinned_reg(idx) {
                    // Prefer a free volatile reg if available; otherwise store directly to stack slot.
                    if let Some(&r) = ALLOC_REGS
                        .iter()
                        .find(|&&r| (self.reg_in_use & reg_bit(r)) == 0)
                    {
                        self.reg_in_use |= reg_bit(r);
                        self.asm.mov_rr64(r, preg);
                        self.vstack.set(i, VSlot::Reg(r));
                    } else {
                        self.asm.store64(Reg::Rbp, self.stack_off(i), preg);
                        self.vstack.set(i, VSlot::Slot);
                    }
                } else {
                    let r = self.alloc_reg();
                    self.asm.load64(r, Reg::Rbp, self.local_off(idx));
                    self.vstack.set(i, VSlot::Reg(r));
                }
            }
        }
    }

    /// Materializes `vstack[0..count]` to their canonical `[rbp + stack_off(i)]` slots.
    pub(super) fn flush_prefix(&mut self, count: usize) {
        // Pass 1: flush cached GPRs in `0..count` first to free scratch registers.
        for i in 0..count {
            if let VSlot::Reg(r) = self.vstack.get(i) {
                self.asm.store64(Reg::Rbp, self.stack_off(i), r);
                self.vstack.set(i, VSlot::Slot);
                self.reg_in_use &= !reg_bit(r);
            }
        }
        // Pass 2: flush lazy constants and local references in `0..count`.
        for i in 0..count {
            match self.vstack.get(i) {
                VSlot::Slot => {}
                VSlot::Reg(_) => unreachable!("flushed in pass 1"),
                VSlot::Local(idx) => {
                    if let Some(preg) = self.pinned_reg(idx) {
                        self.asm.store64(Reg::Rbp, self.stack_off(i), preg);
                    } else {
                        let tmp = self.alloc_reg();
                        self.asm.load64(tmp, Reg::Rbp, self.local_off(idx));
                        self.asm.store64(Reg::Rbp, self.stack_off(i), tmp);
                        self.free_reg(tmp);
                    }
                    self.vstack.set(i, VSlot::Slot);
                }
                VSlot::Imm32(v) => {
                    let tmp = self.alloc_reg();
                    if v == 0 {
                        self.asm.xor_rr32(tmp, tmp);
                    } else {
                        self.asm.mov_ri32(tmp, v as u32);
                    }
                    self.asm.store64(Reg::Rbp, self.stack_off(i), tmp);
                    self.free_reg(tmp);
                    self.vstack.set(i, VSlot::Slot);
                }
                VSlot::Imm64(v) => {
                    let tmp = self.alloc_reg();
                    if v == 0 {
                        self.asm.xor_rr32(tmp, tmp);
                    } else if (v as u64) <= u32::MAX as u64 {
                        self.asm.mov_ri32(tmp, v as u32);
                    } else {
                        self.asm.mov_ri64(tmp, v as u64);
                    }
                    self.asm.store64(Reg::Rbp, self.stack_off(i), tmp);
                    self.free_reg(tmp);
                    self.vstack.set(i, VSlot::Slot);
                }
            }
        }
    }

    /// Materializes every entry on `vstack` to its canonical stack frame slot (`reg_in_use = 0`).
    #[inline]
    pub(super) fn flush_all(&mut self) {
        let len = self.vstack.len();
        if len > 0 {
            self.flush_prefix(len);
        }
        debug_assert_eq!(self.reg_in_use, 0);
    }

    #[inline]
    pub(super) fn push_slot_gc(&mut self, reg: Reg, is_gc: bool) {
        let off = self.stack_off(self.vstack.len());
        self.asm.store64(Reg::Rbp, off, reg);
        self.vstack.push(VSlot::Slot, is_gc);
    }

    #[inline]
    pub(super) fn push_slot(&mut self, reg: Reg) {
        self.push_slot_gc(reg, false);
    }

    /// Pushes a scalar return value currently in `rax` into `vstack` without spilling to memory
    /// when `rax` is free (used after calls / helpers / legacy ops that flushed regs).
    #[inline]
    pub(super) fn push_rax_result_gc(&mut self, is_gc: bool) {
        if (self.reg_in_use & reg_bit(Reg::Rax)) == 0 {
            self.reg_in_use |= reg_bit(Reg::Rax);
            self.vstack.push(VSlot::Reg(Reg::Rax), is_gc);
        } else {
            self.push_slot_gc(Reg::Rax, is_gc);
        }
    }

    #[inline]
    pub(super) fn push_rax_result(&mut self) {
        self.push_rax_result_gc(false);
    }

    #[inline]
    pub(super) fn push_slot128(&mut self, xmm: Xmm) {
        let off = self.stack_off(self.vstack.len());
        self.asm.movdqu_mx(Reg::Rbp, off, xmm);
        self.vstack.push(VSlot::Slot, false);
    }

    #[inline]
    pub(super) fn pop_slot128(&mut self, xmm: Xmm) {
        let (slot, idx) = self.pop_vslot();
        debug_assert_eq!(slot, VSlot::Slot);
        let off = self.stack_off(idx);
        self.asm.movdqu_xm(xmm, Reg::Rbp, off);
    }

    /// Loads a 128-bit compile-time constant into `dst` (clobbering `rax`).
    pub(super) fn load_v128_const(&mut self, dst: Xmm, v: u128) {
        if v == 0 {
            self.asm.pxor(dst, dst);
            return;
        }
        if v == u128::MAX {
            self.asm.pcmpeqd(dst, dst);
            return;
        }
        let lo = v as u64;
        let hi = (v >> 64) as u64;
        if lo == 0 {
            self.asm.pxor(dst, dst);
        } else {
            self.asm.mov_ri64(Reg::Rax, lo);
            self.asm.movq_xr(dst, Reg::Rax);
        }
        if hi != 0 {
            if hi == lo {
                self.asm.punpcklqdq(dst, dst);
            } else {
                self.asm.mov_ri64(Reg::Rax, hi);
                self.asm.pinsrq(dst, Reg::Rax, 1);
            }
        }
    }

    #[inline]
    pub(super) fn pop_slot64(&mut self, reg: Reg) {
        let (slot, idx) = self.pop_vslot();
        self.load_vslot_into(reg, slot, idx, true);
        self.free_vslot(slot);
    }

    #[inline]
    pub(super) fn pop_slot32(&mut self, reg: Reg) {
        let (slot, idx) = self.pop_vslot();
        self.load_vslot_into(reg, slot, idx, false);
        self.free_vslot(slot);
    }

    #[inline]
    pub(super) fn emit_sync_fuel_to_ctx(&mut self) {
        self.asm
            .load64(Reg::R10, VMCTX, offset_of!(VmCtx, store_rt) as i32);
        self.asm.store64(
            Reg::R10,
            offset_of!(StoreRuntime, fuel_remaining) as i32,
            FUEL,
        );
    }

    #[inline]
    pub(super) fn emit_reload_fuel_from_ctx(&mut self) {
        self.asm
            .load64(Reg::R10, VMCTX, offset_of!(VmCtx, store_rt) as i32);
        self.asm.load64(
            FUEL,
            Reg::R10,
            offset_of!(StoreRuntime, fuel_remaining) as i32,
        );
    }

    pub(super) fn emit_trap(&mut self, code: TrapCode) {
        self.asm.mov_ri32(Reg::Rsi, code as u32);
        self.asm.jmp(self.trap_tramp_lbl);
    }

    pub(super) fn emit_fuel_check(&mut self) {
        // Exact slice-invariant metering: 1 fuel unit pays for 1 check.
        // `r13` is always in `0..=i64::MAX`, so `sub r13, 1` stays >= 0 iff
        // at least 1 unit was available in the current slice.
        // Hot path falls straight through (10 bytes); cold refill lives after `ret`.
        let stub = self.asm.label();
        let resume = self.asm.label();
        self.asm.sub_ri64(FUEL, 1);
        self.asm.jcc(Cc::L, stub);
        self.asm.bind(resume);
        self.cold_fuel_stubs.push((stub, resume));
    }

    pub(super) fn resolve_block_arity(&self, bt: BlockType) -> (usize, usize) {
        match bt {
            BlockType::Empty => (0, 0),
            BlockType::Val(_) => (0, 1),
            BlockType::TypeIdx(idx) => {
                let ft = self
                    .validated
                    .module()
                    .func_type(idx)
                    .expect("validated block type is func");
                (ft.params.len(), ft.results.len())
            }
        }
    }

    /// Moves `arity` top values down to `dst_base` (safe in ascending order since `dst_base <= src_base`).
    pub(super) fn copy_stack_values(&mut self, src_base: usize, dst_base: usize, arity: usize) {
        if src_base == dst_base || arity == 0 {
            return;
        }
        debug_assert!(dst_base < src_base);
        let wide = self.layout.uses_v128();
        for k in 0..arity {
            let src_off = self.stack_off(src_base + k);
            let dst_off = self.stack_off(dst_base + k);
            if wide {
                self.asm.movdqu_xm(Xmm::Xmm0, Reg::Rbp, src_off);
                self.asm.movdqu_mx(Reg::Rbp, dst_off, Xmm::Xmm0);
            } else {
                self.asm.load64(Reg::Rax, Reg::Rbp, src_off);
                self.asm.store64(Reg::Rbp, dst_off, Reg::Rax);
            }
        }
    }

    pub(super) fn emit_branch(&mut self, depth: u32) {
        let idx = self.ctrls.len() - 1 - (depth as usize);
        self.ctrls[idx].branched_to = true;
        let (target_label, arity) = self.ctrls[idx].branch_target();
        let dst_base = self.ctrls[idx].base_height;
        if arity > 0 {
            let src_base = self.vstack.len() - arity;
            // Values below `dst_base` were already flushed when the target block opened.
            // Store the `arity` carried values directly into `[rbp + stack_off(dst_base + k)]`.
            if src_base == dst_base {
                // Only flush the top `arity` entries in place.
                self.flush_all();
            } else {
                // Flush `src_base..` if any `v128` or if `dst_base..` overlaps; otherwise store directly.
                if self.layout.uses_v128() {
                    self.flush_all();
                    self.copy_stack_values(src_base, dst_base, arity);
                } else {
                    // Copy in ascending order (safe since `dst_base < src_base`):
                    // store non-Slot directly and copy Slot via a free scratch reg.
                    for k in 0..arity {
                        let slot = self.vstack.get(src_base + k);
                        let dst_off = self.stack_off(dst_base + k);
                        match slot {
                            VSlot::Reg(r) => {
                                self.asm.store64(Reg::Rbp, dst_off, r);
                                // Release `r` immediately so a later `alloc_reg()` cannot spill
                                // this already-copied entry onto overlapping `stack_off(src_base + k)`.
                                self.vstack.set(src_base + k, VSlot::Slot);
                                self.free_reg(r);
                            }
                            VSlot::Local(l) => {
                                if let Some(preg) = self.pinned_reg(l) {
                                    self.asm.store64(Reg::Rbp, dst_off, preg);
                                } else {
                                    let tmp = self.alloc_reg();
                                    self.asm.load64(tmp, Reg::Rbp, self.local_off(l));
                                    self.asm.store64(Reg::Rbp, dst_off, tmp);
                                    self.free_reg(tmp);
                                }
                            }
                            VSlot::Imm32(v) => {
                                let tmp = self.alloc_reg();
                                if v == 0 {
                                    self.asm.xor_rr32(tmp, tmp);
                                } else {
                                    self.asm.mov_ri32(tmp, v as u32);
                                }
                                self.asm.store64(Reg::Rbp, dst_off, tmp);
                                self.free_reg(tmp);
                            }
                            VSlot::Imm64(v) => {
                                let tmp = self.alloc_reg();
                                if v == 0 {
                                    self.asm.xor_rr32(tmp, tmp);
                                } else if (v as u64) <= u32::MAX as u64 {
                                    self.asm.mov_ri32(tmp, v as u32);
                                } else {
                                    self.asm.mov_ri64(tmp, v as u64);
                                }
                                self.asm.store64(Reg::Rbp, dst_off, tmp);
                                self.free_reg(tmp);
                            }
                            VSlot::Slot => {
                                let tmp = self.alloc_reg();
                                self.asm.load64(tmp, Reg::Rbp, self.stack_off(src_base + k));
                                self.asm.store64(Reg::Rbp, dst_off, tmp);
                                self.free_reg(tmp);
                            }
                        }
                    }
                }
            }
        }
        self.asm.jmp(target_label);
    }

    pub(super) fn compile_function(
        &mut self,
        entry: Label,
        body: &[Instr],
    ) -> Result<(), CompileError> {
        self.asm.bind(entry);

        // Pre-scan body to pick up to two loop-weighted scalar locals to pin in `r14`/`r15`.
        let (has_try_table, p14, p15) = self.analyze_locals(body);
        self.pinned_r14 = p14;
        self.pinned_r15 = p15;
        self.save_callee_regs = has_try_table || p14.is_some() || p15.is_some();

        // Precompute GC-traceable local frame offsets once per function so
        // `record_safepoint` stays O(live_stack) instead of O(num_locals).
        if self.layout.uses_gc() {
            self.gc_local_offsets.clear();
            for idx in 0..self.layout.num_locals() {
                if self.local_is_gc(idx as u32) {
                    self.gc_local_offsets.push(self.local_off(idx as u32));
                }
            }
        }

        // Fixed 16-byte-aligned stack frame with explicit stack-limit check.
        // Comparing `rsp` against `vmctx.stack_limit + frame_bytes` before
        // adjusting `rsp` prevents both skipping over the `PROT_NONE` guard slab
        // on large frames and overflowing into the guard inside Rust host calls.
        self.asm.push(Reg::Rbp);
        self.asm.mov_rr64(Reg::Rbp, Reg::Rsp);
        let sb = self.slot_bytes();
        let data_slots = self.layout.num_locals() + self.layout.max_stack();
        let frame_bytes = data_slots
            .checked_mul(sb)
            .and_then(|b| b.checked_add(self.saved_ctx_bytes()))
            .and_then(|b| b.checked_add(15))
            .map(|b| b & !15)
            .ok_or(CompileError::LimitExceeded("stack frame size"))?;
        if frame_bytes > 64 * 1024 * 1024 {
            return Err(CompileError::LimitExceeded("stack frame size"));
        }
        self.frame_bytes = frame_bytes as u32;

        let stack_overflow_lbl = self.asm.label();
        self.asm
            .load64(Reg::R10, VMCTX, offset_of!(VmCtx, store_rt) as i32);
        self.asm.load64(
            Reg::R10,
            Reg::R10,
            offset_of!(StoreRuntime, stack_limit) as i32,
        );
        if frame_bytes > 0 {
            self.asm.add_ri64(Reg::R10, frame_bytes as i32);
        }
        self.asm.cmp_rr64(Reg::Rsp, Reg::R10);
        self.asm.jcc(Cc::B, stack_overflow_lbl);
        if frame_bytes > 0 {
            self.asm.sub_ri64(Reg::Rsp, frame_bytes as i32);
        }
        // Save this function's own `VMCTX` and `MEM0` in fixed frame slots so
        // any callee that tail-calls across instances restores our context on return.
        self.asm.store64(Reg::Rbp, FRAME_OFF_VMCTX, VMCTX);
        self.asm.store64(Reg::Rbp, FRAME_OFF_MEM0, MEM0);
        if self.save_callee_regs {
            self.asm.store64(Reg::Rbp, FRAME_OFF_R14, Reg::R14);
            self.asm.store64(Reg::Rbp, FRAME_OFF_R15, Reg::R15);
        }

        // Save incoming parameters into pinned registers or local frame slots.
        let needs_call_args =
            self.layout.num_params() > ARG_REGS.len() || self.sig.params.contains(&ValType::V128);
        for (i, (&ty, &reg)) in self.sig.params.iter().zip(ARG_REGS.iter()).enumerate() {
            if ty != ValType::V128 {
                if let Some(preg) = self.pinned_reg(i as u32) {
                    self.asm.mov_rr64(preg, reg);
                } else {
                    self.asm.store64(Reg::Rbp, self.local_off(i as u32), reg);
                }
            }
        }
        if needs_call_args {
            self.asm
                .load64(Reg::R10, VMCTX, offset_of!(VmCtx, store_rt) as i32);
            self.asm.load64(
                Reg::R10,
                Reg::R10,
                offset_of!(StoreRuntime, call_args) as i32,
            );
            for (i, &ty) in self.sig.params.iter().enumerate() {
                if ty == ValType::V128 {
                    self.asm.movdqu_xm(Xmm::Xmm0, Reg::R10, (i as i32) * 16);
                    self.asm
                        .movdqu_mx(Reg::Rbp, self.local_off(i as u32), Xmm::Xmm0);
                } else if i >= ARG_REGS.len() {
                    if let Some(preg) = self.pinned_reg(i as u32) {
                        self.asm.load64(preg, Reg::R10, (i as i32) * 16);
                    } else {
                        self.asm.load64(Reg::Rax, Reg::R10, (i as i32) * 16);
                        self.asm
                            .store64(Reg::Rbp, self.local_off(i as u32), Reg::Rax);
                    }
                }
            }
        }

        // Initialize declared locals: 0 for numeric/v128, NULL_REF for reference types.
        // Emit a compact loop for runs of >= 4 identical initializers so large
        // local declarations cannot amplify emitted machine code size.
        if !self.declared_locals.is_empty() {
            let stride = self.slot_bytes() as i32;
            let mut k = 0usize;
            while k < self.declared_locals.len() {
                let is_ref = self.declared_locals[k].as_ref_type().is_some();
                let start = k;
                while k < self.declared_locals.len()
                    && (self.declared_locals[k].as_ref_type().is_some() == is_ref)
                {
                    k += 1;
                }
                let run_len = k - start;
                if is_ref {
                    self.asm.mov_ri64(Reg::Rax, NULL_REF);
                } else if stride == 16 {
                    self.asm.pxor(Xmm::Xmm0, Xmm::Xmm0);
                } else {
                    self.asm.xor_rr32(Reg::Rax, Reg::Rax);
                }
                if run_len >= 4 {
                    let last_idx = (self.layout.num_params() + k - 1) as u32;
                    let low_bytes = -self.local_off(last_idx);
                    self.asm.mov_rr64(Reg::R10, Reg::Rbp);
                    self.asm.sub_ri64(Reg::R10, low_bytes);
                    self.asm.mov_ri32(Reg::R11, run_len as u32);
                    let loop_lbl = self.asm.label();
                    self.asm.bind(loop_lbl);
                    if !is_ref && stride == 16 {
                        self.asm.movdqu_mx(Reg::R10, 0, Xmm::Xmm0);
                    } else {
                        self.asm.store64(Reg::R10, 0, Reg::Rax);
                    }
                    self.asm.add_ri64(Reg::R10, stride);
                    self.asm.sub_ri64(Reg::R11, 1);
                    self.asm.jcc(Cc::Ne, loop_lbl);
                } else {
                    for idx in start..k {
                        let local_idx = (self.layout.num_params() + idx) as u32;
                        if self.pinned_reg(local_idx).is_some() {
                            continue;
                        }
                        let off = self.local_off(local_idx);
                        if !is_ref && stride == 16 {
                            self.asm.movdqu_mx(Reg::Rbp, off, Xmm::Xmm0);
                        } else {
                            self.asm.store64(Reg::Rbp, off, Reg::Rax);
                        }
                    }
                }
            }
            for &(pinned, preg) in &[(self.pinned_r14, Reg::R14), (self.pinned_r15, Reg::R15)] {
                if let Some(local_idx) = pinned
                    && (local_idx as usize) >= self.layout.num_params()
                {
                    if self.local_ty(local_idx).as_ref_type().is_some() {
                        self.asm.mov_ri64(preg, NULL_REF);
                    } else {
                        self.asm.xor_rr32(preg, preg);
                    }
                }
            }
        }
        check_compile_budget(self.asm, self.config)?;

        // Preemption / budget check on function entry.
        self.emit_fuel_check();

        let fn_end = self.asm.label();
        self.ctrls.push(CtrlEntry {
            kind: CtrlKind::Func,
            block_type: BlockType::Empty,
            param_arity: self.sig.params.len(),
            result_arity: self.sig.results.len(),
            base_height: 0,
            entry_label: entry,
            end_label: fn_end,
            else_label: None,
            try_state: None,
            unreachable: false,
            branched_to: false,
        });

        let mut pc = 0usize;
        while pc < body.len() {
            self.cur_pc = pc as u32;
            let next = body.get(pc + 1);
            let consumed_next = self.emit_instr(&body[pc], next)?;
            #[cfg(debug_assertions)]
            debug_assert!(
                self.check_reg_invariants(),
                "register cache invariant violated after {:?} (vstack={:?}, reg_in_use={:#x})",
                body[pc],
                self.vstack.slots(),
                self.reg_in_use
            );
            check_compile_budget(self.asm, self.config)?;
            pc += if consumed_next { 2 } else { 1 };
        }

        // Function epilogue: return primary scalar result in `rax`, `v128` and
        // extra results in `store_rt.call_rets[k * 16]`.
        let num_results = self.sig.results.len();
        let needs_call_rets = num_results > 1 || self.sig.results.first() == Some(&ValType::V128);
        if needs_call_rets {
            self.asm
                .load64(Reg::R10, VMCTX, offset_of!(VmCtx, store_rt) as i32);
            self.asm.load64(
                Reg::R10,
                Reg::R10,
                offset_of!(StoreRuntime, call_rets) as i32,
            );
            for (k, &ty) in self.sig.results.iter().enumerate() {
                if ty == ValType::V128 {
                    self.asm.movdqu_xm(Xmm::Xmm0, Reg::Rbp, self.stack_off(k));
                    self.asm.movdqu_mx(Reg::R10, (k as i32) * 16, Xmm::Xmm0);
                    if k == 0 {
                        // Keep low 64 bits in `rax` so `enter_jit`'s `store64 [call_rets], rax` is lossless.
                        self.asm.movq_rx(Reg::Rax, Xmm::Xmm0);
                    }
                } else if k == 0 {
                    self.asm.load64(Reg::Rax, Reg::Rbp, self.stack_off(0));
                } else {
                    self.asm.load64(Reg::Rcx, Reg::Rbp, self.stack_off(k));
                    self.asm.store64(Reg::R10, (k as i32) * 16, Reg::Rcx);
                }
            }
        } else if num_results == 1 {
            if let Some(&res_slot) = self.vstack.first() {
                self.load_vslot_into(Reg::Rax, res_slot, 0, true);
            } else {
                self.asm.load64(Reg::Rax, Reg::Rbp, self.stack_off(0));
            }
        }
        self.emit_restore_frame();
        self.asm.ret();

        // Cold out-of-line fuel-refill stubs (never touched on the hot fall-through path).
        let fuel_tramp = self.fuel_tramp_lbl;
        for (stub, resume) in std::mem::take(&mut self.cold_fuel_stubs) {
            self.asm.bind(stub);
            self.asm.call_label(fuel_tramp);
            self.asm.jmp(resume);
        }
        // Cold out-of-line OSR-capable loop fuel stubs (all volatile regs are dead
        // at `loop_head` after `flush_all`). On `rdx != 0`, `rt_loop_fuel_check`
        // returned `(rax = osr_bridge_fn, rdx = state_ptr)` so we invoke the OSR
        // bridge directly from the T1 frame with zero Rust frame in the `rbp` chain.
        let osr_stubs = std::mem::take(&mut self.cold_osr_fuel_stubs);
        if !osr_stubs.is_empty() {
            let osr_tramp = self.osr_fuel_tramp_lbl;
            let osr_exit_lbl = self.asm.label();
            for (stub, resume, site_id) in osr_stubs {
                self.asm.bind(stub);
                self.asm.mov_rr64(Reg::Rdi, VMCTX);
                self.asm.mov_ri32(Reg::Rsi, site_id);
                self.asm.mov_rr64(Reg::Rdx, Reg::Rbp);
                self.asm.mov_rr64(Reg::Rcx, Reg::R14);
                self.asm.mov_rr64(Reg::R8, Reg::R15);
                self.asm.call_label(osr_tramp);
                self.asm.test_rr64(Reg::Rdx, Reg::Rdx);
                self.asm.jcc(Cc::Ne, osr_exit_lbl);
                self.asm.mov_rr64(FUEL, Reg::Rax);
                self.asm.jmp(resume);
            }
            self.asm.bind(osr_exit_lbl);
            self.asm.mov_rr64(Reg::Rdi, VMCTX);
            self.asm.mov_rr64(Reg::Rsi, Reg::Rdx);
            self.asm.call_r(Reg::Rax);
            self.asm
                .load64(Reg::R10, VMCTX, offset_of!(VmCtx, store_rt) as i32);
            self.asm.load64(
                FUEL,
                Reg::R10,
                offset_of!(StoreRuntime, fuel_remaining) as i32,
            );
            self.asm
                .load64(MEM0, VMCTX, offset_of!(VmCtx, mem0_base) as i32);
            self.emit_restore_frame();
            self.asm.ret();
        }
        // Cold stack-overflow trap path (`rsp` is 16-byte aligned and above host headroom).
        self.asm.bind(stack_overflow_lbl);
        self.emit_trap(TrapCode::CallStackExhausted);
        // Shared cold out-of-bounds memory trap path for Memory64 loads/stores.
        if let Some(oob_lbl) = self.oob_trap_lbl {
            self.asm.bind(oob_lbl);
            self.emit_trap(TrapCode::MemoryOutOfBounds);
        }
        Ok(())
    }

    /// Handles structured control boundaries (`block`/`loop`/`if`/`try_table`/`else`/`end`)
    /// which must be tracked even while emitting unreachable code.
    fn emit_block_boundary(&mut self, instr: &Instr) -> bool {
        match *instr {
            Instr::Block(bt) => {
                let (p, r) = self.resolve_block_arity(bt);
                let end = self.asm.label();
                let dead = self.is_unreachable();
                let base_height = if dead {
                    0
                } else {
                    self.flush_all();
                    let base = self.vstack.len() - p;
                    self.set_block_param_gc(base, bt);
                    base
                };
                self.ctrls.push(CtrlEntry {
                    kind: CtrlKind::Block,
                    block_type: bt,
                    param_arity: p,
                    result_arity: r,
                    base_height,
                    entry_label: end,
                    end_label: end,
                    else_label: None,
                    try_state: None,
                    unreachable: dead,
                    branched_to: false,
                });
                true
            }
            Instr::Loop(bt) => {
                let (p, r) = self.resolve_block_arity(bt);
                let loop_head = self.asm.label();
                let end = self.asm.label();
                let dead = self.is_unreachable();
                let base_height = if dead {
                    0
                } else {
                    self.flush_all();
                    self.asm.bind(loop_head);
                    let base = self.vstack.len() - p;
                    // Restrict OSR to loops with empty enclosing operand stack (`base == 0`)
                    // and functions without tail calls so O(1) tail recursion and skipped-loop
                    // SSA values are always exact.
                    let osr_ok = self.emit_osr_loops && !self.has_tail_call && base == 0;
                    if osr_ok {
                        debug_assert_eq!(self.slot_bytes(), 8);
                        let site_id = self.osr_sites.len() as u32;
                        self.osr_sites.push(OsrLoopSite {
                            func_idx: self.func_idx,
                            loop_pc: self.cur_pc,
                            num_locals: self.layout.num_locals() as u32,
                            stack_height: self.vstack.len() as u32,
                            local_base_off: -(self.saved_ctx_bytes() as i32) - 8,
                            pinned_r14: self.pinned_r14.unwrap_or(u32::MAX),
                            pinned_r15: self.pinned_r15.unwrap_or(u32::MAX),
                        });
                        let stub = self.asm.label();
                        let resume = self.asm.label();
                        self.asm.sub_ri64(FUEL, 1);
                        self.asm.jcc(Cc::L, stub);
                        self.asm.bind(resume);
                        self.cold_osr_fuel_stubs.push((stub, resume, site_id));
                    } else {
                        self.emit_fuel_check();
                    }
                    self.set_block_param_gc(base, bt);
                    base
                };
                self.ctrls.push(CtrlEntry {
                    kind: CtrlKind::Loop,
                    block_type: bt,
                    param_arity: p,
                    result_arity: r,
                    base_height,
                    entry_label: loop_head,
                    end_label: end,
                    else_label: None,
                    try_state: None,
                    unreachable: dead,
                    branched_to: false,
                });
                true
            }
            Instr::If(bt) => {
                let (p, r) = self.resolve_block_arity(bt);
                let else_lbl = self.asm.label();
                let end = self.asm.label();
                let dead = self.is_unreachable();
                let base_height = if dead {
                    0
                } else {
                    // Flush everything below the condition so both branches start canonical.
                    self.flush_prefix(self.vstack.len() - 1);
                    let (cond, cond_idx) = self.pop_vslot();
                    let creg = self.materialize_to_reg(cond, cond_idx, false);
                    self.asm.test_rr32(creg, creg);
                    self.free_reg(creg);
                    self.asm.jcc(Cc::E, else_lbl);
                    let base = self.vstack.len() - p;
                    self.set_block_param_gc(base, bt);
                    base
                };
                self.ctrls.push(CtrlEntry {
                    kind: CtrlKind::If,
                    block_type: bt,
                    param_arity: p,
                    result_arity: r,
                    base_height,
                    entry_label: end,
                    end_label: end,
                    else_label: Some(else_lbl),
                    try_state: None,
                    unreachable: dead,
                    branched_to: false,
                });
                true
            }
            Instr::TryTable {
                block_type,
                ref catches,
            } => {
                let (p, r) = self.resolve_block_arity(block_type);
                let end = self.asm.label();
                let dead = self.is_unreachable();
                let base_height = if dead {
                    0
                } else {
                    self.flush_all();
                    let base = self.vstack.len() - p;
                    self.set_block_param_gc(base, block_type);
                    base
                };
                let try_state = if dead || catches.is_empty() {
                    None
                } else {
                    let mut pending = Vec::with_capacity(catches.len());
                    for &clause in catches {
                        let (kind, tag_idx, label_idx) = match clause {
                            CatchClause::Catch { tag_idx, label_idx } => {
                                (CatchKind::Catch, tag_idx, label_idx)
                            }
                            CatchClause::CatchRef { tag_idx, label_idx } => {
                                (CatchKind::CatchRef, tag_idx, label_idx)
                            }
                            CatchClause::CatchAll { label_idx } => {
                                (CatchKind::CatchAll, 0, label_idx)
                            }
                            CatchClause::CatchAllRef { label_idx } => {
                                (CatchKind::CatchAllRef, 0, label_idx)
                            }
                        };
                        let target_idx = self.ctrls.len() - 1 - (label_idx as usize);
                        self.ctrls[target_idx].branched_to = true;
                        let target = &self.ctrls[target_idx];
                        let (handler_label, _) = target.branch_target();
                        let dst_base_off = self.stack_off(target.base_height);
                        pending.push(PendingCatchClause {
                            kind,
                            tag_idx,
                            handler_label,
                            dst_base_off,
                            slot_stride: self.slot_bytes() as u8,
                        });
                    }
                    Some(TryTableState {
                        start_pc: self.asm.pos() as u32,
                        clauses: pending,
                    })
                };
                self.ctrls.push(CtrlEntry {
                    kind: CtrlKind::TryTable,
                    block_type,
                    param_arity: p,
                    result_arity: r,
                    base_height,
                    entry_label: end,
                    end_label: end,
                    else_label: None,
                    try_state,
                    unreachable: dead,
                    branched_to: false,
                });
                true
            }
            Instr::Else => {
                let parent_dead =
                    self.ctrls.len() >= 2 && self.ctrls[self.ctrls.len() - 2].unreachable;
                let frame_dead = self.ctrls.last().expect("matching if frame").unreachable;
                if !frame_dead {
                    self.flush_all();
                }
                let frame = self.ctrls.last_mut().expect("matching if frame");
                let else_lbl = frame.else_label.take().expect("if has else label");
                if !frame.unreachable {
                    self.asm.jmp(frame.end_label);
                }
                frame.kind = CtrlKind::Else;
                frame.unreachable = parent_dead;
                let param_arity = frame.param_arity;
                let base_height = frame.base_height;
                let bt = frame.block_type;
                if !parent_dead {
                    self.asm.bind(else_lbl);
                    self.reset_block_stack(base_height, param_arity, CtrlKind::Else, bt, true);
                }
                true
            }
            Instr::End => {
                let frame = self.ctrls.pop().expect("matching control frame");
                let parent_dead = self.ctrls.last().is_some_and(|c| c.unreachable);
                if !parent_dead {
                    let is_direct_scalar_func_end = frame.kind == CtrlKind::Func
                        && !frame.branched_to
                        && !frame.unreachable
                        && self.sig.results.len() <= 1
                        && self.sig.results.first() != Some(&ValType::V128);
                    if !frame.unreachable && !is_direct_scalar_func_end {
                        self.flush_all();
                    }
                    if let Some(ts) = frame.try_state {
                        let end_pc = self.asm.pos() as u32;
                        if end_pc > ts.start_pc {
                            self.pending_try_tables.push(PendingTryTable {
                                start_pc: ts.start_pc,
                                end_pc,
                                frame_bytes: self.frame_bytes,
                                clauses: ts.clauses,
                            });
                        }
                    }
                    if let Some(else_lbl) = frame.else_label {
                        self.asm.bind(else_lbl);
                    }
                    self.asm.bind(frame.end_label);
                    if !is_direct_scalar_func_end {
                        self.reset_block_stack(
                            frame.base_height,
                            frame.result_arity,
                            frame.kind,
                            frame.block_type,
                            false,
                        );
                    }
                }
                true
            }
            _ => false,
        }
    }

    pub(super) fn emit_instr(
        &mut self,
        instr: &Instr,
        next: Option<&Instr>,
    ) -> Result<bool, CompileError> {
        if self.emit_block_boundary(instr) || self.is_unreachable() {
            return Ok(false);
        }

        match *instr {
            Instr::Unreachable
            | Instr::Nop
            | Instr::Br(_)
            | Instr::BrIf(_)
            | Instr::BrTable { .. }
            | Instr::Return
            | Instr::Call(_)
            | Instr::CallIndirect { .. }
            | Instr::ReturnCall(_)
            | Instr::ReturnCallIndirect { .. }
            | Instr::Throw(_)
            | Instr::ThrowRef => self.emit_control_instr(instr)?,

            Instr::RefNull(_)
            | Instr::RefIsNull
            | Instr::RefFunc(_)
            | Instr::CallRef(_)
            | Instr::ReturnCallRef(_)
            | Instr::RefEq
            | Instr::RefAsNonNull
            | Instr::BrOnNull(_)
            | Instr::BrOnNonNull(_) => self.emit_ref_instr(instr),

            Instr::Gc(gc) => self.emit_gc(gc)?,
            Instr::Simd(s) => self.emit_simd(s),

            Instr::Drop
            | Instr::Select(_)
            | Instr::LocalGet(_)
            | Instr::LocalSet(_)
            | Instr::LocalTee(_)
            | Instr::GlobalGet(_)
            | Instr::GlobalSet(_) => self.emit_var_and_param_instr(instr),

            Instr::TableGet(_)
            | Instr::TableSet(_)
            | Instr::TableSize(_)
            | Instr::TableGrow(_)
            | Instr::TableFill(_)
            | Instr::TableCopy { .. }
            | Instr::TableInit { .. }
            | Instr::ElemDrop(_) => self.emit_table_instr(instr),

            Instr::I32Load(_)
            | Instr::F32Load(_)
            | Instr::I64Load32U(_)
            | Instr::I64Load(_)
            | Instr::F64Load(_)
            | Instr::I32Load8U(_)
            | Instr::I64Load8U(_)
            | Instr::I32Load16U(_)
            | Instr::I64Load16U(_)
            | Instr::I32Load8S(_)
            | Instr::I32Load16S(_)
            | Instr::I64Load8S(_)
            | Instr::I64Load16S(_)
            | Instr::I64Load32S(_)
            | Instr::I32Store(_)
            | Instr::F32Store(_)
            | Instr::I64Store32(_)
            | Instr::I64Store(_)
            | Instr::F64Store(_)
            | Instr::I32Store8(_)
            | Instr::I64Store8(_)
            | Instr::I32Store16(_)
            | Instr::I64Store16(_)
            | Instr::MemorySize(_)
            | Instr::MemoryGrow(_)
            | Instr::MemoryCopy { .. }
            | Instr::MemoryFill(_)
            | Instr::MemoryInit { .. }
            | Instr::DataDrop(_) => self.emit_mem_instr(instr),

            _ => return Ok(self.emit_numeric_instr(instr, next)),
        }
        Ok(false)
    }

    fn emit_control_instr(&mut self, instr: &Instr) -> Result<(), CompileError> {
        match *instr {
            Instr::Unreachable => {
                self.emit_trap(TrapCode::Unreachable);
                self.enter_unreachable();
            }
            Instr::Nop => {}
            Instr::Br(depth) => {
                self.emit_branch(depth);
                self.enter_unreachable();
            }
            Instr::BrIf(depth) => {
                let idx = self.ctrls.len() - 1 - (depth as usize);
                self.ctrls[idx].branched_to = true;
                let (target_label, arity) = self.ctrls[idx].branch_target();
                if arity == 0 {
                    // Values below `dst_base` were already flushed when the target block opened;
                    // values above `dst_base` stay live in registers on fall-through.
                    let (cond, cond_idx) = self.pop_vslot();
                    if let VSlot::Imm32(c) = cond {
                        if c != 0 {
                            self.asm.jmp(target_label);
                        }
                    } else {
                        let creg = self.materialize_to_reg(cond, cond_idx, false);
                        self.asm.test_rr32(creg, creg);
                        self.free_reg(creg);
                        self.asm.jcc(Cc::Ne, target_label);
                    }
                } else {
                    self.flush_prefix(self.vstack.len() - 1);
                    let (cond, cond_idx) = self.pop_vslot();
                    let creg = self.materialize_to_reg(cond, cond_idx, false);
                    let skip = self.asm.label();
                    self.asm.test_rr32(creg, creg);
                    self.free_reg(creg);
                    self.asm.jcc(Cc::E, skip);
                    self.emit_branch(depth);
                    self.asm.bind(skip);
                }
            }
            Instr::BrTable {
                ref targets,
                default,
            } => {
                self.emit_br_table(targets, default)?;
                self.enter_unreachable();
            }
            Instr::Return => {
                let num_results = self.sig.results.len();
                let needs_call_rets =
                    num_results > 1 || self.sig.results.first() == Some(&ValType::V128);
                if !needs_call_rets {
                    if num_results == 1 {
                        let (val, idx) = self.pop_vslot();
                        self.load_vslot_into(Reg::Rax, val, idx, true);
                        self.free_vslot(val);
                    }
                    self.emit_restore_frame();
                    self.asm.ret();
                } else {
                    let depth = (self.ctrls.len() - 1) as u32;
                    self.emit_branch(depth);
                }
                self.enter_unreachable();
            }
            Instr::Call(func_idx) => self.emit_call(func_idx),
            Instr::CallIndirect {
                type_idx,
                table_idx,
            } => self.emit_call_indirect(type_idx, table_idx),
            Instr::ReturnCall(func_idx) => {
                self.emit_return_call(func_idx);
                self.enter_unreachable();
            }
            Instr::ReturnCallIndirect {
                type_idx,
                table_idx,
            } => {
                self.emit_return_call_indirect(type_idx, table_idx);
                self.enter_unreachable();
            }
            Instr::Throw(tag_idx) => {
                self.emit_throw(tag_idx);
                self.enter_unreachable();
            }
            Instr::ThrowRef => {
                self.emit_throw_ref();
                self.enter_unreachable();
            }
            _ => unreachable!("non-control instruction routed to emit_control_instr"),
        }
        Ok(())
    }

    fn emit_ref_instr(&mut self, instr: &Instr) {
        match *instr {
            Instr::RefNull(ht) => {
                let is_gc = self.val_is_gc(ValType::Ref(RefType::new(true, ht)));
                self.push_vslot_gc(VSlot::Imm64(NULL_REF as i64), is_gc);
            }
            Instr::RefIsNull => {
                let (val, idx) = self.pop_vslot();
                let r = self.materialize_to_reg(val, idx, true);
                let tmp = self.alloc_reg();
                self.asm.mov_ri64(tmp, NULL_REF);
                self.asm.cmp_rr64(r, tmp);
                self.free_reg(tmp);
                self.asm.setcc(Cc::E, r);
                self.asm.movzx_r8_32(r, r);
                self.push_reg(r);
            }
            Instr::RefFunc(idx) => {
                let dst = self.alloc_reg();
                self.asm
                    .load64(dst, VMCTX, offset_of!(VmCtx, func_addrs) as i32);
                self.asm.load32(dst, dst, (idx as i32) * 4);
                self.push_reg(dst);
            }
            Instr::CallRef(type_idx) => self.emit_call_ref(type_idx),
            Instr::ReturnCallRef(type_idx) => {
                self.emit_return_call_ref(type_idx);
                self.enter_unreachable();
            }
            Instr::RefEq => {
                let (rhs, ri) = self.pop_vslot();
                let (lhs, li) = self.pop_vslot();
                let rl = self.materialize_to_reg(lhs, li, true);
                let rr = self.materialize_to_reg(rhs, ri, true);
                self.asm.cmp_rr64(rl, rr);
                self.free_reg(rr);
                self.asm.setcc(Cc::E, rl);
                self.asm.movzx_r8_32(rl, rl);
                self.push_reg(rl);
            }
            Instr::RefAsNonNull => {
                let (val, idx, is_gc) = self.pop_vslot_gc();
                let r = self.materialize_to_reg(val, idx, true);
                let tmp = self.alloc_reg();
                self.asm.mov_ri64(tmp, NULL_REF);
                self.asm.cmp_rr64(r, tmp);
                self.free_reg(tmp);
                let ok = self.asm.label();
                self.asm.jcc(Cc::Ne, ok);
                self.emit_trap(TrapCode::NullReference);
                self.asm.bind(ok);
                self.push_reg_gc(r, is_gc);
            }
            Instr::BrOnNull(depth) => {
                self.flush_all();
                let ref_idx = self.vstack.len() - 1;
                self.asm.load64(Reg::Rax, Reg::Rbp, self.stack_off(ref_idx));
                self.asm.mov_ri64(Reg::Rcx, NULL_REF);
                self.asm.cmp_rr64(Reg::Rax, Reg::Rcx);
                let skip = self.asm.label();
                self.asm.jcc(Cc::Ne, skip);
                let (slot, _, is_gc) = self.pop_vslot_gc();
                self.emit_branch(depth);
                self.push_vslot_gc(slot, is_gc);
                self.asm.bind(skip);
            }
            Instr::BrOnNonNull(depth) => {
                self.flush_all();
                let ref_idx = self.vstack.len() - 1;
                self.asm.load64(Reg::Rax, Reg::Rbp, self.stack_off(ref_idx));
                self.asm.mov_ri64(Reg::Rcx, NULL_REF);
                self.asm.cmp_rr64(Reg::Rax, Reg::Rcx);
                let skip = self.asm.label();
                self.asm.jcc(Cc::E, skip);
                self.emit_branch(depth);
                self.asm.bind(skip);
                let _ = self.pop_vslot();
            }
            _ => unreachable!("non-ref instruction routed to emit_ref_instr"),
        }
    }

    fn emit_var_and_param_instr(&mut self, instr: &Instr) {
        match *instr {
            Instr::Drop => {
                let (slot, _) = self.pop_vslot();
                self.free_vslot(slot);
            }
            Instr::Select(_) => {
                if self.layout.uses_v128() {
                    self.flush_all();
                    self.pop_slot32(Reg::Rcx); // cond
                    let gc2 = self.vstack.top_gc();
                    self.pop_slot128(Xmm::Xmm1); // val2 (false)
                    let gc1 = self.vstack.top_gc();
                    self.pop_slot128(Xmm::Xmm0); // val1 (true)
                    let keep_true = self.asm.label();
                    self.asm.test_rr32(Reg::Rcx, Reg::Rcx);
                    self.asm.jcc(Cc::Ne, keep_true);
                    self.asm.movdqa_xx(Xmm::Xmm0, Xmm::Xmm1);
                    self.asm.bind(keep_true);
                    self.push_slot128(Xmm::Xmm0);
                    self.vstack.set_top_gc(gc1 || gc2);
                } else {
                    let (cond, cond_idx) = self.pop_vslot();
                    let (val2, idx2, gc2) = self.pop_vslot_gc();
                    let (val1, idx1, gc1) = self.pop_vslot_gc();
                    let res_gc = gc1 || gc2;
                    if let VSlot::Imm32(c) = cond {
                        if c != 0 {
                            self.free_vslot(val2);
                            self.push_vslot_gc(val1, res_gc);
                        } else {
                            self.free_vslot(val1);
                            self.push_vslot_gc(val2, res_gc);
                        }
                    } else {
                        let r1 = self.materialize_to_reg(val1, idx1, true);
                        let r2 = self.materialize_to_reg(val2, idx2, true);
                        let rc = self.materialize_to_reg(cond, cond_idx, false);
                        self.asm.test_rr32(rc, rc);
                        self.asm.cmovcc64(Cc::E, r1, r2);
                        self.free_reg(rc);
                        self.free_reg(r2);
                        self.push_reg_gc(r1, res_gc);
                    }
                }
            }
            Instr::LocalGet(idx) => {
                if self.local_ty(idx) == ValType::V128 {
                    self.flush_all();
                    self.asm.movdqu_xm(Xmm::Xmm0, Reg::Rbp, self.local_off(idx));
                    self.push_slot128(Xmm::Xmm0);
                } else {
                    let is_gc = self.local_is_gc(idx);
                    self.push_vslot_gc(VSlot::Local(idx), is_gc);
                }
            }
            Instr::LocalSet(idx) => {
                if self.local_ty(idx) == ValType::V128 {
                    self.flush_all();
                    self.pop_slot128(Xmm::Xmm0);
                    self.asm.movdqu_mx(Reg::Rbp, self.local_off(idx), Xmm::Xmm0);
                } else {
                    let (val, slot_idx) = self.pop_vslot();
                    if val != VSlot::Local(idx) {
                        self.spill_local_refs(idx);
                        if let Some(preg) = self.pinned_reg(idx) {
                            self.load_vslot_into(preg, val, slot_idx, true);
                            self.free_vslot(val);
                        } else if let VSlot::Local(src_idx) = val
                            && let Some(src_preg) = self.pinned_reg(src_idx)
                        {
                            self.asm.store64(Reg::Rbp, self.local_off(idx), src_preg);
                        } else {
                            let r = self.materialize_to_reg(val, slot_idx, true);
                            self.asm.store64(Reg::Rbp, self.local_off(idx), r);
                            self.free_reg(r);
                        }
                    }
                }
            }
            Instr::LocalTee(idx) => {
                if self.local_ty(idx) == ValType::V128 {
                    self.flush_all();
                    let top_off = self.stack_off(self.vstack.len() - 1);
                    self.asm.movdqu_xm(Xmm::Xmm0, Reg::Rbp, top_off);
                    self.asm.movdqu_mx(Reg::Rbp, self.local_off(idx), Xmm::Xmm0);
                } else {
                    let (val, slot_idx, val_gc) = self.pop_vslot_gc();
                    let is_gc = val_gc || self.local_is_gc(idx);
                    if val == VSlot::Local(idx) {
                        self.push_vslot_gc(val, is_gc);
                    } else {
                        self.spill_local_refs(idx);
                        if let Some(preg) = self.pinned_reg(idx) {
                            self.load_vslot_into(preg, val, slot_idx, true);
                            self.free_vslot(val);
                            self.push_vslot_gc(VSlot::Local(idx), is_gc);
                        } else {
                            let r = self.materialize_to_reg(val, slot_idx, true);
                            self.asm.store64(Reg::Rbp, self.local_off(idx), r);
                            self.push_reg_gc(r, is_gc);
                        }
                    }
                }
            }
            Instr::GlobalGet(idx) => {
                let ty = self.validated.globals()[idx as usize].val_type;
                if ty == ValType::V128 {
                    self.flush_all();
                    self.asm
                        .load64(Reg::R10, VMCTX, offset_of!(VmCtx, globals) as i32);
                    self.asm.load64(Reg::R10, Reg::R10, (idx as i32) * 8);
                    self.asm.movdqu_xm(Xmm::Xmm0, Reg::R10, 0);
                    self.push_slot128(Xmm::Xmm0);
                } else {
                    let is_gc = self.val_is_gc(ty);
                    let dst = self.alloc_reg();
                    self.asm
                        .load64(dst, VMCTX, offset_of!(VmCtx, globals) as i32);
                    self.asm.load64(dst, dst, (idx as i32) * 8);
                    self.asm.load64(dst, dst, 0);
                    self.push_reg_gc(dst, is_gc);
                }
            }
            Instr::GlobalSet(idx) => {
                let ty = self.validated.globals()[idx as usize].val_type;
                if ty == ValType::V128 {
                    self.flush_all();
                    self.pop_slot128(Xmm::Xmm0);
                    self.asm
                        .load64(Reg::R10, VMCTX, offset_of!(VmCtx, globals) as i32);
                    self.asm.load64(Reg::R10, Reg::R10, (idx as i32) * 8);
                    self.asm.movdqu_mx(Reg::R10, 0, Xmm::Xmm0);
                } else {
                    let (val, slot_idx) = self.pop_vslot();
                    let vreg = self.materialize_to_reg(val, slot_idx, true);
                    let ptr = self.alloc_reg();
                    self.asm
                        .load64(ptr, VMCTX, offset_of!(VmCtx, globals) as i32);
                    self.asm.load64(ptr, ptr, (idx as i32) * 8);
                    self.asm.store64(ptr, 0, vreg);
                    self.free_reg(ptr);
                    self.free_reg(vreg);
                }
            }
            _ => unreachable!("non-var/param instruction routed to emit_var_and_param_instr"),
        }
    }

    fn emit_table_instr(&mut self, instr: &Instr) {
        match *instr {
            Instr::TableGet(table_idx) => {
                let is_64 = self.table_is_64(table_idx);
                let is_gc = self.val_is_gc(ValType::Ref(
                    self.validated.tables()[table_idx as usize].elem_type,
                ));
                self.flush_all();
                self.emit_sync_fuel_to_ctx();
                self.pop_slot_addr(is_64, Reg::Rdx);
                self.asm.mov_rr64(Reg::Rdi, VMCTX);
                self.asm.mov_ri32(Reg::Rsi, table_idx);
                emit_call_helper(self.asm, offset_of!(RuntimeHelpers, table_get));
                self.push_rax_result_gc(is_gc);
            }
            Instr::TableSet(table_idx) => {
                let is_64 = self.table_is_64(table_idx);
                self.flush_all();
                self.emit_sync_fuel_to_ctx();
                self.pop_slot64(Reg::Rcx); // val
                self.pop_slot_addr(is_64, Reg::Rdx); // idx
                self.asm.mov_rr64(Reg::Rdi, VMCTX);
                self.asm.mov_ri32(Reg::Rsi, table_idx);
                emit_call_helper(self.asm, offset_of!(RuntimeHelpers, table_set));
            }
            Instr::TableSize(table_idx) => {
                self.flush_all();
                self.asm.mov_rr64(Reg::Rdi, VMCTX);
                self.asm.mov_ri32(Reg::Rsi, table_idx);
                emit_call_helper(self.asm, offset_of!(RuntimeHelpers, table_size));
                self.push_rax_result();
            }
            Instr::TableGrow(table_idx) => {
                let is_64 = self.table_is_64(table_idx);
                self.flush_all();
                self.emit_sync_fuel_to_ctx();
                self.pop_slot_addr(is_64, Reg::Rcx); // delta
                self.pop_slot64(Reg::Rdx); // init_val
                self.asm.mov_rr64(Reg::Rdi, VMCTX);
                self.asm.mov_ri32(Reg::Rsi, table_idx);
                emit_call_helper(self.asm, offset_of!(RuntimeHelpers, table_grow));
                self.emit_reload_fuel_from_ctx();
                self.push_rax_result();
            }
            Instr::TableFill(table_idx) => {
                let is_64 = self.table_is_64(table_idx);
                self.flush_all();
                self.emit_sync_fuel_to_ctx();
                self.pop_slot_addr(is_64, Reg::R8); // len
                self.pop_slot64(Reg::Rcx); // val
                self.pop_slot_addr(is_64, Reg::Rdx); // dst
                self.asm.mov_rr64(Reg::Rdi, VMCTX);
                self.asm.mov_ri32(Reg::Rsi, table_idx);
                emit_call_helper(self.asm, offset_of!(RuntimeHelpers, table_fill));
                self.emit_reload_fuel_from_ctx();
            }
            Instr::TableCopy { dst, src } => {
                let dst64 = self.table_is_64(dst);
                let src64 = self.table_is_64(src);
                self.flush_all();
                self.emit_sync_fuel_to_ctx();
                self.pop_slot_addr(dst64 && src64, Reg::R9); // len
                self.pop_slot_addr(src64, Reg::R8); // src_off
                self.pop_slot_addr(dst64, Reg::Rcx); // dst_off
                self.asm.mov_rr64(Reg::Rdi, VMCTX);
                self.asm.mov_ri32(Reg::Rsi, dst);
                self.asm.mov_ri32(Reg::Rdx, src);
                emit_call_helper(self.asm, offset_of!(RuntimeHelpers, table_copy));
                self.emit_reload_fuel_from_ctx();
            }
            Instr::TableInit {
                elem_idx,
                table_idx,
            } => {
                let is_64 = self.table_is_64(table_idx);
                self.flush_all();
                self.emit_sync_fuel_to_ctx();
                self.pop_slot32(Reg::R9); // len (always i32)
                self.pop_slot32(Reg::R8); // src_off (always i32)
                self.pop_slot_addr(is_64, Reg::Rcx); // dst_off
                self.asm.mov_rr64(Reg::Rdi, VMCTX);
                self.asm.mov_ri32(Reg::Rsi, elem_idx);
                self.asm.mov_ri32(Reg::Rdx, table_idx);
                emit_call_helper(self.asm, offset_of!(RuntimeHelpers, table_init));
                self.emit_reload_fuel_from_ctx();
            }
            Instr::ElemDrop(elem_idx) => {
                self.flush_all();
                self.asm.mov_rr64(Reg::Rdi, VMCTX);
                self.asm.mov_ri32(Reg::Rsi, elem_idx);
                emit_call_helper(self.asm, offset_of!(RuntimeHelpers, elem_drop));
            }
            _ => unreachable!("non-table instruction routed to emit_table_instr"),
        }
    }

    fn emit_mem_instr(&mut self, instr: &Instr) {
        match *instr {
            // Memory loads (32-bit: zero-branch guard-page SFI; 64-bit: Spectre-clamped bounds check)
            Instr::I32Load(ma) | Instr::F32Load(ma) | Instr::I64Load32U(ma) => {
                self.emit_mem_load(ma, MemLoadKind::U32);
            }
            Instr::I64Load(ma) | Instr::F64Load(ma) => {
                self.emit_mem_load(ma, MemLoadKind::U64);
            }
            Instr::I32Load8U(ma) | Instr::I64Load8U(ma) => {
                self.emit_mem_load(ma, MemLoadKind::U8);
            }
            Instr::I32Load16U(ma) | Instr::I64Load16U(ma) => {
                self.emit_mem_load(ma, MemLoadKind::U16);
            }
            Instr::I32Load8S(ma) => {
                self.emit_mem_load(ma, MemLoadKind::S8_32);
            }
            Instr::I32Load16S(ma) => {
                self.emit_mem_load(ma, MemLoadKind::S16_32);
            }
            Instr::I64Load8S(ma) => {
                self.emit_mem_load(ma, MemLoadKind::S8_64);
            }
            Instr::I64Load16S(ma) => {
                self.emit_mem_load(ma, MemLoadKind::S16_64);
            }
            Instr::I64Load32S(ma) => {
                self.emit_mem_load(ma, MemLoadKind::S32_64);
            }

            // Memory stores
            Instr::I32Store(ma) | Instr::F32Store(ma) | Instr::I64Store32(ma) => {
                self.emit_mem_store(ma, 4);
            }
            Instr::I64Store(ma) | Instr::F64Store(ma) => {
                self.emit_mem_store(ma, 8);
            }
            Instr::I32Store8(ma) | Instr::I64Store8(ma) => {
                self.emit_mem_store(ma, 1);
            }
            Instr::I32Store16(ma) | Instr::I64Store16(ma) => {
                self.emit_mem_store(ma, 2);
            }

            Instr::MemorySize(mem_idx) => {
                self.flush_all();
                self.asm.mov_rr64(Reg::Rdi, VMCTX);
                self.asm.mov_ri32(Reg::Rsi, mem_idx);
                emit_call_helper(self.asm, offset_of!(RuntimeHelpers, memory_size));
                self.push_rax_result();
            }
            Instr::MemoryGrow(mem_idx) => {
                let is_64 = self.mem_is_64(mem_idx);
                self.flush_all();
                self.pop_slot_addr(is_64, Reg::Rdx);
                self.asm.mov_rr64(Reg::Rdi, VMCTX);
                self.asm.mov_ri32(Reg::Rsi, mem_idx);
                emit_call_helper(self.asm, offset_of!(RuntimeHelpers, memory_grow));
                self.push_rax_result();
            }
            Instr::MemoryCopy { dst, src } => {
                let dst64 = self.mem_is_64(dst);
                let src64 = self.mem_is_64(src);
                self.flush_all();
                self.emit_sync_fuel_to_ctx();
                self.pop_slot_addr(dst64 && src64, Reg::R9); // len
                self.pop_slot_addr(src64, Reg::R8); // src_off
                self.pop_slot_addr(dst64, Reg::Rcx); // dst_off
                self.asm.mov_rr64(Reg::Rdi, VMCTX);
                self.asm.mov_ri32(Reg::Rsi, dst);
                self.asm.mov_ri32(Reg::Rdx, src);
                emit_call_helper(self.asm, offset_of!(RuntimeHelpers, memory_copy));
                self.emit_reload_fuel_from_ctx();
            }
            Instr::MemoryFill(mem_idx) => {
                let is_64 = self.mem_is_64(mem_idx);
                self.flush_all();
                self.emit_sync_fuel_to_ctx();
                self.pop_slot_addr(is_64, Reg::R8); // len
                self.pop_slot32(Reg::Rcx); // val (always i32)
                self.pop_slot_addr(is_64, Reg::Rdx); // dst_off
                self.asm.mov_rr64(Reg::Rdi, VMCTX);
                self.asm.mov_ri32(Reg::Rsi, mem_idx);
                emit_call_helper(self.asm, offset_of!(RuntimeHelpers, memory_fill));
                self.emit_reload_fuel_from_ctx();
            }
            Instr::MemoryInit { data_idx, mem_idx } => {
                let is_64 = self.mem_is_64(mem_idx);
                self.flush_all();
                self.emit_sync_fuel_to_ctx();
                self.pop_slot32(Reg::R9); // len (always i32)
                self.pop_slot32(Reg::R8); // src_off (always i32)
                self.pop_slot_addr(is_64, Reg::Rcx); // dst_off
                self.asm.mov_rr64(Reg::Rdi, VMCTX);
                self.asm.mov_ri32(Reg::Rsi, data_idx);
                self.asm.mov_ri32(Reg::Rdx, mem_idx);
                emit_call_helper(self.asm, offset_of!(RuntimeHelpers, memory_init));
                self.emit_reload_fuel_from_ctx();
            }
            Instr::DataDrop(data_idx) => {
                self.flush_all();
                self.asm.mov_rr64(Reg::Rdi, VMCTX);
                self.asm.mov_ri32(Reg::Rsi, data_idx);
                emit_call_helper(self.asm, offset_of!(RuntimeHelpers, data_drop));
            }
            _ => unreachable!("non-memory instruction routed to emit_mem_instr"),
        }
    }

    fn emit_numeric_instr(&mut self, instr: &Instr, next: Option<&Instr>) -> bool {
        match *instr {
            // Constants (lazy — zero x86-64 instructions emitted until consumed)
            Instr::I32Const(v) => self.push_vslot(VSlot::Imm32(v)),
            Instr::I64Const(v) => self.push_vslot(VSlot::Imm64(v)),
            Instr::F32Const(v) => self.push_vslot(VSlot::Imm32(v.to_bits() as i32)),
            Instr::F64Const(v) => self.push_vslot(VSlot::Imm64(v.to_bits() as i64)),

            // i32 comparisons (with compare+branch lookahead fusion)
            Instr::I32Eqz => return self.emit_eqz(false, next),
            Instr::I32Eq => return self.emit_cmp(false, Cc::E, next),
            Instr::I32Ne => return self.emit_cmp(false, Cc::Ne, next),
            Instr::I32LtS => return self.emit_cmp(false, Cc::L, next),
            Instr::I32LtU => return self.emit_cmp(false, Cc::B, next),
            Instr::I32GtS => return self.emit_cmp(false, Cc::G, next),
            Instr::I32GtU => return self.emit_cmp(false, Cc::A, next),
            Instr::I32LeS => return self.emit_cmp(false, Cc::Le, next),
            Instr::I32LeU => return self.emit_cmp(false, Cc::Be, next),
            Instr::I32GeS => return self.emit_cmp(false, Cc::Ge, next),
            Instr::I32GeU => return self.emit_cmp(false, Cc::Ae, next),

            // i64 comparisons (with compare+branch lookahead fusion)
            Instr::I64Eqz => return self.emit_eqz(true, next),
            Instr::I64Eq => return self.emit_cmp(true, Cc::E, next),
            Instr::I64Ne => return self.emit_cmp(true, Cc::Ne, next),
            Instr::I64LtS => return self.emit_cmp(true, Cc::L, next),
            Instr::I64LtU => return self.emit_cmp(true, Cc::B, next),
            Instr::I64GtS => return self.emit_cmp(true, Cc::G, next),
            Instr::I64GtU => return self.emit_cmp(true, Cc::A, next),
            Instr::I64LeS => return self.emit_cmp(true, Cc::Le, next),
            Instr::I64LeU => return self.emit_cmp(true, Cc::Be, next),
            Instr::I64GeS => return self.emit_cmp(true, Cc::Ge, next),
            Instr::I64GeU => return self.emit_cmp(true, Cc::Ae, next),

            // f32 comparisons
            Instr::F32Eq => self.emit_fcmp_eq(false, false),
            Instr::F32Ne => self.emit_fcmp_eq(false, true),
            Instr::F32Lt => return self.emit_fcmp_ord(false, Cc::A, true, next),
            Instr::F32Gt => return self.emit_fcmp_ord(false, Cc::A, false, next),
            Instr::F32Le => return self.emit_fcmp_ord(false, Cc::Ae, true, next),
            Instr::F32Ge => return self.emit_fcmp_ord(false, Cc::Ae, false, next),

            // f64 comparisons
            Instr::F64Eq => self.emit_fcmp_eq(true, false),
            Instr::F64Ne => self.emit_fcmp_eq(true, true),
            Instr::F64Lt => return self.emit_fcmp_ord(true, Cc::A, true, next),
            Instr::F64Gt => return self.emit_fcmp_ord(true, Cc::A, false, next),
            Instr::F64Le => return self.emit_fcmp_ord(true, Cc::Ae, true, next),
            Instr::F64Ge => return self.emit_fcmp_ord(true, Cc::Ae, false, next),

            // i32 numeric
            Instr::I32Clz => {
                let (v, i) = self.pop_vslot();
                let r = self.materialize_to_reg(v, i, false);
                self.asm.lzcnt32(r, r);
                self.push_reg(r);
            }
            Instr::I32Ctz => {
                let (v, i) = self.pop_vslot();
                let r = self.materialize_to_reg(v, i, false);
                self.asm.tzcnt32(r, r);
                self.push_reg(r);
            }
            Instr::I32Popcnt => {
                let (v, i) = self.pop_vslot();
                let r = self.materialize_to_reg(v, i, false);
                self.asm.popcnt32(r, r);
                self.push_reg(r);
            }
            Instr::I32Add => return self.emit_int_bin(false, IntBinOp::Add, next),
            Instr::I32Sub => return self.emit_int_bin(false, IntBinOp::Sub, next),
            Instr::I32Mul => return self.emit_int_bin(false, IntBinOp::Mul, next),
            Instr::I32And => return self.emit_int_bin(false, IntBinOp::And, next),
            Instr::I32Or => return self.emit_int_bin(false, IntBinOp::Or, next),
            Instr::I32Xor => return self.emit_int_bin(false, IntBinOp::Xor, next),
            Instr::I32Shl => return self.emit_int_bin(false, IntBinOp::Shl, next),
            Instr::I32ShrS => return self.emit_int_bin(false, IntBinOp::ShrS, next),
            Instr::I32ShrU => return self.emit_int_bin(false, IntBinOp::ShrU, next),
            Instr::I32Rotl => return self.emit_int_bin(false, IntBinOp::Rotl, next),
            Instr::I32Rotr => return self.emit_int_bin(false, IntBinOp::Rotr, next),
            Instr::I32DivS => self.emit_div_rem(false, true, false),
            Instr::I32DivU => self.emit_div_rem(false, false, false),
            Instr::I32RemS => self.emit_div_rem(false, true, true),
            Instr::I32RemU => self.emit_div_rem(false, false, true),

            // i64 numeric
            Instr::I64Clz => {
                let (v, i) = self.pop_vslot();
                let r = self.materialize_to_reg(v, i, true);
                self.asm.lzcnt64(r, r);
                self.push_reg(r);
            }
            Instr::I64Ctz => {
                let (v, i) = self.pop_vslot();
                let r = self.materialize_to_reg(v, i, true);
                self.asm.tzcnt64(r, r);
                self.push_reg(r);
            }
            Instr::I64Popcnt => {
                let (v, i) = self.pop_vslot();
                let r = self.materialize_to_reg(v, i, true);
                self.asm.popcnt64(r, r);
                self.push_reg(r);
            }
            Instr::I64Add => return self.emit_int_bin(true, IntBinOp::Add, next),
            Instr::I64Sub => return self.emit_int_bin(true, IntBinOp::Sub, next),
            Instr::I64Mul => return self.emit_int_bin(true, IntBinOp::Mul, next),
            Instr::I64And => return self.emit_int_bin(true, IntBinOp::And, next),
            Instr::I64Or => return self.emit_int_bin(true, IntBinOp::Or, next),
            Instr::I64Xor => return self.emit_int_bin(true, IntBinOp::Xor, next),
            Instr::I64Shl => return self.emit_int_bin(true, IntBinOp::Shl, next),
            Instr::I64ShrS => return self.emit_int_bin(true, IntBinOp::ShrS, next),
            Instr::I64ShrU => return self.emit_int_bin(true, IntBinOp::ShrU, next),
            Instr::I64Rotl => return self.emit_int_bin(true, IntBinOp::Rotl, next),
            Instr::I64Rotr => return self.emit_int_bin(true, IntBinOp::Rotr, next),
            Instr::I64DivS => self.emit_div_rem(true, true, false),
            Instr::I64DivU => self.emit_div_rem(true, false, false),
            Instr::I64RemS => self.emit_div_rem(true, true, true),
            Instr::I64RemU => self.emit_div_rem(true, false, true),

            // f32 numeric
            Instr::F32Abs => {
                let (v, i) = self.pop_vslot();
                let r = self.materialize_to_reg(v, i, false);
                self.asm.and_ri32(r, 0x7fff_ffff);
                self.push_reg(r);
            }
            Instr::F32Neg => {
                let (v, i) = self.pop_vslot();
                let r = self.materialize_to_reg(v, i, false);
                self.asm.xor_ri32(r, 0x8000_0000u32 as i32);
                self.push_reg(r);
            }
            Instr::F32Ceil => {
                self.emit_float_unop(false, |a| a.roundss(Xmm::Xmm0, Xmm::Xmm0, RoundMode::Ceil));
            }
            Instr::F32Floor => {
                self.emit_float_unop(false, |a| a.roundss(Xmm::Xmm0, Xmm::Xmm0, RoundMode::Floor));
            }
            Instr::F32Trunc => {
                self.emit_float_unop(false, |a| a.roundss(Xmm::Xmm0, Xmm::Xmm0, RoundMode::Trunc));
            }
            Instr::F32Nearest => {
                self.emit_float_unop(false, |a| {
                    a.roundss(Xmm::Xmm0, Xmm::Xmm0, RoundMode::NearestEven)
                });
            }
            Instr::F32Sqrt => self.emit_float_unop(false, |a| a.sqrtss(Xmm::Xmm0, Xmm::Xmm0)),
            Instr::F32Add => self.emit_float_binop(false, |a| a.addss(Xmm::Xmm0, Xmm::Xmm1)),
            Instr::F32Sub => self.emit_float_binop(false, |a| a.subss(Xmm::Xmm0, Xmm::Xmm1)),
            Instr::F32Mul => self.emit_float_binop(false, |a| a.mulss(Xmm::Xmm0, Xmm::Xmm1)),
            Instr::F32Div => self.emit_float_binop(false, |a| a.divss(Xmm::Xmm0, Xmm::Xmm1)),
            Instr::F32Min => self.emit_helper_bin(false, offset_of!(RuntimeHelpers, f32_min)),
            Instr::F32Max => self.emit_helper_bin(false, offset_of!(RuntimeHelpers, f32_max)),
            Instr::F32Copysign => {
                let (rhs, ri) = self.pop_vslot();
                let (lhs, li) = self.pop_vslot();
                let rl = self.materialize_to_reg(lhs, li, false);
                let rr = self.materialize_to_reg(rhs, ri, false);
                self.asm.and_ri32(rl, 0x7fff_ffff);
                self.asm.and_ri32(rr, 0x8000_0000u32 as i32);
                self.asm.or_rr32(rl, rr);
                self.free_reg(rr);
                self.push_reg(rl);
            }

            // f64 numeric
            Instr::F64Abs => {
                let (v, i) = self.pop_vslot();
                let r = self.materialize_to_reg(v, i, true);
                let tmp = self.alloc_reg();
                self.asm.mov_ri64(tmp, 0x7fff_ffff_ffff_ffff);
                self.asm.and_rr64(r, tmp);
                self.free_reg(tmp);
                self.push_reg(r);
            }
            Instr::F64Neg => {
                let (v, i) = self.pop_vslot();
                let r = self.materialize_to_reg(v, i, true);
                let tmp = self.alloc_reg();
                self.asm.mov_ri64(tmp, 0x8000_0000_0000_0000);
                self.asm.xor_rr64(r, tmp);
                self.free_reg(tmp);
                self.push_reg(r);
            }
            Instr::F64Ceil => {
                self.emit_float_unop(true, |a| a.roundsd(Xmm::Xmm0, Xmm::Xmm0, RoundMode::Ceil));
            }
            Instr::F64Floor => {
                self.emit_float_unop(true, |a| a.roundsd(Xmm::Xmm0, Xmm::Xmm0, RoundMode::Floor));
            }
            Instr::F64Trunc => {
                self.emit_float_unop(true, |a| a.roundsd(Xmm::Xmm0, Xmm::Xmm0, RoundMode::Trunc));
            }
            Instr::F64Nearest => {
                self.emit_float_unop(true, |a| {
                    a.roundsd(Xmm::Xmm0, Xmm::Xmm0, RoundMode::NearestEven)
                });
            }
            Instr::F64Sqrt => self.emit_float_unop(true, |a| a.sqrtsd(Xmm::Xmm0, Xmm::Xmm0)),
            Instr::F64Add => self.emit_float_binop(true, |a| a.addsd(Xmm::Xmm0, Xmm::Xmm1)),
            Instr::F64Sub => self.emit_float_binop(true, |a| a.subsd(Xmm::Xmm0, Xmm::Xmm1)),
            Instr::F64Mul => self.emit_float_binop(true, |a| a.mulsd(Xmm::Xmm0, Xmm::Xmm1)),
            Instr::F64Div => self.emit_float_binop(true, |a| a.divsd(Xmm::Xmm0, Xmm::Xmm1)),
            Instr::F64Min => self.emit_helper_bin(true, offset_of!(RuntimeHelpers, f64_min)),
            Instr::F64Max => self.emit_helper_bin(true, offset_of!(RuntimeHelpers, f64_max)),
            Instr::F64Copysign => {
                let (rhs, ri) = self.pop_vslot();
                let (lhs, li) = self.pop_vslot();
                let rl = self.materialize_to_reg(lhs, li, true);
                let rr = self.materialize_to_reg(rhs, ri, true);
                let tmp = self.alloc_reg();
                self.asm.mov_ri64(tmp, 0x7fff_ffff_ffff_ffff);
                self.asm.and_rr64(rl, tmp);
                self.asm.mov_ri64(tmp, 0x8000_0000_0000_0000);
                self.asm.and_rr64(rr, tmp);
                self.asm.or_rr64(rl, rr);
                self.free_reg(tmp);
                self.free_reg(rr);
                self.push_reg(rl);
            }

            // Conversions & reinterpretations
            Instr::I32WrapI64 => {
                let (v, i) = self.pop_vslot();
                if let VSlot::Imm64(c) = v {
                    self.push_vslot(VSlot::Imm32(c as i32));
                } else {
                    let r = self.materialize_to_reg(v, i, false);
                    self.asm.mov_rr32(r, r);
                    self.push_reg(r);
                }
            }
            Instr::I64ExtendI32S => {
                let (v, i) = self.pop_vslot();
                if let VSlot::Imm32(c) = v {
                    self.push_vslot(VSlot::Imm64(i64::from(c)));
                } else {
                    let r = self.materialize_to_reg(v, i, false);
                    self.asm.movsxd_r32_64(r, r);
                    self.push_reg(r);
                }
            }
            Instr::I64ExtendI32U => {
                let (v, i) = self.pop_vslot();
                if let VSlot::Imm32(c) = v {
                    self.push_vslot(VSlot::Imm64(u64::from(c as u32) as i64));
                } else {
                    let was_reg = matches!(v, VSlot::Reg(_));
                    let r = self.materialize_to_reg(v, i, false);
                    if was_reg {
                        self.asm.mov_rr32(r, r);
                    }
                    self.push_reg(r);
                }
            }
            Instr::I32TruncF32S => {
                self.emit_helper_ctx_u(false, offset_of!(RuntimeHelpers, i32_trunc_f32_s));
            }
            Instr::I32TruncF32U => {
                self.emit_helper_ctx_u(false, offset_of!(RuntimeHelpers, i32_trunc_f32_u));
            }
            Instr::I32TruncF64S => {
                self.emit_helper_ctx_u(true, offset_of!(RuntimeHelpers, i32_trunc_f64_s));
            }
            Instr::I32TruncF64U => {
                self.emit_helper_ctx_u(true, offset_of!(RuntimeHelpers, i32_trunc_f64_u));
            }
            Instr::I64TruncF32S => {
                self.emit_helper_ctx_u(false, offset_of!(RuntimeHelpers, i64_trunc_f32_s));
            }
            Instr::I64TruncF32U => {
                self.emit_helper_ctx_u(false, offset_of!(RuntimeHelpers, i64_trunc_f32_u));
            }
            Instr::I64TruncF64S => {
                self.emit_helper_ctx_u(true, offset_of!(RuntimeHelpers, i64_trunc_f64_s));
            }
            Instr::I64TruncF64U => {
                self.emit_helper_ctx_u(true, offset_of!(RuntimeHelpers, i64_trunc_f64_u));
            }
            Instr::F32ConvertI32S => {
                let (v, i) = self.pop_vslot();
                let r = self.materialize_to_reg(v, i, false);
                self.asm.cvtsi2ss32(Xmm::Xmm0, r);
                self.asm.movd_rx(r, Xmm::Xmm0);
                self.push_reg(r);
            }
            Instr::F32ConvertI32U => {
                let (v, i) = self.pop_vslot();
                let was_reg = matches!(v, VSlot::Reg(_));
                let r = self.materialize_to_reg(v, i, false);
                if was_reg {
                    self.asm.mov_rr32(r, r);
                }
                self.asm.cvtsi2ss64(Xmm::Xmm0, r);
                self.asm.movd_rx(r, Xmm::Xmm0);
                self.push_reg(r);
            }
            Instr::F32ConvertI64S => {
                let (v, i) = self.pop_vslot();
                let r = self.materialize_to_reg(v, i, true);
                self.asm.cvtsi2ss64(Xmm::Xmm0, r);
                self.asm.movd_rx(r, Xmm::Xmm0);
                self.push_reg(r);
            }
            Instr::F32ConvertI64U => {
                self.emit_helper_un(true, offset_of!(RuntimeHelpers, f32_convert_i64_u));
            }
            Instr::F32DemoteF64 => {
                let (v, i) = self.pop_vslot();
                let r = self.materialize_to_reg(v, i, true);
                self.asm.movq_xr(Xmm::Xmm0, r);
                self.asm.cvtsd2ss(Xmm::Xmm0, Xmm::Xmm0);
                self.asm.movd_rx(r, Xmm::Xmm0);
                self.push_reg(r);
            }
            Instr::F64ConvertI32S => {
                let (v, i) = self.pop_vslot();
                let r = self.materialize_to_reg(v, i, false);
                self.asm.cvtsi2sd32(Xmm::Xmm0, r);
                self.asm.movq_rx(r, Xmm::Xmm0);
                self.push_reg(r);
            }
            Instr::F64ConvertI32U => {
                let (v, i) = self.pop_vslot();
                let was_reg = matches!(v, VSlot::Reg(_));
                let r = self.materialize_to_reg(v, i, false);
                if was_reg {
                    self.asm.mov_rr32(r, r);
                }
                self.asm.cvtsi2sd64(Xmm::Xmm0, r);
                self.asm.movq_rx(r, Xmm::Xmm0);
                self.push_reg(r);
            }
            Instr::F64ConvertI64S => {
                let (v, i) = self.pop_vslot();
                let r = self.materialize_to_reg(v, i, true);
                self.asm.cvtsi2sd64(Xmm::Xmm0, r);
                self.asm.movq_rx(r, Xmm::Xmm0);
                self.push_reg(r);
            }
            Instr::F64ConvertI64U => {
                self.emit_helper_un(true, offset_of!(RuntimeHelpers, f64_convert_i64_u));
            }
            Instr::F64PromoteF32 => {
                let (v, i) = self.pop_vslot();
                let r = self.materialize_to_reg(v, i, false);
                self.asm.movd_xr(Xmm::Xmm0, r);
                self.asm.cvtss2sd(Xmm::Xmm0, Xmm::Xmm0);
                self.asm.movq_rx(r, Xmm::Xmm0);
                self.push_reg(r);
            }
            Instr::I32ReinterpretF32
            | Instr::I64ReinterpretF64
            | Instr::F32ReinterpretI32
            | Instr::F64ReinterpretI64 => {
                // Bit-preserving no-op in uniform 64-bit slots.
            }

            // Sign extension
            Instr::I32Extend8S => {
                let (v, i) = self.pop_vslot();
                let r = self.materialize_to_reg(v, i, false);
                self.asm.movsx_r8_32(r, r);
                self.push_reg(r);
            }
            Instr::I32Extend16S => {
                let (v, i) = self.pop_vslot();
                let r = self.materialize_to_reg(v, i, false);
                self.asm.movsx_r16_32(r, r);
                self.push_reg(r);
            }
            Instr::I64Extend8S => {
                let (v, i) = self.pop_vslot();
                let r = self.materialize_to_reg(v, i, true);
                self.asm.movsx_r8_64(r, r);
                self.push_reg(r);
            }
            Instr::I64Extend16S => {
                let (v, i) = self.pop_vslot();
                let r = self.materialize_to_reg(v, i, true);
                self.asm.movsx_r16_64(r, r);
                self.push_reg(r);
            }
            Instr::I64Extend32S => {
                let (v, i) = self.pop_vslot();
                let r = self.materialize_to_reg(v, i, false);
                self.asm.movsxd_r32_64(r, r);
                self.push_reg(r);
            }

            // Saturating float-to-int truncations
            Instr::I32TruncSatF32S => {
                self.emit_helper_un(false, offset_of!(RuntimeHelpers, i32_trunc_sat_f32_s));
            }
            Instr::I32TruncSatF32U => {
                self.emit_helper_un(false, offset_of!(RuntimeHelpers, i32_trunc_sat_f32_u));
            }
            Instr::I32TruncSatF64S => {
                self.emit_helper_un(true, offset_of!(RuntimeHelpers, i32_trunc_sat_f64_s));
            }
            Instr::I32TruncSatF64U => {
                self.emit_helper_un(true, offset_of!(RuntimeHelpers, i32_trunc_sat_f64_u));
            }
            Instr::I64TruncSatF32S => {
                self.emit_helper_un(false, offset_of!(RuntimeHelpers, i64_trunc_sat_f32_s));
            }
            Instr::I64TruncSatF32U => {
                self.emit_helper_un(false, offset_of!(RuntimeHelpers, i64_trunc_sat_f32_u));
            }
            Instr::I64TruncSatF64S => {
                self.emit_helper_un(true, offset_of!(RuntimeHelpers, i64_trunc_sat_f64_s));
            }
            Instr::I64TruncSatF64U => {
                self.emit_helper_un(true, offset_of!(RuntimeHelpers, i64_trunc_sat_f64_u));
            }

            _ => unreachable!("non-numeric instruction routed to emit_numeric_instr"),
        }
        false
    }

    /// Prepares a 32-bit linear-memory address for zero-branch guard-page SFI.
    ///
    /// Returns `(base_reg, base_is_owned, opt_index_reg, disp)` where:
    /// - If `opt_index_reg` is `None`, the effective address is `[base_reg + disp]` (`0 <= disp <= i32::MAX`).
    /// - If `opt_index_reg` is `Some(idx)`, `idx` is strictly zero-extended to `0..=u32::MAX` (or
    ///   `u32 + u32 < 8 GiB` when `ma.offset > i32::MAX`), and `0 <= disp <= i32::MAX`.
    pub(super) fn prep_mem32_addr(
        &mut self,
        ma: MemArg,
        addr: VSlot,
        addr_idx: usize,
        allow_direct_disp: bool,
    ) -> (Reg, bool, Option<Reg>, i32) {
        let (base, base_owned) = if ma.mem_idx == 0 {
            (MEM0, false)
        } else {
            let b = self.alloc_reg();
            self.asm
                .load64(b, VMCTX, offset_of!(VmCtx, memories) as i32);
            self.asm.load64(b, b, (ma.mem_idx as i32) * 8);
            self.asm.load64(b, b, offset_of!(MemoryView, base) as i32);
            (b, true)
        };

        if let VSlot::Imm32(c) = addr {
            let eff = u64::from(c as u32) + ma.offset;
            if allow_direct_disp && eff <= i32::MAX as u64 {
                return (base, base_owned, None, eff as i32);
            }
            let idx = self.alloc_reg();
            if eff == 0 {
                self.asm.xor_rr32(idx, idx);
            } else if eff <= u32::MAX as u64 {
                self.asm.mov_ri32(idx, eff as u32);
            } else {
                self.asm.mov_ri64(idx, eff);
            }
            return (base, base_owned, Some(idx), 0);
        }

        // Materialize guest u32 index strictly zero-extended into 64-bit `idx`.
        let was_reg = matches!(addr, VSlot::Reg(_));
        let idx = self.materialize_to_reg(addr, addr_idx, false);
        if was_reg {
            // Guarantee upper 32 bits are 0 for ironclad guard-page SFI.
            self.asm.mov_rr32(idx, idx);
        }

        // Only fold `ma.offset` into x86-64 signed `disp32` when `0 <= ma.offset <= i32::MAX`.
        // Offsets >= 0x8000_0000 MUST be zero-extended and added in 64-bit to prevent negative disp!
        if ma.offset <= i32::MAX as u64 {
            (base, base_owned, Some(idx), ma.offset as i32)
        } else {
            let off_reg = self.alloc_reg();
            self.asm.mov_ri32(off_reg, ma.offset as u32);
            self.asm.add_rr64(idx, off_reg);
            self.free_reg(off_reg);
            (base, base_owned, Some(idx), 0)
        }
    }

    pub(super) fn emit_mem_load(&mut self, ma: MemArg, kind: MemLoadKind) {
        if self.mem_is_64(ma.mem_idx) {
            self.flush_all();
            let base = self.prep_mem_addr(ma, kind.width());
            match kind {
                MemLoadKind::U8 => self.asm.load_u8_idx(Reg::Rax, base, Reg::Rax, 0),
                MemLoadKind::U16 => self.asm.load_u16_idx(Reg::Rax, base, Reg::Rax, 0),
                MemLoadKind::U32 => self.asm.load32_idx(Reg::Rax, base, Reg::Rax, 0),
                MemLoadKind::U64 => self.asm.load64_idx(Reg::Rax, base, Reg::Rax, 0),
                MemLoadKind::S8_32 => self.asm.load_s8_32_idx(Reg::Rax, base, Reg::Rax, 0),
                MemLoadKind::S16_32 => self.asm.load_s16_32_idx(Reg::Rax, base, Reg::Rax, 0),
                MemLoadKind::S8_64 => self.asm.load_s8_64_idx(Reg::Rax, base, Reg::Rax, 0),
                MemLoadKind::S16_64 => self.asm.load_s16_64_idx(Reg::Rax, base, Reg::Rax, 0),
                MemLoadKind::S32_64 => self.asm.load_s32_64_idx(Reg::Rax, base, Reg::Rax, 0),
            }
            self.push_rax_result();
            return;
        }

        let (addr, addr_idx) = self.pop_vslot();
        let allow_direct = matches!(kind, MemLoadKind::U32 | MemLoadKind::U64);
        let (base, base_owned, opt_idx, disp) =
            self.prep_mem32_addr(ma, addr, addr_idx, allow_direct);
        let dst = match opt_idx {
            Some(idx) => {
                match kind {
                    MemLoadKind::U8 => self.asm.load_u8_idx(idx, base, idx, disp),
                    MemLoadKind::U16 => self.asm.load_u16_idx(idx, base, idx, disp),
                    MemLoadKind::U32 => self.asm.load32_idx(idx, base, idx, disp),
                    MemLoadKind::U64 => self.asm.load64_idx(idx, base, idx, disp),
                    MemLoadKind::S8_32 => self.asm.load_s8_32_idx(idx, base, idx, disp),
                    MemLoadKind::S16_32 => self.asm.load_s16_32_idx(idx, base, idx, disp),
                    MemLoadKind::S8_64 => self.asm.load_s8_64_idx(idx, base, idx, disp),
                    MemLoadKind::S16_64 => self.asm.load_s16_64_idx(idx, base, idx, disp),
                    MemLoadKind::S32_64 => self.asm.load_s32_64_idx(idx, base, idx, disp),
                }
                if base_owned {
                    self.free_reg(base);
                }
                idx
            }
            None => {
                let dst = if base_owned { base } else { self.alloc_reg() };
                match kind {
                    MemLoadKind::U32 => self.asm.load32(dst, base, disp),
                    MemLoadKind::U64 => self.asm.load64(dst, base, disp),
                    _ => unreachable!("direct disp only enabled for U32/U64"),
                }
                dst
            }
        };
        self.push_reg(dst);
    }

    pub(super) fn emit_mem_store(&mut self, ma: MemArg, width: u32) {
        if self.mem_is_64(ma.mem_idx) {
            self.flush_all();
            self.pop_slot64(Reg::Rdx);
            let base = self.prep_mem_addr(ma, width);
            match width {
                1 => self.asm.store8_idx(base, Reg::Rax, 0, Reg::Rdx),
                2 => self.asm.store16_idx(base, Reg::Rax, 0, Reg::Rdx),
                4 => self.asm.store32_idx(base, Reg::Rax, 0, Reg::Rdx),
                8 => self.asm.store64_idx(base, Reg::Rax, 0, Reg::Rdx),
                _ => unreachable!("invalid store width"),
            }
            return;
        }

        let (val, val_idx) = self.pop_vslot();
        let (addr, addr_idx) = self.pop_vslot();
        // If `val` is a pinned local (`r14`/`r15`), store directly from `preg` without allocating a scratch reg!
        let (vreg, vreg_owned) = if let VSlot::Local(l) = val
            && let Some(preg) = self.pinned_reg(l)
        {
            (preg, false)
        } else {
            (self.materialize_to_reg(val, val_idx, width == 8), true)
        };
        let allow_direct = width == 4 || width == 8;
        let (base, base_owned, opt_idx, disp) =
            self.prep_mem32_addr(ma, addr, addr_idx, allow_direct);
        match opt_idx {
            Some(idx) => {
                match width {
                    1 => self.asm.store8_idx(base, idx, disp, vreg),
                    2 => self.asm.store16_idx(base, idx, disp, vreg),
                    4 => self.asm.store32_idx(base, idx, disp, vreg),
                    8 => self.asm.store64_idx(base, idx, disp, vreg),
                    _ => unreachable!("invalid store width"),
                }
                self.free_reg(idx);
            }
            None => match width {
                4 => self.asm.store32(base, disp, vreg),
                8 => self.asm.store64(base, disp, vreg),
                _ => unreachable!("direct disp only enabled for 4/8-byte stores"),
            },
        }
        if base_owned {
            self.free_reg(base);
        }
        if vreg_owned {
            self.free_reg(vreg);
        }
    }

    /// Pops the dynamic guest offset into `rax`, adds `memarg.offset`, and
    /// returns the register holding the target linear memory's base pointer.
    ///
    /// - 32-bit memories: zero-branch guard-page SFI (`u32 + u32 < 8 GiB`).
    /// - 64-bit memories (`Memory64`): overflow-safe software bounds check plus
    ///   Spectre v1 `cmov` index clamping confining speculative accesses strictly
    ///   to `[base, base + max(byte_len, width))` (where `base + byte_len..` is `PROT_NONE`).
    ///
    /// Preserves `rdx` (used by store instructions to hold the store value).
    pub(super) fn prep_mem_addr(&mut self, ma: MemArg, width: u32) -> Reg {
        if !self.mem_is_64(ma.mem_idx) {
            self.pop_slot32(Reg::Rax);
            if ma.offset != 0 {
                self.asm.mov_ri32(Reg::Rcx, ma.offset as u32);
                self.asm.add_rr64(Reg::Rax, Reg::Rcx);
            }
            if ma.mem_idx == 0 {
                return MEM0;
            }
            self.asm
                .load64(Reg::R10, VMCTX, offset_of!(VmCtx, memories) as i32);
            self.asm.load64(Reg::R10, Reg::R10, (ma.mem_idx as i32) * 8);
            self.asm
                .load64(Reg::R10, Reg::R10, offset_of!(MemoryView, base) as i32);
            return Reg::R10;
        }

        // Memory64 path: full 64-bit address + overflow check + Spectre v1 `cmov` clamp.
        let oob_lbl = self.oob_trap_label();
        self.pop_slot64(Reg::Rax);
        if ma.offset != 0 {
            self.asm.mov_ri64(Reg::Rcx, ma.offset);
            self.asm.add_rr64(Reg::Rax, Reg::Rcx);
            self.asm.jcc(Cc::B, oob_lbl); // CF=1 on u64 wrap-around
        }

        // Load `MemoryView*` into `r10`, `byte_len` into `r11`.
        self.asm
            .load64(Reg::R10, VMCTX, offset_of!(VmCtx, memories) as i32);
        self.asm.load64(Reg::R10, Reg::R10, (ma.mem_idx as i32) * 8);
        self.asm
            .load64(Reg::R11, Reg::R10, offset_of!(MemoryView, byte_len) as i32);

        // Compute `r11 = byte_len - width`, clamping underflow to 0 without altering flags.
        self.asm.xor_rr32(Reg::Rcx, Reg::Rcx);
        self.asm.sub_ri64(Reg::R11, width as i32);
        self.asm.cmovcc64(Cc::B, Reg::R11, Reg::Rcx);
        self.asm.jcc(Cc::B, oob_lbl);

        // Check `ea <= byte_len - width`, clamping speculative OOB `ea` to 0 (`cmova` preserves flags).
        self.asm.cmp_rr64(Reg::Rax, Reg::R11);
        self.asm.cmovcc64(Cc::A, Reg::Rax, Reg::Rcx);
        self.asm.jcc(Cc::A, oob_lbl);

        if ma.mem_idx == 0 {
            MEM0
        } else {
            self.asm
                .load64(Reg::R10, Reg::R10, offset_of!(MemoryView, base) as i32);
            Reg::R10
        }
    }

    pub(super) fn emit_br_table(
        &mut self,
        targets: &[u32],
        default: u32,
    ) -> Result<(), CompileError> {
        self.flush_all();
        self.pop_slot32(Reg::Rax);
        if targets.is_empty() {
            self.emit_branch(default);
            return Ok(());
        }

        // Deduplicate branch depths so each distinct target gets one tiny forwarding stub.
        let mut depth_stubs: HashMap<u32, Label> = HashMap::new();
        let default_stub = *depth_stubs
            .entry(default)
            .or_insert_with(|| self.asm.label());
        for &d in targets {
            depth_stubs.entry(d).or_insert_with(|| self.asm.label());
        }

        let len = targets.len() as u32;
        self.asm.mov_ri32(Reg::Rcx, len);
        self.asm.cmp_rr32(Reg::Rax, Reg::Rcx);
        self.asm.jcc(Cc::Ae, default_stub);

        let table_base = self.asm.label();
        self.asm.lea_rip(Reg::R10, table_base);
        self.asm.load_s32_scaled4(Reg::R11, Reg::R10, Reg::Rax);
        self.asm.add_rr64(Reg::R10, Reg::R11);
        self.asm.jmp_r(Reg::R10);

        self.asm.bind(table_base);
        for (i, &d) in targets.iter().enumerate() {
            let stub = depth_stubs[&d];
            self.asm.emit_jump_table_entry(table_base, stub);
            if (i & 63) == 63 {
                check_compile_budget(self.asm, self.config)?;
            }
        }

        let mut ordered: Vec<(u32, Label)> = depth_stubs.into_iter().collect();
        ordered.sort_by_key(|&(d, _)| d);
        for (i, (depth, stub)) in ordered.into_iter().enumerate() {
            self.asm.bind(stub);
            self.emit_branch(depth);
            if (i & 63) == 63 {
                check_compile_budget(self.asm, self.config)?;
            }
        }
        Ok(())
    }
}
