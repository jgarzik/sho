use super::{
    ALLOC_REGS, ARG_REGS, FUEL, FuncCompiler, MEM0, VMCTX, VSlot, emit_call_helper, reg_bit,
};
use crate::binary::ValType;
use crate::runtime::{
    FuncTableEntry, IndirectDispatchEntry, ResolvedFunc, RuntimeHelpers, StoreRuntime, TableView,
    VmCtx,
};
use crate::x64::{Cc, Reg, Xmm};
use std::mem::offset_of;

impl<'a> FuncCompiler<'a> {
    pub(super) fn load_call_args_from(&mut self, base: usize, param_tys: &[ValType]) {
        let needs_call_args =
            param_tys.len() > ARG_REGS.len() || param_tys.contains(&ValType::V128);
        if needs_call_args {
            self.asm
                .load64(Reg::R10, VMCTX, offset_of!(VmCtx, store_rt) as i32);
            self.asm.load64(
                Reg::R10,
                Reg::R10,
                offset_of!(StoreRuntime, call_args) as i32,
            );
            for (i, &ty) in param_tys.iter().enumerate() {
                if ty == ValType::V128 {
                    self.asm
                        .movdqu_xm(Xmm::Xmm0, Reg::Rbp, self.stack_off(base + i));
                    self.asm.movdqu_mx(Reg::R10, (i as i32) * 16, Xmm::Xmm0);
                } else if i >= ARG_REGS.len() {
                    self.asm
                        .load64(Reg::Rax, Reg::Rbp, self.stack_off(base + i));
                    self.asm.store64(Reg::R10, (i as i32) * 16, Reg::Rax);
                }
            }
        }
        for (i, (&ty, &reg)) in param_tys.iter().zip(ARG_REGS.iter()).enumerate() {
            if ty != ValType::V128 {
                self.asm.load64(reg, Reg::Rbp, self.stack_off(base + i));
            }
        }
    }

    /// Moves `param_tys.len()` call arguments from the top of `vstack` directly into
    /// `ARG_REGS` (resolving any register permutation/cycles with zero stack spills for
    /// `<= 6` scalar params), flushing any live values below the arguments first.
    pub(super) fn load_call_args(&mut self, param_tys: &[ValType], flush_below: bool) {
        let num_params = param_tys.len();
        let base = self.vstack.len() - num_params;
        let needs_call_args = num_params > ARG_REGS.len() || param_tys.contains(&ValType::V128);
        if needs_call_args {
            self.flush_all();
            self.load_call_args_from(base, param_tys);
            self.truncate_stack(base);
            self.reg_in_use = 0;
            return;
        }
        if flush_below && base > 0 {
            self.flush_prefix(base);
        }
        let mut srcs = [VSlot::Slot; 6];
        for (i, dst) in srcs.iter_mut().take(num_params).enumerate() {
            *dst = self.vstack.get(base + i);
        }
        self.truncate_stack(base);
        self.reg_in_use = 0;

        // Parallel move of `VSlot::Reg` arguments into `ARG_REGS[0..num_params]`.
        let mut done = [false; 6];
        for i in 0..num_params {
            if srcs[i] == VSlot::Reg(ARG_REGS[i]) {
                done[i] = true;
            }
        }
        loop {
            let mut moved = false;
            let mut any_reg = false;
            for i in 0..num_params {
                if done[i] {
                    continue;
                }
                if let VSlot::Reg(src_r) = srcs[i] {
                    any_reg = true;
                    let dst_r = ARG_REGS[i];
                    let dst_blocked =
                        (0..num_params).any(|j| !done[j] && j != i && srcs[j] == VSlot::Reg(dst_r));
                    if !dst_blocked {
                        if src_r != dst_r {
                            self.asm.mov_rr64(dst_r, src_r);
                        }
                        done[i] = true;
                        moved = true;
                    }
                }
            }
            if !any_reg {
                break;
            }
            if !moved {
                // Break a register cycle using a volatile reg not currently held by any undone arg.
                let mut used = 0u16;
                for i in 0..num_params {
                    if !done[i]
                        && let VSlot::Reg(r) = srcs[i]
                    {
                        used |= reg_bit(r);
                    }
                }
                let tmp = *ALLOC_REGS
                    .iter()
                    .find(|&&r| (used & reg_bit(r)) == 0)
                    .expect("at least 3 volatile regs free for <= 6 call args");
                for i in 0..num_params {
                    if !done[i]
                        && let VSlot::Reg(src_r) = srcs[i]
                    {
                        self.asm.mov_rr64(tmp, src_r);
                        srcs[i] = VSlot::Reg(tmp);
                        break;
                    }
                }
            }
        }
        // Load remaining non-register arguments (`Imm32`, `Imm64`, `Local`, `Slot`) into `ARG_REGS`.
        for i in 0..num_params {
            if !done[i] {
                self.load_vslot_into(ARG_REGS[i], srcs[i], base + i, true);
            }
        }
    }

    pub(super) fn push_call_results(&mut self, result_tys: &[ValType]) {
        let needs_call_rets = result_tys.len() > 1 || result_tys.first() == Some(&ValType::V128);
        if needs_call_rets {
            self.asm
                .load64(Reg::R10, VMCTX, offset_of!(VmCtx, store_rt) as i32);
            self.asm.load64(
                Reg::R10,
                Reg::R10,
                offset_of!(StoreRuntime, call_rets) as i32,
            );
            for (k, &ty) in result_tys.iter().enumerate() {
                if ty == ValType::V128 {
                    self.asm.movdqu_xm(Xmm::Xmm0, Reg::R10, (k as i32) * 16);
                    self.push_slot128(Xmm::Xmm0);
                } else {
                    let is_gc = self.val_is_gc(ty);
                    if k == 0 {
                        self.push_slot_gc(Reg::Rax, is_gc);
                    } else {
                        self.asm.load64(Reg::Rax, Reg::R10, (k as i32) * 16);
                        self.push_slot_gc(Reg::Rax, is_gc);
                    }
                }
            }
        } else if result_tys.len() == 1 {
            let is_gc = self.val_is_gc(result_tys[0]);
            self.push_rax_result_gc(is_gc);
        }
    }

    pub(super) fn emit_call(&mut self, func_idx: u32) {
        let callee = self.validated.func_type(func_idx);
        let param_tys = callee.params.as_slice();
        let result_tys = callee.results.as_slice();
        self.load_call_args(param_tys, true);
        let live_after_args = self.vstack.len();
        let after_call = self.asm.label();
        self.asm.call_label(self.func_labels[func_idx as usize]);
        self.asm.bind(after_call);
        self.record_safepoint(after_call, live_after_args);
        // Restore this function's own `VMCTX` and `MEM0` in case the callee
        // (or a tail-callee) executed in another instance.
        self.asm.load64(VMCTX, Reg::Rbp, -8);
        self.asm.load64(MEM0, Reg::Rbp, -16);
        self.push_call_results(result_tys);
    }

    pub(super) fn emit_call_indirect(&mut self, type_idx: u32, table_idx: u32) {
        self.emit_dynamic_call(type_idx, Some(table_idx), false);
    }

    pub(super) fn emit_call_ref(&mut self, type_idx: u32) {
        self.emit_dynamic_call(type_idx, None, false);
    }

    pub(super) fn emit_return_call_ref(&mut self, type_idx: u32) {
        self.emit_dynamic_call(type_idx, None, true);
    }

    /// Unified codegen for `call_indirect`, `return_call_indirect`, `call_ref`,
    /// and `return_call_ref` (fast inline WASM dispatch + cold trap/subtype/host fallback).
    pub(super) fn emit_dynamic_call(
        &mut self,
        type_idx: u32,
        table_idx: Option<u32>,
        is_tail: bool,
    ) {
        let callee = self
            .validated
            .module()
            .func_type(type_idx)
            .expect("validated dynamic call type is func");
        let param_tys = callee.params.as_slice();
        let result_tys = callee.results.as_slice();
        let num_params = param_tys.len();
        let needs_call_args =
            param_tys.len() > ARG_REGS.len() || param_tys.contains(&ValType::V128);

        let slow_lbl = self.asm.label();
        let host_lbl = self.asm.label();
        let done_lbl = (!is_tail).then(|| self.asm.label());

        // Flush arguments and outer stack slots; acquire target into `rax` while
        // preserving `rsi` (`elem_idx` for table calls, `raw_ref` for `call_ref`)
        // for the cold fallback helper.
        self.flush_prefix(self.vstack.len() - 1);
        if let Some(tidx) = table_idx {
            let tab64 = self.table_is_64(tidx);
            self.pop_slot_addr(tab64, Reg::Rsi);
        } else {
            self.pop_slot64(Reg::Rax);
            self.asm.mov_rr64(Reg::Rsi, Reg::Rax);
        }
        let base = self.vstack.len() - num_params;

        // Fast-path WASM dispatch (zero Rust host exit).
        let it_off = offset_of!(StoreRuntime, indirect_target) as i32;
        if let Some(tidx) = table_idx {
            // 1. tab_view = VmCtx.tables[tidx]; if elem_idx >= tab_view.len -> slow_lbl
            self.asm
                .load64(Reg::R10, VMCTX, offset_of!(VmCtx, tables) as i32);
            self.asm.load64(Reg::R10, Reg::R10, (tidx as i32) * 8);
            self.asm
                .load64(Reg::Rcx, Reg::R10, offset_of!(TableView, len) as i32);
            self.asm.cmp_rr64(Reg::Rsi, Reg::Rcx);
            self.asm.jcc(Cc::Ae, slow_lbl);
            // 2. slot = &tab_view.dispatch_ptr[elem_idx] (32-byte IndirectDispatchEntry -> shl 5)
            self.asm.load64(
                Reg::R10,
                Reg::R10,
                offset_of!(TableView, dispatch_ptr) as i32,
            );
            self.asm.mov_rr64(Reg::Rax, Reg::Rsi);
            self.asm.shl_ri64(Reg::Rax, 5);
            self.asm.add_rr64(Reg::Rax, Reg::R10);
            // 3. Single check: `slot.t1_type_id == VmCtx.type_ids[type_idx]` proves
            //    non-null, valid WASM callee (`vmctx != null`), and exact canonical type.
            self.asm
                .load64(Reg::R11, VMCTX, offset_of!(VmCtx, type_ids) as i32);
            self.asm.load32(Reg::Rdx, Reg::R11, (type_idx as i32) * 4);
            self.asm.load32(
                Reg::Rcx,
                Reg::Rax,
                offset_of!(IndirectDispatchEntry, t1_type_id) as i32,
            );
            self.asm.cmp_rr32(Reg::Rcx, Reg::Rdx);
            self.asm.jcc(Cc::Ne, slow_lbl);

            if needs_call_args {
                self.asm
                    .load64(Reg::R10, VMCTX, offset_of!(VmCtx, store_rt) as i32);
                self.asm.load64(
                    Reg::R11,
                    Reg::Rax,
                    offset_of!(IndirectDispatchEntry, vmctx) as i32,
                );
                self.asm.store64(
                    Reg::R10,
                    it_off + offset_of!(ResolvedFunc, vmctx) as i32,
                    Reg::R11,
                );
                self.asm.load64(
                    Reg::Rcx,
                    Reg::Rax,
                    offset_of!(IndirectDispatchEntry, entry_ptr) as i32,
                );
                self.asm.store64(
                    Reg::R10,
                    it_off + offset_of!(ResolvedFunc, entry_ptr) as i32,
                    Reg::Rcx,
                );
                self.asm
                    .load64(Reg::Rcx, Reg::R11, offset_of!(VmCtx, mem0_base) as i32);
                self.asm.store64(
                    Reg::R10,
                    it_off + offset_of!(ResolvedFunc, mem0_base) as i32,
                    Reg::Rcx,
                );
                self.load_call_args_from(base, param_tys);
                self.asm
                    .load64(Reg::R10, VMCTX, offset_of!(VmCtx, store_rt) as i32);
                self.asm.load64(
                    Reg::R11,
                    Reg::R10,
                    it_off + offset_of!(ResolvedFunc, entry_ptr) as i32,
                );
                self.asm.load64(
                    MEM0,
                    Reg::R10,
                    it_off + offset_of!(ResolvedFunc, mem0_base) as i32,
                );
                self.asm.load64(
                    VMCTX,
                    Reg::R10,
                    it_off + offset_of!(ResolvedFunc, vmctx) as i32,
                );
            } else {
                // `load_call_args_from` only touches ARG_REGS (`rdi..r9`); `r10` survives intact.
                self.asm.mov_rr64(Reg::R10, Reg::Rax);
                self.load_call_args_from(base, param_tys);
                self.asm.load64(
                    Reg::R11,
                    Reg::R10,
                    offset_of!(IndirectDispatchEntry, entry_ptr) as i32,
                );
                self.asm.load64(
                    VMCTX,
                    Reg::R10,
                    offset_of!(IndirectDispatchEntry, vmctx) as i32,
                );
                self.asm
                    .load64(MEM0, VMCTX, offset_of!(VmCtx, mem0_base) as i32);
            }
        } else {
            // `call_ref`: `rax` holds `func_addr`; validate against `store_rt.funcs_len`.
            self.asm
                .load64(Reg::R10, VMCTX, offset_of!(VmCtx, store_rt) as i32);
            self.asm.load64(
                Reg::Rcx,
                Reg::R10,
                offset_of!(StoreRuntime, funcs_len) as i32,
            );
            self.asm.cmp_rr64(Reg::Rax, Reg::Rcx);
            self.asm.jcc(Cc::Ae, slow_lbl);
            // entry = &store_rt.funcs_ptr[func_addr] (32-byte FuncTableEntry -> shl 5)
            self.asm.shl_ri64(Reg::Rax, 5);
            self.asm.load64(
                Reg::Rcx,
                Reg::R10,
                offset_of!(StoreRuntime, funcs_ptr) as i32,
            );
            self.asm.add_rr64(Reg::Rax, Reg::Rcx);

            // Check WASM target (`entry.vmctx != null`); host targets route to `slow_lbl`.
            self.asm
                .load64(Reg::R11, Reg::Rax, offset_of!(FuncTableEntry, vmctx) as i32);
            self.asm.test_rr64(Reg::R11, Reg::R11);
            self.asm.jcc(Cc::E, slow_lbl);

            if needs_call_args {
                // `load_call_args_from` clobbers `r10`, so stage target into `store_rt.indirect_target`.
                self.asm.store64(
                    Reg::R10,
                    it_off + offset_of!(ResolvedFunc, vmctx) as i32,
                    Reg::R11,
                );
                self.asm.load64(
                    Reg::Rcx,
                    Reg::Rax,
                    offset_of!(FuncTableEntry, entry_ptr) as i32,
                );
                self.asm.store64(
                    Reg::R10,
                    it_off + offset_of!(ResolvedFunc, entry_ptr) as i32,
                    Reg::Rcx,
                );
                self.asm.load64(
                    Reg::Rcx,
                    Reg::Rax,
                    offset_of!(FuncTableEntry, mem0_base) as i32,
                );
                self.asm.store64(
                    Reg::R10,
                    it_off + offset_of!(ResolvedFunc, mem0_base) as i32,
                    Reg::Rcx,
                );
                self.load_call_args_from(base, param_tys);
                self.asm
                    .load64(Reg::R10, VMCTX, offset_of!(VmCtx, store_rt) as i32);
                self.asm.load64(
                    Reg::R11,
                    Reg::R10,
                    it_off + offset_of!(ResolvedFunc, entry_ptr) as i32,
                );
                self.asm.load64(
                    MEM0,
                    Reg::R10,
                    it_off + offset_of!(ResolvedFunc, mem0_base) as i32,
                );
                self.asm.load64(
                    VMCTX,
                    Reg::R10,
                    it_off + offset_of!(ResolvedFunc, vmctx) as i32,
                );
            } else {
                // `load_call_args_from` only touches ARG_REGS (`rdi..r9`); `r10` survives intact.
                self.asm.mov_rr64(Reg::R10, Reg::Rax);
                self.load_call_args_from(base, param_tys);
                self.asm.load64(
                    Reg::R11,
                    Reg::R10,
                    offset_of!(FuncTableEntry, entry_ptr) as i32,
                );
                self.asm
                    .load64(MEM0, Reg::R10, offset_of!(FuncTableEntry, mem0_base) as i32);
                self.asm
                    .load64(VMCTX, Reg::R10, offset_of!(FuncTableEntry, vmctx) as i32);
            }
        }
        if let Some(done) = done_lbl {
            let after_fast = self.asm.label();
            self.asm.call_r(Reg::R11);
            self.asm.bind(after_fast);
            self.record_safepoint(after_fast, base);
            self.asm.load64(VMCTX, Reg::Rbp, -8);
            self.asm.load64(MEM0, Reg::Rbp, -16);
            self.asm.jmp(done);
        } else {
            self.emit_restore_frame();
            self.asm.jmp_r(Reg::R11);
        }

        // Cold fallback: traps, subtype matches, and host targets.
        self.asm.bind(slow_lbl);
        self.emit_sync_fuel_to_ctx();
        if let Some(tidx) = table_idx {
            self.asm.mov_rr64(Reg::Rdx, Reg::Rsi); // elem_idx
            self.asm.mov_rr64(Reg::Rdi, VMCTX);
            self.asm.mov_ri32(Reg::Rsi, tidx);
            self.asm.mov_ri32(Reg::Rcx, type_idx);
            emit_call_helper(self.asm, offset_of!(RuntimeHelpers, resolve_indirect));
        } else {
            self.asm.mov_rr64(Reg::Rdi, VMCTX);
            // `rsi` already holds `raw_ref`.
            emit_call_helper(self.asm, offset_of!(RuntimeHelpers, resolve_call_ref));
        }

        self.asm
            .load64(Reg::R10, VMCTX, offset_of!(VmCtx, store_rt) as i32);
        self.asm.load64(
            Reg::Rax,
            Reg::R10,
            it_off + offset_of!(ResolvedFunc, vmctx) as i32,
        );
        self.asm.test_rr64(Reg::Rax, Reg::Rax);
        self.asm.jcc(Cc::E, host_lbl);

        // Fallback WASM dispatch (subtype matches and cross-type indirect calls).
        self.load_call_args_from(base, param_tys);
        self.asm
            .load64(Reg::R10, VMCTX, offset_of!(VmCtx, store_rt) as i32);
        self.asm.load64(
            Reg::R11,
            Reg::R10,
            it_off + offset_of!(ResolvedFunc, entry_ptr) as i32,
        );
        self.asm.load64(
            MEM0,
            Reg::R10,
            it_off + offset_of!(ResolvedFunc, mem0_base) as i32,
        );
        self.asm.load64(
            VMCTX,
            Reg::R10,
            it_off + offset_of!(ResolvedFunc, vmctx) as i32,
        );
        if let Some(done) = done_lbl {
            let after_slow = self.asm.label();
            self.asm.call_r(Reg::R11);
            self.asm.bind(after_slow);
            self.record_safepoint(after_slow, base);
            self.asm.load64(VMCTX, Reg::Rbp, -8);
            self.asm.load64(MEM0, Reg::Rbp, -16);
            self.asm.jmp(done);
        } else {
            self.emit_restore_frame();
            self.asm.jmp_r(Reg::R11);
        }

        // Host target: spill all args to `store_rt.call_args`, call `rt_call_host`.
        self.asm.bind(host_lbl);
        self.asm
            .load64(Reg::R10, VMCTX, offset_of!(VmCtx, store_rt) as i32);
        self.asm.load64(
            Reg::R11,
            Reg::R10,
            offset_of!(StoreRuntime, call_args) as i32,
        );
        for (i, &ty) in param_tys.iter().enumerate() {
            if ty == ValType::V128 {
                self.asm
                    .movdqu_xm(Xmm::Xmm0, Reg::Rbp, self.stack_off(base + i));
                self.asm.movdqu_mx(Reg::R11, (i as i32) * 16, Xmm::Xmm0);
            } else {
                self.asm
                    .load64(Reg::Rax, Reg::Rbp, self.stack_off(base + i));
                self.asm.store64(Reg::R11, (i as i32) * 16, Reg::Rax);
            }
        }
        self.asm.store64(
            Reg::R10,
            offset_of!(StoreRuntime, fuel_remaining) as i32,
            FUEL,
        );
        if let Some(done) = done_lbl {
            let site_lbl = self.asm.label();
            self.asm.bind(site_lbl);
            self.record_safepoint(site_lbl, base);
            self.asm.mov_rr64(Reg::Rdi, VMCTX);
            self.asm.load32(
                Reg::Rsi,
                Reg::R10,
                it_off + offset_of!(ResolvedFunc, func_addr) as i32,
            );
            self.asm.mov_rr64(Reg::Rdx, Reg::Rbp);
            self.asm.lea_rip(Reg::Rcx, site_lbl);
            self.asm.xor_rr32(Reg::R8, Reg::R8);
            emit_call_helper(self.asm, offset_of!(RuntimeHelpers, call_host));
            self.emit_reload_fuel_from_ctx();

            self.asm.bind(done);
            self.truncate_stack(base);
            self.reg_in_use = 0;
            self.push_call_results(result_tys);
        } else {
            self.asm.mov_rr64(Reg::Rdi, VMCTX);
            self.asm.load32(
                Reg::Rsi,
                Reg::R10,
                it_off + offset_of!(ResolvedFunc, func_addr) as i32,
            );
            self.asm.load64(Reg::Rdx, Reg::Rbp, 0);
            self.asm.load64(Reg::Rcx, Reg::Rbp, 8);
            self.asm.mov_ri32(Reg::R8, 1);
            emit_call_helper(self.asm, offset_of!(RuntimeHelpers, call_host));
            self.emit_reload_fuel_from_ctx();
            self.emit_restore_frame();
            self.asm.ret();

            self.truncate_stack(base);
        }
    }

    pub(super) fn emit_throw(&mut self, tag_idx: u32) {
        self.flush_all();
        let param_tys = self.validated.tag_params(tag_idx);
        let arity = param_tys.len();
        if arity > 0 {
            let base = self.vstack.len() - arity;
            self.asm
                .load64(Reg::R10, VMCTX, offset_of!(VmCtx, store_rt) as i32);
            self.asm.load64(
                Reg::R11,
                Reg::R10,
                offset_of!(StoreRuntime, call_args) as i32,
            );
            for (i, &ty) in param_tys.iter().enumerate() {
                if ty == ValType::V128 {
                    self.asm
                        .movdqu_xm(Xmm::Xmm0, Reg::Rbp, self.stack_off(base + i));
                    self.asm.movdqu_mx(Reg::R11, (i as i32) * 16, Xmm::Xmm0);
                } else {
                    self.asm
                        .load64(Reg::Rax, Reg::Rbp, self.stack_off(base + i));
                    self.asm.store64(Reg::R11, (i as i32) * 16, Reg::Rax);
                }
            }
            self.truncate_stack(base);
        }
        self.emit_sync_fuel_to_ctx();
        let site_lbl = self.asm.label();
        self.asm.bind(site_lbl);
        self.asm.mov_rr64(Reg::Rdi, VMCTX);
        self.asm.mov_ri32(Reg::Rsi, tag_idx);
        self.asm.mov_rr64(Reg::Rdx, Reg::Rbp);
        self.asm.lea_rip(Reg::Rcx, site_lbl);
        emit_call_helper(self.asm, offset_of!(RuntimeHelpers, throw));
    }

    pub(super) fn emit_throw_ref(&mut self) {
        self.flush_prefix(self.vstack.len() - 1);
        self.pop_slot64(Reg::Rsi);
        self.emit_sync_fuel_to_ctx();
        let site_lbl = self.asm.label();
        self.asm.bind(site_lbl);
        self.asm.mov_rr64(Reg::Rdi, VMCTX);
        self.asm.mov_rr64(Reg::Rdx, Reg::Rbp);
        self.asm.lea_rip(Reg::Rcx, site_lbl);
        emit_call_helper(self.asm, offset_of!(RuntimeHelpers, throw_ref));
    }

    pub(super) fn emit_return_call(&mut self, func_idx: u32) {
        let param_tys = self.validated.func_type(func_idx).params.as_slice();
        // Values below the tail-call arguments are dead; restore `r14`/`r15` after loading args.
        self.load_call_args(param_tys, false);
        self.emit_restore_frame();
        self.asm.jmp(self.func_labels[func_idx as usize]);
    }

    pub(super) fn emit_return_call_indirect(&mut self, type_idx: u32, table_idx: u32) {
        self.emit_dynamic_call(type_idx, Some(table_idx), true);
    }
}
